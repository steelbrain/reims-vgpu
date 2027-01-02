//! The commands. With none, reims-ctl opens its interactive interface (tui.rs).

use crate::create::{self, DiskSource, ImportMode, Spec};
use crate::film;
use crate::hands::{self, Button, Chord, Hands, Spot};
use crate::host::{Host, Profile};
use crate::piece::{self, Piece};
use crate::runtime::State;
use crate::screen::{self, Area, Cut, FrameDir, Target};
use crate::update::Services;
use crate::view::keys::Mods;
use crate::vm::{self, Registry, Vm, format_mib, parse_size_mib};
use crate::words::Words;
use crate::{
    bluetooth_sharing, cells, gpu, install, logs, opencore, paths, qemu, reims_util, runtime,
    update, view,
};
use anyhow::{Context, Result, anyhow, bail};
use clap::builder::{PathBufValueParser, TypedValueParser};
use clap::error::ErrorKind;
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use std::any::TypeId;
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// What `reims-ctl --help` ends with: where VMs live, in the host's own form (paths.rs).
const AFTER_HELP: &str = if cfg!(windows) {
    "VMs live in ~\\.local\\share\\reims-ctl\\vms unless created elsewhere (--dir); \
     `reims-ctl command NAME` prints the QEMU command a VM runs, for scripts of your own."
} else {
    "VMs live in ~/.local/share/reims-ctl/vms unless created elsewhere (--dir); \
     `reims-ctl command NAME` prints the QEMU command a VM runs, for scripts of your own."
};

/// What stands for each space of a line to copy ([`whole`]) while clap lays the help out: a
/// character it breaks no line at, and as wide as the space [`help_text`] puts back.
const KEPT_SPACE: char = '\u{a0}';

/// A line of the help that a person copies, kept on one line of the output whatever the
/// terminal's width: clap wraps the help at that width, 100 columns at most, and a rule or a
/// command with a line break in it does not work where it is pasted.
fn whole(line: &str) -> String {
    line.replace(' ', &KEPT_SPACE.to_string())
}

/// The help clap laid out, with the spaces of the lines to copy ([`whole`]) as spaces again.
fn help_text(help: &clap::Error) -> String {
    let text = help.render().ansi().to_string();
    text.replace(KEPT_SPACE, " ")
}

/// The command line, or, where it asks for the help or is wrong, what clap says of it and the
/// end of the process, as [`Parser::parse`] ends it.
pub fn parse() -> Cli {
    read(std::env::args_os()).unwrap_or_else(|e| {
        if e.kind() != ErrorKind::DisplayHelp {
            e.exit();
        }
        // As clap prints it: a reader that is gone is no error here.
        let _ = write!(anstream::stdout(), "{}", help_text(&e));
        std::process::exit(e.exit_code());
    })
}

/// The command line `args`, the program's name first, or what clap says of it. A shell leaves the
/// `~` of `--output=~/x.png` as it is, so each path is taken from the home here ([`with_home`]).
fn read<A>(args: impl IntoIterator<Item = A>) -> Result<Cli, clap::Error>
where
    A: Into<OsString> + Clone,
{
    let mut parser = with_home(Cli::command());
    let mut matches = parser.try_get_matches_from_mut(args)?;
    Cli::from_arg_matches_mut(&mut matches).map_err(|e| e.format(&mut parser))
}

/// `command` with every argument that is a path, a `PathBuf`, its subcommands' among them, taken
/// from the home where it starts with `~` ([`paths::from_home`]). An option whose value may also be
/// something else (`--ipsw`, `--gpu`) is a string, and expands the path where it finds one.
fn with_home(command: clap::Command) -> clap::Command {
    command
        .mut_args(|arg| {
            if is_path(&arg) {
                arg.value_parser(PathBufValueParser::new().map(paths::from_home))
            } else {
                arg
            }
        })
        .mut_subcommands(with_home)
}

/// Whether `arg` gives a `PathBuf`.
fn is_path(arg: &clap::Arg) -> bool {
    arg.get_value_parser().type_id() == TypeId::of::<PathBuf>()
}

/// What `reims-ctl --version` says: the build's version, its commit's date and short hash, and
/// the build's stamp, the commit its checkout was at, `-dirty` where it had local changes
/// (`build_stamp.rs`).
pub const VERSION: &str = concat!(
    env!("REIMS_CTL_VERSION"),
    " (",
    env!("REIMS_CTL_STAMP"),
    ")"
);

#[derive(Parser)]
#[command(
    name = "reims-ctl",
    version = VERSION,
    about = "Create, boot and manage macOS VMs on QEMU with reims-vgpu",
    long_about = "Create, boot and manage macOS VMs on QEMU with reims-vgpu.\n\n\
        Run with no command for the interactive interface. Every option takes its value as \
        `--name value` or `--name=value`; yes/no options also take a bare `--name` for yes.",
    after_help = AFTER_HELP
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Cmd>,
}

#[derive(Subcommand)]
pub enum Cmd {
    /// List the VMs and whether they run
    List {
        /// Machine-readable output
        #[arg(long)]
        json: bool,
    },
    /// Create a VM
    #[command(after_help = create_examples())]
    Create(Box<CreateArgs>),
    /// Delete a VM (its directory too, unless --keep-files)
    Delete {
        name: String,
        /// Leave the VM's directory where it is
        #[arg(long)]
        keep_files: bool,
        /// Do not ask
        #[arg(long, short)]
        yes: bool,
    },
    /// Start a VM: a window opens for each of its displays, or none with --headless
    #[command(after_help = START_HELP)]
    Start {
        name: String,
        /// Open no window for this start: `reims-ctl view NAME` shows the VM's screen
        ///
        /// Open no window for this start, for a VM used through `reims-ctl view NAME` alone, on
        /// this host or over SSH. Each of its displays offers macOS the VM's resolution at
        /// 60 Hz: no screen of this host shows the guest, so there is no screen's rate to
        /// follow. Nothing is saved: the next start without it opens the windows again.
        #[arg(long)]
        headless: bool,
        /// More QEMU arguments for this start only, as one shell-quoted string; they add to
        /// the VM's own and are not saved. Quote an argument with spaces in '...' or "...", and
        /// one with a backslash, as a Windows path has, in '...': a backslash anywhere else is
        /// refused
        #[arg(long, allow_hyphen_values = true)]
        extra_args: Option<String>,
        /// KEY=VALUE for QEMU's environment, for this start only; KEY letters, digits and _,
        /// not starting with a digit; KEY= drops the VM's own KEY for this start, as `set --env
        /// KEY=` drops it from its settings, and unsets nothing: QEMU still gets a KEY reims-ctl
        /// sets or inherits (repeatable)
        #[arg(long = "env")]
        env: Vec<String>,
        /// Boot a suspended VM fresh, which loses what was unsaved in its open apps
        #[arg(long)]
        discard_suspended: bool,
        /// Do not ask before --discard-suspended
        #[arg(long, short, requires = "discard_suspended")]
        yes: bool,
    },
    /// Save a running VM to disk as it is, its open apps with it, and end it: `reims-ctl start`
    /// brings it back where it was
    ///
    /// Bring it back before you update this computer's graphics driver or its system: after an
    /// update it can only be booted fresh, and what was unsaved in its open apps is lost. Ctrl-C
    /// while it saves gives the save up, and the VM runs on.
    Suspend { name: String },
    /// Shut a VM down; if the guest has not shut down when the timeout ends, power it off
    #[command(after_help = STOP_HELP)]
    Stop {
        name: String,
        /// Power off at once
        #[arg(long)]
        force: bool,
        /// Never power the VM off: where macOS has not shut down when the timeout ends, fail and
        /// leave the VM as it is
        #[arg(long, conflicts_with = "force")]
        no_power_off: bool,
        /// Seconds to wait for the guest before powering it off; 0 for no limit, waiting until
        /// the guest shuts down (the VM's own setting by default)
        #[arg(long)]
        timeout: Option<u64>,
    },
    /// Resume a paused VM: one QEMU paused because this host's disk is full, once there is room
    /// on it again, or one whose suspend was cut off. Its guest carries on from where it stopped
    Resume { name: String },
    /// Show which of a running x86-64 VM's displays are plugged in, and plug one in or out
    ///
    /// Show which of a running x86-64 VM's four displays are plugged in, and plug one in or
    /// out while it runs, as a monitor's cable would: macOS sees the display arrive or go, and
    /// its window opens or closes. A plug waits for macOS to be up with reims-vgpu's drivers:
    /// before that it says why and plugs nothing. Display 0 stays plugged in. Nothing is saved:
    /// the next start plugs in the VM's own count of displays (`reims-ctl set NAME --displays N`).
    Displays {
        name: String,
        /// Plug this display in, 1 to 3 (repeatable)
        #[arg(long, value_name = "N")]
        connect: Vec<u32>,
        /// Unplug this display, 1 to 3 (repeatable)
        #[arg(long, value_name = "N")]
        disconnect: Vec<u32>,
    },
    /// Show a VM's settings and state
    Show { name: String },
    /// Change a VM's settings (they apply at its next start)
    Set(Box<SetArgs>),
    /// Show a running VM's screen in this terminal, and use its keyboard and mouse from here
    #[command(after_help = VIEW_HELP)]
    View {
        name: String,
        /// The most frames a second
        #[arg(long, default_value_t = 15)]
        fps: u32,
        /// How to draw the screen (by default, the best the terminal answers it can show)
        #[arg(long, value_enum)]
        protocol: Option<view::Protocol>,
    },
    /// Save what a running VM's screen shows as a PNG file
    ///
    /// Save what a running VM's screen shows as a PNG file, display 0 by default. It works on a
    /// VM started headless too. With reims-vgpu's graphics, the picture has no mouse pointer.
    Screenshot {
        name: String,
        /// The display to save, 0 to 3
        #[arg(long, value_name = "N", default_value_t = 0,
              value_parser = clap::value_parser!(u32).range(..i64::from(vm::DISPLAYS_MAX)))]
        display: u32,
        /// Write it to this file, replacing it, instead of one in the Downloads folder
        #[arg(long, short, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Only this part of the display, in its pixels
        #[arg(long, value_name = "X,Y,WIDTH,HEIGHT", value_parser = area)]
        area: Option<Area>,
        /// At most this many pixels across; the picture keeps its shape and is never enlarged
        #[arg(long, value_name = "WIDTH", value_parser = clap::value_parser!(u32).range(1..))]
        max_width: Option<u32>,
        /// At most this many pixels down
        #[arg(long, value_name = "HEIGHT", value_parser = clap::value_parser!(u32).range(1..))]
        max_height: Option<u32>,
    },
    /// Click a spot of a running VM's screen
    #[command(after_help = HANDS_HELP)]
    Click {
        name: String,
        /// Pixels across
        x: u32,
        /// Pixels down
        y: u32,
        #[arg(long, value_enum, default_value_t)]
        button: Button,
        /// 2 for a double click, 3 for a triple one
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=3))]
        count: u32,
        #[command(flatten)]
        held: Held,
        #[command(flatten)]
        of: OfPicture,
    },
    /// Move a running VM's mouse pointer to a spot of its screen
    #[command(after_help = HANDS_HELP)]
    Move {
        name: String,
        /// Pixels across
        x: u32,
        /// Pixels down
        y: u32,
        #[command(flatten)]
        of: OfPicture,
    },
    /// Drag the mouse across a running VM's screen, from the first point through the others
    #[command(after_help = HANDS_HELP)]
    Drag {
        name: String,
        /// The points, in pixels across and down
        #[arg(value_name = "X,Y", num_args = 2.., required = true, value_parser = point)]
        path: Vec<(u32, u32)>,
        /// How long it takes, up to 10 s
        #[arg(long, value_name = "SECONDS", default_value = "0.5", value_parser = up_to_longest)]
        seconds: Duration,
        #[arg(long, value_enum, default_value_t)]
        button: Button,
        #[command(flatten)]
        held: Held,
        #[command(flatten)]
        of: OfPicture,
    },
    /// Turn the mouse wheel at a spot of a running VM's screen
    ///
    /// Turn the mouse wheel at a spot of a running VM's screen. It goes the other way where the VM's
    /// user turned macOS's natural scrolling off.
    #[command(after_help = HANDS_HELP)]
    Scroll {
        name: String,
        /// Pixels across
        x: u32,
        /// Pixels down
        y: u32,
        /// Wheel steps towards the end of the page; less than 0 towards its start
        #[arg(long, value_name = "STEPS", allow_negative_numbers = true,
              value_parser = clap::value_parser!(i32).range(-100..=100))]
        down: i32,
        #[command(flatten)]
        held: Held,
        #[command(flatten)]
        of: OfPicture,
    },
    /// Type text into a running VM, where its keyboard's focus is
    ///
    /// Type text into a running VM, where its keyboard's focus is; a line's end presses Return.
    /// It is typed as a US keyboard's keys, so where macOS has another keyboard layout some
    /// characters come out different: choose U.S. or ABC in macOS's input menu first. What those
    /// layouts have on Option is typed too, such as é, ß and €. Text with a character they don't
    /// have, such as ő, is not typed.
    Type {
        name: String,
        /// The text; read from stdin where it is left out, which keeps a password out of the
        /// shell's history
        text: Option<String>,
    },
    /// Press a key or a shortcut on a running VM's keyboard, such as return, cmd+c or cmd+shift+4
    ///
    /// Press keys on a running VM's keyboard, one after another: each a character or a name
    /// (return, tab, space, backspace, forward_delete, escape, left, right, up, down, home, end,
    /// page_up, page_down, f1 to f12), with cmd, opt, ctrl and shift before it, joined with +.
    Key {
        name: String,
        #[arg(required = true, value_name = "KEY")]
        keys: Vec<Chord>,
        /// How long each is held down, up to 10 s
        #[arg(long, value_name = "SECONDS", default_value = "0", value_parser = up_to_longest)]
        seconds: Duration,
    },
    /// Wait until a running VM's screen changes, or stands still for a second
    ///
    /// Wait until a running VM's screen changes, or stands still for a second. It ends with an
    /// error where that doesn't come in time. A change of less than a thousandth of the picture, as
    /// a clock's or a blinking caret's, doesn't count.
    Wait {
        name: String,
        #[arg(value_enum)]
        until: screen::Until,
        /// Which of the VM's displays, from 0
        #[arg(long, value_name = "N", default_value_t = 0,
              value_parser = clap::value_parser!(u32).range(..i64::from(vm::DISPLAYS_MAX)))]
        display: u32,
        /// Only this part of the display, in its pixels
        #[arg(long, value_name = "X,Y,WIDTH,HEIGHT", value_parser = area)]
        area: Option<Area>,
        /// The longest to wait, up to 120 s
        #[arg(long, value_name = "SECONDS", default_value = "10", value_parser = up_to_a_wait)]
        seconds: Duration,
    },
    /// Find a piece of an earlier picture on a running VM's screen, or wait for it
    ///
    /// Find a button, an icon or a word on a running VM's screen, wherever it is, by a picture of
    /// it, and wait for it where it isn't there. It prints where its middle is, as click takes it;
    /// one line for each where there are several, the one most like it first. It compares pixels,
    /// so the piece has to look as it does in the picture, at its size. It ends with an error where
    /// it doesn't come in time.
    Find {
        name: String,
        /// A PNG of the piece alone, as screenshot --area saves one
        piece: PathBuf,
        /// Which of the VM's displays, from 0
        #[arg(long, value_name = "N", default_value_t = 0,
              value_parser = clap::value_parser!(u32).range(..i64::from(vm::DISPLAYS_MAX)))]
        display: u32,
        /// The longest to wait for it, up to 120 s
        #[arg(long, value_name = "SECONDS", default_value = "10", value_parser = up_to_a_wait)]
        seconds: Duration,
    },
    /// Give a running VM copies of files, on a read-only disc
    ///
    /// Give a running VM copies of files. macOS shows them on a disc named Files, in Finder and at
    /// /Volumes/Files, which can only be read; nothing is installed in it. It takes files, not
    /// folders, each smaller than 4 GiB. Eject the disc in macOS before you send again.
    Send {
        name: String,
        #[arg(required = true, value_name = "FILE")]
        files: Vec<PathBuf>,
    },
    /// Save files of a running VM on this computer, from a disk it gives macOS
    ///
    /// Save files of a running VM on this computer. The first time, the VM gets an empty disk named
    /// OUTBOX, in Finder and at /Volumes/OUTBOX, for up to 4 GB; nothing is installed in it. Copy
    /// files and folders to it in macOS, eject it there, and run the command again: it saves them
    /// in FOLDER. It replaces nothing: a name that is there already is refused.
    Receive {
        name: String,
        #[arg(value_name = "FOLDER")]
        to: PathBuf,
    },
    /// Record a running VM's screen, without sound, as an animated PNG, which browsers play
    ///
    /// Record a running VM's screen as an animated PNG, which browsers and most picture viewers
    /// play. It has no sound and doesn't show the mouse pointer. Ctrl-C ends it early and keeps it.
    Record {
        name: String,
        /// The display to record, 0 to 3
        #[arg(long, value_name = "N", default_value_t = 0,
              value_parser = clap::value_parser!(u32).range(..i64::from(vm::DISPLAYS_MAX)))]
        display: u32,
        /// Write it to this file, replacing it, instead of one in the Downloads folder
        #[arg(long, short, value_name = "FILE")]
        output: Option<PathBuf>,
        /// How long, up to 60 s
        #[arg(long, value_name = "SECONDS", default_value = "10", value_parser = up_to_a_film)]
        seconds: Duration,
        /// Pictures a second, up to 10
        #[arg(long, value_name = "N", default_value_t = film::FPS,
              value_parser = clap::value_parser!(u32).range(1..=i64::from(film::MOST_FPS)))]
        fps: u32,
        /// At most this many pixels across
        #[arg(long, value_name = "WIDTH", default_value_t = film::WIDTH,
              value_parser = clap::value_parser!(u32).range(1..))]
        max_width: u32,
    },
    /// Let an AI client see and work the VMs' screens, over the Model Context Protocol on stdin
    /// and stdout
    ///
    /// Let an AI client see the VMs' screens, work their mouse and keyboard, and start and stop
    /// them. The client runs this command itself and speaks the Model Context Protocol on its
    /// stdin and stdout: docs/mcp-server.md says how to set one up. The client can do in a VM
    /// what a person at its screen can. It can't change a VM's settings or delete one.
    McpServer {
        /// The VMs the client may see; all of them where none is named
        names: Vec<String>,
    },
    /// Print a script that starts a VM as reims-ctl start does, a shell script, and on Windows a
    /// command file, to save with -o NAME.cmd and run: it has reims-ctl ready the
    /// VM first, as a start does (its OpenCore image's drivers, its logs), then runs the QEMU
    /// command start runs, its output going to the VM's logs/qemu.log. Where the command start
    /// runs has changed since the script was printed, as after a change of the VM's settings,
    /// the script is not run and says so; your own edits to its QEMU command are never judged.
    /// It first writes the files that command reads and only a start would make: the graphics
    /// option ROM, and an arm64 VM's boot bundle and trimmed auxiliary storage
    Command {
        name: String,
        /// Write it to this file (executable) instead
        #[arg(long, short)]
        output: Option<PathBuf>,
        /// More QEMU arguments for this command only, as one shell-quoted string; they add to
        /// the VM's own and are not saved. Quote an argument with spaces in '...' or "...", and
        /// one with a backslash, as a Windows path has, in '...': a backslash anywhere else is
        /// refused
        #[arg(long, allow_hyphen_values = true)]
        extra_args: Option<String>,
        /// KEY=VALUE for QEMU's environment, for this command only; KEY letters, digits and _,
        /// not starting with a digit; KEY= drops the VM's own KEY from this command, as `set
        /// --env KEY=` drops it from its settings, and unsets nothing: QEMU still gets a KEY the
        /// command sets or the shell running it has (repeatable)
        #[arg(long = "env")]
        env: Vec<String>,
        /// The command of a headless start (start --headless): it opens no window, and
        /// `reims-ctl view NAME` shows the VM's screen
        #[arg(long)]
        headless: bool,
    },
    /// Give a VM an installer image for its next start; a DMG is converted to a raw
    /// image in the VM's directory
    Insert { name: String, path: PathBuf },
    /// Take the installer out of a VM; a running VM need not stop, and drops it at its next
    /// start
    Eject { name: String },
    /// Give a VM that's shut down another name; its folder keeps the old one
    Rename {
        name: String,
        /// Its new name
        new_name: String,
    },
    /// Make the disk of an x86-64 VM that's shut down larger
    #[command(after_help = resize_help())]
    Resize {
        name: String,
        /// The disk's new size, such as 256G; it can't be smaller than it is
        #[arg(value_parser = parse_size_mib)]
        size: u64,
    },
    /// Replace a VM's OpenCore image with one the installed reims-util makes, presenting
    /// the same Mac; with --sip, turn System Integrity Protection off or on, in an Apple silicon
    /// VM too
    #[command(name = "update-opencore", after_help = UPDATE_OPENCORE_HELP)]
    UpdateOpencore {
        name: String,
        /// OpenCore's boot picker at each start, to pick Recovery or another disk (default: as
        /// the old image has it)
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        boot_selection: Option<bool>,
        /// macOS's System Integrity Protection, on or off (default: as the old image has it, on in
        /// a new VM)
        #[arg(long, value_enum)]
        sip: Option<OnOff>,
    },
    /// List the GPUs a VM can be given (Linux and Windows)
    Gpus,
    /// List the webcams a VM can be given (Linux and Windows)
    #[command(after_help = WEBCAMS_HELP)]
    Webcams,
    /// List this host's USB devices, and give a VM some or take them back (Linux and Windows)
    #[command(after_help = usb_help())]
    Usb {
        /// The VM whose devices to show or change (without one, this host's devices)
        name: Option<String>,
        /// Give the VM this device (repeatable)
        #[arg(long, value_name = "DEVICE")]
        add: Vec<String>,
        /// Take this device back from the VM (repeatable)
        #[arg(long, value_name = "DEVICE")]
        remove: Vec<String>,
        /// Do not ask before a drive is taken back from a running VM
        #[arg(long, short, requires = "remove")]
        yes: bool,
    },
    /// Show, install or remove the services that share this host's Bluetooth with VMs, and give
    /// them AirDrop (Linux)
    ///
    /// Show, install or remove the service that shares this host's Bluetooth with the VMs that
    /// have --wireless on, while this host goes on using it, and the one that gives them AirDrop
    /// where this host's Wi-Fi card can do it. An install or a removal asks for sudo, and an
    /// install says first what it installs.
    #[command(name = "bluetooth-sharing")]
    BluetoothSharing {
        /// What to do; how the service stands without it
        #[arg(value_enum)]
        action: Option<SharingAction>,
    },
    /// Show, set up or remove Bridge, a VM's own address on your network (Linux, with a cable)
    ///
    /// Show, set up or remove Bridge: what the VMs with --network bridged need of this host: QEMU's bridge
    /// helper, and a bridge on this host's wired network card, which NetworkManager makes where
    /// there is none. Both ask for sudo and say first what they change. This host keeps its address,
    /// and NetworkManager undoes the change by itself unless you say that the network still works.
    Bridge {
        /// What to do; how it stands without it
        #[arg(value_enum)]
        action: Option<BridgeAction>,
        /// With install, a bridge this host has already, with its network card on it (default: the
        /// one it is on its network with)
        #[arg(value_name = "BRIDGE")]
        name: Option<String>,
    },
    /// List this host's disks, and give a VM whole ones or take them back (Linux)
    #[command(after_help = DISKS_HELP)]
    Disks {
        /// The VM whose disks to show or change (without one, this host's disks)
        name: Option<String>,
        /// Give the VM this disk (repeatable)
        #[arg(long, value_name = "DISK")]
        add: Vec<String>,
        /// Take this disk back from the VM (repeatable)
        #[arg(long, value_name = "DISK")]
        remove: Vec<String>,
    },
    /// Keep a VM's disks, firmware variables and settings under a name, and go back to them
    /// later
    #[command(after_help = SNAPSHOT_HELP)]
    Snapshot {
        #[command(subcommand)]
        action: SnapshotCmd,
    },
    /// Upgrade the macOS of an Apple silicon VM that's shut down, keeping its files, apps, users
    /// and settings
    ///
    /// Upgrade the macOS of an Apple silicon VM that's shut down, keeping its files, apps, users
    /// and settings. The VM is kept as it was in a snapshot, to go back to. macOS can't do this
    /// itself in such a VM; an x86-64 VM's macOS updates itself, in System Settings. Without a VM,
    /// this is `reims-ctl update`, which updates reims-ctl.
    #[command(after_help = UPGRADE_HELP)]
    Upgrade {
        /// The VM; without one, reims-ctl itself is updated
        name: Option<String>,
        /// The macOS to upgrade to: `latest`, a version or build, or an IPSW's path
        #[arg(
            long,
            default_value = "latest",
            value_name = "MACOS",
            requires = "name"
        )]
        ipsw: String,
        /// Do not ask
        #[arg(long, short, requires = "name")]
        yes: bool,
        /// Without a VM, `reims-ctl update`'s --channel
        #[arg(long, value_enum, hide = true, conflicts_with = "name")]
        channel: Option<update::Channel>,
    },
    /// List what's downloaded for new VMs (macOS installers and IPSWs) and the space each
    /// takes, or delete one
    Downloads {
        #[command(subcommand)]
        action: Option<DownloadsCmd>,
    },
    /// Print the end of a VM's QEMU log, or its serial console's
    Logs {
        name: String,
        /// Lines to print
        #[arg(long, short = 'n', default_value_t = 40)]
        lines: usize,
        /// The serial console's log instead
        #[arg(long)]
        serial: bool,
    },
    /// Zip a VM's logs, settings and the host's details into Downloads, for a bug report
    #[command(after_help = report_help())]
    Report { name: String },
    /// Update reims-ctl and its QEMU: to the newest release, or from the checkout they were built
    /// from
    #[command(after_help = update_help())]
    Update {
        /// Switch to this channel first; later updates stay on it
        #[arg(long, value_enum)]
        channel: Option<update::Channel>,
    },
    /// Check the host and the install
    Doctor,
    /// List the host sound devices a VM's microphone or speaker can be pinned to
    /// (set VM --audio-input/--audio-output). Pinning needs a Linux host with PipeWire,
    /// PulseAudio or ALSA; on macOS and Windows a stream always uses the system default
    #[command(name = "audio-devices")]
    AudioDevices,
    /// The interactive interface (what reims-ctl runs with no command)
    Tui,
    #[command(name = "__vulkan-probe", hide = true)]
    VulkanProbe,
    /// What a script of `reims-ctl command` runs before its QEMU: a start's readying of the VM,
    /// and the head of its QEMU log, with the script's command
    #[command(name = "__prepare-start", hide = true)]
    PrepareStart {
        name: String,
        /// As a headless start (start --headless)
        #[arg(long)]
        headless: bool,
        /// What the script was written from: the form of the command start ran then, and the
        /// VM's settings
        #[arg(long)]
        written_from: String,
        /// The --extra-args the script was written with
        #[arg(long, allow_hyphen_values = true)]
        extra_args: Option<String>,
        /// The --env the script was written with (repeatable)
        #[arg(long = "env")]
        env: Vec<String>,
        /// KEY=VALUE the script sets in QEMU's environment (repeatable)
        #[arg(long)]
        set: Vec<String>,
        /// A variable the script removes from QEMU's environment (repeatable)
        #[arg(long)]
        unset: Vec<String>,
        /// The script's QEMU command, after --: its program, then its arguments
        #[arg(last = true, required = true)]
        command: Vec<String>,
    },
    /// What a start runs beside a VM's QEMU, the process PID, to have the person asked before a
    /// log-out or a shutdown while macOS runs, and to shut macOS down before the session ends
    #[cfg(target_os = "linux")]
    #[command(name = "__shutdown-lock", hide = true)]
    ShutdownLock { name: String, pid: i32 },
    /// What an update of a prebuilt release runs of the new reims-ctl: downloads the Ambrosia it
    /// boots arm64 VMs on, where there is such a VM, and renews a Bluetooth sharing or AirDrop
    /// service that is older than it
    #[command(name = "__fetch-ambrosia", hide = true)]
    FetchAmbrosia,
    #[command(name = "__record-install", hide = true)]
    RecordInstall {
        #[arg(long)]
        repo: PathBuf,
        /// The QEMU build installed.
        #[arg(long)]
        qemu: Option<PathBuf>,
        #[arg(long, default_value = "")]
        commit: String,
        /// The bash that ran the install, which `update` runs it in again: on Windows, MSYS2's.
        #[arg(long)]
        shell: Option<PathBuf>,
    },
}

/// What an option turns on or off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum OnOff {
    On,
    Off,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum BridgeAction {
    /// Set it up, or set it up again on another bridge
    Install,
    /// Take it out again
    Remove,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum SharingAction {
    /// Install it, or renew it after an update
    Install,
    /// Take it out again
    Remove,
}

const START_HELP: &str = "\
With --headless, no window opens, and reims-ctl view NAME shows the VM's screen in a terminal; \
reims-ctl show, reims-ctl list and the VM's pane in reims-ctl say it runs headless until it \
stops.

An arm64 VM's first start runs its first boot, in which macOS makes its Data volume and then \
resets the VM. The start waits for that reset, finishes the VM and starts it again on its own. \
Where the start ends first (Ctrl-C, a closed terminal, a stop), the VM's next start finishes it.

On Linux, the VM's QEMU runs in a systemd user unit of its own, reims-ctl-NAME.scope, so it gets \
a share of the CPU of its own beside other work, a build in the terminal that started it among \
it; systemctl --user status reims-ctl-NAME.scope shows it. Where no systemd user manager \
answers, or from an SSH login whose manager does not linger (loginctl enable-linger), QEMU runs \
as part of the terminal's work instead, and the start warns so.

Where a VM's last boot ran reims-vgpu's macOS drivers of another build than this reims-ctl's, or \
an older build's Metal bundle, so macOS drew its desktop without Metal, the start says so with \
what to do, and so do reims-ctl show and the VM's pane in reims-ctl.

An x86-64 VM's macOS sees this host's processor: sysctl machdep.cpu.brand_string reads its name \
as the host gives it, and About This Mac shows the Intel family Apple has a name for: Core i3, \
i5, i7 or i9 by the host's own (a Core Ultra 7 or a Ryzen 7 shows as Core i7), and Xeon for a \
Xeon, Threadripper or EPYC. The start writes it into the VM's OpenCore image where the image \
holds another, as after the VM moves to another host; a processor of no such family keeps \
OpenCore's own pick. About This Mac counts the VM's CPUs rounded up to a power of two, so 5 CPUs \
show as 8 cores and 10 as 16, and says Unknown where Apple has no name for that many in the \
family: Core i5 and i7 are named at 2 to 8 CPUs, Core i9 at 5 to 8, Core i3 at 2 to 4, and a Xeon \
at 1 to 8. A VM of 9 to 16 CPUs shows as a 16-Core Intel Xeon W on every host, the one family \
Apple named with 16 cores, and one of more says Unknown. Where a VM has more CPUs than this host \
has cores, and each core runs two threads, two of its CPUs count as one core: 16 CPUs on 8 such \
cores show as 8.";

/// The status `reims-ctl stop` exits with where it powered the VM off though no `--force` asked for
/// that: a script tells it from macOS's own shutdown, 0, and from a stop that failed, 1 (clap's
/// own is 2).
const POWERED_OFF: i32 = 3;

/// The status a stop that left its VM `off` exits with.
fn stop_status(off: runtime::Off, force: bool) -> i32 {
    match off {
        runtime::Off::Cut if !force => POWERED_OFF,
        _ => 0,
    }
}

const STOP_HELP: &str = "\
Stop presses Control-Option-Command-Power on the guest's keyboard at once, which quits macOS's \
apps and shuts it down, asking about unsaved documents. Where the guest still runs a third of the \
timeout in, stop presses the VM's power button and asks macOS to shut down through reims-vgpu's \
drivers, which run macOS's own shutdown -h now: that shuts down a guest that ignores the keys and \
the button, as Setup Assistant does. At the timeout stop powers the VM off. With no timeout it \
asks nothing of the drivers, and waits for the guest; where the guest stands still, as on a full \
disk, it powers nothing off and says why. A VM that this computer's hypervisor could not go on with \
can't run on, so stop powers it off at once, whatever the timeout.

With --no-power-off stop asks macOS the same way and for as long, but never powers the VM off: \
where macOS has not shut down when the timeout ends, or restarts or stands still, stop says so, \
exits with 1 and leaves the VM as it is. So it does at once with a VM that is being suspended, and \
an arm64 VM in its first boot. The drivers' shutdown a third of the timeout in skips macOS's \
questions about unsaved documents here too; --timeout 0 never asks for it.

Stop exits with 0 once macOS has shut down, and with 3 where it powered the VM off instead, unless \
--force asked for that.

A VM that is being suspended turns off by itself once it is saved, and stop waits for that. \
--force gives the save up and turns the VM off at once.

The drivers add a background item that runs shutdown. On macOS 26, System Settings lists it \
under General, Login Items & Extensions, App Background Activity, as shutdown, an item from an \
unidentified developer, and it may be turned off there, which asks for an administrator's \
password; a stop then shuts the guest down by the keys and the button alone. The item works \
from the boot after the drivers add it, so a fresh install's first Setup Assistant, and the \
first boot on drivers that add it, still end in the power-off. arm64 VMs get the keys and the \
button alone: an arm64 VM's Setup Assistant comes in the boot that would add the item.";

const VIEW_HELP: &str = "\
For a VM started headless (reims-ctl start NAME --headless) or on a host with no screen, to \
set macOS up before it has screen sharing or remote login, and to use it. The screen is drawn \
with the terminal's graphics (kitty's, iTerm2's or sixel; half-block characters where it has \
none), over SSH as well, and the terminal's keys, mouse and pasted text go to the guest as a US \
keyboard's and a tablet's. On a VM with several displays it shows the first.

Ctrl-] disconnects; the VM keeps running. Alt+key is Cmd+key. The Cmd, Opt, Ctrl and Shift \
buttons on the top row hold that key for the next key or click.";

/// What `reims-ctl click --help` and its like end with.
const HANDS_HELP: &str = "\
The spot is in the pixels of the display, as reims-ctl screenshot saves them, or of a smaller \
picture of the whole display whose size --size gives. A person at the VM's window has the same \
mouse.";

/// The modifiers held during an action of the mouse.
#[derive(clap::Args)]
pub struct Held {
    /// Hold these meanwhile: cmd, opt, ctrl, shift, joined with +
    #[arg(long, value_name = "MODIFIERS", value_parser = hands::mods)]
    hold: Option<Mods>,
}

/// What a spot's pixels are of.
#[derive(clap::Args)]
pub struct OfPicture {
    /// Which of the VM's displays the spot is on, from 0
    #[arg(long, value_name = "N", default_value_t = 0,
          value_parser = clap::value_parser!(u32).range(..i64::from(vm::DISPLAYS_MAX)))]
    display: u32,
    /// The size of the picture the spot is in, where it is not the display's own
    #[arg(long, value_name = "WIDTHxHEIGHT", value_parser = pixels)]
    size: Option<(u32, u32)>,
}

/// `s` as whole numbers joined with `by`.
fn numbers<const N: usize>(s: &str, by: char, form: &str) -> Result<[u32; N], String> {
    let all: Option<Vec<u32>> = s.split(by).map(|n| n.trim().parse().ok()).collect();
    all.and_then(|v| v.try_into().ok())
        .ok_or_else(|| format!("give it as {form}"))
}

fn point(s: &str) -> Result<(u32, u32), String> {
    numbers(s, ',', "X,Y").map(|[x, y]| (x, y))
}

fn pixels(s: &str) -> Result<(u32, u32), String> {
    match numbers(s, 'x', "WIDTHxHEIGHT")? {
        [0, _] | [_, 0] => Err("a picture is at least 1x1".into()),
        [w, h] => Ok((w, h)),
    }
}

fn area(s: &str) -> Result<Area, String> {
    numbers(s, ',', "X,Y,WIDTH,HEIGHT").map(|[x, y, w, h]| Area { x, y, w, h })
}

fn up_to_longest(s: &str) -> Result<Duration, String> {
    seconds(s, hands::LONGEST)
}

fn up_to_a_wait(s: &str) -> Result<Duration, String> {
    seconds(s, screen::LONGEST_WAIT)
}

fn up_to_a_film(s: &str) -> Result<Duration, String> {
    seconds(s, film::LONGEST)
}

fn seconds(s: &str, most: Duration) -> Result<Duration, String> {
    let most = most.as_secs_f64();
    match s.parse::<f64>() {
        Ok(n) if (0.0..=most).contains(&n) => Ok(Duration::from_secs_f64(n)),
        _ => Err(format!("give it in seconds, 0 to {most}")),
    }
}

/// Whether Ctrl-C asked an action to end, which then lets go of the keys and buttons it holds.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

/// Hands on the running VM `name`'s display `display`.
fn hands_on(name: &str, display: u32) -> Result<(Vm, Hands<'static>)> {
    let vm = Registry::load()?.open(name)?;
    runtime::refuse_silent(&vm)?;
    crate::os::set_at_interrupt(&INTERRUPTED);
    let hands = Hands::on(Target::of(&vm, display), &interrupted);
    Ok((vm, hands))
}

/// Hands on the display of the VM `name`, and the `spots` on it, which are in the pixels `of`
/// says.
fn pointer_at(
    name: &str,
    spots: &[(u32, u32)],
    of: &OfPicture,
) -> Result<(Hands<'static>, Vec<Spot>)> {
    let (vm, hands) = hands_on(name, of.display)?;
    let size = match of.size {
        Some(size) => size,
        None => screen::picture(&vm, of.display, &Cut::default(), &FrameDir::new()?)?.of,
    };
    let spots = spots.iter().map(|&(x, y)| Spot::of(x, y, size));
    let spots = spots.collect::<Result<_>>()?;
    screen::bring_pointer(&Target::of(&vm, of.display), name, &interrupted)?;
    Ok((hands, spots))
}

/// What `reims-ctl report --help` ends with: what the zip holds.
fn report_help() -> String {
    format!(
        "The zip holds system.txt, what this host is and the warnings the VM gets, starting with \
         the commits reims-ctl, the VM's GPU library and the install were built from, and a line \
         saying so where they differ, then what reims-ctl doctor says, the guest's macOS version \
         as the VM's disk names it, and on Linux, for a running VM, the flags its QEMU runs with that reims-ctl start would \
         not give it now and those start would add, the checksum of the VM's firmware, what the \
         PCI devices are that you gave it, and whether this computer asks a public, a private or \
         its own name server, without the address; for an arm64 VM on an x86-64 computer, what \
         runs it and what that says of this computer; \
         vulkaninfo.txt, all vulkaninfo says about this host's \
         Vulkan drivers and GPUs, below a line that says how it ended: its exit status, that it \
         was stopped after {} s, or that vulkaninfo isn't installed (on Linux and on a Mac, the \
         vulkan-tools package has it); gpu-check.txt, whether this computer's GPU and its driver \
         compute, draw, decode video and read back right, which the VM's own QEMU checks in some \
         seconds, {} s at most, on the GPU the VM uses, with a first line that names the first \
         check that is wrong, and below it which video decoder the VM takes and why not another, \
         and the GPU and the driver of each start in the VM's logs; vm.toml, the VM's settings; launch.sh, the QEMU command \
         reims-ctl start runs from those settings (the last start's own, with any --extra-args \
         and --env it was given, is at the head of logs/qemu.log); state.txt, whether the VM \
         runs and, if it does, whether reims-ctl start started it (a QEMU started otherwise, by \
         a script an older reims-ctl command wrote or by hand, writes its output elsewhere, and \
         logs/qemu.log is an earlier start's), and whether its GPU wrote what it counted so far \
         into qemu.log for the report; on a Windows host, display-resets.txt, the display driver \
         resets and GPU hangs Windows logged and the live kernel dumps it wrote around the VM's \
         last run, and the first blue screens since that run began, with their times, to set \
         beside qemu.log's; on a Linux host, \
         display-resets.txt has what the kernel said of GPU faults then, where you may read its \
         lines, without the names of your other programs; guest-panic.txt, where macOS's kernel \
         panicked in an x86-64 VM, what it said the last time; wireless.txt, why the VM has or \
         lacks Wi-Fi, Bluetooth and AirDrop; and logs/, the end of each of its logs, \
         those of the last five starts and of the first, where \
         qemu.log says which commits of reims-vgpu and metal2vulkan the VM's GPU ran on.\n\n\
         wireless.txt is there with wireless off too. Its first lines have what most often \
         decides: which macOS the VM has and whether we have a Wi-Fi driver for it, which system \
         this computer runs, the versions of reims-ctl, QEMU and the services, what \
         NetworkManager allows, the Wi-Fi card with its driver and firmware, whether the \
         computer's own Wi-Fi works, and what is missing because the VM has not been started with \
         this reims-ctl. Below are what the card and the Bluetooth adapter can do, on which \
         channel the computer is, how the Bluetooth sharing and AirDrop services stand, and the \
         last lines those and the VM wrote about wireless. On Linux there are also the card's \
         model numbers, whether it is a separate card or built in, how many devices share its \
         IOMMU group, whether the IOMMU is on and keeps the devices' interrupts apart, and \
         whether the computer is a laptop or a desktop. The file leaves out the names of networks, \
         devices and people, every address, key and serial number, and which country the Wi-Fi \
         card is set to. Making the report scans for nothing and changes nothing. If you may not \
         read this computer's journal, wireless.txt names the command that shows the services' \
         lines.\n\n\
         For a running VM the report first watches it for {} s, so keep the slow app going \
         meanwhile. qemu.log then ends with a `reims-vgpu: pacing` line about those seconds: \
         how many frames a second the display showed and how far apart, how long the GPU worked \
         on each frame and how busy it was, and how busy QEMU's threads were, in percent of one \
         CPU core: the guest's virtual CPUs (vcpu), reims-vgpu's own (ours, by what they do), \
         and the rest. If a vcpu thread is near 100% while the GPU and ours are low, the guest's \
         own CPU work is what holds the app back; if the GPU's time per frame fills the time \
         between frames, the GPU is; if one of ours is near 100%, reims-vgpu is. To see which \
         app in the guest uses its CPUs, run `top -o cpu -l 2` in the guest's Terminal while \
         it lags, and send its second sample with the zip.\n\n\
         system.txt leaves out the host name, your user ID and the displays' serial numbers, and \
         the whole report has stand-ins for your home directory, your user name in paths, and the \
         VM's MAC, Mac identity, USB and disk serials and environment values named TOKEN, \
         PASSWORD or SECRET. Its logs have stand-ins for every network and Bluetooth address too, \
         and on Linux for the names of the Wi-Fi networks and Bluetooth devices this computer \
         knows, its own name and your full one. It still names the VM and says what \
         hardware this computer has, and its logs hold whatever else was written to them, a MAC or a device the VM no longer has among it, so look through the zip before \
         posting it.",
        logs::VULKANINFO_LIMIT.as_secs(),
        logs::GPU_CHECK_LIMIT.as_secs(),
        logs::PACING_SPAN.as_secs()
    )
}

/// What `reims-ctl update --help` ends with: [`UPDATE_RELEASES`], when it builds,
/// [`UPDATE_STALE`], then [`UPDATE_MIGRATIONS`].
fn update_help() -> String {
    format!(
        "{UPDATE_RELEASES}\n\n\
         A reims-ctl built from a checkout pulls it and builds again. Where the checkout is \
         already at the latest commit of the branch it follows, and reims-ctl and its QEMU were \
         installed from that commit, update builds nothing and says so; {} in the checkout \
         builds them again anyway.\n\n\
         {UPDATE_STALE}\n\n{UPDATE_MIGRATIONS}",
        install::INSTALL_SCRIPT
    )
}

/// How a reims-ctl that built nothing updates (release.rs).
const UPDATE_RELEASES: &str = "\
A reims-ctl unpacked from a release archive downloads the newest release from GitHub, checks it \
against the release's SHA256SUMS and puts it in place, in the same directory; it never builds. On \
Reims OS, update updates the whole system, reims-ctl with it, as sudo pacman -Syu does. Both \
follow the weekly releases, or after --channel nightly the nightly ones, until --channel stable. \
An older build never replaces a newer one: after a switch back to the weekly releases, the nightly \
stays until a newer weekly is out. A VM that is running keeps its QEMU until it is turned off. \
Where another system's package installed reims-ctl, update names the command that updates that \
system and exits with 1.";

/// What a reims-ctl open since before an update refuses until it restarts
/// ([`crate::update::refuse_replaced`]).
const UPDATE_STALE: &str = "\
A reims-ctl that was already open before the update, such as the interface in another terminal, \
won't start a VM, create one or make its OpenCore image until you restart it. It still carries \
the macOS drivers of its own build, and they don't match the new QEMU. The interface offers to \
restart it for you.";

const UPDATE_MIGRATIONS: &str = "\
After an update, the new reims-ctl's first run (its restart from the interface, or the next \
command) updates the settings of the VMs an older reims-ctl made, once, with a line for each VM \
it changes. One that another reims-ctl is using then, or that is suspended, is updated at its \
next start. One that can't be updated stays as it was, and its line says why. A VM's OpenCore \
image gets the new macOS drivers at the VM's next start, presenting the same Mac, and the old \
image is kept (reims-ctl update-opencore --help). A VM whose settings name no graphics, or \
apple-gfx, Apple's paravirtualized GPU, which reims-vgpu no longer has, runs reims-vgpu's own GPU \
device.";

const UPDATE_OPENCORE_HELP: &str = "\
The new image is made for the VM's graphics. On reims-vgpu it holds the macOS drivers of \
reims-vgpu's own GPU device that this reims-ctl carries. A start makes the image again where it \
holds other builds of them, or lacks some but holds others of reims-vgpu's drivers, as one an \
older reims-ctl made does after an update of reims-ctl; an \
image with none of them, as one of your own may be, stays as it is, which reims-ctl start warns \
of: make it again here. A change of graphics with reims-ctl set or the interface's edit form makes it \
again where the VM is stopped, and a start on VMware SVGA makes one without the drivers where the \
image holds them. A start's renewal and a change of graphics keep a raw image of your own that \
loads all of the drivers, in their order, with each of their files, replacing only those files, \
so its other kexts, drivers and settings stay. An image they make new instead, raw or qcow2, is \
kept: one in the VM's directory there as opencore.old.img or opencore.old.qcow2, in place of the \
one an earlier renewal left there, and one elsewhere where it is. Another file at that name, or \
the one left there changed since, stops them, and they say to move it. This command makes a new \
image whatever the old one holds, and keeps no old one in the VM's directory. The new image \
presents the same Mac (its model, \
serial number, MLB, UUID and ROM, read from the old image's config.plist), so macOS sees no new \
machine, and the VM keeps its OVMF variables, which hold its boot entries. Its boot selection, \
OpenCore's picker, is carried over unless --boot-selection gives it; hidden, OpenCore boots \
macOS's startup disk at once. So is System Integrity Protection, unless --sip gives it: \
OpenCore sets it at each start, so csrutil in the VM's Recovery doesn't change it for good. With it \
off, macOS no longer protects its own files and processes from programs with administrator rights, \
malware among them. Whatever else was changed in the old image is not carried over. The \
VM must be stopped.

An Apple silicon (arm64) VM boots without OpenCore, and takes --sip alone, from its next start: \
the protection stays off until --sip on, though csrutil status in the VM still says enabled.";

/// `webcams --help`'s account of what `set --webcam` gives a VM.
const WEBCAMS_HELP: &str = "\
Give a VM one with: reims-ctl set NAME --webcam WEBCAM, where WEBCAM is

  off      no webcam (the default)
  default  the first in this list that is free, looked for at each start
  or one of the list: its number, its ID (046d:0825), its port (3-2.1) or a word of its name

A webcam is free where no other VM of yours has it, and no program on this host uses it. Only \
Linux says whether one does, and not for every webcam and program: one it doesn't tell of, or \
one you choose yourself, the VM takes from the program.

While the VM runs, the webcam is the guest's alone: this host's own apps don't have it until the \
VM stops or you turn it off. A webcam with a microphone brings it along, whatever the VM's audio \
settings say. A change applies at once, to a running VM too.

Tried with macOS 26 guests on Linux hosts: live pictures on x86-64 and arm64, and recording a \
video on x86-64, which fails in an app that encodes at low latency (docs/known-issues.md says \
when). Other macOS releases, Windows hosts and pulling a webcam out of a running VM have not been \
tried.

Only USB webcams are listed. How this host lets a VM have one is what reims-ctl usb --help says of \
any USB device.";

/// `usb --help`'s account of passthrough, with the udev rule the install adds.
fn usb_help() -> String {
    format!(
        "\
DEVICE is a device's number in the list, its ID (1050:0407), its port (3-2.1) or a word of its \
name; --add takes the ID of a device that isn't plugged in, too.

A device a VM has is the guest's while the VM runs: QEMU takes it from this host's drivers, and \
macOS in the guest drives it, as a Mac drives a device plugged into it. It comes back to this \
host when the VM stops, or when you take it back. While the VM runs, --add and --remove attach \
and detach it at once; either way the VM keeps it for its next start. Eject a drive in macOS before \
you take it back from a running VM: --remove asks first, unless you add --yes.

An x86-64 VM takes up to {x86} devices, and an arm64 VM up to {arm}. An x86-64 VM given any \
device starts with room for at least {free} more, so you can add them while it runs; one you add \
when there's no room left joins the guest at the VM's next start, which makes room again.

A device is known by its vendor and product IDs, so the VM has it in any port. Where this host \
has two devices with the same IDs, the one you give is known by its port too, and the VM has it \
only in that port. A device that isn't plugged in joins the guest when it is, and one unplugged \
comes back when it is plugged in again. Another one with its IDs that this host has isn't taken in \
its place.

On Windows, QEMU opens a device through UsbDk where UsbDk is installed, and otherwise only one \
whose Windows driver is WinUSB, libusbK or libusb0, which Zadig can give it.

On Linux, QEMU opens the device's file in /dev/bus/usb, which only root may write unless a udev rule \
says otherwise. The one in {file} gives USB devices other than hubs to the kvm group and to the \
user at this host's screen. Where it's missing and you can't open a device, reims-ctl usb offers to \
add the file with sudo; scripts/install-ctl.sh does too where you install from a checkout:

  {rule}

Over SSH, without a session at the screen, you need to be in the kvm group ({join}, then log \
in again).

On Linux, usbmuxd takes an iPhone or iPad as it's plugged in, and the guest can't use one usbmuxd \
holds. The file's second line keeps usbmuxd off one while a VM given it runs; plug it in again \
where usbmuxd took it before the VM started. This host's own tools for it don't see it then, \
until you plug it in again after the VM stops:

  {hold}

To take the rules back, delete the file ({remove}); in a checkout, scripts/install-ctl.sh \
--remove-usb-rule does.",
        x86 = crate::usb::devices_max(Profile::Q35X86_64),
        arm = crate::usb::devices_max(Profile::VmappleArm64),
        free = crate::usb::FREE_AT_START,
        file = crate::usb::UDEV_RULE_FILE,
        rule = whole(crate::usb::UDEV_RULE),
        join = whole("sudo usermod -aG kvm $USER"),
        hold = whole(crate::usb::UDEV_HOLD_RULE),
        remove = whole(&format!("sudo rm {}", crate::usb::UDEV_RULE_FILE)),
    )
}

/// `disks --help`'s account of disk passthrough.
const DISKS_HELP: &str = "\
DISK is a disk's number in the list, its file (/dev/sdb, or its link in /dev/disk/by-id), or a \
word of its name.

A disk a VM has is the guest's while the VM runs, a SATA disk to macOS in the guest, which reads \
and writes it as a Mac does a disk inside it. A VM keeps it for its next start: a disk given or \
taken back while the VM runs is the guest's, or this host's again, from then. An x86-64 VM \
takes up to three, or four where its own disk is on NVMe or virtio.

A disk is known by its link in /dev/disk/by-id, named from its model and serial number, so the \
VM has it in any port and after this host restarts. A disk with no link there, as behind some \
USB enclosures, can't be given. A loop device is known by its file in /dev, which may lead to \
another one after this host restarts.

A disk this host uses can't be given, since a guest writing it would destroy it: one that is \
mounted, or has a partition mounted (this host's system disk among them), swap, or part of LVM, \
LUKS or RAID, and the disk that holds the VM's own image. A start checks again, and asks the \
kernel whether anything holds the disk.

QEMU opens the disk's file, which only root and the disk group may open, and the disk group \
may write every disk of this host. Where you can't open a disk, reims-ctl gives the udev rule \
that makes that disk alone yours, and the commands that add it.";

/// `create --help`'s examples, under a header styled as clap styles its own.
fn create_examples() -> String {
    let h = *clap::builder::Styles::default().get_header();
    format!("{h}Examples:{h:#}{}", create_examples_on(Host::current()))
}

/// `e`, followed by the examples: for a create that was not given enough to make a VM.
fn with_create_examples(e: impl std::fmt::Display) -> anyhow::Error {
    anyhow!("{e}\n\nExamples:{}", create_examples_on(Host::current()))
}

/// The examples of a create on `host`. Each guest's are headed by the hosts that make it: the
/// x86-64 guest's by `host`'s own system where it makes that guest ([`Profile::supported_on`]).
/// Their paths are in `host`'s own form: on Windows with `\` between their parts, as reims-ctl
/// prints paths there (paths.rs).
fn create_examples_on(host: Host) -> String {
    let x86 = if !Profile::supported_on(host).contains(&Profile::Q35X86_64) {
        "x86-64 Linux or Windows"
    } else if host.os == crate::host::Os::Windows {
        "Windows"
    } else {
        "Linux"
    };
    let path = |p: &str| {
        if host.os == crate::host::Os::Windows {
            p.replace('/', "\\")
        } else {
            p.to_string()
        }
    };
    format!(
        r"
  An x86-64 guest on {x86}:

    # Download macOS Tahoe from Apple, make the VM's OpenCore image and a new
    # 128G disk, and start it: the installer boots into macOS Recovery. Once
    # macOS is installed, reims-ctl eject mac takes the installer out at the
    # VM's next start, so the VM can keep running
    reims-ctl create mac --macos tahoe --start

    # One exact release, which installs with no network (13 to 20 GB); the VM has none
    # until reims-ctl eject mac, so its installer downloads no update as it installs
    reims-ctl create mac --macos 26.6.2 --offline --start

    # Forward a guest service to this host's network: the guest's file sharing
    # answers on every interface of this host, at the forwarded port
    reims-ctl create mac --forward tcp:0.0.0.0:1445-:445

    # An installer of your own, such as a recovery image (BaseSystem.dmg)
    reims-ctl create mac --installer {installer}

    # A disk that already has macOS installed (copied; see --disk-mode): the
    # new OpenCore image presents the Mac of the one beside it, opencore.qcow2,
    # as a VM's directory holds them, so macOS sees no new Mac. A copy of the
    # disk of a VM reims-ctl has is a Mac of its own, as it runs beside it
    reims-ctl create mac --disk {old_disk}

    # Or with the OpenCore image it booted from, copied, which keeps its Mac too
    reims-ctl create mac --disk {disk} --opencore {opencore}

  An arm64 guest on an arm64 Mac, arm64 Linux, or x86-64 Linux or Windows:

    # Download the newest supported macOS's IPSW from Apple (about 25 GB, kept for the next
    # VM; a stopped download continues), restore it onto a new 128G disk, with tickets Apple
    # signs for the VM, and start it. On x86-64 Linux and Windows it runs on Rootstock
    # where your QEMU has it and it runs on your computer (reims-ctl doctor says) and
    # with this macOS. Elsewhere on x86-64 it runs emulated (QEMU's TCG), far slower
    reims-ctl create mac --ipsw latest --start

    # An earlier macOS, downloaded the same way, by its version, or by its first number for
    # the newest of it (--ipsw 15): {earlier}
    reims-ctl create mac --ipsw 15.6.1

    # An IPSW of your own, read where it is, of a macOS from 14 that Apple still lets be
    # installed; one that would show no picture yet is refused, naming one to take. The VM's first
    # start runs its first boot, which makes macOS's Data volume and resets the VM, then finishes
    # it and starts it again on its own
    reims-ctl create mac --ipsw {ipsw}

    # A VM made in UTM with Apple's Virtualization framework: its disk is copied, at once where
    # the file system makes clones, and UTM's own stays as it is
    reims-ctl create mac --disk {utm}",
        installer = path("~/Downloads/BaseSystem.dmg"),
        old_disk = path("~/vms/old/disk.qcow2"),
        disk = path("~/vms/mac.qcow2"),
        opencore = path("~/vms/OpenCore.qcow2"),
        ipsw = path("~/Downloads/UniversalMac_14.5_23F79_Restore.ipsw"),
        utm = path("~/VMs/Mac.utm"),
        earlier = reims_restore::catalog::sentence_list(
            &reims_restore::releases::RELEASES
                .iter()
                .map(|r| r.version.to_string())
                .collect::<Vec<_>>()
        ),
    )
}

#[derive(Subcommand)]
pub enum SnapshotCmd {
    /// List a VM's snapshots: when each was taken, and the space it takes
    List { name: String },
    /// Take a snapshot of a VM that's shut down, or of one that runs, with what's open in it
    Take {
        name: String,
        /// The snapshot's name (by default, the date and time it's taken)
        snapshot: Option<String>,
    },
    /// Put a VM that's shut down back the way it was in a snapshot; everything since is lost
    Restore {
        name: String,
        snapshot: String,
        /// Do not ask
        #[arg(long, short)]
        yes: bool,
    },
    /// Put a VM back to a snapshot taken as it ran, and go on from there, with what was open then
    ///
    /// Put a VM back to a snapshot that was taken as it ran, and start it: it goes on from there,
    /// with what was open then. What it is now is kept first, in a snapshot of its own, which the
    /// answer names, so nothing is lost. If that can't be kept, nothing is put back.
    GoBack { name: String, snapshot: String },
    /// Give a snapshot another name
    Rename {
        name: String,
        snapshot: String,
        new_name: String,
    },
    /// Delete a snapshot, freeing the space it takes
    Delete {
        name: String,
        snapshot: String,
        /// Do not ask
        #[arg(long, short)]
        yes: bool,
    },
}

/// What `reims-ctl upgrade --help` ends with.
const UPGRADE_HELP: &str = "\
Shut macOS down inside the VM first. FileVault has to be off, and macOS's own snapshots of its \
disk, as Time Machine makes them, deleted: the upgrade says so where they are in its way, before \
it downloads anything. A macOS 14 VM can't be upgraded yet. The upgrade downloads the new \
macOS from Apple, about 25 GB.

Until the last step the VM is only read, so an upgrade that fails or is stopped leaves it as it \
was. After it, `reims-ctl snapshot list NAME` shows the VM as it was, \"before macOS 27.3.1\", \
and `reims-ctl snapshot restore` goes back to it.";

/// What `reims-ctl resize --help` ends with.
fn resize_help() -> String {
    format!(
        "The disk takes more of this computer's space only as macOS writes to it. macOS goes on \
         using the old size until you run these in one window of its Terminal, one at a time:\
         \n{}\n\nA snapshot keeps the size the disk had: restoring one from before brings the old \
         size back.",
        crate::resize::IN_MACOS
    )
}

/// What `reims-ctl snapshot --help` ends with.
const SNAPSHOT_HELP: &str = "\
A snapshot keeps everything a VM has on disk at one moment: its disks, its firmware's \
variables (where its boot entries live) and its settings. Take one with the VM shut down, or as \
it runs: then it keeps the VM's memory too, with every open app.

A VM that runs stands still while its snapshot is taken, until its memory is on the disk, and the \
snapshot takes up to the VM's memory in space, and 2 GB. reims-ctl snapshot go-back brings such \
a VM back to it, with what was open then, and keeps what it is now as another snapshot first, \
until you go back again. \
This works where reims-ctl suspend does, and the VM comes back only on the GPU and graphics \
driver it ran on. Elsewhere, shut the VM down before you take a snapshot.

Taking one is instant. A qcow2 disk keeps the snapshot inside itself, and only what changes \
after it takes new space. A raw disk, which every arm64 VM has, is cloned instead, which is \
instant too on APFS, btrfs, XFS and ReFS. On a file system that can't clone, such as ext4 or \
NTFS, the disk's data is copied in full: reims-ctl checks there's room first and tells you how \
much it copies before it starts. Ctrl-C stops a take or restore and leaves the VM as it was.

Restoring puts the VM back exactly as it was in the snapshot, except for its installer, which \
stays as it is now. Whatever changed since is lost, so take another snapshot first if you want \
to keep it. The snapshot stays, so you can go back to it again, and so do the others. If a \
restore is cut off part way, by a power cut say, the VM won't start and the other snapshot \
commands wait until you run that same restore again, which finishes it.

A disk used in place from outside the VM's directory, and a whole disk of this host's, aren't \
in snapshots; taking one names them, and so does reims-ctl snapshot list NAME. Deleting a VM \
deletes its snapshots too.

Examples:
  reims-ctl snapshot take mac \"before the update\"
  reims-ctl snapshot go-back mac \"before the update\"
  reims-ctl snapshot list mac
  reims-ctl snapshot restore mac \"before the update\"";

/// A VM of this host's, as a snapshot of it as it runs has it suspended and started.
struct Here<'a> {
    vm: &'a Vm,
    host: Host,
}

impl crate::snapshot::checkpoint::Guest for Here<'_> {
    fn runs(&self) -> bool {
        runtime::pid(self.vm).is_some()
    }

    fn refuse(&self) -> Result<()> {
        crate::suspend::supported(self.vm, self.host)?;
        crate::suspend::fits(self.vm)
    }

    fn could_keep(&self, kept: &[PathBuf]) -> Result<()> {
        let args = crate::suspend::arguments(self.vm)?;
        crate::suspend::could_keep(self.vm, &args, kept)
    }

    fn free(&self) -> Result<u64> {
        reims_restore::pipeline::free_space(&self.vm.dir)
    }

    fn suspend(&mut self, progress: &mut dyn FnMut(&str)) -> Result<()> {
        let cancel = crate::suspend::cancel_flag();
        crate::suspend::suspend(self.vm, self.host, progress, cancel).map(drop)
    }

    fn suspend_while(
        &mut self,
        progress: &mut dyn FnMut(&str),
        meanwhile: &mut crate::suspend::Meanwhile<'_>,
    ) -> Result<bool> {
        let cancel = crate::suspend::cancel_flag();
        crate::suspend::suspend_while(self.vm, self.host, progress, cancel, meanwhile)
    }

    fn let_go(&mut self, s: &crate::snapshot::Snapshot) -> Result<()> {
        crate::snapshot::let_go(self.vm, s)
    }

    fn start(&mut self) -> Result<()> {
        // The settings may be the snapshot's by now.
        let mut vm = Vm::load(&self.vm.dir)?;
        prepare_and_warn(&mut vm, self.host)?;
        let extras = runtime::StartExtras::parse(None, &[])?;
        start_and_wait(&vm, self.host, false, &extras)
    }
}

/// `snapshot`'s commands.
fn snapshot_cmd(action: SnapshotCmd, host: Host) -> Result<()> {
    use crate::snapshot;
    let open = |name: &str| Registry::load()?.open(name);
    match action {
        SnapshotCmd::List { name } => {
            let vm = open(&name)?;
            snapshot::refuse_cut_off(&vm)?;
            let list = snapshot::list(&vm)?;
            if list.is_empty() {
                println!("{name} has no snapshots: reims-ctl snapshot take {name} takes one");
            } else {
                let w = list
                    .iter()
                    .map(|s| cells::width(&s.name))
                    .max()
                    .unwrap_or(0);
                println!("{:<w$}  {:<19}  space", "name", "taken");
                for s in &list {
                    println!(
                        "{}  {:<19}  {}",
                        cells::pad(&s.name, w),
                        s.taken,
                        snapshot::held(&vm, s).describe()
                    );
                }
            }
            for o in snapshot::left_out(&vm) {
                println!("{}", o.line());
            }
        }
        SnapshotCmd::Take { name, snapshot: s } => {
            let vm = open(&name)?;
            let mut say = |p: &str| crate::os::say(&format!("{name}: {p}"));
            let taken = if runtime::pid(&vm).is_some() {
                crate::suspend::stop_at_interrupt();
                let mut guest = Here { vm: &vm, host };
                let cancel = crate::suspend::cancel_flag();
                snapshot::checkpoint::take_running(&vm, s.as_deref(), &mut guest, &mut say, cancel)?
            } else {
                snapshot::stop_at_interrupt();
                snapshot::take(&vm, s.as_deref(), &mut say, snapshot::cancel_flag())?
            };
            println!("{}", snapshot::took(&vm, &taken));
        }
        SnapshotCmd::GoBack { name, snapshot: s } => {
            let vm = open(&name)?;
            crate::suspend::stop_at_interrupt();
            let said = snapshot::checkpoint::go_back(
                &vm,
                &s,
                &mut Here { vm: &vm, host },
                &mut |p| crate::os::say(&format!("{name}: {p}")),
                crate::suspend::cancel_flag(),
            )?;
            println!("{said}");
        }
        SnapshotCmd::Restore {
            name,
            snapshot: s,
            yes,
        } => {
            let vm = open(&name)?;
            let found = snapshot::find(&vm, &s)?;
            if !yes {
                let copy = snapshot::restore_copy(&vm, &found)
                    .map(|c| format!(" It's slow: {}.", c.line))
                    .unwrap_or_default();
                if !confirm(&format!(
                    "Put {name} back the way it was in {:?}, taken {}? Whatever changed on its \
                     disks and in its settings since then is lost; take a snapshot first to \
                     keep it.{copy}",
                    found.name, found.taken
                )) {
                    println!("nothing restored");
                    return Ok(());
                }
            }
            snapshot::stop_at_interrupt();
            println!(
                "{}",
                snapshot::restore(
                    &vm,
                    &s,
                    &mut |p| crate::os::say(&format!("{name}: {p}")),
                    snapshot::cancel_flag()
                )?
            );
        }
        SnapshotCmd::Rename {
            name,
            snapshot: s,
            new_name,
        } => println!("{}", snapshot::rename(&open(&name)?, &s, &new_name)?),
        SnapshotCmd::Delete {
            name,
            snapshot: s,
            yes,
        } => {
            let vm = open(&name)?;
            let found = snapshot::find(&vm, &s)?;
            if !yes
                && !confirm(&format!(
                    "Delete {name}'s snapshot {:?}, taken {}?",
                    found.name, found.taken
                ))
            {
                println!("nothing deleted");
                return Ok(());
            }
            println!(
                "{}",
                snapshot::delete(&vm, &s, &mut |p| println!("{name}: {p}"))?
            );
        }
    }
    Ok(())
}

#[derive(Subcommand)]
pub enum DownloadsCmd {
    /// Delete downloads, by the names the list shows: a later VM of their macOS downloads them
    /// again
    Delete {
        #[arg(required = true, value_name = "NAME")]
        names: Vec<String>,
        /// Do not ask
        #[arg(long, short)]
        yes: bool,
    },
}

/// `downloads`: what's kept for new VMs, and the space it takes.
fn downloads() {
    let items = crate::downloads::list();
    let dirs: Vec<String> = crate::downloads::dirs()
        .iter()
        .filter(|d| d.is_dir())
        .map(|d| paths::tilde(d))
        .collect();
    if items.is_empty() {
        println!(
            "Nothing is downloaded: a new VM downloads its macOS, and it's kept here for the next."
        );
        return;
    }
    let w = items
        .iter()
        .map(|i| cells::width(&i.name()))
        .max()
        .unwrap_or(4)
        .max(4);
    println!("{:<w$}  {:>8}  WHAT", "NAME", "SIZE");
    for i in &items {
        println!(
            "{}  {:>8}  {}",
            cells::pad(&i.name(), w),
            crate::downloads::size(i.bytes),
            i.what
        );
    }
    let total: u64 = items.iter().map(|i| i.bytes).sum();
    println!(
        "\n{} in {}. reims-ctl downloads delete NAME deletes one.",
        crate::downloads::size(total),
        dirs.join(" and ")
    );
}

/// `downloads delete`: each of `names`, asking first unless `yes`.
fn delete_downloads(names: &[String], yes: bool) -> Result<()> {
    let items = crate::downloads::list();
    for n in names {
        let Some(i) = items.iter().find(|i| &i.name() == n) else {
            bail!("no download is named {n}: reims-ctl downloads lists them");
        };
        if !yes && !confirm(&format!("Delete {n}, {}?", crate::downloads::size(i.bytes))) {
            println!("{n}: not deleted");
            continue;
        }
        println!("{}", crate::downloads::delete(n)?);
    }
    Ok(())
}

// What create and set both take. No doc comment: clap would give it to both as their own help.
#[derive(Args)]
pub struct Settings {
    /// vCPUs, all of its cores' threads together: at most one for each of the host's threads, and
    /// 16 for an arm64 VM
    #[arg(long)]
    pub cpus: Option<u32>,
    /// The threads of each of an x86-64 VM's cores, 1 or 2 (the default on a Linux host whose
    /// cores run two threads each and are of one kind): 16 vCPUs of 2 threads each are 8 cores.
    /// Without --cpus, the cores stay as many as they are
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=2))]
    pub threads_per_core: Option<u32>,
    /// RAM, such as 8G
    #[arg(long)]
    pub memory: Option<String>,
    /// reims-vgpu (the default), its own GPU device, which the guest drives with the kexts
    /// reims-ctl puts in its OpenCore image (a change of graphics makes the image again for
    /// them, as update-opencore does, where the VM is stopped), on 1 to 4 displays (--displays),
    /// each in a window whose size the guest follows; or vmware-svga, QEMU's VMware SVGA: one
    /// display with no GPU acceleration, in QEMU's own window
    #[arg(long)]
    pub graphics: Option<String>,
    /// How many displays the guest has on reims-vgpu, 1 to 4 (default 1), each in a window of
    /// its own, where macOS shows its desktop. VMware SVGA has one
    #[arg(long, value_name = "N")]
    pub displays: Option<u32>,
    /// The size each of reims-vgpu's windows opens at, WIDTHxHEIGHT in the desktop's points,
    /// which its display follows, or the shape it keeps, WIDTH:HEIGHT: one for every display, or
    /// one for each display, comma-separated (2560x1440,16:9); the guest starts a HiDPI desktop
    /// by itself on a display whose window is at least 3840 pixels wide, and offers one in its
    /// Displays settings from 2880; on a headless start (start --headless), each display's mode
    ///
    /// The size each of reims-vgpu's windows opens at, WIDTHxHEIGHT in the desktop's points,
    /// which its display follows: one size for every display, or one for each display,
    /// comma-separated (2560x1440,1920x1080). The guest starts a HiDPI desktop by itself on a
    /// display whose window is at least 3840 pixels wide, and offers one in its Displays settings
    /// from 2880. On a headless start (start --headless), it is each display's mode.
    ///
    /// A shape, WIDTH:HEIGHT (16:9, 16:10, 4:3, 21:9), keeps the window at that shape: every
    /// size you drag it to is a whole number of the shape's steps, the least size of its ratio
    /// that is a multiple of 16 pixels wide and an even number high (16:9 steps by 32x18 pixels,
    /// 16:10 by 16x10, 4:3 by 16x12, 21:9 by 112x48), so macOS is offered the window's pixels
    /// whole and its image fills the window. Its Displays settings list sizes of that shape. A
    /// size the system picks, maximized or full screen, shows the largest size of whole steps
    /// that fits, centred between black bars. The window opens at the largest size of whole
    /// steps at most 1080 pixels high (16:9 at 1920x1080, 16:10 at 1728x1080, 4:3 at 1440x1080),
    /// shrunk by whole steps to fit the screen. A shape whose step is more than 256 pixels either
    /// way is refused (43:18, 3440x1440's, steps by 688x288), naming the nearest shape that
    /// works (12:5). 16:9,2560x1440 keeps the first display's window at 16:9 and leaves the
    /// second's free
    #[arg(long)]
    pub resolution: Option<String>,
    /// Borderless windows that fill their screens, one for each display (default false)
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub borderless: Option<bool>,
    /// The one refresh rate, in Hz, such as 60 or 59.94, that each of reims-vgpu's displays
    /// offers the guest every size at, titled or borderless (default: auto, the rate of the
    /// screen a titled window opens on, and the rates of the screen a borderless window fills);
    /// a rate above the screen's is lowered to the screen's, which the VM's logs/qemu.log says;
    /// on a headless start (start --headless), 60 Hz
    #[arg(long, value_name = "HZ|auto")]
    pub refresh_rate: Option<String>,
    /// The GPU: auto (the default), a number or name from `reims-ctl gpus`, or a Vulkan ICD JSON
    /// file
    #[arg(long)]
    pub gpu: Option<String>,
    /// Keep the library's log and the serial console (default false)
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub logs: Option<bool>,
    /// Two virtio sound devices on the host's sound, a speaker and a microphone, and the HDA
    /// controller OpenCore's boot chime plays on (default true). An arm64 VM has the two sound
    /// devices alone, on a Mac or an arm64 Linux host, and no sound on an x86-64 host. On a Mac,
    /// macOS asks whether the VM may use the microphone the first time one of its apps records
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub audio: Option<bool>,
    /// Its network: true, on this computer's connection (the default, user-mode NAT); bridged,
    /// Bridge, which gives the VM its own address on your network, on a Linux host with a network
    /// cable (reims-ctl bridge install sets that up once); or false, none, which a create with
    /// an offline installer gives by itself, until reims-ctl eject. An arm64 VM with networking off still has a card,
    /// connected to nothing: macOS needs one to start its display
    #[arg(long, num_args = 0..=1, default_missing_value = "true", value_name = "true|bridged|false",
        value_parser = vm::NetworkSetting::parse)]
    pub network: Option<vm::NetworkSetting>,
    /// This host's Wi-Fi and Bluetooth, which the host goes on using (default off). Linux hosts:
    /// Wi-Fi in macOS 11 to 15 and 26, or in an arm64 VM's 14.6.1, 15.6.1, 26.6.2, 27.3 and 27.3.1,
    /// where NetworkManager runs it; Bluetooth in x86-64 VMs, once the sharing service is installed
    /// (reims-ctl bluetooth-sharing install), and with it AirDrop in macOS 11.7.11, 12.7.6, 13.7.8,
    /// 14.8.9, 14.8.10, 15.8.2, 15.8.5, 26.6.2 and 26.7.2, where the Wi-Fi card can do it. Windows
    /// hosts: Wi-Fi only, in macOS 15 and 26, or in an arm64 VM's releases above
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub wireless: Option<bool>,
    /// Forward this port on 127.0.0.1 to the guest's SSH port; 0 for none
    #[arg(long)]
    pub ssh_port: Option<u16>,
    /// Forward a host port into the guest over user networking, as QEMU spells it:
    /// `tcp:127.0.0.1:2222-:22`, or on every host interface `tcp:0.0.0.0:1445-:445`
    /// (repeatable). A VM's forwards are the ones given last, all together; `none` for no
    /// forwards
    #[arg(long = "forward")]
    pub forwards: Vec<String>,
    /// The network card's MAC, such as 52:54:00:12:34:56 (default: a random one)
    #[arg(long)]
    pub mac: Option<String>,
}

impl Settings {
    /// Gives `d` what is given of a display.
    fn display(&self, d: &mut vm::Display) -> Result<()> {
        if let Some(n) = self.displays {
            d.count = n;
        }
        if let Some(r) = &self.resolution {
            d.resolution = r.clone();
        }
        if let Some(b) = self.borderless {
            d.borderless = b;
        }
        if let Some(r) = &self.refresh_rate {
            d.refresh_rate = vm::parse_refresh_rate(r)?;
        }
        Ok(())
    }

    /// The forwards given, none of them for `none`; `None` where --forward is not given.
    fn forwards(&self) -> Result<Option<Vec<vm::Forward>>> {
        if self.forwards.iter().any(|f| f == "none") {
            if self.forwards.len() != 1 {
                bail!("--forward none takes no other --forward: it clears every forward");
            }
            return Ok(Some(Vec::new()));
        }
        if self.forwards.is_empty() {
            return Ok(None);
        }
        let all: Result<_> = self
            .forwards
            .iter()
            .map(|f| vm::Forward::parse(f))
            .collect();
        all.map(Some)
    }
}

#[derive(Args)]
pub struct CreateArgs {
    /// The VM's name (or --name)
    #[arg(value_name = "NAME")]
    pub name_pos: Option<String>,
    /// The VM's name
    #[arg(long)]
    pub name: Option<String>,
    /// Its directory (default ~/.local/share/reims-ctl/vms/NAME)
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// A new disk of this size, such as 128G (at most 2840G for an arm64 VM)
    #[arg(long)]
    pub disk_size: Option<String>,
    /// An existing disk image: qcow2 or raw, or another format qemu-img reads (VDI, VMDK, VHD),
    /// which is converted to qcow2 in the VM's directory and left as it is. One over a backing
    /// file is copied with the images under it into one disk. An encrypted one is refused, and so
    /// is one to convert that holds snapshots. For an arm64 VM: the folder of a VM with macOS 14 or
    /// later that Apple's Virtualization framework runs, such as UTM's Mac.utm, shut down and
    /// without FileVault, whose files are copied
    #[arg(long, conflicts_with = "disk_size")]
    pub disk: Option<PathBuf>,
    /// How an existing disk is used: copy (instant, a reflink, where the disk and the VM's
    /// directory are on one file system that makes them, else a full copy) or in-place
    #[arg(long, default_value = "copy")]
    pub disk_mode: String,
    /// Download this macOS from Apple to install, macOS 11 or later: a name (tahoe), a number (26)
    /// or latest; with --offline, also a release (26.6.2) or a build (25G83)
    #[arg(long, value_name = "VERSION", conflicts_with = "installer")]
    pub macos: Option<String>,
    /// With --macos, an offline installer of one release (13 to 20 GB), which installs with no
    /// network, rather than Apple's recovery image (about 1 GB), which downloads the newest
    /// release as it installs. The VM has no network then, so its installer downloads no update,
    /// until reims-ctl eject; --network, --ssh-port, --forward and --wireless give it one
    #[arg(long, requires = "macos")]
    pub offline: bool,
    /// The macOS installer's language, as NVRAM's prev-lang:kbd holds it (`en-US:0`,
    /// `zh-Hans:252`): its screens come in that language instead of asking which one to use.
    /// Empty (the default) sets none, so it asks. It shapes the OpenCore image reims-util makes,
    /// so it is refused with an image of your own (--opencore) and with --ipsw, which sets none
    #[arg(long, default_value = "", conflicts_with_all = ["opencore", "ipsw"])]
    pub prev_lang: String,
    /// An installer image of your own, attached as a disk: a raw image, such as a recovery
    /// image's BaseSystem.img, or a DMG, converted to a raw image in the VM's directory
    #[arg(long)]
    pub installer: Option<PathBuf>,
    /// On an arm64 Mac, arm64 Linux, or x86-64 Linux or Windows: the IPSW to restore an arm64
    /// VM's macOS from. latest is the newest macOS that reims-vgpu supports, and a version is that
    /// release (15.6.1), or the newest that begins with it (15): each is downloaded from Apple
    /// once and kept (reims-ctl downloads lists it), and the examples name the earlier ones there
    /// are. A path is an IPSW of your own, read where it is. The VM's first start runs its first
    /// boot, which makes its Data volume and resets the VM, and then finishes it
    #[arg(long, value_name = "latest|VERSION|PATH", conflicts_with_all = ["macos", "installer", "disk", "opencore"])]
    pub ipsw: Option<String>,
    /// An OpenCore image of your own to copy, with OVMF_CODE.fd and OVMF_VARS.fd beside it
    /// (default: a new one made for the VM, with OVMF, presenting the Mac of the image beside
    /// --disk, opencore.qcow2, where there is one and --disk is no copy of the disk of a VM
    /// reims-ctl has, else a Mac identity of its own)
    #[arg(long)]
    pub opencore: Option<PathBuf>,
    #[command(flatten)]
    pub settings: Settings,
    /// Start it once made
    #[arg(long)]
    pub start: bool,
    /// With --start: open no window for that start, as `start --headless`
    #[arg(long, requires = "start")]
    pub headless: bool,
}

#[derive(Args)]
pub struct SetArgs {
    /// The VM's name
    pub name: String,
    #[command(flatten)]
    pub settings: Settings,
    /// The system disk's controller: ahci (SATA), nvme or virtio (virtio-blk, tried with an
    /// installed macOS 26 alone). Once macOS is installed, eject the installer before a move, or
    /// OpenCore may start it. A VM made before NVMe was the default moves to NVMe by itself at
    /// its first start with no installer attached; ahci keeps it on SATA
    #[arg(long)]
    pub disk_controller: Option<String>,
    /// REIMS_VGPU_LOG's filter, such as info or warn,reims_vgpu_vulkan::core=debug
    #[arg(long)]
    pub log_level: Option<String>,
    /// pipewire, pa, alsa, none, or auto
    #[arg(long)]
    pub audio_backend: Option<String>,
    /// The host's USB webcam the VM has while it runs: off (as a new VM has it), default (the first
    /// one free), or one that `reims-ctl webcams` lists, by its number, ID, port or a word of its
    /// name. The guest has it alone, with the microphone built into it. It changes at once in a
    /// running VM (Linux hosts; x86-64 VMs on Windows)
    #[arg(long, value_name = "off|default|WEBCAM")]
    pub webcam: Option<String>,
    /// The VM's microphone: off (it records silence), default (the host's default recording
    /// device), or the name of a host device to pin it to (reims-ctl audio-devices lists them).
    /// Pinning a device needs a Linux host (PipeWire, PulseAudio or ALSA); macOS and Windows
    /// always use the system default. A device named off or default can't be pinned. A
    /// pinned microphone whose device is away records silence, never another device, and records
    /// it again once the device is back
    #[arg(long, value_name = "off|default|DEVICE")]
    pub audio_input: Option<String>,
    /// The VM's speaker: off (it plays silence), default (the host's default output device), or
    /// the name of a host device to pin it to. A pinned speaker whose device is away uses the
    /// host's default, as a desktop does. Pinning needs a Linux host, as --audio-input does
    #[arg(long, value_name = "off|default|DEVICE")]
    pub audio_output: Option<String>,
    /// An arm64 VM's serial number, 1 to 31 letters and digits, or new for a random one: macOS and
    /// the apps in it then take the VM for another Mac
    #[arg(long, value_name = "SERIAL|new")]
    pub serial: Option<String>,
    /// Seconds stop waits for the guest to shut down before it powers the VM off; 0 for no
    /// limit: stop waits until the guest shuts down, and powers it off by itself only where this
    /// computer's hypervisor could not go on with it
    #[arg(long)]
    pub stop_timeout: Option<u64>,
    /// More QEMU arguments, as one shell-quoted string; empty for none. Quote an argument with a
    /// backslash, as a Windows path has, in '...': a backslash anywhere else is refused
    #[arg(long, allow_hyphen_values = true)]
    pub extra_args: Option<String>,
    /// KEY=VALUE for QEMU's environment, KEY letters, digits and _, not starting with a digit;
    /// KEY= removes it (repeatable)
    #[arg(long = "env")]
    pub env: Vec<String>,
}

/// Whether `cmd` is one of reims-ctl's own, which the installer and reims-ctl run, not the user.
fn own(cmd: &Cmd) -> bool {
    #[cfg(target_os = "linux")]
    if matches!(cmd, Cmd::ShutdownLock { .. }) {
        return true;
    }
    matches!(
        cmd,
        Cmd::VulkanProbe | Cmd::FetchAmbrosia | Cmd::RecordInstall { .. }
    )
}

pub fn main(cli: Cli) -> Result<i32> {
    let host = Host::current();
    // On Windows, the programs an update set aside go where nothing runs them now; not while the
    // installer records its install, between its set-aside of reims-util and the put-back.
    if !matches!(cli.command, Some(Cmd::RecordInstall { .. })) {
        crate::os::remove_set_aside_programs();
    }
    // On Linux, the markers that keep the host's usbmuxd off the iOS devices of VMs that no
    // longer run go, as when a guest shut down, and the host's drivers take the USB devices a
    // QEMU that died left without one: reims-ctl's own commands leave both to the user's.
    if !cli.command.as_ref().is_some_and(own) {
        crate::usb::let_go(&[]);
        crate::app_entry::keep();
    }
    let cmd = match cli.command {
        None | Some(Cmd::Tui) => return crate::tui::run().map(|_| 0),
        Some(c) => c,
    };
    // The first run after an update brings the VMs an older reims-ctl made up to date, telling
    // of it on stderr, so a command's output stays as it is; reims-ctl's own commands, which the
    // installer and reims-ctl run, leave it to the user's.
    if !own(&cmd) {
        crate::migrate::run(&mut |s| eprintln!("{s}"));
    }
    match cmd {
        Cmd::List { json } => list(json)?,
        Cmd::Create(a) => create_cmd(*a, host)?,
        Cmd::Delete {
            name,
            keep_files,
            yes,
        } => delete(&name, keep_files, yes)?,
        Cmd::Start {
            name,
            headless,
            extra_args,
            env,
            discard_suspended,
            yes,
        } => {
            let extras = runtime::StartExtras::parse(extra_args.as_deref(), &env)?;
            start_cmd(&name, discard_suspended, yes, |vm| {
                prepare_and_warn(vm, host)?;
                start_and_wait(vm, host, headless, &extras)
            })?;
        }
        Cmd::Suspend { name } => suspend_cmd(&name, |vm, progress, cancel| {
            crate::suspend::suspend(vm, host, progress, cancel)
        })?,
        Cmd::Stop {
            name,
            force,
            no_power_off,
            timeout,
        } => {
            let vm = Registry::load()?.open(&name)?;
            let t = timeout.map_or(vm.config.stop_timeout(), vm::stop_timeout);
            let progress = |s: &str| println!("{name}: {s}");
            let off = if no_power_off {
                runtime::stop_without_power_off(&vm, t, progress)?
            } else {
                runtime::stop(&vm, force, t, progress)?
            };
            return Ok(stop_status(off, force));
        }
        Cmd::Resume { name } => println!("{}", runtime::resume(&Registry::load()?.open(&name)?)?),
        Cmd::Displays {
            name,
            connect,
            disconnect,
        } => println!(
            "{}",
            runtime::displays(&Registry::load()?.open(&name)?, &connect, &disconnect)?
        ),
        Cmd::Show { name } => {
            let vm = Registry::load()?.open(&name)?;
            show(&vm, host);
            for line in still_to_do(&vm, host) {
                println!("{line}");
            }
        }
        Cmd::Set(a) => set(*a, host)?,
        Cmd::View {
            name,
            fps,
            protocol,
        } => {
            let vm = Registry::load()?.open(&name)?;
            let opts = view::Options { fps, protocol };
            if let Some(m) = view::run(&vm, &opts)? {
                println!("{m}");
            }
        }
        Cmd::Screenshot {
            name,
            display,
            output,
            area,
            max_width,
            max_height,
        } => {
            let vm = Registry::load()?.open(&name)?;
            let out = output
                .unwrap_or_else(|| paths::downloads_dir().join(screen::picture_name(&vm, display)));
            let cut = Cut {
                area,
                max: (max_width, max_height),
            };
            screen::screenshot(&vm, display, &cut, &out)?;
            println!("wrote {}", out.display());
        }
        Cmd::Click {
            name,
            x,
            y,
            button,
            count,
            held,
            of,
        } => {
            let (mut hands, at) = pointer_at(&name, &[(x, y)], &of)?;
            hands.click(at[0], button, count, held.hold.unwrap_or_default())?;
        }
        Cmd::Move { name, x, y, of } => {
            let (mut hands, at) = pointer_at(&name, &[(x, y)], &of)?;
            hands.hover(at[0])?;
        }
        Cmd::Drag {
            name,
            path,
            seconds,
            button,
            held,
            of,
        } => {
            let (mut hands, path) = pointer_at(&name, &path, &of)?;
            hands.drag(&path, button, seconds, held.hold.unwrap_or_default())?;
        }
        Cmd::Scroll {
            name,
            x,
            y,
            down,
            held,
            of,
        } => {
            let (mut hands, at) = pointer_at(&name, &[(x, y)], &of)?;
            hands.scroll(at[0], down, held.hold.unwrap_or_default())?;
        }
        Cmd::Type { name, text } => {
            let text = match text {
                Some(t) => t,
                None => std::io::read_to_string(std::io::stdin()).context("read stdin")?,
            };
            let n = hands_on(&name, 0)?.1.text(&text)?;
            println!("{n} characters {}", hands::AS_US_KEYBOARD);
        }
        Cmd::Key {
            name,
            keys,
            seconds,
        } => {
            let (_, mut hands) = hands_on(&name, 0)?;
            for k in keys {
                hands.press(k, 1, seconds)?;
            }
        }
        Cmd::Wait {
            name,
            until,
            display,
            area,
            seconds,
        } => {
            let vm = Registry::load()?.open(&name)?;
            crate::os::set_at_interrupt(&INTERRUPTED);
            let (dir, max) = (FrameDir::new()?, (None, None));
            let look = || screen::picture(&vm, display, &Cut { area, max }, &dir);
            if screen::wait(until, seconds, &interrupted, look)?.is_none() {
                bail!(
                    "{} in {} s",
                    match until {
                        screen::Until::Change => "nothing changed",
                        screen::Until::Settle => "it did not stand still",
                    },
                    seconds.as_secs_f64()
                );
            }
        }
        Cmd::Find {
            name,
            piece,
            display,
            seconds,
        } => {
            let piece = Piece::read(&piece)?;
            let vm = Registry::load()?.open(&name)?;
            crate::os::set_at_interrupt(&INTERRUPTED);
            let dir = FrameDir::new()?;
            let look = || screen::picture(&vm, display, &Cut::default(), &dir);
            let (_, places) = piece::find(&piece, seconds, &interrupted, look)?;
            if places.is_empty() {
                bail!(
                    "it is not on the display, after {} s",
                    seconds.as_secs_f64()
                );
            }
            for p in places {
                println!("{} {}", p.x + p.w / 2, p.y + p.h / 2);
            }
        }
        Cmd::Send { name, files } => {
            let vm = Registry::load()?.open(&name)?;
            if runtime::pid(&vm).is_none() {
                bail!("{name} is not running: reims-ctl start {name} starts it");
            }
            runtime::refuse_silent(&vm)?;
            crate::os::set_at_interrupt(&INTERRUPTED);
            println!("{}", crate::disc::send(&vm, &files, &interrupted)?);
        }
        Cmd::Receive { name, to } => {
            let vm = Registry::load()?.open(&name)?;
            if runtime::pid(&vm).is_none() {
                bail!("{name} is not running: reims-ctl start {name} starts it");
            }
            runtime::refuse_silent(&vm)?;
            crate::os::set_at_interrupt(&INTERRUPTED);
            println!("{}", crate::outbox::receive(&vm, &to, &interrupted)?);
        }
        Cmd::Record {
            name,
            display,
            output,
            seconds,
            fps,
            max_width,
        } => {
            let vm = Registry::load()?.open(&name)?;
            // Before the file there is replaced.
            runtime::refuse_silent(&vm)?;
            let dir = FrameDir::new()?;
            screen::picture(&vm, display, &Cut::default(), &dir)?;
            let out = output
                .unwrap_or_else(|| paths::downloads_dir().join(screen::picture_name(&vm, display)));
            let mut file =
                std::fs::File::create(&out).with_context(|| format!("write {}", out.display()))?;
            crate::os::set_at_interrupt(&INTERRUPTED);
            let how = film::How {
                display,
                time: seconds,
                fps,
                width: max_width,
            };
            let made = film::of(&vm, how, &mut file, &interrupted, &dir.film_frame())?;
            println!("wrote {}: {made}", out.display());
        }
        Cmd::McpServer { names } => crate::mcp::run(names)?,
        Cmd::Command {
            name,
            output,
            extra_args,
            env,
            headless,
        } => command(
            &name,
            output.as_deref(),
            extra_args.as_deref(),
            &env,
            headless,
            host,
        )?,
        Cmd::PrepareStart {
            name,
            headless,
            written_from,
            extra_args,
            env,
            set,
            unset,
            command,
        } => {
            let extras = runtime::StartExtras::parse(extra_args.as_deref(), &env)?;
            let command = script_command(&set, &unset, &command)?;
            prepare_start(&name, headless, &extras, &written_from, &command, host)?;
        }
        Cmd::Insert { name, path } => {
            let mut vm = Registry::load()?.open(&name)?;
            let path = paths::absolute(&path.to_string_lossy());
            // Ctrl-C stops a DMG's conversion, which removes the part it wrote.
            let _stops = crate::restore::stop_at_interrupt();
            let mut say = |p: &str| crate::os::say(&format!("{name}: {p}"));
            println!("{}", set_installer(&mut vm, Some(path), &mut say)?);
        }
        Cmd::Eject { name } => {
            let mut vm = Registry::load()?.open(&name)?;
            println!("{}", eject(&mut vm, &mut |_| {})?);
        }
        Cmd::Rename { name, new_name } => {
            println!("{}", crate::rename::rename(&name, &new_name)?);
        }
        Cmd::Resize { name, size } => {
            let vm = Registry::load()?.open(&name)?;
            println!("{}", crate::resize::resize(&vm, size)?);
        }
        Cmd::UpdateOpencore {
            name,
            boot_selection,
            sip,
        } => {
            let mut vm = Registry::load()?.open(&name)?;
            let sip = sip.map(|sip| sip == OnOff::On);
            let mut say = |p: &str| println!("{name}: {p}");
            println!(
                "{}",
                opencore::renew_with_sip(&mut vm, boot_selection, sip, &mut say)?
            );
        }
        Cmd::Gpus => gpus(host),
        Cmd::Webcams => webcams(host)?,
        Cmd::Snapshot { action } => snapshot_cmd(action, host)?,
        Cmd::Upgrade {
            name: None,
            channel,
            ..
        }
        | Cmd::Update { channel } => {
            update::update(channel, |what| {
                confirm(&format!("{what}\n\nUpdate without starting them?"))
            })?;
        }
        Cmd::Upgrade {
            name: Some(name),
            ipsw,
            yes,
            ..
        } => {
            let vm = Registry::load()?.open(&name)?;
            let mut stops = None;
            let said = crate::upgrade::run(
                &vm,
                &ipsw,
                &mut |question| agreed_then_stopping(yes, || confirm(question), &mut stops),
                &mut |p| crate::os::say(&format!("{name}: {p}")),
                &crate::restore::Pipeline,
                crate::restore::cancel_flag(),
            )?;
            drop(stops);
            println!("{}", said.unwrap_or_else(|| "nothing upgraded".into()));
        }
        Cmd::Downloads { action } => match action {
            None => downloads(),
            Some(DownloadsCmd::Delete { names, yes }) => delete_downloads(&names, yes)?,
        },
        Cmd::Usb {
            name,
            add,
            remove,
            yes,
        } => usb(host, name.as_deref(), &add, &remove, yes)?,
        Cmd::BluetoothSharing { action } => println!(
            "{}",
            match action {
                None => bluetooth_sharing::status(host),
                Some(SharingAction::Install) => bluetooth_sharing::install(host, &confirm)?,
                Some(SharingAction::Remove) => bluetooth_sharing::remove(host)?,
            }
        ),
        Cmd::Bridge { action, name } => println!(
            "{}",
            match (action, name.as_deref()) {
                (Some(BridgeAction::Install), name) =>
                    crate::bridge::install(host, name, &confirm)?,
                (_, Some(name)) => bail!("{name} is given with install alone"),
                (Some(BridgeAction::Remove), None) => crate::bridge::remove(host)?,
                (None, None) => crate::bridge::status(host),
            }
        ),
        Cmd::Disks { name, add, remove } => disks(host, name.as_deref(), &add, &remove)?,
        Cmd::Logs {
            name,
            lines,
            serial,
        } => {
            let vm = Registry::load()?.open(&name)?;
            let f = if serial {
                vm.serial_log()
            } else {
                vm.qemu_log()
            };
            if !f.exists() {
                bail!("{} does not exist yet", f.display());
            }
            println!("{}", runtime::tail(&f, lines));
        }
        Cmd::Report { name } => {
            let vm = Registry::load()?.open(&name)?;
            if runtime::pid(&vm).is_some() {
                println!(
                    "watching {name} for {} s first: keep the slow app going",
                    logs::PACING_SPAN.as_secs()
                );
            }
            println!(
                "checking that this computer's GPU answers right takes some seconds, {} at most",
                logs::GPU_CHECK_LIMIT.as_secs()
            );
            let p = logs::bundle(&vm, host)?;
            println!("wrote {}", p.display());
            println!("{}", logs::still_private(&vm));
            if !vm.config.logs.enabled {
                println!(
                    "logs were off for {name}: turn them on (reims-ctl set {name} --logs), reproduce, and report again for the library's log"
                );
            }
            if let Some(aes) = report_aes_line(&vm, crate::host::host_aes()) {
                println!("{aes}");
            }
        }
        Cmd::Doctor => return doctor(host),
        Cmd::AudioDevices => return audio_devices(host),
        Cmd::Tui => unreachable!(),
        Cmd::VulkanProbe => return Ok(gpu::probe_main()),
        Cmd::FetchAmbrosia => {
            after_an_update(&registered_vms(), &Services::here(), &mut |line| {
                println!("{line}");
            });
        }
        #[cfg(target_os = "linux")]
        Cmd::ShutdownLock { name, pid } => {
            crate::shutdown_lock::run(&Registry::load()?.open(&name)?, pid);
        }
        Cmd::RecordInstall {
            repo,
            qemu,
            commit,
            shell,
        } => {
            if let Some(qemu) = &qemu {
                install::take_qemu(qemu)?;
            }
            // The record names the install's commit once the steps below are done
            // (install::Install::save_around), so a failed one leaves `update` to run again.
            install::Install {
                repo: repo.clone(),
                commit,
                qemu: qemu.unwrap_or_default(),
                installed_at: runtime::now_stamp("%Y-%m-%d %H:%M:%S %z"),
                shell: shell.unwrap_or_default(),
            }
            .save_around(|| {
                // What an arm64 VM boots on, so its first start needs no network (ambrosia.rs).
                if Profile::supported_on(host).contains(&Profile::VmappleArm64)
                    && !crate::ambrosia::is_kept()
                {
                    println!(
                        "==> Downloading Ambrosia {}, the arm64 VMs' firmware",
                        crate::ambrosia::VERSION
                    );
                    crate::ambrosia::image()?;
                }
                // What makes a new x86-64 VM's OpenCore image and installer, and on any host one
                // already beside reims-ctl, moved to the commit reims-ctl pins (reims_util.rs).
                if host.default_profile() == Some(Profile::Q35X86_64)
                    || reims_util::beside().is_some()
                {
                    println!(
                        "==> Installing reims-util at {} (cargo install)",
                        &reims_util::REV[..7]
                    );
                    reims_util::install(&repo)?;
                }
                Ok(())
            })?;
            crate::app_entry::install();
            Services::here().renew(&mut |line| println!("{line}"));
        }
    }
    Ok(0)
}

/// What `reims-ctl report` prints after the zip's path where this host gives VMs no AES
/// instructions (`aes`, [`runtime::aes_note`]): the notice a start prints, so a report run alone
/// tells it without the zip being opened. None where the start prints none.
fn report_aes_line(vm: &Vm, aes: Option<bool>) -> Option<String> {
    runtime::aes_note(vm, aes).map(|note| format!("warning: {note}"))
}

/// Print the script that starts a VM as its start does ([`start_script`]), or write it to
/// `output`, with a frontend's `--extra-args` and `--env` added in memory for its QEMU command
/// alone, as its start takes them: nothing about them is saved, so the VM stays portable. With
/// `headless`, the script of a headless start (`start --headless`).
fn command(
    name: &str,
    output: Option<&Path>,
    extra_args: Option<&str>,
    env: &[String],
    headless: bool,
    host: Host,
) -> Result<()> {
    let extras = runtime::StartExtras::parse(extra_args, env)?;
    let mut vm = Registry::load()?.open(name)?;
    extras.apply(&mut vm.config);
    let script = start_script(&vm, host, headless, extra_args, env)?;
    match output {
        Some(p) => {
            std::fs::write(p, script)?;
            crate::os::set_mode(p, 0o755)?;
            println!("wrote {}", p.display());
        }
        None => print!("{script}"),
    }
    Ok(())
}

/// The name the interface writes a VM's script under in its directory ([`start_script`]).
pub const SCRIPT_FILE: &str = if cfg!(windows) {
    "launch.cmd"
} else {
    "launch.sh"
};

/// The script `reims-ctl command` prints for `vm`, which the interface shows and writes too: it
/// starts the VM as `reims-ctl start` does, having this reims-ctl ready it first
/// (`__prepare-start`, [`prepare_start`]), with the QEMU command the start runs
/// ([`runtime::invocation_for_print`]); with `headless`, as `start --headless` does
/// ([`qemu::Invocation::start_script`]; [`qemu::Invocation::command_file`] on a Windows host, whose
/// shells run no other). It hands the readying what it is written from
/// ([`runtime::script_inputs`]), which stops it where the command a start runs has changed since,
/// and `extra_args` and `env`, the `--extra-args` and `--env` `vm` was given in memory, for the
/// readying to give the start too.
pub fn start_script(
    vm: &Vm,
    host: Host,
    headless: bool,
    extra_args: Option<&str>,
    env: &[String],
) -> Result<String> {
    let (inv, started) = runtime::started_for_print(vm, host, headless)?;
    let ctl = update::restart_path(std::env::current_exe()?);
    let mut ready = vec![
        ctl.to_string_lossy().into_owned(),
        "__prepare-start".to_string(),
        vm.name().to_string(),
    ];
    if headless {
        ready.push("--headless".to_string());
    }
    let written = runtime::script_inputs(&started, &inv);
    ready.extend(["--written-from".to_string(), written]);
    if let Some(x) = extra_args {
        ready.extend(["--extra-args".to_string(), x.to_string()]);
    }
    for kv in env {
        ready.extend(["--env".to_string(), kv.clone()]);
    }
    let comment = script_comment(vm, headless);
    if host.os == crate::host::Os::Windows {
        return inv.command_file(&comment, &ready, &vm.dir, &vm.qemu_log());
    }
    Ok(inv.start_script(&comment, &ready, &vm.dir, &vm.qemu_log()))
}

/// What a script of `reims-ctl command` runs before its QEMU ([`runtime::prepare_start`]): what a
/// start runs first, with its notes and warnings ([`prepare_and_warn`]), then the readying of
/// the VM `name` with `extras`, the stop where the command a start would run is not the one the
/// script was written from, `written_from`, and the head of its QEMU log, with `command`, the
/// script's QEMU command; as a headless start where `headless`.
fn prepare_start(
    name: &str,
    headless: bool,
    extras: &runtime::StartExtras,
    written_from: &str,
    command: &qemu::Invocation,
    host: Host,
) -> Result<()> {
    let mut vm = Registry::load()?.open(name)?;
    prepare_and_warn(&mut vm, host)?;
    let mut p = |s: &str| crate::os::say(&format!("{name}: {s}"));
    runtime::prepare_start(&vm, host, headless, extras, written_from, command, &mut p)
}

/// The QEMU command a script of `reims-ctl command` gives `__prepare-start`: `command`, its
/// program and arguments, with the environment it sets, `set` (KEY=VALUE), and removes, `unset`.
fn script_command(
    set: &[String],
    unset: &[String],
    command: &[String],
) -> Result<qemu::Invocation> {
    let Some((program, args)) = command.split_first() else {
        bail!("no QEMU command follows --");
    };
    let mut env = Vec::new();
    for kv in set {
        let (k, v) = vm::key_value(kv, "--set")?;
        env.push((k.to_string(), v.to_string()));
    }
    Ok(qemu::Invocation {
        program: program.into(),
        args: args.to_vec(),
        env,
        unset: unset.to_vec(),
        dirs: Vec::new(),
    })
}

/// `start`: `start` starts the VM. Where that brings a suspended one back, Ctrl-C gives it up and
/// the state is kept, and the terminal's close and SIGTERM let it finish; any other start ends at
/// them.
fn start_cmd(
    name: &str,
    discard_suspended: bool,
    yes: bool,
    start: impl FnOnce(&mut Vm) -> Result<()>,
) -> Result<()> {
    let mut vm = Registry::load()?.open(name)?;
    if discard_suspended && crate::suspend::saved(&vm) {
        if !yes
            && !confirm(&format!(
                "Boot {name} fresh, and lose what was unsaved in its open apps when it was \
                 suspended?"
            ))
        {
            println!("nothing discarded: {name} is still suspended");
            return Ok(());
        }
        crate::suspend::discard(&vm)?;
    }
    if crate::suspend::saved(&vm) {
        crate::suspend::stop_at_interrupt();
    }
    start(&mut vm)
}

/// `suspend`: `suspend` saves the VM, given what says how far it is and the flag that gives it up.
/// Ctrl-C sets that, and the terminal's close and SIGTERM let the save finish.
fn suspend_cmd(
    name: &str,
    suspend: impl FnOnce(&Vm, &mut dyn FnMut(&str), &AtomicBool) -> Result<String>,
) -> Result<()> {
    let vm = Registry::load()?.open(name)?;
    crate::suspend::stop_at_interrupt();
    let said = suspend(
        &vm,
        &mut |s| crate::os::say(&format!("{name}: {s}")),
        crate::suspend::cancel_flag(),
    )?;
    crate::os::say(&said);
    Ok(())
}

/// What a start from the command line does first ([`runtime::prepare`]), its notes printed, and
/// the warnings the VM gets then, which it prints to stderr. Refused where another command holds
/// the VM ([`runtime::hold_to_start`]).
fn prepare_and_warn(vm: &mut Vm, host: Host) -> Result<()> {
    let name = vm.name().to_string();
    let _held = runtime::hold_to_start(vm, &mut |p| println!("{name}: {p}"))?;
    // Its settings as they are now that it is held: what the start changes in them is saved.
    *vm = Vm::load(&vm.dir)?;
    let first = runtime::prepare(vm, &mut |p| println!("{name}: {p}"));
    for w in first
        .into_iter()
        .chain(runtime::warnings(vm, host))
        .chain(crate::usb::problems(vm))
        .chain(crate::webcam::problems(vm, host))
    {
        eprintln!("warning: {w}");
    }
    Ok(())
}

pub fn script_comment(vm: &Vm, headless: bool) -> String {
    let screen = match vm.config.graphics() {
        _ if headless => "Headless: no window opens; reims-ctl view shows its screen".into(),
        vm::Graphics::ReimsVgpu if vm.config.display.count > 1 => format!(
            "Its {} windows, one for each display, open under -display none",
            vm.config.display.count
        ),
        vm::Graphics::ReimsVgpu => "Its window opens under -display none".into(),
        vm::Graphics::VmwareSvga if crate::host::has_screen(&vm.config.extra_env) => {
            "Its window is QEMU's own, under -display gtk".into()
        }
        vm::Graphics::VmwareSvga => {
            "With no screen here, it runs headless under -display none".into()
        }
    };
    // The command has the disk on NVMe where the start moves it there, which only the start
    // saves (runtime::invocation_for_print).
    let moved = match &vm.config.q35 {
        Some(q) if q.moves_to_nvme() => {
            "\nIts disk is on NVMe here: its settings name no disk controller, so reims-ctl start \
             moves the disk from SATA to NVMe, and saves that in its settings."
        }
        _ => "",
    };
    // The vCPUs the command gives a VM asking for more than this host has.
    let threads = crate::engine::threads_for(vm, Host::current());
    let cpus = create::cpus_comment(vm.config.cpus, threads);
    format!(
        "{}: starts it as reims-ctl {} start does. reims-ctl readies it first, as a start does \
         (its OpenCore image's drivers, its logs), then this runs the QEMU command start runs, \
         its output going to logs/qemu.log. Where the command start runs has changed since this \
         was printed, reims-ctl does not run it and says so; your own edits to the QEMU command \
         are never judged.\n{screen}; QMP is at the -qmp socket.{moved}{cpus}",
        vm.name(),
        env!("REIMS_CTL_VERSION")
    )
}

/// Why the running `vm`'s guest stands still: None where it runs, or its QMP socket does not
/// answer in [`runtime::PAUSE_WAIT`].
fn paused(vm: &Vm) -> Option<runtime::Paused> {
    runtime::paused(vm, runtime::PAUSE_WAIT).ok().flatten()
}

/// Why the stopped `vm` stands as it does, for `list --json`: what its last run's log tells, or
/// that its first boot is left ([`runtime::first_boot_left`]).
fn stopped_why(vm: &Vm) -> Option<String> {
    if crate::first_boot::left(vm) {
        return Some(format!(
            "its first boot is {}",
            runtime::first_boot_left(vm)
        ));
    }
    runtime::stopped_why(vm)
}

/// The state of a VM whose settings don't read, and what to do where its directory is not there.
fn unread_state(e: &vm::Entry) -> (&'static str, Option<String>) {
    if !vm::gone(&e.dir) {
        return ("broken", None);
    }
    let why = format!("Its folder is not there: {}", vm::ways_on_gone(&e.name));
    ("missing", Some(why))
}

fn list(json: bool) -> Result<()> {
    let reg = Registry::load()?;
    // A running VM's pid, why it stands still where it does, and the VM's state.
    let state = |vm: &Vm| {
        let pid = runtime::pid(vm);
        let paused = pid.and_then(|_| paused(vm));
        let state = State::of(vm, pid.is_some(), paused.is_some());
        (pid, paused, state)
    };
    if json {
        let mut out = Vec::new();
        for e in &reg.vms {
            let (state, pid, why, headless) = match Vm::load(&e.dir) {
                Ok(vm) => {
                    let (pid, paused, state) = state(&vm);
                    let why = match state {
                        State::Stopped => stopped_why(&vm),
                        _ => paused.map(|why| why.explain(&vm)),
                    };
                    let running = state == State::Running;
                    let headless = running && runtime::started_headless(&vm);
                    (state.word(), pid, why, headless)
                }
                Err(_) => {
                    let (state, why) = unread_state(e);
                    (state, None, why, false)
                }
            };
            let mut v =
                serde_json::json!({ "name": e.name, "dir": e.dir, "state": state, "pid": pid });
            if let Some(why) = why {
                v["why"] = why.into();
            }
            if headless {
                v["headless"] = true.into();
            }
            out.push(v);
        }
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    if reg.vms.is_empty() {
        println!("No VMs yet: reims-ctl create, or reims-ctl for the interactive interface.");
        return Ok(());
    }
    println!(
        "{:<20} {:<10} {:>5} {:>7} {:<11} DIR",
        "NAME", "STATE", "CPUS", "MEMORY", "GRAPHICS"
    );
    // Why each paused VM is paused, how to see a headless one's screen, which the system ended for
    // memory, and which is still on an older reims-vgpu, below the table.
    let mut notes = Vec::new();
    for e in &reg.vms {
        match Vm::load(&e.dir) {
            Ok(vm) => {
                notes.extend(crate::suspend::old_build(&vm));
                let c = &vm.config;
                let (_, paused, state) = state(&vm);
                if let Some(why) = paused {
                    notes.push(format!("{} is paused: {}", e.name, why.explain(&vm)));
                } else if state == State::Running && runtime::started_headless(&vm) {
                    notes.push(format!(
                        "{} runs headless, with no window: reims-ctl view {} shows its screen",
                        e.name, e.name
                    ));
                } else if state == State::Stopped
                    && let Some(end) = runtime::last_end(&vm)
                {
                    notes.extend(end.listed(&e.name));
                }
                println!(
                    "{:<20} {:<10} {:>5} {:>7} {:<11} {}",
                    e.name,
                    state.word(),
                    c.cpus,
                    format_mib(c.memory_mib),
                    c.graphics().name(),
                    paths::tilde(&e.dir)
                );
            }
            Err(err) => {
                let (state, why) = unread_state(e);
                println!("{:<20} {state:<10} {err:#}", e.name);
                notes.extend(why.map(|why| format!("{} is missing. {why}", e.name)));
            }
        }
    }
    for n in notes {
        println!("\n{n}");
    }
    Ok(())
}

pub fn resolve_gpu(arg: &str) -> Result<vm::Gpu> {
    let a = arg.trim();
    if a.is_empty() || a == "auto" || a == "default" {
        return Ok(vm::Gpu::default());
    }
    if a.ends_with(".json") {
        let file = paths::absolute(a);
        if !file.is_file() {
            bail!("the GPU's driver file {} does not exist", file.display());
        }
        return Ok(vm::Gpu {
            driver_file: Some(file),
            device_id: None,
            select: None,
            pci: None,
            name: None,
        });
    }
    let list = gpu::list();
    if let Ok(n) = a.parse::<usize>()
        && n >= 1
        && n <= list.len()
    {
        return Ok(list[n - 1].to_config());
    }
    let low = a.to_ascii_lowercase();
    let hits: Vec<&gpu::GpuInfo> = list
        .iter()
        .filter(|g| g.name.to_ascii_lowercase().contains(&low))
        .collect();
    match hits.len() {
        1 => Ok(hits[0].to_config()),
        0 => bail!("no GPU matches {a:?}: reims-ctl gpus lists them"),
        _ => bail!("{a:?} matches several GPUs: give its number from reims-ctl gpus"),
    }
}

/// The VM that `create`'s arguments ask for.
fn spec_given(a: &CreateArgs) -> Result<Spec> {
    let name = a
        .name
        .clone()
        .or(a.name_pos.clone())
        .ok_or_else(|| with_create_examples("give the VM a name: reims-ctl create NAME"))?;
    let mut s = Spec::new(&name);
    s.dir = a
        .dir
        .as_ref()
        .map(|d| paths::absolute(&d.to_string_lossy()));
    let given = &a.settings;
    s.cpus = given.cpus;
    s.threads_per_core = given.threads_per_core;
    s.memory_mib = given.memory.as_deref().map(parse_size_mib).transpose()?;
    s.disk = match (&a.disk_size, &a.disk) {
        (Some(sz), _) => Some(DiskSource::New {
            size_mib: parse_size_mib(sz)?,
        }),
        (None, Some(p)) => Some(DiskSource::Existing {
            path: paths::absolute(&p.to_string_lossy()),
            mode: ImportMode::parse(&a.disk_mode)?,
        }),
        (None, None) => Some(DiskSource::New {
            size_mib: create::DEFAULT_DISK_MIB,
        }),
    };
    let abs = |p: &Option<PathBuf>| p.as_ref().map(|p| paths::absolute(&p.to_string_lossy()));
    s.macos = a.macos.clone().map(|version| reims_util::Download {
        version,
        offline: a.offline,
    });
    s.opencore = abs(&a.opencore);
    s.installer = abs(&a.installer);
    s.prev_lang = a.prev_lang.trim().to_string();
    s.ipsw = a.ipsw.as_deref().map(|i| {
        if crate::ipsw::is_path(i) {
            paths::absolute(i).display().to_string()
        } else {
            i.to_string()
        }
    });
    s.mac = given.mac.clone();
    s.graphics = given
        .graphics
        .as_deref()
        .map(vm::Graphics::parse)
        .transpose()?;
    given.display(&mut s.display)?;
    s.display.check()?;
    if let Some(g) = &given.gpu {
        s.gpu = resolve_gpu(g)?;
    }
    s.logs = given.logs.unwrap_or(false);
    s.audio = given.audio.unwrap_or(true);
    s.wireless = given.wireless.unwrap_or(false);
    s.ssh_port = given.ssh_port;
    s.forwards = given.forwards()?.unwrap_or_default();
    // An offline installer holds its release whole, and macOS's installer downloads an update where
    // it has a network: none, unless it is asked for, by itself or by what needs one.
    let offline = a.offline
        || s.installer
            .as_deref()
            .is_some_and(runtime::is_offline_installer);
    let needed = s.wireless || given.ssh_port.is_some() || !s.forwards.is_empty();
    let network = given.network.unwrap_or(if offline && !needed {
        vm::NetworkSetting::Off
    } else {
        vm::NetworkSetting::Shared
    });
    s.network = network != vm::NetworkSetting::Off;
    s.bridged = network == vm::NetworkSetting::Bridged;
    Ok(s)
}

fn create_cmd(a: CreateArgs, host: Host) -> Result<()> {
    let s = spec_given(&a)?;
    let name = s.name.clone();
    // Nothing a VM is made from: whatever create says is missing, the examples show the ways.
    let source = a.macos.is_some()
        || a.installer.is_some()
        || a.disk.is_some()
        || a.opencore.is_some()
        || a.ipsw.is_some();
    let arm64 = a.ipsw.is_some() || host.default_profile() == Some(Profile::VmappleArm64);
    let created = stopping_at_interrupt(arm64, || {
        create::create_at_terminal(s, host, &mut |p| crate::os::say(&format!("{name}: {p}")))
    });
    let vm = created.map_err(|e| {
        if source {
            e
        } else {
            with_create_examples(format!("{e:#}"))
        }
    })?;
    println!("created {name} in {}", paths::tilde(&vm.dir));
    // A start says it itself.
    if !a.start
        && let Some(n) = memory_said(&vm, host)
    {
        println!("{n}");
    }
    let windows = host.os == crate::host::Os::Windows;
    if let Some(n) = firewall_note(&vm.config.network.forwards, windows) {
        println!("{name}: {n}");
    }
    let engine = crate::engine::installed_for(&vm, host).name;
    if vm.config.audio.enabled
        && let Some(lacks) = crate::qemu::lacks_sound(vm.config.profile, host, engine.as_deref())
    {
        println!("{name} has {lacks}");
    }
    if vm.config.network.is_bridged() {
        set_up_bridge(&vm, host);
    }
    if vm.config.wireless {
        set_up_wireless(&vm, host);
        if let Some(note) = opencore::wifi_driver_note(&vm) {
            println!("{name}: {note}");
        }
    }
    if let Some(steps) = runtime::install_steps(&vm) {
        println!("{steps}");
    }
    if a.start {
        let mut vm = vm;
        for w in runtime::prepare(&mut vm, &mut |p| println!("{name}: {p}")) {
            eprintln!("warning: {w}");
        }
        start_and_wait(&vm, host, a.headless, &runtime::StartExtras::default())?;
    }
    Ok(())
}

/// What `create` returns, during which Ctrl-C stops the restore, which removes what it made, where
/// the create has one, `stops`. After it Ctrl-C ends the command, as before. An x86-64 VM's create
/// takes Ctrl-C itself ([`create::create_at_terminal`]).
fn stopping_at_interrupt<T>(stops: bool, create: impl FnOnce() -> T) -> T {
    let _until_made = stops.then(crate::restore::stop_at_interrupt);
    create()
}

/// Whether the person agrees to an upgrade, by `yes` or as `ask` says, and Ctrl-C then stops the
/// upgrade until what it puts in `stops` drops. Until the answer nothing is changed, and Ctrl-C ends
/// the question as any.
fn agreed_then_stopping(
    yes: bool,
    ask: impl FnOnce() -> bool,
    stops: &mut Option<crate::os::AtInterrupt>,
) -> bool {
    let agreed = yes || ask();
    *stops = agreed.then(crate::restore::stop_at_interrupt);
    agreed
}

/// Starts `vm` from the command line, saying its pid and its window; where QEMU runs an arm64
/// VM's first boot, then waits on that boot and starts the VM again until it runs finished
/// ([`crate::first_boot::wait`]), saying the same of that start. Where QEMU emulates that boot
/// already and nothing waits on it ([`crate::first_boot::unwaited`]), it waits at once.
fn start_and_wait(
    vm: &Vm,
    host: Host,
    headless: bool,
    extras: &runtime::StartExtras,
) -> Result<()> {
    let name = vm.name();
    let mut say = |p: &str| crate::os::say(&format!("{name}: {p}"));
    let report = |started: &runtime::Started| {
        for n in started.launch_note.iter().chain(&started.notes) {
            eprintln!("warning: {n}");
        }
        println!("{name}: running, pid {}", started.pid);
        if let Some(gpus) = runtime::other_gpu(vm) {
            eprintln!("warning: {}", runtime::other_gpu_warning(name, &gpus));
        }
        if let Some(cpu) = runtime::on_cpu(vm) {
            eprintln!("warning: {}", runtime::on_cpu_warning(name, &cpu));
        }
        if let Some(w) = window_line(name, &started.window) {
            println!("{w}");
        }
        // A first boot's wait says it of that boot.
        let engine = crate::engine::of(vm, host);
        if !started.first_boot
            && crate::engine::emulated(vm.config.profile, host, engine.as_deref())
        {
            println!("{}", emulated_line(name));
        }
    };
    let first_boot = if crate::first_boot::unwaited(vm, host) {
        true
    } else {
        let started = runtime::start(vm, host, headless, extras, &mut say)?;
        report(&started);
        started.first_boot
    };
    if first_boot
        && let Some(finished) = crate::first_boot::wait(vm, host, headless, extras, &mut say)?
    {
        report(&finished);
    }
    Ok(())
}

/// What a start from the command line says of the VM's window after its pid
/// ([`runtime::Started::window`]): nothing where it shows the screen or where none opens here, as
/// on a host where no window can open; else that it runs headless, why it shows none, as
/// reims-vgpu said (a GPU that presents to no window system of the desktop), that it was moved off
/// every screen, or that it has not shown yet, and the command that shows the screen in the terminal.
fn window_line(name: &str, window: &runtime::StartWindow) -> Option<String> {
    let view = format!("`reims-ctl view {name}` shows its screen in the terminal");
    match window {
        runtime::StartWindow::Open | runtime::StartWindow::None(None) => None,
        runtime::StartWindow::OffScreen => {
            Some(format!("{} {view}", runtime::off_screen_advice(name)))
        }
        runtime::StartWindow::Headless => Some(format!("{name}: headless, with no window: {view}")),
        runtime::StartWindow::None(Some(why)) => Some(format!("{name}: no window: {why}; {view}")),
        runtime::StartWindow::NotShown => {
            Some(format!("{name}: its window has not shown yet; {view}"))
        }
    }
}

/// What a start from the command line says after its pid and window of a finished arm64 VM whose
/// CPU QEMU emulates ([`crate::engine::emulated`]), of which nothing else is said until macOS
/// shows. It names no figure, as the time varies with the host and the release: on x86-64 Linux
/// hosts macOS 26's Dock came 345 to 521 s after the start, and macOS 27's Setup Assistant 604 to
/// 645 s after it (measured, December 2026).
fn emulated_line(name: &str) -> String {
    format!(
        "{name}: this computer has to emulate the VM's CPU, which is slow: macOS can take several \
         minutes to show its first screen"
    )
}

/// What follows wireless turned on for `vm`: on a terminal, where its Bluetooth lacks the host's
/// sharing service alone, or its AirDrop the service of its own, the offer to install both; then
/// what the VM still does without.
fn set_up_wireless(vm: &Vm, host: Host) {
    use std::io::IsTerminal;
    let terminal = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if terminal && crate::wireless::lacks_the_service(vm, host) {
        match bluetooth_sharing::install(host, &confirm) {
            Ok(said) => println!("{said}"),
            Err(e) => eprintln!("warning: {e:#}"),
        }
    }
    for w in crate::wireless::told_once(host) {
        println!("{}: {w}", vm.name());
    }
    tell_left_out(vm, host);
}

/// What follows a VM given Bridge: on a terminal, where this host isn't set up for that, the
/// offer to do it; then what keeps the VM off the network, and that its forwards are not made.
fn set_up_bridge(vm: &Vm, host: Host) {
    use std::io::IsTerminal;
    let terminal = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if terminal && crate::bridge::ready(host).is_err() {
        match crate::bridge::install(host, None, &confirm) {
            Ok(said) => println!("{said}"),
            Err(e) => eprintln!("warning: {e:#}"),
        }
    }
    for n in crate::bridge::notes(vm, host) {
        println!("{}: {n}", vm.name());
    }
    if let Some(n) = crate::bridge::forwards_note(&vm.config.network) {
        println!("{}: {n}", vm.name());
    }
}

/// Prints what `vm`, with wireless on, does without on `host`, a line each.
fn tell_left_out(vm: &Vm, host: Host) {
    for w in crate::wireless::left_out(vm, host) {
        println!("{}: {w}", vm.name());
    }
}

fn confirm(question: &str) -> bool {
    print!("{question} [y/N] ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).is_ok() && matches!(line.trim(), "y" | "Y" | "yes")
}

/// Where one of `devices`, this host's USB devices, needs a udev rule the host lacks
/// ([`crate::usb::rules_wanted`]), offers on a terminal to add it with sudo, as
/// scripts/install-ctl.sh does, and gives the devices as they are then; the command that adds it is
/// told where it isn't added, and without a terminal.
#[cfg(not(windows))]
fn offer_usb_rules(devices: Vec<crate::usb::HostDevice>) -> Vec<crate::usb::HostDevice> {
    use std::io::IsTerminal;
    let Some(command) = crate::usb::rules_wanted(&devices) else {
        return devices;
    };
    let terminal = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    let yes = terminal
        && confirm(&format!(
            "Add reims-ctl's udev rules to {} with sudo? They let the kvm group, and you at this \
             host's screen, give VMs its USB devices other than hubs, and keep usbmuxd off an \
             iPhone or iPad while a VM given it runs.",
            crate::usb::UDEV_RULE_FILE
        ));
    if yes {
        let mut sh = std::process::Command::new("sh");
        match update::run_on_console(sh.args(["-c", &command])) {
            Ok(s) if s.success() => return crate::usb::host_devices(),
            Ok(_) => eprintln!("warning: the udev rules weren't added"),
            Err(e) => eprintln!("warning: the udev rules weren't added: {e}"),
        }
    }
    eprintln!("To add reims-ctl's udev rules for USB devices yourself, run this:\n  {command}");
    devices
}

/// On a terminal, offers to write 0 to MGLRU's thrashing guard, `file`, with sudo; then how to
/// keep it at 0, or to turn it off where it is not. Without a terminal it only tells.
#[expect(clippy::disallowed_methods, reason = "a person answers sudo")]
fn offer_min_ttl_off(file: &Path) -> String {
    use std::io::IsTerminal;
    let terminal = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if terminal
        && confirm(&format!(
            "     Write 0 to {} now with sudo?",
            file.display()
        ))
    {
        let wrote = std::process::Command::new("sudo")
            .arg("tee")
            .arg(file)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .spawn()
            .and_then(|mut c| {
                c.stdin.take().expect("piped").write_all(b"0\n")?;
                c.wait()
            });
        if let Err(e) = &wrote {
            eprintln!("     sudo didn't run: {e}");
        }
    }
    runtime::min_ttl_fix(runtime::min_ttl_ms(file) == Some(0))
}

pub fn delete_vm(name: &str, keep_files: bool) -> Result<String> {
    let reg = Registry::load()?;
    let entry = reg.entry(name)?.clone();
    let held = crate::hold::of_dir(name, &entry.dir, "deleting it")?;
    // From its pid file alone: a VM whose vm.toml does not read (a typo, or a downgrade's) may
    // still run.
    if let Some(p) = runtime::pid_at(&vm::pidfile_in(&entry.dir)) {
        bail!("{name} is running (pid {p}): stop it first");
    }
    let gone = vm::gone(&entry.dir);
    if !keep_files
        && entry.dir.join(vm::CONFIG_FILE).is_file()
        && let Some((other, file)) = used_inside(&reg, name, &entry.dir)?
    {
        bail!(
            "{} also holds {other}'s files ({}), which deleting {name} with its files would \
             delete too: delete {other} first, or delete {name} and keep its files",
            paths::tilde(&entry.dir),
            paths::tilde(&file)
        );
    }
    // Read again: another reims-ctl may have put a VM on the list since.
    let mut notes = String::new();
    Registry::change(&mut |n| notes += &format!("\nnote: {n}"), |reg| {
        if reg.find(name).is_none_or(|e| e.dir != entry.dir) {
            bail!("the list of VMs changed meanwhile: try again");
        }
        Ok(reg.remove(name))
    })?;
    let dir = paths::tilde(&entry.dir);
    if gone {
        return Ok(format!(
            "{name} is off the list; its folder, {dir}, was not there{notes}"
        ));
    }
    if keep_files {
        return Ok(format!("{name} deleted; its files stay in {dir}{notes}"));
    }
    if entry.dir.join(vm::CONFIG_FILE).is_file() {
        let gone =
            |r: std::io::Result<()>| r.with_context(|| format!("remove {}", entry.dir.display()));
        // Held to the end, but on Windows only until all but the locked file is gone: a directory
        // goes there once no file in it is open. Where the directory is a link, the link goes
        // alone.
        if cfg!(windows) && !entry.dir.is_symlink() {
            gone(create::empty(&entry.dir, Some(crate::hold::LOCK.as_ref())))?;
        }
        let _held = (!cfg!(windows)).then_some(held);
        gone(std::fs::remove_dir_all(&entry.dir))?;
        Ok(format!("{name} deleted, with {dir}{notes}"))
    } else {
        Ok(format!(
            "{name} deleted; {dir} holds no vm.toml, so it stays{notes}"
        ))
    }
}

/// Why the files of the VM `name`, in `dir`, can't be deleted with it: another VM's are among them.
/// None where they can, or where that can't be told, which [`delete_vm`] says.
pub fn files_in_use(name: &str, dir: &Path) -> Option<String> {
    let reg = Registry::load().ok()?;
    let (other, file) = used_inside(&reg, name, dir).ok()??;
    Some(format!("{} is {other}'s", paths::tilde(&file)))
}

/// A VM other than `name` that `dir` holds, or one of whose files it holds (a disk used in
/// place, say): the VM, and its directory or that file. An error where it finds none and another
/// VM's settings don't read, whose files could be there; a VM whose directory was deleted has none.
fn used_inside(reg: &Registry, name: &str, dir: &Path) -> Result<Option<(String, PathBuf)>> {
    let shown = paths::tilde(dir);
    let dir = paths::real(dir);
    let mut unread = None;
    for e in reg.vms.iter().filter(|e| e.name != name) {
        let files = match Vm::load(&e.dir) {
            Ok(vm) => vm.files(),
            Err(_) if vm::gone(&e.dir) && !vm::away(&e.dir) => continue,
            Err(err) => {
                unread.get_or_insert((e, err));
                Vec::new()
            }
        };
        let mut files = std::iter::once(e.dir.clone()).chain(files);
        if let Some(p) = files.find(|p| paths::real(p).starts_with(&dir)) {
            return Ok(Some((e.name.clone(), p)));
        }
    }
    if let Some((e, err)) = unread {
        let other = &e.name;
        let first = match vm::gone(&e.dir) {
            true => "attach the drive it is on",
            false => "put them right",
        };
        // A parse error's first line names the file and the place; the rest quotes the line.
        let err = format!("{err:#}");
        bail!(
            "can't tell whether {shown} holds a file of {other}'s, whose settings can't be read \
             ({}): {first}, or take {other} off the list (reims-ctl delete {other} \
             --keep-files), and delete {name} then; or delete {name} and keep its files",
            err.lines().next().unwrap_or_default()
        );
    }
    Ok(None)
}

/// What deleting the VM in `dir` with its files loses that its disks alone don't tell, in sentences
/// for the question before it: the way back of a restore cut off part way, and the apps of a
/// suspended VM.
pub fn also_lost(dir: &Path) -> String {
    let mut lost = (Vm::load(dir).ok())
        .and_then(|vm| crate::snapshot::cut_off(&vm))
        .map(|m| format!("{m}. Deleting its files loses the VM as it was before it. "))
        .unwrap_or_default();
    if crate::suspend::saved_in(dir) {
        lost.push_str(
            "It is suspended: deleting its files also loses what was unsaved in its open apps. ",
        );
    }
    lost
}

/// What is asked before a VM goes off the list whose directory, `dir`, is not there.
pub fn gone_question(dir: &Path) -> Words {
    Words::new(
        format!(
            "Its folder, {}, is not there. If it is on a drive that isn't attached, attach that \
             instead.",
            paths::tilde(dir)
        ),
        "reims-ctl has no command that puts a VM back on the list. Taking one off deletes no file.",
    )
}

fn delete(name: &str, keep_files: bool, yes: bool) -> Result<()> {
    let reg = Registry::load()?;
    let entry = reg.entry(name)?.clone();
    if !yes && vm::gone(&entry.dir) {
        let what = gone_question(&entry.dir).joined(" ");
        if !confirm(&format!("{what} Take {name} off the list?")) {
            println!("nothing deleted");
            return Ok(());
        }
        // Its files are not deleted unasked where the drive came meanwhile.
        println!("{}", delete_vm(name, true)?);
        return Ok(());
    }
    if !yes {
        let what = if keep_files {
            "keeping its files".to_string()
        } else {
            format!("and {} with its disks", paths::tilde(&entry.dir))
        };
        let lost = if keep_files {
            String::new()
        } else {
            also_lost(&entry.dir)
        };
        if !confirm(&format!("{lost}Delete {name}, {what}?")) {
            println!("nothing deleted");
            return Ok(());
        }
    }
    println!("{}", delete_vm(name, keep_files)?);
    Ok(())
}

/// The sizes a VM's windows open at, as [`describe`] says them: one size where every window has
/// it, else each window's in the displays' order, "2560x1440 and 1920x1080", a window that keeps
/// a shape named with it, "1920x1080 keeping 16:9"; the device's own 1920x1080 for a resolution
/// reims-ctl does not take.
fn window_sizes_named(d: &vm::Display) -> String {
    let sizes = (d.window_sizes()).unwrap_or_else(|_| vec![vm::WindowSize::Size(1920, 1080)]);
    let named: Vec<String> = (sizes.iter())
        .map(|size| {
            let (w, h) = size.opening();
            match size {
                vm::WindowSize::Size(..) => format!("{w}x{h}"),
                vm::WindowSize::Shape(..) => format!("{w}x{h} keeping {}", size.named()),
            }
        })
        .collect();
    match named.split_last() {
        Some((last, rest)) if named.iter().any(|s| s != last) => {
            format!("{} and {last}", rest.join(", "))
        }
        _ => named[0].clone(),
    }
}

/// The system disk's controller as [`describe`] says it: the one it is on, and for a VM whose
/// settings name none, when a start moves it to NVMe (`Q35::moves_to_nvme`).
fn controller_named(q: &vm::Q35) -> String {
    let now = q.controller().describe();
    match q.disk_controller {
        Some(_) => now.to_string(),
        None if q.installer.is_none() => format!("{now}, NVMe from its next start"),
        None => format!("{now}, NVMe from its first start after its installer is ejected"),
    }
}

/// What `create` and `set` say of a VM's memory, in a line: that it is more than the VM starts with, or
/// that it leaves this computer too little.
fn memory_said(vm: &Vm, host: Host) -> Option<String> {
    let over = crate::engine::check_memory(vm, host).err();
    over.map(|e| e.to_string()).or_else(|| {
        let note = create::memory_note(vm.config.memory_mib, vm.config.profile)?;
        Some(format!("{}: {note}", vm.name()))
    })
}

/// What `create` and `set` say where they take a forward on every interface (0.0.0.0) on a Windows
/// host, `windows`: other hosts reach it only once QEMU is allowed through Windows' firewall, which
/// asks as QEMU first listens on every interface and blocks other hosts from it until then
/// (docs/qemu.md, "x86-64 macOS guests: user networking and the ports forwarded into it").
/// reims-ctl adds and changes no firewall rule. One sentence however many such forwards; none for
/// forwards on 127.0.0.1 alone, and none on other hosts.
pub fn firewall_note(forwards: &[vm::Forward], windows: bool) -> Option<&'static str> {
    let every_interface = forwards.iter().any(|f| f.bind == vm::ForwardBind::All);
    (windows && every_interface).then_some(
        "other hosts reach a forward on every interface (0.0.0.0) only once QEMU is allowed \
         through Windows' firewall: Windows asks the first time QEMU listens, and blocks it until \
         it is allowed",
    )
}

/// Lines describing a VM, for `show` and the interface's details: its state as QEMU's pid has
/// it, paused where `paused` says why its guest stands still.
pub fn describe(vm: &Vm, host: Host, paused: Option<&runtime::Paused>) -> Vec<(String, String)> {
    let c = &vm.config;
    let mut v: Vec<(String, String)> = Vec::new();
    let mut add = |k: &str, val: String| v.push((k.into(), val));
    add("state", runtime::state_line(vm, runtime::pid(vm), paused));
    let engine = crate::engine::of(vm, host);
    let engine = engine.as_deref();
    add("kind", c.profile.describe_on(host, engine));
    add("directory", paths::tilde(&vm.dir));
    let threads = crate::engine::threads(host, engine, create::host_cpus());
    add("cpus", create::cpus_line(c, threads));
    add("memory", format_mib(c.memory_mib));
    // A disk in the VM's directory by its file name: the directory is the line above.
    let disk = vm.disk();
    let disk_name = match disk.strip_prefix(&vm.dir) {
        Ok(rel) => rel.display().to_string(),
        Err(_) => paths::tilde(&disk),
    };
    match &c.q35 {
        Some(q) => add(
            "disk",
            format!(
                "{disk_name} ({}, {})",
                c.disk_format.as_str(),
                controller_named(q)
            ),
        ),
        None => add("disk", format!("{disk_name} ({})", c.disk_format.as_str())),
    }
    if let Some(a) = &c.vmapple {
        add("aux", paths::tilde(&vm.path(&a.aux)));
        add("ecid", format!("{:#018x}", a.ecid));
    }
    let snapshots = crate::snapshot::list(vm).unwrap_or_default();
    add(
        "snapshots",
        match snapshots.last() {
            None => "none".into(),
            Some(last) => format!(
                "{} (the last {:?}, taken {})",
                snapshots.len(),
                last.name,
                last.taken
            ),
        },
    );
    let graphics = c.graphics();
    match graphics {
        vm::Graphics::VmwareSvga => add(
            "graphics",
            "VMware SVGA, no acceleration, in QEMU's window".into(),
        ),
        g => add("graphics", g.describe().into()),
    }
    // reims-vgpu's displays follow their windows: of the settings, only their count, the
    // windows' first sizes, borderless and the refresh rate reach them.
    if graphics == vm::Graphics::ReimsVgpu {
        let n = c.display.count;
        let at = window_sizes_named(&c.display);
        match (n, c.display.borderless) {
            (1, true) => add("display", "one, filling its screen, borderless".into()),
            (1, false) => add(
                "display",
                format!("one, in a window opening at {at}, whose size the guest follows"),
            ),
            (n, true) => add(
                "displays",
                format!("{n}, in {n} borderless windows, each filling its screen"),
            ),
            (n, false) => add(
                "displays",
                format!("{n}, in {n} windows opening at {at}, whose sizes the guest follows"),
            ),
        }
        if let Some(hz) = c.display.refresh_rate {
            add(
                "refresh rate",
                format!("{hz} Hz, or its screen's where that is lower"),
            );
        }
    }
    if graphics.library() && c.profile.gpu_choice(host) {
        add(
            "gpu",
            match (&c.gpu.name, &c.gpu.driver_file) {
                _ if let Some((asked, on)) = runtime::other_gpu(vm) => {
                    format!("{on}, as {asked} was not found")
                }
                _ if let Some(cpu) = runtime::on_cpu(vm) => {
                    format!("none: it is drawn on the CPU, by {cpu}, which is very slow")
                }
                (Some(n), _) => n.clone(),
                (None, Some(f)) => paths::tilde(f),
                _ => match runtime::picked_gpu(vm) {
                    Some((gpu, true)) => format!("automatic: {gpu}"),
                    Some((gpu, false)) => format!("automatic: {gpu} at its last start"),
                    None => {
                        "automatic: the only GPU, or a discrete one before an integrated one".into()
                    }
                },
            },
        );
    }
    if let Some(q) = &c.q35 {
        add("opencore", paths::tilde(&vm.path(&q.opencore)));
        add(
            "installer",
            match &q.installer {
                Some(i) => paths::tilde(&vm.path(i)),
                None => "none".into(),
            },
        );
        add("cpu model", q.cpu_model.clone());
    }
    if let Some(v) = &c.vmapple {
        add(
            "serial",
            match (c.serial_in_extra_args(), &v.serial) {
                (Some(s), _) => format!("{s}, from its extra args"),
                (None, Some(s)) => s.clone(),
                (None, None) => format!("{}, QEMU's own", vm::QEMU_SERIAL),
            },
        );
    }
    add(
        "audio",
        match crate::qemu::silent(c.profile, host, engine) {
            _ if !c.audio.enabled => "off".into(),
            Some(why) => format!("off: {why}"),
            None => {
                let mut on = c.audio.backend.clone().unwrap_or_else(|| "on".into());
                // The microphone and speaker are said only where one is not the default, to keep
                // the usual line short.
                let say = |s: &vm::AudioStream| match s.pinned() {
                    Some(d) => format!("{d:?}"),
                    None => s.to_string(),
                };
                let a = &c.audio;
                if a.input != vm::AudioStream::Default || a.output != vm::AudioStream::Default {
                    on = format!("{on}; mic {}, speaker {}", say(&a.input), say(&a.output));
                }
                match crate::qemu::refused_note(&runtime::run_log(&vm.qemu_log())) {
                    Some(refused) => format!("{on}; {refused}"),
                    None => on,
                }
            }
        },
    );
    add(
        "network",
        if !c.network.enabled {
            "off".into()
        } else if c.network.bridged {
            // Its forwards are kept, and unused.
            format!("Bridge, mac {}", c.network.mac)
        } else {
            let mut line = format!("user, mac {}", c.network.mac);
            if let Some(p) = c.network.ssh_port {
                line.push_str(&format!(", ssh on 127.0.0.1:{p}"));
            }
            if !c.network.forwards.is_empty() {
                let forwards = c
                    .network
                    .forwards
                    .iter()
                    .map(|f| f.hostfwd())
                    .collect::<Vec<_>>()
                    .join(", ");
                line.push_str(&format!(", forwards {forwards}"));
            }
            line
        },
    );
    // What of it the host lacks is among the VM's warnings (runtime::warnings).
    if c.wireless {
        add(
            "wireless",
            crate::wireless::gives(c.profile, host.os).into(),
        );
        if let Some((airdrop, airplay)) = crate::wireless::airdrop_says(vm, host) {
            add("AirDrop", airdrop);
            if let Some(says) = airplay {
                add("AirPlay", says);
            }
        }
    }
    let named = |name: &str, id: String| match name {
        "" => id,
        n => format!("{n} ({id})"),
    };
    if !c.webcam.is_off() {
        add("webcam", c.webcam.to_string());
    }
    if !c.host_disks.is_empty() {
        add(
            "host disks",
            c.host_disks
                .iter()
                .map(|d| named(&d.name, d.path.display().to_string()))
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
    if !c.usb.is_empty() {
        add(
            "usb",
            c.usb
                .iter()
                .map(|u| named(&u.name, u.id.clone()))
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
    add(
        "logs",
        if c.logs.enabled {
            format!("on ({})", c.logs.level)
        } else {
            "off".into()
        },
    );
    add(
        "stop timeout",
        match c.stop_timeout() {
            Some(t) => format!("{} s", t.as_secs()),
            None => "none: stop waits until the guest shuts down".into(),
        },
    );
    if !c.extra_args.is_empty() {
        add(
            "extra args",
            c.extra_args
                .iter()
                .map(|a| qemu::quote(a))
                .collect::<Vec<_>>()
                .join(" "),
        );
    }
    for (k, val) in &c.extra_env {
        add("env", format!("{k}={val}"));
    }
    v
}

/// What `reims-ctl show` says below a VM's settings, as the interface's view of it does: what is
/// wrong with it, and how to install macOS while its installer is in it.
fn still_to_do(vm: &Vm, host: Host) -> Vec<String> {
    let problems = runtime::problems(vm, host).into_iter();
    problems
        .map(|w| format!("  warning: {w}"))
        .chain(runtime::install_steps(vm))
        .collect()
}

fn show(vm: &Vm, host: Host) {
    let _ = crate::engine::installed_for(vm, host);
    println!("{}", vm.name());
    let paused = runtime::running(vm).then(|| paused(vm)).flatten();
    for (k, v) in shown(vm, host, paused.as_ref()) {
        println!("  {k:<13} {v}");
    }
    if let Some(changed) = opencore::sip_changed(vm) {
        println!("  System Integrity Protection: {changed}");
    }
}

/// What `show` says of `vm`: [`describe`]'s lines, and after its state that the running VM stands
/// still for its device's reset, while it does ([`runtime::reset_waiting`]).
pub fn shown(vm: &Vm, host: Host, paused: Option<&runtime::Paused>) -> Vec<(String, String)> {
    let mut lines = describe(vm, host, paused);
    let waits = runtime::running(vm).then(|| runtime::reset_waiting(vm));
    if let Some(waits) = waits.flatten() {
        lines.insert(1, ("warning".into(), waits));
    }
    lines
}

/// Sets the installer, for the VM's next start. Returns what happened. A DMG is converted into
/// the VM's directory first (`create::installer_media`), and the VM's copy of the installer it
/// replaces is deleted, or what happened says it could not be (on Windows, while the VM runs).
/// The installer is set in the VM's settings as they are once that is done, which `vm` becomes:
/// a DMG takes seconds to convert, in which others may be saved (the interface's edit form or
/// logs toggle, reims-ctl set).
pub fn set_installer(
    vm: &mut Vm,
    path: Option<PathBuf>,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    let doing = match path {
        Some(_) => "putting an installer in it",
        None => "taking its installer out",
    };
    let _held = crate::hold::of(vm, doing)?;
    // Before a DMG's copy replaces the installer it is suspended with.
    crate::suspend::refuse_saved(vm, "its settings can't change")?;
    let running = runtime::running(vm);
    let name = vm.name().to_string();
    let dir = vm.dir.clone();
    let q = vm
        .config
        .q35
        .as_ref()
        .context("only x86-64 VMs take installer media")?;
    if let Some(p) = &path {
        create::check_installer(p)?;
    }
    // The VM's copy, named again by its path (the TUI shows it so), stays as it is. Any other
    // installer is the user's, though written relative to the VM's directory by hand.
    let copy = |old: &Option<PathBuf>| {
        old.as_ref()
            .filter(|o| *o == Path::new(create::INSTALLER_COPY))
            .map(|o| dir.join(o))
    };
    let installer = match &path {
        Some(p) if copy(&q.installer).is_some_and(|c| same_file(&c, p)) => q.installer.clone(),
        Some(p) => Some(create::installer_media(p, &dir, progress)?),
        None => None,
    };
    let (now, old) = Vm::change(&dir, |now| {
        let q = (now.config.q35.as_mut()).context("only x86-64 VMs take installer media")?;
        Ok(std::mem::replace(&mut q.installer, installer.clone()))
    })?;
    *vm = now;
    // On Windows the VM's QEMU, while it runs, holds the copy so that it cannot be deleted.
    let mut kept = String::new();
    if let Some(c) = copy(&old)
        && installer != old
        && let Err(e) = std::fs::remove_file(&c)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        kept = format!(
            "; its old copy {} could not be deleted: {e}",
            paths::tilde(&c)
        );
        if running {
            kept.push_str(". Delete it once the VM stops");
        }
    }
    let said = match (&path, running) {
        (Some(p), false) => format!("{name}: {} attached for the next start", paths::tilde(p)),
        (Some(_), true) => format!("{name}: the installer changes at the next start"),
        (None, _) if old.is_none() => format!("{name} has no installer set"),
        (None, false) => format!("{name}: installer removed"),
        (None, true) => format!("{name}: the installer goes at the next start"),
    };
    Ok(said + &kept)
}

/// Takes the installer out of the VM's settings ([`set_installer`]), and turns its network on again
/// where its offline installer was used without one. Returns what happened.
pub fn eject(vm: &mut Vm, progress: &mut dyn FnMut(&str)) -> Result<String> {
    let offline = runtime::install_guide(vm).is_some_and(|g| g.offline);
    let mut said = set_installer(vm, None, progress)?;
    if offline && !vm.config.network.enabled {
        (*vm, ()) = Vm::change(&vm.dir, |vm| {
            vm.config.network.enabled = true;
            Ok(())
        })?;
        said.push_str("; its network is on again from its next start");
    }
    Ok(said)
}

/// Whether `a` and `b` name the same existing file.
fn same_file(a: &Path, b: &Path) -> bool {
    matches!(
        (std::fs::canonicalize(a), std::fs::canonicalize(b)),
        (Ok(a), Ok(b)) if a == b
    )
}

/// Resolves a `--audio-input`/`--audio-output` value to an [`vm::AudioStream`], refusing anything
/// that would pin a host device the person did not choose. `off` and `default`, in any case of
/// letters, are the two words; an empty value is refused. Otherwise it is a device, matched against
/// the host's pinnable `which` devices ("microphone" or "speaker"), which `list_audio` lists, by
/// its technical name or (case-insensitively) its description, and the match's technical name is
/// what is saved -- so a pasted description resolves to its name. A value that matches nothing is
/// refused, listing what the host has, so a typo, "none", or an oddly-cased "Off" can never become
/// a silent pin to a different device. Where this host can't pin at all ([`qemu::host_can_pin`]) a
/// device is refused outright; where it can pin but can't list its devices (no pactl), an
/// exact-looking name is taken as given, with a warning that it can't be checked here.
fn resolve_audio_stream(
    flag: &str,
    which: &str,
    value: &str,
    backend: &Option<String>,
    host: Host,
    list_audio: &dyn Fn(&Option<String>, Host) -> crate::os::PinnableDevices,
) -> Result<vm::AudioStream> {
    let v = value.trim();
    match v.to_ascii_lowercase().as_str() {
        "off" => return Ok(vm::AudioStream::Off),
        "default" => return Ok(vm::AudioStream::Default),
        _ => {}
    }
    if v.is_empty() {
        bail!(
            "{flag} needs off, default, or a host device; an empty value is refused. reims-ctl \
             audio-devices lists the devices to pin."
        );
    }
    // A VM set silent has backend "none", which can't pin; but the pin is for when it is heard, so
    // resolve it against the backend the VM would have once On (its own, or the host's default),
    // as the settings form does. Only a host that truly can't pin (macOS, Windows) is refused.
    const HOST_DEFAULT: Option<String> = None;
    let backend = match backend.as_deref() {
        Some(crate::vm::SILENT) => &HOST_DEFAULT,
        _ => backend,
    };
    if !crate::qemu::host_can_pin(backend, host) {
        bail!(
            "this host's audio backend can't pin a device, so {flag} {value:?} is refused: set it \
             to off or default. Pinning a device needs a Linux host with PipeWire, PulseAudio or \
             ALSA."
        );
    }
    let devices = list_audio(backend, host);
    let list = if which == "microphone" {
        &devices.inputs
    } else {
        &devices.outputs
    };
    if let Some(d) = list.iter().find(|d| d.name == v) {
        return Ok(vm::AudioStream::Device(d.name.clone()));
    }
    let by_desc: Vec<&crate::os::PinnableDevice> = list
        .iter()
        .filter(|d| !d.description.is_empty() && d.description.eq_ignore_ascii_case(v))
        .collect();
    match by_desc.as_slice() {
        [d] => return Ok(vm::AudioStream::Device(d.name.clone())),
        [_, _, ..] => bail!(
            "{flag} {value:?} names more than one {which} by its description; pass the name in \
             parentheses that reims-ctl audio-devices lists."
        ),
        [] => {}
    }
    if let Some(tool) = devices.missing_tool {
        // Without the tool to list them, a name can't be checked, and one the host doesn't have
        // would make the guest record or play the host's default device. Rather than save such a
        // name with a false promise, refuse until the tool is there.
        bail!(
            "{flag} {value:?} can't be checked here: the host's sound devices could not be listed \
             ({tool} is not installed, or is present but did not run -- a PipeWire or PulseAudio \
             host without pipewire-pulse), and a name that is not among them would fall back to \
             the host's default device. Install {tool} (in the package pulseaudio-utils or \
             libpulse) and, with PipeWire, pipewire-pulse, or set {flag} to off or default."
        );
    }
    let have: Vec<String> = list
        .iter()
        .map(|d| {
            if d.description.is_empty() {
                d.name.clone()
            } else {
                format!("{} ({})", d.description, d.name)
            }
        })
        .collect();
    let listing = if have.is_empty() {
        format!("this host lists no {which} to pin")
    } else {
        format!("the host's {which}s are:\n  {}", have.join("\n  "))
    };
    bail!(
        "{flag} {value:?} matches no host device, so it is refused and nothing is saved. \
         {listing}\nPass off, default, or a name above; reims-ctl audio-devices lists them."
    );
}

/// Gives `vm` the settings `a` names: its GPU is `gpu`, the one `a` names, and a sound backend is
/// refused where it is not among `backends`, those of the VM's QEMU. `list_audio` lists the host's
/// pinnable sound devices, to resolve a `--audio-input`/`--audio-output` device ([`resolve_audio_stream`]).
fn apply_set(
    vm: &mut Vm,
    a: &SetArgs,
    gpu: Option<vm::Gpu>,
    backends: &[String],
    host: Host,
    list_audio: &dyn Fn(&Option<String>, Host) -> crate::os::PinnableDevices,
) -> Result<()> {
    let c = &mut vm.config;
    let given = &a.settings;
    if let Some(threads) = given.threads_per_core {
        c.cpus = create::layout_of(c).cores.saturating_mul(threads);
        c.threads_per_core = Some(threads);
    }
    if let Some(n) = given.cpus {
        c.cpus = n;
        c.check_cpus()?;
    }
    if let Some(m) = &given.memory {
        c.memory_mib = parse_size_mib(m)?;
    }
    if let Some(g) = &given.graphics {
        let g = vm::Graphics::parse(g)?;
        if c.q35.is_none() && g != vm::Graphics::ReimsVgpu {
            bail!(
                "{}: an arm64 VM runs on reims-vgpu's own device, not {}",
                c.name,
                g.name()
            );
        }
        c.graphics = Some(g);
    }
    if let Some(d) = &a.disk_controller {
        let d = vm::DiskController::parse(d)?;
        match &mut c.q35 {
            Some(q) => q.disk_controller = Some(d),
            None => bail!("{}: --disk-controller is for x86-64 VMs", c.name),
        }
    }
    // A count given is checked against the graphics; one kept from reims-vgpu waits unused on
    // VMware SVGA, as the resolution does.
    given.display(&mut c.display)?;
    if given.displays.is_some() {
        c.display.check_on(c.graphics())?;
    }
    if let Some(g) = gpu {
        c.gpu = g;
    }
    if let Some(b) = given.logs {
        c.logs.enabled = b;
    }
    if let Some(l) = &a.log_level {
        c.logs.level = l.clone();
    }
    if let Some(b) = given.audio {
        c.audio.enabled = b;
    }
    if let Some(b) = &a.audio_backend {
        c.audio.backend = (b != "auto" && !b.is_empty()).then(|| b.clone());
    }
    // Each stream is resolved against the host's own devices, so nothing but off, default, or a
    // device the host really has can be saved: a typo, "none", an odd-cased "Off", an empty value
    // or a pasted description never becomes a silent pin to a device the person did not choose
    // ([`resolve_audio_stream`]).
    if let Some(s) = &a.audio_input {
        c.audio.input = resolve_audio_stream(
            "--audio-input",
            "microphone",
            s,
            &c.audio.backend,
            host,
            list_audio,
        )?;
    }
    if let Some(s) = &a.audio_output {
        c.audio.output = resolve_audio_stream(
            "--audio-output",
            "speaker",
            s,
            &c.audio.backend,
            host,
            list_audio,
        )?;
    }
    if let Some(n) = given.network {
        if n == vm::NetworkSetting::Bridged {
            crate::bridge::for_host(host)?;
        }
        c.network.set(n);
    }
    if let Some(p) = given.ssh_port {
        c.network.ssh_port = vm::ssh_port(p);
    }
    if let Some(f) = given.forwards()? {
        c.network.forwards = f;
    }
    if let Some(m) = &given.mac {
        c.network.mac = m.clone();
    }
    if let Some(b) = given.wireless {
        c.wireless = b;
    }
    if let Some(t) = a.stop_timeout {
        c.stop_timeout_secs = t;
    }
    if let Some(x) = &a.extra_args {
        c.extra_args = vm::split_args(x, "--extra-args")?;
    }
    // After the extra arguments, which may give one or no longer give one.
    if let Some(s) = &a.serial {
        c.set_serial(s)?;
    }
    for kv in &a.env {
        let (k, v) = vm::key_value(kv, "--env")?;
        if v.is_empty() {
            c.extra_env.remove(k);
        } else {
            c.extra_env.insert(k.into(), v.into());
        }
    }
    // Said now, not at the next start.
    if a.audio_backend.is_some() {
        runtime::refuse_no_backend(vm, backends)?;
    }
    Ok(())
}

/// What `set --serial` says of the number it changed in an arm64 VM's settings, from those `before` to
/// those `now`: the one macOS read until then, [`vm::QEMU_SERIAL`] where the settings named none, and
/// how to set it back. None where it stays.
fn serial_said(before: &vm::VmConfig, now: &vm::VmConfig) -> Option<String> {
    let of = |c: &vm::VmConfig| -> Option<String> {
        let saved = c.vmapple.as_ref()?.serial.clone();
        let given = c.serial_in_extra_args().map(String::from);
        Some((given.or(saved)).unwrap_or_else(|| vm::QEMU_SERIAL.into()))
    };
    let (had, has) = (of(before)?, of(now)?);
    let name = &now.name;
    (had != has).then(|| {
        format!(
            "{name}: its serial number was {had} and is now {has}. macOS reads it when the VM is \
             shut down and started again, not at a restart. reims-ctl set {name} --serial {had} \
             sets the old one back"
        )
    })
}

fn set(a: SetArgs, host: Host) -> Result<()> {
    let vm = Registry::load()?.open(&a.name)?;
    // Asked before the VM is held for the change: the host's Vulkan drivers and QEMU can take
    // seconds to answer.
    let gpu = a.settings.gpu.as_deref().map(resolve_gpu).transpose()?;
    let backends = match &a.audio_backend {
        Some(_) => install::qemu_binary(vm.config.profile)
            .map(|qemu| install::audio_backends(&qemu))
            .unwrap_or_default(),
        None => Vec::new(),
    };
    let webcam = (a.webcam.as_deref())
        .map(|w| resolve_webcam(w, vm.config.profile, host))
        .transpose()?;
    let (mut vm, before) = Vm::change(&vm.dir, |vm| {
        let mut before = vm.config.clone();
        if let Some(w) = webcam {
            vm.config.webcam = w.clone();
            before.webcam = w;
            let pinned: Vec<_> = vm.config.webcam.pinned().into_iter().collect();
            crate::usb::refuse_in_use_here(&pinned)?;
            crate::webcam::refuse_taken(vm)?;
        }
        apply_set(vm, &a, gpu, &backends, host, &|b, h| {
            crate::os::pinnable_devices(&b.clone().unwrap_or_else(|| host_audio_backend(h)))
        })?;
        if a.settings.wireless == Some(true) {
            crate::wireless::check_vm(vm, host)?;
        }
        Ok(before)
    })?;
    // A webcam changes now, and says so itself; the rest at the next start.
    let only_webcam = a.webcam.is_some() && before == vm.config;
    let note = if runtime::running(&vm) && !only_webcam {
        " (at its next start)"
    } else {
        ""
    };
    println!("{}: saved{note}", vm.name());
    if a.serial.is_some()
        && let Some(n) = serial_said(&before, &vm.config)
    {
        println!("{n}");
    }
    if a.settings.memory.is_some()
        && let Some(n) = memory_said(&vm, host)
    {
        println!("{n}");
    }
    if a.webcam.is_some() {
        for s in crate::webcam::follow(&vm, host)? {
            println!("{s}");
        }
        for s in crate::webcam::problems(&vm, host) {
            println!("{}: {s}", vm.name());
        }
    }
    let windows = host.os == crate::host::Os::Windows;
    if !a.settings.forwards.is_empty()
        && let Some(n) = firewall_note(&vm.config.network.forwards, windows)
    {
        println!("{}: {n}", vm.name());
    }
    if a.settings.network == Some(vm::NetworkSetting::Bridged) {
        set_up_bridge(&vm, host);
    }
    if a.settings.wireless == Some(true) {
        set_up_wireless(&vm, host);
    } else if a.settings.graphics.is_some() {
        tell_left_out(&vm, host);
    }
    // A graphics given makes the OpenCore image for it, where the VM is stopped; while it runs,
    // its next start makes one without reims-vgpu's kexts on another device, and one with this
    // reims-ctl's on reims-vgpu where it holds other builds; it warns of an image that lacks them
    // on reims-vgpu.
    if a.settings.graphics.is_some() && opencore::made_for_other_graphics(&vm) {
        let name = vm.name().to_string();
        let running = runtime::running(&vm);
        if !running {
            match opencore::renew_keeping(&mut vm, None, &mut |p| println!("{name}: {p}")) {
                Ok(s) => println!("{s}"),
                // Where it would lose the old image: update-opencore would make it new keeping
                // no old one.
                Err(e) if e.is::<opencore::KeepsImage>() => eprintln!(
                    "warning: {name}: its OpenCore image is made for other graphics, and a new one \
                     isn't made: {e:#}; reims-ctl set {name} --graphics {} then makes it",
                    a.settings.graphics.as_deref().unwrap_or_default()
                ),
                Err(e) => {
                    let first =
                        reims_util::before_update_opencore(reims_util::stale_note().as_deref());
                    eprintln!(
                        "warning: {name}: its OpenCore image is made for other graphics, and a \
                         new one couldn't be made ({e:#}): {first}reims-ctl update-opencore \
                         {name} makes it"
                    )
                }
            }
        } else if let Some(w) = opencore::missing_guest_kexts(&vm) {
            println!("{name}: {w}");
        } else if opencore::wifi_driver_note(&vm).is_some() {
            // Told below.
        } else if vm.config.graphics() == vm::Graphics::ReimsVgpu {
            println!(
                "{name}: its OpenCore image holds other builds of reims-vgpu's macOS drivers than \
                 this reims-ctl carries: its next start makes it a new one with these"
            );
        } else {
            println!(
                "{name}: its OpenCore image loads reims-vgpu's macOS drivers: its next start \
                 makes it a new one without them"
            );
        }
    }
    // After a new image for the graphics, which has it.
    if (a.settings.wireless == Some(true) || a.settings.graphics.is_some())
        && let Some(note) = opencore::wifi_driver_note(&vm)
    {
        println!("{}: {note}", vm.name());
    }
    show(&vm, host);
    Ok(())
}

fn gpus(host: Host) {
    match host.default_profile() {
        None => return println!("{}", crate::host::UNSUPPORTED),
        Some(p) if !p.gpu_choice(host) => {
            return println!(
                "A VM runs on this Mac's GPU, through Mesa's KosmicKrisp: there is none to choose"
            );
        }
        Some(_) => {}
    }
    let list = gpu::list();
    if list.is_empty() {
        let what = gpu::named_note().unwrap_or_else(|| match cfg!(windows) {
            true => "install your GPU's own driver, or restart if you have just updated it".into(),
            false => no_linux_gpu(),
        });
        return println!("No GPU found: {what}");
    }
    println!(
        "By default a VM gets the only GPU, or, of several, a discrete GPU before an integrated \
         one."
    );
    for (i, g) in list.iter().enumerate() {
        // A GPU whose probe went past its manifest is named by its IDs alone (crate::gpu).
        let file = if g.past_manifest {
            String::new()
        } else {
            format!("  {}", g.driver_file.display())
        };
        // Two GPUs of the same IDs are told apart by their PCI addresses (crate::gpu).
        let at = match (g.twin, &g.pci) {
            (true, Some(pci)) => format!(" at {pci}"),
            _ => String::new(),
        };
        println!(
            "{:>2}. {}  [{:04x}:{:04x}]{at}{file}",
            i + 1,
            g.name,
            g.vendor_id,
            g.device_id,
        );
    }
    println!("Give a VM one with: reims-ctl set NAME --gpu NUMBER");
    println!("{CROSSING}");
}

/// What a VM's window costs on a GPU that does not drive the screen, for `gpus` and the TUI's GPU
/// field (the library's `rt_window` logs the route each window takes).
pub const CROSSING: &str = "If your screen is plugged into a different GPU than the VM's, the \
                            window system copies every frame across to it over the VM's GPU's \
                            link: an RTX 3090 in a PCIe 3.0 x4 slot spends about 16 ms a frame \
                            on it at 3648 x 2039.";

/// `doctor`'s USB passthrough check: QEMU's usb-host, and the devices this user may open, which
/// fail the check only where a VM is given USB devices.
fn usb_check(profile: Profile) -> (bool, String) {
    // On Windows, with the backend QEMU's libusb opens them through, decided with the listing.
    #[cfg(windows)]
    let (devices, backend) = {
        let (devices, backend) = crate::usb::listing();
        (devices, format!(" via {}", backend.name()))
    };
    #[cfg(not(windows))]
    let (devices, backend) = (crate::usb::host_devices(), String::new());
    // Those QEMU can't open; not one holding a disk the host uses, which the guard refuses
    // whatever its driver.
    let closed: Vec<String> = devices
        .iter()
        .filter(|d| !d.usable() && d.holds().is_none())
        .map(|d| {
            #[cfg(windows)]
            {
                format!("{} [{}]", d.name, d.id())
            }
            #[cfg(not(windows))]
            {
                d.file().display().to_string()
            }
        })
        .collect();
    let used = Registry::load().is_ok_and(|reg| {
        reg.vms
            .iter()
            .filter_map(|e| Vm::load(&e.dir).ok())
            .any(|vm| !vm.config.usb.is_empty())
    });
    let usb_host = install::qemu_binary(profile)
        .ok()
        .and_then(|q| install::has_device(&q, "usb-host"));
    let unlisted = devices.is_empty().then(crate::usb::unlisted).flatten();
    usb_verdict(&devices, &closed, &backend, unlisted, used, usb_host)
}

/// [`usb_check`]'s answer from what it read: the host's devices (`backend` says what lists them),
/// those QEMU can't open, why none could be listed where none could, whether any VM is given a
/// USB device, and whether QEMU has usb-host where QEMU is there.
fn usb_verdict(
    devices: &[crate::usb::HostDevice],
    closed: &[String],
    backend: &str,
    unlisted: Option<String>,
    used: bool,
    usb_host: Option<bool>,
) -> (bool, String) {
    if usb_host == Some(false) {
        (
            !used,
            format!(
                "this QEMU has no usb-host, which passes USB devices through: {}, which gives \
                 you one with it",
                install::run_install_again()
            ),
        )
    } else if let Some(why) = unlisted {
        (!used, why)
    } else if devices.is_empty() {
        (
            true,
            format!("no devices plugged in, other than hubs{backend}"),
        )
    } else if closed.is_empty() {
        (
            true,
            format!(
                "{} to pass through{backend} (reims-ctl usb)",
                plural(devices.len(), "device")
            ),
        )
    } else {
        (
            !used,
            format!(
                "you can't open {} of the {} plugged in ({}): {}",
                closed.len(),
                plural(devices.len(), "device"),
                closed.join(", "),
                crate::usb::fix()
            ),
        )
    }
}

/// `reims-ctl usb`: this host's USB devices, or a VM's choice of them, changed by `add` and
/// `remove` first.
fn usb(host: Host, name: Option<&str>, add: &[String], remove: &[String], yes: bool) -> Result<()> {
    use crate::usb;
    if let Err(why) = usb::available(host) {
        bail!("{why}");
    }
    let devices = usb::host_devices();
    #[cfg(not(windows))]
    let devices = offer_usb_rules(devices);
    // Why none is listed, where QEMU's libusb, which lists them on Windows, can't be loaded.
    let unlisted = devices.is_empty().then(usb::unlisted).flatten();
    let Some(name) = name else {
        if !add.is_empty() || !remove.is_empty() {
            bail!("name the VM to give the devices to: reims-ctl usb NAME --add DEVICE");
        }
        if devices.is_empty() {
            println!("{}", usb::none_listed(unlisted));
            return Ok(());
        }
        for (i, r) in usb::rows(&[], &devices).iter().enumerate() {
            println!("{}", usb_line(i, None, r, &devices));
        }
        if let Some(why) = usb::below_list(&devices) {
            println!("{why}");
        }
        println!("Give a VM one with: reims-ctl usb NAME --add NUMBER");
        return Ok(());
    };
    let mut vm = Registry::load()?.open(name)?;
    if !add.is_empty() || !remove.is_empty() {
        // Each named in the list as it was, then turned over in the settings as they are.
        let rows = usb::rows(&vm.config.usb, &devices);
        let mut picks = Vec::new();
        // A device not plugged in, given by its IDs.
        let mut absent = Vec::new();
        for (arg, on) in add
            .iter()
            .map(|a| (a, true))
            .chain(remove.iter().map(|a| (a, false)))
        {
            let found = usb::find(&rows, arg);
            let by_id = vm::UsbDevice {
                id: arg.trim().to_ascii_lowercase(),
                port: None,
                name: String::new(),
                serial: None,
            };
            let r = match found {
                Ok(i) => &rows[i],
                Err(_) if on && by_id.ids().is_ok() => {
                    absent.push(by_id);
                    continue;
                }
                Err(e) => return Err(e),
            };
            match (r.chosen.is_some(), on) {
                (true, true) => println!("{name}: {} has it already", r.name()),
                (false, false) => println!("{name}: {} isn't the VM's", r.name()),
                (true, false)
                    if !yes
                        && runtime::running(&vm)
                        && usb::eject_first(name, r)
                            .is_some_and(|q| !confirm(&format!("{q} Take it back now?"))) =>
                {
                    println!("{name}: {} stays the VM's", r.name())
                }
                _ => picks.push(r.clone()),
            }
        }
        if !picks.is_empty() || !absent.is_empty() {
            let (saved, said) = usb::apply(&vm, |cur| {
                let mut c = picks
                    .iter()
                    .fold(cur.to_vec(), |c, r| usb::toggle(&c, &devices, r));
                for u in &absent {
                    if !c.contains(u) {
                        c.push(u.clone());
                    }
                }
                c
            })?;
            for s in said {
                println!("{s}");
            }
            vm = saved;
        }
    }
    let rows = usb::rows(&vm.config.usb, &devices);
    if rows.is_empty() || unlisted.is_some() {
        println!("{}", usb::none_listed(unlisted));
    }
    if rows.is_empty() {
        return Ok(());
    }
    for (i, r) in rows.iter().enumerate() {
        println!("{}", usb_line(i, Some(r.chosen.is_some()), r, &devices));
    }
    if let Some(why) = usb::below_list(&devices) {
        println!("{why}");
    }
    if add.is_empty() && remove.is_empty() {
        println!(
            "Give {name} one with: reims-ctl usb {name} --add NUMBER; take one back with --remove NUMBER"
        );
    }
    Ok(())
}

/// The camera `--webcam ARG` names for a VM of `profile`; `off` on any host.
fn resolve_webcam(arg: &str, profile: Profile, host: Host) -> Result<crate::webcam::Webcam> {
    use crate::webcam::{self, Webcam};
    if let Ok(Webcam::Off) = Webcam::parse(arg) {
        return Ok(Webcam::Off);
    }
    if let Err(why) = webcam::available(profile, host) {
        bail!("{why}");
    }
    webcam::choose(arg, &crate::usb::host_devices())
}

/// `reims-ctl webcams`: this host's USB cameras, and which one is `default` now.
fn webcams(host: Host) -> Result<()> {
    use crate::{usb, webcam};
    let profile = host.default_profile().context(crate::host::UNSUPPORTED)?;
    if let Err(why) = webcam::available(profile, host) {
        bail!("{why}");
    }
    let devices = usb::host_devices();
    if let Some(why) = devices.is_empty().then(usb::unlisted).flatten() {
        println!("{why}");
        return Ok(());
    }
    let (rows, first) = webcam::listed(&devices);
    if rows.is_empty() {
        println!("No USB webcam is plugged into this host.");
        return Ok(());
    }
    for (i, (r, why)) in rows.iter().enumerate() {
        let mark = match why {
            _ if first == Some(i) => " (default)".to_string(),
            Some(why) => format!(" ({why})"),
            None => String::new(),
        };
        println!("{}{mark}", usb_line(i, None, r, &devices));
    }
    println!("Give a VM one with: reims-ctl set NAME --webcam NUMBER");
    Ok(())
}

/// `reims-ctl disks`: this host's disks, or a VM's choice of them, changed by `add` and
/// `remove` first.
fn disks(host: Host, name: Option<&str>, add: &[String], remove: &[String]) -> Result<()> {
    use crate::disks;
    if host.os != crate::host::Os::Linux || host.default_profile() != Some(Profile::Q35X86_64) {
        bail!("{}", disks::ONLY);
    }
    let found = disks::host_disks();
    let Some(name) = name else {
        if !add.is_empty() || !remove.is_empty() {
            bail!("name the VM to give the disks to: reims-ctl disks NAME --add DISK");
        }
        let rows = disks::rows(&[], &found);
        if rows.is_empty() {
            println!("This host has no disks to list.");
            return Ok(());
        }
        for (i, r) in rows.iter().enumerate() {
            println!("{}", disk_line(i, None, r, &[]));
        }
        println!("Give a VM one with: reims-ctl disks NAME --add NUMBER");
        return Ok(());
    };
    let mut vm = Registry::load()?.open(name)?;
    if vm.config.q35.is_none() {
        bail!("{}", disks::ONLY);
    }
    let used = disks::HostUse::current();
    let own = disks::own_devs(&vm, &used);
    if !add.is_empty() || !remove.is_empty() {
        // Each named in the list as it was, then turned over in the settings as they are.
        let rows = disks::rows(&vm.config.host_disks, &found);
        let mut picks = Vec::new();
        for (arg, on) in add
            .iter()
            .map(|a| (a, true))
            .chain(remove.iter().map(|a| (a, false)))
        {
            let r = &rows[disks::find(&rows, arg)?];
            match (r.chosen.is_some(), on) {
                (true, true) => println!("{name}: {} is the VM's already", r.name()),
                (false, false) => println!("{name}: {} isn't the VM's", r.name()),
                _ => picks.push(r.clone()),
            }
        }
        if !picks.is_empty() {
            let (saved, said) = disks::apply(&vm, |cur| {
                picks
                    .iter()
                    .try_fold(cur.to_vec(), |c, r| disks::toggle(&c, r, &own))
            })?;
            for s in said {
                println!("{s}");
            }
            vm = saved;
        }
    }
    let rows = disks::rows(&vm.config.host_disks, &found);
    if rows.is_empty() {
        println!("This host has no disks to list.");
        return Ok(());
    }
    for (i, r) in rows.iter().enumerate() {
        println!("{}", disk_line(i, Some(r.chosen.is_some()), r, &own));
    }
    for p in disks::problems(&vm) {
        eprintln!("warning: {p}");
    }
    if add.is_empty() && remove.is_empty() {
        println!(
            "Give {name} one with: reims-ctl disks {name} --add NUMBER; take one back with --remove NUMBER"
        );
    }
    Ok(())
}

/// A line of `disks`' list: its number, whether the VM has it, its name and size, its file and
/// notes. `own` are the devices that hold the VM's images.
fn disk_line(i: usize, chosen: Option<bool>, r: &crate::disks::Row, own: &[(u32, u32)]) -> String {
    let notes = r.notes(own);
    let notes = match notes.is_empty() {
        true => String::new(),
        false => format!("  ({})", notes.join(", ")),
    };
    let (row, file) = (numbered(i, chosen, &r.name()), r.path());
    format!("{row}  {}{notes}", file.display())
}

/// A line of `usb`'s list: its number, whether the VM has it, its name, IDs and notes.
fn usb_line(
    i: usize,
    chosen: Option<bool>,
    r: &crate::usb::Row,
    devices: &[crate::usb::HostDevice],
) -> String {
    let notes = r.notes(devices);
    let notes = match notes.is_empty() {
        true => String::new(),
        false => format!("  {}", notes.join(", ")),
    };
    format!("{}  [{}]{notes}", numbered(i, chosen, r.name()), r.id())
}

/// How a line of either list starts: its number, whether the VM has it, where the list is a VM's,
/// and its name.
fn numbered(i: usize, chosen: Option<bool>, name: &str) -> String {
    let mark = match chosen {
        Some(true) => "[x] ",
        Some(false) => "[ ] ",
        None => "",
    };
    format!("{:>2}. {mark}{name}", i + 1)
}

/// doctor's line of the checkout reims-ctl was built from: whether its install is recorded, and
/// what an update of it follows.
fn checkout_line() -> (bool, String) {
    match install::Install::load() {
        Ok(Some(i)) => (
            true,
            format!(
                "{} at {}, following {}",
                i.repo.display(),
                i.commit,
                update::following(&i.repo)
            ),
        ),
        Ok(None) => (
            false,
            format!(
                "no install record: reims-ctl update needs {} to have run",
                install::INSTALL_SCRIPT
            ),
        ),
        Err(e) => (false, format!("{e:#}")),
    }
}

fn doctor(host: Host) -> Result<i32> {
    let service = &bluetooth_sharing::renewal;
    doctor_on(host, &runtime::host_kernel, &gpu::list, service, &mut |l| {
        println!("{l}");
        let min_ttl = Path::new(runtime::MIN_TTL_FILE);
        if l.contains(MIN_TTL_LINE) && runtime::min_ttl_ms(min_ttl).is_some_and(|ms| ms > 0) {
            println!("     {}", offer_min_ttl_off(min_ttl));
        }
    })
}

/// The host's audio backend, as a VM that names none takes it at a start
/// ([`install::default_audio_backend`]): the first QEMU on this host that answers gives the
/// backends it was built with; where none does, the default decides among the usual ones.
pub(crate) fn host_audio_backend(host: Host) -> String {
    let backends = Profile::supported_on(host)
        .iter()
        .find_map(|&p| install::qemu_binary(p).ok())
        .map(|q| install::audio_backends(&q))
        .unwrap_or_default();
    install::default_audio_backend(&backends, &crate::os::SoundHost::current())
}

/// `reims-ctl audio-devices`: the host sound devices a VM's microphone and speaker can be pinned
/// to. Only the Linux backends pin a device ([`qemu::backend_pins`]); macOS and Windows always
/// use the system default, which this says.
fn audio_devices(host: Host) -> Result<i32> {
    let backend = host_audio_backend(host);
    if !qemu::backend_pins(&backend) {
        println!(
            "this host's audio ({backend}) follows the system default; a specific device can't \
             be pinned here. Set a VM's microphone or speaker to off or default, such as\n  \
             reims-ctl set VM --audio-input off\nPinning a device needs a Linux host with \
             PipeWire, PulseAudio or ALSA."
        );
        return Ok(0);
    }
    let devices = crate::os::pinnable_devices(&backend);
    println!("host audio backend: {backend}");
    let show = |title: &str, which: &str, devs: &[crate::os::PinnableDevice]| {
        println!("\n{title} (reims-ctl set VM --audio-{which} NAME):");
        if devs.is_empty() {
            if let Some(tool) = devices.missing_tool {
                println!(
                    "  could not list the host's devices: {tool} is not installed, or is present \
                          but did not run (a PipeWire or PulseAudio host without pipewire-pulse). \
                          Install {tool} (in the package pulseaudio-utils or libpulse) and, with \
                          PipeWire, pipewire-pulse, to pin a device."
                );
            } else {
                println!("  none found");
            }
        }
        for d in devs {
            if d.description.is_empty() {
                println!("  {}", d.name);
            } else {
                println!("  {}  ({})", d.description, d.name);
            }
        }
    };
    show("microphones", "input", &devices.inputs);
    show("speakers", "output", &devices.outputs);
    println!(
        "\nThe name in parentheses is what to pass to --audio-input/--audio-output.\n\
         off records or plays silence; default follows the host's default device."
    );
    Ok(0)
}

/// [`doctor`]'s lines, on a host whose GPUs are `gpus`, for a report: it offers nothing.
pub fn doctor_lines(host: Host, gpus: &[gpu::GpuInfo]) -> String {
    doctor_checks(host, gpus).join("\n")
}

/// [`doctor_lines`], each by itself.
pub fn doctor_checks(host: Host, gpus: &[gpu::GpuInfo]) -> Vec<String> {
    let mut lines = Vec::new();
    let gpus = || gpus.to_vec();
    let service = &bluetooth_sharing::renewal;
    let mut line = |l| lines.push(l);
    if let Err(e) = doctor_on(host, &runtime::host_kernel, &gpus, service, &mut line) {
        lines.push(format!("{e:#}"));
    }
    lines
}

/// What [`doctor`] calls MGLRU's thrashing guard, which it offers to turn off after that line.
const MIN_TTL_LINE: &str = "lru_gen min_ttl_ms";

/// [`doctor`], with the running kernel's version read by `kernel`, a Linux host's GPUs listed by
/// `gpus`, what is told of a Bluetooth sharing or AirDrop service of an older install by `service`
/// ([`bluetooth_sharing::renewal`]) and each line given to `out`.
fn doctor_on(
    host: Host,
    kernel: &dyn Fn() -> Option<(u32, u32)>,
    gpus: &dyn Fn() -> Vec<gpu::GpuInfo>,
    service: &dyn Fn() -> Option<String>,
    out: &mut dyn FnMut(String),
) -> Result<i32> {
    let mut bad = 0;
    let mut line = |ok: bool, what: &str, detail: String| {
        if !ok {
            bad += 1;
        }
        let mark = if ok { "ok  " } else { "FAIL" };
        out(format!("{mark} {what}: {detail}"));
    };
    let profile = host.default_profile();
    line(
        profile.is_some(),
        "host",
        format!(
            "{host}{}",
            profile
                .map(|_| {
                    let profiles: Vec<_> =
                        Profile::supported_on(host).iter().map(|p| p.id()).collect();
                    format!(", runs {} VMs", profiles.join(" and "))
                })
                .unwrap_or_else(|| format!(": {}", crate::host::UNSUPPORTED))
        ),
    );
    line(
        true,
        "files",
        format!(
            "settings in {}, VMs and QEMU in {}",
            paths::tilde(&paths::config_dir()),
            paths::tilde(&paths::data_dir())
        ),
    );
    let Some(profile) = profile else { return Ok(1) };
    // The host's CPU, where it runs x86-64 VMs: one without AVX2 runs no macOS from 13 in them
    // (crate::host::AVX2_FROM_MACOS), which a create refuses.
    if Profile::supported_on(host).contains(&Profile::Q35X86_64)
        && let Some(avx2) = crate::host::has_avx2()
    {
        let cpu = crate::host::cpu_brand().unwrap_or_else(|| "the host's CPU".into());
        let detail =
            crate::host::without_avx2_from().unwrap_or_else(|| format!("{cpu}, with AVX2"));
        line(avx2, "cpu", detail);
    }
    // An arm64 Linux host's, on which KVM runs arm64 macOS itself.
    if let Some((ok, detail)) = crate::host::arm64_cpu_line(host) {
        line(ok, "cpu", detail);
    }
    let mut said = None;
    for &p in Profile::supported_on(host) {
        // The default profile's QEMU is "qemu", as it was before a host ran two.
        let what = if p == profile {
            "qemu".to_string()
        } else {
            format!("qemu for {} VMs", p.id())
        };
        let what = what.as_str();
        match install::qemu_binary(p) {
            Ok(q) => {
                let version = match install::qemu_version(&q) {
                    Ok(version) => version,
                    Err(why) => {
                        line(false, what, cant_start(&q, format!("{why:#}"), &mut said));
                        continue;
                    }
                };
                line(true, what, format!("{} ({version})", q.display()));
                let b = install::audio_backends(&q);
                line(
                    true,
                    "audio backends",
                    format!(
                        "{} (default {})",
                        b.join(", "),
                        install::default_audio_backend(&b, &crate::os::SoundHost::current())
                    ),
                );
            }
            Err(e) => line(false, what, format!("{e:#}")),
        }
    }
    if Profile::supported_on(host).contains(&Profile::VmappleArm64) {
        // What an arm64 VM boots on: Ambrosia, which a start downloads where it is missing, and
        // the configuration bundle of what this reims-ctl carries.
        line(
            true,
            "ambrosia",
            if crate::ambrosia::is_kept() {
                format!(
                    "{} {}",
                    crate::ambrosia::VERSION,
                    paths::tilde(&crate::ambrosia::path())
                )
            } else {
                format!(
                    "{} is not downloaded yet: an arm64 VM's start downloads it",
                    crate::ambrosia::VERSION
                )
            },
        );
        let carried = crate::prebuilt::carries_arm64();
        line(
            carried,
            "arm64 bundle",
            if carried {
                "the arm64 guest's kexts and the device's module for Ambrosia".into()
            } else {
                format!(
                    "this reims-ctl was built without the arm64 guest's kexts or the device's \
                     module for Ambrosia, which clang builds: {}",
                    install::install_again_with("clang")
                )
            },
        );
    }
    let source = update::Source::here();
    match source.and_then(|s| Ok((s.follows()?, s))) {
        Ok((Some(kind), _)) => line(
            true,
            "release",
            format!(
                "{}, following the {} releases",
                crate::release::VERSION,
                kind.noun()
            ),
        ),
        Ok((None, update::Source::Package(p))) => {
            line(
                true,
                "release",
                format!("{}, updated by {}", crate::release::VERSION, p.update),
            );
        }
        Ok((None, _)) => {
            let (ok, detail) = checkout_line();
            line(ok, "checkout", detail);
        }
        Err(e) => line(false, "release", format!("{e:#}")),
    }
    // The kernel a VM on reims-vgpu's GPU needs, under any accelerator; then KVM and the
    // library's needs, for the x86-64 VMs Linux runs; KVM and the GPU for the arm64 VMs arm64
    // Linux runs.
    let vms = registered_vms();
    if host.os == crate::host::Os::Linux
        && let Some(v) = kernel()
    {
        let problem = runtime::kernel_problem(v);
        line(
            problem.is_none(),
            "kernel",
            problem.unwrap_or_else(|| format!("Linux {}.{}", v.0, v.1)),
        );
    }
    // A Bluetooth sharing service an update of reims-vgpu left as it was, which only its own
    // install renews; never a failure, as VMs run with it.
    if host.os == crate::host::Os::Linux
        && let Some(older) = service()
    {
        line(true, "Bluetooth sharing", older);
    }
    let bridged = vms.iter().any(|vm| vm.config.network.is_bridged());
    if let Some((ok, detail)) = crate::bridge::doctor(host, bridged) {
        line(ok, "Bridge", detail);
    }
    let checked = || gpu::checked(&install::qemu_binary_or_default(profile));
    // A speed-up only, on NVIDIA where udmabuf opens (runtime::max_map_count): for the VM that
    // needs the most, or a new one.
    let map_count = |udmabuf: bool| {
        let n = runtime::host_max_map_count()?;
        let guests = (vms.iter()).map(|vm| (vm.config.memory_mib, vm.config.profile));
        let new = (create::default_memory_mib(profile, None), profile);
        let copies = udmabuf && runtime::host_has_nvidia();
        let page = crate::os::page_size();
        Some(runtime::map_count_line(n, guests, new, page, copies))
    };
    match host.os {
        crate::host::Os::Linux if profile.accel(host) == "kvm" && profile != Profile::Q35X86_64 => {
            let (ok, detail) = kvm_check(host, &vms);
            line(ok, "/dev/kvm", detail);
            let (udmabuf, detail) = udmabuf_check();
            line(udmabuf, "/dev/udmabuf", detail);
            if let Some(detail) = map_count(udmabuf) {
                line(true, "vm.max_map_count", detail);
            }
            let (ok, detail) = vulkan_line(&gpus(), checked(), &no_linux_gpu(), gpu::why_none);
            line(ok, "vulkan", detail);
            let (ok, detail) = usb_check(profile);
            line(ok, "usb", detail);
        }
        crate::host::Os::Linux if profile == Profile::Q35X86_64 => {
            let (ok, detail) = kvm_check(host, &vms);
            line(ok, "/dev/kvm", detail);
            let (udmabuf, detail) = udmabuf_check();
            line(udmabuf, "/dev/udmabuf", detail);
            if let Some(detail) = map_count(udmabuf) {
                line(true, "vm.max_map_count", detail);
            }
            // Never a failure, as the guest's drivers make up for a TSC the host doesn't trust.
            if let Some(source) = runtime::host_clock_source() {
                line(true, "clock", runtime::clock_note(&source));
            }
            // MGLRU's thrashing guard, told of above 0; never a failure, as VMs run with it.
            if let Some(ms) = runtime::min_ttl_ms(Path::new(runtime::MIN_TTL_FILE)) {
                let note = runtime::min_ttl_note(ms);
                line(true, MIN_TTL_LINE, note.unwrap_or(ms.to_string()));
            }
            let (ok, detail) = vulkan_line(&gpus(), checked(), &no_linux_gpu(), gpu::why_none);
            line(ok, "vulkan", detail);
            let (ok, detail) = usb_check(profile);
            line(ok, "usb", detail);
            let (ok, detail) = desktop_check(
                crate::host::has_screen(&Default::default()),
                "found",
                "neither WAYLAND_DISPLAY nor DISPLAY is set",
                &vms,
            );
            line(ok, "desktop session", detail);
        }
        // The Windows Hypervisor Platform, the GPUs, the sound devices and the desktop, for the
        // x86-64 and arm64 VMs Windows runs.
        #[cfg(windows)]
        crate::host::Os::Windows => windows_checks(host, &vms, &mut line),
        // A reims-ctl built for another OS never runs on Windows.
        #[cfg(not(windows))]
        crate::host::Os::Windows => {}
        // The Vulkan driver and loader that the library in a VM's QEMU loads, for the arm64 VMs a
        // Mac runs; the qemu line above fails where there is no QEMU.
        #[cfg(target_os = "macos")]
        crate::host::Os::Mac => {
            if let Ok(q) = install::qemu_binary(profile) {
                let (ok, detail) = mac_vulkan_check(&q);
                line(ok, "vulkan", detail);
            }
        }
        // A reims-ctl built for another OS never runs on a Mac.
        #[cfg(not(target_os = "macos"))]
        crate::host::Os::Mac => {}
        crate::host::Os::Linux | crate::host::Os::Other => {}
    }
    // What runs an arm64 VM in TCG's place, where the QEMU has such an accelerator; never a
    // failure, as TCG runs it without.
    let found = crate::engine::installed(Profile::VmappleArm64, host);
    if let Some(name) = &found.name {
        // Its sentence says where nobody has tried it on such a CPU.
        let says = match found.says.is_empty() {
            true => crate::engine::called(name).into(),
            false => found.says.clone(),
        };
        line(true, "accelerator", format!("for arm64 VMs: {says}"));
    } else if let Some(note) = crate::engine::refused_note(&found, "arm64 VMs run") {
        line(true, "accelerator", note);
    }
    // reims-ctl's own window, which ends without a word where the desktop lacks a library of its.
    #[cfg(target_os = "linux")]
    if crate::app_entry::has_window()
        && let Some(note) = install::window_note()
    {
        line(false, "window", note);
    }
    if profile == Profile::Q35X86_64 {
        // What makes a new VM's OpenCore image, with its OVMF, and downloads its installer.
        match reims_util::binary() {
            Ok(b) => {
                let v = reims_util::version(&b);
                let stale = reims_util::stale(&b);
                line(
                    v.is_some() && stale.is_none(),
                    "reims-util",
                    match (v, stale) {
                        (Some(_), Some(stale)) => stale,
                        (Some(v), None) => format!("{} ({v})", b.display()),
                        (None, _) => format!(
                            "{} does not run: delete it, then {}, which installs it",
                            b.display(),
                            install::run_install_again()
                        ),
                    },
                );
            }
            Err(e) => line(false, "reims-util", format!("{e:#}")),
        }
    }
    Ok(if bad == 0 { 0 } else { 1 })
}

/// doctor's vulkan line on Linux and Windows: `gpus`, and a failure where there are none, which
/// `none` says what to do about; where every one is a CPU implementation; and where `checked`, the
/// library's own check of them ([`gpu::checked`]), if there is one, finds no GPU a VM can run on.
/// `closed` says so of a GPU that may be there though no driver names it ([`gpu::why_none`]).
fn vulkan_line(
    gpus: &[gpu::GpuInfo],
    checked: Option<Vec<gpu::Checked>>,
    none: &str,
    closed: fn() -> Option<String>,
) -> (bool, String) {
    let none = || closed().unwrap_or_else(|| none.to_string());
    if gpus.is_empty() {
        return (false, format!("no GPU found: {}", none()));
    }
    let labels: Vec<String> = gpus.iter().map(|g| g.label()).collect();
    let labels = labels.join("; ");
    let why = checked.and_then(|devices| gpu::no_usable_gpu(&devices, closed).map(|(why, _)| why));
    if gpus.iter().all(|g| g.kind == "cpu") {
        let why = why.unwrap_or_else(|| format!("no GPU was found: {}", none()));
        return (
            false,
            format!("{labels}: VMs are drawn on the CPU, which is very slow, as {why}"),
        );
    }
    match why {
        Some(why) => (
            false,
            format!("{labels}: no VM can run on a GPU here, as {why}"),
        ),
        None => (true, labels),
    }
}

/// What doctor says to do on Linux where no GPU is found.
fn no_linux_gpu() -> String {
    format!(
        "install your GPU's Vulkan driver and the Vulkan loader, libvulkan.so.1{}, or restart if \
         you have just updated them",
        install::vulkan_driver_note()
    )
}

/// Whether this user can open /dev/kvm, and what doctor says of it.
fn kvm_check(host: Host, vms: &[Vm]) -> (bool, String) {
    let opened = crate::host::open_kvm();
    let rootstock = opened.is_err() && crate::engine::wants_kvm(host);
    kvm_line(host, opened, vms, rootstock)
}

/// doctor's /dev/udmabuf line, on any Linux host: a failure where the library can't open it
/// ([`runtime::udmabuf_problem`]), as a start warns.
fn udmabuf_check() -> (bool, String) {
    match runtime::udmabuf_problem() {
        None => (true, "usable".into()),
        Some(problem) => (false, problem),
    }
}

/// doctor's /dev/kvm line, `opened` how its open went: a failure only where a VM this host runs
/// needs KVM ([`needs_kvm`]). On x86-64 Linux arm64 VMs start without it, on TCG, and where the installed
/// QEMU has Rootstock, which runs on KVM (`rootstock`, [`crate::engine::wants_kvm`]), it says that they
/// are several times slower so.
pub(crate) fn kvm_line(
    host: Host,
    opened: std::io::Result<()>,
    vms: &[Vm],
    rootstock: bool,
) -> (bool, String) {
    let fix = |e: &std::io::Error| crate::host::kvm_fix(host, e);
    match opened {
        Ok(()) => (true, "usable".into()),
        Err(e) if needs_kvm(host, vms) => (false, format!("{e}: {}", fix(&e))),
        Err(e) if rootstock => (
            true,
            format!(
                "{e}, so arm64 VMs run on TCG, QEMU's own emulator, several times slower. With it \
                 they run on Rootstock: {}",
                fix(&e)
            ),
        ),
        Err(e) => {
            let on_kvm: Vec<&str> = Profile::supported_on(host)
                .iter()
                .filter(|p| p.accel(host) == "kvm")
                .map(|p| p.id())
                .collect();
            (
                true,
                format!(
                    "{e}, and no VM here runs on KVM: {} VMs would, so for one, {}",
                    on_kvm.join(" and "),
                    fix(&e)
                ),
            )
        }
    }
}

/// Whether a VM this host runs needs KVM: one of `vms` whose profile runs on it here, or, with no
/// VMs yet, the one a create makes, of the host's default profile.
fn needs_kvm(host: Host, vms: &[Vm]) -> bool {
    let kvm = |p: Profile| p.accel(host) == "kvm";
    if vms.is_empty() {
        return host.default_profile().is_some_and(kvm);
    }
    vms.iter().any(|vm| kvm(vm.config.profile))
}

/// Whether a VM this Windows host runs needs WHPX: one of `vms` whose profile runs on WHPX, or,
/// with no VMs yet, the default profile (`q35-x86_64`). Arm64 VMs run without WHPX, on TCG.
#[cfg(windows)]
fn needs_whpx(host: Host, vms: &[Vm]) -> bool {
    let whpx = |p: Profile| p.accel(host) == "whpx";
    if vms.is_empty() {
        return host.default_profile().is_some_and(whpx);
    }
    vms.iter().any(|vm| whpx(vm.config.profile))
}

/// doctor's line of the Windows Hypervisor Platform, whose answer is `whpx`
/// (`crate::os::whpx_present`): a failure where a VM can't start without it (`required`). Where none
/// needs it, it says what runs arm64 VMs without it, and what turns it on where the installed QEMU has
/// Rootstock, which runs on it (`rootstock`, [`crate::engine::wants_hypervisor_platform`]).
#[cfg(any(windows, test))]
pub(crate) fn hypervisor_line(
    whpx: Option<bool>,
    required: bool,
    rootstock: bool,
) -> (bool, String) {
    let Some(problem) = crate::host::whpx_problem(whpx) else {
        return (true, "on, with a hypervisor running".into());
    };
    let is = match whpx {
        Some(_) => "on, with no hypervisor running",
        None => "off",
    };
    let detail = match (required, rootstock) {
        (true, _) => problem.into(),
        (false, true) => {
            let mend = match whpx {
                Some(_) => {
                    "restart Windows if you have just turned it on; otherwise turn virtualization \
                     (VT-x or AMD-V) on in the PC's firmware settings"
                }
                None => "turn it on in Windows Features (optionalfeatures), then restart Windows",
            };
            format!(
                "{is}, so arm64 VMs run on TCG, QEMU's own emulator. With it they run on Rootstock: \
                 {mend}"
            )
        }
        (false, false) if whpx.is_some() => format!("{is}; arm64 VMs run on TCG without it"),
        (false, false) => format!(
            "{is}; arm64 VMs run on TCG without it (x86-64 VMs need Windows Hypervisor Platform)"
        ),
    };
    (!required, detail)
}

/// The Vulkan driver and loader the library's rt platform loads on a Mac, Mesa's KosmicKrisp and
/// the Vulkan loader, by what doctor calls each and its file's name, as
/// crates/reims-vgpu-vulkan/src/os/macos/rt_driver.rs names them.
#[cfg(any(target_os = "macos", all(test, unix)))]
const MAC_VULKAN: [(&str, &str); 2] = [
    ("KosmicKrisp", "libvulkan_kosmickrisp.dylib"),
    ("loader", "libvulkan.1.dylib"),
];

/// doctor's Vulkan line on a Mac, of the QEMU binary `qemu`. The library in it loads each of
/// [`MAC_VULKAN`] from beside the binary or from `../lib`, the first there (rt_driver.rs), where
/// scripts/install-ctl.sh and `make qemu` put links to the files of Homebrew's mesa and
/// vulkan-loader, and a release archive the files themselves. Ok where both are there, naming each link's file; a failure naming each
/// link whose file is missing, as mesa's is until it is installed, and each not there at all, as
/// an install leaves KosmicKrisp before macOS 26, whose mesa has none. Without KosmicKrisp the
/// library finds no GPU device it can use, and a VM does not start.
#[cfg(any(target_os = "macos", all(test, unix)))]
pub fn mac_vulkan_check(qemu: &Path) -> (bool, String) {
    let bin = qemu.parent().unwrap_or(Path::new(""));
    let lib = bin.parent().unwrap_or(bin).join("lib");
    let mut found = Vec::new();
    let mut broken = Vec::new();
    for (what, name) in MAC_VULKAN {
        let places = [bin.join(name), lib.join(name)];
        if let Some(p) = places.iter().find(|p| p.exists()) {
            let file = std::fs::read_link(p).unwrap_or_else(|_| p.clone());
            found.push(format!("{what}, {}", file.display()));
        } else if let Some((p, file)) = places
            .iter()
            .find_map(|p| Some((p, std::fs::read_link(p).ok()?)))
        {
            broken.push(format!(
                "{} links to {}, which is missing",
                p.display(),
                file.display()
            ));
        } else {
            broken.push(format!("no {name} beside QEMU or in {}", lib.display()));
        }
    }
    if broken.is_empty() {
        return (true, found.join("; "));
    }
    (
        false,
        format!(
            "{}: {} (VMs run on mesa's KosmicKrisp Vulkan driver, which needs macOS 26 or later)",
            broken.join("; "),
            install::mac_vulkan_install()
        ),
    )
}

/// doctor's checks of a Windows host, each a `line`.
#[cfg(windows)]
fn windows_checks(host: Host, vms: &[Vm], line: &mut dyn FnMut(bool, &str, String)) {
    let (ok, detail) = hypervisor_line(
        crate::os::whpx_present(),
        needs_whpx(host, vms),
        crate::engine::wants_hypervisor_platform(host),
    );
    line(ok, "hypervisor platform", detail);
    let gpus = gpu::list();
    let qemu = host.default_profile().map(install::qemu_binary_or_default);
    let (ok, detail) = vulkan_line(
        &gpus,
        qemu.and_then(|qemu| gpu::checked(&qemu)),
        "install your GPU's own driver, whose Vulkan the VMs use, or restart if you have just \
         updated it",
        gpu::why_none,
    );
    line(ok, "vulkan", detail);
    let sound = crate::os::sound_devices();
    line(
        true,
        "sound",
        match (sound.output, sound.input) {
            (true, true) => "an output device and a recording device".into(),
            (true, false) => "no recording device (a microphone): VMs record silence".into(),
            (false, true) => "no output device: VMs are silent until you connect one".into(),
            (false, false) => "no output device: VMs are silent until you connect one; no \
                               recording device (a microphone): VMs record silence"
                .into(),
        },
    );
    let (ok, detail) = usb_check(Profile::Q35X86_64);
    line(ok, "usb", detail);
    let (ok, detail) = desktop_check(
        crate::host::has_screen(&Default::default()),
        "a signed-in desktop, where a VM's window opens",
        "this is no signed-in desktop's session (a service's or an SSH login's)",
        &registered_vms(),
    );
    line(ok, "desktop", detail);
}

/// The VMs this user has whose settings read.
fn registered_vms() -> Vec<Vm> {
    Registry::load()
        .map(|reg| {
            reg.vms
                .iter()
                .filter_map(|e| Vm::load(&e.dir).ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Downloads the Ambrosia this reims-ctl boots arm64 VMs on where one of `vms` is one and it is not
/// kept, so that its next start needs no network. What could not be downloaded, which that start
/// then does.
fn fetch_ambrosia(vms: &[Vm]) -> Option<String> {
    let arm64 = |vm: &Vm| vm.config.profile == Profile::VmappleArm64;
    if !vms.iter().any(arm64) {
        return None;
    }
    let e = crate::ambrosia::image().err()?;
    Some(format!(
        "The arm64 VMs' firmware was not downloaded: {e:#}. The next start of one downloads it, \
         which needs the network."
    ))
}

/// What the new reims-ctl does as an update of a prebuilt release ends, on a host with `vms`, and
/// tells `out`: [`fetch_ambrosia`], which VMs run on with an older monitor
/// ([`crate::engine::old_monitor`]) but for those the old reims-ctl named already
/// ([`crate::suspend::left_by_an_update`]), then the renewal of older `services`.
fn after_an_update(vms: &[Vm], services: &Services, out: &mut dyn FnMut(String)) {
    fetch_ambrosia(vms).into_iter().for_each(&mut *out);
    (vms.iter())
        .filter(|vm| crate::suspend::left_by_an_update(vm).is_none())
        .filter_map(|vm| crate::engine::old_monitor(vm, Host::current()))
        .for_each(&mut *out);
    services.renew(out);
}

/// Whether the VM's start opens the library's window: on reims-vgpu's own device, unless its
/// variables give `REIMS_VGPU_WINDOW=0`, which keeps QEMU's device headless.
fn opens_window(vm: &Vm) -> bool {
    let env = &vm.config.extra_env;
    let headless = env.get("REIMS_VGPU_WINDOW").is_some_and(|v| v == "0");
    vm.config.graphics().library() && !headless
}

/// doctor's line on a QEMU, `q`, that can't start, for `why`. A host's two QEMUs lack the same
/// libraries, so what to install is `said` with the first of them alone.
fn cant_start(q: &Path, why: String, said: &mut Option<String>) -> String {
    if said.as_ref() == Some(&why) {
        return format!("{} can't start either, for the same reason", q.display());
    }
    let line = format!("{} can't start: {why}", q.display());
    *said = Some(why);
    line
}

/// doctor's line on the desktop a VM's window opens on, `session` whether this process has one:
/// a failure only where a VM of `vms` would open a window and finds no screen (its own
/// variables can name one). A host whose VMs run headless, or that has none yet, needs none.
fn desktop_check(session: bool, found: &str, missing: &str, vms: &[Vm]) -> (bool, String) {
    if session {
        return (true, found.into());
    }
    let blind: Vec<&str> = vms
        .iter()
        .filter(|vm| opens_window(vm) && !crate::host::has_screen(&vm.config.extra_env))
        .map(|vm| vm.name())
        .collect();
    match blind.as_slice() {
        [] if vms.is_empty() => (
            true,
            format!("{missing}: a VM's window needs a desktop session, and there are no VMs yet"),
        ),
        [] => (
            true,
            format!(
                "{missing}, and no VM here needs one: each runs headless or names a screen in its \
                 variables"
            ),
        ),
        _ => (
            false,
            format!(
                "{missing}, and {} open{} a window, which needs a desktop session: start {} from \
                 one, or headless (reims-ctl start NAME --headless)",
                blind.join(", "),
                if blind.len() == 1 { "s" } else { "" },
                if blind.len() == 1 { "it" } else { "them" },
            ),
        ),
    }
}

/// `n` of `what`: 1 device, 2 devices.
fn plural(n: usize, what: &str) -> String {
    if n == 1 {
        format!("1 {what}")
    } else {
        format!("{n} {what}s")
    }
}

#[cfg(test)]
mod settings_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testenv::Env;

    /// A stop that is never to power the VM off is not also told to.
    #[test]
    fn a_stop_without_power_off_cannot_also_force_it() {
        let args = ["ctl", "stop", "mac", "--timeout", "60", "--no-power-off"];
        assert!(matches!(
            Cli::try_parse_from(args).unwrap().command,
            Some(Cmd::Stop {
                force: false,
                no_power_off: true,
                timeout: Some(60),
                ..
            })
        ));
        assert!(Cli::try_parse_from(args.into_iter().chain(["--force"])).is_err());
    }

    /// A script tells a stop that cut the VM's power, unasked, from one macOS shut down for.
    #[test]
    fn a_stop_that_cut_the_power_unasked_exits_with_3() {
        use runtime::Off;
        assert_eq!(stop_status(Off::Shut, false), 0);
        assert_eq!(stop_status(Off::Cut, false), 3);
        assert_eq!(stop_status(Off::Cut, true), 0);
    }

    /// An arm64 VM whose first boot is left stands stopped for that in `list --json`, not for a
    /// crash, which its log alone tells of; any other VM for what its log tells.
    #[test]
    fn a_list_says_a_first_boot_is_left_not_that_qemu_crashed() {
        use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
        let env = Env::new("list-first-boot");
        let vm = Vm {
            dir: env.root.join("t"),
            config: vm::tests::x86_64_config(),
        };
        std::fs::create_dir_all(vm.logs_dir()).unwrap();
        let log = "exec qemu -trace qemu_system_shutdown_request\n----\n";
        std::fs::write(vm.qemu_log(), log).unwrap();
        let crashed = stopped_why(&vm).unwrap();
        assert!(
            crashed.starts_with("QEMU ended without shutting it down"),
            "{crashed}"
        );
        for f in [EACS_ISC, EACS_AUX] {
            std::fs::write(vm.dir.join(f), "x").unwrap();
        }
        assert_eq!(
            stopped_why(&vm).as_deref(),
            Some("its first boot is unfinished: reims-ctl start t finishes it")
        );
        // What the library died of is told beside it, as in a report.
        let fatal = format!("{}rt-device-lost", runtime::FATAL);
        std::fs::write(vm.qemu_log(), format!("{log}{fatal}\n")).unwrap();
        let left = format!("unfinished: reims-ctl start t finishes it. Its last run: {fatal}");
        assert_eq!(stopped_why(&vm), Some(format!("its first boot is {left}")));
        assert_eq!(
            runtime::state_line(&vm, None, None),
            format!("stopped, its first boot {left}")
        );
    }

    /// A start from the command line says nothing more of a window that shows, or of one no
    /// window system lets open; it says that it runs headless, why none shows where reims-vgpu
    /// said, and that it has not shown yet, each with the command that shows the screen in the
    /// terminal
    #[test]
    fn a_start_says_why_its_window_shows_nothing() {
        use runtime::StartWindow;
        assert_eq!(window_line("t", &StartWindow::Open), None);
        assert_eq!(window_line("t", &StartWindow::None(None)), None);
        let view = "`reims-ctl view t` shows its screen in the terminal";
        assert_eq!(
            window_line("t", &StartWindow::Headless),
            Some(format!("t: headless, with no window: {view}"))
        );
        assert_eq!(
            window_line("t", &StartWindow::None(Some("this GPU cannot".into()))),
            Some(format!("t: no window: this GPU cannot; {view}"))
        );
        let off = window_line("t", &StartWindow::OffScreen).unwrap();
        assert!(
            off.contains("off the screen") && off.ends_with(view),
            "{off}"
        );
        assert_eq!(
            window_line("t", &StartWindow::NotShown),
            Some(format!("t: its window has not shown yet; {view}"))
        );
    }

    /// doctor's USB line says why the host's USB devices can't be listed, where QEMU's libusb,
    /// which lists them on Windows, can't be loaded, failing only where a VM is given a device;
    /// it says none is plugged in only where the listing found none.
    #[test]
    fn doctor_says_qemu_is_missing_and_not_that_no_usb_device_is_plugged_in() {
        let why = "QEMU is not installed (q is missing): run the install";
        let verdict = |unlisted: Option<&str>, used| {
            usb_verdict(
                &[],
                &[],
                " via WinUSB",
                unlisted.map(String::from),
                used,
                None,
            )
        };
        assert_eq!(verdict(Some(why), false), (true, why.to_string()));
        assert_eq!(verdict(Some(why), true), (false, why.to_string()));
        assert_eq!(
            verdict(None, true),
            (
                true,
                "no devices plugged in, other than hubs via WinUSB".to_string()
            )
        );
    }

    /// doctor's kernel line fails on Linux 7.1, naming the 7.2 a VM on reims-vgpu's GPU needs,
    /// and is ok on 7.3.
    #[test]
    fn doctor_fails_linux_7_1_on_its_kernel_line() {
        let _env = Env::new("doctor-kernel");
        let host = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::Aarch64,
        };
        let kernel_line = |v: (u32, u32)| {
            let mut lines = Vec::new();
            doctor_on(host, &move || Some(v), &Vec::new, &|| None, &mut |l| {
                lines.push(l)
            })
            .unwrap();
            lines.into_iter().find(|l| l.contains(" kernel: "))
        };
        let old = kernel_line((7, 1)).unwrap_or_default();
        assert!(
            old.starts_with("FAIL kernel: this host runs Linux 7.1,"),
            "{old}"
        );
        assert!(old.contains("Linux 7.2 or later"), "{old}");
        assert_eq!(
            kernel_line((7, 3)).as_deref(),
            Some("ok   kernel: Linux 7.3")
        );
    }

    /// doctor names a sharing service of an older install on Linux, with the command that renews it,
    /// whether or not a VM has wireless on, and does not fail for it; it says nothing where the
    /// service is this install's or not there, nor on another host.
    #[test]
    fn doctor_names_an_older_bluetooth_sharing_service() {
        use crate::host::{Arch, Os};
        let _env = Env::new("doctor-old-service");
        let told = "this host's Bluetooth sharing service is from an earlier version of \
                    reims-vgpu: reims-ctl bluetooth-sharing install renews it";
        let lines = |os, older: Option<&str>| {
            let host = Host {
                os,
                arch: Arch::X86_64,
            };
            let mut lines = Vec::new();
            let service = || older.map(String::from);
            let kernel = || Some((7, 3));
            doctor_on(host, &kernel, &Vec::new, &service, &mut |l| lines.push(l)).unwrap();
            lines.retain(|l| l.contains("Bluetooth"));
            lines
        };
        let named = format!("ok   Bluetooth sharing: {told}");
        assert_eq!(lines(Os::Linux, Some(told)), [named]);
        assert!(lines(Os::Linux, None).is_empty());
        assert!(lines(Os::Windows, Some(told)).is_empty());
    }

    /// doctor looks at /dev/udmabuf on an arm64 Linux host as on an x86-64 one: a start on either
    /// warns where it doesn't open.
    #[test]
    fn doctor_looks_at_udmabuf_on_every_linux_host() {
        let _env = Env::new("doctor-udmabuf");
        for arch in [crate::host::Arch::Aarch64, crate::host::Arch::X86_64] {
            let host = Host {
                os: crate::host::Os::Linux,
                arch,
            };
            let mut lines = Vec::new();
            doctor_on(host, &|| Some((7, 3)), &Vec::new, &|| None, &mut |l| {
                lines.push(l)
            })
            .unwrap();
            let found: Vec<&String> = (lines.iter())
                .filter(|l| l.contains(" /dev/udmabuf: "))
                .collect();
            assert_eq!(found.len(), 1, "{arch:?}: {lines:?}");
        }
    }

    /// doctor's Vulkan line on a Mac, of a QEMU whose ../lib links to stand-ins of Homebrew's
    /// mesa and vulkan-loader, as an install's do: a failure naming the
    /// link to mesa's missing KosmicKrisp, as on a Mac without mesa; ok with both, naming each
    /// link's file; both broken links named with the fix once; a driver not there at all, as an
    /// install leaves it before macOS 26, named; and one beside the binary taken first, as the
    /// library takes it.
    #[cfg(unix)]
    #[test]
    fn doctor_s_mac_vulkan_line_fails_a_link_to_a_missing_file() {
        let env = Env::new("doctor-mac-vulkan");
        let qemu = env.root.join("qemu/bin/qemu-system-aarch64");
        let lib = env.root.join("qemu/lib");
        let driver = env.root.join("opt/mesa/lib/libvulkan_kosmickrisp.dylib");
        let loader = env.root.join("opt/vulkan-loader/lib/libvulkan.1.dylib");
        let (driver_link, loader_link) = (
            lib.join("libvulkan_kosmickrisp.dylib"),
            lib.join("libvulkan.1.dylib"),
        );
        std::fs::create_dir_all(qemu.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::write(&qemu, "").unwrap();
        std::os::unix::fs::symlink(&driver, &driver_link).unwrap();
        std::os::unix::fs::symlink(&loader, &loader_link).unwrap();
        let put = |file: &Path| {
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, "").unwrap();
        };
        let fix = format!(
            "{} (VMs run on mesa's KosmicKrisp Vulkan driver, which needs macOS 26 or later)",
            install::mac_vulkan_install()
        );
        let missing = |link: &Path, file: &Path| {
            format!(
                "{} links to {}, which is missing",
                link.display(),
                file.display()
            )
        };
        put(&loader);
        assert_eq!(
            mac_vulkan_check(&qemu),
            (false, format!("{}: {fix}", missing(&driver_link, &driver)))
        );
        put(&driver);
        assert_eq!(
            mac_vulkan_check(&qemu),
            (
                true,
                format!(
                    "KosmicKrisp, {}; loader, {}",
                    driver.display(),
                    loader.display()
                )
            )
        );
        std::fs::remove_file(&driver).unwrap();
        std::fs::remove_file(&loader).unwrap();
        assert_eq!(
            mac_vulkan_check(&qemu),
            (
                false,
                format!(
                    "{}; {}: {fix}",
                    missing(&driver_link, &driver),
                    missing(&loader_link, &loader)
                )
            )
        );
        std::fs::remove_file(&driver_link).unwrap();
        put(&loader);
        assert_eq!(
            mac_vulkan_check(&qemu),
            (
                false,
                format!(
                    "no libvulkan_kosmickrisp.dylib beside QEMU or in {}: {fix}",
                    lib.display()
                )
            )
        );
        let beside = qemu.with_file_name("libvulkan_kosmickrisp.dylib");
        put(&beside);
        assert_eq!(
            mac_vulkan_check(&qemu),
            (
                true,
                format!(
                    "KosmicKrisp, {}; loader, {}",
                    beside.display(),
                    loader.display()
                )
            )
        );
    }

    /// On an x86-64 host without AVX2 (a fake of its CPU's features), doctor fails its cpu line,
    /// naming AVX2, every macOS from 13 and the CPU; with AVX2 the line is ok.
    #[test]
    fn doctor_fails_a_cpu_without_avx2_on_its_cpu_line() {
        let _env = Env::new("doctor-avx2");
        let host = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let ivy = "Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz";
        let cpu_line = |avx2| {
            let mut lines = Vec::new();
            crate::host::tests::with_cpu_brand(Some(ivy), || {
                crate::host::tests::with_avx2(Some(avx2), || {
                    doctor_on(host, &|| Some((7, 3)), &Vec::new, &|| None, &mut |l| {
                        lines.push(l)
                    })
                    .unwrap()
                })
            });
            lines
                .into_iter()
                .find(|l| l.contains(" cpu: "))
                .unwrap_or_default()
        };
        let without = cpu_line(false);
        assert!(
            without.starts_with("FAIL cpu: x86-64 macOS 13 and later need"),
            "{without}"
        );
        assert!(
            without.contains(ivy) && without.contains("AVX2"),
            "{without}"
        );
        assert_eq!(cpu_line(true), format!("ok   cpu: {ivy}, with AVX2"));
    }

    /// On an arm64 Linux host doctor fails a CPU without pointer authentication on its cpu line, as
    /// a create refuses it, and names one that has it.
    #[test]
    fn doctor_fails_an_arm64_cpu_without_pointer_authentication() {
        use crate::host::tests::{ARMV8_2, ARMV9, with_arm64_features};
        let _env = Env::new("doctor-arm64-cpu");
        let host = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::Aarch64,
        };
        let cpu_line = |features| {
            let mut lines = Vec::new();
            with_arm64_features(features, || {
                doctor_on(host, &|| Some((7, 3)), &Vec::new, &|| None, &mut |l| {
                    lines.push(l)
                })
                .unwrap()
            });
            (lines.into_iter())
                .find(|l| l.contains(" cpu: "))
                .unwrap_or_default()
        };
        let without = cpu_line(ARMV8_2);
        assert!(
            without.starts_with("FAIL cpu: arm64 macOS needs a CPU with pointer authentication"),
            "{without}"
        );
        assert_eq!(
            cpu_line(ARMV9),
            "ok   cpu: pointer authentication and LSE atomics"
        );
    }

    /// A QEMU that can't start fails its line, which says what QEMU said and the way on.
    #[test]
    fn doctor_fails_a_qemu_that_cannot_start() {
        let env = Env::new("doctor-qemu-dead");
        let host = Host::current();
        let profile = host.default_profile().unwrap();
        let bin = env.root.join("qemu").join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let script = "#!/bin/sh\necho \"$0: error while loading shared libraries: libfdt.so.1: \
                      cannot open shared object file\" >&2\nexit 127\n";
        let qemu = crate::testenv::program(&bin.join(profile.qemu_binary()), script);
        env.set("REIMS_CTL_QEMU", &qemu);
        let fails = || {
            let mut lines = Vec::new();
            let code = doctor_on(host, &|| Some((7, 3)), &Vec::new, &|| None, &mut |l| {
                lines.push(l)
            })
            .unwrap();
            assert_ne!(code, 0);
            let line = lines.iter().find(|l| l.contains(" qemu: ")).unwrap();
            let start = format!("FAIL qemu: {} can't start: ", qemu.display());
            assert!(line.starts_with(&start), "{line}");
            assert!(
                !lines.iter().any(|l| l.contains("audio backends")),
                "{lines:?}"
            );
            line.clone()
        };
        assert!(fails().contains("Run reims-ctl update"));
        std::fs::write(env.root.join("THIRD-PARTY.txt"), "").unwrap();
        assert!(fails().contains("QEMU needs a library this system doesn't have, libfdt.so.1."));
    }

    /// A host's second QEMU that lacks what the first does says so without the packages again; one
    /// with a reason of its own names it.
    #[test]
    fn doctor_names_what_two_qemus_lack_once() {
        let mut said = None;
        let mut line = |q: &str, why: &str| cant_start(Path::new(q), why.into(), &mut said);
        let lacks = "QEMU needs a library: sudo apt install libfdt1";
        assert_eq!(
            line("/q/x86", lacks),
            format!("/q/x86 can't start: {lacks}")
        );
        assert_eq!(
            line("/q/arm", lacks),
            "/q/arm can't start either, for the same reason"
        );
        assert_eq!(line("/q/arm", "gone"), "/q/arm can't start: gone");
    }

    /// `create --help`'s examples head the x86-64 guest's by the host's own system where it
    /// makes that guest, Windows on Windows, and by the hosts that do elsewhere; on Windows their
    /// paths have `\` alone. The examples are the same on every host.
    #[test]
    fn create_examples_name_the_host_that_makes_each_guest() {
        use crate::host::{Arch, Os};
        let on = |os, arch| create_examples_on(Host { os, arch });
        let windows = on(Os::Windows, Arch::X86_64);
        assert!(windows.contains("An x86-64 guest on Windows:"), "{windows}");
        assert!(!windows.contains("on Linux:"), "{windows}");
        assert!(!windows.contains('/'), "{windows}");
        assert!(
            windows.contains(r"--installer ~\Downloads\BaseSystem.dmg"),
            "{windows}"
        );
        let linux = on(Os::Linux, Arch::X86_64);
        assert!(linux.contains("An x86-64 guest on Linux:"), "{linux}");
        assert!(
            linux.contains("--installer ~/Downloads/BaseSystem.dmg"),
            "{linux}"
        );
        assert_eq!(
            windows
                .replace('\\', "/")
                .replace("on Windows:", "on Linux:"),
            linux
        );
        for (os, arch) in [(Os::Mac, Arch::Aarch64), (Os::Linux, Arch::Aarch64)] {
            let e = on(os, arch);
            assert!(
                e.contains("An x86-64 guest on x86-64 Linux or Windows:"),
                "{e}"
            );
            assert!(
                e.contains(
                    "An arm64 guest on an arm64 Mac, arm64 Linux, or x86-64 Linux or Windows:"
                ),
                "{e}"
            );
        }
        // Windows makes arm64 VMs, and says so.
        let host = Host {
            os: Os::Windows,
            arch: Arch::X86_64,
        };
        assert!(Profile::supported_on(host).contains(&Profile::VmappleArm64));
        assert!(windows.contains("or x86-64 Linux or Windows:"), "{windows}");
    }

    /// `name`, registered with `dir`, its settings `config`.
    fn register(name: &str, dir: &Path, config: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(vm::CONFIG_FILE), config).unwrap();
        let mut reg = Registry::load().unwrap();
        reg.add(name, dir).unwrap();
        reg.save().unwrap();
    }

    /// A name no VM has is refused with what lists the VMs, by a delete, before it asks anything,
    /// as by the commands that read the VM
    #[test]
    fn a_name_no_vm_has_is_refused_with_what_lists_them() {
        let _env = Env::new("no-such-vm");
        for e in [
            delete("x", false, false).unwrap_err(),
            delete_vm("x", false).unwrap_err(),
            Registry::load().unwrap().open("x").map(drop).unwrap_err(),
        ] {
            assert_eq!(
                format!("{e:#}"),
                "no VM named x (reims-ctl list shows them)"
            );
        }
    }

    /// A delete takes its own VM off the list of VMs and leaves those another reims-ctl puts on it
    /// meanwhile, here a thread, as a create's end after an hour's download does: the list is read
    /// again for the change, and not saved as the delete found it
    #[test]
    fn a_delete_keeps_the_vms_put_on_the_list_meanwhile() {
        let env = Env::new("delete-beside-create");
        let names = |of: &str| -> Vec<String> { (0..30).map(|n| format!("{of}{n:02}")).collect() };
        let (new, old) = (names("new"), names("old"));
        for name in &old {
            register(name, &env.root.join(name), "");
        }
        std::thread::scope(|s| {
            s.spawn(|| {
                for name in &new {
                    Registry::change(&mut |_| {}, |reg| reg.add(name, &env.root.join(name)))
                        .unwrap();
                }
            });
            for name in &old {
                delete_vm(name, true).unwrap();
            }
        });
        let left = Registry::load().unwrap().vms;
        assert_eq!(
            left.iter().map(|e| &e.name).collect::<Vec<_>>(),
            new.iter().collect::<Vec<_>>()
        );
    }

    /// The changes of a VM's USB devices and of its disks hold the VM from before they read its
    /// settings until they saved them, and two `set`s at once, each of another setting, are both
    /// kept: what another command saves in between would be lost otherwise.
    #[test]
    fn a_change_of_a_vms_settings_holds_the_vm_as_it_reads_them() {
        let env = Env::new("settings-held");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let vm = Vm::load(&dir).unwrap();
        let free = || !crate::hold::held(&vm);
        assert!(free());
        let mut frees = Vec::new();
        crate::usb::apply(&vm, |_| {
            frees.push(("usb", free()));
            Vec::new()
        })
        .unwrap();
        crate::disks::apply(&vm, |_| {
            frees.push(("disks", free()));
            Ok(Vec::new())
        })
        .unwrap();
        assert_eq!(frees, [("usb", false), ("disks", false)]);

        let together = std::sync::Barrier::new(2);
        let set = |setting: &str, to: u32| {
            let a = set_args(&["reims-ctl", "set", "t", setting, &to.to_string()]);
            together.wait();
            set(a, Host::current()).map_err(|e| format!("{e:#}"))
        };
        for n in 0..20 {
            let (cpus, timeout) = (1 + n % 4, 100 + n);
            let done = std::thread::scope(|s| {
                let other = s.spawn(|| set("--stop-timeout", timeout));
                (set("--cpus", cpus), other.join().unwrap())
            });
            assert_eq!(done, (Ok(()), Ok(())));
            let now = Vm::load(&dir).unwrap().config;
            assert_eq!((now.cpus, now.stop_timeout_secs), (cpus, timeout.into()));
        }
    }

    /// A start from the command line takes the VM's settings as they are once it holds the VM: what
    /// another command saved since it read them stays, also where the start saves some of its own.
    /// The VM is suspended here, so that the start's first steps change nothing.
    #[test]
    fn a_start_takes_the_settings_another_command_saved_meanwhile() {
        let env = Env::new("start-beside-set");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let mut vm = Vm::load(&dir).unwrap();
        let more = vm.config.cpus + 1;
        let theirs = |vm: &mut Vm| {
            vm.config.cpus = more;
            Ok(())
        };
        Vm::change(&dir, theirs).unwrap();
        std::fs::create_dir(dir.join("suspended")).unwrap();
        prepare_and_warn(&mut vm, Host::current()).unwrap();
        assert_eq!(vm.config.cpus, more);
    }

    #[test]
    fn a_running_vm_whose_settings_do_not_read_is_not_deleted() {
        let env = Env::new("delete-running");
        let dir = env.root.join("vms/x");
        register("x", &dir, "name = ");
        let pidfile = vm::pidfile_in(&dir);
        let mut qemu = crate::runtime::test_qemu(&pidfile);
        let r = delete_vm("x", false);
        let _ = qemu.kill();
        let _ = qemu.wait();
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.contains("x is running"), "{e}");
        assert!(dir.join(vm::CONFIG_FILE).is_file());
        assert!(Registry::load().unwrap().find("x").is_some());
    }

    /// A VM deleted with its files takes no other VM's with it: one made in a directory inside
    /// its own (`--dir ~/VMs` for the first VM, `--dir ~/VMs/b` for the next), or one using a
    /// disk in it in place.
    #[test]
    fn deleting_a_vms_files_spares_other_vms() {
        let env = Env::new("delete-nested");
        let config = |name: &str, disk: &str| {
            format!(
                r#"
                name = "{name}"
                profile = "q35-x86_64"
                cpus = 2
                memory_mib = 4096
                disk = "{disk}"
                [q35]
                opencore = "opencore.qcow2"
                firmware_code = "OVMF_CODE.fd"
                firmware_vars = "OVMF_VARS.fd"
                "#
            )
        };
        let a = env.root.join("VMs");
        register("a", &a, &config("a", "disk.img"));
        let b = a.join("b");
        register("b", &b, &config("b", "disk.img"));
        let shared = a.join("shared.img");
        std::fs::write(&shared, "c's disk").unwrap();
        register(
            "c",
            &env.root.join("c"),
            &config("c", &crate::testenv::toml_path(&shared)),
        );

        let e = format!("{:#}", delete_vm("a", false).unwrap_err());
        assert!(e.contains("b's files"), "{e}");
        assert!(b.join(vm::CONFIG_FILE).is_file());
        assert!(Registry::load().unwrap().find("a").is_some());
        delete_vm("b", false).unwrap();
        assert!(!b.exists());
        let e = format!("{:#}", delete_vm("a", false).unwrap_err());
        assert!(e.contains("c's files"), "{e}");
        assert_eq!(std::fs::read_to_string(&shared).unwrap(), "c's disk");
        // A mistake in c's settings doesn't lose it its disk; taken off the list, it holds nothing.
        let theirs = env.root.join("c").join(vm::CONFIG_FILE);
        let settings = std::fs::read(&theirs).unwrap();
        std::fs::write(&theirs, "name = \"c\"\ndisk = ").unwrap();
        let e = format!("{:#}", delete_vm("a", false).unwrap_err());
        assert!(
            e.contains("a file of c's, whose settings can't be read"),
            "{e}"
        );
        assert_eq!(std::fs::read_to_string(&shared).unwrap(), "c's disk");
        std::fs::write(&theirs, settings).unwrap();
        // Kept, its files may hold others'.
        delete_vm("a", true).unwrap();
        assert!(Registry::load().unwrap().find("a").is_none());
        assert!(shared.is_file());
    }

    /// A VM whose folder was deleted by hand is on the list still. Deleting it takes it off, its
    /// name is refused for a new VM with what to do, and it holds back the delete of no other VM,
    /// even of one its folder was in; one whose folder is behind a link to a drive that isn't
    /// attached does, as it may use a disk there.
    #[test]
    fn a_vm_whose_folder_is_gone_is_deleted_and_in_no_ones_way() {
        let env = Env::new("delete-gone");
        let config = config("");
        let (a, b) = (env.root.join("a"), env.root.join("a/b"));
        let c = env.root.join("c");
        for (name, dir) in [("a", &a), ("b", &b), ("c", &c)] {
            register(name, dir, &config);
        }
        std::fs::remove_dir_all(&b).unwrap();
        let e = format!("{:#}", Registry::load().unwrap().open("b").unwrap_err());
        assert!(e.contains("is not there: attach the drive"), "{e}");
        let e = (Registry::load().unwrap().check_free("b")).unwrap_err();
        assert!(e.to_string().ends_with("reims-ctl delete b"), "{e}");
        let list = Registry::load().unwrap();
        let (state, why) = unread_state(list.entry("b").unwrap());
        assert_eq!(state, "missing");
        assert!(why.unwrap().ends_with("reims-ctl delete b"));
        delete_vm("a", false).unwrap();
        assert!(!a.exists());
        let said = delete_vm("b", false).unwrap();
        assert!(said.starts_with("b is off the list; its folder"), "{said}");
        let list = Registry::load().unwrap();
        assert!(list.check_free("b").is_ok() && list.find("c").is_some());

        #[cfg(unix)]
        {
            let link = env.root.join("drive");
            std::os::unix::fs::symlink(env.root.join("not-attached"), &link).unwrap();
            let mut list = list;
            list.add("d", &link.join("d")).unwrap();
            list.save().unwrap();
            let e = format!("{:#}", delete_vm("c", false).unwrap_err());
            assert!(
                e.contains("attach the drive it is on, or take d off"),
                "{e}"
            );
            assert!(c.is_dir());
            delete_vm("d", false).unwrap();
            delete_vm("c", false).unwrap();
        }
    }

    /// A VM's settings, for tests: `graphics` its graphics line, or empty for none.
    fn config(graphics: &str) -> String {
        format!(
            r#"
            name = "t"
            profile = "q35-x86_64"
            cpus = 2
            memory_mib = 4096
            disk = "disk.qcow2"
            {graphics}
            [q35]
            opencore = "opencore.qcow2"
            firmware_code = "OVMF_CODE.fd"
            firmware_vars = "OVMF_VARS.fd"
            "#
        )
    }

    fn set_args(argv: &[&str]) -> SetArgs {
        match Cli::try_parse_from(argv).unwrap().command {
            Some(Cmd::Set(a)) => *a,
            _ => unreachable!(),
        }
    }

    /// `set --audio-input`/`--audio-output` take off, default, or a device name, and leave a
    /// stream alone where the flag is not given. `--audio false` stays the master switch. A device
    /// name is refused on a host whose backend can't pin (macOS, Windows), so no one chooses a
    /// microphone and the guest records a different one.
    #[test]
    fn set_takes_the_microphone_and_speaker_off_default_or_a_device() {
        use vm::AudioStream::{Default, Device, Off};
        let linux = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let mac = Host {
            os: crate::host::Os::Mac,
            arch: crate::host::Arch::Aarch64,
        };
        // The host the resolver sees: one microphone and one speaker, each with a name and a
        // description, listed where the host can pin.
        let dev = |name: &str, description: &str| crate::os::PinnableDevice {
            name: name.into(),
            description: description.into(),
        };
        let devices = |_backend: &Option<String>, h: Host| {
            if h.os == crate::host::Os::Linux {
                crate::os::PinnableDevices {
                    inputs: vec![dev("alsa_input.usb-mic", "USB Microphone")],
                    outputs: vec![dev("alsa_output.pci-0000_00_1f.3", "Built-in Audio")],
                    missing_tool: None,
                }
            } else {
                crate::os::PinnableDevices::default()
            }
        };
        let try_apply = |argv: &[&str], host| {
            let a = set_args(argv);
            let mut vm = Vm {
                dir: "/vms/t".into(),
                config: toml::from_str(&config("")).unwrap(),
            };
            apply_set(&mut vm, &a, None, &[], host, &devices).map(|()| vm.config.audio)
        };
        let apply = |argv: &[&str]| try_apply(argv, linux).unwrap();
        let err = |argv: &[&str], host| format!("{:#}", try_apply(argv, host).unwrap_err());

        // A device is refused where the host can't pin at all (macOS); off and default are fine
        // there, in any case of letters.
        assert!(
            err(
                &["reims-ctl", "set", "t", "--audio-input", "USB Microphone"],
                mac
            )
            .contains("can't pin a device")
        );
        assert_eq!(
            try_apply(&["reims-ctl", "set", "t", "--audio-input", "OFF"], mac)
                .unwrap()
                .input,
            Off
        );
        assert_eq!(
            try_apply(&["reims-ctl", "set", "t", "--audio-output", "Default"], mac)
                .unwrap()
                .output,
            Default
        );

        // Nothing given: the streams keep the config's defaults (both follow the host default).
        let a = apply(&["reims-ctl", "set", "t"]);
        assert_eq!((a.input, a.output), (Default, Default));
        // off and default in any case of letters.
        assert_eq!(
            apply(&["reims-ctl", "set", "t", "--audio-input", "Off"]).input,
            Off
        );
        assert_eq!(
            apply(&["reims-ctl", "set", "t", "--audio-output", "default"]).output,
            Default
        );

        // A device by its technical name, and by its description (resolved to the name).
        assert_eq!(
            apply(&[
                "reims-ctl",
                "set",
                "t",
                "--audio-input",
                "alsa_input.usb-mic"
            ])
            .input,
            Device("alsa_input.usb-mic".into())
        );
        assert_eq!(
            apply(&["reims-ctl", "set", "t", "--audio-input", "USB Microphone"]).input,
            Device("alsa_input.usb-mic".into())
        );
        assert_eq!(
            apply(&["reims-ctl", "set", "t", "--audio-output", "Built-in Audio"]).output,
            Device("alsa_output.pci-0000_00_1f.3".into())
        );

        // Anything the host does not have is refused and nothing is saved: a typo, "none", an empty
        // value, or a word the person meant as off. Each refusal lists what there is.
        for bad in ["usb-mic", "none", "", "Built-in", "USB Mic"] {
            let e = err(&["reims-ctl", "set", "t", "--audio-input", bad], linux);
            assert!(e.contains("refused"), "{bad:?}: {e}");
        }
        // A microphone's description does not name a speaker.
        assert!(
            err(
                &["reims-ctl", "set", "t", "--audio-output", "USB Microphone"],
                linux
            )
            .contains("refused")
        );

        // Where the host can't list its devices (no pactl), a device is refused, not saved on a
        // promise: a name that isn't there would fall back to the host's default device.
        let no_tool = |_: &Option<String>, _: Host| crate::os::PinnableDevices {
            missing_tool: Some("pactl"),
            ..crate::os::PinnableDevices::default()
        };
        let mut vm = Vm {
            dir: "/vms/t".into(),
            config: toml::from_str(&config("")).unwrap(),
        };
        let e = apply_set(
            &mut vm,
            &set_args(&["reims-ctl", "set", "t", "--audio-input", "some.device"]),
            None,
            &[],
            linux,
            &no_tool,
        )
        .unwrap_err();
        assert!(format!("{e:#}").contains("pactl is not installed"), "{e:#}");

        // The master switch is separate and keeps working.
        assert!(!apply(&["reims-ctl", "set", "t", "--audio", "false"]).enabled);
    }

    /// Every argument of the parser's that is a path takes `~/x` from the home, whichever command
    /// has it and however it is given, and leaves any other path as it is.
    #[test]
    fn every_path_of_the_command_line_may_start_at_the_home() {
        fn each(command: &clap::Command, of: &str, found: &mut Vec<String>) {
            for sub in command.get_subcommands() {
                each(sub, &format!("{of}{} ", sub.get_name()), found);
            }
            for arg in command.get_arguments().filter(|a| is_path(a)) {
                let id = arg.get_id().as_str();
                for (given, taken) in [
                    ("~/a b/x", paths::home().join("a b").join("x")),
                    ("./~/x", PathBuf::from("./~/x")),
                ] {
                    // Alone, or after the positional arguments before it.
                    let line = match (arg.get_long(), arg.get_index()) {
                        (Some(long), _) => vec!["t".into(), format!("--{long}={given}")],
                        (_, index) => {
                            let place = index.unwrap_or_else(|| {
                                let places = command.get_positionals().map(|a| a.get_id());
                                1 + places.take_while(|i| *i != id).count()
                            });
                            let mut line = vec!["t".to_owned(); place];
                            line.push(given.to_owned());
                            line
                        }
                    };
                    let alone = command.clone().mut_args(|a| a.required(false));
                    let matches = alone.try_get_matches_from(&line).unwrap();
                    let got: Vec<&PathBuf> = matches.get_many(id).unwrap().collect();
                    assert_eq!(got, [&taken], "{of}{id}, given {given}");
                }
                found.push(format!("{of}{id}"));
            }
        }
        let mut found = Vec::new();
        each(&with_home(Cli::command()), "", &mut found);
        for known in [
            "create dir",
            "create disk",
            "create installer",
            "create opencore",
            "screenshot output",
            "record output",
            "command output",
            "find piece",
            "send files",
            "receive to",
            "insert path",
        ] {
            assert!(found.iter().any(|f| f == known), "{known} not in {found:?}");
        }
        // As the command line is read.
        let cli = read(["reims-ctl", "screenshot", "t", "--output=~/x.png"]).unwrap();
        let Some(Cmd::Screenshot { output, .. }) = cli.command else {
            unreachable!()
        };
        assert_eq!(output, Some(paths::home().join("x.png")));
    }

    /// A GPU's driver file is looked for from the home too, which its own parse sees to: the
    /// option may name a GPU instead
    #[test]
    fn a_gpu_s_driver_file_may_start_at_the_home() {
        let e = resolve_gpu("~/no-such-driver.json")
            .unwrap_err()
            .to_string();
        let file = paths::home().join("no-such-driver.json");
        let said = format!("the GPU's driver file {} does not exist", file.display());
        assert_eq!(e, said);
    }

    /// `start --headless` is the start's alone, off unless given; its help names the viewer, the
    /// 60 Hz each display offers and why, and that nothing is saved.
    #[test]
    fn start_takes_headless_for_that_start() {
        let headless = |argv: &[&str]| match Cli::try_parse_from(argv).unwrap().command {
            Some(Cmd::Start { name, headless, .. }) => (name, headless),
            _ => unreachable!(),
        };
        assert_eq!(
            headless(&["reims-ctl", "start", "t", "--headless"]),
            ("t".to_string(), true)
        );
        assert_eq!(
            headless(&["reims-ctl", "start", "t"]),
            ("t".to_string(), false)
        );
        let mut cli = Cli::command();
        let start = cli.find_subcommand_mut("start").unwrap();
        let help = start.render_long_help().to_string();
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        for said in [
            "--headless",
            "reims-ctl view NAME",
            "60 Hz",
            "no screen of this host shows the guest",
            "Nothing is saved",
        ] {
            assert!(help.contains(said), "{said:?} not in {help}");
        }
    }

    /// `create --help` and `set --help` say a word on each option, and the commands' own help is
    /// theirs, not what the options they share are documented with.
    #[test]
    fn each_option_of_create_and_set_has_its_help() {
        let cli = Cli::command();
        for (command, about) in [("create", "Create"), ("set", "Change")] {
            let command = cli.find_subcommand(command).unwrap();
            let bare = command.get_arguments().filter(|a| a.get_help().is_none());
            let bare: Vec<_> = bare.map(|a| a.get_id().as_str()).collect();
            assert_eq!(bare, [""; 0], "{}", command.get_name());
            let said = command.get_about().unwrap().to_string();
            assert!(said.starts_with(about), "{said}");
        }
    }

    /// The rules and the command `usb --help` gives to copy each stand on one line, with plain
    /// spaces, at any width: a rule broken across lines, as clap's wrapping broke it, is none.
    #[test]
    fn a_line_to_copy_out_of_the_help_is_whole() {
        for width in [40, 80, 100, 200] {
            let error = Cli::command()
                .mut_subcommand("usb", |usb| usb.term_width(width))
                .try_get_matches_from(["reims-ctl", "usb", "--help"])
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::DisplayHelp);
            let help = help_text(&error);
            for rule in [crate::usb::UDEV_RULE, crate::usb::UDEV_HOLD_RULE] {
                let line = format!("  {rule}");
                assert!(
                    help.lines().any(|l| l == line),
                    "{width}: {rule} not in {help}"
                );
            }
            assert!(
                help.contains("(sudo usermod -aG kvm $USER,"),
                "{width}: {help}"
            );
            assert!(!help.contains(KEPT_SPACE), "{width}: {help}");
        }
    }

    /// `update-opencore` takes System Integrity Protection on or off where `--sip` gives it, and
    /// leaves it as it is without; nothing else is a value for it.
    #[test]
    fn update_opencore_takes_sip_on_or_off() {
        let sip = |more: &[&str]| {
            let argv = [&["reims-ctl", "update-opencore", "t"], more].concat();
            Cli::try_parse_from(argv).map(|cli| match cli.command {
                Some(Cmd::UpdateOpencore { sip, .. }) => sip,
                _ => unreachable!(),
            })
        };
        assert_eq!(sip(&[]).unwrap(), None);
        assert_eq!(sip(&["--sip", "off"]).unwrap(), Some(OnOff::Off));
        assert_eq!(sip(&["--sip=on"]).unwrap(), Some(OnOff::On));
        assert_eq!(sip(&["--boot-selection"]).unwrap(), None);
        assert!(sip(&["--sip"]).is_err() && sip(&["--sip", "maybe"]).is_err());
    }

    /// An offline installer's VM is made without a network, by either way to give one, as macOS's
    /// installer downloads an update where it has one; with one where it is asked for, by itself
    /// or by what needs it. Ejecting the installer turns it on, and leaves that of another VM.
    #[test]
    fn an_offline_installers_vm_has_no_network_until_it_is_ejected() {
        let network = |more: &[&str]| {
            let argv = [&["reims-ctl", "create", "t"], more].concat();
            match Cli::try_parse_from(argv).unwrap().command {
                Some(Cmd::Create(a)) => spec_given(&a).unwrap().network,
                _ => unreachable!(),
            }
        };
        let image = "macOS-Tahoe-26.6.2-25G83-offline-installer.img";
        for offline in [
            &["--macos", "26.6.2", "--offline"][..],
            &["--installer", image],
        ] {
            assert!(!network(offline), "{offline:?}");
            for asked in [
                &["--network"][..],
                &["--ssh-port", "2222"],
                &["--forward", "tcp:127.0.0.1:2223-:22"],
                &["--wireless"],
            ] {
                let all = [offline, asked].concat();
                assert!(network(&all), "{all:?}");
            }
        }
        assert!(network(&["--macos", "26"]) && network(&["--installer", "mine.img"]));

        let env = crate::testenv::Env::new("eject-network");
        for (installer, on) in [(image, true), ("mine.img", false)] {
            let config = format!(
                "name = \"t\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 4096\n\
                 disk = \"disk.qcow2\"\n[network]\nenabled = false\n[q35]\n\
                 opencore = \"opencore.qcow2\"\nfirmware_code = \"OVMF_CODE.fd\"\n\
                 firmware_vars = \"OVMF_VARS.fd\"\ninstaller = \"{installer}\"\n"
            );
            let dir = env.root.join(installer);
            std::fs::create_dir_all(&dir).unwrap();
            let mut vm = Vm {
                dir,
                config: toml::from_str(&config).unwrap(),
            };
            vm.save().unwrap();
            let said = eject(&mut vm, &mut |_| {}).unwrap();
            assert_eq!(said.contains("its network is on again"), on, "{said}");
            let saved = Vm::load(&vm.dir).unwrap();
            assert_eq!(
                (saved.config.network.enabled, vm.config.network.enabled),
                (on, on)
            );
        }
    }

    /// `create` takes the installer's language where given, and none when left out, so a VM
    /// without it keeps asking; an image of your own and an IPSW restore keep or have no
    /// language, so `--prev-lang` is refused with them.
    #[test]
    fn create_takes_the_installers_language_where_given() {
        let create = |argv: &[&str]| match Cli::try_parse_from(argv).unwrap().command {
            Some(Cmd::Create(a)) => *a,
            _ => unreachable!(),
        };
        assert_eq!(
            create(&["reims-ctl", "create", "t", "--macos", "26"]).prev_lang,
            ""
        );
        assert_eq!(
            create(&[
                "reims-ctl",
                "create",
                "t",
                "--macos",
                "26",
                "--prev-lang",
                "zh-Hans:252",
            ])
            .prev_lang,
            "zh-Hans:252"
        );
        for argv in [
            &[
                "reims-ctl",
                "create",
                "t",
                "--macos",
                "26",
                "--opencore",
                "oc.qcow2",
                "--prev-lang",
                "en-US:0",
            ][..],
            &[
                "reims-ctl",
                "create",
                "t",
                "--ipsw",
                "latest",
                "--prev-lang",
                "en-US:0",
            ][..],
        ] {
            assert!(Cli::try_parse_from(argv).is_err(), "{argv:?}");
        }
    }

    fn start_extras(argv: &[&str]) -> (Option<String>, Vec<String>) {
        match Cli::try_parse_from(argv).unwrap().command {
            Some(Cmd::Start {
                extra_args, env, ..
            }) => (extra_args, env),
            _ => unreachable!(),
        }
    }

    /// A start's --extra-args and --env add a frontend's own, such as its VNC display, its QMP
    /// socket and the display server QEMU opens on, to the VM's own settings in memory, for that
    /// start only: they are never saved to vm.toml, so the VM stays portable between frontends. A
    /// Windows path is kept as written where it is single-quoted, as a frontend passes it.
    #[test]
    fn launch_extras_add_to_the_vm_s_own_for_one_start() {
        let (extra_args, env) = start_extras(&[
            "reims-ctl",
            "start",
            "t",
            "--extra-args",
            "-vnc 127.0.0.1:15,display=gfx -qmp 'unix:D:\\vms\\t\\frontend.sock,server=on,wait=off'",
            "--env",
            "WAYLAND_DISPLAY=wayland-1",
            "--env",
            "DISPLAY=",
        ]);
        let extras = runtime::StartExtras::parse(extra_args.as_deref(), &env).unwrap();
        let mut cfg: vm::VmConfig = toml::from_str(&config("")).unwrap();
        cfg.extra_args = vec!["-smbios".into(), "type=17".into()];
        cfg.extra_env = [("DISPLAY".to_string(), ":0".to_string())].into();
        extras.apply(&mut cfg);
        assert_eq!(
            cfg.extra_args,
            [
                "-smbios",
                "type=17",
                "-vnc",
                "127.0.0.1:15,display=gfx",
                "-qmp",
                "unix:D:\\vms\\t\\frontend.sock,server=on,wait=off",
            ]
        );
        assert_eq!(
            cfg.extra_env.get("WAYLAND_DISPLAY").map(String::as_str),
            Some("wayland-1")
        );
        assert!(!cfg.extra_env.contains_key("DISPLAY"));
    }

    /// A start with no launch extras leaves the settings as vm.toml gave them.
    #[test]
    fn launch_extras_absent_change_nothing() {
        let (extra_args, env) = start_extras(&["reims-ctl", "start", "t"]);
        assert!(extra_args.is_none());
        assert!(env.is_empty());
        let extras = runtime::StartExtras::parse(extra_args.as_deref(), &env).unwrap();
        let mut cfg: vm::VmConfig = toml::from_str(&config("")).unwrap();
        cfg.extra_args = vec!["-smbios".into()];
        extras.apply(&mut cfg);
        assert_eq!(cfg.extra_args, ["-smbios"]);
        assert!(cfg.extra_env.is_empty());
    }

    /// Unbalanced quoting, an environment entry without KEY=VALUE, and one whose name QEMU
    /// could not take are refused before `prepare` runs.
    #[test]
    fn launch_extras_refuse_bad_values() {
        assert!(runtime::StartExtras::parse(Some("\"unbalanced"), &[]).is_err());
        let e = runtime::StartExtras::parse(None, &["NO_EQUALS".into()]).unwrap_err();
        assert!(format!("{e:#}").contains("--env takes KEY=VALUE"));
        let e = runtime::StartExtras::parse(None, &["1BAD=1".into()]).unwrap_err();
        assert!(format!("{e:#}").contains("environment variable's name"));
    }

    /// A backslash outside single quotes is refused, naming its word: the shell's quoting would
    /// drop it, or take it with the next character between double quotes, and a Windows path
    /// would reach QEMU without its backslashes. A Windows path between single quotes and an
    /// argument with a space between double quotes pass as written.
    #[test]
    fn launch_extras_refuse_a_backslash_outside_single_quotes() {
        for (given, word) in [
            (
                r"-qmp unix:D:\vms\t\fe.sock,server=on",
                r"unix:D:\vms\t\fe.sock,server=on",
            ),
            (
                r#"-drive "file=\\srv\share\a.qcow2""#,
                r#""file=\\srv\share\a.qcow2""#,
            ),
            (r"-name a\ b", r"a\ b"),
        ] {
            let e = runtime::StartExtras::parse(Some(given), &[]).unwrap_err();
            let e = format!("{e:#}");
            assert!(
                e.contains("backslash outside single quotes"),
                "{given}: {e}"
            );
            assert!(e.contains("between double quotes too"), "{given}: {e}");
            assert!(e.contains(word), "{given}: {e}");
        }
        let extras = runtime::StartExtras::parse(
            Some(r#"-qmp 'unix:D:\vms\t\fe.sock,server=on' -name "a b""#),
            &[],
        )
        .unwrap();
        let mut cfg: vm::VmConfig = toml::from_str(&config("")).unwrap();
        extras.apply(&mut cfg);
        assert_eq!(
            cfg.extra_args,
            ["-qmp", r"unix:D:\vms\t\fe.sock,server=on", "-name", "a b"]
        );
    }

    /// `command` takes the same flags, for the printed command alone.
    #[test]
    fn command_takes_launch_extras() {
        match Cli::try_parse_from([
            "reims-ctl",
            "command",
            "t",
            "--extra-args",
            "-vnc 127.0.0.1:15,display=gfx",
            "--env",
            "DISPLAY=:1",
        ])
        .unwrap()
        .command
        {
            Some(Cmd::Command {
                extra_args, env, ..
            }) => {
                assert_eq!(extra_args.as_deref(), Some("-vnc 127.0.0.1:15,display=gfx"));
                assert_eq!(env, ["DISPLAY=:1"]);
            }
            _ => unreachable!(),
        }
    }

    /// `reims-ctl report` prints the AES notice in the terminal for an x86-64 VM where this host
    /// gives VMs no AES instructions, as a start prints it, and nothing where it gives them or
    /// its CPU flags can't be read.
    #[test]
    fn the_report_tells_of_a_host_without_aes_in_the_terminal() {
        let env = Env::new("report-aes");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let vm = Registry::load().unwrap().open("t").unwrap();
        let told = format!("warning: {}", runtime::AES_NOTE);
        assert_eq!(report_aes_line(&vm, Some(false)), Some(told));
        assert_eq!(report_aes_line(&vm, Some(true)), None);
        assert_eq!(report_aes_line(&vm, None), None);
    }

    /// `screenshot` takes display 0 and no file unless told, and refuses a display past the
    /// device's four.
    #[test]
    fn screenshot_takes_a_display_a_file_and_a_size() {
        let parse = |args: &str| {
            Cli::try_parse_from(args.split(' ')).map(|c| match c.command {
                Some(Cmd::Screenshot {
                    name,
                    display,
                    output,
                    area,
                    max_width,
                    ..
                }) => (name, display, output, area, max_width),
                _ => unreachable!(),
            })
        };
        let got = parse("reims-ctl screenshot t").unwrap();
        assert_eq!(got, ("t".into(), 0, None, None, None));
        let got = parse("reims-ctl screenshot t --display 3 -o x.png").unwrap();
        assert_eq!(got, ("t".into(), 3, Some("x.png".into()), None, None));
        let got = parse("reims-ctl screenshot t --area 1,2,30,40 --max-width 640").unwrap();
        let (x, y, w, h) = (1, 2, 30, 40);
        let area = Some(Area { x, y, w, h });
        assert_eq!(got, ("t".into(), 0, None, area, Some(640)));
        assert!(parse("reims-ctl screenshot t --display 4").is_err());
        assert!(parse("reims-ctl screenshot t --area 1,2,3").is_err());
    }

    /// The mouse's and keyboard's commands take their spots, steps, keys and times, and refuse
    /// those they can't do.
    #[test]
    fn the_input_commands_take_spots_steps_and_keys() {
        let parse = |args: &str| Cli::try_parse_from(args.split(' ')).map(|c| c.command.unwrap());
        let Cmd::Drag { path, seconds, .. } =
            parse("reims-ctl drag t 1,2 3,4 5,6 --seconds 1.5").unwrap()
        else {
            unreachable!()
        };
        assert_eq!(path, [(1, 2), (3, 4), (5, 6)]);
        assert_eq!(seconds, Duration::from_millis(1500));
        let Cmd::Scroll { down, .. } = parse("reims-ctl scroll t 1 2 --down -3").unwrap() else {
            unreachable!()
        };
        assert_eq!(down, -3);
        let Cmd::Click {
            held, of, count, ..
        } = parse("reims-ctl click t 1 2 --hold cmd+shift --size 640x400 --count 2").unwrap()
        else {
            unreachable!()
        };
        assert_eq!(held.hold, Some(Mods::CMD | Mods::SHIFT));
        assert_eq!((of.size, count), (Some((640, 400)), 2));
        let Cmd::Key { keys, .. } = parse("reims-ctl key t cmd+c return").unwrap() else {
            unreachable!()
        };
        assert_eq!(keys.len(), 2);
        let Cmd::Wait { until, seconds, .. } =
            parse("reims-ctl wait t settle --seconds 90").unwrap()
        else {
            unreachable!()
        };
        assert_eq!(
            (until, seconds),
            (screen::Until::Settle, Duration::from_secs(90))
        );
        for refused in [
            "reims-ctl click t 1 2 --count 4",
            "reims-ctl click t 1 2 --size 0x4",
            "reims-ctl drag t 1,2",
            "reims-ctl drag t 1,2 3,4 --seconds 11",
            "reims-ctl scroll t 1 2",
            "reims-ctl key t",
            "reims-ctl wait t",
            "reims-ctl record t --fps 11",
            "reims-ctl record t --seconds 61",
            "reims-ctl wait t change --seconds 121",
            "reims-ctl find t",
            "reims-ctl send t",
            "reims-ctl find t p.png --seconds 121",
            "reims-ctl key t hyper+c",
        ] {
            assert!(parse(refused).is_err(), "{refused}");
        }
    }

    /// `__prepare-start` takes a script's QEMU command after `--`, with the environment the
    /// script gives QEMU, whether its start is headless, what the script was written from, and
    /// the `--extra-args` and `--env` it was written with.
    #[test]
    fn prepare_start_takes_the_script_s_command() {
        let args = "reims-ctl __prepare-start t --headless --written-from command=ab,cpus=cd \
                    --extra-args -S --env A=1 --set X=1 --unset Y -- /q/qemu -name t";
        match Cli::try_parse_from(args.split(' ')).unwrap().command {
            Some(Cmd::PrepareStart {
                name,
                headless,
                written_from,
                extra_args,
                env,
                set,
                unset,
                command,
            }) => {
                assert_eq!((name.as_str(), headless), ("t", true));
                assert_eq!(written_from, "command=ab,cpus=cd");
                assert_eq!(extra_args.as_deref(), Some("-S"));
                assert_eq!(env, ["A=1"]);
                assert_eq!(set, ["X=1"]);
                assert_eq!(unset, ["Y"]);
                assert_eq!(command, ["/q/qemu", "-name", "t"]);
            }
            _ => unreachable!(),
        }
    }

    /// A VM, `t`, the command a start of it runs, and a script of it as `reims-ctl command` writes
    /// one ([`qemu::Invocation::start_script`]), with `comment` at its head.
    fn written_script(comment: &str) -> (Vm, qemu::Invocation, String) {
        let config = "name = \"t\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 8192\n\
                      disk = \"disk.img\"\n[q35]\nopencore = \"opencore.qcow2\"\n\
                      firmware_code = \"OVMF_CODE.fd\"\nfirmware_vars = \"OVMF_VARS.fd\"\n";
        let vm = Vm {
            dir: "/v/t".into(),
            config: toml::from_str(config).unwrap(),
        };
        let now = qemu::Invocation {
            program: "/q/qemu".into(),
            args: ["-m", "8G", "-S"].map(String::from).to_vec(),
            env: vec![("A".into(), "1".into())],
            unset: vec![],
            dirs: vec![],
        };
        let written = runtime::script_inputs(&vm, &now);
        let ready = ["/bin/reims-ctl", "__prepare-start", "t", "--written-from"].map(String::from);
        let ready = [ready.to_vec(), vec![written]].concat();
        let script = now.start_script(comment, &ready, &vm.dir, &vm.qemu_log());
        (vm, now, script)
    }

    /// What `__prepare-start` gets from `script`, a script of `reims-ctl command`, as its shell
    /// runs it: what it was written from, and the QEMU command of its `set --` line, after `--`.
    fn prepare_start_args(script: &str) -> (String, Vec<String>) {
        let joined = script.replace("\\\n", " ");
        let line = |has: &str| joined.lines().find(|l| l.contains(has)).unwrap();
        let set = shlex::split(line("set -- ")).unwrap();
        let ready = shlex::split(line("__prepare-start")).unwrap();
        let end = ready.iter().position(|a| a == "--").unwrap();
        let args = [&ready[..=end], &set[2..]].concat();
        match Cli::try_parse_from(args).unwrap().command {
            Some(Cmd::PrepareStart {
                written_from,
                command,
                ..
            }) => (written_from, command),
            _ => unreachable!(),
        }
    }

    /// A script whose QEMU command its user changed, here with a flag of their own, starts where
    /// the command a start of the VM runs is the one it was written from: the readying never
    /// reads the script's QEMU command, which runs as changed.
    #[test]
    fn an_edited_script_starts_where_the_command_start_runs_is_the_same() {
        let (vm, now, script) = written_script("t: a script of reims-ctl command");
        let (line, flag) = ("set -- /q/qemu \\\n", "  -msg timestamp=off \\\n");
        let edited = script.replacen(line, &format!("{line}{flag}"), 1);
        assert_ne!(edited, script);
        let (written_from, command) = prepare_start_args(&edited);
        assert!(command.contains(&"timestamp=off".to_string()));
        runtime::script_is_current(&vm, &now, &written_from, false).unwrap();
    }

    /// A script another reims-ctl wrote, as its head says, starts where the command a start of
    /// the VM runs is the one it was written from: reims-ctl's version is no part of what a
    /// script is written from.
    #[test]
    fn a_script_another_reims_ctl_wrote_starts_where_the_command_is_the_same() {
        let (vm, now, script) = written_script("written by reims-ctl 2026-12-06.d6d41e8");
        let (written_from, _) = prepare_start_args(&script);
        assert!(!written_from.contains(env!("REIMS_CTL_VERSION")));
        runtime::script_is_current(&vm, &now, &written_from, false).unwrap();
    }

    /// `command` takes `--headless`, for the command of a headless start.
    #[test]
    fn command_takes_headless() {
        let parsed = Cli::try_parse_from(["reims-ctl", "command", "t", "--headless"]);
        assert!(parsed.is_ok(), "{:?}", parsed.err());
    }

    /// `command --headless` prints what `start --headless` runs: QEMU's environment gives the
    /// device `REIMS_VGPU_WINDOW=0`, over the VM's own value, which keeps it headless, and the
    /// comment says so. Without it, the command unsets the variable, as a start that opens its
    /// windows does.
    #[test]
    fn command_headless_prints_what_a_headless_start_runs() {
        let env = Env::new("command-headless");
        let dir = env.root.join("vms/t");
        register(
            "t",
            &dir,
            &config("[extra_env]\nREIMS_VGPU_WINDOW = \"1\"\n"),
        );
        let out = env.root.join("cmd.sh");
        let script = |headless| {
            command("t", Some(&out), None, &[], headless, Host::current()).unwrap();
            std::fs::read_to_string(&out).unwrap()
        };
        let headless = script(true);
        assert!(
            headless.contains(if cfg!(windows) {
                "\nset \"REIMS_VGPU_WINDOW=0\"\r\n"
            } else {
                "\nexport REIMS_VGPU_WINDOW=0\n"
            }),
            "{headless}"
        );
        assert!(!headless.contains("REIMS_VGPU_WINDOW=1"), "{headless}");
        assert!(
            headless.contains(" Headless: no window opens;"),
            "{headless}"
        );
        std::fs::write(dir.join(vm::CONFIG_FILE), config("")).unwrap();
        let windowed = script(false);
        assert!(
            windowed.contains(if cfg!(windows) {
                "\nset \"REIMS_VGPU_WINDOW=\"\r\n"
            } else {
                "\nunset REIMS_VGPU_WINDOW\n"
            }),
            "{windowed}"
        );
        assert!(!windowed.contains("REIMS_VGPU_WINDOW=0"), "{windowed}");
        assert!(!windowed.contains("Headless"), "{windowed}");
    }

    /// `start --help` names the one-off options, so a frontend can tell the build reads them
    /// before it passes its options per start.
    #[test]
    fn start_help_names_launch_extras() {
        let e = Cli::try_parse_from(["reims-ctl", "start", "--help"])
            .err()
            .expect("--help is an error of clap's");
        assert_eq!(e.kind(), clap::error::ErrorKind::DisplayHelp);
        let help = e.to_string();
        assert!(
            help.contains("--extra-args") && help.contains("--env"),
            "{help}"
        );
    }

    /// `command --extra-args/--env` adds a frontend's options to the printed script alone:
    /// the VM's vm.toml keeps its own arguments and environment, so another frontend never
    /// inherits the frontend's.
    #[test]
    fn command_with_launch_extras_saves_nothing() {
        let env = Env::new("command-extras");
        let dir = env.root.join("vms/t");
        register(
            "t",
            &dir,
            "name = \"t\"\nprofile = \"q35-x86_64\"\ncpus = 2\nmemory_mib = 4096\n\
             disk = \"disk.qcow2\"\nextra_args = [\"-smbios\", \"type=17\"]\n\n\
             [extra_env]\nDISPLAY = \":0\"\n\n\
             [q35]\nopencore = \"opencore.qcow2\"\nfirmware_code = \"OVMF_CODE.fd\"\n\
             firmware_vars = \"OVMF_VARS.fd\"\n",
        );
        let before = std::fs::read_to_string(dir.join(vm::CONFIG_FILE)).unwrap();
        let out = env.root.join("cmd.sh");
        command(
            "t",
            Some(&out),
            Some("-vnc 127.0.0.1:15,display=gfx -qmp 'unix:D:\\vms\\t\\frontend.sock,server=on,wait=off'"),
            &["WAYLAND_DISPLAY=wayland-1".into()],
            false,
            Host::current(),
        )
        .unwrap();
        let script = std::fs::read_to_string(&out).unwrap();
        assert!(
            script.contains(if cfg!(windows) {
                "\nset \"WAYLAND_DISPLAY=wayland-1\"\r\n"
            } else {
                "\nexport WAYLAND_DISPLAY=wayland-1\n"
            }),
            "{script}"
        );
        assert!(script.contains("127.0.0.1:15,display=gfx"), "{script}");
        assert!(script.contains("frontend.sock"), "{script}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&out).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o755, "{mode:o}");
        }
        assert_eq!(
            std::fs::read_to_string(dir.join(vm::CONFIG_FILE)).unwrap(),
            before,
            "vm.toml written"
        );
        let after = Vm::load(&dir).unwrap().config;
        assert_eq!(after.extra_args, ["-smbios", "type=17"]);
        assert_eq!(
            after.extra_env.get("DISPLAY").map(String::as_str),
            Some(":0")
        );
        assert!(!after.extra_env.contains_key("WAYLAND_DISPLAY"));
    }

    /// `set --displays` takes 1 to 4 on reims-vgpu, and refuses more than one on VMware SVGA,
    /// which has one; a refused set saves nothing.
    #[test]
    fn set_takes_reims_vgpu_s_displays_and_refuses_vmware_svga_more_than_one() {
        let env = Env::new("set-displays");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let count = || Vm::load(&dir).unwrap().config.display.count;
        let host = Host::current();
        set(
            set_args(&["reims-ctl", "set", "t", "--displays", "2"]),
            host,
        )
        .unwrap();
        assert_eq!(count(), 2);
        for bad in ["0", "5"] {
            let e = set(
                set_args(&["reims-ctl", "set", "t", "--displays", bad]),
                host,
            );
            let e = format!("{:#}", e.unwrap_err());
            assert!(e.contains("1 to 4 displays"), "{bad}: {e}");
            assert_eq!(count(), 2, "{bad}");
        }
        // The count and the sizes given together are taken together, up and down.
        for (n, sizes) in [("2", "2560x1440,16:9"), ("1", "2560x1440")] {
            let line = ["reims-ctl", "set", "t", "--displays", n, "--resolution"];
            set(set_args(&[&line[..], &[sizes]].concat()), host).unwrap();
            let display = Vm::load(&dir).unwrap().config.display;
            assert_eq!(
                (display.count.to_string(), display.resolution),
                (n.into(), sizes.into())
            );
        }
        std::fs::write(
            dir.join(vm::CONFIG_FILE),
            config("graphics = \"vmware-svga\""),
        )
        .unwrap();
        let e = set(set_args(&["reims-ctl", "set", "t", "--displays=3"]), host);
        let e = format!("{:#}", e.unwrap_err());
        assert!(e.contains("VMware SVGA has one display"), "{e}");
        assert_eq!(count(), 1);
        set(
            set_args(&["reims-ctl", "set", "t", "--displays", "1"]),
            host,
        )
        .unwrap();
        assert_eq!(count(), 1);
    }

    /// A VM's summary says when its SATA disk moves to NVMe: at its next start where its
    /// settings name no controller, and after its installer is ejected where it has one. `set
    /// --disk-controller ahci` saves SATA, which then stays, and the summary says SATA alone.
    #[test]
    fn the_summary_says_when_a_sata_disk_moves_and_set_ahci_keeps_it() {
        let env = Env::new("set-disk-controller");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let host = Host::current();
        let disk = |vm: &Vm| {
            let said = describe(vm, host, None);
            said.into_iter().find(|(k, _)| k == "disk").unwrap().1
        };
        let mut vm = Vm::load(&dir).unwrap();
        assert_eq!(
            disk(&vm),
            "disk.qcow2 (qcow2, SATA, NVMe from its next start)"
        );
        vm.config.q35.as_mut().unwrap().installer = Some("/isos/BaseSystem.img".into());
        assert_eq!(
            disk(&vm),
            "disk.qcow2 (qcow2, SATA, NVMe from its first start after its installer is ejected)"
        );
        set(
            set_args(&["reims-ctl", "set", "t", "--disk-controller", "ahci"]),
            host,
        )
        .unwrap();
        let file = std::fs::read_to_string(dir.join(vm::CONFIG_FILE)).unwrap();
        assert!(file.contains("disk_controller = \"ahci\"\n"), "{file}");
        assert_eq!(disk(&Vm::load(&dir).unwrap()), "disk.qcow2 (qcow2, SATA)");
        set(
            set_args(&["reims-ctl", "set", "t", "--disk-controller", "nvme"]),
            host,
        )
        .unwrap();
        assert_eq!(disk(&Vm::load(&dir).unwrap()), "disk.qcow2 (qcow2, NVMe)");
    }

    /// A running VM's summary names the GPU it is on where the one its settings pick was not found,
    /// or the CPU implementation it is drawn by, and the picked one again once that run ends.
    #[test]
    fn the_summary_names_the_gpu_a_vm_runs_on() {
        let env = Env::new("gpu-not-found");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let mut vm = Vm::load(&dir).unwrap();
        vm.config.graphics = Some(vm::Graphics::ReimsVgpu);
        vm.config.gpu.select = Some("10de:2204".into());
        vm.config.gpu.name = Some("NVIDIA GeForce RTX 3090".into());
        let host = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let gpu = |vm: &Vm| {
            let said = describe(vm, host, None);
            said.into_iter().find(|(k, _)| k == "gpu").unwrap().1
        };
        let log = vm.qemu_log();
        std::fs::create_dir_all(log.parent().unwrap()).unwrap();
        let said = "started t\n----\nreims-vgpu WARN x: not the GPU asked for: 10de:2204 was not \
                    found, so the VM runs on AMD Radeon 780M\n";
        std::fs::write(&log, said).unwrap();
        assert_eq!(gpu(&vm), "NVIDIA GeForce RTX 3090");
        let mut qemu = runtime::test_qemu(&vm.pidfile());
        assert_eq!(
            gpu(&vm),
            "AMD Radeon 780M, as NVIDIA GeForce RTX 3090 was not found"
        );
        let said = "started t again\n----\nreims-vgpu WARN x: drawing on the CPU, which is very slow: the \
                    VM runs on llvmpipe\n";
        std::fs::write(&log, said).unwrap();
        assert_eq!(
            gpu(&vm),
            "none: it is drawn on the CPU, by llvmpipe, which is very slow"
        );
        let _ = qemu.kill();
        let _ = qemu.wait();
        assert_eq!(gpu(&vm), "NVIDIA GeForce RTX 3090");
    }

    /// The summary names the GPU the library picked where the settings leave it automatic, by the
    /// log of the VM's run or of its last one; and the rule where no log names one, or where the
    /// GPU was picked in the settings then.
    #[test]
    fn the_summary_names_the_gpu_that_automatic_picked() {
        let env = Env::new("gpu-automatic");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let mut vm = Vm::load(&dir).unwrap();
        vm.config.graphics = Some(vm::Graphics::ReimsVgpu);
        let host = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let gpu = |vm: &Vm| {
            let said = describe(vm, host, None);
            said.into_iter().find(|(k, _)| k == "gpu").unwrap().1
        };
        let rule = "automatic: the only GPU, or a discrete one before an integrated one";
        assert_eq!(gpu(&vm), rule);
        let log = vm.qemu_log();
        std::fs::create_dir_all(log.parent().unwrap()).unwrap();
        let picks = |n: &str, why: &str| {
            let said = format!(
                "started t {n}\n----\nreims-vgpu INFO x: Vulkan device 0: Radeon 780M (integrated)\n\
                 reims-vgpu INFO x: the library's GPU is Vulkan device 1, NVIDIA RTX 3090 (NV): \
                 {why}\n"
            );
            std::fs::write(&log, said).unwrap();
        };
        picks(
            "once",
            "first of the candidates by kind (discrete, integrated, virtual, CPU), then in the \
             loader's order; passed over Vulkan device 2, old: too old",
        );
        assert_eq!(
            gpu(&vm),
            "automatic: NVIDIA RTX 3090 (NV) at its last start"
        );
        assert!(runtime::guest_drivers_warning(&vm).is_empty());
        let mut qemu = runtime::test_qemu(&vm.pidfile());
        assert_eq!(gpu(&vm), "automatic: NVIDIA RTX 3090 (NV)");
        picks(
            "again",
            "MESA_VK_DEVICE_SELECT names it (10de:2204), as the host's user picked",
        );
        assert_eq!(gpu(&vm), rule);
        let _ = qemu.kill();
        let _ = qemu.wait();
    }

    /// `set --refresh-rate` takes a number of hertz, which the VM's settings keep and its summary
    /// names, and auto clears it, saving none; 0, a negative rate and what is no number are
    /// refused with a plain message, saving nothing.
    #[test]
    fn set_takes_a_refresh_rate_and_auto_clears_it() {
        let env = Env::new("set-refresh-rate");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let rate = || Vm::load(&dir).unwrap().config.display.refresh_rate;
        let host = Host::current();
        let set_rate = |r: &str| {
            let given = format!("--refresh-rate={r}");
            set(set_args(&["reims-ctl", "set", "t", &given]), host)
        };
        assert_eq!(rate(), None);
        set_rate("60").unwrap();
        assert_eq!(rate(), Some(60.0));
        let said = describe(&Vm::load(&dir).unwrap(), host, None);
        let line = (
            "refresh rate".to_string(),
            "60 Hz, or its screen's where that is lower".to_string(),
        );
        assert!(said.contains(&line), "{said:?}");
        for bad in ["0", "-60", "fast", "NaN", "2000"] {
            let e = format!("{:#}", set_rate(bad).unwrap_err());
            assert!(e.contains("a refresh rate is "), "{bad}: {e}");
            assert_eq!(rate(), Some(60.0), "{bad}");
        }
        set_rate("auto").unwrap();
        assert_eq!(rate(), None);
        let file = std::fs::read_to_string(dir.join(vm::CONFIG_FILE)).unwrap();
        assert!(!file.contains("refresh"), "{file}");
    }

    /// `set --threads-per-core` keeps the cores and changes the vCPUs, where `--cpus` gives none,
    /// and `show` says both; an odd count of two threads each is refused, and so are an arm64 VM's
    /// threads, saving nothing.
    #[test]
    fn set_gives_each_core_one_or_two_threads() {
        let env = Env::new("set-threads");
        let eight = create::HostCores {
            performance: 8,
            efficiency: 0,
        };
        create::on_a_host_of(eight, 16, 65536);
        let (x86, arm) = (env.root.join("vms/t"), env.root.join("vms/a"));
        register("t", &x86, &config(""));
        register(
            "a",
            &arm,
            "name = \"a\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
             disk = \"disk.img\"\n[vmapple]\naux = \"aux.img\"\necid = \"0x1\"\n",
        );
        let host = Host::current();
        let set_to = |vm: &str, args: &[&str]| {
            let argv = [&["reims-ctl", "set", vm][..], args].concat();
            set(set_args(&argv), host).map_err(|e| format!("{e:#}"))
        };
        let of = |dir: &Path| {
            let c = Vm::load(dir).unwrap().config;
            (c.cpus, c.threads_per_core)
        };
        let said = || {
            let said = describe(&Vm::load(&x86).unwrap(), host, None);
            said.into_iter().find(|(k, _)| k == "cpus").unwrap().1
        };
        set_to("t", &["--cpus", "8"]).unwrap();
        assert_eq!((of(&x86), said()), ((8, None), "8".into()));
        set_to("t", &["--threads-per-core", "2"]).unwrap();
        assert_eq!(of(&x86), (16, Some(2)));
        assert_eq!(said(), "16 (8 cores, 2 threads each)");
        set_to("t", &["--cpus", "12"]).unwrap();
        assert_eq!(said(), "12 (6 cores, 2 threads each)");
        let odd = set_to("t", &["--cpus", "7"]).unwrap_err();
        assert!(odd.contains("give an even number of CPUs"), "{odd}");
        set_to("t", &["--threads-per-core", "1"]).unwrap();
        assert_eq!((of(&x86), said()), ((6, Some(1)), "6".into()));
        set_to("t", &["--cpus", "10", "--threads-per-core", "2"]).unwrap();
        assert_eq!(said(), "10 (5 cores, 2 threads each)");
        let e = set_to("a", &["--threads-per-core", "2"]).unwrap_err();
        assert!(e.contains("an arm64 VM's cores have one each"), "{e}");
        let e = set_to("a", &["--cpus", "17"]).unwrap_err();
        assert_eq!(e, "an arm64 VM takes at most 16 CPUs, not 17");
        assert_eq!(of(&arm), (2, None));
        // One that has more already takes other settings, and fewer CPUs.
        let mut had = Vm::load(&arm).unwrap();
        had.config.cpus = 24;
        had.save().unwrap();
        set_to("a", &["--memory", "8G"]).unwrap();
        assert_eq!(of(&arm), (24, None));
        set_to("a", &["--cpus", "16"]).unwrap();
        assert_eq!(of(&arm), (16, None));
    }

    /// `set --serial` saves an arm64 VM's serial number, or a random one for `new`, which its
    /// summary names; a VM with none saved keeps none through other changes. What is no serial
    /// number is refused, and so is one while the VM's extra arguments give it, and an x86-64
    /// VM's, saving nothing.
    #[test]
    fn set_gives_an_arm64_vm_a_serial_number() {
        let env = Env::new("set-serial");
        let dir = env.root.join("vms/t");
        register(
            "t",
            &dir,
            "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
             disk = \"disk.img\"\n[vmapple]\naux = \"aux.img\"\necid = \"0x1\"\n",
        );
        let host = Host::current();
        let set_to = |args: &[&str]| {
            let argv = ["reims-ctl", "set", "t"].iter().chain(args);
            set(set_args(&argv.copied().collect::<Vec<_>>()), host)
        };
        let saved = || Vm::load(&dir).unwrap().config.vmapple.unwrap().serial;
        let said = || {
            let said = describe(&Vm::load(&dir).unwrap(), host, None);
            said.into_iter().find(|(k, _)| k == "serial").unwrap().1
        };
        let settings = || Vm::load(&dir).unwrap().config;
        let first = settings();
        set_to(&["--cpus", "3"]).unwrap();
        assert_eq!(saved(), None);
        assert_eq!(said(), "1234, QEMU's own");
        assert_eq!(serial_said(&first, &settings()), None);
        set_to(&["--serial", "MYMAC01"]).unwrap();
        assert_eq!(saved().as_deref(), Some("MYMAC01"));
        assert_eq!(said(), "MYMAC01");
        assert_eq!(
            serial_said(&first, &settings()).unwrap(),
            "t: its serial number was 1234 and is now MYMAC01. macOS reads it when the VM is shut \
             down and started again, not at a restart. reims-ctl set t --serial 1234 sets the old \
             one back"
        );
        for bad in ["", "A-1", "A B", &"Z".repeat(32)] {
            let e = format!("{:#}", set_to(&["--serial", bad]).unwrap_err());
            assert!(e.contains("1 to 31 letters and digits"), "{bad}: {e}");
            assert_eq!(saved().as_deref(), Some("MYMAC01"), "{bad}");
        }
        set_to(&["--serial", "new"]).unwrap();
        let new = saved().unwrap();
        assert!(new.starts_with("REIMS"), "{new}");

        // Back to either of those an earlier reims-ctl left: none saved, and so 1234, and one of 15
        // characters.
        for old in ["1234", "REIMSM9EDU3QQMX"] {
            set_to(&["--serial", old]).unwrap();
            assert_eq!(saved().as_deref(), Some(old));
            let before = settings();
            set_to(&["--serial", "new"]).unwrap();
            let line = serial_said(&before, &settings()).unwrap();
            let back = format!("reims-ctl set t --serial {old} sets the old one back");
            assert!(line.ends_with(&back), "{line}");
        }
        let new = saved().unwrap();

        set_to(&["--extra-args", "-global vmapple-cfg.serial=MINE1"]).unwrap();
        assert_eq!(said(), "MINE1, from its extra args");
        let e = format!("{:#}", set_to(&["--serial", "MYMAC02"]).unwrap_err());
        assert!(e.contains("already give it the serial number MINE1"), "{e}");
        assert_eq!(saved(), Some(new));
        set_to(&["--extra-args", "", "--serial", "MYMAC02"]).unwrap();
        assert_eq!(said(), "MYMAC02");

        register("x", &env.root.join("vms/x"), &config(""));
        let x86 = set_args(&["reims-ctl", "set", "x", "--serial", "MYMAC01"]);
        let e = format!("{:#}", set(x86, host).unwrap_err());
        assert!(e.contains("only an arm64 VM's can be set"), "{e}");
    }

    /// `set --graphics` refuses VMware SVGA for an arm64 VM, which runs on reims-vgpu's own device
    /// alone and would not start, saving nothing; it takes reims-vgpu, which such a VM has.
    #[test]
    fn set_refuses_vmware_svga_for_an_arm64_vm() {
        let env = Env::new("set-arm64-graphics");
        let dir = env.root.join("vms/t");
        register(
            "t",
            &dir,
            "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
             disk = \"disk.img\"\n[vmapple]\naux = \"aux.img\"\necid = \"0x1\"\n",
        );
        let host = Host::current();
        let set_to = |g: &str| {
            let argv = ["reims-ctl", "set", "t", "--graphics", g];
            set(set_args(&argv), host)
        };
        let graphics = || Vm::load(&dir).unwrap().config.graphics();
        let e = set_to("vmware-svga").map_err(|e| format!("{e:#}"));
        assert_eq!(graphics(), vm::Graphics::ReimsVgpu, "{e:?}");
        let e = e.unwrap_err();
        assert!(e.contains("runs on reims-vgpu's own device"), "{e}");
        set_to("reims-vgpu").unwrap();
        assert_eq!(graphics(), vm::Graphics::ReimsVgpu);
    }

    /// `set --extra-args` refuses a backslash outside single quotes, saving nothing, as the
    /// shell's quoting would drop it from a Windows path, and saves a Windows path between single
    /// quotes as written.
    #[test]
    fn set_extra_args_refuses_a_backslash_outside_single_quotes() {
        let env = Env::new("set-extra-args");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let host = Host::current();
        let set_args_to = |a: &str| {
            set(
                set_args(&["reims-ctl", "set", "t", "--extra-args", a]),
                host,
            )
        };
        let e = set_args_to(r"-qmp unix:D:\vms\t\fe.sock").unwrap_err();
        assert!(
            format!("{e:#}").contains("backslash outside single quotes"),
            "{e:#}"
        );
        assert!(Vm::load(&dir).unwrap().config.extra_args.is_empty());
        set_args_to(r"-qmp 'unix:D:\vms\t\fe.sock'").unwrap();
        assert_eq!(
            Vm::load(&dir).unwrap().config.extra_args,
            ["-qmp", r"unix:D:\vms\t\fe.sock"]
        );
    }

    /// `set --network bridged` saves it on Linux and says what this host still needs; a Mac and
    /// Windows refuse it with why, saving nothing. `--network` alone is the shared one again.
    #[test]
    fn set_network_bridged_is_for_linux_hosts() {
        use crate::host::{Arch, Os};
        let env = Env::new("set-bridged");
        crate::testenv::made_up_host(&env);
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let host = |os, arch| Host { os, arch };
        let network = || Vm::load(&dir).unwrap().config.network;
        let set_on = |given: &str, host| set(set_args(&["reims-ctl", "set", "t", given]), host);
        for (os, says) in [
            (Os::Mac, "programs Apple has approved"),
            (Os::Windows, "another project's network driver"),
        ] {
            let e = set_on("--network=bridged", host(os, Arch::X86_64)).unwrap_err();
            assert!(format!("{e:#}").contains(says), "{e:#}");
            assert!(!network().bridged);
        }
        let linux = host(Os::Linux, Arch::X86_64);
        set_on("--network=bridged", linux).unwrap();
        assert!(network().is_bridged());
        let vm = Vm::load(&dir).unwrap();
        let shown = describe(&vm, linux, None);
        let line = &shown.iter().find(|(k, _)| k == "network").unwrap().1;
        assert!(line.starts_with("Bridge, mac "), "{line}");
        assert_eq!(
            crate::bridge::notes(&vm, linux),
            ["Bridge isn't set up on this computer yet: reims-ctl bridge install does that once"]
        );
        set_on("--network", linux).unwrap();
        assert!(network().enabled && !network().bridged);
        set_on("--network=false", linux).unwrap();
        assert!(!network().enabled);
    }

    /// `set --forward` replaces a VM's forwards with the ones given, which its summary's network
    /// line (`show`, and the VM's pane in the interface) names after the SSH port; `--forward none`
    /// clears them. None beside another forward, a forward over the SSH port and one that does not
    /// parse are refused, saving nothing.
    #[test]
    fn set_replaces_forwards_and_none_clears_them() {
        let env = Env::new("set-forwards");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let host = Host::current();
        let set_forwards = |given: &[&str]| {
            let mut argv = vec!["reims-ctl", "set", "t", "--ssh-port", "2222"];
            for f in given {
                argv.extend(["--forward", *f]);
            }
            set(set_args(&argv), host)
        };
        let network = || {
            let vm = Vm::load(&dir).unwrap();
            let line = describe(&vm, host, None)
                .into_iter()
                .find(|(k, _)| k == "network")
                .unwrap()
                .1;
            (line, vm.config.network.mac)
        };
        set_forwards(&["tcp:0.0.0.0:1445-:445", "udp:127.0.0.1:5353-:5353"]).unwrap();
        let (line, mac) = network();
        let both = format!(
            "user, mac {mac}, ssh on 127.0.0.1:2222, forwards tcp:0.0.0.0:1445-:445, \
             udp:127.0.0.1:5353-:5353"
        );
        assert_eq!(line, both);
        for (given, refused) in [
            (
                &["none", "tcp:127.0.0.1:6000-:22"][..],
                "--forward none takes no other --forward",
            ),
            (&["tcp:0.0.0.0:2222-:22"][..], "is forwarded twice"),
            (&["tcp:10.0.2.2:6000-:22"][..], "a forward binds 127.0.0.1"),
        ] {
            let e = format!("{:#}", set_forwards(given).unwrap_err());
            assert!(e.contains(refused), "{given:?}: {e}");
            assert_eq!(network().0, both, "{given:?}");
        }
        set_forwards(&["none"]).unwrap();
        assert_eq!(
            network().0,
            format!("user, mac {mac}, ssh on 127.0.0.1:2222")
        );
        let file = std::fs::read_to_string(dir.join(vm::CONFIG_FILE)).unwrap();
        assert!(!file.contains("forwards"), "{file}");
    }

    /// `set --wireless` is refused on a host that can't have it, saving nothing, and may always be
    /// turned off. A VM that has it on there, as one brought from a Linux host, says so on its
    /// summary, and its warnings say why it has none: it is not kept from starting.
    #[test]
    fn set_wireless_is_refused_where_it_cannot_be_had() {
        use crate::host::{Arch, Os};
        use crate::wireless::Refusal;
        let env = Env::new("set-wireless");
        let dir = env.root.join("vms/t");
        register("t", &dir, &config(""));
        let mac = Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        };
        let set_t = |given: &str| set(set_args(&["reims-ctl", "set", "t", given]), mac);
        let saved = || std::fs::read_to_string(dir.join(vm::CONFIG_FILE)).unwrap();
        let before = saved();
        let refused = set_t("--wireless").unwrap_err();
        assert_eq!(refused.downcast_ref(), Some(&Refusal::OtherHost));
        assert_eq!(saved(), before);

        std::fs::write(dir.join(vm::CONFIG_FILE), config("wireless = true")).unwrap();
        let vm = Vm::load(&dir).unwrap();
        let summary = describe(&vm, mac, None);
        let line = (
            "wireless".to_string(),
            "this host's Wi-Fi and Bluetooth".to_string(),
        );
        assert!(summary.contains(&line), "{summary:?}");
        // An arm64 VM has the Wi-Fi card alone.
        let mut arm = vm.clone();
        arm.config.profile = Profile::VmappleArm64;
        let line = ("wireless".to_string(), "this host's Wi-Fi".to_string());
        let summary = describe(&arm, mac, None);
        assert!(summary.contains(&line), "{summary:?}");
        assert_eq!(
            crate::wireless::left_out(&vm, mac),
            [
                "No Wi-Fi or Bluetooth of this host's: wireless gives a VM this host's Wi-Fi and \
              Bluetooth, and only Linux and Windows hosts have it yet"
            ]
        );
        assert_eq!(crate::wireless::given(&vm, mac), Default::default());
        set_t("--wireless=false").unwrap();
        let vm = Vm::load(&dir).unwrap();
        assert!(!vm.config.wireless && !saved().contains("wireless"));
        assert!(crate::wireless::left_out(&vm, mac).is_empty());
    }

    /// The summary of a VM with wireless on that gets no Bluetooth says that AirPlay needs it, or of
    /// one with an older macOS that it needs macOS 26. With wireless off it has no AirPlay line.
    #[test]
    #[cfg(unix)]
    fn a_vms_summary_says_that_airplay_needs_bluetooth() {
        use crate::host::{Arch, Os};
        let env = Env::new("airplay-line");
        crate::testenv::wifi_alone(&env);
        let linux = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let line = |name: &str, wireless: &str, version: &str| {
            let dir = env.root.join("vms").join(name);
            std::fs::create_dir_all(&dir).unwrap();
            let config = config(&format!("disk_format = \"raw\"\n{wireless}"));
            std::fs::write(dir.join(vm::CONFIG_FILE), config).unwrap();
            let vm = Vm::load(&dir).unwrap();
            crate::macos::tests::macos_disk(&vm.disk(), version, "1A1");
            let summary = describe(&vm, linux, None);
            let line = summary.into_iter().find(|(k, _)| k == "AirPlay");
            line.map(|(_, says)| says)
        };
        assert_eq!(
            line("t26", "wireless = true", "26.7.2").as_deref(),
            Some("It can't: it needs a Bluetooth adapter that this computer shares with the VM.")
        );
        assert_eq!(
            line("t15", "wireless = true", "15.8.5").as_deref(),
            Some("It can't: it needs macOS 26 in the VM.")
        );
        assert_eq!(line("off", "", "26.7.2"), None);
    }

    /// On Windows, `create` and `set` given a forward on every interface say, once, that other
    /// hosts reach it only once QEMU is allowed through Windows' firewall; forwards on 127.0.0.1
    /// alone, and every other host, get nothing.
    #[test]
    fn a_forward_on_every_interface_names_windows_firewall_once_on_windows() {
        let smb = vm::Forward::parse("tcp:0.0.0.0:1445-:445").unwrap();
        let mdns = vm::Forward::parse("udp:0.0.0.0:5353-:5353").unwrap();
        let ssh = vm::Forward::parse("tcp:127.0.0.1:2222-:22").unwrap();
        let note = firewall_note(&[smb], true).unwrap();
        assert_eq!(
            note,
            "other hosts reach a forward on every interface (0.0.0.0) only once QEMU is allowed \
             through Windows' firewall: Windows asks the first time QEMU listens, and blocks it \
             until it is allowed"
        );
        assert_eq!(firewall_note(&[smb, mdns, ssh], true), Some(note));
        assert_eq!(firewall_note(&[ssh], true), None);
        assert_eq!(firewall_note(&[], true), None);
        assert_eq!(firewall_note(&[smb, mdns], false), None);
    }

    /// A VM's summary and its printed command say how many windows it opens: one, as before
    /// the setting, or one for each display.
    #[test]
    fn a_vms_summary_says_how_many_windows_it_opens() {
        let mut vm = Vm {
            dir: "/nonexistent/reims-ctl/t".into(),
            config: toml::from_str(&config("")).unwrap(),
        };
        let host = Host::current();
        let line = |vm: &Vm| {
            describe(vm, host, None)
                .into_iter()
                .find(|(k, _)| k.starts_with("display"))
                .unwrap()
        };
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        assert_eq!(
            line(&vm),
            pair(
                "display",
                "one, in a window opening at 1920x1080, whose size the guest follows"
            )
        );
        assert!(script_comment(&vm, false).contains("\nIts window opens under -display none;"));
        vm.config.display.count = 2;
        vm.config.display.resolution = "2560x1440".into();
        assert_eq!(
            line(&vm),
            pair(
                "displays",
                "2, in 2 windows opening at 2560x1440, whose sizes the guest follows"
            )
        );
        assert!(
            script_comment(&vm, false)
                .contains("\nIts 2 windows, one for each display, open under -display none;"),
            "{}",
            script_comment(&vm, false)
        );
        vm.config.display.resolution = "2560x1440,1920x1080".into();
        let each = line(&vm).1;
        assert!(
            each.starts_with("2, in 2 windows opening at 2560x1440 and 1920x1080, "),
            "{each}"
        );
        vm.config.display.resolution = "16:9,2560x1440".into();
        let shaped = line(&vm).1;
        assert!(
            shaped.starts_with("2, in 2 windows opening at 1920x1080 keeping 16:9 and 2560x1440, "),
            "{shaped}"
        );
        vm.config.display.borderless = true;
        assert_eq!(
            line(&vm),
            pair(
                "displays",
                "2, in 2 borderless windows, each filling its screen"
            )
        );
        vm.config.display.count = 1;
        assert_eq!(
            line(&vm),
            pair("display", "one, filling its screen, borderless")
        );
        // VMware SVGA's one display is QEMU's window, which the graphics line names.
        vm.config.display.count = 2;
        vm.config.graphics = Some(vm::Graphics::VmwareSvga);
        assert!(
            !describe(&vm, host, None)
                .iter()
                .any(|(k, _)| k.starts_with("display"))
        );
        assert!(!script_comment(&vm, false).contains("windows"));
    }

    /// A VM, `name`, of `graphics` (a settings line, or empty), whose variables name no screen
    /// whatever this process's are, with `env` over that.
    #[cfg(all(unix, not(target_os = "macos")))]
    fn screenless_vm(name: &str, graphics: &str, env: &[(&str, &str)]) -> Vm {
        let mut config: vm::VmConfig = toml::from_str(&config(graphics)).unwrap();
        config.name = name.into();
        config.extra_env = [("WAYLAND_DISPLAY", ""), ("DISPLAY", "")]
            .iter()
            .chain(env)
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Vm {
            dir: format!("/nonexistent/reims-ctl/{name}").into(),
            config,
        }
    }

    /// doctor fails on the desktop only where a VM would open a window and finds no screen: one
    /// on reims-vgpu's own device without REIMS_VGPU_WINDOW=0. VMs started headless, VMware
    /// SVGA's (QEMU's window, left out without a screen), one whose own variables name a screen,
    /// and no VMs at all need no session of this process's. On Linux, the one unix host whose
    /// screen a VM's variables can name ([`crate::host::has_screen`]); a Mac's is its session's.
    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn doctor_wants_a_desktop_only_for_a_vms_window() {
        let check = |session, vms: &[Vm]| desktop_check(session, "found", "no session", vms);
        let windowed = screenless_vm("w", "", &[]);
        let headless = screenless_vm("h", "", &[("REIMS_VGPU_WINDOW", "0")]);
        let svga = screenless_vm("s", "graphics = \"vmware-svga\"", &[]);
        let shown = screenless_vm("d", "", &[("DISPLAY", ":1")]);
        assert!(opens_window(&windowed) && opens_window(&shown));
        assert!(!opens_window(&headless) && !opens_window(&svga));

        let found = check(true, std::slice::from_ref(&windowed));
        assert_eq!(found, (true, "found".to_string()));
        let (ok, detail) = check(false, &[]);
        assert!(ok && detail.contains("there are no VMs yet"), "{detail}");
        let (ok, detail) = check(false, &[headless.clone(), svga.clone(), shown.clone()]);
        assert!(ok && detail.contains("no VM here needs one"), "{detail}");
        let (ok, detail) = check(false, &[headless.clone(), windowed.clone()]);
        assert!(!ok, "{detail}");
        assert!(
            detail.starts_with("no session, and w opens a window, which needs a desktop session"),
            "{detail}"
        );
        assert!(
            detail.contains("reims-ctl start NAME --headless"),
            "{detail}"
        );
        let (ok, detail) = check(false, &[windowed, screenless_vm("x", "", &[])]);
        assert!(!ok && detail.contains("w, x open a window"), "{detail}");
    }

    /// On arm64 Linux, as on x86-64, doctor lists the host's GPUs, and fails where it finds none.
    #[test]
    fn doctor_lists_an_arm64_linux_hosts_gpus() {
        let env = Env::new("doctor-vulkan");
        // None named by whoever runs the tests: doctor would say that instead.
        env.set("VK_DRIVER_FILES", "");
        env.set("VK_ICD_FILENAMES", "");
        let host = Host {
            os: crate::host::Os::Linux,
            arch: crate::host::Arch::Aarch64,
        };
        let vulkan = |gpus: &dyn Fn() -> Vec<gpu::GpuInfo>| {
            let mut lines = Vec::new();
            doctor_on(host, &|| Some((7, 3)), gpus, &|| None, &mut |l| {
                lines.push(l)
            })
            .unwrap();
            lines.retain(|l| l.contains(" vulkan: "));
            lines
        };
        let apple = || -> Vec<gpu::GpuInfo> {
            vec![
                serde_json::from_value(serde_json::json!({
                    "name": "Apple M1", "vendor_id": 0x10005, "device_id": 0,
                    "kind": "integrated", "driver_file": "/icd/asahi_icd.aarch64.json",
                }))
                .unwrap(),
            ]
        };
        assert_eq!(
            vulkan(&apple),
            ["ok   vulkan: Apple M1 (integrated, asahi_icd.aarch64.json)"]
        );
        let none = vulkan(&Vec::new);
        assert!(
            none.len() == 1
                && none[0]
                    .starts_with("FAIL vulkan: no GPU found: install your GPU's Vulkan driver"),
            "{none:?}"
        );
    }

    /// doctor's vulkan line fails where every device is a CPU implementation, by its kind, and
    /// where the library's check finds no GPU a VM can run on, with what the GPU lacks; it is ok
    /// where that check finds one, and where it is not known.
    #[test]
    fn doctor_fails_a_host_that_can_only_draw_on_the_cpu() {
        let listed = |name: &str, kind: &str| -> gpu::GpuInfo {
            serde_json::from_value(serde_json::json!({
                "name": name, "vendor_id": 1, "device_id": 2, "kind": kind,
                "driver_file": "/icd/a.json",
            }))
            .unwrap()
        };
        let checked = |name: &str, cpu, lacks: &[&str]| gpu::Checked {
            name: name.into(),
            cpu,
            lacks: lacks.iter().map(|l| l.to_string()).collect(),
        };
        let line =
            |gpus: &[gpu::GpuInfo], checked| vulkan_line(gpus, checked, "install it", || None);
        let cpu = listed("llvmpipe", "cpu");
        let (ok, said) = line(std::slice::from_ref(&cpu), None);
        assert!(!ok);
        assert_eq!(
            said,
            "llvmpipe (cpu, a.json): VMs are drawn on the CPU, which is very slow, as no GPU \
             was found: install it"
        );
        let both = [listed("Old card", "discrete"), cpu];
        let old = checked("Old card", false, &["Vulkan 1.3; it has 1.1.7"]);
        let slow = checked("llvmpipe", true, &[]);
        let (ok, said) = line(&both, Some(vec![old, slow.clone()]));
        assert!(!ok);
        assert!(
            said.contains(
                "no VM can run on a GPU here, as Old card lacks what VMs need (Vulkan 1.3; it has \
                 1.1.7). A newer driver may have it"
            ),
            "{said}"
        );
        assert!(line(&both, Some(vec![checked("Old card", false, &[]), slow])).0);
        assert!(line(&both, None).0);
        // A GPU this account may not open, whose driver needs no install.
        let closed = || Some("you can't open it".to_string());
        for (gpus, checked) in [
            (&both[1..], None),
            (&both[..0], None),
            (&both[1..], Some(vec![])),
        ] {
            let (ok, said) = vulkan_line(gpus, checked, "install it", closed);
            assert!(!ok && said.ends_with(" you can't open it"), "{said}");
        }
    }

    /// Whether this process takes Ctrl-C and SIGTERM itself, rather than ending at them.
    #[cfg(unix)]
    fn taken() -> [bool; 2] {
        [libc::SIGINT, libc::SIGTERM].map(|signal| {
            // SAFETY: a null action only reads the signal's, into a structure of its own.
            unsafe {
                let mut now: libc::sigaction = std::mem::zeroed();
                assert_eq!(libc::sigaction(signal, std::ptr::null(), &mut now), 0);
                // A shell can start its background jobs with the signals ignored.
                ![libc::SIG_DFL, libc::SIG_IGN].contains(&now.sa_sigaction)
            }
        })
    }

    /// Ctrl-C is a create's to take only while it makes the VM: the start after it, which can wait
    /// long for an arm64 VM's first boot, ends at Ctrl-C and SIGTERM, as a start by itself does.
    #[cfg(unix)]
    #[test]
    fn a_create_gives_ctrl_c_back_before_its_start() {
        // Held against the tests whose starts take the signals too.
        let _env = crate::testenv::Env::new("create-interrupt");
        assert_eq!(taken(), [false; 2]);
        assert_eq!(stopping_at_interrupt(true, taken), [true; 2]);
        assert_eq!(taken(), [false; 2]);
        assert_eq!(stopping_at_interrupt(false, taken), [false; 2]);
    }

    /// Ctrl-C ends an upgrade's question, and stops the upgrade itself only once it is agreed to.
    #[cfg(unix)]
    #[test]
    fn ctrl_c_ends_an_upgrades_question() {
        // Held against the tests whose starts take the signals too.
        let _env = crate::testenv::Env::new("upgrade-interrupt");
        for (yes, answer) in [(false, true), (false, false), (true, false)] {
            let mut stops = None;
            let ask = || {
                assert_eq!(taken(), [false; 2], "at the question");
                answer
            };
            let agreed = agreed_then_stopping(yes, ask, &mut stops);
            assert_eq!(agreed, yes || answer);
            assert_eq!(taken(), [agreed; 2], "after it");
            drop(stops);
            assert_eq!(taken(), [false; 2], "once it is done");
        }
    }

    /// Nothing ends reims-ctl as it saves a VM, or brings a suspended one back: Ctrl-C asks that work
    /// to be given up, and SIGTERM and the terminal's close, as when the person logs out, do
    /// nothing. A start of a VM that is not suspended takes none of them.
    #[cfg(unix)]
    #[test]
    fn no_signal_ends_a_suspend_or_what_brings_the_vm_back() {
        static OURS: AtomicBool = AtomicBool::new(false);
        let env = Env::new("suspend-signals");
        let mut c = crate::vm::tests::x86_64_config();
        (c.disk, c.disk_format) = ("disk.img".into(), vm::ImageFormat::Raw);
        let vm = Vm {
            dir: env.root.join("t"),
            config: c,
        };
        std::fs::create_dir_all(&vm.dir).unwrap();
        vm.save().unwrap();
        let vms = vec![vm::Entry {
            name: "t".into(),
            dir: vm.dir.clone(),
        }];
        Registry { vms }.save().unwrap();

        // Whether each signal reached the test, whose own the process's signals are, and Ctrl-C the
        // flag that gives the work up.
        let sent = || {
            let to_us = [libc::SIGTERM, libc::SIGHUP, libc::SIGINT].map(|signal| {
                OURS.store(false, Ordering::SeqCst);
                // SAFETY: a handler of this process's own takes the signal, or it is ignored.
                assert_eq!(unsafe { libc::raise(signal) }, 0);
                OURS.load(Ordering::SeqCst)
            });
            (
                to_us,
                crate::suspend::cancel_flag().swap(false, Ordering::SeqCst),
            )
        };
        let take_all = || {
            // SAFETY: SIG_DFL is always a valid disposition. A shell can start its background jobs
            // with SIGHUP ignored, which would stay so.
            unsafe { libc::signal(libc::SIGHUP, libc::SIG_DFL) };
            crate::os::at_interrupt_while(&OURS)
        };
        let start = || {
            let mut seen = None;
            let _until_seen = take_all();
            start_cmd("t", false, false, |_| {
                seen = Some(sent());
                Ok(())
            })
            .unwrap();
            seen.unwrap()
        };
        assert_eq!(start(), ([true; 3], false), "a start");

        crate::suspend::tests::leave_suspended(&vm);
        assert_eq!(start(), ([false; 3], true), "one that brings it back");

        let mut seen = None;
        let _until_seen = take_all();
        suspend_cmd("t", |_, _, cancel| {
            assert!(std::ptr::eq(cancel, crate::suspend::cancel_flag()));
            seen = Some(sent());
            Ok("saved".into())
        })
        .unwrap();
        assert_eq!(seen, Some(([false; 3], true)), "a suspend");
    }

    /// An update of a prebuilt release fetches the arm64 VMs' firmware where there is such a VM,
    /// and one it could not download is told, with what follows (the tests download nothing).
    #[test]
    fn an_update_fetches_ambrosia_for_an_arm64_vm_alone() {
        let _env = Env::new("fetch-ambrosia");
        let mut vm = Vm {
            dir: "/nonexistent/reims-ctl/t".into(),
            config: toml::from_str(&config("")).unwrap(),
        };
        assert_eq!(fetch_ambrosia(&[]), None);
        assert_eq!(fetch_ambrosia(std::slice::from_ref(&vm)), None);
        vm.config.profile = Profile::VmappleArm64;
        let note = fetch_ambrosia(std::slice::from_ref(&vm)).unwrap();
        assert!(note.contains("the tests download nothing"), "{note}");
        assert!(note.ends_with("which needs the network."), "{note}");
        let line = ["reims-ctl", "__fetch-ambrosia"];
        let command = Cli::try_parse_from(line).unwrap().command.unwrap();
        assert!(own(&command));
    }

    /// The new reims-ctl renews the services of an older install as an update ends, after what it
    /// says of the arm64 VMs' firmware, and says first what it does. With no terminal it asks for
    /// no password, and where one is refused the services stay: it names the command then. It
    /// neither does nor says anything where they are its own or not there.
    #[test]
    fn an_update_renews_older_services() {
        let _env = Env::new("update-old-service");
        let told = "this host's AirDrop service is from an earlier version of reims-vgpu: reims-ctl \
                    bluetooth-sharing install renews it";
        let ran = std::cell::Cell::new(0);
        let tells = |vms: &[Vm], old: bool, terminal: bool, sudo: bool| {
            ran.set(0);
            let services = Services {
                older: &|| old.then(|| told.to_string()),
                begins: &|| Some("Updating it too".into()),
                renewed: &|| {
                    ran.set(ran.get() + 1);
                    match sudo {
                        true => Ok("The AirDrop service is updated".into()),
                        false => bail!("Not updated: sudo did not finish it"),
                    }
                },
                terminal,
            };
            let mut lines = Vec::new();
            after_an_update(vms, &services, &mut |line| lines.push(line));
            (ran.get(), lines)
        };
        let named = format!("warning: {told}");
        let begins = "Updating it too".to_string();
        let done = "The AirDrop service is updated".to_string();
        let refused = "warning: Not updated: sudo did not finish it".to_string();
        assert_eq!(
            tells(&[], true, true, true),
            (1, vec![begins.clone(), done])
        );
        assert_eq!(
            tells(&[], true, true, false),
            (1, vec![begins, refused, named.clone()])
        );
        assert_eq!(tells(&[], true, false, true), (0, vec![named.clone()]));
        assert_eq!(tells(&[], false, true, true), (0, Vec::new()));
        let mut vm = Vm {
            dir: "/nonexistent/reims-ctl/t".into(),
            config: toml::from_str(&config("")).unwrap(),
        };
        vm.config.profile = Profile::VmappleArm64;
        let (_, lines) = tells(&[vm], true, false, true);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[1], named);
    }

    /// As an update ends, a VM that runs on with the monitor it was started with is named, where the
    /// installed one is another: once, so not where the old reims-ctl named it as one that runs on the
    /// QEMU kept for its state
    #[cfg(target_os = "linux")]
    #[test]
    fn an_update_names_the_vms_that_run_on_with_an_older_monitor() {
        let env = Env::new("update-old-monitor");
        let (vm, mut runs, installed) = crate::engine::tests::started_on(&env, "one");
        let services = Services {
            older: &|| None,
            begins: &|| None,
            renewed: &|| Ok(String::new()),
            terminal: false,
        };
        let told = || {
            let mut lines = Vec::new();
            after_an_update(std::slice::from_ref(&vm), &services, &mut |l| lines.push(l));
            lines.retain(|l| l.contains("still uses the older Rootstock"));
            lines.len()
        };
        assert_eq!(told(), 0);
        std::fs::write(&installed, "another").unwrap();
        assert_eq!(told(), 1);
        let kept = vm.dir.join("suspended-qemu/build/bin");
        std::fs::create_dir_all(&kept).unwrap();
        std::fs::write(kept.join(vm.config.profile.qemu_binary()), "").unwrap();
        assert_eq!(told(), 0);
        runs.kill().unwrap();
        runs.wait().unwrap();
    }

    /// doctor fails on /dev/kvm only where a VM this host runs needs KVM: on x86-64 Linux an
    /// x86-64 VM, or the x86-64 VM a create makes where there are none yet; arm64 VMs run on TCG
    /// there. On arm64 Linux every VM runs on KVM.
    #[test]
    fn doctor_wants_kvm_only_where_a_vm_runs_on_it() {
        use crate::host::{Arch, Os};
        let x86 = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let arm = Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        };
        let vm_of = |profile: Profile| {
            let mut config: vm::VmConfig = toml::from_str(&config("")).unwrap();
            config.profile = profile;
            Vm {
                dir: "/nonexistent/reims-ctl/t".into(),
                config,
            }
        };
        let (q35, arm64) = (vm_of(Profile::Q35X86_64), vm_of(Profile::VmappleArm64));
        assert!(needs_kvm(x86, &[]) && needs_kvm(arm, &[]));
        assert!(needs_kvm(x86, &[arm64.clone(), q35.clone()]));
        assert!(!needs_kvm(x86, std::slice::from_ref(&arm64)));
        assert!(needs_kvm(arm, std::slice::from_ref(&arm64)));

        let denied = || Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
        assert_eq!(
            kvm_line(x86, Ok(()), &[], false),
            (true, "usable".to_string())
        );
        let (ok, detail) = kvm_line(x86, denied(), std::slice::from_ref(&q35), false);
        assert!(
            !ok && detail.ends_with("kvm $USER) and log in again"),
            "{detail}"
        );
        // With no /dev/kvm, the kvm group changes nothing.
        let none = || Err(std::io::Error::from(std::io::ErrorKind::NotFound));
        let (ok, detail) = kvm_line(x86, none(), &[q35], false);
        assert!(
            !ok && detail.contains("turn on virtualization") && !detail.contains("kvm group"),
            "{detail}"
        );
        let (ok, detail) = kvm_line(x86, denied(), std::slice::from_ref(&arm64), false);
        assert!(ok, "{detail}");
        assert!(
            detail.contains("no VM here runs on KVM: q35-x86_64 VMs would, so for one, add"),
            "{detail}"
        );
        // Where QEMU has Rootstock, an arm64 VM runs without KVM too, but several times slower.
        for (e, fix) in [
            (denied(), "log in again"),
            (none(), "kvm_amd on an AMD CPU)"),
        ] {
            let (ok, detail) = kvm_line(x86, e, std::slice::from_ref(&arm64), true);
            assert!(ok && detail.ends_with(fix), "{detail}");
            assert!(
                detail
                    .contains("so arm64 VMs run on TCG, QEMU's own emulator, several times slower"),
                "{detail}"
            );
        }
        assert!(!kvm_line(arm, denied(), &[arm64], false).0);
    }

    /// doctor fails on a Windows Hypervisor Platform that is off only where a VM needs it. Where
    /// none does, it names Rootstock only where QEMU has it, with what turns the platform on.
    #[test]
    fn doctor_names_rootstock_where_the_hypervisor_platform_is_all_it_lacks() {
        for rootstock in [false, true] {
            for required in [false, true] {
                let (ok, detail) = hypervisor_line(Some(true), required, rootstock);
                assert!(ok && detail == "on, with a hypervisor running", "{detail}");
            }
            for whpx in [None, Some(false)] {
                let (ok, detail) = hypervisor_line(whpx, true, rootstock);
                assert!(!ok);
                assert_eq!(Some(detail.as_str()), crate::host::whpx_problem(whpx));
                let (ok, detail) = hypervisor_line(whpx, false, rootstock);
                assert!(ok && detail.contains("TCG"), "{detail}");
                assert_eq!(detail.contains("Rootstock"), rootstock, "{detail}");
                assert_eq!(detail.contains("restart Windows"), rootstock, "{detail}");
            }
        }
    }

    #[test]
    fn a_change_of_installer_deletes_only_the_vms_own_copy() {
        let d = std::env::temp_dir().join(format!("reims-ctl-installer-{}", std::process::id()));
        std::fs::create_dir_all(d.join("vm")).unwrap();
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
            installer = "installer.img"
        "#;
        let mut vm = Vm {
            dir: d.join("vm"),
            config: toml::from_str(config).unwrap(),
        };
        vm.save().unwrap();
        let copy = d.join("vm").join(create::INSTALLER_COPY);
        let user = d.join("BaseSystem.img");
        std::fs::write(&copy, [0u8; 4096]).unwrap();
        std::fs::write(&user, [0u8; 4096]).unwrap();
        let installer = |vm: &Vm| vm.config.q35.as_ref().unwrap().installer.clone();
        let mut quiet = |_: &str| {};
        // The copy, named by its path (as the TUI shows it), stays the VM's copy.
        set_installer(&mut vm, Some(copy.clone()), &mut quiet).unwrap();
        assert_eq!(installer(&vm), Some(create::INSTALLER_COPY.into()));
        assert!(copy.is_file());
        // Another installer replaces it, and the copy goes.
        set_installer(&mut vm, Some(user.clone()), &mut quiet).unwrap();
        assert_eq!(installer(&vm), Some(user.clone()));
        assert!(!copy.exists());
        // An installer used in place is never deleted.
        let said = set_installer(&mut vm, None, &mut quiet).unwrap();
        assert_eq!(said, "t: installer removed");
        assert_eq!(installer(&vm), None);
        assert!(user.is_file());
        // With none in it, nothing is said to be removed.
        let said = set_installer(&mut vm, None, &mut quiet).unwrap();
        assert_eq!(said, "t has no installer set");

        // What was saved while it ran stays: here, while a DMG would convert.
        let mut stale = vm.clone();
        vm.config.memory_mib = 8192;
        vm.save().unwrap();
        set_installer(&mut stale, Some(user.clone()), &mut quiet).unwrap();
        let saved = Vm::load(&d.join("vm")).unwrap();
        assert_eq!(saved.config.memory_mib, 8192);
        assert_eq!(installer(&saved), Some(user.clone()));
        assert_eq!(stale.config, saved.config);

        // An installer of the user's, named relative to the VM's directory by hand, is the
        // user's, not the VM's copy: neither a change nor an eject deletes it.
        let other = d.join("Other.img");
        std::fs::write(&other, [0u8; 4096]).unwrap();
        for own in ["BaseSystem.img", "../BaseSystem.img"] {
            let file = vm.dir.join(own);
            std::fs::write(&file, [0u8; 4096]).unwrap();
            for to in [Some(other.clone()), None] {
                vm.config.q35.as_mut().unwrap().installer = Some(own.into());
                vm.save().unwrap();
                set_installer(&mut vm, to.clone(), &mut quiet).unwrap();
                assert!(file.is_file(), "{own} to {to:?}");
            }
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// On Windows a running VM's QEMU holds the VM's copy of its installer open without
    /// FILE_SHARE_DELETE (block/file-win32.c), so that no new copy replaces it and it cannot be
    /// deleted: a DMG is refused before its conversion, which writes gigabytes, and a change
    /// that would delete the copy says that it stays.
    #[cfg(windows)]
    #[test]
    fn a_held_installer_copy_refuses_a_dmg_and_is_said_to_stay() {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};
        let d = std::env::temp_dir().join(format!("reims-ctl-held-copy-{}", std::process::id()));
        std::fs::create_dir_all(d.join("vm")).unwrap();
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
            installer = "installer.img"
        "#;
        let mut vm = Vm {
            dir: d.join("vm"),
            config: toml::from_str(config).unwrap(),
        };
        vm.save().unwrap();
        let copy = d.join("vm").join(create::INSTALLER_COPY);
        std::fs::write(&copy, [0u8; 4096]).unwrap();
        // A UDIF image: it ends in a 512-byte trailer starting `koly`.
        let dmg = d.join("BaseSystem.dmg");
        let mut udif = vec![0u8; 4096];
        udif[4096 - 512..4096 - 508].copy_from_slice(b"koly");
        std::fs::write(&dmg, &udif).unwrap();
        // Opened as QEMU opens a drive's file.
        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&copy)
            .unwrap();
        let installer = |vm: &Vm| vm.config.q35.as_ref().unwrap().installer.clone();
        let mut quiet = |_: &str| {};
        let e = set_installer(&mut vm, Some(dmg), &mut quiet)
            .unwrap_err()
            .to_string();
        assert!(
            e.ends_with("so a new copy cannot replace it: stop the VM first"),
            "{e}"
        );
        assert!(!d.join("vm").join("installer.img.part").exists());
        let saved = Vm::load(&d.join("vm")).unwrap();
        assert_eq!(installer(&saved), Some(create::INSTALLER_COPY.into()));
        // An eject takes it out of the settings, and says the copy stays.
        let said = set_installer(&mut vm, None, &mut quiet).unwrap();
        assert!(
            said.starts_with("t: installer removed; its old copy "),
            "{said}"
        );
        assert!(said.contains(" could not be deleted: "), "{said}");
        assert_eq!(installer(&vm), None);
        assert!(copy.is_file());
        drop(held);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
