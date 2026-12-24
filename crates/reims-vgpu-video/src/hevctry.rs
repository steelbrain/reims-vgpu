//! A program for a Windows PC of someone else's, not to land: what the HEVC encoder's trial, which
//! the library's helper runs before a guest is told of the encoder, says of each graphics card and
//! each depth ([`main`]). It names the card, its driver and Windows' build, and no user, machine
//! or path; it writes its text file and encprobe's beside itself, opens no connection and changes no
//! setting. Each trial is a process of its own with a time limit, and after a crash, a hang or a
//! lost card nothing more is sent to any.

// A program of its own beside the library, with no platform to take a clock or threads from.
#![allow(clippy::disallowed_methods)]

use std::ffi::{OsString, c_void};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::ptr::{NonNull, null_mut};
use std::time::{Duration, Instant};

use crate::codec::encode::Profile;
use crate::com::{Com, Guid, Hresult, check, guid, system_function};
use crate::core::runtime::StdRuntime;
use crate::vaapi::{Display, EncoderSupport, encoder_support, hevc_to_try, hevc_trial_of};

/// The most a trial, or one of encprobe's checks, takes before its process is ended. Inside it each
/// encode and decode has the library's own shorter limit.
const MOST: Duration = Duration::from_secs(60);

/// The word that has the program run one trial and say what it found, and the one that has it try
/// its own rules for a crash, a hang and a lost card, with no card asked anything.
const ONE: &str = "--one";
const CHECK: &str = "--check";

/// What a trial prints first in its last line.
const PASSED: &str = "PASSED";
const NOT_LISTED: &str = "NOT LISTED";
const NOT_PASSED: &str = "NOT PASSED: ";
const LOST: &str = "LOST: ";

/// encprobe's text file, by the name its checks read it by.
const PROBE_TEXT: &str = "ENCPROBE_TXT";

struct Card {
    name: String,
    vendor: u32,
    device: u32,
    luid: [u8; 8],
    /// Its place in the system's list, which encprobe names it by.
    index: u32,
    driver: String,
}

/// What came of a trial or a check.
#[derive(Debug, PartialEq, Eq)]
enum Came {
    Passed,
    NotListed,
    NotPassed(String),
    /// The driver crashed or hung, or the card was lost: nothing more goes to any card.
    Stops(String),
}

/// The text file, written whole again at each line and through to the disk, so that it is there
/// however the program or the PC ends, with the results at its top. Until the last line it says that
/// the program started and did not finish, and its last line then names what was running.
struct Report {
    path: PathBuf,
    results: Vec<String>,
    lines: Vec<String>,
    finished: bool,
}

impl Report {
    fn new(path: PathBuf) -> Result<Self, String> {
        let report = Self {
            path,
            results: Vec::new(),
            lines: Vec::new(),
            finished: false,
        };
        (report.write())
            .map_err(|e| format!("hevctry.txt cannot be written beside the program: {e}"))?;
        Ok(report)
    }

    fn write(&self) -> std::io::Result<()> {
        let commit = option_env!("HEVCTRY_COMMIT").unwrap_or("not named");
        let mut text = format!(
            "hevctry 1, of reims-vgpu's source {commit}\r\nCan reims-vgpu encode HEVC on this PC's graphics cards?\r\n\r\n"
        );
        if !self.finished {
            text.push_str(
                "  STARTED, NOT FINISHED. The last line below says what was running when it ended.\r\n",
            );
        }
        for line in self
            .results
            .iter()
            .chain([&String::new()])
            .chain(&self.lines)
        {
            text.push_str(line);
            text.push_str("\r\n");
        }
        let mut file = std::fs::File::create(&self.path)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()
    }

    fn say(&mut self, line: &str) {
        println!("{line}");
        self.lines.push(line.to_owned());
        let _ = self.write();
    }

    fn result(&mut self, line: String) {
        println!("  => {}", line.trim_start());
        self.results.push(line);
        let _ = self.write();
    }
}

/// The program's main.
pub fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let words: Vec<&str> = args.iter().filter_map(|arg| arg.to_str()).collect();
    match words.as_slice() {
        [ONE, luid, depth] => {
            println!("{}", one(luid, depth));
            ExitCode::SUCCESS
        }
        [CHECK] => match check_the_rules() {
            Ok(()) => {
                println!("CHECK OK");
                ExitCode::SUCCESS
            }
            Err(why) => {
                println!("CHECK FAILED: {why}");
                ExitCode::FAILURE
            }
        },
        _ => {
            no_error_windows();
            let ended = every();
            println!();
            if let Err(why) = &ended {
                println!("The program could not go on: {why}");
            }
            println!(
                "Finished. Please send back the two files hevctry.txt and encprobe.txt from this folder."
            );
            println!("Press Enter to close this window.");
            let _ = std::io::stdin().read(&mut [0]);
            match ended {
                Ok(()) => ExitCode::SUCCESS,
                Err(_) => ExitCode::FAILURE,
            }
        }
    }
}

/// Has a crash of this process or one it starts end it without a window that waits.
fn no_error_windows() {
    type SetErrorMode = unsafe extern "system" fn(u32) -> u32;
    if let Ok(set) = system_function("kernel32.dll", c"SetErrorMode") {
        // SAFETY: the function its name exports; `SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX`.
        unsafe { std::mem::transmute::<NonNull<c_void>, SetErrorMode>(set)(3) };
    }
}

/// Every card's checks and trials, told to the window and the text files. Stops at the first that
/// [`Came::Stops`].
fn every() -> Result<(), String> {
    let me = std::env::current_exe().map_err(|e| format!("its own place is not known: {e}"))?;
    let folder = me.parent().ok_or("its own folder is not known")?;
    let mut report = Report::new(folder.join("hevctry.txt"))?;
    let (probe, probe_text) = (folder.join("encprobe.exe"), folder.join("encprobe.txt"));
    let _ = std::fs::write(
        &probe_text,
        "encprobe 2, its checks started by hevctry 1\r\n",
    );
    println!("This takes about two minutes. Please leave the window open.\n");
    let build = Command::new("cmd").args(["/c", "ver"]).output();
    report.say(&build.map_or_else(
        |_| "Windows' build is not known".to_owned(),
        |out| String::from_utf8_lossy(&out.stdout).trim().to_owned(),
    ));
    report.say("The list of graphics cards: started");
    let cards = cards()?;
    if cards.is_empty() {
        report.result("  No graphics card with a driver of its own was found.".to_owned());
    }
    let mut stopped: Option<String> = None;
    for card in &cards {
        report.say("");
        report.say(&format!(
            "{} ({:04x}:{:04x}), driver {}",
            card.name, card.vendor, card.device, card.driver
        ));
        let probed = |what: &str, report: &mut Report| {
            report.say(&format!("  encprobe's check \"{what}\": started"));
            let mut command = Command::new(&probe);
            command
                .args([&format!("--{what}"), &card.index.to_string()])
                .env(PROBE_TEXT, &probe_text);
            // What it says is in its own file.
            let (_, came) = ran(command, MOST, |_| Came::Passed);
            if let Came::Stops(why) = &came {
                report.say(&format!("  encprobe's check \"{what}\": {why}"));
            }
            came
        };
        if stopped.is_none() && probe.is_file() {
            if let Ok(mut text) = std::fs::OpenOptions::new().append(true).open(&probe_text) {
                let _ = write!(text, "\r\n== {}, driver {}\r\n", card.name, card.driver);
            }
            for what in ["list", "share", "video", "media"] {
                if let Came::Stops(why) = probed(what, &mut report) {
                    stopped = Some(why);
                    break;
                }
            }
        }
        let luid: String = card.luid.iter().map(|byte| format!("{byte:02x}")).collect();
        let mut passed = 0;
        for (depth, title, raw) in [
            ("8", "HEVC 8 bits (Main)", "main"),
            ("10", "HEVC 10 bits (Main 10)", "main10"),
        ] {
            let who = format!("  {}, {title}", card.name);
            if stopped.is_some() {
                report.result(format!(
                    "{who}: NOT TRIED, because the program stopped before it."
                ));
                continue;
            }
            report.say(&format!("  {title}: started"));
            let mut command = Command::new(&me);
            command.args([ONE, &luid, depth]);
            let (lines, came) = ran(command, MOST, said);
            for line in &lines {
                report.say(&format!("    {line}"));
            }
            match came {
                Came::Passed => {
                    passed += 1;
                    report.result(format!("{who}: YES. Every picture was encoded as asked."));
                }
                Came::NotListed => report.result(format!(
                    "{who}: NO. The card's driver offers no such encoder, so nothing was tried."
                )),
                Came::NotPassed(why) => {
                    report.result(format!("{who}: NO. The encoder did not do as asked: {why}"));
                    // Whether the driver does it with no code of ours but encprobe's.
                    if probe.is_file()
                        && let Came::Stops(why) = probed(raw, &mut report)
                    {
                        stopped = Some(why);
                    }
                }
                Came::Stops(why) => {
                    report.result(format!("{who}: NO. The program stopped here: {why}"));
                    stopped = Some(why);
                }
            }
        }
        report.result(format!(
            "  {}: reims-vgpu {} encode HEVC on this card.",
            card.name,
            if passed == 2 { "can" } else { "cannot" }
        ));
    }
    report.say("");
    match &stopped {
        Some(why) => report.say(&format!(
            "Stopped, and nothing more was sent to any card: {why}"
        )),
        None => report.say("Ended as planned."),
    }
    report.say(match reset_since(Duration::from_secs(600)) {
        Ok(None) => "Windows reports no graphics driver reset in the last ten minutes.",
        Ok(Some(_)) => "Windows reports a graphics driver reset in the last ten minutes.",
        Err(_) => "Windows' own log of driver resets could not be read.",
    });
    report.finished = true;
    let _ = report.write();
    Ok(())
}

/// What the last line of a trial means.
fn said(lines: &[String]) -> Came {
    let last = lines.last().map(String::as_str).unwrap_or_default();
    match last {
        PASSED => Came::Passed,
        NOT_LISTED => Came::NotListed,
        _ => match (last.strip_prefix(LOST), last.strip_prefix(NOT_PASSED)) {
            (Some(why), _) => Came::Stops(format!("the graphics card was lost: {why}")),
            (_, Some(why)) => Came::NotPassed(why.to_owned()),
            _ => Came::Stops("the trial ended without a word".to_owned()),
        },
    }
}

/// Whether `text` tells of a lost device: DXGI's errors of one, or the library's word for work the
/// GPU did not finish.
fn tells_a_loss(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    [
        "887a0005",
        "887a0006",
        "887a0007",
        "887a0020",
        "gpu did not finish",
        "device was removed",
    ]
    .iter()
    .any(|word| text.contains(word))
}

/// Runs `command`, ended after `most`: its lines, and what `read` makes of them, or what stopped
/// it. After anything but a pass, or a driver that lists nothing, Windows is asked for a reset.
fn ran(
    mut command: Command,
    most: Duration,
    read: impl Fn(&[String]) -> Came,
) -> (Vec<String>, Came) {
    let start = Instant::now();
    let started = command
        // Mesa would else keep a cache of its own in the user's folder.
        .env("MESA_SHADER_CACHE_DISABLE", "true")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match started {
        Ok(child) => child,
        Err(why) => {
            return (
                Vec::new(),
                Came::Stops(format!("a check did not start: {why}")),
            );
        }
    };
    // Read as they are written, so that a full pipe holds nobody.
    let reader = |from: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut from) = from {
                let _ = from.read_to_end(&mut bytes);
            }
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };
    let out = reader(child.stdout.take().map(|pipe| Box::new(pipe) as _));
    let errors = reader(child.stderr.take().map(|pipe| Box::new(pipe) as _));
    let broke = loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break None,
            Ok(Some(status)) => {
                let code = status.code().unwrap_or(-1);
                break Some(format!(
                    "the driver crashed (its process ended with {code:#010x})"
                ));
            }
            Ok(None) if start.elapsed() > most => {
                let _ = child.kill();
                break Some(format!("no answer within {} s", most.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(why) => break Some(format!("a check's process was lost: {why}")),
        }
    };
    if broke
        .as_ref()
        .is_some_and(|why| why.starts_with("no answer"))
    {
        // A process held in the driver may not end; it is not waited for longer than this.
        for _ in 0..100 {
            if !matches!(child.try_wait(), Ok(None)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        if matches!(child.try_wait(), Ok(None)) {
            return (Vec::new(), Came::Stops(broke.unwrap_or_default()));
        }
    }
    let out = out.join().unwrap_or_default();
    let mut lines: Vec<String> = out.lines().map(str::to_owned).collect();
    let mut came = match broke {
        Some(why) => Came::Stops(why),
        None if tells_a_loss(&out) => {
            let line = lines.iter().rfind(|line| tells_a_loss(line)).cloned();
            Came::Stops(format!(
                "the graphics card was lost: {}",
                line.unwrap_or_default().trim()
            ))
        }
        None => read(&lines),
    };
    // The driver's own words, but for one that names a folder.
    let errors = errors.join().unwrap_or_default();
    let words = errors
        .lines()
        .filter(|l| !l.contains(['\\', '/']) && !l.trim().is_empty());
    for (i, line) in words.take(12).enumerate() {
        lines.insert(i, format!("the driver said: {line}"));
    }
    if matches!(came, Came::NotPassed(_) | Came::Stops(_)) {
        // Windows writes of a reset a few seconds after it.
        std::thread::sleep(Duration::from_secs(6));
        match (reset_since(start.elapsed()), &came) {
            (Ok(Some(why)), Came::NotPassed(_)) => came = Came::Stops(why),
            (Ok(Some(why)), _) => lines.push(why),
            _ => {}
        }
    }
    (lines, came)
}

/// Whether Windows wrote of a reset or a hang of a graphics driver within the last `within`, from
/// its event log, which a plain user reads. `Err` where it cannot be read.
fn reset_since(within: Duration) -> Result<Option<String>, String> {
    let ms = within.as_millis() + 2000;
    let asked = |log: &str, provider: &str, id: u32| {
        let query = format!(
            "/q:*[System[Provider[@Name='{provider}'] and (EventID={id}) and TimeCreated[timediff(@SystemTime) <= {ms}]]]"
        );
        let out = (Command::new("wevtutil").args(["qe", log, &query, "/f:xml"]))
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        match out.status.success() {
            true => Ok(String::from_utf8_lossy(&out.stdout).into_owned()),
            false => Err(String::from_utf8_lossy(&out.stderr).trim().to_owned()),
        }
    };
    if !asked("System", "Display", 4101)?.trim().is_empty() {
        return Ok(Some("Windows reset the graphics driver".to_owned()));
    }
    if asked("Application", "Windows Error Reporting", 1001)?.contains("LiveKernelEvent") {
        return Ok(Some(
            "Windows reports a hang of the graphics card".to_owned(),
        ));
    }
    Ok(None)
}

/// The rules for a crash, a hang, a loss and the rest, each tried on a process of our own that
/// asks no card anything.
fn check_the_rules() -> Result<(), String> {
    no_error_windows();
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let tried = |what: &str| {
        let mut command = Command::new(&me);
        command.args([ONE, what, "8"]);
        let (lines, came) = ran(command, Duration::from_secs(3), said);
        println!("{what}: {came:?} of {lines:?}");
        came
    };
    for what in ["crash", "hang", "lost", "removed", "silent"] {
        if !matches!(tried(what), Came::Stops(_)) {
            return Err(format!("\"{what}\" does not stop it"));
        }
    }
    for (what, due) in [
        ("passed", Came::Passed),
        ("unlisted", Came::NotListed),
        ("wrong", Came::NotPassed("another picture".to_owned())),
    ] {
        if tried(what) != due {
            return Err(format!("\"{what}\" is not {due:?}"));
        }
    }
    let read = reset_since(Duration::from_secs(60));
    println!("Windows' log: {read:?}");
    read.map(|_| ())
}

/// One trial, of the card of `luid` at `depth` bits: prints what the driver lists, and answers the
/// last line ([`said`]).
fn one(luid: &str, depth: &str) -> String {
    match luid {
        "crash" => std::process::abort(),
        "hang" => loop {
            std::thread::sleep(Duration::from_secs(1));
        },
        "lost" => return format!("{LOST}by rule"),
        "removed" => return format!("{NOT_PASSED}error 887a0005"),
        "silent" => return String::new(),
        "passed" => return PASSED.to_owned(),
        "unlisted" => return NOT_LISTED.to_owned(),
        "wrong" => return format!("{NOT_PASSED}another picture"),
        _ => {}
    }
    let mut bytes = [0u8; 8];
    for (i, byte) in bytes.iter_mut().enumerate() {
        let digits = luid.get(2 * i..2 * i + 2).unwrap_or_default();
        let Ok(value) = u8::from_str_radix(digits, 16) else {
            return format!("{NOT_PASSED}no such card");
        };
        *byte = value;
    }
    let profile = match depth {
        "8" => Profile::HevcMain,
        _ => Profile::HevcMain10,
    };
    let display = match Display::open_adapter(Some(bytes), StdRuntime::shared()) {
        Ok(display) => display,
        Err(why) => return format!("{NOT_PASSED}the card's video does not open: {why}"),
    };
    println!("through {}", display.vendor());
    let listed = encoder_support(&display);
    let Some(support) = listed.iter().find(|s| s.profile == profile) else {
        return NOT_LISTED.to_owned();
    };
    println!("listed: {}", told(support));
    let both = hevc_to_try(&display).is_some();
    let word = if both { "yes" } else { "no" };
    println!("both depths listed at a constant QP: {word}");
    let start = Instant::now();
    let result = hevc_trial_of(&display, support);
    println!(
        "the trial took {:.0} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
    // Asked while the display, and so its device, is there.
    let removed = removed_reason(bytes);
    match (result, removed) {
        (_, Some(reason)) => format!("{LOST}its device was removed (error {reason:08x})"),
        (Ok(()), None) => PASSED.to_owned(),
        (Err(why), None) => format!("{NOT_PASSED}{why}"),
    }
}

/// Why this process's Direct3D 12 device on the card of `luid` was removed, where it was: Direct3D
/// 12 makes one device a process and card, so this is the encoder's own.
fn removed_reason(luid: [u8; 8]) -> Option<i32> {
    const IID_ID3D12_DEVICE: Guid = guid(
        0x1898_19f1,
        0x1db6,
        0x4b57,
        [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
    );
    /// `D3D_FEATURE_LEVEL_11_0`, and `ID3D12Device::GetDeviceRemovedReason`.
    const LEVEL: i32 = 0xb000;
    const REMOVED_REASON: usize = 37;
    type Create =
        unsafe extern "system" fn(*mut c_void, i32, *const Guid, *mut *mut c_void) -> Hresult;
    type Reason = unsafe extern "system" fn(*mut c_void) -> Hresult;
    let adapters = adapters().ok()?;
    let (_, adapter, _) = adapters.iter().find(|(_, _, desc)| desc.luid() == luid)?;
    let create = system_function("d3d12.dll", c"D3D12CreateDevice").ok()?;
    let mut out = null_mut();
    // SAFETY: the function its name exports and a method at its index, of their signatures in the
    // SDK's headers.
    unsafe {
        let create = std::mem::transmute::<NonNull<c_void>, Create>(create);
        let result = create(adapter.raw(), LEVEL, &IID_ID3D12_DEVICE, &mut out);
        match Com::made("D3D12CreateDevice", result, out) {
            Ok(device) => {
                let reason = device.method::<Reason>(REMOVED_REASON)(device.raw());
                (reason != 0).then_some(reason)
            }
            Err(_) => Some(result),
        }
    }
}

fn told(support: &EncoderSupport) -> String {
    let caps = &support.capabilities;
    format!(
        "up to {}x{}, rate controls {:x?}, references {:x?}, packed headers {:x?}, quality {:?}, features {:x?}, blocks {:x?}",
        support.max_width,
        support.max_height,
        caps.rate_control,
        caps.max_ref_frames,
        caps.packed_headers,
        caps.quality_range,
        caps.hevc_features,
        caps.hevc_block_sizes
    )
}

/// `DXGI_ADAPTER_DESC`: the name in 128 units, the vendor and the device at 256 and 260, and
/// `AdapterLuid` at 296.
#[repr(C, align(8))]
struct Desc([u8; 304]);

impl Desc {
    fn number(&self, at: usize) -> u32 {
        let bytes = self.0.get(at..at + 4).and_then(|b| b.try_into().ok());
        u32::from_le_bytes(bytes.unwrap_or_default())
    }

    fn luid(&self) -> [u8; 8] {
        (self.0.get(296..))
            .and_then(|b| b.try_into().ok())
            .unwrap_or_default()
    }

    fn name(&self) -> String {
        let units: Vec<u16> = (self.0.as_chunks::<2>().0.iter().take(128))
            .map(|&pair| u16::from_le_bytes(pair))
            .take_while(|&unit| unit != 0)
            .collect();
        String::from_utf16_lossy(&units)
    }
}

/// The system's adapters, each with its place in the list, but for Windows' own software one.
fn adapters() -> Result<Vec<(u32, Com, Desc)>, String> {
    const IID_IDXGI_FACTORY1: Guid = guid(
        0x770a_ae78,
        0xf26f,
        0x4dba,
        [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    );
    /// `IDXGIAdapter::GetDesc` and `IDXGIFactory1::EnumAdapters1`.
    const GET_DESC: usize = 8;
    const ENUM_ADAPTERS1: usize = 12;
    type Create = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> Hresult;
    type Enum = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult;
    type GetDesc = unsafe extern "system" fn(*mut c_void, *mut Desc) -> Hresult;
    let create = system_function("dxgi.dll", c"CreateDXGIFactory1")?;
    let mut adapters = Vec::new();
    // SAFETY: the function its name exports, and methods at their indices, each of its signature
    // in the SDK's headers, writing what they are given room for.
    unsafe {
        let create = std::mem::transmute::<NonNull<c_void>, Create>(create);
        let mut out = null_mut();
        let result = create(&IID_IDXGI_FACTORY1, &mut out);
        let factory = Com::made("CreateDXGIFactory1", result, out)?;
        for i in 0..16 {
            let mut out = null_mut();
            let result = factory.method::<Enum>(ENUM_ADAPTERS1)(factory.raw(), i, &mut out);
            let Ok(adapter) = Com::made("EnumAdapters1", result, out) else {
                break;
            };
            let mut desc = Desc([0; 304]);
            let result = adapter.method::<GetDesc>(GET_DESC)(adapter.raw(), &mut desc);
            check("GetDesc", result)?;
            // Microsoft's Basic Render Driver.
            if (desc.number(256), desc.number(260)) != (0x1414, 0x8c) {
                adapters.push((i, adapter, desc));
            }
        }
    }
    Ok(adapters)
}

/// The PC's graphics cards.
fn cards() -> Result<Vec<Card>, String> {
    const IID_IDXGI_DEVICE: Guid = guid(
        0x54ec_77fa,
        0x1377,
        0x44e6,
        [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
    );
    /// `IDXGIAdapter::CheckInterfaceSupport`, whose answer is the driver's version.
    const CHECK_INTERFACE_SUPPORT: usize = 9;
    type Version = unsafe extern "system" fn(*mut c_void, *const Guid, *mut i64) -> Hresult;
    let cards = adapters()?.into_iter().map(|(index, adapter, desc)| {
        let mut version = 0i64;
        // SAFETY: a method at its index and of its signature in the SDK's headers.
        let result = unsafe {
            let version_of = adapter.method::<Version>(CHECK_INTERFACE_SUPPORT);
            version_of(adapter.raw(), &IID_IDXGI_DEVICE, &mut version)
        };
        let part = |shift: u32| (version >> shift) & 0xffff;
        Card {
            name: desc.name(),
            vendor: desc.number(256),
            device: desc.number(260),
            luid: desc.luid(),
            index,
            driver: match result >= 0 {
                true => format!("{}.{}.{}.{}", part(48), part(32), part(16), part(0)),
                false => "not known".to_owned(),
            },
        }
    });
    Ok(cards.collect())
}
