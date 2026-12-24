//! A running VM's displays from the host: a picture of one ([`grab`], [`picture`]), and the
//! keyboard's and pointer's events into it ([`send_input`]). `reims-ctl view`, `screenshot` and
//! the input commands ([`crate::hands`]), and the MCP server ([`crate::mcp`]) take both from here.
//!
//! Each goes through the VM's QMP socket in an exchange of its own ([`exchange`]), so it works on
//! any running VM, one started headless too.

use crate::qmp::Qmp;
use crate::runtime;
use crate::view::encode::{self, Frame};
use crate::view::keys::Ev;
use crate::vm::Vm;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Scancodes the guest's keyboard may have queued, of QEMU's 16.
pub const KEY_QUEUE: f64 = 12.0;
/// Scancodes the guest takes from the queue a second, at most.
pub const KEYS_PER_SEC: f64 = 100.0;

/// A part of a display, in its pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Area {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// What of a display a picture shows, and how large it may be.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cut {
    /// The whole display where `None`.
    pub area: Option<Area>,
    /// The most pixels across and down. A picture keeps its part's shape and is never enlarged.
    pub max: (Option<u32>, Option<u32>),
}

/// A picture of a display, and where it lies on it.
#[derive(Debug)]
pub struct Picture {
    pub w: u32,
    pub h: u32,
    pub rgb: Vec<u8>,
    pub area: Area,
    /// The display's own size.
    pub of: (u32, u32),
}

impl Picture {
    /// What `cut` takes of `f`; an error where its area is not on the display.
    pub fn of(f: &Frame, cut: &Cut) -> Result<Picture> {
        let whole = Area {
            x: 0,
            y: 0,
            w: f.w,
            h: f.h,
        };
        let a = cut.area.unwrap_or(whole);
        let past = |at: u32, size: u32, all: u32| u64::from(at) + u64::from(size) > u64::from(all);
        if a.w == 0 || a.h == 0 || past(a.x, a.w, f.w) || past(a.y, a.h, f.h) {
            bail!(
                "the area {},{},{},{} is not on the display, which is {}x{}",
                a.x,
                a.y,
                a.w,
                a.h,
                f.w,
                f.h
            );
        }
        let (w, h) = shrunk(a.w, a.h, cut.max);
        let rgb = if a == whole {
            encode::scale(f.rgb(), a.w, a.h, w, h)
        } else {
            let row = |y: u32| {
                let at = (y as usize * f.w as usize + a.x as usize) * 3;
                &f.rgb()[at..at + a.w as usize * 3]
            };
            let part: Vec<u8> = (a.y..a.y + a.h).flat_map(row).copied().collect();
            encode::scale(&part, a.w, a.h, w, h)
        };
        Ok(Picture {
            w,
            h,
            rgb,
            area: a,
            of: (f.w, f.h),
        })
    }

    pub fn png(&self) -> Result<Vec<u8>> {
        encode::png(&self.rgb, self.w, self.h)
    }
}

/// The largest size of `w`x`h`'s shape within `max`, each side of it at least 1 pixel, and no
/// larger than it.
pub fn shrunk(w: u32, h: u32, max: (Option<u32>, Option<u32>)) -> (u32, u32) {
    let share = |most: Option<u32>, of: u32| most.map_or(1.0, |m| f64::from(m) / f64::from(of));
    let by = share(max.0, w).min(share(max.1, h)).min(1.0);
    let side = |s: u32| ((f64::from(s) * by).round() as u32).clamp(1, s);
    (side(w), side(h))
}

/// Saves what `cut` takes of `vm`'s display `display` as a PNG at `out`.
pub fn screenshot(vm: &Vm, display: u32, cut: &Cut, out: &Path) -> Result<()> {
    let png = picture(vm, display, cut, &FrameDir::new()?)?.png()?;
    std::fs::write(out, png).with_context(|| format!("write {}", out.display()))
}

/// What `cut` takes of `vm`'s display `display`, by way of `dir`.
pub fn picture(vm: &Vm, display: u32, cut: &Cut, dir: &FrameDir) -> Result<Picture> {
    picture_by(vm, display, cut, &dir.frame())
}

/// [`picture`], by way of the file `ppm`.
pub fn picture_by(vm: &Vm, display: u32, cut: &Cut, ppm: &Path) -> Result<Picture> {
    runtime::refuse_silent(vm)?;
    let f = grab(&Target::of(vm, display), vm.name(), ppm);
    // Up to some MB, in memory where it is under `/dev/shm`: the server keeps its directory.
    let _ = std::fs::remove_file(ppm);
    Picture::of(&f?, cut)
}

/// What a wait is for: that a picture changes, or that it has stood still for [`STILL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Until {
    /// It shows something else than when the wait began
    Change,
    /// It has stood still for a second
    Settle,
}

/// Between two looks of a wait: QEMU tells nobody that a display shows something new.
pub const LOOK: Duration = Duration::from_millis(250);
/// How long a picture stands still to be settled.
const STILL: Duration = Duration::from_secs(1);
/// The longest a wait takes.
pub const LONGEST_WAIT: Duration = Duration::from_secs(120);

/// Waits for `until` of the pictures `look` takes, for at most `limit`: how long it took, or
/// `None` where it did not come. An error where `cut` ends it.
pub fn wait(
    until: Until,
    limit: Duration,
    cut: &dyn Fn() -> bool,
    mut look: impl FnMut() -> Result<Picture>,
) -> Result<Option<Duration>> {
    let began = Instant::now();
    let mut last = look()?;
    let mut still = Instant::now();
    loop {
        rest(LOOK, cut)?;
        let now = look()?;
        let changed = changed(&last, &now);
        let come = match until {
            Until::Change => changed,
            Until::Settle => !changed && still.elapsed() >= STILL,
        };
        if come {
            return Ok(Some(began.elapsed()));
        }
        if changed {
            last = now;
            still = Instant::now();
        }
        if began.elapsed() >= limit {
            return Ok(None);
        }
    }
}

/// How long what changes on a display changes in the same places alone before it is taken for
/// something that plays on, as a video or a spinner does.
const PLAYS: Duration = Duration::from_secs(4);

/// What [`done`] looks at, and for how long.
#[derive(Clone, Copy)]
pub struct Watch {
    /// The whole display where `None`.
    pub area: Option<Area>,
    /// What part of the display has to show something else, as 1 over this.
    pub part: usize,
    /// How long something has to begin to change.
    pub quiet: Duration,
    /// The longest it all takes.
    pub limit: Duration,
}

/// The part of a display ([`Watch`]'s `part`) that is more than a caret or a clock.
pub const SOMETHING: usize = 5000;
/// The part of a display that is more than macOS's boot screen, a logo and a bar on black, which
/// changes at most a hundred and fiftieth of one 1920x1080 as it comes, goes and fills.
pub const ANOTHER_SCREEN: usize = 25;

/// How a display was when [`done`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    /// It had changed, and stood still for [`STILL`].
    All,
    /// It had changed, and one part of it went on changing for [`PLAYS`].
    Plays,
    /// It was changing in new places still.
    Changing,
    /// Nothing had changed but what is as small as a caret or a clock.
    Nothing,
}

/// Waits until a display shows what was begun after the picture `was` of it, in the pictures `look`
/// takes of the whole of it: until it shows something else than `was`, and then stands still. Where
/// there is no `was`, or one of another size, it shows something else from the start. Gives the
/// last picture too; an error where `cut` ends it.
pub fn done(
    was: Option<&Picture>,
    watch: Watch,
    cut: &dyn Fn() -> bool,
    mut look: impl FnMut() -> Result<Picture>,
) -> Result<(Shown, Picture)> {
    let began = Instant::now();
    let differs = |now: &Picture| {
        was.is_none_or(|was| {
            let parts = squares(was, now, watch.area);
            parts.is_none_or(|n| watch.part * n.iter().sum::<usize>() > pixels(now, watch.area))
        })
    };
    let mut last = look()?;
    let mut come = differs(&last);
    let mut still = began;
    // The squares that changed so far, and when the last of them first did.
    let (mut known, mut newest) = (Vec::new(), began);
    loop {
        let shown = match come {
            true if still.elapsed() >= STILL => Some(Shown::All),
            true if newest.elapsed() >= PLAYS => Some(Shown::Plays),
            true if began.elapsed() >= watch.limit => Some(Shown::Changing),
            false if began.elapsed() >= watch.quiet.min(watch.limit) => Some(Shown::Nothing),
            _ => None,
        };
        if let Some(shown) = shown {
            return Ok((shown, last));
        }
        rest(LOOK, cut)?;
        let now = look()?;
        match squares(&last, &now, watch.area) {
            Some(n) if n.iter().sum::<usize>() * 1000 <= pixels(&now, watch.area) => {}
            changed => {
                still = Instant::now();
                let changed = changed.unwrap_or_default();
                if known.len() != changed.len() {
                    known = vec![false; changed.len()];
                }
                for (known, _) in known.iter_mut().zip(&changed).filter(|(_, n)| **n > 0) {
                    if !std::mem::replace(known, true) {
                        newest = still;
                    }
                }
            }
        }
        if !come && differs(&now) {
            come = true;
            (still, newest) = (Instant::now(), Instant::now());
        }
        last = now;
    }
}

/// How many pixels `area` of `p` has, or all of it.
fn pixels(p: &Picture, area: Option<Area>) -> usize {
    let (w, h) = area.map_or((p.w, p.h), |a| (a.w, a.h));
    w as usize * h as usize
}

/// How many pixels of each square of a display, within `area` where there is one, `b` shows
/// differently than `a`, two pictures of the whole of it; `None` where their sizes differ.
fn squares(a: &Picture, b: &Picture, area: Option<Area>) -> Option<Vec<usize>> {
    if (a.w, a.h) != (b.w, b.h) {
        return None;
    }
    let w = b.w as usize;
    let (columns, rows) = area.map_or((0..w, 0..b.h as usize), |a| {
        let (x, y) = (a.x as usize, a.y as usize);
        (x..(x + a.w as usize).min(w), y..y + a.h as usize)
    });
    let across = w.div_ceil(SQUARE);
    let mut n = vec![0; across * (b.h as usize).div_ceil(SQUARE)];
    let was = a.rgb.as_chunks::<3>().0.chunks_exact(w);
    let is = b.rgb.as_chunks::<3>().0.chunks_exact(w);
    for (y, (was, is)) in was.zip(is).enumerate() {
        if !rows.contains(&y) || was == is {
            continue;
        }
        for x in columns.clone().filter(|&x| differ(&was[x], &is[x])) {
            n[y / SQUARE * across + x / SQUARE] += 1;
        }
    }
    Some(n)
}

/// Waits for `time`; an error where `cut` ends it.
pub fn rest(time: Duration, cut: &dyn Fn() -> bool) -> Result<()> {
    let until = Instant::now() + time;
    while Instant::now() < until {
        if cut() {
            bail!("cancelled");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}

/// How far apart two shades of 256 are that look the same: a login window of macOS 26.7.2 that
/// stands still goes up and down by 2 all over.
const SAME_SHADE: u8 = 4;

/// Whether the pixels `a` and `b` look different.
fn differ(a: &[u8; 3], b: &[u8; 3]) -> bool {
    (a.iter().zip(b)).any(|(a, b)| a.abs_diff(*b) > SAME_SHADE)
}

/// Whether `b` shows something else than `a`: more than a thousandth of the pixels, so that a
/// blinking caret or a clock on a whole display is no change.
fn changed(a: &Picture, b: &Picture) -> bool {
    let pixels = |p: &Picture| p.w as usize * p.h as usize;
    let others = || {
        let (a, b) = (a.rgb.as_chunks::<3>().0, b.rgb.as_chunks::<3>().0);
        let both = a.iter().zip(b);
        both.filter(|(a, b)| differ(a, b)).count()
    };
    (a.w, a.h) != (b.w, b.h) || others() * 1000 > pixels(a)
}

/// The side, in pixels, of the squares a display is looked at in for its [`changes`].
const SQUARE: usize = 16;
/// Changed squares with fewer than this many between them are of one part.
const APART: usize = 2;

/// The parts of a display that `b` shows differently than `a`, two pictures of one size: each the
/// smallest box round its changed pixels, the largest first. Changes near each other, as the
/// letters of a line are, are one part.
pub fn changes(a: &Picture, b: &Picture) -> Vec<Area> {
    let w = b.w as usize;
    let (across, down) = (w.div_ceil(SQUARE), (b.h as usize).div_ceil(SQUARE));
    // Each square's changed pixels: the first and last column, the first and last row.
    let mut squares: Vec<Option<[usize; 4]>> = vec![None; across * down];
    let was = a.rgb.as_chunks::<3>().0.chunks_exact(w);
    let is = b.rgb.as_chunks::<3>().0.chunks_exact(w);
    for (y, (was, is)) in was.zip(is).enumerate() {
        if was == is {
            continue;
        }
        for x in (0..w).filter(|&x| differ(&was[x], &is[x])) {
            let square = &mut squares[y / SQUARE * across + x / SQUARE];
            *square = Some(square.map_or([x, x, y, y], |s| joined(s, [x, x, y, y])));
        }
    }
    let mut parts = Vec::new();
    for first in 0..squares.len() {
        let Some(mut part) = squares[first].take() else {
            continue;
        };
        let mut round = vec![first];
        while let Some(at) = round.pop() {
            let near = |at: usize, all: usize| at.saturating_sub(APART)..(at + APART + 1).min(all);
            for y in near(at / across, down) {
                for x in near(at % across, across) {
                    if let Some(more) = squares[y * across + x].take() {
                        part = joined(part, more);
                        round.push(y * across + x);
                    }
                }
            }
        }
        let [left, right, top, bottom] = part.map(|n| n as u32);
        parts.push(Area {
            x: left,
            y: top,
            w: right - left + 1,
            h: bottom - top + 1,
        });
    }
    parts.sort_by_key(|p| std::cmp::Reverse(u64::from(p.w) * u64::from(p.h)));
    parts
}

/// The box round two boxes, each its first and last column and its first and last row.
fn joined(a: [usize; 4], b: [usize; 4]) -> [usize; 4] {
    let [left, right, top, bottom] = a;
    [
        left.min(b[0]),
        right.max(b[1]),
        top.min(b[2]),
        bottom.max(b[3]),
    ]
}

/// The name of a picture of `vm`'s display `display` that its user gave none.
pub fn picture_name(vm: &Vm, display: u32) -> String {
    let stamp = runtime::now_stamp("%Y%m%d-%H%M%S");
    format!("reims-ctl-{}-display{display}-{stamp}.png", vm.name())
}

/// What the display `t` names shows, by way of a screendump into `ppm`. A display that is
/// unplugged is refused, and so is one the device does not have: on a screendump of a head no
/// console has, a QEMU of the user's own (`REIMS_CTL_QEMU`) can abort, and the VM with it, as
/// Debian's 10.0.13 does where it has a text console too.
pub fn grab(t: &Target, name: &str, ppm: &Path) -> Result<Frame> {
    let mut q = Qmp::connect(&t.socket, Duration::from_secs(5))
        .with_context(|| format!("take a screendump of {name}"))?;
    // Every device has display 0, which stays plugged in.
    if t.head > 0 {
        Displays::of(&mut q)?.refuse_missing(t.head, name)?;
    }
    q.execute("screendump", Some(t.screendump(ppm)))
        .with_context(|| format!("take a screendump of {name}"))?;
    let data = std::fs::read(ppm).with_context(|| format!("read {}", ppm.display()))?;
    encode::parse_ppm(Arc::new(data))
}

/// How long macOS may take to move its cursor to another display: well past the longest measured,
/// an arm64 guest's 491 ms without hardware acceleration, and past the four moves 250 ms apart its
/// driver tries.
const CROSSING: Duration = Duration::from_secs(2);

/// Has the VM `name` take the pointer's next positions on the display `t` names, or says why it
/// doesn't. A VM has one pointer device, whose position macOS takes on the display its cursor is
/// on, so on one with several displays plugged in the cursor is brought there first, as a
/// display's own window has it moved (docs/graphics-kext/design.md, "The pointer across displays").
pub fn bring_pointer(t: &Target, name: &str, cut: &dyn Fn() -> bool) -> Result<()> {
    let mut q = Qmp::connect(&t.socket, Duration::from_secs(5))?;
    let d = Displays::of(&mut q)?;
    d.refuse_missing(t.head, name)?;
    if d.plugged() < 2 || d.cursor == Some(t.head) {
        return Ok(());
    }
    if d.cursor.is_none() {
        bail!(
            "{name} has {} displays plugged in, and was started by an older reims-ctl, which can't \
             put the pointer on the right one: shut it down and start it again. Keys and pictures \
             work",
            d.plugged()
        );
    }
    q.set_display(CURSOR_DISPLAY, json!(t.head))
        .with_context(|| format!("move the pointer to display {} of {name}", t.head))?;
    let asked = Instant::now();
    while asked.elapsed() < CROSSING {
        if cut() {
            bail!("cancelled");
        }
        std::thread::sleep(Duration::from_millis(20));
        if q.display(CURSOR_DISPLAY)? == json!(t.head) {
            return Ok(());
        }
    }
    bail!(
        "macOS did not move its pointer to display {} of {name} in {} s, so nothing was clicked \
         or moved there",
        t.head,
        CROSSING.as_secs()
    )
}

/// The display device's property that says which display macOS's cursor is on, and moves it.
const CURSOR_DISPLAY: &str = "cursor-display";

/// A display device's displays.
pub struct Displays {
    /// How many it has.
    pub count: u32,
    /// Those plugged in, display i at bit i, where they can be plugged.
    connected: Option<u32>,
    /// The display macOS's cursor is on, where the device tells.
    cursor: Option<u32>,
}

impl Displays {
    /// Those of the VM on `q`. The device's properties are listed first, so that an error reading
    /// one is never taken for a device without it.
    pub fn of(q: &mut Qmp) -> Result<Displays> {
        let at = json!({ "path": crate::qmp::DISPLAY_PATH });
        let listed = q.execute("qom-list", Some(at))?;
        let mut property = |p: &str| -> Result<Option<u32>> {
            let has = |l: &Vec<Value>| l.iter().any(|x| x["name"] == p);
            if !listed.as_array().is_some_and(has) {
                return Ok(None);
            }
            Ok(q.display(p)?.as_u64().and_then(|n| u32::try_from(n).ok()))
        };
        Ok(Displays {
            // vmware-svga has no `displays`, and one display.
            count: property("displays")?.unwrap_or(1),
            // 0 on an arm64 VM, whose displays are all plugged in.
            connected: property("connected")?.filter(|m| *m != 0),
            cursor: property(CURSOR_DISPLAY)?,
        })
    }

    pub fn is_plugged(&self, n: u32) -> bool {
        n < self.count && self.connected.is_none_or(|m| m >> n & 1 != 0)
    }

    pub fn plugged(&self) -> usize {
        (0..self.count).filter(|n| self.is_plugged(*n)).count()
    }

    /// Refuses display `n` of the VM `name` where it is unplugged or the device does not have it.
    fn refuse_missing(&self, n: u32, name: &str) -> Result<()> {
        if n >= self.count {
            bail!("{name} has no display {n}");
        }
        if !self.is_plugged(n) {
            bail!(
                "display {n} of {name} is unplugged: reims-ctl displays {name} --connect {n} plugs \
                 it in"
            );
        }
        Ok(())
    }
}

/// Where QMP finds the display.
#[derive(Clone)]
pub struct Target {
    pub socket: PathBuf,
    /// The display device's id: qemu.rs gives reims-graphics-pci or vmware-svga the id gfx.
    pub device: &'static str,
    /// The display's console: the device's head.
    pub head: u32,
}

impl Target {
    /// `vm`'s display `head`.
    pub fn of(vm: &Vm, head: u32) -> Target {
        Target {
            socket: vm.qmp_socket(),
            device: "gfx",
            head,
        }
    }

    fn with_device(&self, mut v: Value) -> Value {
        v["device"] = json!(self.device);
        v["head"] = json!(self.head);
        v
    }

    pub fn screendump(&self, file: &Path) -> Value {
        self.with_device(json!({ "filename": file, "format": "ppm" }))
    }
}

/// The directory QEMU writes frames into, removed when the viewer or the MCP server ends or the
/// screenshot is taken. One that a signal ended (killed, or its terminal closed) leaves its
/// directory, a frame of up to some MB, in memory where it is under `/dev/shm`; the next removes
/// it ([`sweep_frame_dirs`]). It is named for its process, which has one at a time.
pub struct FrameDir(PathBuf);

impl FrameDir {
    pub fn new() -> Result<FrameDir> {
        let base = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .or_else(|| Some(PathBuf::from("/dev/shm")).filter(|p| p.is_dir()))
            .unwrap_or_else(std::env::temp_dir);
        sweep_frame_dirs(&base);
        let dir = base.join(format!("{FRAME_DIR_PREFIX}{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::os::create_private_dir(&dir).with_context(|| format!("create {}", dir.display()))?;
        Ok(FrameDir(dir))
    }

    /// The file QEMU writes a frame into.
    pub fn frame(&self) -> PathBuf {
        self.0.join("frame.ppm")
    }

    /// The file for a recording's frames, which are taken beside others.
    pub fn film_frame(&self) -> PathBuf {
        self.0.join("film.ppm")
    }
}

impl Drop for FrameDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A frame directory's name, before its viewer's pid.
const FRAME_DIR_PREFIX: &str = "reims-ctl-view-";

/// Removes the frame directories in `base` that viewers which no longer run left: those of this
/// user's named for a pid no process has. A running viewer's stays, as does any other entry.
fn sweep_frame_dirs(base: &Path) {
    let Ok(entries) = std::fs::read_dir(base) else {
        return;
    };
    for e in entries.flatten() {
        let pid = e.file_name().to_str().and_then(|n| {
            n.strip_prefix(FRAME_DIR_PREFIX)
                .and_then(|p| p.parse::<i32>().ok())
        });
        let Some(pid) = pid.filter(|p| *p > 0) else {
            continue;
        };
        // The entry itself, not what a link names.
        if !e
            .metadata()
            .is_ok_and(|m| m.is_dir() && crate::os::owned_by_me(&m))
        {
            continue;
        }
        if crate::os::gone(pid) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// The next `input-send-event`'s events, from the front of `pending`: as many groups as the
/// keyboard's queue takes on top of the `queued` scancodes, which they add to, up to and with
/// the first that presses or releases a button.
pub fn take_batch(pending: &mut VecDeque<Vec<Ev>>, queued: &mut f64) -> Vec<Ev> {
    let mut batch = Vec::new();
    while let Some(g) = pending.front() {
        let k = f64::from(g.iter().map(|e| e.slots()).sum::<u32>());
        // A tap with every modifier (14) goes alone into an empty queue.
        if *queued + k > KEY_QUEUE && *queued > 0.0 {
            break;
        }
        *queued += k;
        let g = pending.pop_front().unwrap();
        let click = g.iter().any(|e| e.is_click());
        batch.extend(g);
        if click {
            break;
        }
    }
    batch
}

/// Runs `command` on the VM's QMP socket in an exchange of its own: connected for it alone, and
/// closed once QEMU answers. QEMU serves the socket one client at a time (qmp.rs), so a
/// connection a viewer kept between its exchanges would keep every other client out while it
/// views: a report's ask for the counts, a stop's keys and power button, a resume, a USB
/// device's attach, the interface's probe for a pause.
pub fn exchange(t: &Target, command: &str, arguments: Value) -> Result<Value> {
    Qmp::connect(&t.socket, Duration::from_secs(5))?.execute(command, Some(arguments))
}

pub fn send_input(t: &Target, evs: Vec<Ev>) -> Result<()> {
    let mut events = Vec::new();
    for e in evs {
        e.json(&mut events);
    }
    exchange(
        t,
        "input-send-event",
        t.with_device(json!({ "events": events })),
    )
    .map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::keys::{self, Mods};
    use std::sync::Mutex;

    /// The next viewer removes the frame directory a killed one left, and keeps a running
    /// viewer's and every other entry
    #[test]
    fn a_killed_viewers_frame_dir_is_removed_by_the_next() {
        let base = std::env::temp_dir().join(format!("reims-ctl-sweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let mut ended = std::process::Command::new("true").spawn().unwrap();
        ended.wait().unwrap();
        let dir = |name: String| {
            let d = base.join(name);
            std::fs::create_dir(&d).unwrap();
            std::fs::write(d.join("frame.ppm"), "P6").unwrap();
            d
        };
        let killed = dir(format!("{FRAME_DIR_PREFIX}{}", ended.id()));
        let running = dir(format!("{FRAME_DIR_PREFIX}{}", std::process::id()));
        let others = [
            dir(format!("{FRAME_DIR_PREFIX}x")),
            dir(format!("{FRAME_DIR_PREFIX}0")),
            dir(format!("{FRAME_DIR_PREFIX}-1")),
            dir("reims-ctl-qmp".into()),
        ];
        sweep_frame_dirs(&base);
        let left = (
            killed.exists(),
            running.exists(),
            others.iter().all(|d| d.exists()),
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(left, (false, true, true), "(killed, running, others)");
    }

    /// The commands a fake QMP saw, or the screendumps' arguments.
    type Noted<T> = Arc<Mutex<Vec<T>>>;

    /// A fake QMP whose display device has `properties` alone, and whose screendump writes a 2x1
    /// PPM, red then blue, noting the arguments it was asked with.
    fn screen(sock: &Path, properties: Value) -> (Noted<String>, Noted<Value>) {
        let dumps = Arc::new(Mutex::new(Vec::new()));
        let record = dumps.clone();
        let seen = crate::testenv::fake_qmp(sock, move |asked| {
            if asked["execute"] == "qom-list" {
                let names = properties.as_object().unwrap().keys();
                return json!({ "return": names.map(|n| json!({ "name": n })).collect::<Vec<_>>() });
            }
            if asked["execute"] == "qom-get" {
                return match &properties[asked["arguments"]["property"].as_str().unwrap()] {
                    Value::Null => json!({ "error": { "class": "GenericError", "desc": "late" } }),
                    v => json!({ "return": v }),
                };
            }
            let args = asked["arguments"].clone();
            let file = args["filename"].as_str().unwrap();
            std::fs::write(file, b"P6\n2 1\n255\n\xff\0\0\0\0\xff").unwrap();
            record.lock().unwrap().push(args);
            json!({ "return": {} })
        });
        (seen, dumps)
    }

    fn decode(png: &[u8]) -> ((u32, u32), Vec<u8>) {
        let mut r = png::Decoder::new(std::io::Cursor::new(png))
            .read_info()
            .unwrap();
        let mut px = vec![0; r.output_buffer_size().unwrap()];
        let info = r.next_frame(&mut px).unwrap();
        px.truncate(info.buffer_size());
        ((info.width, info.height), px)
    }

    /// A screenshot is the asked display's screendump as a PNG of the same pixels, and an
    /// unplugged display is refused, naming how to plug it in; a device with no displays to plug
    /// gives the pictures of those it has, and no screendump is asked of one it has not. An error
    /// reading the device's displays is told as it is, not as a display the VM lacks.
    #[test]
    fn a_screenshot_is_the_asked_displays_picture() {
        let dir = crate::testenv::SocketDir::new("view-still");
        let target = |sock: &str, head| Target {
            socket: dir.0.join(sock),
            device: "gfx",
            head,
        };
        let ppm = dir.0.join("frame.ppm");
        let still = |t: &Target| -> Result<Vec<u8>> {
            Picture::of(&grab(t, "mac", &ppm)?, &Cut::default())?.png()
        };
        let picture = ((2, 1), vec![255, 0, 0, 0, 0, 255]);

        let (seen, dumps) = screen(
            &dir.0.join("masked"),
            json!({ "connected": 0b0011, "displays": 4 }),
        );
        let png = still(&target("masked", 1)).unwrap();
        assert_eq!(decode(&png), picture);
        {
            let dumps = dumps.lock().unwrap();
            assert_eq!(dumps.len(), 1);
            assert_eq!(dumps[0]["device"], "gfx");
            assert_eq!(dumps[0]["head"], 1);
        }

        seen.lock().unwrap().clear();
        let refused = still(&target("masked", 2)).unwrap_err();
        assert!(
            format!("{refused:#}").contains("--connect 2"),
            "{refused:#}"
        );
        assert!(!seen.lock().unwrap().iter().any(|c| c == "screendump"));

        for (sock, properties, has) in [
            ("svga", json!({}), 1),
            ("arm64", json!({ "connected": 0, "displays": 2 }), 2),
        ] {
            let (seen, _) = screen(&dir.0.join(sock), properties);
            for head in 0..has {
                let png = still(&target(sock, head)).unwrap();
                assert_eq!(decode(&png), picture, "{sock} {head}");
            }
            seen.lock().unwrap().clear();
            let refused = still(&target(sock, has)).unwrap_err();
            assert_eq!(refused.to_string(), format!("mac has no display {has}"));
            assert!(!seen.lock().unwrap().iter().any(|c| c == "screendump"));
        }

        screen(&dir.0.join("failing"), json!({ "displays": null }));
        let failed = still(&target("failing", 1)).unwrap_err();
        assert_eq!(failed.to_string(), "QMP qom-get: late");
    }

    /// A picture keeps its part's shape within the size asked and is never enlarged, an area is
    /// cut out at the display's own pixels, and one past the display's edge is refused.
    #[test]
    fn a_picture_is_the_area_asked_at_most_the_size_asked() {
        // Each pixel its own colour: x, y, 0.
        let rgb: Vec<u8> = (0..4u8)
            .flat_map(|y| (0..8u8).flat_map(move |x| [x, y, 0]))
            .collect();
        let f = Frame {
            w: 8,
            h: 4,
            data: Arc::new(rgb),
            off: 0,
        };
        let cut = |area: Option<[u32; 4]>, w, h| Cut {
            area: area.map(|[x, y, w, h]| Area { x, y, w, h }),
            max: (w, h),
        };
        let size = |c: Cut| Picture::of(&f, &c).map(|p| (p.w, p.h)).unwrap();
        assert_eq!(size(cut(None, None, None)), (8, 4));
        assert_eq!(size(cut(None, Some(4), None)), (4, 2));
        assert_eq!(size(cut(None, Some(4), Some(1))), (2, 1));
        assert_eq!(size(cut(None, Some(100), Some(100))), (8, 4));
        let part = Picture::of(&f, &cut(Some([6, 3, 2, 1]), None, None)).unwrap();
        assert_eq!(part.rgb, [6, 3, 0, 7, 3, 0]);
        assert_eq!(part.of, (8, 4));
        for past in [
            [7, 0, 2, 1],
            [0, 4, 1, 1],
            [0, 0, 0, 1],
            [u32::MAX, 0, 2, 1],
        ] {
            let e = Picture::of(&f, &cut(Some(past), None, None)).unwrap_err();
            assert!(e.to_string().contains("which is 8x4"), "{e}");
        }
    }

    /// A wait ends at a change, or once the picture has stood still, and at its limit where neither
    /// comes; a change of a few pixels, as a caret's, is none.
    #[test]
    fn a_wait_ends_as_the_picture_changes_or_stands_still() {
        let of = |shown: &[u8]| Picture {
            w: 40,
            h: 40,
            rgb: (0..40 * 40 * 3)
                .map(|i| shown.get(i / 3).copied().unwrap_or(0))
                .collect(),
            area: Area {
                x: 0,
                y: 0,
                w: 40,
                h: 40,
            },
            of: (40, 40),
        };
        let run = |until, limit, shown: &dyn Fn(u32) -> Picture| {
            let mut n = 0;
            let look = || {
                n += 1;
                Ok(shown(n))
            };
            wait(until, Duration::from_millis(limit), &|| false, look).unwrap()
        };
        let third = |n: u32| of(if n < 3 { &[] } else { &[9; 9] });
        assert!(run(Until::Change, 5000, &third).is_some_and(|t| t >= 2 * LOOK));
        assert!(run(Until::Settle, 5000, &third).is_some_and(|t| t >= 2 * LOOK + STILL));
        let caret = |n: u32| of(&[(n % 2) as u8 * 9]);
        assert_eq!(run(Until::Change, 600, &caret), None);
        assert!(run(Until::Settle, 5000, &caret).is_some());
        let film = |n: u32| of(&[n as u8 * 9; 1600]);
        assert_eq!(run(Until::Settle, 1500, &film), None);
        let e = wait(Until::Settle, STILL, &|| true, || Ok(film(0))).unwrap_err();
        assert_eq!(e.to_string(), "cancelled");
    }

    /// What was begun is shown once the display, changed since the picture before, stands still: a
    /// change that came before the first look counts, one that comes late is waited for, and so is
    /// one after another in places that had not changed. A caret, a clock, a shade no one sees and
    /// what is outside the area looked at are no change, and a video that plays on ends the wait
    /// with a word for it.
    #[test]
    fn what_was_begun_is_waited_for_until_it_is_shown() {
        // A display of 160x160: `grey` in the rows of `at`, and a caret of 4 pixels while `caret`.
        let of = |w: u32, at: std::ops::Range<u32>, grey: u8, caret: bool| {
            let lit =
                |x: u32, y: u32| (at.contains(&y) && x < 80) || (caret && (x, y / 4) == (99, 0));
            let row = |y: u32| (0..w).flat_map(move |x| [x, y]).collect::<Vec<_>>();
            let points = (0..160).flat_map(row).collect::<Vec<_>>();
            let rgb = points.as_chunks::<2>().0.iter();
            Picture {
                w,
                h: 160,
                rgb: rgb
                    .flat_map(|p| [if lit(p[0], p[1]) { grey } else { 0 }; 3])
                    .collect(),
                area: Area {
                    x: 0,
                    y: 0,
                    w,
                    h: 160,
                },
                of: (w, 160),
            }
        };
        type Looks<'a> = &'a (dyn Fn(u32) -> Picture + Sync);
        let side = Area {
            x: 80,
            y: 0,
            w: 80,
            h: 160,
        };
        let s = Duration::from_secs;
        let still = |_: u32| of(160, 0..9, 5, false);
        let late = |n: u32| of(160, 0..n.saturating_sub(2).min(3) * 40, 5, n % 2 > 0);
        let blinks = |n: u32| of(160, 0..0, 5, n % 2 > 0);
        let plays = |n: u32| of(160, 0..30, n as u8 * 9, false);
        let glows = |n: u32| of(160, 0..160, n as u8 % 3, false);
        let grows = |n: u32| of(160, 0..n * 16, 5, false);
        let resized = |_: u32| of(170, 0..0, 5, false);
        // The pictures, the area, the longest, then what came of it and the least it takes.
        let cases: [(Looks, Option<Area>, Duration, Shown, Duration); 8] = [
            (&still, None, s(20), Shown::All, STILL),
            (&late, None, s(20), Shown::All, STILL + 4 * LOOK),
            (&blinks, None, s(20), Shown::Nothing, s(2)),
            (&glows, None, s(20), Shown::Nothing, s(2)),
            (&still, Some(side), s(20), Shown::Nothing, s(2)),
            (&plays, None, s(20), Shown::Plays, PLAYS),
            (&grows, None, s(1), Shown::Changing, s(1)),
            (&resized, None, s(20), Shown::All, STILL),
        ];
        let was = of(160, 0..0, 5, false);
        std::thread::scope(|t| {
            for (i, (looks, area, limit, shown, least)) in cases.into_iter().enumerate() {
                let was = &was;
                t.spawn(move || {
                    let (mut n, quiet) = (0, s(2));
                    let look = || {
                        n += 1;
                        Ok(looks(n))
                    };
                    let began = Instant::now();
                    let part = SOMETHING;
                    let watch = Watch {
                        area,
                        part,
                        quiet,
                        limit,
                    };
                    let (came, _) = done(Some(was), watch, &|| false, look).unwrap();
                    assert_eq!(came, shown, "{i}");
                    assert!(began.elapsed() >= least, "{i}");
                });
            }
        });
        let watch = Watch {
            area: None,
            part: SOMETHING,
            quiet: s(2),
            limit: s(2),
        };
        let e = done(None, watch, &|| true, || Ok(still(0))).unwrap_err();
        assert_eq!(e.to_string(), "cancelled");
    }

    /// The parts of a display that changed are told apart where they lie apart: each to the pixel,
    /// the largest first, changes near each other as one, and none where nothing changed.
    #[test]
    fn the_changed_parts_of_a_display_are_found() {
        let (w, h) = (200u32, 100u32);
        let picture = |changed: &[(u32, u32)]| {
            let mut rgb = vec![7; (w * h * 3) as usize];
            for (x, y) in changed {
                rgb[((y * w + x) * 3 + 1) as usize] = 20;
            }
            Picture {
                w,
                h,
                rgb,
                area: Area { x: 0, y: 0, w, h },
                of: (w, h),
            }
        };
        let since = |changed: &[(u32, u32)]| changes(&picture(&[]), &picture(changed));
        assert!(since(&[]).is_empty());
        let area = |x, y, w, h| Area { x, y, w, h };
        assert_eq!(since(&[(199, 99)]), [area(199, 99, 1, 1)]);
        // Two letters of a line, then a part far from them.
        let far = [(150, 80), (10, 20), (40, 25)];
        assert_eq!(since(&far), [area(10, 20, 31, 6), area(150, 80, 1, 1)]);
    }

    /// The pointer goes to a display once macOS's cursor is on it: nothing is asked of a VM with
    /// one display plugged in, nor where the cursor is there already; elsewhere the cursor is
    /// brought there and waited for. A cursor that doesn't come, a guest that can't move it and a
    /// device that knows no such thing each refuse the pointer, which would land on another
    /// display.
    #[test]
    fn the_cursor_is_brought_to_the_pointers_display_first() {
        let dir = crate::testenv::SocketDir::new("screen-pointer");
        // The displays plugged in, the cursor's, the pointer's, the asks for it the cursor takes to
        // come (`None` where the guest can't move it), then what is set and what is said.
        type Case = (
            u32,
            Option<u32>,
            u32,
            Option<usize>,
            bool,
            Option<&'static str>,
        );
        let cases: [Case; 8] = [
            (0b0001, None, 0, None, false, None),
            (0b0101, Some(0), 0, None, false, None),
            (0b0101, Some(0), 2, Some(3), true, None),
            (0, Some(1), 0, Some(1), true, None),
            (0b0101, Some(0), 1, None, false, Some("unplugged")),
            (0b0101, None, 0, None, false, Some("start it again")),
            (0b0101, Some(0), 2, None, true, Some("can't be moved")),
            (0b0101, Some(0), 2, Some(usize::MAX), true, Some("in 2 s")),
        ];
        for (i, (plugged, cursor, head, takes, set, refusal)) in cases.into_iter().enumerate() {
            let sock = dir.0.join(i.to_string());
            let sets = Arc::new(Mutex::new(Vec::new()));
            let (noted, asks) = (sets.clone(), std::cell::Cell::new(0));
            crate::testenv::fake_qmp(&sock, move |asked| {
                let value = |v: Value| json!({ "return": v });
                if asked["execute"] == "qom-list" {
                    let mut names = vec!["displays", "connected"];
                    names.extend(cursor.map(|_| "cursor-display"));
                    return value(names.iter().map(|n| json!({ "name": n })).collect());
                }
                if asked["execute"] == "qom-set" {
                    assert_eq!(asked["arguments"]["property"], "cursor-display");
                    let to = asked["arguments"]["value"].clone();
                    noted.lock().unwrap().push(to);
                    return match takes {
                        Some(_) => value(json!({})),
                        None => json!({ "error": { "class": "GenericError",
                                                   "desc": "the cursor can't be moved" } }),
                    };
                }
                match asked["arguments"]["property"].as_str().unwrap() {
                    "displays" => value(json!(4)),
                    "connected" => value(json!(plugged)),
                    _ => {
                        let since_set = !noted.lock().unwrap().is_empty();
                        asks.set(asks.get() + usize::from(since_set));
                        let come = takes.is_some_and(|n| asks.get() >= n);
                        value(json!(if come { Some(head) } else { cursor }))
                    }
                }
            });
            let t = Target {
                socket: sock,
                device: "gfx",
                head,
            };
            let said = bring_pointer(&t, "mac", &|| false);
            let said = said.err().map(|e| format!("{e:#}"));
            match refusal {
                None => assert_eq!(said, None, "{i}"),
                Some(words) => assert!(said.is_some_and(|s| s.contains(words)), "{i}"),
            }
            let sets = sets.lock().unwrap();
            assert_eq!(*sets, vec![json!(head); usize::from(set)], "{i}");
        }
    }

    #[test]
    fn a_click_ends_its_batch_and_keys_fill_the_queue() {
        let press = vec![Ev::Abs(5, 5), Ev::Btn("left", true)];
        let release = vec![Ev::Abs(5, 5), Ev::Btn("left", false)];
        let mut q = VecDeque::from(vec![press.clone(), release.clone(), vec![Ev::Abs(6, 6)]]);
        let mut queued = 0.0;
        assert_eq!(take_batch(&mut q, &mut queued), press);
        assert_eq!(take_batch(&mut q, &mut queued), release);
        assert_eq!(take_batch(&mut q, &mut queued), vec![Ev::Abs(6, 6)]);
        assert_eq!(queued, 0.0);
        // Two Cmd taps of 6 scancodes fill the 12; the third waits.
        let cmd_z = keys::tap(Mods::CMD, "z");
        let mut q = VecDeque::from(vec![cmd_z.clone(), cmd_z.clone(), cmd_z.clone()]);
        assert_eq!(take_batch(&mut q, &mut queued).len(), 8);
        assert_eq!((queued, q.len()), (12.0, 1));
        assert!(take_batch(&mut q, &mut queued).is_empty());
        // A tap bigger than the allowance goes once the queue is empty.
        let all = keys::tap(Mods::CMD | Mods::OPT | Mods::CTRL | Mods::SHIFT, "left");
        let mut q = VecDeque::from(vec![all.clone()]);
        queued = 0.0;
        assert_eq!(take_batch(&mut q, &mut queued), all);
    }
}
