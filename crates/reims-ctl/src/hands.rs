//! A person's hands on a running VM, from the host: the pointer moved, clicked, dragged and
//! scrolled, and text and keys typed. The commands `reims-ctl click`, `move`, `drag`, `scroll`,
//! `type` and `key`, and the MCP server's tools of those names ([`crate::mcp`]), are callers of
//! this module alone.
//!
//! The guest sees what a USB tablet and a US keyboard give it (`view/keys.rs`). macOS turns a
//! key's position into a character by the layout its user chose: on a German one the key of `z`
//! types `y`. The host can't tell which that is. macOS writes `prev-lang:kbd` to the firmware's
//! variables for it, but in macOS 26.7.2 not at a switch to U.S. or ABC, and the variables' file on
//! the host had the first of seven switches alone, the later ones not within 12 s each (measured).
//! So what types text says that it typed a US keyboard's keys and how to choose that layout
//! ([`AS_US_KEYBOARD`]), and text with a character no such key types, with Option or without, is
//! refused whole, before a key of it is pressed.
//!
//! A person at the VM's window has the same pointer and keyboard. A press goes out in one report
//! with its position, so it lands where it was meant to; a drag or a long text can be disturbed.

use crate::screen::{KEYS_PER_SEC, Target, send_input, take_batch};
use crate::view::keys::{self, Ev, Mods};
use anyhow::{Result, bail};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Between the steps of a click, which macOS then takes one by one, and well within the time it
/// takes two clicks as a double one.
const STEP: Duration = Duration::from_millis(40);
/// Between a drag's positions, one a refresh of a 60 Hz display.
const FRAME: Duration = Duration::from_millis(16);
/// The most of a drag's time that one step makes up for, where the one before took longer than a
/// frame.
const STRIDE: Duration = Duration::from_millis(48);
/// How long a drag rests after its press and before its release, so what is under it is picked
/// up, and what it is dropped on has seen it.
const REST: Duration = Duration::from_millis(120);
/// The longest a key is held or a drag takes.
pub const LONGEST: Duration = Duration::from_secs(10);

/// What `reims-ctl type` says of the text it typed. The MCP server tells its client once, before
/// any.
pub const AS_US_KEYBOARD: &str = "typed as a US keyboard's keys. If other characters came out, \
                                  macOS has another keyboard layout: choose U.S. or ABC in its \
                                  input menu, near the right end of the menu bar, and type again";

/// A point of a display: the share of the way across and down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot(pub f64, pub f64);

impl Spot {
    /// The middle of the pixel `x`, `y` of a display of `size`; an error where it is none of its.
    pub fn of(x: u32, y: u32, size: (u32, u32)) -> Result<Spot> {
        let (w, h) = size;
        if x >= w || y >= h {
            bail!(
                "{x},{y} is outside {w}x{h}: the last pixel is {},{}",
                w - 1,
                h - 1
            );
        }
        let share = |at: u32, all: u32| (f64::from(at) + 0.5) / f64::from(all);
        Ok(Spot(share(x, w), share(y, h)))
    }

    fn ev(self) -> Ev {
        keys::abs(self.0, self.1)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Button {
    #[default]
    Left,
    Right,
    Middle,
}

impl Button {
    fn name(self) -> &'static str {
        match self {
            Button::Left => "left",
            Button::Right => "right",
            Button::Middle => "middle",
        }
    }
}

/// A key with the modifiers held around it, or modifiers alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chord {
    pub mods: Mods,
    pub key: Option<&'static str>,
}

/// The keys named by a word, by their qcodes. A Mac's Delete key is the one that deletes
/// backwards, and other keyboards' the one that deletes forwards: `delete` is refused, naming
/// both.
const NAMED: [(&str, &str); 37] = [
    ("return", "ret"),
    ("enter", "ret"),
    ("tab", "tab"),
    ("space", "spc"),
    ("backspace", "backspace"),
    ("forward_delete", "delete"),
    ("escape", "esc"),
    ("esc", "esc"),
    ("left", "left"),
    ("right", "right"),
    ("up", "up"),
    ("down", "down"),
    ("home", "home"),
    ("end", "end"),
    ("page_up", "pgup"),
    ("pageup", "pgup"),
    ("page_down", "pgdn"),
    ("pagedown", "pgdn"),
    ("plus", "equal"),
    ("minus", "minus"),
    ("comma", "comma"),
    ("period", "dot"),
    ("slash", "slash"),
    ("backslash", "backslash"),
    ("grave", "grave_accent"),
    ("f1", "f1"),
    ("f2", "f2"),
    ("f3", "f3"),
    ("f4", "f4"),
    ("f5", "f5"),
    ("f6", "f6"),
    ("f7", "f7"),
    ("f8", "f8"),
    ("f9", "f9"),
    ("f10", "f10"),
    ("f11", "f11"),
    ("f12", "f12"),
];

/// The modifiers `names` give, joined with `+`.
pub fn mods(names: &str) -> Result<Mods> {
    let mut all = Mods::NONE;
    for n in names.split('+') {
        all = all
            | match n.trim().to_ascii_lowercase().as_str() {
                "cmd" | "command" | "meta" | "super" => Mods::CMD,
                "opt" | "option" | "alt" => Mods::OPT,
                "ctrl" | "control" => Mods::CTRL,
                "shift" => Mods::SHIFT,
                _ => {
                    bail!("{n:?} is no modifier: they are cmd, opt, ctrl and shift, joined with +")
                }
            };
    }
    Ok(all)
}

impl std::str::FromStr for Chord {
    type Err = anyhow::Error;

    /// `cmd+shift+4`, `return`, `a`, `?`, `cmd`. With a modifier a letter is its key whatever its
    /// case, as menus write their shortcuts (Cmd+S); alone, a capital is typed with Shift.
    /// Spaces around a + are nothing: `cmd + c` is `cmd+c`.
    fn from_str(s: &str) -> Result<Chord> {
        let s = s.trim();
        // The last + of `cmd++` and of `+` is the key.
        let (before, last) = match s.strip_suffix('+').map(str::trim_end) {
            Some("") => ("", "+"),
            Some(rest) => match rest.strip_suffix('+') {
                Some(before) => (before, "+"),
                None => bail!("{s:?} ends in a +, with no key after it"),
            },
            None => s.rsplit_once('+').unwrap_or(("", s)),
        };
        let last = last.trim_start();
        let mut held = match before {
            "" => Mods::NONE,
            m => mods(m)?,
        };
        if let Ok(m) = mods(last) {
            return Ok(Chord {
                mods: held | m,
                key: None,
            });
        }
        let lower = last.to_ascii_lowercase();
        let mut one = last.chars();
        if let (Some(c), None) = (one.next(), one.next()) {
            let c = if held.is_empty() {
                c
            } else {
                c.to_ascii_lowercase()
            };
            let Some((key, shift)) = keys::char_key(c) else {
                bail!("{c} has no key on a US keyboard");
            };
            if shift {
                held = held | Mods::SHIFT;
            }
            return Ok(Chord {
                mods: held,
                key: Some(key),
            });
        }
        if lower == "delete" {
            bail!("say backspace for a Mac's Delete key, or forward_delete");
        }
        let Some((_, key)) = NAMED.iter().find(|(n, _)| *n == lower) else {
            let names: Vec<_> = NAMED.iter().map(|(n, _)| *n).collect();
            bail!(
                "{last:?} is no key: a key is one character, a modifier, or one of {}",
                names.join(", ")
            );
        };
        if lower == "plus" {
            held = held | Mods::SHIFT;
        }
        Ok(Chord {
            mods: held,
            key: Some(key),
        })
    }
}

/// The hands on one display, for one action. What they still hold as they drop, as an action
/// that failed or was cut short left it, is let go of.
pub struct Hands<'a> {
    target: Target,
    /// Whether to end the action now.
    cut: &'a dyn Fn() -> bool,
    /// Scancodes the guest has yet to take from its keyboard's queue, by estimate, and when that
    /// was.
    queued: f64,
    queued_at: Instant,
    /// The keys and buttons held down, the last last.
    down: Vec<Ev>,
}

impl<'a> Hands<'a> {
    pub fn on(target: Target, cut: &'a dyn Fn() -> bool) -> Hands<'a> {
        Hands {
            target,
            cut,
            queued: 0.0,
            queued_at: Instant::now(),
            down: Vec::new(),
        }
    }

    fn send(&mut self, evs: Vec<Ev>) -> Result<()> {
        if evs.is_empty() {
            return Ok(());
        }
        // Taken as held before they go out: a command that failed may have reached the guest.
        for e in &evs {
            match *e {
                Ev::Key(k, true) => self.down.push(Ev::Key(k, true)),
                Ev::Btn(b, true) if e.is_click() => self.down.push(Ev::Btn(b, true)),
                _ => {}
            }
        }
        send_input(&self.target, evs.clone())?;
        for e in evs {
            let up = match e {
                Ev::Key(k, false) => Ev::Key(k, true),
                Ev::Btn(b, false) => Ev::Btn(b, true),
                _ => continue,
            };
            self.down.retain(|d| *d != up);
        }
        Ok(())
    }

    fn rest(&self, time: Duration) -> Result<()> {
        let end = Instant::now() + time;
        loop {
            if (self.cut)() {
                bail!("cancelled");
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(());
            }
            std::thread::sleep(left.min(Duration::from_millis(50)));
        }
    }

    pub fn hover(&mut self, at: Spot) -> Result<()> {
        self.send(vec![at.ev()])
    }

    /// `count` clicks of `button` at `at`, with `mods` held.
    pub fn click(&mut self, at: Spot, button: Button, count: u32, mods: Mods) -> Result<()> {
        self.hover(at)?;
        self.rest(STEP)?;
        self.hold(mods, true)?;
        for _ in 0..count {
            self.send(vec![at.ev(), Ev::Btn(button.name(), true)])?;
            self.rest(STEP)?;
            self.send(vec![at.ev(), Ev::Btn(button.name(), false)])?;
            self.rest(STEP)?;
        }
        self.hold(mods, false)
    }

    /// A drag along `path`, from its first point to its last, at an even speed over `time`. It
    /// rests at each point of the path, and no step is longer than [`STRIDE`]'s share of the way,
    /// so that the guest sees where it went: on a host too slow for that, or with more points than
    /// frames, it takes longer.
    pub fn drag(
        &mut self,
        path: &[Spot],
        button: Button,
        time: Duration,
        mods: Mods,
    ) -> Result<()> {
        let [from, .., to] = path else {
            bail!("a drag goes from one point to another: give at least two");
        };
        self.hover(*from)?;
        self.rest(STEP)?;
        self.hold(mods, true)?;
        self.send(vec![from.ev(), Ev::Btn(button.name(), true)])?;
        self.rest(REST)?;
        let time = time.as_secs_f64().max(0.001);
        let mut corners = corners(path).into_iter().peekable();
        let mut gone = 0.0;
        let began = Instant::now();
        loop {
            let share =
                (began.elapsed().as_secs_f64() / time).min(gone + STRIDE.as_secs_f64() / time);
            let at;
            (gone, at) = match corners.next_if(|(corner, _)| *corner <= share) {
                Some(corner) => corner,
                None if share >= 1.0 => break,
                None => (share, along(path, share)),
            };
            self.send(vec![at.ev()])?;
            self.rest(FRAME)?;
        }
        self.send(vec![to.ev()])?;
        self.rest(REST)?;
        self.send(vec![to.ev(), Ev::Btn(button.name(), false)])?;
        self.hold(mods, false)
    }

    /// Scrolls at `at`: `down` wheel steps towards the end of what is there, or towards its start
    /// where it is less than 0. macOS's natural scrolling, which is on unless its user turned it
    /// off, moves a page with the wheel as with a finger: a wheel turned up shows more of its end.
    /// There is no scroll sideways: QEMU's tablet has the one wheel, and drops the events of
    /// another.
    pub fn scroll(&mut self, at: Spot, down: i32, mods: Mods) -> Result<()> {
        self.hover(at)?;
        self.rest(STEP)?;
        self.hold(mods, true)?;
        let wheel = if down > 0 { "wheel-up" } else { "wheel-down" };
        for _ in 0..down.unsigned_abs() {
            self.send(vec![Ev::Btn(wheel, true), Ev::Btn(wheel, false)])?;
            self.rest(FRAME)?;
        }
        self.hold(mods, false)
    }

    /// Types `text`, all of it or, where a character of it has no key, none, and gives the number
    /// of characters typed. A line's end is Return.
    pub fn text(&mut self, text: &str) -> Result<usize> {
        let (taps, mut without) = keys::paste(text);
        if !without.is_empty() {
            without.sort_unstable();
            without.dedup();
            let list: Vec<_> = without.iter().take(20).map(|c| format!("{c:?}")).collect();
            bail!(
                "nothing was typed: no key of a US keyboard types {}{}",
                list.join(", "),
                if without.len() > 20 { " and more" } else { "" }
            );
        }
        let n = taps.len();
        self.tap(taps)?;
        Ok(n)
    }

    /// Presses `chord` `times` times, each held for `hold`.
    pub fn press(&mut self, chord: Chord, times: u32, hold: Duration) -> Result<()> {
        for _ in 0..times {
            match chord.key {
                Some(key) if hold.is_zero() => self.tap(vec![keys::tap(chord.mods, key)])?,
                _ => {
                    self.hold(chord.mods, true)?;
                    let key = chord.key.into_iter();
                    self.send(key.clone().map(|k| Ev::Key(k, true)).collect())?;
                    self.rest(hold.max(STEP))?;
                    self.send(key.map(|k| Ev::Key(k, false)).collect())?;
                    self.hold(chord.mods, false)?;
                    self.rest(STEP)?;
                }
            }
        }
        Ok(())
    }

    fn hold(&mut self, mods: Mods, down: bool) -> Result<()> {
        if mods.is_empty() {
            return Ok(());
        }
        self.send(keys::hold(mods, down))?;
        self.rest(STEP)
    }

    /// Sends `taps` no faster than the guest takes them from its keyboard's queue, and returns
    /// once it has them all.
    fn tap(&mut self, taps: Vec<Vec<Ev>>) -> Result<()> {
        let mut pending = VecDeque::from(taps);
        loop {
            let now = Instant::now();
            let taken = now.duration_since(self.queued_at).as_secs_f64() * KEYS_PER_SEC;
            self.queued = (self.queued - taken).max(0.0);
            self.queued_at = now;
            let batch = take_batch(&mut pending, &mut self.queued);
            if !batch.is_empty() {
                self.send(batch)?;
            } else if self.queued <= 0.0 {
                return Ok(());
            }
            self.rest(Duration::from_millis(20))?;
        }
    }
}

impl Drop for Hands<'_> {
    fn drop(&mut self) {
        let up: Vec<Ev> = self
            .down
            .drain(..)
            .rev()
            .map(|e| match e {
                Ev::Key(k, _) => Ev::Key(k, false),
                Ev::Btn(b, _) => Ev::Btn(b, false),
                e => e,
            })
            .collect();
        // One at a time: a command ends with its first button.
        for e in up {
            let _ = send_input(&self.target, vec![e]);
        }
    }
}

fn far(a: Spot, b: Spot) -> f64 {
    (b.0 - a.0).hypot(b.1 - a.1)
}

/// The points of `path` between its first and its last, each after its share of the way.
fn corners(path: &[Spot]) -> Vec<(f64, Spot)> {
    let mut gone = 0.0;
    let ends: Vec<(f64, Spot)> = (path.windows(2))
        .map(|p| {
            gone += far(p[0], p[1]);
            (gone, p[1])
        })
        .collect();
    let all = gone.max(f64::MIN_POSITIVE);
    (ends.iter().take(ends.len().saturating_sub(1)))
        .map(|(gone, at)| (gone / all, *at))
        .collect()
}

/// The point `share` of the way along `path`, each of its legs taking its length's share.
fn along(path: &[Spot], share: f64) -> Spot {
    let legs: Vec<(Spot, Spot, f64)> = path
        .windows(2)
        .map(|p| (p[0], p[1], far(p[0], p[1])))
        .collect();
    let mut left = legs.iter().map(|l| l.2).sum::<f64>() * share.clamp(0.0, 1.0);
    for (a, b, len) in &legs {
        if left <= *len && *len > 0.0 {
            let t = left / len;
            return Spot(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        }
        left -= len;
    }
    path[path.len() - 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::sync::{Arc, Mutex};

    /// A fake QMP that notes each `input-send-event` as words (`a+` a key or button down, `a-`
    /// up, `x,y` a position), and the hands on it.
    fn noted(tag: &str) -> (crate::testenv::SocketDir, Target, Arc<Mutex<Vec<String>>>) {
        noted_after(tag, Duration::ZERO)
    }

    /// [`noted`], of a QMP that takes `wait` to answer each.
    fn noted_after(
        tag: &str,
        wait: Duration,
    ) -> (crate::testenv::SocketDir, Target, Arc<Mutex<Vec<String>>>) {
        let dir = crate::testenv::SocketDir::new(tag);
        let socket = dir.0.join("qmp.sock");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let record = seen.clone();
        crate::testenv::fake_qmp(&socket, move |asked| {
            let word = |e: &Value| {
                let d = &e["data"];
                let sign = if d["down"] == true { "+" } else { "-" };
                match e["type"].as_str().unwrap() {
                    "key" => format!("{}{sign}", d["key"]["data"].as_str().unwrap()),
                    "btn" => format!("{}{sign}", d["button"].as_str().unwrap()),
                    _ => format!("{}{}", d["axis"].as_str().unwrap(), d["value"]),
                }
            };
            let events = asked["arguments"]["events"].as_array().unwrap();
            let words: Vec<String> = events.iter().map(word).collect();
            record.lock().unwrap().push(words.join(" "));
            std::thread::sleep(wait);
            json!({ "return": {} })
        });
        let target = Target {
            socket,
            device: "gfx",
            head: 0,
        };
        (dir, target, seen)
    }

    const NEVER: &dyn Fn() -> bool = &|| false;

    #[test]
    fn a_double_click_moves_there_then_presses_and_lets_go_twice() {
        let (_dir, t, seen) = noted("hands-click");
        let at = Spot::of(0, 1, (2, 2)).unwrap();
        Hands::on(t, NEVER)
            .click(at, Button::Left, 2, Mods::CMD)
            .unwrap();
        let (x, y) = (keys::abs(0.25, 0.75), "x8192 y24575");
        assert_eq!(x, Ev::Abs(8192, 24575));
        let (press, release) = (format!("{y} left+"), format!("{y} left-"));
        assert_eq!(
            *seen.lock().unwrap(),
            [y, "meta_l+", &press, &release, &press, &release, "meta_l-"]
        );
    }

    /// A drag passes each of its points with the button held, in steps the guest can follow, and
    /// ends on its last. A host whose QEMU took long to answer once jumped over most of the path,
    /// and over its corner: there it takes longer now.
    #[test]
    fn a_drag_holds_the_button_along_its_path() {
        let path = [Spot(0.0, 0.0), Spot(1.0, 0.0), Spot(1.0, 1.0)];
        let time = Duration::from_millis(150);
        for (tag, wait) in [("hands-drag", 0), ("hands-drag-slow", 100)] {
            let (_dir, t, seen) = noted_after(tag, Duration::from_millis(wait));
            Hands::on(t, NEVER)
                .drag(&path, Button::Left, time, Mods::NONE)
                .unwrap();
            let seen = seen.lock().unwrap();
            assert_eq!(seen[1], "x0 y0 left+");
            assert_eq!(seen[seen.len() - 1], "x32767 y32767 left-");
            let between = &seen[2..seen.len() - 1];
            assert!(between.contains(&"x32767 y0".to_owned()), "{seen:?}");
            let gone = |at: &String| -> i32 {
                let (x, y) = at.split_once(' ').unwrap();
                x[1..].parse::<i32>().unwrap() + y[1..].parse::<i32>().unwrap()
            };
            let mut last = 0;
            for at in between.iter().map(gone) {
                // STRIDE of the 150 ms, of a way of 2 x 32767.
                assert!((0..=20972).contains(&(at - last)), "{seen:?}");
                last = at;
            }
            assert_eq!(last, 2 * 32767);
        }
        assert!(matches!(
            [0.25, 0.5, 0.75].map(|s| along(&path, s)),
            [Spot(0.5, 0.0), Spot(1.0, 0.0), Spot(1.0, 0.5)]
        ));
    }

    /// Each point of a drag's path is on it, points at one place among them.
    #[test]
    fn a_drags_corners_are_its_points_in_between() {
        let [a, b, c] = [Spot(0.0, 0.0), Spot(1.0, 0.0), Spot(1.0, 1.0)];
        assert_eq!(corners(&[a, c]), []);
        assert_eq!(corners(&[a, b, c]), [(0.5, b)]);
        assert_eq!(corners(&[a, a, b, b, c]), [(0.0, a), (0.5, b), (0.5, b)]);
        assert_eq!(corners(&[a, a, a]), [(0.0, a)]);
    }

    /// An action cut short lets go of the button and the keys it held.
    #[test]
    fn a_cancelled_drag_lets_go_of_what_it_held() {
        let (_dir, t, seen) = noted("hands-cut");
        let looks = seen.clone();
        let pressed = move || looks.lock().unwrap().iter().any(|s| s.ends_with("left+"));
        let path = [Spot(0.0, 0.0), Spot(1.0, 0.0)];
        let e = Hands::on(t, &pressed)
            .drag(&path, Button::Left, LONGEST, Mods::SHIFT)
            .unwrap_err();
        assert_eq!(e.to_string(), "cancelled");
        assert_eq!(
            *seen.lock().unwrap(),
            ["x0 y0", "shift+", "x0 y0 left+", "left-", "shift-"]
        );
    }

    #[test]
    fn a_scroll_turns_the_wheel_as_natural_scrolling_has_it() {
        let (_dir, t, seen) = noted("hands-scroll");
        let mut hands = Hands::on(t, NEVER);
        hands.scroll(Spot(0.0, 0.0), 2, Mods::NONE).unwrap();
        hands.scroll(Spot(0.0, 0.0), -1, Mods::NONE).unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            [
                "x0 y0",
                "wheel-up+ wheel-up-",
                "wheel-up+ wheel-up-",
                "x0 y0",
                "wheel-down+ wheel-down-"
            ]
        );
    }

    /// Text goes out as its keys, and not at all where a character of it has none.
    #[test]
    fn text_is_typed_whole_or_not_at_all() {
        let (_dir, t, seen) = noted("hands-text");
        let mut hands = Hands::on(t, NEVER);
        let e = hands
            .text("caf\u{e9} \u{151}\u{1f600}")
            .unwrap_err()
            .to_string();
        assert_eq!(
            e,
            "nothing was typed: no key of a US keyboard types 'ő', '😀'"
        );
        assert!(seen.lock().unwrap().is_empty());
        assert_eq!(hands.text("Hi\r\n").unwrap(), 3);
        assert_eq!(
            seen.lock().unwrap().join(" "),
            "shift+ h+ h- shift- i+ i- ret+ ret-"
        );
        // A character is one, whatever its keys, and a dead key goes out with its letter.
        seen.lock().unwrap().clear();
        assert_eq!(hands.text("\u{e9}\u{fc}\u{20ac}").unwrap(), 3);
        for batch in seen.lock().unwrap().iter() {
            assert!(!batch.ends_with("e- alt-"), "{batch}");
            assert!(!batch.ends_with("u- alt-"), "{batch}");
        }
    }

    #[test]
    fn a_key_is_held_for_its_time() {
        let (_dir, t, seen) = noted("hands-hold");
        let began = Instant::now();
        Hands::on(t, NEVER)
            .press("opt+left".parse().unwrap(), 1, Duration::from_millis(300))
            .unwrap();
        assert!(began.elapsed() >= Duration::from_millis(300));
        assert_eq!(*seen.lock().unwrap(), ["alt+", "left+", "left-", "alt-"]);
    }

    #[test]
    fn a_shortcut_reads_as_menus_write_it() {
        let chord = |s: &str| s.parse::<Chord>().map(|c| (c.mods, c.key));
        for (s, mods, key) in [
            ("a", Mods::NONE, Some("a")),
            ("A", Mods::SHIFT, Some("a")),
            ("Cmd+S", Mods::CMD, Some("s")),
            ("cmd+shift+4", Mods::CMD | Mods::SHIFT, Some("4")),
            ("command+?", Mods::CMD | Mods::SHIFT, Some("slash")),
            ("+", Mods::SHIFT, Some("equal")),
            ("cmd++", Mods::CMD | Mods::SHIFT, Some("equal")),
            ("ctrl+Return", Mods::CTRL, Some("ret")),
            ("cmd", Mods::CMD, None),
            ("cmd+option", Mods::CMD | Mods::OPT, None),
            ("cmd + c", Mods::CMD, Some("c")),
            ("ctrl + Page_Up", Mods::CTRL, Some("pgup")),
            ("cmd + +", Mods::CMD | Mods::SHIFT, Some("equal")),
        ] {
            assert_eq!(chord(s).unwrap(), (mods, key), "{s}");
        }
        for (s, words) in [
            ("cmd+", "no key after it"),
            ("cmd +", "no key after it"),
            ("hyper+a", "no modifier"),
            ("cmd+delete", "forward_delete"),
            ("\u{e9}", "no key on a US keyboard"),
            ("printscreen", "is no key"),
            ("", "is no key"),
        ] {
            let e = chord(s).unwrap_err().to_string();
            assert!(e.contains(words), "{s}: {e}");
        }
    }

    /// The point is the pixel's middle, and one outside the picture is refused.
    #[test]
    fn a_spot_is_its_pixels_middle() {
        assert_eq!(Spot::of(0, 0, (4, 2)).unwrap(), Spot(0.125, 0.25));
        assert_eq!(Spot::of(3, 1, (4, 2)).unwrap(), Spot(0.875, 0.75));
        let e = Spot::of(4, 0, (4, 2)).unwrap_err().to_string();
        assert_eq!(e, "4,0 is outside 4x2: the last pixel is 3,1");
    }
}
