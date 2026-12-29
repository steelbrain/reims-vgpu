//! The GPU check: whether the host's own GPU and driver compute, draw, sample, decode and read
//! back right, which `reims-ctl report` puts into every report as gpu-check.txt ([`run`], the C
//! API's `rvg_check_gpu`, which QEMU's `reims-gpu-check` object calls in a process of its own).
//!
//! A driver that computes a wrong value says nothing, and neither does the library: the guest's
//! picture is wrong, and a report of it holds no fault. So each check here does a small piece of
//! work whose every answer is known, on the product's own path (the platform a VM's device runs on, the
//! device the library picks, our Metal shaders through metal2vulkan, the video arm a VM takes), and
//! compares the words it reads back.
//!
//! **What it writes**, a line at a time, each flushed: the library's build; the GPU with its
//! driver, and its memory's heaps and types; then a line a check ([`line`]): its name, written
//! before it runs, so that a check that crashes or hangs is the last name in the file; `right`, or
//! `wrong` with the way the words were read, how many of them are wrong, the first one's place and
//! both values, or that the GPU's work failed; or `not run` and why; and its milliseconds; and last
//! that every check is done. A check reads its answer in several ways where a fault can lie in one of
//! them alone (a texture sampled by a kernel, by a draw, and copied out), and says which are right.
//!
//! **Bounds.** Every loop of a shader is bounded, every buffer is small but those of 447 MiB
//! that the check of large pictures takes where the GPU has twice that to give ([`one_memory`]),
//! and each check's work is a few milliseconds of the GPU's, so it can run beside a VM on the same
//! GPU, and no check starts once [`LONGEST`] has passed. The first check that finds the device lost ends the run: its line
//! says so. A check that never returns is the caller's to end.
//!
//! The checks are in the order they need each other: a wrong answer of the first ones explains
//! those of the later ones.
//!
//! - `driver-...`: SPIR-V of our own handed to the driver as it is ([`raw`]), with none of
//!   metal2vulkan's care, so it shows a fault of the driver that our own shaders are kept from;
//!   and `driver-video-landing`, a fault that a VM's pictures are kept from ([`video`]).
//! - `compute-...` ([`compute`]), `texture-...` ([`textures`]), `draw-...` ([`draws`]).
//! - `texture-over-large-buffer` ([`one_memory`]): a picture of a photo's size, written as a
//!   buffer and read as a texture over it, and the other way round, from the GPU's memory.
//! - `texture-over-imported-buffer` ([`one_memory`]): the same in memory the GPU exported and took
//!   back, on Linux. It says what it finds and is never wrong: no guest's picture lies so.
//! - `half-...` ([`halves`]): half precision, whose answers are right within a few units in the
//!   last place, as GPUs round them each in its own way.
//! - `video-...` ([`video`]): streams of our own, whose every sample is known, decoded on the arm
//!   a VM's video runs on.
//! - `display` ([`display`]): a surface through the display's own draw.

mod compute;
mod display;
mod draws;
mod gpu;
mod halves;
mod one_memory;
mod raw;
mod textures;
mod video;

use std::fmt::Write as _;
use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::Platform as _;
use reims_vgpu_vulkan::core::platform::os::clock::Clock as _;

use self::gpu::Gpu;
use super::decode::half_to_f32;

/// No check starts once the ones before it took this long: the rest are written as not run. A
/// driver with none of its shaders cached is slow and right: an RTX 2080 once took 6 to 7 s for
/// each of the display's draw, the landing and the first stream, 21 s with those before them, and
/// had three streams still to come. reims-ctl's own limit on the whole (its `logs/gpu_check.rs`)
/// is longer than this one, and it knows such a line by its words.
const LONGEST: Duration = Duration::from_secs(60);

/// How long the end waits for the device to be let go of.
const LET_GO_BOUND: Duration = Duration::from_secs(5);

/// One way a check read its answer.
#[derive(Debug)]
struct Read {
    /// Which way, for a check of several.
    way: String,
    /// The words it read, against those they must be; or why it read none.
    words: Result<Words, NoWords>,
}

/// What a check answers: its answer each way it was read, or why it read none.
type Answer = Result<Vec<Read>, NoWords>;

/// Why a check read no words.
#[derive(Debug)]
enum NoWords {
    /// The host's GPU or driver has not what the check needs, or refuses it, as the library
    /// answers a guest: no fault by itself.
    NotRun(String),
    /// The work started and failed, where it must not: the GPU's or its decoder's error.
    Failed(String),
    /// What was read is wrong, in the words of the library's own check that read it: NVIDIA's
    /// landing, which a Mac has not ([`video`]).
    #[cfg_attr(
        not(any(target_os = "linux", windows)),
        allow(dead_code, reason = "only NVIDIA's landing answers so")
    )]
    Wrong(String),
    /// Nothing was to be read: what the line says beside the answers, right or wrong.
    Note(String),
}

impl std::fmt::Display for NoWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NoWords::NotRun(why) => write!(f, "not run: {why}"),
            NoWords::Failed(why) => write!(f, "failed: {why}"),
            NoWords::Wrong(how) => write!(f, "wrong: {how}"),
            NoWords::Note(what) => f.write_str(what),
        }
    }
}

impl From<String> for NoWords {
    fn from(why: String) -> NoWords {
        NoWords::NotRun(why)
    }
}

impl From<&str> for NoWords {
    fn from(why: &str) -> NoWords {
        NoWords::NotRun(why.to_owned())
    }
}

/// The words of one answer.
#[derive(Debug, Default)]
struct Words {
    expected: Expected,
    /// What was read; of halves, each half's bits.
    got: Vec<u32>,
}

/// What an answer must be.
#[derive(Debug)]
enum Expected {
    /// These words.
    Exactly(Vec<u32>),
    /// Halves near these numbers.
    Halves(Vec<Near>),
}

/// A number that a half must be near.
#[derive(Clone, Copy, Debug)]
struct Near {
    number: f64,
    /// How far from it the half may be.
    within: f64,
}

impl Near {
    /// `number`, and `units` of a half's units in the last place, at a value of the size `of`,
    /// around it: what it was worked out from may be larger than it is. And a half's least normal
    /// value, as a GPU may take a smaller one as 0.
    fn new(number: f64, units: f64, of: f64) -> Near {
        Near {
            number,
            within: units * of.abs() * HALF_UNIT + HALF_LEAST_NORMAL,
        }
    }

    /// Whether the half of bits `half` is as near as it must be, as no NaN is.
    fn holds(self, half: u32) -> bool {
        (value_of(half) - self.number).abs() <= self.within
    }
}

/// The unit in the last place of a half 1, 2^-10, and a half's least normal value, 2^-14.
const HALF_UNIT: f64 = 1.0 / 1024.0;
const HALF_LEAST_NORMAL: f64 = 1.0 / 16384.0;

/// The value of the half whose bits `half` holds.
fn value_of(half: u32) -> f64 {
    u16::try_from(half).map_or(f64::NAN, |half| f64::from(half_to_f32(half)))
}

impl Read {
    /// `got`, read by `way`, where `expected` must be.
    fn new(way: impl Into<String>, expected: Vec<u32>, got: Vec<u32>) -> Read {
        Read {
            way: way.into(),
            words: Ok(Words {
                expected: Expected::Exactly(expected),
                got,
            }),
        }
    }

    /// The halves of bits `got`, read by `way`, where numbers near `expected` must be.
    fn halves(way: impl Into<String>, expected: Vec<Near>, got: Vec<u16>) -> Read {
        Read {
            way: way.into(),
            words: Ok(Words {
                expected: Expected::Halves(expected),
                got: got.into_iter().map(u32::from).collect(),
            }),
        }
    }

    /// `way` read nothing: `why`.
    fn none(way: impl Into<String>, why: impl Into<NoWords>) -> Read {
        Read {
            way: way.into(),
            words: Err(why.into()),
        }
    }

    /// `what`, which the line says of `way` whatever the answers.
    fn note(way: impl Into<String>, what: String) -> Read {
        Read::none(way, NoWords::Note(what))
    }

    /// Whether it says the GPU is right; `None` where it did not run.
    fn right(&self) -> Option<bool> {
        match &self.words {
            Ok(words) => Some(words.wrong().is_none()),
            Err(NoWords::Failed(_) | NoWords::Wrong(_)) => Some(false),
            Err(NoWords::NotRun(_) | NoWords::Note(_)) => None,
        }
    }
}

impl Words {
    /// How many words are wrong, and the first one's place, where any is.
    fn wrong(&self) -> Option<(usize, usize)> {
        let all = self.expected.len().max(self.got.len());
        let mut wrong = (0..all).filter(|&at| !self.is_right(at));
        let first = wrong.next()?;
        Some((wrong.count() + 1, first))
    }

    /// Whether the word at `at` was expected, was read, and is what it must be.
    fn is_right(&self, at: usize) -> bool {
        let Some(&got) = self.got.get(at) else {
            return false;
        };
        match &self.expected {
            Expected::Exactly(words) => words.get(at) == Some(&got),
            Expected::Halves(halves) => halves.get(at).is_some_and(|near| near.holds(got)),
        }
    }

    /// The word expected at `at`, and the one read there, as a line says them.
    fn at(&self, at: usize) -> (String, String) {
        let nothing = || "nothing".to_owned();
        let got = self.got.get(at);
        match &self.expected {
            Expected::Exactly(words) => {
                let word = |word: Option<&u32>| word.map_or_else(nothing, |w| format!("{w:#010x}"));
                (word(words.get(at)), word(got))
            }
            Expected::Halves(halves) => (
                (halves.get(at)).map_or_else(nothing, |Near { number, within }| {
                    format!("{number:.6} within {within:.6}")
                }),
                got.map_or_else(nothing, |&half| {
                    format!("{:.6} ({half:#06x})", value_of(half))
                }),
            ),
        }
    }
}

impl Default for Expected {
    fn default() -> Expected {
        Expected::Exactly(Vec::new())
    }
}

impl Expected {
    fn len(&self) -> usize {
        match self {
            Expected::Exactly(words) => words.len(),
            Expected::Halves(halves) => halves.len(),
        }
    }

    /// What a line calls them.
    fn kind(&self) -> &'static str {
        match self {
            Expected::Exactly(_) => "words",
            Expected::Halves(_) => "halves",
        }
    }
}

/// What a check says after its name: `right`; `wrong: ` with each way that is wrong or failed, and
/// the ways that are right; or `not run: ` and why; and last each note, or the notes alone.
fn verdict(reads: &[Read]) -> String {
    let (mut right, mut wrong, mut not_run) = (Vec::new(), Vec::new(), Vec::new());
    let mut notes = String::new();
    for Read { way, words } in reads {
        let of = if way.is_empty() {
            String::new()
        } else {
            format!("{way}: ")
        };
        match words {
            Err(NoWords::NotRun(why)) => not_run.push(format!("{of}{why}")),
            Err(NoWords::Note(what)) => {
                let _ = write!(notes, "; {of}{what}");
            }
            Err(NoWords::Failed(why)) => wrong.push(format!("{of}failed: {why}")),
            Err(NoWords::Wrong(how)) => wrong.push(format!("{of}{how}")),
            Ok(words) => match words.wrong() {
                None => right.push(way.as_str()),
                Some((count, at)) => {
                    let (expected, got) = words.at(at);
                    wrong.push(format!(
                        "{of}{count} of {} {}, first at {at}: expected {expected}, got {got}",
                        words.expected.len(),
                        words.expected.kind(),
                    ));
                }
            },
        }
    }
    let mut said = if !wrong.is_empty() {
        let mut said = format!("wrong: {}", wrong.join("; "));
        if !right.is_empty() {
            let _ = write!(said, "; right: {}", right.join(", "));
        }
        said
    } else if !right.is_empty() {
        "right".to_owned()
    } else if !not_run.is_empty() {
        return format!("not run: {}{notes}", not_run.join("; "));
    } else {
        return notes.trim_start_matches("; ").to_owned();
    };
    if !not_run.is_empty() {
        let _ = write!(said, "; not run: {}", not_run.join("; "));
    }
    said + &notes
}

/// A check: its name, and what runs it. `Err` says why it did not run.
struct Check {
    name: String,
    run: Box<dyn Fn(&Gpu) -> Answer>,
}

impl Check {
    fn new(name: impl Into<String>, run: impl Fn(&Gpu) -> Answer + 'static) -> Check {
        Check {
            name: name.into(),
            run: Box::new(run),
        }
    }
}

/// Every check, in order (the module doc).
fn checks() -> Vec<Check> {
    let mut checks = raw::checks();
    checks.extend(compute::checks());
    checks.extend(textures::checks());
    checks.extend(one_memory::checks());
    checks.extend(draws::checks());
    checks.extend(halves::checks());
    checks.extend(display::checks());
    checks.extend(video::checks());
    checks
}

/// Runs the checks on the GPU the library picks for this process and writes what they say into
/// `out` (the module doc). Answers whether every check that ran was right, at least one having
/// run. `Err` is `out`'s refusal of a line.
pub fn run(out: &mut dyn Write) -> std::io::Result<bool> {
    crate::entry::run(|| {
        let platform = <RtPlatform as crate::platform::ApiPlatform>::process();
        let right = run_on(&platform, out);
        // None is live as the process exits (docs/api.md, "The process's exit").
        if let Err(held) = platform.let_go_of_device(LET_GO_BOUND) {
            log::warn!("the GPU check's device was kept: {held}");
        }
        right
    })
}

/// [`run`], on `platform`, whose device it leaves.
fn run_on(platform: &Arc<RtPlatform>, out: &mut dyn Write) -> std::io::Result<bool> {
    write!(out, "{}", reims_vgpu_vulkan::stamp::line())?;
    out.flush()?;
    let gpu = match Gpu::open(platform) {
        Ok(gpu) => gpu,
        Err(why) => {
            writeln!(out, "no check ran: {why}")?;
            out.flush()?;
            return Ok(false);
        }
    };
    writeln!(out, "GPU: {}", gpu.names())?;
    writeln!(out, "GPU memory: {}", gpu.device.memory_layout())?;
    let started = platform.clock().now_mono();
    let mut every_one = true;
    let mut ran = 0;
    for check in checks() {
        write!(out, "{}: ", check.name)?;
        out.flush()?;
        let before = platform.clock().now_mono();
        let reads = if before.saturating_duration_since(started) > LONGEST {
            Err(format!("the checks before it took {} s", LONGEST.as_secs()).into())
        } else {
            (check.run)(&gpu)
        };
        let reads = reads.unwrap_or_else(|why| vec![Read::none("", why)]);
        let ms = platform
            .clock()
            .now_mono()
            .saturating_duration_since(before)
            .as_secs_f64()
            * 1e3;
        writeln!(out, "{} ({ms:.0} ms)", verdict(&reads))?;
        out.flush()?;
        for right in reads.iter().filter_map(Read::right) {
            ran += 1;
            every_one &= right;
        }
        if gpu.lost() {
            writeln!(out, "GPU lost in: {}, so no later check ran", check.name)?;
            out.flush()?;
            return Ok(false);
        }
    }
    let ms = platform
        .clock()
        .now_mono()
        .saturating_duration_since(started)
        .as_millis();
    writeln!(out, "every check is done, after {ms} ms")?;
    out.flush()?;
    Ok(every_one && ran > 0)
}

#[cfg(test)]
mod tests;
