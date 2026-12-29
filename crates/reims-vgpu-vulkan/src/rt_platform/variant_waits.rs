//! The compute pipelines a guest's dispatches waited for, in every log: a line once a minute
//! ([`look`]), for the report of a person whose picture stutters. A diagnostic: which lines the host
//! writes is free under the contract.
//!
//! - **What is waited for.** A Vulkan compute pipeline is of one threadgroup size and one set of
//!   threadgroup memory lengths, which come with the dispatch, so the first dispatch of each shape
//!   can wait for the driver's compile, made ahead (`ComputePipeline::prepare_dispatch`) or by the
//!   dispatch itself. rt keeps its last 256 makes of such pipelines, with when each ran and the
//!   dispatches that waited for it (rt's `Counters::variant_makes`).
//! - **What the line has**: the makes ended since the look before that dispatches waited [`LONG`] or
//!   more for, the [`PER_LINE`] worst of them and how many more there were. Each has when it ended,
//!   the time from the earliest wait to its end and how many waited, how long the make took and who
//!   began it, and the kernel and its shape. The kernel is named by the first 16 hex digits of its
//!   AIR's SHA-256, never by its name. A minute with none has no line, and more than 256 makes in
//!   one leave the first of them out.
//! - **The shape.** rt's make names its pipeline by a key that tells no shape. So each make ahead
//!   keeps its key's here ([`making`]), the last [`KEPT`]; a pipeline that a dispatch made with no
//!   make ahead (one the pre-pass doesn't read, reims-vgpu's `graphics::decode::prepass`) has none.
//! - **Its cost**: a key and a short lock for each make ahead, which is once a pipeline, and a read
//!   of rt's 256 a minute. No thread and nothing at a dispatch.

use std::collections::VecDeque;
use std::fmt::Write as _;

use metal2vulkan::cache::Hash256;
use metal2vulkan_runtime as rt;

use crate::core::sync::Mutex;

/// How long dispatches waited for a make for the line to have it: 5 ms, a third of a refresh at
/// 60 Hz.
const LONG: u64 = 5_000_000;

/// The makes on a line.
const PER_LINE: usize = 8;

/// The shapes kept: as many as rt keeps makes.
const KEPT: usize = 256;

/// What a dispatch gives of its pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    /// The kernel's AIR's hash; `None` for a kernel compiled outside rt.
    pub(super) function: Option<Hash256>,
    /// Its grid.
    pub(super) dispatch: rt::Dispatch,
    /// Its threads per threadgroup.
    pub(super) threads: [u32; 3],
    /// Its threadgroup memory lengths, by index.
    pub(super) lengths: Vec<(u32, u32)>,
    /// Its encoder's imageblock size, width then height.
    pub(super) imageblock: [u32; 2],
}

/// The shapes of the last [`KEPT`] makes ahead, by rt's key, the oldest first.
static SHAPES: Mutex<VecDeque<(rt::DispatchVariant, Shape)>> = Mutex::new(VecDeque::new());

/// The number of the first of rt's makes no look has read.
static NEXT: Mutex<u64> = Mutex::new(0);

/// A make ahead of `key`'s pipeline, of `shape`, begins.
pub(super) fn making(key: rt::DispatchVariant, shape: Shape) {
    let mut shapes = SHAPES.lock();
    shapes.retain(|(kept, _)| *kept != key);
    if shapes.len() == KEPT {
        shapes.pop_front();
    }
    shapes.push_back((key, shape));
}

/// The shape [`making`] kept of `key`'s pipeline.
pub(super) fn shape_of(key: rt::DispatchVariant) -> Option<Shape> {
    let shapes = SHAPES.lock();
    (shapes.iter().rev())
        .find(|(kept, _)| *kept == key)
        .map(|(_, shape)| shape.clone())
}

/// A make dispatches waited for, on rt's host clock.
struct Waited {
    /// When it began and ended.
    began: u64,
    ended: u64,
    /// When the earliest wait began, and how many there were.
    since: u64,
    waits: u32,
    /// The dispatch began it, no make ahead.
    by_dispatch: bool,
    shape: Option<Shape>,
}

/// Writes the line of the makes ended since the look before that dispatches waited [`LONG`] or more
/// for, on stderr, where there was one (the module doc): at the look of `reims-vgpu`'s thread of the
/// counts, once a minute, and as the host is about to end.
pub fn look() {
    let Some(makes) = super::device::variant_makes() else {
        return;
    };
    let mut next = NEXT.lock();
    let first = first_unread(&mut next, makes.last().map(|make| make.number));
    drop(next);
    let waited = (makes.iter())
        .filter(|make| make.number >= first && make.waits > 0)
        .map(|make| Waited {
            began: make.began,
            ended: make.ended,
            since: make.first_wait,
            waits: make.waits,
            by_dispatch: make.start == rt::VariantStart::FirstUse,
            shape: shape_of(make.variant),
        });
    if let Some(line) = line(waited, rt::host_time()) {
        crate::core::logging::write_stderr(&line);
    }
}

/// The number of the first make a look reads where the last kept is `last`, `next` the first no look
/// has read, moved past `last`. A device made since numbers its makes from 0 again: a last before
/// what was read is of a new one, all of whose makes are read.
fn first_unread(next: &mut u64, last: Option<u64>) -> u64 {
    let end = last.map_or(0, |last| last + 1);
    let first = if end < *next { 0 } else { *next };
    *next = end;
    first
}

/// The line at `now` of `waited`; `None` where none was waited for [`LONG`] or more.
fn line(waited: impl Iterator<Item = Waited>, now: u64) -> Option<String> {
    let took = |make: &Waited| make.ended.saturating_sub(make.since);
    let mut long: Vec<Waited> = waited.filter(|make| took(make) >= LONG).collect();
    let count = long.len();
    long.sort_by_key(|make| std::cmp::Reverse(took(make)));
    long.truncate(PER_LINE);
    long.sort_by_key(|make| make.ended);
    if long.is_empty() {
        return None;
    }
    let mut out = format!(
        "reims-vgpu: dispatches waited {} ms or more for {count} compute pipelines in the last \
         minute",
        LONG / 1_000_000
    );
    if count > long.len() {
        let _ = write!(out, ", {} of them left out here", count - long.len());
    }
    out.push_str(", by the seconds before this line: ");
    for (i, make) in long.iter().enumerate() {
        let _ = write!(
            out,
            "{}{:.3}: {:.1} ms in {} waits, of a make of {:.1} ms begun {}, ",
            if i == 0 { "" } else { "; " },
            ms(now.saturating_sub(make.ended)) / 1e3,
            ms(took(make)),
            make.waits,
            ms(make.ended.saturating_sub(make.began)),
            if make.by_dispatch {
                "by the dispatch"
            } else {
                "ahead"
            },
        );
        match &make.shape {
            Some(shape) => shape.words(&mut out),
            None => out.push_str("of a shape not read ahead"),
        }
    }
    out.push('\n');
    Some(out)
}

impl Shape {
    /// Appends its words on the line.
    fn words(&self, out: &mut String) {
        match &self.function {
            Some(hash) => {
                out.push_str("function ");
                for byte in &hash[..8] {
                    let _ = write!(out, "{byte:02x}");
                }
            }
            None => out.push_str("a function with no hash"),
        }
        let [w, h, d] = self.threads;
        let grid = match self.dispatch {
            rt::Dispatch::Threads(grid) => {
                let partial = (grid.iter().zip(self.threads))
                    .any(|(&threads, size)| size == 0 || !threads.is_multiple_of(size));
                if partial {
                    "dispatchThreads with partial threadgroups"
                } else {
                    "dispatchThreads"
                }
            }
            rt::Dispatch::Threadgroups(_) => "dispatchThreadgroups",
            rt::Dispatch::Indirect => "indirect dispatchThreadgroups",
        };
        let _ = write!(out, ", {grid}, {w}x{h}x{d} threads a threadgroup");
        for (i, (index, length)) in self.lengths.iter().enumerate() {
            let split = if i == 0 { ", threadgroup memory " } else { " " };
            let _ = write!(out, "{split}{index}: {length}");
        }
        if self.imageblock != [1, 1] {
            let [w, h] = self.imageblock;
            let _ = write!(out, ", an imageblock of {w}x{h}");
        }
    }
}

/// `ns` in milliseconds.
#[expect(clippy::as_conversions, reason = "a time in milliseconds, for a line")]
fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// A make of 20 ms more than the first of its `waits`, which waited `wait` ms, ended at `at` ms.
    fn waited(at: u64, wait: u64, shape: Option<Shape>) -> Waited {
        Waited {
            began: (at - wait - 20) * MS,
            ended: at * MS,
            since: (at - wait) * MS,
            waits: 2,
            by_dispatch: shape.is_none(),
            shape,
        }
    }

    fn shape(dispatch: rt::Dispatch) -> Shape {
        let mut hash = [0; 32];
        hash[..2].copy_from_slice(&[0x01, 0xab]);
        Shape {
            function: Some(hash),
            dispatch,
            threads: [8, 8, 1],
            lengths: vec![(0, 512), (2, 64)],
            imageblock: [1, 1],
        }
    }

    /// The line has the makes waited for 5 ms or more, in the order they ended, each with its
    /// kernel's hash and its shape, and none below that
    #[test]
    fn the_line_has_each_long_wait_with_its_shape() {
        let partial = shape(rt::Dispatch::Threads([20, 8, 1]));
        let makes = [
            waited(1_000, 170, Some(partial)),
            waited(1_500, 4, Some(shape(rt::Dispatch::Indirect))),
            waited(2_000, 5, None),
        ];
        assert_eq!(
            line(makes.into_iter(), 3_000 * MS).as_deref(),
            Some(
                "reims-vgpu: dispatches waited 5 ms or more for 2 compute pipelines in the last \
                 minute, by the seconds before this line: 2.000: 170.0 ms in 2 waits, of a make of \
                 190.0 ms begun ahead, function 01ab000000000000, dispatchThreads with partial \
                 threadgroups, 8x8x1 threads a threadgroup, threadgroup memory 0: 512 2: 64; \
                 1.000: 5.0 ms in 2 waits, of a make of 25.0 ms begun by the dispatch, of a shape \
                 not read ahead\n"
            )
        );
        let short = [waited(1_500, 4, None)];
        assert_eq!(line(short.into_iter(), 3_000 * MS), None);
        let mut words = String::new();
        shape(rt::Dispatch::Threads([16, 8, 1])).words(&mut words);
        assert!(words.contains(", dispatchThreads, 8x8x1 "), "{words}");
    }

    /// The line has the worst [`PER_LINE`] of a minute's and says how many it left out
    #[test]
    fn the_line_is_bounded_and_says_what_it_left_out() {
        let makes = (0..100).map(|i| waited(1_000 + i, 10 + i % 50, None));
        let line = line(makes, 3_000 * MS).expect("a line");
        assert!(line.contains(" for 100 compute pipelines "), "{line}");
        assert!(line.contains(", 92 of them left out here, "), "{line}");
        assert_eq!(line.matches(" ms in 2 waits").count(), PER_LINE, "{line}");
        assert!(!line.contains(": 55.0 ms in"), "{line}");
        assert_eq!(line.matches(": 59.0 ms in").count(), 2, "{line}");
        assert_eq!(line.matches('\n').count(), 1);
    }

    /// Each make is read once, by its number, and a new device's, numbered from 0 again, too
    #[test]
    fn each_make_is_read_once() {
        let mut next = 0;
        assert_eq!(first_unread(&mut next, None), 0);
        assert_eq!(first_unread(&mut next, Some(4)), 0);
        assert_eq!(first_unread(&mut next, Some(4)), 5, "none since");
        assert_eq!(first_unread(&mut next, Some(9)), 5);
        assert_eq!(first_unread(&mut next, Some(2)), 0, "a new device's");
        assert_eq!(first_unread(&mut next, Some(3)), 3);
    }
}
