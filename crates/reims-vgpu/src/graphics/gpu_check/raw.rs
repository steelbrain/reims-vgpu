//! The driver alone: four compute shapes, as SPIR-V of our own handed to it as it is
//! (`reims_vgpu_vulkan::rt_platform::raw_compute`), whose loads must see the shader's own stores
//! ([`modules`]). metal2vulkan writes its shaders so that a driver with this fault answers them
//! right (`compute-reload`, the same shapes in Metal), so a wrong line here beside a right one
//! there is a fault our own shaders are kept from.

mod modules;

use reims_vgpu_vulkan::rt_platform::raw_compute;

use super::{Check, Read};

/// The threads of the one threadgroup each module dispatches.
const THREADS: u32 = 32;
/// The words of each buffer.
const WORDS: u32 = 1024;
/// What the written buffers hold before the dispatch.
pub(super) const OLD: u32 = 0xabab_abab;

/// What each thread answers of the shape a load of its own word is.
pub(super) fn own_word(thread: u32) -> u32 {
    thread + 7
}

/// What each thread answers of the shape that loads its neighbour's word.
pub(super) fn next_word(thread: u32) -> u32 {
    (thread ^ 1) + 7
}

/// What each thread answers of the shape that sums its table.
pub(super) fn table(thread: u32) -> u32 {
    (0..8).fold(0u32, |sum, k| sum.wrapping_mul(3).wrapping_add(thread + k))
}

/// What each thread answers of the shape that loops until it loads the 5 it stored.
pub(super) fn turns(_thread: u32) -> u32 {
    4
}

/// A shape: its way's name, its module, and what each thread answers.
type Shape = (&'static str, &'static [u32], fn(u32) -> u32);

const SHAPES: [Shape; 4] = [
    ("its own word", &modules::OWN_WORD, own_word),
    ("another thread's word", &modules::NEXT_WORD, next_word),
    ("a table", &modules::TABLE, table),
    ("a loop's end", &modules::LOOP, turns),
];

pub(super) fn checks() -> Vec<Check> {
    vec![Check::new("driver-reload", |gpu| {
        let read = |&(way, module, answer): &Shape| {
            let first: Vec<u32> = (0..WORDS).collect();
            let old = vec![OLD; first.len()];
            let mut buffers = [first, old.clone(), old];
            match raw_compute::run(&gpu.device, module, &mut buffers, 0) {
                Ok(()) => {
                    let [_, _, mut got] = buffers;
                    got.truncate(usize::try_from(THREADS).unwrap_or(0));
                    Read::new(way, (0..THREADS).map(answer).collect(), got)
                }
                Err(why) => Read::none(way, why),
            }
        };
        Ok(SHAPES.iter().map(read).collect())
    })]
}
