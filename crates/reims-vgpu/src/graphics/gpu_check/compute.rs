//! The checks of compute: loads after the shader's own stores, threadgroup memory, atomics,
//! dispatches that read what the one before them wrote, SIMD-group matrices, and a store that a
//! driver's compiler loses.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::MtlSize;

use super::gpu::{Bound, Gpu};
use super::raw::{OLD, next_word, own_word, table, turns};
use super::{Answer, Check, NoWords, Read};

/// `MTLBarrierScopeBuffers`.
const BUFFERS: u64 = 1;

/// `count` threads in a row.
fn row(count: u64) -> MtlSize {
    MtlSize::new(count, 1, 1)
}

pub(super) fn checks() -> Vec<Check> {
    vec![
        Check::new("compute-reload", reload),
        Check::new("compute-threadgroup-memory", threadgroup_memory),
        Check::new("compute-atomics", atomics),
        Check::new("compute-dispatch-order", dispatch_order),
        Check::new("compute-matrices", matrices),
        Check::new("compute-store-after-branches", store_after_branches),
    ]
}

/// What word `i` of a kernel's output must be.
type Rule = fn(u32) -> u32;

/// The four shapes of [`super::raw`] in Metal: with the read-only buffer bound before the written
/// ones, bound after them, and all three reached by their addresses in an argument buffer.
fn reload(gpu: &Gpu) -> Answer {
    const THREADS: u32 = 32;
    const WORDS: usize = 1024;
    let shapes: [(&str, Rule); 4] = [
        ("own", own_word),
        ("next", next_word),
        ("table", table),
        ("loop", turns),
    ];
    let numbers: Vec<u32> = (0u32..).take(WORDS).collect();
    let r = gpu.words(&numbers)?;
    let zero = gpu.words(&[0])?;
    let mut reads = Vec::new();
    for (shape, answer) in shapes {
        for order in ["read_only_first", "read_only_last", "by_address"] {
            let way = format!("{shape} {}", order.replace('_', " "));
            let (f, o) = (gpu.words(&[OLD; WORDS])?, gpu.words(&[OLD; WORDS])?);
            let addresses: Vec<u8> = [&f, &r, &o]
                .iter()
                .flat_map(|buffer| buffer.gpu_address().to_le_bytes())
                .collect();
            let addresses = gpu.bytes(&addresses)?;
            let bound = match order {
                "read_only_first" => [(0, &r), (1, &f), (2, &o), (3, &zero)],
                "read_only_last" => [(0, &f), (1, &o), (2, &r), (3, &zero)],
                _ => [(0, &addresses), (3, &zero), (3, &zero), (3, &zero)],
            };
            let reached: &[_] = if order == "by_address" {
                &[&f, &r, &o]
            } else {
                &[]
            };
            let bound = Bound {
                buffers: &bound,
                reached,
                ..Bound::default()
            };
            let grid = (row(u64::from(THREADS)), row(u64::from(THREADS)));
            let ran = gpu.run_kernel(&format!("reload_{shape}_{order}"), &bound, grid);
            reads.push(match ran {
                Ok(()) => {
                    let got = gpu.read(&o, usize::try_from(THREADS).unwrap_or(0));
                    Read::new(way, (0..THREADS).map(answer).collect(), got)
                }
                Err(why) => Read::none(way, why),
            });
        }
    }
    Ok(reads)
}

/// Each thread reads its neighbour's word from threadgroup memory, behind a barrier.
fn threadgroup_memory(gpu: &Gpu) -> Answer {
    const GROUP: u32 = 64;
    const THREADS: u32 = 16 * GROUP;
    let value = |i: u32| i.wrapping_mul(0x9e37_79b9);
    let input: Vec<u32> = (0..THREADS).map(value).collect();
    let (input, output) = (gpu.words(&input)?, gpu.shared(input.len() * 4)?);
    let bound = Bound {
        buffers: &[(0, &input), (1, &output)],
        threadgroup_bytes: u64::from(GROUP) * 4,
        ..Bound::default()
    };
    let grid = (row(u64::from(THREADS)), row(u64::from(GROUP)));
    gpu.run_kernel("threadgroup_memory", &bound, grid)?;
    let expected: Vec<u32> = (0..THREADS)
        .map(|i| i / GROUP * GROUP + (i + 1) % GROUP)
        .map(|from| value(from).wrapping_mul(3).wrapping_add(1))
        .collect();
    let got = gpu.read(&output, expected.len());
    Ok(vec![Read::new("", expected, got)])
}

/// Every thread counts itself, adds its number, and takes a ticket that no other has.
fn atomics(gpu: &Gpu) -> Answer {
    const THREADS: u32 = 1024;
    let mut expected = vec![
        THREADS,
        (0..THREADS).sum(),
        THREADS - 1,
        (0..THREADS).fold(0, |xor, i| xor ^ i.wrapping_mul(0x9e37_79b9)),
    ];
    expected.extend((0..THREADS).map(|_| 1));
    let output = gpu.words(&vec![0; expected.len()])?;
    let bound = Bound {
        buffers: &[(0, &output)],
        ..Bound::default()
    };
    gpu.run_kernel("atomics", &bound, (row(u64::from(THREADS)), row(64)))?;
    let got = gpu.read(&output, expected.len());
    Ok(vec![Read::new("", expected, got)])
}

/// A chain of dispatches, each reading what the one before it wrote: in an encoder that runs them
/// in turn, and in a concurrent one with a barrier between each two.
fn dispatch_order(gpu: &Gpu) -> Answer {
    const COUNT: u32 = 4096;
    const STEPS: usize = 8;
    let first: Vec<u32> = (0..COUNT).collect();
    let mut expected = first.clone();
    for _ in 0..STEPS {
        let before = |i: u32| {
            let at = usize::try_from((i * 17 + 1) % COUNT).unwrap_or(0);
            expected.get(at).copied().unwrap_or(0)
        };
        expected = (0..COUNT)
            .map(|i| before(i).wrapping_mul(3).wrapping_add(i))
            .collect();
    }
    let count = gpu.words(&[COUNT])?;
    let mut reads = Vec::new();
    for (way, concurrent) in [("in turn", false), ("behind barriers", true)] {
        let (a, b) = (gpu.words(&first)?, gpu.words(&vec![0; first.len()])?);
        gpu.run(|cb| {
            gpu.compute(cb, concurrent, |encoder| {
                for step in 0..STEPS {
                    let (from, to) = if step % 2 == 0 { (&a, &b) } else { (&b, &a) };
                    let bound = Bound {
                        buffers: &[(0, from), (1, to), (2, &count)],
                        ..Bound::default()
                    };
                    let grid = (row(u64::from(COUNT)), row(64));
                    gpu.dispatch(encoder, "chain_step", &bound, grid)?;
                    if concurrent {
                        let barrier = ComputeCmd::MemoryBarrierWithScope { scope: BUFFERS };
                        if !encoder.encode(barrier).recorded() {
                            return Err("a barrier was refused".into());
                        }
                    }
                }
                Ok(())
            })
        })?;
        let last = if STEPS % 2 == 0 { &a } else { &b };
        let got = gpu.read(last, expected.len());
        reads.push(Read::new(way, expected.clone(), got));
    }
    Ok(reads)
}

/// A store of a word that one of the kernel's branches works out: one a thread, and one in each of
/// four trips of a loop. The compiler of NVIDIA's Linux driver 620.85.02 loses it on a Turing GPU
/// where a path of the module reads a variable that no store of the path's came before: of 4096 words
/// it left 4032 unwritten where a thread stores one, and 3968 in the loop, while the branch mixed the
/// place's bits, and none where the word was a colour (measured). metal2vulkan starts each such
/// variable at 0, in a loop's every trip. A compiler may lose the one and keep the other.
fn store_after_branches(gpu: &Gpu) -> Answer {
    const MIXED: u32 = 3;
    const COLORS: u32 = 0;
    let texel = |kind: u32, (x, y): (u32, u32)| {
        if kind == MIXED {
            (x.wrapping_mul(0x9e37_79b1) ^ y).wrapping_mul(0x85eb_ca77)
        } else {
            0xff00_0000 | ((x ^ y) & 255) << 16 | ((y * 5) & 255) << 8 | ((x * 3) & 255)
        }
    };
    let mut reads = Vec::new();
    for (way, kernel, side, kind) in [
        ("mixed bits", "store_after_branches", 64, MIXED),
        ("colours", "store_after_branches", 64, COLORS),
        (
            "mixed bits in a loop",
            "store_after_branches_in_a_loop",
            32,
            MIXED,
        ),
        (
            "colours in a loop",
            "store_after_branches_in_a_loop",
            32,
            COLORS,
        ),
    ] {
        let threads = (0..side * side).map(|i| (i % side, i / side));
        let expected: Vec<u32> = if side == 64 {
            threads.map(|at| texel(kind, at)).collect()
        } else {
            // Each trip stores at the place the one before it left, every place once a trip.
            let mut words = BTreeMap::new();
            for (mut x, mut y) in threads {
                for trip in 0..4 {
                    let place = ((31 - y) * 32 + 31 - x) * 4 + trip;
                    words.insert(place, texel(kind, (x, y)));
                    (x, y) = ((y + trip) & 31, (x + trip) & 31);
                }
            }
            words.into_values().collect()
        };
        let output = gpu.words(&vec![OLD; expected.len()])?;
        let of = gpu.words(&[side, kind])?;
        let bound = Bound {
            buffers: &[(0, &output), (1, &of)],
            ..Bound::default()
        };
        let threads = MtlSize::new(u64::from(side), u64::from(side), 1);
        gpu.run_kernel(kernel, &bound, (threads, MtlSize::new(16, 16, 1)))?;
        let got = gpu.read(&output, expected.len());
        reads.push(stored(way, expected, got));
    }
    Ok(reads)
}

/// What the line says of `got`, words that held [`OLD`] before a kernel was to store `expected`
/// there: a word that still holds it was not written, which is another fault than a wrong one.
fn stored(way: &str, expected: Vec<u32>, got: Vec<u32>) -> Read {
    let wrong = || {
        (0..)
            .zip(expected.iter().zip(&got))
            .filter(|(_, (e, g))| e != g)
    };
    let unwritten = || wrong().filter(|&(_, (_, &got))| got == OLD);
    let first: Option<(usize, _)> = unwritten().next();
    let Some((first, _)) = first else {
        return Read::new(way, expected, got);
    };
    let count = unwritten().count();
    let mut said = format!(
        "{count} of {} words not written, first at {first}",
        expected.len()
    );
    let others = wrong().count() - count;
    if others != 0 {
        let _ = write!(said, ", and {others} wrong");
    }
    Read::none(way, NoWords::Wrong(said))
}

/// `a * b + c` of 8 by 8 matrices of small whole numbers, by SIMD-group matrices.
fn matrices(gpu: &Gpu) -> Answer {
    const SIDE: usize = 8;
    let of = |seed: u32| -> Vec<u32> {
        (0u32..)
            .take(SIDE * SIDE)
            .map(|i| (i.wrapping_mul(seed) + seed) % 17)
            .collect()
    };
    let floats = |of: &[u32]| -> Result<Vec<u32>, NoWords> {
        let float = |&n: &u32| u16::try_from(n).map(|n| f32::from(n).to_bits());
        (of.iter().map(float))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string().into())
    };
    let (a, b, c) = (of(3), of(5), of(7));
    let at =
        |m: &[u32], row: usize, column: usize| m.get(row * SIDE + column).copied().unwrap_or(0);
    let mut expected = Vec::new();
    for product in [true, false] {
        for row in 0..SIDE {
            for column in 0..SIDE {
                let sum: u32 = if product {
                    (0..SIDE).map(|k| at(&a, row, k) * at(&b, k, column)).sum()
                } else {
                    2 * at(&a, row, column)
                };
                expected.push(sum + at(&c, row, column));
            }
        }
    }
    let expected = floats(&expected)?;
    let (a, b, c) = (
        gpu.words(&floats(&a)?)?,
        gpu.words(&floats(&b)?)?,
        gpu.words(&floats(&c)?)?,
    );
    let output = gpu.words(&vec![OLD; expected.len()])?;
    let bound = Bound {
        buffers: &[(0, &a), (1, &b), (2, &c), (3, &output)],
        ..Bound::default()
    };
    gpu.run_kernel("simdgroup_matrices", &bound, (row(64), row(64)))?;
    let got = gpu.read(&output, expected.len());
    Ok(vec![Read::new("", expected, got)])
}

#[cfg(test)]
mod tests {
    use super::super::verdict;
    use super::*;

    /// A word the kernel never wrote is told from one it wrote wrong.
    #[test]
    fn a_store_that_was_lost_is_told_from_a_wrong_one() {
        let said = |got: [u32; 4]| verdict(&[stored("a", vec![1, 2, 3, 4], got.to_vec())]);
        assert_eq!(said([1, 2, 3, 4]), "right");
        assert_eq!(
            said([1, OLD, OLD, 4]),
            "wrong: a: 2 of 4 words not written, first at 1"
        );
        assert_eq!(
            said([1, 7, OLD, 4]),
            "wrong: a: 1 of 4 words not written, first at 2, and 1 wrong"
        );
        assert!(said([1, 7, 3, 4]).starts_with("wrong: a: 1 of 4 words, first at 1: "));
    }
}
