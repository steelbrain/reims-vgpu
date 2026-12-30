//! Whether the driver decodes HEVC Main 10 right at every size
//! ([`Display::decodes_main10_at_every_size`]), learned by a check of ours on the driver itself.
//!
//! radeonsi's decoder on UVD, which decodes Main 10 on the Radeons from Polaris to Vega, decodes
//! a picture predicted from another with nearly every chroma sample wrong where the stream's width
//! and height, each rounded up to a multiple of 16, are both odd multiples of 16, as 426x240,
//! 720x400 and 1296x720 are. The luma is right, a key picture is right, and the driver reports
//! success. **Measured** on a Radeon RX 550 (polaris12, Mesa 26.3.2), where ffmpeg's decode over
//! VA-API has the same wrong bytes: 42 sizes with an even side decoded right, 1280x720 and
//! 1920x1080 among them, and every size tried at 8 bits (docs/video/bugs.md, U45).
//!
//! No other size of the decoder's context mends it for every stream, so a stream of such a size is
//! refused ([`super::hevc`]'s `select_profile`), and a caller that asks first declines it, for the
//! guest to decode in its own software.
//!
//! **The check** decodes the first two pictures of a stream of ours whose samples are known
//! ([`crate::known_streams`]), 240x136, 15 by 9 blocks of 16: a key picture and one predicted from
//! it. It runs once for a display ([`super::learned::Learned`]), where no earlier start's answer is
//! kept ([`super::kept_answers`]), and goes by what the driver decodes, not by its name. A check that saw fewer than both pictures answers nothing.
//!
//! On Windows it holds the process's turn at the driver throughout (`crate::driver_order`), so that
//! no trial and no other display's end runs beside it. Where the turn is not had, as a trial hangs
//! in the driver, the check does not run and the sizes it is for are declined.
//!
//! The device asks as it is made, for the video caps the guest reads: on QEMU's main thread, after
//! the display's import check and before the guest starts, so only the VM's start waits for it.

use super::HevcDecoder;
use super::display::{Display, Error};
use super::frame::{Frame, PlaneRows};
use super::kept_answers::Answer;
use super::learned::Learned;
use super::surface::to_usize;
use super::target::TargetFormat;
use super::target_check::write_samples;
use crate::known_streams as streams;

/// The check's picture: both sides odd multiples of 16, the height rounded up to one.
const SIZE: (u32, u32) = (240, 136);

/// How many pictures the check compares: the key picture, and the one predicted from it.
const PICTURES: usize = 2;

/// What the driver decodes of HEVC Main 10.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Main10 {
    /// Pictures of every size.
    EverySize,
    /// Those of a size with an even side ([`both_odd`]).
    WithAnEvenSide,
}

impl Answer for Main10 {
    const CHECK: &'static str = "hevc-main10";
    const ANSWERS: &'static [(&'static str, Self)] = &[
        ("every-size", Self::EverySize),
        ("with-an-even-side", Self::WithAnEvenSide),
    ];
}

/// The display's answer.
pub(crate) type LearnedMain10 = Learned<Main10>;

/// Whether both sides of a picture, each rounded up to a multiple of 16, are odd multiples of it.
fn both_odd((width, height): (u32, u32)) -> bool {
    [width, height]
        .iter()
        .all(|side| side.div_ceil(16) % 2 == 1)
}

impl Display {
    /// Whether the driver decodes HEVC Main 10 right at every size (module docs), checked now
    /// where nothing asked yet. True where the check did not run to its end, and false where it
    /// had no turn at the driver.
    pub fn decodes_main10_at_every_size(&self) -> bool {
        let mut had = true;
        let known = self.main10().or_check(|| {
            self.kept_or(|| {
                let turn = self.turn("the check of HEVC Main 10");
                had = turn.is_ok();
                turn.is_ok().then(|| learn(self)).flatten()
            })
        });
        had && known != Some(Main10::WithAnEvenSide)
    }

    /// Why the driver decodes no HEVC Main 10 stream of `size`, its coded one, right; `None` where
    /// it does (module docs).
    pub fn declines_main10(&self, size: (u32, u32)) -> Option<String> {
        (both_odd(size) && !self.decodes_main10_at_every_size()).then(|| {
            format!(
                "the driver decodes HEVC Main 10 with wrong colours where both sides, rounded up \
                 to 16, are odd multiples of 16, as {}x{} is",
                size.0, size.1
            )
        })
    }
}

/// The check, run now and logged; `None` where it did not run to its end.
fn learn(display: &Display) -> Option<Main10> {
    let clock = display.runtime();
    let from = clock.now();
    let answer = check(display);
    let took = clock.elapsed_since(from).as_secs_f64() * 1e3;
    let node = display.path();
    match answer {
        Ok(None) => {
            log::info!(
                "VA-API at {node}: the driver decodes HEVC Main 10 right, as checked in \
                 {took:.1} ms"
            );
            Some(Main10::EverySize)
        }
        Ok(Some(wrong)) => {
            log::warn!(
                "VA-API at {node}: the driver decodes HEVC Main 10 wrong at {}x{} ({wrong}), as \
                 checked in {took:.1} ms: a stream whose sides are both odd multiples of 16, as \
                 720x400, is left to the guest's software decoder",
                SIZE.0,
                SIZE.1
            );
            Some(Main10::WithAnEvenSide)
        }
        // Not kept: the next ask checks again.
        Err(why) => {
            log::info!("VA-API at {node}: the check of HEVC Main 10 did not run to its end: {why}");
            None
        }
    }
}

/// The first sample of the check's pictures that `display`'s driver decodes wrong, with its
/// picture; `None` where all are right.
fn check(display: &Display) -> Result<Option<String>, Error> {
    let stream = streams::hevc(SIZE.0, SIZE.1, 10);
    let mut decoder = HevcDecoder::unchecked(display);
    let mut frames = Vec::new();
    for (id, unit) in (0..).zip(stream.units.iter().take(PICTURES)) {
        frames.extend(decoder.decode(unit, id)?);
    }
    frames.extend(decoder.flush()?);
    let found = (frames.iter())
        .map(|frame| Ok((frame.id(), first_wrong(frame, &stream)?)))
        .collect::<Result<Vec<_>, Error>>()?;
    judge(&found)
}

/// The check's answer, from the pictures that came out, each with its first wrong sample: an error
/// where none is wrong and not every one of [`PICTURES`] came out, as that shows nothing.
fn judge(found: &[(u64, Option<String>)]) -> Result<Option<String>, Error> {
    let wrong =
        (found.iter()).find_map(|(id, wrong)| Some(format!("picture {id}, {}", wrong.as_ref()?)));
    if wrong.is_none() && found.len() != PICTURES {
        return Err(Error::Unsupported(format!(
            "{} of its {PICTURES} pictures came out",
            found.len()
        )));
    }
    Ok(wrong)
}

/// The first sample of `frame`, read back by the CPU's copy, that is not `stream`'s.
pub(super) fn first_wrong(
    frame: &Frame,
    stream: &streams::Stream,
) -> Result<Option<String>, Error> {
    let format = if stream.bit_depth > 8 {
        TargetFormat::P010
    } else {
        TargetFormat::Nv12
    };
    let bytes = if stream.bit_depth > 8 { 2 } else { 1 };
    let (row, height) = (to_usize(stream.width) * bytes, to_usize(stream.height));
    let heights = [height, height.div_ceil(2)];
    let [mut luma, mut chroma] = heights.map(|rows| vec![0u8; row * rows]);
    let rows = |bytes, rows| PlaneRows {
        bytes,
        bytes_per_row: row,
        rows,
        row_bytes: row,
    };
    (frame.read_back()?).copy_into(rows(&mut luma, heights[0]), rows(&mut chroma, heights[1]))?;
    for (plane, data) in [(0, &luma), (1, &chroma)] {
        for (y, got) in data.chunks_exact(row).enumerate() {
            let mut expected = vec![0u8; row];
            write_samples(&mut expected, plane, y, stream.bit_depth, format);
            let wrong = (got.iter().zip(&expected)).position(|(got, expected)| got != expected);
            if let Some(x) = wrong {
                return Ok(Some(format!(
                    "{} row {y}, byte {x}: {:#04x}, not {:#04x}",
                    ["luma", "chroma"][plane],
                    got[x],
                    expected[x]
                )));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::super::teardown::display;
    use super::super::{Entrypoint, Profile};
    use super::*;

    /// The sizes the RX 550 decoded wrong at 10 bits, and those it decoded right.
    const WRONG: [(u32, u32); 16] = [
        (130, 240),
        (144, 240),
        (176, 240),
        (208, 240),
        (240, 136),
        (240, 240),
        (240, 426),
        (264, 240),
        (304, 240),
        (336, 240),
        (368, 240),
        (400, 240),
        (426, 240),
        (432, 240),
        (720, 400),
        (1296, 720),
    ];
    const RIGHT: [(u32, u32); 14] = [
        (64, 240),
        (192, 192),
        (240, 160),
        (240, 1080),
        (248, 240),
        (256, 136),
        (320, 180),
        (352, 240),
        (416, 130),
        (416, 240),
        (720, 480),
        (1280, 720),
        (1920, 1080),
        (3840, 2160),
    ];

    /// The rule splits the sizes as the card's decodes did.
    #[test]
    fn both_sides_are_odd_multiples_of_16_at_the_sizes_decoded_wrong() {
        for size in WRONG {
            assert!(both_odd(size), "{size:?}");
        }
        for size in RIGHT {
            assert!(!both_odd(size), "{size:?}");
        }
    }

    /// Every picture of the check compared right is right, one wrong is wrong, and fewer pictures
    /// than it decodes are no answer.
    #[test]
    fn a_check_answers_only_where_every_picture_came_out() {
        let right = |id: u64| (id, None);
        let wrong = (1, Some("chroma row 0".to_owned()));
        assert_eq!(judge(&[right(0), right(1)]).unwrap(), None);
        for found in [vec![right(0), wrong.clone()], vec![wrong]] {
            assert_eq!(
                judge(&found).unwrap().as_deref(),
                Some("picture 1, chroma row 0")
            );
        }
        for found in [vec![], vec![right(0)]] {
            assert!(judge(&found).is_err(), "{} pictures", found.len());
        }
    }

    /// On the driver, each stream of the check's, at 8 and 10 bits and of sizes of every parity,
    /// decodes to its samples or is refused; and it is refused at 10 bits alone, at a size
    /// [`WRONG`] names, where the check found the driver to decode those wrong.
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn hevc_pictures_of_every_parity_of_blocks_decode_right_or_are_refused() {
        let display = display();
        let clock = display.runtime();
        let from = clock.now();
        let every = display.main10().or_check(|| learn(&display));
        let took = clock.elapsed_since(from).as_secs_f64() * 1e3;
        eprintln!("{}: {every:?}, checked in {took:.1} ms", display.path());
        let listed = display.supports(Profile::HEVC_MAIN10, Entrypoint::VLD);
        assert_eq!(every.is_some(), listed, "a check that ran to its end");
        let mut wrong = Vec::new();
        for (depth, profile) in [(8, Profile::HEVC_MAIN), (10, Profile::HEVC_MAIN10)] {
            if !display.supports(profile, Entrypoint::VLD) {
                eprintln!("not run at {depth} bits: the driver lists no decode of {profile:?}");
                continue;
            }
            for size in [
                (240, 136),
                (240, 160),
                (256, 136),
                (256, 160),
                (144, 240),
                (432, 240),
                (720, 400),
                (720, 480),
                (1296, 720),
            ] {
                let name = format!("{size:?} at {depth} bits");
                let stream = streams::hevc(size.0, size.1, depth);
                let mut decoder = HevcDecoder::new_annex_b(&display);
                let declined = depth == 10 && display.declines_main10(size).is_some();
                assert!(!declined || WRONG.contains(&size), "{name}");
                for (n, unit) in (0u64..).zip(&stream.units) {
                    match decoder.decode(unit, n) {
                        Err(e) if declined => {
                            assert!(e.to_string().contains("odd multiples of 16"), "{e}");
                            break;
                        }
                        Err(e) => wrong.push(format!("{name}, picture {n}: {e}")),
                        Ok(_) if declined => wrong.push(format!("{name}, picture {n}: decoded")),
                        Ok(frames) => {
                            for frame in frames {
                                let found = first_wrong(&frame, &stream).expect("a read back");
                                wrong.extend(found.map(|w| format!("{name}, picture {n}: {w}")));
                            }
                        }
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A stream that goes from a size the driver decodes to one it is found to decode wrong is
    /// refused from there, and decodes again from its next change: no wrong picture comes out.
    #[test]
    #[ignore = "needs a VA-API GPU: run on the VA-API host"]
    fn a_stream_that_changes_to_a_size_decoded_wrong_is_refused_from_there() {
        let display = display();
        if !display.supports(Profile::HEVC_MAIN10, Entrypoint::VLD) {
            eprintln!("not run: the driver lists no decode of HEVC Main 10");
            return;
        }
        let mut decoder = HevcDecoder::new_annex_b(&display);
        for size in [(256, 160), (240, 136), (256, 144)] {
            let stream = streams::hevc(size.0, size.1, 10);
            let declined = display.declines_main10(size).is_some();
            for (n, unit) in (0u64..).zip(&stream.units) {
                match decoder.decode(unit, n) {
                    Ok(frames) => {
                        assert!(!declined || frames.is_empty(), "{size:?}, picture {n}");
                        for frame in frames {
                            let found = first_wrong(&frame, &stream).expect("a read back");
                            assert_eq!(found, None, "{size:?}, picture {n}");
                        }
                    }
                    Err(e) => assert!(declined, "{size:?}, picture {n}: {e}"),
                }
            }
        }
    }
}
