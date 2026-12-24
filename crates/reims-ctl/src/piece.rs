//! A piece of an earlier picture found again on a display, wherever it is by now: `reims-ctl find`
//! and the MCP server's tool of that name ([`crate::mcp`]).
//!
//! It is a search for pixels, not for words. macOS draws a button or an icon the same wherever it
//! is, to the pixel, but for what shines through it, so a place shows the piece where nearly all
//! its pixels are nearly the same. Most pixels of a button are its ground, which another button
//! has too, so the pixels that stand out from the ground, its label's, are counted by themselves.

use crate::screen::{Area, LOOK, Picture, rest};
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

/// How far each channel of a pixel may be off and still be the same.
const NEAR: u8 = 16;
/// One pixel in this many may be another.
const OFF: usize = 20;
/// The fewest pixels that stand out from a piece's ground.
const FEWEST: usize = 16;
/// The pixels of either kind looked at first, and one of how many of them may be another: a place
/// that shows something else is left after a few.
const FIRST: usize = 16;
const FIRST_OFF: usize = 5;
/// The most places given.
const MOST: usize = 10;

type Rgb = [u8; 3];

/// A piece of a picture.
pub struct Piece {
    size: (u32, u32),
    /// Where it was on its display.
    at: (u32, u32),
    /// Its pixels that stand out from its ground, the commonest colour, and those that don't.
    out: Vec<(u32, u32, Rgb)>,
    ground: Vec<(u32, u32, Rgb)>,
}

fn same(a: Rgb, b: Rgb) -> bool {
    (a.iter().zip(b)).all(|(a, b)| a.abs_diff(b) <= NEAR)
}

impl Piece {
    /// The part `a` of the display that `p`, taken at the display's own pixels, shows.
    pub fn of(p: &Picture, a: Area) -> Result<Piece> {
        let rgb = p.rgb.as_chunks::<3>().0;
        let from = (a.x - p.area.x, a.y - p.area.y);
        let at = |x: u32, y: u32| rgb[((from.1 + y) * p.w + from.0 + x) as usize];
        let all = || (0..a.h).flat_map(|y| (0..a.w).map(move |x| (x, y)));
        let mut counts: HashMap<Rgb, usize> = HashMap::new();
        for (x, y) in all() {
            *counts.entry(at(x, y)).or_default() += 1;
        }
        // Of two as common the same one each time.
        let ground = (counts.into_iter()).max_by_key(|&(colour, n)| (n, colour));
        let ground = ground.context("an empty piece")?.0;
        let pixels = all().map(|(x, y)| (x, y, at(x, y)));
        let (ground, out): (Vec<_>, Vec<_>) = pixels.partition(|p| same(p.2, ground));
        if out.len() < FEWEST {
            bail!(
                "that piece is all of one colour, as much else on a screen is: take one with a \
                 word or a picture on it"
            );
        }
        Ok(Piece {
            size: (a.w, a.h),
            at: (a.x, a.y),
            out,
            ground,
        })
    }

    /// The piece a PNG file holds.
    pub fn read(file: &Path) -> Result<Piece> {
        let shown = crate::paths::tilde(file);
        let data = std::fs::read(file).with_context(|| format!("read {shown}"))?;
        let p = opened(&data).with_context(|| format!("{shown} is no PNG picture of colours"))?;
        Piece::of(&p, p.area)
    }

    /// Where on the display `p` shows, the whole of it, the piece is: the places most like it
    /// first, and of those the nearest to where it was. No two overlap.
    pub fn places(&self, p: &Picture) -> Vec<Area> {
        let (w, h) = self.size;
        if w > p.w || h > p.h {
            return Vec::new();
        }
        let rgb = p.rgb.as_chunks::<3>().0;
        let on_it = |v: &[(u32, u32, Rgb)]| -> Vec<(usize, Rgb)> {
            let at = |&(x, y, c): &(u32, u32, Rgb)| ((y * p.w + x) as usize, c);
            v.iter().map(at).collect()
        };
        let (out, ground) = (on_it(&self.out), on_it(&self.ground));
        let spread = |v: &[(usize, Rgb)]| -> Vec<(usize, Rgb)> {
            (0..FIRST.min(v.len()))
                .map(|i| v[i * v.len() / FIRST.min(v.len())])
                .collect()
        };
        // In turn, as a screen is mostly ground and a picture on it mostly not.
        let (a, b) = (spread(&out), spread(&ground));
        let first: Vec<_> = (0..FIRST)
            .flat_map(|i| [a.get(i), b.get(i)])
            .flatten()
            .copied()
            .collect();
        // How many of `v` are others at `at`, or none where that is more than `most`.
        let off = |v: &[(usize, Rgb)], at: usize, most: usize| -> Option<usize> {
            let mut off = 0;
            for &(i, colour) in v {
                if !same(rgb[at + i], colour) {
                    off += 1;
                    if off > most {
                        return None;
                    }
                }
            }
            Some(off)
        };
        let mut found = Vec::new();
        for y in 0..=p.h - h {
            for x in 0..=p.w - w {
                let at = (y * p.w + x) as usize;
                if off(&first, at, first.len() / FIRST_OFF).is_none() {
                    continue;
                }
                let of = |v: &[(usize, Rgb)]| off(v, at, v.len() / OFF);
                if let (Some(a), Some(b)) = (of(&out), of(&ground)) {
                    let (x, y) = (p.area.x + x, p.area.y + y);
                    let away = |a: u32, b: u32| u64::from(a.abs_diff(b)).pow(2);
                    let far = away(x, self.at.0) + away(y, self.at.1);
                    found.push((a + b, far, Area { x, y, w, h }));
                }
            }
        }
        found.sort_by_key(|&(off, far, _)| (off, far));
        let mut places: Vec<Area> = Vec::new();
        for (_, _, a) in found {
            let apart = |b: &Area| a.x.abs_diff(b.x) >= w || a.y.abs_diff(b.y) >= h;
            if places.iter().all(apart) {
                places.push(a);
                if places.len() == MOST {
                    break;
                }
            }
        }
        places
    }
}

/// The picture in the PNG `data`, its transparency left out.
fn opened(data: &[u8]) -> Result<Picture> {
    let mut png = png::Decoder::new(std::io::Cursor::new(data));
    png.set_transformations(png::Transformations::normalize_to_color8());
    let mut png = png.read_info()?;
    let mut rgb = vec![0; png.output_buffer_size().context("it is too large")?];
    let info = png.next_frame(&mut rgb)?;
    rgb.truncate(info.buffer_size());
    match info.color_type {
        png::ColorType::Rgb => {}
        png::ColorType::Rgba => {
            let pixels = rgb.as_chunks::<4>().0;
            rgb = pixels.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        }
        _ => bail!("it is gray"),
    }
    let (w, h) = (info.width, info.height);
    Ok(Picture {
        w,
        h,
        rgb,
        area: Area { x: 0, y: 0, w, h },
        of: (w, h),
    })
}

/// Looks for `piece` in the pictures `look` takes of a display, for at most `limit`: the last of
/// them, and where in it the piece is, none where it did not come ([`first`]).
pub fn find(
    piece: &Piece,
    limit: Duration,
    cut: &dyn Fn() -> bool,
    look: impl FnMut() -> Result<Picture>,
) -> Result<(Picture, Vec<Area>)> {
    let sought = [Sought { piece, gone: false }];
    let (now, came) = first(&sought, limit, cut, look)?;
    Ok((now, came.map_or_else(Vec::new, |(_, places)| places)))
}

/// A piece a display is watched for: until it is there, or until it is `gone`.
pub struct Sought<'a> {
    pub piece: &'a Piece,
    pub gone: bool,
}

/// Which of the pieces sought came true, and its places, or none.
pub type Came = Option<(usize, Vec<Area>)>;

/// Watches the pictures `look` takes of a display, for at most `limit`, for the first of `sought`
/// to come true: the last picture, and which it is with the piece's places in it. Each has to be
/// so in two pictures, a piece in the same places, so that one that moves has stopped; at the
/// limit in one. An error where `cut` ends it.
pub fn first(
    sought: &[Sought],
    limit: Duration,
    cut: &dyn Fn() -> bool,
    mut look: impl FnMut() -> Result<Picture>,
) -> Result<(Picture, Came)> {
    let began = Instant::now();
    let mut last = vec![None; sought.len()];
    loop {
        let now = look()?;
        let over = began.elapsed() >= limit;
        for (i, (s, last)) in sought.iter().zip(&mut last).enumerate() {
            let places = s.piece.places(&now);
            if places.is_empty() == s.gone && (over || last.as_ref() == Some(&places)) {
                return Ok((now, Some((i, places))));
            }
            *last = Some(places);
        }
        if over {
            return Ok((now, None));
        }
        rest(LOOK, cut)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A display of `size`, 200 all over but for the buttons at `buttons`: 40x20 of a ground of
    /// 90, and a label of 8x4 blocks as the digit's bits say.
    fn display(size: (u32, u32), buttons: &[(u32, u32, u8)]) -> Picture {
        let (w, h) = size;
        let mut rgb = vec![200; (w * h * 3) as usize];
        for &(left, top, label) in buttons {
            for (x, y) in (0..20).flat_map(|y| (0..40).map(move |x| (x, y))) {
                let ink = (4..36).contains(&x)
                    && (6..14).contains(&y)
                    && label >> ((x - 4) / 8 + (y - 6) / 4 * 4) & 1 != 0;
                let at = (((top + y) * w + left + x) * 3) as usize;
                rgb[at..at + 3].fill(if ink { 250 } else { 90 });
            }
        }
        Picture {
            w,
            h,
            rgb,
            area: Area { x: 0, y: 0, w, h },
            of: size,
        }
    }

    fn button(x: u32, y: u32) -> Area {
        Area { x, y, w: 40, h: 20 }
    }

    /// A button is found where it moved to, and not where another stands whose label alone is
    /// another; of several the nearest comes first, and one a little off after those that are not.
    #[test]
    fn a_piece_is_found_where_it_is_now() {
        let size = (300, 200);
        let was = display(size, &[(10, 20, 0b1010_0101), (60, 20, 0b0110_1001)]);
        let piece = Piece::of(&was, button(10, 20)).unwrap();
        assert_eq!(piece.places(&was), [button(10, 20)]);
        let moved = [(200, 141, 0b1010_0101), (13, 20, 0b0110_1001)];
        assert_eq!(piece.places(&display(size, &moved)), [button(200, 141)]);
        assert!(piece.places(&display(size, &moved[1..])).is_empty());
        assert!(piece.places(&display((30, 30), &[])).is_empty());
        let near = (30, 40, 0b1010_0101);
        let mut two = display(size, &[moved[0], near]);
        let both = [button(30, 40), button(200, 141)];
        assert_eq!(piece.places(&two), both);
        // A corner of the nearer one under something else, and all of it a little darker.
        for y in 40..60 {
            let row = ((y * size.0 + 30) * 3) as usize;
            for v in &mut two.rgb[row..row + 120] {
                *v -= 9;
            }
        }
        let corner = ((40 * size.0 + 30) * 3) as usize;
        two.rgb[corner..corner + 3 * 6].fill(0);
        assert_eq!(piece.places(&two), [both[1], both[0]]);
    }

    /// A piece of one colour is refused, as it is everywhere.
    #[test]
    fn a_piece_without_anything_on_it_is_refused() {
        let d = display((300, 200), &[(10, 20, 0)]);
        let e = Piece::of(&d, button(10, 20)).err().unwrap().to_string();
        assert!(e.starts_with("that piece is all of one colour"), "{e}");
    }

    /// A piece comes back out of the PNG a screenshot of its area is, and a file that is none is
    /// named.
    #[test]
    fn a_piece_is_read_from_its_png() {
        let dir = crate::testenv::SocketDir::new("piece-png");
        let file = dir.0.join("button.png");
        let was = display((300, 200), &[(10, 20, 0b1010_0101)]);
        let row = |y: u32| {
            let at = ((y * was.w + 10) * 3) as usize;
            &was.rgb[at..at + 120]
        };
        let rgb: Vec<u8> = (20..40).flat_map(row).copied().collect();
        std::fs::write(&file, crate::view::encode::png(&rgb, 40, 20).unwrap()).unwrap();
        let piece = Piece::read(&file).unwrap();
        assert_eq!(piece.places(&was), [button(10, 20)]);
        std::fs::write(&file, "a text").unwrap();
        let e = Piece::read(&file).err().unwrap().to_string();
        assert!(
            e.ends_with("button.png is no PNG picture of colours"),
            "{e}"
        );
    }

    /// A piece that comes is waited for until it stands, one that is there is found in two looks,
    /// and one that never comes ends the wait at its limit.
    #[test]
    fn a_piece_is_waited_for_until_it_stands() {
        let size = (300, 200);
        let there = |y: u32| display(size, &[(10, y, 0b1010_0101)]);
        let piece = Piece::of(&there(20), button(10, 20)).unwrap();
        let run = |seconds: u64, shown: &dyn Fn(u32) -> Picture| {
            let n = std::cell::Cell::new(0);
            let look = || {
                n.set(n.get() + 1);
                Ok(shown(n.get()))
            };
            let found = find(&piece, Duration::from_secs(seconds), &|| false, look).unwrap();
            (found.1, n.get())
        };
        let slides = |n: u32| match n {
            1 => display(size, &[]),
            2 | 3 => there(40 * n),
            _ => there(150),
        };
        assert_eq!(run(60, &slides), (vec![button(10, 150)], 5));
        assert_eq!(run(60, &|_| there(20)), (vec![button(10, 20)], 2));
        assert_eq!(run(0, &|_| there(20)), (vec![button(10, 20)], 1));
        let (none, looks) = run(1, &|_| display(size, &[]));
        assert!(none.is_empty() && looks > 1);
        let look = || Ok(display(size, &[]));
        let e = find(&piece, LOOK, &|| true, look).unwrap_err();
        assert_eq!(e.to_string(), "cancelled");
    }

    /// Of several pieces watched for the first that comes ends the wait, or the first that goes
    /// where that is what is waited for: gone from two pictures, not from one alone.
    #[test]
    fn the_first_of_several_pieces_ends_the_wait() {
        let size = (300, 200);
        let (bar, done) = ((10, 20, 0b1010_0101), (60, 20, 0b0110_1001));
        let both = display(size, &[bar, done]);
        let bar_piece = Piece::of(&both, button(10, 20)).unwrap();
        let done_piece = Piece::of(&both, button(60, 20)).unwrap();
        let run = |bar_gone: bool, shown: &dyn Fn(u32) -> Picture| {
            let piece = |piece, gone| Sought { piece, gone };
            let sought = [piece(&done_piece, false), piece(&bar_piece, bar_gone)];
            let mut n = 0;
            let look = || {
                n += 1;
                Ok(shown(n))
            };
            let limit = Duration::from_secs(if bar_gone { 60 } else { 0 });
            first(&sought, limit, &|| false, look).unwrap().1
        };
        let comes = |n: u32| match n {
            1 => display(size, &[bar]),
            _ => display(size, &[bar, done]),
        };
        assert_eq!(run(true, &comes), Some((0, vec![button(60, 20)])));
        let goes = |n: u32| match n {
            2 | 4.. => display(size, &[]),
            _ => display(size, &[bar]),
        };
        assert_eq!(run(true, &goes), Some((1, vec![])));
        assert_eq!(run(false, &|_| display(size, &[])), None);
    }
}
