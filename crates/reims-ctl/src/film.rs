//! A recording of a display's picture: an animated PNG, which browsers and most picture viewers
//! play. `reims-ctl record` and the MCP server's `record` and `do` ([`crate::mcp`]) make one.
//!
//! It holds the first picture whole, and of each later one that differs the part that changed,
//! for the time it stood: a still display costs nothing. It has no sound and no mouse pointer.
//!
//! Each part is encoded as a PNG of its own ([`encode::png`]), whose compressed pixels go into the
//! file under the chunks an animation has. How many there are stands at the file's start, and is
//! written there once they all are, so a recording cut off by a crash shows its first picture.

use crate::screen::{self, Cut, Picture};
use crate::view::encode;
use crate::vm::Vm;
use anyhow::{Context, Result, bail};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

/// The longest recording, and the largest file one makes.
pub const LONGEST: Duration = Duration::from_secs(60);
const MOST_BYTES: u64 = 200 << 20;
/// The most pictures a second, and how many where the user does not say.
pub const MOST_FPS: u32 = 10;
pub const FPS: u32 = 5;
/// How wide a recording is where the user does not say.
pub const WIDTH: u32 = 1024;

/// A PNG's first 8 bytes.
const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

/// What a recording came to.
#[derive(Debug)]
pub struct Film {
    pub size: (u32, u32),
    pub pictures: u32,
    pub time: Duration,
    pub bytes: u64,
    /// Why it is shorter than asked.
    pub short: Option<String>,
}

impl std::fmt::Display for Film {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let ((w, h), time) = (self.size, self.time.as_secs_f64());
        let (n, kib) = (self.pictures, self.bytes.div_ceil(1024));
        write!(f, "{time:.1} s, {w}x{h}, {n} different pictures, {kib} KiB")?;
        match &self.short {
            Some(why) => write!(f, "; it ends early: {why}"),
            None => Ok(()),
        }
    }
}

/// A part of a picture and its pixels, which stands from `since` on.
struct Part {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rgb: Vec<u8>,
    since: Instant,
}

/// How a display is recorded.
#[derive(Clone, Copy, Debug)]
pub struct How {
    pub display: u32,
    pub time: Duration,
    pub fps: u32,
    /// The most pixels across.
    pub width: u32,
}

/// Records `vm`'s display into the empty file `out`, until its time is over or `cut`, with its
/// frames by way of the file `ppm`.
pub fn of(
    vm: &Vm,
    how: How,
    out: &mut std::fs::File,
    cut: &dyn Fn() -> bool,
    ppm: &Path,
) -> Result<Film> {
    let whole = Cut {
        area: None,
        max: (Some(how.width), None),
    };
    let look = || screen::picture_by(vm, how.display, &whole, ppm);
    record(out, how.time, how.fps, cut, look)
}

/// Writes a recording of the pictures `look` takes, `fps` a second, to `out`, an empty file, for
/// `time` or until `cut`. A picture that can't be taken, or of another size, ends it with those
/// before; an error where there is none.
pub fn record(
    out: &mut (impl Write + Seek),
    time: Duration,
    fps: u32,
    cut: &dyn Fn() -> bool,
    mut look: impl FnMut() -> Result<Picture>,
) -> Result<Film> {
    let mut last = look()?;
    let began = Instant::now();
    let mut writer = Writer::begin(out, &last)?;
    let mut standing = Part {
        x: 0,
        y: 0,
        w: last.w,
        h: last.h,
        rgb: last.rgb.clone(),
        since: began,
    };
    let mut short = None;
    let every = Duration::from_secs(1) / fps;
    let mut next = began;
    while began.elapsed() < time && !cut() {
        // A look that took longer than its turn is not made up for.
        next = (next + every).max(Instant::now());
        while Instant::now() < next && !cut() {
            let left = next.saturating_duration_since(Instant::now());
            std::thread::sleep(left.min(Duration::from_millis(50)));
        }
        let now = match look() {
            Ok(p) if (p.w, p.h) == (last.w, last.h) => p,
            Ok(_) => {
                short = Some("the display changed its size".into());
                break;
            }
            Err(e) => {
                short = Some(format!("{e:#}"));
                break;
            }
        };
        let Some(part) = changed(&last, &now) else {
            continue;
        };
        writer.part(&standing, part.since)?;
        (standing, last) = (part, now);
        if writer.bytes > MOST_BYTES {
            short = Some(format!("it reached {} MiB", MOST_BYTES >> 20));
            break;
        }
    }
    // The last picture stands for one turn at least, or it would not be seen.
    let end = Instant::now().max(standing.since + every);
    writer.part(&standing, end)?;
    let (pictures, bytes) = writer.end()?;
    Ok(Film {
        size: (last.w, last.h),
        pictures,
        time: end - began,
        bytes,
        short,
    })
}

/// The smallest part of `b` that holds each pixel in which it differs from `a`, a picture of its
/// size, or `None` where none does.
fn changed(a: &Picture, b: &Picture) -> Option<Part> {
    let width = b.w as usize * 3;
    let rows = || a.rgb.chunks_exact(width).zip(b.rgb.chunks_exact(width));
    let top = rows().position(|(a, b)| a != b)?;
    let bottom = rows().rposition(|(a, b)| a != b)?;
    let (mut left, mut right) = (width, 0);
    for (a, b) in rows().take(bottom + 1).skip(top).filter(|(a, b)| a != b) {
        let differ = |i: &usize| a[*i] != b[*i];
        left = left.min((0..width).find(differ).unwrap_or(width));
        right = right.max((0..width).rfind(differ).unwrap_or(0));
    }
    let (left, right) = (left / 3, right / 3);
    let row = |y: usize| &b.rgb[y * width + left * 3..y * width + (right + 1) * 3];
    Some(Part {
        x: left as u32,
        y: top as u32,
        w: (right + 1 - left) as u32,
        h: (bottom + 1 - top) as u32,
        rgb: (top..=bottom).flat_map(row).copied().collect(),
        since: Instant::now(),
    })
}

/// An animated PNG as it is written.
struct Writer<'a, W> {
    out: &'a mut W,
    bytes: u64,
    /// Where the chunk that says how many pictures there are begins.
    count_at: u64,
    pictures: u32,
    /// The number the next of an animation's chunks takes.
    sequence: u32,
}

impl<'a, W: Write + Seek> Writer<'a, W> {
    fn begin(out: &'a mut W, first: &Picture) -> Result<Self> {
        let mut w = Writer {
            out,
            bytes: 0,
            count_at: 0,
            pictures: 0,
            sequence: 0,
        };
        w.write(SIGNATURE)?;
        let png = first.png()?;
        let (_, header) = chunks(&png)
            .find(|(name, _)| name == b"IHDR")
            .context("no header")?;
        w.chunk(b"IHDR", &[header])?;
        w.count_at = w.bytes;
        // One picture, until it is known; played over and over.
        w.chunk(b"acTL", &[&1u32.to_be_bytes(), &0u32.to_be_bytes()])?;
        Ok(w)
    }

    fn write(&mut self, b: &[u8]) -> Result<()> {
        self.out.write_all(b).context("write the recording")?;
        self.bytes += b.len() as u64;
        Ok(())
    }

    fn chunk(&mut self, name: &[u8; 4], data: &[&[u8]]) -> Result<()> {
        let chunk = chunk(name, data);
        self.write(&chunk)
    }

    /// The next of its animation's numbers.
    fn next(&mut self) -> [u8; 4] {
        self.sequence += 1;
        (self.sequence - 1).to_be_bytes()
    }

    /// Adds `p`, which stands until `end`.
    fn part(&mut self, p: &Part, end: Instant) -> Result<()> {
        let mut control = self.next().to_vec();
        for n in [p.w, p.h, p.x, p.y] {
            control.extend(n.to_be_bytes());
        }
        let ms = end.saturating_duration_since(p.since).as_millis();
        control.extend(u16::try_from(ms).unwrap_or(u16::MAX).to_be_bytes());
        // Thousandths of a second; left as it is for the next, which goes over it.
        control.extend(1000u16.to_be_bytes());
        control.extend([0, 0]);
        self.chunk(b"fcTL", &[&control])?;
        let png = encode::png(&p.rgb, p.w, p.h)?;
        for (_, data) in chunks(&png).filter(|(name, _)| name == b"IDAT") {
            // The first picture is also what a program that plays no animation shows.
            if self.pictures == 0 {
                self.chunk(b"IDAT", &[data])?;
            } else {
                let n = self.next();
                self.chunk(b"fdAT", &[&n, data])?;
            }
        }
        self.pictures += 1;
        Ok(())
    }

    /// Ends the file: how many pictures it has, and its bytes.
    fn end(mut self) -> Result<(u32, u64)> {
        self.chunk(b"IEND", &[])?;
        let count = chunk(
            b"acTL",
            &[&self.pictures.to_be_bytes(), &0u32.to_be_bytes()],
        );
        let written = self
            .out
            .seek(SeekFrom::Start(self.count_at))
            .and_then(|_| self.out.write_all(&count))
            .and_then(|()| self.out.flush());
        written.context("write the recording")?;
        if self.pictures == 0 {
            bail!("no picture was recorded");
        }
        Ok((self.pictures, self.bytes))
    }
}

/// The chunk `name` of `data`'s pieces, as a PNG has it.
fn chunk(name: &[u8; 4], data: &[&[u8]]) -> Vec<u8> {
    let len: usize = data.iter().map(|d| d.len()).sum();
    let mut c = Vec::with_capacity(len + 12);
    c.extend((len as u32).to_be_bytes());
    c.extend(name);
    for d in data {
        c.extend(*d);
    }
    let crc = crc32fast::hash(&c[4..]);
    c.extend(crc.to_be_bytes());
    c
}

/// The chunks of `png`, one of ours: their names and data.
fn chunks(png: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    let mut rest = &png[SIGNATURE.len()..];
    std::iter::from_fn(move || {
        let (len, after) = rest.split_first_chunk::<4>()?;
        let (name, after) = after.split_at_checked(4)?;
        let (data, after) = after.split_at_checked(u32::from_be_bytes(*len) as usize)?;
        // Its checksum.
        rest = after.get(4..)?;
        Some((name, data))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screen::Area;
    use std::io::Cursor;

    /// A picture of 8x4 pixels, black but for those of `lit`.
    fn picture(lit: &[(u32, u32)]) -> Picture {
        let (w, h) = (8, 4);
        let mut rgb = vec![0; (w * h * 3) as usize];
        for (x, y) in lit {
            rgb[((y * w + x) * 3) as usize] = 200;
        }
        let area = Area { x: 0, y: 0, w, h };
        Picture {
            w,
            h,
            rgb,
            area,
            of: (w, h),
        }
    }

    /// The recording of what `shown` gives at each look, for `ms`.
    fn film(ms: u64, shown: &dyn Fn(u32) -> Result<Picture>) -> (Film, Vec<u8>) {
        let mut file = Cursor::new(Vec::new());
        let mut n = 0;
        let look = || {
            n += 1;
            shown(n)
        };
        let time = Duration::from_millis(ms);
        let film = record(&mut file, time, 10, &|| false, look).unwrap();
        assert_eq!(film.bytes, file.get_ref().len() as u64);
        (film, file.into_inner())
    }

    /// Another program's reader finds each different picture, the part of it that changed, and
    /// how long it stood; a picture like the one before is no new one.
    #[test]
    fn a_recording_plays_the_pictures_that_differ() {
        let (f, png) = film(650, &|n| {
            Ok(picture(match n {
                1 | 2 => &[],
                3 | 4 => &[(2, 1), (5, 2)],
                _ => &[(5, 2)],
            }))
        });
        assert_eq!((f.pictures, f.size), (3, (8, 4)));
        assert!(f.short.is_none(), "{f}");
        let mut r = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
        assert_eq!(r.info().animation_control().unwrap().num_frames, 3);
        let mut seen = Vec::new();
        let mut px = vec![0; r.output_buffer_size().unwrap()];
        for _ in 0..3 {
            let size = r.next_frame(&mut px).unwrap().buffer_size();
            let c = *r.info().frame_control().unwrap();
            assert_eq!(c.delay_den, 1000);
            seen.push((
                (c.x_offset, c.y_offset, c.width, c.height),
                c.delay_num,
                px[..size].iter().step_by(3).copied().collect::<Vec<u8>>(),
            ));
        }
        assert_eq!(seen[0].0, (0, 0, 8, 4));
        assert!(seen[0].1 >= 190, "{seen:?}");
        assert_eq!(seen[1].0, (2, 1, 4, 2));
        assert_eq!(seen[1].2, [200, 0, 0, 0, 0, 0, 0, 200]);
        assert_eq!((seen[2].0, &seen[2].2[..]), ((2, 1, 1, 1), &[0][..]));
    }

    /// What ends a recording early leaves a whole one of what came before, and says why.
    #[test]
    fn a_recording_cut_short_is_whole() {
        for (n, words) in [(1, "stopped"), (2, "changed its size")] {
            let (f, png) = film(2000, &|at| match at {
                1 | 2 => Ok(picture(&[(at, 0)])),
                _ if n == 1 => bail!("the VM stopped"),
                _ => Ok(Picture {
                    w: 4,
                    h: 8,
                    ..picture(&[])
                }),
            });
            assert_eq!(f.pictures, 2);
            assert!(f.to_string().contains(words), "{f}");
            let r = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
            assert_eq!(r.info().animation_control().unwrap().num_frames, 2);
        }
        let mut file = Cursor::new(Vec::new());
        let none = || bail!("not running");
        let e = record(&mut file, LONGEST, 1, &|| false, none).unwrap_err();
        assert_eq!(e.to_string(), "not running");
        assert!(file.get_ref().is_empty());
    }
}
