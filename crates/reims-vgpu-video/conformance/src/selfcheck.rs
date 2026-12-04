//! A self-checking stream: each picture carries its own frame number and what the rest of it
//! should look like, so that a decode of the stream, or a screen recording of its playback, is
//! judged frame by frame from its pixels alone, with no reference decode. `tools/selfcheck.sh`
//! encodes the pictures [`picture`] draws with ffmpeg's encoders and judges a file's frames, as
//! ffmpeg decodes them, with [`Judge`].
//!
//! **The picture** is a grid of [`COLUMNS`] by [`ROWS`] cells, of any size:
//! - three code bands, at the top (rows 0 and 1), the middle (3 and 4) and the bottom (7 and 8):
//!   each a row of a black and a white reference cell and the frame number's [`BITS`] bits,
//!   most significant first, white for 1, then a row of a white and a black cell and the bits'
//!   complement. Code cells are grey: their chroma is 128;
//! - two rows of flat cells (2 and 5), each cell's luma and chroma levels drawn from its index
//!   and the frame's number over eight ([`content_cell`]), at a phase of its own, so a cell keeps
//!   its levels eight frames and about four of the 32 change each frame: most of a picture is
//!   its references', and a picture built from a wrong or stale reference shows it. A cell's
//!   levels are one of [`CELL_COLOURS`], the combinations of the levels whose colour lies inside
//!   8-bit RGB under both the BT.709 and the BT.601 matrix: a player shows a picture in RGB and a
//!   screen recording takes it back from RGB, and a colour outside would come back clipped, far
//!   from its levels;
//! - a row of stripes (6), [`STRIPES`] across the picture, each of a luma level of its own,
//!   moving a fifteenth of a stripe a frame ([`stripe_at`]), for the encoders' motion vectors.
//!
//! The frame number is the frame's index modulo [`PERIOD`]; the judge unwraps it from frame to
//! frame.
//!
//! **The judge** reads a frame's region the picture lies in: the whole frame for a decoded file,
//! or a region of a recording's frame given by its caller. It takes the reference cells' luma for
//! black and white, reads each band's number where its bits and their complement agree, and
//! checks every flat cell and the stripes against the number's picture. Each frame is called
//! ([`Call`]): its number, and its faults: [`Fault::Green`] (most of it the colour of a picture
//! of zeros: luma, Cb and Cr each under 64, as `rec-judge.py` measures a recording),
//! [`Fault::PartGreen`] (some of it), [`Fault::Unreadable`] (no band reads), [`Fault::Torn`] (the
//! bands disagree, or one does not read), [`Fault::Wrong`] (cells whose levels are not the
//! number's picture's), and, from the frames before it, [`Fault::Repeated`] (a number shown
//! before) and [`Fault::OutOfOrder`] (a number below the last). The numbers no frame showed,
//! between the first a pass through the stream showed (a decode's: 0) and its last (a decode's
//! of a stream of known length: the stream's last), are dropped, counted by their runs
//! ([`Verdict`]). A recording shows each picture as many frames as the screen holds it, so a
//! recording's judge takes a number shown again by the frame before as held, not repeated, and
//! the frames before its first number and after its last as outside the stream; and where the
//! stream's length is known, a recording that goes from its last frames to its first has looped,
//! which starts a pass and is no fault.

/// The grid's columns.
pub const COLUMNS: u32 = 16;
/// The grid's rows.
pub const ROWS: u32 = 9;
/// The bits of the frame number each band carries.
pub const BITS: u32 = 14;
/// The frame numbers: a frame's is its index modulo this.
pub const PERIOD: u64 = 1 << BITS;
/// The stripes across the picture in its stripes row.
pub const STRIPES: u64 = 32;

/// A code cell's black and white luma.
const BLACK: u8 = 16;
const WHITE: u8 = 235;
/// A flat cell's or a stripe's luma levels, 50 apart.
const LUMA_LEVELS: [u8; 4] = [40, 90, 140, 190];
/// A flat cell's chroma levels, 48 apart.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "only the test of `CELL_COLOURS` reads it")
)]
const CHROMA_LEVELS: [u8; 3] = [80, 128, 176];
/// A flat cell's luma, Cb and Cr: every combination of [`LUMA_LEVELS`] and [`CHROMA_LEVELS`]
/// whose colour, at limited range, lies [`RGB_MARGIN`] or more inside 8-bit RGB's 0 to 255 under
/// both the BT.709 and the BT.601 matrix (`tests::cell_colours_are_the_combinations_inside_rgb`
/// keeps the list equal to that set), so that a player that shows the picture in RGB by either
/// matrix, and a recording that takes it back, leave each cell's levels within the judge's slack.
pub const CELL_COLOURS: [(u8, u8, u8); 18] = [
    (40, 128, 128),
    (40, 176, 128),
    (90, 128, 128),
    (90, 128, 176),
    (90, 176, 128),
    (90, 176, 176),
    (140, 80, 80),
    (140, 80, 128),
    (140, 80, 176),
    (140, 128, 80),
    (140, 128, 128),
    (140, 128, 176),
    (140, 176, 80),
    (140, 176, 128),
    (140, 176, 176),
    (190, 80, 128),
    (190, 128, 80),
    (190, 128, 128),
];
/// How far inside 8-bit RGB's 0 to 255 each of [`CELL_COLOURS`] lies: room for a lossy codec's
/// noise before a channel clips.
pub const RGB_MARGIN: f64 = 8.0;
/// How far a cell's luma may lie from its level, on the scale the references set, and its
/// chroma from its level: half the levels' spacing.
const LUMA_SLACK: f64 = 25.0;
const CHROMA_SLACK: f64 = 24.0;
/// The rows of the bands' numbers; each band's complement is the row below.
const BAND_ROWS: [u32; 3] = [0, 3, 7];
/// The rows of flat cells.
const CONTENT_ROWS: [u32; 2] = [2, 5];
/// The row of stripes.
const STRIPES_ROW: u32 = 6;
/// The frames a flat cell keeps its levels.
const CELL_EPOCH: u64 = 8;
/// A stripe's moves a frame: a fifteenth of its width.
const STRIPE_STEPS: u64 = 15;
/// The share of a frame's samples of zeros' colour that makes it green, and part green.
const GREEN_SHARE: f64 = 0.5;
const PART_GREEN_SHARE: f64 = 0.005;

/// A picture in three planes, 4:2:0, 8 bits: `yuv420p`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Its width, even.
    pub width: u32,
    /// Its height, even.
    pub height: u32,
    /// Luma, `width` by `height`.
    pub y: Vec<u8>,
    /// Cb, half each way.
    pub u: Vec<u8>,
    /// Cr, half each way.
    pub v: Vec<u8>,
}

impl Frame {
    /// A frame of `width` by `height` of one colour.
    pub fn filled(width: u32, height: u32, (y, u, v): (u8, u8, u8)) -> Frame {
        let (w, h) = (width as usize, height as usize);
        Frame {
            width,
            height,
            y: vec![y; w * h],
            u: vec![u; w / 2 * (h / 2)],
            v: vec![v; w / 2 * (h / 2)],
        }
    }

    /// Its bytes as `yuv420p` raw video holds a frame: luma, Cb, Cr.
    pub fn bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.y.len() + self.u.len() + self.v.len());
        bytes.extend_from_slice(&self.y);
        bytes.extend_from_slice(&self.u);
        bytes.extend_from_slice(&self.v);
        bytes
    }

    /// The frame `bytes` holds as `yuv420p` raw video of `width` by `height`; `None` where they
    /// are not that long.
    pub fn from_bytes(width: u32, height: u32, bytes: &[u8]) -> Option<Frame> {
        let (w, h) = (width as usize, height as usize);
        let (luma, chroma) = (w * h, w / 2 * (h / 2));
        if bytes.len() != luma + 2 * chroma {
            return None;
        }
        Some(Frame {
            width,
            height,
            y: bytes[..luma].to_vec(),
            u: bytes[luma..luma + chroma].to_vec(),
            v: bytes[luma + chroma..].to_vec(),
        })
    }

    /// Its luma at (`x`, `y`).
    fn luma(&self, x: u32, y: u32) -> u8 {
        self.y[(y * self.width + x) as usize]
    }

    /// Its chroma (Cb, Cr) at luma's (`x`, `y`).
    fn chroma(&self, x: u32, y: u32) -> (u8, u8) {
        let at = ((y / 2) * (self.width / 2) + x / 2) as usize;
        (self.u[at], self.v[at])
    }
}

/// A small mixing hash: the levels a cell or stripe takes.
fn mix(a: u64, b: u64) -> u64 {
    let mut x = a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.wrapping_add(0x632b_e59b_d9b4_e019);
    x ^= x >> 31;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 29;
    x
}

/// The luma, Cb and Cr of flat cell `cell` (0 to 31, row 2's then row 5's, left to right) in
/// frame `n`, one of [`CELL_COLOURS`]: its levels change every [`CELL_EPOCH`] frames, at a phase
/// of its own.
pub fn content_cell(n: u64, cell: u64) -> (u8, u8, u8) {
    let n = n % PERIOD;
    let epoch = (n + 3 * cell) / CELL_EPOCH;
    let h = mix(cell + 1, epoch);
    CELL_COLOURS[(h % CELL_COLOURS.len() as u64) as usize]
}

/// The stripe at `x` of a picture `width` wide in frame `n`, and where in it `x` lies, as a
/// fraction of its width: [`STRIPES`] across the picture, moving a fifteenth of a stripe a frame.
pub fn stripe_at(n: u64, x: f64, width: f64) -> (u64, f64) {
    let n = n % PERIOD;
    let at = STRIPES as f64 * x / width + n as f64 / STRIPE_STEPS as f64;
    (at.floor() as u64, at.fract())
}

/// A stripe's luma.
pub fn stripe_luma(stripe: u64) -> u8 {
    LUMA_LEVELS[(mix(0x5717_93e5, stripe) % 4) as usize]
}

/// What a code cell holds: its luma, at `column` of band row `row`, or of the complement row
/// below it where `complement`, in frame `n`.
fn code_cell(n: u64, column: u32, complement: bool) -> u8 {
    let n = n % PERIOD;
    let white = match column {
        0 => complement,
        1 => !complement,
        _ => {
            let bit = (n >> (BITS - 1 - (column - 2))) & 1 == 1;
            bit != complement
        }
    };
    if white { WHITE } else { BLACK }
}

/// The first luma column of grid column `column` of a picture `width` wide, and likewise rows.
fn edge(at: u32, cells: u32, size: u32) -> u32 {
    (u64::from(at) * u64::from(size) / u64::from(cells)) as u32
}

/// Frame `n`'s picture at `width` by `height`, each even and at least [`COLUMNS`] and [`ROWS`]
/// pixels: the module doc's.
pub fn picture(n: u64, width: u32, height: u32) -> Frame {
    let (w, h) = (width as usize, height as usize);
    let mut frame = Frame {
        width,
        height,
        y: Vec::with_capacity(w * h),
        u: Vec::with_capacity(w / 2 * (h / 2)),
        v: Vec::with_capacity(w / 2 * (h / 2)),
    };
    for row in 0..ROWS {
        // One row of luma, and one of each chroma, of the grid's row; each pixel row of it the
        // same.
        let mut luma = Vec::with_capacity(w);
        let mut cb = Vec::with_capacity(w / 2);
        let mut cr = Vec::with_capacity(w / 2);
        for x in 0..width {
            let column = x * COLUMNS / width;
            let (y, u, v) = cell_colour(n, row, column, f64::from(x) + 0.5, f64::from(width));
            luma.push(y);
            if x % 2 == 0 {
                cb.push(u);
                cr.push(v);
            }
        }
        let (top, bottom) = (edge(row, ROWS, height), edge(row + 1, ROWS, height));
        for y in top..bottom {
            frame.y.extend_from_slice(&luma);
            if y % 2 == 0 {
                frame.u.extend_from_slice(&cb);
                frame.v.extend_from_slice(&cr);
            }
        }
    }
    frame
}

/// The colour at grid cell (`column`, `row`) of frame `n`, at luma column `x` of a picture
/// `width` wide (for the stripes).
fn cell_colour(n: u64, row: u32, column: u32, x: f64, width: f64) -> (u8, u8, u8) {
    if let Some(band) = BAND_ROWS.iter().position(|&r| r == row || r + 1 == row) {
        let complement = BAND_ROWS[band] + 1 == row;
        return (code_cell(n, column, complement), 128, 128);
    }
    if let Some(at) = CONTENT_ROWS.iter().position(|&r| r == row) {
        return content_cell(n, at as u64 * u64::from(COLUMNS) + u64::from(column));
    }
    debug_assert_eq!(row, STRIPES_ROW);
    let (stripe, _) = stripe_at(n, x, width);
    (stripe_luma(stripe), 128, 128)
}

/// Where in a frame the picture lies: its left, top, width and height in luma pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// Its left column.
    pub x: u32,
    /// Its top row.
    pub y: u32,
    /// Its width.
    pub width: u32,
    /// Its height.
    pub height: u32,
}

impl Region {
    /// The whole of `frame`.
    pub fn whole(frame: &Frame) -> Region {
        Region {
            x: 0,
            y: 0,
            width: frame.width,
            height: frame.height,
        }
    }

    /// The frame's pixel at the picture's point (`u`, `v`), each a fraction of its side.
    fn at(&self, u: f64, v: f64) -> (u32, u32) {
        let x = f64::from(self.x) + u * f64::from(self.width);
        let y = f64::from(self.y) + v * f64::from(self.height);
        (x as u32, y as u32)
    }

    /// Whether it lies inside `frame`, with room for a cell.
    fn fits(&self, frame: &Frame) -> bool {
        self.width >= COLUMNS
            && self.height >= ROWS
            && u64::from(self.x) + u64::from(self.width) <= u64::from(frame.width)
            && u64::from(self.y) + u64::from(self.height) <= u64::from(frame.height)
    }
}

/// The mean luma, Cb and Cr over the middle half of the picture's region from (`u0`, `v0`) to
/// (`u1`, `v1`), fractions of its sides, sampled on a grid of at most 12 by 12.
fn mean(frame: &Frame, region: &Region, (u0, v0): (f64, f64), (u1, v1): (f64, f64)) -> [f64; 3] {
    let (du, dv) = (u1 - u0, v1 - v0);
    let (u0, v0, u1, v1) = (u0 + du / 4.0, v0 + dv / 4.0, u1 - du / 4.0, v1 - dv / 4.0);
    let (x0, y0) = region.at(u0, v0);
    let (x1, y1) = region.at(u1, v1);
    let (x1, y1) = (x1.max(x0 + 1), y1.max(y0 + 1));
    let step_x = ((x1 - x0) / 12).max(1);
    let step_y = ((y1 - y0) / 12).max(1);
    let (mut sum, mut n) = ([0.0; 3], 0.0);
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let (cb, cr) = frame.chroma(x, y);
            sum[0] += f64::from(frame.luma(x, y));
            sum[1] += f64::from(cb);
            sum[2] += f64::from(cr);
            n += 1.0;
            x += step_x;
        }
        y += step_y;
    }
    sum.map(|s| s / n)
}

/// A grid cell's region in fractions of the picture's sides.
fn cell_box(column: u32, row: u32) -> ((f64, f64), (f64, f64)) {
    let (c, r) = (f64::from(COLUMNS), f64::from(ROWS));
    (
        (f64::from(column) / c, f64::from(row) / r),
        (f64::from(column + 1) / c, f64::from(row + 1) / r),
    )
}

/// What is wrong with a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Most of it the colour of a picture of zeros.
    Green,
    /// Some of it, a share in thousandths, the colour of a picture of zeros.
    PartGreen(u32),
    /// No band reads.
    Unreadable,
    /// The bands disagree, or one does not read: each band's number, top to bottom.
    Torn([Option<u64>; 3]),
    /// Cells whose levels are not its number's picture's: flat cells (of 32) and stripes
    /// sampled.
    Wrong {
        /// Flat cells off in luma.
        luma: u32,
        /// Flat cells off in chroma.
        chroma: u32,
        /// Stripe samples off.
        stripes: u32,
    },
    /// A number a frame before it showed: in a recording, not the one just before.
    Repeated,
    /// A number below the last frame's.
    OutOfOrder,
}

impl Fault {
    /// Its class's name, as the summary counts it.
    pub fn class(&self) -> &'static str {
        match self {
            Fault::Green => "GREEN",
            Fault::PartGreen(_) => "PART-GREEN",
            Fault::Unreadable => "UNREADABLE",
            Fault::Torn(_) => "TORN",
            Fault::Wrong { .. } => "WRONG",
            Fault::Repeated => "REPEAT",
            Fault::OutOfOrder => "OUT-OF-ORDER",
        }
    }

    fn says(&self) -> String {
        match self {
            Fault::PartGreen(share) => format!("PART-GREEN {}.{}%", share / 10, share % 10),
            Fault::Torn(bands) => {
                let said = bands.map(|band| band.map_or("-".to_owned(), |n| n.to_string()));
                format!("TORN (bands {})", said.join("/"))
            }
            Fault::Wrong {
                luma,
                chroma,
                stripes,
            } => format!(
                "WRONG ({luma} cells' luma, {chroma} cells' chroma, {stripes} stripe samples)"
            ),
            other => other.class().to_owned(),
        }
    }
}

/// The classes the summary counts, in its order.
pub const CLASSES: [&str; 8] = [
    "REPEAT",
    "DROPPED",
    "OUT-OF-ORDER",
    "TORN",
    "WRONG",
    "GREEN",
    "PART-GREEN",
    "UNREADABLE",
];

/// What a frame's pixels say, with no frame before it: its number, unwrapped no further, and
/// its faults.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    /// Its number modulo [`PERIOD`], where a band reads.
    pub number: Option<u64>,
    /// Its faults of its own: green, part green, unreadable, torn, wrong.
    pub faults: Vec<Fault>,
}

/// Reads one frame's picture in `region`.
pub fn read(frame: &Frame, region: &Region) -> Read {
    let mut faults = Vec::new();
    if !region.fits(frame) {
        return Read {
            number: None,
            faults: vec![Fault::Unreadable],
        };
    }
    // The share of samples of a picture of zeros' colour, on a grid of 64 by 36.
    let (mut zeros, mut all) = (0u32, 0u32);
    for j in 0..36 {
        for i in 0..64 {
            let (x, y) = region.at((f64::from(i) + 0.5) / 64.0, (f64::from(j) + 0.5) / 36.0);
            let (cb, cr) = frame.chroma(x, y);
            all += 1;
            if frame.luma(x, y) < 64 && cb < 64 && cr < 64 {
                zeros += 1;
            }
        }
    }
    let share = f64::from(zeros) / f64::from(all);
    if share >= GREEN_SHARE {
        return Read {
            number: None,
            faults: vec![Fault::Green],
        };
    }
    if share >= PART_GREEN_SHARE {
        faults.push(Fault::PartGreen((share * 1000.0).round() as u32));
    }
    let cell = |column: u32, row: u32| {
        let (from, to) = cell_box(column, row);
        mean(frame, region, from, to)
    };
    // The references: each band's two black and two white cells.
    let mut blacks = Vec::new();
    let mut whites = Vec::new();
    for &row in &BAND_ROWS {
        blacks.push(cell(0, row)[0]);
        blacks.push(cell(1, row + 1)[0]);
        whites.push(cell(1, row)[0]);
        whites.push(cell(0, row + 1)[0]);
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let (black, white) = (median(&mut blacks), median(&mut whites));
    if white - black < 60.0 {
        faults.push(Fault::Unreadable);
        return Read {
            number: None,
            faults,
        };
    }
    let threshold = (black + white) / 2.0;
    let bands = BAND_ROWS.map(|row| {
        let refs = [
            cell(0, row)[0] < threshold,
            cell(1, row)[0] > threshold,
            cell(0, row + 1)[0] > threshold,
            cell(1, row + 1)[0] < threshold,
        ];
        if !refs.iter().all(|&r| r) {
            return None;
        }
        let mut number = 0;
        for column in 2..COLUMNS {
            let bit = cell(column, row)[0] > threshold;
            let complement = cell(column, row + 1)[0] > threshold;
            if bit == complement {
                return None;
            }
            number = number << 1 | u64::from(bit);
        }
        Some(number)
    });
    let read: Vec<u64> = bands.iter().flatten().copied().collect();
    let number = match read.as_slice() {
        [] => {
            faults.push(Fault::Unreadable);
            return Read {
                number: None,
                faults,
            };
        }
        [a, b, c] if a == b && b == c => *a,
        // Torn: the number most bands read, else the top band's that reads.
        _ => {
            faults.push(Fault::Torn(bands));
            let most = (read.iter())
                .find(|n| read.iter().filter(|m| m == n).count() >= 2)
                .copied();
            most.unwrap_or(read[0])
        }
    };
    // The flat cells and the stripes against the number's picture.
    let scale = |luma: f64| f64::from(BLACK) + (luma - black) * 219.0 / (white - black);
    let (mut luma_off, mut chroma_off) = (0, 0);
    for (at, &row) in CONTENT_ROWS.iter().enumerate() {
        for column in 0..COLUMNS {
            let (y, u, v) =
                content_cell(number, at as u64 * u64::from(COLUMNS) + u64::from(column));
            let [my, mu, mv] = cell(column, row);
            if (scale(my) - f64::from(y)).abs() > LUMA_SLACK {
                luma_off += 1;
            }
            if (mu - f64::from(u)).abs() > CHROMA_SLACK || (mv - f64::from(v)).abs() > CHROMA_SLACK
            {
                chroma_off += 1;
            }
        }
    }
    let mut stripes_off = 0;
    let (top, bottom) = cell_box(0, STRIPES_ROW);
    for sample in 0..(2 * STRIPES) {
        let u = (sample as f64 + 0.5) / (2 * STRIPES) as f64;
        let (stripe, within) = stripe_at(number, u, 1.0);
        if !(0.3..=0.7).contains(&within) {
            continue;
        }
        // A sample a tenth of a stripe wide, through the middle half of the row.
        let half = 0.05 / STRIPES as f64;
        let [my, _, _] = mean(frame, region, (u - half, top.1), (u + half, bottom.1));
        if (scale(my) - f64::from(stripe_luma(stripe))).abs() > LUMA_SLACK {
            stripes_off += 1;
        }
    }
    if luma_off + chroma_off + stripes_off > 0 {
        faults.push(Fault::Wrong {
            luma: luma_off,
            chroma: chroma_off,
            stripes: stripes_off,
        });
    }
    Read {
        number: Some(number),
        faults,
    }
}

/// A judged frame: its index in the file, its number unwrapped, and its faults.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    /// Its index among the file's frames.
    pub index: u64,
    /// Its number, unwrapped across [`PERIOD`], where a band reads.
    pub number: Option<u64>,
    /// Its faults: none where it is the picture it should be, in its place.
    pub faults: Vec<Fault>,
    /// In a recording, a frame that shows the number the frame before showed: held, not
    /// repeated.
    pub held: bool,
}

impl Call {
    /// Its line: `FRAME index: n=number faults...`.
    pub fn line(&self) -> String {
        let number = self.number.map_or("?".to_owned(), |n| n.to_string());
        let faults: Vec<String> = self.faults.iter().map(Fault::says).collect();
        format!("FRAME {}: n={number} {}", self.index, faults.join(" "))
    }
}

/// How a file is judged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// A decode of the stream: each frame once, in order, from frame 0.
    File,
    /// A recording of its playback: each picture shown for one frame or more, and frames before
    /// and after the stream.
    Recording,
}

/// The judge of a file's frames, one at a time, in the file's order.
pub struct Judge {
    mode: Mode,
    region: Option<Region>,
    /// The stream's frames, where known: a decode must hold them all, and a recording that
    /// starts again from 0 after its last has looped, which is no fault.
    frames: Option<u64>,
    calls: Vec<Call>,
    /// The last number read, unwrapped.
    last: Option<u64>,
    /// The pass's highest number, and its first.
    high: Option<u64>,
    start: u64,
    /// The pass's numbers read.
    seen: std::collections::BTreeSet<u64>,
    /// The runs of numbers no frame showed, of the passes ended: each run's first and length.
    missing: Vec<(u64, u64)>,
    /// A recording's passes through the stream, past the first.
    loops: u64,
}

impl Judge {
    /// A judge of a file in `mode`, its picture in `region` of each frame (the whole frame where
    /// `None`), of a stream of `frames` frames where known.
    pub fn new(mode: Mode, region: Option<Region>, frames: Option<u64>) -> Judge {
        Judge {
            mode,
            region,
            frames,
            calls: Vec::new(),
            last: None,
            high: None,
            start: 0,
            seen: std::collections::BTreeSet::new(),
            missing: Vec::new(),
            loops: 0,
        }
    }

    /// Judges the file's next frame, and answers its call.
    pub fn frame(&mut self, frame: &Frame) -> &Call {
        let region = self.region.unwrap_or_else(|| Region::whole(frame));
        let Read { number, mut faults } = read(frame, &region);
        let index = self.calls.len() as u64;
        let mut held = false;
        let number = number.map(|n| self.unwrap(n));
        if let Some(n) = number {
            let looped = self.mode == Mode::Recording
                && self.frames.is_some_and(|frames| {
                    self.last.is_some_and(|last| last % frames + 3 >= frames) && n % frames < 3
                });
            if looped {
                self.end_pass(None);
                self.loops += 1;
                self.start = n;
                self.last = None;
            }
            match self.last {
                None => {
                    if self.mode == Mode::Recording {
                        self.start = n;
                    }
                }
                Some(last) if n == last => match self.mode {
                    Mode::Recording => held = true,
                    Mode::File => faults.push(Fault::Repeated),
                },
                Some(last) => {
                    if n < last {
                        faults.push(Fault::OutOfOrder);
                    }
                    if self.seen.contains(&n) {
                        faults.push(Fault::Repeated);
                    }
                }
            }
            self.seen.insert(n);
            self.high = Some(self.high.map_or(n, |high| high.max(n)));
            self.last = Some(n);
        }
        self.calls.push(Call {
            index,
            number,
            faults,
            held,
        });
        &self.calls[self.calls.len() - 1]
    }

    /// Ends a pass through the stream: the runs of numbers from its first to its highest, or to
    /// `through` where given and higher, that no frame showed join [`Self::missing`].
    fn end_pass(&mut self, through: Option<u64>) {
        let Some(high) = self.high.max(through) else {
            return;
        };
        let mut run: Option<(u64, u64)> = None;
        for n in self.start..=high {
            if self.seen.contains(&n) {
                self.missing.extend(run.take());
            } else {
                run = Some(run.map_or((n, 1), |(first, len)| (first, len + 1)));
            }
        }
        self.missing.extend(run);
        self.seen.clear();
        self.high = None;
    }

    /// `n`, a number modulo [`PERIOD`], unwrapped: the one nearest the number after the last.
    fn unwrap(&self, n: u64) -> u64 {
        let Some(last) = self.last else {
            return n;
        };
        let next = last + 1;
        let base = next - next % PERIOD;
        [base.checked_sub(PERIOD), Some(base), Some(base + PERIOD)]
            .into_iter()
            .flatten()
            .map(|b| b + n)
            .min_by_key(|&m| m.abs_diff(next))
            .unwrap_or(n)
    }

    /// The calls so far, in order.
    pub fn calls(&self) -> &[Call] {
        &self.calls
    }

    /// The verdict, which ends the judge's last pass: each class's count, and the summary line.
    /// In a recording, the frames before its first number and after its last are outside the
    /// stream: an unreadable one there is no fault. A decode of a stream of known length that
    /// ends short drops the rest.
    pub fn verdict(&mut self) -> Verdict {
        let through = match (self.mode, self.frames) {
            (Mode::File, Some(frames)) if frames > 0 => Some(frames - 1),
            _ => None,
        };
        if self.mode == Mode::File && self.high.is_none() && through.is_some() {
            // No frame read: the whole stream is missing.
            self.high = through;
            self.seen.clear();
        }
        self.end_pass(through);
        let first = self.calls.iter().position(|c| c.number.is_some());
        let last = self.calls.iter().rposition(|c| c.number.is_some());
        let mut counts = CLASSES.map(|class| (class, 0u64));
        let (mut faulty, mut ok, mut held, mut outside) = (0, 0, 0, 0);
        for (i, call) in self.calls.iter().enumerate() {
            let inside = match (self.mode, first, last) {
                (Mode::Recording, Some(f), Some(l)) => (f..=l).contains(&i),
                (Mode::Recording, _, _) => false,
                (Mode::File, _, _) => true,
            };
            let faults: Vec<&Fault> = (call.faults.iter())
                .filter(|fault| inside || **fault != Fault::Unreadable)
                .collect();
            if !inside && faults.is_empty() {
                outside += 1;
                continue;
            }
            if faults.is_empty() {
                ok += 1;
                held += u64::from(call.held);
                continue;
            }
            faulty += 1;
            for fault in faults {
                if let Some(count) = counts.iter_mut().find(|(c, _)| *c == fault.class()) {
                    count.1 += 1;
                }
            }
        }
        let dropped: u64 = self.missing.iter().map(|(_, n)| n).sum();
        if let Some(count) = counts.iter_mut().find(|(c, _)| *c == "DROPPED") {
            count.1 = self.missing.len() as u64;
        }
        let pass = counts.iter().all(|(_, n)| *n == 0) && ok > 0;
        let mode = match self.mode {
            Mode::File => "file",
            Mode::Recording => "recording",
        };
        let classes: Vec<String> = (counts.iter())
            .map(|(class, n)| format!("{class} {n}"))
            .collect();
        let numbers = (self.calls.iter()).filter_map(|c| c.number);
        let range = match (numbers.clone().min(), numbers.max()) {
            (Some(low), Some(high)) => format!("numbers {low}..{high}"),
            _ => "no number read".to_owned(),
        };
        let runs: Vec<String> = (self.missing.iter().take(20))
            .map(|&(first, n)| match n {
                1 => first.to_string(),
                n => format!("{first}..{}", first + n - 1),
            })
            .collect();
        let missing = match runs.is_empty() {
            true => String::new(),
            false => format!(
                " ({}{})",
                runs.join(", "),
                match self.missing.len() > 20 {
                    true => ", ...",
                    false => "",
                }
            ),
        };
        let recording = match self.mode {
            Mode::Recording => format!(
                "; {held} frames held, {outside} outside the stream, {} loops",
                self.loops
            ),
            Mode::File => String::new(),
        };
        let line = format!(
            "SELFCHECK {mode}: {} frames: OK {ok}, faulty {faulty}; {}; {dropped} numbers \
             dropped{missing}; {range}{recording}; {}",
            self.calls.len(),
            classes.join(", "),
            if pass { "PASS" } else { "FAIL" }
        );
        Verdict { counts, pass, line }
    }
}

/// A file's verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// The frames called with each class, in [`CLASSES`]' order.
    pub counts: [(&'static str, u64); 8],
    /// Whether no frame has a fault, and one is the stream's.
    pub pass: bool,
    /// The summary line.
    pub line: String,
}

impl Verdict {
    /// The frames called with `class`.
    pub fn count(&self, class: &str) -> u64 {
        (self.counts.iter())
            .find(|(c, _)| *c == class)
            .map_or(0, |(_, n)| *n)
    }
}

#[cfg(test)]
mod tests;
