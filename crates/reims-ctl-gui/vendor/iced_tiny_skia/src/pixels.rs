//! reims-vgpu: What is drawn by copying pixels, not by a path through a mask.
//!
//! Everything here is clipped by arithmetic to an [`Area`] of whole pixels, the
//! ones a mask of the same bounds would let through.
use crate::core::Rectangle;

use rustc_hash::FxHashMap;

/// A premultiplied pixel, as `softbuffer` has them: blue in the first byte and
/// alpha in the last.
pub type Pixel = [u8; 4];

/// The whole pixels from `left` and `top` up to `right` and `bottom`, which are
/// not among them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Area {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Area {
    /// The pixels of `target` whose center is inside of `bounds`.
    pub fn of(bounds: Rectangle, target: &tiny_skia::PixmapMut<'_>) -> Self {
        let edge = |at: f32, most: u32| {
            (at + 0.5).floor().clamp(0.0, most as f32) as i32
        };

        Self {
            left: edge(bounds.x, target.width()),
            top: edge(bounds.y, target.height()),
            right: edge(bounds.x + bounds.width, target.width()),
            bottom: edge(bounds.y + bounds.height, target.height()),
        }
    }

    fn and(self, other: Self) -> Option<Self> {
        let area = Self {
            left: self.left.max(other.left),
            top: self.top.max(other.top),
            right: self.right.min(other.right),
            bottom: self.bottom.min(other.bottom),
        };

        (area.left < area.right && area.top < area.bottom).then_some(area)
    }
}

/// `bounds` out to whole pixels.
pub fn outside(bounds: Rectangle) -> Rectangle {
    let (x, y) = (bounds.x.floor(), bounds.y.floor());

    Rectangle {
        x,
        y,
        width: (bounds.x + bounds.width).ceil() - x,
        height: (bounds.y + bounds.height).ceil() - y,
    }
}

/// `pixel` over `under`, divided by 255 as tiny-skia does for a path of one
/// color, so that a translucent box looks the same whichever way it is drawn.
#[inline]
fn over(pixel: Pixel, under: Pixel) -> Pixel {
    let rest = 255 - u32::from(pixel[3]);

    std::array::from_fn(|i| {
        pixel[i].saturating_add(((u32::from(under[i]) * rest + 255) >> 8) as u8)
    })
}

/// Draws one `pixel` on all of `row`.
fn fill_row(row: &mut [Pixel], pixel: Pixel) {
    match pixel[3] {
        0 => {}
        255 => row.fill(pixel),
        _ => {
            for under in row {
                *under = over(pixel, *under);
            }
        }
    }
}

/// Draws `pixels` on `row`, one on each.
fn draw_row(row: &mut [Pixel], pixels: &[Pixel]) {
    for (under, pixel) in row.iter_mut().zip(pixels) {
        *under = over(*pixel, *under);
    }
}

fn rows<'a>(
    target: &'a mut tiny_skia::PixmapMut<'_>,
    area: Area,
) -> impl Iterator<Item = (i32, &'a mut [Pixel])> {
    let width = target.width() as usize;
    let pixels: &mut [Pixel] = bytemuck::cast_slice_mut(target.data_mut());

    (area.top..area.bottom)
        .zip(pixels.chunks_exact_mut(width).skip(area.top as usize))
        .map(move |(y, row)| {
            (y, &mut row[area.left as usize..area.right as usize])
        })
}

/// Sets the pixels of `area` to `color`.
pub fn clear(
    target: &mut tiny_skia::PixmapMut<'_>,
    area: Area,
    color: tiny_skia::Color,
) {
    let color = premultiplied(color);

    for (_, row) in rows(target, area) {
        row.fill(color);
    }
}

fn premultiplied(color: tiny_skia::Color) -> Pixel {
    bytemuck::cast(color.premultiply().to_color_u8())
}

/// Draws `image` with its first pixel at `x` and `y`, where `area` has it.
pub fn draw(
    target: &mut tiny_skia::PixmapMut<'_>,
    area: Area,
    image: tiny_skia::PixmapRef<'_>,
    x: i32,
    y: i32,
    opacity: f32,
) {
    let whole = Area {
        left: x,
        top: y,
        right: x.saturating_add(image.width() as i32),
        bottom: y.saturating_add(image.height() as i32),
    };
    let Some(area) = area.and(whole) else {
        return;
    };

    let pixels: &[Pixel] = bytemuck::cast_slice(image.data());
    let opacity = (opacity.clamp(0.0, 1.0) * 255.0).round() as u32;
    let from = (area.left - x) as usize;

    for (at, row) in rows(target, area) {
        let start = (at - y) as usize * image.width() as usize + from;
        let pixels = &pixels[start..start + row.len()];

        if opacity == 255 {
            draw_row(row, pixels);
        } else {
            for (under, pixel) in row.iter_mut().zip(pixels) {
                let faint = pixel.map(|part| {
                    ((u32::from(part) * opacity + 127) / 255) as u8
                });

                *under = over(faint, *under);
            }
        }
    }
}

/// How a box of one color and with a border looks: its corners and edges, and
/// one row and one column of what lies between them, which are all the same.
#[derive(Debug)]
pub struct Frame {
    image: tiny_skia::Pixmap,
    /// The columns before the one to repeat, and the rows.
    left: i32,
    top: i32,
}

/// A [`Frame`]'s key: the bits of its measures, in pixels, and its colors.
type Key = ([u32; 9], [Pixel; 2]);

/// The boxes drawn lately. One that moves by whole pixels, as what scrolls
/// does, or grows by them, looks the same.
#[derive(Debug, Default)]
pub struct Frames {
    frames: FxHashMap<Key, (Frame, bool)>,
}

/// A box, in pixels.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub bounds: Rectangle,
    pub radius: [f32; 4],
    pub border: f32,
    pub fill: tiny_skia::Color,
    pub edge: tiny_skia::Color,
}

impl Frames {
    /// Draws `shape` where `area` has it. `draw` draws one through paths, into
    /// an empty image of its own size.
    pub fn draw(
        &mut self,
        target: &mut tiny_skia::PixmapMut<'_>,
        area: Area,
        shape: Shape,
        draw: impl FnOnce(&Shape, &mut tiny_skia::PixmapMut<'_>),
    ) {
        // Finer than tiny-skia tells apart, and coarser than the last bits of a
        // sum, by which one that moved would look new.
        let [x, y, width, height] = [
            shape.bounds.x,
            shape.bounds.y,
            shape.bounds.width,
            shape.bounds.height,
        ]
        .map(|at| (at * 256.0).round() / 256.0);
        let whole = Area {
            left: x.floor() as i32,
            top: y.floor() as i32,
            right: (x + width).ceil() as i32,
            bottom: (y + height).ceil() as i32,
        };
        let Some(area) = area.and(whole) else {
            return;
        };

        // What the corners and the border take at each side, and the pixel that
        // an edge between two of them leaves partly covered.
        let [top_left, top_right, bottom_right, bottom_left] = shape.radius;
        let side =
            |a: f32, b: f32| a.max(b).max(shape.border).ceil() as i32 + 2;
        let (left, right) =
            (side(top_left, bottom_left), side(top_right, bottom_right));
        let (top, bottom) =
            (side(top_left, top_right), side(bottom_left, bottom_right));
        // How many columns and rows are left out of the image.
        let columns = (whole.right - whole.left - left - 1 - right).max(0);
        let rows_out = (whole.bottom - whole.top - top - 1 - bottom).max(0);

        let small = Shape {
            bounds: Rectangle {
                x: x - whole.left as f32,
                y: y - whole.top as f32,
                width: width - columns as f32,
                height: height - rows_out as f32,
            },
            ..shape
        };
        let key = (
            [
                small.bounds.x,
                small.bounds.y,
                small.bounds.width,
                small.bounds.height,
                top_left,
                top_right,
                bottom_right,
                bottom_left,
                shape.border,
            ]
            .map(f32::to_bits),
            [premultiplied(shape.fill), premultiplied(shape.edge)],
        );

        let (frame, used) = match self.frames.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                entry.into_mut()
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                let Some(mut image) = tiny_skia::Pixmap::new(
                    (whole.right - whole.left - columns) as u32,
                    (whole.bottom - whole.top - rows_out) as u32,
                ) else {
                    return;
                };

                draw(&small, &mut image.as_mut());

                entry.insert((Frame { image, left, top }, true))
            }
        };

        *used = true;

        let pixels: &[Pixel] = bytemuck::cast_slice(frame.image.data());
        let wide = frame.image.width() as i32;
        // Of the box, the column after the ones that are all the same.
        let past = whole.left + frame.left + columns;

        for (y, row) in rows(target, area) {
            let y = y - whole.top;
            let y = if y <= frame.top {
                y
            } else {
                frame.top.max(y - rows_out)
            };
            let from = &pixels[(y * wide) as usize..][..wide as usize];

            // The columns before the one that repeats, that one, and the rest.
            let first = (whole.left + frame.left).clamp(area.left, area.right);
            let last = past.clamp(area.left, area.right);
            let (start, rest) = row.split_at_mut((first - area.left) as usize);
            let (middle, end) = rest.split_at_mut((last - first) as usize);

            draw_row(
                start,
                &from[(area.left - whole.left).min(wide) as usize..],
            );

            if !middle.is_empty() {
                fill_row(middle, from[frame.left as usize]);
            }

            if !end.is_empty() {
                let skip = last - whole.left - columns;

                draw_row(end, &from[skip as usize..]);
            }
        }
    }

    /// Lets go of what the last frame did not draw.
    pub fn trim(&mut self) {
        self.frames.retain(|_, (_, used)| std::mem::take(used));
    }
}
