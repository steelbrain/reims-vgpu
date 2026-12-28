//! What the changes of ours in iced's renderer (vendor/iced_tiny_skia) are held to.

use crate::app::{App, Message, WINDOW};
use crate::{pages, theme};
use iced::advanced::image::{self, Renderer as _};
use iced::advanced::renderer::{Quad, Renderer as _};
use iced::advanced::{clipboard, renderer};
use iced::mouse::{self, ScrollDelta};
use iced::theme::Mode;
use iced::{Background, Border, Color, Event, Gradient, Point, Rectangle, Size, Vector, gradient};
use iced_test::renderer::graphics::{Viewport, damage};
use iced_test::runtime::{UserInterface, user_interface::Cache};
use iced_tiny_skia::{
    Layer, Renderer,
    window::compositor::{damaged, regions},
};
use reims_ctl::desktop::samples;
use softbuffer::pool::{MOST, Pool};

const HD: Rectangle = Rectangle::new(Point::ORIGIN, Size::new(1920.0, 1080.0));

fn at(x: f32, y: f32, width: f32, height: f32) -> Rectangle {
    Rectangle::new(Point::new(x, y), Size::new(width, height))
}

/// A box is drawn for changes that lie together, and one each for those far apart: a cursor that
/// blinks and a clock above it are not the window between them.
#[test]
fn changes_are_joined_where_that_costs_less() {
    let lines = (0..50_u8).map(|i| at(300.0, 100.0 + 18.0 * f32::from(i), 700.0, 15.0));
    assert_eq!(
        regions(lines.collect(), HD),
        [at(300.0, 100.0, 700.0, 897.0)]
    );

    let (cursor, clock) = (at(400.0, 900.0, 2.0, 20.0), at(1700.0, 10.0, 80.0, 16.0));
    assert_eq!(regions(vec![cursor, clock], HD), [cursor, clock]);
    // A third between them joins none of the two.
    let field = at(1200.0, 500.0, 200.0, 30.0);
    assert_eq!(regions(vec![cursor, clock, field], HD).len(), 3);
    // In whatever order they come, those that lie together are one.
    let grid = (0..25_u8).map(|i| {
        let (x, y) = (f32::from(i * 7 % 25 / 5), f32::from(i * 7 % 25 % 5));
        at(20.0 + 440.0 * x, 10.0 + 260.0 * y, 9.0, 9.0)
    });
    let drawn = regions(grid.clone().collect(), HD);
    assert!(drawn.len() <= 5, "{drawn:?}");
    for point in grid {
        assert!(drawn.iter().any(|r| point.is_within(r)), "{point:?}");
    }

    // What is out of the window is not drawn, and a part of a pixel is.
    let out = at(1900.0, 0.0, 200.0, 40.0);
    assert_eq!(regions(vec![out], HD), [at(1900.0, 0.0, 20.0, 40.0)]);
    assert!(regions(vec![at(0.0, 2000.0, 9.0, 9.0)], HD).is_empty());
    let line = at(5.0, 5.0, 0.5, 9.0);
    assert_eq!(regions(vec![line], HD), [line]);
}

/// A frame in which nothing changed tells Wayland of one pixel, as KWin can keep the buffer before
/// one it is told nothing of.
#[test]
fn a_frame_with_no_change_names_a_pixel() {
    let named = |changes, scale| -> Vec<_> {
        let rects = damaged(changes, scale, Size::new(1904, 1258)).into_iter();
        rects
            .map(|r| (r.x, r.y, r.width.get(), r.height.get()))
            .collect()
    };
    assert_eq!(named(vec![], 1.7), [(0, 0, 1, 1)]);
    // Nor is a change out of the window nothing.
    assert_eq!(named(vec![at(0.0, 2000.0, 9.0, 9.0)], 1.0), [(0, 0, 1, 1)]);
    // Where something changed, that alone is named.
    let field = at(10.0, 20.0, 30.0, 40.0);
    assert_eq!(named(vec![field], 1.0), [(10, 20, 30, 40)]);
}

/// Shows `frames` frames of a window on a Wayland system, which after each one keeps the buffers
/// that `keeps` leaves of those it has, by the frame each was shown in, the newest last. The age of
/// each frame's buffer, and how many buffers the window has at the end.
///
/// A frame is drawn in no buffer that the system has, and its age is how long ago that was shown.
fn frames(pool: &mut Pool<usize>, frames: usize, keeps: fn(&mut Vec<usize>)) -> (Vec<u8>, usize) {
    let mut shown: Vec<usize> = Vec::new();
    let (mut has, mut ages) = (Vec::new(), Vec::new());
    for frame in 0..frames {
        // A buffer is the number of the frame that it was made for.
        let last = |b: usize| shown.iter().rposition(|&s| s == b);
        let next = pool.next(|b| !last(*b).is_some_and(|f| has.contains(&f)), || frame);
        let ago = last(next.buffer).map_or(0, |f| frame - f);
        assert_eq!(usize::from(next.age), ago, "frame {frame}");
        ages.push(next.age);
        shown.push(next.buffer);
        pool.shown();
        has.push(frame);
        keeps(&mut has);
    }
    (ages, pool.len())
}

/// The app's window has a buffer to draw in whatever a Wayland system keeps, and never waits for
/// one: that is on the thread that has its clicks.
#[test]
fn a_window_waits_for_no_buffer() {
    // Most give a buffer back once they have the next: two, by turns.
    let last = |has: &mut Vec<usize>| drop(has.drain(..has.len() - 1));
    let (ages, buffers) = frames(&mut Pool::default(), 100, last);
    assert_eq!((&ages[..4], buffers), (&[0, 0, 2, 2][..], 2));
    assert!(ages[2..].iter().all(|&a| a == 2));

    // KWin keeps the one that it drew the window with last, for as long as another window covers it.
    let covered = |has: &mut Vec<usize>| drop(has.drain(1.min(has.len() - 1)..has.len() - 1));
    let (ages, buffers) = frames(&mut Pool::default(), 100, covered);
    assert_eq!((&ages[..5], buffers), (&[0, 0, 0, 2, 2][..], 3));
    assert!(ages[3..].iter().all(|&a| a == 2));

    // One that keeps all of them.
    let (ages, buffers) = frames(&mut Pool::default(), 1000, |_| {});
    assert_eq!((ages, buffers), (vec![0; 1000], MOST));

    // One more than is needed goes in the end.
    let mut pool = Pool::default();
    assert_eq!(frames(&mut pool, 3, |_| {}).1, 3);
    for _ in 0..300 {
        pool.next(|_| true, || unreachable!());
        pool.shown();
    }
    assert_eq!(pool.len(), 2);
}

/// The regions the window draws as the wheel turns one step over the page of `app`, and how many
/// changes they are of.
fn wheel_step(app: &App) -> (usize, Vec<Rectangle>) {
    let mut r = Renderer::new(theme::SANS, 16.0.into());
    let mut ui: UserInterface<'_, Message, iced::Theme, Renderer> =
        UserInterface::build(app.view(), app.size, Cache::default(), &mut r);
    let cursor = mouse::Cursor::Available(Point::new(app.size.width * 0.6, app.size.height * 0.5));
    let theme = app.theme();
    let style = renderer::Style {
        text_color: theme::tones(&theme).text,
    };
    let mut said = Vec::new();
    ui.draw(&mut r, &theme, &style, cursor);
    let before = r.layers().to_vec();
    let delta = ScrollDelta::Lines { x: 0.0, y: -1.0 };
    let step = Event::Mouse(mouse::Event::WheelScrolled { delta });
    ui.update(&[step], cursor, &mut r, &mut clipboard::Null, &mut said);
    ui.draw(&mut r, &theme, &style, cursor);
    let changes = damage::diff(&before, r.layers(), |l| vec![l.bounds], Layer::damage);
    (
        changes.len(),
        regions(changes, Rectangle::with_size(app.size)),
    )
}

/// A page that scrolls is drawn once, with its scrollbar, not once for each of its lines.
#[test]
fn a_scrolled_page_is_drawn_once() {
    let mut app = pages::app(samples::settings(), Mode::Dark);
    app.every = true;
    for size in [WINDOW, HD.size()] {
        app.size = size;
        let (changes, regions) = wheel_step(&app);
        assert!(changes > 20, "{changes}");
        assert!(regions.len() <= 2, "{regions:?}");
    }
}

/// A window's pixels, which `r` draws into.
struct Pixels {
    of: Vec<u8>,
    mask: tiny_skia::Mask,
    view: Viewport,
}

impl Pixels {
    fn new(size: Size, scale: f32) -> Self {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let size = Size::new((size.width * scale) as u32, (size.height * scale) as u32);
        Self {
            of: vec![0; size.width as usize * size.height as usize * 4],
            mask: tiny_skia::Mask::new(size.width, size.height).unwrap(),
            view: Viewport::with_physical_size(size, scale),
        }
    }

    fn draw(&mut self, r: &mut Renderer, regions: &[Rectangle]) {
        let size = self.view.physical_size();
        let mut to = tiny_skia::PixmapMut::from_bytes(&mut self.of, size.width, size.height);
        let to = to.as_mut().unwrap();
        r.draw(to, &mut self.mask, &self.view, regions, Color::WHITE);
    }

    /// Red, green and blue at `x` and `y`.
    fn at(&self, x: u32, y: u32) -> [u8; 3] {
        let at = (y * self.view.physical_width() + x) as usize * 4;
        [self.of[at + 2], self.of[at + 1], self.of[at]]
    }
}

/// Each of a page's pictures, as it scrolls by whole and by broken steps, is the one a window that
/// draws only what changed has: no line of what was there stays.
#[test]
fn a_page_drawn_in_parts_is_the_page_drawn_whole() {
    let picture = vec![90; 64 * 40 * 4];
    let pages = pages::all(Mode::Light, Some((64, 40, picture)));
    for name in ["23-vm-running", "30-settings", "34-vm-menu"] {
        let (_, app) = pages.iter().find(|(n, _)| *n == name).unwrap();
        let whole = Rectangle::with_size(app.size);
        let theme = app.theme();
        let style = renderer::Style {
            text_color: theme::tones(&theme).text,
        };
        for scale in [1.0, 1.25, 1.5, 2.0] {
            let mut r = Renderer::new(theme::SANS, 16.0.into());
            let mut ui: UserInterface<'_, Message, iced::Theme, Renderer> =
                UserInterface::build(app.view(), app.size, Cache::default(), &mut r);
            let mut parts = Pixels::new(app.size, scale);
            let mut last: Option<Vec<Layer>> = None;
            for (x, y) in [(0.6, 0.0), (0.6, -37.3), (0.05, -60.0), (0.6, 13.4)] {
                let at = Point::new(app.size.width * x, app.size.height * 0.5);
                let cursor = mouse::Cursor::Available(at);
                let delta = ScrollDelta::Pixels { x: 0.0, y };
                let step = Event::Mouse(mouse::Event::WheelScrolled { delta });
                let mut said = Vec::new();
                ui.update(&[step], cursor, &mut r, &mut clipboard::Null, &mut said);
                ui.draw(&mut r, &theme, &style, cursor);

                let changes = last.map_or_else(
                    || vec![whole],
                    |last| damage::diff(&last, r.layers(), |l| vec![l.bounds], Layer::damage),
                );
                last = Some(r.layers().to_vec());
                parts.draw(&mut r, &regions(changes, whole));
                let mut at_once = Pixels::new(app.size, scale);
                at_once.draw(&mut r, &[whole]);
                let wrong = parts.of.iter().zip(&at_once.of).filter(|(a, b)| a != b);
                assert_eq!(wrong.count(), 0, "{name} at {scale} after {y}");
            }
        }
    }
}

/// A box of one color is put together of its corners and edges. It looks like one drawn whole, as a
/// box with a gradient is: here of the same color twice.
#[test]
fn a_box_looks_like_one_drawn_whole() {
    let color = Color::from_rgba8(255, 126, 79, 0.8);
    let gradient = gradient::Linear::new(0.0)
        .add_stop(0.0, color)
        .add_stop(1.0, color);
    let whole = at(0.0, 0.0, 300.0, 200.0);
    for (bounds, radius, width) in [
        (at(20.0, 10.0, 200.0, 150.0), 0.0, 0.0),
        (at(20.25, 10.5, 200.5, 150.25), 0.0, 1.0),
        (at(20.0, 10.0, 200.0, 150.0), 12.0, 2.0),
        (at(20.5, 10.0, 30.0, 30.0), 15.0, 0.0),
        (at(20.0, 10.0, 9.0, 3.0), 12.0, 1.0),
        (at(-30.0, -20.0, 400.0, 300.0), 80.0, 7.0),
    ] {
        for clip in [whole, at(24.0, 14.0, 100.0, 21.0)] {
            let drawn = [Background::Color(color), Gradient::from(gradient).into()].map(|fill| {
                let mut r = Renderer::new(theme::SANS, 16.0.into());
                r.start_layer(clip);
                let border = Border {
                    color: Color::BLACK,
                    width,
                    radius: radius.into(),
                };
                let quad = Quad {
                    bounds,
                    border,
                    ..Quad::default()
                };
                r.fill_quad(quad, fill);
                r.end_layer();
                let mut pixels = Pixels::new(whole.size(), 1.0);
                pixels.draw(&mut r, &[whole]);
                pixels.of
            });
            // tiny-skia places the edge of a curve in quarters of a pixel, which can fall the
            // other way in the corner's own picture.
            let off = |by: u8| {
                let pairs = drawn[0].iter().zip(&drawn[1]);
                pairs.filter(|(a, b)| a.abs_diff(**b) > by).count()
            };
            assert!(
                off(2) <= 30 && off(32) == 0,
                "{bounds:?} {radius} {width} {clip:?}: {}, {}",
                off(2),
                off(32)
            );
        }
    }
}

/// A box that moves by whole pixels, as a scrolled one, stays the same to the last bit.
#[test]
fn a_scrolled_box_stays_the_same() {
    let draw = |by: f32| {
        let mut r = Renderer::new(theme::SANS, 16.0.into());
        let border = Border {
            color: Color::BLACK,
            width: 1.5,
            radius: 9.0.into(),
        };
        let quad = Quad {
            bounds: at(20.3, 10.7, 100.1, 40.6) + Vector::new(0.0, by),
            border,
            ..Quad::default()
        };
        r.fill_quad(quad, Color::from_rgb8(20, 120, 220));
        let mut pixels = Pixels::new(Size::new(200.0, 200.0), 1.0);
        pixels.draw(&mut r, &[at(0.0, 0.0, 200.0, 200.0)]);
        pixels.of
    };
    let (still, moved) = (draw(0.0), draw(90.0));
    assert_eq!(still[..110 * 800], moved[90 * 800..]);
}

/// An image fills the whole pixels nearest to its box, and none beside them.
#[test]
fn an_image_fills_its_box() {
    let handle = image::Handle::from_rgba(2, 1, vec![255, 0, 0, 255, 0, 0, 255, 255]);
    let mut r = Renderer::new(theme::SANS, 16.0.into());
    let image = image::Image::new(handle).filter_method(image::FilterMethod::Nearest);
    let bounds = at(10.3, 5.0, 20.0, 10.0);
    r.draw_image(image, bounds, bounds);
    let mut pixels = Pixels::new(Size::new(40.0, 20.0), 1.0);
    pixels.draw(&mut r, &[at(0.0, 0.0, 40.0, 20.0)]);
    let (red, blue, page) = ([255, 0, 0], [0, 0, 255], [255; 3]);
    let row = [9, 10, 19, 20, 29, 30].map(|x| pixels.at(x, 5));
    assert_eq!(row, [page, red, red, blue, blue, page]);
    assert_eq!([4, 14, 15].map(|y| pixels.at(10, y)), [page, red, page]);
}

/// Prints how long a wheel step takes at 3840x2160 and a scale of 2, from its event to the last
/// pixel in memory. Handing the window's pixels to the system comes on top.
/// `cargo test --release --manifest-path crates/reims-ctl-gui/Cargo.toml --lib -- --ignored
/// --nocapture time_a_wheel_step` runs it.
#[test]
#[ignore = "it measures, and holds nothing"]
fn time_a_wheel_step() {
    for (name, mut app) in pages::all(Mode::Dark, None) {
        // The pages longer than such a window.
        if !["13-create-size-more", "31-settings-all"].contains(&name) {
            continue;
        }
        app.size = HD.size();
        let theme = app.theme();
        let style = renderer::Style {
            text_color: theme::tones(&theme).text,
        };
        let mut r = Renderer::new(theme::SANS, 16.0.into());
        let mut ui: UserInterface<'_, Message, iced::Theme, Renderer> =
            UserInterface::build(app.view(), app.size, Cache::default(), &mut r);
        let mut pixels = Pixels::new(app.size, 2.0);
        ui.draw(&mut r, &theme, &style, mouse::Cursor::Unavailable);
        pixels.draw(&mut r, &[HD]);
        let mut last = r.layers().to_vec();
        let at = Point::new(app.size.width * 0.6, app.size.height * 0.5);
        let cursor = mouse::Cursor::Available(at);
        let mut took = Vec::new();
        for step in 0..100 {
            // Two down and two up, so that each of them moves the page.
            let y = if step % 4 < 2 { -1.0 } else { 1.0 };
            let delta = ScrollDelta::Lines { x: 0.0, y };
            let event = Event::Mouse(mouse::Event::WheelScrolled { delta });
            let mut said = Vec::new();
            let start = std::time::Instant::now();
            ui.update(&[event], cursor, &mut r, &mut clipboard::Null, &mut said);
            ui.draw(&mut r, &theme, &style, cursor);
            let changes = damage::diff(&last, r.layers(), |l| vec![l.bounds], Layer::damage);
            last = r.layers().to_vec();
            pixels.draw(&mut r, &regions(changes, HD));
            took.push(start.elapsed());
        }
        took.sort();
        println!("{name}: {:?}, one in 20 over {:?}", took[50], took[95]);
    }
}
