//! What the changes of ours in iced's renderer (vendor/iced_tiny_skia) are held to.

use crate::app::{App, Message, WINDOW};
use crate::{pages, theme};
use iced::advanced::{clipboard, renderer};
use iced::mouse::{self, ScrollDelta};
use iced::theme::Mode;
use iced::{Event, Point, Rectangle, Size};
use iced_test::renderer::graphics::damage;
use iced_test::runtime::{UserInterface, user_interface::Cache};
use iced_tiny_skia::{Layer, Renderer, window::compositor::regions};
use reims_ctl::desktop::samples;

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

    // What is out of the window, or no whole pixel large, is not drawn.
    let out = at(1900.0, 0.0, 200.0, 40.0);
    assert_eq!(regions(vec![out], HD), [at(1900.0, 0.0, 20.0, 40.0)]);
    assert!(regions(vec![at(0.0, 2000.0, 9.0, 9.0), at(5.0, 5.0, 0.5, 9.0)], HD).is_empty());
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
