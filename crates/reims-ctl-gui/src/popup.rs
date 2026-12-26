//! A context menu ([`Popup`]): rows of text at the pointer, over the whole window, which work as a
//! desktop's own menu does.
//!
//! It lies over the page as a layer that is always there, for it hears of the right button before
//! the page does, and so knows where in the window a menu is to open. Its sizes are between those
//! of the desktops' menus: a row is 32 pixels high in GNOME's, and about 27 in KDE's.

use crate::theme::{Tones, tones};
use iced::advanced::layout::{self, Layout};
use iced::advanced::widget::{self, Operation, Tree, Widget, tree};
use iced::advanced::{Clipboard, Renderer as _, Shell, renderer};
use iced::keyboard::{self, key::Named};
use iced::widget::{row, text};
use iced::{
    Border, Color, Element, Event, Length, Point, Rectangle, Renderer, Shadow, Size, Theme, Vector,
    border, mouse, touch, window,
};

/// A row's height, the space at each side of its words, and that about all rows.
const ROW: f32 = 28.0;
const SIDES: f32 = 12.0;
const PAD: f32 = 4.0;
/// The height of the line between two groups, with the space about it.
const LINE: f32 = 9.0;
/// The least width of a menu, and the least space to the window's edge.
const WIDTH: f32 = 168.0;
const EDGE: f32 = 4.0;
/// How far its shadow reaches, and how far down it lies.
const SHADOW: f32 = 10.0;
const DROP: f32 = 3.0;
/// How far the right button, held since it opened the menu, goes before its release picks a row.
const DRAG: f32 = 5.0;

/// A row of a menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row<'a> {
    Entry {
        label: &'a str,
        /// Whether it can be picked; one that can't is grey.
        on: bool,
        /// What to do first, beside one that can't.
        first: Option<&'a str>,
    },
    /// A line between two groups.
    Line,
}

/// What the person did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Did {
    /// Pressed the right button there, which opens the menu of what is there, if it has one.
    Pointed(Point),
    /// Picked the row of that place, which closes the menu.
    Picked(usize),
    Closed,
}

/// A window's context menu, open or not.
pub struct Popup<'a, Message> {
    /// Tells one opening from the next, and where it opened.
    open: Option<(u64, Point)>,
    rows: Vec<(Row<'a>, Element<'a, Message>)>,
    on: fn(Did) -> Message,
}

/// The layer with no menu open.
pub fn closed<'a, Message>(on: fn(Did) -> Message) -> Popup<'a, Message> {
    Popup {
        open: None,
        rows: Vec::new(),
        on,
    }
}

/// The layer with the menu of `rows` open for the pointer at `at`. `id` is another at each opening.
pub fn open<'a, Message: 'a>(
    id: u64,
    at: Point,
    rows: impl IntoIterator<Item = Row<'a>>,
    on: fn(Did) -> Message,
) -> Popup<'a, Message> {
    let words = |row: Row<'a>| match row {
        Row::Entry { label, first, .. } => {
            let words = |s, size| text(s).size(size).wrapping(text::Wrapping::None);
            row![words(label, 14.0)]
                .push(first.map(|f| words(f, 12.0)))
                .spacing(18)
                .align_y(iced::Center)
                .into()
        }
        Row::Line => iced::widget::space().into(),
    };
    Popup {
        open: Some((id, at)),
        rows: rows.into_iter().map(|r| (r, words(r))).collect(),
        on,
    }
}

pub fn quad(bounds: Rectangle, border: Border) -> renderer::Quad {
    renderer::Quad {
        bounds,
        border,
        shadow: Shadow::default(),
        snap: true,
    }
}

/// Draws a box at `bounds` that lies over the page, with its shadow, and `within` in it.
pub fn raised(
    renderer: &mut Renderer,
    t: &Tones,
    bounds: Rectangle,
    within: impl FnOnce(&mut Renderer),
) {
    // A layer of its own size: what is under it is drawn again there alone as it closes.
    renderer.with_layer(bounds.expand(SHADOW + DROP), |renderer| {
        // As plain shapes: the renderer's own shadow is not kept to the part it draws again, and
        // would darken there each time.
        let steps = SHADOW as u8;
        let shares = f32::from(steps) * (f32::from(steps) + 1.0) / 2.0;
        for i in 1..=steps {
            // Fainter further out.
            let dark = Color::from_rgba(0.0, 0.0, 0.05, t.shadow * f32::from(i) / shares);
            let out = SHADOW - f32::from(i - 1);
            let shade = bounds.expand(out) + Vector::new(0.0, DROP);
            renderer.fill_quad(quad(shade, border::rounded(8.0 + out)), dark);
        }
        let edge = border::rounded(8).width(1).color(t.line);
        renderer.fill_quad(quad(bounds, edge), t.raised);
        within(renderer);
    });
}

#[derive(Debug, Default)]
struct State {
    id: Option<u64>,
    /// The row the pointer is on, or the arrow keys went to.
    lit: Option<usize>,
    /// A button went down on the menu, whose release picks the row it is on.
    pressed: bool,
    /// The right button that opened it is down still.
    held: bool,
    /// It is closed, though the page did not hear of it yet: nothing more is picked.
    over: bool,
}

/// Where a menu of `size` lies in the window `room` for the pointer at `at`: below and right of it,
/// or above and left where it has no room there, and whole inside the window in any case.
fn place(at: Point, size: Size, room: Size) -> Point {
    let along = |at: f32, long: f32, room: f32| {
        let last = room - EDGE - long;
        let start = if at <= last || at - long < EDGE {
            at
        } else {
            at - long
        };
        start.min(last).max(EDGE)
    };
    Point::new(
        along(at.x, size.width, room.width),
        along(at.y, size.height, room.height),
    )
}

/// The next row to pick from `lit`, down or up, round at the ends.
fn next(rows: &[bool], lit: Option<usize>, down: bool) -> Option<usize> {
    let n = rows.len();
    let from = match (lit, down) {
        (Some(i), _) => i,
        (None, true) => n.checked_sub(1)?,
        (None, false) => 0,
    };
    (1..=n)
        .map(|k| if down { from + k } else { from + n - k } % n)
        .find(|&i| rows[i])
}

impl<Message> Popup<'_, Message> {
    fn can(&self) -> Vec<bool> {
        let on = |r: &(Row<'_>, _)| matches!(r.0, Row::Entry { on: true, .. });
        self.rows.iter().map(on).collect()
    }

    /// The menu's own bounds, and each row's.
    fn parts(layout: Layout<'_>) -> Option<(Rectangle, Vec<Rectangle>)> {
        let menu = layout.children().next()?;
        Some((menu.bounds(), menu.children().map(|r| r.bounds()).collect()))
    }
}

impl<Message> Widget<Message, Theme, Renderer> for Popup<'_, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State {
            id: self.open.map(|o| o.0),
            ..State::default()
        })
    }

    fn children(&self) -> Vec<Tree> {
        self.rows.iter().map(|r| Tree::new(&r.1)).collect()
    }

    fn diff(&self, tree: &mut Tree) {
        let words: Vec<_> = self.rows.iter().map(|r| r.1.as_widget()).collect();
        tree.diff_children(&words);
        let state = tree.state.downcast_mut::<State>();
        let id = self.open.map(|o| o.0);
        if state.id != id {
            *state = State {
                id,
                held: state.held,
                ..State::default()
            };
        }
    }

    fn size(&self) -> Size<Length> {
        Size::new(Length::Fill, Length::Fill)
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        let room = limits.max();
        let Some((_, at)) = self.open else {
            return layout::Node::new(room);
        };
        let loose = layout::Limits::new(Size::ZERO, room);
        let words: Vec<layout::Node> = (self.rows.iter_mut().zip(&mut tree.children))
            .map(|((_, words), tree)| words.as_widget_mut().layout(tree, renderer, &loose))
            .collect();
        let widest = (words.iter()).fold(0.0, |w: f32, n| w.max(n.size().width));
        let wide = (widest + 2.0 * SIDES).ceil().max(WIDTH - 2.0 * PAD);
        let mut y = PAD;
        let rows = self.rows.iter().zip(words).map(|((row, _), words)| {
            let high = match row {
                Row::Entry { .. } => ROW,
                Row::Line => LINE,
            };
            let down = (high - words.size().height) / 2.0;
            let words = words.move_to(Point::new(SIDES, down));
            let node = layout::Node::with_children(Size::new(wide, high), vec![words]);
            let node = node.move_to(Point::new(PAD, y));
            y += high;
            node
        });
        let rows = rows.collect();
        let size = Size::new(wide + 2.0 * PAD, y + PAD);
        let menu = layout::Node::with_children(size, rows).move_to(place(at, size, room));
        layout::Node::with_children(room, vec![menu])
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        let Some(menu) = layout.children().next() else {
            return;
        };
        operation.container(None::<&widget::Id>, menu.bounds());
        operation.traverse(&mut |operation| {
            let rows = self.rows.iter_mut().zip(&mut tree.children);
            for (((_, words), tree), row) in rows.zip(menu.children()) {
                (words.as_widget_mut()).operate(tree, row.child(0), renderer, operation);
            }
        });
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        _viewport: &Rectangle,
    ) {
        use mouse::Button::{Left, Right};
        let state = tree.state.downcast_mut::<State>();
        let is_open = self.open.is_some() && !state.over;
        let Some((menu, rows)) = Self::parts(layout).filter(|_| is_open) else {
            match event {
                Event::Mouse(mouse::Event::ButtonPressed(Right)) => {
                    state.held = true;
                    if let Some(at) = cursor.position() {
                        shell.publish((self.on)(Did::Pointed(at)));
                    }
                }
                Event::Mouse(mouse::Event::ButtonReleased(Right)) => state.held = false,
                // The second click of two on an entry is not the page's.
                Event::Mouse(mouse::Event::ButtonPressed(_) | mouse::Event::ButtonReleased(_))
                | Event::Touch(_)
                | Event::Keyboard(_)
                    if self.open.is_some() =>
                {
                    shell.capture_event();
                }
                _ => {}
            }
            return;
        };
        let can = self.can();
        let on = rows.iter().position(|r| cursor.is_over(*r));
        let over = on.filter(|&i| can[i]);
        let inside = cursor.is_over(menu);
        let was = state.lit;
        // What is picked, whether the menu closes, and whether the page hears of the event too.
        let mut picked = None;
        let (mut closes, mut passes) = (false, false);
        match event {
            Event::Mouse(mouse::Event::CursorMoved { .. })
            | Event::Touch(touch::Event::FingerMoved { .. }) => state.lit = over,
            Event::Mouse(mouse::Event::CursorLeft) => state.lit = None,
            Event::Mouse(mouse::Event::ButtonPressed(_))
            | Event::Touch(touch::Event::FingerPressed { .. })
                if inside =>
            {
                state.pressed = true;
                state.lit = over;
            }
            Event::Mouse(mouse::Event::ButtonPressed(Right)) => {
                // The menu of what is there opens in its place.
                (closes, passes) = (true, true);
                state.held = true;
                if let Some(at) = cursor.position() {
                    shell.publish((self.on)(Did::Pointed(at)));
                }
            }
            Event::Mouse(mouse::Event::ButtonPressed(_))
            | Event::Touch(touch::Event::FingerPressed { .. }) => closes = true,
            Event::Mouse(mouse::Event::ButtonReleased(button @ (Left | Right))) => {
                // Held since it opened, a button picks where it was taken to a row.
                let far = |(_, at): (u64, Point)| cursor.position().map(|p| p.distance(at));
                let dragged = self.open.and_then(far).is_some_and(|d| d >= DRAG);
                if state.pressed || (*button == Right && state.held && dragged) {
                    picked = over;
                }
                state.pressed = false;
                state.held &= *button != Right;
            }
            Event::Touch(touch::Event::FingerLifted { .. }) => {
                picked = over.filter(|_| state.pressed);
                state.pressed = false;
            }
            Event::Mouse(mouse::Event::WheelScrolled { .. })
            | Event::Window(window::Event::Unfocused | window::Event::Resized(_)) => {
                (closes, passes) = (true, true);
            }
            Event::Keyboard(keyboard::Event::KeyPressed { key, repeat, .. }) => match key {
                keyboard::Key::Named(Named::ArrowDown) => state.lit = next(&can, was, true),
                keyboard::Key::Named(Named::ArrowUp) => state.lit = next(&can, was, false),
                keyboard::Key::Named(Named::Home) => state.lit = next(&can, None, true),
                keyboard::Key::Named(Named::End) => state.lit = next(&can, None, false),
                keyboard::Key::Named(Named::Enter | Named::Space) if !repeat => picked = was,
                keyboard::Key::Named(Named::Escape) => closes = true,
                _ => {}
            },
            _ => passes = true,
        }
        if let Some(i) = picked {
            shell.publish((self.on)(Did::Picked(i)));
        } else if closes {
            shell.publish((self.on)(Did::Closed));
        }
        state.over = closes || picked.is_some();
        if state.over || state.lit != was {
            shell.request_redraw();
        }
        if !passes {
            shell.capture_event();
        }
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let state = tree.state.downcast_ref::<State>();
        let Some((menu, rows)) = Self::parts(layout).filter(|_| !state.over) else {
            return;
        };
        let t = tones(theme);
        raised(renderer, t, menu, |renderer| {
            for (i, (row, words)) in self.rows.iter().enumerate() {
                let bounds = rows[i];
                let Row::Entry { on, .. } = row else {
                    let line = Rectangle {
                        x: menu.x + 1.0,
                        y: bounds.y + (LINE / 2.0).floor(),
                        width: menu.width - 2.0,
                        height: 1.0,
                    };
                    renderer.fill_quad(quad(line, border::rounded(0)), t.line);
                    continue;
                };
                if state.lit == Some(i) {
                    renderer.fill_quad(quad(bounds, border::rounded(5)), t.lit);
                }
                let words_at = layout.child(0).child(i).child(0);
                let text_color = if *on {
                    t.text
                } else {
                    t.quiet.scale_alpha(0.6)
                };
                let style = renderer::Style { text_color };
                let widget = words.as_widget();
                widget.draw(
                    &tree.children[i],
                    renderer,
                    theme,
                    &style,
                    words_at,
                    cursor,
                    viewport,
                );
            }
        });
    }

    /// Over the whole window while it is open, by which nothing under it stands out as the pointer
    /// passes; an arrow, as over a desktop's menus.
    fn mouse_interaction(
        &self,
        tree: &Tree,
        _layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
        _renderer: &Renderer,
    ) -> mouse::Interaction {
        if self.open.is_some() && !tree.state.downcast_ref::<State>().over {
            mouse::Interaction::Idle
        } else {
            mouse::Interaction::None
        }
    }
}

impl<'a, Message: 'a> From<Popup<'a, Message>> for Element<'a, Message> {
    fn from(p: Popup<'a, Message>) -> Self {
        Element::new(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_menu_opens_at_the_pointer_and_stays_inside_the_window() {
        let (size, room) = (Size::new(170.0, 130.0), Size::new(780.0, 540.0));
        let at = |x, y| place(Point::new(x, y), size, room);
        assert_eq!(at(100.0, 100.0), Point::new(100.0, 100.0));
        // Left of the pointer, and above it.
        assert_eq!(at(700.0, 100.0), Point::new(530.0, 100.0));
        assert_eq!(at(100.0, 500.0), Point::new(100.0, 370.0));
        // Whole in a window that has room on neither side of the pointer.
        let small = place(Point::new(90.0, 90.0), size, Size::new(200.0, 160.0));
        assert_eq!(small, Point::new(26.0, 26.0));
        assert_eq!(at(0.0, 0.0), Point::new(EDGE, EDGE));
    }

    #[test]
    fn the_arrow_keys_pass_what_can_not_be_picked() {
        let rows = [false, true, false, true];
        assert_eq!(next(&rows, None, true), Some(1));
        assert_eq!(next(&rows, Some(1), true), Some(3));
        assert_eq!(next(&rows, Some(3), true), Some(1));
        assert_eq!(next(&rows, None, false), Some(3));
        assert_eq!(next(&rows, Some(1), false), Some(3));
        assert_eq!(next(&[false, false], None, true), None);
        assert_eq!(next(&[], None, true), None);
        assert_eq!(next(&[], None, false), None);
    }
}
