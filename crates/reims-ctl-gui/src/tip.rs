//! What a page does not say, a rest of the pointer away ([`Tip`]): what a label means behind the
//! small "?" beside it ([`more`]), why a grey button can't be pressed on the button itself
//! ([`why`]), and the whole of what is cut off for want of room on what is left ([`whole`]).
//!
//! It opens where the pointer rests on it for a moment, at a click, which keeps it open until the
//! next one, and with the keyboard's focus. Escape closes it before it closes the page. One is open
//! at a time: the last.

use crate::popup::{quad, raised};
use crate::theme::{STRONG, Tones, tones};
use iced::advanced::layout::{self, Layout};
use iced::advanced::widget::{Operation, Tree, Widget, operation::Focusable, tree};
use iced::advanced::{Clipboard, Renderer as _, Shell, overlay, renderer};
use iced::keyboard::{self, key::Named};
use iced::time::{Duration, Instant};
use iced::widget::{container, text};
use iced::{
    Color, Element, Event, Length, Point, Rectangle, Renderer, Size, Theme, Vector, border, mouse,
    touch, window,
};
use std::cell::Cell;

/// How long the pointer rests before it opens.
pub const REST: Duration = Duration::from_millis(400);
/// The most width of its words, the space about them, and that to what it is of and to the
/// window's edge.
const WIDTH: f32 = 320.0;
const PAD: f32 = 12.0;
const GAP: f32 = 6.0;
const EDGE: f32 = 8.0;
/// The mark's width, and that of the circle in it.
pub const MARK: f32 = 22.0;
const CIRCLE: f32 = 16.0;

/// `content`, and words about it that open over the page.
pub struct Tip<'a, Message> {
    content: Element<'a, Message>,
    said: String,
    words: Element<'a, Message>,
    of: Of,
}

/// What it is about, and so what of its own it draws and takes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Of {
    /// The "?".
    Mark,
    /// A grey button.
    Grey,
    /// A line that is cut off: it opens to the pointer alone, and its content takes the rest.
    Cut,
}

/// A small "?" that says `said`.
pub fn more<'a, Message: 'a>(said: impl Into<String>) -> Element<'a, Message> {
    let mark = text("?").font(STRONG).size(11).line_height(1.0);
    tip(container(mark).center(MARK), said.into(), Of::Mark)
}

/// `content`, a grey button, which says `said`, why it is grey.
pub fn why<'a, Message: 'a>(
    content: impl Into<Element<'a, Message>>,
    said: impl Into<String>,
) -> Element<'a, Message> {
    tip(content, said.into(), Of::Grey)
}

/// `content`, whose words are cut off, which says all of them, `said`.
pub fn whole<'a, Message: 'a>(
    content: impl Into<Element<'a, Message>>,
    said: impl Into<String>,
) -> Element<'a, Message> {
    tip(content, said.into(), Of::Cut)
}

fn tip<'a, Message: 'a>(
    content: impl Into<Element<'a, Message>>,
    said: String,
    of: Of,
) -> Element<'a, Message> {
    let words = text(said.clone())
        .size(13)
        .line_height(1.45)
        .wrapping(text::Wrapping::WordOrGlyph);
    Element::new(Tip {
        content: content.into(),
        said,
        words: words.into(),
        of,
    })
}

thread_local! {
    /// The number of the last one that opened: an earlier one is closed.
    static LAST: Cell<u64> = const { Cell::new(0) };
}

/// Why it is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum By {
    Rest,
    Click,
    Focus,
}

/// Where one stands. An [`Operation`] finds it as its custom state.
#[derive(Debug, Default)]
pub struct State {
    said: String,
    /// Since when the pointer is on it.
    since: Option<Instant>,
    /// Why it is open, and its number in [`LAST`].
    open: Option<(By, u64)>,
    focused: bool,
    /// The focus just came: it opens at the next event. An [`Operation`] opens nothing itself, as
    /// the window's layers are laid out for what was open before it.
    called: bool,
    /// As last drawn: whether it is open, the pointer is on it, and it has the focus.
    drawn: (bool, bool, bool),
}

impl State {
    /// What it says once it is open.
    pub fn said(&self) -> &str {
        &self.said
    }

    pub fn is_open(&self) -> bool {
        self.open.is_some_and(|(_, n)| n == LAST.get())
    }

    fn open(&mut self, by: By) {
        LAST.set(LAST.get() + 1);
        self.open = Some((by, LAST.get()));
    }
}

impl Focusable for State {
    fn is_focused(&self) -> bool {
        self.focused
    }

    fn focus(&mut self) {
        self.focused = true;
        self.called = true;
    }

    fn unfocus(&mut self) {
        self.focused = false;
        self.called = false;
        self.open = None;
    }
}

impl<Message> Widget<Message, Theme, Renderer> for Tip<'_, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State {
            said: self.said.clone(),
            ..State::default()
        })
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content), Tree::new(&self.words)]
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(&[self.content.as_widget(), self.words.as_widget()]);
        let state = tree.state.downcast_mut::<State>();
        // Another's words, on a page that took this one's place.
        if state.said != self.said {
            *state = State {
                said: self.said.clone(),
                ..State::default()
            };
        }
    }

    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        let content = self.content.as_widget_mut();
        content.layout(&mut tree.children[0], renderer, limits)
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        let state = tree.state.downcast_mut::<State>();
        if self.of != Of::Cut {
            operation.focusable(None, layout.bounds(), state);
        }
        operation.custom(None, layout.bounds(), state);
        let content = self.content.as_widget_mut();
        content.operate(&mut tree.children[0], layout, renderer, operation);
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        let content = self.content.as_widget_mut();
        content.update(
            &mut tree.children[0],
            event,
            layout,
            cursor,
            renderer,
            clipboard,
            shell,
            viewport,
        );
        let state = tree.state.downcast_mut::<State>();
        let shown = layout.bounds().intersection(viewport);
        let over = shown.is_some_and(|b| cursor.is_over(b));
        let taken = self.of == Of::Cut;
        let was = state.is_open();
        if std::mem::take(&mut state.called) {
            state.open(By::Focus);
        }
        match event {
            Event::Mouse(mouse::Event::ButtonPressed(button)) => {
                let on =
                    over && !taken && *button == mouse::Button::Left && !shell.is_event_captured();
                state.pressed(on);
                if on {
                    shell.capture_event();
                }
            }
            Event::Touch(touch::Event::FingerPressed { .. }) => {
                let on = over && !taken && !shell.is_event_captured();
                state.pressed(on);
                if on {
                    shell.capture_event();
                }
            }
            Event::Keyboard(keyboard::Event::KeyPressed {
                key: keyboard::Key::Named(Named::Escape),
                ..
            }) if was && !shell.is_event_captured() => {
                state.open = None;
                shell.capture_event();
            }
            Event::Keyboard(keyboard::Event::KeyPressed {
                key: keyboard::Key::Named(Named::Enter | Named::Space),
                repeat: false,
                ..
            }) if state.focused && !shell.is_event_captured() => {
                match was {
                    true => state.open = None,
                    false => state.open(By::Focus),
                }
                shell.capture_event();
            }
            Event::Window(window::Event::Unfocused) => (state.open, state.since) = (None, None),
            Event::Window(window::Event::RedrawRequested(now)) => state.rests(over, *now),
            _ => {}
        }
        match (over, state.since) {
            (true, None) => state.since = Some(Instant::now()),
            (false, Some(_)) => {
                state.since = None;
                if matches!(state.open, Some((By::Rest, _))) {
                    state.open = None;
                }
            }
            _ => {}
        }
        // One whose place is scrolled out of sight goes with it.
        if shown.is_none() && !state.focused {
            state.open = None;
        }
        if let Some(since) = state.since.filter(|_| state.open.is_none()) {
            shell.request_redraw_at(since + REST);
        }
        if state.is_open() != was {
            shell.invalidate_layout();
        }
        let now = (state.is_open(), over, state.focused);
        if matches!(event, Event::Window(window::Event::RedrawRequested(_))) && now.0 == was {
            state.drawn = now;
        } else if state.drawn != now {
            state.drawn = now;
            shell.request_redraw();
        }
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let state = tree.state.downcast_ref::<State>();
        let t = tones(theme);
        let (_, over, _) = state.drawn;
        let bounds = layout.bounds();
        let mut style = *style;
        if self.of == Of::Mark {
            let lit = over || state.is_open();
            let color = if lit { t.text } else { t.quiet };
            style.text_color = color;
            let at = bounds.center() - Vector::new(CIRCLE / 2.0, CIRCLE / 2.0);
            let circle = Rectangle::new(at, Size::new(CIRCLE, CIRCLE));
            let edge = border::rounded(CIRCLE / 2.0).width(1).color(color);
            renderer.fill_quad(quad(circle, edge), Color::TRANSPARENT);
        }
        let content = self.content.as_widget();
        content.draw(
            &tree.children[0],
            renderer,
            theme,
            &style,
            layout,
            cursor,
            viewport,
        );
        if state.focused {
            let round = if self.of == Of::Mark { MARK / 2.0 } else { 8.0 };
            let ring = border::rounded(round).width(2).color(t.accent_text);
            renderer.fill_quad(quad(bounds, ring), Color::TRANSPARENT);
        }
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        let shown = layout.bounds().intersection(viewport);
        if self.of == Of::Mark && shown.is_some_and(|b| cursor.is_over(b)) {
            return mouse::Interaction::Pointer;
        }
        let content = self.content.as_widget();
        content.mouse_interaction(&tree.children[0], layout, cursor, viewport, renderer)
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let of = layout.bounds() + translation;
        let is_open = tree.state.downcast_ref::<State>().is_open() && of.intersects(viewport);
        let [content, words] = &mut tree.children[..] else {
            return None;
        };
        let within = self.content.as_widget_mut();
        // What its content opens, as a list, comes before the words.
        let opened = within.overlay(content, layout, renderer, viewport, translation);
        if opened.is_none() && is_open {
            return Some(overlay::Element::new(Box::new(Open {
                words: &mut self.words,
                tree: words,
                of,
            })));
        }
        opened
    }
}

impl State {
    /// A press, `on` it or elsewhere: it opens it to stay, or closes it.
    fn pressed(&mut self, on: bool) {
        let stays = self.is_open() && matches!(self.open, Some((By::Click, _)));
        self.focused = false;
        self.open = None;
        if on && !stays {
            self.open(By::Click);
        }
    }

    /// Opens it where the pointer, `over` it, rested long enough by `now`.
    fn rests(&mut self, over: bool, now: Instant) {
        let rested = self.since.is_some_and(|s| now >= s + REST);
        if over && rested && self.open.is_none() {
            self.open(By::Rest);
        }
    }
}

/// Where words of `size` go in the window `room`, of what lies at `of`: below it, or above where
/// that has more room, and whole inside the window in any case.
fn place(of: Rectangle, size: Size, room: Size) -> Point {
    let last = |room: f32, long: f32| (room - EDGE - long).max(EDGE);
    let below = of.y + of.height + GAP;
    let above = of.y - GAP - size.height;
    let y = if below > last(room.height, size.height) && above >= EDGE {
        above
    } else {
        below
    };
    // The words begin a little left of the middle of what they are about.
    let x = of.center_x() - of.width.min(MARK) / 2.0 - PAD;
    Point::new(
        x.clamp(EDGE, last(room.width, size.width)),
        y.clamp(EDGE, last(room.height, size.height)),
    )
}

/// The open words, over the window.
struct Open<'a, 'b, Message> {
    words: &'b mut Element<'a, Message>,
    tree: &'b mut Tree,
    of: Rectangle,
}

impl<Message> overlay::Overlay<Message, Theme, Renderer> for Open<'_, '_, Message> {
    fn layout(&mut self, renderer: &Renderer, room: Size) -> layout::Node {
        let most = Size::new(WIDTH.min(room.width - 2.0 * (EDGE + PAD)), f32::INFINITY);
        let limits = layout::Limits::new(Size::ZERO, most);
        let words = (self.words.as_widget_mut()).layout(self.tree, renderer, &limits);
        let size = words.size().expand(Size::new(2.0 * PAD, 2.0 * PAD - 4.0));
        let words = words.move_to(Point::new(PAD, PAD - 2.0));
        layout::Node::with_children(size, vec![words]).move_to(place(self.of, size, room))
    }

    fn operate(&mut self, layout: Layout<'_>, renderer: &Renderer, operation: &mut dyn Operation) {
        let words = self.words.as_widget_mut();
        words.operate(self.tree, layout.child(0), renderer, operation);
    }

    fn draw(
        &self,
        renderer: &mut Renderer,
        theme: &Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) {
        let t: &Tones = tones(theme);
        let style = renderer::Style { text_color: t.text };
        let all = Rectangle::with_size(Size::INFINITE);
        raised(renderer, t, layout.bounds(), |renderer| {
            let (words, at) = (self.words.as_widget(), layout.child(0));
            words.draw(self.tree, renderer, theme, &style, at, cursor, &all);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_words_stay_inside_the_window() {
        let room = Size::new(780.0, 540.0);
        let size = Size::new(344.0, 120.0);
        let at = |x, y| {
            let of = Rectangle::new(Point::new(x, y), Size::new(MARK, MARK));
            Rectangle::new(place(of, size, room), size)
        };
        let below = at(300.0, 100.0);
        assert!(below.y > 122.0 && below.x < 311.0 && below.x > 270.0);
        let above = at(300.0, 500.0);
        assert!(above.y + above.height < 500.0);
        for (x, y) in [(0.0, 0.0), (758.0, 10.0), (758.0, 518.0), (0.0, 518.0)] {
            let b = at(x, y);
            assert!(b.x >= EDGE && b.y >= EDGE, "{b:?}");
            assert!(b.x + b.width <= room.width - EDGE, "{b:?}");
            assert!(b.y + b.height <= room.height - EDGE, "{b:?}");
        }
    }
}
