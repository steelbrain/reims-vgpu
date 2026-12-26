//! The widgets iced has not: a button the keyboard reaches ([`Press`]), a list to pick from that it
//! reaches too ([`Keyed`]), a question's text field that Escape cancels ([`Asked`]), and a page that
//! takes nothing while a question lies over it ([`Inert`]). [`crate::popup`] is a fifth.

use crate::theme::{Tones, tones};
use iced::advanced::layout::{self, Layout};
use iced::advanced::widget::{self, Operation, Tree, Widget, operation::Focusable, tree};
use iced::advanced::{Clipboard, Renderer as _, Shell, overlay, renderer};
use iced::keyboard::{self, key};
use iced::{
    Border, Color, Element, Event, Length, Padding, Rectangle, Renderer, Shadow, Size, Theme,
    Vector, border, mouse, touch, window,
};

/// How a button looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// The one thing to do next: the accent.
    Main,
    Plain,
    /// It loses something for good.
    Grave,
    /// Text alone, until the pointer is on it.
    Quiet,
    /// A row to pick, picked or not.
    Row(bool),
    /// A switch, on or off: its content draws it.
    Bare,
}

/// A button: the pointer presses it, and so do Enter and Space while it has the keyboard's focus,
/// which Tab brings and a ring shows.
pub struct Press<'a, Message> {
    content: Element<'a, Message>,
    on_press: Option<Message>,
    on_right: Option<Message>,
    look: Look,
    padding: Padding,
    width: Length,
    id: Option<widget::Id>,
}

/// `content` as a button of `look`, which does nothing until [`Press::on`].
pub fn press<'a, Message>(
    look: Look,
    content: impl Into<Element<'a, Message>>,
) -> Press<'a, Message> {
    Press {
        content: content.into(),
        on_press: None,
        on_right: None,
        look,
        padding: match look {
            Look::Bare => Padding::ZERO,
            Look::Quiet => [7, 10].into(),
            Look::Row(_) => [10, 14].into(),
            _ => [9, 18].into(),
        },
        width: Length::Shrink,
        id: None,
    }
}

impl<'a, Message> Press<'a, Message> {
    pub fn on(mut self, message: Message) -> Self {
        self.on_press = Some(message);
        self
    }

    pub fn on_maybe(mut self, message: Option<Message>) -> Self {
        self.on_press = message;
        self
    }

    /// Says `message` as the mouse's right button goes down on it.
    pub fn on_right(mut self, message: Message) -> Self {
        self.on_right = Some(message);
        self
    }

    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    /// Has its content in the middle of it.
    pub fn centered(mut self) -> Self
    where
        Message: 'a,
    {
        self.content = iced::widget::container(self.content)
            .center_x(Length::Fill)
            .into();
        self
    }

    pub fn padding(mut self, padding: impl Into<Padding>) -> Self {
        self.padding = padding.into();
        self
    }

    pub fn id(mut self, id: impl Into<widget::Id>) -> Self {
        self.id = Some(id.into());
        self
    }
}

#[derive(Debug, Default)]
struct State {
    focused: bool,
    /// The focus came by the keyboard, whose ring shows it.
    ring: bool,
    pressed: bool,
    /// As last drawn: whether the pointer is on it, it is held, and has the ring.
    drawn: (bool, bool, bool),
}

impl Focusable for State {
    fn is_focused(&self) -> bool {
        self.focused
    }

    fn focus(&mut self) {
        self.focused = true;
        self.ring = true;
    }

    fn unfocus(&mut self) {
        self.focused = false;
        self.ring = false;
    }
}

/// A button's background, text and border.
fn drawn(
    look: Look,
    t: &Tones,
    on: bool,
    over: bool,
    held: bool,
) -> (Option<Color>, Color, Border) {
    let round = border::rounded(8);
    let lined = round.width(1).color(t.line);
    let lit = over || held;
    let (background, text, border) = match look {
        Look::Main => (
            Some(if lit { t.accent_hover } else { t.accent }),
            t.on_accent,
            round,
        ),
        Look::Plain => (Some(if lit { t.hover } else { t.raised }), t.text, lined),
        Look::Grave => (
            Some(if lit { t.hover } else { t.raised }),
            t.bad,
            round.width(1).color(t.bad),
        ),
        Look::Quiet => (lit.then_some(t.hover), t.text, round),
        Look::Row(true) => (Some(t.hover), t.text, round.width(1).color(t.accent_text)),
        Look::Row(false) => (lit.then_some(t.hover), t.text, lined),
        Look::Bare => (None, t.text, border::rounded(12)),
    };
    if on {
        return (background, text, border);
    }
    let faint = |c: Color| c.scale_alpha(0.45);
    (
        background.map(faint),
        faint(text),
        border.color(faint(border.color)),
    )
}

impl<Message: Clone> Widget<Message, Theme, Renderer> for Press<'_, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::default())
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_ref(&self.content));
    }

    fn size(&self) -> Size<Length> {
        Size::new(self.width, Length::Shrink)
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        layout::padded(limits, self.width, Length::Shrink, self.padding, |limits| {
            self.content
                .as_widget_mut()
                .layout(&mut tree.children[0], renderer, limits)
        })
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        if self.on_press.is_some() {
            let state = tree.state.downcast_mut::<State>();
            operation.focusable(self.id.as_ref(), layout.bounds(), state);
        }
        operation.container(self.id.as_ref(), layout.bounds());
        operation.traverse(&mut |operation| {
            self.content.as_widget_mut().operate(
                &mut tree.children[0],
                layout.child(0),
                renderer,
                operation,
            );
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
        viewport: &Rectangle,
    ) {
        let state = tree.state.downcast_mut::<State>();
        let shown = layout.bounds().intersection(viewport);
        let over = shown.is_some_and(|b| cursor.is_over(b));
        if let Some(message) = &self.on_right
            && matches!(
                event,
                Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Right))
            )
            && over
            && !shell.is_event_captured()
        {
            shell.publish(message.clone());
            shell.capture_event();
        }
        if let Some(message) = &self.on_press {
            match event {
                Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
                | Event::Touch(touch::Event::FingerPressed { .. }) => {
                    state.pressed = over && !shell.is_event_captured();
                    state.focused = state.pressed;
                    state.ring = false;
                    if state.pressed {
                        shell.capture_event();
                    }
                }
                Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left))
                | Event::Touch(touch::Event::FingerLifted { .. })
                    if state.pressed =>
                {
                    state.pressed = false;
                    if over {
                        shell.publish(message.clone());
                    }
                    shell.capture_event();
                }
                Event::Touch(touch::Event::FingerLost { .. }) => state.pressed = false,
                Event::Keyboard(keyboard::Event::KeyPressed {
                    key: keyboard::Key::Named(key::Named::Enter | key::Named::Space),
                    repeat: false,
                    ..
                }) if state.focused && !shell.is_event_captured() => {
                    shell.publish(message.clone());
                    shell.capture_event();
                }
                _ => {}
            }
        } else {
            *state = State {
                drawn: state.drawn,
                ..State::default()
            };
        }
        let now = (over && self.on_press.is_some(), state.pressed, state.ring);
        if matches!(event, Event::Window(window::Event::RedrawRequested(_))) {
            state.drawn = now;
        } else if state.drawn != now {
            shell.request_redraw();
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
        let t = tones(theme);
        let (over, held, ring) = state.drawn;
        let (background, text_color, border) =
            drawn(self.look, t, self.on_press.is_some(), over, held);
        let bounds = layout.bounds();
        if background.is_some() || border.width > 0.0 {
            renderer.fill_quad(
                renderer::Quad {
                    bounds,
                    border,
                    shadow: Shadow::default(),
                    snap: true,
                },
                background.unwrap_or(Color::TRANSPARENT),
            );
        }
        self.content.as_widget().draw(
            &tree.children[0],
            renderer,
            theme,
            &renderer::Style { text_color },
            layout.child(0),
            cursor,
            viewport,
        );
        if ring {
            let main = self.look == Look::Main;
            let color = if main { t.text } else { t.accent_text };
            renderer.fill_quad(
                renderer::Quad {
                    bounds,
                    border: border::rounded(border.radius).width(2).color(color),
                    shadow: Shadow::default(),
                    snap: true,
                },
                Color::TRANSPARENT,
            );
        }
    }

    fn mouse_interaction(
        &self,
        _tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        _renderer: &Renderer,
    ) -> mouse::Interaction {
        let shown = layout.bounds().intersection(viewport);
        if self.on_press.is_some() && shown.is_some_and(|b| cursor.is_over(b)) {
            mouse::Interaction::Pointer
        } else {
            mouse::Interaction::default()
        }
    }
}

impl<'a, Message: Clone + 'a> From<Press<'a, Message>> for Element<'a, Message> {
    fn from(p: Press<'a, Message>) -> Self {
        Element::new(p)
    }
}

/// `content`, drawn and laid out as it is, which takes neither the pointer nor the keyboard.
pub struct Inert<'a, Message>(Element<'a, Message>);

/// [`Inert`] of `content`.
pub fn inert<'a, Message>(content: impl Into<Element<'a, Message>>) -> Inert<'a, Message> {
    Inert(content.into())
}

impl<Message> Widget<Message, Theme, Renderer> for Inert<'_, Message> {
    fn tag(&self) -> tree::Tag {
        self.0.as_widget().tag()
    }

    fn state(&self) -> tree::State {
        self.0.as_widget().state()
    }

    fn children(&self) -> Vec<Tree> {
        self.0.as_widget().children()
    }

    fn diff(&self, tree: &mut Tree) {
        self.0.as_widget().diff(tree);
    }

    fn size(&self) -> Size<Length> {
        self.0.as_widget().size()
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.0.as_widget_mut().layout(tree, renderer, limits)
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let away = mouse::Cursor::Unavailable;
        (self.0.as_widget()).draw(tree, renderer, theme, style, layout, away, viewport);
    }

    fn overlay<'b>(
        &'b mut self,
        _tree: &'b mut Tree,
        _layout: Layout<'b>,
        _renderer: &Renderer,
        _viewport: &Rectangle,
        _translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        None
    }
}

impl<'a, Message: 'a> From<Inert<'a, Message>> for Element<'a, Message> {
    fn from(i: Inert<'a, Message>) -> Self {
        Element::new(i)
    }
}

/// `content`, the text field of a question. iced's takes Escape, and only gives the keyboard up with
/// it: this says `cancel` then too.
pub struct Asked<'a, Message> {
    content: Element<'a, Message>,
    cancel: Message,
}

/// [`Asked`] of `content`.
pub fn asked<'a, Message>(
    content: impl Into<Element<'a, Message>>,
    cancel: Message,
) -> Asked<'a, Message> {
    let content = content.into();
    Asked { content, cancel }
}

impl<Message: Clone> Widget<Message, Theme, Renderer> for Asked<'_, Message> {
    fn tag(&self) -> tree::Tag {
        self.content.as_widget().tag()
    }

    fn state(&self) -> tree::State {
        self.content.as_widget().state()
    }

    fn children(&self) -> Vec<Tree> {
        self.content.as_widget().children()
    }

    fn diff(&self, tree: &mut Tree) {
        self.content.as_widget().diff(tree);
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
        (self.content.as_widget_mut()).layout(tree, renderer, limits)
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        (self.content.as_widget_mut()).operate(tree, layout, renderer, operation);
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
        let escape = matches!(
            event,
            Event::Keyboard(keyboard::Event::KeyPressed {
                key: keyboard::Key::Named(key::Named::Escape),
                ..
            })
        );
        let free = !shell.is_event_captured();
        (self.content.as_widget_mut()).update(
            tree, event, layout, cursor, renderer, clipboard, shell, viewport,
        );
        if escape && free && shell.is_event_captured() {
            shell.publish(self.cancel.clone());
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
        (self.content.as_widget()).draw(tree, renderer, theme, style, layout, cursor, viewport);
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        (self.content.as_widget()).mouse_interaction(tree, layout, cursor, viewport, renderer)
    }
}

impl<'a, Message: Clone + 'a> From<Asked<'a, Message>> for Element<'a, Message> {
    fn from(a: Asked<'a, Message>) -> Self {
        Element::new(a)
    }
}

/// `content`, iced's list to pick from, for the keyboard too: Tab brings it the focus, which a ring
/// shows, and Up and Down pick what is before and after the one picked. The open list is as wide as
/// its longest option asks for, to the left, and stays off the window's edges.
pub struct Keyed<'a, Message> {
    content: Element<'a, Message>,
    /// The width the list asks for.
    wide: f32,
    said: String,
    up: Option<Message>,
    down: Option<Message>,
}

/// [`Keyed`] of `content`, which shows `said`, and whose list asks for the width `wide`; `up` and `down` are what picks its neighbours.
pub fn keyed<'a, Message>(
    content: impl Into<Element<'a, Message>>,
    wide: f32,
    said: impl Into<String>,
    up: Option<Message>,
    down: Option<Message>,
) -> Keyed<'a, Message> {
    Keyed {
        content: content.into(),
        wide,
        said: said.into(),
        up,
        down,
    }
}

/// Where a [`Keyed`] stands.
#[derive(Default)]
struct Listed {
    state: State,
    /// Where its list opens at, as wide as that.
    at: layout::Node,
}

/// The least space between an open list and the window's edges.
const APART: f32 = 8.0;

/// An open list, [`APART`] from the window's upper and lower edge: `list` was told that it is that
/// much higher than it is, and is given a window without both.
struct Apart<'a, Message> {
    list: overlay::Element<'a, Message, Theme, Renderer>,
}

impl<Message> overlay::Overlay<Message, Theme, Renderer> for Apart<'_, Message> {
    fn layout(&mut self, renderer: &Renderer, room: Size) -> layout::Node {
        let room = Size::new(room.width, (room.height - 2.0 * APART).max(0.0));
        let list = self.list.as_overlay_mut().layout(renderer, room);
        list.translate(Vector::new(0.0, APART))
    }

    fn update(
        &mut self,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
    ) {
        let list = self.list.as_overlay_mut();
        list.update(event, layout, cursor, renderer, clipboard, shell);
    }

    fn mouse_interaction(
        &self,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        let list = self.list.as_overlay();
        list.mouse_interaction(layout, cursor, renderer)
    }

    fn draw(
        &self,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) {
        let list = self.list.as_overlay();
        list.draw(renderer, theme, style, layout, cursor);
    }
}

impl<Message: Clone> Widget<Message, Theme, Renderer> for Keyed<'_, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Listed>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Listed::default())
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_ref(&self.content));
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
        let inner = (self.content.as_widget_mut()).layout(&mut tree.children[0], renderer, limits);
        layout::Node::with_children(inner.size(), vec![inner])
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        _renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        let state = &mut tree.state.downcast_mut::<Listed>().state;
        operation.focusable(None, layout.bounds(), state);
        operation.text(None, layout.bounds(), &self.said);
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
        let inner = &mut tree.children[0];
        (self.content.as_widget_mut()).update(
            inner,
            event,
            layout.child(0),
            cursor,
            renderer,
            clipboard,
            shell,
            viewport,
        );
        let state = &mut tree.state.downcast_mut::<Listed>().state;
        match event {
            Event::Mouse(mouse::Event::ButtonPressed(_))
            | Event::Touch(touch::Event::FingerPressed { .. }) => state.unfocus(),
            Event::Keyboard(keyboard::Event::KeyPressed {
                key: keyboard::Key::Named(way @ (key::Named::ArrowUp | key::Named::ArrowDown)),
                ..
            }) if state.focused && !shell.is_event_captured() => {
                let to = match way {
                    key::Named::ArrowUp => &self.up,
                    _ => &self.down,
                };
                if let Some(message) = to {
                    shell.publish(message.clone());
                }
                shell.capture_event();
            }
            _ => {}
        }
        let now = (false, false, state.ring);
        if matches!(event, Event::Window(window::Event::RedrawRequested(_))) {
            state.drawn = now;
        } else if state.drawn != now {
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
        let (inner, at) = (&tree.children[0], layout.child(0));
        (self.content.as_widget()).draw(inner, renderer, theme, style, at, cursor, viewport);
        if tree.state.downcast_ref::<Listed>().state.drawn.2 {
            renderer.fill_quad(
                renderer::Quad {
                    bounds: layout.bounds(),
                    border: border::rounded(8).width(2).color(tones(theme).accent_text),
                    shadow: Shadow::default(),
                    snap: true,
                },
                Color::TRANSPARENT,
            );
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
        let (inner, at) = (&tree.children[0], layout.child(0));
        (self.content.as_widget()).mouse_interaction(inner, at, cursor, viewport, renderer)
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let at = &mut tree.state.downcast_mut::<Listed>().at;
        let of = layout.bounds();
        let right = of.x + of.width;
        let wide = self.wide.min(right - APART).max(of.width);
        *at = layout::Node::new(Size::new(wide, of.height)).move_to((right - wide, of.y));
        let list = (self.content.as_widget_mut()).overlay(
            &mut tree.children[0],
            Layout::new(at),
            renderer,
            viewport,
            translation - Vector::new(0.0, APART),
        )?;
        Some(overlay::Element::new(Box::new(Apart { list })))
    }
}

impl<'a, Message: Clone + 'a> From<Keyed<'a, Message>> for Element<'a, Message> {
    fn from(k: Keyed<'a, Message>) -> Self {
        Element::new(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::Point;
    use iced::advanced::clipboard;

    /// An open list is as wide as its options ask for and the window has room for, and as high as
    /// leaves some space to its edges, above what it opens from and below it.
    #[test]
    fn an_open_list_stays_inside_the_window() {
        let renderer = Renderer::new(crate::theme::SANS, 14.0.into());
        let room = Size::new(780.0, 540.0);
        for (y, options, wide, lists) in [
            (60.0, 3, 0.0, 256.0),
            (60.0, 40, 400.0, 400.0),
            (440.0, 40, 400.0, 400.0),
            (440.0, 40, 2000.0, 700.0),
        ] {
            let options: Vec<String> = (0..options).map(|i| format!("GPU {i}")).collect();
            let now = options.first().cloned();
            let list = iced::widget::pick_list(options, now, |_| ()).width(256);
            let mut list: Element<'_, ()> = keyed(list, wide, "", None, None).into();
            let mut tree = Tree::new(&list);
            let limits = layout::Limits::new(Size::ZERO, room);
            let node = (list.as_widget_mut()).layout(&mut tree, &renderer, &limits);
            let node = node.move_to(Point::new(708.0 - 256.0, y));
            let (at, all) = (Layout::new(&node), Rectangle::with_size(room));
            let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
            let cursor = mouse::Cursor::Available(at.bounds().center());
            list.as_widget_mut().update(
                &mut tree,
                &press,
                at,
                cursor,
                &renderer,
                &mut clipboard::Null,
                &mut Shell::new(&mut Vec::new()),
                &all,
            );
            let mut open = (list.as_widget_mut())
                .overlay(&mut tree, at, &renderer, &all, Vector::ZERO)
                .expect("it opened");
            let open = open.as_overlay_mut().layout(&renderer, room).bounds();
            assert_eq!((open.width, open.x + open.width), (lists, 708.0));
            assert!(open.y >= APART && open.y + open.height <= room.height - APART);
            let of = at.bounds();
            let beside = open.y == of.y + of.height || open.y + open.height == of.y;
            assert!(beside, "{open:?} {of:?}");
        }
    }
}
