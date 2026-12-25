//! The widgets iced has not: a button the keyboard reaches ([`Press`]), and a page that takes
//! nothing while a question lies over it ([`Inert`]). [`crate::popup`] is a third.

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

impl<Message> Press<'_, Message> {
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
