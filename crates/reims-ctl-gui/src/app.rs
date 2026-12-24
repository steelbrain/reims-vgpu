//! What the window holds and what each event does to it. All that reims-ctl knows comes from its
//! desktop session as a [`Board`]; the window keeps what is the person's alone: the form as they
//! fill it in, the page they are on, and what they opened to see more of.

use crate::{theme, view};
use iced::futures::{SinkExt, StreamExt, channel::mpsc};
use iced::theme::Mode;
use iced::widget::{image, operation, text_editor};
use iced::{Element, Event, Size, Subscription, Task, Theme, event, keyboard, window};
use reims_ctl::desktop::{
    self, Ask, Board, Dialog, Field, Form, Look, Purpose, Session, Sight, TextOf, Value,
};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// What the main part shows, where nothing is open over it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    /// The selected VM, or the welcome where there is none.
    #[default]
    Vm,
    /// This computer: what reims-ctl doctor finds, and the update.
    Host,
}

/// A step of making a VM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    #[default]
    Macos,
    Size,
    Check,
}

impl Step {
    pub const ALL: [(Step, &'static str); 3] = [
        (Step::Macos, "macOS"),
        (Step::Size, "Name and size"),
        (Step::Check, "Check and create"),
    ];
}

/// The open form as the person fills it in.
#[derive(Clone, Debug)]
pub struct Filling {
    pub id: u64,
    pub purpose: Purpose,
    pub form: Form,
    /// As it opened, which tells what was changed.
    pub was: Form,
    /// What was wrong with it as last submitted.
    error: Option<String>,
    pub step: Step,
}

/// The VM's screen as last taken.
#[derive(Clone, Debug)]
pub struct Picture {
    pub vm: String,
    pub size: (u32, u32),
    pub image: image::Handle,
}

#[derive(Clone, Debug)]
pub enum Message {
    Started(Session),
    Told(desktop::Update),
    Mode(Mode),
    Ask(Ask),
    Page(Page),
    Select(String),
    /// The text of the form's field.
    Text(&'static str, String),
    Choose(&'static str, String),
    /// Steps a number of the form's field up or down.
    Nudge(&'static str, i64),
    Step(Step),
    Submit,
    /// Asks the system's dialog for a path of the form's field.
    Browse(&'static str),
    Browsed(&'static str, Option<PathBuf>),
    /// Shows every option, or the ones most people need.
    Every(bool),
    /// Shows the whole help of a field, or its first sentence.
    Explain(&'static str),
    /// Opens or closes the VM's advanced part.
    Advanced,
    /// Goes on with what would lose what was filled in, or not ([`App::leaving`]).
    Leave(bool),
    Copy(String),
    Log(text_editor::Action),
    Key(Key),
    Focused(bool),
    Opened(window::Id, Size),
    Resized(Size),
    /// How many pixels of the screen one of the window's is.
    Scaled(f32),
    /// Whether the window is minimized, where the system says.
    Minimized(Option<bool>),
    /// The mouse came to the window.
    Entered,
    CloseAsked,
}

impl Message {
    /// Whether it goes away from the open form.
    fn leaves(&self) -> bool {
        matches!(
            self,
            Message::Select(_)
                | Message::Page(_)
                | Message::CloseAsked
                | Message::Key(Key::Escape)
                | Message::Ask(Ask::Close | Ask::Create(_) | Ask::Downloads | Ask::Quit)
        )
    }
}

/// A key that no widget took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Next,
    Previous,
    Escape,
    New,
}

#[derive(Default)]
pub struct App {
    session: Option<Session>,
    /// None until the session told the first one.
    pub board: Option<Board>,
    mode: Mode,
    pub page: Page,
    pub filling: Option<Filling>,
    pub picture: Option<Picture>,
    /// The open log or command, whose text can be selected.
    pub log: Option<(String, text_editor::Content)>,
    pub every: bool,
    pub explained: BTreeSet<&'static str>,
    pub advanced: bool,
    /// What the person did that would lose what they filled in, while they are asked whether to.
    pub leaving: Option<Box<Message>>,
    pub size: Size,
    window: Option<window::Id>,
    scale: f32,
    focused: bool,
    minimized: bool,
    /// The VM's screen that shows, as last told the session, which takes its pictures.
    pub sight: Option<Sight>,
    /// The program to run in this one's place, once the window closed.
    pub next: Option<PathBuf>,
}

impl App {
    pub fn new() -> (App, Task<Message>) {
        let app = App {
            every: desktop::every_option(),
            size: WINDOW,
            scale: 1.0,
            focused: true,
            ..App::default()
        };
        (app, iced::system::theme().map(Message::Mode))
    }

    pub fn theme(&self) -> Theme {
        theme::of(self.mode)
    }

    pub fn title(&self) -> String {
        "reims-ctl".into()
    }

    pub fn view(&self) -> Element<'_, Message> {
        view::window(self)
    }

    pub fn subscription(&self) -> Subscription<Message> {
        Subscription::batch([
            Subscription::run(session),
            event::listen_with(heard),
            iced::system::theme_changes().map(Message::Mode),
        ])
    }

    fn ask(&self, ask: Ask) {
        if let Some(s) = &self.session {
            s.ask(ask);
        }
    }

    pub fn update(&mut self, message: Message) -> Task<Message> {
        let task = self.take(message);
        let sight = self.in_sight();
        if sight != self.sight {
            self.ask(Ask::Watch(sight.clone()));
            self.sight = sight;
        }
        task
    }

    /// The VM's screen that the window shows, and the pixels it has for it.
    fn in_sight(&self) -> Option<Sight> {
        let b = self.board.as_ref()?;
        if self.minimized || self.page != Page::Vm || b.dialog.is_some() {
            return None;
        }
        let card = view::selected(b)?;
        let shows = matches!(card.look, Look::Running | Look::Paused);
        let room = view::vm::picture_room(self, card);
        let pixels = |side: f32| (side * self.scale.max(1.0)).round() as u32;
        shows.then(|| Sight {
            vm: card.name.clone(),
            most: (pixels(room.width), pixels(room.height)),
        })
    }

    fn take(&mut self, message: Message) -> Task<Message> {
        // One that was minimized comes back, for what it may ask.
        let shown = match (&message, self.window) {
            (Message::CloseAsked, Some(id)) => window::minimize(id, false),
            _ => Task::none(),
        };
        if self.leaving.is_some() && matches!(message, Message::CloseAsked) {
            // The question is open: it stands until it is answered.
            return shown;
        }
        if self.leaving.is_none() && self.unsaved() && message.leaves() {
            self.leaving = Some(Box::new(message));
            return shown;
        }
        match message {
            Message::Started(s) => self.session = Some(s),
            Message::Told(desktop::Update::Board(b)) => self.told(*b),
            Message::Told(desktop::Update::Picture(p)) => {
                self.picture = Some(Picture {
                    vm: p.vm,
                    size: (p.width, p.height),
                    image: image::Handle::from_rgba(p.width, p.height, p.rgba),
                });
                // One without the focus may be minimized by now, which no event says.
                if !self.focused
                    && let Some(id) = self.window
                {
                    return window::is_minimized(id).map(Message::Minimized);
                }
            }
            Message::Told(desktop::Update::Ended(next)) => {
                self.next = next;
                if let Some(exe) = &self.next {
                    // A new one, which an update put there; an error leaves the window closed.
                    let _ = std::process::Command::new(exe).spawn();
                }
                return iced::exit();
            }
            Message::Mode(m) => self.mode = m,
            Message::Ask(a) => self.ask(a),
            Message::Page(p) => {
                self.page = p;
                if p == Page::Host && self.board.as_ref().is_some_and(|b| b.dialog.is_some()) {
                    self.ask(Ask::Close);
                }
            }
            Message::Select(name) => {
                self.page = Page::Vm;
                if self.board.as_ref().is_some_and(|b| b.dialog.is_some()) {
                    self.ask(Ask::Close);
                }
                self.ask(Ask::Select(name));
            }
            Message::Text(key, text) => {
                if let Some(f) = &mut self.filling {
                    f.form.set_text(key, &text);
                }
            }
            Message::Choose(key, id) => {
                if let Some(f) = &mut self.filling {
                    f.choose(key, &id);
                }
            }
            Message::Nudge(key, by) => {
                if let Some(f) = &mut self.filling {
                    let new = nudged(&f.form.text(key), by);
                    f.form.set_text(key, &new);
                }
            }
            Message::Step(s) => {
                if let Some(f) = &mut self.filling {
                    f.step = s;
                }
            }
            Message::Submit => {
                if let Some(f) = &self.filling {
                    self.ask(Ask::Submit(f.form.clone()));
                }
            }
            Message::Browse(key) => return browse(key),
            Message::Browsed(key, Some(p)) => {
                if let Some(f) = &mut self.filling {
                    f.form.set_text(key, &p.to_string_lossy());
                }
            }
            Message::Browsed(_, None) => {}
            Message::Every(on) => {
                self.every = on;
                desktop::remember_every_option(on);
            }
            Message::Explain(key) => {
                if !self.explained.remove(key) {
                    self.explained.insert(key);
                }
            }
            Message::Advanced => self.advanced = !self.advanced,
            Message::Leave(on) => {
                if let Some(message) = self.leaving.take()
                    && on
                {
                    self.filling = None;
                    return self.update(*message);
                }
            }
            Message::Copy(s) => return iced::clipboard::write(s),
            Message::Log(action) => {
                if let Some((_, content)) = &mut self.log
                    && !action.is_edit()
                {
                    content.perform(action);
                }
            }
            Message::Key(k) => return self.key(k),
            Message::Focused(on) => {
                self.focused = on;
                self.minimized &= !on;
                self.ask(Ask::Focus(on));
            }
            Message::Opened(id, s) => {
                #[cfg(target_os = "macos")]
                crate::quit::closes_the_window();
                self.window = Some(id);
                self.size = s;
                let fit = window::monitor_size(id).then(move |screen| match screen {
                    Some(screen) if !fits(screen) => window::maximize(id, true),
                    _ => Task::none(),
                });
                return Task::batch([fit, window::scale_factor(id).map(Message::Scaled)]);
            }
            Message::Resized(s) => self.size = s,
            Message::Scaled(s) => self.scale = s,
            Message::Minimized(m) => self.minimized = m == Some(true),
            Message::Entered => self.ask(Ask::Look),
            Message::CloseAsked => match &self.session {
                Some(s) => {
                    s.ask(Ask::Quit);
                    return shown;
                }
                None => return iced::exit(),
            },
        }
        Task::none()
    }

    /// Whether the open form of a VM holds what the person changed; one whose work runs is kept.
    fn unsaved(&self) -> bool {
        let open = self.board.as_ref().and_then(|b| b.dialog.as_ref());
        let idle = matches!(open, Some(Dialog::Form { busy: None, .. }));
        let of_a_vm = |f: &&Filling| !matches!(f.purpose, Purpose::Snapshot { .. });
        idle && self.filling.as_ref().filter(of_a_vm).is_some_and(|f| {
            let same = |was: &Field| f.form.fields.iter().any(|now| now.same(was));
            !f.was.fields.iter().all(same)
        })
    }

    fn key(&mut self, k: Key) -> Task<Message> {
        if self.leaving.is_some() {
            // The question lies over the page: Escape stays, and Tab goes on to its buttons.
            match k {
                Key::Escape => self.leaving = None,
                Key::Next => return operation::focus_next(),
                Key::Previous => return operation::focus_previous(),
                Key::New => {}
            }
            return Task::none();
        }
        match k {
            Key::Next => return operation::focus_next().chain(crate::reveal::focused()),
            Key::Previous => {
                return operation::focus_previous().chain(crate::reveal::focused());
            }
            Key::New => {
                if let Some(b) = &self.board
                    && b.dialog.is_none()
                    && let Some(kind) = b.kinds.first()
                {
                    self.ask(Ask::Create(kind.id));
                }
            }
            Key::Escape => match self.board.as_ref().and_then(|b| b.dialog.as_ref()) {
                Some(Dialog::Question { title, answers, .. }) => {
                    match answers.iter().position(|a| a.cancels) {
                        Some(i) => self.ask(Ask::Answer(title.clone(), i)),
                        None => self.ask(Ask::Close),
                    }
                }
                Some(_) => self.ask(Ask::Close),
                None => self.page = Page::Vm,
            },
        }
        Task::none()
    }

    /// Takes the board the session told.
    pub fn told(&mut self, board: Board) {
        match &board.dialog {
            Some(Dialog::Form {
                id,
                purpose,
                form,
                error,
                ..
            }) => match &mut self.filling {
                Some(f) if f.id == *id => {
                    f.form.renew_choices(form);
                    // A new error alone: the person may be back at an earlier step to mend it.
                    if error.is_some() && f.error != *error {
                        f.step = Step::Check;
                    }
                    f.error.clone_from(error);
                }
                _ => {
                    self.filling = Some(Filling {
                        id: *id,
                        purpose: purpose.clone(),
                        form: (**form).clone(),
                        was: (**form).clone(),
                        error: error.clone(),
                        // One that opens with an error is a create's that failed while it was
                        // closed.
                        step: match error {
                            Some(_) => Step::Check,
                            None => Step::Macos,
                        },
                    });
                    self.explained.clear();
                }
            },
            // A question over a form is of the session's own; the form is gone with it.
            _ => self.filling = None,
        }
        if self.filling.is_none() {
            self.leaving = None;
        }
        self.log = match &board.dialog {
            Some(Dialog::Text {
                text,
                kind: TextOf::Command | TextOf::Log { .. },
                ..
            }) => match self.log.take() {
                Some(log) if log.0 == *text => Some(log),
                _ => {
                    let mut content = text_editor::Content::with_text(text);
                    if matches!(
                        board.dialog,
                        Some(Dialog::Text {
                            kind: TextOf::Log { .. },
                            ..
                        })
                    ) {
                        content
                            .perform(text_editor::Action::Move(text_editor::Motion::DocumentEnd));
                    }
                    Some((text.clone(), content))
                }
            },
            _ => None,
        };
        // The VM that is shown runs now, or another one is shown.
        let shown = |b: &Board| {
            let card = b.vms.iter().find(|v| Some(&v.name) == b.selected.as_ref());
            card.filter(|c| c.running).map(|c| c.name.clone())
        };
        let now = shown(&board);
        if now != self.board.as_ref().and_then(shown)
            && self.picture.as_ref().map(|p| &p.vm) != now.as_ref()
        {
            self.picture = None;
        }
        self.board = Some(board);
    }
}

impl Filling {
    /// Picks the option `id` of the form's field `key`, and what goes with it: an offline
    /// installer installs with the network off, or it can download an update as it installs.
    fn choose(&mut self, key: &str, id: &str) {
        self.form.choose(key, id);
        if key == "installer_kind" {
            let network = if id == "offline" { "no" } else { "yes" };
            self.form.choose("network", network);
        }
    }

    /// Whether the person changed the field `key` from what it opened with.
    pub fn changed(&self, key: &str) -> bool {
        self.form.choice(key) != self.was.choice(key)
    }
}

/// `text`, a number and what follows it ("8 GB", "8G", "12"), with the number `by` more, and no
/// less than 1; a text that starts with no whole number stays.
pub fn nudged(text: &str, by: i64) -> String {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    match text[..end].parse::<i64>() {
        Ok(n) => {
            let on = by.abs().max(1);
            // To the next whole step: 16 more than 100 is 112.
            let new = if by > 0 {
                (n / on + 1) * on
            } else {
                (n - 1) / on * on
            };
            format!("{}{}", new.max(1), &text[end..])
        }
        Err(_) => text.to_string(),
    }
}

/// The window's size as it opens.
pub const WINDOW: Size = Size::new(1120.0, 740.0);

/// Whether a window of that size has room on a screen of the size `screen`, with its title bar and
/// the system's own bars.
fn fits(screen: Size) -> bool {
    screen.width >= WINDOW.width && screen.height >= WINDOW.height + 80.0
}

/// Has the system's dialog ask for the path of the form's field `key`: a folder for a VM's
/// storage, a file for the rest.
fn browse(key: &'static str) -> Task<Message> {
    let dialog = rfd::AsyncFileDialog::new();
    if key == "dir" {
        let asked = dialog.pick_folder();
        return Task::perform(asked, move |f| {
            Message::Browsed(key, f.map(|f| f.path().to_path_buf()))
        });
    }
    let asked = dialog.pick_file();
    Task::perform(asked, move |f| {
        Message::Browsed(key, f.map(|f| f.path().to_path_buf()))
    })
}

/// Runs reims-ctl's desktop session, whose thread the window's own never waits for.
fn session() -> impl iced::futures::Stream<Item = Message> {
    iced::stream::channel(16, async |mut out: mpsc::Sender<Message>| {
        let (tx, mut rx) = mpsc::unbounded();
        let session = Session::start(move |update| {
            let _ = tx.unbounded_send(update);
        });
        let _ = out.send(Message::Started(session)).await;
        while let Some(update) = rx.next().await {
            let _ = out.send(Message::Told(update)).await;
        }
        // The session told its end already, but where it failed: the window closes then too.
        let _ = out.send(Message::Told(desktop::Update::Ended(None))).await;
    })
}

/// What of the window's events is the App's: one that is not makes no message, so nothing is laid
/// out or drawn again for it.
fn heard(event: Event, status: event::Status, id: window::Id) -> Option<Message> {
    use keyboard::key::Named;
    match event {
        Event::Window(window::Event::Focused) => Some(Message::Focused(true)),
        Event::Window(window::Event::Unfocused) => Some(Message::Focused(false)),
        Event::Window(window::Event::CloseRequested) => Some(Message::CloseAsked),
        Event::Window(window::Event::Opened { size, .. }) => Some(Message::Opened(id, size)),
        Event::Window(window::Event::Resized(size)) => Some(Message::Resized(size)),
        Event::Window(window::Event::Rescaled(scale)) => Some(Message::Scaled(scale)),
        Event::Mouse(iced::mouse::Event::CursorEntered) => Some(Message::Entered),
        Event::Keyboard(keyboard::Event::KeyPressed { key, modifiers, .. }) => {
            let key = match key.as_ref() {
                keyboard::Key::Named(Named::Tab) if modifiers.shift() => Key::Previous,
                keyboard::Key::Named(Named::Tab) => Key::Next,
                keyboard::Key::Named(Named::Escape) if status == event::Status::Ignored => {
                    Key::Escape
                }
                keyboard::Key::Character("n")
                    if modifiers.command() && status == event::Status::Ignored =>
                {
                    Key::New
                }
                // Ctrl with either, and Cmd on macOS, whose menu takes Cmd+Q itself.
                keyboard::Key::Character("w" | "q")
                    if modifiers.command() && status == event::Status::Ignored =>
                {
                    return Some(Message::CloseAsked);
                }
                _ => return None,
            };
            Some(Message::Key(key))
        }
        _ => None,
    }
}

/// The value of a field as it reads.
pub fn shown_value(v: &Value) -> String {
    match v {
        Value::Text { text, .. } => text.trim().to_string(),
        Value::Choice { options, index } => {
            options.get(*index).map(|o| o.1.clone()).unwrap_or_default()
        }
        Value::Toggle(on) => if *on { "On" } else { "Off" }.into(),
    }
}
