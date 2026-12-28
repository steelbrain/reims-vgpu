//! What the window holds and what each event does to it. All that reims-ctl knows comes from its
//! desktop session as a [`Board`]; the window keeps what is the person's alone: the form as they
//! fill it in, the page they are on, and what they opened to see more of.

use crate::{popup, theme, view};
use iced::futures::channel::{mpsc, oneshot};
use iced::futures::{SinkExt, StreamExt};
use iced::theme::Mode;
use iced::widget::{image, operation, text_editor};
use iced::{Element, Event, Point, Size, Subscription, Task, Theme, event, keyboard, window};
use reims_ctl::desktop::{
    self, Ask, Board, Dialog, Field, Form, Look, Purpose, Session, Sight, TextOf, Tone, Value,
    VmCommand,
};
use std::path::PathBuf;
use std::time::Duration;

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

/// The open menu of a VM in the list.
#[derive(Clone, Debug)]
pub struct Menu {
    /// Another at each opening.
    pub id: u64,
    pub vm: String,
    /// The pointer in the window as it opened.
    pub at: Point,
    /// None is a line between two groups.
    pub entries: Vec<Option<Entry>>,
}

/// An entry of a [`Menu`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub label: String,
    /// What picking it does; one that does nothing now is grey.
    pub does: Option<Does>,
    /// What is to be done first, in a few words, where that is known.
    pub first: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Does {
    Command(VmCommand),
    Shortcut,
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
    /// Selects the VM of that name, and opens its menu at the pointer.
    Menu(String),
    Popup(popup::Did),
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
    /// Says no more that the VM's audio is off, until it was on.
    Silent(String),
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
    /// The start by a shortcut takes a while.
    TakesLong,
    CloseAsked,
}

impl Message {
    /// Whether it goes away from the open form.
    fn leaves(&self) -> bool {
        matches!(
            self,
            Message::Select(_)
                | Message::Menu(_)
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

/// The start of a VM by its shortcut, which opens no window where the VM comes up in its own. It
/// does where there is something to see to: the VM is not there or runs already, the start fails or
/// asks something, or it takes a while.
#[derive(Clone, Debug)]
pub struct Launch {
    vm: String,
    step: LaunchStep,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaunchStep {
    /// The session has not told of the VMs yet.
    Waits,
    Asked,
    /// The session starts it.
    Began,
    /// The VM is up, and the session was asked to end.
    Up,
}

/// The field of a snapshot's name (`view::lists::snapshot_name`).
pub const SNAPSHOT_NAME: &str = "snapshot-name";

/// How long a VM's start by its shortcut has no window to say how far it is.
const LAUNCH_ALONE: Duration = Duration::from_secs(12);

#[derive(Default)]
pub struct App {
    session: Option<Session>,
    /// None until the session told the first one.
    pub board: Option<Board>,
    /// The open list, of snapshots, devices or downloads, which stays in its place under what is
    /// asked over it.
    list: Option<Dialog>,
    mode: Mode,
    pub page: Page,
    pub filling: Option<Filling>,
    pub picture: Option<Picture>,
    /// The open log or command, whose text can be selected.
    pub log: Option<(String, text_editor::Content)>,
    pub every: bool,
    /// The VMs whose audio is off and which it is no longer to say so of.
    pub silent: Vec<String>,
    pub advanced: bool,
    /// What the person did that would lose what they filled in, while they are asked whether to.
    pub leaving: Option<Box<Message>>,
    pub menu: Option<Menu>,
    /// How many menus were opened.
    menus: u64,
    /// Where the right button was last pressed.
    pointed: Point,
    pub size: Size,
    window: Option<window::Id>,
    /// The start by a shortcut that this program is for, until its window stays.
    pub launch: Option<Launch>,
    scale: f32,
    focused: bool,
    minimized: bool,
    /// The VM's screen that shows, as last told the session, which takes its pictures.
    pub sight: Option<Sight>,
    /// The program to run in this one's place, once the window closed.
    pub next: Option<PathBuf>,
}

impl App {
    /// With its window open, or, with `vm`, for the start of that VM by its shortcut.
    pub fn new(vm: Option<String>) -> (App, Task<Message>) {
        let choices = desktop::choices();
        let app = App {
            every: choices.every_option,
            silent: choices.silent,
            size: WINDOW,
            scale: 1.0,
            focused: true,
            launch: vm.map(|vm| Launch {
                vm,
                step: LaunchStep::Waits,
            }),
            ..App::default()
        };
        let task = match app.launch {
            None => open(),
            Some(_) => {
                let (tx, rx) = oneshot::channel();
                std::thread::spawn(move || {
                    std::thread::sleep(LAUNCH_ALONE);
                    let _ = tx.send(());
                });
                Task::perform(rx, |_| Message::TakesLong)
            }
        };
        (app, task)
    }

    pub fn theme(&self) -> Theme {
        theme::of(self.mode)
    }

    pub fn title(&self) -> String {
        "reims-ctl".into()
    }

    pub fn view(&self) -> Element<'_, Message> {
        #[cfg(test)]
        crate::theme::load_fonts();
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
        if self.launch.is_some() {
            return None;
        }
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
            self.menu = None;
            self.leaving = Some(Box::new(match message {
                // Its menu would open long after the pointer was there.
                Message::Menu(vm) => Message::Select(vm),
                other => other,
            }));
            return shown;
        }
        match message {
            Message::Started(s) => self.session = Some(s),
            Message::Told(desktop::Update::Board(b)) => {
                let was = self.filling.as_ref().map(|f| f.id);
                self.told(*b);
                return Task::batch([self.named(was), self.launched()]);
            }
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
            Message::TakesLong => {
                let begins = |l: &Launch| l.step != LaunchStep::Up;
                if self.window.is_none() && self.launch.as_ref().is_some_and(begins) {
                    return self.open();
                }
            }
            Message::Mode(m) => self.mode = m,
            Message::Ask(a) => self.ask(a),
            Message::Page(p) => {
                self.page = p;
                if p == Page::Host && self.board.as_ref().is_some_and(|b| b.dialog.is_some()) {
                    self.ask(Ask::Close);
                }
            }
            Message::Select(name) => self.select(name),
            Message::Menu(vm) => {
                self.menu = self.entries(&vm).map(|entries| Menu {
                    id: self.menus,
                    vm: vm.clone(),
                    at: self.pointed,
                    entries,
                });
                self.menus += 1;
                self.select(vm);
            }
            Message::Popup(popup::Did::Pointed(at)) => self.pointed = at,
            Message::Popup(popup::Did::Closed) => self.menu = None,
            Message::Popup(popup::Did::Picked(i)) => {
                // Once: the menu is gone then.
                if let Some(menu) = self.menu.take()
                    && let Some(Some(Entry {
                        does: Some(does), ..
                    })) = menu.entries.get(i)
                {
                    self.ask(does.ask(menu.vm));
                }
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
                self.remember();
            }
            Message::Silent(vm) => {
                self.silent.push(vm);
                self.remember();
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

    /// Shows the page of the VM of that name.
    fn select(&mut self, name: String) {
        self.page = Page::Vm;
        if self.board.as_ref().is_some_and(|b| b.dialog.is_some()) {
            self.ask(Ask::Close);
        }
        self.ask(Ask::Select(name));
    }

    /// What the menu of the VM of that name has now.
    fn entries(&self, vm: &str) -> Option<Vec<Option<Entry>>> {
        let mut vms = self.board.iter().flat_map(|b| &b.vms);
        let card = vms.find(|v| v.name == vm && !v.making)?;
        Some(view::entries(card))
    }

    /// Goes on with the start by a shortcut, as the board now says it goes.
    fn launched(&mut self) -> Task<Message> {
        let (Some(launch), Some(board)) = (&mut self.launch, &self.board) else {
            return Task::none();
        };
        let card = board.vms.iter().find(|v| v.name == launch.vm);
        let look = card.map(|c| c.look);
        let shown = card.is_some_and(|c| c.shown);
        let asks = board.dialog.is_some();
        let failed = matches!(board.status, Some((_, Tone::Error | Tone::Warn)));
        let (vm, was) = (launch.vm.clone(), launch.step);
        match was {
            _ if asks => {}
            LaunchStep::Waits if matches!(look, Some(Look::Stopped | Look::Suspended)) => {
                launch.step = LaunchStep::Asked;
                self.ask(Ask::Vm(vm, VmCommand::Start));
                return Task::none();
            }
            LaunchStep::Asked if look == Some(Look::Busy) => {
                launch.step = LaunchStep::Began;
                return Task::none();
            }
            LaunchStep::Asked if !failed && look != Some(Look::Running) => return Task::none(),
            LaunchStep::Began if look == Some(Look::Busy) => return Task::none(),
            LaunchStep::Asked | LaunchStep::Began if shown => {
                launch.step = LaunchStep::Up;
                // A window that opened meanwhile, as the start took a while, closes with it.
                self.ask(Ask::Quit);
                return Task::none();
            }
            LaunchStep::Up => return Task::none(),
            _ => {}
        }
        // It stays with the person.
        self.launch = None;
        if was == LaunchStep::Waits {
            // Of one that is not there, the session says so.
            self.ask(Ask::Select(vm));
        }
        self.open()
    }

    /// Gives the keyboard to the name of a snapshot as its question opens, `was` the form before
    /// it; one that it has already is selected, for the new one to take its place.
    fn named(&self, was: Option<u64>) -> Task<Message> {
        match &self.filling {
            Some(f) if was != Some(f.id) => match f.purpose {
                Purpose::Snapshot { rename: false, .. } => operation::focus(SNAPSHOT_NAME),
                Purpose::Snapshot { .. } => {
                    operation::focus(SNAPSHOT_NAME).chain(operation::select_all(SNAPSHOT_NAME))
                }
                _ => Task::none(),
            },
            _ => Task::none(),
        }
    }

    /// What is open as a page, which is the list under what is asked over it; None where the page
    /// is the VM's or the computer's.
    pub fn open_page<'a>(&'a self, board: &'a Board) -> Option<&'a Dialog> {
        match &board.dialog {
            Some(d) if is_asked(d) => self.list.as_ref(),
            open => open.as_ref(),
        }
    }

    /// Opens the window, where it is not open.
    fn open(&self) -> Task<Message> {
        match self.window {
            Some(_) => Task::none(),
            None => open(),
        }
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
        if self.menu.is_some() {
            // It has the keyboard.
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
                    && let Some(kind) = view::kind(b)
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

    /// Keeps the person's choices, where a session runs: a page of a test's has none to keep.
    fn remember(&self) {
        if self.session.is_some() {
            desktop::remember(desktop::Choices {
                every_option: self.every,
                silent: self.silent.clone(),
            });
        }
    }

    /// Takes the board the session told.
    pub fn told(&mut self, board: Board) {
        // Once a VM's audio is on, or the VM is gone, that it is off is news again.
        let had = self.silent.len();
        self.silent.retain(|vm| {
            let card = board.vms.iter().find(|c| c.name == *vm);
            let mends = |m: &desktop::More| m.looked && !m.problems.iter().any(|p| p.no_sound);
            let on = |c: &desktop::Card| c.more.as_ref().is_some_and(mends);
            board.vms.is_empty() || card.is_some_and(|c| !on(c))
        });
        if self.silent.len() != had {
            self.remember();
        }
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
        let asks = board.dialog.as_ref().is_some_and(is_asked);
        self.list = match &board.dialog {
            Some(Dialog::Snapshots { .. } | Dialog::Given { .. } | Dialog::Downloads { .. }) => {
                board.dialog.clone()
            }
            Some(d) if is_asked(d) => self.list.take(),
            _ => None,
        };
        self.board = Some(board);
        // A menu goes where another entry would come under the pointer, as "Start VM" where the VM
        // just stopped, and where a question opens.
        if let Some(menu) = &self.menu
            && (asks || self.entries(&menu.vm).as_ref() != Some(&menu.entries))
        {
            self.menu = None;
        }
    }
}

/// Whether `d` lies over the page: a question, a note, and the name of a snapshot.
fn is_asked(d: &Dialog) -> bool {
    match d {
        Dialog::Question { .. } => true,
        Dialog::Text { kind, .. } => *kind == TextOf::Note,
        Dialog::Form { purpose, .. } => matches!(purpose, Purpose::Snapshot { .. }),
        _ => false,
    }
}

impl Does {
    /// What it asks the session for, of the VM of that name.
    pub fn ask(self, vm: String) -> Ask {
        match self {
            Does::Command(c) => Ask::Vm(vm, c),
            Does::Shortcut => Ask::Shortcut(vm),
        }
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

/// Opens the window, and asks for the system's theme then.
fn open() -> Task<Message> {
    let (_, opened) = window::open(crate::window());
    opened.then(|_| iced::system::theme().map(Message::Mode))
}

/// The window's size as it opens.
pub const WINDOW: Size = Size::new(1120.0, 740.0);

/// Whether a window of that size has room on a screen of the size `screen`, with its title bar and
/// the system's own bars.
fn fits(screen: Size) -> bool {
    screen.width >= WINDOW.width && screen.height >= WINDOW.height + 80.0
}

/// Has the system's dialog ask for the path of the form's field `key`: a folder for a VM's
/// storage or a VM to copy, a file for the rest. A Mac takes a folder of UTM's for a file.
fn browse(key: &'static str) -> Task<Message> {
    let dialog = rfd::AsyncFileDialog::new();
    #[cfg(target_os = "macos")]
    if key == "vm_folder" {
        let asked = dialog.pick_file_or_folder();
        return Task::perform(asked, move |f| {
            Message::Browsed(key, f.map(|f| f.path().to_path_buf()))
        });
    }
    if ["dir", "vm_folder"].contains(&key) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use reims_ctl::desktop::samples;

    /// A window that has no room on its screen fills it: on one 1024 pixels wide and on a laptop's
    /// of 1366 by 768 the buttons at its bottom were off the edge.
    #[test]
    fn the_window_opens_at_its_size_only_where_the_screen_has_room() {
        for (width, height, room) in [
            (1024.0, 768.0, false),
            (1366.0, 768.0, false),
            (1080.0, 1920.0, false),
            (1280.0, 832.0, true),
            (1920.0, 1080.0, true),
        ] {
            assert_eq!(fits(Size::new(width, height)), room, "{width} x {height}");
        }
    }

    /// The board of the sample VM, `look`, up in its own window or not, with `said` last said.
    fn board(look: Look, shown: bool, said: Option<Tone>) -> Board {
        let mut board = samples::vm();
        let card = &mut board.vms[0];
        (card.look, card.shown) = (look, shown);
        card.running = look == Look::Running;
        board.status = said.map(|t| ("tahoe: said".into(), t));
        board
    }

    /// What the window did as the start of `vm` by its shortcut met `boards`: whether it opened at
    /// each, and whether the App still waits for the VM after the last.
    fn launch(vm: &str, boards: &[Board]) -> (Vec<bool>, bool) {
        let (mut app, _) = App::new(Some(vm.into()));
        let opened = (boards.iter())
            .map(|b| {
                let told = desktop::Update::Board(Box::new(b.clone()));
                app.update(Message::Told(told)).units() > 0
            })
            .collect();
        (opened, app.launch.is_some())
    }

    /// A VM that comes up in its own window is started by its shortcut with no window of
    /// reims-ctl's.
    #[test]
    fn a_shortcut_starts_its_vm_with_no_window_here() {
        for first in [Look::Stopped, Look::Suspended] {
            let boards = [
                board(first, false, None),
                board(Look::Busy, false, None),
                board(Look::Busy, false, Some(Tone::Info)),
                board(Look::Running, true, Some(Tone::Ok)),
            ];
            assert_eq!(launch("tahoe", &boards), (vec![false; 4], true));
        }
    }

    /// The window opens where the VM is not there, runs already, does not start, or comes up with
    /// no window, and where the start takes a while; then it stays.
    #[test]
    fn a_shortcut_that_starts_nothing_opens_the_window() {
        let off = board(Look::Stopped, false, None);
        let busy = board(Look::Busy, false, None);
        assert_eq!(
            launch("gone", std::slice::from_ref(&off)),
            (vec![true], false)
        );
        let running = board(Look::Running, false, None);
        assert_eq!(
            launch("tahoe", std::slice::from_ref(&running)),
            (vec![true], false)
        );
        for end in [board(Look::Stopped, false, Some(Tone::Error)), running] {
            let boards = [off.clone(), busy.clone(), end];
            assert_eq!(launch("tahoe", &boards), (vec![false, false, true], false));
        }
        let refused = board(Look::Stopped, false, Some(Tone::Error));
        assert_eq!(launch("tahoe", &[off, refused]), (vec![false, true], false));

        let (mut app, _) = App::new(Some("tahoe".into()));
        assert!(app.update(Message::TakesLong).units() > 0);
        let (mut app, _) = App::new(None);
        assert_eq!(app.update(Message::TakesLong).units(), 0);
    }
}
