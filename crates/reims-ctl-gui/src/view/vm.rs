//! A VM: its screen, what there is to do with it now, what is wrong with it, how to install macOS
//! in it while that is to do, and behind one switch all the rest.

use super::fields::{self, SIDES};
use super::{
    E, EDGE, PAGE, SIDE, TITLE, advice, body, button, button_of, capital, capital_of, card, cut,
    error, explained, fact, grey, heading, host, named, one_line, problem_of, quiet, small,
};
use crate::app::{App, Message};
use crate::icon::{self, Icon};
use crate::theme::{self, MONO, SANS, STRONG, tones};
use crate::widget::{Look as Button, Press};
use iced::widget::{column, container, image, row, space, stack, text};
use iced::{Center, Color, Element, Fill, FillPortion, Size, Theme, border};
use reims_ctl::desktop::{Ask, Board, Card, LOGS_TIP, Look, More, VmCommand};

/// What is offered below its screen, in this order, with the icon and label of each.
const BELOW: &[(VmCommand, Icon, &str)] = &[
    (VmCommand::Edit, icon::SETTINGS, "Settings"),
    (VmCommand::Snapshots, icon::CLOCK, "Snapshots"),
    (VmCommand::Usb, icon::USB, "USB devices"),
];

/// The page: its name and state, and what starts and stops it, then its screen, and what else there
/// is to do with it. Each is where it is in every state of the VM: what needs a look, and the work
/// under way, lie over the screen.
pub fn page<'a>(app: &'a App, board: &'a Board, card: &'a Card) -> E<'a> {
    static NONE: More = More {
        state: String::new(),
        about: String::new(),
        warn: None,
        facts: Vec::new(),
        problems: Vec::new(),
        looked: false,
        started: Vec::new(),
        guide: None,
    };
    let more = card.more.as_ref().unwrap_or(&NONE);
    let suspend = suspend(card);
    // What the buttons leave.
    let beside = MAIN + suspend.as_ref().map_or(0.0, |_| SUSPEND + 10.0) + 16.0;
    let room = app.size.width - SIDE - 2.0 * EDGE - beside;
    let head = row![
        column![one_line(&card.name, room), state(card, more, room)]
            .spacing(3)
            .width(Fill),
        // One place for each, whatever they do now.
        row![suspend, main_button(card)].spacing(10),
    ]
    .spacing(16)
    .align_y(Center);
    let screen = screen(app, board, card, more);
    let guide = (more.guide.as_ref()).map(|g| guide(card, g));
    let top = match guide {
        // Beside the screen where there is room, as the steps are followed in it.
        Some(guide) if beside_it(app) => column![
            row![
                container(screen).width(FillPortion(5)),
                container(guide).width(FillPortion(4))
            ]
            .spacing(GAP)
        ],
        Some(guide) => column![guide, screen].spacing(18),
        None => column![screen],
    };
    let mut all = column![top].spacing(18);
    if !card.making && card.look != Look::Broken {
        all = all.push(below(card)).push(rest(app, card, more));
    }
    super::page_of(width(app, card), head.into(), all.into(), None)
}

/// Turns its sound devices on.
fn sound(card: &Card) -> E<'_> {
    let turn = |label, heard| {
        let ask = Ask::Sound {
            vm: card.name.clone(),
            heard,
        };
        changes(card, button(Button::Plain, None, label), ask)
    };
    row![
        turn("Turn audio on", true),
        turn("Turn it on, but keep it silent", false)
    ]
    .spacing(10)
    .wrap()
    .vertical_spacing(10)
    .into()
}

/// What the rows of the page's advanced part say behind their "?".
const REPORT: &str = "Its logs, settings and command, and what this computer is, in a zip in your \
                      Downloads folder.";

/// The space between the screen and the steps beside it.
const GAP: f32 = 18.0;
/// The screen's frame about a picture.
const FRAME: f32 = 4.0;
/// The shape a VM's screen has room for: that of the most displays.
const SHAPE: f32 = 16.0 / 9.0;

/// Whether the steps of the install have room beside the screen.
fn beside_it(app: &App) -> bool {
    app.size.width >= 1060.0
}

fn guided(card: &Card) -> bool {
    card.more.as_ref().is_some_and(|m| m.guide.is_some())
}

/// The room for the screen, which the window gives, and not the VM's state: as large as leaves what
/// there is to do with the VM in sight below it.
fn room(app: &App, card: &Card) -> Size {
    let width = width(app, card);
    let (width, most) = match guided(card) && beside_it(app) {
        true => ((width - GAP) * 5.0 / 9.0, 300.0),
        false => (width, f32::INFINITY),
    };
    let high = (app.size.height - 330.0).min(width / SHAPE);
    Size::new(width, high.min(most).max(250.0))
}

/// How wide the page is: a wide window has the screen as large as its height takes, and the rest
/// with it.
fn width(app: &App, card: &Card) -> f32 {
    let all = app.size.width - SIDE - 2.0 * EDGE;
    let wanted = match guided(card) && beside_it(app) {
        true => 1200.0,
        false => (app.size.height - 330.0) * SHAPE,
    };
    wanted.max(PAGE).min(all.max(1.0))
}

/// How large a picture of the VM's screen is at the most.
pub fn picture_room(app: &App, card: &Card) -> Size {
    let room = room(app, card);
    Size::new(room.width - 2.0 * FRAME, room.height - 2.0 * FRAME)
}

/// Its state, and its size, in a line of the width `room`: what that cuts off is behind the "?".
fn state<'a>(card: &Card, more: &More, room: f32) -> E<'a> {
    let mut s = match card.look {
        Look::Busy => capital(super::short(&card.word)),
        // In more words where it has them, as since when.
        _ if more.state.starts_with(&card.word) => capital(&more.state),
        _ => capital(&card.word),
    };
    if card.cpus > 0 {
        s.push_str(&format!(" · {} CPU cores · {}", card.cpus, card.memory));
    }
    let about = match &*more.about {
        "" if card.running => "Use the VM in its own window: this is a picture of it.",
        about => about,
    };
    let name = cut(&card.name, room, TITLE, STRONG);
    let short = cut(&s, room - 28.0, 14, SANS);
    let mut all = Vec::new();
    if name != card.name {
        all.push(format!("{}.", card.name));
    }
    if short != s {
        all.push(format!("{s}."));
    }
    all.extend((!about.is_empty()).then(|| about.to_string()));
    // As high with a "?" as without.
    let line = super::whole(quiet(short.clone()), &short, &s);
    container(explained(line, &all.join(" ")))
        .center_y(22)
        .into()
}

pub fn has(card: &Card, c: VmCommand) -> bool {
    card.menu.iter().any(|(m, _)| *m == c)
}

/// `button`, which does `c` to the VM; grey where that would be refused now, and says why.
fn does<'a>(card: &Card, c: VmCommand, button: Press<'a, Message>) -> E<'a> {
    let why = card.why_not(c);
    let ask = || Message::Ask(Ask::Vm(card.name.clone(), c));
    grey(button, why.is_none().then(ask), why)
}

/// `button`, which has `ask` change the VM's settings; grey where that can't begin now, and says
/// why.
fn changes<'a>(card: &Card, button: Press<'a, Message>, ask: Ask) -> E<'a> {
    let busy = card.look == Look::Busy;
    let can = !busy && super::can_edit(card);
    let why = match card.why_not(VmCommand::Edit) {
        None if busy => format!("{} is busy: {}", card.name, card.word),
        why => why.unwrap_or("Its settings can't change now").to_string(),
    };
    grey(button, can.then_some(Message::Ask(ask)), Some(&why))
}

/// The width of what starts and stops the VM.
const MAIN: f32 = 138.0;
const SUSPEND: f32 = 118.0;

/// What brings back a VM that is paused or suspended.
pub const RESUME: &str = "Resume VM";

/// The one thing to do next.
fn main_button(card: &Card) -> E<'_> {
    let (look, i, label, c) = if has(card, VmCommand::Resume) {
        (Button::Main, icon::PLAY, RESUME, VmCommand::Resume)
    } else if has(card, VmCommand::Start) && card.look == Look::Suspended {
        (Button::Main, icon::PLAY, RESUME, VmCommand::Start)
    } else if has(card, VmCommand::Start) {
        (Button::Main, icon::PLAY, "Start VM", VmCommand::Start)
    } else if has(card, VmCommand::Stop) {
        (Button::Plain, icon::POWER, "Stop VM", VmCommand::Stop)
    } else if let Some((c, label)) = (card.menu.first()).filter(|_| card.look == Look::Broken) {
        // All that can be done with one that doesn't read, or whose folder is not there.
        return does(card, *c, button(Button::Plain, None, label));
    } else {
        return space().into();
    };
    does(card, c, button_of(MAIN, look, Some(i), label))
}

/// What saves its memory and turns it off, grey where that can't be; none for a kind of VM that
/// never can.
fn suspend(card: &Card) -> Option<E<'_>> {
    let label = button_of(SUSPEND, Button::Plain, Some(icon::PAUSE), "Suspend");
    has(card, VmCommand::Suspend).then(|| does(card, VmCommand::Suspend, label))
}

/// The text over a screen, which is dark in both themes.
fn over(theme: &Theme) -> text::Style {
    let _ = theme;
    text::Style {
        color: Some(Color::from_rgb8(0xc4, 0xc6, 0xde)),
    }
}

/// Its first display as last taken, or that it is off, or its work, always of one size; and over
/// its lower edge what needs a look.
fn screen<'a>(app: &'a App, board: &'a Board, card: &'a Card, more: &'a More) -> E<'a> {
    let picture = (app.picture.as_ref()).filter(|p| card.running && p.vm == card.name);
    let busy = card.look == Look::Busy;
    let mut notes: Vec<E> = Vec::new();
    if busy && picture.is_some() {
        notes.push(super::card(work(card, false)).padding([14, 16]).into());
    }
    if card.look == Look::Broken && !more.state.is_empty() {
        notes.push(error(more.state.as_str()));
    }
    notes.extend((more.warn.as_deref()).map(|w| problem_of(&card.name, w)));
    let said = (more.problems.iter()).filter(|p| !p.no_sound || !app.silent.contains(&card.name));
    notes.extend(said.map(|p| match p.no_sound {
        // It is advice, and no danger: it can go.
        true => {
            let away = Message::Silent(card.name.clone());
            advice(&p.said, sound(card), away)
        }
        false => problem_of(&card.name, &p.said),
    }));
    notes.extend(host::opening(board));
    let shown: E = match picture {
        Some(p) => image(p.image.clone())
            .width(Fill)
            .height(Fill)
            .content_fit(iced::ContentFit::Contain)
            .into(),
        None if busy => container(work(card, true)).max_width(420).into(),
        // They would lie over it.
        None if notes.len() > 1 || (!notes.is_empty() && app.size.height < 600.0) => space().into(),
        None => {
            let said = match card.look {
                Look::Running => "Running",
                Look::Suspended => "Suspended",
                Look::Paused => "Paused",
                Look::Broken => "",
                _ => "Off",
            };
            column![icon::project(56.0), text(said).size(14).style(over)]
                .spacing(12)
                .align_x(Center)
                .into()
        }
    };
    let framed = container(shown)
        .center(Fill)
        // A picture's corners stay inside the frame's round ones.
        .padding(FRAME)
        .style(|theme: &Theme| container::Style {
            background: Some(theme::SCREEN.into()),
            border: border::rounded(10).width(1).color(tones(theme).line),
            ..container::Style::default()
        });
    let notes = container(column(notes).spacing(8))
        .padding(10)
        .width(Fill)
        .height(Fill)
        .align_y(iced::Bottom);
    container(stack![framed, notes])
        .width(Fill)
        .height(room(app, card).height)
        .into()
}

/// The work under way with it, `alone` on the dark screen or in a card over its picture.
fn work<'a>(card: &'a Card, alone: bool) -> iced::widget::Column<'a, Message> {
    let line = |s: String| {
        let line = body(s);
        if alone { line.style(over) } else { line }
    };
    let mut work = column![line(capital(&card.word))].spacing(12);
    work = work.push(super::percent(&card.word).map(super::bar));
    if let Some(secs) = card.save_within {
        work = work.push(line(format!(
            "Save your work in its window: it shuts down without asking after {secs} s."
        )));
    }
    if card.start_now {
        work = work.push(
            button(Button::Plain, Some(icon::PLAY), "Start now").on(Message::Ask(Ask::StartNow)),
        );
    }
    if alone {
        column![icon::project(56.0), work.align_x(Center)]
            .spacing(12)
            .align_x(Center)
    } else {
        work
    }
}

/// How to install macOS, a step at a time: the words macOS's own windows use.
fn guide<'a>(card: &'a Card, g: &'a reims_ctl::desktop::InstallGuide) -> E<'a> {
    let last: E = if g.offline {
        let line = "sh /Volumes/Installer/install-macos.sh";
        column![
            body("Open Terminal in the Utilities menu, and run this:"),
            row![
                text(line)
                    .font(MONO)
                    .size(13)
                    .width(Fill)
                    .wrapping(text::Wrapping::Glyph),
                button(Button::Quiet, None, "Copy").on(Message::Copy(line.into())),
            ]
            .align_y(Center)
        ]
        .into()
    } else {
        let disk = match g.erase {
            Some(_) => "the disk you erased",
            None => "Macintosh HD",
        };
        body(format!(
            "Choose Reinstall macOS, and pick {disk} when it asks for one.",
        ))
        .into()
    };
    let mut steps: Vec<(E, bool)> = vec![(
        body("Start the VM, and pick a language.").into(),
        card.running,
    )];
    steps.extend(g.erase.as_ref().map(|media| {
        let what = body(format!(
            "Open Disk Utility, erase {} in the format APFS, and quit Disk Utility.",
            // A name as Disk Utility shows it, or a sentence that says which.
            match media.ends_with("Media") {
                true => format!("\"{media}\""),
                false => media.clone(),
            }
        ));
        (what.into(), false)
    }));
    steps.push((last, false));
    steps.push((
        column![
            body("At the desktop, take the installer out."),
            changes(
                card,
                button(Button::Plain, Some(icon::CHECK), "macOS is installed"),
                Ask::Eject(card.name.clone()),
            ),
        ]
        .spacing(10)
        .into(),
        false,
    ));
    let rows = steps.into_iter().enumerate().map(|(i, (what, done))| {
        let n: E = if done {
            icon::small(icon::CHECK, 18.0, |t| t.good)
        } else {
            text(format!("{}", i + 1))
                .font(STRONG)
                .size(14)
                .style(|theme: &Theme| text::Style {
                    color: Some(tones(theme).accent_text),
                })
                .into()
        };
        row![container(n).width(20).padding(iced::padding::top(2)), what]
            .spacing(8)
            .into()
    });
    let network = (g.offline && g.network).then(|| {
        small("Turn the VM's network off in its settings first, or it may download an update.")
    });
    let more = "The VM restarts a few times by itself. If macOS says it cannot identify your \
                keyboard, click Continue there and press the keys it asks for.";
    let all = column![explained(heading("Install macOS"), more)]
        .push(network)
        .spacing(14)
        .extend(rows);
    card_of(all)
}

fn card_of<'a>(inner: impl Into<Element<'a, Message>>) -> E<'a> {
    card(inner).into()
}

fn below(card: &Card) -> E<'_> {
    let buttons = BELOW
        .iter()
        .filter(|(c, ..)| has(card, *c))
        .map(|(c, i, label)| does(card, *c, button(Button::Plain, Some(*i), label)));
    row(buttons).spacing(10).wrap().vertical_spacing(10).into()
}

/// All else that can be done with it, a row for each like those of its settings, and those as they
/// are.
fn rest<'a>(app: &'a App, card: &'a Card, more: &'a More) -> E<'a> {
    let open = fields::more(app.advanced, "Advanced", Message::Advanced);
    if !app.advanced {
        return open;
    }
    let line =
        |label: &str, told: &str, set: E<'a>| fields::setting(app, label, told, None, false, set);
    let one = |c: VmCommand, label: &str, told: &str, says: &'static str| {
        let grave = matches!(c, VmCommand::Delete | VmCommand::PowerOff);
        let look = if grave { Button::Grave } else { Button::Plain };
        has(card, c).then(|| line(label, told, does(card, c, button(look, None, says))))
    };
    let logs = has(card, VmCommand::ToggleLogs).then(|| {
        let on = more.facts.iter().any(|(k, v)| k == "logs" && v != "off");
        let set = row![
            does(
                card,
                VmCommand::ViewLogs,
                button(Button::Plain, None, "View")
            ),
            does(card, VmCommand::ToggleLogs, fields::switch(on)),
        ];
        line("Logs", LOGS_TIP, set.spacing(16).align_y(Center).into())
    });
    let shortcut = super::shortcut(card).map(|make| {
        let set = button(Button::Plain, None, "Create").on(make);
        line("Shortcut to this VM", "", set.into())
    });
    let rows = [
        shortcut,
        one(VmCommand::Disks, "Host disks", "", "Choose…"),
        one(
            VmCommand::UpdateOpencore,
            "New OpenCore image",
            "What the VM starts macOS with. It needs a new one after a change of Graphics.",
            "Make…",
        ),
        one(VmCommand::ShowCommand, "QEMU command", "", "Show"),
        logs,
        one(VmCommand::Report, "Bug report", REPORT, "Save"),
        one(
            VmCommand::PowerOff,
            "Power off",
            "For a macOS that does not shut down. What it has not written to its disk is lost.",
            "Power off…",
        ),
        one(VmCommand::Delete, "Delete this VM", "", "Delete…"),
    ];
    let facts = (more.facts.iter())
        .filter(|(k, _)| k != "logs")
        .map(|(k, v)| fact(named(k), v.as_str()));
    let started = (!more.started.is_empty()).then(|| {
        let said = more
            .started
            .iter()
            .map(|s| small(capital_of(&card.name, s)).into());
        titled("What its start did", column(said).spacing(8).into())
    });
    column![
        open,
        super::rows(rows.into_iter().flatten().collect()),
        titled("Details", column(facts).spacing(8).into())
    ]
    .spacing(14)
    .push(started)
    .into()
}

/// `inner` in a card with `label` over it, as each group of the settings is.
fn titled<'a>(label: &'a str, inner: E<'a>) -> E<'a> {
    super::group(label, card(inner).padding(SIDES).into())
}
