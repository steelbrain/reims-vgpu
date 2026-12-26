//! A VM: its screen, what there is to do with it now, what is wrong with it, how to install macOS
//! in it while that is to do, and behind one switch all the rest.

use super::{
    E, EDGE, PAGE, SIDE, body, button, capital, card, error, explained, fact, grey, heading, host,
    named, problem_with, progress, quiet, small, title, why_not,
};
use crate::app::{App, Message};
use crate::icon::{self, Icon};
use crate::theme::{self, MONO, STRONG, tones};
use crate::widget::{Look as Button, Press, press};
use iced::widget::{column, container, image, row, space, text};
use iced::{Center, Color, Element, Fill, FillPortion, Size, Theme, border};
use reims_ctl::desktop::{Ask, Board, Card, Look, More, Problem, VmCommand};

/// What is offered beside the main thing to do, in this order, with the icon and label of each.
const BESIDE: &[(VmCommand, Icon, &str)] = &[
    (VmCommand::Suspend, icon::PAUSE, "Suspend"),
    (VmCommand::Edit, icon::SETTINGS, "Settings"),
    (VmCommand::Snapshots, icon::CLOCK, "Snapshots"),
    (VmCommand::Usb, icon::USB, "USB devices"),
];

pub fn page<'a>(app: &'a App, board: &'a Board, card: &'a Card) -> E<'a> {
    static NONE: More = More {
        state: String::new(),
        about: String::new(),
        warn: None,
        facts: Vec::new(),
        problems: Vec::new(),
        started: Vec::new(),
        guide: None,
    };
    let more = card.more.as_ref().unwrap_or(&NONE);
    let head = row![
        column![title(card.name.as_str()), state(card, more)]
            .push(more.warn.as_deref().map(why_not))
            .spacing(3)
            .width(Fill),
        main_button(card),
    ]
    .spacing(16)
    .align_y(Center);
    let mut all = column![].spacing(18).push(host::opening(board));
    if card.look == Look::Busy {
        let mut work = column![progress(&capital(&card.word))].spacing(12);
        if let Some(secs) = card.save_within {
            work = work.push(body(format!(
                "Save your work in its window: it shuts down without asking after {secs} s."
            )));
        }
        if card.start_now {
            work = work.push(
                button(Button::Plain, Some(icon::PLAY), "Start now")
                    .on(Message::Ask(Ask::StartNow)),
            );
        }
        all = all.push(super::card(work));
    }
    if card.look == Look::Broken {
        all = all.push(error(more.state.as_str()));
    }
    for p in &more.problems {
        all = all.push(problem_with(&p.said, "", p.no_sound.then(|| sound(card))));
    }
    if card.making {
        return super::page(head.into(), all.into(), None);
    }
    let guide = more.guide.as_ref().map(|g| guide(card, g));
    let screen = screen(app, card);
    all = match guide {
        // Beside the screen where there is room, as the steps are followed in it.
        Some(guide) if beside_it(app) => all.push(
            row![
                container(screen).width(FillPortion(5)),
                container(guide).width(FillPortion(4))
            ]
            .spacing(GAP),
        ),
        Some(guide) => all.push(guide).push(screen),
        None => all.push(screen),
    };
    all = all.push(beside(card)).push(rest(app, card, more));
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

/// The space between the screen and the steps beside it.
const GAP: f32 = 18.0;
/// The screen's frame about a picture.
const FRAME: f32 = 4.0;

/// Whether the steps of the install have room beside the screen.
fn beside_it(app: &App) -> bool {
    app.size.width >= 1060.0
}

fn guided(card: &Card) -> bool {
    card.more.as_ref().is_some_and(|m| m.guide.is_some())
}

/// The most height the screen has: what leaves what there is to do with the VM in sight below it,
/// and what is wrong with it above.
fn height(app: &App, card: &Card) -> f32 {
    // About what a notice takes, on a page no wider than its words: its lines, the row of what
    // mends it, its edge and the space below it.
    let notice = |p: &Problem| {
        let lines = (p.said.len() as f32 * 7.2 / (PAGE - 70.0)).ceil();
        let mend = if p.no_sound { 46.0 } else { 0.0 };
        lines * 21.0 + mend + 48.0
    };
    let notices: f32 = (card.more.iter().flat_map(|m| &m.problems))
        .map(notice)
        .sum();
    let old = app
        .board
        .as_ref()
        .and_then(host::opening)
        .map_or(0.0, |_| 118.0);
    (app.size.height - 330.0 - notices - old).max(250.0)
}

/// How wide the page is: a wide window has the screen as large as its height takes, and the rest
/// with it.
fn width(app: &App, card: &Card) -> f32 {
    let all = app.size.width - SIDE - 2.0 * EDGE;
    let wanted = if guided(card) && beside_it(app) {
        1200.0
    } else if card.running {
        let shape = |p: &crate::app::Picture| p.size.0 as f32 / p.size.1.max(1) as f32;
        let shape = app.picture.as_ref().map_or(1.6, shape).clamp(1.5, 2.4);
        (height(app, card) - 2.0 * FRAME) * shape + 2.0 * FRAME
    } else {
        PAGE
    };
    wanted.max(PAGE).min(all.max(1.0))
}

/// How large a picture of the VM's screen is at the most.
pub fn picture_room(app: &App, card: &Card) -> Size {
    let width = width(app, card);
    let width = match guided(card) && beside_it(app) {
        true => (width - GAP) * 5.0 / 9.0,
        false => width,
    };
    Size::new(width - 2.0 * FRAME, height(app, card) - 2.0 * FRAME)
}

/// Its state, and its size.
fn state<'a>(card: &Card, more: &More) -> E<'a> {
    let mut s = match card.look {
        Look::Busy => "Working".to_string(),
        // In more words where it has them, as since when.
        _ if more.state.starts_with(&card.word) => capital(&more.state),
        _ => capital(&card.word),
    };
    if card.cpus > 0 {
        s.push_str(&format!(" · {} CPU cores · {}", card.cpus, card.memory));
    }
    explained(quiet(s), &more.about)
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

/// The one thing to do next.
fn main_button(card: &Card) -> E<'_> {
    if card.look == Look::Busy && !card.starting {
        return space().into();
    }
    let (look, i, label, c) = if has(card, VmCommand::Resume) {
        (Button::Main, icon::PLAY, "Resume", VmCommand::Resume)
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
    does(card, c, button(look, Some(i), label))
}

/// Its first display as last taken, or that it is off.
fn screen<'a>(app: &'a App, card: &'a Card) -> E<'a> {
    let picture = (app.picture.as_ref()).filter(|p| card.running && p.vm == card.name);
    let shown: E = match picture {
        Some(p) => image(p.image.clone())
            .width(Fill)
            .content_fit(iced::ContentFit::Contain)
            .into(),
        None => {
            let said = match card.look {
                Look::Running => "Running",
                Look::Suspended => "Suspended",
                Look::Paused => "Paused",
                Look::Busy => "",
                _ => "Off",
            };
            let light = |_: &Theme| text::Style {
                color: Some(Color::from_rgb8(0xa5, 0xa8, 0xc6)),
            };
            container(
                column![icon::project(56.0), text(said).size(14).style(light)]
                    .spacing(12)
                    .align_x(Center),
            )
            .center_x(Fill)
            .center_y(250)
            .into()
        }
    };
    // A picture's corners stay inside the frame's round ones.
    let framed = container(shown)
        .width(Fill)
        .padding(if picture.is_some() { FRAME } else { 0.0 })
        .max_height(height(app, card))
        .style(|theme: &Theme| container::Style {
            background: Some(theme::SCREEN.into()),
            border: border::rounded(10).width(1).color(tones(theme).line),
            ..container::Style::default()
        });
    let mut all = column![framed].spacing(8);
    if card.running && matches!(card.look, Look::Running | Look::Paused) {
        let refresh = Ask::Picture(card.name.clone());
        all = all.push(
            row![
                small("Use it in its own window.").width(Fill),
                button(Button::Quiet, Some(icon::REFRESH), "Refresh").on(Message::Ask(refresh)),
            ]
            .align_y(Center),
        );
    }
    all.into()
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

fn beside(card: &Card) -> E<'_> {
    let buttons = BESIDE
        .iter()
        .filter(|(c, ..)| has(card, *c))
        .map(|(c, i, label)| does(card, *c, button(Button::Plain, Some(*i), label)));
    row(buttons).spacing(10).wrap().vertical_spacing(10).into()
}

/// All else that can be done with it, and its settings as they are.
fn rest<'a>(app: &'a App, card: &'a Card, more: &'a More) -> E<'a> {
    let i = if app.advanced {
        icon::DOWN
    } else {
        icon::RIGHT
    };
    let line = row![
        icon::small(i, 18.0, |t| t.quiet),
        text("Advanced").font(STRONG).size(14)
    ]
    .spacing(6)
    .align_y(Center);
    let open = press(Button::Quiet, line)
        .padding([7, 12])
        .on(Message::Advanced);
    if !app.advanced {
        return open.into();
    }
    let main = [VmCommand::Start, VmCommand::Stop, VmCommand::Resume];
    let others = || {
        let beside = |c: &VmCommand| BESIDE.iter().any(|b| b.0 == *c);
        (card.menu.iter()).filter(move |(c, _)| !main.contains(c) && !beside(c))
    };
    let buttons = others()
        .map(|(c, label)| {
            let grave = matches!(c, VmCommand::Delete | VmCommand::PowerOff);
            let look = if grave { Button::Grave } else { Button::Plain };
            does(card, *c, button(look, None, label))
        })
        .chain(super::shortcut(card).map(|make| {
            let label = super::SHORTCUT;
            button(Button::Plain, None, label).on(make).into()
        }));
    let facts = (more.facts.iter()).map(|(k, v)| fact(named(k), v.as_str()));
    let started = (!more.started.is_empty()).then(|| {
        let said = more.started.iter().map(|s| small(capital(s)).into());
        super::card(
            column![heading("What its start did")]
                .spacing(8)
                .extend(said),
        )
    });
    column![open, row(buttons).spacing(10).wrap().vertical_spacing(10)]
        .push(super::card(column(facts).spacing(8)))
        .spacing(14)
        .push(started)
        .into()
}
