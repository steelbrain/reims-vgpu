//! This computer: the welcome while there is no VM, and what is found of it.

use super::{
    E, EDGE, SIDE, body, button, card, cut, explained, grey, heading, notice, problem,
    problem_with, quiet, sentence, small, title, to_run,
};
use crate::app::{App, Message};
use crate::icon;
use crate::theme::{SANS, STRONG};
use crate::widget::Look;
use iced::widget::{column, container, row, text};
use iced::{Center, Fill};
use reims_ctl::desktop::{Ask, Board, Check, Mend, Services};

/// The window's first page.
pub fn welcome(board: &Board) -> E<'_> {
    let bad: Vec<&Check> = (board.checks.iter().flatten()).filter(|c| !c.ok).collect();
    let mut all = column![
        icon::project(84.0),
        explained(
            text("Run macOS on this computer").font(STRONG).size(30),
            "A virtual machine, or VM, is a Mac in a window. reims-ctl gets macOS from Apple, sets \
             the VM up, and shows you each step of installing it.",
        ),
    ]
    .spacing(18)
    .width(Fill)
    .max_width(560);
    all = match (super::kind(board), board.kinds.first()) {
        (Some(k), _) => all.push(
            button(Look::Main, Some(icon::PLUS), "Create your first VM")
                .on(Message::Ask(Ask::Create(k.id))),
        ),
        (None, Some(k)) => all.push(k.why_not.as_deref().map(problem)),
        (None, None) => all.push(problem("reims-ctl can't run VMs on this computer.")),
    };
    // What the check finds comes below all that was there before it.
    all = match (&board.checks, bad.is_empty()) {
        (None, _) => all.push(small("Checking this computer…")),
        (Some(_), true) => all.push(ready()),
        (Some(_), false) => all
            .push(heading("This computer needs something first"))
            .push(column(bad.iter().map(|c| wrong(board, c))).spacing(10)),
    };
    let all = container(all.push(opening(board)))
        .padding([48, 40])
        .center_x(Fill);
    iced::widget::scrollable(all)
        .height(Fill)
        .style(crate::theme::scroll)
        .into()
}

/// What is wrong with this computer, in a card, with what mends it.
fn wrong<'a>(board: &Board, c: &'a Check) -> E<'a> {
    let label = text(c.what.as_str()).font(STRONG).size(14);
    let said = column![explained(label, &c.more), body(c.said.as_str()).width(Fill)].spacing(4);
    let all = column![said]
        .spacing(10)
        .push(to_run(&c.run))
        .push(mend(board, c));
    notice(icon::ALERT, |t| t.warn, all)
}

fn ready<'a>() -> E<'a> {
    row![
        icon::small(icon::CHECK, 18.0, |t| t.good),
        small("This computer is ready.")
    ]
    .spacing(8)
    .align_y(Center)
    .into()
}

pub fn page<'a>(app: &App, board: &'a Board) -> E<'a> {
    let mut all = column![].spacing(18);
    let checks = board.checks.iter().flatten();
    // What is wrong is apart from the list of what works, whose rows are all of one height.
    let bad: Vec<E> = (checks.clone().filter(|c| !c.ok))
        .map(|c| wrong(board, c))
        .chain(board.services.as_ref().map(|s| services(s, false)))
        .collect();
    all = all.push((!bad.is_empty()).then(|| column(bad).spacing(10)));
    all = all.push(match &board.checks {
        None => small("Checking this computer…").into(),
        Some(_) => {
            let list: E = card(column(checks.filter(|c| c.ok).map(works)).spacing(13)).into();
            list
        }
    });
    let no_update = board.no_update.as_deref();
    // A tip's command can't be copied.
    all = all.push(no_update.and_then(|why| {
        let run = super::commands(why)?;
        let why = sentence(why);
        let why = small(format!("{}.", why.trim_end_matches('.')));
        Some(column![why, run].spacing(8))
    }));
    let about = format!("{} · reims-ctl {}", board.host, board.version);
    // A small window has less room for both.
    let (check, buttons) = match app.size.width < 860.0 {
        true => ("Check", 300.0),
        false => ("Check again", 340.0),
    };
    let room = app.size.width - SIDE - 2.0 * EDGE - 16.0 - buttons;
    let short = cut(&about, room - 28.0, 14, SANS);
    let more = if short == about {
        ""
    } else {
        &format!("{about}.")
    };
    let line = super::whole(quiet(short.clone()), &short, &about);
    let buttons = row![
        grey(
            button(Look::Plain, Some(icon::REFRESH), check),
            (!board.checking).then_some(Message::Ask(Ask::Check)),
            Some("It is being checked"),
        ),
        grey(
            button(Look::Plain, Some(icon::DOWNLOAD), "Update reims-ctl"),
            no_update.is_none().then_some(Message::Ask(Ask::Update)),
            no_update,
        ),
    ];
    super::page(
        row![
            column![
                title("This computer"),
                container(explained(line, more)).center_y(22)
            ]
            .spacing(3)
            .width(Fill),
            buttons.spacing(10),
        ]
        .spacing(16)
        .align_y(Center)
        .into(),
        all.into(),
        None,
    )
}

/// The notice of old [`Services`] that stands over the window's first page, until the person puts
/// their update off: then it is on this computer's page alone.
pub fn opening(board: &Board) -> Option<E<'_>> {
    let old = board.services.as_ref().filter(|s| !s.put_off);
    old.map(|s| services(s, true))
}

/// Old [`Services`], with what updates them, and `later`, where it can wait.
fn services(s: &Services, later: bool) -> E<'_> {
    let label = if s.busy { "Updating…" } else { "Update now" };
    let renew = (!s.busy).then_some(Message::Ask(Ask::RenewServices));
    let mut row = row![button(Look::Plain, None, label).on_maybe(renew)].spacing(10);
    if later && !s.busy {
        row = row.push(button(Look::Quiet, None, "Not now").on(Message::Ask(Ask::ServicesLater)));
    }
    let asks = "Your system may ask for your password.";
    let more = match &s.touches {
        Some(touches) => format!("{touches} {asks}"),
        None => asks.into(),
    };
    problem_with(&s.said, &more, Some(row.into()))
}

/// The button that does what [`Check::mend`] or [`Check::can_turn_on`] says.
fn mend<'a>(board: &Board, c: &Check) -> Option<E<'a>> {
    let (label, ask) = match &c.mend {
        Some(Mend::Install(_)) => ("Install them", Ask::Mend),
        Some(Mend::GetHomebrew) => ("Get Homebrew", Ask::Mend),
        None if !c.can_turn_on => return None,
        None if board.turning_on => ("Turning it on…", Ask::TurnOn),
        None => ("Turn it on", Ask::TurnOn),
    };
    let can = c.mend.is_some() || !board.turning_on;
    let button = button(Look::Plain, None, label);
    Some(button.on_maybe(can.then_some(Message::Ask(ask))).into())
}

/// What works, by its name or its number.
fn works(c: &Check) -> E<'_> {
    let label = text(c.what.as_str()).font(STRONG).size(13);
    let said = small(c.said.as_str())
        .width(Fill)
        .wrapping(text::Wrapping::WordOrGlyph);
    // As high as a label with a "?", whether it has one or not.
    let high = 22.0;
    row![
        container(icon::small(icon::CHECK, 18.0, |t| t.good)).center_y(high),
        container(explained(label, &c.more))
            .width(170)
            .center_y(high),
        container(said).padding(iced::padding::top(1.5)),
    ]
    .spacing(12)
    .into()
}
