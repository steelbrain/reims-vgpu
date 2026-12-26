//! This computer: the welcome while there is no VM, and what is found of it.

use super::{
    E, body, button, card, explained, grey, heading, notice, problem, problem_with, quiet,
    sentence, small, title, to_run,
};
use crate::app::Message;
use crate::icon;
use crate::theme::STRONG;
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
    .max_width(560)
    .push(opening(board));
    // What stands in a VM's way comes before the button that makes one.
    if !bad.is_empty() {
        let list = bad.iter().map(|c| {
            let label = text(c.what.as_str()).font(STRONG).size(14);
            let said = column![explained(label, &c.more), body(c.said.as_str()).width(Fill)];
            notice(icon::ALERT, |t| t.warn, mending(board, c, said.spacing(4)))
        });
        all = all
            .push(heading("Look at this first"))
            .push(column(list).spacing(10));
    }
    all = match (super::kind(board), board.kinds.first()) {
        (Some(k), _) => all.push(
            button(Look::Main, Some(icon::PLUS), "Create your first VM")
                .on(Message::Ask(Ask::Create(k.id))),
        ),
        (None, Some(k)) => all.push(k.why_not.as_deref().map(problem)),
        (None, None) => all.push(problem("reims-ctl can't run VMs on this computer.")),
    };
    if board.checks.is_none() {
        all = all.push(small("Checking this computer…"));
    } else if bad.is_empty() {
        all = all.push(ready());
    }
    let all = container(all).padding([48, 40]).center_x(Fill);
    iced::widget::scrollable(all)
        .height(Fill)
        .style(crate::theme::scroll)
        .into()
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

pub fn page(board: &Board) -> E<'_> {
    let mut all = column![].spacing(18);
    all = all.push(match &board.checks {
        None => small("Checking this computer…").into(),
        Some(checks) => {
            let rows = checks.iter().map(|c| check(board, c));
            let list: E = card(column(rows).spacing(13)).into();
            list
        }
    });
    all = all.push(board.services.as_ref().map(|s| services(s, false)));
    let checked = board.checks.is_some();
    let no_update = board.no_update.as_deref();
    all = all.push(
        row![
            grey(
                button(Look::Plain, Some(icon::REFRESH), "Check again"),
                checked.then_some(Message::Ask(Ask::Check)),
                Some("It is being checked"),
            ),
            grey(
                button(Look::Plain, Some(icon::DOWNLOAD), "Update reims-ctl"),
                no_update.is_none().then_some(Message::Ask(Ask::Update)),
                no_update,
            ),
        ]
        .spacing(10),
    );
    // A tip's command can't be copied.
    all = all.push(no_update.and_then(|why| {
        let run = super::commands(why)?;
        let why = sentence(why);
        let why = small(format!("{}.", why.trim_end_matches('.')));
        Some(column![why, run].spacing(8))
    }));
    let about = format!("{} · reims-ctl {}", board.host, board.version);
    super::page(
        column![title("This computer"), quiet(about)]
            .spacing(4)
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

/// `said`, of what is wrong with `c`, and below it the commands and the button that mend it.
fn mending<'a>(
    board: &Board,
    c: &Check,
    said: iced::widget::Column<'a, Message>,
) -> iced::widget::Column<'a, Message> {
    column![said]
        .spacing(10)
        .push(to_run(&c.run))
        .push(mend(board, c))
}

fn check<'a>(board: &'a Board, c: &'a Check) -> E<'a> {
    let (i, color): (_, fn(&crate::theme::Tones) -> iced::Color) = if c.ok {
        (icon::CHECK, |t| t.good)
    } else {
        (icon::ALERT, |t| t.bad)
    };
    let said = small(c.said.as_str())
        .width(Fill)
        .wrapping(text::Wrapping::WordOrGlyph);
    let label = text(c.what.as_str()).font(STRONG).size(13);
    // The first line of each is as high as a label with a "?".
    let high = 22.0;
    row![
        container(icon::small(i, 18.0, color)).center_y(high),
        container(explained(label, &c.more))
            .width(170)
            .center_y(high),
        mending(board, c, column![said].padding(iced::padding::top(1.5))),
    ]
    .spacing(12)
    .into()
}
