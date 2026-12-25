//! This computer: the welcome while there is no VM, and what reims-ctl doctor finds.

use super::{
    E, body, button, card, commands, heading, named, problem, problem_with, quiet, small, title,
};
use crate::app::Message;
use crate::icon;
use crate::theme::STRONG;
use crate::widget::Look;
use iced::widget::{column, container, row, space, text};
use iced::{Center, Fill};
use reims_ctl::desktop::{Ask, Board, Check, Mend, Services, sentence};

/// The window's first page.
pub fn welcome(board: &Board) -> E<'_> {
    let bad: Vec<&Check> = (board.checks.iter().flatten()).filter(|c| !c.ok).collect();
    let mut all = column![
        icon::project(84.0),
        text("Run macOS on this computer").font(STRONG).size(30),
        body(
            "A virtual machine, or VM, is a Mac in a window. reims-ctl gets macOS from Apple, sets \
             the VM up, and shows you each step of installing it."
        ),
    ]
    .spacing(18)
    .max_width(560)
    .push(opening(board));
    // What stands in a VM's way comes before the button that makes one.
    if !bad.is_empty() {
        let list = bad.iter().map(|c| {
            let what = named(&c.what);
            let said = match c.detail.starts_with(&what) {
                true => c.detail.clone(),
                false => format!("{what}: {}", c.detail),
            };
            column![problem(&said)]
                .spacing(10)
                .push(turn_on(board, c))
                .push(mend(c))
                .into()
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
        small("This computer has all that a VM needs.")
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
    all = all.push(
        row![
            button(Look::Plain, Some(icon::REFRESH), "Check again")
                .on_maybe(board.checks.is_some().then_some(Message::Ask(Ask::Check))),
            button(Look::Plain, Some(icon::DOWNLOAD), "Update reims-ctl").on_maybe(
                board
                    .no_update
                    .is_none()
                    .then_some(Message::Ask(Ask::Update))
            ),
        ]
        .spacing(10),
    );
    all = all.push(board.no_update.as_deref().map(|why| {
        column![small(super::capital(&sentence(why)))]
            .spacing(10)
            .push(commands(why))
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
    let row = row.push(small("Your system may ask for your password."));
    let below = column![].spacing(10).push(s.touches.as_deref().map(small));
    let below = below.push(row.align_y(Center));
    problem_with(&s.said, Some(below.into()))
}

/// The button that has Homebrew install what `c` says this Mac lacks, or that leads to Homebrew.
fn mend<'a>(c: &Check) -> Option<E<'a>> {
    let (label, note) = match c.mend.as_ref()? {
        Mend::Install(_) => (
            "Install them",
            "Homebrew lists them in a Terminal window and asks first. Come back when it is done.",
        ),
        Mend::GetHomebrew => (
            "Get Homebrew",
            "Its page has the one line that installs it. Come back here when it is done.",
        ),
    };
    let button = button(Look::Plain, None, label).on(Message::Ask(Ask::Mend));
    let row = row![button, small(note)].spacing(12);
    Some(row.align_y(Center).into())
}

/// The button that turns the Windows Hypervisor Platform on, where `c` is that it is off.
fn turn_on<'a>(board: &Board, c: &Check) -> Option<E<'a>> {
    let (label, note) = match board.turning_on {
        true => ("Turning it on…", "Windows can take a few minutes."),
        false => (
            "Turn it on",
            "Windows asks for an administrator. Restart Windows after it.",
        ),
    };
    c.can_turn_on.then(|| {
        row![
            button(Look::Plain, None, label)
                .on_maybe((!board.turning_on).then_some(Message::Ask(Ask::TurnOn))),
            small(note),
        ]
        .spacing(12)
        .align_y(Center)
        .into()
    })
}

fn check<'a>(board: &'a Board, c: &'a Check) -> E<'a> {
    let (i, color): (_, fn(&crate::theme::Tones) -> iced::Color) = if c.ok {
        (icon::CHECK, |t| t.good)
    } else {
        (icon::ALERT, |t| t.bad)
    };
    let detail = small(c.detail.as_str())
        .width(Fill)
        .wrapping(text::Wrapping::WordOrGlyph);
    let commands = (!c.ok).then(|| commands(&c.detail)).flatten();
    row![
        icon::small(i, 18.0, color),
        text(named(&c.what)).font(STRONG).size(13).width(170),
        column![detail]
            .spacing(10)
            .push(commands)
            .push(turn_on(board, c))
            .push(mend(c)),
        space(),
    ]
    .spacing(12)
    .into()
}
