//! This computer: the welcome while there is no VM, and what reims-ctl doctor finds.

use super::{E, body, button, capital, card, heading, problem, quiet, small, title};
use crate::app::Message;
use crate::icon;
use crate::theme::STRONG;
use crate::widget::Look;
use iced::widget::{column, container, row, space, text};
use iced::{Center, Fill};
use reims_ctl::desktop::{Ask, Board, Check};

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
    .max_width(560);
    // What stands in a VM's way comes before the button that makes one.
    if !bad.is_empty() {
        let list = (bad.iter()).map(|c| problem(format!("{}: {}", named(&c.what), c.detail)));
        all = all
            .push(heading("Look at this first"))
            .push(column(list).spacing(10));
    }
    all = match board.kinds.first() {
        Some(k) => all.push(
            button(Look::Main, Some(icon::PLUS), "Create your first VM")
                .on(Message::Ask(Ask::Create(k.id))),
        ),
        None => all.push(problem("reims-ctl can't run VMs on this computer.")),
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

/// What reims-ctl doctor calls `what`, as a person writes it.
fn named(what: &str) -> String {
    match what {
        "cpu" | "gpu" | "kvm" | "qemu" | "usb" => what.to_uppercase(),
        _ => capital(what),
    }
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
            let rows = checks.iter().map(check);
            let list: E = card(column(rows).spacing(13)).into();
            list
        }
    });
    all = all.push(
        row![
            button(Look::Plain, Some(icon::REFRESH), "Check again")
                .on_maybe(board.checks.is_some().then_some(Message::Ask(Ask::Check))),
            button(Look::Plain, Some(icon::DOWNLOAD), "Update reims-ctl")
                .on(Message::Ask(Ask::Update)),
        ]
        .spacing(10),
    );
    let about = format!("{} · reims-ctl {}", board.host, board.version);
    super::page(
        column![title("This computer"), quiet(about)]
            .spacing(4)
            .into(),
        all.into(),
        None,
    )
}

fn check(c: &Check) -> E<'_> {
    let (i, color): (_, fn(&crate::theme::Tones) -> iced::Color) = if c.ok {
        (icon::CHECK, |t| t.good)
    } else {
        (icon::ALERT, |t| t.bad)
    };
    row![
        icon::small(i, 18.0, color),
        text(named(&c.what)).font(STRONG).size(13).width(170),
        small(c.detail.as_str())
            .width(Fill)
            .wrapping(text::Wrapping::WordOrGlyph),
        space(),
    ]
    .spacing(12)
    .into()
}
