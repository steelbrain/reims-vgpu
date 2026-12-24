//! What a VM has several of, or reims-ctl keeps: snapshots, this computer's USB devices and disks
//! to give it, and downloads; and the pages of text, its logs and its QEMU command.

use super::{E, body, boxed, button, card, error, notice, quiet, small, title};
use crate::app::{App, Message};
use crate::icon;
use crate::theme::{self, MONO, STRONG};
use crate::widget::{Look, press};
use iced::widget::{column, container, row, space, text, text_editor, text_input};
use iced::{Center, Fill};
use reims_ctl::desktop::{Ask, Board, Device, Dialog, Download, Shot, TextOf, Value};

/// A page's title, what it is about, and the way back.
fn head<'a>(name: String, about: &'a str) -> E<'a> {
    row![
        column![title(name), quiet(about)].spacing(4).width(Fill),
        button(Look::Plain, None, "Done").on(Message::Ask(Ask::Close)),
    ]
    .spacing(20)
    .into()
}

/// The rows of a list, in a card, with a line between two.
fn rows<'a>(all: Vec<E<'a>>) -> E<'a> {
    let mut list = column![];
    for (i, r) in all.into_iter().enumerate() {
        if i > 0 {
            list = list.push(container(space()).width(Fill).height(1).style(theme::line));
        }
        list = list.push(container(r).padding([13, 18]).width(Fill));
    }
    container(list).width(Fill).style(theme::card).into()
}

pub fn snapshots<'a>(
    vm: &'a str,
    running: bool,
    shots: &'a [Shot],
    left_out: &'a [String],
) -> E<'a> {
    let mut all = column![].spacing(16);
    if running {
        all = all.push(notice(
            icon::ALERT,
            |t| t.warn,
            body("It's running. Shut it down to take a snapshot or go back to one."),
        ));
    }
    all = all.push(
        button(Look::Main, Some(icon::PLUS), "Take a snapshot")
            .on_maybe((!running).then_some(Message::Ask(Ask::TakeSnapshot))),
    );
    all = all.push(if shots.is_empty() {
        E::from(card(quiet("No snapshots yet.")))
    } else {
        rows(
            (shots.iter().enumerate())
                .map(|(i, s)| {
                    row![
                        column![
                            text(s.name.as_str()).font(STRONG).size(14),
                            small(format!("{} · {}", s.taken, s.space)),
                        ]
                        .spacing(2)
                        .width(Fill),
                        button(Look::Plain, None, "Go back to it")
                            .on_maybe((!running).then_some(Message::Ask(Ask::RestoreSnapshot(i)))),
                        button(Look::Quiet, None, "Rename")
                            .on(Message::Ask(Ask::RenameSnapshot(i))),
                        press(Look::Quiet, icon::small(icon::TRASH, 18.0, |t| t.bad))
                            .on(Message::Ask(Ask::DeleteSnapshot(i))),
                    ]
                    .spacing(8)
                    .align_y(Center)
                    .into()
                })
                .collect(),
        )
    });
    for o in left_out {
        all = all.push(small(format!("Not in snapshots: {o}")));
    }
    super::page(
        head(
            format!("{vm}: snapshots"),
            "A snapshot keeps the VM's disks and settings as they are now, to go back to later.",
        ),
        all.into(),
        None,
    )
}

pub fn given<'a>(
    vm: &'a str,
    disks: bool,
    intro: &'a str,
    none: Option<&'a str>,
    devices: &'a [Device],
    hints: &'a [String],
) -> E<'a> {
    let mut all = column![].spacing(16);
    if let Some(none) = none {
        all = all.push(card(quiet(none)));
    }
    if !devices.is_empty() {
        all = all.push(rows(
            (devices.iter().enumerate())
                .map(|(i, d)| {
                    let mut about = d.what.clone();
                    if !d.here {
                        about.push_str(" · not here now");
                    }
                    for n in &d.notes {
                        about.push_str(" · ");
                        about.push_str(n);
                    }
                    let (look, label) = if d.given {
                        (Look::Plain, "Take back")
                    } else {
                        (Look::Main, "Give to the VM")
                    };
                    row![
                        column![text(d.name.as_str()).font(STRONG).size(14), small(about)]
                            .spacing(2)
                            .width(Fill),
                        button(look, None, label).on(Message::Ask(Ask::Give(i))),
                    ]
                    .spacing(12)
                    .align_y(Center)
                    .into()
                })
                .collect(),
        ));
    }
    for h in hints {
        all = all.push(notice(icon::ALERT, |t| t.warn, body(h.as_str())));
    }
    let what = if disks {
        "this computer's disks"
    } else {
        "USB devices"
    };
    super::page(head(format!("{vm}: {what}"), intro), all.into(), None)
}

pub fn downloads<'a>(files: &'a [Download], total: &'a str) -> E<'a> {
    let mut all = column![].spacing(16);
    all = if files.is_empty() {
        all.push(card(quiet("Nothing is downloaded.")))
    } else {
        all.push(rows(
            (files.iter().enumerate())
                .map(|(i, d)| {
                    row![
                        column![
                            text(d.what.as_str()).font(STRONG).size(14),
                            small(d.name.as_str()).wrapping(text::Wrapping::Glyph),
                        ]
                        .spacing(2)
                        .width(Fill),
                        text(d.size.as_str()).size(14),
                        press(Look::Quiet, icon::small(icon::TRASH, 18.0, |t| t.bad))
                            .on(Message::Ask(Ask::DeleteDownload(i))),
                    ]
                    .spacing(12)
                    .align_y(Center)
                    .into()
                })
                .collect(),
        ))
        .push(small(format!("{total} in all")))
    };
    super::page(
        head(
            "Downloads".into(),
            "What reims-ctl got from Apple and keeps for your next VM. One you delete is \
             downloaded again when a VM needs it.",
        ),
        all.into(),
        None,
    )
}

/// A VM's log, or its QEMU command, whose text can be selected.
pub fn reading<'a>(app: &'a App, name: &'a str, kind: TextOf) -> E<'a> {
    let Some((whole, content)) = &app.log else {
        return space().into();
    };
    let mut tools =
        row![button(Look::Plain, None, "Copy all").on(Message::Copy(whole.clone()))].spacing(8);
    if kind == TextOf::Command {
        tools = tools.push(
            button(Look::Plain, None, "Save as launch.sh").on(Message::Ask(Ask::SaveScript)),
        );
    }
    if let TextOf::Log { serial } = kind {
        let other = if serial { "QEMU log" } else { "Serial console" };
        tools = tools
            .push(button(Look::Plain, None, other).on(Message::Ask(Ask::OtherLog)))
            .push(
                button(Look::Plain, Some(icon::REFRESH), "Read again")
                    .on(Message::Ask(Ask::Reload)),
            );
    }
    tools = tools
        .push(space().width(Fill))
        .push(button(Look::Main, None, "Done").on(Message::Ask(Ask::Close)));
    let about = match kind {
        TextOf::Log { .. } => "Its last 2000 lines.",
        _ => "What reims-ctl starts for this VM. launch.sh goes into the VM's folder.",
    };
    column![
        column![title(name), quiet(about)].spacing(3),
        tools,
        text_editor(content)
            .font(MONO)
            .size(12.5)
            .padding(14)
            .height(Fill)
            .wrapping(text::Wrapping::WordOrGlyph)
            .on_action(Message::Log)
            .style(theme::editor),
    ]
    .spacing(14)
    .padding(iced::padding::top(24).horizontal(32).bottom(20))
    .into()
}

/// The question of a snapshot's name.
pub fn snapshot_name<'a>(app: &'a App, board: &'a Board, rename: bool) -> Option<E<'a>> {
    let f = app.filling.as_ref()?;
    let field = f.form.fields.first()?;
    let Value::Text {
        text: name,
        placeholder,
        ..
    } = &field.value
    else {
        return None;
    };
    let wrong = match &board.dialog {
        Some(Dialog::Form { error, .. }) => error.as_deref(),
        _ => None,
    };
    let key = field.key;
    let input = text_input(placeholder, name)
        .on_input(move |s| Message::Text(key, s))
        .on_submit(Message::Submit)
        .size(14)
        .padding([10, 12])
        .style(theme::input);
    let mut inner = column![small(field.help.as_str()), input].spacing(10);
    if let Some(e) = wrong {
        inner = inner.push(error(e));
    }
    let (name, label) = if rename {
        ("Rename the snapshot", "Rename")
    } else {
        ("Take a snapshot", "Take it")
    };
    let buttons = row![
        button(Look::Main, None, label).on(Message::Submit),
        button(Look::Plain, None, "Cancel").on(Message::Ask(Ask::Close)),
    ]
    .spacing(10);
    Some(boxed(name, inner.into(), buttons.into()))
}
