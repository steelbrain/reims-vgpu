//! What a VM has several of, or reims-ctl keeps: snapshots, this computer's USB devices and disks
//! to give it, and downloads; and the pages of text, its logs and its QEMU command.

use super::{E, body, boxed, button, card, error, notice, quiet, small, title, why_not};
use crate::app::{App, Message};
use crate::icon;
use crate::theme::{self, MONO, STRONG, Tones};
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

/// The button that deletes a row's thing, grey where it can't now.
fn trash<'a>(does: Option<Message>) -> E<'a> {
    let tint = match does {
        Some(_) => |t: &Tones| t.bad,
        None => |t: &Tones| t.quiet,
    };
    press(Look::Quiet, icon::small(icon::TRASH, 18.0, tint))
        .on_maybe(does)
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
    wait: Option<&'a str>,
    shots: &'a [Shot],
    left_out: &'a [String],
) -> E<'a> {
    let mut all = column![].spacing(16);
    let now = |m: Message| wait.is_none().then_some(m);
    all = all.push(wait.map(|why| {
        let why = body(why);
        notice(icon::ALERT, |t| t.warn, why)
    }));
    all = all.push(
        button(Look::Main, Some(icon::PLUS), "Take a snapshot")
            .on_maybe(now(Message::Ask(Ask::TakeSnapshot))),
    );
    all = all.push(if shots.is_empty() {
        E::from(card(quiet("No snapshots yet.")))
    } else {
        rows(
            (shots.iter())
                .map(|s| {
                    let named = |ask: fn(String) -> Ask| Message::Ask(ask(s.name.clone()));
                    row![
                        column![
                            text(s.name.as_str()).font(STRONG).size(14),
                            small(format!("{} · {}", s.taken, s.space)),
                        ]
                        .spacing(2)
                        .width(Fill),
                        button(Look::Plain, None, "Go back to it")
                            .on_maybe(now(named(Ask::RestoreSnapshot))),
                        button(Look::Quiet, None, "Rename").on(named(Ask::RenameSnapshot)),
                        trash(now(named(Ask::DeleteSnapshot))),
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
            (devices.iter())
                .map(|d| {
                    let mut about = d.what.clone();
                    if !d.here {
                        about.push_str(" · not here now");
                    }
                    for n in &d.notes {
                        about.push_str(" · ");
                        about.push_str(n);
                    }
                    let label = if d.given {
                        "Take back"
                    } else {
                        "Give to the VM"
                    };
                    row![
                        column![text(d.name.as_str()).font(STRONG).size(14), small(about)]
                            .push(d.why_not.as_deref().map(why_not))
                            .spacing(2)
                            .width(Fill),
                        button(Look::Plain, None, label).on_maybe(
                            (d.why_not.is_none()).then(|| Message::Ask(Ask::Give(d.key.clone())))
                        ),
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
            (files.iter())
                .map(|d| {
                    row![
                        column![
                            text(d.what.as_str()).font(STRONG).size(14),
                            small(d.name.as_str()).wrapping(text::Wrapping::Glyph),
                        ]
                        .push(d.in_use.as_deref().map(why_not))
                        .spacing(2)
                        .width(Fill),
                        text(d.size.as_str()).size(14),
                        trash(
                            (d.in_use.is_none())
                                .then(|| Message::Ask(Ask::DeleteDownload(d.name.clone())))
                        ),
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
        tools = tools
            .push(button(Look::Plain, None, "Save to folder").on(Message::Ask(Ask::SaveScript)));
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
    let about = match kind {
        TextOf::Log { .. } => "Its last 2000 lines.",
        _ if cfg!(windows) => {
            "What reims-ctl starts this VM with. Saved, it is launch.cmd in the VM's folder."
        }
        _ => "What reims-ctl starts this VM with. Saved, it is launch.sh in the VM's folder.",
    };
    column![
        head(name.into(), about),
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
        .on_submit_maybe(f.form.wrong(key).is_none().then_some(Message::Submit))
        .size(14)
        .padding([10, 12])
        .style(theme::input);
    let mut inner = column![small(field.help.as_str()), input].spacing(10);
    let not_yet = f.form.wrong(key);
    inner = inner.push(not_yet.as_deref().map(why_not));
    if let Some(e) = wrong {
        inner = inner.push(error(e));
    }
    let (name, label) = if rename {
        ("Rename the snapshot", "Rename")
    } else {
        ("Take a snapshot", "Take it")
    };
    let buttons = row![
        button(Look::Main, None, label).on_maybe(not_yet.is_none().then_some(Message::Submit)),
        button(Look::Plain, None, "Cancel").on(Message::Ask(Ask::Close)),
    ]
    .spacing(10);
    Some(boxed(name, inner.into(), buttons.into()))
}
