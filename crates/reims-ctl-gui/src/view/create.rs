//! Making a VM, in three steps: which macOS, its name and size, and a last look before it is made.
//! Each has the answers most people keep already filled in; every other option of the step is one
//! switch away, and can stay as it is. What a step can't go on without is never behind the switch.

use super::{E, body, button, card, error, explained, fact, fields, progress, title};
use crate::app::{App, Filling, Message, Step, shown_value};
use crate::icon;
use crate::theme::{STRONG, tones};
use crate::tip;
use crate::widget::{Look, press};
use iced::widget::{column, container, row, space, text};
use iced::{Center, Fill, Theme};
use reims_ctl::desktop::{Ask, Board, Kind};

/// The kind of VM this program walks through as a download from Apple by version.
const X86_64: &str = "q35-x86_64";

/// What the first step asks beside the version: where macOS comes from, and the file that it does.
const SOURCE: &[&str] = &["source", "installer", "disk_path", "disk_mode"];
/// The file, or the folder, that an arm64 VM's list of versions asks for.
const FILE: &[&str] = &["ipsw", "vm_folder"];
/// The step's other options.
const WAYS: &[&str] = &["installer_kind", "release"];

/// The second step's, and its others; one of the form's that no list names comes after them.
const SIZE: &[&str] = &["name", "cores", "memory", "disk_size"];
const MORE: &[&str] = &[
    "threads_per_core",
    "dir",
    "graphics",
    "gpu",
    "resolution",
    "refresh_rate",
    "network",
    "bridged",
    "ssh_port",
    "wireless",
    "audio",
    "logs",
    "opencore",
];

/// What opens a step's other options.
const OTHERS: &str = "More options (all optional)";

/// The field that lists the versions of macOS: an x86-64 VM's `macos`, and an arm64 VM's `source`.
fn versions(kind: &str) -> &'static str {
    if kind == X86_64 { "macos" } else { "source" }
}

/// The fields no step names.
fn other(f: &Filling) -> Vec<&'static str> {
    let named = |k: &str| {
        k == "macos"
            || [SOURCE, FILE, WAYS, SIZE, MORE]
                .iter()
                .any(|l| l.contains(&k))
    };
    (f.form.fields.iter())
        .map(|f| f.key)
        .filter(|k| !named(k))
        .collect()
}

pub fn page<'a>(
    app: &'a App,
    board: &'a Board,
    f: &'a Filling,
    kind: &'static str,
    busy: Option<&'a str>,
    wrong: Option<&'a str>,
) -> E<'a> {
    if let Some(step) = busy {
        return making(f, step);
    }
    let shown = match f.step {
        Step::Macos => macos(app, board, f, kind),
        Step::Size => size(app, f),
        Step::Check => check(f, kind, wrong),
    };
    let back = match f.step {
        Step::Macos => button(Look::Plain, None, "Cancel").on(Message::Ask(Ask::Close)),
        Step::Size => button(Look::Plain, None, "Back").on(Message::Step(Step::Macos)),
        Step::Check => button(Look::Plain, None, "Back").on(Message::Step(Step::Size)),
    };
    let (keys, label, does): (Vec<_>, _, _) = match f.step {
        Step::Macos => (
            [&[versions(kind)], SOURCE, FILE, WAYS].concat(),
            "Next",
            Message::Step(Step::Size),
        ),
        // In the order they stand in, for the first that is missing to be the first one seen.
        Step::Size => (
            [SIZE, MORE, &fields::all(f).collect::<Vec<_>>()].concat(),
            "Next",
            Message::Step(Step::Check),
        ),
        Step::Check => (fields::all(f).collect(), "Create", Message::Submit),
    };
    let missing = fields::missing(f, keys.iter().copied());
    // Beside the button too, where it moves nothing: that the macOS that is picked is emulated.
    let heed = || {
        let picked = fields::shown(f, versions(kind)).filter(|_| f.step == Step::Macos)?;
        Some(super::why_not(&f.form.note_of(picked)?).into())
    };
    let said = missing.or_else(heed);
    let next = fields::go(f, keys.into_iter(), label, does);
    // What the list of the first step is of is behind the step's own name.
    let about = match f.step {
        Step::Macos => fields::shown(f, versions(kind)).and_then(|f| f.told()),
        _ => None,
    };
    super::page(
        column![title("New VM"), steps(f.step, about)]
            .spacing(12)
            .padding(iced::padding::bottom(8))
            .into(),
        shown,
        Some(
            row![back, space().width(Fill)]
                .push(said)
                .push(next)
                .spacing(14)
                .align_y(Center)
                .into(),
        ),
    )
}

/// The steps' names: those done can be gone back to, and the one that is open says `about` it.
fn steps<'a>(at: Step, about: Option<&str>) -> E<'a> {
    let names = Step::ALL.iter().enumerate().map(|(i, (step, name))| {
        let on = *step == at;
        let label = text(format!("{}. {name}", i + 1))
            .size(14)
            .style(move |theme: &Theme| text::Style {
                color: Some(if on {
                    tones(theme).accent_text
                } else {
                    tones(theme).quiet
                }),
            });
        let label = if on { label.font(STRONG) } else { label };
        let step = press(Look::Bare, label).on_maybe((*step < at).then_some(Message::Step(*step)));
        match about.filter(|_| on) {
            Some(about) => explained(step, about),
            // The first step has a "?" while it lists versions, and its place while it doesn't.
            None if on && at == Step::Macos => container(step)
                .padding(iced::padding::right(super::TO_MARK + tip::MARK))
                .into(),
            None => step.into(),
        }
    });
    // As high with a "?" as without.
    container(row(names).spacing(24).align_y(Center))
        .center_y(22)
        .into()
}

fn macos<'a>(app: &'a App, board: &'a Board, f: &'a Filling, kind: &'static str) -> E<'a> {
    let key = versions(kind);
    // Where macOS comes from stands in its place whichever is picked, over what that needs.
    let from: Vec<&str> = SOURCE.iter().copied().filter(|k| *k != key).collect();
    let mut all = column![].spacing(14).push(fields::group(app, f, &from));
    if let Some(field) = fields::shown(f, key)
        && let reims_ctl::desktop::Value::Choice { options, index } = &field.value
    {
        all = all.push(fields::radios(key, options, *index, &field.refused));
    }
    all = all.push(fields::group(app, f, FILE));
    let mut rows: Vec<E> = kinds(app, &board.kinds, kind).into_iter().collect();
    rows.extend(fields::lines(app, f, WAYS));
    if !rows.is_empty() {
        let does = Message::Every(!app.every);
        all = all.push(fields::more(app.every, OTHERS, does));
        if app.every {
            all = all.push(super::rows(rows));
        } else {
            all = all.push(fields::group(
                app,
                f,
                &fields::wrong(f, WAYS.iter().copied()),
            ));
        }
    }
    all.into()
}

/// The kinds of VM this computer runs, to make another kind than its own; None where there is one.
fn kinds<'a>(app: &App, all: &[Kind], now: &str) -> Option<E<'a>> {
    let can: Vec<&Kind> = all.iter().filter(|k| k.why_not.is_none()).collect();
    let index = can.iter().position(|k| k.id == now)?;
    let picks = can.iter().map(|k| {
        let does = match k.id == now {
            true => Message::Step(Step::Macos),
            false => Message::Ask(Ask::Create(k.id)),
        };
        (k.label.to_string(), does)
    });
    let slow = can.iter().find_map(|k| k.slow.clone()).unwrap_or_default();
    let list = fields::dropdown(fields::control_width(app), picks.collect(), index);
    (can.len() > 1).then(|| fields::setting(app, "Kind of Mac", &slow, None, false, list))
}

fn size<'a>(app: &'a App, f: &'a Filling) -> E<'a> {
    let mut all = column![]
        .spacing(14)
        .push(fields::group(app, f, SIZE))
        .push(fields::more(app.every, OTHERS, Message::Every(!app.every)));
    let more = MORE.iter().copied().chain(other(f));
    let keys: Vec<&str> = match app.every {
        true => more.collect(),
        false => fields::wrong(f, more),
    };
    all = all.push(fields::group(app, f, &keys));
    all.into()
}

/// The last look, and below it what the VM was refused for.
fn check<'a>(f: &'a Filling, kind: &str, wrong: Option<&str>) -> E<'a> {
    let first = [versions(kind), "source", "installer_kind"];
    let keys = (first.into_iter())
        .filter(|k| *k == versions(kind) || f.changed(k) || *k == "installer_kind")
        .chain(SIZE.iter().copied())
        .chain(
            (f.form.fields.iter())
                .map(|x| x.key)
                .filter(|k| !first.contains(k) && !SIZE.contains(k) && f.changed(k)),
        );
    let mut facts = column![].spacing(9);
    for field in keys.filter_map(|k| fields::shown(f, k)) {
        let mut value = shown_value(&field.value);
        if value.is_empty() {
            value = match field.key {
                "name" => f.form.name_if_empty(),
                _ => f.form.stands_for(field).unwrap_or("automatic".into()),
            };
        }
        facts = facts.push(fact(field.label.as_str(), value));
    }
    column![card(facts)]
        .push(wrong.map(error))
        .spacing(14)
        .into()
}

/// While the VM is made.
fn making<'a>(f: &'a Filling, step: &'a str) -> E<'a> {
    let name = f.form.text("name");
    let name = if name.is_empty() {
        "your VM".into()
    } else {
        name
    };
    super::page(
        title(format!("Making {name}")).into(),
        column![
            card(progress(step)),
            explained(
                body("Closing reims-ctl stops it."),
                "Making it again goes on with a download where it stopped.",
            ),
            container(
                button(Look::Plain, Some(icon::RIGHT), "Go on in the background")
                    .on(Message::Ask(Ask::Close))
            ),
        ]
        .spacing(16)
        .into(),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pages;

    #[test]
    fn every_option_of_a_new_vm_has_its_step() {
        for f in [pages::create(), pages::create_arm64()] {
            assert_eq!(other(&f), Vec::<&str>::new());
        }
    }
}
