//! Making a VM, in three steps: which macOS, its name and size, and a last look before it is made.
//! Each has the answers most people keep already filled in; every other option of the step is one
//! switch away.

use super::{
    E, body, button, card, error, fact, fields, heading, progress, quiet, small, title, why_not,
};
use crate::app::{App, Filling, Message, Step, shown_value};
use crate::icon;
use crate::theme::{STRONG, tones};
use crate::widget::{Look, press};
use iced::widget::{column, container, row, space, text};
use iced::{Fill, Theme};
use reims_ctl::desktop::{Ask, Board, Field, Kind};

/// The kind of VM this program walks through as a download from Apple by version.
const X86_64: &str = "q35-x86_64";

/// The first step's other options.
const SOURCE: &[&str] = &[
    "source",
    "ipsw",
    "installer_kind",
    "release",
    "installer",
    "disk_path",
    "disk_mode",
    "opencore",
];

/// The second step's, and its others; one of the form's that no list names comes after them.
const SIZE: &[&str] = &["name", "cpus", "memory", "disk_size"];
const MORE: &[&str] = &[
    "dir",
    "graphics",
    "gpu",
    "resolution",
    "refresh_rate",
    "network",
    "ssh_port",
    "wireless",
    "audio",
    "logs",
];

/// The field that lists the versions of macOS: an x86-64 VM's `macos`, and an arm64 VM's `source`.
fn versions(kind: &str) -> &'static str {
    if kind == X86_64 { "macos" } else { "source" }
}

/// The fields no step names.
fn other(f: &Filling) -> Vec<&'static str> {
    let named =
        |k: &str| k == "macos" || SOURCE.contains(&k) || SIZE.contains(&k) || MORE.contains(&k);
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
        Step::Check => check(f, kind),
    };
    let mut inner = column![].spacing(16);
    if let (Some(e), Step::Check) = (wrong, f.step) {
        inner = inner.push(error(e));
    }
    let back = match f.step {
        Step::Macos => button(Look::Plain, None, "Cancel").on(Message::Ask(Ask::Close)),
        Step::Size => button(Look::Plain, None, "Back").on(Message::Step(Step::Macos)),
        Step::Check => button(Look::Plain, None, "Back").on(Message::Step(Step::Size)),
    };
    let next = match f.step {
        Step::Macos => {
            let of_it = SOURCE.iter().copied().chain([versions(kind)]);
            let right = fields::wrong(f, of_it).is_empty();
            button(Look::Main, None, "Next").on_maybe(right.then_some(Message::Step(Step::Size)))
        }
        Step::Size => button(Look::Main, None, "Next")
            .on_maybe((!f.form.any_wrong()).then_some(Message::Step(Step::Check))),
        Step::Check => button(Look::Main, None, "Create").on(Message::Submit),
    };
    super::page(
        column![title("New VM"), steps(f.step)]
            .spacing(12)
            .padding(iced::padding::bottom(8))
            .into(),
        inner.push(shown).into(),
        Some(row![back, space().width(Fill), next].into()),
    )
}

/// The steps' names: those done can be gone back to.
fn steps<'a>(at: Step) -> E<'a> {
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
        press(Look::Bare, label)
            .on_maybe((*step < at).then_some(Message::Step(*step)))
            .into()
    });
    row(names).spacing(24).into()
}

fn macos<'a>(app: &'a App, board: &'a Board, f: &'a Filling, kind: &'static str) -> E<'a> {
    let key = versions(kind);
    let mut all = column![].spacing(14);
    match fields::shown(f, key) {
        Some(Field {
            value: reims_ctl::desktop::Value::Choice { options, index },
            refused,
            ..
        }) => {
            all = all
                .push(heading("Which macOS do you want?"))
                .push(quiet("reims-ctl gets it from Apple."))
                .push(fields::radios(key, options, *index, refused));
        }
        _ => {
            all = all.push(quiet(
                "The VM starts from an installer or a disk of your own.",
            ))
        }
    }
    // An arm64 VM's list has "An IPSW of my own", which asks for its file at once.
    if !app.every && fields::shown(f, "ipsw").is_some() {
        all = all.push(fields::group(f, &["ipsw"], &app.explained));
    }
    all = all.push(fields::every(app.every, "More ways to start"));
    if app.every {
        if board.kinds.len() > 1 {
            all = all.push(kinds(&board.kinds, kind));
        }
        let keys: Vec<&str> = SOURCE.iter().copied().filter(|k| *k != key).collect();
        all = all.push(fields::group(f, &keys, &app.explained));
    }
    all.into()
}

/// The kinds of VM this computer runs, to make another kind than its own.
fn kinds<'a>(all: &'a [Kind], now: &str) -> E<'a> {
    let rows = all.iter().map(|k| {
        let how = if k.emulated {
            "This computer emulates its CPU, so it runs several times slower."
        } else {
            "It runs on this computer's own CPU."
        };
        let on = k.id == now;
        let does = match on {
            true => Message::Step(Step::Macos),
            false => Message::Ask(Ask::Create(k.id)),
        };
        press(
            Look::Row(on),
            column![text(k.label).font(STRONG).size(14), small(how)]
                .push(k.why_not.as_deref().map(why_not))
                .spacing(2),
        )
        .width(Fill)
        .on_maybe(k.why_not.is_none().then_some(does))
        .into()
    });
    column![heading("Kind of Mac"), column(rows).spacing(6)]
        .spacing(10)
        .into()
}

fn size<'a>(app: &'a App, f: &'a Filling) -> E<'a> {
    let mut all = column![
        heading("What should it have?"),
        quiet("These suit this computer. You can change them later, but for the name and the disk's size."),
    ]
    .spacing(14)
    .push(fields::group(f, SIZE, &app.explained))
    .push(fields::every(app.every, "More options"));
    let more = MORE.iter().copied().chain(other(f));
    let keys: Vec<&str> = match app.every {
        true => more.collect(),
        false => fields::wrong(f, more),
    };
    all = all.push(fields::group(f, &keys, &app.explained));
    all.into()
}

fn check<'a>(f: &'a Filling, kind: &str) -> E<'a> {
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
                "name" => match f.form.choice("macos") {
                    m if m.is_empty() || f.form.choice("source") != "download" => {
                        "Automatic, such as macos".into()
                    }
                    m => format!("Named after its macOS, such as {m}"),
                },
                _ => "Automatic".into(),
            };
        }
        facts = facts.push(fact(field.label.as_str(), value));
    }
    column![
        heading("Is this right?"),
        card(facts),
        heading("What happens next"),
        quiet(next(f, kind)),
    ]
    .spacing(14)
    .into()
}

/// What Create does, and what the person does after it.
fn next(f: &Filling, kind: &str) -> &'static str {
    if kind != X86_64 {
        return "reims-ctl downloads this macOS from Apple, unless it is here already, and installs \
                it on the VM's new disk. That takes a while, and needs nothing from you. Then you \
                start the VM.";
    }
    match f.form.choice("source").as_str() {
        "disk" => "reims-ctl makes a VM that starts from your disk. Then you start it.",
        "installer" => {
            "reims-ctl makes the VM with your installer in it. Then you start it and install \
             macOS in its window; the steps show here beside it."
        }
        _ => {
            "reims-ctl downloads macOS's installer from Apple, unless it is here already, and makes \
             the VM. Then you start it and install macOS in its window; the steps show here beside \
             it."
        }
    }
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
            body("You can leave this page: the work goes on, and the VM is in the list at the left."),
            quiet("Closing reims-ctl stops it. A download goes on where it stopped when you make the VM again."),
            container(button(Look::Plain, Some(icon::RIGHT), "Go on in the background").on(Message::Ask(Ask::Close))),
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
