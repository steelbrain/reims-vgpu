//! A VM's settings: the ones most people change, and every other one below, by what it is about.

use super::{E, button, error, fields, heading, progress, quiet, title};
use crate::app::{App, Filling, Message};
use crate::widget::Look;
use iced::widget::{column, row};
use reims_ctl::desktop::{Ask, Board};

/// The settings most people change.
const MAIN: &[&str] = &[
    "cpus",
    "memory",
    "resolution",
    "displays",
    "network",
    "wireless",
    "audio",
    "audio_input",
    "audio_output",
    "webcam",
];

/// The others, by what they are about. One of the form's that no list names shows under Other, so
/// an option reims-ctl gets shows before this file knows it.
const MORE: &[(&str, &[&str])] = &[
    (
        "Display",
        &["graphics", "gpu", "borderless", "refresh_rate"],
    ),
    ("Network", &["ssh_port", "forwards"]),
    (
        "Disk and startup",
        &[
            "disk_controller",
            "installer",
            "boot_selection",
            "stop_timeout",
        ],
    ),
    ("Logs", &["logs", "log_level"]),
    ("QEMU", &["serial", "extra_args", "extra_env"]),
];

/// The form's fields that neither [`MAIN`] nor [`MORE`] names.
fn other(f: &Filling) -> Vec<&'static str> {
    let named = |k: &str| MAIN.contains(&k) || MORE.iter().any(|(_, keys)| keys.contains(&k));
    (f.form.fields.iter())
        .map(|f| f.key)
        .filter(|k| !named(k))
        .collect()
}

pub fn view<'a>(app: &'a App, f: &'a Filling) -> E<'a> {
    let mut all = column![]
        .spacing(14)
        .push(fields::group(f, MAIN, &app.explained));
    all = all.push(fields::every(app.every, "All settings"));
    if !app.every {
        let others = MORE.iter().flat_map(|(_, keys)| *keys).copied();
        let wrong = fields::wrong(f, others.chain(other(f)));
        all = all.push(fields::group(f, &wrong, &app.explained));
    } else {
        let other = other(f);
        let groups = (MORE.iter().map(|(name, keys)| (*name, keys.to_vec())))
            .chain(std::iter::once(("Other", other)));
        for (name, keys) in groups {
            if let Some(g) = fields::group(f, &keys, &app.explained) {
                all = all.push(column![heading(name), g].spacing(10));
            }
        }
    }
    all.into()
}

pub fn page<'a>(
    app: &'a App,
    board: &'a Board,
    f: &'a Filling,
    busy: Option<&str>,
    wrong: Option<&'a str>,
) -> E<'a> {
    let running = (board.vms.iter()).any(|v| v.running && Some(&v.name) == board.selected.as_ref());
    let note = if running {
        "It's running: what you change applies when it next starts."
    } else {
        "What you change applies when it next starts."
    };
    let name = match &f.purpose {
        reims_ctl::desktop::Purpose::Edit(vm) => vm.as_str(),
        _ => "",
    };
    let mut body = column![].spacing(14);
    if let Some(e) = wrong {
        body = body.push(error(e));
    }
    body = body.push(view(app, f));
    let foot: E = match busy {
        Some(step) => row![
            iced::widget::container(progress(step)).width(iced::Fill),
            button(Look::Plain, None, "Close").on(Message::Ask(Ask::Close)),
        ]
        .spacing(20)
        .align_y(iced::Center)
        .into(),
        None => row![
            button(Look::Plain, None, "Cancel").on(Message::Ask(Ask::Close)),
            iced::widget::space().width(iced::Fill),
            button(Look::Main, None, "Save")
                .on_maybe((!f.form.any_wrong()).then_some(Message::Submit)),
        ]
        .into(),
    };
    super::page(
        column![title(format!("{name}: settings")), quiet(note)]
            .spacing(4)
            .into(),
        body.into(),
        Some(foot),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pages;

    /// Each setting of an x86-64 VM's form and an arm64 one's has its place.
    #[test]
    fn every_setting_has_its_place() {
        let f = pages::settings();
        assert_eq!(other(&f), Vec::<&str>::new());
        for key in MAIN {
            assert!(f.form.fields.iter().any(|x| x.key == *key), "{key}");
        }
    }
}
