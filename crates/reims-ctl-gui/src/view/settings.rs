//! A VM's settings: the ones most people change, and every other one below, by what it is about.

use super::{E, button, error, fields, grey, progress, small, title_of};
use crate::app::{App, Filling, Message};
use crate::widget::Look;
use iced::Fill;
use iced::widget::{column, container, row, space};
use reims_ctl::desktop::{Ask, Board};

/// The height that a note between a form's buttons has, which is less than theirs.
const BUTTON: f32 = 36.0;

/// The settings most people change.
const MAIN: &[&str] = &[
    "cores",
    "memory",
    "resolution",
    "displays",
    "network",
    "bridged",
    "wireless",
    "audio",
    "audio_input",
    "audio_output",
    "webcam",
    "clipboard",
];

/// The others, by what they are about. One of the form's that no list names shows under Other, so
/// an option reims-ctl gets shows before this file knows it.
const MORE: &[(&str, &[&str])] = &[
    ("Processor", &["threads_per_core"]),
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
    (
        "QEMU and logs",
        &["logs", "log_level", "serial", "extra_args", "extra_env"],
    ),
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
    let mut all = column![].spacing(14).push(fields::group(app, f, MAIN));
    all = all.push(fields::more(
        app.every,
        "All settings",
        Message::Every(!app.every),
    ));
    if !app.every {
        let others = MORE.iter().flat_map(|(_, keys)| *keys).copied();
        let wrong = fields::wrong(f, others.chain(other(f)));
        all = all.push(fields::group(app, f, &wrong));
    } else {
        let other = other(f);
        let groups = (MORE.iter().map(|(name, keys)| (*name, keys.to_vec())))
            .chain(std::iter::once(("Other", other)));
        for (name, keys) in groups {
            if let Some(g) = fields::group(app, f, &keys) {
                all = all.push(super::group(name, g));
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
    let note = running.then(|| small("Most settings apply when the VM next starts."));
    let name = match &f.purpose {
        reims_ctl::desktop::Purpose::Edit(vm) => vm.as_str(),
        _ => "",
    };
    // What comes and goes stands in the foot, between its two buttons, so no setting moves.
    let (way, said, save) = match busy {
        Some(step) => (
            "Close",
            Some(E::from(container(progress(step)).width(Fill))),
            grey(button(Look::Main, None, "Save"), None, Some(step)),
        ),
        None => (
            "Cancel",
            // No higher than the buttons, in however many lines a font has it.
            note.map(|n| container(n).center_x(Fill).center_y(BUTTON).into()),
            fields::go(f, fields::all(f), "Save", Message::Submit),
        ),
    };
    let foot = row![
        button(Look::Plain, None, way).on(Message::Ask(Ask::Close)),
        said.unwrap_or_else(|| space().width(Fill).into()),
        save,
    ]
    .spacing(20)
    .align_y(iced::Center);
    super::page(
        title_of(app, name, "settings", 0.0),
        view(app, f),
        Some(
            column![]
                .push(wrong.map(error))
                .push(foot)
                .spacing(14)
                .into(),
        ),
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
