//! A form's fields: each drawn by what it takes, with its label, and what explains it behind the
//! label's "?". reims-ctl's forms say what there is to set, so an option added there shows here.

use super::{E, explained, small, why_not};
use crate::app::{Filling, Message};
use crate::icon;
use crate::theme::{self, MONO, STRONG, tones};
use crate::widget::{Look, press};
use iced::widget::{column, container, pick_list, row, space, text, text_input};
use iced::{Center, Fill, Length, Theme, border};
use reims_ctl::desktop::{Field, Value};

/// The numbers with buttons to step them, and by how much.
const STEPPED: &[(&str, i64)] = &[
    ("cpus", 1),
    ("memory", 1),
    ("disk_size", 16),
    ("stop_timeout", 10),
];

/// The fields whose text is for a program: in the font commands have.
const CODE: &[&str] = &["extra_args", "extra_env", "log_level", "forwards"];

/// The room for what a number is of.
const UNIT: f32 = 76.0;

/// An option of a choice.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Pick {
    id: String,
    label: String,
}

impl std::fmt::Display for Pick {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label)
    }
}

/// Whether the control of `v` needs the whole width, under its label.
fn wide(f: &Field) -> bool {
    match &f.value {
        Value::Text { path, .. } => *path || CODE.contains(&f.key),
        Value::Choice { options, .. } => !segmented(options) && !dropped(options),
        Value::Toggle(_) => false,
    }
}

/// Few short options: side by side.
fn segmented(options: &[(String, String)]) -> bool {
    options.len() <= 4 && options.iter().map(|o| o.1.chars().count()).sum::<usize>() <= 24
}

/// Many: in a list that opens.
fn dropped(options: &[(String, String)]) -> bool {
    options.len() > 4
}

/// The field `key` of the form, where it shows.
pub fn shown<'a>(f: &'a Filling, key: &str) -> Option<&'a Field> {
    f.form
        .is_shown(key)
        .then(|| f.form.fields.iter().find(|x| x.key == key))
        .flatten()
}

/// Those of `keys` that hold what the form is refused for.
pub fn wrong(f: &Filling, keys: impl Iterator<Item = &'static str>) -> Vec<&'static str> {
    keys.filter(|k| shown(f, k).is_some() && f.form.wrong(k).is_some())
        .collect()
}

/// The form's fields.
pub fn all(f: &Filling) -> impl Iterator<Item = &'static str> {
    f.form.fields.iter().map(|x| x.key)
}

/// The button `label` that goes on with the form by `does`; grey while one of `keys` holds what the
/// form is refused for, and says what.
pub fn go<'a>(
    f: &Filling,
    keys: impl Iterator<Item = &'static str>,
    label: &'a str,
    does: Message,
) -> E<'a> {
    let why = wrong(f, keys).first().and_then(|k| {
        let label = &shown(f, k)?.label;
        Some(format!("{label}: {}", f.form.wrong(k)?))
    });
    let next = super::button(Look::Main, None, label);
    super::grey(next, why.is_none().then_some(does), why.as_deref())
}

/// The fields of `keys` that show, each in a row of a card; None where none does.
pub fn group<'a>(f: &'a Filling, keys: &[&'a str]) -> Option<E<'a>> {
    let mut rows: Vec<E> = Vec::new();
    for field in keys.iter().filter_map(|k| shown(f, k)) {
        if !rows.is_empty() {
            rows.push(
                container(space())
                    .width(Fill)
                    .height(1)
                    .style(theme::line)
                    .into(),
            );
        }
        let wrong = f.form.wrong(field.key);
        rows.push(line(field, wrong));
    }
    (!rows.is_empty()).then(|| {
        container(column(rows))
            .width(Fill)
            .style(theme::card)
            .into()
    })
}

/// A field in a row: what it is at the left, and what sets it at the right, or below where that is
/// wide; `wrong` is why what is typed there is not taken.
fn line(f: &Field, wrong: Option<String>) -> E<'_> {
    let bad = wrong.is_some();
    let fixed = f.fixed.as_deref();
    let note = (wrong.or_else(|| fixed.or(f.note()).map(String::from))).map(|said| {
        small(said).style(move |theme: &Theme| text::Style {
            color: Some(if bad {
                tones(theme).bad
            } else {
                tones(theme).warn
            }),
        })
    });
    let label = text(f.label.as_str()).font(STRONG).size(14);
    let what = column![explained(label, f.told().unwrap_or_default())]
        .push(note)
        .spacing(4)
        .width(Length::FillPortion(3));
    let set = match f.fixed {
        Some(_) => small(crate::app::shown_value(&f.value)).into(),
        None => control(f),
    };
    let all: E = if wide(f) {
        column![what.width(Fill), set].spacing(12).into()
    } else {
        row![
            what,
            container(set)
                .width(Length::FillPortion(2))
                .align_x(iced::Right)
        ]
        .spacing(24)
        .align_y(Center)
        .into()
    };
    container(all).padding([15, 18]).width(Fill).into()
}

/// What sets the field.
pub fn control(f: &Field) -> E<'_> {
    match &f.value {
        Value::Toggle(on) => switch(f.key, *on),
        Value::Choice { options, index } if segmented(options) => {
            let parts = options.iter().enumerate().map(|(i, (id, label))| {
                press(Look::Row(i == *index), text(label.as_str()).size(14))
                    .padding([7, 14])
                    .on(Message::Choose(f.key, id.clone()))
                    .into()
            });
            row(parts).spacing(6).into()
        }
        Value::Choice { options, index } if dropped(options) => {
            let picks: Vec<Pick> = (options.iter())
                .map(|(id, label)| Pick {
                    id: id.clone(),
                    label: label.clone(),
                })
                .collect();
            let key = f.key;
            pick_list(picks.clone(), picks.get(*index).cloned(), move |p: Pick| {
                Message::Choose(key, p.id)
            })
            .text_size(14)
            .padding([9, 12])
            .style(theme::pick)
            .menu_style(theme::menu)
            .into()
        }
        Value::Choice { options, index } => radios(f.key, options, *index, &f.refused),
        Value::Text {
            text: t,
            placeholder,
            path,
            ..
        } => {
            let key = f.key;
            let input = text_input(placeholder, t)
                .on_input(move |s| Message::Text(key, s))
                .size(14)
                .padding([9, 12])
                .style(theme::input);
            let input = if CODE.contains(&key) {
                input.font(MONO)
            } else {
                input
            };
            if *path {
                let choose = super::button(Look::Plain, None, "Choose…").on(Message::Browse(key));
                return row![input.width(Fill), choose]
                    .spacing(8)
                    .align_y(Center)
                    .into();
            }
            if let Some((_, by)) = STEPPED.iter().find(|s| s.0 == key) {
                let step = |i, by| {
                    press(Look::Plain, icon::small(i, 16.0, |t| t.text))
                        .padding(10)
                        .on(Message::Nudge(key, by))
                };
                return row![
                    step(icon::MINUS, -by),
                    input.width(110).align_x(Center),
                    step(icon::PLUS, *by),
                    // Of one width, by which the buttons of all rows stand below each other.
                    container(small(f.unit.as_str())).width(UNIT),
                ]
                .spacing(6)
                .align_y(Center)
                .into();
            }
            input
                .width(if wide(f) { Fill } else { Length::Fixed(270.0) })
                .into()
        }
    }
}

/// Each option in a row of its own, the picked one marked, and grey with why below it one of
/// `refused`.
pub fn radios<'a>(
    key: &'static str,
    options: &'a [(String, String)],
    index: usize,
    refused: &'a [(String, String)],
) -> E<'a> {
    let rows = options.iter().enumerate().map(|(i, (id, label))| {
        let on = i == index;
        let why = refused.iter().find(|r| r.0 == *id).map(|r| r.1.as_str());
        let said = column![text(label.as_str()).size(14)]
            .push(why.map(why_not))
            .width(Fill);
        let line = row![mark(on), said].spacing(12).align_y(Center);
        press(Look::Row(on), line)
            .width(Fill)
            .on_maybe(why.is_none().then(|| Message::Choose(key, id.clone())))
            .into()
    });
    column(rows).spacing(6).into()
}

/// The mark of an option: a ring, filled where it is picked.
fn mark<'a>(on: bool) -> E<'a> {
    container(space())
        .width(16)
        .height(16)
        .style(move |theme: &Theme| {
            let t = tones(theme);
            let (width, color) = if on { (5.0, t.accent) } else { (1.5, t.quiet) };
            container::Style {
                border: border::rounded(8).width(width).color(color),
                ..container::Style::default()
            }
        })
        .into()
}

fn switch<'a>(key: &'static str, on: bool) -> E<'a> {
    let knob = container(space())
        .width(18)
        .height(18)
        .style(move |theme: &Theme| {
            let t = tones(theme);
            container::Style {
                background: Some(if on { t.on_accent } else { t.quiet }.into()),
                border: border::rounded(9),
                ..container::Style::default()
            }
        });
    let track = container(knob)
        .width(44)
        .height(24)
        .padding(3)
        .align_x(if on { iced::Right } else { iced::Left })
        .style(move |theme: &Theme| {
            let t = tones(theme);
            container::Style {
                background: Some(if on { t.accent } else { t.hover }.into()),
                border: border::rounded(12)
                    .width(1)
                    .color(if on { t.accent } else { t.quiet }),
                ..container::Style::default()
            }
        });
    let id = if on { "no" } else { "yes" };
    press(Look::Bare, track)
        .on(Message::Choose(key, id.into()))
        .into()
}

/// The switch between the options most people need and every one.
pub fn every<'a>(on: bool, label: &'a str) -> E<'a> {
    let i = if on { icon::DOWN } else { icon::RIGHT };
    let line = row![
        icon::small(i, 18.0, |t| t.quiet),
        text(label).font(STRONG).size(14)
    ]
    .spacing(6)
    .align_y(Center);
    press(Look::Quiet, line)
        .padding([7, 12])
        .on(Message::Every(!on))
        .into()
}
