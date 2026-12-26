//! A form's fields: each drawn by what it takes, with its label, and what explains it behind the
//! label's "?". reims-ctl's forms say what there is to set, so an option added there shows here.

use super::{E, cut, cut_inside, end_of, explained, small, why_not, wide};
use crate::app::{App, Filling, Message};
use crate::icon;
use crate::theme::{self, MONO, STRONG, tones};
use crate::widget::{Look, Press, keyed, press};
use iced::widget::{column, container, pick_list, row, space, stack, text, text_input};
use iced::{Center, Fill, Theme, border};
use reims_ctl::desktop::{Field, Form, OPTIONAL, REQUIRED, Value, words};

/// The numbers with buttons to step them, and by how much.
const STEPPED: &[(&str, i64)] = &[
    ("cores", 1),
    ("memory", 1),
    ("disk_size", 16),
    ("stop_timeout", 10),
];

/// The least width of such a number, and the space at its sides: "Required" fits between them.
const STEPPED_LEAST: f32 = 76.0;
const STEPPED_SIDES: f32 = 7.0;

/// The fields whose text is for a program: in the font commands have.
const CODE: &[&str] = &["extra_args", "extra_env", "log_level", "forwards"];

/// The button that asks the system for a path.
const CHOOSE: &str = "Choose…";

/// Its width.
fn choose_width(app: &App) -> f32 {
    if narrow(app) { 84.0 } else { 96.0 }
}

/// The space before it.
const TO_CHOOSE: f32 = 8.0;

/// The space at each side of what is typed there.
fn path_sides(app: &App) -> f32 {
    if narrow(app) { 8.0 } else { 12.0 }
}

/// The room for what is typed in a path's field, its edge's and the cursor's apart.
fn path_room(app: &App) -> f32 {
    control_width(app) - choose_width(app) - TO_CHOOSE - 2.0 * path_sides(app) - 2.0
}

/// An option of a choice.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Pick {
    at: usize,
    label: String,
}

impl std::fmt::Display for Pick {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label)
    }
}

/// The height of every row, whatever it holds and whatever is wrong with that: below the label,
/// which stands in the row's middle, there is room for a line of what is said of it.
pub const ROW: f32 = 76.0;

/// The width of what sets a field, which stands at the right of each row.
pub fn control_width(app: &App) -> f32 {
    if narrow(app) { 256.0 } else { 320.0 }
}

/// Whether the window is one of the smallest.
fn narrow(app: &App) -> bool {
    app.size.width < 960.0
}

/// Few short options: side by side.
fn segmented(options: &[(String, String)]) -> bool {
    options.len() <= 4 && options.iter().map(|o| o.1.chars().count()).sum::<usize>() <= 24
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

/// The form's fields, in its own order.
pub fn all(f: &Filling) -> impl Iterator<Item = &'static str> {
    f.form.fields.iter().map(|x| x.key)
}

/// The first of `keys` that is missing, by its label, for beside the button that waits for it.
pub fn missing<'a>(f: &Filling, keys: impl Iterator<Item = &'static str>) -> Option<E<'a>> {
    let first = keys
        .filter_map(|k| shown(f, k))
        .find(|x| f.form.is_missing(x))?;
    let said = small(format!("{REQUIRED}: {}", first.label));
    let color = |theme: &Theme| text::Style {
        color: Some(tones(theme).bad),
    };
    Some(said.style(color).into())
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
pub fn group<'a>(app: &'a App, f: &'a Filling, keys: &[&'a str]) -> Option<E<'a>> {
    let rows = lines(app, f, keys);
    (!rows.is_empty()).then(|| super::rows(rows))
}

/// The rows of a [`group`].
pub fn lines<'a>(app: &'a App, f: &'a Filling, keys: &[&'a str]) -> Vec<E<'a>> {
    (keys.iter().filter_map(|k| shown(f, k)))
        .map(|field| line(app, &f.form, field))
        .collect()
}

/// A field in a row: what it is at the left, with why what is typed there is not taken below it, and
/// what sets it at the right.
fn line<'a>(app: &App, form: &Form, f: &'a Field) -> E<'a> {
    let bad = form.wrong(f.key).is_some();
    let note = form
        .said_of(f.key)
        .or_else(|| f.fixed.clone().or_else(|| form.note_of(f)));
    let set = match f.fixed {
        Some(_) => small(crate::app::shown_value(&f.value)).into(),
        None => control(app, form, f, bad),
    };
    // What needs no explaining has the rule it breaks explained.
    let rule = if bad { words(&f.help) } else { "" };
    setting(app, &f.label, f.told().unwrap_or(rule), note, bad, set)
}

/// A row with `label`, what explains it behind its "?", `set` at the right, and `note` in the line
/// below the label: what is wrong there where it is `bad`, or what to heed.
pub fn setting<'a>(
    app: &App,
    label: &str,
    told: &str,
    note: Option<String>,
    bad: bool,
    set: E<'a>,
) -> E<'a> {
    let width = control_width(app);
    let page = (app.size.width - super::SIDE - 2.0 * super::EDGE).min(super::PAGE);
    let room = page - 2.0 * SIDES - GAP - width;
    let mut told = told.to_string();
    let note = note.map(|said| {
        let fits = cut(&said, room, 13, theme::SANS);
        if fits != said {
            told = said;
        }
        small(fits).style(move |theme: &Theme| text::Style {
            color: Some(if bad {
                tones(theme).bad
            } else {
                tones(theme).warn
            }),
        })
    });
    let label = text(label.to_string()).font(STRONG).size(14);
    let what = container(explained(label, &told)).width(Fill);
    let line = row![what, container(set).width(width).align_x(iced::Right)]
        .spacing(GAP)
        .align_y(Center);
    let line = container(line)
        .padding([0.0, SIDES])
        .width(Fill)
        .center_y(ROW);
    // The label is where it is with nothing said below it.
    let note = note.map(|n| container(n).padding(iced::padding::left(SIDES).top(ROW / 2.0 + 10.0)));
    stack![line].push(note).into()
}

/// The space at each side of a row, and between what it is and what sets it.
pub const SIDES: f32 = 18.0;
const GAP: f32 = 16.0;

/// The most width of an open list, which the smallest window has.
const LONGEST: f32 = 640.0;

/// A list that opens over the page, of `options`, each with what picking it says.
pub fn dropdown<'a>(width: f32, options: Vec<(String, Message)>, index: usize) -> E<'a> {
    let label = options.get(index).map(|o| o.0.clone()).unwrap_or_default();
    let of = |i: usize| options.get(i).map(|o| o.1.clone());
    let (up, down) = (index.checked_sub(1).and_then(of), of(index + 1));
    // The field's padding and arrow take some of its width, and as much the list's scroller.
    let took = 40.0;
    let picks: Vec<Pick> = (options.iter().enumerate())
        .map(|(at, o)| Pick {
            at,
            label: cut_inside(&o.0, LONGEST - took),
        })
        .collect();
    let widths = picks.iter().map(|p| wide(&p.label, 14, theme::SANS));
    let list_width = widths.fold(0.0, f32::max).ceil() + took;
    let shown = cut_inside(&label, width - took);
    let now = options.get(index).map(|_| Pick {
        at: index,
        label: shown.clone(),
    });
    let list = pick_list(picks, now, move |p: Pick| options[p.at].1.clone())
        .text_size(14)
        .width(width)
        .padding([9, 12])
        .style(theme::pick)
        .menu_style(theme::menu);
    let list = keyed(list, list_width, shown.clone(), up, down);
    super::whole(list, &shown, &label)
}

/// What sets the field `f` of `form`, edged as wrong where it is `bad`.
fn control<'a>(app: &App, form: &Form, f: &'a Field, bad: bool) -> E<'a> {
    let width = control_width(app);
    match &f.value {
        Value::Toggle(on) => {
            let id = if *on { "no" } else { "yes" };
            switch(*on).on(Message::Choose(f.key, id.into())).into()
        }
        Value::Choice { options, index } if segmented(options) => {
            let parts = options.iter().enumerate().map(|(i, (id, label))| {
                press(Look::Row(i == *index), text(label.as_str()).size(14))
                    .padding([7, 14])
                    .on(Message::Choose(f.key, id.clone()))
                    .into()
            });
            // What the picked one comes to, where the form says.
            let unit = form.unit_of(f);
            let unit = (!unit.is_empty()).then(|| {
                let said = small(unit).wrapping(text::Wrapping::None);
                container(said).padding(iced::padding::right(6))
            });
            row![unit, row(parts).spacing(6)]
                .spacing(6)
                .align_y(Center)
                .into()
        }
        Value::Choice { options, index } => {
            let picks = (options.iter())
                .map(|(id, label)| (label.clone(), Message::Choose(f.key, id.clone())))
                .collect();
            dropdown(width, picks, *index)
        }
        Value::Text { text: t, path, .. } => {
            let key = f.key;
            // What an empty one stands for: of a path its end, where it has no room for all.
            let empty = match form.stands_for(f).filter(|_| key == "dir") {
                Some(dir) => {
                    let room = path_room(app) - wide(OPTIONAL, 14, theme::SANS);
                    format!("{OPTIONAL}{}", end_of(&dir, room))
                }
                None => form.while_empty(f),
            };
            let stepped = STEPPED.iter().find(|s| s.0 == key);
            let sides = match stepped {
                Some(_) => STEPPED_SIDES,
                None if *path => path_sides(app),
                None => 12.0,
            };
            let input = text_input(&empty, t)
                .on_input(move |s| Message::Text(key, s))
                .size(14)
                .padding(iced::padding::vertical(9).horizontal(sides))
                .style(theme::input(bad));
            let input = if CODE.contains(&key) {
                input.font(MONO)
            } else {
                input
            };
            if *path {
                // Its width puts the space at its label's sides.
                let choose = super::button_of(choose_width(app), Look::Plain, None, CHOOSE)
                    .padding([9, 0])
                    .on(Message::Browse(key));
                return row![input.width(Fill), choose]
                    .spacing(TO_CHOOSE)
                    .align_y(Center)
                    .into();
            }
            if let Some((_, by)) = stepped {
                let step = |i, by| {
                    press(Look::Plain, icon::small(i, 16.0, |t| t.text))
                        .padding(10)
                        .on(Message::Nudge(key, by))
                };
                let field = input.width(if narrow(app) { STEPPED_LEAST } else { 110.0 });
                return row![
                    small(f.unit.as_str()).wrapping(text::Wrapping::None),
                    space().width(6),
                    step(icon::MINUS, -by),
                    field.align_x(Center),
                    step(icon::PLUS, *by),
                ]
                .spacing(6)
                .align_y(Center)
                .into();
            }
            input.width(width).into()
        }
    }
}

/// Each option in a row of its own, the picked one marked, and grey with why beside it one of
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
        let label = text(label.as_str()).size(14);
        // Why not stands in the row's own line, whose height it keeps.
        let why_not = why.map(|w| container(why_not(w)).width(Fill).align_x(iced::Right));
        let line = row![mark(on), label]
            .push(why_not)
            .spacing(12)
            .align_y(Center);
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

/// A switch, `on` or off, which does nothing until it is told what.
pub fn switch<'a>(on: bool) -> Press<'a, Message> {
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
    press(Look::Bare, track)
}

/// What opens the rest of a page, below it, and closes it again.
pub fn more<'a>(on: bool, label: &'a str, does: Message) -> E<'a> {
    let i = if on { icon::DOWN } else { icon::RIGHT };
    let line = row![
        icon::small(i, 18.0, |t| t.quiet),
        text(label).font(STRONG).size(14)
    ]
    .spacing(6)
    .align_y(Center);
    press(Look::Quiet, line).padding([7, 12]).on(does).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pages;

    /// Has texts measured in the window's own fonts, not in what the system has in their place.
    fn load_fonts() {
        let settings = iced::Settings {
            fonts: theme::FONTS.map(Into::into).to_vec(),
            ..iced::Settings::default()
        };
        let none = iced::widget::Space::new();
        let _: iced_test::Simulator<'_, ()> =
            iced_test::Simulator::with_size(settings, iced::Size::new(1.0, 1.0), none);
    }

    /// What an empty path's field says is in it whole, in the smallest window too; of a directory,
    /// its end.
    #[test]
    fn a_paths_field_has_room_for_what_an_empty_one_says() {
        load_fonts();
        for width in [780.0, 1120.0] {
            let mut app = App::default();
            app.size.width = width;
            for f in [pages::create(), pages::create_arm64()] {
                for x in f.form.fields.iter().filter(|x| x.key != "dir") {
                    if matches!(x.value, Value::Text { path: true, .. }) {
                        let says = f.form.while_empty(x);
                        let took = wide(&says, 14, theme::SANS);
                        assert!(took <= path_room(&app), "{says}: {took} at {width}");
                    }
                }
            }
        }
    }

    /// The button beside it has space at both sides of its label.
    #[test]
    fn choose_has_space_around_it() {
        load_fonts();
        for width in [780.0, 1120.0] {
            let mut app = App::default();
            app.size.width = width;
            let apart = choose_width(&app) - wide(CHOOSE, 14, STRONG);
            assert!(apart >= 20.0, "{apart} at {width}");
        }
    }

    /// A number's field has the room for what an empty one says, in the smallest window too.
    #[test]
    fn a_stepped_field_has_room_for_required() {
        load_fonts();
        assert!(wide(REQUIRED, 14, theme::SANS) <= STEPPED_LEAST - 2.0 * STEPPED_SIDES);
    }
}
