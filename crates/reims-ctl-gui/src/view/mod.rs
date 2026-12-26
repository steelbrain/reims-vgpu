//! What the window shows: the VMs at the left, and at the right the selected one, or what is open
//! over it. A question lies over all of it.
//!
//! A page has a label, a value and a button, and a line of help at the most. What explains is
//! behind the "?" beside a label (`explained`), and why a button is grey on the button
//! (`grey`). What is wrong, with what to do about it, and what would be lost stand on the page.

mod create;
mod fields;
mod host;
mod lists;
mod settings;
pub mod vm;

use crate::app::{App, Does, Entry, Message, Page};
use crate::icon::{self, Icon};
use crate::popup;
use crate::theme::{self, MONO, STRONG, Tones, tones};
use crate::tip;
use crate::widget::{Look as Button, Press, inert, press};
use iced::widget::{column, container, row, scrollable, space, stack, text};
use iced::{Center, Color, Element, Fill, Length, Shrink, Theme, border};
use reims_ctl::desktop::{
    Answer, Ask, Board, Card, Dialog, Kind, Look, Purpose, TextOf, Tone, VmCommand, sentence,
};

type E<'a> = Element<'a, Message>;

/// The whole window.
pub fn window(app: &App) -> E<'_> {
    let Some(board) = &app.board else {
        return container(icon::project(72.0)).center(Fill).into();
    };
    let page = row![sidebar(app, board), stack![main(app, board), status(board)]];
    let over = match &board.dialog {
        _ if app.leaving.is_some() => Some(leaving()),
        Some(Dialog::Question {
            title,
            body,
            more,
            answers,
        }) => Some(question(title, body, more, answers)),
        Some(Dialog::Text {
            title,
            text,
            kind: TextOf::Note,
        }) => Some(note(title, text)),
        Some(Dialog::Form {
            purpose: Purpose::Snapshot { rename, .. },
            ..
        }) => lists::snapshot_name(app, board, *rename),
        _ => None,
    };
    // The page is in the same place of the tree either way, so it keeps where it was scrolled to.
    match over {
        Some(over) => stack![
            inert(page),
            container(over).center(Fill).padding(24).style(theme::veil)
        ]
        .into(),
        None => stack![page, context_menu(app)].into(),
    }
}

/// What is at the right.
fn main<'a>(app: &'a App, board: &'a Board) -> E<'a> {
    match app.open_page(board) {
        Some(Dialog::Form {
            purpose,
            busy,
            error,
            ..
        }) => {
            let Some(f) = &app.filling else {
                return space().into();
            };
            match purpose {
                Purpose::Create(kind) => {
                    create::page(app, board, f, kind, busy.as_deref(), error.as_deref())
                }
                _ => settings::page(app, board, f, busy.as_deref(), error.as_deref()),
            }
        }
        Some(Dialog::Text { title, kind, .. }) => lists::reading(app, title, *kind),
        Some(Dialog::Given {
            vm,
            disks,
            intro,
            none,
            rows,
            hints,
        }) => lists::given(app, vm, *disks, intro, none.as_deref(), rows, hints),
        Some(Dialog::Snapshots {
            vm,
            wait,
            rows,
            left_out,
        }) => lists::snapshots(app, vm, wait.as_deref(), rows, left_out),
        Some(Dialog::Downloads { rows, total }) => lists::downloads(rows, total),
        _ if app.page == Page::Host => host::page(app, board),
        _ => match selected(board) {
            Some(card) => vm::page(app, board, card),
            None => host::welcome(board),
        },
    }
}

pub fn selected(board: &Board) -> Option<&Card> {
    // One being made shows once it is the only one: it is no VM to select yet.
    (board.vms.iter())
        .find(|v| Some(&v.name) == board.selected.as_ref())
        .or_else(|| board.vms.first())
}

/// The width of what is at the left, of a VM's name there, of a page's words, and of the space at
/// each side of them.
const SIDE: f32 = 236.0;
const NAME: f32 = SIDE - 2.0 * 14.0 - 2.0 * 12.0 - 21.0;
const PAGE: f32 = 860.0;
const EDGE: f32 = 32.0;

fn sidebar<'a>(app: &'a App, board: &'a Board) -> E<'a> {
    // A page of its own that is open over them, and is about none of them, has none stand out.
    let elsewhere = matches!(
        app.open_page(board),
        Some(
            Dialog::Downloads { .. }
                | Dialog::Form {
                    purpose: Purpose::Create(_),
                    ..
                }
        )
    );
    let shown = selected(board).map(|c| &c.name).filter(|_| !elsewhere);
    let vms = board.vms.iter().map(|v| {
        let on = app.page == Page::Vm && Some(&v.name) == shown;
        let word = short(&v.word);
        // What the sidebar has room for beside the dot.
        let name = cut(&v.name, NAME, 14, STRONG);
        let state = cut(word, NAME, 13, theme::SANS);
        let said = [name.as_str(), &state].join(", ");
        let all = [v.name.as_str(), word].join(", ");
        let line = row![
            dot(v.look),
            column![
                text(name)
                    .font(STRONG)
                    .size(14)
                    .wrapping(text::Wrapping::None),
                small(state).wrapping(text::Wrapping::None),
            ]
            .spacing(1)
            .width(Fill)
            .clip(true),
        ]
        .spacing(11)
        .align_y(Center);
        let line = press(side_look(on), line)
            .on(Message::Select(v.name.clone()))
            .padding([8, 12])
            .width(Fill);
        let line = match v.making {
            // It is no VM yet: there is nothing to do with it but look at its work.
            true => line,
            false => line.on_right(Message::Menu(v.name.clone())),
        };
        whole(line, &said, &all)
    });
    let mut list = column![].spacing(2);
    list = list.extend(vms);
    let new = button(Button::Plain, Some(icon::PLUS), "New VM").width(Fill);
    let new = grey(
        new,
        kind(board).map(|k| Message::Ask(Ask::Create(k.id))),
        board.kinds.first().and_then(|k| k.why_not.as_deref()),
    );
    let side = column![
        row![icon::project(30.0), text("reims-ctl").font(STRONG).size(17)]
            .spacing(11)
            .align_y(Center)
            .padding([4, 4]),
        new,
        scrollable(list).height(Fill).style(theme::scroll),
        nav(
            icon::DOWNLOAD,
            "Downloads",
            matches!(app.open_page(board), Some(Dialog::Downloads { .. }))
        )
        .on(Message::Ask(Ask::Downloads)),
        nav(
            icon::COMPUTER,
            "This computer",
            app.page == Page::Host && app.open_page(board).is_none()
        )
        .on(Message::Page(Page::Host)),
    ]
    .spacing(10);
    container(side)
        .padding(14)
        .width(SIDE)
        .height(Fill)
        .style(theme::side)
        .into()
}

/// The menu of a VM in the sidebar, as it is open or not.
fn context_menu(app: &App) -> E<'_> {
    let Some(menu) = &app.menu else {
        return popup::closed(Message::Popup).into();
    };
    // What goes with the VM itself is apart from what is done with it as it is.
    let rows = menu.entries.iter().map(|e| match e {
        Some(e) => popup::Row::Entry {
            label: &e.label,
            on: e.does.is_some(),
            first: e.first,
        },
        None => popup::Row::Line,
    });
    popup::open(menu.id, menu.at, rows, Message::Popup).into()
}

/// What the menu of the VM `card` has, None for a line between: always the same rows, the grey ones
/// of which can't be done now.
pub fn entries(card: &Card) -> Vec<Option<Entry>> {
    let idle = card.look != Look::Busy;
    let entry = |label: &str, does: Option<Does>| {
        Some(Entry {
            label: label.to_string(),
            does,
            first: None,
        })
    };
    // reims-ctl does one thing with a VM at a time, but stops one that starts.
    let now = |c| {
        let in_time = idle || (c == VmCommand::Stop && card.starting);
        let can = vm::has(card, c) && in_time && card.why_not(c).is_none();
        can.then_some(Does::Command(c))
    };
    let before = |e: Option<Entry>, first, wait: bool| {
        e.map(|e| Entry {
            first: (wait && idle && e.does.is_none()).then_some(first),
            ..e
        })
    };
    let first = if now(VmCommand::Resume).is_some() {
        entry(vm::RESUME, now(VmCommand::Resume))
    } else if card.running || card.starting {
        entry("Stop VM", now(VmCommand::Stop))
    } else {
        let label = match card.look {
            Look::Suspended => vm::RESUME,
            _ => "Start VM",
        };
        entry(label, now(VmCommand::Start))
    };
    let delete = card.menu.iter().find(|(c, _)| *c == VmCommand::Delete);
    let edit = Does::Command(VmCommand::Edit);
    vec![
        first,
        entry(SHORTCUT, shortcut(card).map(|_| Does::Shortcut)),
        None,
        before(
            entry("Settings", can_edit(card).then_some(edit)),
            "Resume it first",
            card.look == Look::Suspended,
        ),
        before(
            entry(
                delete.map_or("Delete…", |(_, label)| label),
                now(VmCommand::Delete),
            ),
            "Stop it first",
            card.running,
        ),
    ]
}

/// Whether the settings of the VM `card` can change now.
fn can_edit(card: &Card) -> bool {
    vm::has(card, VmCommand::Edit) && card.why_not(VmCommand::Edit).is_none()
}

/// The kind of VM that is made where the person picks none, this computer's own.
pub fn kind(board: &Board) -> Option<&Kind> {
    board.kinds.first().filter(|k| k.why_not.is_none())
}

/// What makes a shortcut to a VM, by the VM's menu and among what can be done with it.
const SHORTCUT: &str = "Create shortcut";

/// What that asks for; None for a VM that can't be started, or is not made yet.
fn shortcut(card: &Card) -> Option<Message> {
    let there = !card.making && card.look != Look::Broken;
    there.then(|| Message::Ask(Ask::Shortcut(card.name.clone())))
}

/// How a row of the sidebar looks: the one shown stands out.
fn side_look(on: bool) -> Button {
    if on { Button::Row(true) } else { Button::Quiet }
}

fn nav<'a>(i: Icon, label: &'a str, on: bool) -> Press<'a, Message> {
    let line = row![icon::small(i, 18.0, |t| t.quiet), text(label).size(14)]
        .spacing(11)
        .align_y(Center);
    press(side_look(on), line).padding([8, 10]).width(Fill)
}

/// A work's step as the sidebar has room for it.
fn short(word: &str) -> &str {
    word.split([';', '(']).next().unwrap_or(word).trim()
}

/// What was said in many lines, as QEMU's log of a start that failed is, by its first and its last:
/// what failed, and why. The rest is in the note that opens with it.
fn in_a_line(said: &str) -> std::borrow::Cow<'_, str> {
    let mut lines = said.lines().map(str::trim).filter(|l| !l.is_empty());
    match (lines.next(), lines.next_back()) {
        (Some(first), Some(last)) => format!("{first} {last}").into(),
        _ => said.into(),
    }
}

/// What was done, said over the page's lower edge until it is closed: above the buttons a form has
/// there.
fn status(board: &Board) -> E<'_> {
    let Some((said, tone)) = &board.status else {
        return space().into();
    };
    let (i, color): (Icon, fn(&Tones) -> Color) = match tone {
        Tone::Ok => (icon::CHECK, |t| t.good),
        Tone::Info => (icon::RIGHT, |t| t.quiet),
        Tone::Warn => (icon::ALERT, |t| t.warn),
        Tone::Error => (icon::ALERT, |t| t.bad),
    };
    let said = match tone {
        Tone::Error => in_a_line(said),
        _ => said.into(),
    };
    let line = row![
        icon::small(i, 18.0, color),
        text(said).size(13).width(Fill),
        close(Message::Ask(Ask::Hush)),
    ]
    .spacing(10)
    .align_y(Center);
    let foot = match &board.dialog {
        Some(Dialog::Form { purpose, .. }) if !matches!(purpose, Purpose::Snapshot { .. }) => FOOT,
        _ => 0.0,
    };
    container(
        container(line)
            .padding([7, 14])
            .max_width(PAGE)
            .style(theme::card),
    )
    .padding(iced::padding::horizontal(EDGE).bottom(foot + 12.0))
    .width(Fill)
    .height(Fill)
    .align_y(iced::Bottom)
    .into()
}

/// The height of a form's foot, and the space a page leaves below it for its [`status`].
const FOOT: f32 = 67.0;
const BELOW: f32 = 68.0;

fn question<'a>(title: &'a str, body: &'a str, more: &'a str, answers: &'a [Answer]) -> E<'a> {
    // The way out at the left, and the first thing that does something as the one to press.
    let buttons = answers.iter().enumerate().map(|(i, a)| {
        let first = answers.iter().position(|a| !a.cancels) == Some(i);
        let look = match a {
            a if a.grave => Button::Grave,
            _ if first => Button::Main,
            _ => Button::Plain,
        };
        button(look, None, &a.label)
            .on(Message::Ask(Ask::Answer(title.to_string(), i)))
            .into()
    });
    let body = scrollable(text(body).size(14).line_height(1.5).width(Fill)).style(theme::scroll);
    boxed(
        title,
        more,
        Some(container(body).max_height(360).into()),
        row(buttons).spacing(10).wrap().vertical_spacing(10).into(),
    )
}

/// Whether to lose what was filled in ([`App::leaving`]).
fn leaving<'a>() -> E<'a> {
    boxed(
        "Discard your changes?",
        "",
        None,
        row![
            button(Button::Plain, None, "Keep editing").on(Message::Leave(false)),
            button(Button::Grave, None, "Discard").on(Message::Leave(true)),
        ]
        .spacing(10)
        .into(),
    )
}

fn note<'a>(title: &'a str, body: &'a str) -> E<'a> {
    let body_text =
        scrollable(text(body).size(14).line_height(1.5).width(Fill)).style(theme::scroll);
    boxed(
        title,
        "",
        Some(container(body_text).max_height(360).into()),
        row![
            button(Button::Main, None, "Close").on(Message::Ask(Ask::Close)),
            button(Button::Plain, None, "Copy").on(Message::Copy(body.to_string())),
        ]
        .spacing(10)
        .into(),
    )
}

/// A box that lies over the page, and what explains its title.
fn boxed<'a>(title: &'a str, more: &str, body: Option<E<'a>>, buttons: E<'a>) -> E<'a> {
    let title = text(title).font(STRONG).size(19);
    container(
        column![explained(title, more)]
            .push(body)
            .push(buttons)
            .spacing(18)
            .width(Fill),
    )
    .padding(26)
    .max_width(540)
    .style(theme::card)
    .into()
}

// ---------------------------------------------------------------- the parts the pages share

/// The space before the "?" of [`explained`].
const TO_MARK: f32 = 5.0;

/// `label`, with a "?" beside it that says `more`, where there is more to say.
fn explained<'a>(label: impl Into<E<'a>>, more: &str) -> E<'a> {
    if more.is_empty() {
        return label.into();
    }
    // Where the label takes the whole width, the mark is below it.
    row![label.into(), tip::more(more)]
        .spacing(TO_MARK)
        .align_y(Center)
        .wrap()
        .into()
}

/// `content`, which shows `shown` of the words `all`: where that is not all, all of them come up
/// where the pointer rests on it.
fn whole<'a>(content: impl Into<E<'a>>, shown: &str, all: &str) -> E<'a> {
    match shown == all {
        true => content.into(),
        false => tip::whole(content, all),
    }
}

/// `button`, which does `does`; else it is grey, and says `why`.
fn grey<'a>(button: Press<'a, Message>, does: Option<Message>, why: Option<&str>) -> E<'a> {
    match (&does, why) {
        (None, Some(why)) => {
            let why = sentence(why);
            tip::why(button, format!("{}.", why.trim_end_matches('.')))
        }
        _ => button.on_maybe(does).into(),
    }
}

/// A button with `label`, and an icon before it.
fn button<'a>(look: Button, i: Option<Icon>, label: &'a str) -> Press<'a, Message> {
    let tint: fn(&Tones) -> Color = match look {
        Button::Main => |t| t.on_accent,
        Button::Grave => |t| t.bad,
        _ => |t| t.text,
    };
    let label = text(label)
        .font(STRONG)
        .size(14)
        .wrapping(text::Wrapping::None);
    let line: E = match i {
        Some(i) => row![icon::small(i, 17.0, tint), label]
            .spacing(8)
            .align_y(Center)
            .into(),
        None => label.into(),
    };
    press(look, line)
}

/// A [`button`] of that width, with its label in the middle.
fn button_of<'a>(width: f32, look: Button, i: Option<Icon>, label: &'a str) -> Press<'a, Message> {
    button(look, i, label).centered().width(width)
}

/// A page: its title and what stands beside it, what scrolls, and what stays below that.
fn page<'a>(title: E<'a>, body: E<'a>, foot: Option<E<'a>>) -> E<'a> {
    page_of(PAGE, title, body, foot)
}

/// A [`page`] that is `width` wide at the most.
fn page_of<'a>(width: f32, title: E<'a>, body: E<'a>, foot: Option<E<'a>>) -> E<'a> {
    // The buttons above and below end where what they are about ends, in a wide window too.
    let head = container(container(title).max_width(width))
        .padding(iced::padding::top(24).horizontal(EDGE).bottom(14));
    let body = scrollable(
        container(container(body).max_width(width))
            .padding(iced::padding::top(4).horizontal(EDGE).bottom(BELOW))
            .width(Fill),
    )
    .height(Fill)
    .style(theme::scroll);
    let mut all = column![head, body];
    if let Some(foot) = foot {
        all = all
            .push(container(space()).width(Fill).height(1).style(theme::line))
            .push(
                container(container(foot).max_width(width))
                    .padding([14.0, EDGE])
                    .width(Fill),
            );
    }
    all.width(Fill).height(Fill).into()
}

/// The size of a page's title.
const TITLE: u32 = 25;

fn title<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).font(STRONG).size(TITLE)
}

/// A [`title`] in one line of the width `room`: a VM's name can be longer.
fn one_line<'a>(s: &str, room: f32) -> E<'a> {
    let short = cut(s, room, TITLE, STRONG);
    let line = title(short.clone()).wrapping(text::Wrapping::None);
    whole(line, &short, s)
}

/// The title of a page about `what` of the VM `vm`, beside `button` pixels of buttons: the name
/// gives way where both don't fit a line.
fn title_of<'a>(app: &App, vm: &str, what: &str, button: f32) -> E<'a> {
    let what = format!(": {what}");
    let room = app.size.width - SIDE - 2.0 * EDGE - button - wide(&what, TITLE, STRONG);
    let short = cut(vm, room, TITLE, STRONG) + &what;
    let line = title(short.clone()).wrapping(text::Wrapping::None);
    whole(line, &short, &format!("{vm}{what}"))
}

/// How wide `s` is in one line, in text of that size.
fn wide(s: &str, size: u32, font: iced::Font) -> f32 {
    use iced::advanced::text::Paragraph as _;
    type Paragraph = <iced::Renderer as iced::advanced::text::Renderer>::Paragraph;
    Paragraph::with_text(iced::advanced::Text {
        content: s,
        bounds: iced::Size::INFINITE,
        size: size.into(),
        line_height: text::LineHeight::default(),
        font,
        align_x: text::Alignment::Default,
        align_y: iced::alignment::Vertical::Top,
        shaping: text::Shaping::Advanced,
        wrapping: text::Wrapping::None,
    })
    .min_width()
}

/// `s`, or as much of its start as the width `room` has room for, at the end of a word where it
/// has some.
fn cut(s: &str, room: f32, size: u32, font: iced::Font) -> String {
    if wide(s, size, font) <= room {
        return s.to_string();
    }
    let ends = |(i, c): (usize, char)| (i, c == ' ');
    let mut best = String::new();
    let mut words = String::new();
    for (i, word) in s.char_indices().skip(1).map(ends) {
        let short = format!(
            "{}…",
            s[..i].trim_end_matches([' ', ',', ';', ':', '.', '·'])
        );
        if wide(&short, size, font) > room {
            break;
        }
        if word {
            words.clone_from(&short);
        }
        best = short;
    }
    if words.is_empty() { best } else { words }
}

/// `s`, or as much of its start and its last characters as the width `room` has room for: two of a
/// list can differ at their ends alone.
fn cut_inside(s: &str, room: f32) -> String {
    let font = theme::SANS;
    if wide(s, 14, font) <= room {
        return s.to_string();
    }
    let end = s.char_indices().rev().nth(7).map_or(0, |(i, _)| i);
    let head = cut(&s[..end], room - wide(&s[end..], 14, font), 14, font);
    let dots = if head.ends_with('…') { "" } else { "…" };
    format!("{head}{dots}{}", &s[end..])
}

/// The end of the path `s` that the width `room` has room for, whole where that is all of it.
fn end_of(s: &str, room: f32) -> String {
    let wide = |s: &str| wide(s, 14, theme::SANS);
    if wide(s) <= room {
        return s.to_string();
    }
    let parts = s.char_indices().filter(|(_, c)| matches!(c, '/' | '\\'));
    let ends = parts.map(|(i, _)| format!("…{}", &s[i..]));
    let last = ends.clone().next_back();
    (ends.into_iter().find(|e| wide(e) <= room))
        .or(last)
        .unwrap_or_else(|| s.to_string())
}

/// A group of rows under a heading, apart from what is above it.
fn group<'a>(label: &'a str, inner: E<'a>) -> E<'a> {
    column![heading(label), inner]
        .spacing(10)
        .padding(iced::padding::top(12))
        .into()
}

fn heading<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).font(STRONG).size(16)
}

fn body<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(14).line_height(1.5)
}

/// Text that explains, quieter than what it explains.
fn quiet<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(14).line_height(1.45).style(quiet_style)
}

fn small<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(13).line_height(1.45).style(quiet_style)
}

/// Why what is beside it can't be done.
fn why_not<'a>(why: &str) -> iced::widget::Text<'a> {
    let color = |theme: &Theme| text::Style {
        color: Some(tones(theme).warn),
    };
    text(why.to_string())
        .size(13)
        .line_height(1.45)
        .style(color)
}

fn quiet_style(theme: &Theme) -> text::Style {
    text::Style {
        color: Some(tones(theme).quiet),
    }
}

/// `inner` in a card.
fn card<'a>(inner: impl Into<E<'a>>) -> container::Container<'a, Message> {
    container(inner).padding(20).width(Fill).style(theme::card)
}

/// The rows of a list in a card, with a line between two.
fn rows<'a>(all: Vec<E<'a>>) -> E<'a> {
    let mut list = column![];
    for (i, r) in all.into_iter().enumerate() {
        if i > 0 {
            list = list.push(container(space()).width(Fill).height(1).style(theme::line));
        }
        list = list.push(r);
    }
    container(list).width(Fill).style(theme::card).into()
}

/// A card for what needs a look: `icon` in its colour before `inner`.
fn notice<'a>(i: Icon, color: fn(&Tones) -> Color, inner: impl Into<E<'a>>) -> E<'a> {
    let line = row![
        container(icon::small(i, 20.0, color)).padding(iced::padding::top(1)),
        inner.into()
    ]
    .spacing(12);
    container(line)
        .padding([14, 16])
        .width(Fill)
        .style(theme::edged(color))
        .into()
}

fn problem<'a>(s: &str) -> E<'a> {
    problem_with(s, "", None)
}

/// A [`problem`] with what explains it, and what mends it below.
fn problem_with<'a>(s: &str, more: &str, mend: Option<E<'a>>) -> E<'a> {
    heeded(capital(&sentence(s)), s, more, mend)
}

/// A [`problem`] of the VM `vm`, whose name stays as it is where `s` starts with it.
fn problem_of<'a>(vm: &str, s: &str) -> E<'a> {
    heeded(capital_of(vm, &sentence(s)), s, "", None)
}

/// The box of a problem that reads `words`, with the commands that `s` names.
fn heeded<'a>(words: String, s: &str, more: &str, mend: Option<E<'a>>) -> E<'a> {
    let said = column![explained(body(words), more)]
        .width(Fill)
        .spacing(10)
        .push(commands(s))
        .push(mend);
    notice(icon::ALERT, |t| t.warn, said)
}

/// What is good to know, with what mends it, and a button by which it goes away.
fn advice<'a>(s: &str, mend: E<'a>, away: Message) -> E<'a> {
    let said = column![body(capital(&sentence(s))), mend]
        .width(Fill)
        .spacing(10);
    notice(icon::ALERT, |t| t.warn, row![said, close(away)])
}

/// The button that takes a notice away.
fn close<'a>(does: Message) -> E<'a> {
    press(Button::Quiet, icon::small(icon::CLOSE, 16.0, |t| t.quiet))
        .padding(5)
        .on(does)
        .into()
}

fn error<'a>(s: &str) -> E<'a> {
    let said = column![body(capital(&sentence(s))).width(Fill)]
        .spacing(10)
        .push(commands(s));
    notice(icon::ALERT, |t| t.bad, said)
}

/// The commands that `said` names, each with a button that copies it.
fn commands<'a>(said: &str) -> Option<E<'a>> {
    to_run(&reims_ctl::desktop::commands(said))
}

/// The commands `all`, each with a button that copies it.
fn to_run<'a>(all: &[String]) -> Option<E<'a>> {
    let rows = all.iter().map(|c| {
        row![
            text(c.clone())
                .font(MONO)
                .size(13)
                .width(Fill)
                .wrapping(text::Wrapping::WordOrGlyph),
            button(Button::Plain, None, "Copy").on(Message::Copy(c.clone())),
        ]
        .spacing(12)
        .align_y(Center)
        .into()
    });
    (!all.is_empty()).then(|| column(rows).spacing(8).into())
}

/// The dot of a VM's state.
fn dot<'a>(look: Look) -> E<'a> {
    container(space())
        .width(10)
        .height(10)
        .style(move |theme: &Theme| {
            let t = tones(theme);
            let (fill, edge) = match look {
                Look::Running => (Some(t.good), t.good),
                Look::Busy => (Some(t.accent), t.accent),
                Look::Paused => (Some(t.warn), t.warn),
                Look::Suspended => (None, t.accent),
                Look::Broken => (Some(t.bad), t.bad),
                Look::Stopped => (None, t.quiet),
            };
            container::Style {
                background: fill.map(Into::into),
                border: border::rounded(5).width(1.5).color(edge),
                ..container::Style::default()
            }
        })
        .into()
}

/// How far the work is, where its step says a percentage: "macOS: 41% of 1.1 GB".
fn percent(step: &str) -> Option<f32> {
    let end = step.find('%')?;
    let start = step[..end]
        .rfind(|c: char| !c.is_ascii_digit() && c != '.')
        .map_or(0, |i| i + 1);
    step[start..end].parse().ok().filter(|p| *p <= 100.0)
}

/// Work under way: its step, and a bar where the step says how far it is.
fn progress<'a>(step: &str) -> E<'a> {
    let mut all = column![body(step.to_string())].spacing(12);
    all = all.push(percent(step).map(bar));
    all.into()
}

/// The bar of work that is `percent` done.
fn bar<'a>(percent: f32) -> E<'a> {
    iced::widget::progress_bar(0.0..=100.0, percent)
        .girth(8)
        .style(theme::progress)
        .into()
}

/// `label` and `value`, each in its column.
fn fact<'a>(label: impl text::IntoFragment<'a>, value: impl text::IntoFragment<'a>) -> E<'a> {
    row![
        small(label).width(Length::FillPortion(2)),
        text(value)
            .size(13)
            .line_height(1.45)
            .width(Length::FillPortion(5))
            .wrapping(text::Wrapping::WordOrGlyph),
    ]
    .spacing(16)
    .height(Shrink)
    .into()
}

/// What reims-ctl calls `what` in its lists, as a person writes it.
fn named(what: &str) -> String {
    match what {
        "cpu" | "gpu" | "kvm" | "qemu" | "usb" => what.to_uppercase(),
        "cpus" => "CPU cores".into(),
        "cpu model" => "CPU model".into(),
        "opencore" => "OpenCore".into(),
        // A setting of the system's, by its own name: vm.max_map_count.
        _ if what.contains(['_', '.']) => what.into(),
        _ => match what.strip_prefix("qemu ") {
            Some(rest) => format!("QEMU {rest}"),
            None => capital(what),
        },
    }
}

/// `s` with its first letter a capital.
fn capital(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

/// [`capital`] of `s`, but where it starts with the name of the VM `vm`.
fn capital_of(vm: &str, s: &str) -> String {
    let named = (s.strip_prefix(vm)).is_some_and(|rest| rest.starts_with([' ', '\'', ':']));
    if named { s.into() } else { capital(s) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vms_name_keeps_its_first_letter() {
        let of = |s| capital_of("tahoe", s);
        assert_eq!(of("tahoe's image is old."), "tahoe's image is old.");
        assert_eq!(of("tahoe has no sound."), "tahoe has no sound.");
        assert_eq!(of("its image is old."), "Its image is old.");
        assert_eq!(of("tahoes are lakes."), "Tahoes are lakes.");
    }

    #[test]
    fn a_step_says_how_far_it_is() {
        assert_eq!(
            percent("macOS Tahoe: 41% of 1.1 GB, about 2 min left"),
            Some(41.0)
        );
        assert_eq!(percent("7%"), Some(7.0));
        assert_eq!(percent("copying the disk"), None);
        assert_eq!(percent("a % of it"), None);
        assert_eq!(short("downloading (step 2)"), "downloading");
    }

    #[test]
    fn a_failed_starts_log_is_one_line_at_the_bottom() {
        let said = "tahoe: QEMU exited:\n  -display gtk \\\n----\nqemu: no such device\n";
        assert_eq!(in_a_line(said), "tahoe: QEMU exited: qemu: no such device");
        assert_eq!(in_a_line("tahoe: running"), "tahoe: running");
    }
}
