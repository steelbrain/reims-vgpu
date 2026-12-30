//! A form for the interface: text, path, choice and toggle fields, some shown only for some
//! answers of another field (`show_if`).
//!
//! Keys: Up and Down (or Tab and Shift-Tab) move between fields; Left and Right, or Space,
//! change a choice or toggle; typing edits text; Tab in a path field completes it as a shell
//! would ([`complete`]; on Windows whatever the case typed, as its file systems match names),
//! lists the names that match below the fields where several do and it can add nothing, and
//! moves on when there is nothing to complete; Enter moves on, and on the last field submits;
//! Ctrl-S submits from anywhere; Esc cancels. While the work a submit started runs (`busy`), the
//! form shows its step and takes only Esc, which closes it.

use crate::cells;
use crate::create::{CpuLayout, NAME_PLACEHOLDER};
use crate::host::Profile;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Text {
        text: String,
        cursor: usize,
        placeholder: String,
        path: bool,
    },
    Choice {
        options: Vec<(String, String)>,
        index: usize,
    },
    Toggle(bool),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub key: &'static str,
    pub label: String,
    pub help: String,
    /// What the window says of it behind a "?", where that is not the help ([`Field::tip`]).
    pub tip: Option<String>,
    /// What bounds its number, as "up to 16", or what it counts.
    pub unit: String,
    pub value: Value,
    pub show_if: Option<(&'static str, Vec<&'static str>)>,
    /// The choice, and its option, that hide the field.
    pub hide_if: Option<(&'static str, &'static str)>,
    /// The number past which a text field says more, and what ([`Field::note`]).
    pub over: Option<(u32, String)>,
    /// The most CPUs that a VM's cores are taken for ([`Field::most`]); None for a VM of any kind.
    pub most: Option<u32>,
    /// What there is to say of options of a choice, each while it is picked ([`Field::note`]).
    pub says: Vec<(String, String)>,
    /// The kind of VM whose RAM a text field sets, which says where that leaves the host too little
    /// ([`Field::note`]).
    pub ram_of: Option<Profile>,
    /// What the field names anew, where it does, and the names that can't have ([`Form::wrong`]).
    pub names: Option<(Names, Vec<Taken>)>,
    /// What becomes of it left empty, where its form says so.
    pub empty: Option<Empty>,
    /// The options of a choice that are listed and can't be had here, or "yes" of a toggle's, each
    /// with why.
    pub refused: Vec<(String, String)>,
    /// Why it can't be changed now.
    pub fixed: Option<String>,
}

/// What becomes of a text field that is left empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Empty {
    /// The form is refused.
    Required,
    /// It is taken, and this is what the field stands for then, in a few words. In it,
    /// [`NAME_PLACEHOLDER`] is the name that the VM gets.
    Optional(String),
}

/// What a field that is empty and has to be filled in says.
pub const REQUIRED: &str = "Required";

/// What one that can stay empty says before what it stands for.
pub const OPTIONAL: &str = "Optional: ";

/// What a name is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Names {
    Vm,
    Snapshot,
}

/// A name that a new VM or snapshot can't have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Taken {
    pub name: String,
    pub why: String,
    /// Only the folder that a VM of it gets is taken: one put elsewhere can have the name.
    pub folder: bool,
}

/// `base`, or the first of `base-2`, `base-3`… that is not `taken`.
pub fn free(base: &str, taken: impl Fn(&str) -> bool) -> String {
    let named = |i: u32| match i {
        1 => base.to_string(),
        _ => format!("{base}-{i}"),
    };
    (1..).map(named).find(|n| !taken(n)).unwrap_or_default()
}

impl Taken {
    /// Whether `name` is taken: for a folder's, whatever its case where file systems don't tell.
    fn is(&self, name: &str) -> bool {
        let folds = self.folder && cfg!(any(windows, target_os = "macos"));
        self.name == name || (folds && self.name.eq_ignore_ascii_case(name))
    }
}

impl Field {
    /// Whether `o` is this field with the same thing filled in or picked, whatever else it offers.
    pub fn same(&self, o: &Field) -> bool {
        self.key == o.key
            && match (&self.value, &o.value) {
                (Value::Text { text: a, .. }, Value::Text { text: b, .. }) => a.trim() == b.trim(),
                (
                    Value::Choice { options, index },
                    Value::Choice {
                        options: o,
                        index: i,
                    },
                ) => options.get(*index).map(|o| &o.0) == o.get(*i).map(|o| &o.0),
                (a, b) => a == b,
            }
    }

    pub fn text(key: &'static str, label: &str, value: &str, help: &str) -> Field {
        Field {
            key,
            label: label.into(),
            help: help.into(),
            tip: None,
            unit: String::new(),
            value: Value::Text {
                text: value.into(),
                cursor: value.chars().count(),
                placeholder: String::new(),
                path: false,
            },
            show_if: None,
            hide_if: None,
            over: None,
            most: None,
            says: Vec::new(),
            ram_of: None,
            names: None,
            empty: None,
            refused: Vec::new(),
            fixed: None,
        }
    }

    pub fn path(key: &'static str, label: &str, value: &str, help: &str) -> Field {
        let mut f = Field::text(key, label, value, help);
        if let Value::Text { path, .. } = &mut f.value {
            *path = true;
        }
        f
    }

    pub fn choice(
        key: &'static str,
        label: &str,
        options: Vec<(String, String)>,
        selected: &str,
        help: &str,
    ) -> Field {
        let index = options
            .iter()
            .position(|(id, _)| id == selected)
            .unwrap_or(0);
        Field {
            key,
            label: label.into(),
            help: help.into(),
            tip: None,
            unit: String::new(),
            value: Value::Choice { options, index },
            show_if: None,
            hide_if: None,
            over: None,
            most: None,
            says: Vec::new(),
            ram_of: None,
            names: None,
            empty: None,
            refused: Vec::new(),
            fixed: None,
        }
    }

    pub fn toggle(key: &'static str, label: &str, on: bool, help: &str) -> Field {
        Field {
            key,
            label: label.into(),
            help: help.into(),
            tip: None,
            unit: String::new(),
            value: Value::Toggle(on),
            show_if: None,
            hide_if: None,
            over: None,
            most: None,
            says: Vec::new(),
            ram_of: None,
            names: None,
            empty: None,
            refused: Vec::new(),
            fixed: None,
        }
    }

    pub fn placeholder(mut self, p: &str) -> Field {
        if let Value::Text { placeholder, .. } = &mut self.value {
            *placeholder = p.into();
        }
        self
    }

    /// Has the window say `tip` of it, in fewer words than the help; nothing, where that is empty.
    pub fn tip(mut self, tip: &str) -> Field {
        self.tip = Some(tip.into());
        self
    }

    /// Has the field name what its number is of.
    pub fn unit(mut self, unit: &str) -> Field {
        self.unit = unit.into();
        self
    }

    /// What the window says of it behind a "?": its own words for that, or the help's first
    /// sentences; None where the label says it all.
    pub fn told(&self) -> Option<&str> {
        let said = (self.tip.as_deref()).unwrap_or_else(|| crate::words::first(&self.help));
        (!said.is_empty()).then_some(said)
    }

    /// Has the field say what `over` holds while its number is above the one there.
    pub fn over(mut self, over: Option<(u32, String)>) -> Field {
        self.over = over;
        self
    }

    /// Has the field of a VM's cores take no more of them than make `most` CPUs.
    pub fn most(mut self, most: u32) -> Field {
        self.most = Some(most);
        self
    }

    /// Has the field say where the RAM it gives a VM of `profile` leaves the host too little.
    pub fn ram_of(mut self, profile: Profile) -> Field {
        self.ram_of = Some(profile);
        self
    }

    /// Has the field take a new name `of` a VM or a snapshot, which is none of `taken`.
    pub fn names(mut self, of: Names, taken: Vec<Taken>) -> Field {
        self.names = Some((of, taken));
        self
    }

    /// Has the field say that it is required while it is empty, and its form wait until it is not.
    pub fn required(mut self) -> Field {
        self.empty = Some(Empty::Required);
        self
    }

    /// Has the field say while it is empty that it can stay so, and that it stands for `what` then.
    pub fn optional(mut self, what: &str) -> Field {
        self.empty = Some(Empty::Optional(what.into()));
        self
    }

    /// Has the choice list `refused`, options of its own each with why, though they can't be had.
    pub fn refused(mut self, refused: Vec<(String, String)>) -> Field {
        self.refused = refused;
        self
    }

    /// Keeps the field as it is, where there is a `why`.
    pub fn fixed(mut self, why: Option<String>) -> Field {
        self.fixed = why;
        self
    }

    /// Why the option `id` can't be had here.
    pub fn refusal(&self, id: &str) -> Option<&str> {
        (self.refused.iter())
            .find(|(r, _)| r == id)
            .map(|(_, why)| why.as_str())
    }

    /// What to say of the number that is filled in, or of the option that is picked, which is taken
    /// all the same.
    pub fn note(&self) -> Option<String> {
        if let Value::Choice { options, index } = &self.value {
            let picked = &options.get(*index)?.0;
            return (self.says.iter().find(|s| s.0 == *picked)).map(|s| s.1.clone());
        }
        let Value::Text { text, .. } = &self.value else {
            return None;
        };
        if let Some(profile) = self.ram_of {
            let mib = crate::vm::parse_size_mib(text).ok()?;
            return crate::engine::memory_over(mib, profile)
                .or_else(|| crate::create::memory_short(mib, profile));
        }
        let (most, said) = self.over.as_ref()?;
        (text.trim().parse::<u32>().ok()? > *most).then(|| said.clone())
    }

    /// Shows the field while the field `key` shows with one of `values`, and always in a form
    /// without a field `key`.
    pub fn show_if(mut self, key: &'static str, values: &[&'static str]) -> Field {
        self.show_if = Some((key, values.to_vec()));
        self
    }

    /// Hides the field while the choice `key` has `value`.
    pub fn hide_if(mut self, key: &'static str, value: &'static str) -> Field {
        self.hide_if = Some((key, value));
        self
    }
}

pub fn opts(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Form {
    /// Another for each form made, by which one is told from the next.
    pub id: u64,
    pub title: String,
    pub fields: Vec<Field>,
    pub focus: usize,
    pub error: Option<String>,
    /// The names a path field's Tab found where several match ([`Completion::Several`]), until
    /// the next key.
    hint: Option<String>,
    /// The work its submit started, while that runs: the caller's id for it, and its step.
    pub busy: Option<(u64, String)>,
    pub submit: String,
}

pub enum Event {
    None,
    Submit,
    Cancel,
}

impl Form {
    pub fn new(title: &str, submit: &str, fields: Vec<Field>) -> Form {
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Form {
            id: MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            title: title.into(),
            fields,
            focus: 0,
            error: None,
            hint: None,
            busy: None,
            submit: submit.into(),
        }
    }

    fn shown(&self, i: usize) -> bool {
        if (self.fields[i].hide_if).is_some_and(|(key, value)| self.choice(key) == value) {
            return false;
        }
        match &self.fields[i].show_if {
            None => true,
            Some((key, values)) => {
                let Some(j) = self.fields.iter().position(|f| f.key == *key) else {
                    return true;
                };
                self.shown(j) && values.iter().any(|v| self.choice_at(j) == *v)
            }
        }
    }

    fn visible(&self) -> Vec<usize> {
        (0..self.fields.len()).filter(|&i| self.shown(i)).collect()
    }

    pub fn is_shown(&self, key: &str) -> bool {
        self.fields
            .iter()
            .position(|f| f.key == key)
            .is_some_and(|i| self.shown(i))
    }

    fn choice_at(&self, i: usize) -> String {
        match &self.fields[i].value {
            Value::Choice { options, index } => {
                options.get(*index).map(|o| o.0.clone()).unwrap_or_default()
            }
            Value::Toggle(b) => if *b { "yes" } else { "no" }.into(),
            Value::Text { text, .. } => text.clone(),
        }
    }

    fn field(&self, key: &str) -> Option<&Field> {
        self.fields.iter().find(|f| f.key == key)
    }

    /// A text field's value, trimmed, and a path field's as `dropped` reads it; empty when
    /// hidden.
    pub fn text(&self, key: &str) -> String {
        if !self.is_shown(key) {
            return String::new();
        }
        match self.field(key).map(|f| &f.value) {
            Some(Value::Text {
                text, path: true, ..
            }) => dropped(text.trim()),
            Some(Value::Text { text, .. }) => text.trim().to_string(),
            _ => String::new(),
        }
    }

    pub fn choice(&self, key: &str) -> String {
        self.fields
            .iter()
            .position(|f| f.key == key)
            .map(|i| self.choice_at(i))
            .unwrap_or_default()
    }

    pub fn toggle(&self, key: &str) -> bool {
        matches!(self.field(key).map(|f| &f.value), Some(Value::Toggle(true)))
    }

    /// Why what is filled in or picked in the field `key` is not taken, a sentence: what its form's
    /// submit would refuse, as far as that is known without a look at a file.
    pub fn wrong(&self, key: &str) -> Option<String> {
        let f = self.field(key)?;
        if !matches!(f.value, Value::Text { .. }) {
            return f.refusal(&self.choice(key)).map(String::from);
        }
        let text = self.text(key);
        let why = match &f.names {
            Some((of, taken)) => self.wrong_name(&text, *of, taken),
            None => self.wrong_text(key, &text),
        };
        why.or_else(|| self.is_missing(f).then(|| format!("{REQUIRED}.")))
    }

    /// Whether `f` shows, is empty and has to be filled in.
    pub fn is_missing(&self, f: &Field) -> bool {
        f.empty == Some(Empty::Required) && self.is_shown(f.key) && self.text(f.key).is_empty()
    }

    /// What to say below the field `key` of what is wrong in it: nothing of one that is missing,
    /// which says so itself, but where there is more to say than that.
    pub fn said_of(&self, key: &str) -> Option<String> {
        (self.wrong(key)).filter(|why| why.trim_end_matches('.') != REQUIRED)
    }

    /// The first field that is missing, by its label; None where none is.
    pub fn lacks(&self) -> Option<String> {
        let first = self.fields.iter().find(|f| self.is_missing(f))?;
        Some(format!("{REQUIRED}: {}", first.label))
    }

    /// Goes to the first field that is missing, and says which it is.
    pub fn go_to_missing(&mut self) -> Option<String> {
        let at = (0..self.fields.len()).find(|&i| self.is_missing(&self.fields[i]))?;
        self.focus = at;
        self.lacks()
    }

    /// What the field `f` stands for while it is empty; None where its form does not say.
    pub fn stands_for(&self, f: &Field) -> Option<String> {
        let Some(Empty::Optional(what)) = &f.empty else {
            return None;
        };
        let typed = self.text("name");
        let name = match typed.is_empty() || self.wrong("name").is_some() {
            true => self.name_if_empty(),
            false => typed,
        };
        Some(what.replace(NAME_PLACEHOLDER, &name))
    }

    /// The layout that a VM's cores and their threads are filled in with, one thread each where the
    /// form does not ask for them; None where the cores are none, or more than a VM can have.
    pub fn layout(&self) -> Option<CpuLayout> {
        let layout = CpuLayout {
            cores: self.text("cores").parse().ok()?,
            threads: self.choice("threads_per_core").parse().unwrap_or(1),
        };
        let cpus = layout.cores.checked_mul(layout.threads)?;
        (1..=self.most_cpus()).contains(&cpus).then_some(layout)
    }

    /// The most CPUs that the VM of the form can have.
    fn most_cpus(&self) -> u32 {
        let most = self.field("cores").and_then(|f| f.most);
        most.unwrap_or(Profile::Q35X86_64.cpus_max())
    }

    /// What stands beside the field `f`: what bounds or counts its number, and of a core's threads
    /// the CPUs that macOS then has.
    pub fn unit_of(&self, f: &Field) -> String {
        match (f.key, self.layout()) {
            ("threads_per_core", Some(layout)) => crate::create::cpus_said(layout),
            _ => f.unit.clone(),
        }
    }

    /// What to say of what is filled in there, which is taken all the same.
    pub fn note_of(&self, f: &Field) -> Option<String> {
        match (f.key, self.layout()) {
            ("threads_per_core", Some(layout)) => crate::create::cpus_short(layout),
            _ => f.note(),
        }
    }

    /// What the text field `f` shows while it is empty.
    pub fn while_empty(&self, f: &Field) -> String {
        match (&f.empty, &f.value) {
            (Some(Empty::Required), _) => REQUIRED.into(),
            (Some(Empty::Optional(_)), _) => {
                format!("{OPTIONAL}{}", self.stands_for(f).unwrap_or_default())
            }
            (None, Value::Text { placeholder, .. }) => placeholder.clone(),
            _ => String::new(),
        }
    }

    fn wrong_name(&self, name: &str, of: Names, taken: &[Taken]) -> Option<String> {
        if name.is_empty() {
            return None;
        }
        match of {
            Names::Vm if crate::vm::check_name(name).is_err() => {
                return Some(self.wrong_in(name));
            }
            Names::Snapshot if crate::snapshot::check_name(name).is_err() => {
                return Some("A name is 1 to 64 letters.".into());
            }
            _ => {}
        }
        let elsewhere = !self.text("dir").is_empty();
        (taken.iter())
            .find(|t| t.is(name) && !(t.folder && elsewhere))
            .map(|t| match of {
                Names::Vm => {
                    // After tahoe and tahoe-2 comes tahoe-3.
                    let first = (name.rsplit_once('-'))
                        .filter(|(_, n)| n.parse::<u32>().is_ok())
                        .map(|(first, _)| first)
                        .filter(|first| taken.iter().any(|t| t.is(first)));
                    let free = self.free_name(first.unwrap_or(name));
                    format!("{} Try {free}.", t.why)
                }
                Names::Snapshot => t.why.clone(),
            })
    }

    /// What is wrong in `name`, which no VM can have, and one like it that this one can.
    fn wrong_in(&self, name: &str) -> String {
        let odd = |c: &char| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
        let why = match name.chars().find(odd) {
            Some(c) if c.is_whitespace() => "No spaces.".to_string(),
            Some(c) => format!("No {c}."),
            None if name.len() > 64 => "No more than 64 characters.".into(),
            None => format!("Not with {} at its start.", &name[..1]),
        };
        let mut like = String::new();
        for c in name.chars().map(|c| if odd(&c) { '-' } else { c }) {
            if c != '-' || !like.ends_with('-') {
                like.push(c);
            }
        }
        like.truncate(60);
        let like = like.trim_start_matches(['-', '.']).trim_end_matches('-');
        match like {
            "" => why,
            _ => format!("{why} Try {}.", self.free_name(like)),
        }
    }

    /// The name that a new VM gets where none is filled in: its macOS's, where that is chosen here.
    pub fn name_if_empty(&self) -> String {
        self.free_name(&self.base_name())
    }

    /// [`Form::name_if_empty`], where no VM has it.
    pub fn base_name(&self) -> String {
        let of = match self.is_shown("macos") {
            true => self.choice("macos"),
            false => String::new(),
        };
        if of.is_empty() { "macos".into() } else { of }
    }

    /// `base`, or `base-2`, `base-3`… where the form knows that this is taken.
    fn free_name(&self, base: &str) -> String {
        let taken = (self.field("name")).and_then(|f| f.names.as_ref());
        let elsewhere = !self.text("dir").is_empty();
        free(base, |n| {
            taken.is_some_and(|(_, t)| t.iter().any(|t| t.is(n) && !(t.folder && elsewhere)))
        })
    }

    /// [`Form::wrong`] of a field that takes a number, a size or a list.
    fn wrong_text(&self, key: &str, text: &str) -> Option<String> {
        use crate::vm;
        let said = |r: anyhow::Result<()>| r.err().map(|e| sentence(&format!("{e:#}")));
        let unless = |right: bool, why: &str| (!right).then(|| why.to_string());
        match key {
            "cores" => {
                let most = match self.choice("threads_per_core").as_str() {
                    "2" => self.most_cpus() / 2,
                    _ => self.most_cpus(),
                };
                let right = text.parse().is_ok_and(|n: u32| (1..=most).contains(&n));
                unless(right, &format!("Give a number of cores, from 1 to {most}."))
            }
            "memory" => {
                let least = match self.has_installer() {
                    true => vm::INSTALLER_LEAST_MEMORY_MIB,
                    false => vm::LEAST_MEMORY_MIB,
                };
                let right = vm::parse_size_mib(text).is_ok_and(|m| m >= least);
                let least = vm::format_mib(least);
                let why = format!("Give a size, such as 8 GB, and no less than {least}.");
                unless(right, &why)
            }
            "disk_size" => unless(
                vm::parse_size_mib(text).is_ok(),
                "Give a size, such as 128 GB.",
            ),
            "resolution" => {
                let shown = vm::Display {
                    count: self.choice("displays").parse().unwrap_or(1),
                    resolution: text.into(),
                    ..vm::Display::default()
                };
                said(shown.window_sizes().map(drop))
            }
            "refresh_rate" => said(vm::parse_refresh_rate(text).map(drop)),
            "ssh_port" => {
                let right = text.is_empty() || text.parse::<u16>().is_ok();
                unless(right, "Give a port, from 1 to 65535, or none.")
            }
            "forwards" => said(vm::parse_forwards(text).map(drop)),
            "serial" if !text.is_empty() && text != "new" => said(vm::check_serial(text)),
            "stop_timeout" => unless(text.parse::<u64>().is_ok(), "Give a number of seconds."),
            "extra_args" => said(vm::split_args(text, "extra QEMU args").map(drop)),
            "extra_env" => said(vm::parse_env(text).map(drop)),
            "dir" => said(crate::create::check_dir(Path::new(text))),
            "release" => {
                let macos = self.label("macos");
                let number = macos.rsplit(' ').next().unwrap_or_default();
                let right = text.is_empty() || text.split('.').next() == Some(number);
                let why = format!("Give a release of {macos}, such as {number}.1, or none.");
                unless(right, &why)
            }
            _ => None,
        }
    }

    /// Whether the VM of this form boots a macOS installer: one a new VM downloads or is given, or
    /// one attached to a VM there is.
    fn has_installer(&self) -> bool {
        match self.choice("source").as_str() {
            "download" => true,
            "" | "installer" => !self.text("installer").is_empty(),
            _ => false,
        }
    }

    /// The label of the option that the choice `key` has picked.
    fn label(&self, key: &str) -> String {
        match self.field(key).map(|f| &f.value) {
            Some(Value::Choice { options, index }) => {
                options.get(*index).map(|o| o.1.clone()).unwrap_or_default()
            }
            _ => String::new(),
        }
    }

    /// Whether a field that shows holds what is not taken ([`Form::wrong`]), so that the form is
    /// refused.
    pub fn any_wrong(&self) -> bool {
        (self.fields.iter()).any(|f| self.is_shown(f.key) && self.wrong(f.key).is_some())
    }

    /// Has the field that takes a new name refuse `taken`.
    pub fn set_taken(&mut self, new: Vec<Taken>) {
        if let Some((_, taken)) = self.fields.iter_mut().find_map(|f| f.names.as_mut()) {
            *taken = new;
        }
    }

    /// What there is to say of options of the choice `key` ([`Field::says`]).
    pub fn set_says(&mut self, key: &str, says: Vec<(String, String)>) {
        if let Some(f) = self.fields.iter_mut().find(|f| f.key == key) {
            f.says = says;
        }
    }

    /// Replaces a choice's options, keeping its selection: one the new options lack stays, after
    /// them, as a VM's GPU the host's list lacks does in its edit form.
    pub fn set_options(&mut self, key: &str, mut new: Vec<(String, String)>) {
        if let Some(f) = self.fields.iter_mut().find(|f| f.key == key)
            && let Value::Choice { options, index } = &mut f.value
        {
            *index = match options.get(*index) {
                Some(cur) => new.iter().position(|o| o.0 == cur.0).unwrap_or_else(|| {
                    new.push(cur.clone());
                    new.len() - 1
                }),
                None => 0,
            };
            *options = new;
        }
    }

    /// Fills in the text of the field `key`.
    pub fn set_text(&mut self, key: &str, new: &str) {
        if let Some(f) = self.fields.iter_mut().find(|f| f.key == key)
            && let Value::Text { text, cursor, .. } = &mut f.value
        {
            *text = new.into();
            *cursor = new.chars().count();
        }
    }

    /// Picks the option `id` of the choice `key`, where it has it, or turns the toggle `key` on
    /// ("yes") or off.
    pub fn choose(&mut self, key: &str, id: &str) {
        match self
            .fields
            .iter_mut()
            .find(|f| f.key == key)
            .map(|f| &mut f.value)
        {
            Some(Value::Choice { options, index }) => {
                *index = options.iter().position(|o| o.0 == id).unwrap_or(*index);
            }
            Some(Value::Toggle(on)) => *on = id == "yes",
            _ => {}
        }
    }

    /// Takes the choices of `new`, this form as it is by now elsewhere, keeping what is picked and
    /// filled in here, and the helps with them, which can say that a list is still being read, what
    /// there is to say of the choices, and the names that are taken.
    pub fn renew_choices(&mut self, new: &Form) {
        for f in &new.fields {
            if let Value::Choice { options, .. } = &f.value {
                self.set_options(f.key, options.clone());
            }
            if let Some(own) = self.fields.iter_mut().find(|o| o.key == f.key) {
                own.help.clone_from(&f.help);
                own.tip.clone_from(&f.tip);
                own.says.clone_from(&f.says);
                own.names.clone_from(&f.names);
                own.refused.clone_from(&f.refused);
                own.fixed.clone_from(&f.fixed);
            }
        }
    }

    #[cfg(test)]
    pub fn focused_key(&self) -> &'static str {
        self.fields[self.focus].key
    }

    fn move_focus(&mut self, forward: bool) {
        let v = self.visible();
        if v.is_empty() {
            return;
        }
        let pos = v.iter().position(|&i| i == self.focus).unwrap_or(0);
        let next = if forward {
            (pos + 1) % v.len()
        } else {
            (pos + v.len() - 1) % v.len()
        };
        self.focus = v[next];
    }

    fn at_last(&self) -> bool {
        self.visible().last() == Some(&self.focus)
    }

    pub fn handle_key(&mut self, k: KeyEvent) -> Event {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let close = k.code == KeyCode::Esc || (ctrl && k.code == KeyCode::Char('c'));
        if self.busy.is_some() && !close {
            return Event::None;
        }
        self.hint = None;
        if !self.visible().contains(&self.focus) {
            self.focus = self.visible().first().copied().unwrap_or(0);
        }
        match k.code {
            KeyCode::Esc => return Event::Cancel,
            KeyCode::Char('s') if ctrl => return Event::Submit,
            KeyCode::Char('c') if ctrl => return Event::Cancel,
            KeyCode::Up | KeyCode::BackTab => {
                self.move_focus(false);
                return Event::None;
            }
            KeyCode::Down => {
                self.move_focus(true);
                return Event::None;
            }
            KeyCode::Enter => {
                if self.at_last() {
                    return Event::Submit;
                }
                self.move_focus(true);
                return Event::None;
            }
            _ => {}
        }
        self.error = None;
        let field = &mut self.fields[self.focus];
        if field.fixed.is_some() {
            if k.code == KeyCode::Tab {
                self.move_focus(true);
            }
            return Event::None;
        }
        match &mut field.value {
            Value::Choice { options, index } => match k.code {
                KeyCode::Left => {
                    *index = (*index + options.len().max(1) - 1) % options.len().max(1)
                }
                KeyCode::Right | KeyCode::Char(' ') => *index = (*index + 1) % options.len().max(1),
                KeyCode::Tab => self.move_focus(true),
                _ => {}
            },
            Value::Toggle(b) => match k.code {
                KeyCode::Left | KeyCode::Right | KeyCode::Char(' ') => *b = !*b,
                KeyCode::Char('y') => *b = true,
                KeyCode::Char('n') => *b = false,
                KeyCode::Tab => self.move_focus(true),
                _ => {}
            },
            Value::Text {
                text, cursor, path, ..
            } => {
                let byte =
                    |t: &str, c: usize| t.char_indices().nth(c).map(|(i, _)| i).unwrap_or(t.len());
                match k.code {
                    KeyCode::Char('a') if ctrl => *cursor = 0,
                    KeyCode::Char('e') if ctrl => *cursor = text.chars().count(),
                    KeyCode::Char('u') if ctrl => {
                        text.clear();
                        *cursor = 0;
                    }
                    KeyCode::Char('w') if ctrl => {
                        let b = byte(text, *cursor);
                        let sep = std::path::is_separator;
                        let head = text[..b].trim_end_matches(sep);
                        let cut = head.rfind(|c| sep(c) || c == ' ').map_or(0, |i| i + 1);
                        text.replace_range(cut..b, "");
                        *cursor = text[..cut].chars().count();
                    }
                    // Windows reports AltGr, which types `\` and `@` on many layouts, as both.
                    KeyCode::Char(c) if !ctrl || k.modifiers.contains(KeyModifiers::ALT) => {
                        let b = byte(text, *cursor);
                        text.insert(b, c);
                        *cursor += 1;
                    }
                    KeyCode::Backspace if *cursor > 0 => {
                        let b = byte(text, *cursor - 1);
                        text.remove(b);
                        *cursor -= 1;
                    }
                    KeyCode::Delete if *cursor < text.chars().count() => {
                        let b = byte(text, *cursor);
                        text.remove(b);
                    }
                    KeyCode::Left => *cursor = cursor.saturating_sub(1),
                    KeyCode::Right => *cursor = (*cursor + 1).min(text.chars().count()),
                    KeyCode::Home => *cursor = 0,
                    KeyCode::End => *cursor = text.chars().count(),
                    KeyCode::Tab => {
                        let found = if *path {
                            complete(text)
                        } else {
                            Completion::Nothing
                        };
                        match found {
                            Completion::Done(done) => {
                                *text = done;
                                *cursor = text.chars().count();
                            }
                            Completion::Several(names) => self.hint = Some(several(&names)),
                            Completion::Nothing => self.move_focus(true),
                        }
                    }
                    _ => {}
                }
            }
        }
        Event::None
    }

    pub fn render(&self, f: &mut Frame, area: Rect) {
        let visible = self.visible();
        let width = area.width.saturating_sub(4).clamp(area.width.min(40), 110);
        let focused = &self.fields[self.focus];
        let help = &match self.note_of(focused) {
            Some(note) => format!("{} {note}", focused.help),
            None => focused.help.clone(),
        };
        let help_lines = wrap_count(help, width.saturating_sub(4)) as u16;
        // The running work's step, the error, what Tab found, or what is wrong in the field, above
        // the help, and a blank line.
        let wrong = self.said_of(focused.key);
        let red = Style::new().fg(Color::Red).bold();
        let note = match (&self.busy, &self.error, &self.hint) {
            (Some((_, step)), ..) => Some((step, Style::new().fg(Color::Yellow))),
            (None, Some(e), _) => Some((e, red)),
            (None, None, Some(h)) => Some((h, Style::new())),
            (None, None, None) => (wrong.as_ref().map(|w| (w, red)))
                .or_else(|| Some((focused.fixed.as_ref()?, Style::new().fg(Color::Yellow)))),
        };
        let note_lines = note.map_or(0, |(n, _)| {
            wrap_count(n, width.saturating_sub(4)) as u16 + 1
        });
        let rows = visible.len() as u16;
        let height = (rows + help_lines + 6 + note_lines)
            .min(area.height.saturating_sub(2))
            .max(8);
        let popup = area.centered(Constraint::Length(width), Constraint::Length(height));
        f.render_widget(Clear, popup);
        let block = Block::bordered()
            .title(Line::from(format!(" {} ", self.title)).bold())
            .title_bottom(
                Line::from(if self.busy.is_some() {
                    " Esc close: the work goes on ".to_string()
                } else {
                    format!(" Enter next · Ctrl-S {} · Esc cancel ", self.submit)
                })
                .dim(),
            )
            .border_style(Style::new().fg(Color::Cyan));
        let inner = block.inner(popup);
        f.render_widget(block, popup);
        let [list_area, help_area] = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(help_lines + 1 + note_lines),
        ])
        .areas(inner);

        let label_w = 26u16.min(list_area.width / 2);
        let n = list_area.height as usize;
        let pos = visible.iter().position(|&i| i == self.focus).unwrap_or(0);
        let start = if pos >= n { pos + 1 - n } else { 0 };
        for (row, &i) in visible.iter().enumerate().skip(start).take(n) {
            let fld = &self.fields[i];
            let y = list_area.y + (row - start) as u16;
            let focused = i == self.focus;
            let label_style = if focused {
                Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)
            } else {
                Style::new()
            };
            let marker = if focused { "› " } else { "  " };
            let label = Paragraph::new(Line::from(vec![
                Span::styled(marker, label_style),
                Span::styled(fld.label.clone(), label_style),
            ]));
            f.render_widget(
                label,
                Rect {
                    x: list_area.x,
                    y,
                    width: label_w,
                    height: 1,
                },
            );
            let vx = list_area.x + label_w;
            let vw = list_area.width.saturating_sub(label_w);
            let value_area = Rect {
                x: vx,
                y,
                width: vw,
                height: 1,
            };
            match &fld.value {
                Value::Text { text, cursor, .. } => {
                    let w = vw.saturating_sub(1) as usize;
                    let at = text
                        .char_indices()
                        .nth(*cursor)
                        .map_or(text.len(), |(i, _)| i);
                    // From the first letter that leaves the cursor in the field.
                    let from = (text.char_indices().map(|(i, _)| i))
                        .find(|&i| cells::width(&text[i..at]) <= w)
                        .unwrap_or(at);
                    let shown = cells::start(&text[from..], w).to_string();
                    let line = if text.is_empty() {
                        let how = match self.is_missing(fld) {
                            true => Style::new(),
                            false => Style::new().dim().italic(),
                        };
                        Line::from(Span::styled(self.while_empty(fld), how))
                    } else {
                        Line::from(shown)
                    };
                    let style = if focused {
                        Style::new().bg(Color::Indexed(236))
                    } else {
                        Style::new()
                    };
                    let style = match self.wrong(fld.key) {
                        Some(_) => style.fg(Color::Red),
                        None => style,
                    };
                    f.render_widget(Paragraph::new(line).style(style), value_area);
                    if focused {
                        f.set_cursor_position((vx + cells::width(&text[from..at]) as u16, y));
                    }
                }
                Value::Choice { options, index } => {
                    let label = options.get(*index).map(|o| o.1.clone()).unwrap_or_default();
                    let text = if focused && options.len() > 1 && fld.fixed.is_none() {
                        format!("◀ {label} ▶")
                    } else {
                        label
                    };
                    let style = if focused {
                        Style::new().fg(Color::Yellow)
                    } else {
                        Style::new()
                    };
                    let unit = match self.unit_of(fld) {
                        unit if unit.is_empty() => unit,
                        unit => format!("  {unit}"),
                    };
                    let line = Line::from(vec![
                        Span::styled(text, style),
                        Span::styled(unit, Style::new().dim()),
                    ]);
                    f.render_widget(Paragraph::new(line), value_area);
                }
                Value::Toggle(b) => {
                    let text = if *b { "[x] yes" } else { "[ ] no" };
                    let style = if focused {
                        Style::new().fg(Color::Yellow)
                    } else {
                        Style::new()
                    };
                    f.render_widget(Paragraph::new(text).style(style), value_area);
                }
            }
        }
        let mut lines = Vec::new();
        if let Some((n, style)) = note {
            lines.extend(n.lines().map(|l| Line::styled(l, style)));
            lines.push(Line::from(""));
        }
        lines.push(Line::from(Span::styled(help.clone(), Style::new().dim())));
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), help_area);
    }
}

/// `said`, an error's words, as a sentence.
pub fn sentence(said: &str) -> String {
    let mut c = said.trim_end_matches('.').chars();
    let first = c.next().map(char::to_uppercase);
    first.into_iter().flatten().chain(c).chain(['.']).collect()
}

fn wrap_count(s: &str, width: u16) -> usize {
    let w = width.max(10) as usize;
    s.lines()
        .map(|l| cells::width(l).div_ceil(w).max(1))
        .sum::<usize>()
        .max(1)
}

/// The path `typed` names. A terminal types a file dropped on it as a shell is to read it: in
/// quotes, or on Linux and a Mac with a backslash before a space. So where nothing has the name
/// typed, it is the one a shell reads there, if that is a file's.
fn dropped(typed: &str) -> String {
    let there = |path: &str| crate::paths::expand(path).exists();
    let read = || -> Option<String> {
        if cfg!(windows) {
            return Some(typed.strip_prefix('"')?.strip_suffix('"')?.to_string());
        }
        let mut words = shlex::split(typed)?;
        words.pop().filter(|_| words.is_empty())
    };
    if there(typed) {
        return typed.into();
    }
    read()
        .filter(|path| there(path))
        .unwrap_or_else(|| typed.into())
}

/// What Tab finds for a path field's text ([`complete`]).
#[derive(Debug, PartialEq, Eq)]
pub enum Completion {
    /// The text completed: the one name that matches, whole (a directory's with its separator,
    /// `/`, on Windows `\`), or the longest start the names that match share; or a drive or
    /// other directory typed without its separator, with it (`C:` is `C:\`).
    Done(String),
    /// The names that match, sorted (a directory's with its separator), where several do and
    /// they share no more than the text has.
    Several(Vec<String>),
    /// Nothing to complete: the text is empty, no name matches, or it names a file whole.
    Nothing,
}

/// `text` completed as a path, as a shell's Tab would ([`Completion`]), matching names whatever
/// their case on Windows, whose file systems ignore it: `c:\users\me\doc` completes to
/// `c:\users\me\Documents\`.
pub fn complete(text: &str) -> Completion {
    complete_in(text, cfg!(windows))
}

/// [`complete`], matching names whatever their case where `fold_case`.
fn complete_in(text: &str, fold_case: bool) -> Completion {
    let typed = text.trim();
    if typed.is_empty() {
        return Completion::Nothing;
    }
    let sep = std::path::MAIN_SEPARATOR_STR;
    let expanded = crate::paths::expand(typed);
    let name = expanded
        .file_name()
        .map(|n| n.to_string_lossy().into_owned());
    let (dir, prefix) = if typed.ends_with('/') || typed.ends_with(std::path::MAIN_SEPARATOR) {
        (expanded, String::new())
    } else if let Some(name) = name.filter(|n| typed.ends_with(n.as_str())) {
        let dir = expanded
            .parent()
            .map(Path::to_path_buf)
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| PathBuf::from("."));
        (dir, name)
    } else {
        // No name typed last to complete, as in a drive (`C:`), `~`, `..` or `.`: a directory
        // takes its separator.
        return if expanded.is_dir() {
            Completion::Done(format!("{typed}{sep}"))
        } else {
            Completion::Nothing
        };
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Completion::Nothing;
    };
    let typed_len = prefix.chars().count();
    let mut matches: Vec<(String, bool)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            (shared_start(&name, &prefix, fold_case) == typed_len
                && (!name.starts_with('.') || prefix.starts_with('.')))
            .then(|| (name, e.path().is_dir()))
        })
        .collect();
    matches.sort();
    let shown = |(name, is_dir): &(String, bool)| {
        if *is_dir {
            format!("{name}{sep}")
        } else {
            name.clone()
        }
    };
    let completion = match &matches[..] {
        [] => return Completion::Nothing,
        [one] => shown(one),
        [(first, _), rest @ ..] => {
            let n = rest
                .iter()
                .map(|(m, _)| shared_start(first, m, fold_case))
                .min()
                .unwrap_or(0);
            if n <= typed_len {
                return Completion::Several(matches.iter().map(shown).collect());
            }
            first.chars().take(n).collect()
        }
    };
    if completion == prefix {
        return Completion::Nothing;
    }
    // The name typed, which the text ends with, gives way to the name found, whose case may
    // differ.
    let head = &typed[..typed.len() - prefix.len()];
    Completion::Done(format!("{head}{completion}"))
}

/// How many characters `a` and `b` share from their start, whatever their case where
/// `fold_case`.
fn shared_start(a: &str, b: &str, fold_case: bool) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(x, y)| x == y || (fold_case && x.to_lowercase().eq(y.to_lowercase())))
        .count()
}

/// What a path field's Tab shows where several names match: the first few, and how many more.
fn several(names: &[String]) -> String {
    const SHOWN: usize = 8;
    let mut list = names[..names.len().min(SHOWN)].join(", ");
    if names.len() > SHOWN {
        list.push_str(&format!(" and {} more", names.len() - SHOWN));
    }
    format!(
        "{} names match: {list}. Type more of one, then Tab again.",
        names.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completes_paths() {
        let d = std::env::temp_dir().join(format!("reims-ctl-complete-{}", std::process::id()));
        std::fs::create_dir_all(d.join("opencore-dir")).unwrap();
        std::fs::write(d.join("opencore.qcow2"), b"").unwrap();
        std::fs::write(d.join("other.img"), b"").unwrap();
        std::fs::write(d.join(".hidden"), b"").unwrap();
        let sep = std::path::MAIN_SEPARATOR;
        let base = format!("{}{sep}", d.display());
        let done = Completion::Done;
        assert_eq!(
            complete_in(&format!("{base}ot"), false),
            done(format!("{base}other.img"))
        );
        assert_eq!(
            complete_in(&format!("{base}op"), false),
            done(format!("{base}opencore"))
        );
        assert_eq!(
            complete_in(&format!("{base}opencore-"), false),
            done(format!("{base}opencore-dir{sep}"))
        );
        assert_eq!(
            complete_in(&format!("{base}zz"), false),
            Completion::Nothing
        );
        assert_eq!(
            complete_in(&format!("{base}other.img"), false),
            Completion::Nothing,
            "a file named whole has nothing to complete, so Tab moves on"
        );
        assert_eq!(complete_in("", false), Completion::Nothing);
        assert_eq!(complete_in("  ", false), Completion::Nothing);
        // Where several names match and share no more than was typed, Tab lists them, hiding
        // names that start with `.` unless one was typed.
        assert_eq!(
            complete_in(&format!("{base}opencore"), false),
            Completion::Several(vec![
                format!("opencore-dir{sep}"),
                "opencore.qcow2".to_owned()
            ])
        );
        assert_eq!(complete_in(&base, false), done(format!("{base}o")));
        assert_eq!(
            complete_in(&format!("{base}o"), false),
            Completion::Several(vec![
                format!("opencore-dir{sep}"),
                "opencore.qcow2".to_owned(),
                "other.img".to_owned()
            ])
        );
        assert_eq!(
            complete_in(&format!("{base}."), false),
            done(format!("{base}.{sep}")),
            "`.` names a directory"
        );
        assert_eq!(
            complete_in(&format!("{base}.h"), false),
            done(format!("{base}.hidden"))
        );
        // A directory typed with its separator lists what it holds.
        assert_eq!(
            complete_in(&format!("{base}opencore-dir{sep}"), false),
            Completion::Nothing,
            "an empty directory completes nothing"
        );
        // A path whose last part is no name takes the directory's separator.
        assert_eq!(
            complete_in(&format!("{base}opencore-dir{sep}.."), false),
            done(format!("{base}opencore-dir{sep}..{sep}"))
        );
        assert_eq!(complete_in("~", false), done(format!("~{sep}")));
        // On Windows a path typed with `/` completes there too, adding `\` after a directory,
        // and a drive takes its `\`.
        #[cfg(windows)]
        {
            assert_eq!(
                complete(&format!("{}/opencore-", d.display())),
                done(format!("{}/opencore-dir\\", d.display()))
            );
            assert_eq!(complete("C:"), done("C:\\".to_owned()));
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Windows' file systems match names whatever their case, so its Tab does: `doc` finds
    /// `Documents`.
    #[test]
    fn completes_paths_whatever_their_case_where_asked() {
        let d = std::env::temp_dir().join(format!("reims-ctl-case-{}", std::process::id()));
        std::fs::create_dir_all(d.join("Documents")).unwrap();
        std::fs::create_dir_all(d.join("Downloads")).unwrap();
        std::fs::write(d.join("other.img"), b"").unwrap();
        let sep = std::path::MAIN_SEPARATOR;
        let base = format!("{}{sep}", d.display());
        let done = Completion::Done;
        assert_eq!(
            complete_in(&format!("{base}doc"), true),
            done(format!("{base}Documents{sep}"))
        );
        assert_eq!(
            complete_in(&format!("{base}OTHER.IMG"), true),
            done(format!("{base}other.img")),
            "a name typed whole in another case takes the name's own"
        );
        assert_eq!(
            complete_in(&format!("{base}d"), true),
            done(format!("{base}Do")),
            "names that match whatever their case complete as far as they share"
        );
        assert_eq!(
            complete_in(&format!("{base}do"), true),
            Completion::Several(vec![format!("Documents{sep}"), format!("Downloads{sep}")])
        );
        assert_eq!(
            complete_in(&format!("{base}doc"), false),
            Completion::Nothing
        );
        assert_eq!(
            complete(&format!("{base}doc")),
            complete_in(&format!("{base}doc"), cfg!(windows))
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Tab where several names match lists them below the fields and keeps the field, until the
    /// next key; where nothing matches it moves on.
    #[test]
    fn tab_lists_the_names_that_match_and_keeps_the_field() {
        let d = std::env::temp_dir().join(format!("reims-ctl-tab-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for n in ["disk-a.img", "disk-b.img"] {
            std::fs::write(d.join(n), b"").unwrap();
        }
        let sep = std::path::MAIN_SEPARATOR;
        let mut f = Form::new(
            "t",
            "save",
            vec![
                Field::path("path", "Path", &format!("{}{sep}disk-", d.display()), ""),
                Field::text("size", "Size", "", ""),
            ],
        );
        let tab = KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE);
        f.handle_key(tab);
        assert_eq!(f.focused_key(), "path");
        assert_eq!(
            f.hint.as_deref(),
            Some("2 names match: disk-a.img, disk-b.img. Type more of one, then Tab again.")
        );
        f.handle_key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::NONE));
        assert_eq!(f.hint, None);
        f.handle_key(tab);
        assert_eq!(f.focused_key(), "size");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn several_shows_the_first_names_and_how_many_more() {
        let names: Vec<String> = (0..10).map(|i| format!("n{i}")).collect();
        assert_eq!(
            several(&names),
            "10 names match: n0, n1, n2, n3, n4, n5, n6, n7 and 2 more. Type more of one, then \
             Tab again."
        );
    }

    /// What a submit would refuse is said beside the field as it is typed or picked, and of a field
    /// that is hidden nothing is.
    #[test]
    fn a_field_says_what_is_wrong_in_it() {
        let wrong = |key: &'static str, typed: &str| {
            let f = Form::new("t", "save", vec![Field::text(key, "", typed, "")]);
            let why = f.wrong(key);
            assert_eq!(f.any_wrong(), why.is_some(), "{key}: {typed}");
            if let Some(why) = &why {
                assert!(why.ends_with('.') && !why.ends_with(".."), "{why}");
                assert!(why.starts_with(char::is_uppercase), "{why}");
            }
            why.is_some()
        };
        for (key, right, not) in [
            ("cores", ["1", "256"], ["", "0"]),
            ("memory", ["2 GB", "8G"], ["1G", "much"]),
            ("disk_size", ["64 GB", "1.5T"], ["", "0"]),
            (
                "resolution",
                ["1920x1080", "16:9"],
                ["big", "1920x1080,16:9"],
            ),
            ("refresh_rate", ["auto", "59.94"], ["0", "fast"]),
            ("ssh_port", ["", "2222"], ["65536", "ssh"]),
            ("forwards", ["", "tcp:127.0.0.1:8080-:80"], ["80", "tcp:x"]),
            ("stop_timeout", ["0", "60"], ["", "-1"]),
            ("extra_args", ["", "-m 'a b'"], ["'a", "a\\b"]),
            ("extra_env", ["", "A=b C='d e'"], ["A", "1A=b"]),
            ("serial", ["", "new"], ["no spaces", "-"]),
            ("dir", ["", "/vms"], ["/vms/<name>", "~/<name>"]),
        ] {
            for r in right {
                assert!(!wrong(key, r), "{key}: {r}");
            }
            for n in not {
                assert!(wrong(key, n), "{key}: {n}");
            }
        }

        let from = opts(&[("download", ""), ("installer", ""), ("disk", "")]);
        let mut f = Form::new(
            "t",
            "create",
            vec![
                Field::choice("source", "", from, "disk", ""),
                Field::path("installer", "", "/i.img", "").show_if("source", &["installer"]),
                Field::text("memory", "", "2560M", ""),
            ],
        );
        assert_eq!(f.wrong("memory"), None);
        for source in ["download", "installer"] {
            f.choose("source", source);
            assert_eq!(
                f.wrong("memory").as_deref(),
                Some("Give a size, such as 8 GB, and no less than 3 GB."),
                "{source}"
            );
        }

        let kinds = opts(&[("new", "New"), ("old", "Old"), ("none", "None")]);
        let mut f = Form::new(
            "t",
            "save",
            vec![
                Field::choice("kind", "Disk", kinds, "old", "")
                    .refused(vec![("new".into(), "There is no room.".into())]),
                Field::path("path", "Path", "", "")
                    .required()
                    .show_if("kind", &["old"]),
            ],
        );
        assert_eq!(f.wrong("path").as_deref(), Some("Required."));
        assert_eq!(f.said_of("path"), None);
        assert_eq!(f.lacks().as_deref(), Some("Required: Path"));
        f.choose("kind", "none");
        assert!(!f.any_wrong());
        f.choose("kind", "new");
        assert_eq!(f.wrong("kind").as_deref(), Some("There is no room."));
    }

    /// An empty field says that it is required, or that it can stay empty and what it stands for
    /// then, by the name that the VM gets, in the window's words and here.
    #[test]
    fn an_empty_field_says_what_becomes_of_it() {
        let taken = Taken {
            name: "macos".into(),
            why: "There is one.".into(),
            folder: false,
        };
        let mut f = Form::new(
            "t",
            "create",
            vec![
                Field::text("name", "Name", "", "")
                    .names(Names::Vm, vec![taken])
                    .optional("named <name>"),
                Field::path("dir", "Directory", "", "").optional("/vms/<name>"),
                Field::path("disk_path", "Disk image", "", "").required(),
                Field::text("cores", "CPU cores", "4", "").required(),
            ],
        );
        let shown = |f: &Form| {
            let backend = ratatui::backend::TestBackend::new(70, 14);
            let mut terminal = ratatui::Terminal::new(backend).unwrap();
            terminal.draw(|t| f.render(t, t.area())).unwrap();
            terminal.backend().to_string()
        };
        let has = |f: &Form, all: &[&str]| {
            let shown = shown(f);
            all.iter()
                .for_each(|s| assert!(shown.contains(s), "{s}: {shown}"));
        };
        has(
            &f,
            &[
                "Optional: named macos-2",
                "Optional: /vms/macos-2",
                "Required",
            ],
        );
        f.set_text("name", "work");
        has(&f, &["Optional: /vms/work"]);
        assert_eq!(f.go_to_missing().as_deref(), Some("Required: Disk image"));
        assert_eq!(f.focused_key(), "disk_path");
        // The field says it, and nothing below says it again.
        assert_eq!(shown(&f).matches("Required").count(), 1);
        f.set_text("disk_path", "/mac.qcow2");
        assert_eq!(f.go_to_missing(), None);
        assert!(!shown(&f).contains("Required"));
        // Of a number there is more to say than that it is missing.
        f.set_text("cores", "");
        assert_eq!(f.lacks().as_deref(), Some("Required: CPU cores"));
        assert_eq!(f.said_of("cores"), f.wrong("cores"));
        assert!(f.said_of("cores").unwrap().contains("from 1 to 256"));
    }

    /// A field that can't be changed now takes no key but those that move on, and says why.
    #[test]
    fn a_fixed_field_stays_as_it_is() {
        let picker = Field::toggle("picker", "Picker", true, "").fixed(Some("Stop it.".into()));
        let mut f = Form::new("t", "save", vec![picker, Field::toggle("b", "B", true, "")]);
        for k in [KeyCode::Char(' '), KeyCode::Left, KeyCode::Char('n')] {
            f.handle_key(KeyEvent::new(k, KeyModifiers::NONE));
        }
        assert!(f.toggle("picker"));
        let backend = ratatui::backend::TestBackend::new(60, 12);
        let mut terminal = ratatui::Terminal::new(backend).unwrap();
        terminal.draw(|t| f.render(t, t.area())).unwrap();
        assert!(terminal.backend().to_string().contains("Stop it."));
        f.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(f.focused_key(), "b");
    }

    #[test]
    fn hidden_fields_read_empty_and_are_skipped() {
        let mut f = Form::new(
            "t",
            "save",
            vec![
                Field::choice(
                    "kind",
                    "Disk",
                    opts(&[("new", "New"), ("existing", "Existing")]),
                    "new",
                    "",
                ),
                Field::text("size", "Size", "128G", "").show_if("kind", &["new"]),
                Field::path("path", "Path", "/x", "").show_if("kind", &["existing"]),
            ],
        );
        assert_eq!(f.text("size"), "128G");
        assert_eq!(f.text("path"), "");
        f.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        assert_eq!(f.choice("kind"), "existing");
        assert_eq!(f.text("size"), "");
        f.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(f.focused_key(), "path");
    }

    /// The edit form's GPU, when the host's GPUs are listed after it opened: a VM's GPU the list
    /// lacks (its driver moved, say) stays the VM's, rather than turning into Automatic, which
    /// the form would then save.
    #[test]
    fn new_options_keep_a_selection_they_lack() {
        let mut f = Form::new(
            "t",
            "save",
            vec![Field::choice(
                "gpu",
                "GPU",
                opts(&[("auto", "Automatic"), ("/icd/a.json", "A")]),
                "/icd/a.json",
                "",
            )],
        );
        f.set_options("gpu", opts(&[("auto", "Automatic"), ("/icd/b.json", "B")]));
        assert_eq!(f.choice("gpu"), "/icd/a.json");
        f.set_options(
            "gpu",
            opts(&[("auto", "Automatic"), ("/icd/a.json", "A, listed")]),
        );
        assert_eq!(f.choice("gpu"), "/icd/a.json");
        match &f.fields[0].value {
            Value::Choice { options, .. } => assert_eq!(options.len(), 2),
            _ => unreachable!(),
        }
    }

    /// A file dropped on a path field, which a terminal types for a shell, is found; a name that
    /// has quotes of its own stays as typed, and so does a path to nothing.
    #[test]
    fn a_dropped_file_s_path_is_read_as_a_shell_reads_it() {
        let d = std::env::temp_dir().join(format!("reims-ctl-dropped-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a b.img"), b"").unwrap();
        let file = d.join("a b.img").display().to_string();
        let text = |typed: &str| {
            Form::new("t", "save", vec![Field::path("iso", "Image", typed, "")]).text("iso")
        };
        assert_eq!(text(&file), file);
        assert_eq!(text(&format!("\"{file}\" ")), file);
        assert_eq!(text("'/nowhere/a b'"), "'/nowhere/a b'");
        #[cfg(unix)]
        {
            assert_eq!(text(&crate::testenv::sh(&d.join("a b.img"))), file);
            let escaped = file.replace('\'', "\\'").replace(' ', "\\ ");
            assert_eq!(text(&escaped), file);
            std::fs::write(d.join("'c'"), b"").unwrap();
            let quoted = d.join("'c'").display().to_string();
            assert_eq!(text(&quoted), quoted);
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A text of wide letters shows its end where the cursor is, and the cursor right after it.
    #[test]
    fn a_field_shows_the_end_of_wide_letters() {
        let mut form = Form::new("t", "save", vec![Field::path("iso", "Image", "", "")]);
        for c in "仮想マシンの複製とその他の画像一覧末".chars() {
            form.handle_key(KeyCode::Char(c).into());
        }
        let backend = ratatui::backend::TestBackend::new(40, 12);
        let mut terminal = ratatui::Terminal::new(backend).unwrap();
        terminal.draw(|f| form.render(f, f.area())).unwrap();
        let at = terminal.get_cursor_position().unwrap();
        let buffer = terminal.backend().buffer();
        assert_eq!(buffer[(at.x - 2, at.y)].symbol(), "末");
        assert_eq!(buffer[(at.x, at.y)].symbol(), " ");
    }

    /// Windows reports AltGr as Control and Alt held: the character it makes is typed, and
    /// Control alone types none.
    #[test]
    fn a_field_takes_the_characters_of_altgr() {
        let mut form = Form::new("t", "save", vec![Field::path("iso", "Image", "", "")]);
        let altgr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        for (c, held) in [
            ('C', KeyModifiers::SHIFT),
            (':', KeyModifiers::SHIFT),
            ('\\', altgr),
            ('x', KeyModifiers::CONTROL),
            ('@', altgr),
        ] {
            form.handle_key(KeyEvent::new(KeyCode::Char(c), held));
        }
        assert_eq!(form.text("iso"), r"C:\@");
    }

    /// Control and W take the last name of a path away and leave the rest, as the host parts its
    /// paths, and a word of any other text
    #[test]
    fn control_w_takes_a_path_s_last_name() {
        let after = |text: &str| {
            let mut form = Form::new("t", "save", vec![Field::path("iso", "Image", text, "")]);
            form.handle_key(KeyEvent::new(KeyCode::End, KeyModifiers::NONE));
            form.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
            form.text("iso")
        };
        assert_eq!(after("/vms/mac/disk.img"), "/vms/mac/");
        assert_eq!(after("/vms/mac/"), "/vms/");
        assert_eq!(after("two words"), "two");
        let left = match cfg!(windows) {
            true => r"C:\vms\",
            false => "",
        };
        assert_eq!(after(r"C:\vms\disk.img"), left);
    }

    #[test]
    fn a_field_shows_in_a_form_without_the_field_it_follows() {
        let field = Field::text("resolution", "Resolution", "1", "").show_if("graphics", &["x"]);
        assert_eq!(Form::new("t", "save", vec![field]).text("resolution"), "1");
    }
}
