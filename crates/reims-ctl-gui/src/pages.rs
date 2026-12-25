//! Each page of the window with something to show, for the tests and the pictures (src/bin/shots.rs):
//! reims-ctl's own forms and VM, of a computer that is not this one, and what the rest needs.

use crate::app::{App, Filling, Message, Page, Picture, Step};
use iced::Size;
use iced::theme::Mode;
use iced::widget::image;
use iced_test::simulator::Simulator;
use reims_ctl::desktop::{
    Answer, Board, Check, Device, Dialog, Download, Look, Mend, Problem, Services, Shot, TextOf,
    Tone, samples,
};

const X86_64: &str = "q35-x86_64";

/// An App that shows `board`, in the theme of `mode`.
pub fn app(board: Board, mode: Mode) -> App {
    let mut app = App::default();
    app.size = crate::app::WINDOW;
    let _ = app.update(Message::Mode(mode));
    app.told(board);
    app
}

fn filling(board: Board) -> Filling {
    let app = app(board, Mode::Dark);
    app.filling.unwrap_or_else(|| panic!("no form"))
}

pub fn create() -> Filling {
    filling(samples::create(X86_64))
}

pub fn create_arm64() -> Filling {
    filling(samples::create("vmapple-arm64"))
}

pub fn settings() -> Filling {
    filling(samples::settings())
}

fn checks() -> Vec<Check> {
    let check = |what: &str, detail: &str| Check {
        ok: true,
        what: what.into(),
        detail: detail.into(),
        can_turn_on: false,
        mend: None,
    };
    vec![
        check(
            "host",
            "Linux on x86-64, runs q35-x86_64 and vmapple-arm64 VMs",
        ),
        check("cpu", "AMD Ryzen 7 8745H, with AVX2"),
        check(
            "qemu",
            "~/.local/share/reims-ctl/qemu/bin/qemu-system-x86_64 (11.2.0)",
        ),
        check("kernel", "7.2.4"),
        check("kvm", "/dev/kvm opens"),
        check("udmabuf", "/dev/udmabuf opens"),
        check("gpu", "AMD Radeon 780M Graphics (RADV PHOENIX)"),
    ]
}

/// The board of the VM as it runs its first install, or before.
fn installing(running: bool) -> Board {
    let mut b = samples::vm();
    b.checks = Some(checks());
    let vm = &mut b.vms[0];
    vm.running = running;
    if running {
        vm.look = Look::Running;
        vm.word = "running".into();
        use reims_ctl::desktop::VmCommand as C;
        vm.menu
            .retain(|(c, _)| !matches!(c, C::Start | C::Delete | C::UpdateOpencore));
        vm.menu.insert(0, (C::Stop, "Stop".into()));
        vm.menu.insert(1, (C::Suspend, "Suspend to disk".into()));
        vm.menu.push((C::PowerOff, "Power off…".into()));
    }
    b
}

/// The same VM once macOS is on it.
fn installed(running: bool) -> Board {
    let mut b = installing(running);
    if let Some(more) = &mut b.vms[0].more {
        more.guide = None;
    }
    b
}

fn with(mut b: Board, dialog: Dialog) -> Board {
    b.dialog = Some(dialog);
    b
}

/// A picture of a screen `w` by `h`, for where a VM's own would be.
fn screen(w: u32, h: u32) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w * 255 / w, i / w * 255 / h);
            [40 + (x / 4) as u8, 60 + (y / 3) as u8, 150, 255]
        })
        .collect()
}

/// Every page, by its name. `desktop` is a VM's screen to show: its width, height and RGBA.
pub fn all(mode: Mode, desktop: Option<(u32, u32, Vec<u8>)>) -> Vec<(&'static str, App)> {
    let mut pages: Vec<(&'static str, App)> = Vec::new();
    let mut add = |name, board: Board, change: &dyn Fn(&mut App)| {
        let mut a = app(board, mode);
        change(&mut a);
        pages.push((name, a));
    };
    let same = |_: &mut App| {};
    let step = |to: Step| {
        move |a: &mut App| {
            let _ = a.update(Message::Step(to));
        }
    };
    // In a window that shows them all.
    let every = |a: &mut App| {
        a.every = true;
        a.size.height = 1900.0;
    };

    let mut empty = samples::vm();
    empty.vms.clear();
    empty.selected = None;
    add("01-welcome-checking", empty.clone(), &same);
    empty.checks = Some(checks());
    add("02-welcome", empty.clone(), &same);
    let mut wrong = empty.clone();
    wrong.checks.get_or_insert_default().push(Check {
        ok: false,
        what: "kernel".into(),
        detail: "Linux 7.1.3: a VM on reims-vgpu needs Linux 7.2 or later, as an older one hands \
                 an AMD GPU the wrong pages of the guest's memory"
            .into(),
        can_turn_on: false,
        mend: None,
    });
    wrong.checks.get_or_insert_default().push(Check {
        ok: false,
        what: "kvm".into(),
        detail: "/dev/kvm: permission denied: add yourself to the kvm group (sudo usermod -aG kvm \
                 $USER) and log in again"
            .into(),
        can_turn_on: false,
        mend: None,
    });
    add("03-welcome-problem", wrong.clone(), &same);
    let mut windows = empty.clone();
    windows.checks = Some(vec![Check {
        ok: false,
        what: "hypervisor platform".into(),
        detail: "the Windows Hypervisor Platform, which x86-64 VMs run on, is off: turn it on in \
                 Windows Features (optionalfeatures), then restart Windows. If you have just \
                 turned it on, it works after the restart"
            .into(),
        can_turn_on: true,
        mend: None,
    }]);
    add("04-welcome-windows", windows, &same);
    let mac = |how: &str, mend: Mend| Check {
        ok: false,
        what: "vulkan".into(),
        detail: format!(
            "the driver's file is missing: {how} brew install mesa vulkan-loader (VMs run on \
             mesa's KosmicKrisp Vulkan driver, which needs macOS 26 or later)"
        ),
        can_turn_on: false,
        mend: Some(mend),
    };
    let brew = "brew install mesa vulkan-loader";
    let mut lacks = empty.clone();
    lacks.checks = Some(vec![mac("run", Mend::Install(brew.into()))]);
    add("05-welcome-mac-packages", lacks.clone(), &same);
    let how = "install Homebrew (https://brew.sh), then run";
    lacks.checks = Some(vec![mac(how, Mend::GetHomebrew)]);
    add("06-welcome-mac-homebrew", lacks, &same);

    add("10-create-macos", samples::create(X86_64), &same);
    add("11-create-macos-more", samples::create(X86_64), &every);
    add("12-create-size", samples::create(X86_64), &step(Step::Size));
    add("13-create-size-more", samples::create(X86_64), &|a| {
        every(a);
        step(Step::Size)(a);
    });
    add(
        "14-create-check",
        samples::create(X86_64),
        &step(Step::Check),
    );
    let mut refused = samples::create(X86_64);
    if let Some(Dialog::Form { error, .. }) = &mut refused.dialog {
        *error = Some("a VM named tahoe already exists".into());
    }
    add("15-create-refused", refused, &step(Step::Check));
    let mut making = samples::create(X86_64);
    if let Some(Dialog::Form { busy, .. }) = &mut making.dialog {
        *busy = Some("macOS Tahoe 26's installer: 41% of 1.1 GB, about 2 min left".into());
    }
    add("16-create-making", making, &same);
    add("17-create-arm64", samples::create("vmapple-arm64"), &same);

    let (w, h, rgba) = desktop.unwrap_or_else(|| (640, 400, screen(640, 400)));
    let pictured = move |a: &mut App| {
        a.picture = Some(Picture {
            vm: "tahoe".into(),
            size: (w, h),
            image: image::Handle::from_rgba(w, h, rgba.clone()),
        });
    };
    add("20-vm-to-install", installing(false), &same);
    add("21-vm-installing", installing(true), &pictured);
    add("22-vm-off", installed(false), &same);
    let mut said = installed(true);
    said.status = Some(("tahoe is running".into(), Tone::Ok));
    add("23-vm-running", said.clone(), &pictured);
    add("24-vm-advanced", installed(false), &|a| a.advanced = true);
    let mut trouble = installed(false);
    if let Some(more) = &mut trouble.vms[0].more {
        more.problems = vec![
            Problem {
                said: "Audio is off. Without it, Safari in this VM can't play YouTube or other \
                       streaming video."
                    .into(),
                no_sound: true,
            },
            "This VM's disk is on a file system with 3.1 GB left: macOS stops where it is full."
                .into(),
        ];
        more.started = vec!["its OpenCore image now names the processor in About This Mac".into()];
    }
    add("25-vm-problem", trouble, &|a| a.advanced = true);
    add("27-vm-wide", said, &|a| {
        pictured(a);
        a.size = Size::new(1920.0, 1080.0);
    });
    add("26-vm-narrow", installing(true), &|a| {
        pictured(a);
        a.size = Size::new(780.0, 540.0);
    });
    let mut old = installed(true);
    let services = Services {
        said: "this computer's Bluetooth sharing and AirDrop services are out of date".into(),
        touches: Some(
            "During the update: Bluetooth devices of tahoe, and this computer's own, disconnect \
             for some seconds. They stay paired, and Bluetooth comes back by itself."
                .into(),
        ),
        put_off: false,
        busy: false,
    };
    old.services = Some(services.clone());
    add("28-vm-old-services", old.clone(), &pictured);
    old.services = Some(Services {
        busy: true,
        ..services.clone()
    });
    add("29-vm-updating-services", old, &pictured);

    add("30-settings", samples::settings(), &same);
    add("31-settings-all", samples::settings(), &every);
    // Audio on, with a microphone and a speaker pinned to host devices: the Microphone and Speaker
    // rows show the chosen devices.
    add("33-settings-audio", samples::settings_audio(), &every);
    add("32-settings-leaving", samples::settings(), &|a| {
        let _ = a.update(Message::Text("cpus", "3".into()));
        let _ = a.update(Message::Page(Page::Host));
    });

    add(
        "40-question",
        with(
            installed(false),
            Dialog::Question {
                title: "Delete tahoe?".into(),
                body: "Deleting the VM and its files removes ~/.local/share/reims-ctl/vms/tahoe, \
                       with its disks, for good. Keeping its files only takes it off this list."
                    .into(),
                answers: vec![
                    Answer {
                        label: "Cancel".into(),
                        grave: false,
                        cancels: true,
                    },
                    Answer {
                        label: "Delete it and its files".into(),
                        grave: true,
                        cancels: false,
                    },
                    Answer {
                        label: "Delete it, keep its files".into(),
                        grave: false,
                        cancels: false,
                    },
                ],
            },
        ),
        &same,
    );
    let shot = |name: &str, taken: &str, space: &str| Shot {
        name: name.into(),
        taken: taken.into(),
        space: space.into(),
    };
    add(
        "41-snapshots",
        with(
            installed(false),
            Dialog::Snapshots {
                vm: "tahoe".into(),
                running: false,
                rows: vec![
                    shot("before the update", "2026-12-20 18:03:11", "1.2 GB"),
                    shot("clean install", "2026-12-12 09:41:52", "310 MB"),
                ],
                left_out: Vec::new(),
            },
        ),
        &same,
    );
    let device = |name: &str, what: &str, notes: &[&str], given, here| Device {
        key: what.into(),
        name: name.into(),
        what: what.into(),
        notes: notes.iter().map(ToString::to_string).collect(),
        given,
        here,
    };
    add(
        "42-usb",
        with(
            installed(false),
            Dialog::Given {
                vm: "tahoe".into(),
                disks: false,
                intro: "This computer's USB devices. One you give tahoe is the guest's, from its next \
                        start, until the VM stops or you take it back; one not plugged in joins the \
                        guest when it is."
                    .into(),
                none: None,
                rows: vec![
                    device("Apple iPhone", "05ac:12a8", &[], true, false),
                    device("SanDisk Ultra", "0781:5581", &["holds a disk this computer uses"], false, true),
                ],
                hints: Vec::new(),
            },
        ),
        &same,
    );
    add(
        "43-downloads",
        with(
            installed(false),
            Dialog::Downloads {
                rows: vec![Download {
                    name: "macOS-Tahoe-26-online-installer.dmg".into(),
                    what: "macOS Tahoe 26 online installer".into(),
                    size: "1.1 GB".into(),
                }],
                total: "1.1 GB".into(),
            },
        ),
        &same,
    );
    add(
        "44-command",
        with(
            installed(false),
            Dialog::Text {
                title: "tahoe: the QEMU command".into(),
                text:
                    "#!/bin/sh\nexec qemu-system-x86_64 \\\n  -name tahoe \\\n  -machine q35 \\\n  \
                       -device reims-graphics-pci,xres=1920,yres=1080"
                        .into(),
                kind: TextOf::Command,
            },
        ),
        &same,
    );
    wrong.services = Some(Services {
        touches: None,
        put_off: true,
        ..services
    });
    add("50-host", wrong, &|a| a.page = Page::Host);
    let mut names = installed(false);
    names.vms[0].name = "仮想マシン テスト جهاز 🍎".into();
    names.selected = Some(names.vms[0].name.clone());
    add("60-other-scripts", names, &same);
    pages
}

/// Opens the menu of what shows `label`, by the mouse's right button at the start of it.
pub fn right_click(w: &mut Simulator<'_, Message>, label: &str) {
    use iced::mouse::{Button, Event};
    let at = match w.find(label) {
        Ok(found) => found.visible_bounds().unwrap_or(found.bounds()),
        Err(e) => panic!("{label}: {e}"),
    };
    w.point_at(iced::Point::new(at.x + 24.0, at.center_y()));
    w.simulate([
        iced::Event::Mouse(Event::ButtonPressed(Button::Right)),
        iced::Event::Mouse(Event::ButtonReleased(Button::Right)),
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use reims_ctl::desktop::{Ask, VmCommand};

    fn window(app: &App) -> Simulator<'_, Message> {
        Simulator::with_size(iced::Settings::default(), app.size, app.view())
    }

    /// Clicks the text `label` of `app`, and has the App take what that says; what it said.
    fn click(app: &mut App, label: &str) -> Vec<Message> {
        let mut w = window(app);
        if let Err(e) = w.click(label) {
            panic!("{label}: {e}");
        }
        let said: Vec<Message> = w.into_messages().collect();
        for m in said.clone() {
            let _ = app.update(m);
        }
        said
    }

    /// Every page lays out and draws, in the smallest window too.
    #[test]
    fn every_page_draws() {
        for (name, mut app) in all(Mode::Light, None) {
            for size in [app.size, Size::new(780.0, 540.0)] {
                app.size = size;
                let theme = app.theme();
                assert!(window(&app).snapshot(&theme).is_ok(), "{name}");
            }
        }
    }

    /// The three steps, from the first page to Create, which sends the form as it was filled in.
    #[test]
    fn a_person_who_only_presses_the_main_button_gets_a_vm() {
        let mut app = app(samples::create(X86_64), Mode::Dark);
        click(&mut app, "macOS Sequoia 15");
        click(&mut app, "Next");
        click(&mut app, "Next");
        let said = click(&mut app, "Create");
        assert!(matches!(said[..], [Message::Submit]), "{said:?}");
        let form = &app.filling.as_ref().unwrap().form;
        assert_eq!(form.choice("macos"), "sequoia");
        assert_eq!(form.choice("installer_kind"), "online");
        assert!(form.toggle("network"));
    }

    /// The advanced options are out of sight until they are asked for.
    #[test]
    fn every_option_is_one_switch_away() {
        let mut app = app(samples::create(X86_64), Mode::Dark);
        assert!(window(&app).find("OpenCore image").is_err());
        app.every = true;
        assert!(window(&app).find("OpenCore image").is_ok());
        assert!(window(&app).find("Kind of Mac").is_ok());
    }

    /// An offline installer installs with the network off, and back on where it is not offline.
    #[test]
    fn an_offline_installer_takes_the_network_along() {
        let mut app = app(samples::create(X86_64), Mode::Dark);
        let network = |app: &App| app.filling.as_ref().unwrap().form.toggle("network");
        let _ = app.update(Message::Choose("installer_kind", "offline".into()));
        assert!(!network(&app));
        let _ = app.update(Message::Choose("installer_kind", "online".into()));
        assert!(network(&app));
    }

    /// The right button on a VM in the list opens its menu, whose one entry makes a shortcut to it,
    /// and closes the menu; a click elsewhere and Escape close it too, and do nothing else.
    #[test]
    fn a_vms_menu_makes_a_shortcut() {
        const LABEL: &str = "Create shortcut";
        let app = app(installed(false), Mode::Dark);
        let mut w = window(&app);
        assert!(w.find(LABEL).is_err());
        right_click(&mut w, "tahoe");
        assert!(w.find(LABEL).is_ok());
        w.tap_key(iced::keyboard::key::Named::Escape);
        assert!(w.find(LABEL).is_err());
        right_click(&mut w, "tahoe");
        w.click("Start").unwrap();
        assert!(w.find(LABEL).is_err());
        right_click(&mut w, "tahoe");
        w.click(LABEL).unwrap();
        assert!(w.find(LABEL).is_err());
        let said: Vec<Message> = w.into_messages().collect();
        assert!(
            matches!(&said[..], [Message::Ask(Ask::Shortcut(vm))] if vm == "tahoe"),
            "{said:?}"
        );
    }

    /// A VM that is not made yet, or whose folder is gone, has no menu.
    #[test]
    fn a_vm_that_can_not_start_has_no_shortcut() {
        let mut board = installed(false);
        board.vms[0].look = Look::Broken;
        let app = app(board, Mode::Dark);
        let mut w = window(&app);
        right_click(&mut w, "tahoe");
        assert!(w.find("Create shortcut").is_err());
    }

    /// What is filled in stays as the board comes again, and another form replaces it.
    #[test]
    fn a_form_keeps_what_was_filled_in() {
        let board = samples::create(X86_64);
        let mut app = app(board.clone(), Mode::Dark);
        let _ = app.update(Message::Text("name", "work".into()));
        app.told(board.clone());
        assert_eq!(app.filling.as_ref().unwrap().form.text("name"), "work");
        let mut another = board;
        if let Some(Dialog::Form { id, .. }) = &mut another.dialog {
            *id += 1;
        }
        app.told(another);
        assert_eq!(app.filling.as_ref().unwrap().form.text("name"), "");
    }

    /// Going away from a form that was changed asks first; from one that was not, it does not.
    #[test]
    fn what_was_filled_in_is_not_lost_without_a_question() {
        let mut app = app(samples::settings(), Mode::Dark);
        click(&mut app, "This computer");
        assert_eq!(app.page, Page::Host);
        app.page = Page::Vm;
        let _ = app.update(Message::Text("cpus", "3".into()));
        click(&mut app, "This computer");
        assert_eq!(app.page, Page::Vm);
        // Nor does the window close while that is asked, however often it is told to.
        assert_eq!(app.update(Message::CloseAsked).units(), 0);
        assert!(app.leaving.is_some() && app.filling.is_some());
        click(&mut app, "Keep editing");
        assert!(app.leaving.is_none());
        assert_eq!(app.filling.as_ref().unwrap().form.text("cpus"), "3");
        click(&mut app, "This computer");
        click(&mut app, "Discard");
        assert_eq!(app.page, Page::Host);
    }

    /// Notices take their room from the picture: what there is to do with the VM stays in sight.
    #[test]
    fn a_picture_leaves_room_for_notices() {
        let mut board = installed(true);
        let more = board.vms[0].more.as_mut().unwrap();
        more.problems = vec![
            Problem {
                said: "Audio is off.".into(),
                no_sound: true,
            },
            "Shut this VM down before you shut this computer down.".into(),
        ];
        let mut a = app(board, Mode::Dark);
        a.picture = Some(Picture {
            vm: "tahoe".into(),
            size: (1920, 1080),
            image: image::Handle::from_rgba(1, 1, vec![0; 4]),
        });
        a.size = Size::new(1920.0, 1080.0);
        let mut w = window(&a);
        // One out of sight takes no click.
        w.click("Settings").unwrap();
        let said: Vec<Message> = w.into_messages().collect();
        assert!(
            matches!(&said[..], [Message::Ask(Ask::Vm(_, VmCommand::Edit))]),
            "{said:?}"
        );
    }

    /// Audio that is off is a press away, heard on this computer or not.
    #[test]
    fn audio_is_turned_on_from_its_notice() {
        let pages = all(Mode::Dark, None);
        let page = |n: &str| pages.iter().position(|p| p.0 == n).unwrap();
        let app = &pages[page("25-vm-problem")].1;
        for (label, on) in [
            ("Turn audio on", true),
            ("Turn it on, but keep it silent", false),
        ] {
            let mut w = window(app);
            w.click(label).unwrap();
            let said: Vec<Message> = w.into_messages().collect();
            assert!(
                matches!(&said[..], [Message::Ask(Ask::Sound { vm, heard })]
                    if vm == "tahoe" && *heard == on),
                "{said:?}"
            );
        }
    }

    /// The screen of a VM that runs is watched while its page shows, at the size it has there.
    #[test]
    fn the_screen_is_watched_while_it_shows() {
        let mut a = app(installed(true), Mode::Dark);
        let _ = a.update(Message::Scaled(2.0));
        let small = a.sight.clone().unwrap();
        assert_eq!(small.vm, "tahoe");
        let _ = a.update(Message::Resized(Size::new(1920.0, 1080.0)));
        let large = a.sight.clone().unwrap();
        assert!(large.most.0 > small.most.0 && large.most.1 > small.most.1);
        let _ = a.update(Message::Page(Page::Host));
        assert!(a.sight.is_none());
        let _ = a.update(Message::Page(Page::Vm));
        assert!(a.sight.is_some());
        let _ = a.update(Message::Focused(false));
        let _ = a.update(Message::Minimized(Some(true)));
        assert!(a.sight.is_none());
        let _ = a.update(Message::Focused(true));
        assert!(a.sight.is_some());
        a.told(installed(false));
        let _ = a.update(Message::Entered);
        assert!(a.sight.is_none());
    }

    /// A VM whose folder is gone has the way off the list in sight.
    #[test]
    fn a_missing_vm_can_be_taken_off_the_list() {
        let mut board = samples::vm();
        let card = &mut board.vms[0];
        (card.look, card.word) = (Look::Broken, "missing".into());
        card.menu = vec![(VmCommand::Delete, "Take off the list…".into())];
        let mut app = app(board, Mode::Dark);
        let said = click(&mut app, "Take off the list…");
        assert!(
            matches!(&said[..], [Message::Ask(Ask::Vm(n, VmCommand::Delete))] if n == "tahoe"),
            "{said:?}"
        );
    }

    /// A question takes the clicks: none reaches the page behind it.
    #[test]
    fn a_question_lies_over_the_page() {
        let pages = all(Mode::Dark, None);
        let app = &pages.iter().find(|p| p.0 == "40-question").unwrap().1;
        let mut w = window(app);
        assert!(w.find("Delete it and its files").is_ok());
        assert!(w.find("New VM").is_err());
        w.click("Cancel").unwrap();
        let said: Vec<Message> = w.into_messages().collect();
        assert!(
            matches!(said[..], [Message::Ask(Ask::Answer(_, 0))]),
            "{said:?}"
        );
    }

    #[test]
    fn numbers_step_to_whole_ones() {
        use crate::app::nudged;
        assert_eq!(nudged("8 GB", 1), "9 GB");
        assert_eq!(nudged("100 GB", 16), "112 GB");
        assert_eq!(nudged("128 GB", -16), "112 GB");
        assert_eq!(nudged("1", -1), "1");
        assert_eq!(nudged("half", 1), "half");
    }
}
