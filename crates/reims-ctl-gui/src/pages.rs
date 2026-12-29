//! Each page of the window with something to show, for the tests and the pictures (src/bin/shots.rs):
//! reims-ctl's own forms and VM, of a computer that is not this one, and what the rest needs.

use crate::app::{App, Filling, Message, Page, Picture, Step};
use iced::Size;
use iced::theme::Mode;
use iced::widget::image;
use iced_test::simulator::Simulator;
use reims_ctl::desktop::{
    Answer, Board, Check, Device, Dialog, Download, Look, Os, Problem, Services, Shot, TextOf,
    Tone, Words, samples,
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
    samples::checks(Os::Linux, &samples::doctor(&[]))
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
        vm.menu.retain(|(c, _)| *c != C::Start);
        vm.menu.insert(0, (C::Stop, "Stop VM".into()));
        vm.blocked = [C::UpdateOpencore, C::Delete]
            .map(|c| (c, "tahoe is running. Stop it first.".into()))
            .to_vec();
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
    wrong.checks = Some(samples::checks(
        Os::Linux,
        &samples::doctor(&[
            "FAIL kernel: this host runs Linux 6.12, and a VM on reims-vgpu's GPU needs Linux 7.2 \
             or later: before 7.2 a udmabuf over large pages is malformed, and an AMD GPU is bound \
             to the wrong pages of the guest's memory. Install a newer kernel, then start the VM \
             again. Debian 13 has one in its backports: add trixie-backports to apt's sources \
             (https://backports.debian.org/Instructions/), then sudo apt install -t \
             trixie-backports linux-image-amd64, and restart",
            "FAIL /dev/kvm: Permission denied (os error 13): add yourself to the kvm group (sudo \
             usermod -aG kvm $USER) and log in again",
            "FAIL /dev/udmabuf: You can't open /dev/udmabuf (Permission denied (os error 13)): the \
             guest's memory reaches the GPU through it, and without it the guest can crash at \
             higher resolutions, at 4K even at its desktop. Add yourself to the kvm group that \
             owns it (sudo usermod -aG kvm $USER) and log in again",
        ]),
    ));
    add("03-welcome-problem", wrong.clone(), &same);
    let mut windows = empty.clone();
    windows.checks = Some(samples::checks(
        Os::Windows,
        &[
            "ok   host: Windows on x86-64, runs q35-x86_64 and vmapple-arm64 VMs",
            "FAIL hypervisor platform: the Windows Hypervisor Platform, which x86-64 VMs run on, \
             is off: turn it on in Windows Features (optionalfeatures), then restart Windows. If \
             you have just turned it on, it works after the restart",
        ],
    ));
    add("04-welcome-windows", windows, &same);
    let mac = |line: &str| Some(samples::checks(Os::Mac, &[line]));
    let mut lacks = empty.clone();
    lacks.checks = mac(
        "FAIL vulkan: no libvulkan_kosmickrisp.dylib beside QEMU: run brew install mesa \
         vulkan-loader (VMs run on mesa's KosmicKrisp Vulkan driver, which needs macOS 26 or later)",
    );
    add("05-welcome-mac-packages", lacks.clone(), &same);
    lacks.checks = mac(
        "FAIL vulkan: no libvulkan_kosmickrisp.dylib beside QEMU: install Homebrew \
         (https://brew.sh), then run brew install mesa vulkan-loader (VMs run on mesa's \
         KosmicKrisp Vulkan driver, which needs macOS 26 or later)",
    );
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
    // What a source of one's own needs, and what an emptied field says.
    let small = |a: &mut App| a.size = Size::new(780.0, 540.0);
    let from = |source: &'static str| {
        move |a: &mut App| {
            let _ = a.update(Message::Choose("source", source.into()));
        }
    };
    let new = samples::create;
    add("18-create-own-installer", new(X86_64), &from("installer"));
    add("18-create-own-disk", new(X86_64), &from("disk"));
    add("18-create-own-disk-narrow", new(X86_64), &|a| {
        small(a);
        from("disk")(a);
    });
    add("18-create-own-ipsw", new("vmapple-arm64"), &from("path"));
    add("18-create-own-vm", new("vmapple-arm64"), &from("vm"));
    let emptied = |a: &mut App| {
        step(Step::Size)(a);
        for key in ["cores", "disk_size"] {
            let _ = a.update(Message::Text(key, String::new()));
        }
    };
    add("19-create-size-emptied", new(X86_64), &emptied);
    add("19-create-size-emptied-narrow", new(X86_64), &|a| {
        small(a);
        emptied(a);
    });
    add("19-create-size-narrow-more", new(X86_64), &|a| {
        every(a);
        a.size.width = 780.0;
        step(Step::Size)(a);
    });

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
    // In a window that shows it to its end.
    add("24-vm-advanced-whole", installed(false), &|a| {
        a.advanced = true;
        a.size.height = 1560.0;
    });
    let mut trouble = installed(false);
    if let Some(more) = &mut trouble.vms[0].more {
        more.looked = true;
        more.problems = vec![
            Problem {
                said: "Audio is off, so Safari in this VM can't play streaming video, such as \
                       YouTube."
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
        said: "Bluetooth sharing and AirDrop services are out of date".into(),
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

    let mut starts = installed(false);
    let card = &mut starts.vms[0];
    (card.look, card.starting) = (Look::Busy, true);
    card.word = "starting".into();
    card.menu[0] = (reims_ctl::desktop::VmCommand::Stop, "Stop VM".into());
    add("38-vm-starting", starts.clone(), &same);
    let asks = Dialog::Question {
        title: "Power off tahoe?".into(),
        body: "macOS isn't up yet, so it can't shut down. What the guest has not written to its \
               disk is lost."
            .into(),
        more: String::new(),
        answers: vec![
            Answer {
                label: "Cancel".into(),
                grave: false,
                cancels: true,
            },
            Answer {
                label: "Power off".into(),
                grave: true,
                cancels: false,
            },
        ],
    };
    add("39-vm-starting-question", with(starts, asks), &same);

    add("34-vm-menu", installed(false), &|a| {
        right_click(a, "tahoe");
    });
    let running = installed(true);
    add("35-vm-menu-running", running, &|a| {
        pictured(a);
        right_click(a, "tahoe");
    });

    let mut suspended = installed(false);
    let card = &mut suspended.vms[0];
    (card.look, card.word) = (Look::Suspended, "suspended".into());
    if let Some(more) = &mut card.more {
        more.state = "suspended since 09:14".into();
        more.about = "Resume VM brings it back where it was.".into();
        let warn = "Resume it before you update this computer's graphics driver or its system, or \
                    its unsaved work is lost.";
        more.warn = Some(warn.into());
    }
    let why =
        "tahoe is suspended, and its settings can't change until it is back. Resume it first.";
    use reims_ctl::desktop::VmCommand as C;
    card.blocked = [C::Edit, C::Usb, C::Disks, C::ToggleLogs, C::UpdateOpencore]
        .map(|c| (c, why.to_string()))
        .to_vec();
    for c in [C::Suspend, C::PowerOff] {
        card.blocked.push((c, "tahoe is suspended.".into()));
    }
    add("36-vm-suspended", suspended.clone(), &|a| a.advanced = true);
    add("37-vm-menu-suspended", suspended, &|a| {
        right_click(a, "tahoe");
    });

    add("30-settings", samples::settings(), &same);
    add("31-settings-all", samples::settings(), &every);
    // Audio on, with a microphone and a speaker pinned to host devices: the Microphone and Speaker
    // rows show the chosen devices.
    add("33-settings-audio", samples::settings_audio(), &every);
    add("32-settings-leaving", samples::settings(), &|a| {
        let _ = a.update(Message::Text("cores", "3".into()));
        let _ = a.update(Message::Page(Page::Host));
    });

    add(
        "40-question",
        with(
            installed(false),
            Dialog::Question {
                title: "Delete tahoe?".into(),
                body: "Deleting its files removes ~/.local/share/reims-ctl/vms/tahoe, with its \
                       disks, for good."
                    .into(),
                more: "Keeping its files only takes it off this list. A disk used in place, \
                       outside that directory, stays either way."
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
    let snapshots = |running: bool, wait: Option<&str>| {
        with(
            installed(running),
            Dialog::Snapshots {
                vm: "tahoe".into(),
                wait: wait.map(String::from),
                rows: vec![
                    shot("before the update", "2026-12-20 18:03:11", "1.2 GB"),
                    shot("clean install", "2026-12-12 09:41:52", "310 MB"),
                ],
                left_out: Vec::new(),
            },
        )
    };
    add("41-snapshots", snapshots(false, None), &same);
    let runs = "tahoe is running. Stop it to take a snapshot, or to go back to one.";
    add("45-snapshots-running", snapshots(true, Some(runs)), &same);
    let device = |name: &str, what: &str, note: &str, given, why: Option<Words>| Device {
        key: what.into(),
        name: name.into(),
        what: what.into(),
        notes: vec![note.into()],
        given,
        here: true,
        why_not: why,
    };
    let used = Words::new(
        "In use by this computer. Eject it first.",
        "The disk on it is mounted at /run/media/ada/PHOTOS.",
    );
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
                    device("Apple iPhone", "05ac:12a8", "PTP/MTP", true, None),
                    device("SanDisk Ultra", "0781:5581", "storage", false, Some(used)),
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
                rows: vec![
                    Download {
                        name: "macOS-Tahoe-26-online-installer.dmg".into(),
                        what: "macOS Tahoe 26 online installer".into(),
                        known: true,
                        size: "1.1 GB".into(),
                        in_use: None,
                    },
                    Download {
                        name: "macOS-Sequoia-15-online-installer.dmg".into(),
                        what: "macOS Sequoia 15 online installer".into(),
                        known: true,
                        size: "1 GB".into(),
                        in_use: Some("sequoia boots from it: take it out first".into()),
                    },
                ],
                total: "2.1 GB".into(),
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
    add("50-host", wrong.clone(), &|a| a.page = Page::Host);
    wrong.services = None;
    wrong.checks = Some(checks());
    wrong.no_update = Some(
        "reims-ctl and its QEMU are packages of this system: run sudo pacman -Syu to update them"
            .into(),
    );
    add("51-host-packaged", wrong, &|a| a.page = Page::Host);
    let mut names = installed(false);
    names.vms[0].name = "仮想マシン テスト جهاز 🍎".into();
    names.selected = Some(names.vms[0].name.clone());
    add("60-other-scripts", names, &same);
    pages
}

/// Clicks what shows `label` with the mouse's right button, at the start of it, and has the App
/// take what that says; what it said.
pub fn right_click(app: &mut App, label: &str) -> Vec<Message> {
    use iced::mouse::{Button, Event};
    let mut w: Simulator<'_, _> =
        Simulator::with_size(iced::Settings::default(), app.size, app.view());
    let at = match w.find(label) {
        Ok(found) => found.visible_bounds().unwrap_or(found.bounds()),
        Err(e) => panic!("{label}: {e}"),
    };
    w.point_at(iced::Point::new(at.x + 24.0, at.center_y()));
    w.simulate([
        iced::Event::Mouse(Event::ButtonPressed(Button::Right)),
        iced::Event::Mouse(Event::ButtonReleased(Button::Right)),
    ]);
    let said: Vec<Message> = w.into_messages().collect();
    for m in said.clone() {
        let _ = app.update(m);
    }
    said
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::popup::Did;
    use crate::tip;
    use crate::view;
    use iced::advanced::widget::{Id, Operation};
    use iced::{Point, Rectangle};
    use reims_ctl::desktop::{Ask, MOST, VmCommand, commands};
    use std::any::Any;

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

    /// A name that a VM has is refused where it is typed, with why, and nothing goes on from there
    /// until it is another; what the session refuses of a name that was taken since is said at the
    /// last step.
    #[test]
    fn a_name_in_use_is_refused_where_it_is_typed() {
        let mut app = app(samples::create(X86_64), Mode::Dark);
        click(&mut app, "Next");
        let _ = app.update(Message::Text("name", "tahoe".into()));
        let said = "There is a VM named tahoe already. Try tahoe-2.";
        assert!(window(&app).find(said).is_ok());
        assert!(click(&mut app, "Next").is_empty());
        assert_eq!(app.filling.as_ref().unwrap().step, Step::Size);
        let _ = app.update(Message::Text("name", "tahoe-2".into()));
        assert!(window(&app).find(said).is_err());
        click(&mut app, "Next");
        assert_eq!(app.filling.as_ref().unwrap().step, Step::Check);
        click(&mut app, "Back");
        // The VM came meanwhile: the session's form knows it, and the window's then too.
        let mut board = samples::create(X86_64);
        let Some(Dialog::Form { id, form, .. }) = &mut board.dialog else {
            panic!("no form");
        };
        *id = app.filling.as_ref().unwrap().id;
        form.set_taken(vec![reims_ctl::desktop::Taken {
            name: "tahoe-2".into(),
            why: "It is there now.".into(),
            folder: false,
        }]);
        app.told(board);
        assert!(window(&app).find("It is there now. Try tahoe-2-2.").is_ok());
        assert!(click(&mut app, "Next").is_empty());
    }

    /// What Create or Save would refuse is said beside its field, among the options that are out of
    /// sight too, and neither goes on until it is mended.
    #[test]
    fn a_wrong_value_is_said_where_it_is_typed() {
        let mut new = app(samples::create(X86_64), Mode::Dark);
        let _ = new.update(Message::Choose("source", "disk".into()));
        assert!(click(&mut new, "Next").is_empty());
        let _ = new.update(Message::Choose("source", "download".into()));
        click(&mut new, "Next");
        assert!(window(&new).find("SSH port").is_err());
        let _ = new.update(Message::Text("ssh_port", "ssh".into()));
        assert!(window(&new).find("SSH port").is_ok());
        assert!(click(&mut new, "Next").is_empty());

        let mut set = app(samples::settings(), Mode::Dark);
        let _ = set.update(Message::Text("cores", "many".into()));
        assert!(
            window(&set)
                .find("Give a number of cores, from 1 to 256.")
                .is_ok()
        );
        assert!(click(&mut set, "Save").is_empty());
        let _ = set.update(Message::Text("cores", "4".into()));
        let _ = set.update(Message::Text("stop_timeout", "soon".into()));
        assert!(window(&set).find("Shutdown timeout").is_ok());
        assert!(click(&mut set, "Save").is_empty());
        let _ = set.update(Message::Text("stop_timeout", "60".into()));
        assert!(matches!(click(&mut set, "Save")[..], [Message::Submit]));
    }

    /// What would be refused for what is known already is grey, with why beside it.
    #[test]
    fn what_would_be_refused_is_grey_and_says_why() {
        let pages = all(Mode::Dark, None);
        let page = |n: &str| &pages.iter().find(|p| p.0 == n).unwrap().1;
        let said = |page: &App, label: &str| {
            let mut w = window(page);
            w.click(label).unwrap();
            w.into_messages().count()
        };
        // The one device the VM can be given is the computer's own.
        let usb = page("42-usb");
        assert_eq!(said(usb, "Take back"), 1);
        assert_eq!(said(usb, "Give to the VM"), 0);
        let Some(Dialog::Given { rows, .. }) = usb.board.as_ref().unwrap().dialog.clone() else {
            panic!("no list");
        };
        assert!(
            window(usb)
                .find(rows[1].why_not.clone().unwrap().said.as_str())
                .is_ok()
        );
        let shots = page("45-snapshots-running");
        assert_eq!(said(shots, "Take a snapshot"), 0);
        assert_eq!(said(shots, "Go back to it"), 0);
        assert_eq!(said(shots, "Rename"), 1);
        // Each says why itself.
        let behind =
            |page: &App| -> Vec<String> { texts(page).behind.into_iter().map(|t| t.1).collect() };
        assert!(
            behind(shots)
                .iter()
                .any(|t| t.starts_with("tahoe is running."))
        );
        let suspended = page("36-vm-suspended");
        let why = "tahoe is suspended, and its settings can't change until it is back.";
        assert!(behind(suspended).iter().any(|t| t.starts_with(why)));
        assert!(window(suspended).find(why).is_err());
        assert_eq!(said(suspended, "Settings"), 0);
        assert_eq!(said(suspended, "Snapshots"), 1);
        let update = page("51-host-packaged");
        assert_eq!(said(update, "Update reims-ctl"), 0);
        assert_eq!(said(update, "Copy"), 1);
    }

    /// What a page holds: each text and the words of each tip, with its place.
    #[derive(Default)]
    struct Texts {
        shown: Vec<(Rectangle, String)>,
        behind: Vec<(Rectangle, String)>,
    }

    impl Operation for Texts {
        fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
            operate(self);
        }

        fn text(&mut self, _: Option<&Id>, bounds: Rectangle, text: &str) {
            self.shown.push((bounds, text.into()));
        }

        fn custom(&mut self, _: Option<&Id>, bounds: Rectangle, state: &mut dyn Any) {
            if let Some(tip) = state.downcast_ref::<tip::State>() {
                self.behind.push((bounds, tip.said().into()));
            }
        }
    }

    fn texts(app: &App) -> Texts {
        let mut renderer = iced::Renderer::new(crate::theme::SANS, 16.0.into());
        let cache = iced_test::runtime::user_interface::Cache::default();
        let mut ui = iced_test::runtime::UserInterface::<_, iced::Theme, _>::build(
            app.view(),
            app.size,
            cache,
            &mut renderer,
        );
        let mut found = Texts::default();
        ui.operate(&renderer, &mut found);
        found
    }

    /// The texts of a page that may take more than a line at the window's usual size, by how each
    /// begins: what is wrong and what to do about it, what would be lost, and how to install macOS.
    /// Everything else that explains goes behind a "?" ([`tip`]).
    const LONG: &[&str] = &[
        // The welcome's title, which is large.
        "Run macOS on this computer",
        "This computer has Linux ",
        "This account may not use KVM",
        "macOS can crash at high resolutions",
        "Windows Hypervisor Platform is off",
        "VMs need Mesa and the Vulkan loader",
        "sudo apt install",
        "What the guest has not written",
        "macOS isn't up yet",
        "Deleting its files removes ",
        "Resume it before you update this computer's",
        "Choose Reinstall macOS",
        // Values: a command, and a path.
        "sudo ",
        "/",
    ];

    /// Help on a page has one line at the most, so no paragraph grows on one again.
    #[test]
    fn no_page_explains_itself_in_a_paragraph() {
        // Of the size that explains, one line is 19 pixels high, and of the text's own 21.
        let two = 34.0;
        for (name, app) in all(Mode::Dark, None) {
            for (at, said) in texts(&app).shown {
                let high = at.height;
                let heading = !said.contains(". ") && !said.ends_with('.');
                let may = LONG.iter().any(|l| said.starts_with(l));
                let narrow = app.size.width < crate::app::WINDOW.width;
                assert!(high < two || heading || may || narrow, "{name}: {said}");
            }
        }
    }

    /// The sizes a page is looked at: the smallest a window has, its usual one, and a large one.
    const SIZES: [Size; 3] = [
        Size::new(780.0, 540.0),
        crate::app::WINDOW,
        Size::new(1920.0, 1080.0),
    ];

    /// Has each text that both `one` and `other` show at the same place in both, at each of
    /// [`SIZES`]; they are two states of a page, and `all` of them are in both.
    fn stays(what: &str, one: &mut App, other: &mut App, all: &[&str]) {
        for size in SIZES {
            (one.size, other.size) = (size, size);
            let (was, is) = (texts(one).shown, texts(other).shown);
            // One that is there twice is told apart by nothing.
            let the = |all: &[(Rectangle, String)], said: &str| {
                let mut found = all.iter().filter(|t| t.1 == said);
                found.next().filter(|_| found.next().is_none()).map(|t| t.0)
            };
            for said in all {
                assert!(the(&was, said).is_some(), "{what}: no {said}: {was:?}");
                assert!(the(&is, said).is_some(), "{what}: no {said}: {is:?}");
            }
            // A "?" stands after its label, which can say more or less.
            for (_, said) in was.iter().filter(|t| t.1 != "?") {
                if let (Some(a), Some(b)) = (the(&was, said), the(&is, said)) {
                    let moved = (a.x - b.x).abs().max((a.y - b.y).abs());
                    assert!(
                        moved < 0.5,
                        "{what}: {said:?} moves at {size:?}: {a:?} {b:?}"
                    );
                }
            }
        }
    }

    /// What a VM's page has is in one place, whatever the VM does and whatever is wrong with it,
    /// and what opens below it moves nothing above.
    #[test]
    fn nothing_moves_on_a_vms_page() {
        const HAS: &[&str] = &["Suspend", "Settings", "USB devices", "Advanced"];
        const OPEN: &[&str] = &["Host disks", "QEMU command", "Logs", "Power off", "Delete…"];
        let pages = all(Mode::Dark, None);
        let board = |n: &str| {
            let page = &pages.iter().find(|p| p.0 == n).unwrap().1;
            (page.board.clone().unwrap(), page.picture.clone())
        };
        let of = |n: &str, advanced: bool| {
            let (board, picture) = board(n);
            let mut app = app(board, Mode::Dark);
            (app.picture, app.advanced) = (picture, advanced);
            app
        };
        let states = [
            "23-vm-running",
            "25-vm-problem",
            "28-vm-old-services",
            "29-vm-updating-services",
            "36-vm-suspended",
            "38-vm-starting",
        ];
        for n in states {
            stays(n, &mut of("22-vm-off", false), &mut of(n, false), HAS);
            stays(n, &mut of("22-vm-off", true), &mut of(n, true), OPEN);
            stays(n, &mut of(n, false), &mut of(n, true), HAS);
        }
        let steps = [
            "Install macOS",
            "macOS is installed",
            "Settings",
            "Advanced",
        ];
        let (mut off, mut on) = (of("20-vm-to-install", false), of("21-vm-installing", false));
        stays("the install", &mut off, &mut on, &steps);
    }

    /// Nor on a form, as its other options open, as something typed there is wrong, and as it is
    /// refused.
    #[test]
    fn nothing_moves_on_a_form() {
        let of = |board: Board, step: Step, every: bool, typed: &[(&'static str, &str)]| {
            let mut app = app(board, Mode::Dark);
            app.every = every;
            let _ = app.update(Message::Step(step));
            for (key, text) in typed {
                let _ = app.update(Message::Text(key, (*text).into()));
            }
            app
        };
        let new = || samples::create(X86_64);
        let macos = [
            "macOS from",
            "macOS Tahoe 26",
            "macOS Big Sur 11",
            "More options (all optional)",
            "Next",
        ];
        let (a, b) = (&[][..], &[][..]);
        stays(
            "step 1",
            &mut of(new(), Step::Macos, false, a),
            &mut of(new(), Step::Macos, true, b),
            &macos,
        );
        let size = [
            "Name",
            "CPU cores",
            "Memory",
            "Disk size",
            "More options (all optional)",
            "Next",
        ];
        let more = ["Graphics", "Resolution", "Wireless", "SSH port"];
        let bad = [
            ("name", "my vm"),
            ("cores", "many"),
            ("memory", "?"),
            ("disk_size", ""),
        ];
        let worse = [("ssh_port", "ssh"), ("resolution", "wide"), ("dir", "here")];
        for every in [false, true] {
            let was = &mut of(new(), Step::Size, every, a);
            stays("step 2", was, &mut of(new(), Step::Size, true, a), &size);
            stays("wrong", was, &mut of(new(), Step::Size, every, &bad), &size);
        }
        stays(
            "wrong options",
            &mut of(new(), Step::Size, true, a),
            &mut of(new(), Step::Size, true, &worse),
            &more,
        );
        let mut refused = new();
        if let Some(Dialog::Form { error, .. }) = &mut refused.dialog {
            *error = Some("a VM named tahoe already exists".into());
        }
        stays(
            "refused",
            &mut of(new(), Step::Check, false, a),
            &mut of(refused, Step::Check, false, a),
            &["Memory", "Disk size", "Create"],
        );

        let set = samples::settings;
        let main = ["CPU cores", "Memory", "Displays", "Webcam", "All settings"];
        let was = &mut of(set(), Step::Macos, false, a);
        stays("settings", was, &mut of(set(), Step::Macos, true, a), &main);
        let bad = [("cores", "many"), ("memory", "?"), ("resolution", "wide")];
        stays(
            "wrong settings",
            was,
            &mut of(set(), Step::Macos, false, &bad),
            &main,
        );
        let audio = samples::settings_audio();
        stays("devices", was, &mut of(audio, Step::Macos, false, a), &main);
        let mut runs = set();
        runs.vms[0].running = true;
        stays(
            "while it runs",
            was,
            &mut of(runs.clone(), Step::Macos, false, a),
            &main,
        );
        if let Some(Dialog::Form { busy, error, .. }) = &mut runs.dialog {
            (*busy, *error) = (Some("saving".into()), Some("there is no room".into()));
        }
        stays("saving", was, &mut of(runs, Step::Macos, false, a), &main);
    }

    /// Nor in a list, as what is in it can't be used now, nor as this computer is checked.
    #[test]
    fn nothing_moves_in_a_list() {
        let pages = all(Mode::Dark, None);
        let of = |n: &str, change: &dyn Fn(&mut Board)| {
            let page = &pages.iter().find(|p| p.0 == n).unwrap().1;
            let mut board = page.board.clone().unwrap();
            change(&mut board);
            let mut app = app(board, Mode::Dark);
            app.page = page.page;
            app
        };
        let same = &|_: &mut Board| {};
        stays(
            "snapshots",
            &mut of("41-snapshots", same),
            &mut of("45-snapshots-running", same),
            &[
                "Take a snapshot",
                "before the update",
                "clean install",
                "Done",
            ],
        );
        stays(
            "devices",
            &mut of("42-usb", same),
            &mut of("42-usb", &|b| {
                if let Some(Dialog::Given { rows, .. }) = &mut b.dialog {
                    let why = rows[1].why_not.clone();
                    rows[0].why_not = why;
                }
            }),
            &[
                "Apple iPhone",
                "SanDisk Ultra",
                "Take back",
                "Give to the VM",
            ],
        );
        let used = |b: &mut Board| {
            if let Some(Dialog::Downloads { rows, .. }) = &mut b.dialog {
                rows[0].in_use = rows[1].in_use.take();
            }
        };
        stays(
            "downloads",
            &mut of("43-downloads", same),
            &mut of("43-downloads", &used),
            &["macOS Tahoe 26 online installer", "2.1 GB in all"],
        );
        stays(
            "checked again",
            &mut of("50-host", same),
            &mut of("50-host", &|b| b.checking = true),
            &["Update reims-ctl", "Processor", "QEMU"],
        );
        stays(
            "updated by the system",
            &mut of("51-host-packaged", same),
            &mut of("51-host-packaged", &|b| b.no_update = None),
            &["Update reims-ctl", "Processor", "USB devices"],
        );
        for n in ["02-welcome", "03-welcome-problem"] {
            stays(
                n,
                &mut of("01-welcome-checking", same),
                &mut of(n, same),
                &["Run macOS on this computer", "Create your first VM"],
            );
        }
    }

    /// What is behind a "?" is short, and is not on the page too.
    #[test]
    fn what_a_page_does_not_say_is_short() {
        let mut most = 0;
        for (name, app) in all(Mode::Dark, None) {
            let found = texts(&app);
            most = most.max(found.behind.len());
            for (_, tip) in &found.behind {
                let words = tip.split_whitespace().count();
                assert!((1..=MOST).contains(&words), "{name}: {words}: {tip}");
                // All of a name or a value that is cut off is no sentence.
                let cut = found.shown.iter().any(|(_, shown)| {
                    (shown.split_once('…')).is_some_and(|(start, _)| tip.starts_with(start))
                });
                assert!(tip.ends_with('.') || cut, "{name}: {tip}");
            }
        }
        assert!(most > 10, "{most}");
    }

    /// A command is in its box, which copies it, and in no sentence beside that.
    #[test]
    fn a_command_is_said_once() {
        for (name, app) in all(Mode::Dark, None) {
            let found = texts(&app);
            for (_, said) in &found.shown {
                let within = commands(said).into_iter().find(|c| c != said);
                assert_eq!(within, None, "{name}: {said}");
            }
        }
    }

    /// Where the tip that begins with `said` is on the page of `app`.
    fn at(app: &App, said: &str) -> Point {
        let behind = texts(app).behind;
        let found = behind.iter().find(|(_, tip)| tip.starts_with(said));
        found
            .unwrap_or_else(|| panic!("{said}: {behind:?}"))
            .0
            .center()
    }

    fn frame(after: std::time::Duration) -> iced::Event {
        let now = iced::time::Instant::now() + after;
        iced::Event::Window(iced::window::Event::RedrawRequested(now))
    }

    /// A "?" opens once the pointer rests on it, and closes as that goes; a click keeps it open
    /// until the next one, or Escape, which leaves the page as it is.
    #[test]
    fn a_question_mark_says_more() {
        use iced::keyboard::key::Named;
        use iced_test::simulator::{click, press_key};
        let mut app = app(samples::create(X86_64), Mode::Dark);
        click_next(&mut app);
        let disk = "The most the new disk can grow to";
        let mark = at(&app, disk);
        let whole = {
            let behind = texts(&app).behind;
            behind
                .into_iter()
                .find(|t| t.1.starts_with(disk))
                .unwrap()
                .1
        };
        let mut w = window(&app);
        let open = |w: &mut Simulator<'_, Message>| w.find(whole.as_str()).is_ok();
        let moved = |p| iced::Event::Mouse(iced::mouse::Event::CursorMoved { position: p });
        let away = Point::new(5.0, 5.0);
        w.point_at(mark);
        w.simulate([moved(mark), frame(std::time::Duration::ZERO)]);
        assert!(!open(&mut w));
        w.simulate([frame(tip::REST)]);
        assert!(open(&mut w));
        w.point_at(away);
        w.simulate([moved(away)]);
        assert!(!open(&mut w));

        for closes in [
            click().collect::<Vec<_>>(),
            vec![press_key(Named::Escape, None)],
        ] {
            w.point_at(mark);
            w.simulate(click());
            assert!(open(&mut w));
            w.point_at(away);
            w.simulate([moved(away), frame(tip::REST)]);
            assert!(open(&mut w));
            let status = w.simulate(closes);
            assert!(!open(&mut w));
            // Escape is taken, so the page does not close with it.
            if status.len() == 1 {
                assert_eq!(status, [iced::event::Status::Captured]);
            }
        }
        assert_eq!(w.into_messages().count(), 0);
    }

    /// What the window has no room for comes up whole where the pointer rests on it, and is in
    /// nobody's way: a click there is for what it is on.
    #[test]
    fn what_is_cut_off_is_whole_under_the_pointer() {
        let mut board = samples::vm();
        let name = "the-computer-with-the-longest-name-of-all";
        board.selected = Some(name.into());
        board.vms[0].name = name.into();
        let mut app = app(board, Mode::Dark);
        app.size = iced::Size::new(780.0, 540.0);
        let behind = texts(&app).behind;
        let cut: Vec<_> = behind.iter().filter(|b| b.1.starts_with(name)).collect();
        let [card, title, _] = &cut[..] else {
            panic!("{cut:?}")
        };
        for (place, said) in [card, title] {
            let mut w = window(&app);
            w.point_at(place.center());
            let moved = iced::mouse::Event::CursorMoved {
                position: place.center(),
            };
            w.simulate([iced::Event::Mouse(moved), frame(std::time::Duration::ZERO)]);
            w.simulate([frame(tip::REST)]);
            assert!(w.find(said.as_str()).is_ok(), "{said}");
        }
        let mut w = window(&app);
        w.point_at(card.0.center());
        w.simulate(iced_test::simulator::click());
        let said: Vec<_> = w.into_messages().collect();
        assert!(
            matches!(&said[..], [Message::Select(n)] if n == name),
            "{said:?}"
        );
    }

    /// The list of snapshots stays in its place under the question of a new one's name, which has
    /// the keyboard as it opens: a name is typed, Enter takes the snapshot, and one Escape cancels.
    #[test]
    fn a_snapshots_name_is_asked_over_the_list() {
        use iced::advanced::widget::operation::focusable;
        use iced::keyboard::{Event as Press, Key, Location, Modifiers, key};
        let [list, form] = samples::snapshots();
        let mut app = app(list.clone(), Mode::Dark);
        let open = |app: &App| app.open_page(app.board.as_ref().unwrap()).cloned();
        assert_eq!(open(&app), list.dialog);
        let told = |b: &Board| {
            let b = Box::new(b.clone());
            Message::Told(reims_ctl::desktop::Update::Board(b))
        };
        assert!(app.update(told(&form)).units() > 0, "it has the keyboard");
        assert_eq!(open(&app), list.dialog);
        assert_eq!(app.update(told(&form)).units(), 0, "as it opens alone");

        let mut renderer = iced::Renderer::new(crate::theme::SANS, 16.0.into());
        let cache = iced_test::runtime::user_interface::Cache::default();
        let mut ui = iced_test::runtime::UserInterface::<_, iced::Theme, _>::build(
            app.view(),
            app.size,
            cache,
            &mut renderer,
        );
        let mut focus = focusable::focus::<()>(crate::app::SNAPSHOT_NAME.into());
        ui.operate(&renderer, &mut focus);
        let press = |key: Key, text: Option<&str>| {
            iced::Event::Keyboard(Press::KeyPressed {
                modified_key: key.clone(),
                key,
                physical_key: key::Physical::Unidentified(key::NativeCode::Unidentified),
                location: Location::Standard,
                modifiers: Modifiers::default(),
                text: text.map(Into::into),
                repeat: false,
            })
        };
        let mut said = Vec::new();
        let _ = ui.update(
            &[
                press(Key::Character("a".into()), Some("a")),
                press(Key::Named(key::Named::Enter), None),
                press(Key::Named(key::Named::Escape), None),
            ],
            iced::mouse::Cursor::Unavailable,
            &mut renderer,
            &mut iced::advanced::clipboard::Null,
            &mut said,
        );
        assert!(
            matches!(
                &said[..],
                [Message::Text("name", a), Message::Submit, Message::Ask(Ask::Close)] if a == "a"
            ),
            "{said:?}"
        );
        drop(ui);

        // Another page has nothing of it.
        app.told(samples::vm());
        assert_eq!(open(&app), None);
    }

    fn click_next(app: &mut App) {
        assert!(!click(app, "Next").is_empty());
    }

    /// Tab goes to a "?" and to a grey button, and opens what each says; the next Tab closes it.
    #[test]
    fn the_keyboard_opens_what_a_page_does_not_say() {
        use iced::advanced::widget::operation::focusable;
        let pages = all(Mode::Dark, None);
        let page = |n: &str| &pages.iter().find(|p| p.0 == n).unwrap().1;
        let suspended = page("36-vm-suspended");
        let mut renderer = iced::Renderer::new(crate::theme::SANS, 16.0.into());
        let cache = iced_test::runtime::user_interface::Cache::default();
        let mut ui = iced_test::runtime::UserInterface::<_, iced::Theme, _>::build(
            suspended.view(),
            suspended.size,
            cache,
            &mut renderer,
        );
        let mut seen = Vec::new();
        for _ in 0..30 {
            let mut next: Box<dyn Operation<()>> = Box::new(focusable::focus_next::<()>());
            while let Some(mut o) = Some(next) {
                ui.operate(&renderer, o.as_mut());
                match o.finish() {
                    iced::advanced::widget::operation::Outcome::Chain(more) => next = more,
                    _ => break,
                }
            }
            let mut out = Vec::new();
            let _ = ui.update(
                &[frame(std::time::Duration::ZERO)],
                iced::mouse::Cursor::Unavailable,
                &mut renderer,
                &mut iced::advanced::clipboard::Null,
                &mut out,
            );
            let mut found = Texts::default();
            ui.operate(&renderer, &mut found);
            let open: Vec<_> = (found.shown.iter())
                .filter(|s| found.behind.iter().any(|b| b.1 == s.1))
                .map(|s| s.1.clone())
                .collect();
            assert!(open.len() <= 1, "{open:?}");
            seen.extend(open);
        }
        assert!(seen.contains(&"Resume VM brings it back where it was.".to_string()));
        let grey =
            "tahoe is suspended, and its settings can't change until it is back. Resume it first.";
        assert!(seen.contains(&grey.to_string()), "{seen:?}");
    }

    /// The options that hardly anyone sets are out of sight until they are asked for, under a
    /// heading that says they are optional.
    #[test]
    fn every_option_is_one_switch_away() {
        let mut app = app(samples::create(X86_64), Mode::Dark);
        let has = |app: &App, said: &str| window(app).find(said).is_ok();
        assert!(!has(&app, "Kind of Mac"));
        assert_eq!(click(&mut app, "More options (all optional)").len(), 1);
        assert!(has(&app, "Kind of Mac"));
        // The OpenCore image is with the second step's, and no step's own question.
        assert!(!has(&app, "OpenCore image"));
        let _ = app.update(Message::Step(Step::Size));
        app.size.height = 1900.0;
        assert!(has(&app, "OpenCore image"));
        assert_eq!(click(&mut app, "More options (all optional)").len(), 1);
        assert!(!has(&app, "OpenCore image"));
    }

    /// What a create can't go on without is on the page as soon as it is, the other options open
    /// or not, and is named beside the button that waits for it; giving it moves nothing.
    #[test]
    fn a_new_vm_says_what_it_needs() {
        let has = |app: &App, said: &str| window(app).find(said).is_ok();
        let of = |kind: &'static str, source: &str, every: bool| {
            let mut app = app(samples::create(kind), Mode::Dark);
            app.every = every;
            let _ = app.update(Message::Choose("source", source.into()));
            app
        };
        for kind in [X86_64, "vmapple-arm64"] {
            let mut app = app(samples::create(kind), Mode::Dark);
            for next in ["Next", "Next", "Create"] {
                assert!(app.filling.as_ref().unwrap().form.lacks().is_none());
                assert!(!click(&mut app, next).is_empty(), "{next}");
            }
        }
        for (kind, source, key, label) in [
            (X86_64, "installer", "installer", "Installer image"),
            (X86_64, "disk", "disk_path", "Disk image"),
            ("vmapple-arm64", "path", "ipsw", "IPSW"),
            ("vmapple-arm64", "vm", "vm_folder", "VM to copy"),
        ] {
            for every in [false, true] {
                let mut lacks = of(kind, source, every);
                let missing = format!("Required: {label}");
                assert!(has(&lacks, label) && has(&lacks, &missing), "{label}");
                assert!(click(&mut lacks, "Next").is_empty(), "{label}");
                let mut given = of(kind, source, every);
                let _ = given.update(Message::Text(key, "/files/macos".into()));
                assert!(!has(&given, &missing), "{label}");
                stays(label, &mut lacks, &mut given, &[label, "Cancel", "Next"]);
                assert!(!click(&mut given, "Next").is_empty(), "{label}");
            }
        }
        // Of several, the first on the page is named.
        let mut emptied = of(X86_64, "download", false);
        let _ = emptied.update(Message::Step(Step::Size));
        for key in ["disk_size", "cores"] {
            let _ = emptied.update(Message::Text(key, String::new()));
        }
        assert!(has(&emptied, "Required: CPU cores"));
        // Where macOS comes from is picked in one place, whatever stands below it then.
        let (was, is) = (of(X86_64, "download", false), of(X86_64, "disk", false));
        let place = |app: &App, said: &str| {
            let found = texts(app).shown.into_iter().find(|t| t.1 == said);
            found.unwrap_or_else(|| panic!("no {said}")).0
        };
        for said in ["macOS from", "2. Name and size", "Cancel", "Next"] {
            let (a, b) = (place(&was, said), place(&is, said));
            let moved = (a.x - b.x).abs().max((a.y - b.y).abs());
            assert!(moved < 0.5, "{said}: {a:?} {b:?}");
        }
    }

    /// That a macOS is emulated here stands beside "Next" while it is picked, also where that is
    /// known only once the form is open; it moves nothing, in the smallest window too.
    #[test]
    fn an_emulated_macos_says_so_beside_next() {
        let said = "macOS 15 is emulated: several times slower.";
        let mut now = samples::create("vmapple-arm64");
        let Some(Dialog::Form { form, .. }) = &mut now.dialog else {
            panic!("no form");
        };
        form.set_says("source", vec![("path".into(), said.into())]);
        let shows = |app: &App| texts(app).shown.into_iter().find(|t| t.1 == said);
        for width in [780.0, 1120.0] {
            let of = |later: Option<&Board>| {
                let mut app = app(samples::create("vmapple-arm64"), Mode::Dark);
                app.size.width = width;
                if let Some(board) = later {
                    app.told(board.clone());
                }
                app
            };
            let (mut was, mut is) = (of(None), of(Some(&now)));
            assert!(shows(&is).is_none(), "it is not the one that is picked");
            for app in [&mut was, &mut is] {
                let _ = app.update(Message::Choose("source", "path".into()));
                let _ = app.update(Message::Text("ipsw", "/files/macos.ipsw".into()));
            }
            assert!(shows(&was).is_none());
            let place = shows(&is).expect("nothing says that it is emulated").0;
            assert!(place.height < 25.0, "it takes two lines: {place:?}");
            stays("emulated", &mut was, &mut is, &["Cancel", "Next"]);
        }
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

    /// The board of the sample VM in the state `look`, as the list has it.
    fn state(look: Look) -> Board {
        use VmCommand as C;
        let up = matches!(look, Look::Running | Look::Paused);
        let mut board = installed(up);
        let card = &mut board.vms[0];
        card.look = look;
        match look {
            Look::Paused => card.menu.insert(1, (C::Resume, "Resume".into())),
            Look::Broken => card.menu = vec![(C::Delete, "Take off the list…".into())],
            _ => {}
        }
        board
    }

    /// What a menu's entries read, a grey one in brackets.
    fn read(app: &App) -> Vec<String> {
        let menu = app.menu.as_ref().expect("no menu is open");
        let read = |e: &Option<crate::app::Entry>| match e {
            Some(e) if e.does.is_some() => e.label.clone(),
            Some(e) => format!("({})", e.label),
            None => "-".into(),
        };
        menu.entries.iter().map(read).collect()
    }

    /// The menu of the sample VM on `board`, as [`read`].
    fn menu_of(board: Board) -> Vec<String> {
        let mut app = app(board, Mode::Dark);
        right_click(&mut app, "tahoe");
        read(&app)
    }

    /// The first entry starts a VM that is off or suspended and stops one that runs; what can't be
    /// done now is grey, so no entry fails.
    #[test]
    fn a_vms_menu_has_what_can_be_done_with_it() {
        let off = ["Start VM", "Create shortcut", "-", "Settings", "Delete…"];
        assert_eq!(menu_of(state(Look::Stopped)), off);
        let suspended = ["Resume VM", "Create shortcut", "-", "Settings", "Delete…"];
        assert_eq!(menu_of(state(Look::Suspended)), suspended);
        let runs = ["Stop VM", "Create shortcut", "-", "Settings", "(Delete…)"];
        assert_eq!(menu_of(state(Look::Running)), runs);
        assert_eq!(menu_of(state(Look::Paused))[0], "Resume VM");
        // One that can't go on is stopped.
        let mut failed = state(Look::Paused);
        failed.vms[0].menu.retain(|(c, _)| *c != VmCommand::Resume);
        assert_eq!(menu_of(failed)[0], "Stop VM");
        let gone = [
            "(Start VM)",
            "(Create shortcut)",
            "-",
            "(Settings)",
            "Take off the list…",
        ];
        assert_eq!(menu_of(state(Look::Broken)), gone);

        let mut busy = state(Look::Busy);
        assert_eq!(menu_of(busy.clone())[0], "(Start VM)");
        assert_eq!(menu_of(busy.clone())[4], "(Delete…)");
        // One that starts can be stopped, and says why it can't once it was.
        busy.vms[0].starting = true;
        busy.vms[0].menu[0] = (VmCommand::Stop, "Stop VM".into());
        assert_eq!(menu_of(busy.clone())[0], "Stop VM");
        let mut stops = busy.clone();
        stops.vms[0].blocked = vec![(VmCommand::Stop, "tahoe is busy: stopping".into())];
        assert_eq!(menu_of(stops)[0], "(Stop VM)");
        (busy.vms[0].starting, busy.vms[0].running) = (false, true);
        assert_eq!(menu_of(busy)[0], "(Stop VM)");
    }

    #[test]
    fn a_vm_that_is_not_made_yet_has_no_menu() {
        let mut board = state(Look::Busy);
        board.vms[0].making = true;
        let mut app = app(board, Mode::Dark);
        right_click(&mut app, "tahoe");
        assert!(app.menu.is_none());
    }

    /// The right button selects the VM it opens the menu of, and opens it at the pointer.
    #[test]
    fn a_right_click_selects_the_vm() {
        let mut board = state(Look::Stopped);
        let mut other = board.vms[0].clone();
        other.name = "ventura".into();
        board.vms.push(other);
        let mut app = app(board, Mode::Dark);
        app.page = Page::Host;
        right_click(&mut app, "ventura");
        assert_eq!(app.page, Page::Vm);
        let menu = app.menu.clone().unwrap();
        assert_eq!(menu.vm, "ventura");
        // And on another one it goes there.
        let said = right_click(&mut app, "tahoe");
        assert!(
            matches!(
                &said[..],
                [
                    Message::Popup(Did::Pointed(_)),
                    Message::Popup(Did::Closed),
                    Message::Menu(vm)
                ] if vm == "tahoe"
            ),
            "{said:?}"
        );
        let moved = app.menu.unwrap();
        assert_eq!(moved.vm, "tahoe");
        assert!(moved.at.y < menu.at.y && moved.id != menu.id);
    }

    /// Where the first entry of the open menu is: one "Start VM" of two on the page.
    fn first_entry(app: &App) -> iced::Point {
        app.menu.as_ref().unwrap().at + iced::Vector::new(30.0, 20.0)
    }

    /// The menu of a VM that is off, open; what `events` of the person say then, from the pointer
    /// at the first entry.
    fn at_the_menu(events: impl IntoIterator<Item = iced::Event>) -> (App, Vec<Message>) {
        let mut app = app(state(Look::Stopped), Mode::Dark);
        right_click(&mut app, "tahoe");
        let mut w = window(&app);
        w.point_at(first_entry(&app));
        w.simulate(events);
        let said: Vec<Message> = w.into_messages().collect();
        for m in said.clone() {
            let _ = app.update(m);
        }
        (app, said)
    }

    fn picks(said: &[Message], i: usize) -> bool {
        matches!(said, [Message::Popup(Did::Picked(n))] if *n == i)
    }

    /// A pick does its thing once, however often the person clicks or presses Enter.
    #[test]
    fn a_menus_entry_is_picked_once() {
        use iced::keyboard::key::Named;
        use iced_test::simulator::{click, tap_key};
        let twice = click().chain(click()).chain(tap_key(Named::Enter, None));
        let (app, said) = at_the_menu(twice);
        assert!(picks(&said, 0), "{said:?}");
        assert!(app.menu.is_none());
        let does = view::entries(&app.board.as_ref().unwrap().vms[0]);
        let ask = |i: usize| does[i].clone().unwrap().does.unwrap().ask("tahoe".into());
        assert!(matches!(ask(0), Ask::Vm(vm, VmCommand::Start) if vm == "tahoe"));
        assert!(matches!(ask(1), Ask::Shortcut(vm) if vm == "tahoe"));
        assert!(matches!(ask(3), Ask::Vm(_, VmCommand::Edit)));
        assert!(matches!(ask(4), Ask::Vm(_, VmCommand::Delete)));
    }

    #[test]
    fn a_menu_takes_the_keyboard() {
        use iced::keyboard::key::Named;
        use iced_test::simulator::press_key;
        let keys = |k: &[Named]| at_the_menu(k.iter().map(|k| press_key(*k, None))).1;
        assert!(picks(&keys(&[Named::ArrowDown, Named::Enter]), 0));
        assert!(picks(
            &keys(&[Named::ArrowDown, Named::ArrowDown, Named::Enter]),
            1
        ));
        // Over the line between.
        assert!(picks(&keys(&[Named::End, Named::ArrowUp, Named::Enter]), 3));
        assert!(picks(&keys(&[Named::ArrowUp, Named::Enter]), 4));
        assert!(keys(&[Named::Enter]).is_empty());
        let said = keys(&[Named::ArrowDown, Named::Escape, Named::Enter]);
        assert!(
            matches!(said[..], [Message::Popup(Did::Closed)]),
            "{said:?}"
        );
        // Tab does not go on in the page under it.
        let (mut app, _) = at_the_menu([]);
        assert_eq!(app.update(Message::Key(crate::app::Key::Next)).units(), 0);
        assert!(app.menu.is_some());
    }

    /// It closes at a click elsewhere, which does nothing else, as the page scrolls, and as the
    /// window loses the focus or changes its size.
    #[test]
    fn a_menu_closes() {
        use iced::mouse;
        use iced_test::simulator::click;
        let closes = |said: &[Message]| matches!(said, [Message::Popup(Did::Closed)]);
        let wheel = iced::Event::Mouse(mouse::Event::WheelScrolled {
            delta: mouse::ScrollDelta::Lines { x: 0.0, y: -1.0 },
        });
        for event in [
            wheel,
            iced::Event::Window(iced::window::Event::Unfocused),
            iced::Event::Window(iced::window::Event::Resized(Size::new(900.0, 600.0))),
        ] {
            let (app, said) = at_the_menu([event]);
            assert!(closes(&said) && app.menu.is_none(), "{said:?}");
        }
        let (app, _) = at_the_menu([]);
        // The page's own button, where a page without the menu has it.
        let page = crate::pages::app(state(Look::Stopped), Mode::Dark);
        let start = window(&page).find("Start VM").unwrap().bounds();
        let mut w = window(&app);
        w.point_at(start.center());
        w.simulate(click());
        let said: Vec<Message> = w.into_messages().collect();
        assert!(closes(&said), "{said:?}");
        // A press on it that is let go elsewhere, and one on a grey entry, pick nothing.
        let mut running = opened(state(Look::Running));
        let mut w = window(&running);
        w.click("Delete…").unwrap();
        assert_eq!(w.into_messages().count(), 0);
        // Where the VM ended meanwhile, the entry is another one: no click meant it.
        running.told(state(Look::Running));
        assert!(running.menu.is_some());
        running.told(state(Look::Stopped));
        assert!(running.menu.is_none());
        let mut asked = opened(state(Look::Stopped));
        asked.told(with(
            state(Look::Stopped),
            Dialog::Question {
                title: "Close?".into(),
                body: String::new(),
                more: String::new(),
                answers: Vec::new(),
            },
        ));
        assert!(asked.menu.is_none());
    }

    fn opened(board: Board) -> App {
        let mut app = app(board, Mode::Dark);
        right_click(&mut app, "tahoe");
        app
    }

    /// The right button held from the row to an entry picks that as it is let go; let go where it
    /// went down, it leaves the menu open.
    #[test]
    fn a_menu_can_be_dragged_through() {
        use iced::mouse::{Button, Event};
        let press = iced::Event::Mouse(Event::ButtonPressed(Button::Right));
        let lift = iced::Event::Mouse(Event::ButtonReleased(Button::Right));
        let (app, said) = at_the_menu([lift.clone()]);
        assert!(said.is_empty() && app.menu.is_some(), "{said:?}");
        let (_, said) = at_the_menu([press, lift]);
        assert!(picks(&said, 0), "{said:?}");
    }

    /// What was filled in is asked for before a menu of another VM takes its page away.
    #[test]
    fn a_menu_loses_no_changes() {
        let mut app = app(samples::settings(), Mode::Dark);
        let _ = app.update(Message::Text("cores", "3".into()));
        right_click(&mut app, "tahoe");
        assert!(app.menu.is_none() && app.leaving.is_some());
        assert_eq!(app.filling.as_ref().unwrap().form.text("cores"), "3");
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
        let _ = app.update(Message::Text("cores", "3".into()));
        click(&mut app, "This computer");
        assert_eq!(app.page, Page::Vm);
        // Nor does the window close while that is asked, however often it is told to.
        assert_eq!(app.update(Message::CloseAsked).units(), 0);
        assert!(app.leaving.is_some() && app.filling.is_some());
        click(&mut app, "Keep editing");
        assert!(app.leaving.is_none());
        assert_eq!(app.filling.as_ref().unwrap().form.text("cores"), "3");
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

    /// That goes away at its button, for this VM, and comes again once its audio was on; what is a
    /// danger has none.
    #[test]
    fn what_is_only_advice_goes_away() {
        let pages = all(Mode::Dark, None);
        let page = &pages.iter().find(|p| p.0 == "25-vm-problem").unwrap().1;
        let board = page.board.clone().unwrap();
        let mut app = app(board.clone(), Mode::Dark);
        let says = |app: &App, said: &str| texts(app).shown.iter().any(|t| t.1.starts_with(said));
        let _ = app.update(Message::Silent("tahoe".into()));
        assert!(!says(&app, "Audio is off") && says(&app, "This VM's disk is on"));
        app.told(board.clone());
        assert!(!says(&app, "Audio is off"));
        // One whose problems were not looked for yet says nothing of it.
        let mut on = board.clone();
        let more = on.vms[0].more.as_mut().unwrap();
        (more.looked, more.problems) = (false, Vec::new());
        app.told(on.clone());
        assert_eq!(app.silent, ["tahoe"]);
        on.vms[0].more.as_mut().unwrap().looked = true;
        app.told(on);
        app.told(board);
        assert!(says(&app, "Audio is off"));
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
