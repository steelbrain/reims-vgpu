//! The desktop session, on hosts and VMs made for each test.

use super::*;
use crate::testenv::Env;

/// Every field's help, and every question and line this names, without a key of the terminal
/// interface.
#[test]
fn a_window_names_no_key_of_the_terminal() {
    for (keyed, said) in [
        (
            "Stop VM (x) asks the guest to shut down first.",
            "Stop VM asks the guest to shut down first.",
        ),
        (
            "take a snapshot first (t). The",
            "take a snapshot first. The",
        ),
        ("an IPSW (Tab completes), such as", "an IPSW, such as"),
        ("tahoe is not running: s starts it", "tahoe is not running"),
        ("only Power off (K) pulls", "only Power off pulls"),
        (
            "Online (about 1 GB) or (a) one",
            "Online (about 1 GB) or one",
        ),
        (
            "this host has 8 cores (16 threads).",
            "this computer has 8 cores (16 threads).",
        ),
        (
            "mac: running (pid 471); its window is open",
            "mac is running; its window is open",
        ),
        ("mac already runs (pid 471)", "mac already runs"),
        (
            "close programs, or give the VM less with reims-ctl set my.mac --memory SIZE",
            "close programs, or give the VM less in its settings",
        ),
        (
            "To get the picture back, run reims-ctl stop mac, then start it again.",
            "To get the picture back, stop it, then start it again.",
        ),
        (
            "which can show the window: `reims-ctl set mac --gpu 2` gives the VM that GPU",
            "which can show the window: choose it in its settings",
        ),
        (
            "with reims-ctl set mac; and --memory SIZE",
            "with reims-ctl set mac; and --memory SIZE",
        ),
        (
            "suspended since noon: reims-ctl start my.mac brings it back where it was. Do",
            "suspended since noon: Resume VM brings it back where it was. Do",
        ),
        (
            "stopped, its first boot unfinished: reims-ctl start my.mac finishes it",
            "stopped, its first boot unfinished: Start VM finishes it",
        ),
        (
            "if it happens again, reims-ctl report mac zips what a bug report needs",
            "if it happens again, Bug report, under Advanced, zips what one needs",
        ),
        (
            "resume the VM (reims-ctl resume mac, or R in the interface): its guest carries on",
            "resume the VM: its guest carries on",
        ),
        ("(x) at the start", "(x) at the start"),
        ("ends in (", "ends in ("),
    ] {
        assert_eq!(plain(keyed), said);
    }
}

/// A suspended VM's details give the state its card has.
#[test]
fn the_details_of_a_suspended_vm_say_suspended() {
    let env = Env::new("desktop-suspended");
    let mut desk = samples::desk();
    let row = &mut desk.app.rows[0];
    let vm = row.vm.as_mut().unwrap();
    vm.dir = env.root.join("tahoe");
    row.dir = vm.dir.clone();
    std::fs::create_dir_all(vm.dir.join("suspended")).unwrap();
    let card = desk.board().vms.remove(0);
    assert_eq!((card.look, &*card.word), (Look::Suspended, "suspended"));
    let more = card.more.unwrap();
    assert!(more.state.starts_with("suspended since"), "{}", more.state);
    assert_eq!(more.about, "Resume VM brings it back where it was.");
    let warn = more.warn.unwrap();
    assert!(warn.ends_with("or its unsaved work is lost."), "{warn}");
}

/// What a state says to do about it stands on the page, and what only explains it is behind the
/// "?".
#[test]
fn a_state_that_asks_something_is_said_on_the_page() {
    let of = |line, paused| {
        let (state, heed) = state_in_words(line, paused);
        (state.said, state.more, heed.unwrap_or_default())
    };
    let said = |a: &str, b: &str, c: &str| (a.to_string(), b.to_string(), c.to_string());
    assert_eq!(of("running", false), said("running", "", ""));
    assert_eq!(
        of("stopped: its guest shut down", false),
        said("stopped", "", "")
    );
    assert_eq!(
        of(
            "stopped, its first boot unfinished: Start VM finishes it",
            false
        ),
        said(
            "stopped, its first boot unfinished",
            "Start VM finishes it.",
            ""
        )
    );
    assert_eq!(
        of("stopped: QEMU crashed. Start it again", false),
        said("stopped", "", "QEMU crashed. Start it again.")
    );
    assert_eq!(
        of("paused: the disk is full", true),
        said("paused", "", "The disk is full.")
    );
}

/// A time is without its day where that is today, and without its seconds.
#[test]
fn a_time_of_today_has_no_day() {
    let at = |stamp| when(stamp, "2026-12-25");
    assert_eq!(at("2026-12-25 09:14:03"), "09:14");
    assert_eq!(at("2026-12-24 21:00:59"), "2026-12-24 21:00");
    assert_eq!(at("an unknown time"), "an unknown time");
}

/// What the page lists of a VM is a name or a value, and nothing twice.
#[test]
fn a_vms_settings_are_listed_by_their_values() {
    let _env = Env::new("desktop-facts");
    let more = samples::vm().vms.remove(0).more.unwrap();
    let of = |k: &str| {
        let found = more.facts.iter().find(|f| f.0 == k);
        found.map(|f| f.1.as_str())
    };
    assert_eq!(of("kind"), Some("Intel macOS"));
    assert_eq!(of("graphics"), Some("reims-vgpu"));
    assert_eq!(of("gpu"), Some("automatic"));
    assert_eq!(of("display"), Some("one, in a window opening at 1920x1080"));
    assert_eq!(of("opencore"), Some("opencore.qcow2"));
    assert_eq!((of("state"), of("cpus"), of("memory")), (None, None, None));

    // The page's top has the count the VM asks for: one that gets fewer has a line.
    let desk = samples::desk();
    let four = crate::create::HostCores {
        performance: 4,
        efficiency: 0,
    };
    crate::create::on_a_host_of(four, 4, 16 << 10);
    let more = desk.board().vms.remove(0).more.unwrap();
    let cpus = more.facts.iter().find(|f| f.0 == "cpus").unwrap();
    let said = "6 (this host gives reims-ctl 4 threads: the VM gets 4)";
    assert_eq!(cpus.1, said);
}

/// What a field says behind its "?" is short, names no key of the terminal interface, and is no
/// longer than what that interface says of it.
#[test]
fn what_a_field_explains_is_short() {
    let _env = Env::new("desktop-tips");
    let boards = [
        samples::create("q35-x86_64"),
        samples::create("vmapple-arm64"),
        samples::settings_audio(),
    ];
    let mut seen = 0;
    let mut labels = BTreeMap::new();
    for board in boards {
        let Some(Dialog::Form { form, .. }) = board.dialog else {
            panic!("no form");
        };
        for f in &form.fields {
            let told = f.told().unwrap_or_default();
            assert!(told.split_whitespace().count() <= MOST, "{}: {told}", f.key);
            assert!(!keyed(told), "{}: {told}", f.key);
            assert!(told.is_empty() || told.ends_with('.'), "{}: {told}", f.key);
            seen += usize::from(!told.is_empty());
            // One label is explained the same way on every form; an arm64 VM's source is the list of
            // its versions.
            if f.key == "source" {
                continue;
            }
            let first = labels
                .entry(f.label.clone())
                .or_insert_with(|| told.to_string());
            assert_eq!(first, told, "{}", f.label);
        }
        // The label and the value say it all.
        for key in ["name", "cores", "memory", "dir"] {
            let f = form.fields.iter().find(|f| f.key == key);
            assert!(f.is_none_or(|f| f.told().is_none() && !f.help.is_empty()));
        }
    }
    assert!(seen > 20, "{seen}");
}

fn session(host: Host) -> (Desk, Receiver<Event>) {
    let (tx, rx) = channel();
    let mut app = App::with(host);
    app.reload().unwrap();
    app.gpus = Some(Vec::new());
    app.macos_versions = Some(Ok(vec![reims_util::Version {
        name: "macOS Tahoe 26".into(),
        slug: "tahoe".into(),
    }]));
    app.ipsw_catalog = Some(Ok(Vec::new()));
    (Desk::new(app, tx), rx)
}

fn linux() -> Host {
    Host {
        os: Os::Linux,
        arch: crate::host::Arch::X86_64,
    }
}

fn mac() -> Host {
    Host {
        os: Os::Mac,
        arch: crate::host::Arch::Aarch64,
    }
}

/// Whether `s` names a key of the terminal interface in a way [`plain`] does not know.
fn keyed(s: &str) -> bool {
    let words: Vec<&str> = s.split_whitespace().collect();
    let verb = [
        "starts", "resumes", "powers", "lists", "makes", "shows", "changes", "takes",
    ];
    s.contains("Tab completes")
        || s.contains("Esc ")
        || words.windows(2).any(|w| {
            let key = w[0].trim_start_matches('(');
            key.len() == 1
                && key != "A"
                && key != "a"
                && key.as_bytes()[0].is_ascii_alphabetic()
                && verb.contains(&w[1])
        })
        || words.iter().any(|w| {
            let w = w.trim_end_matches(['.', ',', ';', ':']);
            w.len() == 3 && w.starts_with('(') && w.ends_with(')')
        })
}

/// The create's screen, in the window and in the terminal, says that an Apple silicon VM is emulated
/// once QEMU has answered so, and not before. The terminal's question that is open then changes.
#[test]
fn a_new_vm_is_called_emulated_once_that_is_known() {
    let env = Env::new("desktop-emulated");
    for (names, check, slow) in [
        ("swift", "exit 0", false),
        ("swift", "echo no; exit 1", true),
        ("tcg", "exit 1", true),
    ] {
        let says = format!("#!/bin/sh\n[ \"$2\" = help ] && {{ echo {names}; exit; }}\n{check}\n");
        let qemu = env.root.join(format!("{names}-{slow}"));
        env.set("REIMS_CTL_QEMU", crate::testenv::program(&qemu, &says));
        let (mut desk, _rx) = session(linux());
        let emulated = |desk: &Desk| desk.board().kinds.iter().any(|k| k.slow.is_some());
        let asked = |desk: &Desk| match &desk.app.overlay {
            Some(Overlay::Confirm { body, .. }) => body.clone(),
            _ => panic!("no question"),
        };
        desk.app.open_create();
        assert!(!emulated(&desk) && !asked(&desk).contains("TCG"));
        crate::engine::installed(Profile::VmappleArm64, linux());
        desk.app.message(Msg::Looked);
        assert_eq!(emulated(&desk), slow, "{names}: {check}");
        assert_eq!(asked(&desk).contains("several times slower"), slow);
    }
}

/// The form of a new Apple silicon VM says of the macOS that is picked that it is emulated, where
/// the accelerator runs others and not that one, once QEMU has answered for each.
#[test]
fn the_macos_that_is_picked_is_called_emulated_where_it_is() {
    let env = Env::new("desktop-emulated-macos");
    let says = "#!/bin/sh\n[ \"$2\" = help ] && { echo swift; exit; }\n\
                case \"$*\" in *check=1[45].*) exit 2 ;; esac\n";
    let qemu = crate::testenv::program(&env.root.join("qemu"), says);
    env.set("REIMS_CTL_QEMU", &qemu);
    let (mut desk, rx) = session(linux());
    desk.app.open_create_form(Profile::VmappleArm64);
    let said = |desk: &Desk| -> Vec<(String, String)> {
        let Some(Overlay::Form(_, form)) = &desk.app.overlay else {
            panic!("no form");
        };
        let field = form.fields.iter().find(|f| f.key == "source").unwrap();
        let Value::Choice { options, .. } = &field.value else {
            panic!("no choice");
        };
        let mut form = form.clone();
        let mut note = |id: &str| {
            form.choose("source", id);
            let field = form.fields.iter().find(|f| f.key == "source").unwrap();
            form.note_of(field)
        };
        (options
            .iter()
            .filter_map(|(id, label)| Some((label.clone(), note(id)?))))
        .collect()
    };
    assert_eq!(said(&desk), []);
    desk.app.ask_qemu(qemu);
    while let Ok(event) = rx.recv_timeout(Duration::from_secs(20)) {
        let last = matches!(event, Event::Msg(Msg::Qemu(_)));
        told(&mut desk, event);
        if last {
            break;
        }
    }
    let said = said(&desk);
    assert_eq!(said.len(), 2, "{said:?}");
    for ((label, note), major) in said.iter().zip(["15", "14"]) {
        assert!(label.starts_with(&format!("macOS {major}.")), "{label}");
        let is = format!("macOS {major} is emulated: several times slower.");
        assert_eq!(*note, is);
    }
}

/// The create form of each kind, and what it asks, filled in and submitted wrongly: the error
/// shows in the same form, which stays as it was filled in.
#[test]
fn a_form_opens_takes_its_values_and_says_what_is_wrong() {
    let _env = Env::new("desktop-form");
    let (mut desk, _rx) = session(linux());
    for kind in ["q35-x86_64", "vmapple-arm64"] {
        desk.event(
            Event::Ask(Ask::Create(kind)),
            &mut (Box::new(|_| {}) as Sink),
        );
        let Some(Dialog::Form {
            id, purpose, form, ..
        }) = desk.board().dialog
        else {
            panic!("no form: {:?}", desk.board());
        };
        assert_eq!(purpose, Purpose::Create(kind));
        for f in &form.fields {
            assert!(!keyed(&f.help), "{}: {}", f.key, f.help);
        }
        let mut form = *form;
        form.set_text("name", "not a name");
        form.set_text("cores", "3");
        desk.event(
            Event::Ask(Ask::Submit(form)),
            &mut (Box::new(|_| {}) as Sink),
        );
        let Some(Dialog::Form {
            id: again,
            form,
            error,
            busy,
            ..
        }) = desk.board().dialog
        else {
            panic!("no form: {:?}", desk.board());
        };
        assert_eq!((again, busy), (id, None));
        assert!(error.is_some());
        assert_eq!(form.text("cores"), "3");
        desk.event(Event::Ask(Ask::Close), &mut (Box::new(|_| {}) as Sink));
        assert_eq!(desk.board().dialog, None);
    }
}

/// Where nothing runs and there is no VM, the thread sleeps until something happens; a window
/// without the focus has the VMs read only while one runs.
#[test]
fn nothing_wakes_the_thread_where_nothing_happens() {
    let _env = Env::new("desktop-idle");
    let (mut desk, _rx) = session(linux());
    assert_eq!(desk.reads_after(), None);
    desk.app.activity.insert("tahoe".into(), "creating".into());
    assert!(desk.reads_after().unwrap() <= Duration::from_secs(1));
    let mut none = Box::new(|_| {}) as Sink;
    desk.event(Event::Ask(Ask::Focus(false)), &mut none);
    let every = desk.reads_after().unwrap();
    assert!(every > Duration::from_secs(3), "{every:?}");
    desk.app.activity.clear();
    assert_eq!(desk.reads_after(), None);
}

/// A VM being made is in the list, with its step, before its settings are.
#[test]
fn a_vm_being_made_shows_its_step() {
    let _env = Env::new("desktop-making");
    let (mut desk, _rx) = session(linux());
    desk.app
        .activity
        .insert("tahoe".into(), "macOS: 41% of 1.1 GB".into());
    desk.app.say("tahoe: macOS: 41% of 1.1 GB", Level::Info);
    let board = desk.board();
    assert_eq!(board.vms.len(), 1);
    assert!(board.vms[0].making);
    assert_eq!(board.vms[0].word, "macOS: 41% of 1.1 GB");
    // Its card says it: the status line does not say it again.
    assert_eq!(board.status, None);
}

#[test]
fn a_question_says_which_answer_loses_something() {
    let _env = Env::new("desktop-question");
    let (mut desk, _rx) = session(linux());
    desk.app.overlay = Some(Overlay::Confirm {
        title: "Delete tahoe?".into(),
        body: "Stop (x) first.\n\nIts files.".into(),
        options: vec![
            ("Cancel", Action::None),
            (
                "Delete it and its files",
                Action::Delete {
                    vm: "tahoe".into(),
                    keep_files: false,
                },
            ),
        ],
        choice: 0,
    });
    let Some(Dialog::Question {
        title,
        body,
        more,
        answers,
    }) = desk.board().dialog
    else {
        panic!("no question");
    };
    assert_eq!(
        (body.as_str(), more.as_str()),
        ("Stop first.", "Its files.")
    );
    assert!(answers[0].cancels && !answers[0].grave);
    assert!(answers[1].grave && !answers[1].cancels);
    // One given to another question, which was there until just now, answers nothing.
    told(&mut desk, Event::Ask(Ask::Answer("Another?".into(), 1)));
    assert!(desk.board().dialog.is_some());
    told(&mut desk, Event::Ask(Ask::Answer(title, 0)));
    assert_eq!(desk.board().dialog, None);
}

/// A VM whose folder was deleted by hand shows as missing, with what to do, and is taken off the
/// list by an answer that loses nothing.
#[test]
fn a_vm_whose_folder_is_gone_is_taken_off_the_list() {
    let env = Env::new("desktop-missing");
    let mut reg = Registry::default();
    reg.add("tahoe", &env.root.join("tahoe")).unwrap();
    reg.save().unwrap();
    let (mut desk, _rx) = session(linux());
    let board = desk.board();
    let card = &board.vms[0];
    assert_eq!((card.look, card.word.as_str()), (Look::Broken, "missing"));
    assert_eq!(
        card.menu,
        [(VmCommand::Delete, "Take off the list…".to_string())]
    );
    let more = card.more.as_ref().unwrap();
    assert!(more.state.contains("is not there"), "{}", more.state);
    assert_eq!(more.problems, [Problem::from(MISSING)]);

    let ask = Ask::Vm("tahoe".into(), VmCommand::Delete);
    told(&mut desk, Event::Ask(ask));
    let Some(Dialog::Question { title, answers, .. }) = desk.board().dialog else {
        panic!("no question");
    };
    assert!(answers.len() == 2 && !answers[1].grave);
    told(&mut desk, Event::Ask(Ask::Answer(title, 1)));
    let board = desk.board();
    assert!(board.vms.is_empty());
    let (said, _) = board.status.unwrap();
    assert!(said.starts_with("tahoe is off the list"), "{said}");
    assert!(Registry::load().unwrap().vms.is_empty());
}

#[test]
fn the_doctor_s_lines_are_checks() {
    let lines = [
        "ok   qemu: /q (11.2.0)",
        "FAIL kernel: 7.1",
        "     more",
        "ok   files: a: b",
    ];
    let checks = checks::lines_of(&lines.map(String::from));
    assert_eq!(checks.len(), 3);
    assert_eq!((checks[0].ok, checks[0].what.as_str()), (true, "qemu"));
    assert!(!checks[1].ok);
    assert_eq!(checks[1].detail, "7.1\nmore");
    assert_eq!(checks[2].detail, "a: b");
}

/// This computer's page says what works by its name, and what doesn't in whole sentences, that first
/// and with what to do, and none of reims-ctl's own names; doctor's lines keep those.
#[test]
fn what_doctor_finds_is_said_in_a_persons_words() {
    let said = |of: &[Check]| -> Vec<(bool, String, String)> {
        let row = |c: &Check| (c.ok, c.what.clone(), c.said.clone());
        of.iter().map(row).collect()
    };
    let fine = samples::checks(Os::Linux, &samples::doctor(&[]));
    assert!(fine.iter().all(|c| c.ok), "{fine:?}");
    let has = |all: &[Check], what: &str, detail: &str| {
        let found = all.iter().find(|c| c.what == what);
        assert_eq!(
            found.map(|c| c.said.as_str()),
            Some(detail),
            "{:?}",
            said(all)
        );
    };
    has(&fine, "macOS", "Intel, Apple silicon");
    has(&fine, "QEMU", "11.2.0");
    has(&fine, "Virtualization", "On");
    has(&fine, "Graphics", "AMD Radeon 780M Graphics");
    has(&fine, "USB devices", "3 devices");
    has(&fine, "Linux", "7.2");
    has(&fine, "reims-ctl", "Weekly releases");

    let kernel = format!("FAIL kernel: {}", runtime::kernel_problem((6, 8)).unwrap());
    let refused = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
    let kvm = format!(
        "FAIL /dev/kvm: {refused}: {}",
        crate::host::kvm_fix(linux(), &refused)
    );
    let udmabuf = |e: std::io::ErrorKind, group: Option<(u32, String)>| {
        let e = std::io::Error::from(e);
        format!(
            "FAIL /dev/udmabuf: {}",
            runtime::udmabuf_message(&e, group, false)
        )
    };
    let closed = udmabuf(
        std::io::ErrorKind::PermissionDenied,
        Some((78, "kvm".into())),
    );
    let missing = udmabuf(std::io::ErrorKind::NotFound, None);
    let speed = format!(
        "ok   vm.max_map_count: 65530: {}",
        runtime::map_count_note(65530, 16384, Profile::Q35X86_64, 4096).unwrap()
    );
    let memory = format!(
        "ok   lru_gen min_ttl_ms: {}",
        runtime::min_ttl_note(100).unwrap()
    );
    let windows = samples::checks(
        Os::Windows,
        &[
            r"ok   qemu: C:\q\qemu-system-x86_64.exe (QEMU emulator version 11.2.0)",
            "ok   usb: you can't open 3 of the 4 devices plugged in (0a5c:22be, 05ac:8233, \
             05ac:024f): install UsbDk",
        ],
    );
    has(&windows, "QEMU", "11.2.0");
    // The Windows Hypervisor Platform, where no VM needs it: Rootstock is named where it could run.
    for (whpx, rootstock, how) in [
        (None, true, "in Windows Features, and restart Windows."),
        (Some(false), true, "in the PC's firmware settings."),
        (
            None,
            false,
            "in Windows Features for one, and restart Windows.",
        ),
        (Some(false), false, "in the PC's firmware settings for one."),
    ] {
        let (_, line) = crate::cli::hypervisor_line(whpx, false, rootstock);
        let line = format!("ok   hypervisor platform: {line}");
        let check = samples::checks(Os::Windows, &[&line]).remove(0);
        assert!(check.ok && check.said == "Off", "{}", check.said);
        assert_eq!(
            check.more.contains("Rootstock"),
            rootstock,
            "{}",
            check.more
        );
        assert!(check.more.ends_with(how), "{}", check.more);
    }
    // Without KVM an arm64 VM runs all the same, but slowly where Rootstock could run it.
    // The command has a button that copies it.
    for (e, said, run) in [
        (
            std::io::ErrorKind::PermissionDenied,
            "This account may not use KVM, so Apple silicon macOS runs several times slower. Add \
             yourself to the kvm group and log in again.",
            &["sudo usermod -aG kvm $USER"][..],
        ),
        (
            std::io::ErrorKind::NotFound,
            "KVM is off, so Apple silicon macOS runs several times slower. Turn on virtualization",
            &["sudo modprobe kvm_intel"][..],
        ),
    ] {
        let vm = crate::qemu::tests::arm64_vm();
        let (_, line) = crate::cli::kvm_line(linux(), Err(e.into()), &[vm], true);
        let check = samples::checks(Os::Linux, &[&format!("ok   /dev/kvm: {line}")]).remove(0);
        assert!(check.ok && check.said.starts_with(said), "{}", check.said);
        assert_eq!(check.run, run);
        assert!(check.more.contains("Rootstock"), "{}", check.more);
    }
    let usb = "A VM can't have 3 of the 4 devices plugged in.";
    has(&windows, "USB devices", usb);
    let more = &windows.iter().find(|c| c.said == usb).unwrap().more;
    assert_eq!(more, "This account may not open them. Install UsbDk.");
    // With no udev rule, a release's user copies the command that adds it, and a checkout's runs
    // its script.
    #[cfg(not(windows))]
    {
        use crate::{commands, update::Source};
        let usb = |source: &Source| {
            let fix = usb::fix_with(source, "");
            let line = format!(
                "ok   usb: you can't open 1 of the 1 device plugged in (/dev/bus/usb/003/003): \
                 {fix}"
            );
            (samples::checks(Os::Linux, &[&line]).remove(0), fix)
        };
        for source in crate::install::tests::prebuilt_sources() {
            let (check, fix) = usb(&source);
            assert_eq!(
                check.said,
                "This account may not open 1 of the 1 device plugged in, so a VM can't have them. \
                 To allow it, run this:"
            );
            assert_eq!(check.run, commands::of(&fix));
            assert_eq!(check.run.len(), 1, "{fix}");
            // Below the list of USB devices, the command is as whole.
            let hint = plain(&fix);
            assert_eq!(commands::of(&hint), check.run);
            assert_eq!(
                sentence(&hint),
                "no udev rule gives you this computer's USB devices: to add it, run this:"
            );
        }
        let (check, _) = usb(&Source::Checkout);
        assert!(
            check
                .more
                .contains("run scripts/install-ctl.sh in your reims-vgpu checkout"),
            "{}",
            check.more
        );
    }
    let of = |line: &str| {
        let mut c = samples::checks(Os::Linux, &[line]);
        assert_eq!(c.len(), 1, "{line}");
        c.remove(0)
    };
    for (line, detail) in [
        (
            &kernel,
            "This computer has Linux 6.8, and VMs need 7.2 or later. Install a newer kernel, and \
             restart.",
        ),
        (
            &kvm,
            "This account may not use KVM, which VMs run on. Add yourself to the kvm group and log \
             in again.",
        ),
        (
            &closed,
            "macOS can crash at high resolutions. Add yourself to the kvm group and log in again.",
        ),
        (
            &missing,
            "macOS can crash at high resolutions. Run this, and put the word udmabuf in a file in \
             /etc/modules-load.d to keep it so after a restart.",
        ),
    ] {
        assert_eq!(of(line).said, detail);
        assert!(!of(line).ok);
    }
    let join = "sudo usermod -aG kvm $USER".to_string();
    assert_eq!(
        (of(&kvm).run, of(&closed).run),
        (vec![join.clone()], vec![join])
    );
    assert_eq!(of(&missing).run, ["sudo modprobe udmabuf"]);
    let speed = of(&speed);
    assert!(
        speed.said.ends_with("Run this to mend that."),
        "{}",
        speed.said
    );
    let [raise] = &speed.run[..] else {
        panic!("{:?}", speed.run);
    };
    assert!(
        raise.starts_with("sudo sysctl -w vm.max_map_count="),
        "{raise}"
    );
    assert_eq!(
        of(&memory).run,
        [format!("echo 0 | sudo tee {}", runtime::MIN_TTL_FILE)]
    );

    // A distribution's own way to a newer kernel, whose page is behind the "?".
    let debian = "ID=debian\nVERSION_ID=\"13\"\n";
    let way = runtime::newer_kernel(debian).unwrap();
    let c = of(&format!("{kernel}. {way}"));
    assert_eq!(
        c.said,
        "This computer has Linux 6.8, and VMs need 7.2 or later. Debian 13 has a newer kernel in its \
         backports: add them to apt's sources, then run this, and restart."
    );
    assert!(
        c.run[0].starts_with("sudo apt install -t trixie-backports"),
        "{:?}",
        c.run
    );
    assert!(
        c.more.starts_with("https://backports.debian.org/"),
        "{}",
        c.more
    );

    // One command that mends two of them stands there once.
    let both = samples::checks(Os::Linux, &[&kvm, &closed]);
    assert_eq!(both.len(), 1, "{both:?}");
    assert_eq!(both[0].what, "Virtualization");

    // What fails comes first, and no line has a name of reims-ctl's own.
    let gone = "FAIL vulkan: no GPU found: install your GPU's Vulkan driver";
    let all = samples::checks(Os::Linux, &samples::doctor(&[gone]));
    assert_eq!(
        all[0].said,
        "No GPU was found. Install your GPU's Vulkan driver."
    );
    assert!(all[1..].iter().all(|c| c.ok));
    let lines = [&kernel, &kvm, &closed].map(String::as_str);
    let inner = [
        "q35",
        "vmapple",
        "ambrosia",
        "Vulkan driver:",
        "x86-64",
        "arm64",
    ];
    for c in fine.iter().chain(&samples::checks(Os::Linux, &lines)) {
        let text = format!("{} {} {}", c.what, c.said, c.more);
        assert!(!inner.iter().any(|i| text.contains(i)), "{text}");
        assert!(c.said.ends_with('.') != c.ok, "{text}");
        assert!(c.more.split_whitespace().count() <= MOST, "{text}");
        assert!(!c.run.iter().any(|r| text.contains(r.as_str())), "{text}");
    }
}

fn told(desk: &mut Desk, event: Event) {
    desk.event(event, &mut (Box::new(|_| {}) as Sink));
}

/// The open form's number and error.
fn open_form(desk: &Desk) -> Option<(u64, Option<String>)> {
    match desk.board().dialog {
        Some(Dialog::Form { id, error, .. }) => Some((id, error)),
        _ => None,
    }
}

/// A create form whose work `id` makes the VM `name`.
fn making(desk: &mut Desk, name: &str, id: u64) -> u64 {
    told(desk, Event::Ask(Ask::Create("vmapple-arm64")));
    let Some(Overlay::Form(_, f)) = &mut desk.app.overlay else {
        panic!("no form");
    };
    f.set_text("name", name);
    f.busy = Some((id, "restoring".into()));
    let number = f.id;
    desk.app.activity.insert(name.into(), "restoring".into());
    number
}

/// The question whether to close the window while a VM is made gives way to its form again, and
/// so does a click on that VM in the list; another form in its place is another one.
#[test]
fn a_form_whose_work_runs_is_found_again() {
    let _env = Env::new("desktop-found");
    let (mut desk, _rx) = session(linux());
    let form = making(&mut desk, "mac", 7);
    // Closed twice, it asks once.
    told(&mut desk, Event::Ask(Ask::Quit));
    told(&mut desk, Event::Ask(Ask::Quit));
    let Some(Dialog::Question { title, .. }) = desk.board().dialog else {
        panic!("no question");
    };
    told(&mut desk, Event::Ask(Ask::Answer(title, 0)));
    assert_eq!(open_form(&desk).unwrap().0, form);

    told(&mut desk, Event::Ask(Ask::Create("vmapple-arm64")));
    assert_ne!(open_form(&desk).unwrap().0, form);
    told(&mut desk, Event::Ask(Ask::Close));
    assert_eq!(open_form(&desk), None);
    told(&mut desk, Event::Ask(Ask::Select("mac".into())));
    assert_eq!(open_form(&desk).unwrap().0, form);

    // Its work fails while another form is open: it opens after that one, as itself.
    told(&mut desk, Event::Ask(Ask::Create("vmapple-arm64")));
    let failed = Msg::Done("mac".into(), 7, Err("no room".into()));
    told(&mut desk, Event::Msg(failed));
    assert_ne!(open_form(&desk).unwrap().0, form);
    told(&mut desk, Event::Ask(Ask::Close));
    assert_eq!(open_form(&desk), Some((form, Some("no room".into()))));
}

/// A new VM that was given no name gets one where its macOS names none either.
#[test]
fn a_vm_without_a_name_is_not_refused_for_it() {
    let _env = Env::new("desktop-unnamed");
    let (mut desk, _rx) = session(linux());
    told(&mut desk, Event::Ask(Ask::Create("vmapple-arm64")));
    let Some(Dialog::Form { form, .. }) = desk.board().dialog else {
        panic!("no form");
    };
    let mut form = *form;
    form.set_text("name", "");
    form.set_text("cores", "many");
    told(&mut desk, Event::Ask(Ask::Submit(form)));
    let Some(Dialog::Form { form, error, .. }) = desk.board().dialog else {
        panic!("no form");
    };
    assert!(error.is_some_and(|e| e.starts_with("CPU cores: Give a number")));
    assert_eq!(form.text("name"), "");
}

/// What was last said goes when it is closed, and shows again when it is said again.
#[test]
fn what_was_said_can_be_closed_and_said_again() {
    let _env = Env::new("desktop-hush");
    let (mut desk, _rx) = session(linux());
    for _ in 0..2 {
        desk.app.say("tahoe is not running", Level::Info);
        assert!(desk.board().status.is_some());
        told(&mut desk, Event::Ask(Ask::Hush));
        assert_eq!(desk.board().status, None);
    }
}

/// While a VM shuts down its card says how long the person has to save, and no longer once macOS is
/// told to, once it is off, or once another work of it runs.
#[test]
fn a_vm_shutting_down_says_how_long_there_is_to_save() {
    let _env = Env::new("desktop-save");
    let (mut desk, _rx) = session(linux());
    let began = Instant::now();
    let after = Duration::from_secs(30);
    desk.stopping.insert("tahoe".into(), (began, after));
    assert_eq!(desk.save_within("tahoe"), None);
    (desk.app.activity).insert("tahoe".into(), "shutting down".into());
    assert_eq!(desk.save_within("tahoe"), Some(30));
    (desk.app.activity).insert("tahoe".into(), runtime::ENDING.into());
    assert_eq!(desk.save_within("tahoe"), None, "macOS is off");
    (desk.app.activity).insert("tahoe".into(), "shutting down".into());
    if let Some(past) = began.checked_sub(after) {
        desk.stopping.insert("tahoe".into(), (past, after));
        assert_eq!(desk.save_within("tahoe"), None);
    }
    desk.app.activity.clear();
    told(&mut desk, Event::Ask(Ask::Hush));
    assert!(desk.stopping.is_empty());
}

/// A VM's start under way is told from other work of it, until it ends, and has no word of how its
/// last run ended.
#[test]
fn a_vm_that_starts_says_so() {
    let env = Env::new("desktop-starting");
    let dir = env.root.join("vms/tahoe");
    std::fs::create_dir_all(&dir).unwrap();
    let mut vm = super::super::tests::vm_row("tahoe").vm.unwrap();
    vm.dir = dir.clone();
    vm.save().unwrap();
    std::fs::create_dir_all(vm.qemu_log().parent().unwrap()).unwrap();
    let killed = "reims-ctl 0.1.0 started tahoe at now\nexec qemu \\\n  -trace \
                  qemu_system_shutdown_request\n----\n";
    std::fs::write(vm.qemu_log(), killed).unwrap();
    let mut reg = Registry::default();
    reg.add("tahoe", &dir).unwrap();
    reg.save().unwrap();
    let (mut desk, _rx) = session(linux());
    let start = || Event::Ask(Ask::Vm("tahoe".into(), VmCommand::Start));
    let card = |desk: &Desk| {
        let card = &desk.board().vms[0];
        (card.look, card.starting)
    };
    let again = |desk: &Desk| {
        let problems = desk.board().vms.remove(0).more.unwrap().problems;
        (problems.iter()).any(|p| p.said.contains("Start it again"))
    };
    (desk.app.activity).insert("tahoe".into(), "taking a snapshot".into());
    told(&mut desk, start());
    assert_eq!(card(&desk), (Look::Busy, false), "it has other work");
    assert!(again(&desk), "its last run was killed");
    desk.app.activity.clear();
    told(&mut desk, start());
    assert_eq!(card(&desk), (Look::Busy, true));
    assert!(!again(&desk), "it starts again");
    let ended = Msg::Done("tahoe".into(), 1, Err("no disk".into()));
    told(&mut desk, Event::Msg(ended));
    assert_eq!(card(&desk), (Look::Stopped, false));
    assert!(again(&desk));
}

/// A device goes by what it is, not by its place in a list that is read again meanwhile.
#[cfg(not(windows))]
#[test]
fn a_device_that_is_gone_is_not_given_nor_its_neighbour() {
    let env = Env::new("desktop-give");
    let dir = env.root.join("vms/tahoe");
    std::fs::create_dir_all(&dir).unwrap();
    let mut vm = super::super::tests::vm_row("tahoe").vm.unwrap();
    vm.dir = dir.clone();
    vm.save().unwrap();
    let mut reg = Registry::default();
    reg.add("tahoe", &dir).unwrap();
    reg.save().unwrap();
    let (mut desk, _rx) = session(linux());
    let device = |port: &str, product| usb::HostDevice {
        vendor: 0x0781,
        product,
        port: port.into(),
        bus: 1,
        address: 2,
        name: format!("stick {port}"),
        kinds: Vec::new(),
        held: false,
        serial: None,
        holds: None,
    };
    let list = |devices| Overlay::Usb {
        vm: "tahoe".into(),
        devices,
        at: None,
    };
    desk.app.overlay = Some(list(vec![device("1-1", 1), device("1-2", 2)]));
    let Some(Dialog::Given { rows, .. }) = desk.board().dialog else {
        panic!("no list");
    };
    assert_ne!(rows[0].key, rows[1].key);
    desk.app.overlay = Some(list(vec![device("1-2", 2)]));
    told(&mut desk, Event::Ask(Ask::Give(rows[0].key.clone())));
    let usb = desk.app.vm_named("tahoe").unwrap().config.usb;
    assert!(usb.is_empty(), "{usb:?}");
    assert!(matches!(desk.board().dialog, Some(Dialog::Given { .. })));
}

/// What comes of a shortcut is said, with where it is.
#[test]
fn a_shortcut_is_said_to_be_there() {
    let env = Env::new("desktop-shortcut");
    env.set("XDG_DESKTOP_DIR", env.root.join("desk"));
    let (mut desk, rx) = session(linux());
    told(&mut desk, Event::Ask(Ask::Shortcut("../up".into())));
    let done = rx.recv_timeout(Duration::from_secs(60)).unwrap();
    assert!(matches!(&done, Event::Shortcut(_, Err(_))), "no VM has it");
    told(&mut desk, done);
    assert_eq!(desk.board().status.unwrap().1, Tone::Error);
    assert!(!env.root.join("desk").exists());

    let at = env.root.join("desk").join("tahoe.desktop");
    told(
        &mut desk,
        Event::Shortcut("tahoe".into(), Ok(paths::tilde(&at))),
    );
    let (said, tone) = desk.board().status.unwrap();
    assert!(said.contains("tahoe.desktop"), "{said}");
    assert_eq!(tone, Tone::Ok);
}

/// Where the Windows Hypervisor Platform is off, a button turns it on, once; what comes of it is
/// said, and it is not offered again before the restart that it needs.
#[test]
fn the_hypervisor_platform_is_turned_on_once() {
    let _env = Env::new("desktop-platform");
    let (mut desk, _rx) = session(linux());
    let off = format!(
        "FAIL hypervisor platform: {}",
        crate::host::whpx_problem(None).unwrap()
    );
    let restart = format!(
        "FAIL hypervisor platform: {}",
        crate::host::whpx_problem(Some(false)).unwrap()
    );
    assert!(!checks::checks_of(linux(), &[restart])[0].can_turn_on);
    told(&mut desk, Event::Ask(Ask::TurnOn));
    assert!(!desk.board().turning_on, "nothing is off");
    told(
        &mut desk,
        Event::Checks(checks::checks_of(linux(), std::slice::from_ref(&off))),
    );
    assert!(desk.board().checks.unwrap()[0].can_turn_on);
    told(&mut desk, Event::Ask(Ask::TurnOn));
    assert!(desk.board().turning_on);

    told(&mut desk, Event::TurnedOn(Err("it is still off".into())));
    let board = desk.board();
    assert!(!board.turning_on && board.checks.unwrap()[0].can_turn_on);
    assert!(board.status.unwrap().0.ends_with("it is still off"));

    told(&mut desk, Event::TurnedOn(Ok(())));
    let board = desk.board();
    assert!(board.status.unwrap().0.contains("restart Windows"));
    assert!(!board.checks.unwrap()[0].can_turn_on);
    told(&mut desk, Event::Checks(checks::checks_of(linux(), &[off])));
    assert!(!desk.board().checks.unwrap()[0].can_turn_on);
}

/// A Mac without packages its VMs need gets one button that installs them all, or that leads to
/// Homebrew where there is none, and is checked again each time the person comes back, until none
/// is missing.
#[test]
fn a_macs_missing_packages_are_installed_from_the_window() {
    let _env = Env::new("desktop-mend");
    let (mut desk, _rx) = session(linux());
    let vulkan = |how: &str| {
        let command = "brew install mesa vulkan-loader";
        let why = "(VMs run on mesa's KosmicKrisp Vulkan driver)";
        format!("FAIL vulkan: a link leads nowhere: {how} {command} {why}")
    };
    let mends = |line: &str| -> Vec<Option<Mend>> {
        let checks = checks::checks_of(mac(), &["ok   qemu: 11.2".to_string(), line.to_string()]);
        checks.into_iter().map(|c| c.mend).collect()
    };
    let here = [vulkan("run")];
    let all = Mend::Install("brew install mesa vulkan-loader".into());
    assert_eq!(mends(&here[0]), [Some(all), None]);
    let none = vulkan("install Homebrew (https://brew.sh), then run");
    assert_eq!(mends(&none), [Some(Mend::GetHomebrew), None]);

    told(&mut desk, Event::Checks(checks::checks_of(mac(), &here)));
    told(&mut desk, Event::Ask(Ask::Focus(false)));
    told(&mut desk, Event::Ask(Ask::Focus(true)));
    assert!(!desk.checking, "nothing was begun");
    told(&mut desk, Event::Ask(Ask::Mend));
    let said = desk.board().status.unwrap().0;
    assert!(
        said.starts_with("brew install mesa vulkan-loader runs"),
        "{said}"
    );
    for lines in [&here[..], &["ok   qemu: 11.1".to_string()]] {
        told(&mut desk, Event::Ask(Ask::Focus(false)));
        told(&mut desk, Event::Ask(Ask::Focus(true)));
        assert!(desk.checking, "it is checked again");
        assert!(desk.checks.is_some(), "what was found stands meanwhile");
        told(&mut desk, Event::Checks(checks::checks_of(mac(), lines)));
    }
    told(&mut desk, Event::Ask(Ask::Focus(false)));
    told(&mut desk, Event::Ask(Ask::Focus(true)));
    assert!(!desk.checking, "nothing is missing any more");
    assert_eq!(desk.board().status, None, "no command runs any more");
}

/// Services of an earlier reims-ctl have a notice, which the person can put off, and which an
/// update of them takes away; one that did not come about leaves it, with why.
#[test]
fn old_services_are_updated_from_the_window() {
    let _env = Env::new("desktop-services");
    let (mut desk, _rx) = session(linux());
    let said = "this host's Bluetooth sharing service is from an earlier version of reims-vgpu: \
                reims-ctl bluetooth-sharing install renews it";
    let old = Services {
        said: out_of_date(said),
        touches: None,
        put_off: false,
        busy: false,
    };
    assert_eq!(old.said, "Bluetooth sharing service is out of date");
    let found = || Event::Services(Some(old.clone()));
    assert_eq!(desk.board().services, None);
    told(&mut desk, found());
    assert_eq!(desk.board().services, Some(old.clone()));

    let busy = |desk: &mut Desk| desk.services.as_mut().unwrap().busy = true;
    busy(&mut desk);
    told(&mut desk, found());
    told(&mut desk, Event::Ask(Ask::ServicesLater));
    let services = desk.board().services.unwrap();
    assert!(services.busy && !services.put_off, "it is under way");
    told(
        &mut desk,
        Event::Renewed(Err(Some("Not updated: why".into()))),
    );
    assert_eq!(desk.board().services, Some(old.clone()));
    let status = desk.board().status.unwrap();
    assert_eq!(status, ("Not updated: why".to_string(), Tone::Warn));

    // No terminal opens in a test, so the command is shown.
    busy(&mut desk);
    told(&mut desk, Event::Renewed(Err(None)));
    assert_eq!(desk.board().services, Some(old.clone()));
    let shown = desk.board().dialog;
    assert!(
        matches!(&shown, Some(Dialog::Text { text, .. })
            if text.contains("reims-ctl bluetooth-sharing install")),
        "{shown:?}"
    );
    told(&mut desk, Event::Ask(Ask::Close));

    told(&mut desk, Event::Ask(Ask::ServicesLater));
    assert!(desk.board().services.unwrap().put_off);
    assert!(desk.board().status.unwrap().0.contains("This computer"));

    busy(&mut desk);
    told(&mut desk, Event::Renewed(Ok("It is updated".into())));
    assert_eq!(desk.board().services, None);
    assert_eq!(desk.board().status.unwrap().1, Tone::Ok);
}

/// The screen that shows is looked at often while its VM starts, seldom from then on, and without
/// the focus not at all by then; and none where none shows.
#[test]
fn the_screen_that_shows_is_looked_at_again() {
    let _env = Env::new("desktop-watch");
    let (mut desk, _rx) = session(linux());
    let ago = |d: Duration| Instant::now().checked_sub(d).unwrap();
    assert_eq!(desk.next_picture(), None);
    let sight = Sight {
        vm: "tahoe".into(),
        most: (640, 400),
    };
    told(&mut desk, Event::Ask(Ask::Watch(Some(sight.clone()))));
    assert_eq!(desk.next_picture(), None, "it does not run");
    desk.seen.insert("tahoe".into(), (7, Instant::now()));
    assert_eq!(desk.next_picture(), Some(Duration::ZERO), "none yet");
    desk.pictured = Some(Instant::now());
    let soon = desk.next_picture().unwrap();
    assert!(!soon.is_zero() && soon <= WHILE_IT_STARTS);
    // It started a while ago.
    desk.seen.insert("tahoe".into(), (7, ago(STARTS_FOR)));
    assert!(desk.next_picture().unwrap() > WHILE_IT_STARTS);
    told(&mut desk, Event::Ask(Ask::Focus(false)));
    assert_eq!(desk.next_picture(), None);
    // Back to the window: at once.
    told(&mut desk, Event::Ask(Ask::Focus(true)));
    assert_eq!(desk.next_picture(), Some(Duration::ZERO));
    desk.pictured = Some(Instant::now());
    // A window of another size waits for the next.
    let wide = Sight {
        most: (1280, 800),
        ..sight
    };
    told(&mut desk, Event::Ask(Ask::Watch(Some(wide))));
    assert!(!desk.next_picture().unwrap().is_zero());
    told(&mut desk, Event::Ask(Ask::Watch(None)));
    assert_eq!(desk.next_picture(), None);
}

/// A start is one line in the window. What asks something of the person stands with the VM's
/// problems while that start's QEMU runs, and the rest apart.
#[test]
fn a_start_says_that_the_vm_runs() {
    let mut desk = samples::desk();
    let began = Began {
        pid: 7,
        line: "tahoe is running".into(),
        heed: vec!["this computer has no sound output device".into()],
        cut: Some("tahoe's QEMU runs in the cgroup of the process that started it".into()),
        done: vec!["its OpenCore image now names the processor".into()],
        shown: true,
    };
    let said = Said {
        began: Some(began),
        ..Said::stating("tahoe: running (pid 7); and more".into(), "tahoe", Some(7))
    };
    desk.app.rows[0].pid = Some(7);
    desk.app.done("tahoe", said);
    let board = desk.board();
    assert_eq!(board.status, Some(("tahoe is running".into(), Tone::Ok)));
    let more = board.vms[0].more.as_ref().unwrap();
    let problems: Vec<&str> = more.problems.iter().map(|p| p.said.as_str()).collect();
    assert_eq!(problems, ["this computer has no sound output device", CUT]);
    assert_eq!(more.started.len(), 2);
    assert!(board.vms[0].shown);
    desk.app.rows[0].pid = Some(8);
    let board = desk.board();
    assert!(!board.vms[0].shown);
    let more = board.vms[0].more.as_ref().unwrap();
    assert!(more.problems.is_empty() && more.started.is_empty());
    desk.app.say("tahoe: stopped", Level::Info);
    assert_eq!(desk.board().status.unwrap().0, "tahoe: stopped");
}

/// A VM without sound devices is told of with no command to run, and is marked for the button.
#[test]
fn a_vm_without_audio_is_told_in_the_window_s_words() {
    let mut desk = samples::desk();
    let row = &mut desk.app.rows[0];
    let config = &mut row.vm.as_mut().unwrap().config;
    config.audio.hear(None);
    let mut problems = config.incompatibilities();
    // A PC without a microphone is no fault of the VM's.
    problems.push(crate::qemu::NO_MICROPHONE.into());
    row.problems = Some(problems);
    let board = desk.board();
    let more = board.vms[0].more.as_ref().unwrap();
    assert_eq!(
        more.problems,
        [Problem {
            said: NO_SOUND.into(),
            no_sound: true
        }]
    );
}

/// Audio turned on from the window is in the VM's settings, heard or silent, and its notice goes.
#[test]
fn the_window_turns_audio_on() {
    let env = Env::new("desktop-sound");
    let mut vm = Vm {
        dir: env.root.join("t"),
        config: crate::vm::tests::x86_64_config(),
    };
    vm.config.audio.hear(None);
    std::fs::create_dir_all(&vm.dir).unwrap();
    vm.save().unwrap();
    let name = vm.name().to_string();
    let mut reg = Registry::default();
    reg.add(&name, &vm.dir).unwrap();
    reg.save().unwrap();
    let (mut desk, rx) = session(linux());
    let off = |desk: &Desk| {
        let board = desk.board();
        let more = board.vms[0].more.as_ref().unwrap();
        more.problems.iter().any(|p| p.no_sound)
    };
    assert!(off(&desk));
    for (heard, backend) in [(false, Some(SILENT)), (true, None)] {
        let ask = Ask::Sound {
            vm: name.clone(),
            heard,
        };
        told(&mut desk, Event::Ask(ask));
        while !desk.app.activity.is_empty() {
            let event = rx.recv_timeout(Duration::from_secs(60)).unwrap();
            told(&mut desk, event);
        }
        let audio = Vm::load(&vm.dir).unwrap().config.audio;
        assert_eq!((audio.enabled, audio.backend.as_deref()), (true, backend));
        assert!(!off(&desk));
        let (said, tone) = desk.board().status.unwrap();
        assert_eq!((said, tone), (format!("{name}'s audio is on"), Tone::Ok));
    }
}

/// The window's choices, changed over and over faster than a disk takes them, are kept as they were
/// last made.
#[test]
fn the_last_choices_are_kept() {
    let _env = Env::new("desktop-choices");
    assert_eq!(choices(), Choices::default());
    for last in [true, false, true] {
        let of = |every_option| Choices {
            every_option,
            silent: vec!["tahoe".into()],
        };
        let writes: Vec<_> = (0..20).map(|n| remember(of(last ^ (n % 2 == 0)))).collect();
        writes.into_iter().for_each(|w| w.join().unwrap());
        assert_eq!(choices(), of(last));
    }
}

/// The question of a snapshot's name goes back to the list it was asked over.
#[test]
fn a_snapshots_name_not_given_goes_back_to_the_list() {
    let env = Env::new("desktop-snapshot-name");
    let dir = env.root.join("vms/tahoe");
    std::fs::create_dir_all(&dir).unwrap();
    let mut vm = super::super::tests::vm_row("tahoe").vm.unwrap();
    vm.dir = dir.clone();
    vm.save().unwrap();
    let mut reg = Registry::default();
    reg.add("tahoe", &dir).unwrap();
    reg.save().unwrap();
    let (mut desk, _rx) = session(linux());
    let list = |desk: &Desk| matches!(desk.board().dialog, Some(Dialog::Snapshots { .. }));
    told(
        &mut desk,
        Event::Ask(Ask::Vm("tahoe".into(), VmCommand::Snapshots)),
    );
    assert!(list(&desk), "{:?}", desk.board().dialog);
    told(&mut desk, Event::Ask(Ask::TakeSnapshot));
    let form = desk.board().dialog;
    assert!(matches!(form, Some(Dialog::Form { .. })), "{form:?}");
    told(&mut desk, Event::Ask(Ask::Close));
    assert!(list(&desk));
    told(&mut desk, Event::Ask(Ask::Close));
    assert_eq!(desk.board().dialog, None);
}
