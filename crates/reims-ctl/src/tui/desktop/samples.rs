//! Boards of a computer that is not this one, for the desktop interface's tests and pictures: an
//! x86-64 Linux computer with a VM that takes its first install, whose files do not exist. Their
//! forms are the ones the interface opens.

use super::*;

const GUEST: &str = r#"
    name = "tahoe"
    profile = "q35-x86_64"
    cpus = 6
    memory_mib = 12288
    disk = "disk.qcow2"
    [q35]
    opencore = "opencore.qcow2"
    firmware_code = "OVMF_CODE.fd"
    firmware_vars = "OVMF_VARS.fd"
    disk_controller = "nvme"
    installer = "/installers/macOS-Tahoe-26-online-installer.dmg"
"#;

pub(super) fn desk() -> Desk {
    let host = Host {
        os: Os::Linux,
        arch: crate::host::Arch::X86_64,
    };
    let (tx, _) = channel();
    let mut app = App::with(host);
    app.qemu = Some("QEMU 11.2.0".into());
    app.gpus = Some(Vec::new());
    app.ipsw_catalog = Some(Ok(Vec::new()));
    let macos = |name: &str, slug: &str| reims_util::Version {
        name: format!("macOS {name}"),
        slug: slug.into(),
    };
    app.macos_versions = Some(Ok(vec![
        macos("Tahoe 26", "tahoe"),
        macos("Sequoia 15", "sequoia"),
        macos("Sonoma 14", "sonoma"),
        macos("Ventura 13", "ventura"),
        macos("Monterey 12", "monterey"),
        macos("Big Sur 11", "big-sur"),
    ]));
    let dir = PathBuf::from("/vms/tahoe");
    app.rows = vec![VmRow {
        name: "tahoe".into(),
        dir: dir.clone(),
        vm: (toml::from_str(GUEST).map_err(|e| e.to_string())).map(|config| Vm { dir, config }),
        pid: None,
        paused: None,
        reset: None,
        problems: None,
    }];
    app.table.select(Some(0));
    let mut desk = Desk::new(app, tx);
    desk.no_update = None;
    desk
}

/// The VM, with nothing open: its disk, which does not exist, as a create makes one.
pub fn vm() -> Board {
    let mut board = desk().board();
    for more in board.vms.iter_mut().filter_map(|c| c.more.as_mut()) {
        if let Some(guide) = &mut more.guide {
            guide.erase = None;
        }
    }
    board
}

/// The form of a new VM of the [`Kind`] of the id `kind`.
pub fn create(kind: &'static str) -> Board {
    let mut desk = desk();
    let profile = Profile::supported_on(desk.app.host)
        .iter()
        .find(|p| p.id() == kind);
    if let Some(p) = profile {
        desk.app.open_create_form(*p);
    }
    desk.board()
}

/// The VM's settings.
pub fn settings() -> Board {
    let mut desk = desk();
    desk.app.open_edit();
    desk.board()
}

/// The VM's settings with audio on and a microphone and a speaker pinned to host devices, for the
/// picture of the Microphone and Speaker rows (the window and the terminal share this form).
pub fn settings_audio() -> Board {
    let mut desk = desk();
    if let Ok(vm) = &mut desk.app.rows[0].vm {
        vm.config.audio.input = crate::vm::AudioStream::Device("Yeti Stereo Microphone".into());
        vm.config.audio.output = crate::vm::AudioStream::Device("Studio Display Speakers".into());
    }
    desk.app.open_edit();
    desk.board()
}
