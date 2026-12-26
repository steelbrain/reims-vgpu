//! Boards of a computer that is not this one, for the desktop interface's tests and pictures: an
//! x86-64 Linux computer of 8 cores of two threads each and 64 GB with a VM that takes its first install, whose files
//! do not exist. Their forms are the ones the interface opens.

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
    let cores = crate::create::HostCores {
        performance: 8,
        efficiency: 0,
    };
    crate::create::on_a_host_of(cores, 16, 64 << 10);
    let host = Host {
        os: Os::Linux,
        arch: crate::host::Arch::X86_64,
    };
    let (tx, _) = channel();
    let mut app = App::with(host);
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

/// The list of the VM's snapshots, which has none yet, and the question of the first one's name.
pub fn snapshots() -> [Board; 2] {
    let mut desk = desk();
    let (vm, items) = ("tahoe".to_string(), Vec::new());
    desk.app.overlay = Some(Overlay::Snapshots {
        vm: vm.clone(),
        items: items.clone(),
        choice: 0,
    });
    let list = desk.board();
    (desk.app).snapshots_key(KeyCode::Char('t').into(), vm, items, 0);
    [list, desk.board()]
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

/// What the window says of a computer of `os` whose lines reims-ctl doctor has as `lines`.
pub fn checks(os: Os, lines: &[&str]) -> Vec<Check> {
    let arch = match os {
        Os::Mac => crate::host::Arch::Aarch64,
        _ => crate::host::Arch::X86_64,
    };
    let lines: Vec<String> = lines.iter().map(ToString::to_string).collect();
    checks::checks_of(Host { os, arch }, &lines)
}

/// `reims-ctl doctor`'s lines on an x86-64 Linux computer that has all a VM needs, but as `other`
/// has them.
pub fn doctor(other: &[&'static str]) -> Vec<&'static str> {
    let what = |l: &str| l[4..].trim().split(": ").next().map(String::from);
    let mut lines = vec![
        "ok   host: Linux on x86-64, runs q35-x86_64 and vmapple-arm64 VMs",
        "ok   files: settings in ~/.config/reims-ctl, VMs and QEMU in ~/.local/share/reims-ctl",
        "ok   cpu: AMD Ryzen 7 8745H w/ Radeon 780M Graphics, with AVX2",
        "ok   qemu: /home/ada/.local/share/reims-ctl/qemu/bin/qemu-system-x86_64 (11.2.0)",
        "ok   audio backends: pipewire, pa, alsa (default pipewire)",
        "ok   qemu for vmapple-arm64 VMs: /home/ada/.local/share/reims-ctl/qemu/bin/\
         qemu-system-aarch64 (11.2.0)",
        "ok   audio backends: pipewire, pa, alsa (default pipewire)",
        "ok   ambrosia: 0.4.1 is not downloaded yet: an arm64 VM's start downloads it",
        "ok   arm64 bundle: the arm64 guest's kexts and the device's module for Ambrosia",
        "ok   release: 2026-12-25.0a1b2c3, following the weekly releases",
        "ok   kernel: Linux 7.2",
        "ok   /dev/kvm: usable",
        "ok   /dev/udmabuf: usable",
        "ok   vm.max_map_count: 1048576",
        "ok   lru_gen min_ttl_ms: 0",
        "ok   vulkan: AMD Radeon 780M Graphics (RADV PHOENIX) (integrated, radeon_icd.json); \
         llvmpipe (LLVM 22.1.0, 256 bits) (cpu, lvp_icd.json)",
        "ok   usb: 3 devices to pass through (reims-ctl usb)",
        "ok   desktop session: found",
        "ok   reims-util: /home/ada/.local/bin/reims-util (reims-util 2026-12-25.03cc8f5)",
    ];
    for l in &mut lines {
        if let Some(o) = other.iter().find(|o| what(o) == what(l)) {
            *l = o;
        }
    }
    lines
}
