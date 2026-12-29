//! The commands that reims-ctl's own sentences name for the person to run in a terminal, so that
//! the window can offer to copy each: "add yourself to the kvm group (sudo usermod -aG kvm $USER)
//! and log in again".

/// What `sudo` runs in the sentences: elsewhere the word is no command's ("a reims-ctl run with
/// sudo leaves it").
const PROGRAMS: &[&str] = &[
    "apt",
    "chown",
    "dnf",
    "do-release-upgrade",
    "modprobe",
    "pacman",
    "sysctl",
    "usermod",
    "zypper",
];
/// The words of the sentence that a command ends before.
const AFTER: &[&str] = &["and", "for", "from", "or", "then", "to", "turns", "which"];

/// The commands in `said`, each once, in their order: each line after the first that is one, whole,
/// and those within a sentence.
pub fn of(said: &str) -> Vec<String> {
    let mut all: Vec<String> = Vec::new();
    let mut add = |command: &str| {
        if !command.is_empty() && !all.iter().any(|c| c == command) {
            all.push(command.to_string());
        }
    };
    for (i, line) in said.lines().map(str::trim).enumerate() {
        let own = ["echo '", "printf '", "sudo "];
        if i > 0 && own.iter().any(|c| line.starts_with(c)) {
            add(line);
            continue;
        }
        let mut at = 0;
        while let Some(rest) = line.get(at..).filter(|r| !r.is_empty()) {
            let word = at == 0 || line[..at].ends_with([' ', '(']);
            let command = if word && starts(rest) {
                whole(rest)
            } else {
                ""
            };
            add(command);
            let next = rest.chars().next().map_or(1, char::len_utf8);
            at += command.len().max(next);
        }
    }
    all
}

/// `said` without the commands it names, for where [`of`] shows those below it: "add yourself to
/// the kvm group and log in again", and "…that this Mac doesn't have, mesa: run brew install mesa"
/// ends in "mesa.".
pub fn sentence(said: &str) -> String {
    let all = of(said);
    let own = |line: &str| all.iter().any(|c| c == line.trim());
    let mut s = (said.lines().enumerate())
        .filter(|(i, line)| *i == 0 || !own(line))
        .map(|(_, line)| line)
        .collect::<Vec<_>>()
        .join("\n");
    for c in &all {
        let last = s.strip_suffix('.').unwrap_or(&s).strip_suffix(c.as_str());
        if let Some(before) = last.and_then(|b| b.strip_suffix(": run ")) {
            s = format!("{before}.");
            continue;
        }
        if let Some(before) = last.filter(|b| b.to_lowercase().ends_with("run ")) {
            s = format!("{before}this:");
            continue;
        }
        if let Some(before) = last.and_then(|b| b.strip_suffix(": ")) {
            s = format!("{before}:");
            continue;
        }
        for (named, this) in [
            (format!(" ({c})"), ""),
            (format!("un {c}"), "un this"),
            (format!("then {c}"), "then run this"),
            (format!("with {c}"), "with this"),
            (format!("({c}"), "(this"),
        ] {
            s = s.replace(&named, this);
        }
    }
    s
}

/// Whether a command begins where `rest` does.
fn starts(rest: &str) -> bool {
    let program = |r: &str| PROGRAMS.contains(&ended(r.split(' ').next().unwrap_or(r)));
    rest.starts_with("echo 0 | sudo tee ")
        || rest.starts_with("brew install ")
        || rest.strip_prefix("sudo ").is_some_and(program)
}

/// The command that `rest` begins with, without what the sentence goes on with; empty where a quote
/// in it never closes.
fn whole(rest: &str) -> &str {
    let (mut from, mut end, mut quoted) = (0, 0, false);
    for word in rest.split(' ') {
        if !quoted && (AFTER.contains(&word) || word.starts_with('(')) {
            break;
        }
        quoted ^= word.matches('\'').count() % 2 == 1;
        let bare = if quoted { word } else { ended(word) };
        end = from + bare.len();
        if bare.len() < word.len() {
            break;
        }
        from += word.len() + 1;
    }
    if quoted { "" } else { rest[..end].trim_end() }
}

/// `word` without the marks that end the command in its sentence: a stop, or the bracket closed
/// that the command stands in.
fn ended(word: &str) -> &str {
    let bare = word.trim_end_matches([',', ';', ':', '.']);
    let open = |c: char| bare.matches(c).count();
    if bare.ends_with(')') && open(')') > open('(') {
        return ended(&bare[..bare.len() - 1]);
    }
    bare
}

#[cfg(test)]
mod tests {
    use super::{of, sentence};
    use crate::disks::{HostDisk, fix, user};
    use crate::host::{Arch, Host, Os, Profile, kvm_fix};
    use crate::{install, runtime};
    use std::io::{Error, ErrorKind};

    #[track_caller]
    fn names(said: &str, commands: &[&str]) {
        assert_eq!(of(said), commands, "{said}");
    }

    /// A sentence leaves out the commands that are shown below it.
    #[test]
    fn a_command_shown_below_its_sentence_is_not_in_it_too() {
        let short = |said: &str, to: &str| assert_eq!(sentence(said), to);
        short("it lacks mesa: run brew install mesa", "it lacks mesa.");
        short(
            "install Homebrew (https://brew.sh), then run brew install glib mesa",
            "install Homebrew (https://brew.sh), then run this:",
        );
        short(
            "Install Homebrew, then run brew install mesa.",
            "Install Homebrew, then run this:",
        );
        short(
            "run brew install mesa vulkan-loader (VMs run on mesa's driver)",
            "run this (VMs run on mesa's driver)",
        );
        short(
            "add yourself to the kvm group (sudo usermod -aG kvm $USER) and log in again",
            "add yourself to the kvm group and log in again",
        );
        short(
            "add them to apt's sources, then sudo apt install -t trixie-backports linux-image-amd64, \
             and restart",
            "add them to apt's sources, then run this, and restart",
        );
        short(
            "Load it with sudo modprobe udmabuf, and keep it",
            "Load it with this, and keep it",
        );
        short(
            "load KVM (sudo modprobe kvm_intel, or kvm_amd on an AMD CPU)",
            "load KVM (this, or kvm_amd on an AMD CPU)",
        );
        short(
            "give it to you:\nsudo chown $USER /dev/sdb",
            "give it to you:",
        );
        short(
            "give it to you: sudo chown $USER /dev/sdb",
            "give it to you:",
        );
        short("nothing to run", "nothing to run");
    }

    /// Every sentence of reims-ctl's own that names a command for this computer, as the code that
    /// says it makes it.
    #[test]
    fn each_command_is_copied_whole_and_alone() {
        let linux = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let denied = || Error::from(ErrorKind::PermissionDenied);
        let missing = || Error::from(ErrorKind::NotFound);
        let join = "sudo usermod -aG kvm $USER";
        names(kvm_fix(linux, &denied()), &[join]);
        names(kvm_fix(linux, &missing()), &["sudo modprobe kvm_intel"]);

        let image = if cfg!(target_arch = "aarch64") {
            "arm64"
        } else {
            "amd64"
        };
        let kernel = |release: &str| runtime::newer_kernel(release).unwrap();
        names(
            &kernel("ID=debian\nVERSION_ID=\"13\"\n"),
            &[&format!(
                "sudo apt install -t trixie-backports linux-image-{image}"
            )],
        );
        names(
            &kernel("ID=ubuntu\nVERSION_ID=\"24.04\"\n"),
            &["sudo do-release-upgrade"],
        );
        let ttl = "echo 0 | sudo tee /sys/kernel/mm/lru_gen/min_ttl_ms";
        names(&runtime::min_ttl_fix(false), &[ttl]);
        names(&runtime::min_ttl_fix(true), &[]);
        let load = "sudo modprobe udmabuf";
        let kvm = |gid| Some((gid, "kvm".to_string()));
        names(&runtime::udmabuf_message(&missing(), None, false), &[load]);
        for (e, group, command) in [
            (missing(), kvm(36), load),
            (denied(), kvm(0), join),
            (denied(), kvm(36), join),
        ] {
            names(&runtime::udmabuf_message(&e, group, true), &[command]);
        }
        let node = std::path::Path::new("/dev/dri/renderD128");
        for gid in [0, 105] {
            names(
                &runtime::render_node_message(node, gid, "render", true),
                &["sudo usermod -aG render $USER"],
            );
        }
        let note = runtime::map_count_note(65_530, 8192, Profile::Q35X86_64, 4096).unwrap();
        let (_, raise) = runtime::max_map_count(8192, Profile::Q35X86_64, 4096);
        names(
            &note,
            &[&format!("sudo sysctl -w vm.max_map_count={raise}")],
        );
    }

    /// The packages that a distribution, or Homebrew, has of what is missing.
    #[test]
    fn each_install_is_copied_whole_and_alone() {
        let driver = |id: &str| install::vulkan_packages(&format!("ID={id}\n")).unwrap();
        names(&driver("ubuntu"), &["sudo apt install mesa-vulkan-drivers"]);
        names(
            &driver("fedora"),
            &["sudo dnf install vulkan-loader mesa-vulkan-drivers"],
        );
        names(
            &driver("arch"),
            &[
                "sudo pacman -S --needed vulkan-icd-loader vulkan-radeon",
                "sudo pacman -S --needed vulkan-icd-loader vulkan-intel",
            ],
        );
        names(
            &driver("opensuse"),
            &[
                "sudo zypper install libvulkan1 libvulkan_radeon",
                "sudo zypper install libvulkan1 libvulkan_intel",
            ],
        );
        let lack = |library: &str, id: &str| {
            let list = "- libepoxy.so.0 [libepoxy0]\n";
            install::packages_note("QEMU", &[library.to_string()], list, &format!("ID={id}\n"))
        };
        let epoxy = "libepoxy.so.0";
        for (id, command) in [
            ("ubuntu", "sudo apt install libepoxy0"),
            ("fedora", "sudo dnf install 'libepoxy.so.0()(64bit)'"),
            ("opensuse", "sudo zypper install 'libepoxy.so.0()(64bit)'"),
            ("arch", "sudo pacman -S --needed libepoxy"),
        ] {
            names(&lack(epoxy, id), &[command]);
        }
        names(&lack("libnew.so.1", "arch"), &["sudo pacman -Fy"]);
        #[cfg(unix)]
        {
            let nowhere = std::path::Path::new("/nowhere/qemu/bin/qemu-system-aarch64");
            let (ok, said) = crate::cli::mac_vulkan_check(nowhere);
            assert!(!ok);
            names(&said, &["brew install mesa vulkan-loader"]);
        }
    }

    /// A disk's udev rule is written by one line and applied by the next, each whole.
    #[test]
    fn a_disk_s_commands_are_its_lines() {
        let mut d = HostDisk {
            kernel: "sdb".into(),
            path: "/dev/disk/by-id/ata-X_1".into(),
            bytes: 1,
            name: "X".into(),
            loop_file: None,
            devs: vec![(8, 16)],
            uses: vec![],
        };
        let said = format!("tahoe: X can't be opened: {}", fix(&d));
        let lines: Vec<&str> = said.lines().skip(1).map(str::trim).collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("echo 'SUBSYSTEM==") && lines[0].ends_with(".rules"));
        assert!(lines[1].starts_with("sudo udevadm") && lines[1].ends_with("udevadm settle"));
        names(&said, &lines);
        d.path = "/dev/loop7".into();
        d.loop_file = Some("/x.img".into());
        names(&fix(&d), &[&format!("sudo chown {} /dev/loop7", user())]);
    }

    #[test]
    fn a_word_is_no_command() {
        names("a reims-ctl run with sudo leaves it", &[]);
        names("with sudo, brew or nothing at all", &[]);
        names("sudo is not installed", &[]);
        names(
            "Make it yours: sudo chown -R me '/a dir to  keep/it (1)'. Then",
            &["sudo chown -R me '/a dir to  keep/it (1)'"],
        );
        names("Make it yours: sudo chown -R me '/a dir", &[]);
    }
}
