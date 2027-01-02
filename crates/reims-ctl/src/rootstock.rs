//! Rootstock (<https://github.com/steelbrain/rootstock>), which runs arm64 VMs on an x86-64 host in
//! TCG's place ([`crate::engine`]): the release whose monitor goes with the QEMU that
//! scripts/install-ctl.sh builds.
//!
//! The monitor is the program that Rootstock runs in the VM, beside the guest. scripts/rootstock.sh
//! reads the release from here, checks it, and puts the monitor and its licence texts into QEMU's
//! `share/qemu`, where that QEMU finds it, the same file on Linux and on Windows: so an update replaces both together, and a release
//! archive carries both. It is always a published release, never a commit. Where it can't be had, as
//! when an old version of reims-ctl is installed long after, the install goes on without it, and arm64
//! VMs run on TCG.

/// The release's archive.
pub const URL: &str = "https://github.com/steelbrain/rootstock/releases/download/v0.1.0-beta.10/rootstock-0.1.0-beta.10-x86_64.tar.gz";
/// Its SHA-256.
pub const SHA256: &str = "3161640930f18a0a1c58198267c74393407eb57c9c7369ef5f3ce9b836dc1dd4";
/// The version of what the monitor and QEMU share, which QEMU's `accel/rootstock` has to be of too.
pub const ABI: u32 = 8;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::testenv::Env;
    use std::path::Path;
    use std::process::Command;

    /// `scripts/rootstock.sh` with `args`: what it says on its output and its errors.
    fn script(args: &[&Path]) -> (String, String) {
        let at = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/rootstock.sh");
        let out = Command::new("bash").arg(at).args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let text = |b: &[u8]| String::from_utf8_lossy(b).trim().to_string();
        (text(&out.stdout), text(&out.stderr))
    }

    /// The pin names one release by its version, and a whole SHA-256.
    #[test]
    fn the_pin_names_a_release() {
        let (_, tail) = URL.split_once("/releases/download/v").unwrap();
        let (version, name) = tail.split_once('/').unwrap();
        assert_eq!(name, format!("rootstock-{version}-x86_64.tar.gz"));
        assert!(SHA256.len() == 64 && SHA256.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(SHA256, SHA256.to_lowercase());
        assert_ne!(ABI, 0);
    }

    /// QEMU looks for the monitor in its data folder, which is share/qemu by itself on Linux alone:
    /// for Windows its source names share. An install there says share/qemu too, as it, the packing
    /// of a release and [`crate::engine`] put the monitor there or read it from there.
    #[test]
    fn a_windows_qemu_keeps_its_data_where_the_monitor_goes() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let install = std::fs::read_to_string(root.join("scripts/install-ctl.sh")).unwrap();
        let (_, windows) = install.split_once("PLATFORM=windows-x86_64\n").unwrap();
        let (windows, _) = windows.split_once("\n    ;;\n").unwrap();
        let (_, configure) = windows.split_once("QEMU_CONFIGURE=(").unwrap();
        assert!(configure.contains("--with-suffix=qemu"), "{configure}");
        assert!(install.contains("rootstock.rs\" \"$STAGE$PREFIX/share/qemu\"\n"));
    }

    /// QEMU is configured with Rootstock only where its source has the option, as it ends on one it
    /// doesn't know, and on Windows only where it has the part for Windows, as it ends without it.
    #[test]
    fn a_qemu_without_the_option_is_not_given_it() {
        let env = Env::new("rootstock-option");
        let on = |platform: &str| script(&[Path::new("option"), &env.root, platform.as_ref()]).0;
        let option = || on("linux-x86_64");
        assert_eq!(option(), "");
        let options = env.root.join("meson_options.txt");
        std::fs::write(&options, "option('kvm', type: 'feature')\n").unwrap();
        assert_eq!(option(), "");
        std::fs::write(&options, "option('rootstock', type: 'feature')\n").unwrap();
        assert_eq!(option(), "--enable-rootstock");
        assert_eq!(on("windows-x86_64"), "");
        let accel = env.root.join("accel/rootstock");
        std::fs::create_dir_all(&accel).unwrap();
        std::fs::write(accel.join("rootstock-windows.c"), "").unwrap();
        assert_eq!(on("windows-x86_64"), "--enable-rootstock");
        assert_eq!(option(), "--enable-rootstock");
    }

    /// The monitor and its licence texts are put beside QEMU's firmware from the release that is
    /// pinned. Where that can't be downloaded, or is another, nothing is, and one line says why.
    #[test]
    fn the_monitor_is_the_pinned_releases_or_none() {
        let env = Env::new("rootstock-monitor");
        let release = env.root.join("rootstock-1-x86_64");
        for (file, text) in [
            ("monitor/monitor.bin", "the monitor"),
            ("LICENSE", "a licence"),
            ("THIRD-PARTY.txt", "a list"),
            ("spec/LICENSE-ARM", "Arm's licence"),
            ("bin/run-user", "a program"),
        ] {
            let at = release.join(file);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(at, text).unwrap();
        }
        let archive = env.root.join("r.tar.gz");
        let made = (Command::new("tar").arg("-C").arg(&env.root))
            .arg("-czf")
            .arg(&archive)
            .arg("rootstock-1-x86_64")
            .status();
        assert!(made.unwrap().success());
        let sum = Command::new("sha256sum").arg(&archive).output().unwrap();
        let sum = String::from_utf8(sum.stdout).unwrap();
        let sum = sum.split(' ').next().unwrap().trim_start_matches('\\');

        let pin = env.root.join("pin.rs");
        let share = env.root.join("share");
        std::fs::create_dir(&share).unwrap();
        let put = |archive: &Path, sum: &str| {
            // A URL takes no space, and the tests' directory can have one.
            let archive: String = (archive.to_str().unwrap().bytes())
                .map(
                    |b| match b.is_ascii_alphanumeric() || b"/-._".contains(&b) {
                        true => char::from(b).to_string(),
                        false => format!("%{b:02X}"),
                    },
                )
                .collect();
            let text = format!(
                "pub const URL: &str = \"file://{}\";\npub const SHA256: &str = \"{sum}\";\n",
                archive
            );
            std::fs::write(&pin, text).unwrap();
            script(&[Path::new("monitor"), &pin, &share]).1
        };
        let names = || {
            let mut names: Vec<_> = (std::fs::read_dir(&share).unwrap())
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        };

        let gone = put(&env.root.join("none"), sum);
        assert!(gone.contains("could not be downloaded from"), "{gone}");
        let other = put(&archive, &"0".repeat(64));
        assert!(other.contains("is not the release"), "{other}");
        for said in [gone, other] {
            let last = said.lines().last().unwrap();
            assert!(last.starts_with("arm64 VMs will run on TCG"), "{said}");
        }
        assert!(names().is_empty(), "{:?}", names());

        // Again over the one that is there, which keeps its bytes under another name.
        for _ in 0..2 {
            assert_eq!(put(&archive, sum), "");
            assert_eq!(names(), ["rootstock", "rootstock.bin"]);
        }
        let said = script(&[Path::new("monitor"), &pin, &share]).0;
        assert!(said.starts_with("==> Downloading Rootstock "), "{said}");
        let read = |f: &str| std::fs::read_to_string(share.join(f)).unwrap();
        assert_eq!(read("rootstock.bin"), "the monitor");
        assert_eq!(read("rootstock/spec/LICENSE-ARM"), "Arm's licence");
        assert!(!share.join("rootstock/bin").exists());
    }
}
