use super::super::nvram::tests::{config, made};
use super::super::tests::{carried_a, enabled, image_of_config, on_reims_vgpu, qcow2, set_entries};
use super::super::{read_file, renew, renew_keeping, renew_with_sip, sip_changed};
use super::*;
use crate::testenv::Env;
use crate::vm::{ImageFormat, Vm};
use std::path::{Path, PathBuf};

const ON: &str = "<data>\n\t\t\t\tAAAAAA==\n\t\t\t\t</data>";
/// 0x67, as guides have it and reims-util's `--disable-sip` writes it.
const DISABLED: &str = "<data>\n\t\t\t\tZwAAAA==\n\t\t\t\t</data>";

/// A config.plist as reims-util writes one, its csr-active-config `value`, loading `kexts`.
fn plist(value: &str, kexts: &str) -> String {
    let text = config(&made("-v")).replace(ON, value);
    assert!(text.contains(value));
    text.replacen("<array></array>", &format!("<array>{kexts}</array>"), 1)
}

/// The raw image of [`plist`], which loads the guest's kexts as an image of the user's own that a
/// merge can take does, with another build of A.kext.
fn image(value: &str) -> Vec<u8> {
    image_of_config(&plist(value, &set_entries()), b"another build", &[])
}

/// A VM whose image is `image`, with a stand-in reims-util that makes one whose csr-active-config
/// is `makes`, and records its arguments in the file returned.
fn vm(env: &Env, image: &[u8], format: ImageFormat, makes: &str) -> (Vm, PathBuf) {
    let root = &env.root;
    let kexts = enabled("A.kext") + &enabled("B.kext");
    let new = image_of_config(&plist(makes, &kexts), carried_a(), &[]);
    std::fs::write(root.join("made.img"), qcow2(&new)).unwrap();
    let args = root.join("args");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > {args}\n\
         while [ \"$1\" != -o ]; do shift; done\ncp {made} \"$2\"\n\
         echo '{{\"event\":\"done\",\"result\":{{}}}}'\n",
        args = crate::testenv::sh(&args),
        made = crate::testenv::sh(&root.join("made.img")),
    );
    let util = crate::testenv::program(&root.join("reims-util"), &script);
    env.set("REIMS_CTL_UTIL", &util);
    let dir = root.join("vm");
    std::fs::create_dir_all(&dir).unwrap();
    (on_reims_vgpu(&dir, image, format), args)
}

fn sip_of(vm: &Vm) -> Sip {
    let q = vm.config.q35.as_ref().unwrap();
    let image = vm.path(&q.opencore);
    Config::read(&image, q.opencore_format).unwrap().sip()
}

/// The protection is on where NVRAM's csr-active-config sets no bit, or is not there, off where it
/// sets each bit that guides have people set, more with them or not, and any other value is told as
/// it is.
#[test]
fn an_images_protection_is_its_csr_active_config() {
    let read = |value: &str| Config::parse(plist(value, "").as_bytes()).unwrap().sip();
    let on = [
        "<data>AAAAAA==</data>",
        "<data></data>",
        "<data>AAA=</data>",
    ];
    for value in on {
        assert_eq!(read(value), Sip::On, "{value}");
    }
    let none = plist(ON, "").replace(&format!("<key>csr-active-config</key>\n\t\t\t\t{ON}"), "");
    assert!(!none.contains("<key>csr-active-config"));
    assert_eq!(Config::parse(none.as_bytes()).unwrap().sip(), Sip::On);
    assert_eq!(Sip::On.changed(), None);
    // What `--sip off` writes, 0x6F, which csrutil status in macOS 26 calls disabled, as it doesn't
    // 0x67.
    let off = read(OFF_WRITTEN);
    assert_eq!((off.changed().as_deref(), off), (Some("off"), Sip::Off));
    assert_eq!(OFF, [0x6F, 0, 0, 0]);
    for (value, says) in [
        ("<data>ZwAAAA==</data>", "off"),
        // 0x7F, and 0x867, which leaves the sealed system volume open too.
        ("<data>fwAAAA==</data>", "off"),
        ("<data>ZwgAAA==</data>", "off"),
        (
            "<data>AwgAAA==</data>",
            "changed (csr-active-config 03080000)",
        ),
        (
            "<string>g</string>",
            "changed (its csr-active-config is not data)",
        ),
    ] {
        assert_eq!(read(value).changed().as_deref(), Some(says), "{value}");
    }
}

/// `--sip off` makes an image with the protection off, and so does every renewal after it that
/// names none, a start's too, until `--sip on`.
#[test]
fn off_lasts_through_renewals_until_on() {
    let env = Env::new("sip-lasts");
    let (mut vm, _) = vm(&env, &image(ON), ImageFormat::Raw, ON);
    let mut quiet = |_: &str| {};

    let said = renew(&mut vm, None, &mut quiet).unwrap();
    assert!(!said.contains("Integrity"), "{said}");
    assert_eq!((sip_of(&vm), sip_changed(&vm)), (Sip::On, None));

    let said = renew_with_sip(&mut vm, None, Some(false), &mut quiet).unwrap();
    let off = "; System Integrity Protection is off from its next start";
    assert!(said.ends_with(off), "{said}");
    assert_eq!(
        (sip_of(&vm), sip_changed(&vm)),
        (Sip::Off, Some("off".into()))
    );

    // Asked for again, as the interface does; and a start's, which keeps the old image beside it.
    let again = [renew, renew_keeping].map(|renew| renew(&mut vm, None, &mut quiet).unwrap());
    for said in again {
        let stays = "; System Integrity Protection stays off";
        assert!(said.ends_with(stays), "{said}");
        assert_eq!(sip_of(&vm), Sip::Off);
    }

    let said = renew_with_sip(&mut vm, None, Some(true), &mut quiet).unwrap();
    let on = "; System Integrity Protection is on from its next start";
    assert!(said.ends_with(on), "{said}");
    let said = renew(&mut vm, None, &mut quiet).unwrap();
    assert!(!said.contains("Integrity"), "{said}");
    assert_eq!(sip_of(&vm), Sip::On);
}

/// A value someone wrote into the image by hand stays as written, one for off or any other,
/// through a renewal that makes the image new; `--sip` replaces it.
#[test]
fn a_hand_edited_value_is_kept() {
    let env = Env::new("sip-hand");
    let longer = "<data>AwgAAAAAAAAAAAAAAAAAAAAAAAA=</data>";
    for value in [
        "<data>ZwAAAA==</data>",
        "<data>fwAAAA==</data>",
        "<data>AwgAAA==</data>",
        longer,
        "<string>g</string>",
    ] {
        for (image, format) in [
            (image(value), ImageFormat::Raw),
            (qcow2(&image(value)), ImageFormat::Qcow2),
        ] {
            let (mut vm, _) = vm(&env, &image, format, ON);
            let hand = sip_of(&vm);
            assert_ne!(hand, Sip::On, "{value}");
            let said = renew(&mut vm, None, &mut |_| {}).unwrap();
            assert_eq!(sip_of(&vm), hand, "{value}");
            let stays = format!("Protection stays {}", hand.changed().unwrap());
            assert!(said.ends_with(&stays), "{said}");
            // The rest is the new image's.
            let q = vm.config.q35.as_ref().unwrap();
            let read = read_file(
                &vm.path(&q.opencore),
                q.opencore_format,
                "EFI/OC/config.plist",
            );
            let kexts = enabled("A.kext") + &enabled("B.kext");
            let mut now = Config::parse(&read.unwrap().unwrap()).unwrap().0;
            let mut new = Config::parse(plist(ON, &kexts).as_bytes()).unwrap().0;
            for config in [&mut now, &mut new] {
                let [nvram, add, guid, key] = CSR;
                (config.get_mut(nvram).unwrap().as_dictionary_mut())
                    .and_then(|d| d.get_mut(add)?.as_dictionary_mut())
                    .and_then(|d| d.get_mut(guid)?.as_dictionary_mut())
                    .and_then(|d| d.remove(key))
                    .unwrap();
            }
            assert_eq!(now, new, "{value}");
            renew_with_sip(&mut vm, None, Some(false), &mut |_| {}).unwrap();
            assert_eq!(sip_of(&vm), Sip::Off, "{value}");
        }
    }
}

/// A start's renewal that keeps an image of the user's own, replacing only the guest's kexts in
/// it, keeps its config.plist and so its protection, and says what it is where it is not on.
/// `--sip` takes effect there all the same, as update-opencore makes every image new.
#[test]
fn a_merge_keeps_the_images_protection() {
    let env = Env::new("sip-merge");
    for (value, stays) in [
        (ON, None),
        (DISABLED, Some("off")),
        (
            "<data>AwgAAA==</data>",
            Some("changed (csr-active-config 03080000)"),
        ),
    ] {
        let (mut vm, args) = vm(&env, &image(value), ImageFormat::Raw, ON);
        let had = sip_of(&vm);
        let said = renew_keeping(&mut vm, None, &mut |_| {}).unwrap();
        assert!(said.contains("kept its OpenCore image"), "{said}");
        assert!(!args.exists());
        match stays {
            None => assert!(!said.contains("Integrity"), "{said}"),
            Some(stays) => assert!(
                said.ends_with(&format!("Protection stays {stays}")),
                "{said}"
            ),
        }
        assert_eq!(sip_of(&vm), had);
        for (on, now) in [(false, Sip::Off), (true, Sip::On)] {
            renew_with_sip(&mut vm, None, Some(on), &mut |_| {}).unwrap();
            assert_eq!(sip_of(&vm), now);
        }
        let _ = std::fs::remove_file(&args);
        let _ = std::fs::remove_dir_all(&vm.dir);
    }
}

/// An arm64 VM, which boots no OpenCore, keeps `--sip` in its settings, which name it only while the
/// protection is off, and is told as off then; its boot selection it has none of, and it says so.
#[test]
fn an_arm64_vm_keeps_it_in_its_settings() {
    let env = Env::new("sip-arm64");
    let dir: &Path = &env.root.join("vm");
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join(crate::vm::CONFIG_FILE),
        "name = \"t\"\nprofile = \"vmapple-arm64\"\ncpus = 2\nmemory_mib = 4096\n\
         disk = \"disk.img\"\n[vmapple]\naux = \"aux.img\"\necid = \"0x1\"\n",
    )
    .unwrap();
    let mut vm = Vm::load(dir).unwrap();
    let file = dir.join(crate::vm::CONFIG_FILE);
    assert_eq!(sip_changed(&vm), None);
    for (on, says) in [(false, "off"), (true, "on")] {
        let said = renew_with_sip(&mut vm, None, Some(on), &mut |_| {}).unwrap();
        assert_eq!(
            said,
            format!("t: System Integrity Protection is {says} from its next start")
        );
        assert_eq!(vm.config, Vm::load(dir).unwrap().config);
        assert_eq!(sip_changed(&vm), (!on).then(|| "off".into()));
        let now = std::fs::read_to_string(&file).unwrap();
        assert_eq!(now.contains("sip_off = true"), !on, "{now}");
        assert_eq!(now.contains("sip_off"), !on, "{now}");
    }
    let before = std::fs::read_to_string(&file).unwrap();
    for (picker, sip) in [(Some(true), None), (Some(true), Some(false)), (None, None)] {
        let e = renew_with_sip(&mut vm, picker, sip, &mut |_| {}).unwrap_err();
        assert_eq!(
            e.to_string(),
            "t is an arm64 VM, which boots without OpenCore: only --sip is for it"
        );
    }
    assert_eq!(std::fs::read_to_string(&file).unwrap(), before);
}

/// Where a reims-util makes its image with the protection off, though it is to be on, the image
/// replaces none.
#[test]
fn an_image_with_other_protection_than_asked_replaces_none() {
    let env = Env::new("sip-made-off");
    let old = image(DISABLED);
    let (mut vm, _) = vm(&env, &old, ImageFormat::Raw, DISABLED);
    let e = renew_with_sip(&mut vm, None, Some(true), &mut |_| {}).unwrap_err();
    let e = format!("{e:#}");
    assert!(
        e.contains("did not leave System Integrity Protection on"),
        "{e}"
    );
    assert_eq!(std::fs::read(vm.dir.join("opencore.img")).unwrap(), old);
    assert!(!vm.dir.join("opencore.new.qcow2").exists());
    assert_eq!(sip_changed(&vm), Some("off".into()));
}
