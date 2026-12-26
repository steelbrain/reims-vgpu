use super::*;
use crate::testenv::Env;

/// A made-up computer's files.
struct Computer(Env);

impl Computer {
    fn new(name: &str) -> Computer {
        Computer(Env::new(name))
    }

    fn host(&self) -> Host {
        Host::at(&self.0.root)
    }

    fn write(&self, path: &str, text: &str) {
        let path = self.0.root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, format!("{text}\n")).unwrap();
    }

    fn link(&self, to: &str, at: &str) {
        let [to, at] = [to, at].map(|path| self.0.root.join(path));
        std::fs::create_dir_all(&to).unwrap();
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(to, at).unwrap();
    }

    /// A PCI card at `at` with `ids`, its vendor's, its own and its subsystem's two, the driver
    /// `driver`, and `others` more devices in its IOMMU group. The kernel's folder of it.
    fn pci(&self, at: &str, ids: [&str; 4], driver: &str, others: usize) -> String {
        let node = format!("sys/devices/pci0000:00/{at}");
        let files = ["vendor", "device", "subsystem_vendor", "subsystem_device"];
        for (file, id) in files.iter().zip(ids) {
            self.write(&format!("{node}/{file}"), &format!("0x{id}"));
        }
        self.write(&format!("{node}/class"), "0x028000");
        self.link("sys/bus/pci", &format!("{node}/subsystem"));
        self.link(&node, &format!("sys/bus/pci/devices/{at}"));
        if !driver.is_empty() {
            let driver = format!("sys/bus/pci/drivers/{driver}");
            self.link(&driver, &format!("{node}/driver"));
        }
        let group = format!("sys/kernel/iommu_groups/{at}");
        self.link(&group, &format!("{node}/iommu_group"));
        self.link(&node, &format!("{group}/devices/{at}"));
        for other in 0..others {
            self.write(&format!("{group}/devices/0000:7f:00.{other}"), "");
        }
        node
    }

    /// The radio `name` of the device at `node`.
    fn radio(&self, name: &str, node: &str) {
        self.link(node, &format!("sys/class/ieee80211/{name}/device"));
    }

    fn at(&self, node: &str) -> std::path::PathBuf {
        std::fs::canonicalize(self.0.root.join(node)).unwrap()
    }
}

#[test]
fn a_separate_card_alone_in_its_group_is_told() {
    let of = Computer::new("card-separate");
    let card = of.pci(
        "0000:06:00.0",
        ["8086", "2723", "1a56", "1654"],
        "iwlwifi",
        0,
    );
    assert_eq!(
        place(&of.at(&card)).unwrap(),
        "subsystem 1a56:1654, a separate card, alone in its IOMMU group"
    );
}

#[test]
fn a_built_in_card_and_those_it_shares_its_group_with_are_told() {
    let of = Computer::new("card-built-in");
    let card = of.pci(
        "0000:00:14.3",
        ["8086", "a0f0", "8086", "0074"],
        "iwlwifi",
        3,
    );
    assert_eq!(
        place(&of.at(&card)).unwrap(),
        "subsystem 8086:0074, built into the computer (Intel CNVi), with 3 other devices in its \
         IOMMU group"
    );
    let card = of.pci(
        "0000:00:14.4",
        ["8086", "51f0", "8086", "0094"],
        "iwlwifi",
        1,
    );
    let said = place(&of.at(&card)).unwrap();
    assert!(
        said.ends_with(", with 1 other device in its IOMMU group"),
        "{said}"
    );
}

#[test]
fn only_intel_s_known_numbers_are_told_apart() {
    assert_eq!(built("14c3:0616"), "a separate card");
    // Another maker's number that is one of Intel's built-in ones.
    assert_eq!(built("14c3:a0f0"), "a separate card");
    assert_eq!(built("8086:2725"), "a separate card");
    assert_eq!(built("8086:7e40"), "built into the computer (Intel CNVi)");
    assert_eq!(built("8086:ffff"), "separate or built in: not known");
    assert!(!BUILT_IN.iter().any(|id| SEPARATE.contains(id)));
}

#[test]
fn what_a_card_s_folder_does_not_say_is_not_known() {
    let of = Computer::new("card-unknown");
    let node = "sys/devices/pci0000:00/0000:02:00.0";
    of.write(&format!("{node}/vendor"), "0x14c3");
    of.write(&format!("{node}/device"), "0x7902");
    assert_eq!(
        place(&of.at(node)).unwrap(),
        "subsystem not known, a separate card, in no IOMMU group"
    );
    // A group whose devices can't be read.
    of.link("sys/kernel/iommu_groups/9", &format!("{node}/iommu_group"));
    let said = place(&of.at(node)).unwrap();
    assert!(said.ends_with(", its IOMMU group not known"), "{said}");
}

#[test]
fn a_usb_card_has_no_place_on_pci() {
    let of = Computer::new("card-usb");
    let device = "sys/devices/pci0000:00/usb1/1-2";
    of.write(&format!("{device}/idVendor"), "0bda");
    of.write(&format!("{device}/idProduct"), "8812");
    let interface = format!("{device}/1-2:1.0");
    of.link("sys/bus/usb", &format!("{interface}/subsystem"));
    of.link(
        "sys/bus/usb/drivers/rtw88_8812au",
        &format!("{interface}/driver"),
    );
    let node = of.at(&interface);
    assert_eq!(what_is(&node), "USB 0bda:8812, driver rtw88_8812au");
    assert_eq!(place(&node), None);
    // An SDIO card has files of the same names as a PCI one.
    let sdio = "sys/devices/mmc0/mmc0:0001:1";
    of.write(&format!("{sdio}/vendor"), "0x02d0");
    of.write(&format!("{sdio}/device"), "0xa9a6");
    of.link("sys/bus/sdio", &format!("{sdio}/subsystem"));
    assert_eq!(place(&of.at(sdio)), None);
}

#[test]
fn the_computer_s_kind_comes_from_its_chassis() {
    let laptop = "a laptop, tablet or handheld";
    for (chassis, said) in [
        ("8", laptop),
        ("9", laptop),
        ("10", laptop),
        ("31", laptop),
        ("3", "a desktop"),
        ("35", "a desktop"),
        ("23", "a server"),
        ("1", "not known"),
        ("2", "not known"),
        ("", "not known"),
        ("Quillbox 14", "not known"),
    ] {
        assert_eq!(kind(chassis), said, "{chassis:?}");
    }
}

#[test]
fn the_iommu_and_the_interrupts_are_told_apart_from_what_cannot_be_read() {
    let of = Computer::new("card-iommu");
    let says = |kind: &str, iommu: &str, interrupts: &str| {
        let said = computer(&of.host());
        assert_eq!(
            said,
            [
                format!("this computer, by its firmware: {kind}"),
                format!("IOMMU: {iommu}"),
                format!("devices' interrupts kept apart by it: {interrupts}"),
            ]
        );
    };
    says("not known", "not known", "not known");
    of.write("sys/class/dmi/id/chassis_type", "10");
    let laptop = "a laptop, tablet or handheld";
    says(laptop, "off, or there is none", "not known");
    of.write("sys/kernel/irq/0/chip_name", "IO-APIC");
    says(laptop, "off, or there is none", "no");
    of.write("sys/class/iommu/dmar0/x", "");
    of.write("sys/kernel/irq/30/chip_name", "PCI-MSIX-0000:06:00.0");
    says(laptop, "on", "no");
    of.write("sys/kernel/irq/31/chip_name", "IR-PCI-MSI-0000:07:00.0");
    says(laptop, "on", "for some devices only");
    of.write("sys/kernel/irq/30/chip_name", "IR-PCI-MSIX-0000:06:00.0");
    says(laptop, "on", "yes");
}

/// The host's Wi-Fi section has each card with its place, and a card without its driver.
#[test]
fn each_card_has_its_lines() {
    let of = Computer::new("card-several");
    crate::testenv::no_host_tools(&of.0);
    let none = super::super::wifi(&of.host());
    assert!(none.lines().any(|l| l == "Wi-Fi cards: none"), "{none}");
    let first = of.pci(
        "0000:06:00.0",
        ["8086", "2723", "1a56", "1654"],
        "iwlwifi",
        0,
    );
    let second = of.pci(
        "0000:07:00.0",
        ["14c3", "7902", "1a3b", "5520"],
        "mt7921e",
        1,
    );
    of.radio("phy0", &first);
    of.radio("phy1", &second);
    of.pci(
        "0000:08:00.0",
        ["8086", "2725", "8086", "0024"],
        "vfio-pci",
        0,
    );
    let says = super::super::wifi(&of.host());
    let lines: Vec<&str> = says.lines().collect();
    for pair in [
        [
            "card 1: PCI 8086:2723, driver iwlwifi",
            "  subsystem 1a56:1654, a separate card, alone in its IOMMU group",
        ],
        [
            "card 2: PCI 14c3:7902, driver mt7921e",
            "  subsystem 1a3b:5520, a separate card, with 1 other device in its IOMMU group",
        ],
        [
            "a network card of the kind Wi-Fi cards are, which has no radio here: PCI 8086:2725, \
             driver vfio-pci",
            "  subsystem 8086:0024, a separate card, alone in its IOMMU group",
        ],
    ] {
        assert!(
            lines.windows(2).any(|l| l == pair),
            "no {pair:?} in\n{says}"
        );
    }
    assert_eq!(says.matches("has no radio here").count(), 1, "{says}");
}

/// Names, addresses and serial numbers in the same folders, and in the files that are read, stay
/// out.
#[test]
fn no_name_address_or_serial_number_gets_out() {
    let of = Computer::new("card-private");
    crate::testenv::no_host_tools(&of.0);
    let card = of.pci(
        "0000:06:00.0",
        ["8086", "2723", "1a56", "1654"],
        "iwlwifi",
        1,
    );
    of.radio("phy0", &card);
    let spoilt = of.pci("0000:07:00.0", ["8086", "2725", "1a56", "1654"], "", 0);
    of.radio("phy1", &spoilt);
    for (file, text) in [
        ("net/wlx02000a0b0c0d/address", "02:00:0a:0b:0c:0d"),
        ("serial", "SER1ALNUMBER"),
        ("label", "Neverland"),
        ("subsystem_vendor", "Neverland"),
        ("subsystem_device", "02:00:0a:0b:0c:0d"),
    ] {
        of.write(&format!("{spoilt}/{file}"), text);
    }
    for (file, text) in [
        ("product_name", "Quillbox 14"),
        ("product_serial", "SER1ALNUMBER"),
        ("chassis_serial", "SER1ALNUMBER"),
        ("board_name", "Quillboard"),
        ("chassis_type", "Quillbox 14"),
    ] {
        of.write(&format!("sys/class/dmi/id/{file}"), text);
    }
    of.write("sys/class/iommu/Neverland/x", "");
    of.write("sys/kernel/irq/30/chip_name", "IR-Neverland");
    of.write("sys/kernel/irq/30/actions", "Quillbox");
    let says = super::super::wifi(&of.host());
    for private in [
        "02:00:0a",
        "02000a",
        "SER1AL",
        "Neverland",
        "Quill",
        "0000:0",
        "7f:00",
    ] {
        assert!(!says.contains(private), "{private:?} in\n{says}");
    }
    assert!(
        says.contains("subsystem not known, a separate card"),
        "{says}"
    );
    assert!(says.contains("this computer, by its firmware: not known"));
}
