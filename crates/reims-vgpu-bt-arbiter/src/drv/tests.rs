use super::{
    Driver, NAME, NO_QUESTION, READ_INFO, SUPPORTED_ALTSETTINGS, SWITCH_ALTSETTING, SWITCH_FAILED,
    alts, command, narrowband,
};
use reims_vgpu_wireless::bluetooth::h4;

/// A driver packet's bytes after its kind byte: HCI Drv's Command Complete of `opcode` with
/// `status` and `data`.
fn complete(opcode: u16, status: u8, data: &[u8]) -> Vec<u8> {
    let len = u16::try_from(data.len() + 3).unwrap();
    let mut out = vec![0x01, 0x00];
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&opcode.to_le_bytes());
    out.push(status);
    out.extend_from_slice(data);
    out
}

/// A driver packet's bytes after its kind byte: HCI Drv's Command Status of `opcode`.
fn status(opcode: u16, status: u8) -> Vec<u8> {
    let [lo, hi] = opcode.to_le_bytes();
    vec![0x00, 0x00, 0x03, 0x00, lo, hi, status]
}

/// Read Info's return data from a driver named `name` with `commands`.
fn info(name: &str, commands: &[u16]) -> Vec<u8> {
    let mut out = name.as_bytes().to_vec();
    out.resize(NAME, 0);
    out.extend_from_slice(&u16::try_from(commands.len()).unwrap().to_le_bytes());
    for c in commands {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

/// A driver command's H4 bytes are its kind byte, its opcode and its parameters' length, then
/// its parameters (hci_drv.h, struct hci_drv_cmd_hdr).
#[test]
fn driver_commands_are_framed() {
    assert_eq!(command(READ_INFO, &[]), vec![h4::DRV, 0, 0, 0, 0]);
    assert_eq!(
        command(SWITCH_ALTSETTING, &[6]),
        vec![h4::DRV, 0x01, 0x04, 0x01, 0x00, 6]
    );
}

/// Supported Altsettings' answer is read as btusb writes it (btusb.c:4011-4021): its count, then
/// that many settings, each at most 6; a setting past 6 is left out, and a count past the data
/// reads what is there.
#[test]
fn alternate_settings_are_read_as_btusb_answers_them() {
    assert_eq!(alts(&[3, 0, 1, 6]), 0b0100_0011);
    assert_eq!(alts(&[6, 0, 1, 2, 3, 4, 5]), 0b0011_1111);
    assert_eq!(alts(&[0]), 0);
    assert_eq!(alts(&[]), 0);
    assert_eq!(alts(&[2, 7, 255]), 0);
    assert_eq!(alts(&[5, 1]), 0b10);
    assert_eq!(alts(&[1, 2, 3]), 0b100, "only the counted settings");
}

/// btusb is asked its alternate settings once it named itself, and they are known from its
/// answer.
#[test]
fn btusb_is_asked_its_alternate_settings() {
    let (mut d, ask) = Driver::start();
    assert_eq!(ask, command(READ_INFO, &[]));
    assert!(!d.known());
    let named = complete(READ_INFO, 0, &info("btusb", &[0x0000, 0x0400, 0x0401]));
    assert_eq!(
        d.answered(&named),
        Ok(Some(command(SUPPORTED_ALTSETTINGS, &[])))
    );
    assert!(!d.known());
    let settings = complete(SUPPORTED_ALTSETTINGS, 0, &[6, 0, 1, 2, 3, 4, 5]);
    assert_eq!(d.answered(&settings), Ok(None));
    assert_eq!(d, Driver::Known(Some(0b0011_1111)));
    assert_eq!(d.alts(), Some(0b0011_1111));
}

/// The driver-specific commands mean what each driver makes them mean, so a driver other than
/// btusb, one with no HCI Drv (Unknown Command), and a failed answer are asked nothing more, and
/// R's settings stay unknown.
#[test]
fn a_driver_other_than_btusb_is_asked_nothing_more() {
    for answer in [
        complete(READ_INFO, 0, &info("btintel_pcie", &[0x0000])),
        complete(READ_INFO, 0, &info("btusbx", &[0x0000])),
        status(READ_INFO, 0x02),
        complete(READ_INFO, 0x01, &info("btusb", &[0x0000])),
    ] {
        let (mut d, _) = Driver::start();
        assert_eq!(d.answered(&answer), Ok(None), "{answer:02x?}");
        assert_eq!(d, Driver::Known(None));
        assert_eq!(d.alts(), None);
    }
    let (mut d, _) = Driver::start();
    d.answered(&complete(READ_INFO, 0, &info("btusb", &[])))
        .unwrap();
    assert_eq!(d.answered(&status(SUPPORTED_ALTSETTINGS, 0x02)), Ok(None));
    assert_eq!(d, Driver::Known(None));
}

/// A packet that answers no question in flight (another command's answer, an answer after the
/// last, an event HCI Drv does not have) changes nothing.
#[test]
fn a_driver_packet_to_no_question_changes_nothing() {
    let (mut d, _) = Driver::start();
    let settings = complete(SUPPORTED_ALTSETTINGS, 0, &[1, 6]);
    assert_eq!(d.answered(&settings), Err(NO_QUESTION));
    assert_eq!(d.answered(&[0x07, 0x00, 0x00, 0x00]), Err(NO_QUESTION));
    assert_eq!(d, Driver::Naming);
    d.answered(&complete(READ_INFO, 0, &info("other", &[])))
        .unwrap();
    assert_eq!(d.answered(&settings), Err(NO_QUESTION));
    assert_eq!(d, Driver::Known(None));
}

/// Narrowband speech alone is told where R has alternate settings and not wideband speech's
/// (6); an R with 6, with no isochronous interface or whose settings are unknown keeps
/// transparent SCO.
#[test]
fn narrowband_where_r_has_settings_and_not_6() {
    assert!(narrowband(Some(0b0011_1111)));
    assert!(narrowband(Some(0b0000_1011)), "Realtek's 3 among them");
    assert!(!narrowband(Some(0b0111_1111)));
    assert!(!narrowband(Some(0b0100_0000)));
    assert!(!narrowband(Some(0)));
    assert!(!narrowband(None));
}

/// A Switch Altsetting's answer is taken once btusb told R's settings, and its failure counted;
/// a driver that told none answers no question with one.
#[test]
fn a_switch_answer_is_taken_and_its_failure_counted() {
    let mut d = Driver::Known(Some(0b0111_1111));
    assert_eq!(d.answered(&status(SWITCH_ALTSETTING, 0)), Ok(None));
    let failed = d.answered(&status(SWITCH_ALTSETTING, 0x03));
    assert_eq!(failed, Err(SWITCH_FAILED));
    assert_eq!(d, Driver::Known(Some(0b0111_1111)));
    let mut other = Driver::Known(None);
    let stray = other.answered(&status(SWITCH_ALTSETTING, 0));
    assert_eq!(stray, Err(NO_QUESTION));
}
