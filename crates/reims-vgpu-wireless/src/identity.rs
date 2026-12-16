//! What the device presents as itself: its PCI identity, the chip's own identity on its internal
//! bus, the codes its one-time-programmable memory (OTP) answers, and its BARs' sizes. The guest's
//! driver picks its firmware from these, so they are the device's identity as much as its PCI ID.

/// The PCI vendor ID the device presents.
pub const PCI_VENDOR_ID: u16 = 0x14e4;

/// The PCI class the device presents: a network controller, of the "other" kind (class 0x02,
/// subclass 0x80, interface 0).
pub const PCI_CLASS: u32 = 0x02_8000;

/// The size of BAR 0, the chip's registers ([`crate::backplane`]).
pub const REGISTERS_SIZE: u64 = 0x8000;

/// The size of BAR 2, the window onto the chip's RAM ([`crate::memory`]).
pub const MEMORY_SIZE: u64 = 0x40_0000;

/// The module, vendor and version codes the device's OTP presents, as space-separated `key=value`
/// pairs: the module code `M`, the vendor code `V` and the module's version `m`.
pub const OTP_CODES: &str = "M=HRPN V=m m=7.9";

/// The identity the host gives the device at its creation: the PCI device ID and subsystem, and
/// the chip's number and revision, which its chip-common core answers on the chip's bus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    /// The PCI device ID.
    pub pci_device_id: u16,
    /// The PCI subsystem vendor ID.
    pub subsystem_vendor_id: u16,
    /// The PCI subsystem ID.
    pub subsystem_id: u16,
    /// The chip's number, as its chip-common core answers it.
    pub chip_id: u16,
    /// The chip's revision, as its chip-common core answers it.
    pub chip_revision: u8,
}

/// The byte that ends the OTP's list of records. A 0x00 byte where a record's type would be is
/// padding, with no length byte, and a reader of the list skips it.
const OTP_END: u8 = 0xff;

/// The OTP's contents: one vendor record holding [`OTP_CODES`], then the end of the list,
/// [`OTP_END`]. The OTP is a list of records, each a type byte, a length byte and that many bytes;
/// the vendor record's first four bytes are a header of zeros, ahead of the codes.
pub fn otp_image() -> Vec<u8> {
    /// The type byte of the vendor record that carries the codes.
    const VENDOR_RECORD: u8 = 0x15;
    let codes = OTP_CODES.as_bytes();
    let mut out = vec![VENDOR_RECORD, 0];
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(codes);
    let len = u8::try_from(out.len() - 2).unwrap_or(u8::MAX);
    out[1] = len;
    out.push(OTP_END);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vendor record's length covers its header and the codes, and the end of the list
    /// follows it
    #[test]
    fn otp_image_holds_the_codes_in_one_record() {
        let otp = otp_image();
        assert_eq!(otp[0], 0x15);
        assert_eq!(usize::from(otp[1]), 4 + OTP_CODES.len());
        assert_eq!(&otp[6..6 + OTP_CODES.len()], OTP_CODES.as_bytes());
        assert_eq!(&otp[6 + OTP_CODES.len()..], &[OTP_END]);
    }

    /// A reader that walks the list, skipping a 0x00 byte where a type would be, stopping at
    /// [`OTP_END`] and reading any other byte as a record's type ahead of its length byte, finds
    /// the vendor record alone and stops at the image's last byte, short of the zeros that reads
    /// past the image answer
    #[test]
    fn otp_image_walks_to_its_end_through_one_record() {
        /// The padding byte a reader skips.
        const PAD: u8 = 0x00;
        let otp = otp_image();
        let mut records = Vec::new();
        let mut at = 0;
        let end = loop {
            let Some(&kind) = otp.get(at) else {
                break None;
            };
            match kind {
                PAD => at += 1,
                OTP_END => break Some(at),
                _ => {
                    let len = usize::from(otp[at + 1]);
                    let body = otp
                        .get(at + 2..at + 2 + len)
                        .expect("the record fits in the image");
                    records.push((kind, body.to_vec()));
                    at += 2 + len;
                }
            }
        };
        assert_eq!(
            end,
            Some(otp.len() - 1),
            "the end of the list is the image's last byte"
        );
        assert_eq!(records.len(), 1, "one record");
        let (kind, body) = &records[0];
        assert_eq!(*kind, 0x15, "the vendor record");
        assert_eq!(&body[..4], &[0, 0, 0, 0], "its header");
        assert_eq!(&body[4..], OTP_CODES.as_bytes(), "its codes");
    }
}
