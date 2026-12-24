//! Which of the host's adapters the service takes as R, and the record it keeps of it.
//!
//! A virtual machine shows its guest the adapter's address, and a guest's stack may keep its
//! pairings with the address they were made under: macOS deletes them all where it starts under
//! another. The kernel numbers its controllers in the order they come, which can change from one
//! boot of the host to the next. So the service records the address of the adapter it takes
//! first, in the file [`FILE`] of its state directory, and takes that adapter from then on,
//! whatever its number; while it is not there, the first one, the record kept for its return.
//! Every user may read the file: reims-ctl gives a VM the same adapter's address by the same
//! rule, whose cases, `adapter-rule.txt`, the tests of both read.

/// A Bluetooth address in HCI's byte order, least significant first.
pub type Address = [u8; 6];

/// The record's name in the service's state directory.
pub const FILE: &str = "adapter";

/// The name, in the same directory, of the file that says how many advertising sets a guest gets
/// on the adapter the service took last ([`guest_sets`]).
pub const GUEST_SETS: &str = "guest-sets";

/// The index of the adapter to take of `found`, the host's real adapters, each its index and its
/// address where the kernel gives one: the one recorded as `recorded`, or else the first.
pub fn choose(found: &[(u16, Option<Address>)], recorded: Option<Address>) -> Option<u16> {
    let indexes = |of: fn(Option<Address>, Option<Address>) -> bool| {
        let taken = found.iter().filter(move |(_, a)| of(*a, recorded));
        taken.map(|(index, _)| *index).min()
    };
    indexes(|a, recorded| recorded.is_some() && a == recorded).or_else(|| indexes(|_, _| true))
}

/// Whether `address` is an adapter's: neither all zeros, which the kernel gives for one it has
/// not set up, nor all ones.
pub fn is_address(address: Address) -> bool {
    address != [0; 6] && address != [0xff; 6]
}

/// The record's bytes for `address`: its six bytes in lower-case hexadecimal, the most
/// significant first, with colons between them and a newline after.
pub fn record(address: Address) -> String {
    let [f, e, d, c, b, a] = address;
    format!("{a:02x}:{b:02x}:{c:02x}:{d:02x}:{e:02x}:{f:02x}\n")
}

/// The bytes of [`GUEST_SETS`]: the adapter's `address` as [`record`] writes it, a space, and
/// `sets`, how many advertising sets a guest that uses them gets on it: 0 where the guest is not
/// told of LE Extended Advertising there. Every user may read it too: reims-ctl has macOS use
/// extended advertising only on an adapter that has a set for the guest, as macOS scans over LE no
/// more where it finds none.
pub fn guest_sets(address: Address, sets: u8) -> String {
    format!("{} {sets}\n", record(address).trim_end())
}

/// The address `bytes` record, where they are [`record`]'s for one.
pub fn recorded(bytes: &[u8]) -> Option<Address> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut address = Address::default();
    let mut parts = text.strip_suffix('\n')?.split(':');
    for byte in address.iter_mut().rev() {
        *byte = u8::from_str_radix(parts.next()?, 16).ok()?;
    }
    (is_address(address) && record(address).as_bytes() == bytes).then_some(address)
}

#[cfg(test)]
mod tests {
    use super::{Address, choose, guest_sets, record, recorded};

    /// The address `text` names, in the record's form but for its newline; None for a dash.
    fn named(text: &str) -> Option<Address> {
        (text != "-").then(|| recorded(format!("{text}\n").as_bytes()).unwrap())
    }

    /// Every case of the rule that the service and reims-ctl share.
    #[test]
    fn the_recorded_adapter_is_taken_or_else_the_first() {
        let cases = include_str!("../adapter-rule.txt")
            .lines()
            .filter(|l| !l.starts_with('#'));
        let mut n = 0;
        for case in cases {
            let parts: Vec<&str> = case.split('|').map(str::trim).collect();
            let [found, record, taken] = parts[..] else {
                panic!("three parts: {case}");
            };
            let found: Vec<(u16, Option<Address>)> = found
                .split_whitespace()
                .map(|one| {
                    let (index, address) = one.split_once('=').unwrap();
                    (index.parse().unwrap(), named(address))
                })
                .collect();
            let want = (taken != "-").then(|| taken.parse().unwrap());
            assert_eq!(choose(&found, named(record)), want, "{case}");
            n += 1;
        }
        assert_eq!(n, 10);
    }

    /// What reims-ctl reads: the address, a space, the count and a line's end.
    #[test]
    fn a_guests_sets_are_told_with_their_adapters_address() {
        let address = [0x0a, 0x1b, 0x2c, 0x3d, 0x4e, 0x5f];
        assert_eq!(guest_sets(address, 11), "5f:4e:3d:2c:1b:0a 11\n");
        assert_eq!(guest_sets(address, 0), "5f:4e:3d:2c:1b:0a 0\n");
    }

    /// A record is read back as it was written, and no other bytes are one.
    #[test]
    fn a_record_has_one_form() {
        let address = [0x0a, 0x1b, 0x2c, 0x3d, 0x4e, 0x5f];
        assert_eq!(record(address), "5f:4e:3d:2c:1b:0a\n");
        assert_eq!(recorded(record(address).as_bytes()), Some(address));
        for bad in [
            "",
            "\n",
            "5f:4e:3d:2c:1b:0a",
            "5F:4E:3D:2C:1B:0A\n",
            "5f:4e:3d:2c:1b\n",
            "5f:4e:3d:2c:1b:0a:00\n",
            "5f:4e:3d:2c:1b:0a\n\n",
            " 5f:4e:3d:2c:1b:0a\n",
            "5f:4e:3d:2c:1b:+a\n",
            "5f-4e-3d-2c-1b-0a\n",
            "00:00:00:00:00:00\n",
            "ff:ff:ff:ff:ff:ff\n",
        ] {
            assert_eq!(recorded(bad.as_bytes()), None, "{bad:?}");
        }
        assert_eq!(recorded(&[0xff, 0xfe]), None);
    }
}
