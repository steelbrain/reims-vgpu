use super::{advertising, csr_clone};

/// A version answer: HCI version, revision, LMP version (the HCI one again), company and LMP
/// subversion.
fn version(hci_version: u8, revision: u16, company: u16, build: u16) -> [u8; 8] {
    let [r0, r1] = revision.to_le_bytes();
    let [c0, c1] = company.to_le_bytes();
    let [b0, b1] = build.to_le_bytes();
    [hci_version, r0, r1, hci_version, c0, c1, b0, b1]
}

/// The kernel's fake-CSR rule, row by row: a CSR controller whose revision and build differ, or
/// whose build is older than the version it claims, is a clone; a genuine one, or another
/// company's, is not.
#[test]
fn csr_clones_are_known_by_their_version_answer() {
    assert!(!csr_clone(&version(6, 0x22bb, 10, 0x22bb)), "genuine 4.0");
    assert!(!csr_clone(&version(1, 0x0073, 10, 0x0073)), "genuine 1.1");
    assert!(
        csr_clone(&version(9, 0x2312, 10, 0x22bb)),
        "revision and build differ"
    );
    assert!(
        csr_clone(&version(2, 0x0073, 10, 0x0073)),
        "a 1.1 build as 1.2"
    );
    assert!(
        csr_clone(&version(3, 0x0529, 10, 0x0529)),
        "a 1.2 build as 2.0"
    );
    assert!(
        csr_clone(&version(4, 0x0c5c, 10, 0x0c5c)),
        "a 2.0 build as 2.1"
    );
    assert!(
        csr_clone(&version(5, 0x1899, 10, 0x1899)),
        "a 2.1 build as 3.0"
    );
    assert!(
        csr_clone(&version(7, 0x22bb, 10, 0x22bb)),
        "a 4.0 build as 4.1"
    );
    assert!(!csr_clone(&version(9, 0x2312, 2, 0x22bb)), "not CSR's");
}

/// The advertising commands: legacy advertising's, and the extended and periodic sets'.
#[test]
fn advertising_commands_are_legacy_extended_and_periodic() {
    for op in [
        0x2006_u16, 0x2007, 0x2008, 0x2009, 0x200a, 0x2035, 0x2039, 0x203d, 0x2040,
    ] {
        assert!(advertising(op), "{op:#06x}");
    }
    for op in [0x2005_u16, 0x200b, 0x200c, 0x2041, 0x2042, 0x2043, 0x0c1a] {
        assert!(!advertising(op), "{op:#06x}");
    }
}
