use super::{
    COMPANIES, Claims, ENHANCED_SETUP, GUEST_BREDR, GUEST_CLASSIC, GUEST_INQUIRY, GUEST_SCO,
    advertising, company, csr_clone,
};
use crate::arbiter::Stack;
use crate::bits;
use crate::hci;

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

/// The company rules are one table, one row per company, each with the kernel's rule it follows
/// and marked inferred; a company with no row has none.
#[test]
fn company_rules_are_one_table_of_inferred_rows() {
    let ids: Vec<u16> = COMPANIES.iter().map(|c| c.id).collect();
    assert_eq!(ids, vec![70, 29, 69, 93, 2, 15]);
    for c in &COMPANIES {
        let file = c.source.split(':').next().unwrap_or("");
        assert!(file.ends_with(".c") && file.starts_with("bt"), "{}", c.name);
        assert!(c.inferred, "{}", c.name);
        assert_eq!(company(c.id), Some(c));
    }
    for id in [70, 29, 69] {
        assert!(!company(id).unwrap().enhanced_setup, "{id}");
    }
    for id in [93, 2, 15] {
        assert!(company(id).unwrap().enhanced_setup, "{id}");
    }
    for id in [0, 10, 0xffff] {
        assert_eq!(company(id), None, "{id}");
    }
}

/// Claims of R with every command and the version of `company`, its rules applied.
fn ruled(company: u16) -> Claims {
    let mut c = Claims {
        version: version(0x0c, 0x0100, company, 0x0100),
        commands: [0xff; 64],
        ..Claims::default()
    };
    c.company_rules();
    c
}

/// Enhanced Setup Synchronous Connection is kept only for a company whose row keeps it; a
/// company with no row gets the conservative claim, and nothing else is taken out.
#[test]
fn enhanced_setup_is_kept_only_by_a_row_that_keeps_it() {
    for id in [93, 2, 15] {
        assert!(ruled(id).has(ENHANCED_SETUP), "{id}");
    }
    for id in [70, 29, 69, 0, 0xffff] {
        let c = ruled(id);
        assert!(!c.has(ENHANCED_SETUP), "{id}");
        let mut want = [0xffu8; 64];
        want[29] &= !0x08;
        assert_eq!(c.commands, want, "{id}");
    }
}

/// A row that keeps the command passes R's own bit through: it never tells a stack of a command
/// R does not claim.
#[test]
fn a_row_that_keeps_enhanced_setup_never_adds_it() {
    for id in [93, 2, 15] {
        let mut c = Claims {
            version: version(0x0c, 0x0100, id, 0x0100),
            ..Claims::default()
        };
        c.company_rules();
        assert!(!c.has(ENHANCED_SETUP), "{id}");
        assert_eq!(c.commands, [0u8; 64], "{id}");
    }
}

/// Narrowband takes transparent SCO out of page 0 alone.
#[test]
fn narrowband_takes_out_transparent_sco_alone() {
    let mut c = Claims {
        features: [[0xff; 8]; 3],
        ..Claims::default()
    };
    assert!(c.transparent());
    c.narrowband();
    assert!(!c.transparent());
    let mut want = [[0xffu8; 8]; 3];
    want[0][2] = 0xf7;
    assert_eq!(c.features, want);
}

/// The guest is told of BR/EDR's settings it keeps in a view of its own where R has them and
/// their bits are known, all but the two the specification no longer has; the host is told
/// R's.
#[test]
fn the_guest_is_told_its_br_edr_settings_where_r_has_them() {
    let all = Claims {
        commands: [0xff; 64],
        ..Claims::default()
    };
    let guest = all.commands_for(Stack::Guest);
    let mut known = 0;
    for op in GUEST_BREDR {
        assert_eq!(
            bits::has(&guest, op),
            bits::position(op).is_some(),
            "{op:#06x}"
        );
        if bits::position(op).is_some() {
            known += 1;
        }
    }
    assert_eq!(known, 46);
    for op in [0x0c21_u16, 0x0c22] {
        assert!(!bits::has(&guest, op), "{op:#06x}");
    }
    for op in [
        0x0c01_u16, 0x0c1a, 0x0c13, 0x0c24, 0x0c52, 0x0c56, 0x0c5b, 0x080f, 0x0c3a,
    ] {
        assert!(bits::has(&guest, op), "{op:#06x}");
    }
    assert_eq!(all.commands_for(Stack::Host), [0xff; 64]);
    let mut lacking = all.clone();
    lacking.clear(0x0c63);
    assert!(!bits::has(&lacking.commands_for(Stack::Guest), 0x0c63));
    let none = Claims::default().commands_for(Stack::Guest);
    assert_eq!(none, [0; 64]);
}

/// Read Buffer Size tells each stack its own share of R's BR/EDR packets, in both layouts:
/// with LE's own pool, the guest two of eight and the host six; with a shared pool, the same.
/// Below four, the guest is told none. Of R's one SCO packet, the host is told it.
#[test]
fn each_stack_is_told_its_own_br_edr_share() {
    for (le_buffers, acl, host, guest) in [
        ([0xfb, 0x00, 8], 8, 6, 2),
        ([0x00, 0x00, 0], 8, 6, 2),
        ([0xfb, 0x00, 8], 3, 3, 0),
        ([0xfb, 0x00, 8], 7, 6, 1),
    ] {
        let [lo, hi] = u16::to_le_bytes(acl);
        let c = Claims {
            buffers: [0xfd, 0x03, 64, lo, hi, 1, 0],
            le_buffers,
            ..Claims::default()
        };
        for (stack, n) in [(Stack::Host, host), (Stack::Guest, guest)] {
            let read = hci::Command {
                opcode: 0x1005,
                params: Vec::new(),
            };
            let answer = c.answer(stack, &read).unwrap();
            let sco = u8::from(stack == Stack::Host);
            assert_eq!(
                answer,
                vec![0, 0xfd, 0x03, 64, n, 0, sco, 0],
                "{acl} {stack:?}"
            );
        }
    }
}

/// The guest is told of its classic links' commands where R has them and their bits are known,
/// all but Park State and Exit Park State, which the specification no longer has.
#[test]
fn the_guest_is_told_its_classic_commands_where_r_has_them() {
    let all = Claims {
        commands: [0xff; 64],
        ..Claims::default()
    };
    let guest = all.commands_for(Stack::Guest);
    let mut known = 0;
    for op in GUEST_CLASSIC {
        assert_eq!(
            bits::has(&guest, op),
            bits::position(op).is_some(),
            "{op:#06x}"
        );
        if bits::position(op).is_some() {
            known += 1;
        }
    }
    assert_eq!(known, 47);
    for op in [
        0x0405_u16, 0x0409, 0x040b, 0x0411, 0x0413, 0x042c, 0x0803, 0x080b,
    ] {
        assert!(bits::has(&guest, op), "{op:#06x}");
    }
    for op in [0x0805_u16, 0x0806] {
        assert!(!bits::has(&guest, op), "{op:#06x}");
    }
}

/// The guest is told of its inquiry and remote name commands where R has them, and of none R
/// lacks.
#[test]
fn the_guest_is_told_its_inquiry_commands_where_r_has_them() {
    let all = Claims {
        commands: [0xff; 64],
        ..Claims::default()
    };
    let guest = all.commands_for(Stack::Guest);
    for op in GUEST_INQUIRY {
        assert!(bits::position(op).is_some(), "{op:#06x}");
        assert!(bits::has(&guest, op), "{op:#06x}");
        let mut lacking = all.clone();
        lacking.clear(op);
        let told = lacking.commands_for(Stack::Guest);
        assert!(!bits::has(&told, op), "{op:#06x}");
    }
}

/// Read Buffer Size tells each stack its own share of R's SCO packets: the guest half, rounded
/// down, where R has two or more, and the host the rest; the guest is told its synchronous
/// link commands only where its share is not 0.
#[test]
fn each_stack_is_told_its_own_sco_share() {
    for (n, host, guest) in [(0u8, 0u8, 0u8), (1, 1, 0), (2, 1, 1), (3, 2, 1), (8, 4, 4)] {
        let c = Claims {
            commands: [0xff; 64],
            buffers: [0xfd, 0x03, 64, 8, 0, n, 0],
            ..Claims::default()
        };
        for (stack, want) in [(Stack::Host, host), (Stack::Guest, guest)] {
            let read = hci::Command {
                opcode: 0x1005,
                params: Vec::new(),
            };
            let answer = c.answer(stack, &read).unwrap();
            assert_eq!(answer[6..], [want, 0], "{n} {stack:?}");
        }
        assert_eq!(c.guest_sco(), guest > 0, "{n}");
        let told = c.commands_for(Stack::Guest);
        for op in GUEST_SCO {
            assert!(bits::position(op).is_some(), "{op:#06x}");
            assert_eq!(bits::has(&told, op), guest > 0, "{n} {op:#06x}");
        }
    }
}
