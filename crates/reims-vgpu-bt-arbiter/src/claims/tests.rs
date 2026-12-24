use super::{
    COMPANIES, Claims, ENHANCED_SETUP, EXTENDED, GUEST_BREDR, GUEST_CLASSIC, GUEST_INQUIRY,
    GUEST_SCO, PAGES, advertising, company, csr_clone,
};
use crate::arbiter::Stack;
use crate::bits;
use crate::hci::{self, Command};
use reims_vgpu_wireless::bluetooth::sharing;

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
/// with LE's own pool, the guest two of eight and the host six; with a shared pool, the guest
/// two and the host five, the eighth being told the guest as LE's.
/// Below four, the guest is told none. Of R's one SCO packet, the host is told it.
#[test]
fn each_stack_is_told_its_own_br_edr_share() {
    for (le_buffers, acl, host, guest) in [
        ([0xfb, 0x00, 8], 8, 6, 2),
        ([0x00, 0x00, 0], 8, 5, 2),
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

/// LE Read Buffer Size never tells the guest a pool of no packets where it may have an LE link:
/// where LE shares the BR/EDR pool, whether R says so by its length or its count, the guest is
/// told one packet, of R's LE length or else BR/EDR's, at most 251 bytes. The host is told R's
/// own answer there.
#[test]
fn the_guest_is_told_an_le_packet_of_a_shared_pool() {
    let read = hci::Command {
        opcode: 0x2002,
        params: Vec::new(),
    };
    for (r, acl_len, acl, guest) in [
        ([0, 0, 0], [0x36, 0x01], 10, [0xfb, 0, 1]),
        ([0, 0, 0], [0x40, 0x00], 8, [0x40, 0, 1]),
        ([0xfb, 0, 0], [0xfd, 0x03], 8, [0xfb, 0, 1]),
        ([0x1b, 0, 0], [0xfd, 0x03], 4, [0x1b, 0, 1]),
        ([0, 0, 0], [0xfd, 0x03], 3, [0xfb, 0, 0]),
        ([0x1b, 0, 15], [0xfd, 0x03], 8, [0x1b, 0, 7]),
    ] {
        let mut features = [[0; 8]; 3];
        features[0][4] = 0x40;
        let c = Claims {
            features,
            buffers: [acl_len[0], acl_len[1], 64, acl, 0, 1, 0],
            le_buffers: r,
            ..Claims::default()
        };
        assert!(c.has_le());
        let told = c.answer(Stack::Guest, &read).unwrap();
        assert_eq!(told[1..], guest, "{r:?} {acl}");
        let host = c.answer(Stack::Host, &read).unwrap();
        let count = if r[2] == 0 { 0 } else { r[2] - guest[2] };
        assert_eq!(host[1..], [r[0], r[1], count], "{r:?} {acl}");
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

/// The LE features by bit, each with the commands the specification ties to it (volume 6, part
/// B, 4.6; volume 4, part E, 3.1), but for the reads of the controller's own figures.
const LE_FEATURES: [(u8, &[u16]); 36] = [
    (0, &[0x2019, 0x201a, 0x201b]),
    (1, &[0x2020, 0x2021]),
    (2, &[]),
    (3, &[0x2016]),
    (4, &[0x0c7b, 0x0c7c]),
    (5, &[0x2022, 0x2023, 0x2024, 0x202f]),
    (6, &[0x2027, 0x2028, 0x2029, 0x202a, 0x202d, 0x202e, 0x204e]),
    (7, &[]),
    (8, &[0x2030, 0x2031, 0x2032]),
    (9, &[]),
    (10, &[]),
    (11, &[0x2030, 0x2031, 0x2032]),
    (
        12,
        &[
            0x2036, 0x2037, 0x2038, 0x2039, 0x203a, 0x203b, 0x203c, 0x203d, 0x2041, 0x2042, 0x2043,
        ],
    ),
    (13, &[0x203e, 0x203f, 0x2040, 0x2044, 0x2045, 0x2046]),
    (14, &[]),
    (15, &[]),
    (16, &[]),
    (17, &[0x2054, 0x2056]),
    (18, &[0x2055, 0x2057, 0x2058]),
    (19, &[0x2051, 0x2052, 0x2058]),
    (20, &[0x2053, 0x2058]),
    (21, &[0x2058]),
    (22, &[0x2058]),
    (23, &[0x2058]),
    (24, &[0x205a, 0x205b]),
    (25, &[0x205c, 0x205d]),
    (26, &[0x206d]),
    (27, &[]),
    (28, &[0x2060, 0x2062, 0x2064, 0x2065, 0x206e, 0x206f]),
    (29, &[0x2060, 0x2066, 0x2067, 0x206e, 0x206f]),
    (30, &[0x2060, 0x2068, 0x206a, 0x206e, 0x206f]),
    (31, &[0x206b, 0x206c, 0x206e, 0x206f]),
    (32, &[0x2074]),
    (33, &[0x2076, 0x2077, 0x207a]),
    (34, &[0x2076, 0x2077, 0x207a]),
    (35, &[0x2078, 0x2079]),
];

/// The guest is told no LE feature without the commands the specification ties to it, whatever
/// R has: a controller with every feature and command there is, one with every feature and the
/// commands a Bluetooth 5.2 adapter for laptops named, and that adapter's own features, with
/// which macOS asked for `LE Read Buffer Size [v2]` and, not told of it, left the adapter off.
/// The host is told R's own.
#[test]
fn the_guest_is_told_an_le_feature_with_its_commands_alone() {
    let laptop = [0xfd, 0xfd, 0xff, 0xff, 0x0e, 0, 0, 0];
    let mut named = [0; 64];
    named[..40].copy_from_slice(&[
        0xbf, 0xff, 0xfb, 0x01, 0xcc, 0xff, 0xaf, 0xff, 0x3f, 0x3f, 0x78, 0x1b, 0xf2, 0x0f, 0xe8,
        0xde, 0x38, 0x77, 0x8d, 0xdf, 0x1c, 0x00, 0x04, 0x00, 0x60, 0xf7, 0xff, 0xf7, 0x0f, 0x10,
        0x00, 0x00, 0x0e, 0xc0, 0xf9, 0x7b, 0xfe, 0xe3, 0x80, 0x04,
    ]);
    let read = Command {
        opcode: 0x2003,
        params: Vec::new(),
    };
    for (le_features, commands, sets) in [
        ([0xff; 8], [0xff; 64], 4),
        ([0xff; 8], [0xff; 64], 1),
        ([0xff; 8], named, 4),
        ([0xff; 8], [0; 64], 4),
        (laptop, named, 4),
        (laptop, [0xff; 64], 4),
    ] {
        let claims = Claims {
            le_features,
            commands,
            sets,
            ..Claims::default()
        };
        let host = claims.answer(Stack::Host, &read).unwrap();
        assert_eq!(host[1..], le_features);
        let told = claims.answer(Stack::Guest, &read).unwrap();
        let told = u64::from_le_bytes(told[1..].try_into().unwrap());
        assert_eq!(told & !u64::from_le_bytes(le_features), 0);
        let has = claims.commands_for(Stack::Guest);
        for bit in (0..64).filter(|bit| told & (1_u64 << bit) != 0) {
            let (_, needs) = LE_FEATURES
                .iter()
                .find(|(b, _)| u32::from(*b) == bit)
                .unwrap_or_else(|| panic!("feature {bit} is told and has no row"));
            for &op in *needs {
                // The arbiter's alone, as the constant's own comment says.
                let known = op == 0x202e || !sharing::shared(op);
                assert!(known || bits::has(&has, op), "feature {bit}: {op:#06x}");
            }
        }
    }
    let whole = Claims {
        le_features: laptop,
        commands: [0xff; 64],
        sets: 4,
        ..Claims::default()
    };
    let told = whole.answer(Stack::Guest, &read).unwrap();
    assert_eq!(told, [0, 0x4d, 0x84, 0x01, 0x08, 0, 0, 0, 0]);
}

/// The guest is told no LE feature whose events a macOS guest's LE event mask, the subevents 1
/// to 5, leaves out, nor a command of one: the connection parameters request, the data packet
/// length extension, the extended filter policies, the 2M and Coded PHYs, extended advertising
/// and channel selection algorithm #2. The host is told all of them.
#[test]
fn the_guest_is_told_no_le_feature_whose_events_macos_does_not_ask_for() {
    let all = Claims {
        le_features: [0xff; 8],
        commands: [0xff; 64],
        sets: 4,
        ..Claims::default()
    };
    let read = Command {
        opcode: 0x2003,
        params: Vec::new(),
    };
    let of = |stack| {
        let told = all.answer(stack, &read).unwrap();
        u64::from_le_bytes(told[1..].try_into().unwrap())
    };
    assert_eq!(of(Stack::Host), u64::MAX);
    for bit in [1, 5, 7, 8, 11, 12, 13, 14] {
        assert_eq!(of(Stack::Guest) & (1_u64 << bit), 0, "feature {bit}");
    }
    let told = all.commands_for(Stack::Guest);
    let others = [
        0x2020, 0x2021, 0x2022, 0x2023, 0x2024, 0x202f, 0x2030, 0x2031, 0x2032, 0x2041, 0x2042,
        0x2043,
    ];
    for op in others.into_iter().chain(0x2035..=0x203d_u16) {
        assert!(!bits::has(&told, op), "{op:#06x}");
        assert!(bits::has(&all.commands_for(Stack::Host), op), "{op:#06x}");
    }
}

/// A guest that uses advertising sets is told of LE Extended Advertising with all of its commands,
/// and of nothing else beside what every guest is told; and of none of it where R lacks one of the
/// commands or has no set for the guest, where the count written down for reims-ctl is 0 too.
#[test]
fn a_guest_that_uses_advertising_sets_is_told_all_of_extended_advertising_or_none() {
    let all = Claims {
        le_features: [0xff; 8],
        commands: [0xff; 64],
        sets: 4,
        ..Claims::default()
    };
    let told = |claims: &Claims, uses_sets| {
        let claims = Claims {
            uses_sets,
            ..claims.clone()
        };
        let read = Command {
            opcode: 0x2003,
            params: Vec::new(),
        };
        let features = claims.answer(Stack::Guest, &read).unwrap();
        let features = u64::from_le_bytes(features[1..].try_into().unwrap());
        (features, claims.commands_for(Stack::Guest))
    };
    let (features, mut commands) = told(&all, false);
    for op in EXTENDED {
        bits::set(&mut commands, op);
    }
    assert_eq!(told(&all, true), (features | 1 << 12, commands));
    assert_eq!(all.guest_sets(), 3);
    let one = Claims {
        sets: 1,
        ..all.clone()
    };
    let without = Claims {
        le_features: [0xff, 0xef, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
        ..all.clone()
    };
    let lacking = EXTENDED.map(|op| {
        let mut claims = all.clone();
        claims.clear(op);
        claims
    });
    for claims in lacking.iter().chain([&one, &without]) {
        assert_eq!(told(claims, true), told(claims, false));
        assert_eq!(claims.guest_sets(), 0);
    }
}

/// The link manager's features by page and bit, each with the commands the specification ties to
/// it (volume 2, part C, 3.3; volume 4, part E, 3.1), but for the reads of the controller's own
/// figures. A feature that is not here has none.
const LMP_FEATURES: [(usize, u32, &[u16]); 38] = [
    (0, 2, &[0x0413]),
    (0, 5, &[0x080b]),
    (0, 6, &[0x0801]),
    (0, 7, &[0x0803, 0x0804]),
    (0, 8, &[0x0805, 0x0806]),
    (0, 11, &[0x0428, 0x0429, 0x042a]),
    (0, 12, &[0x0428, 0x0429, 0x042a]),
    (0, 13, &[0x0428, 0x0429, 0x042a]),
    (0, 14, &[0x0428, 0x0429, 0x042a]),
    (0, 15, &[0x0428, 0x0429, 0x042a]),
    (0, 16, &[0x0428, 0x0429, 0x042a]),
    (0, 19, &[0x0428, 0x0429, 0x042a]),
    (0, 28, &[0x0c42, 0x0c43]),
    (0, 29, &[0x0c46, 0x0c47]),
    (0, 30, &[0x0c44, 0x0c45]),
    (0, 31, &[0x0428, 0x0429, 0x042a]),
    (0, 32, &[0x0428, 0x0429, 0x042a]),
    (0, 33, &[0x0428, 0x0429, 0x042a]),
    (0, 36, &[0x0c48, 0x0c49]),
    (0, 41, &[0x0811]),
    (0, 42, &[0x0c53]),
    (0, 43, &[0x0c3f, 0x1406]),
    (0, 44, &[0x0c48, 0x0c49]),
    (0, 45, &[0x0428, 0x0429, 0x042a]),
    (0, 46, &[0x0428, 0x0429, 0x042a]),
    (0, 47, &[0x0428, 0x0429, 0x042a]),
    (0, 48, &[0x0c51, 0x0c52]),
    (
        0,
        51,
        &[
            0x042b, 0x042c, 0x042d, 0x042e, 0x042f, 0x0430, 0x0433, 0x0434, 0x0c55, 0x0c56, 0x0c57,
        ],
    ),
    (0, 53, &[0x0c5a, 0x0c5b]),
    (0, 54, &[0x0c5f]),
    (0, 57, &[0x0c58, 0x0c59]),
    (0, 58, &[0x0c68]),
    (0, 63, &[0x041c]),
    (2, 0, &[0x0441, 0x0c74, 0x0c75, 0x0c76]),
    (2, 1, &[0x0442]),
    (2, 2, &[0x0443, 0x0c77, 0x0c78]),
    (2, 3, &[0x0444]),
    (2, 8, &[0x0445, 0x0c79, 0x0c7a]),
];

/// The guest is told no feature of the link manager's without the commands the specification
/// ties to it, whatever R has: with every feature and command there is, with a share of R's SCO
/// packets and with none, and with each command it is told missing in turn. The host is told
/// R's own, and page 1, a stack's own settings, is R's to both: the guest's model answers its
/// own.
#[test]
fn the_guest_is_told_a_br_edr_feature_with_its_commands_alone() {
    let all = |packets: u8| Claims {
        commands: [0xff; 64],
        features: [[0xff; 8]; PAGES],
        max_page: 2,
        buffers: [0xfd, 0x03, 64, 8, 0, packets, 0],
        ..Claims::default()
    };
    let read = |claims: &Claims, stack, page: usize| {
        let read = Command {
            opcode: 0x1004,
            params: vec![u8::try_from(page).unwrap()],
        };
        let answer = claims.answer(stack, &read).unwrap();
        assert_eq!(answer[..3], [0, u8::try_from(page).unwrap(), 2]);
        u64::from_le_bytes(answer[3..].try_into().unwrap())
    };
    let named = LMP_FEATURES.iter().flat_map(|(_, _, needs)| *needs);
    for lacking in named.map(|op| Some(*op)).chain([None]) {
        for packets in [1, 8] {
            let mut claims = all(packets);
            if let Some(op) = lacking {
                claims.clear(op);
            }
            let has = claims.commands_for(Stack::Guest);
            for page in 0..PAGES {
                assert_eq!(read(&claims, Stack::Host, page), u64::MAX);
                let told = read(&claims, Stack::Guest, page);
                if page == 1 {
                    assert_eq!(told, u64::MAX);
                    continue;
                }
                for (_, bit, needs) in LMP_FEATURES.iter().filter(|(p, ..)| *p == page) {
                    if told & (1 << bit) == 0 {
                        continue;
                    }
                    for &op in *needs {
                        // Refused the guest, as the constant's own comment says.
                        let known = op == 0x0c57 || bits::has(&has, op);
                        assert!(known, "page {page}, feature {bit}: {op:#06x}");
                    }
                }
            }
        }
    }
    let short = Command {
        opcode: 0x1003,
        params: Vec::new(),
    };
    for (packets, told) in [
        (8, [0xff, 0xfe, 0xff, 0xfe, 0xfb, 0xff, 0x7b, 0x81]),
        (1, [0xff, 0x06, 0xf6, 0x7e, 0xf8, 0x1f, 0x7b, 0x81]),
    ] {
        let claims = all(packets);
        assert_eq!(claims.answer(Stack::Guest, &short).unwrap()[1..], told);
        assert_eq!(read(&claims, Stack::Guest, 0), u64::from_le_bytes(told));
        assert_eq!(read(&claims, Stack::Guest, 2), 0x100);
    }
}
