use crate::arbiter::{End, NOT_SHARED, Stack};
use crate::bits;
use crate::claims::{CLONE_LOCKS, ENHANCED_SETUP};
use crate::drv;
use crate::hci::{self, Command};
use crate::rig::{Rig, answers};
use crate::virt::Caps;
use reims_vgpu_wireless::bluetooth::h4;

/// The init's commands over a virtual R with the default capabilities, in order: the reset, the
/// reads (two extended feature pages, the advertising sets and their data's length), the list
/// sizes and the probes, the scan's on LE 1M last (R claims no LE Coded); then the arbiter's LE
/// event mask, which asks R for Advertising Set Terminated.
const INIT: [u16; 23] = [
    0x0c03, 0x1001, 0x1002, 0x1003, 0x1004, 0x1004, 0x1009, 0x1005, 0x2003, 0x2002, 0x203b, 0x203a,
    0x200f, 0x202a, 0x0c25, 0x0c46, 0x0c5a, 0x204b, 0x1408, 0x0c7c, 0x202e, 0x2041, 0x2001,
];

/// The commands the probes cover, and the companion write cleared with Read Default Erroneous
/// Data Reporting.
const PROBED: [u16; 7] = [0x0c25, 0x0c46, 0x0c5a, 0x0c5b, 0x204b, 0x1408, 0x202e];

/// A rig whose init of R ended.
fn ready(caps: Caps) -> Rig {
    let mut rig = Rig::new(caps);
    rig.settle();
    rig
}

/// What `stack` is told R can do.
fn told(rig: &mut Rig, stack: Stack) -> [u8; 64] {
    let answer = rig.send(stack, 0x1002, &[]);
    assert_eq!(answer.first(), Some(&hci::SUCCESS));
    answer[1..].try_into().unwrap()
}

/// The arbiter initialises R itself before any stack's command reaches it: a reset, the reads
/// both stacks are answered from, and the probes, each once; a stack's command sent meanwhile
/// waits for the init and then goes.
#[test]
fn r_is_initialised_before_any_stack_command() {
    let mut rig = Rig::new(Caps::default());
    assert!(!rig.a.ready());
    let read_name = Command {
        opcode: 0x0c14,
        params: Vec::new(),
    };
    rig.a.input(End::Host, &read_name.h4());
    rig.settle();
    assert!(rig.a.ready());
    let mut want = INIT.to_vec();
    want.push(0x0c14);
    assert_eq!(rig.r.commands, want);
    assert!(rig.host.iter().any(|p| answers(p) == Some(0x0c14)));
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// The stacks' reads of R's identity and capabilities are answered from what the init read,
/// equal to R's own answers but for each stack's share of R's buffers and sets, and none
/// reaches R. Both stacks are told R's address, which the links of both go under.
#[test]
fn stacks_reads_are_answered_from_r_without_reaching_it() {
    let mut rig = ready(Caps::default());
    let caps = rig.r.caps();
    let before = rig.r.commands.len();
    let with = |returns: &[u8]| {
        let mut out = vec![hci::SUCCESS];
        out.extend_from_slice(returns);
        out
    };
    assert_eq!(rig.host(0x1001, &[]), with(&caps.version));
    assert_eq!(rig.host(0x1003, &[]), with(&caps.features));
    // The guest's lack the synchronous links', as R has one SCO packet and that is the host's.
    assert_eq!(
        rig.send(Stack::Guest, 0x1003, &[]),
        with(&[0xff, 0x06, 0x86, 0x7e, 0xd8, 0x1f, 0x5b, 0x81])
    );
    assert_eq!(
        rig.host(0x1004, &[1]),
        vec![0, 1, 2, 0x0f, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(rig.host(0x1009, &[]), with(&caps.public));
    assert_eq!(rig.send(Stack::Guest, 0x1009, &[]), with(&caps.public));
    // Of R's eight BR/EDR buffers, the guest is told two and the host six; of R's one SCO
    // buffer, the host is told it.
    assert_eq!(rig.host(0x1005, &[]), vec![0, 0xfd, 0x03, 64, 6, 0, 1, 0]);
    let guest = rig.send(Stack::Guest, 0x1005, &[]);
    assert_eq!(guest, vec![0, 0xfd, 0x03, 64, 2, 0, 0, 0]);
    // Of R's eight LE buffers, each stack is told half.
    assert_eq!(rig.send(Stack::Guest, 0x2002, &[]), vec![0, 251, 0, 4]);
    assert_eq!(rig.host(0x2002, &[]), vec![0, 251, 0, 4]);
    assert_eq!(rig.send(Stack::Guest, 0x200f, &[]), vec![0, 8]);
    assert_eq!(rig.send(Stack::Guest, 0x202a, &[]), vec![0, 8]);
    // Of R's four advertising sets, the host is told one and the guest the rest.
    assert_eq!(rig.host(0x203b, &[]), vec![0, 1]);
    assert_eq!(rig.send(Stack::Guest, 0x203b, &[]), vec![0, 3]);
    assert_eq!(rig.send(Stack::Guest, 0x203a, &[]), vec![0, 0x72, 0x06]);
    assert_eq!(rig.r.commands.len(), before, "no read reached R");
}

/// Neither stack is told of the stored link keys' commands, which the arbiter never sends R;
/// the guest is told only of the commands it may send, where R has them: its event mask,
/// random address, creates and advertising sets, legacy advertising, scanning, its entries in
/// the accept and resolving lists with address resolution, the reads and sums that change
/// nothing in R, its default PHY, its links' commands, BR/EDR's
/// settings it keeps in a view of its own, its classic links' creates, accepts, pairing
/// replies and commands, and its inquiries and remote name requests, where their bits are
/// known; no periodic advertising, periodic advertiser list or host-owned command.
#[test]
fn each_stack_is_told_only_what_it_may_send() {
    let mut rig = ready(Caps::default());
    let host = told(&mut rig, Stack::Host);
    for op in [0x0c0d, 0x0c11, 0x0c12] {
        assert!(!bits::has(&host, op), "{op:#06x}");
    }
    assert!(bits::has(&host, 0x2006), "the host keeps the rest");
    let guest = told(&mut rig, Stack::Guest);
    let mut want = [0u8; 64];
    for op in [
        0x2001, 0x2005, 0x200d, 0x200e, 0x2043, 0x2002, 0x2003, 0x200f, 0x202a, 0x0406, 0x041d,
        0x1408, 0x2013, 0x2015, 0x2016, 0x2019, 0x201a, 0x201b, 0x2030, 0x2032, 0x2006, 0x2008,
        0x2009, 0x200a, 0x2035, 0x2036, 0x2037, 0x2038, 0x2039, 0x203a, 0x203b, 0x203c, 0x203d,
        0x200b, 0x200c, 0x2041, 0x2042, 0x2010, 0x2011, 0x2012, 0x2027, 0x2028, 0x2029, 0x202b,
        0x202c, 0x202d, 0x204e, 0x2017, 0x2018, 0x201c, 0x202f, 0x2031, 0x204b, 0x2020, 0x2021,
        0x2022, 0x0c2d, 0x1405,
    ] {
        bits::set(&mut want, op);
    }
    // BR/EDR's settings the guest keeps in a view of its own, but the two with no bit.
    for op in [
        0x0c01, 0x0c63, 0x0c3a, 0x0c39, 0x0c47, 0x0c46, 0x0c43, 0x0c42, 0x0c1c, 0x0c1b, 0x0c1e,
        0x0c1d, 0x0c24, 0x0c23, 0x0c13, 0x0c14, 0x0c52, 0x0c51, 0x0c1a, 0x0c19, 0x080f, 0x080e,
        0x0c26, 0x0c25, 0x0c5b, 0x0c5a, 0x0c45, 0x0c44, 0x0c18, 0x0c17, 0x0c16, 0x0c15, 0x0c56,
        0x0c55, 0x0c7a, 0x0c79, 0x0c20, 0x0c1f, 0x0c0a, 0x0c09, 0x0c49, 0x0c48, 0x0c3f, 0x0c2f,
        0x0c2e, 0x0c05,
    ] {
        bits::set(&mut want, op);
    }
    // Its classic links' commands, but the two with no bit.
    for op in [
        0x0405, 0x0408, 0x0409, 0x040a, 0x040b, 0x040c, 0x040d, 0x040e, 0x040f, 0x0411, 0x0413,
        0x0415, 0x041b, 0x041c, 0x041f, 0x042b, 0x042c, 0x042d, 0x042e, 0x042f, 0x0430, 0x0433,
        0x0434, 0x0445, 0x0801, 0x0803, 0x0804, 0x0807, 0x0809, 0x080b, 0x080c, 0x080d, 0x0810,
        0x0811, 0x0c08, 0x0c27, 0x0c28, 0x0c36, 0x0c37, 0x0c53, 0x0c5f, 0x0c60, 0x1401, 0x1402,
        0x1403, 0x1406, 0x1407,
    ] {
        bits::set(&mut want, op);
    }
    // Its inquiry and remote name commands.
    for op in [0x0401, 0x0402, 0x0403, 0x0404, 0x0419, 0x041a, 0x0c58] {
        bits::set(&mut want, op);
    }
    assert_eq!(guest, want);
    for op in [0x2007, 0x203e, 0x2047, 0x202e, 0x0c12] {
        assert!(!bits::has(&guest, op), "{op:#06x}");
    }
    // On R with one set, the host's, the guest is told of no advertising.
    let mut one = ready(Caps {
        sets: 1,
        ..Caps::default()
    });
    let guest = told(&mut one, Stack::Guest);
    for op in [0x2006, 0x2036, 0x2039] {
        assert!(!bits::has(&guest, op), "{op:#06x}");
    }
    assert!(bits::has(&guest, 0x2043));
}

/// What R claims and then fails at the init is taken out of both stacks' claims, each probed
/// once, as the kernel's quirks keep those commands from such a chip (an Actions ATS2851's
/// claimed-and-not-done commands, some Broadcom chips' transmit power read); an R that does
/// them keeps them.
#[test]
fn commands_r_claims_and_fails_are_taken_out_of_both_stacks_claims() {
    const LACKS: &[u16] = &[0x0c25, 0x0c46, 0x0c5a, 0x204b, 0x1408, 0x202e];
    let mut rig = ready(Caps {
        unimplemented: LACKS,
        ..Caps::default()
    });
    assert!(rig.a.ready());
    for &op in LACKS {
        let sent = rig.r.commands.iter().filter(|&&c| c == op).count();
        assert_eq!(sent, 1, "{op:#06x}");
    }
    let host = told(&mut rig, Stack::Host);
    for op in PROBED {
        assert!(!bits::has(&host, op), "{op:#06x}");
    }
    let guest = told(&mut rig, Stack::Guest);
    assert!(!bits::has(&guest, 0x1408));
    let mut full = ready(Caps::default());
    let host = told(&mut full, Stack::Host);
    for op in PROBED {
        assert!(bits::has(&host, op), "{op:#06x}");
    }
}

/// Where R does no Write Authenticated Payload Timeout, the arbiter answers the host's itself
/// on its own link, as the kernel skips it for such a chip; where R does it, it goes to R.
#[test]
fn payload_timeout_is_answered_where_r_lacks_it() {
    let params = [0x40, 0x00, 0xb8, 0x0b];
    let mut lacking = ready(Caps {
        unimplemented: &[0x0c7c],
        ..Caps::default()
    });
    let before = lacking.r.commands.len();
    assert_eq!(lacking.host(0x0c7c, &params), vec![0, 0x40, 0x00]);
    assert_eq!(lacking.r.commands.len(), before);
    let mut doing = ready(Caps::default());
    assert_eq!(
        doing.host(0x0c7c, &params),
        vec![hci::UNKNOWN_CONNECTION, 0x40, 0x00]
    );
    assert_eq!(doing.r.commands.last(), Some(&0x0c7c));
}

/// An unbranded CSR clone, known by its version answer, is sent none of the commands clones
/// lock up on, and neither stack is told of them; a genuine CSR controller is probed as any.
#[test]
fn a_csr_clone_is_never_sent_what_clones_lock_up_on() {
    // Company 10 (CSR), HCI revision 0x2312 against LMP subversion 0x22bb.
    let mut clone = ready(Caps {
        version: [0x09, 0x12, 0x23, 0x09, 0x0a, 0x00, 0xbb, 0x22],
        ..Caps::default()
    });
    assert!(clone.a.ready());
    for op in CLONE_LOCKS {
        assert!(!clone.r.commands.contains(&op), "{op:#06x} sent");
    }
    let host = told(&mut clone, Stack::Host);
    for op in CLONE_LOCKS {
        assert!(!bits::has(&host, op), "{op:#06x} told");
    }
    // Its revision and subversion agree, and its build fits the version it claims (4.0).
    let genuine = ready(Caps {
        version: [0x06, 0xbb, 0x22, 0x06, 0x0a, 0x00, 0xbb, 0x22],
        ..Caps::default()
    });
    for op in [0x0c25, 0x0c46, 0x0c5a] {
        assert!(genuine.r.commands.contains(&op), "{op:#06x} not probed");
    }
}

/// An R without LE is refused: the init stops at its features, and every stack command is
/// refused with Command Disallowed and counted.
#[test]
fn an_r_without_le_is_refused() {
    let mut features = Caps::default().features;
    features[4] &= !0x40;
    let mut rig = ready(Caps {
        features,
        ..Caps::default()
    });
    assert_eq!(rig.a.refused(), Some("R has no LE"));
    assert!(!rig.a.ready());
    assert_eq!(rig.r.commands, vec![0x0c03, 0x1001, 0x1002, 0x1003]);
    assert_eq!(rig.host(0x0c14, &[]), vec![hci::COMMAND_DISALLOWED]);
    assert_eq!(
        rig.send(Stack::Guest, 0x1002, &[]),
        vec![hci::COMMAND_DISALLOWED]
    );
    assert_eq!(rig.a.count(NOT_SHARED), 2);
}

/// An R failing a read the stacks are answered from is refused, and the init stops there.
#[test]
fn an_r_failing_a_read_the_stacks_need_is_refused() {
    let rig = ready(Caps {
        unimplemented: &[0x1009],
        ..Caps::default()
    });
    assert_eq!(rig.a.refused(), Some("R answered no address"));
    assert_eq!(rig.r.commands.last(), Some(&0x1009));
}

/// The feature pages are bounded: of an R naming more pages than the arbiter keeps, pages 1 and
/// 2 are read and 2 is told as the highest; a page R names and fails is not told.
#[test]
fn feature_pages_past_the_kept_or_failed_are_not_told() {
    let mut many = ready(Caps {
        max_page: 9,
        pages: 9,
        ..Caps::default()
    });
    let read = many.r.commands.iter().filter(|&&c| c == 0x1004).count();
    assert_eq!(read, 2);
    assert_eq!(many.host(0x1004, &[1])[2], 2);
    assert_eq!(many.host(0x1004, &[3])[0], 0x12);
    let mut failing = ready(Caps {
        max_page: 2,
        pages: 1,
        ..Caps::default()
    });
    assert!(failing.a.ready());
    assert_eq!(failing.host(0x1004, &[1])[2], 1);
    assert_eq!(failing.host(0x1004, &[2])[0], 0x12);
}

/// Caps of an R whose version answer names `company`.
fn of_company(company: u16) -> Caps {
    let mut version = Caps::default().version;
    version[4..6].copy_from_slice(&company.to_le_bytes());
    Caps {
        version,
        ..Caps::default()
    }
}

/// The kernel's driver sets MediaTek's and Qualcomm's chips up with no Enhanced Setup
/// Synchronous Connection (btusb.c:4269, 3714-3717): an R whose version answer names their
/// company is not told to the host to have it either, so the host's stack sets its SCO links
/// up with the plain command; the rest of R's commands are told.
#[test]
fn enhanced_setup_is_not_told_for_mediatek_or_qualcomm() {
    for company in [70, 29, 69] {
        let mut rig = ready(of_company(company));
        assert!(rig.a.ready(), "{company}");
        let host = told(&mut rig, Stack::Host);
        assert!(!bits::has(&host, ENHANCED_SETUP), "{company}");
        assert!(bits::has(&host, 0x041d), "{company}");
    }
}

/// An R whose company has no row in the table of company rules gets the conservative claim,
/// never a guess: it is not told to the host to have Enhanced Setup Synchronous Connection.
#[test]
fn enhanced_setup_is_not_told_for_a_company_with_no_row() {
    for company in [0, 0x0131, 0xffff] {
        let mut rig = ready(of_company(company));
        assert!(rig.a.ready(), "{company}");
        let host = told(&mut rig, Stack::Host);
        assert!(!bits::has(&host, ENHANCED_SETUP), "{company}");
    }
}

/// Realtek's row keeps Enhanced Setup Synchronous Connection, on which the kernel sets no quirk
/// for Realtek's chips (btusb.c:4328-4338).
#[test]
fn enhanced_setup_is_told_for_realtek() {
    let mut rig = ready(of_company(93));
    let host = told(&mut rig, Stack::Host);
    assert!(bits::has(&host, ENHANCED_SETUP));
}

/// Intel's and Broadcom's rows pass R's own bit through: the kernel sets no quirk on their
/// chips' enhanced setup, so the host's stack uses it today without the arbiter, and keeps it
/// with it.
#[test]
fn enhanced_setup_passes_through_for_intel_and_broadcom() {
    for company in [2, 15] {
        let mut rig = ready(of_company(company));
        let host = told(&mut rig, Stack::Host);
        assert!(bits::has(&host, ENHANCED_SETUP), "{company}");
    }
}

/// Caps of an R on btusb whose USB isochronous interface has `alts`.
fn on_btusb(alts: &'static [u8]) -> Caps {
    Caps {
        driver: "btusb",
        alts,
        ..Caps::default()
    }
}

/// Whether `stack` is told R has transparent SCO (LMP features page 0, octet 2, bit 3).
fn transparent(rig: &mut Rig, stack: Stack) -> bool {
    let answer = rig.send(stack, 0x1003, &[]);
    assert_eq!(answer.first(), Some(&hci::SUCCESS));
    answer[3] & 0x08 != 0
}

/// Alternate settings without wideband speech's (6): all but 6, Realtek's 3 among them, and
/// the fewest.
const NO_6: [&[u8]; 3] = [&[0, 1, 2, 3, 4, 5], &[0, 1, 3], &[0, 1]];

/// Narrowband over garble: on an R on USB whose alternate settings lack wideband speech's (6),
/// neither stack is told of transparent SCO, so the host's calls run on narrowband speech
/// rather than on wideband speech that can garble; R's driver was asked its name and then its
/// settings, once each.
#[test]
fn transparent_sco_is_not_told_without_alternate_setting_6() {
    for alts in NO_6 {
        let mut rig = ready(on_btusb(alts));
        assert!(rig.a.ready(), "{alts:?}");
        assert_eq!(
            rig.r.drv,
            vec![drv::READ_INFO, drv::SUPPORTED_ALTSETTINGS],
            "{alts:?}"
        );
        assert!(!transparent(&mut rig, Stack::Host), "{alts:?}");
        assert!(!transparent(&mut rig, Stack::Guest), "{alts:?}");
        assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
    }
}

/// An R with wideband speech's setting, one on btusb with no isochronous interface, one whose
/// driver is not btusb and one whose driver has no HCI Drv keep transparent SCO; only btusb is
/// asked its settings.
#[test]
fn transparent_sco_is_kept_with_setting_6_or_off_btusb() {
    let cases: [(Caps, &[u16]); 4] = [
        (on_btusb(&[0, 1, 2, 3, 4, 5, 6]), &[0x0000, 0x0400]),
        (on_btusb(&[]), &[0x0000, 0x0400]),
        (
            Caps {
                driver: "btintel_pcie",
                alts: &[0, 1],
                ..Caps::default()
            },
            &[0x0000],
        ),
        (Caps::default(), &[0x0000]),
    ];
    for (caps, asked) in cases {
        let mut rig = ready(caps);
        assert!(rig.a.ready(), "{caps:?}");
        assert_eq!(rig.r.drv, asked, "{caps:?}");
        assert!(transparent(&mut rig, Stack::Host), "{caps:?}");
        assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
    }
}

/// The init ends only once R's driver answered: with its answer held back, R answered every
/// init command and the arbiter is still not ready; it is once the answer comes, and takes it
/// into what the stacks are told.
#[test]
fn the_init_ends_only_once_rs_driver_answered() {
    let mut rig = Rig::new(on_btusb(&[0, 1, 2, 3, 4, 5]));
    let mut held = Vec::new();
    loop {
        let mut moved = false;
        while let Some(p) = rig.a.next_packet(End::Real) {
            if p.first() == Some(&h4::DRV) {
                held.push(p);
            } else {
                rig.r.input(&p);
            }
            moved = true;
        }
        while let Some(p) = rig.r.next_packet() {
            rig.a.input(End::Real, &p);
            moved = true;
        }
        if !moved {
            break;
        }
    }
    assert_eq!(held, vec![drv::command(drv::READ_INFO, &[])]);
    assert_eq!(rig.r.commands, INIT[..INIT.len() - 1]);
    assert!(!rig.a.ready());
    for p in held {
        rig.r.input(&p);
    }
    rig.settle();
    assert!(rig.a.ready());
    assert_eq!(rig.r.commands, INIT);
    assert!(!transparent(&mut rig, Stack::Host));
}
