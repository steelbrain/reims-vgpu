use super::{
    FILTER_REFUSED, OOB_REFUSED, READ_LOCAL_OOB, ROUTED, STATE_REFUSED, SYNC_FLOW_REFUSED,
    WINDOW_MS, guest_may,
};
use crate::arbiter::classic;
use crate::arbiter::{Arbiter, End, HOST_STATE, NO_GUEST_BUFFERS, Stack};
use crate::claims::{GUEST_BREDR, GUEST_CLASSIC};
use crate::hci;
use crate::rig::{Rig, answer_r, command, complete, drain, event, naming, opcodes};
use crate::virt::Caps;

/// Write Scan Enable and Read Scan Enable.
const WRITE_SCAN_ENABLE: u16 = 0x0c1a;
const READ_SCAN_ENABLE: u16 = 0x0c19;
/// Write Page Scan Activity and its read; Write Inquiry Scan Activity.
const WRITE_PAGE_ACTIVITY: u16 = 0x0c1c;
const READ_PAGE_ACTIVITY: u16 = 0x0c1b;
const WRITE_INQUIRY_ACTIVITY: u16 = 0x0c1e;
/// Write Page Scan Type.
const WRITE_PAGE_SCAN_TYPE: u16 = 0x0c47;
/// Write Class of Device and its read; Write Local Name and its read; Write Extended Inquiry
/// Response.
const WRITE_CLASS: u16 = 0x0c24;
const READ_CLASS: u16 = 0x0c23;
const WRITE_NAME: u16 = 0x0c13;
const READ_NAME: u16 = 0x0c14;
const WRITE_EIR: u16 = 0x0c52;
/// Write Page Timeout and its read.
const WRITE_PAGE_TIMEOUT: u16 = 0x0c18;
const READ_PAGE_TIMEOUT: u16 = 0x0c17;
/// Write Simple Pairing Mode and its read.
const WRITE_SSP: u16 = 0x0c56;
const READ_SSP: u16 = 0x0c55;
/// Create Connection.
const CREATE_CONNECTION: u16 = 0x0405;
/// Write Default Link Policy Settings, and Write Link Policy Settings (a link's).
const WRITE_DEFAULT_POLICY: u16 = 0x080f;
const WRITE_LINK_POLICY: u16 = 0x080d;
/// Set Event Filter; Set Event Mask and its page 2; Write Current IAC LAP.
const SET_EVENT_FILTER: u16 = 0x0c05;
const SET_EVENT_MASK: u16 = 0x0c01;
const SET_EVENT_MASK_2: u16 = 0x0c63;
const WRITE_IAC_LAP: u16 = 0x0c3a;

/// Write Scan Enable's bits.
const INQUIRY: u8 = 0x01;
const PAGE: u8 = 0x02;

/// Peers over BR/EDR.
const PEER: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26];
const PEER_2: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0x36];
const PEER_3: [u8; 6] = [0x41, 0x42, 0x43, 0x44, 0x45, 0x46];

/// An arbiter whose init of R ended, R scripted by the test.
fn raw() -> Arbiter {
    let mut rig = Rig::new(Caps::default());
    rig.settle();
    assert!(rig.a.ready());
    rig.a
}

/// `stack` writes `params` with `opcode` and is answered with success at once.
fn write(a: &mut Arbiter, stack: Stack, opcode: u16, params: &[u8]) {
    a.input(stack.end(), &command(opcode, params));
    let got = drain(a, stack.end());
    assert_eq!(got, vec![complete(opcode, &[0])], "{stack:?} {opcode:#06x}");
}

/// `stack` reads with `opcode` and is answered here, R never asked: the return parameters.
fn read(a: &mut Arbiter, stack: Stack, opcode: u16) -> Vec<u8> {
    a.input(stack.end(), &command(opcode, &[]));
    assert!(
        a.next_packet(End::Real).is_none(),
        "{stack:?} {opcode:#06x}"
    );
    let got = drain(a, stack.end());
    assert_eq!(got.len(), 1, "{stack:?} {opcode:#06x}");
    let e = hci::Event::parse(&got[0][1..]);
    assert_eq!(e.code, hci::COMMAND_COMPLETE);
    assert_eq!(hci::u16_at(&e.params, 1), opcode);
    e.params[3..].to_vec()
}

/// A local name's 248 octets: `name`, then zeros.
fn name(name: &[u8]) -> Vec<u8> {
    let mut out = name.to_vec();
    out.resize(248, 0);
    out
}

/// An extended inquiry response's 241 octets (FEC_Required, then the response): a complete
/// local name, `name`, then zeros.
fn eir(name: &[u8]) -> Vec<u8> {
    let mut out = vec![0x00, u8::try_from(name.len() + 1).unwrap(), 0x09];
    out.extend_from_slice(name);
    out.resize(241, 0);
    out
}

/// R's page scan is on while either stack wants it: each stack's Write Scan Enable is answered
/// here with success, and R is written only where the union of the stacks' changes. Before,
/// the guest's was refused as the host's state.
#[test]
fn page_scan_is_on_while_either_stack_wants_it() {
    let mut a = raw();
    let rounds: [(Stack, u8, Option<u8>); 4] = [
        (Stack::Host, PAGE, Some(PAGE)),
        (Stack::Guest, PAGE, None),
        (Stack::Host, 0, None),
        (Stack::Guest, 0, Some(0)),
    ];
    for (stack, scans, r) in rounds {
        write(&mut a, stack, WRITE_SCAN_ENABLE, &[scans]);
        let want: Vec<Vec<u8>> = r
            .map(|v| command(WRITE_SCAN_ENABLE, &[v]))
            .into_iter()
            .collect();
        assert_eq!(answer_r(&mut a), want, "{stack:?} {scans:#04x}");
    }
    assert_eq!(a.count(HOST_STATE), 0);
}

/// R's inquiry scan is on while either stack wants it, beside each stack's page scan.
#[test]
fn inquiry_scan_is_on_while_either_stack_wants_it() {
    let mut a = raw();
    let rounds: [(Stack, u8, Option<u8>); 5] = [
        (Stack::Host, INQUIRY | PAGE, Some(INQUIRY | PAGE)),
        (Stack::Guest, INQUIRY, None),
        (Stack::Host, PAGE, None),
        (Stack::Host, 0, Some(INQUIRY)),
        (Stack::Guest, 0, Some(0)),
    ];
    for (stack, scans, r) in rounds {
        write(&mut a, stack, WRITE_SCAN_ENABLE, &[scans]);
        let want: Vec<Vec<u8>> = r
            .map(|v| command(WRITE_SCAN_ENABLE, &[v]))
            .into_iter()
            .collect();
        assert_eq!(answer_r(&mut a), want, "{stack:?} {scans:#04x}");
    }
}

/// R's scan activity is the shortest interval and the longest window among the stacks that
/// want that scan, the window no longer than the interval, and its type interlaced where one of
/// them asks for it; a stack that scans with none written has the specification's default, and
/// a scan's settings nobody wrote stay R's own.
#[test]
fn scan_activity_takes_the_faster() {
    let mut a = raw();
    let host = [0x00, 0x08, 0x12, 0x00];
    let guest = [0x00, 0x02, 0x24, 0x00];
    write(&mut a, Stack::Host, WRITE_PAGE_ACTIVITY, &host);
    assert!(answer_r(&mut a).is_empty(), "no stack page scans yet");
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[PAGE]);
    assert_eq!(
        answer_r(&mut a),
        vec![
            command(WRITE_PAGE_ACTIVITY, &host),
            command(WRITE_SCAN_ENABLE, &[PAGE]),
        ],
        "its activity before its scan; no type written, none sent"
    );
    write(&mut a, Stack::Guest, WRITE_PAGE_ACTIVITY, &guest);
    assert!(answer_r(&mut a).is_empty(), "the guest does not page scan");
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[PAGE]);
    let faster = [0x00, 0x02, 0x24, 0x00];
    assert_eq!(
        answer_r(&mut a),
        vec![command(WRITE_PAGE_ACTIVITY, &faster)]
    );
    write(&mut a, Stack::Guest, WRITE_PAGE_SCAN_TYPE, &[1]);
    assert_eq!(answer_r(&mut a), vec![command(WRITE_PAGE_SCAN_TYPE, &[1])]);
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[0]);
    assert_eq!(
        answer_r(&mut a),
        vec![
            command(WRITE_PAGE_SCAN_TYPE, &[0]),
            command(WRITE_PAGE_ACTIVITY, &host),
        ],
        "the host's alone again, its type the default"
    );
    // A long window beside a short interval: the window is cut to the interval.
    write(
        &mut a,
        Stack::Host,
        WRITE_INQUIRY_ACTIVITY,
        &[0x00, 0x08, 0x00, 0x04],
    );
    write(
        &mut a,
        Stack::Guest,
        WRITE_INQUIRY_ACTIVITY,
        &[0x00, 0x01, 0x12, 0x00],
    );
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]);
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[INQUIRY]);
    let sent = answer_r(&mut a);
    assert!(
        sent.contains(&command(WRITE_INQUIRY_ACTIVITY, &[0x00, 0x01, 0x00, 0x01])),
        "{sent:02x?}"
    );
}

/// R carries the host's name, class and EIR, but the guest's in its windows: while only the
/// guest is discoverable, or both are and the guest turned discoverable last, and from its
/// classic create until [`WINDOW_MS`] after its link completes.
#[test]
fn rs_name_class_and_eir_are_the_hosts_but_the_guests_in_its_windows() {
    let mut a = raw();
    let (class_h, class_g) = ([0x0c, 0x01, 0x1c], [0x04, 0x01, 0x38]);
    let (name_h, name_g) = (name(b"host"), name(b"guest"));
    let (eir_h, eir_g) = (eir(b"host"), eir(b"guest"));
    let hosts = vec![
        command(WRITE_CLASS, &class_h),
        command(WRITE_NAME, &name_h),
        command(WRITE_EIR, &eir_h),
    ];
    let guests = vec![
        command(WRITE_CLASS, &class_g),
        command(WRITE_NAME, &name_g),
        command(WRITE_EIR, &eir_g),
    ];
    for (op, value) in [
        (WRITE_CLASS, &class_h[..]),
        (WRITE_NAME, &name_h),
        (WRITE_EIR, &eir_h),
    ] {
        write(&mut a, Stack::Host, op, value);
        assert_eq!(answer_r(&mut a), vec![command(op, value)]);
    }
    for (op, value) in [
        (WRITE_CLASS, &class_g[..]),
        (WRITE_NAME, &name_g),
        (WRITE_EIR, &eir_g),
    ] {
        write(&mut a, Stack::Guest, op, value);
    }
    assert!(answer_r(&mut a).is_empty(), "outside its windows");
    // Only the guest is discoverable.
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]);
    let mut then = guests.clone();
    then.push(command(WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]));
    assert_eq!(answer_r(&mut a), then);
    // Both are, the host last, then the guest last.
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]);
    assert_eq!(answer_r(&mut a), hosts);
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[PAGE]);
    assert!(answer_r(&mut a).is_empty(), "the host's already");
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]);
    assert_eq!(answer_r(&mut a), guests);
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[0]);
    assert_eq!(answer_r(&mut a), hosts, "only the host is discoverable");
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[0]);
    answer_r(&mut a);
    // The guest's create, and its link for WINDOW_MS after it completes.
    let ahead = a.before_link(Stack::Guest, 0x0405, PEER);
    assert!(ahead.is_empty());
    a.at(0);
    assert_eq!(answer_r(&mut a), guests, "ahead of the create");
    a.link_completed(Some(Stack::Guest), PEER, Some(0x0041));
    a.at(1);
    assert!(answer_r(&mut a).is_empty());
    assert_eq!(a.deadline(), Some(WINDOW_MS));
    a.at(WINDOW_MS - 1);
    assert!(answer_r(&mut a).is_empty());
    a.at(WINDOW_MS);
    assert_eq!(answer_r(&mut a), hosts);
    assert_eq!(a.deadline(), None);
    // A create R refused closes the window at once.
    a.before_link(Stack::Guest, 0x0405, PEER);
    a.at(WINDOW_MS);
    assert_eq!(answer_r(&mut a), guests);
    a.link_completed(Some(Stack::Guest), PEER, None);
    a.at(WINDOW_MS);
    assert_eq!(answer_r(&mut a), hosts);
    assert_eq!(a.count(STATE_REFUSED), 0);
}

/// Each stack reads back what it wrote, whatever R has: the settings R's value is made from
/// both stacks', and the host's settings, whose guest's writes are kept; a read of what a stack
/// has not written goes to R. The guest's Reset takes back what it wrote, and R is made again
/// from the host's alone.
#[test]
fn each_stack_reads_back_its_own_settings() {
    let mut a = raw();
    let (act_h, act_g) = ([0x00, 0x08, 0x12, 0x00], [0x00, 0x04, 0x24, 0x00]);
    let (class_h, class_g) = ([0x0c, 0x01, 0x1c], [0x04, 0x01, 0x38]);
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[PAGE]);
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[INQUIRY]);
    write(&mut a, Stack::Host, WRITE_PAGE_ACTIVITY, &act_h);
    write(&mut a, Stack::Guest, WRITE_PAGE_ACTIVITY, &act_g);
    write(&mut a, Stack::Host, WRITE_CLASS, &class_h);
    write(&mut a, Stack::Guest, WRITE_CLASS, &class_g);
    write(&mut a, Stack::Guest, WRITE_PAGE_TIMEOUT, &[0x00, 0x20]);
    write(&mut a, Stack::Guest, WRITE_SSP, &[1]);
    answer_r(&mut a);
    a.input(End::Host, &command(WRITE_PAGE_TIMEOUT, &[0x00, 0x40]));
    assert_eq!(
        answer_r(&mut a),
        vec![command(WRITE_PAGE_TIMEOUT, &[0x00, 0x40])],
        "the host's own on R"
    );
    drain(&mut a, End::Host);
    assert_eq!(read(&mut a, Stack::Host, READ_SCAN_ENABLE), vec![0, PAGE]);
    assert_eq!(
        read(&mut a, Stack::Guest, READ_SCAN_ENABLE),
        vec![0, INQUIRY]
    );
    assert_eq!(
        read(&mut a, Stack::Host, READ_PAGE_ACTIVITY),
        [&[0][..], &act_h].concat()
    );
    assert_eq!(
        read(&mut a, Stack::Guest, READ_PAGE_ACTIVITY),
        [&[0][..], &act_g].concat()
    );
    assert_eq!(
        read(&mut a, Stack::Host, READ_CLASS),
        [&[0][..], &class_h].concat()
    );
    assert_eq!(
        read(&mut a, Stack::Guest, READ_CLASS),
        [&[0][..], &class_g].concat()
    );
    assert_eq!(
        read(&mut a, Stack::Guest, READ_PAGE_TIMEOUT),
        vec![0, 0x00, 0x20]
    );
    assert_eq!(read(&mut a, Stack::Guest, READ_SSP), vec![0, 1]);
    for (stack, op) in [(Stack::Host, READ_PAGE_TIMEOUT), (Stack::Guest, READ_NAME)] {
        a.input(stack.end(), &command(op, &[]));
        assert_eq!(
            answer_r(&mut a),
            vec![command(op, &[])],
            "{stack:?} {op:#06x}: R's own"
        );
        drain(&mut a, stack.end());
    }
    // The guest's Reset: R's class is the host's again, and its inquiry scan goes.
    a.input(End::Guest, &command(hci::RESET, &[]));
    assert_eq!(
        answer_r(&mut a),
        vec![
            command(WRITE_CLASS, &class_h),
            command(WRITE_SCAN_ENABLE, &[PAGE]),
        ]
    );
    assert_eq!(drain(&mut a, End::Guest), vec![complete(hci::RESET, &[0])]);
    assert_eq!(read(&mut a, Stack::Guest, READ_SCAN_ENABLE), vec![0, 0]);
    assert_eq!(
        read(&mut a, Stack::Host, READ_CLASS),
        [&[0][..], &class_h].concat()
    );
}

/// Where the host wrote no simple pairing, its stack never having powered its controller on, the
/// guest's goes to R before the guest's page scan and its create, so that R asks its peers for no
/// PIN. R keeps it over the guest's Reset, and the next guest's is not written again.
#[test]
fn the_guests_simple_pairing_goes_to_r_where_the_host_wrote_none() {
    let mut a = raw();
    write(&mut a, Stack::Guest, WRITE_SSP, &[1]);
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[PAGE]);
    a.input(End::Guest, &naming(CREATE_CONNECTION, PEER, &[0; 7]));
    assert_eq!(
        opcodes(&answer_r(&mut a)),
        vec![WRITE_SSP, WRITE_SCAN_ENABLE, CREATE_CONNECTION]
    );
    let mut a = raw();
    write(&mut a, Stack::Guest, WRITE_SSP, &[1]);
    assert_eq!(answer_r(&mut a), vec![command(WRITE_SSP, &[1])]);
    a.input(End::Guest, &command(hci::RESET, &[]));
    assert!(!opcodes(&answer_r(&mut a)).contains(&WRITE_SSP));
    assert_eq!(drain(&mut a, End::Guest), vec![complete(hci::RESET, &[0])]);
    write(&mut a, Stack::Guest, WRITE_SSP, &[1]);
    assert!(answer_r(&mut a).is_empty(), "R has it");
    assert_eq!(a.count(STATE_REFUSED), 0);
}

/// The host's simple pairing, on or off, is R's, whatever the guest writes after it, and a write
/// of the host's goes to R after the guest's too. A guest that wants none writes R nothing.
#[test]
fn the_hosts_simple_pairing_stands_on_r() {
    for on in [0u8, 1] {
        let mut a = raw();
        write(&mut a, Stack::Guest, WRITE_SSP, &[0]);
        assert!(answer_r(&mut a).is_empty(), "off as R is");
        a.input(End::Host, &command(WRITE_SSP, &[on]));
        assert_eq!(answer_r(&mut a), vec![command(WRITE_SSP, &[on])]);
        assert_eq!(drain(&mut a, End::Host), vec![complete(WRITE_SSP, &[0])]);
        write(&mut a, Stack::Guest, WRITE_SSP, &[1]);
        assert!(answer_r(&mut a).is_empty(), "the host wrote {on}");
        assert_eq!(read(&mut a, Stack::Guest, READ_SSP), vec![0, 1]);
    }
    let mut a = raw();
    write(&mut a, Stack::Guest, WRITE_SSP, &[1]);
    assert_eq!(answer_r(&mut a), vec![command(WRITE_SSP, &[1])]);
    a.input(End::Host, &command(WRITE_SSP, &[0]));
    assert_eq!(answer_r(&mut a), vec![command(WRITE_SSP, &[0])]);
}

/// The guest's default link policy goes on each of its links where it differs from R's, the
/// host's: a Write Link Policy Settings of the arbiter's own after the link completes, one at a
/// time. The host's links, a guest's that takes R's policy, and a failed link get none.
#[test]
fn the_guests_narrower_link_policy_goes_on_each_of_its_links() {
    let mut a = raw();
    a.input(End::Host, &command(WRITE_DEFAULT_POLICY, &[0x05, 0x00]));
    assert_eq!(
        answer_r(&mut a),
        vec![command(WRITE_DEFAULT_POLICY, &[0x05, 0x00])]
    );
    drain(&mut a, End::Host);
    write(&mut a, Stack::Guest, WRITE_DEFAULT_POLICY, &[0x01, 0x00]);
    assert!(answer_r(&mut a).is_empty(), "kept for the guest");
    a.link_completed(Some(Stack::Guest), PEER, Some(0x0041));
    a.link_completed(Some(Stack::Guest), PEER_2, Some(0x0042));
    a.at(0);
    assert_eq!(
        a.next_packet(End::Real),
        Some(command(WRITE_LINK_POLICY, &[0x41, 0x00, 0x01, 0x00]))
    );
    assert!(a.next_packet(End::Real).is_none(), "one at a time");
    a.input(
        End::Real,
        &event(hci::COMMAND_COMPLETE, &[1, 0x0d, 0x08, 0, 0x41, 0x00]),
    );
    assert_eq!(
        answer_r(&mut a),
        vec![command(WRITE_LINK_POLICY, &[0x42, 0x00, 0x01, 0x00])]
    );
    assert!(drain(&mut a, End::Guest).is_empty(), "the arbiter's own");
    let mut host_link = vec![0x00, 0x43, 0x00];
    host_link.extend_from_slice(&PEER_3);
    host_link.extend_from_slice(&[0x01, 0x00]);
    a.input(End::Real, &event(hci::CONNECTION_COMPLETE, &host_link));
    assert!(answer_r(&mut a).is_empty(), "the host's link");
    a.link_completed(Some(Stack::Guest), PEER_3, None);
    a.at(0);
    assert!(answer_r(&mut a).is_empty(), "no link");
    write(&mut a, Stack::Guest, WRITE_DEFAULT_POLICY, &[0x05, 0x00]);
    a.link_completed(Some(Stack::Guest), PEER_3, Some(0x0044));
    a.at(0);
    assert!(answer_r(&mut a).is_empty(), "R's own policy");
}

/// The guest's Set Event Filter is kept where it clears every filter, and refused otherwise,
/// R's filters being the host's; the host's goes to R.
#[test]
fn the_guests_set_event_filter_is_refused_but_clear_all() {
    let mut a = raw();
    write(&mut a, Stack::Guest, SET_EVENT_FILTER, &[0x00]);
    for params in [&[0x01, 0x00][..], &[0x02, 0x00, 0x02]] {
        a.input(End::Guest, &command(SET_EVENT_FILTER, params));
        assert_eq!(
            drain(&mut a, End::Guest),
            vec![complete(SET_EVENT_FILTER, &[hci::COMMAND_DISALLOWED])]
        );
    }
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(FILTER_REFUSED), 2);
    a.input(End::Host, &command(SET_EVENT_FILTER, &[0x01, 0x00]));
    assert_eq!(
        answer_r(&mut a),
        vec![command(SET_EVENT_FILTER, &[0x01, 0x00])]
    );
}

/// The guest's reads of R's local OOB data are refused, and so is its synchronous flow control
/// on, which it keeps off.
#[test]
fn the_guests_local_oob_reads_and_synchronous_flow_control_on_are_refused() {
    let mut a = raw();
    for (op, params) in [(0x0c57_u16, &[][..]), (0x0c7d, &[]), (0x0c2f, &[1])] {
        a.input(End::Guest, &command(op, params));
        assert_eq!(
            drain(&mut a, End::Guest),
            vec![complete(op, &[hci::COMMAND_DISALLOWED])],
            "{op:#06x}"
        );
    }
    write(&mut a, Stack::Guest, 0x0c2f, &[0]);
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(OOB_REFUSED), 2);
    assert_eq!(a.count(SYNC_FLOW_REFUSED), 1);
}

/// R's event masks are the union of the stacks' (page 1 with the events the arbiter routes R's
/// links by), and each stack hears only the events its own masks let through; a page it has
/// not written lets every event of that page through.
#[test]
fn rs_event_masks_are_the_union_and_each_stack_hears_its_own() {
    let mut a = raw();
    let guest_handle: u16 = 0x0041;
    let host_handle: u16 = 0x0042;
    a.owners.give(guest_handle, Stack::Guest).unwrap();
    let host_mask: u64 = (1 << 4) | (1 << 7) | (1 << 61);
    let guest_mask: u64 = (1 << 4) | (1 << 15) | (1 << 61);
    write(
        &mut a,
        Stack::Host,
        SET_EVENT_MASK,
        &host_mask.to_le_bytes(),
    );
    assert_eq!(
        answer_r(&mut a),
        vec![command(SET_EVENT_MASK, &(host_mask | ROUTED).to_le_bytes())]
    );
    write(
        &mut a,
        Stack::Guest,
        SET_EVENT_MASK,
        &guest_mask.to_le_bytes(),
    );
    assert_eq!(
        answer_r(&mut a),
        vec![command(
            SET_EVENT_MASK,
            &(host_mask | guest_mask | ROUTED).to_le_bytes()
        )]
    );
    let [g0, g1] = guest_handle.to_le_bytes();
    let [h0, h1] = host_handle.to_le_bytes();
    // Hardware Error goes to the host, whose mask has it off.
    a.input(End::Real, &event(0x10, &[0x01]));
    assert!(drain(&mut a, End::Host).is_empty());
    // Encryption Change: the guest's mask has it off, the host's on.
    a.input(End::Real, &event(hci::ENCRYPTION_CHANGE, &[0, g0, g1, 1]));
    assert!(drain(&mut a, End::Guest).is_empty());
    let host_change = event(hci::ENCRYPTION_CHANGE, &[0, h0, h1, 1]);
    a.input(End::Real, &host_change);
    assert_eq!(drain(&mut a, End::Host), vec![host_change]);
    // Page 2 unwritten lets Authenticated Payload Timeout Expired through, written off not.
    let expired = event(hci::AUTHENTICATED_PAYLOAD_TIMEOUT_EXPIRED, &[g0, g1]);
    a.input(End::Real, &expired);
    assert_eq!(drain(&mut a, End::Guest), vec![expired.clone()]);
    write(&mut a, Stack::Guest, SET_EVENT_MASK_2, &[0; 8]);
    assert_eq!(answer_r(&mut a), vec![command(SET_EVENT_MASK_2, &[0; 8])]);
    a.input(End::Real, &expired);
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// A write out of the specification's range is refused with Invalid HCI Command Parameters, as
/// a controller would, and kept by no stack.
#[test]
fn a_write_out_of_range_is_refused_as_a_controller_would() {
    let mut a = raw();
    let bad: [(u16, &[u8]); 5] = [
        (WRITE_SCAN_ENABLE, &[0x04]),
        (WRITE_PAGE_ACTIVITY, &[0x00, 0x01, 0x00, 0x02]),
        (WRITE_PAGE_SCAN_TYPE, &[0x02]),
        (WRITE_IAC_LAP, &[0x00]),
        (WRITE_IAC_LAP, &[0x01, 0x00, 0x00, 0x00]),
    ];
    for (op, params) in bad {
        a.input(End::Guest, &command(op, params));
        assert_eq!(
            drain(&mut a, End::Guest),
            vec![complete(op, &[hci::INVALID_PARAMETERS])],
            "{op:#06x} {params:02x?}"
        );
    }
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(read(&mut a, Stack::Guest, READ_SCAN_ENABLE), vec![0, 0]);
}

/// R's IACs are those of the stacks with inquiry scan on, each once: the host's limited
/// discovery's LIAC and GIAC, and GIAC for the guest, which wrote none.
#[test]
fn rs_iacs_are_those_of_the_discoverable_stacks() {
    let mut a = raw();
    let liac_giac = [0x02, 0x00, 0x8b, 0x9e, 0x33, 0x8b, 0x9e];
    write(&mut a, Stack::Host, WRITE_IAC_LAP, &liac_giac);
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[INQUIRY]);
    assert_eq!(
        answer_r(&mut a),
        vec![
            command(WRITE_IAC_LAP, &[0x01, 0x33, 0x8b, 0x9e]),
            command(WRITE_SCAN_ENABLE, &[INQUIRY]),
        ],
        "the guest's GIAC alone, before its scan"
    );
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[INQUIRY]);
    assert_eq!(answer_r(&mut a), vec![command(WRITE_IAC_LAP, &liac_giac)]);
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[0]);
    assert_eq!(
        answer_r(&mut a),
        vec![command(WRITE_IAC_LAP, &[0x01, 0x33, 0x8b, 0x9e])]
    );
}

/// The guest's claims name every command the module keeps for it: each BR/EDR setting's write
/// and read, and Set Event Filter, whose clearing it keeps; and no other command of BR/EDR's.
/// They name every command of the guest's classic links that the arbiter takes from it too, and
/// no other.
#[test]
fn the_guests_kept_commands_are_the_ones_its_claims_name() {
    for op in 0x0800_u16..=0x0cff {
        let kept = guest_may(op) && !READ_LOCAL_OOB.contains(&op);
        assert_eq!(GUEST_BREDR.contains(&op), kept, "{op:#06x}");
    }
    for op in 0x0400_u16..=0x1fff {
        assert_eq!(
            GUEST_CLASSIC.contains(&op),
            classic::guest_may(op),
            "{op:#06x}"
        );
    }
}

/// Below four BR/EDR buffers on R, the guest's classic creates and accepts are refused for want
/// of buffers, and the host's are not; with four, the guest's are not.
#[test]
fn a_guest_below_four_br_edr_buffers_is_refused_classic_links() {
    let mut rig = Rig::new(Caps {
        acl_buffers: (1021, 3),
        ..Caps::default()
    });
    rig.settle();
    for op in [0x0405, 0x0409] {
        let refused = Some((hci::COMMAND_DISALLOWED, NO_GUEST_BUFFERS));
        assert_eq!(
            rig.a.bredr_state_link_refusal(Stack::Guest, op),
            refused,
            "{op:#06x}"
        );
        assert_eq!(
            rig.a.bredr_state_link_refusal(Stack::Host, op),
            None,
            "{op:#06x}"
        );
    }
    assert_eq!(rig.a.bredr_state_link_refusal(Stack::Guest, 0x0406), None);
    let mut four = Rig::new(Caps {
        acl_buffers: (1021, 4),
        ..Caps::default()
    });
    four.settle();
    assert_eq!(four.a.bredr_state_link_refusal(Stack::Guest, 0x0405), None);
}

/// The discoverable stack, for R's requests from peers no stack has a link to, is the one whose
/// scan enable has inquiry scan, the one that turned it on last where both do; none where
/// neither does, as before either writes one.
#[test]
fn the_discoverable_stack_is_the_last_to_turn_inquiry_scan_on() {
    let mut a = raw();
    assert_eq!(a.bredr_state_discoverable(), None);
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]);
    assert_eq!(a.bredr_state_discoverable(), Some(Stack::Guest));
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]);
    assert_eq!(a.bredr_state_discoverable(), Some(Stack::Host));
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[PAGE]);
    assert_eq!(a.bredr_state_discoverable(), Some(Stack::Guest));
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[PAGE]);
    assert_eq!(a.bredr_state_discoverable(), None);
}

/// A stack is connectable while its own scan enable has page scan, whatever the other's has.
#[test]
fn a_stack_is_connectable_while_it_wants_page_scan() {
    let mut a = raw();
    assert!(!a.bredr_state_connectable(Stack::Guest));
    write(&mut a, Stack::Host, WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]);
    assert!(a.bredr_state_connectable(Stack::Host));
    assert!(!a.bredr_state_connectable(Stack::Guest));
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[PAGE]);
    assert!(a.bredr_state_connectable(Stack::Guest));
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[INQUIRY]);
    assert!(!a.bredr_state_connectable(Stack::Guest));
}

/// The guest's Reset takes back R's class, name, EIR and scans where the host wrote none: R
/// then has no scans and an EIR of zeros, the specification's defaults, and no class and an
/// empty name. Before, the guest's stayed on R.
#[test]
fn the_guests_reset_leaves_r_nobodys_class_name_eir_and_scans() {
    let mut a = raw();
    write(&mut a, Stack::Guest, WRITE_CLASS, &[0x04, 0x01, 0x38]);
    write(&mut a, Stack::Guest, WRITE_NAME, &name(b"guest"));
    write(&mut a, Stack::Guest, WRITE_EIR, &eir(b"guest"));
    write(&mut a, Stack::Guest, WRITE_SCAN_ENABLE, &[INQUIRY | PAGE]);
    assert_eq!(
        answer_r(&mut a).len(),
        4,
        "the guest's: it alone is discoverable"
    );
    a.input(End::Guest, &command(hci::RESET, &[]));
    assert_eq!(
        answer_r(&mut a),
        vec![
            command(WRITE_CLASS, &[0; 3]),
            command(WRITE_NAME, &name(b"")),
            command(WRITE_EIR, &[0; 241]),
            command(WRITE_SCAN_ENABLE, &[0]),
        ]
    );
    assert_eq!(drain(&mut a, End::Guest), vec![complete(hci::RESET, &[0])]);
}
