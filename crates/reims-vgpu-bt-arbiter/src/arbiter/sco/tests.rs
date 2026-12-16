use super::{
    GUEST_SCO_DROPPED, HOST_SCO_ON_GUESTS, NO_GUEST_SCO, NO_SETTING, NOT_HCI_PATH, SCO_ENDED,
};
use crate::arbiter::{Arbiter, End, Stack};
use crate::drv::{self, SWITCH_ALTSETTING};
use crate::hci;
use crate::rig::Rig;
use crate::virt::Caps;

/// A peer over BR/EDR.
const HEADSET: [u8; 6] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16];
/// R's settings 0 to 6.
const ALL: &[u8] = &[0, 1, 2, 3, 4, 5, 6];
/// R's settings 0 to 5: no wideband speech's.
const NO_6: &[u8] = &[0, 1, 2, 3, 4, 5];

/// An arbiter whose init of R ended, R's driver `driver` with the settings `alts`, R scripted
/// by the test; R's voice setting is 0x0060 (16-bit samples, CVSD), as the init read it.
fn with(driver: &'static str, alts: &'static [u8]) -> Arbiter {
    let caps = Caps {
        driver,
        alts,
        ..Caps::default()
    };
    let mut rig = Rig::new(caps);
    rig.settle();
    assert!(rig.a.ready());
    rig.a
}

/// [`with`] btusb.
fn btusb(alts: &'static [u8]) -> Arbiter {
    with("btusb", alts)
}

/// The H4 bytes of a command.
fn command(opcode: u16, params: &[u8]) -> Vec<u8> {
    hci::Command {
        opcode,
        params: params.to_vec(),
    }
    .h4()
}

/// The H4 bytes of an event.
fn event(code: u8, params: &[u8]) -> Vec<u8> {
    hci::Event {
        code,
        params: params.to_vec(),
    }
    .h4()
}

/// R's Synchronous Connection Complete for an eSCO link to the headset on `handle`, with the
/// air mode `air`.
fn call(handle: u16, air: u8) -> Vec<u8> {
    let mut p = vec![0];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&HEADSET);
    p.extend_from_slice(&[0x02, 0x0c, 0x06, 0x3c, 0x00, 0x3c, 0x00, air]);
    event(hci::SYNC_CONNECTION_COMPLETE, &p)
}

/// R's Connection Complete for a link of `kind` to the headset on `handle`.
fn connected(handle: u16, kind: u8) -> Vec<u8> {
    let mut p = vec![0];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&HEADSET);
    p.extend_from_slice(&[kind, 0x00]);
    event(hci::CONNECTION_COMPLETE, &p)
}

/// R's Disconnection Complete for `handle`.
fn ended(handle: u16) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    event(hci::DISCONNECTION_COMPLETE, &[0, lo, hi, 0x13])
}

/// The H4 bytes of a SCO packet on `handle`.
fn audio(handle: u16) -> Vec<u8> {
    let mut out = vec![hci::SCO];
    out.extend_from_slice(&handle.to_le_bytes());
    out.extend_from_slice(&[2, 0x55, 0xaa]);
    out
}

/// Every packet waiting for `end`.
fn drain(a: &mut Arbiter, end: End) -> Vec<Vec<u8>> {
    std::iter::from_fn(|| a.next_packet(end)).collect()
}

/// Switch Altsetting to `alt`, as R's driver is asked.
fn switch(alt: u8) -> Vec<u8> {
    drv::command(SWITCH_ALTSETTING, &[alt])
}

/// R, scripted: answers each command waiting for it with success, by Command Status where a
/// controller answers it so, and gives back the commands in order.
fn answer_r(a: &mut Arbiter) -> Vec<Vec<u8>> {
    let mut sent = Vec::new();
    while let Some(p) = a.next_packet(End::Real) {
        assert_eq!(p[0], hci::COMMAND, "a command: {p:02x?}");
        let [lo, hi] = [p[1], p[2]];
        let op = u16::from_le_bytes([lo, hi]);
        let answer = if hci::answered_by_status(op) {
            event(hci::COMMAND_STATUS, &[0, 1, lo, hi])
        } else {
            event(hci::COMMAND_COMPLETE, &[1, lo, hi, 0])
        };
        a.input(End::Real, &answer);
        sent.push(p);
    }
    sent
}

/// A call's link takes btusb's setting for it (2: one CVSD link, 16-bit samples), and its end
/// takes 0; the host hears both events.
#[test]
fn a_calls_link_takes_btusbs_setting_and_its_end_takes_0() {
    let mut a = btusb(ALL);
    let made = call(0x0101, 0x02);
    a.input(End::Real, &made);
    assert_eq!(drain(&mut a, End::Real), vec![switch(2)]);
    assert_eq!(drain(&mut a, End::Host), vec![made]);
    let gone = ended(0x0101);
    a.input(End::Real, &gone);
    assert_eq!(drain(&mut a, End::Real), vec![switch(0)]);
    assert_eq!(drain(&mut a, End::Host), vec![gone]);
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// A wideband call takes 6 where R has it, else 1; an R off btusb is never asked.
#[test]
fn transparent_takes_6_where_r_has_it_else_1() {
    for (alts, want) in [(ALL, 6), (NO_6, 1)] {
        let mut a = btusb(alts);
        a.input(End::Real, &call(0x0101, 0x03));
        assert_eq!(drain(&mut a, End::Real), vec![switch(want)], "{alts:?}");
    }
    let mut other = with("hci_uart", ALL);
    other.input(End::Real, &call(0x0101, 0x03));
    assert!(drain(&mut other, End::Real).is_empty());
}

/// The voice setting the host wrote picks among CVSD's settings: 8-bit samples take the
/// links' count.
#[test]
fn the_hosts_voice_setting_picks_cvsds_setting() {
    let mut a = btusb(ALL);
    a.input(End::Host, &command(0x0c26, &[0x40, 0x00]));
    assert_eq!(answer_r(&mut a), vec![command(0x0c26, &[0x40, 0x00])]);
    a.input(End::Real, &call(0x0101, 0x02));
    a.input(End::Real, &call(0x0102, 0x02));
    assert_eq!(drain(&mut a, End::Real), vec![switch(1), switch(2)]);
}

/// A SCO link's Connection Complete takes CVSD's setting, where R's voice setting's air coding
/// is CVSD.
#[test]
fn a_sco_links_connection_complete_takes_cvsds_setting() {
    let mut a = btusb(ALL);
    a.input(End::Real, &connected(0x0101, 0x00));
    assert_eq!(drain(&mut a, End::Real), vec![switch(2)]);
    a.input(End::Real, &connected(0x0040, 0x01));
    assert!(drain(&mut a, End::Real).is_empty(), "an ACL link's");
}

/// A setting R lacks is not asked, and is counted; the one asked stays.
#[test]
fn a_setting_r_lacks_is_not_asked_and_is_counted() {
    let mut a = btusb(&[0, 1, 2]);
    a.input(End::Real, &call(0x0101, 0x02));
    a.input(End::Real, &call(0x0102, 0x02));
    assert_eq!(drain(&mut a, End::Real), vec![switch(2)]);
    assert_eq!(a.count(NO_SETTING), 1);
    a.input(End::Real, &ended(0x0102));
    assert!(a.next_packet(End::Real).is_none(), "2 is the one asked");
}

/// Where one of two calls ends, the call left keeps its setting, where btusb would take 0.
#[test]
fn when_one_of_two_calls_ends_the_other_keeps_its_setting() {
    let mut a = btusb(ALL);
    a.input(End::Real, &call(0x0101, 0x02));
    a.input(End::Real, &call(0x0102, 0x02));
    assert_eq!(drain(&mut a, End::Real), vec![switch(2), switch(4)]);
    a.input(End::Real, &ended(0x0101));
    assert_eq!(drain(&mut a, End::Real), vec![switch(2)]);
}

/// R7 for calls: the host's Reset disconnects its call's link with reason 0x15, before the ACL
/// link it rides on; R's audio and events for it go to neither stack, the host's audio on it
/// never reaches R, and its end takes setting 0.
#[test]
fn the_hosts_reset_ends_its_call_for_neither_stack() {
    let mut a = btusb(ALL);
    a.input(End::Real, &connected(0x0040, 0x01));
    a.input(End::Real, &call(0x0101, 0x02));
    assert_eq!(drain(&mut a, End::Real), vec![switch(2)]);
    a.input(End::Host, &command(hci::RESET, &[]));
    let sent = answer_r(&mut a);
    assert_eq!(sent[0], command(0x0406, &[0x01, 0x01, 0x15]));
    assert_eq!(sent[1], command(0x0406, &[0x40, 0x00, 0x15]));
    drain(&mut a, End::Host);
    a.input(End::Real, &audio(0x0101));
    a.input(End::Host, &audio(0x0101));
    assert_eq!(a.count(SCO_ENDED), 1);
    a.input(End::Real, &ended(0x0101));
    assert_eq!(drain(&mut a, End::Real), vec![switch(0)]);
    a.input(End::Real, &ended(0x0040));
    let heard = drain(&mut a, End::Host);
    assert!(heard.is_empty(), "{heard:02x?}");
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// Another peer over BR/EDR.
const KEYBOARD: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0x36];

/// The H4 bytes of a Command Status for `opcode` with `status`, allowing one command.
fn status(opcode: u16, status: u8) -> Vec<u8> {
    hci::command_status(opcode, status)
}

/// R's Synchronous Connection Complete for an eSCO link to `peer` on `handle`, with the air
/// mode `air`.
fn call_to(handle: u16, peer: [u8; 6], air: u8) -> Vec<u8> {
    let mut p = vec![0];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x02, 0x0c, 0x06, 0x3c, 0x00, 0x3c, 0x00, air]);
    event(hci::SYNC_CONNECTION_COMPLETE, &p)
}

/// R's Connection Complete for an ACL link to `peer` on `handle`.
fn linked_to(handle: u16, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![0];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x01, 0x00]);
    event(hci::CONNECTION_COMPLETE, &p)
}

/// R's Connection Request from `peer` for a link of `kind` (0x00 SCO, 0x01 ACL, 0x02 eSCO).
fn request(peer: [u8; 6], kind: u8) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(&[0x04, 0x02, 0x5a, kind]);
    event(hci::CONNECTION_REQUEST, &p)
}

/// Setup Synchronous Connection's parameters on the ACL link `handle` with `voice`.
fn setup(handle: u16, voice: u16) -> Vec<u8> {
    let mut p = handle.to_le_bytes().to_vec();
    p.extend_from_slice(&[0x40, 0x1f, 0, 0, 0x40, 0x1f, 0, 0, 0x0c, 0x00]);
    p.extend_from_slice(&voice.to_le_bytes());
    p.extend_from_slice(&[0x02, 0x3f, 0x03]);
    p
}

/// Enhanced Setup Synchronous Connection's parameters on the ACL link `handle`: CVSD with
/// `coded`-bit input, over the audio data path `path` both ways.
fn enhanced(handle: u16, coded: u16, path: u8) -> Vec<u8> {
    let mut p = handle.to_le_bytes().to_vec();
    p.extend_from_slice(&[0x40, 0x1f, 0, 0, 0x40, 0x1f, 0, 0]);
    p.extend_from_slice(&[0x02, 0, 0, 0, 0, 0x02, 0, 0, 0, 0]);
    p.extend_from_slice(&[0x3c, 0x00, 0x3c, 0x00]);
    p.extend_from_slice(&[0x00, 0x7d, 0, 0, 0x00, 0x7d, 0, 0]);
    p.extend_from_slice(&[0x04, 0, 0, 0, 0, 0x04, 0, 0, 0, 0]);
    p.extend_from_slice(&coded.to_le_bytes());
    p.extend_from_slice(&coded.to_le_bytes());
    p.extend_from_slice(&[0x02, 0x02, 0x00, 0x00, path, path, 0x10, 0x10]);
    p.extend_from_slice(&[0x0c, 0x00, 0x3f, 0x03, 0x02]);
    p
}

/// [`btusb`] with R's SCO buffers `n`, as R's init would have read them.
fn with_sco(alts: &'static [u8], n: u8) -> Arbiter {
    let mut a = btusb(alts);
    if let Some(claims) = a.claims.as_mut() {
        claims.buffers[5] = n;
        claims.buffers[6] = 0;
    }
    a
}

/// [`with_sco`] four SCO buffers, where the guest's create made its ACL link to the headset on
/// 0x0040, every answer taken.
fn guest_on_headset(alts: &'static [u8]) -> Arbiter {
    let mut a = with_sco(alts, 4);
    let mut create = HEADSET.to_vec();
    create.extend_from_slice(&[0x18, 0xcc, 0x01, 0x00, 0x00, 0x00, 0x01]);
    a.input(End::Guest, &command(0x0405, &create));
    answer_r(&mut a);
    a.input(End::Real, &linked_to(0x0040, HEADSET));
    drain(&mut a, End::Guest);
    assert_eq!(a.owners.given(0x0040), Some(Stack::Guest));
    a
}

/// [`guest_on_headset`] where the guest's call on its ACL link is up on 0x0101, CVSD with
/// 16-bit samples.
fn guest_calling(alts: &'static [u8]) -> Arbiter {
    let mut a = guest_on_headset(alts);
    a.input(End::Guest, &command(0x0428, &setup(0x0040, 0x0060)));
    answer_r(&mut a);
    a.input(End::Real, &call(0x0101, 0x02));
    drain(&mut a, End::Guest);
    drain(&mut a, End::Real);
    a
}

/// The guest's Setup Synchronous Connection on its own ACL link goes to R, and R's Synchronous
/// Connection Complete gives the guest the call's handle: the guest hears it, the host does
/// not, and the call's SCO data goes between R and the guest alone; the host's on it is
/// dropped, and the guest's Disconnect of it reaches R.
#[test]
fn the_guests_sco_on_its_acl_gives_it_the_sco_handle_and_its_data() {
    let mut a = guest_on_headset(ALL);
    let asked = command(0x0428, &setup(0x0040, 0x0060));
    a.input(End::Guest, &asked);
    assert_eq!(answer_r(&mut a), vec![asked]);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0428, 0)]);
    let made = call(0x0101, 0x02);
    a.input(End::Real, &made);
    assert_eq!(drain(&mut a, End::Guest), vec![made]);
    assert!(drain(&mut a, End::Host).is_empty());
    assert_eq!(drain(&mut a, End::Real), vec![switch(2)]);
    assert_eq!(a.owners.given(0x0101), Some(Stack::Guest));
    a.input(End::Real, &audio(0x0101));
    assert_eq!(drain(&mut a, End::Guest), vec![audio(0x0101)]);
    assert!(drain(&mut a, End::Host).is_empty());
    a.input(End::Guest, &audio(0x0101));
    assert_eq!(drain(&mut a, End::Real), vec![audio(0x0101)]);
    a.input(End::Host, &audio(0x0101));
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(HOST_SCO_ON_GUESTS), 1);
    let hang_up = command(0x0406, &[0x01, 0x01, 0x13]);
    a.input(End::Guest, &hang_up);
    assert_eq!(answer_r(&mut a), vec![hang_up]);
    a.input(End::Real, &ended(0x0101));
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![status(0x0406, 0), ended(0x0101)]
    );
    assert_eq!(drain(&mut a, End::Real), vec![switch(0)]);
}

/// The guest's SCO data on a handle that is no synchronous link of its own, its ACL link's
/// among them, never reaches R.
#[test]
fn the_guests_sco_off_its_own_calls_is_dropped() {
    let mut a = guest_on_headset(ALL);
    a.input(End::Guest, &audio(0x0040));
    a.input(End::Guest, &audio(0x0102));
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(GUEST_SCO_DROPPED), 2);
}

/// R's Connection Request of a SCO or eSCO link goes to the stack whose ACL link to the peer it
/// is, the host where no stack has one; the guest's Accept Synchronous Connection Request for
/// its own peer goes to R.
#[test]
fn an_inbound_sco_request_goes_to_the_acl_owner() {
    let mut a = guest_on_headset(ALL);
    a.input(End::Real, &linked_to(0x0041, KEYBOARD));
    drain(&mut a, End::Host);
    for kind in [0x00, 0x02] {
        a.input(End::Real, &request(HEADSET, kind));
        assert_eq!(drain(&mut a, End::Guest), vec![request(HEADSET, kind)]);
        assert!(drain(&mut a, End::Host).is_empty());
        a.input(End::Real, &request(KEYBOARD, kind));
        assert_eq!(drain(&mut a, End::Host), vec![request(KEYBOARD, kind)]);
        assert!(drain(&mut a, End::Guest).is_empty());
    }
    let stranger = [0x51, 0x52, 0x53, 0x54, 0x55, 0x56];
    a.input(End::Real, &request(stranger, 0x02));
    assert_eq!(drain(&mut a, End::Host), vec![request(stranger, 0x02)]);
    let mut accept = HEADSET.to_vec();
    accept.extend_from_slice(&[0x40, 0x1f, 0, 0, 0x40, 0x1f, 0, 0, 0xff, 0xff]);
    accept.extend_from_slice(&[0x60, 0x00, 0xff, 0x3f, 0x00]);
    let accept = command(0x0429, &accept);
    a.input(End::Guest, &accept);
    assert_eq!(answer_r(&mut a), vec![accept]);
    let made = call(0x0101, 0x02);
    a.input(End::Real, &made);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0429, 0), made]);
}

/// R's voice setting is the host's: the guest's Accept Connection Request of R's SCO request
/// goes to R as Accept Synchronous Connection Request with the guest's own voice setting,
/// answered here, and the call's sample size is the guest's (8-bit: btusb's setting 1, where
/// R's 16-bit voice setting would take 2). Its Reject Connection Request goes as Reject
/// Synchronous Connection Request.
#[test]
fn the_guests_legacy_accept_of_sco_becomes_accept_synchronous_with_its_voice_setting() {
    let mut a = guest_on_headset(ALL);
    a.input(End::Guest, &command(0x0c26, &[0x40, 0x00]));
    drain(&mut a, End::Guest);
    assert!(
        a.next_packet(End::Real).is_none(),
        "R's voice setting is the host's"
    );
    a.input(End::Real, &request(HEADSET, 0x00));
    drain(&mut a, End::Guest);
    let mut accept = HEADSET.to_vec();
    accept.push(0x01);
    a.input(End::Guest, &command(0x0409, &accept));
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0409, 0)]);
    let mut sync = HEADSET.to_vec();
    sync.extend_from_slice(&[0x40, 0x1f, 0, 0, 0x40, 0x1f, 0, 0, 0xff, 0xff]);
    sync.extend_from_slice(&[0x40, 0x00, 0xff, 0x3f, 0x00]);
    assert_eq!(answer_r(&mut a), vec![command(0x0429, &sync)]);
    assert!(
        drain(&mut a, End::Guest).is_empty(),
        "R's answer is not the guest's"
    );
    let made = call(0x0101, 0x02);
    a.input(End::Real, &made);
    assert_eq!(drain(&mut a, End::Guest), vec![made]);
    assert_eq!(drain(&mut a, End::Real), vec![switch(1)]);
    a.input(End::Real, &request(HEADSET, 0x02));
    drain(&mut a, End::Guest);
    let mut reject = HEADSET.to_vec();
    reject.push(0x0d);
    a.input(End::Guest, &command(0x040a, &reject));
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x040a, 0)]);
    assert_eq!(answer_r(&mut a), vec![command(0x042a, &reject)]);
}

/// The guest's Enhanced Setup Synchronous Connection with an audio data path other than HCI is
/// refused with Invalid HCI Command Parameters, counted, and never reaches R; one over HCI
/// goes to R as it is.
#[test]
fn an_enhanced_setup_with_a_non_hci_path_is_refused() {
    let mut a = guest_on_headset(ALL);
    a.input(End::Guest, &command(0x043d, &enhanced(0x0040, 16, 0x01)));
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x043d, 0x12)]);
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(NOT_HCI_PATH), 1);
    let over_hci = command(0x043d, &enhanced(0x0040, 16, 0x00));
    a.input(End::Guest, &over_hci);
    assert_eq!(answer_r(&mut a), vec![over_hci]);
}

/// btusb's setting counts both stacks' calls, with 16-bit samples where any call has them,
/// each call's sample size the one its own setup named: the host's 8-bit call takes 1, the
/// guest's 16-bit call beside it 4, and the host's left alone 1 again.
#[test]
fn the_alternate_setting_counts_both_stacks_calls_with_each_links_sample_size() {
    let mut a = guest_on_headset(ALL);
    a.input(End::Real, &linked_to(0x0041, KEYBOARD));
    drain(&mut a, End::Host);
    a.input(End::Host, &command(0x0428, &setup(0x0041, 0x0040)));
    answer_r(&mut a);
    a.input(End::Real, &call_to(0x0102, KEYBOARD, 0x02));
    assert_eq!(drain(&mut a, End::Real), vec![switch(1)]);
    a.input(End::Guest, &command(0x0428, &setup(0x0040, 0x0060)));
    answer_r(&mut a);
    a.input(End::Real, &call(0x0101, 0x02));
    assert_eq!(drain(&mut a, End::Real), vec![switch(4)]);
    a.input(End::Real, &ended(0x0101));
    assert_eq!(drain(&mut a, End::Real), vec![switch(1)]);
    a.input(End::Guest, &command(0x043d, &enhanced(0x0040, 16, 0x00)));
    answer_r(&mut a);
    a.input(End::Real, &call(0x0103, 0x02));
    assert_eq!(
        drain(&mut a, End::Real),
        vec![switch(4)],
        "an enhanced 16-bit call"
    );
}

/// R's erroneous data reporting is the host's: in R's SCO data to the guest, the packet status
/// bits are cleared until the guest turns its own reporting on; the host's data keeps them.
#[test]
fn packet_status_is_cleared_for_a_guest_that_asked_none() {
    let mut a = guest_calling(ALL);
    let flagged = |handle: u16| {
        let mut p = audio(handle);
        p[2] |= 0x10;
        p
    };
    a.input(End::Real, &flagged(0x0101));
    assert_eq!(drain(&mut a, End::Guest), vec![audio(0x0101)]);
    a.input(End::Guest, &command(0x0c5b, &[0x01]));
    drain(&mut a, End::Guest);
    a.input(End::Real, &flagged(0x0101));
    assert_eq!(drain(&mut a, End::Guest), vec![flagged(0x0101)]);
    a.input(End::Real, &call_to(0x0102, KEYBOARD, 0x02));
    drain(&mut a, End::Host);
    a.input(End::Real, &flagged(0x0102));
    assert_eq!(drain(&mut a, End::Host), vec![flagged(0x0102)]);
}

/// Where R has fewer than two SCO buffers, the guest has no share of them: its setups and
/// accepts of a synchronous link are refused with Command Disallowed, counted, and never reach
/// R; the host's go as before.
#[test]
fn a_guest_without_an_sco_share_is_refused_its_calls() {
    let mut a = guest_on_headset(ALL);
    if let Some(claims) = a.claims.as_mut() {
        claims.buffers[5] = 1;
    }
    a.input(End::Guest, &command(0x0428, &setup(0x0040, 0x0060)));
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0428, 0x0c)]);
    a.input(End::Real, &request(HEADSET, 0x00));
    drain(&mut a, End::Guest);
    let mut accept = HEADSET.to_vec();
    accept.push(0x01);
    a.input(End::Guest, &command(0x0409, &accept));
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0409, 0x0c)]);
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(NO_GUEST_SCO), 2);
    a.input(End::Real, &linked_to(0x0041, KEYBOARD));
    drain(&mut a, End::Host);
    let hosts = command(0x0428, &setup(0x0041, 0x0060));
    a.input(End::Host, &hosts);
    assert_eq!(answer_r(&mut a), vec![hosts]);
}

/// The guest's Reset ends its call before the ACL link it rides on, each with reason 0x15; R's
/// audio and events for them go to neither stack, the guest's audio on its call never reaches
/// R, and the host's call stays.
#[test]
fn the_guests_reset_ends_its_call_before_its_acl_link() {
    let mut a = guest_calling(ALL);
    a.input(End::Real, &linked_to(0x0041, KEYBOARD));
    a.input(End::Real, &call_to(0x0102, KEYBOARD, 0x02));
    drain(&mut a, End::Host);
    drain(&mut a, End::Real);
    a.input(End::Guest, &command(hci::RESET, &[]));
    let sent = answer_r(&mut a);
    assert_eq!(sent[0], command(0x0406, &[0x01, 0x01, 0x15]));
    assert_eq!(sent[1], command(0x0406, &[0x40, 0x00, 0x15]));
    assert_eq!(sent.len(), 2, "{sent:02x?}");
    a.input(End::Real, &audio(0x0101));
    a.input(End::Guest, &audio(0x0101));
    assert!(a.next_packet(End::Real).is_none());
    a.input(End::Real, &ended(0x0101));
    a.input(End::Real, &ended(0x0040));
    assert_eq!(
        drain(&mut a, End::Real),
        vec![switch(2)],
        "the host's call left"
    );
    let heard = drain(&mut a, End::Guest);
    assert_eq!(
        heard,
        vec![event(hci::COMMAND_COMPLETE, &[1, 0x03, 0x0c, 0])]
    );
    a.input(End::Real, &audio(0x0102));
    assert_eq!(drain(&mut a, End::Host), vec![audio(0x0102)]);
}
