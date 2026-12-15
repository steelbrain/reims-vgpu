use super::{NO_SETTING, SCO_ENDED};
use crate::arbiter::{Arbiter, End};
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
