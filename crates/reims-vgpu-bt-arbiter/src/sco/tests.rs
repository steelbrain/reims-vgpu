use super::{Air, Sco};
use crate::arbiter::Stack;
use crate::bounded::Full;

/// R's settings 0 to 6.
const ALL: u8 = 0b0111_1111;
/// R's settings 0 to 5: no wideband speech's.
const NO_6: u8 = 0b0011_1111;

/// `n` links with `air` on handles 1 to `n`, R's voice setting `voice`.
fn with(n: u16, air: Air, voice: u16) -> Sco {
    let mut s = Sco::new(16);
    s.answered(0x0c26, &voice.to_le_bytes(), &[]);
    for h in 1..=n {
        s.opened(h, air).unwrap();
    }
    s
}

/// The setting is btusb's for each count and air mode: for CVSD the count, or with 16-bit
/// samples 2, 4 and 5 for one, two, and three links or more; for transparent, 6 where R has it,
/// else 1; 0 for no link, or links of an air mode btusb is told nothing of.
#[test]
fn the_setting_is_btusbs_for_each_count_and_air_mode() {
    for (n, eight, sixteen) in [(1, 1, 2), (2, 2, 4), (3, 3, 5), (4, 4, 5)] {
        assert_eq!(with(n, Air::Cvsd, 0x0040).wanted(ALL), eight, "{n}");
        assert_eq!(with(n, Air::Cvsd, 0x0060).wanted(ALL), sixteen, "{n}");
    }
    assert_eq!(with(1, Air::Transparent, 0x0063).wanted(ALL), 6);
    assert_eq!(with(1, Air::Transparent, 0x0063).wanted(NO_6), 1);
    assert_eq!(with(0, Air::Cvsd, 0x0060).wanted(ALL), 0);
    assert_eq!(with(1, Air::Other, 0x0060).wanted(ALL), 0);
    assert_eq!(Air::of(0x02), Air::Cvsd);
    assert_eq!(Air::of(0x03), Air::Transparent);
    assert_eq!(Air::of(0x00), Air::Other);
}

/// The setting follows the latest link still live of an air mode btusb is told of: where one
/// of two calls ends, the call left keeps its own setting, where btusb takes 0.
#[test]
fn the_call_left_keeps_its_setting() {
    let mut s = with(0, Air::Cvsd, 0x0060);
    s.opened(1, Air::Transparent).unwrap();
    s.opened(2, Air::Cvsd).unwrap();
    assert_eq!(s.wanted(ALL), 4);
    assert!(s.closed(2));
    assert_eq!(s.wanted(ALL), 6);
    s.opened(3, Air::Other).unwrap();
    assert_eq!(s.wanted(ALL), 6, "a u-law link picks nothing");
    s.opened(4, Air::Cvsd).unwrap();
    assert!(s.closed(1));
    assert_eq!(s.wanted(ALL), 4, "two links left, the latest CVSD");
}

/// A setting is asked where it changes and R has it (0 always), and is then the one asked; one
/// R lacks is not asked.
#[test]
fn a_setting_is_asked_where_it_changes_and_r_has_it() {
    let has = 0b0000_0111;
    let mut s = with(0, Air::Cvsd, 0x0060);
    assert_eq!(s.switch(has), None, "0 is taken as R's");
    s.opened(1, Air::Cvsd).unwrap();
    assert_eq!(s.switch(has), Some(Ok(2)));
    assert_eq!(s.switch(has), None);
    s.opened(2, Air::Cvsd).unwrap();
    assert_eq!(s.switch(has), Some(Err(4)), "R lacks 4");
    assert!(s.closed(2));
    assert_eq!(s.switch(has), None, "2 is the one asked");
    assert!(s.closed(1));
    assert!(!s.closed(1));
    assert_eq!(s.switch(has), Some(Ok(0)));
}

/// R's voice setting is the last R told or took: its answer to Read Voice Setting, or a Write
/// Voice Setting it took; 0 before any. A SCO link's air mode is CVSD where its air coding is.
#[test]
fn the_voice_setting_is_the_last_r_told_or_took() {
    let mut s = Sco::new(16);
    assert_eq!(s.voice(), 0);
    assert_eq!(s.legacy_air(), Air::Cvsd);
    s.answered(0x0c25, &[], &[0x60, 0x00]);
    assert_eq!(s.voice(), 0x0060);
    s.answered(0x0c26, &[0x63, 0x00], &[]);
    assert_eq!(s.voice(), 0x0063);
    assert_eq!(s.legacy_air(), Air::Other);
    s.answered(0x0c1a, &[0x03], &[]);
    assert_eq!(s.voice(), 0x0063, "another command's");
}

/// The links table holds its capacity and refuses the next link; a link R makes again on a
/// handle it holds takes its place.
#[test]
fn the_sco_table_past_capacity_refuses() {
    let mut s = Sco::new(2);
    assert_eq!(s.opened(1, Air::Cvsd), Ok(()));
    assert_eq!(s.opened(2, Air::Cvsd), Ok(()));
    assert_eq!(s.opened(3, Air::Cvsd), Err(Full));
    assert_eq!(s.opened(2, Air::Transparent), Ok(()));
    assert_eq!(s.len(), 2);
}

/// The host's Reset forgets its links, and a link R makes as it resets; each is disconnected
/// once, and is forgotten until its end.
#[test]
fn forgotten_links_are_disconnected_once() {
    let mut s = with(2, Air::Cvsd, 0x0060);
    s.forget_all(Stack::Host);
    s.opened(3, Air::Cvsd).unwrap();
    assert!(!s.forgotten(3));
    s.forget(3);
    let mut sent = Vec::new();
    while let Some(h) = s.to_disconnect(Stack::Host) {
        sent.push(h);
    }
    assert_eq!(sent, vec![1, 2, 3]);
    assert!(s.forgotten(1));
    assert!(s.closed(1));
    assert!(!s.forgotten(1));
}

/// Each link's sample size is its own: CVSD takes its 16-bit settings while any link has
/// 16-bit samples, whichever stack's it is, and the count is both stacks' links.
#[test]
fn each_links_sample_size_is_its_own() {
    let mut s = with(0, Air::Cvsd, 0x0060);
    s.opened_as(1, Air::Cvsd, false, Stack::Host).unwrap();
    assert_eq!(s.wanted(ALL), 1, "one 8-bit link");
    s.opened_as(2, Air::Cvsd, true, Stack::Guest).unwrap();
    assert_eq!(s.wanted(ALL), 4, "two links, one 16-bit");
    assert!(s.closed(2));
    assert_eq!(s.wanted(ALL), 1);
    s.opened(3, Air::Cvsd).unwrap();
    assert_eq!(
        s.wanted(ALL),
        4,
        "the host's link of R's 16-bit voice setting"
    );
}

/// A stack's Reset forgets its own links alone, and only its own are disconnected for it.
#[test]
fn a_stacks_reset_forgets_its_own_links_alone() {
    let mut s = Sco::new(16);
    s.opened_as(1, Air::Cvsd, true, Stack::Host).unwrap();
    s.opened_as(2, Air::Cvsd, true, Stack::Guest).unwrap();
    s.forget_all(Stack::Guest);
    assert!(!s.forgotten(1));
    assert!(s.forgotten(2));
    assert_eq!(s.to_disconnect(Stack::Host), None);
    assert_eq!(s.to_disconnect(Stack::Guest), Some(2));
    assert_eq!(s.to_disconnect(Stack::Guest), None);
}

/// R's requests, and the stacks' setups and accepts, end with the link they make: an accept
/// toward the peer names the link's sample size, else its stack's setup; a stack's Reset ends
/// the requests that went to it and its setup. Past the ones kept, a request or accept is not
/// kept.
#[test]
fn requests_setups_and_accepts_end_with_their_links() {
    let peer = [1, 2, 3, 4, 5, 6];
    let other = [9, 2, 3, 4, 5, 6];
    let mut s = Sco::new(16);
    assert!(s.offered(peer, Stack::Guest));
    assert_eq!(s.offer_to(peer), Some(Stack::Guest));
    assert!(s.accepting(peer, false));
    s.setting_up(Stack::Guest, true);
    assert_eq!(s.completed(peer, Stack::Guest), Some(false), "the accept's");
    assert_eq!(s.offer_to(peer), None);
    assert_eq!(s.completed(other, Stack::Guest), Some(true), "the setup's");
    assert_eq!(s.completed(other, Stack::Guest), None);
    assert!(s.offered(peer, Stack::Host));
    s.setting_up(Stack::Host, true);
    s.reset(Stack::Host);
    assert_eq!(s.offer_to(peer), None);
    assert_eq!(s.completed(other, Stack::Host), None);
    for n in 0..4u8 {
        assert!(s.offered([n, 0, 0, 0, 0, 0], Stack::Host));
        assert!(s.accepting([n, 0, 0, 0, 0, 0], true));
    }
    assert!(!s.offered(peer, Stack::Host));
    assert!(!s.accepting(peer, true));
}
