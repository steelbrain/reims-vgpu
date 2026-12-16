use super::{Air, Sco};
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
    s.forget_all();
    s.opened(3, Air::Cvsd).unwrap();
    assert!(!s.forgotten(3));
    s.forget(3);
    let mut sent = Vec::new();
    while let Some(h) = s.to_disconnect() {
        sent.push(h);
    }
    assert_eq!(sent, vec![1, 2, 3]);
    assert!(s.forgotten(1));
    assert!(s.closed(1));
    assert!(!s.forgotten(1));
}
