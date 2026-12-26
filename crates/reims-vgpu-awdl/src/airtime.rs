//! How long a frame keeps the air: what a guest's end plans by, and what the radio's side of it charges
//! a guest for. So both go by one reckoning.

/// What is taken for a frame for one node where nothing says how fast it goes, in kbit/s: the rate a
/// card takes for a node it knows nothing of.
pub const UNKNOWN: u32 = 12_000;
/// How long the air is taken around a frame's own bytes, for its start, the pause after it and its
/// acknowledgement, in microseconds, about.
const AROUND: u64 = 150;

/// About how long a frame of `len` bytes that is sent once at `kbits` a second keeps the air, with its
/// acknowledgement, in microseconds.
pub fn once(len: usize, kbits: u32) -> u64 {
    let bits = u64::try_from(len).unwrap_or(u64::MAX).saturating_mul(8);
    // The slowest there is has 1 Mbit/s.
    let kbits = u64::from(kbits.max(1_000));
    let own = bits.saturating_mul(1_000).checked_div(kbits);
    own.unwrap_or(bits).saturating_add(AROUND)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_keeps_the_air_by_its_length_and_its_rate() {
        assert_eq!(once(1500, UNKNOWN), 1150);
        assert_eq!(once(1500, 6_000), 2150);
        assert_eq!(once(1500, 65_000), 334);
        assert_eq!(once(0, 65_000), 150);
        assert_eq!(once(125, 0), 1150, "a rate there is none of");
        assert!(once(usize::MAX, 1) > 0);
    }
}
