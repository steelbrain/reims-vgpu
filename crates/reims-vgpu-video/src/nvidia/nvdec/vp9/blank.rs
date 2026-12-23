//! The hidden frame that empties NVDEC's segment map.
//!
//! A VP9 frame may take its blocks' segments from the map of the frame
//! decoded before it, or predict its own map from that one, and the map
//! counts as empty where that frame was of another size
//! (`load_previous_segment_ids`), as each spatial layer of a video call's
//! sample is. NVDEC reads the map it keeps whatever its size, and has no
//! parameter that says it is empty: from its second sample on, each layer
//! of such a stream decoded wrongly. With a [`blank_frame`] of the frame's
//! size decoded before it, whose map is all segment 0, every layer is
//! libvpx's (both measured on an RTX 2080 and an RTX 3090).

use crate::codec::encode::bits::BitWriter;
use crate::codec::num::ToUsize;
use crate::codec::vp9::header::FrameHeader;

/// `sync_code` (7.2).
const SYNC_CODE: u32 = 0x49_83_42;

/// The bytes of zeros of the blank frame's compressed header, and of its
/// tiles for each block of 64x64: more than their symbols take.
const COMPRESSED: u32 = 16;
const TILE_BYTES: u32 = 64;

/// Whether the frame of `h` reads a segment map that is to be empty, where
/// NVDEC keeps that of a frame of size `mapped`, or of none it is known of:
/// where the frame's blocks take their segments from the map before it, as
/// the frame codes none of its own or predicts it, and that map is another
/// size's. An intra or error resilient frame reads none
/// (`setup_past_independence`).
pub(super) fn reads_an_empty_map(h: &FrameHeader, mapped: Option<(u32, u32)>) -> bool {
    let seg = &h.segmentation;
    seg.enabled
        && (!seg.update_map || seg.temporal_update)
        && !h.is_intra()
        && !h.error_resilient_mode
        && mapped != Some((h.width, h.height))
}

/// A hidden intra-only frame of `h`'s size and format, after which the
/// segment map is of that size and all segment 0. It changes nothing else a
/// later frame reads: it fills no slot and saves no probabilities, and the
/// next frame takes no motion vectors from a hidden intra frame, as it takes
/// none from the frame of another size before it (7.2). Its compressed
/// header and its tiles are zeros, from which the arithmetic decoder reads
/// each symbol's 0 (9.2): blocks of 64x64 in segment 0, predicted from
/// their edges' mean, with no residual.
pub(super) fn blank_frame(h: &FrameHeader) -> Vec<u8> {
    let mut w = BitWriter::new();
    // frame_marker, and the profile's low bit first.
    w.u(2, 2);
    w.bit(h.profile & 1 == 1);
    w.bit(h.profile >> 1 == 1);
    // Shows no slot; no key frame, a 1; not shown; not error resilient;
    // intra-only; resets no saved probabilities, two bits.
    w.u(7, 0b010_0100);
    w.u(24, SYNC_CODE);
    if h.profile >= 2 {
        // The depth, BT.709, studio range.
        w.bit(h.color.bit_depth == 12);
        w.u(4, 0b0100);
    }
    // Refreshes no slot; its size, which it is rendered at.
    w.u(8, 0);
    w.u(16, h.width - 1);
    w.u(16, h.height - 1);
    w.bit(false);
    // Saves no probabilities, frame parallel, context 0.
    w.u(4, 0b0100);
    // No loop filter: a level of 0, a sharpness of 0, no deltas.
    w.u(10, 0);
    // A quantizer of 1, with no deltas: one of 0 is lossless.
    w.u(8, 1);
    w.u(3, 0);
    // Segmentation, with a map: its seven probabilities the 255 they are where
    // not coded; not predicted; no features.
    w.u(11, 0b110_0000_0000);
    // As few tile columns as the width takes, of at most 64 blocks of 64 and
    // at least 4; one tile row.
    let blocks = h.width.div_ceil(64);
    let columns = blocks.div_ceil(64).next_power_of_two();
    if columns * 8 <= blocks {
        w.bit(false);
    }
    w.bit(false);
    w.u(16, COMPRESSED);
    let mut frame = w.into_bytes();
    frame.resize(frame.len() + COMPRESSED.to_usize(), 0);
    for column in 0..columns {
        let wide = blocks * (column + 1) / columns - blocks * column / columns;
        let bytes = wide * h.height.div_ceil(64) * TILE_BYTES;
        // The last tile has no size before it.
        if column + 1 < columns {
            frame.extend(bytes.to_be_bytes());
        }
        frame.resize(frame.len() + bytes.to_usize(), 0);
    }
    frame
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vp9::header::{self, State};
    use crate::codec::vp9::tests::{FrameSpec, SegmentationSpec};

    /// The header of `spec`'s frame, after a key frame of its profile.
    fn header_of(spec: &FrameSpec) -> FrameHeader {
        let key = FrameSpec {
            profile: spec.profile,
            twelve_bit: spec.twelve_bit,
            ..FrameSpec::key(64, 64)
        };
        let (_, state) = header::parse(&key.write(), &State::default(), &[None; 8]).unwrap();
        let (h, _) = header::parse(&spec.write(), &state, &[Some(spec.size); 8]).unwrap();
        h
    }

    /// The blank frame is a hidden intra-only one of the frame's size and
    /// depth that fills no slot, saves no probabilities and codes a segment
    /// map of its own with no features, at every count of tile columns, and
    /// its tiles end where it does.
    #[test]
    fn a_blank_frame_codes_an_empty_map_and_keeps_nothing_else() {
        for (profile, twelve_bit, depth) in [(0, false, 8), (2, false, 10), (2, true, 12)] {
            for size in [(160, 90), (511, 1), (512, 64), (4096, 65), (4097, 2160)] {
                let of = header_of(&FrameSpec {
                    profile,
                    twelve_bit,
                    size,
                    ..FrameSpec::inter(size.0, size.1)
                });
                let frame = blank_frame(&of);
                let (h, _) = header::parse(&frame, &State::default(), &[None; 8]).unwrap();
                assert_eq!((h.width, h.height), size);
                assert_eq!((u32::from(h.profile), h.color.bit_depth), (profile, depth));
                assert!(h.intra_only && !h.key_frame && !h.show_frame, "{size:?}");
                assert_eq!((h.refresh_frame_flags, h.reset_frame_context), (0, 0));
                assert!(!h.refresh_frame_context && !h.error_resilient_mode);
                assert_eq!((h.loop_filter.level, h.quantization.base_q_idx), (0, 1));
                let seg = &h.segmentation;
                assert!(seg.enabled && seg.update_map && !seg.temporal_update);
                assert_eq!(seg.tree_probs, [255; 7]);
                assert_eq!(seg.feature_enabled, [[false; 4]; 8]);

                let columns = 1 << h.tile_cols_log2;
                assert_eq!(columns, size.0.div_ceil(4096), "{size:?}");
                assert_eq!(h.tile_rows_log2, 0);
                let headers = u32::from(h.uncompressed_header_size) + COMPRESSED;
                let mut tiles = &frame[headers as usize..];
                for _ in 1..columns {
                    let (bytes, rest) = tiles.split_first_chunk::<4>().unwrap();
                    tiles = &rest[u32::from_be_bytes(*bytes) as usize..];
                }
                assert!(!tiles.is_empty() && frame[headers as usize - 16..][..16] == [0; 16]);
            }
        }
    }

    /// The map is emptied for a frame that reads the one before it, where
    /// that one is another size's or unknown: not for the next frame of the
    /// same size, one that codes its map whole, or one that starts afresh.
    #[test]
    fn the_map_is_emptied_where_a_frame_reads_that_of_another_size() {
        let with = |segmentation: Option<SegmentationSpec>| FrameSpec {
            segmentation,
            ..FrameSpec::inter(320, 180)
        };
        let coded = |pred| {
            with(Some(SegmentationSpec {
                update_map: Some(([None; 7], pred)),
                update_data: None,
            }))
        };
        let kept = with(Some(SegmentationSpec::default()));
        let predicted = coded(Some([None; 3]));
        for spec in [&kept, &predicted] {
            let h = header_of(spec);
            assert!(!reads_an_empty_map(&h, Some((320, 180))));
            assert!(reads_an_empty_map(&h, Some((160, 90))));
            assert!(reads_an_empty_map(&h, None));
        }
        let resilient = FrameSpec {
            error_resilient: true,
            ..kept.clone()
        };
        let key = FrameSpec {
            segmentation: kept.segmentation.clone(),
            ..FrameSpec::key(320, 180)
        };
        for spec in [with(None), coded(None), resilient, key] {
            assert!(!reads_an_empty_map(&header_of(&spec), Some((160, 90))));
        }
    }
}
