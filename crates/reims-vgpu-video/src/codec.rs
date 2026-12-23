//! The codecs above the hardware, for every backend: each codec's syntax
//! and the part of its decoding process a stateless accelerator is not
//! given, in plain Rust with no FFI.
//!
//! - [`av1`] is AV1's: OBUs, `av1C`, the sequence header, frame headers with
//!   the processes that set what the hardware is given, tile groups and the
//!   reference slots, over an `Accelerator` that decodes the tiles.
//! - [`encode`] is the H.264 and HEVC encoders' portable half: their
//!   settings, the GOP and decode times, the parameter sets, slice headers
//!   and configuration records the VA-API backend packs, and the rate
//!   control of a stream held to a hard limit, over an `Accelerator` that
//!   codes the slice data.
//! - [`h264`] is H.264's: NAL units, `avcC`, parameter sets, slice
//!   headers, order counts and the DPB, over an `Accelerator` that decodes
//!   the slice data.
//! - [`hevc`] is HEVC's: NAL units, `hvcC`, parameter sets with their
//!   reference picture sets, slice segment headers, order counts and the
//!   DPB, over an `Accelerator` likewise. It shares H.264's bit reader.
//! - [`kept`] keeps the part of an H.264 or HEVC stream that makes its
//!   decoder's state again in another process.
//! - [`vp9`] is VP9's: superframes, `vpcC`, the uncompressed header and
//!   what it keeps between frames, the derived quantizer scales and filter
//!   levels, and the eight reference slots, over an `Accelerator` that
//!   decodes the compressed header and the tiles.

// The crate's lint set, core's but its division lint: the decoding
// processes divide by what the standards divide by. Tests are exempt as in
// core: clippy.toml lets them unwrap, index and panic, and the conversion
// and arithmetic lints apply outside cfg(test) only. Under
// `arithmetic_side_effects` each operation that can overflow says what the
// standard means there: checked where an overflow is invalid input, which
// the stream is refused for; wrapping where the standard wraps; saturating
// where it clips, or where what the value is compared with comes out as
// the standard's unbounded arithmetic would. One whose operands' bounds
// keep it from overflowing at all is written plainly where the lint sees
// those bounds, as for a byte widened before a constant is added to it;
// checked against its function's overflow or truncation error where the
// function has one; and saturating, with the bound stated at the site,
// where it has none. A division by what a stream codes is by a NonZero
// type, or checked.
#![deny(
    unsafe_code,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::disallowed_types,
    clippy::disallowed_methods,
    clippy::mod_module_files
)]
#![cfg_attr(
    not(test),
    deny(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        clippy::arithmetic_side_effects
    )
)]

pub mod av1;
mod bits;
mod dpb;
pub mod encode;
pub mod h264;
pub mod hevc;
pub mod kept;
mod num;
pub mod vp9;

/// Whether a later picture of its stream may predict from a picture, as its first slice says:
/// what each codec's decoder tells its accelerator as it asks for the picture's storage
/// (`h264::Accelerator::new_picture`, `hevc::Accelerator::new_picture`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PictureRole {
    /// A later picture may predict from it.
    Reference,
    /// No later picture predicts from it: H.264's `nal_ref_idc` 0; HEVC's sub-layer
    /// non-reference picture of the highest sub-layer the SPS has.
    NonReference,
}

/// The picture a decoder's last sample started, as its first slice says, and the order count
/// its decode derived: what a host's video session logs of its first decode
/// (`h264::Decoder::last_picture`, `hevc::Decoder::last_picture`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureStart {
    /// Its first slice's `slice_type`: `I`, `P` or `B`, and H.264's `SP` and `SI`.
    pub slice_type: &'static str,
    /// Whether it is an IDR picture.
    pub idr: bool,
    /// Its `frame_num`: H.264's alone.
    pub frame_num: Option<u32>,
    /// Its order count: H.264's `PicOrderCnt()` of the frame, HEVC's `PicOrderCntVal`; `None`
    /// where its decode stopped before deriving it.
    pub poc: Option<i32>,
}

impl std::fmt::Display for PictureStart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "slice type {}", self.slice_type)?;
        if self.idr {
            f.write_str(" (IDR)")?;
        }
        if let Some(frame_num) = self.frame_num {
            write!(f, ", frame_num {frame_num}")?;
        }
        match self.poc {
            Some(poc) => write!(f, ", POC {poc}"),
            None => f.write_str(", POC not derived"),
        }
    }
}

/// The fuzzers' harness: each codec's tests have a `fuzz` module of their
/// own, and the paravirtual protocol's messages one.
#[cfg(test)]
#[expect(
    unsafe_code,
    reason = "its counting allocator implements GlobalAlloc, and it reads the CPU time"
)]
pub(crate) mod fuzz_support;

/// The unit tests count their allocations, so that each fuzz input is
/// held to a memory bound.
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: fuzz_support::CountingAllocator = fuzz_support::CountingAllocator;
