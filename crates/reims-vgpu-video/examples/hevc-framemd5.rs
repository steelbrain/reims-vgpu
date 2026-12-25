//! Decodes an HEVC stream with [`reims_vgpu_video::vaapi::HevcDecoder`] and
//! prints each frame's MD5 over its planes, packed, in the order the
//! decoder emits them: luma, then interleaved Cb and Cr, in the two planes a
//! VideoToolbox decoder's picture lands in: NV12 for Main, P010 (little-endian
//! 16-bit samples) for Main 10, and for the range extensions, which the
//! decoder is told to land (`lands_range_extensions`), P012 for 4:2:0 at 12
//! bits, NV16, P210 and P212 for 4:2:2 at 8, 10 and 12 bits (chroma as tall
//! as luma), and NV24, P410 and P412 for 4:4:4 (chroma as wide and tall). With
//! display order this is what `ffmpeg -f framemd5 -pix_fmt nv12` (or `p010le`,
//! `p012le`, `nv16`, `p210le`, `p212le`, `nv24`, `p410le` or `p412le`) prints
//! for the same stream, so a software decode is the reference
//! (tools/hevc-check.sh).
//!
//! ```sh
//! hevc-framemd5 /dev/dri/renderD128 stream.mp4 [options]
//! ```
//!
//! The options, and what it prints, are common/framemd5.rs's.

#[cfg(any(target_os = "linux", windows))]
#[path = "common/framemd5.rs"]
mod framemd5;

#[cfg(any(target_os = "linux", windows))]
fn main() -> std::process::ExitCode {
    framemd5::main::<reims_vgpu_video::vaapi::HevcDecoder>()
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {
    eprintln!("hevc-framemd5 needs Linux or Windows, and libva");
}

#[cfg(any(target_os = "linux", windows))]
mod stream {
    use reims_vgpu_video::codec::hevc::{OutputOrder, hvcc::DecoderConfiguration, nal};
    use reims_vgpu_video::vaapi::{Display, Error, Frame, HevcDecoder, TargetCodec, TargetFor};
    use reims_vgpu_video_conformance::mp4::{self, Track};

    use super::framemd5::Decode;

    impl Decode for HevcDecoder {
        const NAME: &'static str = "hevc-framemd5";
        const CODEC: TargetCodec = TargetCodec::Hevc;
        const LENGTH_SIZE_BYTE: usize = 21;

        fn track(file: &[u8]) -> Result<Track, String> {
            mp4::hevc_track(file)
        }

        fn length_size(record: &[u8]) -> Result<u8, String> {
            DecoderConfiguration::parse(record)
                .map(|record| record.length_size)
                .map_err(|e| e.to_string())
        }

        fn access_units(stream: &[u8]) -> Vec<&[u8]> {
            nal::access_units(stream)
        }

        fn new(display: &Display, record: &[u8]) -> Result<Self, Error> {
            let mut decoder = Self::new(display, record)?;
            decoder.lands_range_extensions();
            Ok(decoder)
        }

        fn new_annex_b(display: &Display) -> Self {
            let mut decoder = Self::new_annex_b(display);
            decoder.lands_range_extensions();
            decoder
        }

        fn set_output_order(&mut self, order: OutputOrder) {
            Self::set_output_order(self, order);
        }

        fn decode_into(
            &mut self,
            sample: &[u8],
            id: u64,
            target: Option<TargetFor>,
        ) -> Result<Vec<Frame>, Error> {
            Self::decode_into(self, sample, id, target)
        }

        fn flush(&mut self) -> Result<Vec<Frame>, Error> {
            Self::flush(self)
        }

        fn profile_name(&self) -> Option<&'static str> {
            self.profile().and_then(|p| p.name())
        }
    }
}
