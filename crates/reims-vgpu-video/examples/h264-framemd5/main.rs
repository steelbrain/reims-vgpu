//! Decodes an H.264 stream with [`reims_vgpu_video::vaapi::H264Decoder`]
//! and prints each frame's MD5 over its NV12 planes, packed, in the order
//! the decoder emits them. With display order this is what
//! `ffmpeg -f framemd5 -pix_fmt nv12` prints for the same stream, so a
//! software decode is the reference (tools/h264-check.sh).
//!
//! ```sh
//! h264-framemd5 /dev/dri/renderD128 stream.mp4 [options]
//! ```
//!
//! The options, and what it prints, are common/framemd5.rs's.

#[cfg(any(target_os = "linux", windows))]
#[path = "../common/framemd5.rs"]
mod framemd5;

#[cfg(any(target_os = "linux", windows))]
fn main() -> std::process::ExitCode {
    framemd5::main::<reims_vgpu_video::vaapi::H264Decoder>()
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {
    eprintln!("h264-framemd5 needs Linux or Windows, and libva");
}

#[cfg(any(target_os = "linux", windows))]
mod stream {
    use reims_vgpu_video::codec::h264::{OutputOrder, avcc::DecoderConfiguration, nal};
    use reims_vgpu_video::vaapi::{Display, Error, Frame, H264Decoder, TargetCodec, TargetFor};
    use reims_vgpu_video_conformance::mp4::{self, Track};

    use super::framemd5::Decode;

    impl Decode for H264Decoder {
        const NAME: &'static str = "h264-framemd5";
        const CODEC: TargetCodec = TargetCodec::H264;
        const LENGTH_SIZE_BYTE: usize = 4;

        fn track(file: &[u8]) -> Result<Track, String> {
            mp4::h264_track(file)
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
            Self::new(display, record)
        }

        fn new_annex_b(display: &Display) -> Self {
            Self::new_annex_b(display)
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
