//! H.264 encode on Windows, on the encoder a GPU's driver gives the system through Media
//! Foundation: [`Encoder`], and [`support`], what the driver's encoder was found to do.
//!
//! - **Which encoder.** The first Windows lists among the hardware encoders of the display's DXGI
//!   adapter, by its LUID (`MFTEnum2` with `MFT_ENUM_ADAPTER_LUID`), whatever its vendor. No name
//!   of a driver or a card is read but for the log.
//! - **What a guest needs of it** is a QP it picks for each picture, as the guest's own rate
//!   control does, a key frame where it asks one and nowhere else, and each picture's access unit
//!   before it gives the next. No document promises the three of every driver, so
//!   [`support`] codes a few pictures of our own and reads their slices, and an encoder that does
//!   not do them is not offered. Its profiles and sizes are the driver's own answer. The QP goes through `ICodecAPI`
//!   (`CODECAPI_AVEncVideoEncodeQP`), set before each picture's `ProcessInput`: the one way that
//!   held of the two there are, as the attribute of an input sample
//!   (`MFSampleExtension_VideoEncodeQP`) was ignored (measured, Intel UHD Graphics 630, driver
//!   31.0.101.2140, 2026-12-24).
//! - **Its speed** is its fastest, where it has the setting
//!   (`CODECAPI_AVEncCommonQualityVsSpeed` at 0). Each picture's QP is the guest's, so what the
//!   setting gives up is bytes: at 1920x1080 a picture was coded in 9.6 ms for 12.4 at the
//!   encoder's own setting, and at 1280x720 took 0.5% more bytes at one QP with the same mean
//!   error (measured, the same GPU and day).
//! - **The stream** is the encoder's own, its headers included, read and put in the guest's form
//!   by [`crate::codec::encode::h264_written`].
//! - **The source** is copied by the CPU into a sample of system memory, one the encoder was given
//!   before and holds no more, by its references, where there is one: a new one's memory is mapped
//!   a page at a time, for the CPU and again for the driver.
//! - **Not HEVC.** AppleGVA's HEVC encoder codes a picture again in place of the last where it came
//!   out too large, from the references that one was coded from, and Media Foundation has no call
//!   that takes a picture back.
//!
//! An encoder's calls are made by one thread at a time. Its events are asked for by polling
//! (`crate::core::device_wait`), so a device that stops answering fails a picture and not its
//! thread.

mod encoder;
mod ffi;

pub use encoder::{Encoder, Support, support};
