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
//! - **The stream** is the encoder's own, its headers included, read and put in the guest's form
//!   by [`crate::codec::encode::h264_written`].
//! - **The source** is copied by the CPU into a buffer of system memory for each picture.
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
