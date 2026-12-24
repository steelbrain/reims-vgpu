//! H.264 encode on Windows, on the encoder a GPU's driver gives the system through Media
//! Foundation: [`Encoder`], and [`support`], what the driver's encoder was found to do.
//!
//! - **Which encoder.** The first Windows lists among the hardware encoders of the display's DXGI
//!   adapter, by its LUID (`MFTEnum2` with `MFT_ENUM_ADAPTER_LUID`), whatever its vendor. No name
//!   of a driver or a card is read but for the log.
//! - **What a guest needs of it** is a QP it picks for each picture, as the guest's own rate
//!   control does, a key frame where it asks one and nowhere else, and each picture's access unit
//!   before it gives the next, in one temporal layer or two. No document promises these, so
//!   [`support`] codes a few pictures of our own and reads their slices, and an encoder that does
//!   not do them is not offered. Its profiles and sizes are the driver's own answer. The QP goes through `ICodecAPI`
//!   (`CODECAPI_AVEncVideoEncodeQP`), set before each picture's `ProcessInput`: the one way that
//!   held of the two there are, as the attribute of an input sample
//!   (`MFSampleExtension_VideoEncodeQP`) was ignored (measured, Intel UHD Graphics 630, driver
//!   31.0.101.2140, 2026-12-24).
//! - **Its speed**, where it has the setting (`CODECAPI_AVEncCommonQualityVsSpeed`), is its fastest
//!   for a low-latency session, 0 of 100: at 1920x1080 a picture was coded in 9.6 ms for 12.4 at the
//!   encoder's own setting. What it gives up is bytes at the guest's QPs. An ordinary session, whose
//!   frames come in coding order, is a file more often than a screen someone waits for, and gets 50:
//!   at QPs of 22 to 37 its pictures took 6 to 9% fewer bytes of film than at 0 and 44 to 49% fewer
//!   of a desktop with text, and a picture of 1920x1080 16 to 20 ms with its copy for 13 to 18. The
//!   encoder's best, 100, took 1 to 3 and 7 to 10 points more off, in 27 to 32 ms (measured, the
//!   same GPU and day).
//! - **Two temporal layers** ([`Layers::Two`]) are how it leaves a picture out of its references:
//!   it takes a number of layers (`CODECAPI_AVEncVideoTemporalLayerCount`), no choice for each
//!   picture, and of two it makes every other picture from a key frame on one no other predicts
//!   from. A key frame asked at such a picture came one later (measured, the same GPU and day), so
//!   its caller makes a new encoder for one there. An encoder of two layers goes on from the first
//!   picture of a stream of one ([`Encoder::go_on_from`]), where it codes it to the same bytes:
//!   its headers say other references, which [`crate::codec::encode::h264_written`] makes alike.
//!   Each layer has a QP of its own, set with the layer selected
//!   (`CODECAPI_AVEncVideoSelectLayer`). Microsoft documents that for the QPs by frame type: the
//!   page of `CODECAPI_AVEncVideoEncodeFrameTypeQP` says that they are for the layer selected, and
//!   for layer 0 where none was. The page of `CODECAPI_AVEncVideoEncodeQP`, the one set here, says
//!   nothing of layers, and it did the same: with the layer selected, 36 pictures of both layers
//!   came at the QPs asked, and with none selected each picture between came at 26, whatever it was
//!   asked (measured, the same GPU and day). At the same QP two layers take a third more bytes, as
//!   their references lie two pictures apart: at QP 28 the tests' moving pictures took 4.0 KB each
//!   at 1920x1080, key frames aside, where one layer's took 3.0, and 2.1 KB at 1280x720 for 1.6
//!   (measured, the same). So a stream has them only where the guest asks two layers.
//! - **Its Direct3D 11 device** is its own: it takes one of ours (`MFT_MESSAGE_SET_D3D_MANAGER`),
//!   and coded no picture sooner on it. With the host's display off, one in twenty pictures
//!   about 60 ms apart took half a second more on either device, as that GPU then starts its work
//!   late (measured, the same GPU and day; docs/video/devices.md).
//! - **Against the guest's software encoder** it loses on that GPU, so a guest is offered it for
//!   low-latency sessions alone, which macOS never codes in software. In a macOS 26.7.2 guest,
//!   asked for 8 Mbit/s at 1920x1080, it gave 45.9 dB in 6.4 Mbit/s and macOS's software 47.9 dB in
//!   5.2; 64 and 39 pictures a second in two runs alike, for 73 and 72; an export's 47 for 77. The
//!   driver's own coding took 6 to 14 ms a picture from run to run, and the copy out of the
//!   surface's cache 3.5 to 5.8. At the encoder's own setting the two runs gave 57 and 46. It
//!   spared the guest's CPU: 4 ms a picture for 51 (measured, 2026-12-24).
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

pub use encoder::{Encoder, Layers, Support, support};
