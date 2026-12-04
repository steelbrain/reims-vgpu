//! The test streams' readers and writers, with no dependency: what the
//! backends' examples and hardware tests read their streams with and hash
//! their frames by.
//!
//! - [`mp4`] reads a track's configuration record and samples out of an
//!   MP4, and [`mp4_write`] writes one of what an encoder gave.
//! - [`md5`] hashes frames, as ffmpeg's `framemd5` does.
//! - [`marks`] reads what the conformance suite's scripts say of their streams beside them, the
//!   streams the decoder refuses, and holds a test's decode of each to it.
//! - [`selfcheck`] draws the self-checking stream's pictures, each carrying its own frame
//!   number, and judges a decode or a recording of it frame by frame
//!   (`tools/selfcheck.sh`).

pub mod marks;
pub mod md5;
pub mod mp4;
pub mod mp4_write;
pub mod selfcheck;
