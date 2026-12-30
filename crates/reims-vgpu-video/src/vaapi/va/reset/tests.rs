//! A display after a reset of its GPU, with a stand-in for the kernel's answer and for the driver:
//! no GPU is reset.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::super::display::{Display, Error};
use super::{Resets, ends_the_process};
use crate::core::runtime::StdRuntime;

/// A driver as Mesa 26.3's is after a reset: the first work submitted to it ends the process,
/// which it counts here.
#[derive(Default)]
struct Driver {
    reset: AtomicBool,
    made: AtomicUsize,
    aborts: AtomicUsize,
}

impl Driver {
    fn submit(&self) {
        self.made.fetch_add(1, Ordering::SeqCst);
        if self.reset.load(Ordering::SeqCst) {
            self.aborts.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn counts(&self) -> (usize, usize) {
        let of = |n: &AtomicUsize| n.load(Ordering::SeqCst);
        (of(&self.made), of(&self.aborts))
    }
}

/// Every way a display hands its driver work, a decoder's first picture, a picture of any kind and
/// the end of a context among them, reaches the driver until the GPU was reset and never after,
/// even one ordered before it; a question whether work is done still does.
#[test]
#[cfg(unix)]
fn nothing_is_submitted_after_a_reset() {
    let driver = Arc::new(Driver::default());
    let kernel = Arc::clone(&driver);
    let asked = Box::new(move || kernel.reset.load(Ordering::SeqCst));
    let resets = Resets::asking(Some(asked), "a stand-in");
    let display = Display::stand_in(resets, StdRuntime::shared());
    let work = || {
        let (picture, first, end) = (&driver, Arc::clone(&driver), Arc::clone(&driver));
        let picture = display.call(|_| picture.submit());
        let first = display.wait_call("a first picture", move |_| first.submit(), |_, ()| {});
        display.release(move |_| end.submit());
        (picture, first)
    };
    assert!(matches!(work(), (Ok(()), Ok(()))));
    assert_eq!(driver.counts(), (3, 0), "before the reset");
    assert!(!display.is_cut_off());

    // The reset meets a call that waits, with a destroy ordered behind it.
    let (met, behind) = (Arc::clone(&driver), Arc::clone(&driver));
    let ordered = display.clone_ref();
    let waited = display.wait_call(
        "a first picture",
        move |_| {
            ordered.release(move |_| behind.submit());
            met.reset.store(true, Ordering::SeqCst);
        },
        |_, ()| {},
    );
    assert!(waited.is_ok(), "{waited:?}");
    assert!(matches!(work(), (Err(Error::Lost), Err(Error::Lost))));
    assert!(display.is_cut_off());
    let due = display
        .runtime()
        .deadline_in(std::time::Duration::from_secs(5));
    assert!(matches!(display.ask_by(due, |_| 7), Ok(7)), "a question");
    assert_eq!(driver.counts(), (3, 0), "after the reset");
}

/// A display stays cut off, whatever the kernel answers later, and one of which nothing is asked
/// is never cut off.
#[test]
fn a_display_cut_off_stays_so() {
    let once = AtomicBool::new(true);
    let asked = Box::new(move || once.swap(false, Ordering::SeqCst));
    let resets = Resets::asking(Some(asked), "a stand-in");
    assert_eq!([resets.is_cut(), resets.is_cut()], [true, true]);
    assert!(!Resets::asking(None, "a stand-in").is_cut());
}

/// Mesa before 27 alone is asked after: later ones say themselves what a reset lost, and other
/// drivers do not end the process.
#[test]
fn mesa_before_27_ends_the_process_at_a_reset() {
    for (vendor, ends) in [
        (
            "Mesa Gallium driver 26.3.2-arch3.2 for AMD Radeon 780M",
            true,
        ),
        ("Mesa Gallium driver 25.0.7 for AMD Radeon RX 550", true),
        (
            "Mesa Gallium driver 27.0.0-devel (git-0) for AMD Radeon",
            false,
        ),
        (
            "Intel iHD driver for Intel(R) Gen Graphics - 26.3.5 ()",
            false,
        ),
        ("", false),
    ] {
        assert_eq!(ends_the_process(vendor), ends, "{vendor}");
    }
}

/// amdgpu makes a context for the question and answers it, on a card that was not reset since.
#[test]
#[cfg(target_os = "linux")]
#[ignore = "needs a VA-API GPU: run on the VA-API host"]
fn a_card_not_reset_is_not_cut_off() {
    let node = crate::vaapi::tested_node::render_node();
    let file = std::fs::File::options()
        .read(true)
        .write(true)
        .open(&node)
        .expect("the render node");
    let amdgpu = super::super::display::kernel_driver(&file).is_some_and(|d| d == "amdgpu");
    let asked = super::amdgpu::asked(&file);
    assert_eq!(
        asked.is_some(),
        amdgpu,
        "{node}: a question for amdgpu alone"
    );
    assert!(!asked.is_some_and(|asked| asked()), "{node}: no reset");
}

/// On a display cut off, an encoder and a decoder in mid-stream fail their next pictures, are let
/// go with nothing made of it, and no other is made; a display opened next to it on the same node
/// codes and decodes. None of it waits: an app whose hardware video ended stands still at no
/// picture. The kernel's answer is a stand-in's: no GPU is reset.
#[test]
#[cfg(unix)]
#[ignore = "needs a VA-API driver that decodes and encodes H.264, on its GPU"]
fn a_display_cut_off_ends_its_sessions_and_another_works() {
    use super::super::encoder::VideoEncoder;
    use super::super::teardown::{SIZE, Stream, display, encoder, input, noise};
    use crate::codec::encode::{EncoderSettings, Profile};

    let (cut, other) = (display(), display());
    let clock = Arc::clone(cut.runtime());
    let from = clock.now();
    let Some(stream) = Stream::new(&other) else {
        return;
    };
    let mut decoder = stream.decoder(&cut);
    let Some(mut coder) = encoder(&cut) else {
        return;
    };
    assert_eq!(
        decoder
            .decode(&stream.samples[0], 0)
            .expect("a decode")
            .len(),
        1
    );
    let coded = coder.encode(&input(&noise(0), 0)).expect("a frame taken");
    assert!(coded.iter().all(Result::is_ok) && coded.len() == 1);

    let (next, first) = (noise(1), noise(0));
    eprintln!("before the cut: {:?}", clock.elapsed_since(from));
    let from = clock.now();
    cut.pretend_reset();
    assert!(decoder.decode(&stream.samples[1], 0).is_err());
    eprintln!("to the decoder's end: {:?}", clock.elapsed_since(from));
    let failed = coder.encode(&input(&next, 1));
    assert!(failed.is_err() || failed.is_ok_and(|coded| coded.iter().all(Result::is_err)));
    assert!(cut.is_cut_off() && !other.is_cut_off());
    eprintln!("to the encoder's: {:?}", clock.elapsed_since(from));
    drop((decoder, coder));
    eprintln!("to both let go: {:?}", clock.elapsed_since(from));
    for profile in [Profile::H264High, Profile::H264ConstrainedBaseline] {
        // Refused as it is made, or at its first frame.
        let settings = EncoderSettings::new(profile, SIZE.0, SIZE.1);
        if let Ok(mut made) = VideoEncoder::new(&cut, settings) {
            let coded = made.encode(&input(&first, 0));
            assert!(coded.is_err() || coded.is_ok_and(|coded| coded.iter().all(Result::is_err)));
        }
    }
    let took = clock.elapsed_since(from);
    eprintln!("to the end of the cut display's work: {took:?}");
    assert!(took < std::time::Duration::from_secs(1), "{took:?}");

    let mut decoder = stream.decoder(&other);
    for sample in &stream.samples {
        assert_eq!(decoder.decode(sample, 0).expect("a decode").len(), 1);
    }
}
