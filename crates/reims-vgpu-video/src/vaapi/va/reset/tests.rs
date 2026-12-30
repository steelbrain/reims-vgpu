//! A display after a reset of its GPU, with a stand-in for the kernel's answer and for the driver:
//! no GPU is reset.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use super::super::display::{Display, Error};
use super::super::wait::{self, Work, tests::within_5_s};
use super::{Resets, ends_the_process};
use crate::core::runtime::{MonoTime, Rings, Runtime, StdRuntime, TimedOut};
use crate::core::sync::{Condvar, MutexGuard};
use crate::video_delay::{self, Point, Schedule};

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

/// `driver`'s display, whose kernel says it was reset once the driver was.
#[cfg(unix)]
fn on(driver: &Arc<Driver>) -> Display {
    let kernel = Arc::clone(driver);
    let asked = Box::new(move || kernel.reset.load(Ordering::SeqCst));
    Display::stand_in(
        Resets::asking(Some(asked), "a stand-in"),
        StdRuntime::shared(),
    )
}

/// Work of other threads that waits for its turn behind a call that meets the reset, as a
/// decoder's first picture may, reaches the driver after it no more than work asked for later.
#[test]
#[cfg(unix)]
fn work_that_waits_behind_a_reset_is_not_submitted() {
    let driver = Arc::new(Driver::default());
    let display = on(&driver);
    let (begun, begins) = mpsc::channel();
    let (go, goes) = mpsc::channel::<()>();
    let met = Arc::clone(&driver);
    let meets = move |_| {
        begun.send(()).expect("the test waits");
        goes.recv().expect("the test says so");
        met.reset.store(true, Ordering::SeqCst);
    };
    std::thread::scope(|scope| {
        let first = scope.spawn(|| display.wait_call("a first picture", meets, |_, ()| {}));
        begins.recv().expect("the call begins");
        let picture = scope.spawn(|| display.call(|_| driver.submit()));
        let behind = Arc::clone(&driver);
        let another =
            scope.spawn(|| display.wait_call("another's", move |_| behind.submit(), |_, ()| {}));
        // Room for both to get to where they wait.
        std::thread::sleep(Duration::from_millis(50));
        go.send(()).expect("the call waits");
        assert!(matches!(first.join().unwrap(), Ok(())));
        assert!(matches!(picture.join().unwrap(), Err(Error::Lost)));
        assert!(matches!(another.join().unwrap(), Err(Error::Lost)));
    });
    assert_eq!(driver.counts(), (0, 0));
}

/// A call whose caller left meets the reset after the display's last handle went: neither what is
/// done of its late answer, an unmap's copy, nor the display's end reaches the driver.
#[test]
#[cfg(unix)]
fn a_late_call_that_meets_a_reset_is_followed_by_nothing() {
    let driver = Arc::new(Driver::default());
    let display = on(&driver);
    let (go, goes) = mpsc::channel::<()>();
    let (met, unmaps) = (Arc::clone(&driver), Arc::clone(&driver));
    let left = display.wait_call_by(
        display.runtime().deadline_in(Duration::from_millis(50)),
        "a map",
        move |_| {
            goes.recv().expect("the test says so");
            met.reset.store(true, Ordering::SeqCst);
        },
        move |_, ()| unmaps.submit(),
    );
    assert!(matches!(left, Err(Error::Stalled(_))), "{left:?}");
    drop(display);
    go.send(()).expect("the call waits");
    assert!(
        within_5_s(|| Arc::strong_count(&driver) == 1),
        "the display's thread ends"
    );
    assert_eq!(driver.counts(), (0, 0));
}

/// A clock on which a sleep has passed at once.
#[derive(Default)]
struct Skips(AtomicU64);

impl Runtime for Skips {
    fn spawn(&self, name: &'static str, body: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
        StdRuntime.spawn(name, body)
    }

    fn now(&self) -> MonoTime {
        MonoTime::from_nanos(self.0.load(Ordering::SeqCst))
    }

    fn wait_until(
        &self,
        cv: &Condvar,
        rings: &mut MutexGuard<'_, Rings>,
        deadline: MonoTime,
    ) -> TimedOut {
        cv.wait_for(rings, Duration::from_millis(1));
        TimedOut(self.now() >= deadline)
    }

    fn sleep_until(&self, deadline: MonoTime) {
        self.0.fetch_max(deadline.as_nanos(), Ordering::SeqCst);
    }
}

/// The kernel ends a hung job 2 s on, and counts the reset a moment after: whichever wait ended
/// with the job, the next work asked for finds the reset. Shorter waits cost no time.
#[test]
#[cfg(unix)]
fn the_work_after_a_hung_wait_finds_the_reset() {
    const HUNG: Duration = Duration::from_secs(2);
    let clock = Arc::new(Skips::default());
    let runtime = || Arc::clone(&clock) as Arc<dyn Runtime>;
    let schedule = (0..2).fold(Schedule::new(), |s, n| s.with(Point::WriteWait, n, HUNG));
    let _installed = video_delay::install(schedule, runtime());
    for way in ["a call", "a wait", "a wait given up"] {
        let counted = clock
            .deadline_in(HUNG)
            .saturating_add(Duration::from_millis(1));
        let kernel = runtime();
        let asked = Box::new(move || kernel.now() >= counted);
        let resets = Resets::asking(Some(asked), "a stand-in");
        let display = Display::stand_in(resets, runtime());
        match way {
            "a call" => {
                let waits = runtime();
                let call = move |_| waits.sleep_until(waits.deadline_in(HUNG));
                let first = display.wait_call(way, call, |_, ()| {});
                assert!(first.is_ok(), "{first:?}");
            }
            "a wait" => {
                let (due, delay) = (wait::deadline(&display), video_delay::at(Point::WriteWait));
                let done = wait::wait_for_delayed(&display, Work::Calls, due, way, delay);
                assert!(done.is_ok(), "{done:?}");
            }
            _ => {
                let (let_go, gone) = mpsc::channel::<()>();
                let delay = video_delay::at(Point::WriteWait);
                wait::keep_delayed(&display, way, vec![Work::Calls], let_go, delay);
                assert!(gone.recv().is_err(), "dropped once done");
            }
        }
        let next = display.call(|_| ());
        assert!(matches!(next, Err(Error::Lost)), "{way}: {next:?}");
    }

    let resets = Resets::asking(Some(Box::new(|| false)), "a stand-in");
    let before = clock.now();
    resets.settle(&*clock, before);
    assert_eq!(clock.now(), before);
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
