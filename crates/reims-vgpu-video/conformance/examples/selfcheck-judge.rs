//! Judges a file's frames, read as `yuv420p` raw video of WIDTH by HEIGHT from stdin, as ffmpeg
//! decodes them (`tools/selfcheck.sh judge`): each faulty frame a line, then the summary line,
//! and exit 1 where any frame has a fault.
//!
//! ```text
//! selfcheck-judge WIDTH HEIGHT [--recording] [--crop X,Y,W,H] [--frames N]
//! ```
//!
//! `--recording` judges a recording of the stream's playback, its picture in the crop's region
//! of each frame (the whole frame without one); `--frames` is the stream's length.

use std::io::Read as _;
use std::process::ExitCode;

use reims_vgpu_video_conformance::selfcheck::{Frame, Judge, Mode, Region};

/// The lines of faulty frames it prints, before it says only how many more.
const LINES: usize = 200;

fn usage() -> ExitCode {
    eprintln!(
        "usage: selfcheck-judge WIDTH HEIGHT [--recording] [--crop X,Y,W,H] [--frames N] < yuv420p"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(width), Some(height)) = (
        args.first().and_then(|a| a.parse::<u32>().ok()),
        args.get(1).and_then(|a| a.parse::<u32>().ok()),
    ) else {
        return usage();
    };
    let (mut mode, mut region, mut frames) = (Mode::File, None, None);
    let mut rest = args.iter().skip(2);
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--recording" => mode = Mode::Recording,
            "--crop" => {
                let parts: Vec<u32> = (rest.next().map(String::as_str).unwrap_or(""))
                    .split(',')
                    .filter_map(|p| p.parse().ok())
                    .collect();
                let [x, y, width, height] = parts[..] else {
                    return usage();
                };
                region = Some(Region {
                    x,
                    y,
                    width,
                    height,
                });
            }
            "--frames" => match rest.next().and_then(|n| n.parse().ok()) {
                Some(n) => frames = Some(n),
                None => return usage(),
            },
            _ => return usage(),
        }
    }
    let (w, h) = (width as usize, height as usize);
    let size = w * h + 2 * (w / 2 * (h / 2));
    let mut judge = Judge::new(mode, region, frames);
    let mut input = std::io::stdin().lock();
    let mut bytes = vec![0; size];
    let mut said = 0;
    loop {
        match input.read_exact(&mut bytes) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => {
                eprintln!("selfcheck-judge: stdin: {error}");
                return ExitCode::FAILURE;
            }
        }
        let Some(frame) = Frame::from_bytes(width, height, &bytes) else {
            return usage();
        };
        let call = judge.frame(&frame);
        if !call.faults.is_empty() {
            if said < LINES {
                println!("{}", call.line());
            }
            said += 1;
        }
    }
    if said > LINES {
        println!("... {} more faulty frames", said - LINES);
    }
    let verdict = judge.verdict();
    println!("{}", verdict.line);
    if verdict.pass {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
