//! Writes the self-checking stream's pictures as `yuv420p` raw video on stdout, for an encoder to
//! read (`tools/selfcheck.sh`): `selfcheck-frames WIDTH HEIGHT FRAMES`.

use std::io::Write as _;
use std::process::ExitCode;

use reims_vgpu_video_conformance::selfcheck::picture;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let numbers: Vec<u64> = args.iter().filter_map(|a| a.parse().ok()).collect();
    let [width, height, frames] = numbers[..] else {
        eprintln!("usage: selfcheck-frames WIDTH HEIGHT FRAMES");
        return ExitCode::from(2);
    };
    let (Ok(width), Ok(height)) = (u32::try_from(width), u32::try_from(height)) else {
        eprintln!("selfcheck-frames: a size past 2^32");
        return ExitCode::from(2);
    };
    if width % 2 != 0 || height % 2 != 0 || width < 16 || height < 9 {
        eprintln!("selfcheck-frames: the size must be even, at least 16 by 9");
        return ExitCode::from(2);
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for n in 0..frames {
        if out.write_all(&picture(n, width, height).bytes()).is_err() {
            eprintln!("selfcheck-frames: stdout closed at frame {n}");
            return ExitCode::FAILURE;
        }
    }
    if out.flush().is_err() {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
