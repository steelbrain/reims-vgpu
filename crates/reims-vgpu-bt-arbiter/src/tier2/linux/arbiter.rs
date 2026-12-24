//! `reims-vgpu-bt-tier2 arbiter --index N --guests PATH`: the arbiter as its binary runs it, over
//! R controller hciN's user channel whatever bus it is on, so over a controller the radio drives
//! on /dev/vhci, which the arbiter's own binary refuses as not a real one. H, the guests' socket,
//! A and its end are the binary's.

use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::process::ExitCode;

use crate::arbiter::{Arbiter, Config};
use crate::ends;
use crate::runner::{self, Death, Ends};

/// The arbiter's lines, to stderr: info and above.
struct Stderr;

impl log::Log for Stderr {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            let _ = writeln!(io::stderr(), "T2-A: {}", record.args());
        }
    }

    fn flush(&self) {}
}

/// The one logger.
static STDERR: Stderr = Stderr;

/// Sends the arbiter's lines to stderr.
pub fn log_to_stderr() {
    if log::set_logger(&STDERR).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
}

/// Runs A over controller `--index`'s user channel with the guests' socket at `--guests`, until
/// it dies.
pub fn main(args: &[String]) -> ExitCode {
    log_to_stderr();
    let mut index = None;
    let mut guests = None;
    let mut given = args.iter();
    while let Some(a) = given.next() {
        match a.as_str() {
            "--index" => index = given.next().and_then(|v| v.parse::<u16>().ok()),
            "--guests" => guests = given.next(),
            _ => index = None,
        }
    }
    let (Some(index), Some(guests)) = (index, guests) else {
        log::error!("usage: reims-vgpu-bt-tier2 arbiter --index N --guests PATH");
        return ExitCode::from(2);
    };
    ended(serve(index, Path::new(guests)))
}

/// Says why A died where that is a failure: the process's exit code.
pub fn ended(death: io::Result<Death>) -> ExitCode {
    match death {
        Ok(Death::Stopped | Death::Idle | Death::SwitchedOff) => ExitCode::SUCCESS,
        Ok(Death::RealGone) => {
            log::error!("R's end closed: R is gone");
            ExitCode::FAILURE
        }
        Ok(Death::Refused(why)) => {
            log::error!("R cannot be shared: {why}");
            ExitCode::FAILURE
        }
        Err(e) => {
            log::error!("{e}");
            ExitCode::FAILURE
        }
    }
}

/// Opens the ends and runs A until it dies; its counts are then logged.
fn serve(index: u16, guests: &Path) -> io::Result<Death> {
    let real = ends::take(index)?;
    let (host, h) = ends::host()?;
    if fs::symlink_metadata(guests).is_ok_and(|m| m.file_type().is_socket()) {
        fs::remove_file(guests)?;
    }
    let listener = UnixListener::bind(guests)?;
    log::info!(
        "R is hci{index}, H is hci{h}, guests connect at {}",
        guests.display()
    );
    let (stop, _held) = UnixStream::pair()?;
    let mut a = Arbiter::new(Config::default());
    // Tier 2 keeps its records for the run alone and takes any user's guest.
    let ends = Ends {
        host,
        real,
        guests: listener,
        guest_uid: None,
        records: None,
        guest_sets: None,
        idle_ms: None,
        switch: None,
    };
    let death = runner::run(&mut a, ends, stop.into());
    for (kind, n) in a.counts() {
        log::info!("{kind}: {n}");
    }
    death
}
