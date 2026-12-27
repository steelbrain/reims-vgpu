//! Work other than a compile in the library's helper program ([`ask_helper`]): what may end its
//! process, as a driver asked for something it has not been seen to do may, so the VM's does not
//! end with it.
//!
//! The program is the pipeline compiles' ([`compile_helper`]), started, capped in
//! memory and ended with the library's process as they are, with one argument that names the work
//! (`rt_platform::stage::helper_main`'s `other`). It writes its answer to its stdout and ends. Its
//! seats are its own, as many as the host's CPUs, so it waits for no compile and no compile for it.

use std::ffi::OsString;
use std::io::Read as _;
use std::sync::Arc;
use std::time::Duration;

use super::compile_helper::{self, Helper, HelperEnd, HelperRun, Limits, Seats};
use crate::core::platform::stage::Ask;
use crate::rt_platform::stage::HELPER;

/// The guard of the seats, in the library's cache directory.
const LOCK: &str = "helper-work.lock";

/// The most of an answer that is read.
const MOST: u64 = 64 << 10;

/// The helper program's own process, not the VM's: what may end its process is asked for with one.
/// `rt_platform::stage::helper_main` alone makes it.
#[derive(Debug)]
pub struct HelperProcess(());

impl HelperProcess {
    /// The program's main's.
    pub(crate) const fn ours() -> Self {
        Self(())
    }
}

/// Work asked of the helper program ([`ask_helper`]); it is cancelled as this drops.
#[derive(Debug)]
pub struct HelperWork {
    _helper: Helper,
}

/// Has the helper program do `work`, for `most` at the longest, and calls `answered` with what it
/// wrote once it has ended, on a thread of its own: `Err` with how it ended where that was no
/// success. `what` names it in the log. Returns at once; `Err` is why it did not start.
pub fn ask_helper(
    work: OsString,
    what: &str,
    most: Duration,
    answered: impl FnOnce(Result<String, String>) + Send + 'static,
) -> Result<HelperWork, String> {
    let dir = super::cache_directory().ok_or("the host names no cache directory")?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let run = HelperRun {
        program: compile_helper::beside_us(HELPER)?,
        args: vec![work],
        envs: Vec::new(),
        limits: Limits {
            time: most,
            ..Limits::of_host()
        },
        seats: Seats {
            // It holds its cap at the most, and is no compile the host's room is shared among.
            room: Arc::new(|| Some(u64::MAX)),
            ..Seats::of_host(dir.join(LOCK))
        },
        label: what.to_owned(),
        ask: Ask::of_a_call(),
    };
    ask(run, answered)
}

/// [`ask_helper`] of `run`.
fn ask(
    run: HelperRun,
    answered: impl FnOnce(Result<String, String>) + Send + 'static,
) -> Result<HelperWork, String> {
    let helper = Helper::start(
        run,
        |to_helper, from_helper| {
            drop(to_helper);
            let mut text = String::new();
            let read = from_helper.take(MOST).read_to_string(&mut text);
            read.map(|_| text).map_err(|e| e.to_string())
        },
        |_| {},
        |end, _, said| answered(answer_of(end, said)),
    )
    .map_err(|e| format!("no thread for its helper process: {e}"))?;
    Ok(HelperWork { _helper: helper })
}

/// What a helper that ended as `end`, its stdout read as `said`, answered.
fn answer_of(end: &HelperEnd, said: Option<Result<String, String>>) -> Result<String, String> {
    match (end, said) {
        (HelperEnd::Ended(status), Some(Ok(text))) if status.success() => Ok(text),
        (HelperEnd::Ended(status), Some(Err(e))) if status.success() => {
            Err(format!("its answer was not read: {e}"))
        }
        _ => Err(format!("its helper process ended {end:?}")),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::mpsc;

    use super::*;

    /// The shell whose script stands in for the helper's work, and its argument for one.
    #[cfg(unix)]
    const SHELL: [&str; 2] = ["/bin/sh", "-c"];
    #[cfg(windows)]
    const SHELL: [&str; 2] = ["C:\\Windows\\System32\\cmd.exe", "/C"];

    /// Scripts that write a line and then: end well after another, fail, end as a crash does, and
    /// never end.
    #[cfg(unix)]
    const SCRIPTS: [&str; 4] = [
        "echo one; echo two",
        "echo one; exit 3",
        "echo one; kill -SEGV $$",
        "echo one; exec sleep 60",
    ];
    /// The crash is its exit code, an access violation's.
    #[cfg(windows)]
    const SCRIPTS: [&str; 4] = [
        "echo one& echo two",
        "echo one& exit 3",
        "echo one& exit -1073741819",
        "echo one& for /L %i in (0,0,1) do @rem",
    ];

    /// What `script` answers as a helper of `most` at the longest.
    fn answered(script: &str, most: Duration) -> Result<String, String> {
        let name = format!("rvg-helper-work-{}-{}", std::process::id(), script.len());
        let seats = Seats {
            guard: std::env::temp_dir().join(name).with_extension("lock"),
            count: 1,
            room: Arc::new(|| Some(u64::MAX)),
        };
        let [shell, takes] = SHELL;
        let run = HelperRun {
            program: PathBuf::from(shell),
            args: vec![takes.into(), script.into()],
            envs: Vec::new(),
            limits: Limits {
                time: most,
                ..Limits::of_host()
            },
            seats: seats.clone(),
            label: script.to_owned(),
            ask: Ask::of_a_call(),
        };
        let (tell, told) = mpsc::channel();
        let asked = ask(run, move |answer| tell.send(answer).unwrap()).unwrap();
        let answer = told.recv().unwrap();
        drop(asked);
        seats.remove_files();
        answer
    }

    /// The helper's whole answer comes where it ends well, and how it ended where it fails,
    /// crashes or is still at it at its time cap, whatever it wrote first.
    #[test]
    fn a_helpers_answer_comes_only_where_it_ends_well() {
        let long = Duration::from_secs(60);
        let [well, fails, crashes, stays] = SCRIPTS;
        let lines = answered(well, long).unwrap();
        assert_eq!(lines.lines().collect::<Vec<_>>(), ["one", "two"]);
        let failed = answered(fails, long).unwrap_err();
        assert!(failed.contains("Ended"), "{failed}");
        let died = answered(crashes, long).unwrap_err();
        assert!(died.contains("Ended"), "{died}");
        let late = answered(stays, Duration::from_millis(300)).unwrap_err();
        assert!(late.contains("OverTime"), "{late}");
    }
}
