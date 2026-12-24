//! Files dragged out of a window: the drag-out hand-off, the drag policy every host drag
//! source shares, and the window's side of the exchange. Nothing here is one OS's: the
//! Windows OLE source in `native/windows/drag.rs` (and a future Linux Wayland/X11 source in
//! `native/linux/`) plugs into these pure decisions and the SDL window's shared edge trigger.
//!
//! A host starting a guest-to-host drag talks to the window through small files under
//! `REIMS_DRAG_OUT_DIR`: `request` holds a generation number and one staged path a line, and the
//! window takes it when the guest's drag reaches the image's edge. `ready` names a generation
//! once its staged files are complete (an early request may let the host drag start while its
//! bytes still stream), and the window writes `result` with the same generation when its drag
//! ends.

use std::path::PathBuf;

/// The most files one drag carries: the host's drop targets take a short list, and a drag of
/// thousands is a mistake, not a gesture.
pub(crate) const FILES_MAX: usize = 64;

/// What a drag source answers the host at each query of its drag
/// (`IDropSource::QueryContinueDrag`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Continue {
    /// The drag goes on.
    Drag,
    /// The button is up: the drop happens.
    Drop,
    /// Escape, or the drag's end: no drop.
    Cancel,
}

/// The answer to a query: Escape cancels, a button up drops, anything else drags.
pub(crate) fn continue_drag(escape: bool, button_down: bool) -> Continue {
    if escape {
        Continue::Cancel
    } else if button_down {
        Continue::Drag
    } else {
        Continue::Drop
    }
}

/// `paths` checked for a drag: absolute, existing, and at most [`FILES_MAX`], each as given.
/// Err names the first that is not, for the log.
pub(crate) fn checked(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>, String> {
    if paths.is_empty() {
        return Err(String::from("a drag of no files"));
    }
    if paths.len() > FILES_MAX {
        return Err(format!("a drag of {} files, over {FILES_MAX}", paths.len()));
    }
    for path in &paths {
        if !path.is_absolute() {
            return Err(format!("{} is not absolute", path.display()));
        }
        if !path.exists() {
            return Err(format!("{} does not exist", path.display()));
        }
    }
    Ok(paths)
}

/// The host's request file under `REIMS_DRAG_OUT_DIR`: a generation, then the staged host
/// paths of one guest drag, one a line.
const REQUEST_NAME: &str = "request";

/// The drag's outcome, beside the request: `gen=<generation>` then `dropped` or `cancelled`.
const RESULT_NAME: &str = "result";

/// The directory the host hands drag-out requests through, set in the engine's
/// environment, if any.
fn exchange_dir() -> Option<PathBuf> {
    std::env::var_os("REIMS_DRAG_OUT_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Whether a host configured the drag-out exchange at all: platforms without a host drag
/// source skip starting its watcher and poll loop until one is written.
pub(crate) fn configured() -> bool {
    exchange_dir().is_some()
}

/// The body of a `request`: the generation line, then one path a line.
#[cfg(test)]
pub(crate) fn request_text(generation: u64, paths: &[PathBuf]) -> String {
    let mut text = format!("gen={generation}\n");
    for path in paths {
        text.push_str(&path.display().to_string());
        text.push('\n');
    }
    text
}

/// Reads a `request` body back: its generation and paths; `None` where the body is not one.
pub(crate) fn parse_request(text: &str) -> Option<(u64, Vec<PathBuf>)> {
    let mut lines = text.lines();
    let generation = lines.next()?.trim().strip_prefix("gen=")?.parse().ok()?;
    let paths: Vec<PathBuf> = lines
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(PathBuf::from)
        .collect();
    (!paths.is_empty()).then_some((generation, paths))
}

/// The body of a `result`: its generation, then `dropped` or `cancelled`.
pub(crate) fn result_text(generation: u64, dropped: bool) -> String {
    format!(
        "gen={generation}\n{}\n",
        if dropped { "dropped" } else { "cancelled" }
    )
}

/// Reads a `result` body back: its generation and whether the drag dropped; `None` where the
/// body is not one.
#[cfg(test)]
pub(crate) fn parse_result(text: &str) -> Option<(u64, bool)> {
    let mut lines = text.lines();
    let generation = lines.next()?.trim().strip_prefix("gen=")?.parse().ok()?;
    match lines.next()?.trim() {
        "dropped" => Some((generation, true)),
        "cancelled" => Some((generation, false)),
        _ => None,
    }
}

/// Takes the host's request for a host drag, when one waits: `request` under
/// [`exchange_dir`] holds a generation and the staged host paths. The file is renamed aside
/// first, so a newer request the host writes meanwhile stays for the next drag.
pub(crate) fn take_request() -> Option<(u64, Vec<PathBuf>)> {
    let dir = exchange_dir()?;
    let request = dir.join(REQUEST_NAME);
    let claimed = dir.join(format!("request.taken-{}", std::process::id()));
    let _ = std::fs::remove_file(&claimed);
    std::fs::rename(&request, &claimed).ok()?;
    let text = std::fs::read_to_string(&claimed).ok();
    let _ = std::fs::remove_file(&claimed);
    let (generation, paths) = parse_request(&text?)?;
    record_taken(generation);
    Some((generation, paths))
}

/// Records that the window took the request of `generation`, so the host knows its staged
/// files are in use and must stay until the drag's result: written atomically to `taken`.
fn record_taken(generation: u64) {
    let Some(dir) = exchange_dir() else {
        return;
    };
    let tmp = dir.join(format!("taken.tmp-{}", std::process::id()));
    if std::fs::write(&tmp, format!("gen={generation}\n")).is_ok() {
        let _ = std::fs::rename(&tmp, dir.join("taken"));
    }
}

/// Whether the host's drag-out request waits to be taken ([`take_request`]).
pub(crate) fn request_waits() -> bool {
    exchange_dir().is_some_and(|dir| dir.join(REQUEST_NAME).exists())
}

/// Whether the host has finished staging the files of `generation`: its
/// `ready` file names that generation. An early request's target drop must
/// wait for this, or the target would copy half a file.
pub(crate) fn ready_for(generation: u64) -> bool {
    let Some(dir) = exchange_dir() else {
        return true;
    };
    std::fs::read_to_string(dir.join("ready"))
        .ok()
        .and_then(|text| {
            text.lines()
                .next()?
                .trim()
                .strip_prefix("gen=")?
                .parse::<u64>()
                .ok()
        })
        == Some(generation)
}

/// Records how the host drag of `generation` ended where the host waits for it: `dropped`,
/// or `cancelled` for a drag that ended with no drop. Written atomically (a temp file then a
/// rename), so the host never reads half of it.
pub(crate) fn record_result(generation: u64, dropped: bool) {
    let Some(dir) = exchange_dir() else {
        return;
    };
    let tmp = dir.join(format!("result.tmp-{}", std::process::id()));
    if std::fs::write(&tmp, result_text(generation, dropped)).is_ok() {
        let _ = std::fs::rename(&tmp, dir.join(RESULT_NAME));
    }
}

/// Appends one diagnostic line to `engine.log` under [`exchange_dir`], when the host gave
/// one: the drag's own record, independent of the engine's log filter.
pub(crate) fn trace(line: &str) {
    use std::io::Write as _;
    if let Some(dir) = exchange_dir()
        && let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("engine.log"))
    {
        let _ = writeln!(file, "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn a_query_cancels_on_escape_drops_on_button_up_and_drags_while_held() {
        assert_eq!(continue_drag(true, true), Continue::Cancel);
        assert_eq!(continue_drag(true, false), Continue::Cancel);
        assert_eq!(continue_drag(false, true), Continue::Drag);
        assert_eq!(continue_drag(false, false), Continue::Drop);
    }

    #[test]
    fn a_checked_drag_takes_absolute_existing_files_up_to_the_bound() {
        let here = std::env::current_exe().expect("the test binary");
        assert_eq!(checked(vec![here.clone()]), Ok(vec![here.clone()]));
        assert!(checked(Vec::new()).is_err());
        assert!(checked(vec![Path::new("relative.txt").to_path_buf()]).is_err());
        assert!(checked(vec![here.join("no such file")]).is_err());
        let many = vec![here; FILES_MAX + 1];
        assert!(checked(many).is_err());
    }

    #[test]
    fn a_request_round_trips_its_generation_and_paths() {
        let paths = vec![
            Path::new("C:\\staged\\one.txt").to_path_buf(),
            Path::new("C:\\staged\\two.txt").to_path_buf(),
        ];
        assert_eq!(parse_request(&request_text(7, &paths)), Some((7, paths)));
        assert_eq!(parse_request("gen=x\nC:\\a\n"), None);
        assert_eq!(parse_request("gen=3\n"), None);
        assert_eq!(parse_request("C:\\a\n"), None);
    }

    #[cfg(any(windows, test))]
    #[test]
    fn a_result_round_trips_its_generation_and_drop() {
        assert_eq!(parse_result(&result_text(7, true)), Some((7, true)));
        assert_eq!(parse_result(&result_text(8, false)), Some((8, false)));
        assert_eq!(parse_result("gen=1\nmaybe\n"), None);
        assert_eq!(parse_result("dropped\n"), None);
    }
}
