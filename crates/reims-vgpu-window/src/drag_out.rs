//! Files dragged out of a guest's window on a Windows host: what a launcher and the window tell
//! each other through the directory `REIMS_VGPU_WINDOW_DRAG_OUT_DIR` names (`crate::env`), and
//! when the window looks there. The host's own drag of the files is `native/windows/drag.rs`.
//! Nothing in this repository writes a request: a launcher that learns of a drag in its guest
//! and copies the files out does.
//!
//! The files of the exchange, each a few lines of UTF-8 text and each renamed into place, so
//! that neither side reads half of one:
//!
//! - `request`, the launcher's: `gen=<number>`, then the full path of each file, one a line.
//! - `ready`, the launcher's: `gen=<number>`, once that request's files are whole. The window
//!   leaves a request alone until then, so its thread never waits for a copy.
//! - `taken`, the window's: `gen=<number>`, as it takes the request, whose files are in use from
//!   then on.
//! - `result`, the window's: `gen=<number>`, then `dropped` or `cancelled`. Every request the
//!   window takes gets one, 0 standing for the number of a request that names none.
//!
//! The window looks for a request only while the left button is held in a drag of the guest's
//! that is at an edge of the guest's desktop ([`Watch`]). A request belongs to one press of the
//! button: one that waits as the button goes down or comes up is answered `cancelled`, so a
//! request left behind never goes out with a later drag.

use std::io::Read as _;
use std::path::{Path, PathBuf};

/// The most files one drag carries.
pub(crate) const FILES_MAX: usize = 64;

/// The most of a file of the exchange read, in bytes: 64 of Windows' longest paths take less in
/// any name people use, and a longer one is no request.
const TEXT_MAX: u64 = 1 << 20;

/// How often the window looks for a request while a drag is at the edge, in ms.
pub(crate) const LOOK_MS: u64 = 50;

/// What a drag source answers the host at each query of its drag
/// (`IDropSource::QueryContinueDrag`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Continue {
    /// The drag goes on.
    Drag,
    /// The button is up: the drop happens.
    Drop,
    /// Escape, or the window's end: no drop.
    Cancel,
}

/// The answer to a query: Escape cancels, and so does the window's end; a button up drops, and
/// anything else drags.
pub(crate) fn continue_drag(escape: bool, closed: bool, button_down: bool) -> Continue {
    if escape || closed {
        Continue::Cancel
    } else if button_down {
        Continue::Drag
    } else {
        Continue::Drop
    }
}

/// What one pass of the UI thread does about the exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pass {
    /// Nothing.
    Nothing,
    /// Answers a request that waits `cancelled`: it is no drag's under way.
    Cancel,
    /// Looks for a request, and has its files dragged.
    Look,
}

/// When the window looks at the exchange: at each press and release of the button, and every
/// [`LOOK_MS`] while the drag is at the edge.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Watch {
    /// Whether a drag was under way at the last pass.
    held: bool,
    /// When it last looked for a request to take, in ms.
    looked: u64,
}

impl Watch {
    /// A pass at `now`, in ms: a drag of the guest's is under way (`held`), and at an edge of its
    /// desktop (`leaving`).
    pub(crate) fn pass(&mut self, held: bool, leaving: bool, now: u64) -> Pass {
        if held != self.held {
            *self = Watch { held, looked: 0 };
            return Pass::Cancel;
        }
        if !held || !leaving || now < self.looked.saturating_add(LOOK_MS) {
            return Pass::Nothing;
        }
        self.looked = now;
        Pass::Look
    }
}

/// The directory a launcher and the window tell each other of a drag through (the module doc).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Exchange<'a> {
    dir: &'a Path,
}

impl<'a> Exchange<'a> {
    /// The exchange in `dir`.
    pub(crate) fn new(dir: &'a Path) -> Exchange<'a> {
        Exchange { dir }
    }

    /// Takes the request that waits, once its files are ready: its generation and files. `None`
    /// where none waits or its files are not ready, and where it is refused, which is answered
    /// `cancelled` and logged, with no path.
    pub(crate) fn take(&self) -> Option<(u64, Vec<PathBuf>)> {
        let text = self.read("request")?;
        if let Some(generation) = generation_of(&text)
            && generation_of(&self.read("ready")?) != Some(generation)
        {
            return None;
        }
        let claimed = self.claim()?;
        let generation = generation_of(&claimed).unwrap_or(0);
        self.write("taken", &format!("gen={generation}\n"));
        let files = if claimed == text {
            checked(paths_of(&claimed))
        } else {
            Err("another took its place as it was taken")
        };
        match files {
            Ok(files) => Some((generation, files)),
            Err(why) => {
                log::warn!(kind:% = why; "a drag-out request is refused: {why}");
                self.answer(generation, false);
                None
            }
        }
    }

    /// Answers the request that waits, if one does, `cancelled`.
    pub(crate) fn cancel(&self) {
        if let Some(text) = self.claim() {
            log::debug!("a drag-out request of no drag under way is cancelled");
            self.answer(generation_of(&text).unwrap_or(0), false);
        }
    }

    /// Tells the launcher how the drag of the request `generation` ended.
    pub(crate) fn answer(&self, generation: u64, dropped: bool) {
        let how = if dropped { "dropped" } else { "cancelled" };
        self.write("result", &format!("gen={generation}\n{how}\n"));
    }

    /// The request that waits, taken out of the launcher's way: renamed aside first, so that one
    /// the launcher writes meanwhile stays.
    fn claim(&self) -> Option<String> {
        const ASIDE: &str = "request.taken";
        std::fs::rename(self.dir.join("request"), self.dir.join(ASIDE)).ok()?;
        let text = self.read(ASIDE).unwrap_or_default();
        let _ = std::fs::remove_file(self.dir.join(ASIDE));
        Some(text)
    }

    /// The text of the exchange's file `name`, empty for one too long; `None` where there is
    /// none.
    fn read(&self, name: &str) -> Option<String> {
        let mut bytes = Vec::new();
        let len = std::fs::File::open(self.dir.join(name))
            .and_then(|file| file.take(TEXT_MAX).read_to_end(&mut bytes))
            .ok()?;
        if len as u64 == TEXT_MAX {
            return Some(String::new());
        }
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Writes the exchange's file `name`, renamed into place.
    fn write(&self, name: &str, text: &str) {
        let aside = self.dir.join(format!("{name}.new"));
        let written = std::fs::write(&aside, text)
            .and_then(|()| std::fs::rename(&aside, self.dir.join(name)));
        if let Err(error) = written {
            log::warn!(kind:% = error.kind(); "the drag-out's {name:?} is not written: {error}");
        }
    }
}

/// The generation a text's first line names.
fn generation_of(text: &str) -> Option<u64> {
    text.lines().next()?.strip_prefix("gen=")?.parse().ok()
}

/// The paths after a request's first line, each as it is written: a name may end in a space.
fn paths_of(text: &str) -> Vec<PathBuf> {
    let lines = text.lines().skip(1);
    lines
        .filter(|line| !line.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// `paths` where one drag may carry them, else what is wrong: some, at most [`FILES_MAX`], each
/// an absolute path of a file there is.
fn checked(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>, &'static str> {
    if paths.is_empty() {
        return Err("it names no file");
    }
    if paths.len() > FILES_MAX {
        return Err("it names too many files");
    }
    if paths
        .iter()
        .any(|path| !path.is_absolute() || !path.exists())
    {
        return Err("a file is not there");
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new empty directory, removed as the test ends.
    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let dir = std::env::temp_dir().join(format!("rvg-drag-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Dir(dir)
        }

        /// Writes file `name`: its path.
        fn put(&self, name: &str, text: &str) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, text).unwrap();
            path
        }

        /// Has a launcher ask for `files` as `generation`.
        fn ask(&self, generation: u64, files: &[&Path]) {
            let lines: String = files.iter().map(|f| format!("{}\n", f.display())).collect();
            self.put("request", &format!("gen={generation}\n{lines}"));
        }

        /// What the window told of the last request, taken away.
        fn result(&self) -> Option<String> {
            let text = std::fs::read_to_string(self.0.join("result")).ok()?;
            std::fs::remove_file(self.0.join("result")).unwrap();
            Some(text)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Escape and the window's end cancel the host's drag, the button up drops, else it goes on
    #[test]
    fn a_query_cancels_on_escape_or_the_end_drops_on_button_up_and_drags_while_held() {
        for button_down in [true, false] {
            assert_eq!(continue_drag(true, false, button_down), Continue::Cancel);
            assert_eq!(continue_drag(false, true, button_down), Continue::Cancel);
        }
        assert_eq!(continue_drag(false, false, true), Continue::Drag);
        assert_eq!(continue_drag(false, false, false), Continue::Drop);
    }

    /// A press and a release cancel what waits; between them the window looks only while the
    /// drag is at the edge, every 50 ms; with no button held it never looks
    #[test]
    fn the_exchange_is_looked_at_only_in_a_drag_at_the_edge() {
        let mut watch = Watch::default();
        assert_eq!(watch.pass(false, false, 1000), Pass::Nothing);
        assert_eq!(watch.pass(true, false, 1010), Pass::Cancel);
        assert_eq!(watch.pass(true, false, 1020), Pass::Nothing);
        assert_eq!(watch.pass(true, true, 1030), Pass::Look);
        assert_eq!(watch.pass(true, true, 1079), Pass::Nothing);
        assert_eq!(watch.pass(true, true, 1080), Pass::Look);
        assert_eq!(watch.pass(false, true, 1081), Pass::Cancel);
        assert_eq!(watch.pass(false, true, 5000), Pass::Nothing);
    }

    /// A request stays until `ready` names its generation; then it is taken once, told in
    /// `taken`
    #[test]
    fn a_request_is_taken_once_its_files_are_ready() {
        let dir = Dir::new("ready");
        let exchange = Exchange::new(&dir.0);
        assert_eq!(exchange.take(), None);
        let file = dir.put("one two.txt", "1");
        dir.ask(7, &[&file]);
        assert_eq!(exchange.take(), None);
        dir.put("ready", "gen=6\n");
        assert_eq!(exchange.take(), None);
        assert_eq!(dir.result(), None);
        dir.put("ready", "gen=7\n");
        assert_eq!(exchange.take(), Some((7, vec![file])));
        assert_eq!(
            std::fs::read_to_string(dir.0.join("taken")).unwrap(),
            "gen=7\n"
        );
        assert_eq!(exchange.take(), None);
        exchange.answer(7, true);
        assert_eq!(dir.result().as_deref(), Some("gen=7\ndropped\n"));
    }

    /// A request of no drag under way is answered, ready or not, and is gone
    #[test]
    fn a_request_left_behind_is_cancelled() {
        let dir = Dir::new("left");
        let exchange = Exchange::new(&dir.0);
        exchange.cancel();
        assert_eq!(dir.result(), None);
        dir.ask(3, &[&dir.0.join("one")]);
        exchange.cancel();
        assert_eq!(dir.result().as_deref(), Some("gen=3\ncancelled\n"));
        assert_eq!(exchange.take(), None);
    }

    /// A request that names no generation, no file, a file that is not there or too many is
    /// answered `cancelled`
    #[test]
    fn a_refused_request_is_answered() {
        let dir = Dir::new("refused");
        let exchange = Exchange::new(&dir.0);
        let file = dir.put("one", "1");
        dir.put("ready", "gen=4\n");
        let named = file.display();
        let many = format!("gen=4\n{}", format!("{named}\n").repeat(FILES_MAX + 1));
        let gone = format!("gen=4\n{named}\n{named}.gone\n");
        for (request, generation) in [
            ("", 0),
            ("gen=x\n/a\n", 0),
            ("gen=4\n", 4),
            ("gen=4\none\n", 4),
            (many.as_str(), 4),
            (gone.as_str(), 4),
        ] {
            dir.put("request", request);
            assert_eq!(exchange.take(), None, "{request:?}");
            let answer = format!("gen={generation}\ncancelled\n");
            assert_eq!(dir.result(), Some(answer), "{request:?}");
        }
        dir.ask(4, &[&file; FILES_MAX]);
        assert!(exchange.take().is_some());
    }
}
