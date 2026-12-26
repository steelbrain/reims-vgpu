//! Files dragged out of a guest's window on a Windows host, or on an X server: what a launcher and
//! the window tell each other through the directory `REIMS_VGPU_WINDOW_DRAG_OUT_DIR` names
//! (`crate::env`), and when the window looks there. The host's own drag of the files is
//! `native/windows/drag.rs`, and on an X server `native/linux/x11_dnd/source.rs`.
//! Nothing in this repository writes a request: a launcher that learns of a drag in its guest
//! and copies the files out does.
//!
//! The files of the exchange, each a few lines of UTF-8 text and each renamed into place, so
//! that neither side reads half of one:
//!
//! - `request`, the launcher's: `gen=<number>`, then the full path of each file, one a line,
//!   each beginning with the directory as the variable spells it.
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
//!
//! What goes out is the guest's, which the host trusts less than itself, so the window refuses a
//! request whole where it names anything but regular files and folders that lie in the directory,
//! through no link, or more than [`FILES_MAX`] top-level items, [`ENTRIES_MAX`] entries or
//! [`BYTES_MAX`] bytes together, and marks each regular file as from the internet, on Windows, before
//! a target gets it. A folder goes out whole with its tree. Thousands of files on a slow disk take
//! seconds to look through and mark, so a thread of the request's own does it ([`Taken`]), while the
//! drag stays the guest's and the window goes on; where the person lets go meanwhile, nothing goes
//! out.

use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use reims_vgpu_vulkan::core::work::spawn_named;
use reims_vgpu_vulkan::os::OsThreads;

/// The most top-level items one drag carries.
pub(crate) const FILES_MAX: usize = 64;

/// The most files and folders one drag carries, including the contents of folders.
pub(crate) const ENTRIES_MAX: usize = 4096;

/// The most bytes the files of one drag hold together: 16 GiB.
const BYTES_MAX: u64 = 16 << 30;

/// The most of a file of the exchange read, in bytes: 64 of Windows' longest paths take less in
/// any name people use, and a longer one is no request.
const TEXT_MAX: u64 = 1 << 20;

/// The stack of the thread that looks a request's files through.
const STACK: usize = 1024 * 1024;

/// How often the window looks for a request while a drag is at the edge, in ms.
pub(crate) const LOOK_MS: u64 = 50;

/// What a drag source answers the host at each query of its drag (OLE's
/// `IDropSource::QueryContinueDrag`), and does at each look at an X server's pointer.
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

    /// Takes the request that waits, once its files are ready: its generation and the files it
    /// names, as it names them, for [`prepared`] to look through. `None` where none waits or its
    /// files are not ready, and where another took its place, which is answered `cancelled`.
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
        if claimed != text {
            refuse("another took its place as it was taken");
            self.answer(generation, false);
            return None;
        }
        Some((generation, paths_of(&claimed)))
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

/// Logs `why` a request is refused, which names no path.
fn refuse(why: &str) {
    log::warn!(kind:% = why; "a drag-out request is refused: {why}");
}

/// A request the window took, while a thread of its own looks its files through and marks them, and
/// until the drag of its press goes out or ends.
#[derive(Debug)]
pub(crate) struct Taken {
    /// The request's generation.
    pub(crate) generation: u64,
    /// Whether the press of the button it was taken in is over: its files go nowhere.
    over: Arc<AtomicBool>,
    /// Once they are looked through, the files, or `None` where they are refused.
    files: Arc<OnceLock<Option<Vec<PathBuf>>>>,
}

/// What the window does with the request it took.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Nothing yet: its files are not looked through, or the drag is not at the edge now.
    Wait,
    /// Answers it `cancelled`: no thread uses its files any more.
    Cancel,
    /// Has the host drag its files.
    Drag(Vec<PathBuf>),
}

impl Taken {
    /// The request `generation` of `paths` in `dir`, whose files a thread starts to look through,
    /// marking each with `mark`; it calls `done` as it ends.
    pub(crate) fn start(
        generation: u64,
        dir: PathBuf,
        paths: Vec<PathBuf>,
        mark: impl Fn(&Path) -> std::io::Result<()> + Send + 'static,
        done: impl FnOnce() + Send + 'static,
    ) -> Taken {
        let taken = Taken {
            generation,
            over: Arc::default(),
            files: Arc::default(),
        };
        let (over, files) = (Arc::clone(&taken.over), Arc::clone(&taken.files));
        spawn_named(&OsThreads::new(), "reims-vgpu.drag-out", STACK, move || {
            let _ = files.set(prepared(&dir, paths, &over, mark));
            done();
        });
        taken
    }

    /// The press of the button it was taken in is over.
    pub(crate) fn abandon(&self) {
        self.over.store(true, Ordering::Relaxed);
    }

    /// What to do with it now, the drag being at the edge with the button down (`leaving`) or not.
    pub(crate) fn step(&self, leaving: bool) -> Step {
        match self.files.get() {
            None => Step::Wait,
            Some(Some(files)) if !self.over.load(Ordering::Relaxed) => {
                if leaving {
                    Step::Drag(files.clone())
                } else {
                    Step::Wait
                }
            }
            Some(_) => Step::Cancel,
        }
    }
}

/// `paths` once each regular file of them and of their folders is marked with `mark`, `None` where
/// one drag may not carry them ([`checked`]) or a mark fails, which is logged with no path, and
/// where the drag is `over` meanwhile.
fn prepared(
    dir: &Path,
    paths: Vec<PathBuf>,
    over: &AtomicBool,
    mark: impl Fn(&Path) -> std::io::Result<()>,
) -> Option<Vec<PathBuf>> {
    let files = checked(dir, &paths, BYTES_MAX, over);
    if over.load(Ordering::Relaxed) {
        return None;
    }
    let files = files.map_err(refuse).ok()?;
    for file in files {
        if over.load(Ordering::Relaxed) {
            return None;
        }
        if let Err(error) = mark(&file) {
            log::warn!(
                kind:% = error.kind();
                "a drag-out request is refused: a file is not marked as from the internet: {error}"
            );
            return None;
        }
    }
    Some(paths)
}

/// The regular files `paths` and their folders hold, where one drag may carry `paths`, else what is
/// wrong: some, at most [`FILES_MAX`] top-level items, each a regular file or folder in `dir`, the
/// folders holding regular files and folders only, at most [`ENTRIES_MAX`] entries and `most` bytes
/// together. Each is read as a name first, so none leads the window to another place, a network's
/// among them, to be looked at there. It ends early where the drag is `over`.
fn checked(
    dir: &Path,
    paths: &[PathBuf],
    most: u64,
    over: &AtomicBool,
) -> Result<Vec<PathBuf>, &'static str> {
    if paths.is_empty() {
        return Err("it names no file");
    }
    if paths.len() > FILES_MAX {
        return Err("it names too many files");
    }
    let real_dir = dir
        .canonicalize()
        .map_err(|_| "its directory cannot be read")?;
    for path in paths {
        check_plain_path(dir, path)?;
        let linked = |at: &Path| at.symlink_metadata().is_ok_and(|meta| meta.is_symlink());
        if path.ancestors().take_while(|&at| at != dir).any(linked) {
            return Err("a file is reached through a link");
        }
    }
    let (mut files, mut bytes, mut entries) = (Vec::new(), 0u64, paths.len());
    let mut left = paths.to_vec();
    while let Some(path) = left.pop() {
        if over.load(Ordering::Relaxed) {
            return Err("its drag is over");
        }
        // Nothing of a link or, on Windows, of a junction is followed.
        let entry = path.symlink_metadata();
        let Some(entry) = entry.ok().filter(|e| e.is_file() || e.is_dir()) else {
            return Err("a file is not there, or no regular file");
        };
        if !path
            .canonicalize()
            .is_ok_and(|real| real.starts_with(&real_dir))
        {
            return Err("a file is not in the directory");
        }
        if entry.is_file() {
            bytes = bytes.saturating_add(entry.len());
            if bytes > most {
                return Err("its files are too large");
            }
            files.push(path);
            continue;
        }
        let unreadable = |_| "a folder cannot be read";
        for entry in path.read_dir().map_err(unreadable)? {
            entries += 1;
            if entries > ENTRIES_MAX {
                return Err("it names too many entries");
            }
            let path = entry.map_err(unreadable)?.path();
            check_plain_path(dir, &path)?;
            left.push(path);
        }
    }
    Ok(files)
}

/// `path` is inside `dir` as a plain relative path (no root, no `..`, on Windows no colon).
fn check_plain_path(dir: &Path, path: &Path) -> Result<(), &'static str> {
    let inside = path
        .strip_prefix(dir)
        .map_err(|_| "a file is not in the directory")?;
    if inside.as_os_str().is_empty() {
        return Err("a file's path is not a plain one");
    }
    // A colon names a stream of a file on Windows; elsewhere it is a name's as any other.
    let stream = |name: &std::ffi::OsStr| {
        cfg!(target_os = "windows") && name.to_string_lossy().contains(':')
    };
    let plain = |part: Component<'_>| matches!(part, Component::Normal(name) if !stream(name));
    if !inside.components().all(plain) {
        return Err("a file's path is not a plain one");
    }
    Ok(())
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

    /// [`super::checked`] of a drag that goes on.
    fn checked(dir: &Path, paths: Vec<PathBuf>, most: u64) -> Result<Vec<PathBuf>, &'static str> {
        super::checked(dir, &paths, most, &AtomicBool::new(false))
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

    /// Files and folders in the directory go out: no file outside it, by its full path or through
    /// `..`, no stream of a file, none that is not there, and no more bytes together than the most
    #[test]
    fn only_regular_files_and_folders_in_the_directory_go_out() {
        let (dir, other) = (Dir::new("in"), Dir::new("out"));
        let file = dir.put("one", "12345");
        let sub = dir.0.join("sub");
        std::fs::create_dir(&sub).unwrap();
        let two = dir.put("sub/two", "12345");
        let secret = other.put("secret", "1");
        #[cfg(unix)]
        {
            let colon = dir.put("a: b", "1");
            assert_eq!(checked(&dir.0, vec![colon.clone()], 1), Ok(vec![colon]));
        }
        let good = vec![file.clone(), sub.clone()];
        assert_eq!(
            checked(&dir.0, good, 10),
            Ok(vec![two.clone(), file.clone()])
        );
        assert!(checked(&dir.0, vec![file.clone(), sub.clone()], 9).is_err());
        assert_eq!(checked(&dir.0, vec![sub.clone()], 5), Ok(vec![two]));
        assert!(checked(&dir.0, vec![sub.clone()], 4).is_err());
        let name = other.0.file_name().unwrap();
        for bad in [
            secret,
            dir.0.join("..").join(name).join("secret"),
            dir.0.clone(),
            dir.0.join("one:stream"),
            dir.0.join("gone"),
            PathBuf::from("one"),
        ] {
            let files = vec![file.clone(), bad.clone()];
            assert!(checked(&dir.0, files, 100).is_err(), "{bad:?}");
        }
    }

    /// A folder carries its whole tree; a link inside it refuses the request
    #[cfg(unix)]
    #[test]
    fn a_folder_tree_carries_its_files_and_no_link() {
        let (dir, other) = (Dir::new("tree"), Dir::new("other-tree"));
        let nested = dir.0.join("top/nested");
        std::fs::create_dir_all(&nested).unwrap();
        let file = dir.put("top/nested/note.txt", "hello");
        let outside = other.put("outside", "secret");
        let top = dir.0.join("top");
        assert_eq!(
            checked(&dir.0, vec![top.clone()], 5),
            Ok(vec![file.clone()])
        );
        assert!(checked(&dir.0, vec![top.clone()], 4).is_err());
        std::os::unix::fs::symlink(&file, nested.join("link")).unwrap();
        assert!(checked(&dir.0, vec![top.clone()], 100).is_err());
        std::fs::remove_file(nested.join("link")).unwrap();
        std::os::unix::fs::symlink(&outside, nested.join("out")).unwrap();
        assert!(checked(&dir.0, vec![top], 100).is_err());
    }

    /// No link goes out, nor a file reached through one, even to a file in the directory
    #[cfg(unix)]
    #[test]
    fn no_link_goes_out() {
        let (dir, other) = (Dir::new("links"), Dir::new("linked"));
        let file = dir.put("one", "1");
        other.put("secret", "1");
        std::os::unix::fs::symlink(&file, dir.0.join("to-one")).unwrap();
        std::os::unix::fs::symlink(&other.0, dir.0.join("to-other")).unwrap();
        for bad in ["to-one", "to-other", "to-other/secret"] {
            let path = dir.0.join(bad);
            assert!(checked(&dir.0, vec![path], 100).is_err(), "{bad}");
        }
        let nested = dir.0.join("nested");
        std::fs::create_dir(&nested).unwrap();
        std::os::unix::fs::symlink(&other.0, nested.join("to-other")).unwrap();
        assert!(checked(&dir.0, vec![nested], 100).is_err());
    }

    /// No Windows junction goes out, named itself, passed on the way or inside a folder, though a
    /// program makes one with no right a link needs: it leads anywhere on the host
    #[cfg(windows)]
    #[test]
    fn no_junction_goes_out() {
        use std::os::windows::process::CommandExt as _;
        let (dir, other) = (Dir::new("junctions"), Dir::new("joined"));
        other.put("secret", "1");
        let nested = dir.0.join("nested");
        std::fs::create_dir(&nested).unwrap();
        let (joined, inside) = (dir.0.join("to-other"), nested.join("to-other"));
        for junction in [&joined, &inside] {
            // `cmd` reads its command line by rules of its own, not as `arg` quotes it.
            let made = std::process::Command::new("cmd")
                .raw_arg(format!(
                    "/d /c mklink /J \"{}\" \"{}\"",
                    junction.display(),
                    other.0.display()
                ))
                .output()
                .unwrap();
            assert!(made.status.success(), "{made:?}");
            // It is one, and leads there.
            assert_eq!(
                std::fs::read_to_string(junction.join("secret")).unwrap(),
                "1"
            );
        }
        let refused = |path: PathBuf| checked(&dir.0, vec![path], 100).unwrap_err();
        assert_eq!(refused(joined.clone()), "a file is reached through a link");
        assert_eq!(
            refused(joined.join("secret")),
            "a file is reached through a link"
        );
        assert_eq!(refused(nested), "a file is not there, or no regular file");
        // The test's directories go without what a junction leads to.
        for junction in [&joined, &inside] {
            std::fs::remove_dir(junction).unwrap();
        }
        assert!(other.0.join("secret").exists());
    }

    /// A request that names no generation, no file, a file that is not there or too many goes
    /// nowhere, and none of its files is marked
    #[test]
    fn a_refused_request_goes_nowhere() {
        let dir = Dir::new("refused");
        let exchange = Exchange::new(&dir.0);
        let file = dir.put("one", "1");
        dir.put("ready", "gen=4\n");
        let named = file.display();
        let many = format!("gen=4\n{}", format!("{named}\n").repeat(FILES_MAX + 1));
        let gone = format!("gen=4\n{named}\n{named}.gone\n");
        let unmarked = |_: &Path| -> std::io::Result<()> { panic!("a file is marked") };
        for (request, generation) in [
            ("", 0),
            ("gen=x\n/a\n", 0),
            ("gen=4\n", 4),
            ("gen=4\none\n", 4),
            (many.as_str(), 4),
            (gone.as_str(), 4),
        ] {
            dir.put("request", request);
            let (taken, paths) = exchange.take().unwrap();
            assert_eq!(taken, generation, "{request:?}");
            let files = prepared(&dir.0, paths, &AtomicBool::new(false), unmarked);
            assert_eq!(files, None, "{request:?}");
        }
        dir.ask(4, &[file.as_path(); FILES_MAX]);
        let (_, paths) = exchange.take().unwrap();
        let go_on = AtomicBool::new(false);
        let files = prepared(&dir.0, paths.clone(), &go_on, |_| Ok(()));
        assert_eq!(files.as_ref(), Some(&paths));
        let refused = |_: &Path| Err(std::io::ErrorKind::PermissionDenied.into());
        assert_eq!(prepared(&dir.0, paths, &go_on, refused), None);
    }

    /// A folder's files are marked however deep they lie, and the most entries go out, not one more
    #[test]
    fn a_folder_goes_out_with_every_file_marked() {
        let dir = Dir::new("deep");
        let top = dir.0.join("top");
        // As deep as a path may go on every host.
        let folders = 100;
        let nested = top.join(["d"; 99].join("/"));
        std::fs::create_dir_all(&nested).unwrap();
        let mut want: Vec<_> = (0..ENTRIES_MAX - folders)
            .map(|n| dir.put(&format!("top/{n}"), ""))
            .collect();
        std::fs::rename(want.pop().unwrap(), nested.join("deepest")).unwrap();
        want.push(nested.join("deepest"));
        let marked = std::cell::RefCell::new(Vec::new());
        let mark = |file: &Path| {
            marked.borrow_mut().push(file.to_path_buf());
            Ok(())
        };
        let go_on = AtomicBool::new(false);
        let files = prepared(&dir.0, vec![top.clone()], &go_on, mark);
        assert_eq!(files, Some(vec![top.clone()]));
        let mut marked = marked.take();
        marked.sort();
        want.sort();
        assert_eq!(marked, want);
        dir.put("top/more", "");
        assert_eq!(prepared(&dir.0, vec![top], &go_on, |_| Ok(())), None);
    }

    /// The window waits for a taken request's files with no thread held, drags them only at the
    /// edge, and answers a refused one
    #[test]
    fn a_taken_request_goes_out_once_marked_at_the_edge() {
        let dir = Dir::new("taken");
        let file = dir.put("one", "1");
        let start = |path: &Path| {
            let (go, gate) = std::sync::mpsc::channel::<()>();
            let (done, ended) = std::sync::mpsc::channel();
            let mark = move |_: &Path| {
                let _ = gate.recv();
                Ok(())
            };
            let taken = Taken::start(5, dir.0.clone(), vec![path.into()], mark, move || {
                done.send(()).unwrap();
            });
            (taken, go, ended)
        };
        let (taken, go, ended) = start(&file);
        assert_eq!(taken.generation, 5);
        assert_eq!(taken.step(true), Step::Wait);
        go.send(()).unwrap();
        ended.recv().unwrap();
        assert_eq!(taken.step(false), Step::Wait);
        assert_eq!(taken.step(true), Step::Drag(vec![file.clone()]));

        let (taken, _go, ended) = start(&dir.0.join("gone"));
        ended.recv().unwrap();
        assert_eq!(taken.step(false), Step::Cancel);
    }

    /// Where the person lets go before a request's files are marked, nothing goes out, and the
    /// request is answered once no thread uses them
    #[test]
    fn a_request_whose_press_ends_goes_nowhere() {
        let dir = Dir::new("over");
        let files = vec![dir.put("one", "1"), dir.put("two", "2")];
        let (go, gate) = std::sync::mpsc::channel::<()>();
        let (done, ended) = std::sync::mpsc::channel();
        let marked = Arc::new(AtomicBool::new(false));
        let mark = {
            let marked = Arc::clone(&marked);
            move |_: &Path| {
                assert!(!marked.swap(true, Ordering::Relaxed), "one more is marked");
                let _ = gate.recv();
                Ok(())
            }
        };
        let taken = Taken::start(6, dir.0.clone(), files, mark, move || {
            done.send(()).unwrap();
        });
        while !marked.load(Ordering::Relaxed) {
            std::thread::yield_now();
        }
        taken.abandon();
        assert_eq!(taken.step(true), Step::Wait);
        go.send(()).unwrap();
        ended.recv().unwrap();
        assert_eq!(taken.step(true), Step::Cancel);
    }
}
