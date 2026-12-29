//! The steps of an operation that must leave a VM whole however it ends, as a create, a suspend or a
//! copy of a disk: the file calls here are std's, and a test has each of them, each rename and each sync
//! ([`super::rename`], [`super::synced`]) in turn refused ([`refused_in_turn`]), or the operation
//! cut off at it ([`Turns`]). Outside tests nothing is.

use std::ffi::OsStr;
use std::fs::{File, Metadata};
use std::io;
use std::path::{Path, PathBuf};

/// A step of the operation under way, `what` on `at`: an error where a test has it refused.
#[inline]
pub fn step(what: &str, at: impl AsRef<OsStr>) -> io::Result<()> {
    #[cfg(any(test, feature = "testkit"))]
    return refusal::step(what, at.as_ref());
    #[cfg(not(any(test, feature = "testkit")))]
    {
        let _ = (what, at);
        Ok(())
    }
}

/// [`std::fs::copy`].
pub fn copy(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<u64> {
    step("copy", from.as_ref())?;
    std::fs::copy(from, to)
}

/// [`std::fs::hard_link`].
pub fn hard_link(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    step("hard_link", from.as_ref())?;
    std::fs::hard_link(from, to)
}

/// [`std::os::unix::fs::symlink`], which FAT and exFAT refuse.
#[cfg(unix)]
pub fn symlink(to: impl AsRef<Path>, at: impl AsRef<Path>) -> io::Result<()> {
    let at = at.as_ref();
    step("symlink", at)?;
    std::os::unix::fs::symlink(to, at)
}

/// [`std::fs::remove_file`].
pub fn remove_file(file: impl AsRef<Path>) -> io::Result<()> {
    let file = file.as_ref();
    step("remove_file", file)?;
    std::fs::remove_file(file)
}

/// [`std::fs::remove_dir_all`].
pub fn remove_dir_all(dir: impl AsRef<Path>) -> io::Result<()> {
    let dir = dir.as_ref();
    step("remove_dir_all", dir)?;
    std::fs::remove_dir_all(dir)
}

/// [`std::fs::remove_dir`].
pub fn remove_dir(dir: impl AsRef<Path>) -> io::Result<()> {
    let dir = dir.as_ref();
    step("remove_dir", dir)?;
    std::fs::remove_dir(dir)
}

/// [`std::fs::create_dir_all`].
pub fn create_dir_all(dir: impl AsRef<Path>) -> io::Result<()> {
    let dir = dir.as_ref();
    step("create_dir_all", dir)?;
    std::fs::create_dir_all(dir)
}

/// [`std::fs::read_to_string`].
pub fn read_to_string(file: impl AsRef<Path>) -> io::Result<String> {
    let file = file.as_ref();
    step("read_to_string", file)?;
    std::fs::read_to_string(file)
}

/// [`std::fs::read`].
pub fn read(file: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let file = file.as_ref();
    step("read", file)?;
    std::fs::read(file)
}

/// [`std::fs::metadata`].
pub fn metadata(file: impl AsRef<Path>) -> io::Result<Metadata> {
    let file = file.as_ref();
    step("metadata", file)?;
    std::fs::metadata(file)
}

/// [`std::fs::symlink_metadata`].
pub fn symlink_metadata(file: impl AsRef<Path>) -> io::Result<Metadata> {
    let file = file.as_ref();
    step("symlink_metadata", file)?;
    std::fs::symlink_metadata(file)
}

/// [`Path::is_file`]: no where the look fails.
pub fn is_file(path: impl AsRef<Path>) -> bool {
    let path = path.as_ref();
    step("is_file", path).is_ok() && path.is_file()
}

/// [`Path::is_dir`]: no where the look fails.
pub fn is_dir(path: impl AsRef<Path>) -> bool {
    let path = path.as_ref();
    step("is_dir", path).is_ok() && path.is_dir()
}

/// [`Path::exists`]: no where the look fails.
pub fn exists(path: impl AsRef<Path>) -> bool {
    let path = path.as_ref();
    step("exists", path).is_ok() && path.exists()
}

/// [`std::fs::read_link`].
pub fn read_link(link: impl AsRef<Path>) -> io::Result<PathBuf> {
    let link = link.as_ref();
    step("read_link", link)?;
    std::fs::read_link(link)
}

/// [`std::fs::read_dir`].
pub fn read_dir(dir: impl AsRef<Path>) -> io::Result<std::fs::ReadDir> {
    let dir = dir.as_ref();
    step("read_dir", dir)?;
    std::fs::read_dir(dir)
}

/// [`std::fs::canonicalize`].
pub fn canonicalize(path: impl AsRef<Path>) -> io::Result<PathBuf> {
    let path = path.as_ref();
    step("canonicalize", path)?;
    std::fs::canonicalize(path)
}

/// [`File::open`].
pub fn open(file: impl AsRef<Path>) -> io::Result<File> {
    let file = file.as_ref();
    step("open", file)?;
    File::open(file)
}

/// [`File::create`].
pub fn create(file: impl AsRef<Path>) -> io::Result<File> {
    let file = file.as_ref();
    step("create", file)?;
    File::create(file)
}

/// [`std::fs::create_dir`].
pub fn create_dir(dir: impl AsRef<Path>) -> io::Result<()> {
    let dir = dir.as_ref();
    step("create_dir", dir)?;
    std::fs::create_dir(dir)
}

/// [`std::fs::set_permissions`].
pub fn set_permissions(file: impl AsRef<Path>, to: std::fs::Permissions) -> io::Result<()> {
    let file = file.as_ref();
    step("set_permissions", file)?;
    std::fs::set_permissions(file, to)
}

/// [`File::create_new`].
pub fn create_new(file: impl AsRef<Path>) -> io::Result<File> {
    let file = file.as_ref();
    step("create_new", file)?;
    File::create_new(file)
}

/// `file`, which is there, open to read and to write.
pub fn open_rw(file: impl AsRef<Path>) -> io::Result<File> {
    let file = file.as_ref();
    step("open_rw", file)?;
    File::options().read(true).write(true).open(file)
}

/// `file`, which is there, open to write.
pub fn open_to_write(file: impl AsRef<Path>) -> io::Result<File> {
    let file = file.as_ref();
    step("open_to_write", file)?;
    File::options().write(true).open(file)
}

#[cfg(any(test, feature = "testkit"))]
#[doc(hidden)]
pub use refusal::{Turn, Turns, refused_in_turn, without_syncs};

#[cfg(any(test, feature = "testkit"))]
pub(super) use refusal::unsynced;

#[cfg(any(test, feature = "testkit"))]
mod refusal {
    use std::cell::{Cell, RefCell};
    use std::ffi::OsStr;
    use std::io;
    use std::path::Path;

    /// The refusal of one step of an operation.
    struct Refusal {
        /// The steps that pass before it.
        left: usize,
        /// Whether every step after it is refused too.
        cut: bool,
        /// A step that is refused whichever this one is ([`Turns::fails`]).
        fails: Option<&'static str>,
        /// The step it refused.
        refused: Option<String>,
    }

    thread_local! {
        static NEXT: RefCell<Option<Refusal>> = const { RefCell::new(None) };
        static UNSYNCED: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether this thread takes [`Turns`], in which a sync is a step and no more: hundreds of them
    /// take minutes, and no test cuts the power.
    pub(in crate::sys) fn unsynced() -> bool {
        UNSYNCED.get()
    }

    /// Runs `operation` with each sync a step and no more, as [`Turns`] are taken: for a test that
    /// runs one hundreds of times.
    pub fn without_syncs<T>(operation: impl FnOnce() -> T) -> T {
        UNSYNCED.set(true);
        let out = operation();
        UNSYNCED.set(false);
        out
    }

    pub(super) fn step(what: &str, at: &OsStr) -> io::Result<()> {
        NEXT.with_borrow_mut(|next| {
            let Some(next) = next else { return Ok(()) };
            let name = Path::new(at).file_name().unwrap_or(at);
            let name = format!("{what} {}", name.display());
            if next.fails == Some(&*name) {
                return Err(io::Error::other("fails in the test"));
            }
            if next.refused.is_some() && !next.cut {
                return Ok(());
            }
            if next.left > 0 {
                next.left -= 1;
                return Ok(());
            }
            next.refused.get_or_insert(name);
            Err(io::Error::other("refused by the test"))
        })
    }

    /// One run of an operation, of which one step is refused.
    pub struct Turn {
        left: usize,
        cut: bool,
        fails: Option<&'static str>,
        refused: Cell<Option<String>>,
    }

    impl Turn {
        /// Runs `operation`, which steps on this thread, with this turn's step of it refused.
        pub fn run<T>(&self, operation: impl FnOnce() -> T) -> T {
            NEXT.set(Some(Refusal {
                left: self.left,
                cut: self.cut,
                fails: self.fails,
                refused: None,
            }));
            let out = operation();
            self.refused.set(NEXT.take().and_then(|r| r.refused));
            out
        }
    }

    /// The steps of an operation that a test refuses, each in its turn. Where that takes long, some
    /// tests share them: this one takes the `nth` step and each `of`th after it.
    #[derive(Clone, Copy)]
    pub struct Turns {
        /// Whether every step after the refused one is refused too: what the operation leaves is
        /// what a host that dies there leaves, but for what had not reached its disk.
        pub cut: bool,
        /// A step that is refused in every turn, so that the steps by which the operation undoes
        /// itself have their turns too.
        pub fails: Option<&'static str>,
        pub nth: usize,
        pub of: usize,
    }

    impl Turns {
        /// Has `each` run an operation ([`Turn::run`]) once for each of these steps, that one
        /// refused, and `look` see what it left, with the step's name; then once more with none
        /// refused, `look` told "nothing". The steps' names.
        pub fn take<T>(
            self,
            mut each: impl FnMut(&Turn) -> T,
            mut look: impl FnMut(T, &str),
        ) -> Vec<String> {
            let mut steps = Vec::new();
            UNSYNCED.set(true);
            loop {
                let turn = Turn {
                    left: self.nth + steps.len() * self.of,
                    cut: self.cut,
                    fails: self.fails,
                    refused: Cell::new(None),
                };
                let left = each(&turn);
                let Some(step) = turn.refused.take() else {
                    look(left, "nothing");
                    UNSYNCED.set(false);
                    return steps;
                };
                let cut = if self.cut { "cut off at " } else { "" };
                look(left, &format!("{cut}{step}"));
                steps.push(step);
                assert!(steps.len() < 1000, "an operation that has no end");
            }
        }
    }

    /// Every step of an operation refused in its turn, and every other not ([`Turns::take`]).
    pub fn refused_in_turn<T>(
        each: impl FnMut(&Turn) -> T,
        look: impl FnMut(T, &str),
    ) -> Vec<String> {
        let all = Turns {
            cut: false,
            fails: None,
            nth: 0,
            of: 1,
        };
        all.take(each, look)
    }

    /// Each step is refused once, alone, and the operation's last run meets none.
    #[test]
    fn each_step_is_refused_once() {
        let mut runs = 0;
        let mut seen = Vec::new();
        let steps = refused_in_turn(
            |turn| {
                super::step("before", "it").unwrap();
                runs += 1;
                turn.run(|| {
                    let kept = super::step("keep", "/a/b").is_ok();
                    (kept, super::step("write", "c").is_ok())
                })
            },
            |left, step| seen.push((left, step.to_owned())),
        );
        assert_eq!(steps, ["keep b", "write c"]);
        let expected = [
            ((false, true), "keep b"),
            ((true, false), "write c"),
            ((true, true), "nothing"),
        ];
        assert_eq!(seen, expected.map(|(left, step)| (left, step.to_owned())));
        assert_eq!(runs, 3);
        assert!(super::step("write", "c").is_ok(), "none is refused after");
        let mut seen = Vec::new();
        let cut = |nth, of| Turns {
            cut: true,
            fails: None,
            nth,
            of,
        };
        let run =
            |turn: &Turn| turn.run(|| ["keep", "write"].map(|step| super::step(step, "c").is_ok()));
        let steps = cut(0, 1).take(run, |left, _| seen.push(left));
        assert_eq!(steps, ["keep c", "write c"]);
        assert_eq!(seen, [[false, false], [true, false], [true, true]]);
        assert_eq!(cut(0, 2).take(run, |_, _| ()), ["keep c"]);
        assert_eq!(cut(1, 2).take(run, |_, _| ()), ["write c"]);
        let failing = Turns {
            fails: Some("keep c"),
            ..cut(0, 1)
        };
        let mut seen = Vec::new();
        assert_eq!(failing.take(run, |left, _| seen.push(left)), ["write c"]);
        assert_eq!(seen, [[false, false], [false, true]]);
    }
}
