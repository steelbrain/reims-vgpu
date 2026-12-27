//! The steps of an operation that must leave a VM whole however it ends, a suspend or a copy of a
//! disk: the file calls here are std's, and `sys`'s own rename, and a test has each in turn
//! refused ([`refused_in_turn`]). Outside tests nothing is.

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

/// [`super::rename`].
pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    step("rename", from.as_ref())?;
    super::rename(from.as_ref(), to.as_ref())
}

/// [`std::fs::remove_dir_all`].
pub fn remove_dir_all(dir: impl AsRef<Path>) -> io::Result<()> {
    let dir = dir.as_ref();
    step("remove_dir_all", dir)?;
    std::fs::remove_dir_all(dir)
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

/// [`std::fs::metadata`].
pub fn metadata(file: impl AsRef<Path>) -> io::Result<Metadata> {
    let file = file.as_ref();
    step("metadata", file)?;
    std::fs::metadata(file)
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

/// `file`, which is there, open to write.
pub fn open_to_write(file: impl AsRef<Path>) -> io::Result<File> {
    let file = file.as_ref();
    step("open_to_write", file)?;
    File::options().write(true).open(file)
}

#[cfg(any(test, feature = "testkit"))]
#[doc(hidden)]
pub use refusal::{Turn, refused_in_turn};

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
        /// The step it refused.
        refused: Option<String>,
    }

    thread_local! {
        static NEXT: RefCell<Option<Refusal>> = const { RefCell::new(None) };
    }

    pub(super) fn step(what: &str, at: &OsStr) -> io::Result<()> {
        NEXT.with_borrow_mut(|next| {
            let Some(Refusal {
                left,
                refused: refused @ None,
            }) = next
            else {
                return Ok(());
            };
            if *left > 0 {
                *left -= 1;
                return Ok(());
            }
            let name = Path::new(at).file_name().unwrap_or(at);
            *refused = Some(format!("{what} {}", name.display()));
            Err(io::Error::other("refused by the test"))
        })
    }

    /// One run of an operation, of which one step is refused.
    pub struct Turn {
        left: usize,
        refused: Cell<Option<String>>,
    }

    impl Turn {
        /// Runs `operation`, which steps on this thread, with this turn's step of it refused.
        pub fn run<T>(&self, operation: impl FnOnce() -> T) -> T {
            NEXT.set(Some(Refusal {
                left: self.left,
                refused: None,
            }));
            let out = operation();
            self.refused.set(NEXT.take().and_then(|r| r.refused));
            out
        }
    }

    /// Has `each` run an operation ([`Turn::run`]) once for each of its steps, that one refused and
    /// every other not, and `look` see what it left, with the step's name. The names of all: the
    /// operation has ended whole once more after the last.
    pub fn refused_in_turn<T>(
        mut each: impl FnMut(&Turn) -> T,
        mut look: impl FnMut(T, &str),
    ) -> Vec<String> {
        let mut steps = Vec::new();
        loop {
            let turn = Turn {
                left: steps.len(),
                refused: Cell::new(None),
            };
            let left = each(&turn);
            let Some(step) = turn.refused.take() else {
                return steps;
            };
            look(left, &step);
            steps.push(step);
            assert!(steps.len() < 1000, "an operation that has no end");
        }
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
        let expected = [((false, true), "keep b"), ((true, false), "write c")];
        assert_eq!(seen, expected.map(|(left, step)| (left, step.to_owned())));
        assert_eq!(runs, 3);
        assert!(super::step("write", "c").is_ok(), "none is refused after");
    }
}
