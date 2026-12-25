//! The log's writer: no thread that logs a line waits for the file the line goes to.
//!
//! Stderr is a file on a disk wherever a VM's log is kept, and a write to one can stand for
//! hundreds of milliseconds. A thread that wrote its line itself waited for that, and so did
//! every thread that waited for it: for stderr's lock, or for a lock the logging thread held. In a
//! play of a game a debug line's write stood for about 270 ms; QEMU's main loop, holding its big
//! lock and the pool's, waited behind it to say that a piece was mapped, and the game waited those
//! 270 ms for its block of memory.
//!
//! So a line is given to a queue in memory ([`Writer::give`]), under a lock held for the push
//! alone, and a thread of the log's own (`reims-vgpu.log`, started by the first line) writes the
//! queue's lines in order, each in one write, with the lock let go of.
//!
//! - **The queue is bounded, and giving never waits.** Past [`DETAIL_MOST`] bytes waiting, debug
//!   and trace lines are left out, until half of it is written; every other line has room kept for
//!   it, up to [`KEPT_MOST`]. The lines left out are counted, by those two sorts, and one line says
//!   how many once there is room again.
//! - **The process's end writes what waits** ([`Writer::finish`]): a death and a panic of the
//!   library's before their `abort`, after their own line, which is always taken; the exit gate's
//!   hook at `exit`; and the quiesce that has its host end with `_exit`
//!   (`crate::exit_gate`). Each waits for the writer for [`FINISH_BOUND`] at most, and once one
//!   waited in vain no later one waits, so a disk that never answers holds the end up once and for
//!   no longer. On Windows a fault's handler waits up to a tenth of a second for the lines before it
//!   ([`super::settle_in_a_fault`]).
//! - **What can be lost** is what waits in the queue, where the process ends in no way of the
//!   library's: a signal's death (a `SIGSEGV`, a `SIGKILL`), an `abort` of QEMU's or a driver's own,
//!   an `_exit` without the quiesce, and on Windows `ExitProcess`, which runs no exit handler. While
//!   the file takes its lines that is the last fraction of a millisecond, and at most
//!   [`KEPT_MOST`].
//! - **Where the thread cannot be made**, each line is written by the thread that gives it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::core::sync::{Condvar, Mutex, MutexGuard};

/// The bytes waiting past which debug and trace lines are left out: seconds of a debug log's
/// lines.
pub const DETAIL_MOST: usize = 8 << 20;

/// The bytes waiting past which every line but a death's is left out.
pub const KEPT_MOST: usize = DETAIL_MOST + (2 << 20);

/// How long the process's end waits for the lines before it.
pub const FINISH_BOUND: Duration = Duration::from_secs(2);

/// A line's claim to the queue's room.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Room {
    /// A debug or trace line's: left out first.
    Detail,
    /// Any other line's.
    Kept,
    /// The line the process ends with: always taken.
    Last,
}

/// Whether the writer's thread runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Thread {
    NotYet,
    Runs,
    Refused,
}

/// What waits, under the queue's lock.
struct Waiting {
    /// The lines given, each a block of whole lines written in one write.
    lines: VecDeque<String>,
    /// The bytes of `lines`, and of the block being written.
    bytes: usize,
    /// Whether the thread is writing a block it took.
    writing: bool,
    thread: Thread,
    /// Lines are left out: since the queue was full, until half of it is written.
    behind: bool,
    /// The debug and trace lines, and the others, left out since the last count was given.
    left_out: (u64, u64),
    /// A [`Writer::finish`] waited in vain.
    gave_up: bool,
}

/// The queue and its thread. The process has one ([`super::write_stderr`]); a test makes its own.
pub struct Writer {
    waiting: Mutex<Waiting>,
    /// A line was given to a queue whose thread may sleep.
    given: Condvar,
    /// Every line given is written.
    written: Condvar,
    /// `Waiting::bytes`, for a reader that may take no lock.
    unwritten: AtomicUsize,
    out: fn(&[u8]),
}

impl Writer {
    pub const fn new(out: fn(&[u8])) -> Writer {
        Writer {
            waiting: Mutex::new(Waiting {
                lines: VecDeque::new(),
                bytes: 0,
                writing: false,
                thread: Thread::NotYet,
                behind: false,
                left_out: (0, 0),
                gave_up: false,
            }),
            given: Condvar::new(),
            written: Condvar::new(),
            unwritten: AtomicUsize::new(0),
            out,
        }
    }

    /// Gives `lines`, whole lines written in one write, to the writer, or leaves them out where the
    /// queue has no room for them (the module docs). Answers whether this call started the thread.
    pub fn give(&'static self, room: Room, lines: String) -> bool {
        let mut st = self.waiting.lock();
        let starts = st.thread == Thread::NotYet;
        if starts {
            st.thread = self.start();
        }
        if st.thread == Thread::Refused {
            drop(st);
            (self.out)(lines.as_bytes());
            return false;
        }
        let after = st.bytes.saturating_add(lines.len());
        let fits = match room {
            Room::Detail => !st.behind && after <= DETAIL_MOST,
            Room::Kept => after <= KEPT_MOST,
            Room::Last => true,
        };
        if fits {
            self.push(&mut st, lines);
            return starts;
        }
        let n = u64::try_from(lines.matches('\n').count()).unwrap_or(u64::MAX);
        let left_out = match room {
            Room::Detail => &mut st.left_out.0,
            Room::Kept | Room::Last => &mut st.left_out.1,
        };
        *left_out = left_out.saturating_add(n);
        st.behind = true;
        starts
    }

    fn push(&self, st: &mut Waiting, lines: String) {
        let bytes = st.bytes.saturating_add(lines.len());
        self.count(st, bytes);
        st.lines.push_back(lines);
        self.given.notify_one();
    }

    fn count(&self, st: &mut Waiting, bytes: usize) {
        st.bytes = bytes;
        self.unwritten.store(bytes, Ordering::Release);
    }

    /// The bytes given and not written yet. It takes no lock.
    pub fn unwritten(&self) -> usize {
        self.unwritten.load(Ordering::Acquire)
    }

    /// Waits until every line given is written, [`FINISH_BOUND`] at most: for the process's end (the
    /// module docs). Nothing waits after a call that waited in vain.
    pub fn finish(&self) {
        self.finish_within(FINISH_BOUND);
    }

    fn finish_within(&self, bound: Duration) {
        // On Windows an exit handler may run once the system ended a thread that held the lock.
        let Some(mut st) = self.waiting.try_lock_for(bound) else {
            return;
        };
        if st.gave_up || st.thread != Thread::Runs {
            return;
        }
        let some_wait = |st: &mut Waiting| st.writing || !st.lines.is_empty();
        let waited = (self.written).wait_while_for(&mut st, some_wait, bound);
        st.gave_up = waited.timed_out();
    }

    /// Starts the thread. It writes a file for a static the platform never sees, and runs none of
    /// the platform's work and no driver's.
    fn start(&'static self) -> Thread {
        #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
        let spawned = std::thread::Builder::new()
            .name("reims-vgpu.log".into())
            .spawn(|| {
                crate::core::work::thread::become_ours();
                self.serve();
            });
        match spawned {
            Ok(_) => Thread::Runs,
            Err(_) => Thread::Refused,
        }
    }

    fn serve(&self) -> ! {
        let mut st = self.waiting.lock();
        loop {
            let Some(lines) = st.lines.pop_front() else {
                self.written.notify_all();
                self.given.wait(&mut st);
                continue;
            };
            st.writing = true;
            MutexGuard::unlocked(&mut st, || (self.out)(lines.as_bytes()));
            st.writing = false;
            let left = st.bytes.saturating_sub(lines.len());
            self.count(&mut st, left);
            if st.behind && st.bytes <= DETAIL_MOST >> 1 {
                st.behind = false;
                let (detail, rest) = std::mem::take(&mut st.left_out);
                self.push(
                    &mut st,
                    super::timed(super::LineTime::now(), &left_out(detail, rest)),
                );
            }
        }
    }
}

/// The line that says how many lines were left out.
fn left_out(detail: u64, rest: u64) -> String {
    format!(
        "reims-vgpu: the log's file took its lines too slowly: {detail} debug and trace lines and \
         {rest} others were left out before this one\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file for one test: its writes stand while `shut`, and are kept.
    struct File {
        shut: Mutex<bool>,
        opened: Condvar,
        text: Mutex<String>,
    }

    impl File {
        const fn new(shut: bool) -> File {
            File {
                shut: Mutex::new(shut),
                opened: Condvar::new(),
                text: Mutex::new(String::new()),
            }
        }

        fn write(&self, bytes: &[u8]) {
            let mut shut = self.shut.lock();
            self.opened.wait_while(&mut shut, |shut| *shut);
            drop(shut);
            self.text
                .lock()
                .push_str(std::str::from_utf8(bytes).unwrap());
        }

        fn open(&self) {
            *self.shut.lock() = false;
            self.opened.notify_all();
        }

        fn text(&self) -> String {
            self.text.lock().clone()
        }
    }

    const LONG: Duration = Duration::from_secs(60);

    /// The lines are in the file in the order they were given
    #[test]
    fn lines_are_written_in_the_order_they_were_given() {
        static FILE: File = File::new(false);
        static WRITER: Writer = Writer::new(|bytes| FILE.write(bytes));
        let mut want = String::new();
        for n in 0..500 {
            let line = format!("line {n}\n");
            want.push_str(&line);
            let room = [Room::Detail, Room::Kept, Room::Last][n % 3];
            assert_eq!(
                WRITER.give(room, line),
                n == 0,
                "the first starts the thread"
            );
        }
        WRITER.finish_within(LONG);
        assert_eq!(FILE.text(), want);
        assert_eq!(WRITER.unwritten(), 0);
    }

    /// While the file takes nothing, giving waits for nothing: debug lines are left out past their
    /// room, the others past theirs, and the process's last line never. Once the file takes them,
    /// what was given is there in its order, and then one line with the counts
    #[test]
    fn a_full_queue_leaves_debug_lines_out_first_and_says_how_many() {
        static FILE: File = File::new(true);
        static WRITER: Writer = Writer::new(|bytes| FILE.write(bytes));
        const MIB: usize = 1 << 20;
        let block = |c: char| format!("{}\n", String::from(c).repeat(MIB - 1));
        for _ in 0..9 {
            WRITER.give(Room::Detail, block('d'));
        }
        for _ in 0..4 {
            WRITER.give(Room::Kept, block('k'));
        }
        WRITER.give(Room::Detail, "a debug line\n".into());
        WRITER.give(Room::Last, "the last\n".into());
        assert_eq!(WRITER.unwritten(), KEPT_MOST + 9);
        FILE.open();
        WRITER.finish_within(LONG);
        let text = FILE.text();
        let lines: Vec<&str> = text
            .lines()
            .map(super::super::untimed)
            .map(|l| if l.len() == MIB - 1 { &l[..1] } else { l })
            .collect();
        let mut want = vec!["d"; 8];
        want.extend(["k", "k", "the last"]);
        let count = left_out(2, 2);
        want.push(count.trim_end());
        assert_eq!(lines, want);
        // There is room again.
        WRITER.give(Room::Detail, "a debug line\n".into());
        WRITER.finish_within(LONG);
        assert!(FILE.text().ends_with("before this one\na debug line\n"));
    }

    /// The process's end waits for a file that takes nothing up to its bound, and once at that
    #[test]
    fn a_file_that_takes_nothing_holds_the_end_up_once() {
        static FILE: File = File::new(true);
        static WRITER: Writer = Writer::new(|bytes| FILE.write(bytes));
        WRITER.give(Room::Last, "a death\n".into());
        WRITER.finish_within(Duration::from_millis(1));
        assert!(WRITER.waiting.lock().gave_up);
        // It would stand for a minute.
        WRITER.finish_within(LONG);
        assert_eq!(FILE.text(), "");
        FILE.open();
    }
}
