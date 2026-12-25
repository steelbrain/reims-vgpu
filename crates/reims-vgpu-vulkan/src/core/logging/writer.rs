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
//!   no longer. From the end's begin on ([`Writer::end`]) a line's own wait for the queue's lock is
//!   bounded so too, and past it the line goes to the file from the thread that gives it. On
//!   Windows a fault's handler waits up to a tenth of a second for the lines before it
//!   ([`super::settle_in_a_fault`]).
//! - **Where the system ended the other threads first** (`crate::os::threads_ended`), nothing
//!   waits. Windows runs a DLL's exit handlers then, and no thread is left to write the queue or to
//!   let go of a lock: a test's process stood at its exit for good, waiting for the queue's, which
//!   the writer, woken for the last line, was ended with. The thread that is left writes what waits
//!   itself, then its own lines, and takes no lock that is not free: the lines not written yet are a
//!   list it can read whatever the others were ended in the middle of (`Writer::first`). A line the
//!   writer was in the middle of may be there twice.
//! - **What can be lost** is what waits in the queue, where the process ends in no way of the
//!   library's: a signal's death (a `SIGSEGV`, a `SIGKILL`), an `abort` of QEMU's or a driver's own,
//!   an `_exit` without the quiesce, and on Windows a program's `ExitProcess`, which runs no exit
//!   handler of the program's. While the file takes its lines that is the last fraction of a
//!   millisecond, and at most [`KEPT_MOST`]. A lost device's report does not wait to be lost: the
//!   thread that gives it waits until it is written ([`Writer::settle`]).
//! - **Where the thread cannot be made**, each line is written by the thread that gives it.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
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

/// Whole lines, written in one write, on the list of those not written yet ([`Writer::first`]).
struct Block {
    lines: String,
    /// The block given after it, once there is one.
    next: OnceLock<Arc<Block>>,
}

/// What the queue's lock guards. The lines themselves are [`Writer::first`]'s.
struct Waiting {
    /// The last block of the list; none where every line given is written.
    last: Option<Arc<Block>>,
    /// The bytes of the list's lines.
    bytes: usize,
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
    /// The oldest block not written yet, each block's `next` leading to the one after it: the list
    /// the thread writes, changed under the queue's lock alone. A block joins it whole, and leaves
    /// it once it is written. It is kept twice, each under a lock of its own that is taken for one
    /// store, the first copy's before the second's: whoever finds the other threads ended finds one
    /// of the two free, and through it every line given and not written, whatever each thread was
    /// ended in the middle of.
    first: [Mutex<Option<Arc<Block>>>; 2],
    /// A line was given to a queue whose thread may sleep.
    given: Condvar,
    /// Every line given is written.
    written: Condvar,
    /// `Waiting::bytes`, for a reader that may take no lock.
    unwritten: AtomicUsize,
    /// The process's end began ([`Writer::end`]).
    ending: AtomicBool,
    /// The end waited for the lock in vain.
    no_lock: AtomicBool,
    out: fn(&[u8]),
    /// Whether the system ended every other thread (`crate::os::threads_ended`).
    alone: fn() -> bool,
}

impl Writer {
    pub const fn new(out: fn(&[u8]), alone: fn() -> bool) -> Writer {
        Writer {
            waiting: Mutex::new(Waiting {
                last: None,
                bytes: 0,
                thread: Thread::NotYet,
                behind: false,
                left_out: (0, 0),
                gave_up: false,
            }),
            first: [const { Mutex::new(None) }; 2],
            given: Condvar::new(),
            written: Condvar::new(),
            unwritten: AtomicUsize::new(0),
            ending: AtomicBool::new(false),
            no_lock: AtomicBool::new(false),
            out,
            alone,
        }
    }

    /// Gives `lines`, whole lines written in one write, to the writer, or leaves them out where the
    /// queue has no room for them (the module docs). Answers whether this call started the thread.
    pub fn give(&'static self, room: Room, lines: String) -> bool {
        if (self.alone)() {
            self.write_what_waits();
            (self.out)(lines.as_bytes());
            return false;
        }
        if room == Room::Last {
            self.end();
        }
        let Some(mut st) = self.lock() else {
            (self.out)(lines.as_bytes());
            return false;
        };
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
            // With the lock let go of, or the thread it wakes only waits for it.
            drop(st);
            self.given.notify_one();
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

    /// The queue's lock: once the end began, waited for as the end waits, and `None` past it.
    fn lock(&self) -> Option<MutexGuard<'_, Waiting>> {
        if self.ending.load(Ordering::SeqCst) {
            self.lock_within(FINISH_BOUND)
        } else {
            Some(self.waiting.lock())
        }
    }

    /// The queue's lock within `bound`, or at once where an earlier call waited in vain.
    fn lock_within(&self, bound: Duration) -> Option<MutexGuard<'_, Waiting>> {
        if self.no_lock.load(Ordering::SeqCst) {
            return self.waiting.try_lock();
        }
        let st = self.waiting.try_lock_for(bound);
        if st.is_none() {
            self.no_lock.store(true, Ordering::SeqCst);
        }
        st
    }

    /// Adds `lines` to the list's end.
    fn push(&self, st: &mut Waiting, lines: String) {
        let bytes = st.bytes.saturating_add(lines.len());
        self.count(st, bytes);
        let block = Arc::new(Block {
            lines,
            next: OnceLock::new(),
        });
        match st.last.replace(Arc::clone(&block)) {
            // Set once: a block is the last until its next is set.
            Some(last) => drop(last.next.set(block)),
            None => self.set_first(Some(&block)),
        }
    }

    /// Has the list begin at `block`.
    fn set_first(&self, block: Option<&Arc<Block>>) {
        for first in &self.first {
            *first.lock() = block.map(Arc::clone);
        }
    }

    /// Writes every line not written yet from this thread, the only one left (the module docs), and
    /// how many were left out.
    fn write_what_waits(&self) {
        let first = (self.first.iter()).find_map(|first| first.try_lock());
        let mut at = first.and_then(|mut first| first.take());
        while let Some(block) = at {
            (self.out)(block.lines.as_bytes());
            at = block.next.get().map(Arc::clone);
        }
        self.unwritten.store(0, Ordering::Release);
        if let Some(st) = self.waiting.try_lock() {
            // Never let go of: that may wake a thread that waited for it, under a lock of the lock's
            // own which an ended thread may hold. A later call then finds it taken, and the list is
            // empty.
            let st = MutexGuard::leak(st);
            if st.left_out != (0, 0) {
                (self.out)(left_out_now(&mut st.left_out).as_bytes());
            }
        }
    }

    fn count(&self, st: &mut Waiting, bytes: usize) {
        st.bytes = bytes;
        self.unwritten.store(bytes, Ordering::Release);
    }

    /// The bytes given and not written yet. It takes no lock.
    pub fn unwritten(&self) -> usize {
        self.unwritten.load(Ordering::Acquire)
    }

    /// The process's end began: from here on no line waits for the queue's lock for longer than
    /// [`FINISH_BOUND`], and once one did in vain none does again.
    pub fn end(&self) {
        self.ending.store(true, Ordering::SeqCst);
    }

    /// Waits until every line given is written, [`FINISH_BOUND`] at most: for the process's end (the
    /// module docs), which it begins ([`Writer::end`]). Nothing waits after a call that waited in
    /// vain.
    pub fn finish(&self) {
        self.finish_within(FINISH_BOUND);
    }

    fn finish_within(&self, bound: Duration) {
        self.end();
        if let Some(mut st) = self.wait_within(bound) {
            st.gave_up = true;
        }
    }

    /// Waits until every line given is written, [`FINISH_BOUND`] at most, in a process that goes on:
    /// for lines no end of the process may lose, whatever it does next.
    pub fn settle(&self) {
        drop(self.wait_within(FINISH_BOUND));
    }

    /// Waits until every line given is written, `bound` at most, and not where a [`Writer::finish`]
    /// waited in vain before: the lock, where the lines still wait then.
    fn wait_within(&self, bound: Duration) -> Option<MutexGuard<'_, Waiting>> {
        if (self.alone)() {
            self.write_what_waits();
            return None;
        }
        let mut st = self.lock_within(bound)?;
        if st.gave_up || st.thread != Thread::Runs {
            return None;
        }
        let waited = (self.written).wait_while_for(&mut st, |st| st.last.is_some(), bound);
        waited.timed_out().then_some(st)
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

    /// Has a thread take the lock, give `lines` under it and keep it for good.
    #[cfg(test)]
    pub fn keep_the_lock(&'static self, lines: String) {
        let (has, had) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("keeps the lock".into())
            .spawn(move || {
                let mut st = self.waiting.lock();
                self.push(&mut st, lines);
                has.send(()).unwrap();
                loop {
                    std::thread::park();
                }
            })
            .unwrap();
        had.recv().unwrap();
    }

    fn serve(&self) -> ! {
        let mut st = self.waiting.lock();
        loop {
            let first = self.first.iter().find_map(|first| first.lock().clone());
            let Some(block) = first else {
                self.written.notify_all();
                self.given.wait(&mut st);
                continue;
            };
            MutexGuard::unlocked(&mut st, || (self.out)(block.lines.as_bytes()));
            let left = st.bytes.saturating_sub(block.lines.len());
            self.count(&mut st, left);
            let next = block.next.get();
            if next.is_none() {
                st.last = None;
            }
            self.set_first(next);
            if st.behind && st.bytes <= DETAIL_MOST >> 1 {
                st.behind = false;
                let line = left_out_now(&mut st.left_out);
                self.push(&mut st, line);
            }
        }
    }
}

/// The line that says how many lines were left out, with its time, for `counts`, which begin anew.
fn left_out_now(counts: &mut (u64, u64)) -> String {
    let (detail, rest) = std::mem::take(counts);
    super::timed(super::LineTime::now(), &left_out(detail, rest))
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
        static WRITER: Writer = Writer::new(|bytes| FILE.write(bytes), || false);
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
        static WRITER: Writer = Writer::new(|bytes| FILE.write(bytes), || false);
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
        static WRITER: Writer = Writer::new(|bytes| FILE.write(bytes), || false);
        WRITER.give(Room::Last, "a death\n".into());
        WRITER.finish_within(Duration::from_millis(1));
        assert!(WRITER.waiting.lock().gave_up);
        // It would stand for a minute.
        WRITER.finish_within(LONG);
        assert_eq!(FILE.text(), "");
        FILE.open();
    }

    /// A thread that takes the queue's lock and never lets go of it holds the process's end up to
    /// its bound, and once at that; the end's own lines are written all the same
    #[test]
    fn a_lock_never_let_go_of_holds_the_end_up_once() {
        static FILE: File = File::new(false);
        static WRITER: Writer = Writer::new(|bytes| FILE.write(bytes), || false);
        WRITER.give(Room::Kept, "a line\n".into());
        WRITER.settle();
        WRITER.keep_the_lock("a line the lock's holder gave\n".into());
        WRITER.finish_within(Duration::from_millis(1));
        assert!(WRITER.no_lock.load(Ordering::SeqCst));
        WRITER.give(Room::Kept, "the counts\n".into());
        WRITER.give(Room::Last, "a death\n".into());
        // It would stand for a minute.
        WRITER.finish_within(LONG);
        assert_eq!(FILE.text(), "a line\nthe counts\na death\n");
    }

    /// Once the system ended the other threads, the one that is left writes every line not written
    /// yet and its own, in their order and with the count of those left out, though one of the
    /// threads held the lock and the writer was in the middle of a line, and waits for nothing
    #[test]
    fn the_only_thread_left_writes_what_waits_without_a_lock() {
        static ENDED: AtomicBool = AtomicBool::new(false);
        static STANDING: AtomicUsize = AtomicUsize::new(0);
        // The threads' writes stand for good, and the last thread's are kept.
        static STANDS: File = File::new(true);
        static KEPT: File = File::new(false);
        static LEFT_OUT: File = File::new(false);
        fn write(to: &File, bytes: &[u8]) {
            if !ENDED.load(Ordering::SeqCst) {
                STANDING.fetch_add(1, Ordering::SeqCst);
                STANDS.write(bytes);
            }
            to.write(bytes);
        }
        static HELD: Writer =
            Writer::new(|bytes| write(&KEPT, bytes), || ENDED.load(Ordering::SeqCst));
        static FULL: Writer = Writer::new(
            |bytes| write(&LEFT_OUT, bytes),
            || ENDED.load(Ordering::SeqCst),
        );
        let stand = |n| {
            while STANDING.load(Ordering::SeqCst) < n {
                std::thread::yield_now();
            }
        };
        HELD.give(Room::Kept, "the line being written\n".into());
        // Before the lock goes for good: the writer takes its line under it.
        stand(1);
        HELD.give(Room::Detail, "a debug line\n".into());
        HELD.keep_the_lock("a line given under the lock\n".into());
        FULL.give(Room::Kept, "a line\n".into());
        FULL.give(Room::Detail, "\n".repeat(DETAIL_MOST));
        stand(2);
        ENDED.store(true, Ordering::SeqCst);
        HELD.give(Room::Kept, "the counts\n".into());
        HELD.finish_within(LONG);
        HELD.give(Room::Last, "a death\n".into());
        assert_eq!(
            KEPT.text(),
            "the line being written\na debug line\na line given under the lock\nthe counts\n\
             a death\n"
        );
        assert_eq!(HELD.unwritten(), 0);
        FULL.finish_within(LONG);
        let text = LEFT_OUT.text();
        let lines: Vec<&str> = text.lines().map(super::super::untimed).collect();
        let count = left_out(DETAIL_MOST as u64, 0);
        assert_eq!(lines, ["a line", count.trim_end()]);
    }
}
