//! A wait that stands, said in the log while it does ([`OpenWait`]): a line at info once a wait
//! has been open for [`SAID_AFTER`], with whose it is and what it waits for, and one with its
//! whole time once it ends. So a VM that stands still, and is then ended by force, leaves in its
//! log what it stood on. The host's summary counts a wait only at its end.
//!
//! No thread and no timer is made for it, and nothing polls. The thread that waits gives its own
//! sleep the deadline ([`OpenWait::wait`]), writes the line itself with its lock let go of, and
//! then sleeps without one. A wait no thread sleeps in, a present's, is looked at by a thread that
//! wakes meanwhile anyway ([`OpenWait::due`]). A wait's start reads the clock once; what finds
//! nothing to wait for reads none.
//!
//! **An answer owed** to the guest ([`owed`]) is such a wait too, and so is a command buffer's for
//! an event: it is given by whichever thread ends the work before it, and none sleeps for it. It
//! is kept in a table while it is owed, which the process's counts' thread looks at
//! ([`sleep_owed`], [`say_owed`]): told of a first answer, it wakes [`SAID_AFTER`] on, so however
//! many come, it wakes for them once in that time at most, and not at all while none is owed. A
//! line of one says how many others of its site are owed that long too, and names the one owed
//! longest, as its own line may be a minute old or held back. At a host's ask for the process's
//! counts, which `reims-ctl report` makes, each answer owed for [`STANDS_AFTER`] is said
//! ([`say_standing`]).
//!
//! **What is looked at beside** ([`Look`]): something that stands still with no wait of its own,
//! as the GPU does. Each look asks when to be looked at next, and [`look_by`] asks for one.
//!
//! **The rate.** A site, the kind of wait, begins at most one line every [`SAID_EVERY`], however
//! many waits of it stand. A wait held back so is not forgotten: it is looked at again as the
//! site's next line may go, so of the waits that never end one of each site is always said, and
//! the line counts those held back. A line's end is always said.

use std::collections::BTreeMap;
use std::sync::Weak;
use std::time::Duration;

use parking_lot::{Condvar, Mutex, MutexGuard};

use crate::clock::now_ns;

/// How long a wait is open before it is said.
pub const SAID_AFTER: Duration = Duration::from_secs(2);

/// How long after a site's line its next may go.
pub const SAID_EVERY: Duration = Duration::from_secs(60);

/// How long an answer is owed before a host's ask for the counts says it ([`say_standing`]).
pub const STANDS_AFTER: Duration = Duration::from_secs(60);

/// The most answers one such ask says.
const STANDING_MOST: usize = 8;

/// By site: when its last line went, and how many waits were held back since.
static SAID: Mutex<BTreeMap<&'static str, (u64, u64)>> = Mutex::new(BTreeMap::new());

/// A look this long past its time says that the wait did not stand but the host did: it slept, or
/// the device was stopped for a save. The wait is looked at again [`SAID_AFTER`] on.
const LATE: Duration = Duration::from_secs(1);

fn ns(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

/// One wait, from its first sleep or look until it drops (the module doc). Made before the lock
/// the wait holds is taken, so its end is said with the lock let go of.
#[derive(Debug)]
pub struct OpenWait {
    site: &'static str,
    /// When it began, and when it is looked at next.
    times: Option<(u64, u64)>,
    /// The line's text, once it was written.
    said: Option<String>,
    /// It was held back, and counted so.
    held_back: bool,
}

impl OpenWait {
    /// A wait of the kind `site`, which begins at its first sleep or look.
    pub const fn new(site: &'static str) -> OpenWait {
        OpenWait {
            site,
            times: None,
            said: None,
            held_back: false,
        }
    }

    /// Sleeps on `moved`, whose lock `guard` holds, until it is notified, or once until the wait
    /// is to be said: it is then, as `what` names it, with the lock let go of meanwhile. The
    /// caller looks again at what it waits for, as after any wake.
    pub fn wait<T>(
        &mut self,
        moved: &Condvar,
        guard: &mut MutexGuard<'_, T>,
        what: impl FnOnce(&T) -> String,
    ) {
        if self.sleep(moved, guard) {
            let what = what(guard);
            MutexGuard::unlocked(guard, || self.say(what));
        }
    }

    /// Sleeps on `moved` until it is notified, or once until the wait is to be looked at: whether
    /// it is to be said now ([`Self::due`]).
    pub fn sleep<T>(&mut self, moved: &Condvar, guard: &mut MutexGuard<'_, T>) -> bool {
        match self.left() {
            None => {
                moved.wait(guard);
                false
            }
            Some(left) => moved.wait_for(guard, left).timed_out() && self.due(),
        }
    }

    /// How long until it is to be looked at ([`Self::due`]); `None` once it was said.
    pub fn left(&mut self) -> Option<Duration> {
        if self.said.is_some() {
            return None;
        }
        let now = now_ns();
        let (_, next) = *(self.times).get_or_insert((now, now.saturating_add(ns(SAID_AFTER))));
        Some(Duration::from_nanos(next.saturating_sub(now)))
    }

    /// Whether it is to be said now ([`Self::say`]): it stood for [`SAID_AFTER`], was not said,
    /// and its site's line may go. Waits for nothing.
    pub fn due(&mut self) -> bool {
        if self.left() != Some(Duration::ZERO) {
            return false;
        }
        let now = now_ns();
        if let Some((_, next)) = &mut self.times
            && now.saturating_sub(*next) > ns(LATE)
        {
            *next = now.saturating_add(ns(SAID_AFTER));
            return false;
        }
        let mut said = SAID.lock();
        let Some((last, held_back)) = said.get_mut(self.site) else {
            said.insert(self.site, (now, 0));
            return true;
        };
        let next = last.saturating_add(ns(SAID_EVERY));
        if now >= next {
            *last = now;
            return true;
        }
        if !std::mem::replace(&mut self.held_back, true) {
            *held_back += 1;
        }
        if let Some((_, at)) = &mut self.times {
            *at = next;
        }
        false
    }

    /// Writes its line, once it is due: `what` says whose it is and what it waits for.
    pub fn say(&mut self, what: String) {
        self.say_beside(what, "");
    }

    /// [`Self::say`], `beside` said of the others of its site after it.
    fn say_beside(&mut self, what: String, beside: &str) {
        let others = (SAID.lock().get_mut(self.site))
            .map_or(0, |(_, held_back)| std::mem::take(held_back))
            .saturating_sub(u64::from(self.held_back));
        let others = match others {
            0 => String::new(),
            n => format!("; {n} more such wait(s) since the last such line"),
        };
        self.line(format!(
            "a wait is open for {:.1} s so far: {what}{beside}{others}",
            self.open_for().as_secs_f64()
        ));
        self.said = Some(what);
    }

    fn open_for(&self) -> Duration {
        let began = self.times.map_or(u64::MAX, |(began, _)| began);
        Duration::from_nanos(now_ns().saturating_sub(began))
    }

    fn line(&self, line: String) {
        log::info!(target: "reims_vgpu::graphics", "{line}");
        #[cfg(test)]
        LINES.lock().push((self.site, line));
    }
}

impl Drop for OpenWait {
    fn drop(&mut self) {
        if let Some(what) = self.said.take() {
            let took = self.open_for().as_secs_f64();
            self.line(format!("a wait ended after {took:.1} s: {what}"));
        }
    }
}

/// An answer owed in the table: its wait, and what names it.
type Entry = std::sync::Arc<Mutex<(OpenWait, Box<dyn Fn() -> String + Send>)>>;

/// The answers owed ([`owed`]).
struct Table {
    next: u64,
    owed: BTreeMap<u64, Entry>,
    /// When the table is to be looked at, where any of it is.
    look: Option<u64>,
}

static OWED: Mutex<Table> = Mutex::new(Table {
    next: 0,
    owed: BTreeMap::new(),
    look: None,
});

/// The table is to be looked at sooner than it was.
static SOONER: Condvar = Condvar::new();

/// An answer owed to the guest ([`owed`]), until it drops.
#[derive(Debug)]
pub struct Owed(u64);

/// The guest waits from now for an answer of the kind `site`: said in the log where it is still
/// owed [`SAID_AFTER`] on, as `what` names it, and again as it is given.
pub fn owed(site: &'static str, what: impl Fn() -> String + Send + 'static) -> Owed {
    let mut open = OpenWait::new(site);
    let look = now_ns().saturating_add(open.left().map_or(0, ns));
    let mut table = OWED.lock();
    let id = table.next;
    table.next += 1;
    let entry: Entry = std::sync::Arc::new(Mutex::new((open, Box::new(what))));
    table.owed.insert(id, entry);
    drop(table);
    look_by(look);
    Owed(id)
}

impl Drop for Owed {
    /// The answer is given: its end is said, where it was, with the table's lock let go of.
    fn drop(&mut self) {
        let entry = OWED.lock().owed.remove(&self.0);
        drop(entry);
    }
}

/// What the counts' thread looks at beside the answers owed ([`say_owed`]).
pub trait Look: Send + Sync {
    /// Looks at it now, `now` the clock's nanoseconds, holding none of this module's locks: when
    /// it is to be looked at next, `None` until its [`look_by`].
    fn look(&self, now: u64) -> Option<u64>;
}

/// What is looked at beside, while it is there.
static BESIDE: Mutex<Vec<Weak<dyn Look>>> = Mutex::new(Vec::new());

/// Looks at `beside` too from now on, while it is there, each time one is due ([`look_by`]).
pub fn look_at(beside: Weak<dyn Look>) {
    let mut all = BESIDE.lock();
    all.retain(|beside| beside.strong_count() > 0);
    all.push(beside);
}

/// Asks for a look at `at`, the clock's nanoseconds, or sooner ([`Look`]).
pub fn look_by(at: u64) {
    let mut table = OWED.lock();
    let sooner = table.look.is_none_or(|look| at < look);
    if sooner {
        table.look = Some(at);
    }
    drop(table);
    if sooner {
        SOONER.notify_all();
    }
}

/// `time` from now, for [`sleep_owed`].
pub fn after(time: Duration) -> u64 {
    now_ns().saturating_add(ns(time))
}

/// Sleeps until `until` ([`after`]), or until the answers owed are to be looked at ([`say_owed`]): whether they
/// are.
pub fn sleep_owed(until: u64) -> bool {
    let mut table = OWED.lock();
    loop {
        let now = now_ns();
        if table.look.is_some_and(|at| at <= now) {
            return true;
        }
        if until <= now {
            return false;
        }
        let next = table.look.map_or(until, |at| at.min(until));
        let _ = SOONER.wait_for(&mut table, Duration::from_nanos(next - now));
    }
}

/// What the line of the answer `of` says of the others of its site among `entries` that are owed
/// [`SAID_AFTER`] too: how many, and the one owed longest, where that is not `of` itself. With no
/// entry's lock held.
fn beside(entries: &[Entry], of: &Entry) -> String {
    let (site, own) = {
        let of = of.lock();
        (of.0.site, of.0.open_for())
    };
    let mut others = 0_usize;
    let mut longest: Option<(Duration, &Entry)> = None;
    for entry in entries
        .iter()
        .filter(|entry| !std::sync::Arc::ptr_eq(entry, of))
    {
        let entry_of = entry.lock();
        let (theirs, open_for) = (entry_of.0.site, entry_of.0.open_for());
        drop(entry_of);
        if theirs != site || open_for < SAID_AFTER {
            continue;
        }
        others += 1;
        if open_for > longest.map_or(own, |(most, _)| most) {
            longest = Some((open_for, entry));
        }
    }
    match (others, longest) {
        (0, _) => String::new(),
        (n, None) => format!("; {n} more such wait(s) are open"),
        (n, Some((most, entry))) => format!(
            "; {n} more such wait(s) are open, the longest for {:.1} s: {}",
            most.as_secs_f64(),
            entry.lock().1()
        ),
    }
}

/// Says each answer owed for [`STANDS_AFTER`] or longer, the longest first and [`STANDING_MOST`]
/// of them, whether its own line was written, held back or a minute ago: at a host's ask for the
/// process's counts, so that a report of a VM that stands says what it stands on. No lock an answer
/// is given under is held over a line.
pub fn say_standing() {
    for line in standing(STANDS_AFTER) {
        log::info!(target: "reims_vgpu::graphics", "{line}");
    }
}

/// [`say_standing`]'s lines of the answers owed for `after` or longer.
fn standing(after: Duration) -> Vec<String> {
    let entries: Vec<Entry> = OWED.lock().owed.values().cloned().collect();
    let mut stands: Vec<(Duration, Entry)> = (entries.into_iter())
        .filter_map(|entry| {
            let open_for = entry.lock().0.open_for();
            (open_for >= after).then_some((open_for, entry))
        })
        .collect();
    stands.sort_by_key(|&(open_for, _)| std::cmp::Reverse(open_for));
    let more = stands.len().saturating_sub(STANDING_MOST);
    let mut lines: Vec<String> = (stands.iter().take(STANDING_MOST))
        .map(|(open_for, entry)| {
            format!(
                "still open after {:.1} s: {}",
                open_for.as_secs_f64(),
                entry.lock().1()
            )
        })
        .collect();
    if more > 0 {
        lines.push(format!("{more} more waits are open as long"));
    }
    lines
}

/// Says each answer owed that is due, and sets when the table is looked at next. No lock an answer
/// is given under is held over a line.
pub fn say_owed() {
    let entries: Vec<Entry> = {
        let mut table = OWED.lock();
        table.look = None;
        table.owed.values().cloned().collect()
    };
    let mut next = None;
    for entry in &entries {
        let due = entry.lock().0.due();
        let beside = if due {
            beside(&entries, entry)
        } else {
            String::new()
        };
        let mut entry = entry.lock();
        let (open, what) = &mut *entry;
        if due {
            open.say_beside(what(), &beside);
        }
        if let Some(left) = open.left() {
            let at = now_ns().saturating_add(ns(left));
            next = Some(next.map_or(at, |n: u64| n.min(at)));
        }
    }
    let beside: Vec<_> = BESIDE.lock().iter().filter_map(Weak::upgrade).collect();
    let next = (beside.iter())
        .filter_map(|beside| beside.look(now_ns()))
        .chain(next)
        .min();
    let mut table = OWED.lock();
    table.look = table.look.into_iter().chain(next).min();
}

/// The lines written, each with its site.
#[cfg(test)]
static LINES: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());

/// The lines of `site` written so far (the tests).
#[cfg(test)]
pub(crate) fn lines(site: &str) -> Vec<String> {
    (LINES.lock().iter().filter(|(of, _)| *of == site))
        .map(|(_, line)| line.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    /// A thread that waits for the flag at `site`, under a name of its own.
    fn waiter(
        site: &'static str,
        name: &'static str,
    ) -> (Arc<(Mutex<bool>, Condvar)>, std::thread::JoinHandle<()>) {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let its = Arc::clone(&gate);
        let waits = move || {
            let mut open = OpenWait::new(site);
            let mut done = its.0.lock();
            while !*done {
                open.wait(&its.1, &mut done, |done| {
                    format!("{name} waits for a flag, {done} now")
                });
            }
        };
        let thread = std::thread::Builder::new().spawn(waits);
        (gate, thread.expect("a thread"))
    }

    fn end((gate, thread): (Arc<(Mutex<bool>, Condvar)>, std::thread::JoinHandle<()>)) {
        *gate.0.lock() = true;
        gate.1.notify_all();
        thread.join().expect("the waiter ends");
    }

    /// Whether `wait` comes due within 30 s, looked at as its time comes: a look the host held up
    /// for long leaves it to a later one ([`LATE`]).
    fn comes_due(wait: &mut OpenWait) -> bool {
        let deadline = now_ns() + ns(Duration::from_secs(30));
        while now_ns() < deadline {
            if wait.due() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }

    /// A wait held past [`SAID_AFTER`] is said once while it stands, with what it waits for, and
    /// once with its whole time at its end; one that ends before writes nothing. A second wait of
    /// the site within the minute is held back, and counted in the site's next line.
    #[test]
    fn a_held_wait_is_said_and_a_short_one_is_not() {
        let began = now_ns();
        let short = waiter("short", "a");
        std::thread::sleep(Duration::from_millis(100));
        end(short);
        let said = lines("short");
        assert!(
            said.is_empty() || now_ns() - began >= ns(SAID_AFTER),
            "{said:?}"
        );

        let held = waiter("held", "b");
        let deadline = now_ns() + ns(Duration::from_secs(30));
        while lines("held").is_empty() && now_ns() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let open = lines("held");
        assert_eq!(open.len(), 1, "{open:?}");
        assert!(
            open[0].ends_with("s so far: b waits for a flag, false now"),
            "{open:?}"
        );
        let second = waiter("held", "c");
        let held_back = || SAID.lock().get("held").map(|&(_, n)| n);
        let deadline = now_ns() + ns(Duration::from_secs(30));
        while held_back() == Some(0) && now_ns() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        end(second);
        assert_eq!(lines("held").len(), 1, "within the minute, held back");
        assert_eq!(held_back(), Some(1));
        end(held);
        let all = lines("held");
        assert_eq!(all.len(), 2, "{all:?}");
        assert!(all[1].starts_with("a wait ended after "), "{all:?}");
        assert!(
            all[1].ends_with("s: b waits for a flag, false now"),
            "{all:?}"
        );
    }

    /// An answer owed past [`SAID_AFTER`] is said by the thread that looks at the table, and said
    /// again once it is given; one given before is not, and with none owed the thread wakes for
    /// nothing
    #[test]
    fn an_answer_the_guest_waits_for_is_said() {
        assert!(!sleep_owed(after(Duration::ZERO)));
        let what = |context: u32| move || format!("context {context}'s release of a block");
        let short = owed("answer", what(4));
        let long = owed("answer", what(5));
        drop(short);
        let from = now_ns();
        // The table is looked at for `short` first, given though it is, which can be before `long`
        // is due.
        let until = after(Duration::from_secs(30));
        while lines("answer").is_empty() && sleep_owed(until) {
            say_owed();
        }
        assert!(now_ns() - from < ns(Duration::from_secs(10)));
        let open = lines("answer");
        assert_eq!(open.len(), 1, "{open:?}");
        assert!(open[0].ends_with("context 5's release of a block"));
        assert!(OWED.lock().look.is_none(), "said, it is looked at no more");
        drop(long);
        let all = lines("answer");
        assert_eq!(all.len(), 2, "{all:?}");
        assert!(all[1].starts_with("a wait ended after "), "{all:?}");
        assert!(!sleep_owed(after(Duration::ZERO)) && OWED.lock().owed.is_empty());
    }

    /// The line of an answer owed says how many others of its site are owed that long too, and
    /// names the longest; and a host's ask says each one owed for long enough, the longest first
    #[test]
    fn an_answer_s_line_counts_the_others_and_names_the_longest() {
        let what = |of: &'static str| move || format!("the create of kernel {of}");
        let ago = |entry: &Owed, s: u64| {
            let entry = OWED.lock().owed.get(&entry.0).cloned().expect("owed");
            entry.lock().0.times.as_mut().expect("begun").0 -= ns(Duration::from_secs(s));
        };
        // The clock starts at the host's boot.
        let up = Duration::from_secs(120);
        std::thread::sleep(up.saturating_sub(Duration::from_nanos(now_ns())));
        let [a, b, c, new] = ["a", "b", "c", "new"].map(|of| owed("counted", what(of)));
        let other = owed("another site", what("elsewhere"));
        for (owed, s) in [(&a, 90), (&b, 100), (&c, 3), (&other, 110)] {
            ago(owed, s);
        }
        let entries: Vec<Entry> = OWED.lock().owed.values().cloned().collect();
        let entry = |of: &Owed| OWED.lock().owed.get(&of.0).cloned().expect("owed");
        let said = beside(&entries, &entry(&c));
        assert!(
            said.starts_with("; 2 more such wait(s) are open, the longest for 10")
                && said.ends_with(" s: the create of kernel b"),
            "{said}"
        );
        assert_eq!(
            beside(&entries, &entry(&b)),
            "; 2 more such wait(s) are open"
        );
        drop((a, c));
        let entries = [entry(&b), entry(&new)];
        assert_eq!(
            beside(&entries, &entries[0]),
            "",
            "the new one is no wait yet"
        );

        let ours = |lines: Vec<String>| -> Vec<String> {
            (lines.into_iter())
                .filter(|line| line.contains("the create of kernel "))
                .collect()
        };
        let lines = ours(standing(STANDS_AFTER));
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].starts_with("still open after 11"), "{lines:?}");
        assert!(lines[0].ends_with("kernel elsewhere"), "{lines:?}");
        assert!(lines[1].ends_with("kernel b"), "{lines:?}");
        drop((b, other, new));
        assert!(ours(standing(Duration::ZERO)).is_empty());
    }

    /// A wait looked at long past its time, as after the host slept, is not said for it, only
    /// where it still stands [`SAID_AFTER`] on.
    #[test]
    fn a_sleep_of_the_host_is_no_wait() {
        let mut wait = OpenWait::new("slept");
        let ago = |s| now_ns().saturating_sub(ns(Duration::from_secs(s)));
        wait.times = Some((ago(3600), ago(3598)));
        let from = now_ns();
        assert!(!wait.due());
        let left = wait.left().expect("not said");
        assert!(left <= SAID_AFTER, "{left:?}");
        // Looked at again [`SAID_AFTER`] from the look, however long the host took between the two.
        let at = now_ns() + ns(left);
        assert!(at >= from + ns(SAID_AFTER), "{left:?}");
        assert!(comes_due(&mut wait));
    }

    /// A wait held back is due as its site's next line may go, and that line counts the others.
    #[test]
    fn a_wait_held_back_is_said_later() {
        // The clock starts at the host's boot, and the site's last line went 50 s ago.
        let up = Duration::from_secs(60);
        std::thread::sleep(up.saturating_sub(Duration::from_nanos(now_ns())));
        let ago = |s| now_ns().saturating_sub(ns(Duration::from_secs(s)));
        SAID.lock().insert("later", (ago(50), 0));
        let mut waits = [OpenWait::new("later"), OpenWait::new("later")];
        for wait in &mut waits {
            // A look the host held up past [`LATE`] holds nothing back, and is made again.
            let held_back = (0..100).any(|_| {
                wait.times = Some((ago(3), now_ns()));
                assert!(!wait.due());
                wait.held_back
            });
            assert!(held_back);
            let left = wait.left().expect("not said yet");
            assert!(left <= Duration::from_secs(10), "{left:?}");
        }
        // Nine seconds on.
        let on = ns(Duration::from_secs(9));
        SAID.lock().get_mut("later").expect("the site's line").0 -= on;
        for wait in &mut waits {
            wait.times.as_mut().expect("begun").1 -= on;
        }
        assert!(comes_due(&mut waits[0]));
        waits[0].say("d waits".to_owned());
        assert!(!waits[1].due(), "another minute");
        let lines = lines("later");
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].ends_with("d waits; 1 more such wait(s) since the last such line"),
            "{lines:?}"
        );
    }
}
