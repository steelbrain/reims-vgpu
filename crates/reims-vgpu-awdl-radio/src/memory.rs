//! What the service has found out about each card, which it keeps from one run to the next in a
//! small text file. No driver says whether its card can carry the link, so the service tries each card
//! (`crate::trial`) and goes by what it finds. A good try says nothing of the link beside a connection
//! of the computer's: for that its driver has to be a shown one ([`crate::shown`]).
//!
//! A card that stopped, or with which the whole computer went down, is left alone from then on: after
//! one time, on every kernel, and for as long as the file is there, which goes with the service. So is
//! one that cost the computer its connection, but where its driver was shown to keep that: then the
//! lost connections count for an hour ([`Memory::breaks`]). To find out whether another kernel does
//! better would cost the connection again. An earlier version tried such a card once more, and again on
//! every new kernel, and its file is read the same way: one "lost" in it is enough.
//!
//! What cost nothing takes two tries in a row to be a verdict. A driver's refusal holds for the
//! kernel's release it was found on, and a card that doesn't say what became of its frames, held the try
//! up for too long, or was started again during it, is left alone until the computer starts again: that
//! says nothing about the next start's.

/// The most cards kept: the oldest is forgotten then.
const MOST: usize = 16;
/// How many bad findings in a row are a verdict, where they cost nothing.
const VERDICT: u8 = 2;
/// How long a connection that was lost right after the link came beside it counts, in seconds.
const FORGOTTEN: u64 = 3600;

/// What a try of a card came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// It took the link and its frames, and went on working.
    Can,
    /// The same beside a connection of the computer's, for which the card was asked for no search after
    /// it, so that is less than [`Found::Can`]. It counts as that until the computer has no connection.
    Beside,
    /// Its driver, or the kernel, refused the link.
    Cannot,
    /// The host's connection, or its whole interface, was gone after it, or the card crashed.
    Lost,
    /// The card never said what became of a frame, or the link ended by itself.
    Silent,
    /// The card has another number: its driver started it again from nothing, or its user plugged it in
    /// again.
    Anew,
    /// The card stopped working.
    Hung,
}

/// The words of the file, of which the first for a finding is written. An earlier version wrote
/// "can" for a card it had tried beside a connection, which kept that, and gave it the link beside
/// one from then on. No join was tried so, and the word says no more now than "alone". A card that
/// was "silent" may have been asked on a channel where the rules let it send nothing, so that word
/// of an earlier version's says nothing, and its line is left out.
const WORDS: [(&str, Option<Found>); 9] = [
    ("untried", None),
    ("alone", Some(Found::Can)),
    ("beside", Some(Found::Beside)),
    ("can", Some(Found::Can)),
    ("cannot", Some(Found::Cannot)),
    ("lost", Some(Found::Lost)),
    ("mute", Some(Found::Silent)),
    ("anew", Some(Found::Anew)),
    ("hung", Some(Found::Hung)),
];
/// The word where a try is going on, where one is due before the card gets the link again, and where
/// neither is so.
const TRYING: [&str; 3] = ["trying", "due", "-"];

#[derive(Clone)]
struct Line {
    card: String,
    /// What was found last.
    found: Option<Found>,
    /// How many bad findings there were in a row.
    bad: u8,
    /// Whether a try is going on. It is still there where the whole computer stopped during it.
    trying: bool,
    /// Whether a good card is to be tried again before it gets the link: that ended by a fault, and
    /// nobody knows whose. A computer that starts again meanwhile says nothing about the card.
    due: bool,
    /// The kernel's release all this holds for.
    release: String,
    /// The computer's start it was found in, or in which the try began.
    start: String,
    /// When the computer lost its connection right after the link came beside it.
    breaks: Breaks,
}

/// Some moments of one start of the computer.
#[derive(Clone, Default)]
struct Breaks {
    start: String,
    /// The seconds since then, the time asleep among them.
    at: Vec<u64>,
}

impl Breaks {
    /// The ones in a field of the file, `start` and each moment with a colon between. None from another
    /// start than this one, by which nobody knows how long ago they were.
    fn read(field: &str, start: &str) -> Option<Breaks> {
        let (began, at) = field.split_once(':')?;
        let at: Result<Vec<u64>, _> = at.split(':').map(str::parse).collect();
        (began == start).then_some(Breaks {
            start: began.into(),
            at: at.ok()?,
        })
    }

    /// The field with its tab, nothing where there are none.
    fn text(&self) -> String {
        if self.at.is_empty() {
            return String::new();
        }
        let at: String = self.at.iter().map(|at| format!(":{at}")).collect();
        format!("\t{}{at}", self.start)
    }

    /// Whether the moment `at` counts still, `now` in the same start.
    fn counts(at: u64, now: u64) -> bool {
        now.saturating_sub(at) < FORGOTTEN
    }
}

/// What is known of the cards.
#[derive(Default)]
pub struct Memory(Vec<Line>);

/// Without the two marks of the file's own, which no name of a card's has.
fn clean(text: &str) -> String {
    text.replace(['\t', '\n'], " ")
}

impl Memory {
    /// The one in a file's text, at the computer's `start` now. A line it can't read is left out.
    ///
    /// A try that was going on ended with the service. Where the computer stopped with it, that may
    /// have been the card's doing, and counts as such.
    pub fn read(text: &str, start: &str) -> Memory {
        let lines = text.lines().filter_map(|line| {
            let mut fields = line.split('\t');
            let mut next = || fields.next();
            let (card, word, bad, trying) = (next()?, next()?, next()?, next()?);
            let (release, began) = (next()?, next()?);
            let (_, found) = WORDS.iter().find(|(w, _)| *w == word)?;
            let mut line = Line {
                card: card.into(),
                found: *found,
                bad: bad.parse().ok()?,
                trying: trying == TRYING[0],
                // A try of a good card was due, and is until it comes to something.
                due: TRYING[..2].contains(&trying),
                release: release.into(),
                start: began.into(),
                breaks: next()
                    .and_then(|field| Breaks::read(field, start))
                    .unwrap_or_default(),
            };
            if line.trying && line.start != start {
                (line.found, line.bad) = (Some(Found::Hung), line.bad.saturating_add(1));
                line.trying = false;
            } else if line.trying {
                line.let_be();
            }
            Some(line)
        });
        Memory(lines.take(MOST).collect())
    }

    /// The file's text.
    pub fn text(&self) -> String {
        let line = |l: &Line| {
            let word = WORDS.iter().find(|(_, found)| *found == l.found);
            let word = word.map_or("", |(word, _)| word);
            let trying = match l.trying {
                true => TRYING[0],
                false if l.due => TRYING[1],
                false => TRYING[2],
            };
            let (bad, release, start) = (l.bad, &l.release, &l.start);
            let breaks = l.breaks.text();
            format!(
                "{}\t{word}\t{bad}\t{trying}\t{release}\t{start}{breaks}\n",
                l.card
            )
        };
        self.0.iter().map(line).collect()
    }

    /// Takes out the line of `card`, or a new one, empty where it was of another release and says
    /// nothing of this one.
    fn take(&mut self, card: &str, release: &str) -> Line {
        let (card, release) = (clean(card), clean(release));
        let at = self.0.iter().position(|l| l.card == card);
        let line = at.map(|at| self.0.remove(at));
        line.filter(|l| l.release == release || l.found.is_some_and(Found::is_for_good))
            .unwrap_or_else(|| Line {
                card,
                found: None,
                bad: 0,
                trying: false,
                due: false,
                release,
                start: String::new(),
                breaks: Breaks::default(),
            })
    }

    fn put(&mut self, line: Line) {
        if self.0.len() >= MOST {
            self.0.remove(0);
        }
        self.0.push(line);
    }

    /// Notes that a try of `card` begins, with the kernel's `release` and the computer's `start`
    /// now.
    pub fn begins(&mut self, card: &str, release: &str, start: &str) {
        let line = self.take(card, release);
        self.put(Line {
            trying: true,
            start: clean(start),
            ..line
        });
    }

    /// Notes that a try of `card` is due before it gets the link again, where it was found good.
    /// Whether that is news.
    pub fn is_due(&mut self, card: &str) -> bool {
        let card = clean(card);
        let good = |l: &&mut Line| {
            l.card == card && matches!(l.found, Some(Found::Can | Found::Beside)) && !l.due
        };
        let line = self.0.iter_mut().find(good);
        line.map(|line| line.due = true).is_some()
    }

    /// Notes that the try of `card` came to nothing, neither good nor bad.
    pub fn let_be(&mut self, card: &str) {
        let card = clean(card);
        if let Some(line) = self.0.iter_mut().find(|l| l.card == card && l.trying) {
            line.let_be();
        }
    }

    /// Notes what was found of `card`. What holds for good stays, whatever a try found meanwhile.
    pub fn note(&mut self, card: &str, found: Found, release: &str, start: &str) {
        let line = self.take(card, release);
        if line.found.is_some_and(Found::is_for_good) && !found.is_for_good() {
            self.put(Line {
                trying: false,
                ..line
            });
            return;
        }
        let release = clean(release);
        // One finding for this start and one for this kernel are not two in a row.
        let silent = |found| matches!(found, Some(Found::Silent | Found::Anew));
        let bad = match found {
            Found::Can | Found::Beside => 0,
            _ if silent(Some(found)) != silent(line.found) => 1,
            _ => line.bad.saturating_add(1),
        };
        self.put(Line {
            found: Some(found),
            bad,
            trying: false,
            due: false,
            release,
            start: clean(start),
            ..line
        });
    }

    /// Notes that the computer lost its connection right after the link of `card` came beside it, `now`
    /// seconds after its `start`. How often that was so in the last hour.
    pub fn breaks(&mut self, card: &str, release: &str, start: &str, now: u64) -> usize {
        let mut line = self.take(card, release);
        let mut breaks = std::mem::take(&mut line.breaks);
        breaks.at.retain(|at| Breaks::counts(*at, now));
        if breaks.start != clean(start) {
            breaks = Breaks {
                start: clean(start),
                at: Vec::new(),
            };
        }
        breaks.at.push(now);
        let all = breaks.at.len();
        self.put(Line { breaks, ..line });
        all
    }

    /// How often the computer lost its connection so in the last hour, `now` seconds after its start.
    pub fn broke(&self, card: &str, now: u64) -> usize {
        let line = self.0.iter().find(|l| l.card == card);
        let at = line.into_iter().flat_map(|l| &l.breaks.at);
        at.filter(|at| Breaks::counts(**at, now)).count()
    }

    /// Whether `card` was found good beside a connection alone.
    pub fn is_by_half(&self, card: &str) -> bool {
        let its = |l: &Line| l.card == card && l.found == Some(Found::Beside);
        self.0.iter().any(its)
    }

    /// What holds for `card`, None for one that is to be tried.
    pub fn of(&self, card: &str, release: &str, start: &str) -> Option<Found> {
        let line = self.0.iter().find(|l| l.card == card)?;
        let same = line.release == release;
        let found = line.found?;
        let holds = match found {
            Found::Lost | Found::Hung => true,
            Found::Can | Found::Beside => same && !line.due,
            Found::Silent | Found::Anew => same && line.start == start && line.bad >= VERDICT,
            Found::Cannot => same && line.bad >= VERDICT,
        };
        let found = match found {
            Found::Beside => Found::Can,
            found => found,
        };
        holds.then_some(found)
    }
}

impl Found {
    /// Whether the card is left alone from then on, whatever the kernel.
    pub fn is_for_good(self) -> bool {
        matches!(self, Found::Lost | Found::Hung)
    }
}

impl Line {
    /// The try is over, and what it was in is no start that a finding was made in.
    fn let_be(&mut self) {
        self.trying = false;
        self.start.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Found::*;

    /// What happens to a card, each on a release and in a start of the computer.
    enum Then {
        Begins,
        LetBe,
        Finds(Found),
        Due,
    }
    use Then::*;

    /// What holds after all that, on release 7.3 in the start called `today`. The service ends
    /// after each.
    fn after(events: &[(Then, &str, &str)]) -> Option<Found> {
        let mut text = String::new();
        for (then, release, start) in events {
            let mut m = Memory::read(&text, start);
            match then {
                Begins => m.begins("a card", release, start),
                LetBe => m.let_be("a card"),
                Finds(found) => m.note("a card", *found, release, start),
                Due => drop(m.is_due("a card")),
            }
            text = m.text();
        }
        Memory::read(&text, "today").of("a card", "7.3", "today")
    }

    #[test]
    fn a_good_card_stays_good_until_the_kernel_is_another() {
        assert_eq!(after(&[]), None);
        assert_eq!(after(&[(Finds(Can), "7.3", "before")]), Some(Can));
        assert_eq!(after(&[(Finds(Can), "7.2", "today")]), None);
    }

    #[test]
    fn a_card_found_good_beside_a_connection_is_good_and_to_be_tried_without_one() {
        let found = (Finds(Beside), "7.3", "before");
        assert_eq!(after(&[found]), Some(Can));
        assert_eq!(after(&[(Finds(Beside), "7.2", "today")]), None);
        assert_eq!(
            after(&[(Finds(Beside), "7.3", "today"), (Due, "7.3", "today")]),
            None
        );
        let mut m = Memory::default();
        assert!(!m.is_by_half("a card"));
        for (found, half) in [(Beside, true), (Can, false), (Beside, true), (Lost, false)] {
            m.note("a card", found, "7.3", "today");
            m = Memory::read(&m.text(), "today");
            assert_eq!(m.is_by_half("a card"), half, "{found:?}");
        }
    }

    /// The mark is kept as the service ends, or the computer. That is no finding.
    #[test]
    fn a_good_card_that_a_try_is_due_for_gets_no_link_before_that() {
        let due = || vec![(Finds(Can), "7.3", "before"), (Due, "7.3", "before")];
        let then = |more: Vec<(Then, &'static str, &'static str)>| {
            let mut all = due();
            all.extend(more);
            after(&all)
        };
        assert_eq!(then(vec![]), None);
        // One that came to nothing, or that the service's end cut off, leaves it due.
        let begins = || (Begins, "7.3", "today");
        assert_eq!(then(vec![begins(), (LetBe, "7.3", "today")]), None);
        assert_eq!(then(vec![begins()]), None);
        assert_eq!(then(vec![(Begins, "7.3", "before")]), Some(Hung));
        for found in [Can, Lost, Hung] {
            assert_eq!(
                then(vec![begins(), (Finds(found), "7.3", "today")]),
                Some(found)
            );
        }
        for bad in [Lost, Hung] {
            let of = [(Finds(bad), "7.3", "today"), (Due, "7.3", "today")];
            assert_eq!(after(&of), Some(bad), "that holds");
        }
        let mut m = Memory::default();
        assert!(!m.is_due("a card"), "it is to be tried anyway");
        m.note("a card", Can, "7.3", "today");
        assert!(m.is_due("a card") && !m.is_due("a card"));
    }

    #[test]
    fn one_lost_connection_ends_all_tries_on_every_kernel() {
        for bad in [Lost, Hung] {
            assert_eq!(after(&[(Finds(bad), "7.3", "today")]), Some(bad));
            assert_eq!(after(&[(Finds(bad), "7.2", "long ago")]), Some(bad));
            // A try that something had begun all the same, and that came to nothing.
            let begun = [
                (Finds(bad), "7.2", "long ago"),
                (Begins, "7.3", "today"),
                (LetBe, "7.3", "today"),
            ];
            assert_eq!(after(&begun), Some(bad));
            // Nor one that found something else than was found meanwhile.
            for found in [Can, Cannot, Silent, Anew] {
                let meanwhile = [
                    (Begins, "7.3", "today"),
                    (Finds(bad), "7.3", "today"),
                    (Finds(found), "7.3", "today"),
                ];
                assert_eq!(after(&meanwhile), Some(bad), "{found:?}");
            }
        }
    }

    #[test]
    fn a_loss_that_an_earlier_version_kept_holds_on_a_new_kernel() {
        for text in [
            "a card\tlost\t1\t-\t7.2\tbefore\n",
            "a card\tlost\t2\t-\t7.2\tbefore\n",
            "a card\thung\t1\t-\t7.2\tbefore\n",
        ] {
            let m = Memory::read(text, "today");
            let found = m.of("a card", "7.3", "today").unwrap();
            assert!(found.is_for_good(), "{text}");
        }
        // And what it found to be good on this one, by either word.
        for word in ["can", "alone"] {
            let m = Memory::read(&format!("a card\t{word}\t0\t-\t7.3\tbefore\n"), "today");
            assert_eq!(m.of("a card", "7.3", "today"), Some(Can));
            assert_eq!(m.text(), "a card\talone\t0\t-\t7.3\tbefore\n");
        }
    }

    #[test]
    fn one_refusal_is_no_verdict_and_two_in_a_row_are_one_for_this_kernel() {
        let one = || (Finds(Cannot), "7.3", "today");
        assert_eq!(after(&[one()]), None);
        assert_eq!(after(&[one(), one()]), Some(Cannot));
        assert_eq!(after(&[one(), (Finds(Can), "7.3", "today"), one()]), None);
        let old = || (Finds(Cannot), "7.2", "today");
        assert_eq!(after(&[old(), old()]), None, "another driver");
        assert_eq!(after(&[old(), one()]), None);
    }

    #[test]
    fn a_card_that_does_not_say_what_became_of_its_frames_is_left_alone_after_two_tries() {
        let silent = |start| (Finds(Silent), "7.3", start);
        assert_eq!(after(&[silent("today")]), None);
        assert_eq!(after(&[silent("today"), silent("today")]), Some(Silent));
        assert_eq!(after(&[silent("before"), silent("before")]), None);
        let still = [silent("before"), silent("before"), silent("today")];
        assert_eq!(after(&still), Some(Silent), "nor is it any better since");
        // It and a finding that holds for longer don't add up.
        let refused = || (Finds(Cannot), "7.3", "today");
        assert_eq!(after(&[silent("today"), refused()]), None);
        assert_eq!(after(&[refused(), silent("today")]), None);
        let then = [silent("today"), refused(), refused()];
        assert_eq!(after(&then), Some(Cannot));
        // But with one that was started again.
        let anew = |start| (Finds(Anew), "7.3", start);
        assert_eq!(after(&[anew("today")]), None);
        assert_eq!(after(&[silent("today"), anew("today")]), Some(Anew));
        assert_eq!(after(&[anew("today"), anew("today")]), Some(Anew));
        assert_eq!(after(&[anew("before"), anew("before")]), None);
    }

    /// The service ends half a minute after its last guest, and none of that is to be forgotten then.
    #[test]
    fn connections_that_were_lost_count_for_an_hour_whatever_the_service_did_meanwhile() {
        let again = |m: &Memory, start: &str| Memory::read(&m.text(), start);
        let mut m = Memory::default();
        m.note("a card", Can, "7.3", "before");
        assert_eq!(m.broke("a card", 100), 0);
        assert_eq!(m.breaks("a card", "7.3", "today", 100), 1);
        m = again(&m, "today");
        assert_eq!(m.breaks("a card", "7.3", "today", 1000), 2);
        // What is found meanwhile is another matter.
        m.begins("a card", "7.3", "today");
        m.note("a card", Can, "7.3", "today");
        m = again(&m, "today");
        assert_eq!(m.of("a card", "7.3", "today"), Some(Can));
        assert_eq!((m.broke("a card", 1000), m.broke("other", 1000)), (2, 0));
        assert_eq!((m.broke("a card", 3699), m.broke("a card", 3700)), (2, 1));
        assert_eq!(m.breaks("a card", "7.3", "today", 4000), 2);
        // Nobody knows how long ago one of another start was.
        let next = again(&m, "tomorrow");
        assert_eq!(next.broke("a card", 4000), 0);
        assert_eq!(next.of("a card", "7.3", "tomorrow"), Some(Can));
        assert_eq!(m.breaks("a card", "7.3", "tomorrow", 5), 1);
        // A field that is none.
        for bad in ["today", "today:", "today:x", "today:1:-2"] {
            let m = Memory::read(
                &format!("a card\talone\t0\t-\t7.3\ttoday\t{bad}\n"),
                "today",
            );
            assert_eq!(m.broke("a card", 1), 0, "{bad}");
            assert_eq!(m.of("a card", "7.3", "today"), Some(Can), "{bad}");
        }
    }

    #[test]
    fn a_card_an_earlier_version_found_silent_is_tried_again() {
        let text = "a card\tsilent\t2\t-\t7.3\ttoday\nother\tlost\t2\t-\t7.3\ttoday\n";
        let m = Memory::read(text, "today");
        assert_eq!(m.of("a card", "7.3", "today"), None);
        assert_eq!(m.of("other", "7.3", "today"), Some(Lost));
    }

    #[test]
    fn a_shutdown_during_a_try_is_no_verdict() {
        // The service was told to end, and says so.
        let ended = [(Begins, "7.3", "before"), (LetBe, "7.3", "before")];
        assert_eq!(after(&ended), None);
        let twice = [
            (Begins, "7.3", "long ago"),
            (LetBe, "7.3", "long ago"),
            (Begins, "7.3", "before"),
            (LetBe, "7.3", "before"),
        ];
        assert_eq!(after(&twice), None);
        // The service was killed, and the computer goes on.
        let killed = [(Begins, "7.3", "today"), (Begins, "7.3", "today")];
        assert_eq!(after(&killed), None);
        // The computer stopped with it.
        assert_eq!(after(&[(Begins, "7.2", "before")]), Some(Hung));
        // A try that comes to nothing leaves what was known.
        let between = [
            (Finds(Cannot), "7.3", "today"),
            (Begins, "7.3", "today"),
            (LetBe, "7.3", "today"),
            (Finds(Cannot), "7.3", "today"),
        ];
        assert_eq!(after(&between), Some(Cannot));
    }

    #[test]
    fn the_file_has_an_end_and_what_is_no_line_is_left_out() {
        let good = "x\talone\t0\t-\t7\tday";
        let text = format!(
            "x\nx\tcan\t0\t-\t7\nx\twhat\t0\t-\t7\tday\nx\tcan\tmany\t-\t7\tday\n\n{good}\tmore\n"
        );
        let mut m = Memory::read(&text, "day");
        assert_eq!(m.text(), format!("{good}\n"));
        assert_eq!(m.of("x", "7", ""), Some(Can));
        for n in 0..2 * MOST {
            m.note(&format!("card\t{n}\n"), Can, "7", "");
        }
        assert_eq!(m.text().lines().count(), MOST);
        assert_eq!(m.of("card 31 ", "7", ""), Some(Can));
        assert_eq!(m.of("card 15 ", "7", ""), None);
    }
}
