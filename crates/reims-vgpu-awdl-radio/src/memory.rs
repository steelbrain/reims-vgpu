//! What the service has found out about each card, which it keeps from one run to the next in a
//! small text file. No driver says whether its card can carry the link beside a connection, so the
//! service tries each card (`crate::trial`) and goes by what it finds.
//!
//! One bad try is no verdict: a network that went away or a computer that was shut down looks like
//! a card's fault. It takes two in a row, and they hold for the kernel's release they were found
//! on, as another one's driver may do better. A card that stopped working is left alone at once,
//! until the computer starts again, and one that doesn't say what became of its frames for as long
//! after two tries: such a one says nothing about the next start's.

/// The most cards kept: the oldest is forgotten then.
const MOST: usize = 16;
/// How many bad findings in a row are a verdict.
const VERDICT: u8 = 2;

/// What a try of a card came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// It took the link and its frames, and went on working beside the host's connection.
    Can,
    /// Its driver, or the kernel, refused the link.
    Cannot,
    /// The host's connection, or its whole interface, was gone after it, and the card still
    /// worked. A network that went away by itself looks the same.
    Lost,
    /// The card never said what became of a frame, or the link ended by itself.
    Silent,
    /// The card stopped working.
    Hung,
}

/// The words of the file. A card that was "silent" may have been asked on a channel where the rules
/// let it send nothing, so that word of an earlier version's says nothing, and its line is left out.
const WORDS: [(&str, Option<Found>); 6] = [
    ("untried", None),
    ("can", Some(Found::Can)),
    ("cannot", Some(Found::Cannot)),
    ("lost", Some(Found::Lost)),
    ("mute", Some(Found::Silent)),
    ("hung", Some(Found::Hung)),
];
/// The word where a try is going on, and where none is.
const TRYING: [&str; 2] = ["trying", "-"];

#[derive(Clone)]
struct Line {
    card: String,
    /// What was found last.
    found: Option<Found>,
    /// How many bad findings there were in a row.
    bad: u8,
    /// Whether a try is going on. It is still there where the whole computer stopped during it.
    trying: bool,
    /// The kernel's release all this holds for.
    release: String,
    /// The computer's start it was found in, or in which the try began.
    start: String,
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
    /// have been the card's doing: it counts as one bad finding.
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
                release: release.into(),
                start: began.into(),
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
            let trying = if l.trying { TRYING[0] } else { TRYING[1] };
            let (bad, release, start) = (l.bad, &l.release, &l.start);
            format!("{}\t{word}\t{bad}\t{trying}\t{release}\t{start}\n", l.card)
        };
        self.0.iter().map(line).collect()
    }

    /// Takes out the line of `card`, or a new one, empty where it was of another release.
    fn take(&mut self, card: &str, release: &str) -> Line {
        let (card, release) = (clean(card), clean(release));
        let at = self.0.iter().position(|l| l.card == card);
        let line = at.map(|at| self.0.remove(at));
        line.filter(|l| l.release == release)
            .unwrap_or_else(|| Line {
                card,
                found: None,
                bad: 0,
                trying: false,
                release,
                start: String::new(),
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

    /// Notes that the try of `card` came to nothing, neither good nor bad.
    pub fn let_be(&mut self, card: &str) {
        let card = clean(card);
        if let Some(line) = self.0.iter_mut().find(|l| l.card == card && l.trying) {
            line.let_be();
        }
    }

    /// Notes what was found of `card`.
    pub fn note(&mut self, card: &str, found: Found, release: &str, start: &str) {
        let line = self.take(card, release);
        // One finding for this start and one for this kernel are not two in a row.
        let silent = |found| found == Some(Found::Silent);
        let bad = match found {
            Found::Can => 0,
            _ if silent(Some(found)) != silent(line.found) => 1,
            _ => line.bad.saturating_add(1),
        };
        self.put(Line {
            found: Some(found),
            bad,
            trying: false,
            start: clean(start),
            ..line
        });
    }

    /// Notes what was found of `card` more than once.
    pub fn settle(&mut self, card: &str, found: Found, release: &str, start: &str) {
        for _ in 0..VERDICT {
            self.note(card, found, release, start);
        }
    }

    /// What holds for `card`, None for one that is to be tried.
    pub fn of(&self, card: &str, release: &str, start: &str) -> Option<Found> {
        let line = self.0.iter().find(|l| l.card == card)?;
        let found = line.found.filter(|_| line.release == release)?;
        let holds = match found {
            Found::Can => true,
            Found::Hung => line.start == start || line.bad >= VERDICT,
            Found::Silent => line.start == start && line.bad >= VERDICT,
            Found::Cannot | Found::Lost => line.bad >= VERDICT,
        };
        holds.then_some(found)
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
    fn one_bad_try_is_no_verdict_and_two_in_a_row_are_one_for_this_kernel() {
        for bad in [Cannot, Lost] {
            let one = || (Finds(bad), "7.3", "today");
            assert_eq!(after(&[one()]), None);
            assert_eq!(after(&[one(), one()]), Some(bad));
            assert_eq!(after(&[one(), (Finds(Can), "7.3", "today"), one()]), None);
            let old = || (Finds(bad), "7.2", "today");
            assert_eq!(after(&[old(), old()]), None, "another driver");
            assert_eq!(after(&[old(), one()]), None);
        }
        let mixed = [
            (Finds(Lost), "7.3", "today"),
            (Finds(Cannot), "7.3", "today"),
        ];
        assert_eq!(after(&mixed), Some(Cannot));
        let mut m = Memory::default();
        m.settle("a card", Lost, "7.3", "today");
        assert_eq!(m.of("a card", "7.3", "tomorrow"), Some(Lost));
    }

    #[test]
    fn a_card_that_hung_is_left_alone_until_the_next_start() {
        let hung = |release, start| (Finds(Hung), release, start);
        assert_eq!(after(&[hung("7.3", "today")]), Some(Hung));
        assert_eq!(after(&[hung("7.3", "before")]), None);
        let twice = [hung("7.3", "long ago"), hung("7.3", "before")];
        assert_eq!(after(&twice), Some(Hung), "each start of this kernel");
        let old = [hung("7.2", "long ago"), hung("7.2", "before")];
        assert_eq!(after(&old), None, "another driver");
        assert_eq!(after(&[hung("7.2", "today")]), None);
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
        let lost = || (Finds(Lost), "7.3", "today");
        assert_eq!(after(&[silent("today"), lost()]), None);
        assert_eq!(after(&[lost(), silent("today")]), None);
        assert_eq!(after(&[silent("today"), lost(), lost()]), Some(Lost));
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
        assert_eq!(after(&[(Begins, "7.3", "before")]), None);
        let stopped = [(Begins, "7.3", "long ago"), (Begins, "7.3", "before")];
        assert_eq!(after(&stopped), Some(Hung));
        let then_good = [(Begins, "7.3", "before"), (Finds(Can), "7.3", "today")];
        assert_eq!(after(&then_good), Some(Can));
        // A try that comes to nothing leaves what was known.
        let between = [
            (Finds(Lost), "7.3", "today"),
            (Begins, "7.3", "today"),
            (LetBe, "7.3", "today"),
            (Finds(Lost), "7.3", "today"),
        ];
        assert_eq!(after(&between), Some(Lost));
        let hung = [
            (Finds(Hung), "7.3", "before"),
            (Begins, "7.3", "today"),
            (LetBe, "7.3", "today"),
        ];
        assert_eq!(after(&hung), None);
    }

    #[test]
    fn the_file_has_an_end_and_what_is_no_line_is_left_out() {
        let good = "x\tcan\t0\t-\t7\tday";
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
