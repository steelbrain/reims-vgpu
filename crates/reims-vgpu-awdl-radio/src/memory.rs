//! What the service has found out about each card, which it keeps from one run to the next in a
//! small text file. No driver says whether its card can carry the link beside a connection, so the
//! service tries each card once (`crate::trial`) and goes by what it finds.

/// The most cards kept: the oldest is forgotten then.
const MOST: usize = 16;

/// What a try of a card came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// The link's frames went out, and the card went on working.
    Can,
    /// They did not.
    Cannot,
    /// Those for one node did, and the action frames for all did not: no other device would find the
    /// guest.
    Unheard,
    /// The host's connection, or its whole interface, was gone after it, and the card still
    /// worked. A network that went away by itself looks the same, so it takes two of these.
    Lost,
    /// The card stopped working.
    Hung,
    /// A try began. It is still there where the whole computer stopped during it.
    Trying,
    /// A try began of a card whose last one lost the connection.
    TryingAgain,
}

/// The words of the file.
const WORDS: [(&str, Found); 7] = [
    ("can", Found::Can),
    ("cannot", Found::Cannot),
    ("unheard", Found::Unheard),
    ("lost", Found::Lost),
    ("hung", Found::Hung),
    ("trying", Found::Trying),
    ("trying-again", Found::TryingAgain),
];

struct Line {
    card: String,
    found: Found,
    /// The kernel's release, or the computer's start, that `found` holds for.
    when: String,
}

/// What is known of the cards.
#[derive(Default)]
pub struct Memory(Vec<Line>);

impl Memory {
    /// The one in a file's text. A line it can't read is left out.
    pub fn read(text: &str) -> Memory {
        let lines = text.lines().filter_map(|line| {
            let mut fields = line.split('\t');
            let (card, word, when) = (fields.next()?, fields.next()?, fields.next()?);
            let (_, found) = WORDS.iter().find(|(w, _)| *w == word)?;
            Some(Line {
                card: card.into(),
                found: *found,
                when: when.into(),
            })
        });
        Memory(lines.take(MOST).collect())
    }

    /// The file's text.
    pub fn text(&self) -> String {
        let line = |l: &Line| {
            let word = WORDS.iter().find(|(_, found)| *found == l.found);
            let word = word.map_or("", |(word, _)| word);
            format!("{}\t{word}\t{}\n", l.card, l.when)
        };
        self.0.iter().map(line).collect()
    }

    /// Notes what was found of `card`, with the kernel's `release` and the computer's `start` now.
    pub fn note(&mut self, card: &str, found: Found, release: &str, start: &str) {
        let last = self.last(card);
        let (found, when) = match found {
            Found::Trying if last == Some((Found::Lost, release)) => (Found::TryingAgain, start),
            Found::Trying => (found, start),
            Found::Lost if last.is_some_and(|(f, _)| f == Found::TryingAgain) => {
                (Found::Cannot, release)
            }
            _ => (found, release),
        };
        // The two marks of the file's own, which no name of a card's has.
        let clean = |text: &str| text.replace(['\t', '\n'], " ");
        let line = Line {
            card: clean(card),
            found,
            when: clean(when),
        };
        self.0.retain(|l| l.card != line.card);
        if self.0.len() >= MOST {
            self.0.remove(0);
        }
        self.0.push(line);
    }

    fn last(&self, card: &str) -> Option<(Found, &str)> {
        let line = self.0.iter().find(|l| l.card == card)?;
        Some((line.found, &line.when))
    }

    /// What holds for `card`, None for one that is to be tried: a driver that comes with another
    /// kernel may do what this one's can't, and a try that only the service's own end cut short is
    /// made anew. One during which the computer stopped is a card that hangs.
    pub fn of(&self, card: &str, release: &str, start: &str) -> Option<Found> {
        match self.last(card)? {
            (Found::Lost, _) => None,
            (Found::Cannot | Found::Unheard, when) if when != release => None,
            (Found::Trying | Found::TryingAgain, when) => (when != start).then_some(Found::Hung),
            (found, _) => Some(found),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn after(found: &[(Found, &str, &str)]) -> Option<Found> {
        let mut m = Memory::default();
        for (found, release, start) in found {
            m.note("a card", *found, release, start);
            m = Memory::read(&m.text());
        }
        m.of("a card", "7.3", "today")
    }

    #[test]
    fn what_was_found_is_kept_for_as_long_as_it_holds() {
        use Found::*;
        assert_eq!(after(&[]), None);
        assert_eq!(after(&[(Can, "7.2", "")]), Some(Can));
        assert_eq!(after(&[(Hung, "7.2", "")]), Some(Hung));
        assert_eq!(after(&[(Cannot, "7.3", "")]), Some(Cannot));
        assert_eq!(after(&[(Cannot, "7.2", "")]), None, "another driver");
        assert_eq!(after(&[(Unheard, "7.3", "")]), Some(Unheard));
        assert_eq!(after(&[(Unheard, "7.2", "")]), None, "another driver");
        assert_eq!(after(&[(Trying, "7.3", "today")]), None);
        assert_eq!(after(&[(Trying, "7.3", "before")]), Some(Hung));
        assert_eq!(
            after(&[(Trying, "7.3", "before"), (Can, "7.3", "")]),
            Some(Can)
        );
    }

    #[test]
    fn a_connection_lost_twice_is_the_card_s_doing() {
        use Found::*;
        // Tries one after the other, by the release each was on.
        let tries = |tries: &[(Found, &'static str)]| {
            let both =
                |(found, on): &(Found, &'static str)| [(Trying, *on, "today"), (*found, *on, "")];
            after(&tries.iter().flat_map(both).collect::<Vec<_>>())
        };
        assert_eq!(tries(&[(Lost, "7.3")]), None);
        assert_eq!(tries(&[(Lost, "7.3"), (Lost, "7.3")]), Some(Cannot));
        assert_eq!(tries(&[(Lost, "7.2"), (Lost, "7.3")]), None);
        assert_eq!(tries(&[(Lost, "7.3"), (Can, "7.3"), (Lost, "7.3")]), None);
    }

    #[test]
    fn the_file_has_an_end_and_what_is_no_line_is_left_out() {
        let mut m = Memory::read("x\nx\tcan\nx\twhat\t7\n\nx\tcan\t7\tmore\n");
        assert_eq!(m.of("x", "7", ""), Some(Found::Can));
        for n in 0..2 * MOST {
            m.note(&format!("card\t{n}\n"), Found::Can, "7", "");
        }
        assert_eq!(m.text().lines().count(), MOST);
        assert_eq!(m.of("card 31 ", "7", ""), Some(Found::Can));
        assert_eq!(m.of("card 15 ", "7", ""), None);
    }
}
