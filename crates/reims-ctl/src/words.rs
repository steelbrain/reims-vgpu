//! A text as the two interfaces take it: what the person needs to know now, and what explains it.
//! The terminal interface shows both, and the window the rest behind a "?".

/// The most words behind a "?".
pub const MOST: usize = 60;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Words {
    pub said: String,
    /// The rest, or empty.
    pub more: String,
}

impl Words {
    pub fn new(said: impl Into<String>, more: impl Into<String>) -> Words {
        Words {
            said: said.into(),
            more: more.into(),
        }
    }

    /// `text` with its first paragraph said, and those after it as the rest.
    pub fn of(text: &str) -> Words {
        match text.split_once("\n\n") {
            Some((said, more)) => Words::new(said, more.replace("\n\n", " ")),
            None => Words::new(text, ""),
        }
    }

    /// Both, with `between` them.
    pub fn joined(&self, between: &str) -> String {
        match self.more.is_empty() {
            true => self.said.clone(),
            false => format!("{}{between}{}", self.said, self.more),
        }
    }

    pub fn map(&self, f: impl Fn(&str) -> String) -> Words {
        Words::new(f(&self.said), f(&self.more))
    }
}

/// The first sentences of `help`, no more than [`MOST`] words, but one at the least.
pub fn first(help: &str) -> &str {
    let ends = (help.match_indices(". ").map(|(i, _)| i + 1)).chain([help.len()]);
    let mut kept = "";
    for end in ends {
        let so_far = &help[..end];
        if !kept.is_empty() && so_far.split_whitespace().count() > MOST {
            break;
        }
        kept = so_far;
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_help_is_cut_after_a_sentence() {
        let long = format!("One such as 26.6.2. Two.{} end. Four.", " three".repeat(60));
        assert_eq!(first(&long), "One such as 26.6.2. Two.");
        assert_eq!(first("One. Two."), "One. Two.");
        let one = "word ".repeat(70);
        assert_eq!(first(&one), one);
        assert_eq!(first(""), "");
    }

    #[test]
    fn the_first_paragraph_is_said() {
        let w = Words::of("One.\n\nTwo.\n\nThree.");
        assert_eq!((w.said.as_str(), w.more.as_str()), ("One.", "Two. Three."));
        assert_eq!(w.joined(" "), "One. Two. Three.");
        assert_eq!(Words::of("One.").joined(" "), "One.");
    }
}
