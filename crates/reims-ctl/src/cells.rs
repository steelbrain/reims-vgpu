//! Text measured in a terminal's cells, two of which a Chinese, Japanese or Korean letter takes,
//! and none an accent written apart from its letter.

use unicode_width::UnicodeWidthStr;

/// The cells `text` takes.
pub fn width(text: &str) -> usize {
    text.width()
}

/// The start of `text` that takes `cells` cells at most.
pub fn start(text: &str, cells: usize) -> &str {
    let end = (text.char_indices())
        .map(|(at, c)| at + c.len_utf8())
        .take_while(|&end| width(&text[..end]) <= cells)
        .last();
    &text[..end.unwrap_or(0)]
}

/// `text` in `cells` cells: whole where it fits, else its start and a `…`.
pub fn cut(text: &str, cells: usize) -> String {
    if width(text) <= cells {
        return text.into();
    }
    format!("{}…", start(text, cells.saturating_sub(1)))
}

/// `text` and the spaces that fill `cells` cells with it.
pub fn pad(text: &str, cells: usize) -> String {
    format!("{text}{}", " ".repeat(cells.saturating_sub(width(text))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wide letter counts two cells, a separate accent none, and a cut that a wide letter
    /// would pass ends before it.
    #[test]
    fn wide_letters_and_accents_count_their_cells() {
        assert_eq!(["abc", "仮想", "e\u{301}"].map(width), [3, 4, 1]);
        assert_eq!(cut("仮想マシン", 10), "仮想マシン");
        assert_eq!(cut("仮想マシン", 6), "仮想…");
        assert_eq!(cut("caf\u{65}\u{301}s", 5), "cafe\u{301}s");
        assert_eq!(cut("abcdef", 4), "abc…");
        assert_eq!(pad("仮想", 6), "仮想  ");
        assert_eq!(pad("abc", 2), "abc");
    }
}
