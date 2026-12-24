//! Scrolls what has the keyboard into view: iced moves the focus at Tab, and leaves it out of
//! sight where it lands below the edge of a page.

use iced::advanced::widget::operation::{self, Focusable, Operation, Scrollable};
use iced::advanced::widget::{Id, operate};
use iced::widget::scrollable::AbsoluteOffset;
use iced::{Rectangle, Task, Vector};

/// The room left between what is shown and the page's edge.
const ROOM: f32 = 24.0;

/// Scrolls the page that holds the focused widget as far as shows it whole.
pub fn focused<M: Send + 'static>() -> Task<M> {
    operate::<()>(operation::then(Find::default(), |to| Scroll {
        to,
        seen: 0,
    }))
    .discard()
}

/// Finds the focused widget, and how far the scrollable that holds it has to go.
#[derive(Default)]
struct Find {
    seen: usize,
    /// The scrollable whose children come next.
    next: Option<Page>,
    /// The scrollable whose children these are.
    inside: Option<Page>,
    found: Option<To>,
}

#[derive(Clone, Copy)]
struct Page {
    /// Its place among the scrollables, from 0.
    place: usize,
    bounds: Rectangle,
    /// How far it is scrolled.
    by: Vector,
}

/// Which scrollable goes how far down.
#[derive(Clone, Copy, Debug, PartialEq)]
struct To {
    place: usize,
    down: f32,
}

impl Operation<To> for Find {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation<To>)) {
        let outer = self.inside;
        self.inside = self.next.take().or(outer);
        operate(self);
        self.inside = outer;
    }

    fn scrollable(
        &mut self,
        _: Option<&Id>,
        bounds: Rectangle,
        _: Rectangle,
        by: Vector,
        _: &mut dyn Scrollable,
    ) {
        self.next = Some(Page {
            place: self.seen,
            bounds,
            by,
        });
        self.seen += 1;
    }

    fn focusable(&mut self, _: Option<&Id>, bounds: Rectangle, state: &mut dyn Focusable) {
        let (true, Some(page)) = (state.is_focused(), self.inside) else {
            return;
        };
        let top = bounds.y - page.by.y - ROOM;
        let bottom = bounds.y + bounds.height - page.by.y + ROOM;
        let edge = page.bounds.y + page.bounds.height;
        let down = if top < page.bounds.y {
            top - page.bounds.y
        } else {
            (bottom - edge).max(0.0)
        };
        if down != 0.0 {
            self.found = Some(To {
                place: page.place,
                down,
            });
        }
    }

    fn finish(&self) -> operation::Outcome<To> {
        match self.found {
            Some(to) => operation::Outcome::Some(to),
            None => operation::Outcome::None,
        }
    }
}

struct Scroll {
    to: To,
    seen: usize,
}

impl Operation<()> for Scroll {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation<()>)) {
        operate(self);
    }

    fn scrollable(
        &mut self,
        _: Option<&Id>,
        bounds: Rectangle,
        content: Rectangle,
        _: Vector,
        state: &mut dyn Scrollable,
    ) {
        if self.seen == self.to.place {
            let y = self.to.down;
            state.scroll_by(AbsoluteOffset { x: 0.0, y }, bounds, content);
        }
        self.seen += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::widget::scrollable::RelativeOffset;

    struct Fake(bool);

    impl Focusable for Fake {
        fn is_focused(&self) -> bool {
            self.0
        }
        fn focus(&mut self) {}
        fn unfocus(&mut self) {}
    }

    impl Scrollable for Fake {
        fn snap_to(&mut self, _: RelativeOffset<Option<f32>>) {}
        fn scroll_to(&mut self, _: AbsoluteOffset<Option<f32>>) {}
        fn scroll_by(&mut self, _: AbsoluteOffset, _: Rectangle, _: Rectangle) {}
    }

    /// How far the second scrollable, 100 high and scrolled by 50, goes for a focused widget 20
    /// high at `y`.
    fn to(y: f32) -> Option<To> {
        let at = |y: f32, height: f32| Rectangle {
            x: 0.0,
            y,
            width: 10.0,
            height,
        };
        let by = Vector::new(0.0, 50.0);
        let mut find = Find::default();
        let (list, page) = (at(0.0, 100.0), at(0.0, 900.0));
        find.scrollable(None, list, page, Vector::ZERO, &mut Fake(false));
        find.traverse(&mut |o| o.focusable(None, at(0.0, 20.0), &mut Fake(false)));
        find.scrollable(None, list, page, by, &mut Fake(false));
        // A row in it, whose own children are the page's too.
        find.traverse(&mut |o| {
            o.traverse(&mut |o| o.focusable(None, at(y, 20.0), &mut Fake(true)))
        });
        find.found
    }

    #[test]
    fn the_page_goes_as_far_as_shows_the_focused_widget() {
        let down = |down: f32| Some(To { place: 1, down });
        assert_eq!(to(80.0), None);
        assert_eq!(to(200.0), down(94.0));
        assert_eq!(to(10.0), down(-64.0));
    }
}
