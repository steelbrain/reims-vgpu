//! On Windows, the count of a display's live contexts, the teardowns held while one lives, and
//! the decoders' contexts kept then for a decoder of their shape
//! ([`super::display::Display::release_teardown`], [`super::display::Display::context_let_go`]):
//! the accounting alone, apart from libva and its driver, so that its tests run on every host.

use super::display::Teardown;

/// A display's live or reserved contexts, and what was let go while one lived, in the
/// order let go: teardowns held (`R`, a teardown's release) and contexts kept (`S`).
pub(super) struct Held<R, S> {
    live: usize,
    kept: Vec<Kept<R, S>>,
    idle_owners: usize,
    idle_cost: Option<fn(&S) -> u64>,
}

/// The most entries an idle epoch keeps, every one a context: one more, and the epoch is made.
const IDLE_MAX_ENTRIES: usize = 16;
const IDLE_MAX_BYTES: u64 = 64 << 20;

// A pixel charge with headroom for every format, not a measure of driver-internal allocations.
pub(super) fn idle_frame_bytes(width: u32, height: u32, surfaces: usize) -> u64 {
    if width == 0 || height == 0 {
        return u64::MAX;
    }
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(16))
        .and_then(|bytes| bytes.checked_mul(surfaces.max(1) as u64))
        .unwrap_or(u64::MAX)
}

/// What a display keeps while a context lives on it.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Kept<R, S> {
    /// A teardown, held until the live contexts and any bounded idle epoch end.
    Release(R),
    /// A context let go, kept: taken back by a context of its shape ([`Held::take`]), else
    /// destroyed when no live context or bounded idle epoch holds it.
    Context(S),
}

/// What [`Held::ask`] and [`Held::let_go`] make of what is let go.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Asked<R, S> {
    /// Kept: another context lives on the display.
    Kept,
    /// Made now: what was kept before it, in the order let go, once no context lives, and it
    /// last.
    Now(Vec<Kept<R, S>>),
}

impl<R, S> Held<R, S> {
    pub(super) const fn new() -> Self {
        Held {
            live: 0,
            kept: Vec::new(),
            idle_owners: 0,
            idle_cost: None,
        }
    }

    pub(super) fn hold_idle(&mut self, cost: fn(&S) -> u64) {
        self.idle_owners += 1;
        self.idle_cost = Some(cost);
    }

    pub(super) fn release_idle(&mut self) -> Asked<R, S> {
        self.idle_owners = self.idle_owners.saturating_sub(1);
        if self.idle_owners == 0 && self.live == 0 {
            Asked::Now(std::mem::take(&mut self.kept))
        } else {
            Asked::Kept
        }
    }

    /// Reserves a live count before a context's driver call (`super::lifecycle`).
    pub(super) fn context_made(&mut self) {
        self.live += 1;
    }

    /// Cancels a reservation whose driver call made no context.
    pub(super) fn creation_failed(&mut self) -> Asked<R, S> {
        self.live = self.live.saturating_sub(1);
        self.keep_or_drain()
    }

    /// The teardown `kind`'s `release`, asked for: held while a context lives on the display (a
    /// context's, while another does), else made now, behind what was kept before it once none
    /// does.
    pub(super) fn ask(&mut self, kind: Teardown, release: R) -> Asked<R, S> {
        if kind == Teardown::Context {
            return self.ended(Kept::Release(release));
        }
        self.held(Kept::Release(release))
    }

    /// A context let go that a context of its shape may take back: kept while another context
    /// lives on the display, else made now, as [`Held::ask`] makes a context's teardown.
    pub(super) fn let_go(&mut self, context: S) -> Asked<R, S> {
        self.ended(Kept::Context(context))
    }

    /// The first context kept that `fits`, taken back and counted live.
    pub(super) fn take(&mut self, fits: impl Fn(&S) -> bool) -> Option<S> {
        let at = self
            .kept
            .iter()
            .position(|kept| matches!(kept, Kept::Context(context) if fits(context)))?;
        let Kept::Context(context) = self.kept.remove(at) else {
            unreachable!("the position of a context kept")
        };
        self.live += 1;
        Some(context)
    }

    /// The end of a context, `it`: kept while another lives, else made now behind what was kept.
    fn ended(&mut self, it: Kept<R, S>) -> Asked<R, S> {
        // A context not counted (none is) leaves the count at 0, not below it.
        self.live = self.live.saturating_sub(1);
        self.held(it)
    }

    /// `it`: kept while a context lives, else made now behind what was kept.
    fn held(&mut self, it: Kept<R, S>) -> Asked<R, S> {
        self.kept.push(it);
        self.keep_or_drain()
    }

    fn keep_or_drain(&mut self) -> Asked<R, S> {
        if self.live > 0 || self.idle_fits() {
            return Asked::Kept;
        }
        Asked::Now(std::mem::take(&mut self.kept))
    }

    fn idle_fits(&self) -> bool {
        if self.idle_owners == 0 || self.kept.len() > IDLE_MAX_ENTRIES {
            return false;
        }
        let Some(cost) = self.idle_cost else {
            return false;
        };
        let mut total = 0;
        let mut context = false;
        for it in &self.kept {
            // Deferred releases may own allocations absent from the decoder's pixel charge.
            if matches!(it, Kept::Release(_)) {
                return false;
            }
            if let Kept::Context(kept) = it {
                context = true;
                let bytes = cost(kept);
                if bytes > IDLE_MAX_BYTES - total {
                    return false;
                }
                total += bytes;
            }
        }
        context
    }
}

#[cfg(test)]
mod tests {
    use super::{Asked, Held, IDLE_MAX_ENTRIES, Kept, Teardown, idle_frame_bytes};

    type Counted = Held<u32, &'static str>;

    #[test]
    fn idle_pixel_charge_counts_every_surface_and_refuses_overflow() {
        assert_eq!(idle_frame_bytes(1024, 1024, 1), 16 << 20);
        assert_eq!(idle_frame_bytes(1024, 1024, 4), 64 << 20);
        assert_eq!(idle_frame_bytes(512, 512, 0), 4 << 20);
        assert_eq!(idle_frame_bytes(u32::MAX, u32::MAX, usize::MAX), u64::MAX);
        assert_eq!(idle_frame_bytes(0, 512, 1), u64::MAX);
    }

    #[test]
    fn an_idle_epoch_keeps_at_most_its_entries_then_makes_them_all_in_order() {
        let mut held = Counted::new();
        held.hold_idle(|_| 1);
        let names: Vec<&'static str> = (0..=IDLE_MAX_ENTRIES)
            .map(|n| &*Box::leak(format!("decoder {n}").into_boxed_str()))
            .collect();
        let (cap, past) = names.split_at(IDLE_MAX_ENTRIES);
        for _ in cap {
            held.context_made();
        }
        // The cap's contexts let go one after another, the last with none living: the epoch
        // keeps them all, and one taken back and let go again is kept as well.
        for name in cap {
            assert_eq!(held.let_go(name), Asked::Kept);
        }
        assert_eq!(held.take(|name| *name == cap[0]), Some(cap[0]));
        assert_eq!(held.let_go(cap[0]), Asked::Kept, "an epoch at its entries");
        // One context more, let go with none living: past the cap, every entry is made, in the
        // order let go.
        held.context_made();
        let Asked::Now(now) = held.let_go(past[0]) else {
            panic!("an epoch past its entries kept")
        };
        let order: Vec<_> = cap[1..]
            .iter()
            .chain([&cap[0], &past[0]])
            .map(|name| Kept::Context(*name))
            .collect();
        assert_eq!(now, order);
    }

    #[test]
    fn idle_byte_budget_is_shared_by_all_contexts_and_flushes_them_together() {
        let mut held = Held::<u32, u64>::new();
        held.hold_idle(|bytes| *bytes);
        held.context_made();
        held.context_made();
        assert_eq!(held.let_go(32 << 20), Asked::Kept);
        assert_eq!(held.let_go(32 << 20), Asked::Kept);
        assert_eq!(held.take(|_| true), Some(32 << 20));
        assert_eq!(
            held.let_go((32 << 20) + 1),
            Asked::Now(vec![Kept::Context(32 << 20), Kept::Context((32 << 20) + 1)])
        );
    }

    #[test]
    fn an_idle_owner_keeps_the_last_decoder_for_reuse_then_drains_on_drop() {
        let mut held = Counted::new();
        held.hold_idle(|_| 1);
        held.context_made();
        assert_eq!(held.let_go("decoder"), Asked::Kept);
        assert_eq!(held.take(|value| *value == "decoder"), Some("decoder"));
        assert_eq!(held.let_go("decoder"), Asked::Kept);
        assert_eq!(
            held.release_idle(),
            Asked::Now(vec![Kept::Context("decoder")])
        );
    }

    #[test]
    fn releasing_an_idle_owner_waits_for_every_live_context() {
        let mut held = Counted::new();
        held.hold_idle(|_| 1);
        held.context_made();
        held.context_made();
        assert_eq!(held.let_go("first"), Asked::Kept);
        assert_eq!(held.release_idle(), Asked::Kept);
        assert_eq!(
            held.let_go("last"),
            Asked::Now(vec![Kept::Context("first"), Kept::Context("last")])
        );
    }

    #[test]
    fn teardowns_held_while_a_context_lives_are_made_with_it_in_order_despite_a_cache() {
        let mut held = Counted::new();
        held.hold_idle(|_| 1);
        held.context_made();
        for n in 0..16 {
            assert_eq!(held.ask(Teardown::Config, n), Asked::Kept);
        }
        let Asked::Now(now) = held.let_go("decoder") else {
            panic!("over-budget epoch kept")
        };
        assert_eq!(now.len(), 17);
        assert_eq!(now[0], Kept::Release(0));
        assert_eq!(now[16], Kept::Context("decoder"));
    }

    #[test]
    fn idle_bytes_over_budget_are_not_kept() {
        let mut held = Held::<u32, u64>::new();
        held.hold_idle(|bytes| *bytes);
        held.context_made();
        assert_eq!(
            held.let_go((64 << 20) + 1),
            Asked::Now(vec![Kept::Context((64 << 20) + 1)])
        );
    }

    #[test]
    fn idle_releases_without_a_reusable_context_are_not_kept() {
        let mut held = Counted::new();
        held.hold_idle(|_| 1);
        held.context_made();
        assert_eq!(
            held.ask(Teardown::Context, 4),
            Asked::Now(vec![Kept::Release(4)])
        );
    }

    #[test]
    fn idle_epochs_with_uncharged_teardown_resources_are_drained() {
        let mut held = Counted::new();
        held.hold_idle(|_| 1);
        held.context_made();
        assert_eq!(held.ask(Teardown::Surfaces, 1), Asked::Kept);
        assert_eq!(
            held.let_go("decoder"),
            Asked::Now(vec![Kept::Release(1), Kept::Context("decoder")])
        );
    }

    #[test]
    fn the_last_idle_owner_alone_flushes_the_cache() {
        let mut held = Counted::new();
        held.hold_idle(|_| 1);
        held.hold_idle(|_| 1);
        held.context_made();
        assert_eq!(held.let_go("decoder"), Asked::Kept);
        assert_eq!(held.release_idle(), Asked::Kept);
        assert_eq!(
            held.release_idle(),
            Asked::Now(vec![Kept::Context("decoder")])
        );
    }

    #[test]
    fn a_teardown_asked_for_while_no_context_lives_is_made_now() {
        let mut held = Counted::new();
        assert_eq!(
            held.ask(Teardown::Surfaces, 1),
            Asked::Now(vec![Kept::Release(1)])
        );
        assert_eq!(
            held.ask(Teardown::Config, 2),
            Asked::Now(vec![Kept::Release(2)])
        );
    }

    #[test]
    fn the_last_contexts_teardown_is_made_now() {
        let mut held = Counted::new();
        held.context_made();
        assert_eq!(
            held.ask(Teardown::Context, 1),
            Asked::Now(vec![Kept::Release(1)])
        );
        assert_eq!(
            held.ask(Teardown::Config, 2),
            Asked::Now(vec![Kept::Release(2)])
        );
    }

    #[test]
    fn a_contexts_teardown_asked_for_while_another_context_lives_is_held() {
        let mut held = Counted::new();
        held.context_made();
        held.context_made();
        assert_eq!(held.ask(Teardown::Context, 1), Asked::Kept);
    }

    #[test]
    fn a_configs_and_a_pools_teardown_asked_for_while_a_context_lives_are_held() {
        let mut held = Counted::new();
        held.context_made();
        held.context_made();
        assert_eq!(held.ask(Teardown::Context, 1), Asked::Kept);
        assert_eq!(held.ask(Teardown::Config, 2), Asked::Kept);
        assert_eq!(held.ask(Teardown::Surfaces, 3), Asked::Kept);
        assert_eq!(
            held.ask(Teardown::Context, 4),
            Asked::Now(vec![
                Kept::Release(1),
                Kept::Release(2),
                Kept::Release(3),
                Kept::Release(4)
            ])
        );
    }

    #[test]
    fn a_teardown_held_while_one_context_lives_is_made_as_it_is_let_go() {
        let mut held = Counted::new();
        held.context_made();
        assert_eq!(held.ask(Teardown::Config, 1), Asked::Kept);
        assert_eq!(
            held.let_go("4k"),
            Asked::Now(vec![Kept::Release(1), Kept::Context("4k")])
        );
    }

    #[test]
    fn the_held_teardowns_are_made_in_the_order_asked_before_the_last_contexts() {
        let mut held = Counted::new();
        held.context_made();
        held.context_made();
        held.context_made();
        assert_eq!(held.ask(Teardown::Context, 1), Asked::Kept);
        assert_eq!(held.ask(Teardown::Context, 2), Asked::Kept);
        assert_eq!(
            held.ask(Teardown::Context, 3),
            Asked::Now(vec![Kept::Release(1), Kept::Release(2), Kept::Release(3)])
        );
        assert_eq!(
            held.ask(Teardown::Config, 4),
            Asked::Now(vec![Kept::Release(4)])
        );
    }

    #[test]
    fn a_context_made_after_a_hold_keeps_it_held_until_it_ends_too() {
        let mut held = Counted::new();
        held.context_made();
        held.context_made();
        assert_eq!(held.ask(Teardown::Context, 1), Asked::Kept);
        held.context_made();
        assert_eq!(held.ask(Teardown::Context, 2), Asked::Kept);
        assert_eq!(
            held.ask(Teardown::Context, 3),
            Asked::Now(vec![Kept::Release(1), Kept::Release(2), Kept::Release(3)])
        );
    }

    #[test]
    fn a_context_teardown_with_none_counted_leaves_the_count_at_none() {
        let mut held = Counted::new();
        assert_eq!(
            held.ask(Teardown::Context, 1),
            Asked::Now(vec![Kept::Release(1)])
        );
        held.context_made();
        assert_eq!(
            held.ask(Teardown::Context, 2),
            Asked::Now(vec![Kept::Release(2)])
        );
    }

    #[test]
    fn a_context_let_go_while_another_lives_is_kept_and_taken_back_by_one_that_fits() {
        let mut held = Counted::new();
        held.context_made();
        held.context_made();
        assert_eq!(held.let_go("4k"), Asked::Kept);
        assert_eq!(held.take(|kept| *kept == "1080p"), None);
        assert_eq!(held.take(|kept| *kept == "4k"), Some("4k"));
        assert_eq!(held.take(|kept| *kept == "4k"), None);
    }

    #[test]
    fn a_context_taken_back_is_counted_live() {
        let mut held = Counted::new();
        held.context_made();
        held.context_made();
        assert_eq!(held.let_go("4k"), Asked::Kept);
        assert_eq!(held.take(|kept| *kept == "4k"), Some("4k"));
        assert_eq!(held.let_go("4k"), Asked::Kept);
        assert_eq!(
            held.ask(Teardown::Context, 1),
            Asked::Now(vec![Kept::Context("4k"), Kept::Release(1)])
        );
    }

    #[test]
    fn the_last_context_let_go_is_destroyed_now_behind_what_was_kept_in_the_order_let_go() {
        let mut held = Counted::new();
        held.context_made();
        held.context_made();
        held.context_made();
        assert_eq!(held.let_go("a"), Asked::Kept);
        assert_eq!(held.ask(Teardown::Context, 1), Asked::Kept);
        assert_eq!(
            held.let_go("b"),
            Asked::Now(vec![
                Kept::Context("a"),
                Kept::Release(1),
                Kept::Context("b")
            ])
        );
        assert_eq!(held.take(|_| true), None);
    }

    #[test]
    fn a_context_let_go_with_none_other_living_is_destroyed_now() {
        let mut held = Counted::new();
        held.context_made();
        assert_eq!(held.let_go("4k"), Asked::Now(vec![Kept::Context("4k")]));
        assert_eq!(held.take(|_| true), None);
    }
}
