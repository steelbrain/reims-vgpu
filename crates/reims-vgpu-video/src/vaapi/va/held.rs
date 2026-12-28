//! On Windows, the count of the process's live contexts, the teardowns held while one lives, and
//! the decoders' contexts kept then for a decoder of their display and shape
//! ([`super::display::Display::release_teardown`], [`super::display::Display::context_let_go`]):
//! the accounting alone, apart from libva and its driver, so that its tests run on every host.
//!
//! While a decoder cache is held ([`super::display::Display::cache_decoders`]), the decoders'
//! contexts kept when no context lives stay too, an idle epoch, for the next session of their
//! shape to take back, within [`IDLE_MAX_BYTES`] of their charge ([`idle_charge`]). The whole epoch
//! is made at once past that, once it lasted its time or the host's memory runs short
//! ([`Held::expire`]), before a context of another shape is made where it holds more than
//! [`BESIDE_MAX_BYTES`] ([`Held::make_room`]), and once a cache goes and with it the last of a
//! display whose contexts it keeps.
//!
//! The count is the process's and not a display's, as Direct3D 12 gives every display on an adapter
//! one device, and so one instance of its video driver (`crate::driver_order`).

use crate::driver_order::Owner;

use super::display::Teardown;

/// What answers a kept context's display, and its charge against [`IDLE_MAX_BYTES`].
pub(super) type Charge<S> = fn(&S) -> (Owner, u64);

/// The process's live or reserved contexts, and what was let go while one lived, in the
/// order let go: teardowns held (`R`, a teardown's release) and contexts kept (`S`).
pub(super) struct Held<R, S> {
    /// The contexts made and not yet ended, those being made in the driver among them
    /// (`super::lifecycle`), and those taken back.
    live: usize,
    /// What was let go while a context lived or an idle epoch held it, in the order let go.
    kept: Vec<Kept<R, S>>,
    /// The decoder caches held, each by its display ([`Held::hold_idle`]): the contexts of those
    /// displays kept when no context lives stay, within the idle bounds.
    idle_owners: Vec<Owner>,
    /// A kept context's display, and its charge against [`IDLE_MAX_BYTES`] ([`idle_charge`]).
    idle_cost: Option<Charge<S>>,
    /// The contexts taken back by a decoder of their shape ([`Held::take`]).
    taken_back: u64,
    /// How many idle epochs began or grew: the present one's name ([`Held::idle_epoch`]).
    epochs: u64,
}

/// The most bytes of charge ([`idle_charge`]) an idle epoch's contexts hold together: more, and
/// the epoch is made. A 4K decoder of ten bits fits with 12 surfaces of its own; a guest's videos
/// had decoders of 5 to 7 (**measured**, macOS 26 on the UHD Graphics 630, 100 videos in Safari).
const IDLE_MAX_BYTES: u64 = 320 << 20;

/// The most bytes of charge an epoch may hold as a context of another shape is made, beside which
/// it then stays for as long as that one lives: a film's length, so that a 4K video's memory goes
/// back before a film of another size starts. Two decoders of 1080p and ten bits fit, or one and
/// several smaller ones, as a page of videos of several sizes has.
const BESIDE_MAX_BYTES: u64 = 128 << 20;

/// The bytes a decoder's context held on its own, apart from its surfaces and its config:
/// **measured** on the UHD Graphics 630 (vaon12, the churn test, potluck job 61642;
/// docs/video/vaapi.md, "A decoder's context is kept for a decoder of its shape"), DXGI's local
/// count of the process grew by 34,905,201 bytes for each 3840x2160 H.264 context kept with its
/// surfaces and config destroyed, [`CONTEXT_PIXELS`] coded pixels: 4.2 bytes a coded pixel.
const CONTEXT_BYTES: u64 = 34_905_201;

/// The coded pixels of the context [`CONTEXT_BYTES`] was measured for.
const CONTEXT_PIXELS: u64 = 3840 * 2160;

/// What a kept decoder's context of `width` by `height` coded pixels holds, charged against
/// [`IDLE_MAX_BYTES`]: its pool's `surfaces`, each of `bits_per_pixel` (its format's), and the
/// context's own allocations at [`CONTEXT_BYTES`] for [`CONTEXT_PIXELS`]. An estimate of what the
/// driver holds, not a bound of the GPU's memory. `u64::MAX`, never kept, for an empty size or
/// a charge past it.
pub(super) fn idle_charge(width: u32, height: u32, bits_per_pixel: u32, surfaces: usize) -> u64 {
    if width == 0 || height == 0 {
        return u64::MAX;
    }
    let pixels = u64::from(width) * u64::from(height);
    let pool = u64::try_from(surfaces)
        .ok()
        .and_then(|surfaces| {
            pixels
                .checked_mul(u64::from(bits_per_pixel))?
                .checked_mul(surfaces)
        })
        .map(|bits| bits.div_ceil(8));
    let own = pixels
        .checked_mul(CONTEXT_BYTES)
        .map(|bytes| bytes.div_ceil(CONTEXT_PIXELS));
    pool.zip(own)
        .and_then(|(pool, own)| pool.checked_add(own))
        .unwrap_or(u64::MAX)
}

/// What is kept while a context lives.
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
    /// Kept: another context lives.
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
            idle_owners: Vec::new(),
            idle_cost: None,
            taken_back: 0,
            epochs: 0,
        }
    }

    /// A decoder cache of the display `owner` held: while it is, the display's contexts kept when
    /// no context lives stay, an idle epoch. `cost` answers a context's display and its charge
    /// against [`IDLE_MAX_BYTES`].
    pub(super) fn hold_idle(&mut self, owner: Owner, cost: Charge<S>) {
        self.idle_owners.push(owner);
        self.idle_cost = Some(cost);
    }

    /// A decoder cache of `owner`'s let go: everything kept is made now, where no context lives
    /// and a context of the display's, which has no other cache, is among it.
    pub(super) fn release_idle(&mut self, owner: Owner) -> Asked<R, S> {
        if let Some(at) = self.idle_owners.iter().position(|by| *by == owner) {
            self.idle_owners.swap_remove(at);
        }
        self.keep_or_drain()
    }

    /// What is kept, made now before a context is made that takes none of it back, where no
    /// context lives and it holds more than [`BESIDE_MAX_BYTES`]; nothing otherwise.
    pub(super) fn make_room(&mut self) -> Vec<Kept<R, S>> {
        if self.live > 0
            || self
                .idle_total()
                .is_some_and(|bytes| bytes <= BESIDE_MAX_BYTES)
        {
            return Vec::new();
        }
        std::mem::take(&mut self.kept)
    }

    /// The idle epoch there is, by a name no other has: another once a context was taken back or
    /// let go since. `None` while a context lives, or nothing is kept.
    pub(super) fn idle_epoch(&self) -> Option<u64> {
        (self.live == 0 && !self.kept.is_empty()).then_some(self.epochs)
    }

    /// The end of the idle epoch `epoch`, where it is still the one there is: everything kept is
    /// made now.
    pub(super) fn expire(&mut self, epoch: u64) -> Vec<Kept<R, S>> {
        if self.idle_epoch() != Some(epoch) {
            return Vec::new();
        }
        std::mem::take(&mut self.kept)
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

    /// The teardown `kind`'s `release`, asked for: held while a context lives (a
    /// context's, while another does), else made now, behind what was kept before it once none
    /// does.
    pub(super) fn ask(&mut self, kind: Teardown, release: R) -> Asked<R, S> {
        if kind == Teardown::Context {
            return self.ended(Kept::Release(release));
        }
        self.held(Kept::Release(release))
    }

    /// A context let go that a context of its shape may take back: kept while another context
    /// lives, else made now, as [`Held::ask`] makes a context's teardown.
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
        self.taken_back += 1;
        Some(context)
    }

    /// How many contexts were taken back by a decoder of their shape ([`Held::take`]).
    pub(super) fn taken_back(&self) -> u64 {
        self.taken_back
    }

    /// The end of a context, `it`: kept while another lives, else made now behind what was kept.
    fn ended(&mut self, it: Kept<R, S>) -> Asked<R, S> {
        // A context not counted (none is) leaves the count at 0, not below it.
        self.live = self.live.saturating_sub(1);
        self.epochs += 1;
        self.held(it)
    }

    /// `it`: kept while a context lives, else made now behind what was kept.
    fn held(&mut self, it: Kept<R, S>) -> Asked<R, S> {
        self.kept.push(it);
        self.keep_or_drain()
    }

    /// Everything kept, made now where no context lives and no idle epoch holds it
    /// ([`Held::idle_fits`]); else kept.
    fn keep_or_drain(&mut self) -> Asked<R, S> {
        if self.live > 0 || self.idle_fits() {
            return Asked::Kept;
        }
        Asked::Now(std::mem::take(&mut self.kept))
    }

    /// Whether what is kept is an idle epoch within its bound: of at most [`IDLE_MAX_BYTES`]
    /// ([`Held::idle_total`]).
    fn idle_fits(&self) -> bool {
        self.idle_total()
            .is_some_and(|bytes| bytes <= IDLE_MAX_BYTES)
    }

    /// The charge of what is kept together, where an idle epoch may hold it: at least one context,
    /// contexts alone (a teardown held owns what no charge counts), each of a display whose decoder
    /// cache is held. `None` otherwise.
    fn idle_total(&self) -> Option<u64> {
        let cost = self.idle_cost?;
        let mut total = 0_u64;
        for it in &self.kept {
            let Kept::Context(kept) = it else {
                return None;
            };
            let (owner, bytes) = cost(kept);
            if !self.idle_owners.contains(&owner) {
                return None;
            }
            total = total.saturating_add(bytes);
        }
        (!self.kept.is_empty()).then_some(total)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Asked, BESIDE_MAX_BYTES, CONTEXT_BYTES, Held, IDLE_MAX_BYTES, Kept, Owner, Teardown,
        idle_charge,
    };

    type Counted = Held<u32, &'static str>;

    /// The tests' display, and another.
    const ONE: Owner = Owner::Display(1);
    const OTHER: Owner = Owner::Display(2);

    /// The surfaces a 4K decoder of ten bits is kept with at most ([`IDLE_MAX_BYTES`]).
    const POOL_4K: usize = 12;

    #[test]
    fn the_idle_charge_is_the_pools_surfaces_at_their_format_and_the_contexts_own() {
        // A 4K context alone is its measured bytes; each NV12 surface 12 bits a pixel.
        assert_eq!(idle_charge(3840, 2160, 12, 0), CONTEXT_BYTES);
        assert_eq!(
            idle_charge(3840, 2160, 12, 2),
            CONTEXT_BYTES + 2 * 3840 * 2160 * 3 / 2
        );
        // 1080p: a quarter of the context's bytes, rounded up, and P010's 24 bits a pixel.
        assert_eq!(
            idle_charge(1920, 1080, 24, 4),
            4 * 1920 * 1080 * 3 + CONTEXT_BYTES.div_ceil(4)
        );
        assert_eq!(idle_charge(u32::MAX, u32::MAX, 64, usize::MAX), u64::MAX);
        assert_eq!(idle_charge(0, 512, 12, 1), u64::MAX);
    }

    #[test]
    fn an_idle_epoch_keeps_at_most_its_bytes_then_makes_them_all_in_order() {
        let mut held = Counted::new();
        held.hold_idle(ONE, |_| (ONE, IDLE_MAX_BYTES / 40));
        let names: Vec<&'static str> = (0..=40)
            .map(|n| &*Box::leak(format!("decoder {n}").into_boxed_str()))
            .collect();
        let (cap, past) = names.split_at(40);
        for _ in cap {
            held.context_made();
        }
        // The cap's contexts let go one after another, the last with none living: the epoch
        // keeps them all, and one taken back and let go again is kept as well.
        for name in cap {
            assert_eq!(held.let_go(name), Asked::Kept);
        }
        assert_eq!(held.take(|name| *name == cap[0]), Some(cap[0]));
        assert_eq!(held.let_go(cap[0]), Asked::Kept, "an epoch at its bytes");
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
        assert_eq!(held.taken_back(), 1);
    }

    #[test]
    fn idle_byte_budget_is_shared_by_all_contexts_and_flushes_them_together() {
        const HALF: u64 = IDLE_MAX_BYTES / 2;
        let mut held = Held::<u32, u64>::new();
        held.hold_idle(ONE, |bytes| (ONE, *bytes));
        held.context_made();
        held.context_made();
        assert_eq!(held.let_go(HALF), Asked::Kept);
        assert_eq!(held.let_go(HALF), Asked::Kept);
        assert_eq!(held.take(|_| true), Some(HALF));
        assert_eq!(
            held.let_go(HALF + 1),
            Asked::Now(vec![Kept::Context(HALF), Kept::Context(HALF + 1)])
        );
    }

    /// A 4K decoder of ten bits a sample is kept with the surfaces it made, for the next video of
    /// its shape.
    #[test]
    fn a_4k_decoder_and_its_surfaces_fit_an_idle_epoch() {
        assert!(idle_charge(3840, 2160, 24, POOL_4K) <= IDLE_MAX_BYTES);
    }

    /// A context of another shape is made beside what is kept only where that is small: more goes
    /// first, as it would stay for as long as the new one lives.
    #[test]
    fn what_is_kept_goes_before_another_context_where_it_holds_much() {
        for (bytes, stays) in [(BESIDE_MAX_BYTES, true), (BESIDE_MAX_BYTES + 1, false)] {
            let mut held = Held::<u32, u64>::new();
            held.hold_idle(ONE, |bytes| (ONE, *bytes));
            held.context_made();
            assert_eq!(held.let_go(bytes), Asked::Kept);
            let goes = held.make_room();
            assert_eq!(goes.is_empty(), stays, "{bytes} bytes");
            held.context_made();
            assert_eq!(held.take(|_| true).is_some(), stays);
            // Beside a live context nothing goes, however much it holds.
            held.context_made();
            assert_eq!(held.let_go(IDLE_MAX_BYTES), Asked::Kept);
            assert_eq!(held.make_room(), []);
        }
    }

    /// An idle epoch's end lets go of what is kept, but not where a decoder was taken back or let
    /// go since it began.
    #[test]
    fn an_idle_epoch_ends_once_and_only_as_the_one_it_was() {
        let mut held = Counted::new();
        assert_eq!(held.idle_epoch(), None);
        held.hold_idle(ONE, |_| (ONE, 1));
        held.context_made();
        assert_eq!(held.let_go("decoder"), Asked::Kept);
        let first = held.idle_epoch().expect("an idle epoch");
        assert_eq!(held.take(|_| true), Some("decoder"));
        assert_eq!(held.idle_epoch(), None, "a context lives");
        assert_eq!(held.expire(first), []);
        assert_eq!(held.let_go("decoder"), Asked::Kept);
        assert_eq!(held.expire(first), [], "another epoch");
        let next = held.idle_epoch().expect("an idle epoch");
        assert_eq!(held.expire(next), [Kept::Context("decoder")]);
        assert_eq!(held.idle_epoch(), None);
    }

    #[test]
    fn an_idle_owner_keeps_the_last_decoder_for_reuse_then_drains_on_drop() {
        let mut held = Counted::new();
        held.hold_idle(ONE, |_| (ONE, 1));
        held.context_made();
        assert_eq!(held.let_go("decoder"), Asked::Kept);
        assert_eq!(held.take(|value| *value == "decoder"), Some("decoder"));
        assert_eq!(held.let_go("decoder"), Asked::Kept);
        assert_eq!(
            held.release_idle(ONE),
            Asked::Now(vec![Kept::Context("decoder")])
        );
    }

    #[test]
    fn releasing_an_idle_owner_waits_for_every_live_context() {
        let mut held = Counted::new();
        held.hold_idle(ONE, |_| (ONE, 1));
        held.context_made();
        held.context_made();
        assert_eq!(held.let_go("first"), Asked::Kept);
        assert_eq!(held.release_idle(ONE), Asked::Kept);
        assert_eq!(
            held.let_go("last"),
            Asked::Now(vec![Kept::Context("first"), Kept::Context("last")])
        );
    }

    #[test]
    fn teardowns_held_while_a_context_lives_are_made_with_it_in_order_despite_a_cache() {
        let mut held = Counted::new();
        held.hold_idle(ONE, |_| (ONE, 1));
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
        held.hold_idle(ONE, |bytes| (ONE, *bytes));
        held.context_made();
        assert_eq!(
            held.let_go(IDLE_MAX_BYTES + 1),
            Asked::Now(vec![Kept::Context(IDLE_MAX_BYTES + 1)])
        );
    }

    #[test]
    fn idle_releases_without_a_reusable_context_are_not_kept() {
        let mut held = Counted::new();
        held.hold_idle(ONE, |_| (ONE, 1));
        held.context_made();
        assert_eq!(
            held.ask(Teardown::Context, 4),
            Asked::Now(vec![Kept::Release(4)])
        );
    }

    #[test]
    fn idle_epochs_with_uncharged_teardown_resources_are_drained() {
        let mut held = Counted::new();
        held.hold_idle(ONE, |_| (ONE, 1));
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
        held.hold_idle(ONE, |_| (ONE, 1));
        held.hold_idle(ONE, |_| (ONE, 1));
        held.context_made();
        assert_eq!(held.let_go("decoder"), Asked::Kept);
        assert_eq!(held.release_idle(ONE), Asked::Kept);
        assert_eq!(
            held.release_idle(ONE),
            Asked::Now(vec![Kept::Context("decoder")])
        );
    }

    /// Two displays of one process, as two of its devices have: a cache let go takes the contexts
    /// of its own display, and those of a display whose cache is held stay.
    #[test]
    fn a_displays_idle_contexts_go_with_its_own_cache() {
        let mut held = Held::<u32, (Owner, u64)>::new();
        held.hold_idle(ONE, |kept| *kept);
        held.hold_idle(OTHER, |kept| *kept);
        held.context_made();
        assert_eq!(held.let_go((ONE, 1)), Asked::Kept);
        assert_eq!(held.release_idle(OTHER), Asked::Kept, "none of its own");
        held.hold_idle(OTHER, |kept| *kept);
        assert_eq!(
            held.release_idle(ONE),
            Asked::Now(vec![Kept::Context((ONE, 1))])
        );
        held.context_made();
        assert_eq!(
            held.let_go((ONE, 1)),
            Asked::Now(vec![Kept::Context((ONE, 1))]),
            "a display whose cache is let go"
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
