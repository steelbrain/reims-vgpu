//! The sessions of dropped encoders kept open, and when each is closed.
//!
//! radeonsi's VCN hangs at the first picture of an encode session begun after the last one
//! that ran was closed (docs/video/bugs.md, U27); a session closed once another has begun,
//! and followed by a picture of that other, does not lead to it. So a dropped session is kept
//! open ([`Kept::keep`]) until another on its render node codes a picture after its first,
//! which follows the close ([`Kept::code`]).
//!
//! An app that makes a session for each picture (a still a file, a thumbnail) codes no second
//! picture in any. So a session's first picture too closes the kept ones, where they are
//! [`MOST_KEPT`] or hold [`MOST_KEPT_BYTES`]: it is coded, they are closed, and it is coded
//! again in its place, which follows the closes as a second picture does. What is kept is then
//! at most [`MOST_KEPT`] sessions a node, and under [`MOST_KEPT_BYTES`] and one session more,
//! but for those of encoders that live at once.
//!
//! Closing the oldest kept session alone, with no picture after it, would not do: the closed
//! session would be the last the VCN ran as the next one begins, which is how U27's hang is
//! read (a reading of its measurements, not measured itself). Nor are kept sessions given to
//! new encoders of the same shape: stills of differing sizes would pile up all the same, and
//! a new stream would start with the driver's rate control where the last one left it, whose
//! effect is not measured.

use crate::core::sync::Mutex;

/// Ours: the kept sessions of a node at which a session's first picture closes them.
pub(super) const MOST_KEPT: usize = 8;

/// Ours: the bytes the kept sessions of a node hold at which a session's first picture closes
/// them.
pub(super) const MOST_KEPT_BYTES: usize = 64 << 20;

/// How far the driver's session of an encoder is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Stage {
    /// The driver was given no picture of it: it has begun nothing on the VCN, and its end
    /// submits nothing (`radeon_enc_destroy`, **read** in Mesa 26.3.2).
    #[default]
    New,
    /// It was given a picture, and none came out yet: the VCN's session is begun, whatever the
    /// driver answers for the picture, so the encoder's end would close it there.
    Begun,
    /// A picture of it came out.
    Coded,
}

/// Sessions kept open, each with its display's render node and the bytes it holds.
pub(super) struct Kept<S>(Mutex<Vec<(String, usize, S)>>);

impl<S> Kept<S> {
    pub(super) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// Takes `session` of render node `node`, whose encoder is gone, at `stage`, holding `bytes`:
    /// kept where it was begun on the VCN, else closed now.
    pub(super) fn keep(&self, node: &str, bytes: usize, stage: Stage, session: S) {
        if stage != Stage::New {
            self.0.lock().push((node.to_owned(), bytes, session));
        }
    }

    /// Codes a picture with `code` on a session of `node` at `stage`, which it moves on, and
    /// closes the kept sessions where that is safe (module docs): `code` is called
    /// again for the same picture where its first coding closes them, and its last answer is
    /// the picture's.
    pub(super) fn code<T, E>(
        &self,
        node: &str,
        stage: &mut Stage,
        mut code: impl FnMut() -> Result<T, E>,
    ) -> Result<T, E> {
        if *stage != Stage::Coded {
            // Before the driver has it: a picture that fails has begun the session too.
            *stage = Stage::Begun;
            let coded = code()?;
            *stage = Stage::Coded;
            if !self.full(node) {
                return Ok(coded);
            }
        }
        self.close(node);
        code()
    }

    /// Whether `node`'s kept sessions are as many, or hold as much, as is kept.
    fn full(&self, node: &str) -> bool {
        let kept = self.0.lock();
        let bytes = || kept.iter().filter(|(n, ..)| n == node).map(|(_, b, _)| *b);
        bytes().count() >= MOST_KEPT || bytes().sum::<usize>() >= MOST_KEPT_BYTES
    }

    /// How many sessions of `node` are kept.
    #[cfg(all(test, unix))]
    pub(super) fn count(&self, node: &str) -> usize {
        self.0.lock().iter().filter(|(n, ..)| n == node).count()
    }

    /// Closes `node`'s kept sessions, with the lock let go.
    fn close(&self, node: &str) {
        let closed: Vec<_> = {
            let mut kept = self.0.lock();
            let (closed, left) = std::mem::take(&mut *kept)
                .into_iter()
                .partition(|(n, ..)| n == node);
            *kept = left;
            closed
        };
        drop(closed);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    /// A VCN as U27 shows it: which sessions are open, and the one it ran last, a close
    /// included.
    #[derive(Default)]
    struct Vcn {
        open: Vec<usize>,
        ran: Option<usize>,
        most_open: usize,
        codings: usize,
    }

    /// A session of `vcn`'s, begun with its first picture and closed as it drops.
    struct Session {
        vcn: Arc<Mutex<Vcn>>,
        number: usize,
        begun: bool,
    }

    impl Session {
        fn new(vcn: &Arc<Mutex<Vcn>>, number: usize) -> Self {
            Self {
                vcn: Arc::clone(vcn),
                number,
                begun: false,
            }
        }

        /// A picture the driver begins the session for and answers as failed.
        fn fail(&mut self) -> Result<usize, String> {
            self.code().and(Err("the picture failed".to_owned()))
        }

        /// Codes a picture: a hang where the session begins after a closed one ran last.
        fn code(&mut self) -> Result<usize, String> {
            let mut vcn = self.vcn.lock();
            if !self.begun {
                if let Some(ran) = vcn.ran.filter(|ran| !vcn.open.contains(ran)) {
                    return Err(format!(
                        "session {} hangs: {ran} ran last and is closed",
                        self.number
                    ));
                }
                vcn.open.push(self.number);
                vcn.most_open = vcn.most_open.max(vcn.open.len());
                self.begun = true;
            }
            vcn.ran = Some(self.number);
            vcn.codings += 1;
            Ok(vcn.codings)
        }
    }

    impl Drop for Session {
        fn drop(&mut self) {
            if self.begun {
                let mut vcn = self.vcn.lock();
                vcn.open.retain(|n| *n != self.number);
                vcn.ran = Some(self.number);
            }
        }
    }

    /// `sessions` encoders made one after another on one node, each coding `pictures` pictures
    /// and holding `bytes`, and dropped: what the VCN saw.
    fn one_after_another(sessions: usize, pictures: usize, bytes: usize) -> Vcn {
        let (vcn, kept) = (Arc::new(Mutex::new(Vcn::default())), Kept::new());
        for number in 0..sessions {
            let (mut session, mut stage) = (Session::new(&vcn, number), Stage::New);
            for _ in 0..pictures {
                kept.code("node", &mut stage, || session.code())
                    .unwrap_or_else(|e| panic!("{e}"));
            }
            kept.keep("node", bytes, stage, session);
        }
        std::mem::take(&mut *vcn.lock())
    }

    /// An app that codes one picture a session, 200 times over, piles up no sessions, and hangs
    /// no VCN; each run of [`MOST_KEPT`] sessions costs one more coding.
    #[test]
    fn sessions_of_one_picture_each_do_not_pile_up() {
        let seen = one_after_another(200, 1, 1 << 20);
        assert!(seen.most_open <= MOST_KEPT + 1, "{} open", seen.most_open);
        assert!(
            seen.codings <= 200 + 200 / MOST_KEPT,
            "{} codings",
            seen.codings
        );
    }

    /// Large sessions of one picture each are kept by their bytes, not their number.
    #[test]
    fn large_sessions_of_one_picture_each_are_kept_by_their_bytes() {
        let seen = one_after_another(50, 1, MOST_KEPT_BYTES / 2 + 1);
        assert_eq!(seen.most_open, 3, "two kept, and the one that codes");
    }

    /// A session that codes on closes those kept before it, and codes each picture once.
    #[test]
    fn a_second_picture_closes_the_kept_sessions() {
        let seen = one_after_another(50, 4, MOST_KEPT_BYTES / 2);
        assert_eq!((seen.most_open, seen.codings), (2, 200));
    }

    /// A session on one node closes none of another's.
    #[test]
    fn another_nodes_sessions_stay_open() {
        let (vcn, kept) = (Arc::new(Mutex::new(Vcn::default())), Kept::new());
        let mut far = Session::new(&vcn, 0);
        far.code().expect("the first session's picture");
        kept.keep("far", MOST_KEPT_BYTES, Stage::Coded, far);
        let (mut near, mut stage) = (Session::new(&vcn, 1), Stage::New);
        for _ in 0..2 {
            kept.code("near", &mut stage, || near.code())
                .expect("the other node's pictures");
        }
        assert_eq!(vcn.lock().open, [0, 1]);
    }

    /// A session whose first picture failed has begun on the VCN all the same: it stays open, and
    /// the next one codes. One given no picture has not, and is let go at once.
    #[test]
    fn a_session_whose_first_picture_failed_stays_open() {
        let (vcn, kept) = (Arc::new(Mutex::new(Vcn::default())), Kept::new());
        let (mut failed, mut stage) = (Session::new(&vcn, 0), Stage::New);
        kept.code("node", &mut stage, || failed.fail())
            .expect_err("a picture the driver failed");
        kept.keep("node", 1, stage, failed);
        assert_eq!(vcn.lock().open, [0]);
        kept.keep("node", 1, Stage::New, Session::new(&vcn, 1));
        assert_eq!(kept.count("node"), 1);
        let (mut next, mut stage) = (Session::new(&vcn, 2), Stage::New);
        for _ in 0..2 {
            kept.code("node", &mut stage, || next.code())
                .expect("the next session's pictures");
        }
        assert_eq!(vcn.lock().open, [2], "the failed one closed, behind it");
    }
}
