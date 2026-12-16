//! A compositor that stands in for the host's behind the plane's seam ([`super::DirectPlane`]),
//! for the tests: the test scripts what it lists and answers (its globals, its feedback, whether
//! it imports a buffer), signals each release point when it chooses ([`StandIn::release`]), and
//! reads back every request the plane made of it, in order ([`StandIn::requests`]).

use std::os::fd::BorrowedFd;
use std::sync::Arc;
use std::task::Poll;

use reims_vgpu_vulkan::core::sync::{Mutex, MutexGuard};

use super::{BufferId, DirectPlane, Feedback, PlaneLayout, Presented, Taken};

/// A request the plane made of the stand-in, in the order made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    /// A buffer's import asked, by the number it got.
    Import(BufferId, PlaneLayout),
    /// A buffer's import answered `failed`, the buffer let go of.
    Failed(BufferId),
    /// A buffer shown at a size, with its release point.
    Show {
        /// The buffer.
        id: BufferId,
        /// The size it is scaled to.
        size: (u32, u32),
        /// Its release point.
        point: u64,
    },
    /// The buffer shown taken off.
    Detach,
    /// The plane's surface unmapped at once.
    Unmap,
    /// A release point the host signalled itself.
    Forced {
        /// The buffer.
        id: BufferId,
        /// The point.
        point: u64,
    },
    /// A buffer let go of.
    Forget(BufferId),
}

/// What the stand-in lists, answers and was asked.
#[derive(Debug, Default)]
pub struct State {
    /// What it does not list, where it lacks a global: `ready`'s answer.
    pub missing: Option<String>,
    /// It has not yet sent its globals: `ready` answers `Pending`.
    pub globals_unsent: bool,
    /// The feedback it has sent for the plane's surface.
    pub feedback: Option<Feedback>,
    /// The events it sent that the plane has not taken, until the plane takes its events
    /// (`take_events`, or a call that takes them, `feedback` and `imported`): one a feedback sent
    /// anew, its format table's, each a file.
    pub untaken: u64,
    /// The plane's commits it said it presented that the plane has not taken
    /// ([`StandIn::present`]), until `take_events`.
    pub presented: Presented,
    /// It refuses every import (`failed`).
    pub refuses_imports: bool,
    /// It has not yet answered the imports asked: `imported` answers `Pending`.
    pub imports_unanswered: bool,
    /// The requests made of it, in order.
    pub requests: Vec<Request>,
    /// How many calls the plane made of it, of every kind: its readiness, feedback and releases
    /// asked as well as its requests.
    pub calls: u64,
    /// Each buffer's release timeline: its last point signalled, and its last point handed out.
    timelines: Vec<(u64, u64)>,
}

/// The stand-in, shared between the test and the planes it makes.
#[derive(Clone, Debug, Default)]
pub struct StandIn(Arc<Mutex<State>>);

impl StandIn {
    /// A stand-in that lists every global, and has sent `feedback`.
    pub fn new(feedback: Feedback) -> StandIn {
        let stand_in = StandIn::default();
        stand_in.state().feedback = Some(feedback);
        stand_in
    }

    /// Its state, for the test to script or read.
    pub fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock()
    }

    /// A plane over it.
    pub fn plane(&self) -> Box<dyn DirectPlane> {
        Box::new(Plane {
            stand_in: self.clone(),
            feedback: None,
        })
    }

    /// The compositor sends `feedback` anew, a change for the plane: its serial is the next.
    pub fn send_feedback(&self, mut feedback: Feedback) {
        let mut state = self.state();
        feedback.serial = state.feedback.as_ref().map_or(1, |f| f.serial + 1);
        state.feedback = Some(feedback);
        state.untaken += 1;
    }

    /// The compositor presents a commit of the plane's, `nanos` after the commit.
    pub fn present(&self, nanos: u64) {
        self.state().presented.add(nanos);
    }

    /// The compositor signals `id`'s release `point`.
    pub fn release(&self, id: BufferId, point: u64) {
        let mut state = self.state();
        if let Some(timeline) = state.timelines.get_mut(id as usize) {
            timeline.0 = timeline.0.max(point);
        }
    }

    /// The release points handed out and not yet signalled, by buffer.
    pub fn held(&self) -> Vec<(BufferId, u64)> {
        let state = self.state();
        (state.timelines.iter().enumerate())
            .filter(|(_, (signalled, last))| signalled < last)
            .map(|(id, &(_, last))| (BufferId::try_from(id).unwrap_or(BufferId::MAX), last))
            .collect()
    }

    /// The requests made of it so far, in order.
    pub fn requests(&self) -> Vec<Request> {
        self.state().requests.clone()
    }
}

/// A plane over the stand-in.
struct Plane {
    /// The stand-in.
    stand_in: StandIn,
    /// Its feedback as last taken.
    feedback: Option<Feedback>,
}

impl DirectPlane for Plane {
    fn ready(&mut self) -> Poll<Result<(), String>> {
        let mut state = self.stand_in.state();
        state.calls += 1;
        if state.globals_unsent {
            return Poll::Pending;
        }
        Poll::Ready(state.missing.clone().map_or(Ok(()), Err))
    }

    fn feedback(&mut self) -> Option<&Feedback> {
        self.take_events();
        self.feedback.clone_from(&self.stand_in.state().feedback);
        self.feedback.as_ref()
    }

    fn take_events(&mut self) -> Taken {
        let mut state = self.stand_in.state();
        state.calls += 1;
        let n = std::mem::take(&mut state.untaken);
        let presented = std::mem::take(&mut state.presented);
        Taken {
            events: n + presented.count,
            tables: n,
            presented,
        }
    }

    fn import(&mut self, _fd: BorrowedFd<'_>, layout: &PlaneLayout) -> Result<BufferId, String> {
        let mut state = self.stand_in.state();
        state.calls += 1;
        let id = BufferId::try_from(state.timelines.len()).unwrap_or(BufferId::MAX);
        state.timelines.push((0, 0));
        state.requests.push(Request::Import(id, *layout));
        Ok(id)
    }

    fn imported(&mut self, id: BufferId) -> Poll<Result<(), String>> {
        self.take_events();
        let mut state = self.stand_in.state();
        if state.imports_unanswered {
            Poll::Pending
        } else if state.refuses_imports {
            state.requests.push(Request::Failed(id));
            Poll::Ready(Err("the stand-in refuses every import".into()))
        } else {
            Poll::Ready(Ok(()))
        }
    }

    fn show(&mut self, id: BufferId, size: (u32, u32)) -> Option<u64> {
        let mut state = self.stand_in.state();
        state.calls += 1;
        let timeline = state.timelines.get_mut(id as usize)?;
        timeline.1 += 1;
        let point = timeline.1;
        state.requests.push(Request::Show { id, size, point });
        Some(point)
    }

    fn released(&mut self, id: BufferId, point: u64) -> bool {
        self.stand_in.state().calls += 1;
        let state = self.stand_in.state();
        state
            .timelines
            .get(id as usize)
            .is_some_and(|&(signalled, _)| signalled >= point)
    }

    fn force_release(&mut self, id: BufferId, point: u64) {
        let mut state = self.stand_in.state();
        state.calls += 1;
        if let Some(timeline) = state.timelines.get_mut(id as usize) {
            timeline.0 = timeline.0.max(point);
        }
        state.requests.push(Request::Forced { id, point });
    }

    fn detach(&mut self) {
        let mut state = self.stand_in.state();
        state.calls += 1;
        state.requests.push(Request::Detach);
    }

    fn unmap(&mut self) {
        let mut state = self.stand_in.state();
        state.calls += 1;
        state.requests.push(Request::Unmap);
    }

    fn forget(&mut self, id: BufferId) {
        let mut state = self.stand_in.state();
        state.calls += 1;
        state.requests.push(Request::Forget(id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::{Tranche, XRGB8888};

    /// A layout of 8 × 4 XRGB8888.
    const LAYOUT: PlaneLayout = PlaneLayout::single(XRGB8888, 0, (8, 4), (0, 32));

    /// A file to stand for a dma-buf.
    fn file() -> std::fs::File {
        std::fs::File::open("/dev/null").expect("/dev/null")
    }

    /// The stand-in answers as scripted, its globals and imports at once or not yet, hands out a
    /// release point a show, takes a release only from the test or the host's force, and records
    /// every request in order
    #[test]
    fn the_stand_in_answers_as_scripted_and_records_each_request() {
        use std::os::fd::AsFd as _;
        let feedback = Feedback {
            main_device: (226, 128),
            tranches: vec![Tranche {
                device: (226, 128),
                formats: vec![(XRGB8888, 0)],
                scanout: false,
            }],
            serial: 1,
        };
        let stand_in = StandIn::new(feedback.clone());
        let mut plane = stand_in.plane();
        assert_eq!(plane.ready(), Poll::Ready(Ok(())));
        assert_eq!(plane.feedback(), Some(&feedback));
        let file = file();
        let a = plane.import(file.as_fd(), &LAYOUT).expect("asked");
        let b = plane.import(file.as_fd(), &LAYOUT).expect("asked");
        assert_eq!(plane.imported(a), Poll::Ready(Ok(())));
        assert_eq!(plane.show(a, (8, 4)), Some(1));
        assert_eq!(plane.show(b, (8, 4)), Some(1));
        assert_eq!(plane.show(a, (8, 4)), Some(2));
        assert_eq!(stand_in.held(), [(a, 2), (b, 1)]);
        assert!(!plane.released(a, 1));
        stand_in.release(a, 1);
        assert!(plane.released(a, 1) && !plane.released(a, 2));
        plane.detach();
        plane.unmap();
        plane.force_release(b, 1);
        assert!(plane.released(b, 1));
        plane.forget(b);
        assert_eq!(
            stand_in.requests(),
            [
                Request::Import(a, LAYOUT),
                Request::Import(b, LAYOUT),
                Request::Show {
                    id: a,
                    size: (8, 4),
                    point: 1
                },
                Request::Show {
                    id: b,
                    size: (8, 4),
                    point: 1
                },
                Request::Show {
                    id: a,
                    size: (8, 4),
                    point: 2
                },
                Request::Detach,
                Request::Unmap,
                Request::Forced { id: b, point: 1 },
                Request::Forget(b),
            ]
        );
        stand_in.send_feedback(Feedback::default());
        assert_eq!(plane.feedback().map(|f| f.serial), Some(2), "a change");
        stand_in.state().missing = Some("wp_viewporter".into());
        assert!(matches!(plane.ready(), Poll::Ready(Err(_))));
        stand_in.state().globals_unsent = true;
        assert_eq!(plane.ready(), Poll::Pending);
        stand_in.state().imports_unanswered = true;
        let c = plane.import(file.as_fd(), &LAYOUT).expect("asked");
        assert_eq!(plane.imported(c), Poll::Pending);
        stand_in.state().imports_unanswered = false;
        stand_in.state().refuses_imports = true;
        assert!(matches!(plane.imported(c), Poll::Ready(Err(_))));
        assert_eq!(stand_in.requests().last(), Some(&Request::Failed(c)));
    }
}
