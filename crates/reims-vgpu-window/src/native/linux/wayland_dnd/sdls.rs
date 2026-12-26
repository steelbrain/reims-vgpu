//! A host drag that came to SDL's own data device and not to this module's ([`super`] says where a
//! compositor does that). SDL accepts it, reads its files as they drop and tells the source that
//! they were copied, so they must reach the launcher: it hears of the drag as it drops, an enter
//! with the files and the drop at once. It has no say while such a drag is held, and the person sees
//! it accepted wherever it is over the window.
//!
//! Where a drag comes to both data devices, SDL's events of it are passed over.

use std::ffi::CStr;

use sdl3_sys::everything::{
    SDL_EVENT_DROP_BEGIN, SDL_EVENT_DROP_COMPLETE, SDL_EVENT_DROP_FILE, SDL_EVENT_DROP_POSITION,
    SDL_EVENT_DROP_TEXT, SDL_Event, SDL_EventType,
};

use super::{Incoming, PATHS_MAX, WaylandDnd, post_event, with_dnd_mut};
use crate::host_drag::DragPhase;
use crate::sdl::shell;

/// A drag SDL tells of.
#[derive(Debug, Default)]
pub(super) struct SdlsDrag {
    /// SDL's ID of the window it is over.
    window: u32,
    /// Where it is over the window, in SDL's units.
    at: (f32, f32),
    /// The files it dropped.
    files: Vec<String>,
    /// Whether it dropped files, all of them told.
    dropped: bool,
    /// Whether this module's data device has the drag too.
    pub(super) ours: bool,
}

/// Takes an event of SDL's own drops: whether `event` is one.
pub(crate) fn event(event: &SDL_Event) -> bool {
    // SAFETY: every event starts with its type.
    let kind = SDL_EventType(unsafe { event.r#type });
    let drops = [
        SDL_EVENT_DROP_BEGIN,
        SDL_EVENT_DROP_COMPLETE,
        SDL_EVENT_DROP_FILE,
        SDL_EVENT_DROP_POSITION,
        SDL_EVENT_DROP_TEXT,
    ];
    if !drops.contains(&kind) {
        return false;
    }
    // SAFETY: a drop's event, whose text is null or a string of SDL's that outlives the dispatch.
    let (window, at, text) = unsafe {
        let drop = event.drop;
        let text = (!drop.data.is_null()).then(|| CStr::from_ptr(drop.data));
        (drop.windowID.0, (drop.x, drop.y), text)
    };
    let file = text.and_then(|text| text.to_str().ok());
    with_dnd_mut(|dnd| dnd.sdls_event(kind, window, at, file));
    true
}

impl WaylandDnd {
    /// SDL's event `kind` of a drag over its window `window`, at `at`, with the file it names.
    fn sdls_event(&mut self, kind: SDL_EventType, window: u32, at: (f32, f32), file: Option<&str>) {
        if kind == SDL_EVENT_DROP_BEGIN {
            self.sdls = Some(SdlsDrag {
                window,
                ours: self.drag_offer.is_some() || self.incoming.is_some(),
                ..SdlsDrag::default()
            });
        }
        let Some(drag) = self.sdls.as_mut().filter(|drag| !drag.dropped) else {
            return;
        };
        match kind {
            SDL_EVENT_DROP_POSITION => drag.at = at,
            SDL_EVENT_DROP_FILE => {
                drag.files
                    .extend(file.filter(|f| f.starts_with('/')).map(str::to_owned));
            }
            // The drag left where it dropped no file.
            SDL_EVENT_DROP_COMPLETE if drag.files.is_empty() => self.sdls = None,
            SDL_EVENT_DROP_COMPLETE => drag.dropped = true,
            _ => {}
        }
    }

    /// Tells the launcher of a drag that SDL alone took, once it dropped, this module's own queue
    /// dispatched first.
    pub(super) fn take_sdls_drop(&mut self) {
        let Some(drag) = self.sdls.take_if(|drag| drag.dropped) else {
            return;
        };
        let place = |id| {
            let at = (f64::from(drag.at.0), f64::from(drag.at.1));
            shell::drag_point(id, at)
        };
        if let Some(id) = shell::window_of(drag.window)
            && let Some(position) = place(id)
        {
            self.sdls_dropped(drag, id, position);
        }
    }

    /// Tells the launcher of `drag`, dropped on window `id` at `position`: whether it did.
    fn sdls_dropped(&mut self, drag: SdlsDrag, id: u64, position: (u32, f64, f64, bool)) -> bool {
        let target = self
            .windows
            .values()
            .find(|entry| entry.window_id == id)
            .and_then(|entry| entry.target.as_ref());
        let Some(target) = target.filter(|_| !drag.ours) else {
            return false;
        };
        if !position.3 || drag.files.len() > PATHS_MAX {
            log::warn!(
                "window {id}: files dropped beside the image, or more than {PATHS_MAX}, are not taken"
            );
            return false;
        }
        let active = Incoming {
            session: self.sessions.enter().0,
            window_id: id,
            url: target.url.clone(),
            token: target.token.clone(),
            offer: std::ptr::null_mut(),
            enter_serial: 0,
            invalid: false,
            enter_posted: true,
            offers: Some(true),
            dropped_at: None,
            paths: None,
            read_fd: None,
            read_buf: Vec::new(),
            position,
            last_over_at: None,
        };
        // The launcher that refuses the enter is sent no drop.
        let session = active.session;
        post_event(&active, session, DragPhase::Enter, position, drag.files);
        post_event(&active, session, DragPhase::Drop, position, Vec::new());
        self.sessions.drop_active();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::test_dnd;
    use super::*;

    /// A drag that comes to SDL's data device alone is the launcher's once it drops, files and all;
    /// one that comes to both is not told twice, whichever hears of it first; and one that leaves,
    /// or drops beside the image, is not told.
    #[test]
    fn a_drop_that_sdl_alone_has_reaches_the_launcher() {
        const INSIDE: (u32, f64, f64, bool) = (0, 0.5, 0.5, true);
        let drop = |dnd: &mut WaylandDnd, ours: bool| {
            dnd.sdls_event(SDL_EVENT_DROP_BEGIN, 3, (0.0, 0.0), None);
            dnd.sdls_event(SDL_EVENT_DROP_POSITION, 3, (8.0, 9.0), None);
            if ours {
                // A window of no guest's: declined, and a drag of this module's data device's.
                dnd.enter(1, std::ptr::null_mut(), 0, 0, 0x20 as *mut _);
            }
            for file in ["/a b", "relative", "/c"] {
                dnd.sdls_event(SDL_EVENT_DROP_FILE, 3, (8.0, 9.0), Some(file));
            }
            assert!(!dnd.sdls.as_ref().unwrap().dropped);
            dnd.sdls_event(SDL_EVENT_DROP_COMPLETE, 3, (0.0, 0.0), None);
            dnd.sdls.take().unwrap()
        };

        let (mut dnd, _, _) = test_dnd();
        let drag = drop(&mut dnd, false);
        assert_eq!((drag.window, drag.at), (3, (8.0, 9.0)));
        assert_eq!(drag.files, ["/a b", "/c"]);
        assert!(dnd.sdls_dropped(drag, 7, INSIDE));

        let drag = drop(&mut dnd, false);
        assert!(!dnd.sdls_dropped(drag, 7, (0, 0.0, 0.5, false)), "beside");
        let drag = drop(&mut dnd, false);
        assert!(!dnd.sdls_dropped(drag, 8, INSIDE), "no such window");

        // This module's data device hears of it after SDL's, then before.
        let drag = drop(&mut dnd, true);
        assert!(!dnd.sdls_dropped(drag, 7, INSIDE), "ours, second");
        assert!(dnd.drag_offer.is_some());
        let drag = drop(&mut dnd, false);
        assert!(!dnd.sdls_dropped(drag, 7, INSIDE), "ours, first");

        dnd.sdls_event(SDL_EVENT_DROP_BEGIN, 3, (0.0, 0.0), None);
        dnd.sdls_event(SDL_EVENT_DROP_COMPLETE, 3, (0.0, 0.0), None);
        assert!(dnd.sdls.is_none(), "it left");
    }
}
