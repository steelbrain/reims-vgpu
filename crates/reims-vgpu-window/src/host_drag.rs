//! Live host-drag events of a window that owns a real OS drop target.
//!
//! A host drag over a guest window is a conversation, not one event at its end: the window tells the
//! host when files enter it, where each move is, when they leave and where they drop. The events go
//! over the loopback endpoint `REIMS_VGPU_WINDOW_HOST_DRAG_URL`, each a tiny JSON object. One worker
//! thread sends them in order. An enter, a leave or a drop always waits its turn, so that every drag
//! the launcher hears of ends for it; a move that waits gives way to the next one.
//!
//! The window's thread waits for none of them: a host drag's source is told of a copy as the files
//! drop ([`offered`]), before the launcher has the drop. What the launcher answers decides two
//! things alone. An enter it refuses, or that reaches no launcher, ends its part in that drag: the
//! window offers the drag nothing from then on, so that the person sees the files refused. A drop's
//! answer names the effect, `copy`, `move`, `link` or `none`: where it names none or fails, the log
//! says so. The person saw the files taken and they do not arrive: the launcher, which alone knows,
//! tells them.

use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::core::sync::{Condvar, Mutex};
use reims_vgpu_vulkan::core::work::spawn_named;
use reims_vgpu_vulkan::os::{OsClock, OsThreads};

use crate::env::HostDragToken;

/// The live host-drag endpoint: a loopback port and the path posted to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HostDragUrl {
    /// The loopback port.
    pub(crate) port: u16,
    /// The path posted to, from its `/`.
    pub(crate) path: String,
}

/// The endpoint `value` names: `http://127.0.0.1:<port>/<path>` and nothing else - the literal
/// loopback address (no `localhost`, no other host), plain http, a port in 1..=65535 and a path
/// from `/`, with no query, fragment or space in it. `None` for any other value.
pub(crate) fn parse_host_drag_url(value: &str) -> Option<HostDragUrl> {
    let rest = value.trim().strip_prefix("http://127.0.0.1:")?;
    let (port, path) = rest.split_once('/')?;
    if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port: u16 = port.parse().ok()?;
    if port == 0 {
        return None;
    }
    let path = format!("/{path}");
    if path
        .chars()
        .any(|c| c.is_control() || c == ' ' || c == '?' || c == '#')
    {
        return None;
    }
    Some(HostDragUrl { port, path })
}

/// `text` as a JSON string: `"` and `\` escaped, newline, carriage return and tab as `\n`,
/// `\r` and `\t`, other controls below 0x20 as `\u00XX`, and everything else (non-ASCII
/// included) as it is.
pub(crate) fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", u32::from(c)));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A finite `value` as JSON writes it, else 0 (a payload's fractions are held at 0..1 already).
pub(crate) fn json_number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "0".to_owned()
    }
}

/// The most of an answer read, in bytes.
const ANSWER_MAX: usize = 4096;

/// How long an event may take in all, from its connect to its answer.
const DEADLINE: Duration = Duration::from_secs(2);

/// How long a drop may take, whose answer may wait for the guest's side of it.
const DROP_DEADLINE: Duration = Duration::from_secs(10);

/// The session whose enter was refused last, 0 for none ([`refused`]).
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// The worker's stack.
const STACK: usize = 1024 * 1024;

/// Whether a drop's answer names an effect other than `none`, which says that the launcher took the
/// files; `None` where it names none of the four.
fn taken(body: &str) -> Option<bool> {
    let names = |effect: &str| body.contains(&format!("\"{effect}\""));
    if ["copy", "move", "link"].into_iter().any(names) {
        Some(true)
    } else {
        names("none").then_some(false)
    }
}

/// Whether the launcher refused session `session`'s enter, or none was there to take it: it has no
/// part in that drag.
fn refused(session: u64) -> bool {
    session == REFUSED.load(Ordering::Acquire)
}

/// Whether the drag `session` is offered a copy: while the pointer is over the guest image, and
/// the launcher has not refused the drag.
pub(crate) fn offered(session: u64, in_image: bool) -> bool {
    in_image && !refused(session)
}

/// One moment of a host drag over a guest window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DragPhase {
    /// Files entered the window: `paths` are the host files they carry.
    Enter,
    /// The pointer moved over the window.
    Over,
    /// The drag left the window without dropping.
    Leave,
    /// The drag dropped at the pointer; the answer names the effect.
    Drop,
}

impl DragPhase {
    fn name(self) -> &'static str {
        match self {
            DragPhase::Enter => "enter",
            DragPhase::Over => "over",
            DragPhase::Leave => "leave",
            DragPhase::Drop => "drop",
        }
    }
}

/// The drop target's drag sessions: which host drag is over the window. Pure so
/// the enter/over/leave/drop rules are tested on every host; Windows' OLE target
/// only maps its callbacks to these calls and to [`offered`].
#[derive(Clone, Debug, Default)]
pub(crate) struct DropSessions {
    /// The session currently over the window, if any.
    active: Option<u64>,
}

impl DropSessions {
    /// A fresh target with no drag over it.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// A new drag enters, with a number no other drag over any of the VM's
    /// windows has: `(new, replaced)`, where `replaced` is the session still
    /// over the window that must leave first (an enter arriving before the
    /// previous drag's leave).
    pub(crate) fn enter(&mut self) -> (u64, Option<u64>) {
        /// The next session's number.
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let session = NEXT.fetch_add(1, Ordering::Relaxed);
        (session, self.active.replace(session))
    }

    /// The drag currently over the window, if any.
    #[cfg_attr(
        not(target_os = "windows"),
        allow(
            dead_code,
            reason = "Windows' OLE drag-over callback asks which session is active"
        )
    )]
    pub(crate) fn current(&self) -> Option<u64> {
        self.active
    }

    /// The drag leaves the window: its session, if one was over it.
    pub(crate) fn leave(&mut self) -> Option<u64> {
        self.active.take()
    }

    /// The drag drops: its session, if one was over it.
    pub(crate) fn drop_active(&mut self) -> Option<u64> {
        self.active.take()
    }
}

/// One event the window reports to the host, with the host files it carries on
/// [`DragPhase::Enter`] and the guest display it is over.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HostDragEvent {
    /// The drag session's number, the same from enter to drop.
    pub(crate) session: u64,
    /// What happened.
    pub(crate) phase: DragPhase,
    /// The guest display's port.
    pub(crate) display_index: u32,
    /// The pointer's horizontal place over the display image, 0..1.
    pub(crate) norm_x: f64,
    /// The pointer's vertical place over the display image, 0..1.
    pub(crate) norm_y: f64,
    /// Whether the pointer is over the image at all.
    pub(crate) in_image: bool,
    /// The host files the drag carries, in order; empty except on enter.
    pub(crate) paths: Vec<String>,
}

impl HostDragEvent {
    /// The event as the endpoint's JSON body.
    pub(crate) fn json(&self) -> String {
        let mut out = format!(
            "{{\"session\":{},\"phase\":\"{}\",\"display_index\":{},\"norm_x\":{},\"norm_y\":{},\"in_image\":{},\"paths\":[",
            self.session,
            self.phase.name(),
            self.display_index,
            json_number(self.norm_x),
            json_number(self.norm_y),
            self.in_image
        );
        for (at, path) in self.paths.iter().enumerate() {
            if at > 0 {
                out.push(',');
            }
            out.push_str(&json_string(path));
        }
        out.push_str("]}");
        out
    }
}

/// One request for the worker: where it goes, the token it carries and the event.
struct Post {
    url: HostDragUrl,
    token: Option<HostDragToken>,
    event: HostDragEvent,
}

/// The events that wait for the worker, which takes them from the front.
#[derive(Default)]
struct Queue(VecDeque<Post>);

impl Queue {
    /// `post` waits after the others, or in the place of the last where both are moves of one drag:
    /// a launcher slower than the pointer hears where it is, not where it was.
    fn add(&mut self, post: Post) {
        let mover =
            |post: &Post| (post.event.phase == DragPhase::Over).then_some(post.event.session);
        match self.0.back_mut() {
            Some(last) if mover(last).is_some() && mover(last) == mover(&post) => *last = post,
            _ => self.0.push_back(post),
        }
    }
}

/// Has the worker post `event` to `url` with `token`, after those posted before it, without waiting:
/// the window's thread, which OLE calls, neither connects nor writes.
pub(crate) fn post(url: HostDragUrl, token: Option<HostDragToken>, event: HostDragEvent) {
    static WORKER: Once = Once::new();
    static WAITING: Mutex<Queue> = Mutex::new(Queue(VecDeque::new()));
    static ADDED: Condvar = Condvar::new();
    WORKER.call_once(|| {
        spawn_named(
            &OsThreads::new(),
            "reims-vgpu.host-drag",
            STACK,
            move || {
                loop {
                    let mut waiting = WAITING.lock();
                    let Some(post) = waiting.0.pop_front() else {
                        ADDED.wait(&mut waiting);
                        continue;
                    };
                    drop(waiting);
                    hand_over(&post);
                }
            },
        );
    });
    WAITING.lock().add(Post { url, token, event });
    ADDED.notify_one();
}

/// Sends `post`, unless the launcher refused its drag's enter, and logs what went wrong, with no
/// path and no token.
fn hand_over(post: &Post) {
    let (session, phase) = (post.event.session, post.event.phase);
    if refused(session) {
        return;
    }
    let within = match phase {
        DragPhase::Drop => DROP_DEADLINE,
        _ => DEADLINE,
    };
    match send(&post.url, post.token.as_ref(), &post.event, within) {
        Ok(answer) if phase == DragPhase::Drop && taken(&answer) != Some(true) => log::warn!(
            kind:% = "host-drag";
            "host-drag: the launcher took none of the files dropped"
        ),
        Ok(_) => {}
        Err(fault) => {
            if fault.refused && phase == DragPhase::Enter {
                REFUSED.store(session, Ordering::Release);
            }
            log::warn!(
                kind:% = "host-drag";
                "host-drag's {} to 127.0.0.1:{} failed: {}",
                phase.name(),
                post.url.port,
                fault.why
            );
        }
    }
}

/// Why an event was not answered as taken.
#[derive(Debug)]
struct Fault {
    /// Whether no launcher was there or it answered that it does not take the event; not where its
    /// answer did not come in time, as it may have the event then.
    refused: bool,
    /// The status or the I/O fault, with no path and no token.
    why: String,
}

impl Fault {
    /// A fault after which the launcher may have the event.
    fn unsure(why: impl Into<String>) -> Fault {
        Fault {
            refused: false,
            why: why.into(),
        }
    }
}

/// Now, on the monotonic clock the library's platform reads (`OsClock`).
fn now() -> MonoTime {
    OsClock::new().now_mono()
}

/// The time left before `deadline`, or why there is none.
fn left(deadline: MonoTime) -> Result<Duration, Fault> {
    Some(deadline.saturating_duration_since(now()))
        .filter(|left| !left.is_zero())
        .ok_or_else(|| Fault::unsure("it ran out of time"))
}

/// The status of an HTTP answer whose first line is whole.
fn status_of(answer: &[u8]) -> Option<u16> {
    let end = answer.iter().position(|&byte| byte == b'\n')?;
    let line = String::from_utf8_lossy(&answer[..end]);
    line.split_whitespace().nth(1)?.parse().ok()
}

/// The body of an HTTP answer, so far as it came.
fn body_of(answer: &[u8]) -> String {
    let head = answer.windows(4).position(|end| end == b"\r\n\r\n");
    let body = head.map_or(&[][..], |at| &answer[at + 4..]);
    String::from_utf8_lossy(body).into_owned()
}

/// Posts `event` to `url`, with `token`, and reads the answer, all `within` its start: of a drop up
/// to the effect its body names, and of any other event no more than the status.
fn send(
    url: &HostDragUrl,
    token: Option<&HostDragToken>,
    event: &HostDragEvent,
    within: Duration,
) -> Result<String, Fault> {
    let deadline = now().saturating_add(within);
    let body = event.json();
    let mut request = format!(
        "POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n",
        url.path, url.port
    );
    if let Some(token) = token.filter(|token| !token.as_str().is_empty()) {
        request.push_str(&format!("Authorization: Bearer {}\r\n", token.as_str()));
    }
    request.push_str(&format!(
        "Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    ));
    request.push_str(&body);
    let request = request.into_bytes();
    let at = SocketAddr::from(([127, 0, 0, 1], url.port));
    let mut stream = TcpStream::connect_timeout(&at, within).map_err(|error| Fault {
        refused: true,
        why: format!("connecting: {error}"),
    })?;
    let mut sent = 0;
    while sent < request.len() {
        stream
            .set_write_timeout(Some(left(deadline)?))
            .map_err(|error| Fault::unsure(format!("timing the write: {error}")))?;
        match stream.write(&request[sent..]) {
            Ok(0) => {
                return Err(Fault::unsure(
                    "the endpoint closed before the post was sent",
                ));
            }
            Ok(n) => sent += n,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(Fault::unsure(format!("writing the post: {error}"))),
        }
    }
    let mut answer = Vec::new();
    let read = loop {
        let whole = status_of(&answer).is_some()
            && (event.phase != DragPhase::Drop || taken(&body_of(&answer)).is_some());
        if whole || answer.len() >= ANSWER_MAX {
            break Ok(());
        }
        match read_some(&mut stream, deadline, &mut answer) {
            Ok(true) => {}
            Ok(false) => break Ok(()),
            Err(fault) => break Err(fault),
        }
    };
    let Some(status) = status_of(&answer) else {
        return Err(read
            .err()
            .unwrap_or_else(|| Fault::unsure("the endpoint gave no status")));
    };
    if !(200..300).contains(&status) {
        return Err(Fault {
            refused: true,
            why: format!("the endpoint answered {status}"),
        });
    }
    Ok(body_of(&answer))
}

/// Reads what comes next of `stream` into `answer` by `deadline`: whether there may be more.
fn read_some(
    stream: &mut TcpStream,
    deadline: MonoTime,
    answer: &mut Vec<u8>,
) -> Result<bool, Fault> {
    let mut chunk = [0u8; 256];
    stream
        .set_read_timeout(Some(left(deadline)?))
        .map_err(|error| Fault::unsure(format!("timing the answer's read: {error}")))?;
    match stream.read(&mut chunk) {
        Ok(n) => {
            answer.extend_from_slice(&chunk[..n]);
            Ok(n > 0)
        }
        Err(error) if error.kind() == ErrorKind::Interrupted => Ok(true),
        Err(error) => Err(Fault::unsure(format!("reading the answer: {error}"))),
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    fn event() -> HostDragEvent {
        HostDragEvent {
            session: 3,
            phase: DragPhase::Enter,
            display_index: 1,
            norm_x: 0.25,
            norm_y: 0.5,
            in_image: true,
            paths: vec![String::from("C:\\a b\\c.txt"), String::from("C:\\d.mp4")],
        }
    }

    #[test]
    fn an_event_is_json_with_escaped_paths_and_no_token() {
        let json = event().json();
        assert!(json.contains("\"session\":3"), "{json}");
        assert!(json.contains("\"phase\":\"enter\""), "{json}");
        assert!(json.contains("\"display_index\":1"), "{json}");
        assert!(json.contains("\"norm_x\":0.25"), "{json}");
        assert!(json.contains("\"in_image\":true"), "{json}");
        assert!(json.contains("C:\\\\a b\\\\c.txt"), "{json}");
        assert!(json.contains("C:\\\\d.mp4"), "{json}");
    }

    /// A drop's answer names an effect, `none` or that the files were taken, or says nothing
    #[test]
    fn an_answer_names_the_effect_or_none() {
        for effect in ["copy", "move", "link"] {
            let body = format!("{{\"effect\":\"{effect}\"}}");
            assert_eq!(taken(&body), Some(true), "{effect}");
        }
        assert_eq!(taken("{\"effect\":\"none\"}"), Some(false));
        assert_eq!(taken("{\"effect\":\"co"), None);
        assert_eq!(taken(""), None);
    }

    /// The endpoint is the literal loopback `http://127.0.0.1:<port>/<path>`, and nothing else
    #[test]
    fn only_a_literal_loopback_http_url_is_an_endpoint() {
        let url = |value: &str| parse_host_drag_url(value);
        assert_eq!(
            url("http://127.0.0.1:8080/host-drag"),
            Some(HostDragUrl {
                port: 8080,
                path: "/host-drag".to_owned(),
            })
        );
        assert_eq!(
            url(" http://127.0.0.1:1/a/b-c_d.txt "),
            Some(HostDragUrl {
                port: 1,
                path: "/a/b-c_d.txt".to_owned(),
            })
        );
        assert_eq!(
            url("http://127.0.0.1:65535/"),
            Some(HostDragUrl {
                port: 65535,
                path: "/".to_owned(),
            })
        );
        for bad in [
            "https://127.0.0.1:8080/host-drag",
            "http://0.0.0.0:8080/host-drag",
            "http://localhost:8080/host-drag",
            "http://127.0.0.1/host-drag",
            "http://127.0.0.1:0/host-drag",
            "http://127.0.0.1:65536/host-drag",
            "http://127.0.0.1:99999/host-drag",
            "http://127.0.0.1:8080",
            "http://127.0.0.1:8080drop",
            "http://user@127.0.0.1:8080/host-drag",
            "http://127.0.0.1:8080/host drag",
            "http://127.0.0.1:8080/host-drag?x=1",
            "http://127.0.0.1:8080/host-drag#frag",
            "",
            "host-drag",
        ] {
            assert_eq!(url(bad), None, "{bad:?}");
        }
    }

    /// JSON strings: the escapes, the `\u00XX` controls, and non-ASCII as it is
    #[test]
    fn json_strings_escape_what_json_escapes() {
        assert_eq!(json_string(""), "\"\"");
        assert_eq!(json_string("plain"), "\"plain\"");
        assert_eq!(json_string("a\"b"), "\"a\\\"b\"");
        assert_eq!(json_string("a\\b"), "\"a\\\\b\"");
        assert_eq!(json_string("a\nb\rc\td"), "\"a\\nb\\rc\\td\"");
        assert_eq!(json_string("\u{1}\u{b}\u{1f}"), "\"\\u0001\\u000b\\u001f\"");
        assert_eq!(json_string("café ☃"), "\"café ☃\"");
    }

    /// A fraction that is not a finite number is written as 0; one that is, as itself
    #[test]
    fn a_non_finite_fraction_is_written_as_zero() {
        assert_eq!(json_number(f64::NAN), "0");
        assert_eq!(json_number(f64::INFINITY), "0");
        assert_eq!(json_number(0.25), "0.25");
    }

    /// A drop target's session bookkeeping: enters replace an active drag
    /// first, and over/drop/leave only answer while a drag is active.
    #[test]
    fn drop_sessions_replace_leave_and_drop_the_active_drag() {
        let mut sessions = DropSessions::new();
        assert_eq!(sessions.current(), None);
        assert_eq!(sessions.leave(), None);
        assert_eq!(sessions.drop_active(), None);

        let (first, replaced) = sessions.enter();
        assert_eq!(replaced, None);
        assert_eq!(sessions.current(), Some(first));

        let (second, replaced) = sessions.enter();
        assert_eq!(replaced, Some(first));
        assert_eq!(sessions.current(), Some(second));

        assert_eq!(sessions.leave(), Some(second));
        assert_eq!(sessions.current(), None);
        assert_eq!(sessions.leave(), None);

        let (third, replaced) = sessions.enter();
        assert_eq!(replaced, None);
        assert_eq!(sessions.drop_active(), Some(third));
        assert_eq!(sessions.current(), None);
        assert_eq!(sessions.drop_active(), None);

        // Another window's drag has a number of its own.
        let (fourth, _) = DropSessions::new().enter();
        let mut all = vec![first, second, third, fourth];
        all.dedup();
        assert_eq!(all.len(), 4);
        assert!(all.is_sorted() && !all.contains(&0));
    }

    /// An endpoint of this process, and where it listens
    fn endpoint() -> (TcpListener, HostDragUrl) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let path = String::from("/host-drag");
        (listener, HostDragUrl { port, path })
    }

    /// Takes one post at `listener` and answers it `answer`: what was posted.
    fn answer(listener: &TcpListener, answer: &str) -> String {
        let (mut stream, _) = listener.accept().unwrap();
        let mut posted = Vec::new();
        while !posted.ends_with(b"]}") {
            let mut chunk = [0u8; 256];
            let n = stream.read(&mut chunk).unwrap();
            assert!(n > 0, "the post ends early");
            posted.extend_from_slice(&chunk[..n]);
        }
        stream.write_all(answer.as_bytes()).unwrap();
        String::from_utf8(posted).unwrap()
    }

    /// A moment `phase` of drag `session`.
    fn moment(session: u64, phase: DragPhase) -> HostDragEvent {
        HostDragEvent {
            session,
            phase,
            ..event()
        }
    }

    /// The window's thread has a drop off its hands before the launcher takes it: here the
    /// launcher is that thread, and it takes each event after the last was posted
    #[test]
    fn a_drop_is_posted_without_waiting_for_its_answer() {
        let (listener, url) = endpoint();
        let started = now();
        for phase in [DragPhase::Enter, DragPhase::Drop] {
            post(url.clone(), None, moment(1001, phase));
        }
        assert!(now().saturating_duration_since(started) < DEADLINE);
        let enter = answer(&listener, "HTTP/1.1 204 No Content\r\n\r\n");
        assert!(enter.contains("\"phase\":\"enter\""), "{enter}");
        let drop = answer(&listener, "HTTP/1.1 200 OK\r\n\r\n{\"effect\":\"copy\"}");
        assert!(drop.contains("\"phase\":\"drop\""), "{drop}");
        assert!(offered(1001, true));
    }

    /// Every enter, leave and drop waits its turn however many do, and of the moves that wait
    /// together the newest alone
    #[test]
    fn a_waiting_move_gives_way_and_no_other_event_does() {
        let (_, url) = endpoint();
        let mut queue = Queue::default();
        let mut add = |session, phase, norm_x| {
            let (url, token) = (url.clone(), None);
            let event = HostDragEvent {
                norm_x,
                ..moment(session, phase)
            };
            queue.add(Post { url, token, event });
        };
        let mut want = Vec::new();
        for session in 1..=500 {
            let end = if session % 2 == 0 {
                DragPhase::Drop
            } else {
                DragPhase::Leave
            };
            add(session, DragPhase::Enter, 0.0);
            for step in 1..=3 {
                add(session, DragPhase::Over, f64::from(step));
            }
            add(session, end, 4.0);
            want.extend([
                (session, DragPhase::Enter, 0.0),
                (session, DragPhase::Over, 3.0),
                (session, end, 4.0),
            ]);
        }
        let kept = queue.0.iter().map(|post| &post.event);
        let kept: Vec<_> = kept.map(|e| (e.session, e.phase, e.norm_x)).collect();
        assert_eq!(kept, want);
    }

    /// A drag is offered a copy over the image alone, and nothing once the launcher refused its
    /// enter or none was there; one whose answer does not come in time may have it
    #[test]
    fn a_drag_the_launcher_refuses_is_offered_nothing() {
        assert!(offered(2001, true));
        assert!(!offered(2001, false));
        let send = |listener: &TcpListener, url: &HostDragUrl, said: &str| {
            std::thread::scope(|scope| {
                scope.spawn(|| answer(listener, said));
                send(url, None, &moment(2001, DragPhase::Enter), DEADLINE)
            })
        };
        let (listener, url) = endpoint();
        assert!(send(&listener, &url, "HTTP/1.1 200 OK\r\n\r\n").is_ok());
        assert!(send(&listener, &url, "HTTP/1.1 503 No\r\n\r\n").is_err_and(|f| f.refused));
        let late = super::send(
            &url,
            None,
            &moment(2001, DragPhase::Enter),
            Duration::from_millis(50),
        );
        assert!(late.is_err_and(|fault| !fault.refused));

        drop(listener);
        let gone = |phase| Post {
            url: url.clone(),
            token: None,
            event: moment(2001, phase),
        };
        hand_over(&gone(DragPhase::Over));
        assert!(offered(2001, true));
        hand_over(&gone(DragPhase::Enter));
        assert!(!offered(2001, true));
        assert!(offered(2002, true));
    }

    /// A drop's answer is read up to its effect, though the other end keeps the connection, and one
    /// that trickles in with none ends at the deadline
    #[test]
    fn a_drops_answer_ends_at_its_effect_or_the_deadline() {
        let send = |start: &str, within: Duration| {
            let (listener, url) = endpoint();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let (mut stream, _) = listener.accept().unwrap();
                    let mut open = stream.write_all(start.as_bytes()).is_ok();
                    // Until this end lets go.
                    while open {
                        std::thread::sleep(Duration::from_millis(5));
                        open = stream.write_all(b" ").is_ok();
                    }
                });
                send(&url, None, &moment(3001, DragPhase::Drop), within).unwrap()
            })
        };
        let started = now();
        let named = send(
            "HTTP/1.1 200 OK\r\n\r\n{\"effect\":\"copy\"}",
            DROP_DEADLINE,
        );
        assert_eq!(taken(&named), Some(true), "{named}");
        assert!(now().saturating_duration_since(started) < DROP_DEADLINE);
        let bare = send("HTTP/1.1 200 OK\r\n\r\n", Duration::from_millis(200));
        assert_eq!(taken(&bare), None, "{bare}");
    }
}
