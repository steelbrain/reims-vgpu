//! Live host-drag events of a window that owns a real OS drop target.
//!
//! A host drag over a guest window is a conversation, not one event at its end: the window tells the
//! host when files enter it, where each move is, when they leave and where they drop. The events go
//! over the loopback endpoint `REIMS_VGPU_WINDOW_HOST_DRAG_URL`, each a tiny JSON object, and the
//! drop's answer names the effect a target accepts ([`DropEffect`]). One worker thread sends them in
//! order, so the window's OLE callbacks never do I/O of their own; a drop waits for its answer here
//! while the target's guest finishes dropping at the pointer.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::OnceLock;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::time::Duration;

use reims_vgpu_vulkan::core::work::spawn_named;
use reims_vgpu_vulkan::os::OsThreads;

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

/// The most a response body may be read as a drop answer.
const ANSWER_MAX: usize = 256;

/// The worker's stack.
const STACK: usize = 1024 * 1024;

/// What the host tells the window a drop means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DropEffect {
    None,
    Copy,
    Move,
    Link,
}

impl DropEffect {
    /// The effect a JSON answer names, where it names one.
    fn from_answer(answer: &str) -> DropEffect {
        let named = |name: &str| answer.contains(name);
        if named("\"move\"") {
            DropEffect::Move
        } else if named("\"link\"") {
            DropEffect::Link
        } else if named("\"copy\"") {
            DropEffect::Copy
        } else {
            DropEffect::None
        }
    }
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
    /// The drag dropped at the pointer; the answer names the supported effect.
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

    fn waits_for_answer(self) -> bool {
        matches!(self, DragPhase::Drop)
    }
}

/// The drop target's drag sessions: which host drag is over the window, and
/// the session numbers handed out. Pure so the enter/over/leave/drop rules are
/// tested on every host; Windows' OLE target only maps its callbacks to these
/// calls and to [`offer_effect`].
#[derive(Clone, Debug, Default)]
pub(crate) struct DropSessions {
    /// The session currently over the window, if any.
    active: Option<u64>,
    /// The last session number handed out.
    next: u64,
}

impl DropSessions {
    /// A fresh target with no drag over it.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// A new drag enters: numbers it as `self` returns `(new, replaced)`,
    /// where `replaced` is the session still over the window that must leave
    /// first (an enter arriving before the previous drag's leave).
    pub(crate) fn enter(&mut self) -> (u64, Option<u64>) {
        self.next = self.next.wrapping_add(1);
        if self.next == 0 {
            self.next = 1;
        }
        let session = self.next;
        (session, self.active.replace(session))
    }

    /// The drag currently over the window, if any.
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

/// The effect a host drag over the image is offered: copy only while the
/// pointer is over the guest image, none outside it.
pub(crate) fn offer_effect(in_image: bool) -> DropEffect {
    if in_image {
        DropEffect::Copy
    } else {
        DropEffect::None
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

/// One request for the worker: where it goes, the token it carries, the event and, on a drop, the
/// channel the answer comes back through.
struct Post {
    url: HostDragUrl,
    token: Option<HostDragToken>,
    event: HostDragEvent,
    reply: Option<SyncSender<Result<String, String>>>,
}

/// Posts `event` to `url` with `token`; a drop waits for the host's answer and names its effect, any
/// other phase posts without waiting and returns [`DropEffect::None`].
pub(crate) fn post(
    url: HostDragUrl,
    token: Option<HostDragToken>,
    event: HostDragEvent,
) -> DropEffect {
    static WORKER: OnceLock<SyncSender<Post>> = OnceLock::new();
    let sender = WORKER.get_or_init(|| {
        let (sender, posts) = sync_channel::<Post>(128);
        spawn_named(
            &OsThreads::new(),
            "reims-vgpu.host-drag",
            STACK,
            move || {
                while let Ok(post) = posts.recv() {
                    let answer = send(&post.url, post.token.as_ref(), &post.event);
                    if let Some(reply) = post.reply {
                        let _ = reply.send(answer);
                    } else if let Err(error) = answer {
                        log::warn!(
                            kind:% = "host-drag";
                            "host-drag to 127.0.0.1:{} failed: {error}",
                            post.url.port
                        );
                    }
                }
            },
        );
        sender
    });
    // Over events are positions, not outcomes: a full queue keeps the newest pointer place by
    // dropping an old one rather than stalling the drag's UI thread.
    let (reply, reply_rx) = if event.phase.waits_for_answer() {
        let (reply, reply_rx) = sync_channel::<Result<String, String>>(1);
        (Some(reply), Some(reply_rx))
    } else {
        (None, None)
    };
    let queued = sender
        .try_send(Post {
            url,
            token,
            event,
            reply,
        })
        .is_ok();
    if !queued {
        return DropEffect::None;
    }
    let Some(reply_rx) = reply_rx else {
        return DropEffect::None;
    };
    match reply_rx.recv_timeout(Duration::from_secs(12)) {
        Ok(Ok(answer)) => DropEffect::from_answer(&answer),
        Ok(Err(error)) => {
            log::warn!(kind:% = "host-drag"; "host-drag failed: {error}");
            DropEffect::None
        }
        Err(_) => DropEffect::None,
    }
}

/// Posts `event` to `url`, with `token`: sends the JSON body and reads the answer. For a drop the
/// answer carries its effect; other answers are only read to keep the connection drained.
fn send(
    url: &HostDragUrl,
    token: Option<&HostDragToken>,
    event: &HostDragEvent,
) -> Result<String, String> {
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
    let bytes = request.into_bytes();
    let at = SocketAddr::from(([127, 0, 0, 1], url.port));
    let wait = if event.phase.waits_for_answer() {
        Duration::from_secs(10)
    } else {
        Duration::from_secs(2)
    };
    let mut stream = TcpStream::connect_timeout(&at, wait)
        .map_err(|error| format!("connecting to 127.0.0.1:{}: {error}", url.port))?;
    stream
        .set_write_timeout(Some(wait))
        .map_err(|error| format!("timing the host-drag write: {error}"))?;
    stream
        .set_read_timeout(Some(wait))
        .map_err(|error| format!("timing the host-drag read: {error}"))?;
    let mut sent = 0;
    while sent < bytes.len() {
        match stream.write(&bytes[sent..]) {
            Ok(0) => {
                return Err(String::from(
                    "the host-drag endpoint closed before its post",
                ));
            }
            Ok(n) => sent += n,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(format!("writing the host-drag post: {error}")),
        }
    }
    let mut answer = Vec::new();
    let mut chunk = [0u8; 128];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                answer.extend_from_slice(&chunk[..n]);
                if answer.len() > 64 * 1024 {
                    break;
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(format!("reading the host-drag answer: {error}")),
        }
    }
    let status = {
        let line = answer
            .split(|&byte| byte == b'\n')
            .next()
            .map(|line| String::from_utf8_lossy(line).into_owned());
        line.and_then(|line| {
            line.split_whitespace()
                .nth(1)
                .and_then(|code| code.parse::<u16>().ok())
        })
        .ok_or_else(|| String::from("the host-drag endpoint gave no status"))?
    };
    if !(200..300).contains(&status) {
        return Err(format!("the host-drag endpoint answered {status}"));
    }
    let body = answer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map_or(&[][..], |at| &answer[at + 4..]);
    let end = body.len().min(ANSWER_MAX);
    Ok(String::from_utf8_lossy(&body[..end]).into_owned())
}

#[cfg(test)]
mod tests {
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

    #[test]
    fn an_answer_names_the_effect_or_none() {
        assert_eq!(
            DropEffect::from_answer("{\"effect\":\"copy\"}"),
            DropEffect::Copy
        );
        assert_eq!(
            DropEffect::from_answer("{\"effect\":\"move\"}"),
            DropEffect::Move
        );
        assert_eq!(
            DropEffect::from_answer("{\"effect\":\"link\"}"),
            DropEffect::Link
        );
        assert_eq!(
            DropEffect::from_answer("{\"effect\":\"none\"}"),
            DropEffect::None
        );
        assert_eq!(DropEffect::from_answer(""), DropEffect::None);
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
        assert_eq!((first, replaced), (1, None));
        assert_eq!(sessions.current(), Some(1));

        let (second, replaced) = sessions.enter();
        assert_eq!((second, replaced), (2, Some(1)));
        assert_eq!(sessions.current(), Some(2));

        assert_eq!(sessions.leave(), Some(2));
        assert_eq!(sessions.current(), None);
        assert_eq!(sessions.leave(), None);

        let (third, replaced) = sessions.enter();
        assert_eq!((third, replaced), (3, None));
        assert_eq!(sessions.drop_active(), Some(3));
        assert_eq!(sessions.current(), None);
        assert_eq!(sessions.drop_active(), None);
    }

    /// The effect offered while a host drag is over the window is copy over the
    /// image and none outside it.
    #[test]
    fn offer_effect_is_copy_only_over_the_image() {
        assert_eq!(offer_effect(true), DropEffect::Copy);
        assert_eq!(offer_effect(false), DropEffect::None);
    }
}
