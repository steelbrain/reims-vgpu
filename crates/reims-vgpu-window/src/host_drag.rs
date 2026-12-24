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

use crate::env::HostDropToken;
use crate::host_drop::{HostDropUrl, json_number, json_string};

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
    url: HostDropUrl,
    token: Option<HostDropToken>,
    event: HostDragEvent,
    reply: Option<SyncSender<Result<String, String>>>,
}

/// Posts `event` to `url` with `token`; a drop waits for the host's answer and names its effect, any
/// other phase posts without waiting and returns [`DropEffect::None`].
pub(crate) fn post(
    url: HostDropUrl,
    token: Option<HostDropToken>,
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
    url: &HostDropUrl,
    token: Option<&HostDropToken>,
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
}
