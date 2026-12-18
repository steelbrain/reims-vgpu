//! Files dropped on a guest window, gathered and posted to the host.
//!
//! SDL reports a host-side drag-and-drop onto a window as a `BEGIN`, one `FILE` per file, and a
//! `COMPLETE` ([`DropBatch`]: a `begin` resets it, a `file` without one starts it afresh, a
//! `complete` hands it over where it holds files). The shell (`sdl::shell`) turns a completed
//! batch into a [`DropPayload`] at the drop's place over the guest's image
//! ([`geometry::normalized`]), and hands it to [`post`], which queues it, without waiting, for
//! the one worker thread that sends every post ([`Queue`]: at most [`QUEUE`] wait; a drop that
//! finds the queue full is not posted, and counted). The worker posts each to the loopback URL
//! the environment names (`REIMS_VGPU_WINDOW_HOST_DROP_URL`, `crate::env`): a plain HTTP/1.1
//! POST ([`build_request`], [`payload_json`]) whose only answer read is its status line, from
//! the answer's first [`STATUS_LINE_MAX`] bytes, the whole post within [`DEADLINE`] ([`send`]).
//! A failure is logged with the status or the I/O error alone: never the token, never a path.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::time::Duration;

use reims_vgpu_vulkan::core::platform::os::{Clock as _, MonoTime};
use reims_vgpu_vulkan::core::rt::spawn_named;
use reims_vgpu_vulkan::os::{OsClock, OsThreads};

use crate::env::HostDropToken;
use crate::geometry::{self, Rect};

/// How long a post may take in all, from its connect to its answer's status line.
const DEADLINE: Duration = Duration::from_secs(5);

/// The most of an answer read for its status line, in bytes.
const STATUS_LINE_MAX: usize = 256;

/// The posts that may wait for the worker; a drop past them is not posted.
const QUEUE: usize = 8;

/// The worker thread's stack.
const STACK: usize = 1024 * 1024;

/// One drop being gathered, for one display: the last point a file fell at, and the files so
/// far, in the order they fell.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct DropBatch {
    /// The display dropped on, by port.
    pub(crate) display_index: u32,
    /// The last point a file fell at, in the window's points.
    pub(crate) points: (f64, f64),
    /// The files fallen so far.
    pub(crate) paths: Vec<String>,
}

impl DropBatch {
    /// An empty batch for display `display_index`.
    pub(crate) fn new(display_index: u32) -> DropBatch {
        DropBatch {
            display_index,
            points: (0.0, 0.0),
            paths: Vec::new(),
        }
    }

    /// A drop begins: whatever an unfinished batch held is dropped.
    pub(crate) fn begin(&mut self) {
        self.points = (0.0, 0.0);
        self.paths.clear();
    }

    /// A file fell at `(x, y)`, in the window's points: it joins the batch, and that point
    /// becomes the batch's last.
    pub(crate) fn file(&mut self, x: f64, y: f64, path: String) {
        self.points = (x, y);
        self.paths.push(path);
    }

    /// The drop completes at `(x, y)`: the batch hands over its files at that point (at the
    /// last file's, where `(x, y)` is `(0, 0)`), empty where no file fell. Either way the
    /// batch is empty again.
    pub(crate) fn complete(&mut self, x: f64, y: f64) -> Option<CompletedDrop> {
        let paths = std::mem::take(&mut self.paths);
        let points = if (x, y) != (0.0, 0.0) {
            (x, y)
        } else {
            self.points
        };
        self.points = (0.0, 0.0);
        (!paths.is_empty()).then_some(CompletedDrop {
            display_index: self.display_index,
            points,
            paths,
        })
    }
}

/// A drop complete: its files, at the raw point they fell, in the window's points.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CompletedDrop {
    /// The display dropped on, by port.
    pub(crate) display_index: u32,
    /// The point the drop completed at (or the last file's), in the window's points.
    pub(crate) points: (f64, f64),
    /// The files that fell.
    pub(crate) paths: Vec<String>,
}

/// A completed drop at its place over the guest's image, as posted: the point as a fraction of
/// the image ([`geometry::normalized`]), and whether it fell on the image at all.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DropPayload {
    /// The display dropped on, by port.
    pub(crate) display_index: u32,
    /// The drop's x over the image, 0..1.
    pub(crate) norm_x: f64,
    /// The drop's y over the image, 0..1.
    pub(crate) norm_y: f64,
    /// Whether the drop fell on the image.
    pub(crate) in_image: bool,
    /// The files that fell.
    pub(crate) paths: Vec<String>,
}

impl DropPayload {
    /// `drop` at its place over `image` ([`geometry::normalized`]).
    pub(crate) fn at(drop: CompletedDrop, image: &Rect) -> DropPayload {
        let (norm_x, norm_y, in_image) = geometry::normalized(drop.points, image);
        DropPayload {
            display_index: drop.display_index,
            norm_x,
            norm_y,
            in_image,
            paths: drop.paths,
        }
    }
}

/// What host-drop asks of SDL's file-drop events (`crate::sdl::gate_drop_events`): turned on
/// (`Some(true)`) where it has an endpoint; with none, nothing (`None`), so a window takes or
/// refuses a drag as SDL has it set, as before host drops.
pub(crate) fn file_drop_events(endpoint: bool) -> Option<bool> {
    endpoint.then_some(true)
}

/// The host-drop endpoint: a loopback port and the path posted to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HostDropUrl {
    /// The loopback port.
    pub(crate) port: u16,
    /// The path posted to, from its `/`.
    pub(crate) path: String,
}

/// The endpoint `value` names: `http://127.0.0.1:<port>/<path>` and nothing else — the literal
/// loopback address (no `localhost`, no other host), plain http, a port in 1..=65535 and a path
/// from `/`, with no query, fragment or space in it. `None` for any other value.
pub(crate) fn parse_host_drop_url(value: &str) -> Option<HostDropUrl> {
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
    Some(HostDropUrl { port, path })
}

/// `text` as a JSON string: `"` and `\` escaped, newline, carriage return and tab as `\n`,
/// `\r` and `\t`, other controls below 0x20 as `\u00XX`, and everything else (non-ASCII
/// included) as it is.
fn json_string(text: &str) -> String {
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

/// A finite `value` as JSON writes it, else 0 (a payload's fractions are held at 0..1 already:
/// [`geometry::normalized`]).
fn json_number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "0".to_owned()
    }
}

/// `payload` as the JSON body of a post: the display, its place over the image, and the files,
/// each path a JSON string ([`json_string`]).
pub(crate) fn payload_json(payload: &DropPayload) -> String {
    let mut out = format!(
        "{{\"display_index\":{},\"norm_x\":{},\"norm_y\":{},\"in_image\":{}",
        payload.display_index,
        json_number(payload.norm_x),
        json_number(payload.norm_y),
        payload.in_image
    );
    out.push_str(",\"paths\":[");
    for (at, path) in payload.paths.iter().enumerate() {
        if at > 0 {
            out.push(',');
        }
        out.push_str(&json_string(path));
    }
    out.push_str("]}");
    out
}

/// The post of `body` to `url` as HTTP/1.1 bytes: the request line, the loopback `Host`, the
/// bearer `token` where there is one, and the length of the body; then the body.
pub(crate) fn build_request(url: &HostDropUrl, token: Option<&str>, body: &str) -> Vec<u8> {
    let mut request = format!(
        "POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n",
        url.path, url.port
    );
    if let Some(token) = token.filter(|token| !token.is_empty()) {
        request.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    request.push_str(&format!(
        "Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    ));
    request.push_str(body);
    request.into_bytes()
}

/// The status code of an HTTP status line, or why it has none.
fn status_code(status_line: &str) -> Result<u32, String> {
    status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| "the host-drop endpoint gave no status".to_owned())?
        .parse()
        .map_err(|_| "the host-drop endpoint gave an unreadable status".to_owned())
}

/// Posts `payload` to `url` (a [`build_request`] of its [`payload_json`], with `token`) within
/// [`DEADLINE`] ([`send_within`]).
pub(crate) fn send(
    url: &HostDropUrl,
    token: Option<&str>,
    payload: &DropPayload,
) -> Result<(), String> {
    send_within(url, token, payload, DEADLINE)
}

/// Posts `payload` to `url` (a [`build_request`] of its [`payload_json`], with `token`):
/// connected to 127.0.0.1, sent and answered within `within` of its start, each connect, write
/// and read waiting at most the time left; answered where the status line, read from the
/// answer's first [`STATUS_LINE_MAX`] bytes ([`status_line`]), is 2xx. An error names the
/// status or the I/O fault alone: never the token, never a path, never the body.
fn send_within(
    url: &HostDropUrl,
    token: Option<&str>,
    payload: &DropPayload,
    within: Duration,
) -> Result<(), String> {
    let deadline = now().saturating_add(within);
    let request = build_request(url, token, &payload_json(payload));
    let at = SocketAddr::from(([127, 0, 0, 1], url.port));
    let mut stream = TcpStream::connect_timeout(&at, left(deadline)?)
        .map_err(|e| format!("connecting to 127.0.0.1:{}: {e}", url.port))?;
    let mut sent = 0;
    while sent < request.len() {
        stream
            .set_write_timeout(Some(left(deadline)?))
            .map_err(|e| format!("timing the host-drop post's write: {e}"))?;
        match stream.write(&request[sent..]) {
            Ok(0) => {
                return Err("the host-drop endpoint closed before the post was sent".to_owned());
            }
            Ok(n) => sent += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(format!("sending the host-drop post: {e}")),
        }
    }
    let status = status_code(&status_line(&mut stream, deadline)?)?;
    if (200..300).contains(&status) {
        Ok(())
    } else {
        Err(format!("the host-drop endpoint answered {status}"))
    }
}

/// Now, on the monotonic clock the library's platform reads (`OsClock`).
fn now() -> MonoTime {
    OsClock::new().now_mono()
}

/// The time left before `deadline`, or why there is none.
fn left(deadline: MonoTime) -> Result<Duration, String> {
    Some(deadline.saturating_duration_since(now()))
        .filter(|left| !left.is_zero())
        .ok_or_else(|| "the host-drop post ran out of time".to_owned())
}

/// The answer's first line on `stream`, its line end left out, read by `deadline` (each read
/// waiting at most the time left) from the answer's first [`STATUS_LINE_MAX`] bytes; the whole
/// answer where it ends before a line end. An error where no line end comes in those bytes, the
/// time runs out, or a read fails.
fn status_line(stream: &mut TcpStream, deadline: MonoTime) -> Result<String, String> {
    let mut line = Vec::new();
    let mut chunk = [0u8; 64];
    loop {
        stream
            .set_read_timeout(Some(left(deadline)?))
            .map_err(|e| format!("timing the host-drop answer's read: {e}"))?;
        let n = match stream.read(&mut chunk) {
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("reading the host-drop answer: {e}")),
        };
        if n == 0 {
            break;
        }
        line.extend_from_slice(&chunk[..n]);
        if let Some(end) = line.iter().position(|&b| b == b'\n') {
            line.truncate(end);
            break;
        }
        if line.len() > STATUS_LINE_MAX {
            return Err(format!(
                "the host-drop endpoint's answer has no line end in its first {STATUS_LINE_MAX} bytes"
            ));
        }
    }
    Ok(String::from_utf8_lossy(&line).into_owned())
}

/// A completed drop waiting for the worker: where it goes, the token it carries, and what it
/// says.
#[derive(Clone, Debug, PartialEq)]
struct Post {
    /// The endpoint.
    url: HostDropUrl,
    /// The bearer token, where there is one.
    token: Option<HostDropToken>,
    /// The drop.
    payload: DropPayload,
}

/// The posts waiting for the one worker that sends them, at most its capacity; a drop that finds
/// it full, or its worker gone, is not posted, and counted.
struct Queue {
    /// Where posts go to the worker.
    sender: SyncSender<Post>,
    /// The drops not posted so far.
    dropped: AtomicU64,
}

impl Queue {
    /// A queue of at most `capacity` posts, and the worker's end of it.
    fn new(capacity: usize) -> (Queue, Receiver<Post>) {
        let (sender, posts) = sync_channel(capacity);
        (
            Queue {
                sender,
                dropped: AtomicU64::new(0),
            },
            posts,
        )
    }

    /// Queues `post` without waiting: `Err` with the count of drops not posted so far, this one
    /// among them, where the queue is full or its worker is gone.
    fn offer(&self, post: Post) -> Result<(), u64> {
        match self.sender.try_send(post) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                Err(self.dropped.fetch_add(1, Ordering::Relaxed) + 1)
            }
        }
    }
}

/// Hands a completed drop's post to the worker, which the first post starts
/// ("reims-vgpu.host-drop", [`send`] of each in turn), without waiting: from SDL's thread, which
/// so neither connects nor writes. Where [`QUEUE`] posts already wait, the drop is not posted,
/// and the count of drops not posted is logged, with no path and no token.
pub(crate) fn post(url: HostDropUrl, token: Option<HostDropToken>, payload: DropPayload) {
    static WORKER: OnceLock<Queue> = OnceLock::new();
    let queue = WORKER.get_or_init(|| {
        let (queue, posts) = Queue::new(QUEUE);
        spawn_named(
            &OsThreads::new(),
            "reims-vgpu.host-drop",
            STACK,
            Box::new(()),
            move || {
                for post in posts {
                    let token = post.token.as_ref().map(HostDropToken::as_str);
                    if let Err(error) = send(&post.url, token, &post.payload) {
                        log::warn!(
                            target: "reims_vgpu_window", kind:% = "host-drop";
                            "host-drop to 127.0.0.1:{} failed: {error}",
                            post.url.port
                        );
                    }
                }
            },
        );
        queue
    });
    if let Err(dropped) = queue.offer(Post {
        url,
        token,
        payload,
    }) {
        log::warn!(
            target: "reims_vgpu_window", kind:% = "host-drop queue full";
            "host-drop: {QUEUE} posts already wait, so a drop was not posted ({dropped} so far)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `payload` as the posts below write it.
    fn payload() -> DropPayload {
        DropPayload {
            display_index: 0,
            norm_x: 0.5,
            norm_y: 0.25,
            in_image: true,
            paths: vec!["/tmp/a.txt".to_owned()],
        }
    }

    /// A begin, two files, a complete with its own point: one drop of two files there
    #[test]
    fn a_completed_drop_carries_its_files_at_the_complete_point() {
        let mut batch = DropBatch::new(3);
        batch.begin();
        batch.file(10.0, 20.0, "/a".to_owned());
        batch.file(30.0, 40.0, "/b".to_owned());
        assert_eq!(
            batch.complete(50.0, 60.0),
            Some(CompletedDrop {
                display_index: 3,
                points: (50.0, 60.0),
                paths: vec!["/a".to_owned(), "/b".to_owned()],
            })
        );
        // The batch is empty again.
        assert_eq!(batch.complete(1.0, 2.0), None);
    }

    /// A file with no begin starts a batch; a complete at (0, 0) stands at the last file's point
    #[test]
    fn a_file_without_a_begin_starts_a_batch() {
        let mut batch = DropBatch::new(0);
        batch.file(1.0, 2.0, "/x".to_owned());
        assert_eq!(
            batch.complete(0.0, 0.0),
            Some(CompletedDrop {
                display_index: 0,
                points: (1.0, 2.0),
                paths: vec!["/x".to_owned()],
            })
        );
    }

    /// A complete with no files is no drop
    #[test]
    fn a_complete_without_files_is_no_drop() {
        let mut batch = DropBatch::new(1);
        assert_eq!(batch.complete(5.0, 5.0), None);
        batch.begin();
        assert_eq!(batch.complete(5.0, 5.0), None);
    }

    /// A second begin drops the first, unfinished batch
    #[test]
    fn a_second_begin_drops_the_unfinished_batch() {
        let mut batch = DropBatch::new(2);
        batch.begin();
        batch.file(1.0, 1.0, "/old".to_owned());
        batch.begin();
        batch.file(2.0, 2.0, "/new".to_owned());
        assert_eq!(
            batch.complete(9.0, 9.0),
            Some(CompletedDrop {
                display_index: 2,
                points: (9.0, 9.0),
                paths: vec!["/new".to_owned()],
            })
        );
    }

    /// With no endpoint, SDL's drop events are left as they are; with one, file drops are on
    #[test]
    fn with_no_endpoint_sdls_drop_events_are_left_alone() {
        assert_eq!(file_drop_events(false), None);
        assert_eq!(file_drop_events(true), Some(true));
    }

    /// The endpoint is the literal loopback `http://127.0.0.1:<port>/<path>`, and nothing else
    #[test]
    fn only_a_literal_loopback_http_url_is_an_endpoint() {
        let url = |value: &str| parse_host_drop_url(value);
        assert_eq!(
            url("http://127.0.0.1:8080/host-drop"),
            Some(HostDropUrl {
                port: 8080,
                path: "/host-drop".to_owned(),
            })
        );
        assert_eq!(
            url(" http://127.0.0.1:1/a/b-c_d.txt "),
            Some(HostDropUrl {
                port: 1,
                path: "/a/b-c_d.txt".to_owned(),
            })
        );
        assert_eq!(
            url("http://127.0.0.1:65535/"),
            Some(HostDropUrl {
                port: 65535,
                path: "/".to_owned(),
            })
        );
        for bad in [
            "https://127.0.0.1:8080/host-drop",
            "http://0.0.0.0:8080/host-drop",
            "http://localhost:8080/host-drop",
            "http://127.0.0.1/host-drop",
            "http://127.0.0.1:0/host-drop",
            "http://127.0.0.1:65536/host-drop",
            "http://127.0.0.1:99999/host-drop",
            "http://127.0.0.1:8080",
            "http://127.0.0.1:8080drop",
            "http://user@127.0.0.1:8080/host-drop",
            "http://127.0.0.1:8080/host drop",
            "http://127.0.0.1:8080/host-drop?x=1",
            "http://127.0.0.1:8080/host-drop#frag",
            "",
            "host-drop",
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

    /// A completed drop over its image, as JSON: the display, the fractions (`normalized`),
    /// and the paths escaped
    #[test]
    fn a_payload_is_the_drop_over_the_image_as_json() {
        let image = Rect {
            x: 100.0,
            y: 50.0,
            width: 960.0,
            height: 600.0,
        };
        let payload = DropPayload::at(
            CompletedDrop {
                display_index: 2,
                points: (580.0, 200.0),
                paths: vec!["C:\\dr\"op\\f.txt".to_owned()],
            },
            &image,
        );
        assert_eq!(
            payload,
            DropPayload {
                display_index: 2,
                norm_x: 0.5,
                norm_y: 0.25,
                in_image: true,
                paths: vec!["C:\\dr\"op\\f.txt".to_owned()],
            }
        );
        assert_eq!(
            payload_json(&payload),
            r#"{"display_index":2,"norm_x":0.5,"norm_y":0.25,"in_image":true,"paths":["C:\\dr\"op\\f.txt"]}"#
        );
    }

    /// A drop outside the image is clamped to its edge, and says it fell off it
    #[test]
    fn a_drop_outside_the_image_is_clamped_and_says_so() {
        let image = Rect {
            x: 100.0,
            y: 50.0,
            width: 960.0,
            height: 600.0,
        };
        let payload = DropPayload::at(
            CompletedDrop {
                display_index: 1,
                points: (10.0, 700.0),
                paths: vec!["/x".to_owned()],
            },
            &image,
        );
        assert_eq!(payload.norm_x, 0.0);
        assert_eq!(payload.norm_y, 1.0);
        assert!(!payload.in_image);
        assert!(payload_json(&payload).contains("\"in_image\":false"));
    }

    /// A fraction that is not a finite number is written as 0; one that is, as itself
    #[test]
    fn a_non_finite_fraction_is_written_as_zero() {
        assert_eq!(json_number(f64::NAN), "0");
        assert_eq!(json_number(f64::INFINITY), "0");
        assert_eq!(json_number(0.25), "0.25");
    }

    /// A refused connection names the port alone: never the token, never a path
    #[test]
    fn a_refused_connection_names_the_port_alone() {
        let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let url = HostDropUrl {
            port,
            path: "/host-drop".to_owned(),
        };
        let error = send(&url, Some("tok123"), &payload()).unwrap_err();
        assert!(error.contains(&port.to_string()), "{error}");
        assert!(!error.contains("tok123"), "{error}");
        assert!(!error.contains("/tmp/a.txt"), "{error}");
    }

    /// The post, byte for byte: request line, host, bearer token, type, length, close, body
    #[test]
    fn a_request_is_the_post_byte_for_byte() {
        let url = HostDropUrl {
            port: 7311,
            path: "/host-drop".to_owned(),
        };
        let body = payload_json(&payload());
        assert_eq!(
            body,
            r#"{"display_index":0,"norm_x":0.5,"norm_y":0.25,"in_image":true,"paths":["/tmp/a.txt"]}"#
        );
        let mut expected = ("POST /host-drop HTTP/1.1\r\n\
             Host: 127.0.0.1:7311\r\n\
             Authorization: Bearer tok123\r\n\
             Content-Type: application/json\r\n\
             Content-Length: 85\r\n\
             Connection: close\r\n\
             \r\n")
            .to_owned();
        expected.push_str(&body);
        assert_eq!(
            build_request(&url, Some("tok123"), &body),
            expected.into_bytes()
        );
        // With no token, no Authorization header is sent.
        let anonymous = String::from_utf8(build_request(&url, None, &body)).unwrap();
        assert!(!anonymous.contains("Authorization"), "{anonymous}");
    }

    /// A full queue drops the newest drop and counts it; the queued ones keep their order
    #[test]
    fn a_full_queue_drops_the_newest_and_counts_it() {
        let (queue, posts) = Queue::new(2);
        let post = |display_index: u32| Post {
            url: HostDropUrl {
                port: 7311,
                path: "/host-drop".to_owned(),
            },
            token: None,
            payload: DropPayload {
                display_index,
                ..payload()
            },
        };
        assert_eq!(queue.offer(post(0)), Ok(()));
        assert_eq!(queue.offer(post(1)), Ok(()));
        assert_eq!(queue.offer(post(2)), Err(1));
        assert_eq!(queue.offer(post(3)), Err(2));
        let sent: Vec<u32> = posts.try_iter().map(|p| p.payload.display_index).collect();
        assert_eq!(sent, [0, 1]);
        // Once the worker is gone, a drop is not posted either, and counted.
        drop(posts);
        assert_eq!(queue.offer(post(4)), Err(3));
    }

    /// An answer with no line end in its first bytes is refused, without reading on
    #[test]
    fn an_answer_with_no_line_end_is_refused() {
        let (port, _received) = serve_answer(vec![b'x'; 4096], None);
        let error = send_within(
            &url_at(port),
            Some("tok123"),
            &payload(),
            Duration::from_secs(10),
        )
        .unwrap_err();
        assert!(error.contains("256"), "{error}");
        assert!(!error.contains("tok123"), "{error}");
        assert!(!error.contains("/tmp/a.txt"), "{error}");
    }

    /// A trickled answer ends at the post's deadline, however often a byte comes
    #[test]
    fn a_trickled_answer_ends_at_the_deadline() {
        let (port, _received) = serve_answer(
            b"HTTP/1.1 204 No Content\r\n\r\n".to_vec(),
            Some(Duration::from_millis(200)),
        );
        let started = now();
        let error =
            send_within(&url_at(port), None, &payload(), Duration::from_millis(600)).unwrap_err();
        let took = now().saturating_duration_since(started);
        assert!(took < Duration::from_secs(3), "{took:?}");
        assert!(!error.contains("/tmp/a.txt"), "{error}");
    }

    /// A status line's code, or no code where it has none
    #[test]
    fn a_status_line_gives_its_code() {
        assert_eq!(status_code("HTTP/1.1 204 No Content\r\n"), Ok(204));
        assert!(status_code("").is_err());
        assert!(status_code("HTTP/1.1 ok\r\n").is_err());
    }

    /// The endpoint at `port`, as the posts below name it.
    fn url_at(port: u16) -> HostDropUrl {
        HostDropUrl {
            port,
            path: "/host-drop".to_owned(),
        }
    }

    /// One answered post on a loopback listener, and the request it was sent: `(port, received)`.
    fn serve_once(status_line: &'static str) -> (u16, std::sync::mpsc::Receiver<Vec<u8>>) {
        serve_answer(status_line.as_bytes().to_vec(), None)
    }

    /// One post on a loopback listener, answered with `answer`, at once or a byte each `pace`
    /// (until the poster hangs up), and the request it was sent: `(port, received)`.
    fn serve_answer(
        answer: Vec<u8>,
        pace: Option<Duration>,
    ) -> (u16, std::sync::mpsc::Receiver<Vec<u8>>) {
        let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (sent, received) = std::sync::mpsc::channel();
        spawn_named(
            &OsThreads::new(),
            "reims-vgpu.host-drop-test",
            1024 * 1024,
            Box::new(()),
            move || {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut request = Vec::new();
                let mut chunk = [0u8; 1024];
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            request.extend_from_slice(&chunk[..n]);
                            let Some(head_at) = request.windows(4).position(|w| w == b"\r\n\r\n")
                            else {
                                continue;
                            };
                            let head = String::from_utf8_lossy(&request[..head_at]).into_owned();
                            let len = head
                                .lines()
                                .find_map(|line| {
                                    line.to_ascii_lowercase()
                                        .strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            if request.len() >= head_at + 4 + len {
                                break;
                            }
                        }
                    }
                }
                let _ = sent.send(request);
                match pace {
                    None => {
                        let _ = stream.write_all(&answer);
                    }
                    Some(pace) => {
                        for byte in answer {
                            std::thread::sleep(pace);
                            if stream.write_all(&[byte]).is_err() {
                                break;
                            }
                        }
                    }
                }
            },
        );
        (port, received)
    }

    /// A post over a real loopback socket: the request sent is [`build_request`]'s, a 2xx
    /// answers it, and a 500 refuses it — with neither the token nor a path in the error
    #[test]
    fn a_post_is_sent_and_only_its_status_answered() {
        let (port, received) = serve_once("HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n");
        let url = HostDropUrl {
            port,
            path: "/host-drop".to_owned(),
        };
        send(&url, Some("tok123"), &payload()).unwrap();
        let request = received.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(
            request,
            build_request(&url, Some("tok123"), &payload_json(&payload()))
        );

        let (port, _received) = serve_once("HTTP/1.1 500 Nope\r\nContent-Length: 0\r\n\r\n");
        let url = HostDropUrl {
            port,
            path: "/host-drop".to_owned(),
        };
        let error = send(&url, Some("tok123"), &payload()).unwrap_err();
        assert!(error.contains("500"), "{error}");
        assert!(!error.contains("tok123"), "{error}");
        assert!(!error.contains("/tmp/a.txt"), "{error}");
    }
}
