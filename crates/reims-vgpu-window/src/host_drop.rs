//! Files dropped on a guest window, gathered and posted to the host.
//!
//! SDL reports a host-side drag-and-drop onto a window as a `BEGIN`, one `FILE` per file, and a
//! `COMPLETE` ([`DropBatch`]: a `begin` resets it, a `file` without one starts it afresh, a
//! `complete` hands it over where it holds files). The shell (`sdl::shell`) turns a completed
//! batch into a [`DropPayload`] at the drop's place over the guest's image
//! ([`geometry::normalized`]), and posts it on a thread of its own to the loopback URL the
//! environment names (`REIMS_HOST_DROP_URL`, `crate::env`): a plain HTTP/1.1 POST
//! ([`build_request`], [`payload_json`]) whose only answer read is its status line ([`send`]).
//! A failure is logged with the status or the I/O error alone: never the token, never a path.

use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use crate::geometry::{self, Rect};

/// How long a post waits to connect, to send, and to be answered.
const TIMEOUT: Duration = Duration::from_secs(3);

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

/// Posts `payload` to `url` (a [`build_request`] of its [`payload_json`], with `token`):
/// connected to 127.0.0.1 with [`TIMEOUT`] on the connect, the write and the read, and answered
/// where the status line is 2xx. An error names the status or the I/O fault alone: never the
/// token, never a path, never the body.
pub(crate) fn send(
    url: &HostDropUrl,
    token: Option<&str>,
    payload: &DropPayload,
) -> Result<(), String> {
    let request = build_request(url, token, &payload_json(payload));
    let at = SocketAddr::from(([127, 0, 0, 1], url.port));
    let mut stream = TcpStream::connect_timeout(&at, TIMEOUT)
        .map_err(|e| format!("connecting to 127.0.0.1:{}: {e}", url.port))?;
    stream
        .set_write_timeout(Some(TIMEOUT))
        .map_err(|e| format!("timing the host-drop post's write: {e}"))?;
    stream
        .set_read_timeout(Some(TIMEOUT))
        .map_err(|e| format!("timing the host-drop post's read: {e}"))?;
    stream
        .write_all(&request)
        .map_err(|e| format!("sending the host-drop post: {e}"))?;
    let mut status_line = String::new();
    BufReader::new(stream)
        .read_line(&mut status_line)
        .map_err(|e| format!("reading the host-drop answer: {e}"))?;
    let status = status_code(&status_line)?;
    if (200..300).contains(&status) {
        Ok(())
    } else {
        Err(format!("the host-drop endpoint answered {status}"))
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

    /// A status line's code, or no code where it has none
    #[test]
    fn a_status_line_gives_its_code() {
        assert_eq!(status_code("HTTP/1.1 204 No Content\r\n"), Ok(204));
        assert!(status_code("").is_err());
        assert!(status_code("HTTP/1.1 ok\r\n").is_err());
    }

    /// One answered post on a loopback listener, and the request it was sent: `(port, received)`.
    fn serve_once(status_line: &'static str) -> (u16, std::sync::mpsc::Receiver<Vec<u8>>) {
        use std::io::Read as _;

        use reims_vgpu_vulkan::core::rt::spawn_named;
        use reims_vgpu_vulkan::os::OsThreads;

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
                let _ = stream.write_all(status_line.as_bytes());
                let _ = sent.send(request);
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
