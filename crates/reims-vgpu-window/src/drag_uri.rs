//! The `text/uri-list` payload of file drags, encoded and decoded, on X11 and Wayland.
//!
//! File managers put `file://` URIs in the selection a drag target reads, one a line (a
//! line starting with `#` is a comment). A path may hold any byte except NUL, so
//! [`encode_paths`] percent-encodes every byte outside the URI path set and
//! [`parse_paths`] decodes them back without trusting the source: only a local
//! `file://` URI (an empty host or `localhost`), an absolute path, at most `max_paths`
//! entries, and no NUL byte are accepted. A path that is not UTF-8 is skipped as well: a
//! launcher hears of the files in JSON, which cannot name it.

use std::path::Path;

/// The paths of a `text/uri-list` payload, at most `max_paths`; empty where the payload
/// names none, names too many, or holds no valid local file URI.
pub(crate) fn parse_paths(bytes: &[u8], max_paths: usize) -> Vec<String> {
    if max_paths == 0 {
        return Vec::new();
    }
    let mut paths: Vec<String> = Vec::new();
    for raw in bytes.split(|&byte| byte == b'\n') {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        let line = trim_ascii(line);
        if line.is_empty() || line.first() == Some(&b'#') {
            continue;
        }
        let Some(rest) = line.strip_prefix(b"file://") else {
            continue;
        };
        let path = if rest.first() == Some(&b'/') {
            rest
        } else {
            let Some(slash) = rest.iter().position(|&byte| byte == b'/') else {
                continue;
            };
            let host = &rest[..slash];
            if !host.eq_ignore_ascii_case(b"localhost") {
                continue;
            }
            &rest[slash..]
        };
        let Some(decoded) = percent_decode(path) else {
            continue;
        };
        if decoded.first() != Some(&b'/') || decoded.contains(&0) {
            continue;
        }
        let Ok(path) = String::from_utf8(decoded) else {
            continue;
        };
        if !paths.contains(&path) {
            paths.push(path);
            if paths.len() > max_paths {
                return Vec::new();
            }
        }
    }
    paths
}

/// The `text/uri-list` payload carrying `paths`, each URI on a line terminated by CRLF.
pub(crate) fn encode_paths(paths: &[impl AsRef<Path>]) -> String {
    let mut out = String::new();
    for path in paths {
        out.push_str("file://");
        for byte in path_bytes(path.as_ref()) {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
                out.push(char::from(byte));
            } else {
                out.push('%');
                out.push(hex_digit(byte >> 4));
                out.push(hex_digit(byte & 0x0f));
            }
        }
        out.push_str("\r\n");
    }
    out
}

/// The bytes of a path: its exact Unix bytes, or UTF-8 on a host without Unix paths.
fn path_bytes(path: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        path.as_os_str().as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy().into_owned().into_bytes()
    }
}

/// A hex digit, in upper case, as URIs are written.
fn hex_digit(nibble: u8) -> char {
    char::from(b"0123456789ABCDEF"[usize::from(nibble & 0x0f)])
}

/// The bytes without leading or trailing ASCII whitespace.
fn trim_ascii(mut bytes: &[u8]) -> &[u8] {
    while bytes.first().is_some_and(u8::is_ascii_whitespace) {
        bytes = &bytes[1..];
    }
    while bytes.last().is_some_and(u8::is_ascii_whitespace) {
        bytes = &bytes[..bytes.len() - 1];
    }
    bytes
}

/// Decodes `%XX` escapes in a URI path; `None` for a malformed escape.
fn percent_decode(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'%' {
            let high = bytes.get(index + 1).copied().and_then(hex_value)?;
            let low = bytes.get(index + 2).copied().and_then(hex_value)?;
            out.push((high << 4) | low);
            index += 3;
        } else {
            out.push(byte);
            index += 1;
        }
    }
    Some(out)
}

/// One hex digit's value, upper or lower case.
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_uri_list_round_trips_spaces_unicode_and_escaped_bytes() {
        let paths = ["/tmp/one two.txt", "/tmp/café/файл.txt", "/tmp/a%41#c.bin"];
        let encoded = encode_paths(&paths);
        assert!(
            encoded.contains("file:///tmp/one%20two.txt\r\n"),
            "{encoded}"
        );
        assert!(encoded.contains("file:///tmp/caf%C3%A9/"), "{encoded}");
        assert_eq!(parse_paths(encoded.as_bytes(), 64), paths);
    }

    #[test]
    fn comments_blank_lines_crlf_and_localhost_file_uris_are_accepted() {
        let payload = b"# comment\r\n\r\nfile:///tmp/a.txt\r\nfile://localhost/tmp/b%20c.txt\n\r\nfile:///tmp/a.txt\r\n";
        assert_eq!(
            parse_paths(payload, 64),
            [String::from("/tmp/a.txt"), String::from("/tmp/b c.txt")]
        );
    }

    #[test]
    fn remote_malformed_relative_and_non_file_lines_are_skipped() {
        let payload = b"https://example.test/x\nfile://other/tmp/x\nfile:///tmp/%zz\nfile://relative\nfile:///tmp/ok\nfile:///tmp/bad%00\nfile:///tmp/%ff\nfile://\n";
        assert_eq!(parse_paths(payload, 64), [String::from("/tmp/ok")]);
    }

    #[test]
    fn too_many_paths_refuses_the_whole_payload() {
        let payload = b"file:///tmp/a\nfile:///tmp/b\nfile:///tmp/c\n";
        assert_eq!(parse_paths(payload, 2), Vec::<String>::new());
        assert_eq!(parse_paths(payload, 3).len(), 3);
        assert!(parse_paths(b"file:///tmp/a\n", 0).is_empty());
    }
}
