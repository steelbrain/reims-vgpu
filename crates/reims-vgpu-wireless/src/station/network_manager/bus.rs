//! The part of D-Bus that following NetworkManager, and one question to BlueZ
//! ([`crate::bluetooth::bluez`]), take (the D-Bus specification, "Type System",
//! "Message Protocol" and "Authentication Protocol"): one connection to the system bus, method
//! calls written, and every kind of message read. Little-endian messages alone, as both ends are
//! on one host; no file descriptors.
//!
//! What a message carries may be a network's name or its key: no type here can be printed, and a
//! message that is written is cleared as it is dropped.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use super::super::Secret;

/// The bus's own name.
pub(super) const BUS: &str = "org.freedesktop.DBus";

/// A method call.
pub(crate) const CALL: u8 = 1;
/// A call's answer.
pub(crate) const RETURN: u8 = 2;
/// A call's failure.
pub(crate) const ERROR: u8 = 3;
/// A signal.
pub(super) const SIGNAL: u8 = 4;

/// The most bytes a message has (the specification's own bound).
const MESSAGE_MAX: usize = 128 << 20;
/// How deep types may lie in each other: the specification's 32 arrays and 32 structs.
const DEPTH_MAX: usize = 64;
/// A line of the login has no more.
const LINE_MAX: u64 = 4096;

fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

/// A value read. A variant is the value it holds.
pub(super) enum Value {
    Bool(bool),
    /// An integer of any size; one of 64 bits without a sign has its bits kept.
    Number(i64),
    /// A string, an object path or a signature.
    Text(String),
    /// An array of bytes.
    Bytes(Vec<u8>),
    /// Any other array, or a struct.
    List(Vec<Value>),
    Map(Vec<(Value, Value)>),
    /// A floating-point number, which nothing here reads.
    Real,
}

impl Value {
    pub(super) fn truth(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub(super) fn number(&self) -> Option<i64> {
        match self {
            Value::Number(value) => Some(*value),
            _ => None,
        }
    }

    pub(super) fn text(&self) -> Option<&str> {
        match self {
            Value::Text(value) => Some(value),
            _ => None,
        }
    }

    pub(super) fn bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Bytes(value) => Some(value),
            _ => None,
        }
    }

    pub(super) fn list(&self) -> &[Value] {
        match self {
            Value::List(values) => values,
            _ => &[],
        }
    }

    /// The value a map has at the text `key`.
    pub(super) fn at(&self, key: &str) -> Option<&Value> {
        let Value::Map(entries) = self else {
            return None;
        };
        let entry = entries.iter().find(|entry| entry.0.text() == Some(key))?;
        Some(&entry.1)
    }

    /// A map's entries with their text keys.
    pub(super) fn entries(self) -> impl Iterator<Item = (String, Value)> {
        let entries = match self {
            Value::Map(entries) => entries,
            _ => Vec::new(),
        };
        entries.into_iter().filter_map(|(key, value)| match key {
            Value::Text(key) => Some((key, value)),
            _ => None,
        })
    }
}

/// A value to write.
pub(crate) enum Arg<'a> {
    Text(&'a str),
    Path(&'a str),
    Bool(bool),
    Int(i32),
    Word(u32),
    Bytes(&'a [u8]),
    Texts(&'a [&'a str]),
    /// Arrays of bytes.
    Blobs(&'a [&'a [u8]]),
    /// Named values, each a variant.
    Map(&'a [(&'a str, Arg<'a>)]),
    /// Named groups of named values.
    Groups(&'a [(&'a str, Vec<(&'a str, Arg<'a>)>)]),
    // What NetworkManager alone sends, for the tests that play it.
    #[cfg(test)]
    Byte(u8),
    #[cfg(test)]
    Long(i64),
    #[cfg(test)]
    Paths(&'a [&'a str]),
    /// Several sets of named values.
    #[cfg(test)]
    Maps(&'a [&'a [(&'a str, Arg<'a>)]]),
    /// A state and its reason.
    #[cfg(test)]
    Pair(u32, u32),
    /// Texts by texts.
    #[cfg(test)]
    Words(&'a [(&'a str, &'a str)]),
    /// Groups by the paths of their objects.
    #[cfg(test)]
    Objects(&'a [(&'a str, Arg<'a>)]),
}

/// How far a type's first byte is aligned.
fn alignment(kind: u8) -> usize {
    match kind {
        b'n' | b'q' => 2,
        b'b' | b'i' | b'u' | b'h' | b's' | b'o' | b'a' => 4,
        b'x' | b't' | b'd' | b'(' | b'{' => 8,
        _ => 1,
    }
}

fn pad(out: &mut Vec<u8>, to: usize) {
    out.resize(out.len().next_multiple_of(to), 0);
}

fn put_text(out: &mut Vec<u8>, text: &str) {
    pad(out, 4);
    // No text here is near 4 GiB.
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    out.push(0);
}

fn put_signature(out: &mut Vec<u8>, signature: &str) {
    // A signature has at most 255 bytes; those written here are far shorter.
    out.push(signature.len() as u8);
    out.extend_from_slice(signature.as_bytes());
    out.push(0);
}

/// An array whose items, aligned to `item`, `body` writes.
fn put_array(out: &mut Vec<u8>, item: usize, body: impl FnOnce(&mut Vec<u8>)) {
    pad(out, 4);
    let length = out.len();
    out.extend_from_slice(&[0; 4]);
    pad(out, item);
    let start = out.len();
    body(out);
    let bytes = ((out.len() - start) as u32).to_le_bytes();
    out[length..length + 4].copy_from_slice(&bytes);
}

impl Arg<'_> {
    fn signature(&self) -> &'static str {
        match self {
            Arg::Text(_) => "s",
            Arg::Path(_) => "o",
            Arg::Bool(_) => "b",
            Arg::Int(_) => "i",
            Arg::Word(_) => "u",
            Arg::Bytes(_) => "ay",
            Arg::Texts(_) => "as",
            Arg::Blobs(_) => "aay",
            Arg::Map(_) => "a{sv}",
            Arg::Groups(_) => "a{sa{sv}}",
            #[cfg(test)]
            Arg::Byte(_) => "y",
            #[cfg(test)]
            Arg::Long(_) => "x",
            #[cfg(test)]
            Arg::Paths(_) => "ao",
            #[cfg(test)]
            Arg::Maps(_) => "aa{sv}",
            #[cfg(test)]
            Arg::Pair(..) => "(uu)",
            #[cfg(test)]
            Arg::Words(_) => "a{ss}",
            #[cfg(test)]
            Arg::Objects(_) => "a{oa{sa{sv}}}",
        }
    }

    /// Writes the value behind `out`, whose first byte is aligned to 8.
    fn put(&self, out: &mut Vec<u8>) {
        let word = |out: &mut Vec<u8>, value: u32| {
            pad(out, 4);
            out.extend_from_slice(&value.to_le_bytes());
        };
        match self {
            Arg::Text(text) | Arg::Path(text) => put_text(out, text),
            Arg::Bool(value) => word(out, u32::from(*value)),
            Arg::Int(value) => word(out, value.cast_unsigned()),
            Arg::Word(value) => word(out, *value),
            Arg::Bytes(bytes) => put_array(out, 1, |out| out.extend_from_slice(bytes)),
            Arg::Texts(texts) => put_array(out, 4, |out| {
                for text in *texts {
                    put_text(out, text);
                }
            }),
            Arg::Blobs(blobs) => put_array(out, 4, |out| {
                for blob in *blobs {
                    Arg::Bytes(blob).put(out);
                }
            }),
            Arg::Map(entries) => put_array(out, 8, |out| {
                for (name, value) in *entries {
                    pad(out, 8);
                    put_text(out, name);
                    put_signature(out, value.signature());
                    value.put(out);
                }
            }),
            Arg::Groups(groups) => put_array(out, 8, |out| {
                for (name, entries) in *groups {
                    pad(out, 8);
                    put_text(out, name);
                    Arg::Map(entries).put(out);
                }
            }),
            #[cfg(test)]
            Arg::Byte(value) => out.push(*value),
            #[cfg(test)]
            Arg::Long(value) => {
                pad(out, 8);
                out.extend_from_slice(&value.to_le_bytes());
            }
            #[cfg(test)]
            Arg::Paths(paths) => Arg::Texts(paths).put(out),
            #[cfg(test)]
            Arg::Maps(maps) => put_array(out, 4, |out| {
                for map in *maps {
                    Arg::Map(map).put(out);
                }
            }),
            #[cfg(test)]
            Arg::Pair(first, second) => {
                pad(out, 8);
                word(out, *first);
                word(out, *second);
            }
            #[cfg(test)]
            Arg::Words(words) => put_array(out, 8, |out| {
                for (name, value) in *words {
                    pad(out, 8);
                    put_text(out, name);
                    put_text(out, value);
                }
            }),
            #[cfg(test)]
            Arg::Objects(objects) => put_array(out, 8, |out| {
                for (path, groups) in *objects {
                    pad(out, 8);
                    put_text(out, path);
                    groups.put(out);
                }
            }),
        }
    }
}

/// A message's header fields.
#[derive(Default)]
pub(crate) struct Head {
    pub(crate) path: Option<String>,
    pub(crate) interface: Option<String>,
    pub(crate) member: Option<String>,
    /// The name of an error.
    pub(crate) error: Option<String>,
    /// The serial of the call this answers.
    pub(crate) reply: Option<u32>,
    pub(crate) destination: Option<String>,
    /// Who sent it, which the bus itself writes.
    pub(crate) sender: Option<String>,
}

const PATH: u8 = 1;
const INTERFACE: u8 = 2;
const MEMBER: u8 = 3;
const ERROR_NAME: u8 = 4;
const REPLY: u8 = 5;
const DESTINATION: u8 = 6;
const SENDER: u8 = 7;
const SIGNATURE: u8 = 8;

/// A message read.
pub(crate) struct Message {
    pub(crate) kind: u8,
    /// Its sender's number for it.
    pub(super) serial: u32,
    pub(crate) head: Head,
    signature: String,
    /// It may hold a key: NetworkManager's question for a new one shows the old.
    body: Secret,
}

/// A message's bytes. They ask that no service is started for it, and that nobody is asked for a
/// password by the bus.
pub(crate) fn write(kind: u8, serial: u32, head: &Head, args: &[Arg<'_>]) -> Secret {
    const NO_REPLY: u8 = 1;
    const NO_AUTO_START: u8 = 2;
    // Room for the longest message there is, a join's, so that growing leaves no copy of its key.
    let mut body = Secret(Vec::with_capacity(4096));
    let mut signature = String::new();
    for arg in args {
        signature.push_str(arg.signature());
        arg.put(&mut body.0);
    }
    let mut out = Vec::with_capacity(8192);
    let flags = if kind == CALL {
        NO_AUTO_START
    } else {
        NO_REPLY
    };
    out.extend_from_slice(&[b'l', kind, flags, 1]);
    out.extend_from_slice(&(body.0.len() as u32).to_le_bytes());
    out.extend_from_slice(&serial.to_le_bytes());
    put_array(&mut out, 8, |out| {
        let mut field = |code: u8, kind: &str, text: &Option<String>| {
            if let Some(text) = text {
                pad(out, 8);
                out.push(code);
                put_signature(out, kind);
                put_text(out, text);
            }
        };
        field(PATH, "o", &head.path);
        field(INTERFACE, "s", &head.interface);
        field(MEMBER, "s", &head.member);
        field(ERROR_NAME, "s", &head.error);
        field(DESTINATION, "s", &head.destination);
        field(SENDER, "s", &head.sender);
        if let Some(reply) = head.reply {
            pad(out, 8);
            out.push(REPLY);
            put_signature(out, "u");
            Arg::Word(reply).put(out);
        }
        if !signature.is_empty() {
            pad(out, 8);
            out.push(SIGNATURE);
            put_signature(out, "g");
            put_signature(out, &signature);
        }
    });
    pad(&mut out, 8);
    out.extend_from_slice(&body.0);
    Secret(out)
}

/// The bytes of a message being read.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Option<&'a [u8]> {
        let bytes = self.bytes.get(self.at..)?.get(..length)?;
        self.at += length;
        Some(bytes)
    }

    fn align(&mut self, to: usize) -> Option<()> {
        let skipped = self.at.next_multiple_of(to) - self.at;
        self.take(skipped).map(drop)
    }

    fn number<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.align(N)?;
        self.take(N)?.first_chunk().copied()
    }

    fn word(&mut self) -> Option<u32> {
        self.number().map(u32::from_le_bytes)
    }

    fn text(&mut self, length: usize) -> Option<String> {
        let text = std::str::from_utf8(self.take(length)?).ok()?;
        (self.take(1)? == [0]).then(|| text.to_owned())
    }

    fn signature(&mut self) -> Option<String> {
        let [length] = self.number()?;
        self.text(length.into())
    }

    /// The value of the first type of `signature`, which is taken off it.
    fn value(&mut self, signature: &mut &[u8], depth: usize) -> Option<Value> {
        let kind = *signature.first()?;
        let whole = type_length(signature, depth)?;
        let (own, rest) = signature.split_at_checked(whole)?;
        *signature = rest;
        let value = match kind {
            b'y' => Value::Number(self.number::<1>()?[0].into()),
            b'n' => Value::Number(i16::from_le_bytes(self.number()?).into()),
            b'q' => Value::Number(u16::from_le_bytes(self.number()?).into()),
            b'i' => Value::Number(i32::from_le_bytes(self.number()?).into()),
            b'u' | b'h' => Value::Number(self.word()?.into()),
            b'x' | b't' => Value::Number(i64::from_le_bytes(self.number()?)),
            b'd' => {
                self.number::<8>()?;
                Value::Real
            }
            b'b' => Value::Bool(self.word()? != 0),
            b's' | b'o' => {
                let length = self.word()? as usize;
                Value::Text(self.text(length)?)
            }
            b'g' => Value::Text(self.signature()?),
            b'v' => {
                let signature = self.signature()?;
                let mut inner = signature.as_bytes();
                let value = self.value(&mut inner, depth + 1)?;
                return inner.is_empty().then_some(value);
            }
            b'(' => {
                self.align(8)?;
                let mut inner = own.get(1..whole - 1)?;
                let mut values = Vec::new();
                while !inner.is_empty() {
                    values.push(self.value(&mut inner, depth + 1)?);
                }
                Value::List(values)
            }
            b'a' => self.array(own.get(1..)?, depth)?,
            _ => return None,
        };
        Some(value)
    }

    /// An array of the type `item`.
    fn array(&mut self, item: &[u8], depth: usize) -> Option<Value> {
        let length = self.word()? as usize;
        let kind = *item.first()?;
        self.align(alignment(kind))?;
        if kind == b'y' {
            return Some(Value::Bytes(self.take(length)?.to_vec()));
        }
        let end = self.at.checked_add(length)?;
        if end > self.bytes.len() {
            return None;
        }
        let pair = if kind == b'{' {
            Some(item.get(1..item.len() - 1)?)
        } else {
            None
        };
        let (mut values, mut entries) = (Vec::new(), Vec::new());
        while self.at < end {
            if let Some(mut pair) = pair {
                self.align(8)?;
                let key = self.value(&mut pair, depth + 1)?;
                entries.push((key, self.value(&mut pair, depth + 1)?));
            } else {
                values.push(self.value(&mut &*item, depth + 1)?);
            }
        }
        let value = match pair {
            Some(_) => Value::Map(entries),
            None => Value::List(values),
        };
        (self.at == end).then_some(value)
    }
}

/// How many bytes of `signature` its first type takes.
fn type_length(signature: &[u8], depth: usize) -> Option<usize> {
    if depth > DEPTH_MAX {
        return None;
    }
    let close = match signature.first()? {
        b'y' | b'b' | b'n' | b'q' | b'i' | b'u' | b'x' | b't' | b'd' | b'h' | b's' | b'o'
        | b'g' | b'v' => return Some(1),
        b'a' => return Some(1 + type_length(signature.get(1..)?, depth + 1)?),
        b'(' => b')',
        b'{' => b'}',
        _ => return None,
    };
    let (mut at, mut types) = (1, 0);
    while *signature.get(at)? != close {
        at += type_length(signature.get(at..)?, depth + 1)?;
        types += 1;
    }
    let whole = if close == b'}' { types == 2 } else { types > 0 };
    whole.then_some(at + 1)
}

impl Message {
    /// Its values; None where they are not what its signature says.
    pub(super) fn args(&self) -> Option<Vec<Value>> {
        let reader = Reader {
            bytes: self.body.bytes(),
            at: 0,
        };
        Self::values(reader, self.signature.as_bytes())
    }

    /// Its values behind a profile's settings, which are not read: they may hold a key.
    pub(super) fn args_behind_settings(&self) -> Option<Vec<Value>> {
        let signature = self.signature.strip_prefix("a{sa{sv}}")?;
        let mut reader = Reader {
            bytes: self.body.bytes(),
            at: 0,
        };
        let length = reader.word()? as usize;
        reader.align(8)?;
        reader.take(length)?;
        Self::values(reader, signature.as_bytes())
    }

    fn values(mut reader: Reader<'_>, mut signature: &[u8]) -> Option<Vec<Value>> {
        let mut args = Vec::new();
        while !signature.is_empty() {
            args.push(reader.value(&mut signature, 0)?);
        }
        Some(args)
    }

    /// The header in `bytes`, padding and all, of a message whose body is `body`.
    fn read(bytes: &[u8], body: Secret) -> Option<Message> {
        let mut reader = Reader { bytes, at: 12 };
        let kind = *bytes.get(1)?;
        let mut head = Head::default();
        let mut signature = String::new();
        for field in reader.value(&mut &b"a(yv)"[..], 0)?.list() {
            let [code, value] = field.list() else {
                return None;
            };
            let text = value.text().map(str::to_owned);
            match u8::try_from(code.number()?).ok()? {
                PATH => head.path = text,
                INTERFACE => head.interface = text,
                MEMBER => head.member = text,
                ERROR_NAME => head.error = text,
                REPLY => head.reply = value.number().and_then(|n| u32::try_from(n).ok()),
                DESTINATION => head.destination = text,
                SENDER => head.sender = text,
                SIGNATURE => signature = text?,
                _ => {}
            }
        }
        Some(Message {
            kind,
            serial: Reader { bytes, at: 8 }.word()?,
            head,
            signature,
            body,
        })
    }
}

/// What comes in on a connection.
pub(crate) struct Incoming(BufReader<UnixStream>);

impl Incoming {
    /// The messages that come in on `stream`, which has no login of its own to do.
    pub(super) fn new(stream: UnixStream) -> Incoming {
        Incoming(BufReader::new(stream))
    }

    /// The messages behind a login that `reader` has read.
    #[cfg(test)]
    pub(crate) fn of(reader: BufReader<UnixStream>) -> Incoming {
        Incoming(reader)
    }

    /// The next message, waited for as long as the stream's read timeout says.
    ///
    /// # Errors
    /// The stream's own, and `InvalidData` for what is no message; the connection is of no more
    /// use after either.
    pub(crate) fn next(&mut self) -> io::Result<Message> {
        const FIXED: usize = 16;
        let mut bytes = vec![0; FIXED];
        self.0.read_exact(&mut bytes)?;
        let mut reader = Reader {
            bytes: &bytes,
            at: 4,
        };
        let body = reader.word().ok_or_else(invalid)? as usize;
        reader.at = 12;
        let fields = reader.word().ok_or_else(invalid)? as usize;
        let head = (FIXED + fields).next_multiple_of(8);
        if bytes[0] != b'l' || head + body > MESSAGE_MAX {
            return Err(invalid());
        }
        bytes.resize(head, 0);
        self.0.read_exact(&mut bytes[FIXED..])?;
        let mut rest = Secret(vec![0; body]);
        self.0.read_exact(&mut rest.0)?;
        Message::read(&bytes, rest).ok_or_else(invalid)
    }

    /// Sets how long [`Incoming::next`] waits; None for ever.
    ///
    /// # Errors
    /// The stream's own.
    pub(super) fn wait(&self, within: Option<Duration>) -> io::Result<()> {
        self.0.get_ref().set_read_timeout(within)
    }

    /// The login's end: the bus takes this process for the user the kernel says it is.
    fn admitted(&mut self) -> io::Result<()> {
        for _ in 0..2 {
            let mut line = String::new();
            (&mut self.0).take(LINE_MAX).read_line(&mut line)?;
            if line.starts_with("OK ") && line.ends_with('\n') {
                return Ok(());
            }
            if line != "DATA\r\n" {
                break;
            }
        }
        Err(io::ErrorKind::PermissionDenied.into())
    }
}

/// A connection to the bus at `path`, logged in but not yet named (its `Hello`): the side to
/// write to and the side to read. No single write or read of it takes longer than `within`.
///
/// # Errors
/// Where there is no bus, or it does not let this process in.
pub(super) fn open(path: &Path, within: Duration) -> io::Result<(UnixStream, Incoming)> {
    let mut stream = UnixStream::connect(path)?;
    stream.set_write_timeout(Some(within))?;
    stream.set_read_timeout(Some(within))?;
    let mut incoming = Incoming::new(stream.try_clone()?);
    // EXTERNAL with no name given: the bus goes by the socket's own credentials.
    stream.write_all(b"\0AUTH EXTERNAL\r\nDATA\r\nBEGIN\r\n")?;
    incoming.admitted()?;
    Ok((stream, incoming))
}

/// The answer to the one call that `head` and `args` make, over a connection of its own to the bus
/// at `path`. No single write or read of it takes longer than `within`.
///
/// # Errors
/// [`open`]'s, and where the bus lets the connection go or does not answer in time.
pub(crate) fn ask(
    path: &Path,
    within: Duration,
    head: &Head,
    args: &[Arg<'_>],
) -> io::Result<Message> {
    /// The call's serial, behind the `Hello`'s.
    const ASKED: u32 = 2;
    let (mut to, mut from) = open(path, within)?;
    let hello = Head {
        path: Some("/org/freedesktop/DBus".into()),
        interface: Some(BUS.into()),
        member: Some("Hello".into()),
        destination: Some(BUS.into()),
        ..Head::default()
    };
    to.write_all(write(CALL, 1, &hello, &[]).bytes())?;
    to.write_all(write(CALL, ASKED, head, args).bytes())?;
    loop {
        let message = from.next()?;
        if message.head.reply == Some(ASKED) {
            return Ok(message);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(message: &Secret) -> Message {
        let (mut from, to) = UnixStream::pair().unwrap();
        from.write_all(message.bytes()).unwrap();
        drop(from);
        Incoming::new(to).next().unwrap()
    }

    /// The specification's own examples of marshalled values ("Marshalling (Wire Format)"), in
    /// little-endian: an array of one 64-bit 5, whose padding its length leaves out, and three
    /// strings
    #[test]
    fn values_are_laid_out_as_the_specification_shows() {
        let mut out = Vec::new();
        Arg::Text("foo").put(&mut out);
        Arg::Text("+").put(&mut out);
        Arg::Text("bar").put(&mut out);
        assert_eq!(out, b"\x03\0\0\0foo\0\x01\0\0\0+\0\0\0\x03\0\0\0bar\0");
        let bytes = b"\x08\0\0\0\0\0\0\0\x05\0\0\0\0\0\0\0";
        let mut reader = Reader { bytes, at: 0 };
        let value = reader.value(&mut &b"ax"[..], 0).unwrap();
        assert_eq!(value.list()[0].number(), Some(5));
        assert_eq!(reader.at, bytes.len());
    }

    #[test]
    fn a_message_is_read_as_it_was_written() {
        let head = Head {
            path: Some("/a/b".into()),
            interface: Some("c.d".into()),
            member: Some("E".into()),
            reply: Some(7),
            destination: Some(":1.2".into()),
            ..Head::default()
        };
        let groups = [(
            "one",
            vec![("number", Arg::Int(-5)), ("on", Arg::Bool(true))],
        )];
        let empty: [(&str, Arg<'_>); 0] = [];
        let args = [
            Arg::Groups(&groups),
            Arg::Map(&empty),
            Arg::Word(9),
            Arg::Blobs(&[b"abc", b""]),
            Arg::Texts(&["x", "yz"]),
        ];
        let message = read(&write(CALL, 3, &head, &args));
        assert_eq!((message.kind, message.serial), (CALL, 3));
        assert_eq!(message.head.path.as_deref(), Some("/a/b"));
        assert_eq!(message.head.member.as_deref(), Some("E"));
        assert_eq!(message.head.reply, Some(7));
        assert_eq!(message.signature, "a{sa{sv}}a{sv}uaayas");
        let args = message.args().unwrap();
        let one = args[0].at("one").unwrap();
        assert_eq!(one.at("number").and_then(Value::number), Some(-5));
        assert_eq!(one.at("on").and_then(Value::truth), Some(true));
        assert!(args[1].at("one").is_none());
        assert_eq!(args[2].number(), Some(9));
        assert_eq!(args[3].list()[0].bytes(), Some(&b"abc"[..]));
        assert_eq!(args[4].list()[1].text(), Some("yz"));
    }

    /// A body cut short or with a byte changed is refused or read as something else: it never
    /// ends the process
    #[test]
    fn a_broken_body_is_no_end() {
        let groups = [(
            "one",
            vec![("name", Arg::Text("two")), ("b", Arg::Bytes(b"xyz"))],
        )];
        let whole = read(&write(CALL, 1, &Head::default(), &[Arg::Groups(&groups)]));
        let with = |signature: &str, body: Vec<u8>| Message {
            kind: CALL,
            serial: 1,
            head: Head::default(),
            signature: signature.into(),
            body: Secret(body),
        };
        let bytes = whole.body.bytes();
        for length in 0..bytes.len() {
            let cut = with(&whole.signature, bytes[..length].to_vec());
            assert!(cut.args().is_none() && cut.args_behind_settings().is_none());
        }
        for at in 0..bytes.len() {
            for value in [0, 1, 0x7f, 0xff] {
                let mut body = bytes.to_vec();
                body[at] = value;
                let changed = with(&whole.signature, body);
                let _ = (changed.args(), changed.args_behind_settings());
            }
        }
        let deep = "a".repeat(255);
        for wrong in [
            "(",
            "()",
            "a",
            "{sv}",
            "a{s}",
            "a{sss}",
            "z",
            "(s",
            deep.as_str(),
        ] {
            assert!(with(wrong, vec![0; 64]).args().is_none(), "{wrong}");
        }
    }
}
