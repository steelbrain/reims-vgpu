//! What the host's own Bluetooth service, BlueZ, has of the host's adapters, asked over D-Bus. The
//! sharing service (the crate `reims-vgpu-bt-arbiter`) asks it for the adapter it gives back: BlueZ
//! refuses one that comes while it has another of the same address, and does not try it again.

use std::io::{self, ErrorKind};
use std::path::Path;
use std::time::Duration;

use crate::station::network_manager::{SYSTEM_BUS, bus};

/// BlueZ's name on the bus.
const BLUEZ: &str = "org.bluez";
/// An adapter's interface.
const ADAPTER: &str = "org.bluez.Adapter1";
/// The bus and BlueZ answer within this, each.
const WITHIN: Duration = Duration::from_secs(1);

/// What BlueZ says of one adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Has {
    /// BlueZ has it, switched on or off.
    Adapter,
    /// BlueZ runs and does not have it.
    NoAdapter,
    /// The host runs no BlueZ, or no system bus.
    NoBluez,
}

/// Whether BlueZ has the adapter hci`index`. BlueZ is not started for it.
///
/// # Errors
/// Where the bus or BlueZ does not answer in time, or with something else.
pub fn has(index: u16) -> io::Result<Has> {
    has_on(Path::new(SYSTEM_BUS), index)
}

/// [`has`] on the bus at `path`.
fn has_on(path: &Path, index: u16) -> io::Result<Has> {
    let head = bus::Head {
        path: Some(format!("/org/bluez/hci{index}")),
        interface: Some("org.freedesktop.DBus.Properties".into()),
        member: Some("Get".into()),
        destination: Some(BLUEZ.into()),
        ..bus::Head::default()
    };
    let args = [bus::Arg::Text(ADAPTER), bus::Arg::Text("Address")];
    let answer = match bus::ask(path, WITHIN, &head, &args) {
        Ok(answer) => answer,
        Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::ConnectionRefused) => {
            return Ok(Has::NoBluez);
        }
        Err(e) => return Err(e),
    };
    if answer.kind != bus::ERROR {
        return Ok(Has::Adapter);
    }
    let error = answer.head.error.unwrap_or_default();
    match error.strip_prefix("org.freedesktop.DBus.Error.") {
        Some("UnknownObject" | "UnknownMethod" | "UnknownInterface") => Ok(Has::NoAdapter),
        Some("ServiceUnknown" | "NameHasNoOwner") => Ok(Has::NoBluez),
        _ => Err(io::Error::other(format!("BlueZ answered {error}"))),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;
    use std::path::PathBuf;

    use super::*;

    /// What [`has_on`] says of hci3 where the bus answers its call with `kind` and `error`.
    #[expect(clippy::disallowed_methods, reason = "the test's bus runs beside it")]
    fn answered(kind: u8, error: Option<&str>) -> io::Result<Has> {
        let path = std::env::temp_dir().join(format!("rvg-bluez-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let head = bus::Head {
            error: error.map(str::to_owned),
            reply: Some(2),
            ..bus::Head::default()
        };
        let answer = bus::write(kind, 1, &head, &[]);
        let bus = std::thread::spawn(move || {
            let (mut to, _) = listener.accept().unwrap();
            let mut from = BufReader::new(to.try_clone().unwrap());
            for _ in 0..3 {
                from.read_line(&mut String::new()).unwrap();
            }
            to.write_all(b"DATA\r\nOK 0\r\n").unwrap();
            let mut from = bus::Incoming::of(from);
            assert_eq!(from.next().unwrap().head.member.as_deref(), Some("Hello"));
            let call = from.next().unwrap().head;
            assert_eq!(call.path.as_deref(), Some("/org/bluez/hci3"));
            to.write_all(answer.bytes()).unwrap();
        });
        let said = has_on(&path, 3);
        bus.join().unwrap();
        std::fs::remove_file(&path).unwrap();
        said
    }

    /// BlueZ's answer is the adapter, its error for a path it does not have is no adapter, and the
    /// bus's error for a name nobody has is no BlueZ; any other error is one.
    #[test]
    fn what_bluez_has_is_told_from_its_answer() {
        assert_eq!(answered(bus::RETURN, None).unwrap(), Has::Adapter);
        let error = |name: &str| {
            let name = format!("org.freedesktop.DBus.Error.{name}");
            answered(bus::ERROR, Some(&name))
        };
        assert_eq!(error("UnknownObject").unwrap(), Has::NoAdapter);
        assert_eq!(error("UnknownMethod").unwrap(), Has::NoAdapter);
        assert_eq!(error("ServiceUnknown").unwrap(), Has::NoBluez);
        assert!(error("AccessDenied").is_err());
        let nowhere = PathBuf::from("/nowhere/bus");
        assert_eq!(has_on(&nowhere, 0).unwrap(), Has::NoBluez);
    }
}
