//! `reims-vgpu-awdl-air SOCKET [LOSE [CHANNEL [WORD...]]]`, the words `more`, `copies`, `mac`,
//! `moves`, `home`, `plain` and `slow`: a made-up air for the guests of one
//! computer ([`reims_vgpu_awdl::hub`]). Each QEMU whose reims-wlan device has AWDL over SOCKET is a
//! radio on it, on CHANNEL, which is 6, 44 or 149, and 6 where none is given. One frame in LOSE is lost, or
//! none. With `more` the guests are told that the radios hear 802.11n and 802.11ac, which changes
//! nothing on the air. With `copies`, data for a group goes to each guest by its own address alone.
//! With `mac`, whoever connects to SOCKET.mac has a Mac's place, which is on several channels in
//! turn. With `moves`, the other radios go where that one is most while data flows, and with `home`
//! they and the Mac have their own connections on one channel, where the Mac then is nearly always.
//! While SOCKET.networks is there, a file of two channels, those are the channels of their connection,
//! 0 for none, and of the Mac's, looked at twice a second. In a session, as macOS has for AirPlay, each is where
//! its guest's own macOS plans it. With `plain` the guests are told of no such session.
//! With `slow` each frame keeps the air as long as one did between two real cards, about 1.05 ms.
//! The proof boots' alone: it touches no radio.
//!
//! With either, a guest whose process takes no move, as `reims-vgpu-awdl-radio-try node` is one, stays
//! on CHANNEL, and it says each time that such a one and a radio that moves meet again.
//!
//! It makes SOCKET, readable and writable by its own user alone, and goes on until it is ended.
//! Every 10 s in which frames passed, it says how many.

use std::process::ExitCode;

#[cfg(unix)]
fn main() -> ExitCode {
    unix::main()
}

#[cfg(not(unix))]
fn main() -> ExitCode {
    eprintln!("reims-vgpu-awdl-air: this system has none of its sockets");
    ExitCode::FAILURE
}

#[cfg(unix)]
mod unix {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;
    use std::process::ExitCode;
    use std::time::Duration;

    use reims_vgpu_awdl::hub::{Hub, Networks};

    pub fn main() -> ExitCode {
        let mut args = std::env::args().skip(1);
        let socket = args.next();
        let lose = args.next().map_or(Ok(0), |n| n.parse());
        let channel = args.next().map_or(Ok(6), |n| n.parse());
        let words: Vec<_> = args.collect();
        let all = ["more", "copies", "mac", "moves", "home", "plain", "slow"];
        let known = words.iter().all(|w| all.contains(&w.as_str()));
        let (Some(socket), Ok(lose), Ok(channel @ (6 | 44 | 149)), true) =
            (socket, lose, channel, known)
        else {
            eprintln!("usage: reims-vgpu-awdl-air SOCKET [LOSE [6 | 44 | 149 [WORD...]]]");
            return ExitCode::from(2);
        };
        match run(&socket, channel, lose, &words) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("reims-vgpu-awdl-air: {error}");
                ExitCode::FAILURE
            }
        }
    }

    /// The networks in a file's `text`.
    fn networks(text: &str) -> Option<Networks> {
        let mut words = text.split_whitespace();
        let mut channel = || words.next()?.parse().ok();
        let (ours, theirs) = (channel()?, channel()?);
        Some(Networks {
            ours: Some(ours).filter(|c| *c != 0),
            theirs,
        })
    }

    /// Has the two be on the networks that the file at `path` names, whenever it names others.
    fn follow_the_networks(hub: &Hub, path: String) -> std::io::Result<()> {
        let hub = hub.clone();
        let mut last = None;
        let mut look = move || {
            let now = std::fs::read_to_string(&path).ok();
            let now = now.as_deref().and_then(networks);
            if let Some(n) = now.filter(|_| now != last) {
                println!("reims-vgpu-awdl-air: the two are on {n:?}");
                hub.on(n);
                last = now;
            }
        };
        // The first guest is told by it already.
        look();
        #[allow(
            clippy::disallowed_types,
            reason = "a thread of the made-up air's, which calls no driver"
        )]
        std::thread::Builder::new()
            .name("reims-vgpu.awdl-networks".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(500));
                    look();
                }
            })?;
        Ok(())
    }

    fn run(socket: &str, channel: u8, lose: u32, words: &[String]) -> std::io::Result<()> {
        let listener = UnixListener::bind(socket)?;
        std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
        let hub = Hub::new(channel, lose);
        if words.iter().any(|w| w == "more") {
            hub.hears_more();
        }
        if words.iter().any(|w| w == "copies") {
            hub.copies();
        }
        if words.iter().any(|w| w == "moves") {
            hub.moves();
        }
        if words.iter().any(|w| w == "home") {
            hub.moves_home();
            follow_the_networks(&hub, format!("{socket}.networks"))?;
        }
        if words.iter().any(|w| w == "plain") {
            hub.no_sessions();
        }
        if words.iter().any(|w| w == "slow") {
            hub.slows(Duration::from_micros(830));
        }
        if words.iter().any(|w| w == "mac") {
            let its = format!("{socket}.mac");
            let listener = UnixListener::bind(&its)?;
            std::fs::set_permissions(&its, std::fs::Permissions::from_mode(0o600))?;
            let hub = hub.clone();
            #[allow(
                clippy::disallowed_types,
                reason = "a thread of the made-up air's, which calls no driver"
            )]
            std::thread::Builder::new()
                .name("reims-vgpu.awdl-mac".into())
                .spawn(move || {
                    if let Err(error) = hub.listen_for(&listener, true) {
                        eprintln!("reims-vgpu-awdl-air: {error}");
                    }
                })?;
        }
        println!("reims-vgpu-awdl-air: ready");
        let told = hub.clone();
        #[allow(
            clippy::disallowed_types,
            reason = "a thread of the made-up air's, which calls no driver"
        )]
        std::thread::Builder::new()
            .name("reims-vgpu.awdl-told".into())
            .spawn(move || {
                let mut last = told.passed();
                loop {
                    std::thread::sleep(Duration::from_secs(10));
                    let now = told.passed();
                    if now != last {
                        println!(
                            "reims-vgpu-awdl-air: {} frames, {} unheard",
                            now.sent, now.unheard
                        );
                    }
                    last = now;
                }
            })?;
        hub.listen(&listener)
    }
}
