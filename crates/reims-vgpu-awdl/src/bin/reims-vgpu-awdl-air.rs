//! `reims-vgpu-awdl-air SOCKET [LOSE [CHANNEL [more] [copies] [mac] [moves] [home] [slow]]]`: a made-up air for the guests of one
//! computer ([`reims_vgpu_awdl::hub`]). Each QEMU whose reims-wlan device has AWDL over SOCKET is a
//! radio on it, on CHANNEL, which is 6, 44 or 149, and 6 where none is given. One frame in LOSE is lost, or
//! none. With `more` the guests are told that the radios hear 802.11n and 802.11ac, which changes
//! nothing on the air. With `copies`, data for a group goes to each guest by its own address alone.
//! With `mac`, whoever connects to SOCKET.mac has a Mac's place, which is on several channels in
//! turn. With `moves`, the other radios go where that one is most while data flows, and with `home`
//! they and the Mac have their own connections on one channel, where the Mac then is nearly always.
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

    use reims_vgpu_awdl::hub::Hub;

    pub fn main() -> ExitCode {
        let mut args = std::env::args().skip(1);
        let socket = args.next();
        let lose = args.next().map_or(Ok(0), |n| n.parse());
        let channel = args.next().map_or(Ok(6), |n| n.parse());
        let words: Vec<_> = args.collect();
        let known = words
            .iter()
            .all(|w| ["more", "copies", "mac", "moves", "home", "slow"].contains(&w.as_str()));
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
