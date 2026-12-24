//! `reims-vgpu-awdl-air SOCKET [LOSE]`: a made-up air for the guests of one computer
//! ([`reims_vgpu_awdl::hub`]). Each QEMU whose reims-wlan device has AWDL over SOCKET is a radio on
//! it. One frame in LOSE is lost, or none. The proof boots' alone: it touches no radio.
//!
//! It makes SOCKET, readable and writable by its own user alone, and goes on until it is ended.
//! Every 10 s in which frames passed, it says how many.

use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::process::ExitCode;
use std::time::Duration;

use reims_vgpu_awdl::hub::Hub;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (Some(socket), Ok(lose)) = (args.next(), args.next().map_or(Ok(0), |n| n.parse())) else {
        eprintln!("usage: reims-vgpu-awdl-air SOCKET [LOSE]");
        return ExitCode::from(2);
    };
    match run(&socket, lose) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("reims-vgpu-awdl-air: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(socket: &str, lose: u32) -> std::io::Result<()> {
    let listener = UnixListener::bind(socket)?;
    std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
    println!("reims-vgpu-awdl-air: ready");
    let hub = Hub::new(lose);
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
