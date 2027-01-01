//! Gives the Windows program the project's icon, which Explorer, the Start menu and the taskbar
//! show: a resource that MinGW's or LLVM's windres makes of it. Where there is no windres, the
//! build says so and the program has Windows' own icon. Gives the macOS program an Info.plist with
//! the texts macOS shows where it asks for the microphone, the camera or a folder for a VM.

use std::path::{Path, PathBuf};

mod icon_resource;

fn main() {
    let icon = "../reims-vgpu-window/icon/reims-vgpu-256.png";
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=icon_resource.rs");
    println!("cargo::rerun-if-changed={icon}");
    println!("cargo::rerun-if-changed={USAGE}");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets it"));
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos") {
        let plist = info_plist(&out).expect("write Info.plist");
        println!(
            "cargo::rustc-link-arg-bin=reims-ctl-gui=-Wl,-sectcreate,__TEXT,__info_plist,{}",
            plist.display()
        );
    }
    if std::env::var_os("CARGO_CFG_WINDOWS").is_none() {
        return;
    }
    // Helper invocations enter reims_ctl::main on this executable's main
    // thread. Give the shared CLI parser the same reserve as reims-ctl.exe.
    let stack = if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        "/STACK:8388608"
    } else {
        "-Wl,--stack,8388608"
    };
    println!("cargo::rustc-link-arg-bin=reims-ctl-gui={stack}");
    match icon_resource::object(Path::new(icon), &out) {
        Ok(object) => println!("cargo::rustc-link-arg-bins={}", object.display()),
        Err(e) => println!("cargo::warning=reims-ctl-gui.exe has no icon of its own: {e}"),
    }
}

/// The usage texts of the app that reims-ctl writes (its app_entry.rs).
const USAGE: &str = "../reims-ctl/src/app_entry/usage.xml";

/// The program's Info.plist, in `out`, under that app's identifier.
fn info_plist(out: &Path) -> std::io::Result<PathBuf> {
    let usage = std::fs::read_to_string(USAGE)?;
    let file = out.join("Info.plist");
    let text = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleIdentifier</key>
	<string>com.reims-vgpu.reims-ctl</string>
	<key>CFBundleName</key>
	<string>reims-ctl</string>
	<key>NSHighResolutionCapable</key>
	<true/>
{usage}</dict>
</plist>
"#
    );
    std::fs::write(&file, text)?;
    Ok(file)
}
