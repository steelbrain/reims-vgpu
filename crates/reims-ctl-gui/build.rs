//! Gives the Windows program the project's icon, which Explorer, the Start menu and the taskbar
//! show: a resource that MinGW's or LLVM's windres makes of it. Where there is no windres, the
//! build says so and the program has Windows' own icon.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let icon = "../reims-vgpu-window/icon/reims-vgpu-256.png";
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={icon}");
    if std::env::var_os("CARGO_CFG_WINDOWS").is_none() {
        return;
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets it"));
    match resource(Path::new(icon), &out) {
        Ok(object) => println!("cargo::rustc-link-arg-bins={}", object.display()),
        Err(e) => println!("cargo::warning=reims-ctl-gui.exe has no icon of its own: {e}"),
    }
}

/// The object file in `out` that holds the PNG at `icon`, 256 pixels wide and high, as the
/// program's icon.
fn resource(icon: &Path, out: &Path) -> Result<PathBuf, String> {
    let png = std::fs::read(icon).map_err(|e| format!("{}: {e}", icon.display()))?;
    // An .ico of one picture: the header, then its entry, where 0 is 256 pixels, then the PNG.
    let mut ico = vec![0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 32, 0];
    ico.extend((png.len() as u32).to_le_bytes());
    ico.extend(22_u32.to_le_bytes());
    ico.extend(png);
    let write = |name: &str, bytes: &[u8]| {
        std::fs::write(out.join(name), bytes).map_err(|e| format!("{name}: {e}"))
    };
    write("icon.ico", &ico)?;
    write("icon.rc", b"1 ICON \"icon.ico\"\n")?;
    let mut said = String::new();
    for windres in ["x86_64-w64-mingw32-windres", "windres", "llvm-windres"] {
        // In `out`, whose own path may hold what windres can't read.
        let run = Command::new(windres)
            .args(["-i", "icon.rc", "-O", "coff", "-o", "icon.o"])
            .current_dir(out)
            .output();
        match run {
            Ok(o) if o.status.success() => return Ok(out.join("icon.o")),
            Ok(o) => said = String::from_utf8_lossy(&o.stderr).trim().to_owned(),
            Err(e) if said.is_empty() => said = format!("{windres}: {e}"),
            Err(_) => {}
        }
    }
    Err(said)
}
