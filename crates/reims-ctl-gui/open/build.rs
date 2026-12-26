//! Gives the program the project's icon, as reims-ctl-gui's own build does.

use std::path::{Path, PathBuf};

#[path = "../icon_resource.rs"]
mod icon_resource;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=../icon_resource.rs");
    let icon = Path::new("../../reims-vgpu-window/icon/reims-vgpu-256.png");
    println!("cargo::rerun-if-changed={}", icon.display());
    if std::env::var_os("CARGO_CFG_WINDOWS").is_none() {
        return;
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets it"));
    match icon_resource::object(icon, &out) {
        Ok(object) => println!("cargo::rustc-link-arg-bins={}", object.display()),
        Err(e) => println!("cargo::warning=reims-ctl-open.exe has no icon of its own: {e}"),
    }
}
