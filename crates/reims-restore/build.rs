//! Gives reims-restore its version, as `REIMS_RESTORE_VERSION`, which `reims-restore --version`
//! shows: the version of the commit its checkout is at, or the one the build is given, read as
//! reims-ctl's build reads its own (`../reims-ctl/src/build_stamp.rs`, which this includes), and
//! read again where the checkout's HEAD moves or the build is given another version. A given
//! version that is not one stops the build.

#[allow(dead_code)] // reims-ctl's stamp, which reims-restore does not carry
#[path = "../reims-ctl/src/build_stamp.rs"]
mod build_stamp;

fn main() {
    let crate_dir =
        std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let root = crate_dir.join("../..");
    let version = build_stamp::read_version(&root).unwrap_or_else(|e| panic!("{e}"));
    println!("cargo::rustc-env=REIMS_RESTORE_VERSION={version}");
    println!("cargo::rerun-if-env-changed={}", build_stamp::VERSION_VAR);
    println!("cargo::rerun-if-changed=build.rs");
    println!(
        "cargo::rerun-if-changed={}",
        crate_dir.join("../reims-ctl/src/build_stamp.rs").display()
    );
    for file in build_stamp::git_files(&root) {
        println!("cargo::rerun-if-changed={}", file.display());
    }
}
