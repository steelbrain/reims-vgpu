//! `hevctry`, a program for a Windows PC of someone else's (`reims_vgpu_video::hevctry`).

#[cfg(windows)]
fn main() -> std::process::ExitCode {
    reims_vgpu_video::hevctry::main()
}

#[cfg(not(windows))]
fn main() {}
