//! The rewrite of the degradation counts under the C API (docs/api.md, "The degradation counts"):
//! a graphics device the C API makes is on the process's platform, as a host's is, so its create
//! starts the thread that writes the counts again as they change, and its release ends it. A test
//! binary of its own, on the platform the library is built on (the crate's unit tests run on the
//! testkit's), whose one device is the only one that holds the rewrite.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::ffi::c_void;
use std::time::Duration;

use reims_vgpu_c::graphics::{
    RVG_GUEST_ARCH_X86_64, RvgGraphicsCallbacks, RvgGraphicsDeviceConfig,
    rvg_graphics_device_create, rvg_graphics_device_release,
};
use reims_vgpu_c::status::RVG_OK;

unsafe extern "C-unwind" fn destroy(_ctx: *mut c_void) {}

unsafe extern "C-unwind" fn raise(_ctx: *mut c_void, _vector: u32) {}

/// The C API's create of a headless device starts one thread of the counts' rewrite, and the
/// device's release ends it. It counts the process's threads, so it holds only where no other
/// test runs in its process: under nextest, which runs each test in a process of its own, and
/// under `cargo test` while it is its binary's one test
#[test]
fn the_c_api_s_create_starts_the_counts_rewrite_and_the_release_ends_it() {
    let callbacks = RvgGraphicsCallbacks {
        struct_size: size_of::<RvgGraphicsCallbacks>() as u32,
        ctx: std::ptr::null_mut(),
        destroy: Some(destroy),
        raise_interrupt: Some(raise),
        cursor_glyph: None,
        cursor_show: None,
        cursor_move: None,
        route_doorbell: None,
        route_doorbell_page: None,
        cursor_glyph_at: None,
        cursor_show_at: None,
        cursor_move_at: None,
        pool_add: None,
        pool_remove: None,
        scanout_written: None,
    };
    let config = RvgGraphicsDeviceConfig {
        struct_size: size_of::<RvgGraphicsDeviceConfig>() as u32,
        callbacks: &callbacks,
        window: std::ptr::null(),
        memory_map: std::ptr::null(),
        memory_files: std::ptr::null(),
        guest_arch: RVG_GUEST_ARCH_X86_64,
        doorbell_pages: 0,
        display_count: 0,
        display_windows: std::ptr::null(),
        pool_physical_address: 0,
        pool_physical_length: 0,
        pool_host_memory: 0,
        headless_mode_width: 0,
        headless_mode_height: 0,
        headless_modes: std::ptr::null(),
        connected_displays: 0,
        loads_snapshot: 0,
    };
    assert_eq!(reims_vgpu::counts_rewrite_threads(), 0);
    let mut device = std::ptr::null_mut();
    // SAFETY: a live config and out-pointer.
    assert_eq!(
        unsafe { rvg_graphics_device_create(&config, &mut device) },
        RVG_OK
    );
    assert_eq!(reims_vgpu::counts_rewrite_threads(), 1);
    // SAFETY: the device, not used again.
    unsafe { rvg_graphics_device_release(device) };
    for _ in 0..2000 {
        if reims_vgpu::counts_rewrite_threads() == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(reims_vgpu::counts_rewrite_threads(), 0);
}
