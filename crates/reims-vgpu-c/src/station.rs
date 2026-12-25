//! The Wi-Fi station (`rvg_station_*`, docs/api.md section 4): the host side of the reims-wlan
//! device, whose guest driver is this repository's own kext. The host moves the guest's requests
//! in and the events for it out as records of the device's wire (`reims_wlan_wire.h`), which the
//! library alone reads and writes; the frames are the host's, on its own network backend.

use std::ffi::{CStr, c_char, c_void};

use reims_vgpu_wireless::station::made_up::MadeUp;
use reims_vgpu_wireless::station::{Radio, Reports, Station};

use crate::status::{RVG_ERR_HOST_RESOURCES, RVG_ERR_INVALID_ARGUMENT, RVG_OK, RvgStatus};
use crate::table::Ctx;
use crate::{ffi, handle, null_handle, sized};

/// A station's radio (RvgStationConfig): a made-up one, whose networks the host names
/// (rvg_station_command).
pub const RVG_STATION_RADIO_MADE_UP: u32 = 1;

/// A station's radio: the host's own, which its NetworkManager manages. Linux hosts alone have it.
pub const RVG_STATION_RADIO_NETWORK_MANAGER: u32 = 2;

/// A station's radio: the host's own, by Windows' Native Wifi API. Windows hosts alone have it.
pub const RVG_STATION_RADIO_NATIVE_WIFI: u32 = 3;

/// `wake(ctx)`: events for the guest wait, and none did before, or a network the guest left is due
/// to end; the host calls rvg_station_next_event until it gives none, once the VM runs. On any
/// thread, one call at a time: a thread of the library's, or the host's own inside
/// rvg_station_request or rvg_station_command. It calls no rvg_station_* function, and waits for
/// no lock the host holds while it calls one: rvg_station_release waits for a call under way.
/// QEMU's schedules a bottom half.
pub type RvgStationWakeFn = Option<unsafe extern "C-unwind" fn(ctx: *mut c_void)>;

/// The station's callbacks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgStationCallbacks {
    /// sizeof(RvgStationCallbacks) as the host was compiled.
    pub struct_size: u32,
    /// The host's own pointer, which wake gets as its `ctx`: no call of it comes once the station's
    /// release has returned.
    pub ctx: *mut c_void,
    /// Tells the host that events wait (RvgStationWakeFn); required.
    pub wake: RvgStationWakeFn,
}

// SAFETY: repr(C), a u32 first, then a pointer and an optional function pointer.
unsafe impl sized::HostStruct for RvgStationCallbacks {}

/// What a station is made with.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgStationConfig {
    /// sizeof(RvgStationConfig) as the host was compiled.
    pub struct_size: u32,
    /// The radio: RVG_STATION_RADIO_MADE_UP, or the host's own, RVG_STATION_RADIO_NETWORK_MANAGER
    /// or RVG_STATION_RADIO_NATIVE_WIFI.
    pub radio: u32,
    /// The callbacks; required.
    pub callbacks: *const RvgStationCallbacks,
}

// SAFETY: repr(C), a u32 first, then an integer and a pointer.
unsafe impl sized::HostStruct for RvgStationConfig {}

/// The Wi-Fi station.
pub struct RvgStation {
    inner: Inner,
}

struct Inner {
    wifi: Station,
    /// The made-up radio's commands, where the radio is that one.
    made_up: Option<MadeUp>,
}

/// The station behind a handle, or the process's end for NULL.
///
/// # Safety
/// `station` is NULL or a live station handle.
unsafe fn live<'a>(station: *const RvgStation, call: &'static str) -> &'a Inner {
    // SAFETY: the caller's contract.
    let s = unsafe { handle::get(station) }.unwrap_or_else(|| null_handle(call));
    &s.inner
}

/// A new station, whose Wi-Fi the guest has not turned on yet. Refusals: RVG_ERR_INVALID_ARGUMENT
/// (no config or out-pointer, no wake, a radio this host has none of), RVG_ERR_HOST_RESOURCES (no
/// thread for the radio; or no radio of the host's that this process may use, which a line of the
/// log says why). It waits for the host's NetworkManager or Windows' Wi-Fi service, 10 s at the
/// most. Calls back: never.
///
/// # Safety
/// `config` is NULL or a live config; `station` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_station_create(
    config: *const RvgStationConfig,
    station: *mut *mut RvgStation,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { create(config, station) }
    })
}

/// rvg_station_create's body.
///
/// # Safety
/// As rvg_station_create's.
unsafe fn create(config: *const RvgStationConfig, station: *mut *mut RvgStation) -> RvgStatus {
    // SAFETY: the caller's contract.
    let c = match unsafe { sized::read(config) } {
        Ok(Some(c)) => c,
        Ok(None) => return RVG_ERR_INVALID_ARGUMENT,
        Err(s) => return s,
    };
    // SAFETY: the config's contract: NULL or a live table.
    let callbacks = match unsafe { sized::read_or_zero(c.callbacks) } {
        Ok(t) => t,
        Err(s) => return s,
    };
    let known = c.radio == RVG_STATION_RADIO_MADE_UP
        || cfg!(target_os = "linux") && c.radio == RVG_STATION_RADIO_NETWORK_MANAGER
        || cfg!(windows) && c.radio == RVG_STATION_RADIO_NATIVE_WIFI;
    let (Some(wake), true, false) = (callbacks.wake, known, station.is_null()) else {
        return RVG_ERR_INVALID_ARGUMENT;
    };
    reims_vgpu_vulkan::core::logging::init();
    let ctx = Ctx::new(callbacks.ctx);
    let mut commands = None;
    let started = Station::new(
        move || {
            let ctx = ctx.get();
            // SAFETY: the host's function over its ctx.
            ffi::host_call("wake", || unsafe { wake(ctx) });
        },
        |reports| {
            if c.radio != RVG_STATION_RADIO_MADE_UP {
                return host_radio(reports);
            }
            let (radio, made_up) = MadeUp::start(reports)?;
            commands = Some(made_up);
            Ok(radio)
        },
    );
    let wifi = match started {
        Ok(wifi) => wifi,
        Err(error) => {
            log::warn!("station not created: {error}");
            return RVG_ERR_HOST_RESOURCES;
        }
    };
    let inner = Inner {
        wifi,
        made_up: commands,
    };
    let made = RvgStation { inner };
    // SAFETY: the caller's contract: `station` is writable.
    unsafe { station.write(handle::new(made)) };
    RVG_OK
}

/// The host's own radio.
#[cfg(target_os = "linux")]
fn host_radio(reports: Reports) -> std::io::Result<Box<dyn Radio>> {
    reims_vgpu_wireless::station::network_manager::NetworkManager::start(
        reports,
        crate::awdl::files(),
    )
}

/// The host's own radio.
#[cfg(windows)]
fn host_radio(reports: Reports) -> std::io::Result<Box<dyn Radio>> {
    reims_vgpu_wireless::station::native_wifi::NativeWifi::start(reports, crate::awdl::files())
}

/// No radio of the host's is built for here, and `create` has refused it.
#[cfg(not(any(target_os = "linux", windows)))]
fn host_radio(_: Reports) -> std::io::Result<Box<dyn Radio>> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Releases the station and its radio; a wake under way ends first, and none comes after. NULL does
/// nothing. Calls back: never.
///
/// # Safety
/// `station` is NULL or a live station handle, not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_station_release(station: *mut RvgStation) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { handle::release(station) }
    })
}

/// The device's reset (the machine's, or the guest's driver stopping it): the guest's Wi-Fi is
/// off until it turns it on, its scan and its join are ended, and the events that wait for it are
/// dropped. The host's connection stays, one the guest left within the last 2 s too. On any
/// thread. Calls back: never.
///
/// # Safety
/// `station` is a live station handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_station_reset(station: *mut RvgStation) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(station, "rvg_station_reset") }.wifi.reset();
    })
}

/// Takes the word the guest's driver wrote to `RWL_REG_DRIVER`, for the log alone: whether it
/// knows the guest's macOS and has started. Nothing else goes by it, and any value is taken. The
/// host passes on one for each boot of the guest, and 0 as the machine is reset after one. On any
/// thread. Calls back: never.
///
/// # Safety
/// `station` is a live station handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_station_driver(station: *mut RvgStation, word: u32) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(station, "rvg_station_driver") }
            .wifi
            .driver(word);
    })
}

/// Takes one record of the guest's request ring, `len` bytes at `record` as the guest wrote
/// them: the library checks every field, and drops a malformed one. The host passes on a copy
/// the guest cannot write to. On any thread. Calls back: wake.
///
/// # Safety
/// `station` is a live station handle; `record` has `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_station_request(
    station: *mut RvgStation,
    record: *const u8,
    len: usize,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let s = unsafe { live(station, "rvg_station_request") };
        if len > 0 && !record.is_null() {
            // SAFETY: the caller's contract.
            s.wifi
                .request(unsafe { std::slice::from_raw_parts(record, len) });
        }
    })
}

/// Moves the next event for the guest into `buf` and answers its length, a record for one slot
/// of the event ring; 0 where none waits, or where the next is longer than `cap`, which then
/// stays. A `cap` of RWL_EVENT_MAX takes every event. The host calls it only while the VM runs, as
/// the station takes that for the guest being there: a network the guest joined and then left ends
/// here, 2 s after the leave. On any thread. Calls back: never.
///
/// # Safety
/// `station` is a live station handle; `buf` has `cap` writable bytes, or `cap` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_station_next_event(
    station: *mut RvgStation,
    buf: *mut u8,
    cap: usize,
) -> usize {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let s = unsafe { live(station, "rvg_station_next_event") };
        if buf.is_null() {
            return 0;
        }
        let Some(event) = s.wifi.next_event(cap) else {
            return 0;
        };
        // SAFETY: the caller's contract, and an event is no longer than the `cap` asked for.
        unsafe { std::ptr::copy_nonoverlapping(event.as_ptr(), buf, event.len()) };
        event.len()
    })
}

/// Moves the made-up radio, for a harness: `commands` are those
/// `crates/reims-vgpu-wireless/src/station/made_up.rs` lists, or the word `ready`, which has the
/// guest's driver tell macOS once more that the adapter is there. Text that is neither is
/// RVG_ERR_INVALID_ARGUMENT, as every command but `ready` is for another radio, and nothing of it
/// is carried out. On any thread. Calls back: wake.
///
/// # Safety
/// `station` is a live station handle; `commands` is NULL or a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_station_command(
    station: *mut RvgStation,
    commands: *const c_char,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let s = unsafe { live(station, "rvg_station_command") };
        if commands.is_null() {
            return RVG_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: the caller's contract.
        let Ok(commands) = unsafe { CStr::from_ptr(commands) }.to_str() else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        if commands == "ready" {
            s.wifi.announce_ready();
            return RVG_OK;
        }
        match s.made_up.as_ref().map(|radio| radio.command(commands)) {
            Some(Ok(())) => RVG_OK,
            _ => RVG_ERR_INVALID_ARGUMENT,
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use reims_vgpu_wireless::station::wire::{
        RWL_DRIVER_SAME_TYPES, RWL_EVENT_MAX, RWL_EVENT_READY,
    };

    use super::*;

    /// Counts a station's wakes in its `ctx`.
    unsafe extern "C-unwind" fn wake(ctx: *mut c_void) {
        // SAFETY: the test's count, which outlives its station.
        let wakes = unsafe { &*ctx.cast::<AtomicUsize>() };
        wakes.fetch_add(1, Ordering::SeqCst);
    }

    fn callbacks(wakes: &AtomicUsize) -> RvgStationCallbacks {
        RvgStationCallbacks {
            struct_size: sized::size_u32::<RvgStationCallbacks>(),
            ctx: std::ptr::from_ref(wakes).cast_mut().cast(),
            wake: Some(wake),
        }
    }

    fn config(callbacks: &RvgStationCallbacks) -> RvgStationConfig {
        RvgStationConfig {
            struct_size: sized::size_u32::<RvgStationConfig>(),
            radio: RVG_STATION_RADIO_MADE_UP,
            callbacks,
        }
    }

    /// A station takes requests and commands, and gives its events within the room asked for; a
    /// release of NULL does nothing
    #[test]
    fn create_command_release() {
        let wakes = AtomicUsize::new(0);
        let cb = callbacks(&wakes);
        let c = config(&cb);
        let mut s = std::ptr::null_mut();
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(unsafe { rvg_station_create(&c, &mut s) }, RVG_OK);
        let mut buf = [0u8; RWL_EVENT_MAX as usize];
        // SAFETY: `s` is live until its release, and each buffer has the bytes named.
        unsafe {
            assert_eq!(rvg_station_next_event(s, buf.as_mut_ptr(), buf.len()), 0);
            rvg_station_request(s, buf.as_ptr(), 16);
            rvg_station_request(s, std::ptr::null(), 0);
            assert_eq!(rvg_station_command(s, c"ready".as_ptr()), RVG_OK);
            assert_eq!(wakes.load(Ordering::SeqCst), 1);
            assert_eq!(rvg_station_next_event(s, buf.as_mut_ptr(), 15), 0);
            assert_eq!(rvg_station_next_event(s, buf.as_mut_ptr(), buf.len()), 16);
            assert_eq!(buf[..4], RWL_EVENT_READY.to_le_bytes());
            assert_eq!(
                rvg_station_command(s, c"net name=x channel=36".as_ptr()),
                RVG_OK
            );
            for wrong in [c"net", c"ready;", c"net name=\xff channel=1"] {
                assert_eq!(
                    rvg_station_command(s, wrong.as_ptr()),
                    RVG_ERR_INVALID_ARGUMENT
                );
            }
            assert_eq!(
                rvg_station_command(s, std::ptr::null()),
                RVG_ERR_INVALID_ARGUMENT
            );
            rvg_station_driver(s, RWL_DRIVER_SAME_TYPES);
            rvg_station_driver(s, u32::MAX);
            rvg_station_reset(s);
            rvg_station_release(s);
            rvg_station_release(std::ptr::null_mut());
        }
    }

    /// A config with no wake, with an unknown radio, another host's among them, or of another size
    /// than the library's is refused, and so is none
    #[test]
    fn refusals() {
        let wakes = AtomicUsize::new(0);
        let cb = callbacks(&wakes);
        let silent = RvgStationCallbacks { wake: None, ..cb };
        let silent = config(&silent);
        let mut unknown = config(&cb);
        unknown.radio = 0;
        let mut elsewhere = config(&cb);
        elsewhere.radio = if cfg!(windows) {
            RVG_STATION_RADIO_NETWORK_MANAGER
        } else {
            RVG_STATION_RADIO_NATIVE_WIFI
        };
        let mut long = config(&cb);
        long.struct_size += 8;
        let mut s = std::ptr::null_mut();
        for config in [
            &raw const silent,
            &raw const unknown,
            &raw const elsewhere,
            &raw const long,
            std::ptr::null(),
        ] {
            // SAFETY: NULL or a live config, and a writable out-pointer.
            assert_eq!(
                unsafe { rvg_station_create(config, &mut s) },
                RVG_ERR_INVALID_ARGUMENT
            );
        }
        // SAFETY: a live config; a NULL out-pointer is refused.
        let status = unsafe { rvg_station_create(&config(&cb), std::ptr::null_mut()) };
        assert_eq!(status, RVG_ERR_INVALID_ARGUMENT);
        assert!(s.is_null());
    }
}
