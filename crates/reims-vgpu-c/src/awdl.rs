//! AWDL (`rvg_awdl_*`, docs/api.md section 4): the host side of the reims-wlan device's second part,
//! Apple's direct Wi-Fi link, which AirDrop goes over. The host moves the guest's requests in and
//! the events for it out as records of the device's wire (`reims_wlan_wire.h`), which the library
//! alone reads and writes, and the guest's Ethernet frames both ways: unlike the station's, they
//! never reach the host's network.

use std::ffi::{CStr, c_char, c_void};
use std::sync::LazyLock;

use reims_vgpu_wireless::awdl::{Awdl, Files};

use crate::status::{RVG_ERR_HOST_RESOURCES, RVG_ERR_INVALID_ARGUMENT, RVG_OK, RvgStatus};
use crate::table::Ctx;
use crate::{ffi, handle, null_handle, sized};

/// AWDL's radio (RvgAwdlConfig): one that a service on this host has, over the socket it listens
/// on. Hosts with Unix sockets that this library uses, Linux and macOS, alone have it.
pub const RVG_AWDL_RADIO_SERVICE: u32 = 1;

/// `wake(ctx)`: events for the guest wait where none did, or frames where none did, or there is room
/// again for the frame rvg_awdl_send last had none for; the host calls rvg_awdl_next_event and
/// rvg_awdl_receive until each gives none, and rvg_awdl_send again, once the VM runs. On any
/// thread, one call at a time: a thread of the library's, or the host's own inside
/// rvg_awdl_request or rvg_awdl_send. It calls no rvg_awdl_* function, and waits for no lock the
/// host holds while it calls one: rvg_awdl_release waits for a call under way. QEMU's schedules a
/// bottom half.
pub type RvgAwdlWakeFn = Option<unsafe extern "C-unwind" fn(ctx: *mut c_void)>;

/// AWDL's callbacks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgAwdlCallbacks {
    /// sizeof(RvgAwdlCallbacks) as the host was compiled.
    pub struct_size: u32,
    /// The host's own pointer, which wake gets as its `ctx`: no call of it comes once AWDL's
    /// release has returned.
    pub ctx: *mut c_void,
    /// Tells the host that events or frames wait, or that there is room again (RvgAwdlWakeFn);
    /// required.
    pub wake: RvgAwdlWakeFn,
}

// SAFETY: repr(C), a u32 first, then a pointer and an optional function pointer.
unsafe impl sized::HostStruct for RvgAwdlCallbacks {}

/// What AWDL is made with.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgAwdlConfig {
    /// sizeof(RvgAwdlConfig) as the host was compiled.
    pub struct_size: u32,
    /// The radio: RVG_AWDL_RADIO_SERVICE.
    pub radio: u32,
    /// The path of the socket its service listens on, in UTF-8; required. The library copies it.
    pub socket: *const c_char,
    /// The callbacks; required.
    pub callbacks: *const RvgAwdlCallbacks,
}

// SAFETY: repr(C), a u32 first, then an integer and two pointers.
unsafe impl sized::HostStruct for RvgAwdlConfig {}

/// One device's AWDL.
pub struct RvgAwdl {
    inner: Awdl,
}

/// The AWDL behind a handle, or the process's end for NULL.
///
/// # Safety
/// `awdl` is NULL or a live AWDL handle.
unsafe fn live<'a>(awdl: *const RvgAwdl, call: &'static str) -> &'a Awdl {
    // SAFETY: the caller's contract.
    let a = unsafe { handle::get(awdl) }.unwrap_or_else(|| null_handle(call));
    &a.inner
}

/// A new AWDL, which the guest has not turned on yet. The radio's service may be away: it is asked
/// for each time the guest turns AWDL on, and the guest is told where there is none. It is asked
/// once here for what the guest is to plan for (rvg_awdl_channels, rvg_awdl_capabilities), and
/// waited for 2 s at most. Refusals: RVG_ERR_INVALID_ARGUMENT (no config or out-pointer, no socket
/// or one not in UTF-8, no wake, a radio this host has none of), RVG_ERR_HOST_RESOURCES (no
/// thread). Calls back: never.
///
/// # Safety
/// `config` is NULL or a live config; `awdl` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_create(
    config: *const RvgAwdlConfig,
    awdl: *mut *mut RvgAwdl,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { create(config, awdl) }
    })
}

/// The files that go over the guest's direct link. A process runs one guest, and the host makes its
/// AWDL and its station apart, in either order, so what one is to know of the other is the
/// process's.
pub(crate) fn files() -> Files {
    static FILES: LazyLock<Files> = LazyLock::new(Files::default);
    FILES.clone()
}

/// rvg_awdl_create's body.
///
/// # Safety
/// As rvg_awdl_create's.
unsafe fn create(config: *const RvgAwdlConfig, awdl: *mut *mut RvgAwdl) -> RvgStatus {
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
    let known = cfg!(unix) && c.radio == RVG_AWDL_RADIO_SERVICE;
    let there = known && !c.socket.is_null() && !awdl.is_null();
    let (Some(wake), true) = (callbacks.wake, there) else {
        return RVG_ERR_INVALID_ARGUMENT;
    };
    // SAFETY: the config's contract: a C string.
    let Ok(socket) = unsafe { CStr::from_ptr(c.socket) }.to_str() else {
        return RVG_ERR_INVALID_ARGUMENT;
    };
    reims_vgpu_vulkan::core::logging::init();
    let ctx = Ctx::new(callbacks.ctx);
    let made = Awdl::new(
        move || {
            let ctx = ctx.get();
            // SAFETY: the host's function over its ctx.
            ffi::host_call("wake", || unsafe { wake(ctx) });
        },
        reims_vgpu_wireless::awdl::service_at(socket),
        reims_vgpu_wireless::awdl::plan_at(socket),
        files(),
    );
    let inner = match made {
        Ok(inner) => inner,
        Err(error) => {
            log::warn!("awdl not created: {error}");
            return RVG_ERR_HOST_RESOURCES;
        }
    };
    // SAFETY: the caller's contract: `awdl` is writable.
    unsafe { awdl.write(handle::new(RvgAwdl { inner })) };
    RVG_OK
}

/// Releases AWDL, which goes off the air; a wake under way ends first, and none comes after. NULL
/// does nothing. Calls back: never.
///
/// # Safety
/// `awdl` is NULL or a live AWDL handle, not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_release(awdl: *mut RvgAwdl) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { handle::release(awdl) }
    })
}

/// The device's reset (the machine's, or the guest's driver stopping it): AWDL is off until the
/// guest turns it on, and the events and frames that wait for it are dropped. On any thread. Calls
/// back: never.
///
/// # Safety
/// `awdl` is a live AWDL handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_reset(awdl: *mut RvgAwdl) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(awdl, "rvg_awdl_reset") }.reset();
    })
}

/// The channels beside 6 that the host may put the radio on for the guest, the wire's
/// RWL_AWDL_CHANNEL_* bits, the same for the handle's life. 0, also where the radio's service did
/// not answer at the create, is channel 6 alone. The radio is on one channel at a time and may
/// move while AWDL is on, and the clock events say which. On any thread. Calls back: never.
///
/// # Safety
/// `awdl` is a live AWDL handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_channels(awdl: *const RvgAwdl) -> u32 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let a = unsafe { live(awdl, "rvg_awdl_channels") };
        a.channels().0.into()
    })
}

/// What the radio hears of 802.11n and of 802.11ac on the channel it will be on: the 26 bytes of the
/// HT Capabilities element's body, the last two 0, at `ht`, and the 12 of VHT Capabilities' at `vht`,
/// which the guest's macOS puts into its frames for the other nodes. They say what the link can do,
/// which is 20 MHz wide, not all the card can. Each is all zeros where there is none, and both are
/// the same for the handle's life. On any thread. Calls back: never.
///
/// # Safety
/// `awdl` is a live AWDL handle; `ht` is NULL or has room for 26 bytes, and `vht` for 12.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_capabilities(awdl: *const RvgAwdl, ht: *mut u8, vht: *mut u8) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let plan = unsafe { live(awdl, "rvg_awdl_capabilities") }.plan();
        // SAFETY: as above.
        unsafe {
            if !ht.is_null() {
                ht.cast::<[u8; 26]>().write(plan.ht);
            }
            if !vht.is_null() {
                vht.cast::<[u8; 12]>().write(plan.vht);
            }
        }
    })
}

/// Hands the `len` bytes at `bytes` to `take`, where there are any.
///
/// # Safety
/// `bytes` has `len` readable bytes, or is NULL, or `len` is 0.
unsafe fn give(bytes: *const u8, len: usize, take: impl FnOnce(&[u8])) {
    if len > 0 && !bytes.is_null() {
        // SAFETY: the caller's contract.
        take(unsafe { std::slice::from_raw_parts(bytes, len) });
    }
}

/// Copies what `next` gives for `cap` bytes into `buf`, and answers its length.
///
/// # Safety
/// `buf` has `cap` writable bytes, or is NULL, or `cap` is 0.
unsafe fn take(buf: *mut u8, cap: usize, next: impl FnOnce(usize) -> Option<Vec<u8>>) -> usize {
    if buf.is_null() {
        return 0;
    }
    let Some(taken) = next(cap) else {
        return 0;
    };
    // SAFETY: the caller's contract, and `next` gives no more than the `cap` asked for.
    unsafe { std::ptr::copy_nonoverlapping(taken.as_ptr(), buf, taken.len()) };
    taken.len()
}

/// Takes one record of the guest's AWDL request ring, `len` bytes at `record` as the guest wrote
/// them: the library checks every field, and drops a malformed one. The host passes on a copy the
/// guest cannot write to. On any thread. Calls back: wake.
///
/// # Safety
/// `awdl` is a live AWDL handle; `record` has `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_request(awdl: *mut RvgAwdl, record: *const u8, len: usize) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let a = unsafe { live(awdl, "rvg_awdl_request") };
        // SAFETY: the caller's contract.
        unsafe { give(record, len, |record| a.request(record)) };
    })
}

/// Moves the next AWDL event for the guest into `buf` and answers its length, a record for one
/// slot of the event ring; 0 where none waits, or where the next is longer than `cap`, which then
/// stays. A `cap` of RWL_AWDL_EVENT_MAX takes every event. On any thread. Calls back: never.
///
/// # Safety
/// `awdl` is a live AWDL handle; `buf` has `cap` writable bytes, or `cap` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_next_event(
    awdl: *mut RvgAwdl,
    buf: *mut u8,
    cap: usize,
) -> usize {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let a = unsafe { live(awdl, "rvg_awdl_next_event") };
        // SAFETY: the caller's contract.
        unsafe { take(buf, cap, |room| a.next_event(room)) }
    })
}

/// Sends one Ethernet frame of the guest's, `len` bytes at `frame` with no check sequence, under
/// rvg_awdl_request's rules for the bytes. The link carries IPv6 from the guest's own address: any
/// other frame is dropped, as is every one while AWDL is off. False where the library has no room
/// for this one: the host keeps it and those behind it, in the guest's own ring, and sends it again
/// after the next wake, which comes once there is room, or once AWDL is off. That holds back what
/// the guest sends, where a loss would slow its TCP down. On any thread. Calls back: wake.
///
/// # Safety
/// `awdl` is a live AWDL handle; `frame` has `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_send(awdl: *mut RvgAwdl, frame: *const u8, len: usize) -> bool {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let a = unsafe { live(awdl, "rvg_awdl_send") };
        let mut taken = true;
        // SAFETY: the caller's contract.
        unsafe { give(frame, len, |frame| taken = a.send(frame)) };
        taken
    })
}

/// Moves the next Ethernet frame for the guest into `buf` and answers its length, with no check
/// sequence; 0 where none waits, or where the next is longer than `cap`, which then stays. A `cap`
/// of RWL_FRAME_MAX takes every frame. On any thread. Calls back: never.
///
/// # Safety
/// `awdl` is a live AWDL handle; `buf` has `cap` writable bytes, or `cap` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_awdl_receive(awdl: *mut RvgAwdl, buf: *mut u8, cap: usize) -> usize {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let a = unsafe { live(awdl, "rvg_awdl_receive") };
        // SAFETY: the caller's contract.
        unsafe { take(buf, cap, |room| a.receive(room)) }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// Counts AWDL's wakes in its `ctx`.
    unsafe extern "C-unwind" fn wake(ctx: *mut c_void) {
        // SAFETY: the test's count, which outlives its AWDL.
        let wakes = unsafe { &*ctx.cast::<AtomicUsize>() };
        wakes.fetch_add(1, Ordering::SeqCst);
    }

    fn callbacks(wakes: &AtomicUsize) -> RvgAwdlCallbacks {
        RvgAwdlCallbacks {
            struct_size: sized::size_u32::<RvgAwdlCallbacks>(),
            ctx: std::ptr::from_ref(wakes).cast_mut().cast(),
            wake: Some(wake),
        }
    }

    fn config(callbacks: &RvgAwdlCallbacks) -> RvgAwdlConfig {
        RvgAwdlConfig {
            struct_size: sized::size_u32::<RvgAwdlConfig>(),
            radio: RVG_AWDL_RADIO_SERVICE,
            socket: c"/nonexistent/air".as_ptr(),
            callbacks,
        }
    }

    /// AWDL with no service at its socket is made, and the guest that turns it on is told so,
    /// within the room asked for; a release of NULL does nothing
    #[cfg(unix)]
    #[test]
    fn create_turn_on_release() {
        use reims_vgpu_wireless::station::wire::{RWL_AWDL_EVENT_MAX, RWL_AWDL_EVENT_STATE};

        let wakes = AtomicUsize::new(0);
        let cb = callbacks(&wakes);
        let c = config(&cb);
        let mut a = std::ptr::null_mut();
        // SAFETY: a live config and a writable out-pointer.
        assert_eq!(unsafe { rvg_awdl_create(&c, &mut a) }, RVG_OK);
        let mut buf = [0u8; RWL_AWDL_EVENT_MAX as usize];
        // RwlAwdlPower: its kind, its length, on, and an address.
        let mut on = [0u8; 28];
        (on[0], on[4]) = (1, 28);
        (on[16], on[20], on[25]) = (1, 2, 7);
        // SAFETY: `a` is live until its release, and each buffer has the bytes named.
        unsafe {
            assert_eq!(rvg_awdl_channels(a), 0);
            let (mut ht, mut vht) = ([1; 26], [1; 12]);
            rvg_awdl_capabilities(a, ht.as_mut_ptr(), vht.as_mut_ptr());
            assert_eq!((ht, vht), ([0; 26], [0; 12]), "no service");
            rvg_awdl_capabilities(a, std::ptr::null_mut(), std::ptr::null_mut());
            assert_eq!(rvg_awdl_next_event(a, buf.as_mut_ptr(), buf.len()), 0);
            rvg_awdl_request(a, std::ptr::null(), 0);
            rvg_awdl_request(a, on.as_ptr(), on.len());
            // From a thread of the library's, once that found no service.
            for _ in 0..20_000 {
                if wakes.load(Ordering::SeqCst) > 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(wakes.load(Ordering::SeqCst), 1);
            assert_eq!(rvg_awdl_next_event(a, buf.as_mut_ptr(), 27), 0);
            assert_eq!(rvg_awdl_next_event(a, buf.as_mut_ptr(), buf.len()), 28);
            assert_eq!(buf[..4], RWL_AWDL_EVENT_STATE.to_le_bytes());
            assert!(rvg_awdl_send(a, buf.as_ptr(), 60), "AWDL is off");
            assert_eq!(rvg_awdl_receive(a, buf.as_mut_ptr(), buf.len()), 0);
            rvg_awdl_reset(a);
            rvg_awdl_release(a);
            rvg_awdl_release(std::ptr::null_mut());
        }
    }

    /// A config with no wake or socket, with a socket that is no text, with an unknown radio, or of
    /// another size than the library's is refused, and so is none
    #[test]
    fn refusals() {
        let wakes = AtomicUsize::new(0);
        let cb = callbacks(&wakes);
        let silent = RvgAwdlCallbacks { wake: None, ..cb };
        let silent = config(&silent);
        let good = config(&cb);
        let nowhere = RvgAwdlConfig {
            socket: std::ptr::null(),
            ..good
        };
        let no_text = RvgAwdlConfig {
            socket: c"/\xff".as_ptr(),
            ..good
        };
        let unknown = RvgAwdlConfig { radio: 2, ..good };
        let long = RvgAwdlConfig {
            struct_size: good.struct_size + 8,
            ..good
        };
        let mut a = std::ptr::null_mut();
        for config in [
            &raw const silent,
            &raw const nowhere,
            &raw const no_text,
            &raw const unknown,
            &raw const long,
            std::ptr::null(),
        ] {
            // SAFETY: NULL or a live config, and a writable out-pointer.
            assert_eq!(
                unsafe { rvg_awdl_create(config, &mut a) },
                RVG_ERR_INVALID_ARGUMENT
            );
        }
        // SAFETY: a live config; a NULL out-pointer is refused.
        let status = unsafe { rvg_awdl_create(&good, std::ptr::null_mut()) };
        assert_eq!(status, RVG_ERR_INVALID_ARGUMENT);
        assert!(a.is_null());
    }
}
