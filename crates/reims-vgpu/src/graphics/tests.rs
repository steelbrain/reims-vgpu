use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use reims_vgpu_graphics::ops::{RGFX_COMMAND_BUFFER_OPS_OFFSET, RgfxCommandBuffer};
use reims_vgpu_graphics::wire::*;
use reims_vgpu_vulkan::core::platform::ObjId;
use reims_vgpu_vulkan::core::platform::device::GpuDevice;
use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
use reims_vgpu_vulkan::core::testkit::faults::Fault;
use reims_vgpu_vulkan::core::testkit::impls::device::{
    COUNTED_QUEUE, FAKE_LINEAR_ROW_ALIGNMENT, FAKE_MEMORY_HEAPS, FAKE_OWN_MEMORY,
};
use reims_vgpu_vulkan::core::testkit::objects::CompleteOn;
use reims_vgpu_vulkan::core::testkit::{Arg, FakePlatform, HeldCall};
use zerocopy::{FromBytes, IntoBytes};

use super::*;
use crate::entry::no_catch;
use crate::platform::counted;
use crate::refused::kind;

mod behind;
mod create_waits;
mod displays;
mod equal_creates;
mod frames;
mod full_ring;
mod paravirtual_saves;
mod prepass;
#[cfg(not(windows))]
mod records;
mod reset_chain;
mod reset_walks;
#[cfg(target_os = "linux")]
mod resumed_rt;
mod settle;
mod stage;
mod trail;

/// A graphics device on the testkit's platform, with no window, raising through `raised`.
fn headless(raised: &Arc<AtomicU32>) -> GraphicsDevice<FakePlatform> {
    let raised = Arc::clone(raised);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |vector| {
                assert_eq!(vector, 0);
                raised.fetch_add(1, Ordering::SeqCst);
            })),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap()
}

/// READY and its COMPLETE can cross the worker's ACTIVE. A headless guest
/// never gets permission to copy, even with sharing enabled.
#[test]
fn clipboard_policy_stays_separate_from_focus_and_negotiation() {
    let device = headless(&Arc::new(AtomicU32::new(0)));
    device.set_clipboard_enabled(false);
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_CLIPBOARD,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let mut ready = RgfxClipboard {
        operation: RGFX_CLIPBOARD_READY,
        version: RGFX_CLIPBOARD_VERSION,
        ..Default::default()
    };
    ready.header.r#type = RGFX_CMD_CLIPBOARD;
    guest.send(&device, ready.as_bytes().to_vec());
    let mut records = [guest.event().unwrap(), guest.event().unwrap()];
    records.sort_by_key(Vec::len);
    let reply = RgfxComplete::read_from_bytes(&records[0]).unwrap();
    assert_eq!(reply.status, RGFX_STATUS_OK);
    let inactive = RgfxClipboard::read_from_bytes(&records[1]).unwrap();
    assert_eq!(inactive.operation, RGFX_CLIPBOARD_ACTIVE);
    assert_eq!(inactive.active, 0);
    device.set_clipboard_enabled(true);
    let bytes = next_event(&mut guest, RGFX_EVT_CLIPBOARD);
    let next = RgfxClipboard::read_from_bytes(&bytes).unwrap();
    assert_ne!(next.session, inactive.session);
    assert_eq!(next.active, 0);
    assert!(device.clipboard_enabled());
}

/// A headless device's region is the device's, its registers read as the wire says, and the
/// guest's armed completion reaches the host's interrupt callback; its display offers 1920 ×
/// 1080 at 60 Hz
#[test]
fn a_headless_device_answers_its_guest() {
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    assert_eq!(device.region_size(), reims_vgpu_graphics::REGION_SIZE);
    assert!(!device.region_base().is_null());
    assert_eq!(device.mmio_read(RGFX_REG_MAGIC.into()), RGFX_MAGIC);
    assert_eq!(
        device.mmio_read(RGFX_REG_REGION_SIZE_LO.into()),
        (reims_vgpu_graphics::REGION_SIZE & 0xffff_ffff) as u32
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    // SAFETY: the region is the device's, mapped while it lives, and the rings' fields are at
    // their offsets; nothing else writes the guest's side.
    unsafe {
        let base = device.region_base();
        let ring = base.add(RGFX_CONTROL_SUBMIT_OFFSET as usize + 256);
        let header = RgfxMsgHeader::of(RGFX_CMD_GET_DISPLAYS, 16, 1);
        std::ptr::copy_nonoverlapping(
            std::ptr::from_ref(&header).cast::<u8>(),
            ring,
            size_of::<RgfxMsgHeader>(),
        );
        let armed = base.add(RGFX_CONTROL_COMPLETE_OFFSET as usize + 0xc0);
        std::sync::atomic::AtomicU32::from_ptr(armed.cast()).store(1, Ordering::SeqCst);
        let producer = base.add(RGFX_CONTROL_SUBMIT_OFFSET as usize);
        std::sync::atomic::AtomicU64::from_ptr(producer.cast()).store(16, Ordering::SeqCst);
    }
    device.mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    eventually(|| raised.load(Ordering::SeqCst) > 0);
    assert_eq!(raised.load(Ordering::SeqCst), 1);
    // The answer: DISPLAYS, its first mode 1920 × 1080 at 60 Hz.
    // SAFETY: as above; the device published the answer before it raised.
    let mode = unsafe {
        let answer = device
            .region_base()
            .add(RGFX_CONTROL_COMPLETE_OFFSET as usize + 256 + 36);
        std::slice::from_raw_parts(answer, 12).to_vec()
    };
    let words: Vec<u32> = mode
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(words, [1920, 1080, 60_000]);
}

/// A device without a window offers the guest first its config's headless mode (QEMU's
/// `resolution`), its width rounded down to a multiple of 16 and its height to even as a window's
/// size is, at 60 Hz, and reads back at it; a 0 in either is 1920 × 1080, as a config without one
#[test]
fn a_headless_device_offers_its_configs_headless_mode() {
    for (asked, offered) in [
        (Some((2560, 1441)), (2560, 1440)),
        (Some((1366, 768)), (1360, 768)),
        (Some((0, 1440)), (1920, 1080)),
        (None, (1920, 1080)),
    ] {
        let raised = Arc::new(AtomicU32::new(0));
        let config = GraphicsConfig {
            callbacks: GraphicsCallbacks {
                raise_interrupt: Some(Arc::new({
                    let raised = Arc::clone(&raised);
                    move |_| {
                        raised.fetch_add(1, Ordering::SeqCst);
                    }
                })),
                ..GraphicsCallbacks::default()
            },
            headless_mode: asked,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
        ask_displays(&device);
        eventually(|| raised.load(Ordering::SeqCst) > 0);
        // SAFETY: the region is the device's, mapped while it lives; the device published the
        // answer, DISPLAYS with its first mode 36 bytes in, before it raised.
        let mode = unsafe {
            let answer = device
                .region_base()
                .add(RGFX_CONTROL_COMPLETE_OFFSET as usize + 256 + 36);
            std::slice::from_raw_parts(answer, 12).to_vec()
        };
        let words: Vec<u32> = mode
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(words, [offered.0, offered.1, 60_000], "{asked:?}");
        assert_eq!(read_of(&device, 0).unwrap().0, offered, "{asked:?}");
    }
}

/// Each display of a device without a window offers its own headless mode where the config
/// gives one for each (QEMU's `resolution` with a size per display), in place of the one mode
/// for all, and reads back at it; a config whose modes are not one for each display is refused
#[test]
fn each_headless_display_offers_its_own_mode() {
    let config = |modes: Option<Vec<(u16, u16)>>| GraphicsConfig {
        display_count: 2,
        headless_mode: Some((2560, 1440)),
        headless_modes: modes,
        ..GraphicsConfig::default()
    };
    let reads = |config| {
        let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
        (0..2)
            .map(|display| read_of(&device, display).unwrap().0)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        reads(config(Some(vec![(1920, 1080), (1366, 768)]))),
        [(1920, 1080), (1360, 768)]
    );
    // A 0 in a display's mode is 1920 x 1080, that display's alone.
    assert_eq!(
        reads(config(Some(vec![(0, 0), (1280, 720)]))),
        [(1920, 1080), (1280, 720)]
    );
    for wrong in [vec![], vec![(1280, 720)], vec![(1280, 720); 3]] {
        let refused =
            GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config(Some(wrong)));
        assert!(matches!(refused, Err(Error::InvalidArgument)));
    }
}

/// The guest's ask for its displays on `device`'s control ring, with its completion armed: the
/// device's control thread answers it and raises.
fn ask_displays<P: ApiPlatform>(device: &GraphicsDevice<P>) {
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    // SAFETY: the region is the device's, mapped while it lives, and the rings' fields are at
    // their offsets; nothing else writes the guest's side.
    unsafe {
        let base = device.region_base();
        let ring = base.add(RGFX_CONTROL_SUBMIT_OFFSET as usize + 256);
        let header = RgfxMsgHeader::of(RGFX_CMD_GET_DISPLAYS, 16, 1);
        std::ptr::copy_nonoverlapping(
            std::ptr::from_ref(&header).cast::<u8>(),
            ring,
            size_of::<RgfxMsgHeader>(),
        );
        let armed = base.add(RGFX_CONTROL_COMPLETE_OFFSET as usize + 0xc0);
        std::sync::atomic::AtomicU32::from_ptr(armed.cast()).store(1, Ordering::SeqCst);
        let producer = base.add(RGFX_CONTROL_SUBMIT_OFFSET as usize);
        std::sync::atomic::AtomicU64::from_ptr(producer.cast()).store(16, Ordering::SeqCst);
    }
    device.mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
}

/// The let-go of the GPU device after the process's last graphics device
/// ([`GraphicsDevice::let_go_of_gpu`], the C API's release), on the rt platform, waits for a
/// device callback blocked on a lock the releasing thread holds only its bound: the callback holds
/// the device's control thread, and so its decoder and the GPU device, so the let-go names the
/// ended decoder and lets go of nothing, and returns, never in a deadlock. Once the lock goes, the
/// callback returns, the device's threads end, and the next let-go lets go of the GPU device. Each
/// runs on a thread of its own, whose answer the test waits for at most 30 s, so a let-go that
/// never returned fails the test at that wait.
#[test]
fn on_vulkan_the_let_go_waits_for_a_callback_blocked_on_the_releasers_lock_only_its_bound() {
    use std::sync::mpsc;
    let let_go = |bound: Duration| {
        let (answer, answered) = mpsc::channel();
        let letting_go = std::thread::Builder::new().spawn(move || {
            let _ = answer.send(GraphicsDevice::<DefaultPlatform>::let_go_of_gpu(bound));
        });
        letting_go.unwrap();
        answered.recv_timeout(Duration::from_secs(30))
    };
    let lock = Arc::new(Mutex::new(()));
    let (entered, blocked) = mpsc::channel();
    let in_callback = Arc::clone(&lock);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |_| {
                let _ = entered.send(());
                drop(in_callback.lock());
            })),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let platform = <DefaultPlatform as ApiPlatform>::process();
    let device = GraphicsDevice::with_platform(platform, config).unwrap();
    let held = lock.lock();
    ask_displays(&device);
    blocked.recv_timeout(Duration::from_secs(10)).unwrap();
    drop(device);
    let answer = let_go(Duration::from_millis(300)).expect("the let-go returned");
    let held_up = answer.unwrap_err();
    assert!(
        held_up.contains("the decoder of 1 ended graphics devices"),
        "{held_up}"
    );
    drop(held);
    assert_eq!(let_go(Duration::from_secs(20)), Ok(Ok(true)));
}

/// The first graphics device on the process's platform starts the thread that writes the
/// degradation counts again ([`start_counts_thread`]), the plain constructor's as the C API's
/// ([`GraphicsDevice::with_platform`]); one on a test's platform starts none. It looks at the
/// process's thread, so it holds only where no other test runs in its process: under nextest,
/// which runs each test in a process of its own, not under `cargo test`
#[test]
fn on_vulkan_the_first_device_on_the_process_s_platform_starts_the_counts_thread() {
    let config = || GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(|_| {})),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let _tests = GraphicsDevice::with_platform(crate::rt_test_end::platform(), config()).unwrap();
    assert!(!COUNTS_THREAD.is_completed());
    let _device = GraphicsDevice::new(config()).unwrap();
    assert!(COUNTS_THREAD.is_completed());
}

/// Threads stand ready for what the guest asks while a device on the process's own platform lives,
/// so that none is born while the guest waits (`reims_vgpu_vulkan::core::work::standby`)
#[test]
fn on_vulkan_threads_stand_ready_while_the_process_s_device_lives() {
    let _device = GraphicsDevice::new(GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(|_| {})),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    })
    .unwrap();
    standby::all_ready();
}

/// The host screen's rate in thousandths of a hertz, rounded; 60 Hz for a rate that is none
#[test]
fn a_screen_s_rate_is_kept_in_millihertz() {
    assert_eq!(hz_to_mhz(120.0), 120_000);
    assert_eq!(hz_to_mhz(59.94), 59_940);
    assert_eq!(hz_to_mhz(0.0), 60_000);
    assert_eq!(hz_to_mhz(f64::NAN), 60_000);
}

/// A headless graphics device and the platform its decoder drives, raising through `raised`.
fn headless_on(raised: &Arc<AtomicU32>) -> (GraphicsDevice<FakePlatform>, Arc<FakePlatform>) {
    headless_over(raised, Arc::new(FakePlatform::new()))
}

/// A headless device on `platform`, as [`headless_on`] makes one, for a test that sets the
/// platform's answers before the device takes them
fn headless_over(
    raised: &Arc<AtomicU32>,
    platform: Arc<FakePlatform>,
) -> (GraphicsDevice<FakePlatform>, Arc<FakePlatform>) {
    headless_paced(raised, platform, None)
}

/// A refresh rate at which a headless device's refresh thread runs no refresh during a test: a
/// period of 1000 s.
const NEVER_MHZ: u32 = 1;

/// A headless graphics device and its platform, as [`headless_on`] makes them, whose display
/// refreshes once in 1000 s ([`NEVER_MHZ`]): its refresh thread, which paces its refreshes by
/// that rate from its start, runs none during a test. For a test whose present must meet no
/// refresh of its display between its take and its show, which the device's own refreshes, at
/// 60 Hz, can bring however short the test keeps that time.
fn headless_unrefreshed(
    raised: &Arc<AtomicU32>,
) -> (GraphicsDevice<FakePlatform>, Arc<FakePlatform>) {
    headless_paced(raised, Arc::new(FakePlatform::new()), Some(NEVER_MHZ))
}

/// A headless device on `platform`, as [`headless_over`] makes one, its display refreshing at
/// `refresh_mhz` where given, else at 60 Hz ([`GraphicsConfig::headless_refresh_mhz`]).
fn headless_paced(
    raised: &Arc<AtomicU32>,
    platform: Arc<FakePlatform>,
    refresh_mhz: Option<u32>,
) -> (GraphicsDevice<FakePlatform>, Arc<FakePlatform>) {
    let raised = Arc::clone(raised);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |vector| {
                assert_eq!(vector, 0);
                raised.fetch_add(1, Ordering::SeqCst);
            })),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        headless_refresh_mhz: refresh_mhz,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    (device, platform)
}

/// A device of [`headless_unrefreshed`] runs no refresh of its own: none in six periods at the
/// 60 Hz its display would otherwise refresh at
#[test]
fn an_unrefreshed_headless_device_runs_no_refresh_of_its_own() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_unrefreshed(&raised);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(device.control.presented[0].answers.refreshes(), 0);
}

/// The device's first call reserves the guest's texture resource ids, every id of the kext's
/// chunks, before any queue or texture on it; the plain textures that check it take ids past them
#[test]
fn the_device_reserves_the_guest_s_texture_ids_first() {
    let raised = Arc::new(AtomicU32::new(0));
    let (_device, platform) = headless_on(&raised);
    let calls = platform.call_log().calls();
    let reserve = "reserveResourceIndicesForResourceType:indices:indexCount:";
    let first = calls
        .iter()
        .position(|c| c.sel == reserve)
        .expect("a reservation");
    let ids: Vec<u64> = (1..=16320).collect();
    assert_eq!(calls[first].args, vec![Arg::U64(0), Arg::U64s(ids)]);
    assert!(
        calls[..first]
            .iter()
            .all(|c| !c.sel.starts_with("newCommandQueue") && !c.sel.starts_with("newTexture")),
        "{:?}",
        calls[..first].iter().map(|c| c.sel).collect::<Vec<_>>()
    );
    let checks = calls
        .iter()
        .filter(|c| c.sel == "newTextureWithDescriptor:")
        .count();
    assert_eq!(checks, RESERVATION_CHECKS);
}

/// On the Vulkan platform, a texture the guest places at one of its ids and the plain textures the
/// host makes never share an index, and one placed at the guest's last id, past the table a fresh
/// device has, is made and lives. Each answers rt's resource id: its index in the low word, the
/// guest's id for a placed texture, and in the high word rt's word for its descriptor
/// (metal2vulkan-runtime's `ResourceId`), the same for every texture here, whose descriptors differ
/// only in where they are placed. Each test runs in a process of its own, so the device's ids
/// start fresh
#[test]
fn on_vulkan_guest_texture_ids_are_kept_from_the_host_s() {
    use reims_vgpu_vulkan::core::platform::resource::Texture as _;
    use reims_vgpu_vulkan::core::platform::values::TextureDesc;
    let platform = crate::singleton::platform();
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: None,
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let _device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    let gpu = platform.metal_device(None).unwrap();
    let desc = |resource_index| TextureDesc {
        pixel_format: 80,
        width: 4,
        height: 4,
        usage: 1,
        resource_options: Some(0x20),
        resource_index,
        ..TextureDesc::default()
    };
    let last = 16320;
    let mut placed = Vec::new();
    for id in [1, 2, 65, last / 2, last - 1, last] {
        let d = platform.texture_descriptor(&desc(Some((id, true))));
        let t = gpu.new_texture(&d).unwrap();
        assert_eq!(
            t.gpu_resource_id() & 0xffff_ffff,
            id,
            "{:#x}",
            t.gpu_resource_id()
        );
        placed.push(t);
    }
    // rt's word for the descriptor, which no index changes.
    let word = placed[0].gpu_resource_id() >> 32;
    assert_ne!(word, 0);
    let plain_desc = platform.texture_descriptor(&desc(None));
    let plain: Vec<_> = (0..256)
        .map(|_| gpu.new_texture(&plain_desc).unwrap())
        .collect();
    let words: Vec<u64> = (placed.iter().chain(&plain))
        .map(|t| t.gpu_resource_id() >> 32)
        .filter(|&w| w != word)
        .collect();
    assert!(words.is_empty(), "other words than {word:#x}: {words:x?}");
    let inside: Vec<u64> = plain
        .iter()
        .map(|t| t.gpu_resource_id() & 0xffff_ffff)
        .filter(|id| (1..=last).contains(id))
        .collect();
    assert!(
        inside.is_empty(),
        "plain textures took the guest's ids {inside:?}"
    );
    for (t, id) in placed.iter().zip([1, 2, 65, last / 2, last - 1, last]) {
        assert_eq!(t.gpu_resource_id(), word << 32 | id);
    }
}

/// On the Vulkan platform, a device made to load a snapshot has no buffer, no texture and no block
/// of GPU memory in use before its load, the host's video among what it opened, and a reset takes
/// none
#[test]
fn on_vulkan_rt_blocks_none_are_taken_before_a_load() {
    let platform = crate::singleton::platform();
    let config = GraphicsConfig {
        loads_snapshot: true,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.reset();
    let gauges = (platform.metal_device(None).unwrap().rt().counters()).gauges();
    assert_eq!(
        (gauges.buffers, gauges.textures, gauges.allocations_in_use),
        (0, 0, 0)
    );
}

/// The variable that makes [`on_vulkan_a_cold_device_takes_no_guest_texture_id`]'s process the
/// child, which runs in the new empty `HOME` its parent made, its user cache directory in it.
const COLD_HOME_CHILD: &str = "RVG_COLD_HOME_CHILD";

/// On the Vulkan platform, a graphics device whose GPU device is made cold leaves every guest
/// texture id to the guest. Cold is a user's first boot, or the first after a GPU driver or kernel
/// update: nothing the library or the runtime keeps in the user's cache directory, or a driver
/// under `HOME`, is found, so each check and probe whose verdict is kept there runs as the device
/// is made. One such probe, the fold probe (since deleted, docs/lessons.md), made its command
/// queue before the graphics device's reservation, and the host's textures then took the guest's
/// ids from 1 (a user's RTX 3060). The child runs in a new empty `HOME` that holds its user cache
/// directory (`reims_vgpu_vulkan::os::TESTS_CACHE_DIRECTORY`, as Windows' is not under `HOME`),
/// its graphics device the process's first, and names the device checks kept there
/// (`device-checks`) once the device was made; the parent prints that
#[test]
fn on_vulkan_a_cold_device_takes_no_guest_texture_id() {
    use reims_vgpu_vulkan::core::platform::resource::Texture as _;
    use reims_vgpu_vulkan::core::platform::values::TextureDesc;
    const LINE: &str = "COLD-DEVICE: ";
    if std::env::var_os(COLD_HOME_CHILD).is_none() {
        let home = std::env::temp_dir().join(format!("rvg-cold-home-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "graphics::tests::on_vulkan_a_cold_device_takes_no_guest_texture_id",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(COLD_HOME_CHILD, "1")
            .env("HOME", &home)
            .env(
                reims_vgpu_vulkan::os::TESTS_CACHE_DIRECTORY,
                home.join(".cache"),
            )
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&home);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stdout}{stderr}");
        // The child's line follows libtest's own `test NAME ... ` on its line.
        let ran = stdout.lines().find_map(|l| l.find(LINE).map(|at| &l[at..]));
        let Some(ran) = ran else {
            panic!("the child ran no device: {stdout}{stderr}");
        };
        println!("{ran}");
        return;
    }
    let home = std::path::PathBuf::from(std::env::var_os("HOME").expect("the child's HOME"));
    assert!(
        std::fs::read_dir(&home).unwrap().next().is_none(),
        "the child's HOME {} is not empty",
        home.display()
    );
    let platform = crate::singleton::platform();
    let _device =
        GraphicsDevice::with_platform(Arc::clone(&platform), GraphicsConfig::default()).unwrap();
    let gpu = platform.metal_device(None).unwrap();
    let plain_desc = platform.texture_descriptor(&TextureDesc {
        pixel_format: 80,
        width: 4,
        height: 4,
        usage: 1,
        resource_options: Some(0x20),
        ..TextureDesc::default()
    });
    let plain: Vec<_> = (0..256)
        .map(|_| gpu.new_texture(&plain_desc).unwrap())
        .collect();
    // rt's resource id: the texture's index in its low word (metal2vulkan-runtime's `ResourceId`).
    let inside: Vec<u64> = plain
        .iter()
        .map(|t| t.gpu_resource_id() & 0xffff_ffff)
        .filter(|id| guest_texture_ids().contains(id))
        .collect();
    assert!(
        inside.is_empty(),
        "plain textures took the guest's ids {inside:?}"
    );
    let checks = reims_vgpu_vulkan::os::cache_directory()
        .map(|dir| dir.join("device-checks"))
        .and_then(|dir| std::fs::read_dir(dir).ok());
    let mut kept: Vec<String> = (checks.into_iter().flatten().flatten())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    kept.sort();
    println!(
        "{LINE}{}: the device checks kept in the empty HOME: {kept:?}",
        gpu.facts().name
    );
}

/// The variable naming the guest architecture of [`a_new_private_texture_reads_zero`]'s child,
/// `x86_64` or `arm64`.
const GUEST_CLASS_CHILD: &str = "RVG_GUEST_CLASS_CHILD";

/// A new `Private` 64 by 64 `RGBA8Unorm` render target, blitted into a buffer before anything
/// writes it, reads zero for every guest on every host GPU, so it never shows the earlier bytes of
/// its memory: rt takes no guest architecture, and what such a texture reads before its first
/// write is undocumented Metal. (The Intel UHD 630 and the AMD Radeon Pro 5300M read zero; an
/// Apple M3 Max reads opaque magenta in every texel.) Each architecture runs in a child process of
/// its own, in which the graphics device is the process's first
#[test]
fn on_vulkan_a_new_private_texture_reads_zero_for_every_guest() {
    a_new_private_texture_reads_zero();
}

/// [`on_vulkan_a_new_private_texture_reads_zero_for_every_guest`]: in the child, the device and
/// the texture of [`GUEST_CLASS_CHILD`]'s architecture; else a child for each.
fn a_new_private_texture_reads_zero() {
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
    use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};
    use reims_vgpu_vulkan::core::platform::values::TextureDesc;

    const SIDE: u64 = 64;
    let Ok(arch) = std::env::var(GUEST_CLASS_CHILD) else {
        for arch in ["x86_64", "arm64"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "graphics::tests::on_vulkan_a_new_private_texture_reads_zero_for_every_guest",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(GUEST_CLASS_CHILD, arch)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{arch}: {stdout}{stderr}");
            // The child's line follows libtest's own `test NAME ... ` on its line.
            let line = format!("GUEST-CLASS {arch}: ");
            let ran = stdout
                .lines()
                .find_map(|l| l.find(&line).map(|at| &l[at..]));
            let Some(ran) = ran else {
                panic!("{arch}: the child ran no device: {stdout}{stderr}");
            };
            println!("{ran}");
        }
        return;
    };
    let guest = match arch.as_str() {
        "x86_64" => GuestArch::X86_64,
        "arm64" => GuestArch::Arm64,
        other => panic!("{GUEST_CLASS_CHILD}={other}"),
    };
    let platform = crate::singleton::platform();
    let config = GraphicsConfig {
        guest_arch: guest,
        ..GraphicsConfig::default()
    };
    let _device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    let gpu = platform.metal_device(None).unwrap();
    let name = &gpu.facts().name;
    // RGBA8Unorm, RenderTarget | ShaderRead, Private.
    let desc = platform.texture_descriptor(&TextureDesc {
        pixel_format: 70,
        width: SIDE,
        height: SIDE,
        usage: 5,
        resource_options: Some(0x20),
        ..TextureDesc::default()
    });
    let texture = gpu.new_texture(&desc).unwrap();
    let length = SIDE * SIDE * 4;
    let out = gpu.new_buffer_of_length(length, 0).unwrap();
    let queue = gpu.new_command_queue().unwrap();
    let cb = queue.command_buffer().unwrap();
    let blit = cb.blit_encoder().unwrap();
    blit.encode(BlitCmd::CopyTextureToBuffer {
        source_texture: Some(&texture),
        source_slice: 0,
        source_level: 0,
        source_origin: MtlOrigin::new(0, 0, 0),
        source_size: MtlSize::new(SIDE, SIDE, 1),
        destination_buffer: Some(&out),
        destination_offset: 0,
        destination_bytes_per_row: SIDE * 4,
        destination_bytes_per_image: length,
        options: None,
    })
    .go_on();
    blit.encode(BlitCmd::EndEncoding).go_on();
    cb.commit().unwrap();
    cb.wait_until_completed();
    assert_eq!(cb.error(), None);
    // SAFETY: a Shared buffer of `length` bytes, read after the blit that wrote it completed.
    let read = unsafe {
        std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), length as usize).to_vec()
    };
    // Whatever the guest and the host GPU: a new Private texture never shows its memory's
    // earlier bytes.
    assert!(
        read.iter().all(|&b| b == 0),
        "{guest:?} on {name}: a new texture reads zero: {:02x?}",
        &read[..16]
    );
    println!("GUEST-CLASS {arch}: {guest:?} on {name}");
}

/// The control ring's data-ring size.
const RING_DATA: u64 = RGFX_CONTROL_RING_DATA_SIZE as u64;

/// A stand-in guest driving the control rings of a headless device through its region.
struct Guest {
    base: *mut u8,
    produced: u64,
    consumed: u64,
    seqno: u64,
    /// Whether the device holds a pipeline pending under an id ([`Pending::is_pending`]): a
    /// create's reply comes before its store (`compile`, "Order"), so [`Self::event`] waits for
    /// the store after a reflection, as a test that reads the decoder after the reply expects.
    pending: Box<dyn Fn(u64) -> bool>,
}

impl Guest {
    fn new<P: ApiPlatform>(device: &GraphicsDevice<P>) -> Guest {
        let control = Arc::downgrade(&device.control);
        Guest {
            base: device.region_base(),
            produced: 0,
            consumed: 0,
            seqno: 0,
            pending: Box::new(move |obj_id| {
                (control.upgrade()).is_some_and(|control| control.pending.is_pending(obj_id))
            }),
        }
    }

    // SAFETY (all the pointer helpers): the region is the device's, mapped at this address while
    // the device lives, and each access lies in the ring fields the wire names; nothing else
    // writes the guest's side.
    unsafe fn write(&self, off: usize, bytes: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.base.add(off), bytes.len()) };
    }
    unsafe fn read(&self, off: usize, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        unsafe { std::ptr::copy_nonoverlapping(self.base.add(off), v.as_mut_ptr(), len) };
        v
    }
    unsafe fn store_u64(&self, off: usize, val: u64) {
        unsafe { AtomicU64::from_ptr(self.base.add(off).cast()).store(val, Ordering::SeqCst) };
    }
    unsafe fn load_u64(&self, off: usize) -> u64 {
        unsafe { AtomicU64::from_ptr(self.base.add(off).cast()).load(Ordering::SeqCst) }
    }

    /// Publishes `command` on the submission ring (its `seqno` the next, its `size` its length)
    /// and rings the doorbell.
    fn send<P: ApiPlatform>(&mut self, device: &GraphicsDevice<P>, command: Vec<u8>) {
        self.publish(command);
        device.mmio_write(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
    }

    /// [`Self::send`], with no doorbell rung.
    fn publish(&mut self, mut command: Vec<u8>) {
        self.seqno += 1;
        command[8..16].copy_from_slice(&self.seqno.to_le_bytes());
        let len = command.len() as u32;
        command[4..8].copy_from_slice(&len.to_le_bytes());
        let at =
            |count: u64| RGFX_CONTROL_SUBMIT_OFFSET as usize + 256 + (count % RING_DATA) as usize;
        let left = RING_DATA - self.produced % RING_DATA;
        // SAFETY: as the helpers above.
        unsafe {
            if left < command.len() as u64 {
                let mut pad = [0u8; 8];
                pad[4..8].copy_from_slice(&(left as u32).to_le_bytes());
                self.write(at(self.produced), &pad);
                self.produced += left;
            }
            self.write(at(self.produced), &command);
            self.produced += command.len() as u64;
            self.store_u64(RGFX_CONTROL_SUBMIT_OFFSET as usize, self.produced);
        }
    }

    /// Whether the control thread has `consumer_idle` set: it sleeps, or is about to.
    fn control_idle(&self) -> bool {
        // SAFETY: as the helpers above; `consumer_idle` is at 0x80 of the submission ring.
        unsafe {
            AtomicU32::from_ptr(
                self.base
                    .add(RGFX_CONTROL_SUBMIT_OFFSET as usize + 0x80)
                    .cast(),
            )
            .load(Ordering::SeqCst)
                == 1
        }
    }

    /// Arms the control completion ring: the next record raises the control vector.
    fn arm(&self) {
        // SAFETY: as the helpers above; `armed` is at 0xc0 of the completion ring.
        unsafe {
            AtomicU32::from_ptr(
                self.base
                    .add(RGFX_CONTROL_COMPLETE_OFFSET as usize + 0xc0)
                    .cast(),
            )
            .store(1, Ordering::SeqCst);
        }
    }

    /// Whether the completion ring holds an event not taken yet.
    fn event_waiting(&self) -> bool {
        // SAFETY: as the helpers above.
        let produced = unsafe { self.load_u64(RGFX_CONTROL_COMPLETE_OFFSET as usize) };
        produced != self.consumed
    }

    /// The next completion-ring event where one is there now; else `None`, waiting for none.
    fn event_now(&mut self) -> Option<Vec<u8>> {
        // SAFETY: as the helpers above.
        let produced = unsafe { self.load_u64(RGFX_CONTROL_COMPLETE_OFFSET as usize) };
        if produced == self.consumed {
            return None;
        }
        self.event()
    }

    /// Whether no completion-ring event comes for `ms` milliseconds of the clock: what a check
    /// that a message is not answered waits, a span of its own, as the device's threads may take
    /// that long to post one.
    #[allow(clippy::disallowed_methods)] // test scaffolding: real time ends the wait
    fn quiet_for(&mut self, ms: u64) -> bool {
        let end = std::time::Instant::now() + Duration::from_millis(ms);
        while std::time::Instant::now() < end {
            if self.event_now().is_some() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.event_now().is_none()
    }

    /// The next completion-ring event, waiting for it [`PATIENCE`] polls at most; `None` where
    /// none came. After a pipeline's reflection it waits, as long at most, for the pipeline's
    /// store too, which comes after its reply: a test that holds the store reads the reflection
    /// with [`Self::event_unstored`].
    fn event(&mut self) -> Option<Vec<u8>> {
        let bytes = self.event_unstored()?;
        if let Ok((reflection, _)) = RgfxPipelineReflection::read_from_prefix(&bytes)
            && reflection.header.r#type == RGFX_EVT_PIPELINE_REFLECTION
        {
            let obj_id = reflection.obj_id;
            assert!(
                eventually(|| !(self.pending)(obj_id)),
                "pipeline {obj_id:#x} was never stored after its reply"
            );
        }
        Some(bytes)
    }

    /// [`Self::event`], waiting for no pipeline's store after its reflection.
    fn event_unstored(&mut self) -> Option<Vec<u8>> {
        let at =
            |count: u64| RGFX_CONTROL_COMPLETE_OFFSET as usize + 256 + (count % RING_DATA) as usize;
        for _ in 0..PATIENCE {
            // SAFETY: as the helpers above.
            let produced = unsafe { self.load_u64(RGFX_CONTROL_COMPLETE_OFFSET as usize) };
            if produced != self.consumed {
                // SAFETY: as the helpers above; the host published the message before producer.
                let header = unsafe { self.read(at(self.consumed), 8) };
                let size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
                let r#type = u32::from_le_bytes(header[0..4].try_into().unwrap());
                let bytes = unsafe { self.read(at(self.consumed), size) };
                self.consumed += size as u64;
                // SAFETY: as the helpers above.
                unsafe {
                    self.store_u64(RGFX_CONTROL_COMPLETE_OFFSET as usize + 0x40, self.consumed)
                };
                if r#type == RGFX_MSG_PAD {
                    continue;
                }
                return Some(bytes);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        None
    }
}

/// An object-create message ([`RGFX_CMD_EVENT_CREATE`]) for `obj_id`.
fn event_create(obj_id: u64) -> Vec<u8> {
    RgfxObjectCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_EVENT_CREATE, size_of::<RgfxObjectCreate>(), 0),
        obj_id,
    }
    .as_bytes()
    .to_vec()
}

/// A [`RGFX_CMD_COMMAND_BUFFER`] for command buffer `cb_obj_id` on queue `queue_obj_id`, carrying
/// no ops (an empty command buffer, which still opens, commits and completes).
fn command_buffer(queue_obj_id: u64, cb_obj_id: u64) -> Vec<u8> {
    RgfxCommandBuffer {
        header: RgfxMsgHeader::of(
            RGFX_CMD_COMMAND_BUFFER,
            RGFX_COMMAND_BUFFER_OPS_OFFSET as usize,
            0,
        ),
        queue_obj_id,
        cb_obj_id,
        op_bytes: 0,
    }
    .as_bytes()
    .to_vec()
}

/// [`command_buffer`] with one op, `SUBMITTED`: a buffer that asks for its `CB_SUBMITTED`, as
/// `commitAndWaitUntilSubmitted` commits it.
fn asking(queue_obj_id: u64, cb_obj_id: u64) -> Vec<u8> {
    use reims_vgpu_graphics::ops::{RGFX_OP_SUBMITTED, RgfxOpHeader};

    let mut message = command_buffer(queue_obj_id, cb_obj_id);
    let submitted = RgfxOpHeader {
        tag: RGFX_OP_SUBMITTED,
        flags: 0,
        len: 8,
    };
    message.extend_from_slice(submitted.as_bytes());
    message[RGFX_COMMAND_BUFFER_OPS_OFFSET as usize - 8..RGFX_COMMAND_BUFFER_OPS_OFFSET as usize]
        .copy_from_slice(&8u64.to_le_bytes());
    message
}

/// Whether the `COMMAND_BUFFER` `message` asks for its `CB_SUBMITTED`: its last op is the ask, as
/// the bundle appends it.
fn asks_submitted(message: &[u8]) -> bool {
    use reims_vgpu_graphics::ops::{RGFX_OP_SUBMITTED, RgfxOpHeader};

    let Some(at) = message.len().checked_sub(size_of::<RgfxOpHeader>()) else {
        return false;
    };
    message[0..4] == RGFX_CMD_COMMAND_BUFFER.to_le_bytes()
        && message.len() > RGFX_COMMAND_BUFFER_OPS_OFFSET as usize
        && RgfxOpHeader::read_from_bytes(&message[at..])
            .is_ok_and(|h| h.tag == RGFX_OP_SUBMITTED && h.len == 8)
}

/// The device-info caps blob `device` wrote into its region at [`RGFX_DEVICE_INFO_OFFSET`].
fn device_info_of(device: &GraphicsDevice<FakePlatform>) -> RgfxDeviceInfo {
    // SAFETY: the region is the device's, mapped while it lives, and the blob lies in the
    // completion ring span's unused tail the wire names.
    let bytes = unsafe {
        let p = device.region_base().add(RGFX_DEVICE_INFO_OFFSET as usize);
        std::slice::from_raw_parts(p, size_of::<RgfxDeviceInfo>()).to_vec()
    };
    RgfxDeviceInfo::read_from_bytes(&bytes).unwrap()
}

/// The device-info caps blob is written into the region at [`RGFX_DEVICE_INFO_OFFSET`] at init,
/// mirroring the GPU device's caps and features the guest bundle reads before it makes any queue;
/// on the fake (an M3 Max's answers) it answers no Apple family and no iOS feature set, as an
/// Intel or AMD Mac's GPU does, and the platform's Mac2 and macOS_GPUFamily2_v1
#[test]
fn device_info_is_written_into_the_region_at_init() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let info = device_info_of(&device);
    let caps = platform.device().caps();
    assert_eq!(info.version, RGFX_DEVICE_INFO_VERSION);
    assert_eq!(
        u32::from(info.features_lo),
        device.mmio_read(RGFX_REG_FEATURES_LO.into()) & 0xff,
        "the features the processes read"
    );
    assert_ne!(info.features_lo, 0);
    assert_eq!(info.registry_id, caps.registry_id);
    assert!(info.name_len > 0);
    assert_eq!(
        &info.name[..info.name_len as usize],
        caps.name.as_deref().unwrap().as_bytes()
    );
    let family = |value: i64| {
        let n = info.family_count as usize;
        let k = info.family_values[..n].iter().position(|&f| f == value);
        k.map(|k| info.family_answers[k])
    };
    let feature_set = |value: u64| {
        let n = info.feature_set_count as usize;
        let k = info.feature_set_values[..n]
            .iter()
            .position(|&f| f == value);
        k.map(|k| info.feature_set_answers[k])
    };
    for apple in 1001..=1011 {
        assert_eq!(family(apple), Some(0), "family {apple}");
    }
    assert_eq!(family(2002), Some(1));
    // iOS_GPUFamily1_v1 (0) to iOS_GPUFamily5_v1 (16); macOS_GPUFamily2_v1 (10005).
    for set in 0..=16 {
        assert_eq!(feature_set(set), Some(0), "feature set {set}");
    }
    assert_eq!(feature_set(10005), Some(1));
    // The fake has no video, so the device is in no slot.
    assert_eq!(info.sizes[1..=3], [0; 3]);
}

/// The guest's RAM the host maps reaches the blob: on the fake's GPU, which shares the CPU's
/// memory, the working set is three quarters of it rounded down to 16 KiB and `maxBufferLength`
/// three quarters of that, for an x86-64 and an arm64 guest alike; with no map, the platform's.
/// The decoder holds the blob's `maxBufferLength`, past which it refuses a no-copy buffer
#[test]
fn the_blob_answers_a_unified_gpu_s_working_set_from_the_guest_s_mapped_ram() {
    use reims_vgpu_vulkan::core::testkit::GuestRam;

    let sizes = |guest_arch: GuestArch, mapped: bool| {
        let platform = Arc::new(FakePlatform::new());
        assert_eq!(
            platform.device().identity_caps().flags.has_unified_memory,
            Some(true)
        );
        let ram = GuestRam::with_range(0x10_0000, 0x10_0000).unwrap();
        platform.fake_vm().adopt(&ram);
        let mut map = crate::MemoryMap::new();
        for r in ram.ranges() {
            // SAFETY: the fake RAM stays mapped while the device, dropped before it, lives.
            unsafe {
                map.push(
                    r.physical_address,
                    r.physical().physical_length,
                    r.host().as_ptr(),
                );
            }
        }
        let config = GraphicsConfig {
            memory_map: mapped.then_some(map),
            guest_arch,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(platform, config).unwrap();
        let info = device_info_of(&device);
        let max_buffer_length =
            info.sizes[reims_vgpu_graphics::wire::RGFX_DEVICE_INFO_MAX_BUFFER_LENGTH];
        // The decoder refuses a buffer over a process's pages past the blob's answer.
        assert_eq!(
            device.control.decoder().max_buffer_length(),
            max_buffer_length
        );
        (info.sizes[0], max_buffer_length)
    };
    // 1 MiB of RAM: 786432 bytes, 48 pages of 16 KiB, and 589824, 36 of them.
    for guest in [GuestArch::X86_64, GuestArch::Arm64] {
        assert_eq!(sizes(guest, true), (786_432, 589_824), "{guest:?}");
    }
    let platform = sizes(GuestArch::X86_64, false);
    assert_eq!(platform.0, FAKE_OWN_MEMORY);
    assert_eq!(sizes(GuestArch::Arm64, false), platform);
}

/// The config's guest architecture reaches the blob: an x86-64 guest's device answers
/// `isFramebufferReadSupported` no, an arm64 guest's the platform's yes (the fake's), and the
/// families alike for both
#[test]
fn the_blob_answers_framebuffer_read_by_the_guest_s_architecture() {
    let framebuffer_read = |guest_arch: GuestArch| {
        let config = GraphicsConfig {
            guest_arch,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
        let info = device_info_of(&device);
        // is_framebuffer_read_supported, third of the flags.
        (info.flags[2], info.family_answers)
    };
    let (x86, x86_families) = framebuffer_read(GuestArch::X86_64);
    let (arm64, arm64_families) = framebuffer_read(GuestArch::Arm64);
    assert_eq!(x86, 0);
    assert_eq!(arm64, 1);
    assert_eq!(x86_families, arm64_families);
}

/// The blob carries whether the host's GPU is an integrated one, as the platform answers, for an
/// x86-64 and an arm64 guest alike: 1 on the fake's integrated GPU, 0 on one that is not; the
/// name stays the platform's either way
#[test]
fn the_blob_carries_whether_the_host_s_gpu_is_integrated() {
    let blob = |guest_arch: GuestArch, integrated: bool| {
        let platform = Arc::new(FakePlatform::new());
        platform.device().set_integrated(integrated);
        assert_eq!(platform.device().is_integrated(), integrated);
        let config = GraphicsConfig {
            guest_arch,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
        let info = device_info_of(&device);
        let name = platform.device().caps().name.clone().unwrap();
        assert_eq!(&info.name[..info.name_len as usize], name.as_bytes());
        info.integrated
    };
    for guest in [GuestArch::X86_64, GuestArch::Arm64] {
        assert_eq!(blob(guest, true), 1, "{guest:?}");
        assert_eq!(blob(guest, false), 0, "{guest:?}");
    }
}

/// An object-create message on ring 0 reaches the decoder: its handle is held
#[test]
fn an_object_create_reaches_the_decoder() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    assert_eq!(device.decoder_object_count(), 0);
    let mut guest = Guest::new(&device);
    guest.send(&device, event_create(obj(1, 10)));
    let grew = eventually(|| device.decoder_object_count() == 1);
    assert!(grew, "the create never reached the decoder");
}

/// A message the decoder does not carry out is counted in the degradation counts each time, by
/// why, and only the first of its kind is logged at warn (docs/conventions.md): two event creates
/// the platform answers nil write one line and count `decode-refused` twice, and the next event
/// is made
#[test]
fn a_kind_of_message_not_carried_out_is_logged_once_and_counted_each_time() {
    use reims_vgpu_vulkan::core::testkit::Step;

    let refused = || crate::platform::counted("decode-refused");
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Warn);
    let before = refused();
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    platform.script().push_n("newEvent", 2, Step::Nil);
    let mut guest = Guest::new(&device);
    for n in 1..=3 {
        guest.send(&device, event_create(obj(3, n)));
    }
    carried_out_of(&device, &mut guest, 3);
    let lines = lines.end();
    assert_eq!(platform.call_log().calls_to("newEvent").len(), 3);
    assert_eq!(refused() - before, 2);
    let not_carried_out: Vec<String> = (lines.iter())
        .filter(|line| line.contains("was not carried out"))
        .cloned()
        .collect();
    assert_eq!(not_carried_out.len(), 1, "{not_carried_out:?}");
}

/// A `RESOURCE_ID_SMALL_CHUNK` giving `context` chunk `chunk` of the texture resource ids.
fn resource_id_chunk(context: u32, chunk: u32) -> Vec<u8> {
    RgfxResourceIdChunk {
        header: RgfxMsgHeader::of(RGFX_CMD_RESOURCE_ID_SMALL_CHUNK, 0, 0),
        context,
        chunk,
    }
    .as_bytes()
    .to_vec()
}

/// A `TEXTURE_CREATE` of a 64 x 64 BGRA8 texture `obj_id` at resource id `resource_id`.
fn texture_create(obj_id: u64, resource_id: u64) -> Vec<u8> {
    RgfxTextureCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_CREATE, 0, 0),
        obj_id,
        resource_id,
        desc: RgfxTextureDescriptor {
            pixel_format: 80,
            texture_type: 2,
            width: 64,
            height: 64,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            usage: 5,
            ..RgfxTextureDescriptor::default()
        },
        ..RgfxTextureCreate::default()
    }
    .as_bytes()
    .to_vec()
}

/// The kext's `RESOURCE_ID_SMALL_CHUNK` on ring 0 lets its context make textures at the chunk's
/// ids; a texture at an id the context holds no chunk of, the limit's among them, is refused and
/// the device goes on; at the context's close the chunk goes with it, so the next context's texture
/// at its ids is refused until the kext gives it the chunk.
#[test]
fn a_texture_create_needs_its_context_s_chunk_of_resource_ids() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    // Once a lookup of the context's is answered, everything of its sent before it is.
    let carried_out = |guest: &mut Guest, context: u32| {
        carried_out_of(&device, guest, context);
        device.decoder_object_count()
    };
    let first = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    guest.send(&device, resource_id_chunk(3, 7));
    guest.send(&device, texture_create(obj(3, 1), first));
    guest.send(
        &device,
        texture_create(obj(3, 2), first + RGFX_RESOURCE_ID_SMALL_CHUNK),
    );
    guest.send(&device, texture_create(obj(3, 3), RGFX_RESOURCE_ID_LIMIT));
    guest.send(&device, texture_create(obj(3, 4), 0));
    guest.send(&device, event_create(obj(3, 5)));
    assert_eq!(
        carried_out(&mut guest, 3),
        2,
        "the texture in the chunk, and the event"
    );
    assert_eq!(
        answered(&device, &mut guest, context_close(3)),
        RGFX_STATUS_OK
    );
    assert_eq!(device.decoder_object_count(), 0);
    guest.send(&device, texture_create(obj(4, 1), first));
    assert_eq!(carried_out(&mut guest, 4), 0, "the closed context's chunk");
    guest.send(&device, resource_id_chunk(4, 7));
    guest.send(&device, texture_create(obj(4, 1), first));
    assert_eq!(carried_out(&mut guest, 4), 1, "the chunk given again");
}

/// A command buffer on a queue is decoded and committed once ring 0 has carried out what was
/// published on it before; completing it on the GPU posts a `CB_COMPLETE` onto the queue's
/// completion ring, raising the queue's vector (0 here) when the guest armed it; the context's
/// close drops its objects and is answered
#[test]
fn a_command_buffer_submission_completes_on_the_ring() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    let context = 2;
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            0
        ),
        RGFX_STATUS_OK
    );
    // A create on ring 0, then the buffer on the queue, which runs after it.
    guest.send(&device, event_create(obj(context, 10)));
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    ring.arm();
    ring.send(&device, command_buffer(obj(context, 1), 100));
    // The host decodes and commits asynchronously; complete the committed buffer on the GPU once
    // it is there (a no-op before it is). The guest that armed takes nothing until the
    // interrupt, which the device raises after it publishes the record it is for, on the thread
    // that posts it: a record taken inside its post is one the guest took awake, and raises
    // nothing.
    assert!(
        eventually(|| {
            platform.world().complete_all(CompleteOn::Caller);
            raised.load(Ordering::SeqCst) > 0
        }),
        "no interrupt"
    );
    eventually(|| {
        platform.world().complete_all(CompleteOn::Caller);
        ring.has_event()
    });
    let bytes = ring.event().expect("a CB_COMPLETE");
    let done = RgfxCbComplete::read_from_bytes(&bytes).unwrap();
    assert_eq!(done.header.r#type, RGFX_EVT_CB_COMPLETE);
    assert_eq!(done.cb_obj_id, 100);
    assert_eq!(done.status, RGFX_CB_OK);
    assert_eq!(raised.load(Ordering::SeqCst), 1);
    // The context's close drops its objects, the queue and the event, before it is answered.
    assert_eq!(device.decoder_object_count(), 2);
    assert_eq!(
        answered(&device, &mut guest, context_close(context)),
        RGFX_STATUS_OK
    );
    assert_eq!(device.graphics_queue_count(), 0);
    assert_eq!(device.decoder_object_count(), 0);
}

/// A create posted after its context's close (a submit in flight in the kext as its process
/// closes the device or dies) makes nothing: the close dropped the context's objects once, and no
/// later message drops one made after it.
#[test]
#[ignore = "aud-tests-06: a create that follows its context's close makes an object nothing drops"]
fn a_create_after_its_context_s_close_makes_nothing() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let context = 2;
    let mut guest = Guest::new(&device);
    guest.send(&device, event_create(obj(context, 10)));
    assert_eq!(
        answered(&device, &mut guest, context_close(context)),
        RGFX_STATUS_OK
    );
    assert_eq!(device.decoder_object_count(), 0);
    guest.send(&device, event_create(obj(context, 11)));
    // Another context's close after it, answered once ring 0 has carried out the create.
    assert_eq!(
        answered(&device, &mut guest, context_close(context + 1)),
        RGFX_STATUS_OK
    );
    assert_eq!(
        device.decoder_object_count(),
        0,
        "the create after context {context}'s close made an object"
    );
}

/// Object id `n` of context `context`.
fn obj(context: u32, n: u64) -> u64 {
    (u64::from(context) << RGFX_CONTEXT_OBJ_ID_SHIFT) | n
}

/// A `QUEUE_CREATE` of queue `n` of `context` with both rings `data` bytes, MSI-X vector `vector`.
fn queue_create(
    context: u32,
    n: u64,
    submit_offset: u64,
    complete_offset: u64,
    data: u32,
    vector: u32,
) -> Vec<u8> {
    RgfxQueueCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_QUEUE_CREATE, 0, 0),
        obj_id: obj(context, n),
        submit_offset,
        complete_offset,
        submit_data_size: data,
        complete_data_size: data,
        priority: 2,
        vector,
    }
    .as_bytes()
    .to_vec()
}

/// Creates queue `n` of `context` with its rings at `rings` (submission, completion), each of
/// `data` bytes, as the guest's kext does: each ring's block granted to the process, then the
/// `QUEUE_CREATE`, waiting for its `COMPLETE`. Its status.
fn create_queue(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    context: u32,
    n: u64,
    rings: (u64, u64),
    data: u32,
    vector: u32,
) -> u32 {
    let span = u64::from(RGFX_RING_HEADER_SIZE + data);
    guest.send(device, block_grant(context, rings.0, span));
    guest.send(device, block_grant(context, rings.1, span));
    let create = queue_create(context, n, rings.0, rings.1, data, vector);
    answered(device, guest, create)
}

/// A `CONTEXT_CLOSE` of `context`.
fn context_close(context: u32) -> Vec<u8> {
    RgfxContextClose {
        header: RgfxMsgHeader::of(RGFX_CMD_CONTEXT_CLOSE, 0, 0),
        context,
        reserved_14: 0,
    }
    .as_bytes()
    .to_vec()
}

/// An `OBJECT_DESTROY` of `obj_id`.
fn object_destroy(obj_id: u64) -> Vec<u8> {
    RgfxObjectDestroy {
        header: RgfxMsgHeader::of(RGFX_CMD_OBJECT_DESTROY, 0, 0),
        obj_id,
    }
    .as_bytes()
    .to_vec()
}

/// Sends `command` (one answered by `COMPLETE`: a `QUEUE_CREATE`, a `CONTEXT_CLOSE`, a library
/// create or lookup) on ring 0, as the guest's kext does, and waits for its `COMPLETE`: its
/// status.
fn answered<P: ApiPlatform>(
    device: &GraphicsDevice<P>,
    guest: &mut Guest,
    command: Vec<u8>,
) -> u32 {
    guest.send(device, command);
    let bytes = guest.event().expect("a COMPLETE");
    let complete = RgfxComplete::read_from_bytes(&bytes).unwrap();
    assert_eq!(complete.header.r#type, RGFX_EVT_COMPLETE);
    assert_eq!(complete.header.seqno, guest.seqno);
    complete.status
}

/// Waits for every ring-0 message of `context`'s sent before it to be carried out, as the guest's
/// process knows its messages done: by an answer of its own context's, which the context's lane
/// gives after them. A lookup of a library key no library has, which makes nothing.
fn carried_out_of<P: ApiPlatform>(device: &GraphicsDevice<P>, guest: &mut Guest, context: u32) {
    let lookup = library_lookup(obj(context, 0xfff), 0, [0xee; 32]);
    assert_ne!(
        answered(device, guest, lookup),
        RGFX_STATUS_OK,
        "a lookup's miss"
    );
}

/// A stand-in guest driving one command queue's own submission and completion rings, at the region
/// offsets the queue was created with.
struct QueueRing {
    base: *mut u8,
    submit_off: u64,
    complete_off: u64,
    data: u64,
    produced: u64,
    consumed: u64,
    /// The `(seqno, cb_obj_id)` of each `CB_SCHEDULED` taken off the completion ring, in order.
    scheduled: Vec<(u64, u64)>,
}

impl QueueRing {
    fn new(
        device: &GraphicsDevice<FakePlatform>,
        submit_off: u64,
        complete_off: u64,
        data: u64,
    ) -> QueueRing {
        QueueRing {
            base: device.region_base(),
            submit_off,
            complete_off,
            data,
            produced: 0,
            consumed: 0,
            scheduled: Vec::new(),
        }
    }

    // SAFETY (the pointer helpers): the region is the device's, mapped at this address while the
    // device lives, and each access lies in the ring fields at the queue's offsets; nothing else
    // writes the guest's side of this queue's rings.
    unsafe fn write(&self, off: usize, bytes: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.base.add(off), bytes.len()) };
    }
    unsafe fn read(&self, off: usize, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        unsafe { std::ptr::copy_nonoverlapping(self.base.add(off), v.as_mut_ptr(), len) };
        v
    }
    unsafe fn store_u64(&self, off: usize, val: u64) {
        unsafe { AtomicU64::from_ptr(self.base.add(off).cast()).store(val, Ordering::SeqCst) };
    }
    unsafe fn load_u64(&self, off: usize) -> u64 {
        unsafe { AtomicU64::from_ptr(self.base.add(off).cast()).load(Ordering::SeqCst) }
    }

    /// Arms the completion ring so the next completion raises the queue's vector.
    fn arm(&self) {
        // SAFETY: as the helpers above; `armed` is at 0xc0 of the completion ring header.
        unsafe {
            AtomicU32::from_ptr(self.base.add(self.complete_off as usize + 0xc0).cast())
                .store(1, Ordering::SeqCst);
        }
    }

    /// Publishes `command` (its `size` its length) on the submission ring and rings the queue's
    /// doorbell (its ring id is the submission ring's offset).
    fn send(&mut self, device: &GraphicsDevice<FakePlatform>, command: Vec<u8>) {
        self.publish(command);
        device.mmio_write(RGFX_REG_DOORBELL.into(), self.submit_off as u32);
    }

    /// Publishes `command` (its `size` its length) on the submission ring and rings the queue's
    /// doorbell through `mmio_write_taking`, as QEMU rings, as the guest's writer does
    /// (`RgfxRingWriter`): where the host marked the ring asleep, or walking and `command` asks
    /// for its `CB_SUBMITTED` (its last op the ask). Whether it rang.
    fn send_as_guest(&mut self, device: &GraphicsDevice<FakePlatform>, command: Vec<u8>) -> bool {
        let asks = asks_submitted(&command);
        self.publish(command);
        let idle = self.consumer_idle();
        let rings = idle == RGFX_CONSUMER_ASLEEP || (idle == RGFX_CONSUMER_WALKING && asks);
        if rings {
            device.mmio_write_taking(RGFX_REG_DOORBELL.into(), self.submit_off as u32);
        }
        rings
    }

    /// The submission ring's `consumer_idle`, which the guest's writer reads for what it has
    /// just published.
    fn consumer_idle(&self) -> u32 {
        // SAFETY: as the helpers above; `consumer_idle` is at 0x80 of the submission ring header,
        // read after the publish's store, as the writer reads it after a full fence.
        unsafe {
            AtomicU32::from_ptr(self.base.add(self.submit_off as usize + 0x80).cast())
                .load(Ordering::SeqCst)
        }
    }

    /// Publishes `command` (its `size` its length) on the submission ring, ringing no doorbell.
    fn publish(&mut self, mut command: Vec<u8>) {
        let len = command.len() as u32;
        command[4..8].copy_from_slice(&len.to_le_bytes());
        let (submit_off, data) = (self.submit_off, self.data);
        let at = |count: u64| submit_off as usize + 256 + (count % data) as usize;
        let left = self.data - self.produced % self.data;
        // SAFETY: as the helpers above.
        unsafe {
            if left < command.len() as u64 {
                let mut pad = [0u8; 8];
                pad[4..8].copy_from_slice(&(left as u32).to_le_bytes());
                self.write(at(self.produced), &pad);
                self.produced += left;
            }
            self.write(at(self.produced), &command);
            self.produced += command.len() as u64;
            self.store_u64(self.submit_off as usize, self.produced);
        }
    }

    /// Whether the completion ring has an event the guest has not taken, other than a
    /// `CB_SCHEDULED`: those at its head are taken into `scheduled`.
    fn has_event(&mut self) -> bool {
        let (complete_off, data) = (self.complete_off, self.data);
        let at = |count: u64| complete_off as usize + 256 + (count % data) as usize;
        // SAFETY (this block): as the helpers above; `producer` is at the ring's start, and the
        // host published each message before producer.
        unsafe {
            while self.load_u64(self.complete_off as usize) != self.consumed {
                let header = self.read(at(self.consumed), 8);
                let r#type = u32::from_le_bytes(header[0..4].try_into().unwrap());
                let size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
                match r#type {
                    RGFX_MSG_PAD => {}
                    RGFX_EVT_CB_SCHEDULED => {
                        let bytes = self.read(at(self.consumed), size);
                        let scheduled = RgfxCbScheduled::read_from_bytes(&bytes).unwrap();
                        self.scheduled
                            .push((scheduled.header.seqno, scheduled.cb_obj_id));
                    }
                    _ => return true,
                }
                self.consumed += size as u64;
                self.store_u64(self.complete_off as usize + 0x40, self.consumed);
            }
        }
        false
    }

    /// The next completion-ring event other than a `CB_SCHEDULED` (see `has_event`), waiting for
    /// it [`PATIENCE`] polls at most; `None` where none came.
    fn event(&mut self) -> Option<Vec<u8>> {
        let (complete_off, data) = (self.complete_off, self.data);
        let at = |count: u64| complete_off as usize + 256 + (count % data) as usize;
        for _ in 0..PATIENCE {
            if self.has_event() {
                // SAFETY: as the helpers above; `has_event` stopped at a published message.
                let header = unsafe { self.read(at(self.consumed), 8) };
                let size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
                let bytes = unsafe { self.read(at(self.consumed), size) };
                self.consumed += size as u64;
                // SAFETY: as the helpers above.
                unsafe { self.store_u64(self.complete_off as usize + 0x40, self.consumed) };
                return Some(bytes);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        None
    }
}

/// A command queue created with valid ring parameters gets its own submission and completion rings
/// and a service thread; a command buffer submitted on its submission ring is decoded onto the
/// platform and committed, and completing it on the GPU posts a `CB_COMPLETE` onto the queue's own
/// completion ring, raising that queue's MSI-X vector
#[test]
fn a_per_queue_ring_decodes_and_completes_a_command_buffer() {
    let vectors = Arc::new(super::Mutex::new(Vec::<u32>::new()));
    let platform = Arc::new(FakePlatform::new());
    let vrec = Arc::clone(&vectors);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |vector| vrec.lock().push(vector))),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);

    // The queue's two rings live in the guest's allocations, well clear of each other.
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;

    // Create the queue (queue 1 of context 3) with its own rings and MSI-X vector 1, on ring 0: it
    // is there when the create is answered.
    let context = 3;
    let queue = obj(context, 1);
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            1
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(device.graphics_queue_count(), 1);

    // Submit a command buffer (obj_id 100) on the queue's own submission ring, with its completion
    // ring armed so the completion raises the queue's vector.
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    ring.arm();
    ring.send(&device, command_buffer(queue, 100));

    // The host decodes and commits asynchronously; complete the committed buffer on the GPU once it
    // is there until the handler posts onto the queue's completion ring. The guest that armed
    // takes nothing until the interrupt
    // (`a_command_buffer_submission_completes_on_the_ring`).
    assert!(
        eventually(|| {
            platform.world().complete_all(CompleteOn::Caller);
            !vectors.lock().is_empty()
        }),
        "no interrupt"
    );
    eventually(|| {
        platform.world().complete_all(CompleteOn::Caller);
        ring.has_event()
    });
    let bytes = ring.event().expect("a CB_COMPLETE on the queue ring");
    let done = RgfxCbComplete::read_from_bytes(&bytes).unwrap();
    assert_eq!(done.header.r#type, RGFX_EVT_CB_COMPLETE);
    assert_eq!(done.cb_obj_id, 100);
    assert_eq!(done.status, RGFX_CB_OK);
    // Its scheduled record came ahead of it on the same ring (`event` takes only those at the
    // ring's head aside).
    assert_eq!(ring.scheduled, [(done.header.seqno, 100)]);
    // The queue's own vector was raised, not the control vector.
    assert_eq!(*vectors.lock(), vec![1]);

    // Destroying the queue ends its per-queue service, and its handle goes.
    guest.send(&device, object_destroy(queue));
    let gone =
        eventually(|| device.graphics_queue_count() == 0 && device.decoder_object_count() == 0);
    assert!(gone, "the queue's destroy never ended it");
}

/// A queue's command buffers are begun with the sinks made at its first, which post each one's
/// records onto the queue's own ring, in its order, as sinks made for each would: no begin after
/// the first makes them. They go with the queue's destroy.
#[test]
fn a_queue_s_buffers_share_the_sinks_its_first_was_begun_with() {
    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks::default(),
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let (context, mut guest) = (3, Guest::new(&device));
    let queue = obj(context, 1);
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            1
        ),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    let completed = |ring: &mut QueueRing, cb: u64| {
        ring.send(&device, command_buffer(queue, cb));
        eventually(|| {
            platform.world().complete_all(CompleteOn::Caller);
            ring.has_event()
        });
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!(
            (done.header.r#type, done.cb_obj_id),
            (RGFX_EVT_CB_COMPLETE, cb)
        );
        assert_eq!(done.status, RGFX_CB_OK);
        done.header.seqno
    };
    let first = completed(&mut ring, 100);
    let sinks = device.queue_completion_sinks();
    assert_eq!(sinks.len(), 1);
    assert_eq!(sinks[0].0, queue);
    assert_ne!(sinks[0].1, 0, "the queue's sinks post its completions");
    let second = completed(&mut ring, 101);
    let third = completed(&mut ring, 102);
    assert_eq!(
        device.queue_completion_sinks(),
        sinks,
        "a later begin made sinks of its own"
    );
    // Each buffer's scheduled record came ahead of its completion, on the queue's ring.
    assert_eq!(ring.scheduled, [(first, 100), (second, 101), (third, 102)]);

    guest.send(&device, object_destroy(queue));
    let gone = eventually(|| {
        device.graphics_queue_count() == 0 && device.queue_completion_sinks().is_empty()
    });
    assert!(gone, "the queue's sinks outlived its destroy");
}

/// A command buffer too large for its queue's ring, whose whole message lies in a block of its
/// process's (`COMMAND_BUFFER_IN_REGION`), is copied out of the block once, by the queue's service
/// thread, and walked and committed from that copy on its lane: no thread makes a second copy of
/// its message's length on the way, and it completes as one from the ring does.
#[test]
fn an_out_of_line_command_buffer_is_carried_out_from_one_copy() {
    use reims_vgpu_graphics::ops::{RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RgfxOpHeader};

    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: None,
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    const RING_DATA: u32 = 0x1_0000;
    let (context, mut guest) = (3, Guest::new(&device));
    let queue = obj(context, 1);
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            1
        ),
        RGFX_STATUS_OK
    );

    // The buffer's message: 4099 empty blit encoders, larger than the ring, of a length nothing
    // else allocates. The kext granted its block to the queue's process before the buffer.
    let mut message = command_buffer(queue, 100);
    for tag in [RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END].repeat(4099) {
        let op = RgfxOpHeader {
            tag,
            flags: 0,
            len: 8,
        };
        message.extend_from_slice(op.as_bytes());
    }
    let len = message.len();
    assert!(len > RING_DATA as usize);
    let op_bytes = (len - RGFX_COMMAND_BUFFER_OPS_OFFSET as usize) as u64;
    message[RGFX_COMMAND_BUFFER_OPS_OFFSET as usize - 8..RGFX_COMMAND_BUFFER_OPS_OFFSET as usize]
        .copy_from_slice(&op_bytes.to_le_bytes());
    message[4..8].copy_from_slice(&(len as u32).to_le_bytes());
    guest.send(&device, block_grant(context, BLOCK, 0x2_0000));
    // SAFETY: the block lies inside the device's region, mapped at its base while the device
    // lives, and nothing else writes it.
    unsafe {
        std::ptr::copy_nonoverlapping(
            message.as_ptr(),
            device.region_base().add(BLOCK as usize),
            len,
        );
    }
    let reference = RgfxCommandBufferInRegion {
        header: RgfxMsgHeader::of(
            RGFX_CMD_COMMAND_BUFFER_IN_REGION,
            size_of::<RgfxCommandBufferInRegion>(),
            0,
        ),
        region_offset: BLOCK,
        byte_length: len as u64,
    };

    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    let (completed, copies) = crate::counted::allocations_of(len, || {
        ring.send(&device, reference.as_bytes().to_vec());
        complete_until_event(&platform, &mut ring)
    });
    assert!(completed, "no completion");
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));
    assert_eq!(copies, 1, "copies of the {len}-byte message");
}

/// A command buffer that asks for its `CB_SUBMITTED` and need wait for nothing, rung through
/// `mmio_write_taking`, is answered on the ringing thread: its `CB_SUBMITTED` is on its queue's
/// completion ring, the queue's vector raised on that thread, before the write returns; its
/// queue's thread takes, walks and commits it, and it completes as one that thread answered. One
/// that does not ask is left to the queue's thread, and completes as before.
///
/// The write answers a buffer only where no thread holds a lock it tries (`answer_on_doorbell`),
/// which `consumer_idle` does not show alone (`a_doorbell_s_answer_allocates_nothing`): a buffer
/// the write left is answered by the queue's thread, in order, as any is, and the next is rung, up
/// to 64.
#[test]
fn a_doorbell_write_answers_a_command_buffer_on_its_thread() {
    let raised = Arc::new(super::Mutex::new(Vec::<(u32, Option<String>)>::new()));
    let platform = Arc::new(FakePlatform::new());
    let record = Arc::clone(&raised);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |vector| {
                let name = std::thread::current().name().map(str::to_owned);
                record.lock().push((vector, name));
            })),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let (context, mut guest) = (3, Guest::new(&device));
    let queue = obj(context, 1);
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            1
        ),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    let complete = |ring: &mut QueueRing| {
        eventually(|| {
            platform.world().complete_all(CompleteOn::Caller);
            ring.has_event()
        });
        RgfxCbComplete::read_from_bytes(&ring.event().expect("a CB_COMPLETE")).unwrap()
    };
    let here = std::thread::current().name().map(str::to_owned);
    let mut rung = Vec::new();
    let mut answered = false;
    for cb in 100..164 {
        // The queue's thread sleeps with the ring idle, as the guest rings for a buffer.
        wait_idle(&device, SUBMIT_OFF);
        ring.arm();
        ring.publish(asking(queue, cb));
        let raises = raised.lock().len();
        device.mmio_write_taking(RGFX_REG_DOORBELL.into(), SUBMIT_OFF as u32);
        // Answered in the write where the vector was raised on this thread, which runs nothing of
        // the device's but the write: a `CB_SUBMITTED` there now may be the queue's thread's,
        // posted as soon as the write that left the buffer woke it.
        answered = raised.lock()[raises..].contains(&(1, here.clone()));
        if answered {
            assert!(
                ring.has_event(),
                "the CB_SUBMITTED is posted before the write returns"
            );
        }
        // Posted before the write returned, or by the queue's thread where the write left it.
        let bytes = ring.event().expect("a CB_SUBMITTED");
        let posted = RgfxCbSubmitted::read_from_bytes(&bytes).unwrap();
        assert_eq!(
            (posted.header.r#type, posted.cb_obj_id),
            (RGFX_EVT_CB_SUBMITTED, cb)
        );
        let done = complete(&mut ring);
        assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
        rung.push((0, cb));
        if answered {
            break;
        }
    }
    assert!(answered, "no write of 64 answered its buffer");

    // One that does not ask, with an id the loop's buffers do not use.
    ring.publish(command_buffer(queue, 164));
    device.mmio_write_taking(RGFX_REG_DOORBELL.into(), SUBMIT_OFF as u32);
    let done = complete(&mut ring);
    assert_eq!((done.cb_obj_id, done.status), (164, RGFX_CB_OK));
    rung.push((0, 164));
    assert_eq!(ring.scheduled, rung);
}

/// A doorbell write's answer neither allocates nor frees on the ringing thread, the guest's vCPU,
/// where the library's allocator may purge pages in either call: each of four buffers that ask is
/// answered inside the write, which the allocator counts, with one ahead of it on the ring that does
/// not ask, its `CB_SUBMITTED` posted and its vector
/// raised there, then both completed by their queue's thread; and a write of a buffer that does not ask,
/// which only wakes the queue's thread, calls the allocator no more.
///
/// The write answers a buffer only where the queue's thread holds neither its take nor its ring
/// (`answer_on_doorbell`), which `consumer_idle` does not show alone: a wake that came while the
/// thread was awake (the ring of the buffer before) has it wake once more and look at the ring,
/// though `consumer_idle` read 1 before it woke. A buffer the write left is answered by the
/// thread, as any is, and the next buffer is rung, up to 64 (measured on the M3 Max: in 1 of 30
/// runs of the package's graphics tests, the write left buffer 101).
#[test]
fn a_doorbell_s_answer_allocates_nothing() {
    use std::cell::Cell;
    use std::sync::atomic::AtomicUsize;

    thread_local! {
        /// Set while this thread rings the doorbell.
        static RINGING: Cell<bool> = const { Cell::new(false) };
    }
    // The raises on the ringing thread, inside its write: one there comes before the write
    // returns, after the answer it is for. An answer of the queue's thread, which raises after it
    // publishes, can be on the ring before its raise.
    let raised = Arc::new(AtomicUsize::new(0));
    let platform = Arc::new(FakePlatform::new());
    let count = Arc::clone(&raised);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |_| {
                if RINGING.with(Cell::get) {
                    count.fetch_add(1, Ordering::SeqCst);
                }
            })),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let (context, mut guest) = (3, Guest::new(&device));
    let queue = obj(context, 1);
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            1
        ),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    let mut answered = 0;
    for cb in 100..164 {
        if answered == 4 {
            break;
        }
        // The queue's thread sleeps with the ring idle, as the guest rings for a buffer.
        wait_idle(&device, SUBMIT_OFF);
        ring.arm();
        ring.publish(command_buffer(queue, cb + 1000));
        ring.publish(asking(queue, cb));
        let raises = raised.load(Ordering::SeqCst);
        let ((), calls) = crate::counted::allocator_calls_in(|| {
            RINGING.with(|r| r.set(true));
            device.mmio_write_taking(RGFX_REG_DOORBELL.into(), SUBMIT_OFF as u32);
            RINGING.with(|r| r.set(false));
        });
        if raised.load(Ordering::SeqCst) > raises {
            assert!(ring.has_event(), "raised with no answer");
            assert_eq!(
                calls,
                (0, 0),
                "the answer of buffer {cb} called the allocator (allocations, frees)"
            );
            answered += 1;
        } else {
            // The queue's thread held the ring: it answers the buffer itself.
            assert!(
                eventually(|| ring.has_event()),
                "buffer {cb} was never answered"
            );
        }
        let posted = RgfxCbSubmitted::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!(
            (posted.header.r#type, posted.cb_obj_id),
            (RGFX_EVT_CB_SUBMITTED, cb)
        );
        for cb in [cb + 1000, cb] {
            eventually(|| {
                platform.world().complete_all(CompleteOn::Caller);
                ring.has_event()
            });
            let done = ring.event().expect("a CB_COMPLETE");
            let done = RgfxCbComplete::read_from_bytes(&done).unwrap();
            assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
        }
    }
    assert_eq!(answered, 4, "the writes answered {answered} buffers of 64");
    // One that does not ask, with an id the loop's buffers do not use: the write leaves it to
    // the queue's thread.
    wait_idle(&device, SUBMIT_OFF);
    ring.publish(command_buffer(queue, 164));
    let ((), calls) = crate::counted::allocator_calls_in(|| {
        device.mmio_write_taking(RGFX_REG_DOORBELL.into(), SUBMIT_OFF as u32);
    });
    assert_eq!(
        calls,
        (0, 0),
        "a write that only woke the queue's thread called the allocator (allocations, frees)"
    );
    eventually(|| {
        platform.world().complete_all(CompleteOn::Caller);
        ring.has_event()
    });
    let done = RgfxCbComplete::read_from_bytes(&ring.event().expect("a CB_COMPLETE")).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (164, RGFX_CB_OK));
}

/// A landed download's answer at its ring-0 doorbell (`mmio_write_taking`) neither allocates nor
/// frees on the ringing thread, the guest's vCPU: each of four downloads of a block with no device
/// cache, whose pages hold it, is answered inside the write, its `COMPLETE` posted and the control
/// vector raised on that thread. The write answers only where the control thread sleeps with
/// nothing in flight, which `consumer_idle` does not show alone (the thread sets it before it
/// sleeps): a download the write left is answered by the control thread, and the next is rung,
/// up to 64.
#[test]
fn a_landed_download_s_answer_at_its_doorbell_allocates_nothing() {
    use std::cell::Cell;
    use std::sync::atomic::AtomicUsize;

    thread_local! {
        /// Set while this thread rings the doorbell.
        static RINGING: Cell<bool> = const { Cell::new(false) };
    }
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    let here = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&here);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |_| {
                if RINGING.with(Cell::get) {
                    count.fetch_add(1, Ordering::SeqCst);
                }
            })),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let download = RgfxSurfaceDownload {
        header: RgfxMsgHeader::of(RGFX_CMD_SURFACE_DOWNLOAD, 0, 0),
        block_offset: BLOCK,
    };
    let mut answered = 0;
    for _ in 0..64 {
        if answered == 4 {
            break;
        }
        assert!(
            eventually(|| guest.control_idle()),
            "the control thread never slept"
        );
        guest.arm();
        guest.publish(download.as_bytes().to_vec());
        let raised = here.load(Ordering::SeqCst);
        let ((), calls) = crate::counted::allocator_calls_in(|| {
            RINGING.with(|r| r.set(true));
            device.mmio_write_taking(RGFX_REG_DOORBELL.into(), RGFX_CONTROL_RING_ID);
            RINGING.with(|r| r.set(false));
        });
        if here.load(Ordering::SeqCst) > raised {
            assert!(guest.event_waiting(), "raised with no answer");
            assert_eq!(
                calls,
                (0, 0),
                "the answer of download {} called the allocator (allocations, frees)",
                guest.seqno
            );
            answered += 1;
        }
        let bytes = guest.event().expect("an answer");
        let complete = RgfxComplete::read_from_bytes(&bytes).unwrap();
        assert_eq!(
            (
                complete.header.r#type,
                complete.header.seqno,
                complete.status
            ),
            (RGFX_EVT_COMPLETE, guest.seqno, RGFX_STATUS_OK)
        );
    }
    assert_eq!(
        answered, 4,
        "the writes answered {answered} downloads of 64"
    );
}

/// Waits, [`PATIENCE`] polls at most, for the service thread of the queue whose submission ring is at region
/// offset `submit_off` to sleep with its ring idle (its `consumer_idle` 1), as the guest finds it
/// when it rings for a buffer.
fn wait_idle(device: &GraphicsDevice<FakePlatform>, submit_off: u64) {
    eventually(|| ring_idle(device, submit_off));
}

/// Waits, [`PATIENCE`] polls at most, for the queue whose submission ring is at region offset
/// `submit_off` to have its handle made, as a helper that hands a test a device with its queues
/// made does: the queue's service thread has the decoder make the handle after the create's
/// answer, and sleeps on its idle ring only after that, so neither a mark of the platform's calls
/// nor a fault on a call's next one, taken from then on, meets the handle's make, however late a
/// loaded host runs the thread.
fn handle_made(device: &GraphicsDevice<FakePlatform>, submit_off: u64) {
    assert!(
        eventually(|| ring_idle(device, submit_off)),
        "the service thread of the queue at {submit_off:#x} did not make its handle"
    );
}

/// Whether the queue's thread of the submission ring at `submit_off` sleeps with it idle. The
/// thread writes `consumer_idle`, looks at the ring once more and only then sleeps, so on the word
/// alone a message a test publishes with no doorbell could still be taken by that look.
fn ring_idle(device: &GraphicsDevice<FakePlatform>, submit_off: u64) -> bool {
    // SAFETY: the region is the device's, mapped while it lives; `consumer_idle` is at 0x80 of
    // the submission ring's header, which the host writes atomically.
    let idle = unsafe {
        AtomicU32::from_ptr(device.region_base().add(submit_off as usize + 0x80).cast())
            .load(Ordering::SeqCst)
    };
    idle == 1 && device.device.queue_parked(submit_off)
}

/// The name of the thread each raise that called the device ran on, once its calls returned.
type Returned = Arc<super::Mutex<Vec<Option<String>>>>;

/// A headless device whose first `raise_interrupt` calls the device at once, as the header lets
/// it: it reads `STATUS`, rings the queue whose submission ring is at `ring` through
/// `mmio_write_taking`, and resets the device, then records the thread it ran on.
fn calling_back(ring: u64) -> (Arc<GraphicsDevice<FakePlatform>>, Returned) {
    use std::sync::atomic::AtomicBool;
    use std::sync::{OnceLock, Weak};

    let handle = Arc::new(OnceLock::<Weak<GraphicsDevice<FakePlatform>>>::new());
    let returned = Returned::default();
    let (from, record, once) = (
        Arc::clone(&handle),
        Arc::clone(&returned),
        AtomicBool::new(false),
    );
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |_vector| {
                if once.swap(true, Ordering::SeqCst) {
                    return;
                }
                let Some(device) = from.get().and_then(Weak::upgrade) else {
                    return;
                };
                device.mmio_read(RGFX_REG_STATUS.into());
                device.mmio_write_taking(RGFX_REG_DOORBELL.into(), ring as u32);
                device.reset();
                drop(device);
                let name = std::thread::current().name().map(str::to_owned);
                record.lock().push(name);
            })),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    let device = Arc::new(device);
    handle.set(Arc::downgrade(&device)).unwrap();
    (device, returned)
}

/// A raise may call the device at once, as the header lets it, wherever it comes from: at a
/// command buffer's `CB_SUBMITTED` posted on its queue's thread and on a doorbell's thread, and at
/// a present the host answers at once with no window, on the presents' lane. Its `STATUS` read, its doorbell through `mmio_write_taking` and its reset each
/// return, and the device is reset
#[test]
fn a_raise_may_call_the_device_at_once() {
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let (context, queue) = (3, obj(3, 1));
    // A started device with the queue made, its thread asleep with the ring idle, and its
    // completion ring armed.
    let started = || {
        let (device, returned) = calling_back(SUBMIT_OFF);
        device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        let mut guest = Guest::new(&device);
        let created = create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            1,
        );
        assert_eq!(created, RGFX_STATUS_OK);
        let ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
        wait_idle(&device, SUBMIT_OFF);
        ring.arm();
        (device, returned, guest, ring)
    };
    let returned_on = |returned: &Returned| {
        let mut name = None;
        eventually(|| {
            name = returned.lock().first().cloned();
            name.is_some()
        });
        name.expect("the raise's calls never returned")
    };
    let reset = |device: &GraphicsDevice<FakePlatform>| {
        assert_eq!(device.mmio_read(RGFX_REG_STATUS.into()), RGFX_STATUS_RESET);
    };

    // On the queue's thread, which the doorbell wakes to take the buffer.
    let (device, returned, _guest, mut ring) = started();
    ring.publish(asking(queue, 100));
    device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT_OFF as u32);
    let on = returned_on(&returned);
    assert!(
        on.as_deref()
            .is_some_and(|name| name.starts_with("reims-vgpu.graphics-queue-")),
        "raised on {on:?}"
    );
    reset(&device);

    // On the doorbell's thread, inside the write that takes the buffer. The write answers it only
    // where no thread holds a lock it tries, which `wait_idle` does not show alone
    // (`a_doorbell_s_answer_allocates_nothing`): where the write left it, the queue's thread
    // raised, and a new device's buffer is rung, up to 64.
    let here = std::thread::current().name().map(str::to_owned);
    let mut in_write = false;
    for _ in 0..64 {
        let (device, returned, _guest, mut ring) = started();
        ring.publish(asking(queue, 100));
        device.mmio_write_taking(RGFX_REG_DOORBELL.into(), SUBMIT_OFF as u32);
        in_write = returned.lock().first() == Some(&here);
        if !in_write {
            let on = returned_on(&returned);
            assert!(
                on.as_deref()
                    .is_some_and(|name| name.starts_with("reims-vgpu.graphics-queue-")),
                "raised on {on:?}"
            );
        }
        reset(&device);
        if in_write {
            break;
        }
    }
    assert!(in_write, "no write of 64 answered its buffer");

    // On the presents' lane (one of ring 0's threads), at a present of the scanout, which the host
    // shows and answers at once.
    let (device, returned, mut guest, _ring) = started();
    // SAFETY: as `Guest`'s helpers; `armed` is at 0xc0 of the control completion ring.
    unsafe {
        AtomicU32::from_ptr(
            device
                .region_base()
                .add(RGFX_CONTROL_COMPLETE_OFFSET as usize + 0xc0)
                .cast(),
        )
        .store(1, Ordering::SeqCst);
    }
    guest.send(&device, present_surface(0));
    let on = returned_on(&returned);
    assert!(
        (on.as_deref()).is_some_and(|name| name.starts_with("reims-vgpu.graphics-ring0-")),
        "{on:?}"
    );
    reset(&device);
}

/// The window shows the guest's cursor once it has an image, while the guest shows it and the
/// display's panel is on, telling the window only of a change
#[test]
fn the_cursor_shows_with_an_image_while_the_guest_shows_it() {
    let window = Window::new(WindowConfig::default(), 0, "test".to_owned());
    let mut cursor = CursorState {
        image: false,
        visible: true,
        asleep: false,
        shown: None,
    };
    cursor.update(&window);
    assert_eq!(cursor.shown, Some(false));
    cursor.image = true;
    cursor.update(&window);
    assert_eq!(cursor.shown, Some(true));
    cursor.asleep = true;
    cursor.update(&window);
    assert_eq!(
        cursor.shown,
        Some(false),
        "a cursor shows while the panel is off"
    );
    cursor.asleep = false;
    cursor.update(&window);
    assert_eq!(cursor.shown, Some(true));
    cursor.visible = false;
    cursor.update(&window);
    assert_eq!(cursor.shown, Some(false));
    window.close();
}

/// What the host's cursor callbacks were told, in order.
#[derive(Debug, PartialEq)]
enum Told {
    Glyph(u32, u32, (u16, u16), Vec<u8>),
    Show(u8),
    Move,
}

/// The host's cursor callbacks, recording what they are told and the threads they run on.
fn telling(told: &Arc<Mutex<Vec<(Told, std::thread::ThreadId)>>>) -> GraphicsCallbacks {
    let (glyph, show, moved) = (Arc::clone(told), Arc::clone(told), Arc::clone(told));
    let here = || std::thread::current().id();
    GraphicsCallbacks {
        cursor_glyph: Some(Arc::new(move |_, g: &CursorGlyph<'_>| {
            let told = Told::Glyph(g.width, g.height, g.hot_spot, g.rgba.to_vec());
            glyph.lock().push((told, here()));
        })),
        cursor_show: Some(Arc::new(move |_, s| {
            show.lock().push((Told::Show(s), here()))
        })),
        cursor_move: Some(Arc::new(move |_| moved.lock().push((Told::Move, here())))),
        ..GraphicsCallbacks::default()
    }
}

/// The guest's cursor reaches the host's callbacks off the threads that took it, in the order the
/// device took its commands: the image as straight RGBA with its hot spot, that it shows once it
/// has an image while the guest shows it and hides when the guest hides it, and each move, the
/// hot spot's place kept to 0 to 65535; a reset puts it at (0, 0), still hidden with no image
#[test]
fn the_guest_s_cursor_reaches_the_host() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let config = GraphicsConfig {
        callbacks: telling(&told),
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    let wait = |count: usize| {
        eventually(|| told.lock().len() >= count);
        let told = told.lock();
        assert_eq!(told.len(), count, "{told:?}");
        told.iter()
            .map(|(t, _)| format!("{t:?}"))
            .collect::<Vec<_>>()
    };
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    // The kext's cursor slot, at the region's end: two premultiplied BGRA pixels.
    let slot = device.region_size() - RGFX_CURSOR_SPAN;
    // SAFETY: the slot lies in the device's region, mapped while the device lives.
    unsafe {
        guest.write(slot as usize, &[10, 20, 30, 255, 64, 32, 0, 128]);
    }
    let set = RgfxSetCursor {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_CURSOR, 0, 0),
        display: 0,
        width: 2,
        height: 1,
        hot_x: 1,
        hot_y: 0,
        reserved_24: 0,
        offset: slot,
    };
    assert_eq!(
        answered(&device, &mut guest, set.as_bytes().to_vec()),
        RGFX_STATUS_OK
    );
    let move_to = |x, y, visible| {
        RgfxMoveCursor {
            header: RgfxMsgHeader::of(RGFX_CMD_MOVE_CURSOR, 0, 0),
            display: 0,
            x,
            y,
            visible,
        }
        .as_bytes()
        .to_vec()
    };
    guest.send(&device, move_to(100, 50, 1));
    let glyph = Told::Glyph(2, 1, (1, 0), vec![30, 20, 10, 255, 0, 64, 128, 128]);
    assert_eq!(
        wait(3),
        [format!("{glyph:?}"), "Show(1)".into(), "Move".into()]
    );
    assert_eq!(device.cursor_position(0), (100, 50));

    guest.send(&device, move_to(-5, 70_000, 0));
    assert_eq!(wait(5)[3..], ["Move", "Show(0)"]);
    assert_eq!(device.cursor_position(0), (0, 65535));

    device.reset();
    assert_eq!(wait(6)[5..], ["Move"]);
    assert_eq!(device.cursor_position(0), (0, 0));
    let here = std::thread::current().id();
    assert!(told.lock().iter().all(|(_, on)| *on != here));
}

/// `SET_DISPLAY_POWER`'s message, display 0's panel `on` or off.
fn display_power(on: u32) -> Vec<u8> {
    RgfxSetDisplayPower {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_DISPLAY_POWER, 0, 0),
        display: 0,
        on,
    }
    .as_bytes()
    .to_vec()
}

/// While the display's panel is off the host is told the cursor does not show, and once it is on
/// that it shows again, where the guest shows it; a reset of a device whose panel is off turns it
/// on, the cursor still hidden with no image
#[test]
fn the_host_is_told_no_cursor_while_the_display_s_panel_is_off() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let config = GraphicsConfig {
        callbacks: telling(&told),
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    let wait = |count: usize| {
        eventually(|| told.lock().len() >= count);
        let told = told.lock();
        assert_eq!(told.len(), count, "{told:?}");
        told.iter()
            .map(|(t, _)| format!("{t:?}"))
            .collect::<Vec<_>>()
    };
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let slot = device.region_size() - RGFX_CURSOR_SPAN;
    // SAFETY: the slot lies in the device's region, mapped while the device lives.
    unsafe {
        guest.write(slot as usize, &[10, 20, 30, 255]);
    }
    let set = RgfxSetCursor {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_CURSOR, 0, 0),
        display: 0,
        width: 1,
        height: 1,
        hot_x: 0,
        hot_y: 0,
        reserved_24: 0,
        offset: slot,
    };
    assert_eq!(
        answered(&device, &mut guest, set.as_bytes().to_vec()),
        RGFX_STATUS_OK
    );
    assert_eq!(wait(2)[1..], ["Show(1)"]);
    assert_eq!(
        answered(&device, &mut guest, display_power(0)),
        RGFX_STATUS_OK
    );
    assert_eq!(wait(3)[2..], ["Show(0)"]);
    assert_eq!(
        answered(&device, &mut guest, display_power(1)),
        RGFX_STATUS_OK
    );
    assert_eq!(wait(4)[3..], ["Show(1)"]);
    assert_eq!(
        answered(&device, &mut guest, display_power(0)),
        RGFX_STATUS_OK
    );
    assert_eq!(wait(5)[4..], ["Show(0)"]);
    device.reset();
    // The reset removes the image, so the panel's turning on shows no cursor yet.
    assert_eq!(wait(6)[5..], ["Move"]);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(
        answered(&device, &mut guest, set.as_bytes().to_vec()),
        RGFX_STATUS_OK
    );
    assert_eq!(wait(8)[7..], ["Show(1)"], "a reset left the panel off");
}

/// Where the guest moves its cursor on its own, with no pointer event of the window's (a mouse
/// passed through to the guest with QEMU's `usb-host`, or a warp of the guest's own), the window
/// draws the guest's cursor where `MOVE_CURSOR` puts its hot spot, in the guest's mode, with the
/// guest's glyph (features.md, "Cursor"): the first position the window reads is no move, the
/// next one is
#[test]
fn the_window_draws_the_cursor_the_guest_moves_on_its_own() {
    let (device, _platform) = windowed();
    let window = device.window_of(0).expect("a window");
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    // The guest's mode, 64 x 32, from its scanout.
    let scanout = RgfxSetScanout {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_SCANOUT, 0, 0),
        display: 0,
        width: 64,
        height: 32,
        stride: 256,
        offset: RGFX_ALLOCATIONS_OFFSET,
    }
    .as_bytes()
    .to_vec();
    assert_eq!(
        answered(&device, &mut guest, scanout.clone()),
        RGFX_STATUS_OK
    );
    // The kext's cursor slot, at the region's end: one premultiplied BGRA pixel, its hot spot.
    let slot = device.region_size() - RGFX_CURSOR_SPAN;
    // SAFETY: the slot lies in the device's region, mapped while the device lives.
    unsafe {
        guest.write(slot as usize, &[10, 20, 30, 255]);
    }
    let set = RgfxSetCursor {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_CURSOR, 0, 0),
        display: 0,
        width: 1,
        height: 1,
        hot_x: 0,
        hot_y: 0,
        reserved_24: 0,
        offset: slot,
    };
    assert_eq!(
        answered(&device, &mut guest, set.as_bytes().to_vec()),
        RGFX_STATUS_OK
    );
    let move_to = |x, y| {
        RgfxMoveCursor {
            header: RgfxMsgHeader::of(RGFX_CMD_MOVE_CURSOR, 0, 0),
            display: 0,
            x,
            y,
            visible: 1,
        }
        .as_bytes()
        .to_vec()
    };
    // `MOVE_CURSOR` is not answered: the control ring takes its commands in order, so the moves
    // are taken once the scanout set after them is answered.
    guest.send(&device, move_to(10, 20));
    assert_eq!(
        answered(&device, &mut guest, scanout.clone()),
        RGFX_STATUS_OK
    );
    assert!(window.drawn_cursor().is_none(), "the first position moved");
    guest.send(&device, move_to(11, 20));
    assert_eq!(answered(&device, &mut guest, scanout), RGFX_STATUS_OK);
    let drawn = window
        .drawn_cursor()
        .expect("the window draws no cursor where the guest moved it on its own");
    assert_eq!((drawn.mode, drawn.at), ((64, 32), (11, 20)));
    assert_eq!(
        (drawn.glyph.width, drawn.glyph.height, drawn.glyph.hot_spot),
        (1, 1, (0, 0))
    );
}

/// The window's sink imports nothing at its making, then only the host pages under the scanout it
/// draws (to `stride × height` bytes on), again only when the scanout moves or changes size, and
/// kept to the region
#[test]
fn the_sink_imports_only_the_scanout_s_pages() {
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;

    const IMPORT: &str = "newBufferWithBytesNoCopy:length:options:deallocator:";
    let platform = Arc::new(FakePlatform::new());
    let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
    let shown = Arc::new(Shown::default());
    let presented = Arc::new(Presented::<FakePlatform>::default());
    let draw = sink::ScanoutDraw::new(Arc::clone(&platform), &region, &shown, &presented).unwrap();
    assert_eq!(platform.call_log().count(IMPORT), 0);

    let page = {
        use reims_vgpu_vulkan::core::platform::os::vm::HostVm as _;
        reims_vgpu_vulkan::os::OsVm::new().page_size()
    };
    let base = region.base() as u64;
    let addr = |b: &<FakePlatform as Platform>::Buffer| b.contents().addr() as u64;
    let scanout = |width: u32, height: u32, offset: u64| Scanout {
        width,
        height,
        stride: (width * 4).next_multiple_of(256),
        offset,
    };
    let at = RGFX_ALLOCATIONS_OFFSET;
    let full_hd = scanout(1920, 1080, at);
    let (buffer, source) = draw.scanout_buffer(&full_hd).unwrap();
    assert_eq!(source, 0);
    assert_eq!(addr(&buffer), base + at);
    assert_eq!(buffer.length(), (7680 * 1080u64).next_multiple_of(page));
    assert_eq!(platform.call_log().count(IMPORT), 1);
    // The same scanout again: the same import.
    draw.scanout_buffer(&full_hd).unwrap();
    assert_eq!(platform.call_log().count(IMPORT), 1);

    // Moved off a page boundary: the import starts at its page, the copy past it.
    let moved = scanout(640, 480, at + page + 0x100);
    let (buffer, source) = draw.scanout_buffer(&moved).unwrap();
    assert_eq!(source, 0x100);
    assert_eq!(addr(&buffer), base + at + page);
    assert_eq!(
        buffer.length(),
        (0x100 + 2560 * 480u64).next_multiple_of(page)
    );
    assert_eq!(platform.call_log().count(IMPORT), 2);

    // At the region's end, the rows' padding past it is not imported.
    let size = region.size();
    let last = scanout(600, 4, size - 2560 * 3 - 2400);
    let (buffer, source) = draw.scanout_buffer(&last).unwrap();
    assert_eq!(addr(&buffer) + source, base + last.offset);
    assert_eq!(addr(&buffer) + buffer.length(), base + size);
    assert_eq!(platform.call_log().count(IMPORT), 3);
}

/// A graphics device on the testkit's platform with a display window. The platform draws no
/// sink, so the window never opens: the test draws what it shows through a sink of its own
/// ([`windowed_draw`]), and counts the frames it is asked for ([`frames_asked`]).
fn windowed() -> (GraphicsDevice<FakePlatform>, Arc<FakePlatform>) {
    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks::default(),
        window: Some(WindowConfig::default()),
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    (device, platform)
}

/// A sink over what `device`'s window shows, as the window's own draws it, and a drawable of
/// `width` x `height` for it.
fn windowed_draw(
    device: &GraphicsDevice<FakePlatform>,
    platform: &Arc<FakePlatform>,
    width: u64,
    height: u64,
) -> (
    sink::ScanoutDraw<FakePlatform>,
    <FakePlatform as Platform>::Texture,
) {
    let shown = device.shown.as_ref().expect("a window");
    let draw = sink::ScanoutDraw::new(
        Arc::clone(platform),
        &device.control.region,
        shown,
        &device.control.presented[0],
    )
    .unwrap();
    let drawable = platform.texture_descriptor(&TextureDesc {
        pixel_format: 80,
        width,
        height,
        usage: 4,
        ..TextureDesc::default()
    });
    let drawable = platform
        .metal_device(None)
        .unwrap()
        .new_texture(&drawable)
        .unwrap();
    (draw, drawable)
}

/// `blitCommandEncoder`: a draw of the display makes none, as only render passes write what it
/// draws into (`sink`'s module doc).
const BLIT_ENCODER: &str = "blitCommandEncoder";

/// Whether the window's next draw samples the scanout at `stride` bytes a row over `drawable`, at
/// its whole size, in one pass of its own and no copy: what the window shows then. The pass reads
/// the texture over the scanout's pixels the draw keeps, made over its import from its first row
/// (the last texture over a buffer made), `stride` bytes a row.
fn draws_the_scanout(
    platform: &FakePlatform,
    draw: &sink::ScanoutDraw<FakePlatform>,
    drawable: &<FakePlatform as Platform>::Texture,
    stride: u64,
) -> bool {
    use reims_vgpu_vulkan::core::platform::resource::Texture as _;
    let log = platform.call_log();
    let mark = log.mark();
    let rect = reims_vgpu_window::PixelRect {
        x: 0,
        y: 0,
        width: drawable.width(),
        height: drawable.height(),
    };
    if draw.encode(drawable, rect, None, None).is_none() {
        return false;
    }
    let Some((scanout, read)) = draw.scanout_read() else {
        return false;
    };
    let sampled: Vec<_> = (log.since(mark).into_iter())
        .filter(|c| c.sel == "setFragmentTexture:atIndex:")
        .map(|c| c.args[0].clone())
        .collect();
    let calls = log.calls();
    let Some(over) = calls.iter().rev().find(|c| c.sel == TEXTURE_OVER_BUFFER) else {
        return false;
    };
    u64::from(scanout.stride) == stride
        && sampled == [Arg::obj(&read)]
        && over.args[1..3] == [Arg::U64(0), Arg::U64(stride)]
        && !log.sels_since(mark).contains(&BLIT_ENCODER)
}

/// The frames `device`'s window was asked to draw so far.
fn frames_asked(device: &GraphicsDevice<FakePlatform>) -> u64 {
    device.window_of(0).expect("a window").frames_asked()
}

/// Waits ([`eventually`]) for `device`'s window to be asked for `count` frames past `from`.
fn frames_asked_past(device: &GraphicsDevice<FakePlatform>, from: u64, count: u64) -> bool {
    eventually(|| frames_asked(device) >= from + count)
}

/// The guest's driver fails after it took the device, as the kext does where the device lists no
/// usable display or `IOFramebuffer`'s start fails: the firmware sets its scanout, the kext resets
/// the device to take it, starts it and asks `GET_DISPLAYS`, and resets it on the way out. The
/// window keeps the firmware's scanout, so the frames the OS then draws into the firmware's
/// framebuffer reach it: each refresh asks the window to draw that scanout again, and the
/// window's draw samples it from the region
#[test]
fn a_failure_after_the_take_keeps_the_firmware_s_scanout_in_the_window() {
    let (device, platform) = windowed();
    let (draw, drawable) = windowed_draw(&device, &platform, 64, 32);
    let scanout = Scanout {
        width: 64,
        height: 32,
        stride: 256,
        offset: RGFX_ALLOCATIONS_OFFSET,
    };
    let firmware = || {
        RgfxSetScanout {
            header: RgfxMsgHeader::of(RGFX_CMD_SET_SCANOUT, 0, 0),
            display: 0,
            width: 64,
            height: 32,
            stride: 256,
            offset: RGFX_ALLOCATIONS_OFFSET,
        }
        .as_bytes()
        .to_vec()
    };
    let get_displays = RgfxGetDisplays {
        header: RgfxMsgHeader::of(RGFX_CMD_GET_DISPLAYS, 0, 0),
    }
    .as_bytes()
    .to_vec();

    // The firmware's start and its mode.
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(answered(&device, &mut guest, firmware()), RGFX_STATUS_OK);
    assert!(draws_the_scanout(&platform, &draw, &drawable, 256));

    // The kext's take, its start and its list of the displays; then its failure.
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    guest.send(&device, get_displays);
    let displays = guest.event().expect("DISPLAYS");
    assert_eq!(
        RgfxMsgHeader::read_from_prefix(&displays).unwrap().0.r#type,
        RGFX_EVT_DISPLAYS
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    reset_done(&device);
    // Past a refresh that read the scanout before the reset.
    std::thread::sleep(Duration::from_millis(50));

    // The OS draws its next frame into the firmware's framebuffer.
    let frames = frames_asked(&device);
    // SAFETY: the scanout lies in the device's region, mapped while the device lives.
    unsafe {
        std::ptr::write_bytes(
            device.region_base().add(RGFX_ALLOCATIONS_OFFSET as usize),
            0x5a,
            256 * 32,
        );
    }
    assert!(
        frames_asked_past(&device, frames, 2),
        "no refresh drew the firmware's scanout after the failure"
    );
    let shown = device.shown.as_ref().unwrap();
    assert_eq!(*shown.scanout.lock(), Some(scanout));
    assert!(
        draws_the_scanout(&platform, &draw, &drawable, 256),
        "the window's draw shows nothing of the firmware's scanout"
    );
}

/// A reset of the device while its display pipe shows a surface, as the kext's stop makes: the
/// window lets go of the surface and shows the scanout again, as a GPU's display goes back to
/// its framebuffer across its driver's reset, and the next present of the guest's driver shows
/// its surface
#[test]
fn a_reset_shows_the_scanout_in_place_of_the_surface_shown() {
    let (device, platform) = windowed();
    let (draw, drawable) = windowed_draw(&device, &platform, 64, 32);
    let (mut guest, _ring) = surface_and_queue(&device);
    let scanout = RgfxSetScanout {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_SCANOUT, 0, 0),
        display: 0,
        width: 64,
        height: 32,
        stride: 256,
        offset: RGFX_ALLOCATIONS_OFFSET,
    }
    .as_bytes()
    .to_vec();
    assert_eq!(answered(&device, &mut guest, scanout), RGFX_STATUS_OK);
    // With no window open, the present is answered as it is shown.
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));

    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    reset_done(&device);
    eventually(|| device.control.presented[0].shown().is_none());
    assert!(
        device.control.presented[0].shown().is_none(),
        "the surface stayed"
    );
    assert!(
        draws_the_scanout(&platform, &draw, &drawable, 256),
        "the window's draw shows nothing after the reset"
    );

    // The guest's driver starts again and presents its surface.
    zero_ring_headers(&device, [SUBMIT, COMPLETE]);
    let (mut guest, _ring) = surface_and_queue(&device);
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
}

/// With a host that keeps no dirty log of the scanout (no `scanout_written`, as a host built
/// before it gives none), each refresh while the window shows the guest's scanout asks it to draw
/// the scanout again, as the guest may have written it since, at most 60 times a second (each
/// refresh at the window's 60 Hz here); before the guest sets one, a refresh asks for nothing
#[test]
fn a_refresh_draws_the_scanout_again_while_no_surface_shows() {
    let (device, _platform) = windowed();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    // Six refreshes at the window's 60 Hz.
    let frames = frames_asked(&device);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        frames_asked(&device),
        frames,
        "a refresh with no scanout asked for a frame"
    );

    assert_eq!(
        answered(&device, &mut guest, set_scanout(64, 32, 256)),
        RGFX_STATUS_OK
    );
    let frames = frames_asked(&device);
    assert!(
        frames_asked_past(&device, frames, 3),
        "the refreshes drew the scanout {} times",
        frames_asked(&device) - frames
    );
}

/// Where the host keeps a dirty log of the scanout's pages, each refresh while the window shows
/// the scanout asks it, naming the scanout's span, and the window draws the scanout again only once
/// the log saw the guest write it: refreshes over unwritten pages ask the window for no frame, so
/// it makes no draw of the scanout (on a discrete GPU, no copy of its pages), and one write draws
/// it once. Before the guest sets a scanout no refresh asks the host
#[test]
fn a_refresh_draws_the_scanout_only_after_its_pages_were_written() {
    let written = Arc::new(AtomicBool::new(false));
    let asks = Arc::new(Mutex::new(Vec::new()));
    let (log, asked) = (Arc::clone(&written), Arc::clone(&asks));
    let scanout_written: ScanoutWrittenFn = Arc::new(move |display, span| {
        asked.lock().push((display, span));
        log.swap(false, Ordering::SeqCst)
    });
    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            scanout_written: Some(scanout_written),
            ..GraphicsCallbacks::default()
        },
        window: Some(WindowConfig::default()),
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    // Six refreshes at the window's 60 Hz.
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        asks.lock().is_empty(),
        "a refresh with no scanout asked the host"
    );

    assert_eq!(
        answered(&device, &mut guest, set_scanout(64, 32, 256)),
        RGFX_STATUS_OK
    );
    // The set draws the scanout once; the refreshes over unwritten pages then draw nothing.
    assert!(
        eventually(|| asks.lock().len() >= 3),
        "no refresh asked the host"
    );
    let frames = frames_asked(&device);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        frames_asked(&device),
        frames,
        "a refresh over unwritten pages drew the scanout"
    );
    let span = Some((RGFX_ALLOCATIONS_OFFSET, 256 * 31 + 64 * 4));
    let seen = asks.lock().clone();
    assert!(seen.iter().all(|&ask| ask == (0, span)), "{seen:?}");

    // One write, as the log saw it: one draw.
    written.store(true, Ordering::SeqCst);
    assert!(
        frames_asked_past(&device, frames, 1),
        "the written scanout was not drawn"
    );
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        frames_asked(&device),
        frames + 1,
        "one write drew the scanout more than once"
    );
}

/// While the window shows a presented surface, a refresh asks it for no frame: the guest's
/// presents alone draw it. Once the guest presents the scanout again, each refresh draws it
#[test]
fn a_refresh_draws_nothing_while_a_presented_surface_shows() {
    let (device, _platform) = windowed();
    let (mut guest, _ring) = surface_and_queue(&device);
    assert_eq!(
        answered(&device, &mut guest, set_scanout(64, 32, 256)),
        RGFX_STATUS_OK
    );
    assert!(frames_asked_past(&device, frames_asked(&device), 2));

    // With no window open, the present is answered as it is shown.
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
    // Past a refresh that found the scanout shown before the present.
    std::thread::sleep(Duration::from_millis(20));
    let frames = frames_asked(&device);
    // Six refreshes at the window's 60 Hz.
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        frames_asked(&device),
        frames,
        "a refresh asked for a frame while the surface showed"
    );

    let status = answered(&device, &mut guest, present_surface(0));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), None);
    assert!(
        frames_asked_past(&device, frames, 2),
        "no refresh drew the scanout presented again"
    );
}

/// The display pipe's present: a surface the decoder holds no texture over is answered invalid
/// with nothing shown, and 0 (the scanout) is answered at once on a device with no window
#[test]
fn a_present_needs_the_surface_s_texture() {
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let present = |id: u32| {
        RgfxPresentSurface {
            header: RgfxMsgHeader::of(RGFX_CMD_PRESENT_SURFACE, 32, 0),
            display: 0,
            iosurface_id: id,
            transaction_id: 1,
            flags: 0,
        }
        .as_bytes()
        .to_vec()
    };
    for (id, status) in [(0x77, RGFX_STATUS_INVALID_ARGUMENT), (0, RGFX_STATUS_OK)] {
        guest.send(&device, present(id));
        let bytes = guest.event().expect("a COMPLETE");
        let done = RgfxComplete::read_from_bytes(&bytes).unwrap();
        assert_eq!(done.header.r#type, RGFX_EVT_COMPLETE);
        assert_eq!(done.status, status, "IOSurface {id}");
        assert!(device.control.presented[0].texture.lock().is_none());
    }
}

/// A present of a surface whose last texture was destroyed is answered invalid with nothing
/// shown, as before, and counted ([`PRESENT_SURFACE_NO_TEXTURE`]): once for one, twice for two,
/// and logged at WARN once a boot, the rest at debug
#[test]
fn a_present_of_a_surface_with_no_live_texture_is_counted_and_logged_once() {
    use crate::platform::counted;

    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Warn);
    let before = counted(PRESENT_SURFACE_NO_TEXTURE);
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    guest.send(&device, object_destroy(obj(1, 3)));
    for n in 1..=2 {
        guest.send(&device, present_surface(0x77));
        let seqno = guest.seqno;
        assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_INVALID_ARGUMENT);
        assert_eq!(shown_width(&device), None);
        assert_eq!(
            counted(PRESENT_SURFACE_NO_TEXTURE) - before,
            n,
            "present {n} of a surface with no live texture"
        );
    }
    let lines = lines.end();
    let said = (lines.iter())
        .filter(|line| line.contains(PRESENT_SURFACE_NO_TEXTURE))
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(said[0].contains("IOSurface 119 on display 0"), "{said:?}");
}

/// A headless device, with no window to draw its presents, answers each at its show and logs its
/// timing line there, at debug, as a window's device logs it at a refresh. Its display does not
/// refresh during the test ([`headless_unrefreshed`]): a refresh between the present's take and
/// its show would log it late as well
#[test]
fn a_headless_device_logs_each_present_s_timing_at_its_show() {
    let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_unrefreshed(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(
        answered(&device, &mut guest, present_surface(0)),
        RGFX_STATUS_OK
    );
    // The line follows the answer, on the thread that gave it.
    let mut timed = Vec::new();
    let logged = eventually(|| {
        timed.extend(
            (logs.take().into_iter())
                .filter(|(level, target, _)| {
                    *level == log::Level::Debug && target == present::TIMING
                })
                .map(|(_, _, line)| line),
        );
        !timed.is_empty()
    });
    assert!(logged, "no present_timing line");
    assert_eq!(timed.len(), 1, "{timed:?}");
    assert!(
        timed[0].contains(": shown ")
            && timed[0].contains(", no window to draw it, answered at refresh "),
        "{}",
        timed[0]
    );
}

/// A `DISPLAY_COLOR` part of display 0's transaction 1: `stage`'s `count` entries, `part` of them
/// from `first` on, entry `k`'s red `k`.
fn display_color(stage: u32, count: u32, first: u32, part: u32) -> Vec<u8> {
    let mut bytes = RgfxDisplayColor {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_DISPLAY_COLOR,
            size: 40 + 16 * part,
            seqno: 0,
        },
        display: 0,
        transaction_id: 1,
        stage,
        entry_count: count,
        first_entry: first,
        part_entries: part,
    }
    .as_bytes()
    .to_vec();
    for k in first..first + part {
        #[expect(clippy::as_conversions, reason = "entry indices far below 2^24")]
        let red = (k as f32).to_bits();
        bytes.extend_from_slice(
            RgfxColorEntry {
                x: red,
                y: 0,
                z: 0,
                w: 0,
            }
            .as_bytes(),
        );
    }
    bytes
}

/// The display's colour stages: a stage's parts take effect with the next present the host
/// accepts, a kept present (`RGFX_PRESENT_KEEP`) changes the colour and nothing else, a refused
/// present leaves what is staged for the next, and the reset turns every stage off; the device
/// offers the feature
#[test]
fn display_colors_take_effect_with_the_next_accepted_present() {
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let features = device.mmio_read(RGFX_REG_FEATURES_LO.into());
    assert_ne!(features & RGFX_FEATURE_DISPLAY_COLOR, 0);
    let mut guest = Guest::new(&device);
    let present = |id: u32, flags: u32| {
        RgfxPresentSurface {
            header: RgfxMsgHeader::of(RGFX_CMD_PRESENT_SURFACE, 32, 0),
            display: 0,
            iosurface_id: id,
            transaction_id: 1,
            flags,
        }
        .as_bytes()
        .to_vec()
    };
    let answered = |guest: &mut Guest, command: Vec<u8>| {
        guest.send(&device, command);
        let bytes = guest.event().expect("a COMPLETE");
        RgfxComplete::read_from_bytes(&bytes).unwrap().status
    };
    let reds = |stage: u32| -> Option<Vec<f32>> {
        let (_, color) = device.control.presented[0].color();
        let table = color.stages[usize::try_from(stage).unwrap()].as_ref()?;
        Some(table.iter().map(|e| e[0]).collect())
    };

    // 300 entries in two parts, then a present of a surface the decoder holds no texture over:
    // refused, and the colour keeps its stages.
    guest.send(&device, display_color(RGFX_COLOR_POST_GAMMA, 300, 0, 256));
    guest.send(&device, display_color(RGFX_COLOR_POST_GAMMA, 300, 256, 44));
    assert_eq!(
        answered(&mut guest, present(0x77, 0)),
        RGFX_STATUS_INVALID_ARGUMENT
    );
    assert_eq!(reds(RGFX_COLOR_POST_GAMMA), None);
    let (before, _) = device.control.presented[0].color();

    // The kept present after it takes the staged table, and shows what it showed.
    assert_eq!(
        answered(&mut guest, present(0, RGFX_PRESENT_KEEP)),
        RGFX_STATUS_OK
    );
    let table = reds(RGFX_COLOR_POST_GAMMA).expect("the post-gamma table");
    assert_eq!(table.len(), 300);
    assert_eq!((table[0], table[255], table[299]), (0.0, 255.0, 299.0));
    assert_ne!(device.control.presented[0].color().0, before);
    assert!(device.control.presented[0].texture.lock().is_none());

    // A matrix of three rows, and the pre-gamma table turned off, with a present of the scanout:
    // the post-gamma table stays.
    guest.send(&device, display_color(RGFX_COLOR_MATRIX, 3, 0, 3));
    guest.send(&device, display_color(RGFX_COLOR_PRE_GAMMA, 0, 0, 0));
    assert_eq!(answered(&mut guest, present(0, 0)), RGFX_STATUS_OK);
    assert_eq!(reds(RGFX_COLOR_MATRIX), Some(vec![0.0, 1.0, 2.0]));
    assert_eq!(reds(RGFX_COLOR_PRE_GAMMA), None);
    assert_eq!(reds(RGFX_COLOR_POST_GAMMA).map(|t| t.len()), Some(300));

    // A part out of order is dropped: the stage keeps its table.
    guest.send(&device, display_color(RGFX_COLOR_POST_GAMMA, 2, 1, 1));
    assert_eq!(
        answered(&mut guest, present(0, RGFX_PRESENT_KEEP)),
        RGFX_STATUS_OK
    );
    assert_eq!(reds(RGFX_COLOR_POST_GAMMA).map(|t| t.len()), Some(300));

    // The reset, which the control thread tells the host: every stage off.
    device.reset();
    eventually(|| device.control.presented[0].color().1.is_identity());
    assert!(device.control.presented[0].color().1.is_identity());
}

/// A `DISPLAY_COLOR` of display 0's transaction 1 carrying all of `stage`'s entries, each red,
/// green and blue with a fourth word of 0.
fn display_color_entries(stage: u32, entries: &[[f32; 3]]) -> Vec<u8> {
    let count = u32::try_from(entries.len()).unwrap();
    let mut bytes = RgfxDisplayColor {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_DISPLAY_COLOR,
            size: 40 + 16 * count,
            seqno: 0,
        },
        display: 0,
        transaction_id: 1,
        stage,
        entry_count: count,
        first_entry: 0,
        part_entries: count,
    }
    .as_bytes()
    .to_vec();
    for [x, y, z] in entries {
        bytes.extend_from_slice(
            RgfxColorEntry {
                x: x.to_bits(),
                y: y.to_bits(),
                z: z.to_bits(),
                w: 0,
            }
            .as_bytes(),
        );
    }
    bytes
}

/// A fade's last steps, each a transaction that sets only the pipe's gamma table after its matrix
/// (`DISPLAY_COLOR` and a kept present, as the kext sends a colour-only transaction): the window's
/// next draw after each kept present puts the display through that step's table, and the last
/// step's table, with no present after it, is what every later draw shows, as the display holds
/// the black a fade ends on
#[test]
fn a_kept_present_s_table_reaches_the_next_drawn_frame() {
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
    use reims_vgpu_vulkan::core::testkit::objects::kind;
    const FRAGMENT_BUFFER: &str = "setFragmentBuffer:offset:atIndex:";
    /// `displayPipeColorFragment`'s buffer of the post-gamma table.
    const POST_TABLE: u64 = 3;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let shown = Arc::new(Shown::default());
    *shown.scanout.lock() = Some(Scanout {
        width: 64,
        height: 32,
        stride: 256,
        offset: RGFX_ALLOCATIONS_OFFSET,
    });
    let draw = sink::ScanoutDraw::new(
        Arc::clone(&platform),
        &device.control.region,
        &shown,
        &device.control.presented[0],
    )
    .unwrap();
    let drawable = platform.texture_descriptor(&TextureDesc {
        pixel_format: 80,
        width: 64,
        height: 32,
        usage: 4,
        ..TextureDesc::default()
    });
    let drawable = platform
        .metal_device(None)
        .unwrap()
        .new_texture(&drawable)
        .unwrap();
    let made: Arc<Mutex<Vec<<FakePlatform as Platform>::Buffer>>> = Arc::default();
    for _ in 0..64 {
        let made = Arc::clone(&made);
        platform
            .world()
            .on_new::<kind::Buffer>(move |b| made.lock().push(b.clone_ref()));
    }
    let rect = reims_vgpu_window::PixelRect {
        x: 0,
        y: 0,
        width: 64,
        height: 32,
    };
    // The post-gamma table the window's next draw binds, as its floats.
    let drawn_table = || -> Vec<f32> {
        let log = platform.call_log();
        let mark = log.mark();
        let _drawn = draw.encode(&drawable, rect, None, None).expect("a draw");
        let bound = log
            .since(mark)
            .into_iter()
            .filter(|c| c.sel == FRAGMENT_BUFFER && c.args[2].as_u64() == Some(POST_TABLE))
            .map(|c| c.args[0].as_obj().unwrap())
            .next_back()
            .expect("a draw through the colour");
        let made = made.lock();
        let buffer = made.iter().find(|b| b.id() == bound).expect("the table");
        let length = usize::try_from(buffer.length()).unwrap();
        let contents: *const u8 = buffer.contents().as_ptr();
        // SAFETY: the fake buffer's contents are `length` bytes it holds while it lives.
        let bytes = unsafe { std::slice::from_raw_parts(contents, length) };
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect()
    };

    for step in [0.75f32, 0.5, 0.25, 0.0] {
        guest.send(
            &device,
            display_color_entries(RGFX_COLOR_POST_GAMMA, &[[0.0; 3], [step; 3]]),
        );
        let keep = RgfxPresentSurface {
            header: RgfxMsgHeader::of(RGFX_CMD_PRESENT_SURFACE, 32, 0),
            display: 0,
            iosurface_id: 0,
            transaction_id: 1,
            flags: RGFX_PRESENT_KEEP,
        };
        assert_eq!(
            answered(&device, &mut guest, keep.as_bytes().to_vec()),
            RGFX_STATUS_OK
        );
        assert_eq!(
            drawn_table(),
            [0.0, 0.0, 0.0, 0.0, step, step, step, 0.0],
            "the draw after step {step}"
        );
    }
    // Nothing presented after the last step: the window's later draws still show it.
    for _ in 0..2 {
        assert_eq!(drawn_table(), [0.0; 8], "a later draw");
    }
}

/// A `LIBRARY_CREATE` of library `obj_id`, whose bytes the fake platform takes as a library.
fn library_create(obj_id: u64) -> Vec<u8> {
    keyed_library_create(obj_id, &[1, 2, 3, 4], None)
}

/// A `LIBRARY_CREATE` of library `obj_id` from `bytes`, with `key` where there is one.
fn keyed_library_create(obj_id: u64, bytes: &[u8], key: Option<[u8; 32]>) -> Vec<u8> {
    let mut message = RgfxLibraryCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_LIBRARY_CREATE, 0, 0),
        obj_id,
        byte_length: bytes.len() as u64,
        flags: if key.is_some() {
            RGFX_LIBRARY_FLAG_KEYED
        } else {
            0
        },
        reserved_24: 0,
        key: key.unwrap_or_default(),
    }
    .as_bytes()
    .to_vec();
    message.extend_from_slice(bytes);
    message.resize(message.len().next_multiple_of(8), 0);
    message
}

/// A `LIBRARY_LOOKUP` of library `obj_id` by `key`, for `size` bytes.
fn library_lookup(obj_id: u64, size: usize, key: [u8; 32]) -> Vec<u8> {
    RgfxLibraryLookup {
        header: RgfxMsgHeader::of(RGFX_CMD_LIBRARY_LOOKUP, 0, 0),
        obj_id,
        slice_size: size as u64,
        key,
    }
    .as_bytes()
    .to_vec()
}

/// A `.metallib` of two functions whose `HASH` tags are their bitcode's, and its key.
fn keyed_metallib() -> (Vec<u8>, [u8; 32]) {
    let bitcode = b"vertex-bitcode fragment-bitcode";
    let bytes = decode::test_metallib(
        bitcode,
        &[
            (0, 15, decode::test_sha(&bitcode[..15])),
            (15, 16, decode::test_sha(&bitcode[15..])),
        ],
    );
    let key = decode::test_key(&bytes).expect("the test library's key");
    (bytes, key)
}

/// Makes library `obj_id` as the guest's bundle does: its create, then the wait for its
/// `COMPLETE`, which must be OK.
fn make_library(device: &GraphicsDevice<FakePlatform>, guest: &mut Guest, obj_id: u64) {
    assert_eq!(
        answered(device, guest, library_create(obj_id)),
        RGFX_STATUS_OK
    );
}

/// A `RENDER_PIPELINE_CREATE` of pipeline `obj_id` from functions `vmain` and `fmain` of library
/// `library`, colour attachment 0 BGRA8Unorm.
fn render_pipeline_create(obj_id: u64, library: u64) -> Vec<u8> {
    render_pipeline_of(obj_id, [(library, "vmain"), (library, "fmain")], |_| {})
}

/// [`render_pipeline_create`]'s, from the vertex and the fragment function each of a library by its
/// name, as `change` leaves its message.
fn render_pipeline_of(
    obj_id: u64,
    [vertex, fragment]: [(u64, &str); 2],
    change: impl FnOnce(&mut RgfxRenderPipelineCreate),
) -> Vec<u8> {
    let head = size_of::<RgfxRenderPipelineCreate>() as u32;
    let ((vertex_library, vertex), (fragment_library, fragment)) = (vertex, fragment);
    let mut colors = [RgfxColorAttachmentDesc::default(); 8];
    colors[0].pixel_format = 80;
    colors[0].write_mask = 0xf;
    let mut m = RgfxRenderPipelineCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_RENDER_PIPELINE_CREATE, 0, 0),
        obj_id,
        vertex_library_obj_id: vertex_library,
        fragment_library_obj_id: fragment_library,
        vertex_name_offset: head,
        vertex_name_len: vertex.len() as u32,
        fragment_name_offset: head + vertex.len() as u32,
        fragment_name_len: fragment.len() as u32,
        raster_sample_count: 1,
        color_attachment_count: 1,
        colors,
        ..RgfxRenderPipelineCreate::default()
    };
    change(&mut m);
    let mut bytes = m.as_bytes().to_vec();
    bytes.extend_from_slice(vertex.as_bytes());
    bytes.extend_from_slice(fragment.as_bytes());
    bytes.resize(bytes.len().next_multiple_of(8), 0);
    bytes
}

/// A `COMPUTE_PIPELINE_CREATE` of pipeline `obj_id` from function `cmain` of library `library`.
fn compute_pipeline_create(obj_id: u64, library: u64) -> Vec<u8> {
    let head = size_of::<RgfxComputePipelineCreate>() as u32;
    let name = b"cmain".as_slice();
    let m = RgfxComputePipelineCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_COMPUTE_PIPELINE_CREATE, 0, 0),
        obj_id,
        function_library_obj_id: library,
        name_offset: head,
        name_len: name.len() as u32,
        ..RgfxComputePipelineCreate::default()
    };
    let mut bytes = m.as_bytes().to_vec();
    bytes.extend_from_slice(name);
    bytes.resize(bytes.len().next_multiple_of(8), 0);
    bytes
}

/// A `COMMAND_BUFFER` `cb_obj_id` on queue `queue_obj_id` whose one compute encoder sets compute
/// pipeline `pipeline`.
fn compute_command_buffer(queue_obj_id: u64, cb_obj_id: u64, pipeline: u64) -> Vec<u8> {
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RgfxOpSetPipelineState,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END, RgfxComputePassDesc, RgfxOpHeader,
    };
    let op = |tag: u16, body: &[u8]| {
        let mut bytes = RgfxOpHeader {
            tag,
            flags: 0,
            len: (8 + body.len()) as u32,
        }
        .as_bytes()
        .to_vec();
        bytes.extend_from_slice(body);
        bytes
    };
    let mut ops = op(
        RGFX_OP_ENCODER_BEGIN_COMPUTE,
        RgfxComputePassDesc::default().as_bytes(),
    );
    ops.extend(op(
        RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE,
        RgfxOpSetPipelineState {
            pipeline_obj_id: pipeline,
        }
        .as_bytes(),
    ));
    ops.extend(op(RGFX_OP_ENCODER_END, &[]));
    let mut bytes = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER, 0, 0),
        queue_obj_id,
        cb_obj_id,
        op_bytes: ops.len() as u64,
    }
    .as_bytes()
    .to_vec();
    bytes.extend(ops);
    bytes
}

/// The next event of ring 0's completion ring, which must be of `type`.
fn next_event(guest: &mut Guest, r#type: u32) -> Vec<u8> {
    let bytes = guest.event().expect("an event on ring 0");
    let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
    assert_eq!(header.r#type, r#type);
    bytes
}

/// Completes the platform's committed command buffers until `ring` has an event, [`PATIENCE`]
/// polls at most.
fn complete_until_event(platform: &FakePlatform, ring: &mut QueueRing) -> bool {
    eventually(|| {
        platform.world().complete_all(CompleteOn::Caller);
        ring.has_event()
    })
}

/// One process's pipeline compile holds nothing of another's: while context 1's render pipeline
/// compiles, context 2's queue is created and its command buffer runs and completes; context 1's
/// reflection comes once the compile ends
#[test]
fn another_context_s_command_buffer_is_not_held_by_a_slow_compile() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    device.control.pool.hold();
    guest.send(&device, render_pipeline_create(obj(1, 11), obj(1, 10)));
    let create = guest.seqno;

    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            2,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            0
        ),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(2, 1), 100));
    assert!(
        complete_until_event(&platform, &mut ring),
        "context 2's command buffer was held by context 1's compile"
    );
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!(done.cb_obj_id, 100);
    assert_eq!(done.status, RGFX_CB_OK);
    // The library and the queue; the pipeline is still compiling.
    assert_eq!(device.decoder_object_count(), 2);

    device.control.pool.release();
    let bytes = next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    let reflection = RgfxPipelineReflection::read_from_bytes(&bytes).unwrap();
    assert_eq!(reflection.header.seqno, create);
    assert_eq!(reflection.obj_id, obj(1, 11));
    assert_eq!(reflection.status, RGFX_PIPELINE_OK);
    assert_eq!(device.decoder_object_count(), 3);
}

/// The compile pool is told which finishes are compute pipelines', which a host short of memory
/// holds back, and which are render ones, which it does not
#[test]
fn a_finish_tells_the_pool_whether_its_pipeline_is_a_compute_one() {
    let (device, _platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    for create in [
        render_pipeline_create(obj(1, 11), obj(1, 10)),
        compute_pipeline_create(obj(1, 12), obj(1, 10)),
    ] {
        guest.send(&device, create);
        next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    }
    let mut finishes = Vec::new();
    assert!(eventually(|| {
        finishes = device.control.pool.finishes_taken();
        finishes.len() == 2
    }));
    finishes.sort_unstable();
    assert_eq!(finishes, [(obj(1, 11), false), (obj(1, 12), true)]);
}

/// A process that closes while a message of its waits for a pipeline's compile holds up no process
/// started after it: the new context's queue is created and its command buffer runs while the
/// close waits, and the close is answered once the compile ends
#[test]
fn a_new_context_s_queue_is_not_held_by_a_close_behind_a_slow_compile() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    let mut table = RgfxFunctionTableCreate::default();
    table.header.r#type = RGFX_CMD_FUNCTION_TABLE_CREATE;
    table.obj_id = obj(1, 12);
    table.pipeline_obj_id = obj(1, 11);
    table.function_count = 3;
    guest.send(&device, table.as_bytes().to_vec());
    guest.send(&device, context_close(1));
    let close = guest.seqno;

    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    let rings = (SUBMIT_OFF, COMPLETE_OFF);
    assert_eq!(
        create_queue(&device, &mut guest, 2, 1, rings, RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(2, 1), 100));
    assert!(
        complete_until_event(&platform, &mut ring),
        "context 2's command buffer was held by context 1's close"
    );
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));

    device.control.pool.release();
    // The pipeline's reflection and the table's state come before it.
    loop {
        let bytes = guest.event_unstored().expect("the close was answered");
        let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
        if header.seqno == close {
            assert_eq!(header.r#type, RGFX_EVT_COMPLETE);
            break;
        }
    }
}

/// A display command behind a pipeline create on ring 0 is answered while the pipeline compiles
#[test]
fn a_display_command_behind_a_slow_compile_is_answered() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    let create = guest.seqno;
    guest.send(
        &device,
        RgfxMsgHeader::of(RGFX_CMD_GET_DISPLAYS, 0, 0)
            .as_bytes()
            .to_vec(),
    );
    let displays = next_event(&mut guest, RGFX_EVT_DISPLAYS);
    let (header, _) = RgfxMsgHeader::read_from_prefix(&displays).unwrap();
    assert_eq!(header.seqno, guest.seqno);

    device.control.pool.release();
    let bytes = next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    let reflection = RgfxPipelineReflection::read_from_bytes(&bytes).unwrap();
    assert_eq!(reflection.header.seqno, create);
    assert_eq!(reflection.status, RGFX_PIPELINE_OK);
}

/// A command buffer that names a pipeline still compiling waits for it, then runs with it
#[test]
fn a_command_buffer_naming_a_pending_pipeline_waits_for_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            3,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            0
        ),
        RGFX_STATUS_OK
    );
    make_library(&device, &mut guest, obj(3, 10));
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(3, 11), obj(3, 10)));
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    ring.send(&device, compute_command_buffer(obj(3, 1), 100, obj(3, 11)));
    for _ in 0..100 {
        platform.world().complete_all(CompleteOn::Caller);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        !ring.has_event(),
        "the command buffer ran before the pipeline it names was made"
    );

    device.control.pool.release();
    assert!(
        complete_until_event(&platform, &mut ring),
        "the command buffer never ran"
    );
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!(done.cb_obj_id, 100);
    assert_eq!(done.status, RGFX_CB_OK);
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
}

/// A command buffer waiting for a pipeline's compile as its process ends finds no pipeline once
/// the close has cancelled the compile. Its queue ended at the close, so nobody is told: nothing
/// is logged at warn and nothing counted, as for one that comes after the close
#[test]
fn a_buffer_its_context_s_close_leaves_no_pipeline_fails_quietly() {
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RgfxOpSetPipelineState,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END, RGFX_OP_SUBMITTED, RgfxComputePassDesc,
    };

    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    let counted = || {
        ["decode-faulted", "command-buffers-failed-internal"].map(|kind| {
            (reims_vgpu_vulkan::answer::counts().into_iter())
                .find(|(code, _)| code == kind)
                .map_or(0, |(_, n)| n)
        })
    };
    let (device, platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let at = (SUBMIT_OFF, COMPLETE_OFF);
    let made = create_queue(&device, &mut guest, 3, 1, at, RING_DATA, 0);
    assert_eq!(made, RGFX_STATUS_OK);
    make_library(&device, &mut guest, obj(3, 10));
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(3, 11), obj(3, 10)));
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    let pass = RgfxComputePassDesc::default();
    let set = RgfxOpSetPipelineState {
        pipeline_obj_id: obj(3, 11),
    };
    let ops: [(u16, &[u8]); 4] = [
        (RGFX_OP_ENCODER_BEGIN_COMPUTE, pass.as_bytes()),
        (RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, set.as_bytes()),
        (RGFX_OP_ENCODER_END, &[]),
        (RGFX_OP_SUBMITTED, &[]),
    ];
    ring.send(&device, command_buffer_of(obj(3, 1), 100, &ops));
    submitted_then_scheduled(&mut ring, 100);

    let before = counted();
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Debug);
    guest.send(&device, context_close(3));
    let close = guest.seqno;
    // Answered once the buffer has finished, its stand-in on the GPU done.
    completing(
        &platform,
        |_| false,
        || loop {
            let bytes = guest.event_unstored().expect("the close was answered");
            let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
            if header.seqno == close {
                break;
            }
        },
    );
    // The buffer's lane says why it failed after its stand-in is committed, so maybe after that.
    lines.wait_for("faulted as its context closed");
    let lines = lines.end();
    device.control.pool.release();
    let holding = |text: &str| lines.iter().filter(|line| line.contains(text)).count();
    assert_eq!(holding("faulted as its context closed"), 1, "{lines:?}");
    assert_eq!(holding(") faulted: "), 0, "{lines:?}");
    assert_eq!(holding("tells the guest it failed"), 0, "{lines:?}");
    assert_eq!(counted(), before);
}

/// A command buffer that uses an IOSurface and waits for a pipeline's compile, its own or that of
/// a buffer before it on its queue, gets its `CB_SUBMITTED` and `CB_SCHEDULED` once the compile
/// has ended, so its process hands the surface over no sooner; one that uses no surface, one of
/// another queue and one of the process that draws the display get theirs as they are taken
#[test]
fn a_surface_s_buffer_behind_a_compile_is_answered_once_the_compile_ends() {
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, RgfxOpSetPipelineState,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END, RGFX_OP_SUBMITTED,
        RGFX_OP_SURFACE_ORDER, RgfxComputePassDesc,
    };

    const RING_DATA: u32 = 0x1_0000;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let mut rings: Vec<QueueRing> = [1, 2, 3]
        .map(|n| {
            let submit = RGFX_CONTEXT_ALLOCATIONS_OFFSET + n * 0x4_0000;
            let at = (submit, submit + 0x2_0000);
            let made = create_queue(&device, &mut guest, 3, n, at, RING_DATA, 0);
            assert_eq!(made, RGFX_STATUS_OK);
            QueueRing::new(&device, at.0, at.1, u64::from(RING_DATA))
        })
        .into();
    make_library(&device, &mut guest, obj(3, 10));
    let pass = RgfxComputePassDesc::default();
    // On queue `queue`, naming pipeline `pipeline` where it is not 0, over a surface where
    // `surface`.
    let buffer = |queue: u64, cb: u64, pipeline: u64, surface: bool| {
        let set = RgfxOpSetPipelineState {
            pipeline_obj_id: pipeline,
        };
        let mut ops: Vec<(u16, &[u8])> = Vec::new();
        if surface {
            ops.push((RGFX_OP_SURFACE_ORDER, &[]));
        }
        ops.push((RGFX_OP_ENCODER_BEGIN_COMPUTE, pass.as_bytes()));
        if pipeline != 0 {
            ops.push((RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE, set.as_bytes()));
        }
        ops.push((RGFX_OP_ENCODER_END, &[]));
        ops.push((RGFX_OP_SUBMITTED, &[]));
        command_buffer_of(obj(3, queue), cb, &ops)
    };
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(3, 11), obj(3, 10)));
    // Queue 1: its own compile, no surface, then a surface behind that compile.
    rings[0].send(&device, buffer(1, 100, obj(3, 11), false));
    submitted_then_scheduled(&mut rings[0], 100);
    rings[0].send(&device, buffer(1, 101, 0, true));
    // Queue 2: a surface and its own compile. Queue 3: a surface behind no compile.
    rings[1].send(&device, buffer(2, 200, obj(3, 11), true));
    rings[2].send(&device, buffer(3, 300, 0, true));
    submitted_then_scheduled(&mut rings[2], 300);
    std::thread::sleep(Duration::from_millis(100));
    for ring in &mut rings[..2] {
        assert!(
            !ring.has_event() && ring.scheduled.iter().all(|&(_, cb)| cb == 100),
            "a surface's buffer was answered while the compile it waits for ran"
        );
    }
    device.control.pool.release();
    submitted_then_scheduled(&mut rings[0], 101);
    submitted_then_scheduled(&mut rings[1], 200);
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);

    // The process draws the display from here on.
    device.control.pool.favour(3);
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(3, 12), obj(3, 10)));
    rings[1].send(&device, buffer(2, 201, obj(3, 12), true));
    submitted_then_scheduled(&mut rings[1], 201);
    device.control.pool.release();
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
}

/// An `OBJECT_DESTROY` of a pipeline still compiling keeps its place in ring order: the pipeline
/// is not stored when its compile ends, and its create is still answered
#[test]
fn a_destroy_of_a_pending_pipeline_cancels_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    guest.send(&device, object_destroy(obj(1, 11)));
    // The destroy is carried out before a lookup of its context's after it is answered.
    carried_out_of(&device, &mut guest, 1);
    device.control.pool.release();
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    assert_eq!(device.decoder_object_count(), 1);
}

/// What the guest did with its pipeline states is kept for a lost device's report: each create, by
/// its id with its description, and each destroy, of a state still compiling and of one stored
#[test]
fn the_guest_s_pipeline_creates_and_destroys_are_kept_for_a_loss() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    assert!(
        eventually(|| device.decoder_object_count() == 2),
        "never stored"
    );
    guest.send(&device, object_destroy(obj(1, 11)));
    carried_out_of(&device, &mut guest, 1);
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(1, 12), obj(1, 10)));
    guest.send(&device, object_destroy(obj(1, 12)));
    // An object of another kind is none of it.
    guest.send(&device, object_destroy(obj(1, 10)));
    carried_out_of(&device, &mut guest, 1);
    let now = super::makes::now();
    let lines = device.control.decoder().makes().lines(&[obj(1, 11)], now);
    device.control.pool.release();
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    let said: Vec<(&str, u64, &str)> = (lines.iter())
        .map(|line| {
            let (head, rest) = line.split_once(": pipeline state 0x").expect("a state's");
            let (id, rest) = rest.split_once(" of context 1 ").expect("its context");
            let id = u64::from_str_radix(id, 16).expect("its id");
            (head, id, rest.split_once(' ').expect("what was done").0)
        })
        .collect();
    let near = "near the last completion";
    assert_eq!(
        said,
        [
            ("set and not complete", obj(1, 11), "created"),
            (near, obj(1, 11), "created"),
            (near, obj(1, 11), "destroyed"),
            (near, obj(1, 12), "created"),
            (near, obj(1, 12), "destroyed"),
        ]
    );
    assert!(lines[0].contains(", new: compute"), "{}", lines[0]);
}

/// A heap texture size query on ring 0 is answered on the control completion ring, at its seqno,
/// with the platform's size and alignment for the shape, and makes no object
#[test]
fn a_heap_texture_size_query_is_answered_on_ring_0() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let query = RgfxHeapTextureSizeAndAlign {
        header: RgfxMsgHeader::of(RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN, 0, 0),
        obj_id: obj(1, 3),
        desc: RgfxTextureDescriptor {
            pixel_format: 80,
            texture_type: 2,
            width: 256,
            height: 128,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            ..RgfxTextureDescriptor::default()
        },
    };
    guest.send(&device, query.as_bytes().to_vec());
    let bytes = guest.event().expect("a SIZE_AND_ALIGN");
    let answer = RgfxSizeAndAlign::read_from_bytes(&bytes).unwrap();
    assert_eq!(answer.header.r#type, RGFX_EVT_SIZE_AND_ALIGN);
    assert_eq!(answer.header.seqno, guest.seqno);
    // The fake's size: 4 bytes a texel, at its 16 KiB alignment.
    assert_eq!(
        (answer.status, answer.size, answer.align),
        (RGFX_STATUS_OK, 0x2_0000, 0x4000)
    );
    assert_eq!(
        platform
            .call_log()
            .calls_to("heapTextureSizeAndAlignWithDescriptor:")
            .len(),
        1
    );
    assert_eq!(device.decoder_object_count(), 0);
}

/// A sampler create on ring 0 is answered on the control completion ring, at its seqno, with
/// the sampler's `gpuResourceID`: the platform's, which a command buffer naming the sampler finds
#[test]
fn a_sampler_create_is_answered_on_ring_0() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let create = RgfxSamplerCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_SAMPLER_CREATE, 0, 0),
        obj_id: obj(1, 4),
        max_anisotropy: 1,
        flags: 0b101,
        lod_max_clamp_bits: f32::MAX.to_bits(),
        ..RgfxSamplerCreate::default()
    };
    guest.send(&device, create.as_bytes().to_vec());
    let bytes = guest.event().expect("a SAMPLER_STATE");
    let answer = RgfxSamplerState::read_from_bytes(&bytes).unwrap();
    assert_eq!(answer.header.r#type, RGFX_EVT_SAMPLER_STATE);
    assert_eq!(answer.header.seqno, guest.seqno);
    assert_eq!(answer.status, RGFX_STATUS_OK);
    assert_ne!(answer.gpu_resource_id, 0);
    assert_eq!(
        platform
            .call_log()
            .calls_to("newSamplerStateWithDescriptor:")
            .len(),
        1
    );
    assert_eq!(device.decoder_object_count(), 1);
}

/// A `SAMPLER_CREATE` of `obj_id`, from a whole descriptor.
fn sampler_create(obj_id: u64) -> Vec<u8> {
    RgfxSamplerCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_SAMPLER_CREATE, 0, 0),
        obj_id,
        max_anisotropy: 1,
        flags: 0b101,
        lod_max_clamp_bits: f32::MAX.to_bits(),
        ..RgfxSamplerCreate::default()
    }
    .as_bytes()
    .to_vec()
}

/// Sends a sampler create of `obj_id` on ring 0 and takes its `SAMPLER_STATE`: its status.
fn sampler_answered(device: &GraphicsDevice<FakePlatform>, guest: &mut Guest, obj_id: u64) -> u32 {
    guest.send(device, sampler_create(obj_id));
    let bytes = guest.event().expect("a SAMPLER_STATE");
    let answer = RgfxSamplerState::read_from_bytes(&bytes).unwrap();
    assert_eq!(answer.header.r#type, RGFX_EVT_SAMPLER_STATE);
    assert_eq!(answer.header.seqno, guest.seqno);
    answer.status
}

/// A command buffer whose compute pass binds the sampler `sampler` at index 0.
fn sampler_command_buffer(queue_obj_id: u64, cb_obj_id: u64, sampler: u64) -> Vec<u8> {
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_SET_SAMPLER_STATES, RgfxOpBindRange, RgfxSamplerBinding,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END, RgfxComputePassDesc, RgfxOpHeader,
    };
    let op = |tag: u16, body: &[u8]| {
        let mut bytes = RgfxOpHeader {
            tag,
            flags: 0,
            len: (8 + body.len()) as u32,
        }
        .as_bytes()
        .to_vec();
        bytes.extend_from_slice(body);
        bytes
    };
    let mut ops = op(
        RGFX_OP_ENCODER_BEGIN_COMPUTE,
        RgfxComputePassDesc::default().as_bytes(),
    );
    let mut bind = RgfxOpBindRange {
        location: 0,
        length: 1,
    }
    .as_bytes()
    .to_vec();
    bind.extend_from_slice(
        RgfxSamplerBinding {
            sampler_obj_id: sampler,
        }
        .as_bytes(),
    );
    ops.extend(op(RGFX_OP_COMPUTE_SET_SAMPLER_STATES, &bind));
    ops.extend(op(RGFX_OP_ENCODER_END, &[]));
    let mut bytes = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER, 0, 0),
        queue_obj_id,
        cb_obj_id,
        op_bytes: ops.len() as u64,
    }
    .as_bytes()
    .to_vec();
    bytes.extend(ops);
    bytes
}

/// A gate the first command buffer to walk stops at, after its first op, until the test opens it:
/// a walk in flight, which holds nothing device-wide.
/// Whether a walk took the gate, stopped at it, and whether it is open; and their moves.
type GateState = Arc<(
    reims_vgpu_vulkan::core::sync::Mutex<(bool, bool, bool)>,
    reims_vgpu_vulkan::core::sync::Condvar,
)>;

/// Sends every command buffer of `device` that is not walked in its turn to its queue's lane, as a
/// long one goes there (`GraphicsControl::carry_out`): none is walked on its queue's service
/// thread for its length, alone on its ring or not.
fn walk_on_lanes(device: &GraphicsDevice<FakePlatform>) {
    device.control.inline_walk_max.store(0, Ordering::Relaxed);
    device
        .control
        .inline_walk_alone_max
        .store(0, Ordering::Relaxed);
}

struct WalkGate {
    state: GateState,
    /// The ops walked past the gate once a walk took it: other walks' while it is shut.
    passed: Arc<AtomicU32>,
    /// The name of the thread whose walk took the gate, once one did.
    taken_on: Arc<super::Mutex<Option<String>>>,
}

impl WalkGate {
    /// The gate, set on `device`'s decoder: the first walk to reach it stops there. A walk held
    /// at it stands for a long one, so every buffer goes to its queue's lane, as a long one does
    /// (`GraphicsControl::carry_out`).
    fn on(device: &GraphicsDevice<FakePlatform>) -> WalkGate {
        walk_on_lanes(device);
        WalkGate::in_place(device)
    }

    /// The gate, set on `device`'s decoder with each buffer carried out where it would be: a
    /// short buffer whose commit would wait for nothing stops there on its queue's service thread.
    fn in_place(device: &GraphicsDevice<FakePlatform>) -> WalkGate {
        let state = Arc::new((
            reims_vgpu_vulkan::core::sync::Mutex::new((false, false, false)),
            reims_vgpu_vulkan::core::sync::Condvar::new(),
        ));
        let passed = Arc::new(AtomicU32::new(0));
        let taken_on = Arc::new(super::Mutex::new(None));
        let (hook, past, on) = (
            Arc::clone(&state),
            Arc::clone(&passed),
            Arc::clone(&taken_on),
        );
        device
            .control
            .decoder()
            .set_walk_hook(Some(Arc::new(move |index: usize| {
                let (lock, moved) = &*hook;
                let mut s = lock.lock();
                // (taken by a walk, the walk stopped at it, open)
                if s.0 {
                    past.fetch_add(1, Ordering::SeqCst);
                    return;
                }
                if index != 0 {
                    return;
                }
                *on.lock() = std::thread::current().name().map(str::to_owned);
                s.0 = true;
                s.1 = true;
                moved.notify_all();
                while !s.2 {
                    moved.wait(&mut s);
                }
            })));
        WalkGate {
            state,
            passed,
            taken_on,
        }
    }

    /// The name of the thread whose walk took the gate, once one did.
    fn taken_on(&self) -> Option<String> {
        self.taken_on.lock().clone()
    }

    /// Waits, [`PATIENCE`] polls at most, for `n` ops to be walked past the gate once a walk took it;
    /// whether they were.
    fn passed(&self, n: u32) -> bool {
        eventually(|| self.passed.load(Ordering::SeqCst) >= n)
    }

    /// Waits, [`PATIENCE`] polls at most, for a walk to stop at the gate; whether one did.
    fn reached(&self) -> bool {
        let (lock, moved) = &*self.state;
        let mut s = lock.lock();
        for _ in 0..PATIENCE {
            if s.1 {
                return true;
            }
            moved.wait_for(&mut s, Duration::from_millis(1));
        }
        s.1
    }

    /// Lets the walk stopped at the gate go on.
    fn open(&self) {
        let (lock, moved) = &*self.state;
        lock.lock().2 = true;
        moved.notify_all();
    }
}

/// Queue `n` of `context` created as [`create_queue`] does, its `QUEUE_CREATE` carrying the flags
/// tail with `flags`, as the kext sends it with a flag set. Its status.
fn create_queue_flagged(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    (context, n): (u32, u64),
    rings: (u64, u64),
    data: u32,
    flags: u32,
) -> u32 {
    let span = u64::from(RGFX_RING_HEADER_SIZE + data);
    guest.send(device, block_grant(context, rings.0, span));
    guest.send(device, block_grant(context, rings.1, span));
    let mut create = queue_create(context, n, rings.0, rings.1, data, 0);
    let tail = RgfxQueueCreateFlags {
        flags,
        max_command_buffer_count: 0,
    };
    create.extend_from_slice(tail.as_bytes());
    answered(device, guest, create)
}

/// Where the kext took `UNSHARED_QUEUES`, a `QUEUE_CREATE` flagged `RGFX_QUEUE_UNSHARED` is made
/// as one with no flag is. Where it did not take the feature, a flagged create is refused and the
/// platform makes no queue for it.
#[test]
fn a_queue_the_kext_asks_unshared_is_made_as_any_other() {
    const RING_DATA: u32 = 0x1_0000;
    let rings = |n: u64| {
        let at = RGFX_CONTEXT_ALLOCATIONS_OFFSET + n * 0x4_0000;
        (at, at + 0x2_0000)
    };
    let raised = Arc::new(AtomicU32::new(0));
    // Whether the platform made `count` of the guest's queues, and no more: each queue's handle is
    // made on its service thread, after its create is answered.
    let made_queues = |platform: &FakePlatform, count: usize| {
        let made = || platform.call_log().count(COUNTED_QUEUE);
        eventually(|| made() >= count) && made() == count
    };

    let (device, platform) = headless_on(&raised);
    let unshared = RGFX_FEATURE_UNSHARED_QUEUES;
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), unshared);
    assert_eq!(
        device.mmio_read(RGFX_REG_DRIVER_FEATURES_LO.into()),
        unshared
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let flagged = |guest: &mut Guest, n: u64, flags: u32| {
        create_queue_flagged(&device, guest, (1, n), rings(n), RING_DATA, flags)
    };
    assert_eq!(flagged(&mut guest, 1, RGFX_QUEUE_UNSHARED), RGFX_STATUS_OK);
    assert!(made_queues(&platform, 1));
    let made = create_queue(&device, &mut guest, 1, 2, rings(2), RING_DATA, 0);
    assert_eq!(made, RGFX_STATUS_OK);
    assert!(made_queues(&platform, 2));
    assert_eq!(flagged(&mut guest, 3, 0), RGFX_STATUS_OK);
    assert!(made_queues(&platform, 3));

    // A kext that did not take the feature.
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let refused = create_queue_flagged(
        &device,
        &mut guest,
        (1, 1),
        rings(1),
        RING_DATA,
        RGFX_QUEUE_UNSHARED,
    );
    assert_eq!(refused, RGFX_STATUS_INVALID_ARGUMENT);
    let made = create_queue(&device, &mut guest, 1, 2, rings(2), RING_DATA, 0);
    assert_eq!(made, RGFX_STATUS_OK);
    assert!(made_queues(&platform, 1));
}

/// Ring 0 is carried out while a command buffer's walk is in flight on a queue: a sampler create
/// is answered, and a destroy of the sampler the walk names is carried out, with the walk stopped
/// at its gate. The walk names the sampler as it was at the buffer's begin, as one carried out
/// whole before the destroy would, and completes; the sampler is gone after it.
#[test]
fn ring_0_is_carried_out_while_a_walk_is_in_flight() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    let gate = WalkGate::on(&device);
    ring.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
    assert!(gate.reached(), "the walk did not start");
    // With the walk stopped: a create answered, and the walked sampler's destroy carried out
    // (a lookup of its context's is answered once it is).
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 5)),
        RGFX_STATUS_OK
    );
    guest.send(&device, object_destroy(obj(1, 4)));
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(
        device.decoder_object_count(),
        2,
        "the queue and the new sampler"
    );
    gate.open();
    assert!(complete_until_event(&platform, &mut ring), "no completion");
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));
    // A buffer begun after the destroy does not find it.
    ring.send(&device, sampler_command_buffer(obj(1, 1), 101, obj(1, 4)));
    assert!(complete_until_event(&platform, &mut ring), "no completion");
    let failed = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!(failed.cb_obj_id, 101);
    assert_ne!(failed.status, RGFX_CB_OK);
}

/// A close of a context whose command buffer's walk is in flight ends its queues, drops its
/// objects, and is answered once the buffer's completion handler has run: the walk, which goes on
/// naming the objects, commits after the close, on a queue that posts nothing more
#[test]
fn a_close_during_a_walk_is_answered_after_the_buffer() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(&device, &mut guest, 2, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(2, 4)),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    let gate = WalkGate::on(&device);
    ring.send(&device, sampler_command_buffer(obj(2, 1), 100, obj(2, 4)));
    assert!(gate.reached(), "the walk did not start");
    guest.send(&device, context_close(2));
    let close = guest.seqno;
    let held = platform.world().committed().len();
    gate.open();
    // The fake logs a commit before it holds the buffer as committed: wait for the buffer itself.
    committed(&platform, held + 1);
    // The buffer's completion is its ended queue's, which posts nothing more; the close is
    // answered once its completion handler has run.
    assert_eq!(
        platform.world().complete_all(CompleteOn::Caller),
        held + 1,
        "the walked buffer completes"
    );
    let bytes = guest.event().expect("the close's COMPLETE");
    let complete = RgfxComplete::read_from_bytes(&bytes).unwrap();
    assert_eq!(
        (complete.header.seqno, complete.status),
        (close, RGFX_STATUS_OK)
    );
    assert_eq!(device.decoder_object_count(), 0, "the close dropped them");
}

/// A close of a context whose command buffer's walk is in flight holds up nothing on ring 0:
/// the close is carried out at once (its objects leave the table, the walk keeps naming them),
/// and the ring-0 message after it is answered while the walk is still stopped.
#[test]
fn a_close_during_a_walk_holds_up_nothing_on_ring_0() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(&device, &mut guest, 2, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(2, 4)),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    let gate = WalkGate::on(&device);
    ring.send(&device, sampler_command_buffer(obj(2, 1), 100, obj(2, 4)));
    assert!(gate.reached(), "the walk did not start");
    guest.send(&device, context_close(2));
    // Another context's create after the close, answered with the walk still stopped. It is on
    // that context's lane, which may be done with it before the closed one's is.
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(3, 4)),
        RGFX_STATUS_OK
    );
    assert!(
        eventually(|| device.decoder_object_count() == 1),
        "the close was not carried out: only context 3's sampler is left"
    );
    let held = platform.world().committed().len();
    gate.open();
    // The fake logs a commit before it holds the buffer as committed: wait for the buffer itself.
    committed(&platform, held + 1);
    assert_eq!(
        platform.world().complete_all(CompleteOn::Caller),
        held + 1,
        "the walked buffer completes"
    );
    let bytes = guest.event().expect("the close's COMPLETE");
    let complete = RgfxComplete::read_from_bytes(&bytes).unwrap();
    assert_eq!(complete.status, RGFX_STATUS_OK);
}

/// A reset while a command buffer's walk is in flight comes after the walk, as one under a lock
/// over the decoder would: the device's reset ends the walk's queue at once, but returns only
/// once the walk has ended (the host's settle waits for the walks begun before it), and the
/// decoder's reset waits for the walk too, which names its objects and commits, and then drops
/// every object, none outliving it. Nothing of the buffer reaches the guest after the reset.
#[test]
fn a_reset_during_a_walk_comes_after_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    let gate = WalkGate::on(&device);
    ring.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
    assert!(gate.reached(), "the walk did not start");
    let commits = platform.call_log().count("commit");
    let held = platform.world().committed().len();
    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let reset = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || resetter.reset())
        .unwrap();
    // The host's settle and the decoder's reset, on the control thread, wait for the walk.
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        !reset.is_finished(),
        "the reset returned before the walk ended"
    );
    assert_eq!(
        device.decoder_object_count(),
        2,
        "the reset dropped the walk's objects before the walk ended"
    );
    gate.open();
    reset.join().unwrap();
    assert!(
        platform.call_log().count("commit") > commits,
        "the walk was not committed before the reset returned"
    );
    eventually(|| device.decoder_object_count() == 0);
    assert_eq!(device.decoder_object_count(), 0, "the reset left objects");
    // The fake logs a commit before it holds the buffer as committed: wait for the buffer itself,
    // so that its completion runs before the ring is read.
    committed(&platform, held + 1);
    assert_eq!(
        platform.world().complete_all(CompleteOn::Caller),
        held + 1,
        "the walked buffer completes"
    );
    assert!(!ring.has_event(), "the buffer posted after the reset");
}

/// A command buffer on one queue is carried out while another queue's walk is in flight: it names
/// a sampler made meanwhile, which it finds, and completes first
#[test]
fn a_queue_s_buffer_runs_beside_another_queue_s_walk() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const RING_DATA: u32 = 0x1_0000;
    let rings = [
        (
            RGFX_CONTEXT_ALLOCATIONS_OFFSET,
            RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000,
        ),
        (
            RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4_0000,
            RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x6_0000,
        ),
    ];
    for (n, &(submit, complete)) in rings.iter().enumerate() {
        assert_eq!(
            create_queue(
                &device,
                &mut guest,
                1,
                n as u64 + 1,
                (submit, complete),
                RING_DATA,
                0
            ),
            RGFX_STATUS_OK
        );
    }
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK
    );
    let mut first = QueueRing::new(&device, rings[0].0, rings[0].1, u64::from(RING_DATA));
    let mut second = QueueRing::new(&device, rings[1].0, rings[1].1, u64::from(RING_DATA));
    let gate = WalkGate::on(&device);
    first.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
    assert!(gate.reached(), "the walk did not start");
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 5)),
        RGFX_STATUS_OK
    );
    second.send(&device, sampler_command_buffer(obj(1, 2), 200, obj(1, 5)));
    assert!(
        complete_until_event(&platform, &mut second),
        "no completion beside the walk"
    );
    let done = RgfxCbComplete::read_from_bytes(&second.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (200, RGFX_CB_OK));
    assert!(!first.has_event(), "the stopped walk completed");
    gate.open();
    assert!(complete_until_event(&platform, &mut first), "no completion");
    let done = RgfxCbComplete::read_from_bytes(&first.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));
}

/// `message`, a command buffer, with a `SUBMITTED` op after its ops: it asks for its
/// `CB_SUBMITTED`, as `commitAndWaitUntilSubmitted` commits it.
fn with_ask(mut message: Vec<u8>) -> Vec<u8> {
    use reims_vgpu_graphics::ops::{RGFX_OP_SUBMITTED, RgfxOpHeader};

    let submitted = RgfxOpHeader {
        tag: RGFX_OP_SUBMITTED,
        flags: 0,
        len: 8,
    };
    message.extend_from_slice(submitted.as_bytes());
    let field =
        RGFX_COMMAND_BUFFER_OPS_OFFSET as usize - 8..RGFX_COMMAND_BUFFER_OPS_OFFSET as usize;
    let ops = u64::from_le_bytes(message[field.clone()].try_into().unwrap()) + 8;
    message[field].copy_from_slice(&ops.to_le_bytes());
    message
}

/// A device with process 1's queues 1 and 2 and process 2's queue 1 made, their handles among
/// them, their rings in that order, each process's shared event 20, library 10 and render
/// pipeline 11, and process 1's sampler 4.
fn two_processes(
    raised: &Arc<AtomicU32>,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    Guest,
    [QueueRing; 3],
) {
    two_processes_taking(raised, 0)
}

/// [`two_processes`], the guest's driver having taken the feature bits `taken` of those the
/// device offers.
fn two_processes_taking(
    raised: &Arc<AtomicU32>,
    taken: u64,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    Guest,
    [QueueRing; 3],
) {
    const RING_DATA: u32 = 0x1_0000;
    let rings = |n: u64| {
        let at = RGFX_CONTEXT_ALLOCATIONS_OFFSET + n * 0x4_0000;
        (at, at + 0x2_0000)
    };
    let (device, platform) = headless_on(raised);
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), taken as u32);
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (taken >> 32) as u32);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    for (at, (context, n)) in [(1, 1), (1, 2), (2, 1)].into_iter().enumerate() {
        let made = create_queue(
            &device,
            &mut guest,
            context,
            n,
            rings(at as u64),
            RING_DATA,
            0,
        );
        assert_eq!(made, RGFX_STATUS_OK);
    }
    for context in [1, 2] {
        guest.send(&device, shared_event_create(obj(context, 20), 0));
        make_library(&device, &mut guest, obj(context, 10));
        guest.send(
            &device,
            render_pipeline_create(obj(context, 11), obj(context, 10)),
        );
        expect_reflection(&mut guest, obj(context, 11), RGFX_PIPELINE_OK);
    }
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK
    );
    let ring = |at: u64| {
        let (submit, complete) = rings(at);
        QueueRing::new(&device, submit, complete, u64::from(RING_DATA))
    };
    let queues = [ring(0), ring(1), ring(2)];
    for at in 0..3 {
        handle_made(&device, rings(at).0);
    }
    (device, platform, guest, queues)
}

/// Holds the next draw the platform is sent, a walk's, as a driver's cold pipeline make holds
/// a draw: the hold, once a walk reached it.
fn hold_next_draw(platform: &FakePlatform) -> HeldCall {
    let draw = HeldCall::new();
    platform.faults().at(
        "MTLRenderCommandEncoder",
        "drawPrimitives:vertexStart:vertexCount:",
        0,
        Fault::Hold(draw.clone()),
    );
    draw
}

/// The `(type, object, value)` of `ring`'s next `n` events but `CB_SCHEDULED`, completing the
/// platform's committed buffers meanwhile: a `CB_COMPLETE`'s buffer and status, an
/// `EVENT_SIGNALLED`'s event and value, a `CB_SUBMITTED`'s buffer.
fn ring_events(platform: &FakePlatform, ring: &mut QueueRing, n: usize) -> Vec<(u32, u64, u64)> {
    let mut got = Vec::new();
    while got.len() < n {
        assert!(
            complete_until_event(platform, ring),
            "no event, after {got:?}"
        );
        let bytes = ring.event().unwrap();
        let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
        got.push(match header.r#type {
            RGFX_EVT_CB_COMPLETE => {
                let done = RgfxCbComplete::read_from_bytes(&bytes).unwrap();
                (header.r#type, done.cb_obj_id, u64::from(done.status))
            }
            RGFX_EVT_EVENT_SIGNALLED => {
                let signalled = RgfxEventSignalled::read_from_bytes(&bytes).unwrap();
                (header.r#type, signalled.obj_id, signalled.value)
            }
            RGFX_EVT_CB_SUBMITTED => {
                let posted = RgfxCbSubmitted::read_from_bytes(&bytes).unwrap();
                (header.r#type, posted.cb_obj_id, 0)
            }
            other => panic!("event {other:#x} on a queue's completion ring"),
        });
    }
    got
}

/// A `SHARED_EVENT_NAME` or `SHARED_EVENT_IMPORT` as the kext builds it.
fn shared_event_share(r#type: u32, obj_id: u64, name: u64, listen_queue_obj_id: u64) -> Vec<u8> {
    RgfxSharedEventName {
        header: RgfxMsgHeader::of(r#type, size_of::<RgfxSharedEventName>(), 0),
        obj_id,
        name,
        listen_queue_obj_id,
    }
    .as_bytes()
    .to_vec()
}

/// A shared event one process names and another makes one of its own from is one event across
/// them, as a Mac's is: the import is answered the event's value; a command buffer's signals in
/// the namer are posted to the importer's listen queue, for the importer's own id, as they reach
/// the namer's own ring; and the importer's CPU set is posted to the namer's listen queue. A name
/// of an event the process does not hold, and an import of a name the kext let go of, are refused
#[test]
fn a_named_shared_event_is_one_event_across_two_processes() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, [mut namer, mut namer_listen, mut importer]) =
        two_processes(&raised);
    // Process 1 names its event 20, the other holders' values going to its queue 2.
    let name = shared_event_share(RGFX_CMD_SHARED_EVENT_NAME, obj(1, 20), 7, obj(1, 2));
    assert_eq!(answered(&device, &mut guest, name), RGFX_STATUS_OK);
    let none = shared_event_share(RGFX_CMD_SHARED_EVENT_NAME, obj(1, 99), 8, obj(1, 2));
    assert_eq!(answered(&device, &mut guest, none), RGFX_STATUS_NOT_FOUND);
    // Process 2 makes its event 21 of the name, its values going to its queue 1.
    let import = shared_event_share(RGFX_CMD_SHARED_EVENT_IMPORT, obj(2, 21), 7, obj(2, 1));
    guest.send(&device, import);
    let value = RgfxSharedEventValue::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!(
        (value.header.r#type, value.header.seqno),
        (RGFX_EVT_SHARED_EVENT_VALUE, guest.seqno)
    );
    assert_eq!((value.status, value.value), (RGFX_STATUS_OK, 0));

    // Process 1's buffer signals 4 and 5.
    namer.send(
        &device,
        render_command_buffer(obj(1, 1), 100, obj(1, 11), obj(1, 20)),
    );
    assert_eq!(
        ring_events(&platform, &mut namer, 3),
        [
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 5),
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
        ]
    );
    assert_eq!(
        ring_events(&platform, &mut importer, 2),
        [
            (RGFX_EVT_EVENT_SIGNALLED, obj(2, 21), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(2, 21), 5),
        ]
    );
    // Process 2's CPU sets it to 9.
    let set = RgfxSharedEventSetValue {
        header: RgfxMsgHeader::of(
            RGFX_CMD_SHARED_EVENT_SET_VALUE,
            size_of::<RgfxSharedEventSetValue>(),
            0,
        ),
        obj_id: obj(2, 21),
        value: 9,
    };
    guest.send(&device, set.as_bytes().to_vec());
    assert_eq!(
        ring_events(&platform, &mut namer_listen, 1),
        [(RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 9)]
    );
    assert!(!namer.has_event() && !importer.has_event());

    // The kext lets go of the name: a later import finds none, and makes nothing.
    let unname = RgfxSharedEventUnname {
        header: RgfxMsgHeader::of(
            RGFX_CMD_SHARED_EVENT_UNNAME,
            size_of::<RgfxSharedEventUnname>(),
            0,
        ),
        reserved_10: 0,
        name: 7,
    };
    guest.send(&device, unname.as_bytes().to_vec());
    carried_out_of(&device, &mut guest, 0);
    let again = shared_event_share(RGFX_CMD_SHARED_EVENT_IMPORT, obj(2, 22), 7, obj(2, 1));
    guest.send(&device, again);
    let refused = RgfxSharedEventValue::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!((refused.status, refused.value), (RGFX_STATUS_NOT_FOUND, 0));
}

/// A command buffer whose walk is held inside the platform's draw, as a driver's cold pipeline
/// make holds one, holds up no other queue's: with the draw held, another process's ring-0
/// messages are carried out and its pipeline compiled, and its buffers are taken, begun, answered
/// their `CB_SUBMITTED`, committed and completed, one of them drawing too; so is a buffer on the
/// held process's other queue. The held buffer completes once its draw returns
#[test]
fn a_walk_held_in_a_draw_holds_up_no_other_queue() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, [mut held, mut beside, mut other]) = two_processes(&raised);
    let draw = hold_next_draw(&platform);
    held.send(
        &device,
        render_command_buffer(obj(1, 1), 100, obj(1, 11), obj(1, 20)),
    );
    assert!(
        draw.reached(Duration::from_secs(3)),
        "the walk did not reach its draw"
    );

    // Process 2, with the draw held: ring 0 carried out, a pipeline compiled.
    make_library(&device, &mut guest, obj(2, 30));
    guest.send(&device, render_pipeline_create(obj(2, 31), obj(2, 30)));
    expect_reflection(&mut guest, obj(2, 31), RGFX_PIPELINE_OK);
    // Its buffer that asks for its `CB_SUBMITTED`, and one that draws.
    other.send(&device, asking(obj(2, 1), 200));
    other.send(
        &device,
        render_command_buffer(obj(2, 1), 201, obj(2, 31), obj(2, 20)),
    );
    assert_eq!(
        ring_events(&platform, &mut other, 5),
        [
            (RGFX_EVT_CB_SUBMITTED, 200, 0),
            (RGFX_EVT_CB_COMPLETE, 200, u64::from(RGFX_CB_OK)),
            (RGFX_EVT_EVENT_SIGNALLED, obj(2, 20), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(2, 20), 5),
            (RGFX_EVT_CB_COMPLETE, 201, u64::from(RGFX_CB_OK)),
        ]
    );
    // The held process's other queue.
    beside.send(&device, sampler_command_buffer(obj(1, 2), 300, obj(1, 4)));
    assert_eq!(
        ring_events(&platform, &mut beside, 1),
        [(RGFX_EVT_CB_COMPLETE, 300, u64::from(RGFX_CB_OK))]
    );
    assert!(!held.has_event(), "the held buffer completed");

    draw.open();
    assert_eq!(
        ring_events(&platform, &mut held, 3),
        [
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 5),
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
        ]
    );
}

/// A `SCHEDULED_ASK` of command buffer `cb_obj_id`, posted on its queue's ring at `cb_seqno`, the
/// ask's own seqno `seqno`: a thread waits for the buffer to be scheduled.
fn scheduled_ask(cb_obj_id: u64, cb_seqno: u64, seqno: u64) -> Vec<u8> {
    RgfxScheduledAsk {
        header: RgfxMsgHeader::of(RGFX_CMD_SCHEDULED_ASK, size_of::<RgfxScheduledAsk>(), seqno),
        cb_obj_id,
        cb_seqno,
    }
    .as_bytes()
    .to_vec()
}

/// `message`, a command buffer, at `seqno` on its ring.
fn at_seqno(mut message: Vec<u8>, seqno: u64) -> Vec<u8> {
    message[8..16].copy_from_slice(&seqno.to_le_bytes());
    message
}

/// Whether `ring` takes the `CB_SCHEDULED` `(seqno, cb_obj_id)` within [`PATIENCE`] polls,
/// completing nothing on the platform meanwhile.
fn scheduled_comes(ring: &mut QueueRing, record: (u64, u64)) -> bool {
    eventually(|| {
        ring.has_event();
        ring.scheduled.contains(&record)
    })
}

/// A command buffer that waits for nothing and does not ask for its `CB_SUBMITTED` gets its
/// `CB_SCHEDULED` as its queue's service thread takes a waiting thread's `SCHEDULED_ASK` of it,
/// before the platform has its work: with its walk held inside the platform's draw, the record
/// comes, the buffer not yet committed. It completes once its draw returns, its record posted
/// once; a later ask of it posts nothing more
#[test]
fn a_waited_buffer_is_scheduled_before_its_submission() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, [mut held, _, _]) =
        two_processes_taking(&raised, RGFX_FEATURE_SCHEDULED_ASK);
    // Walked on its queue's lane, as a long buffer is (`GraphicsControl::carry_out`).
    walk_on_lanes(&device);
    let draw = hold_next_draw(&platform);
    let commits = platform.call_log().count("commit");
    held.send(
        &device,
        at_seqno(
            render_command_buffer(obj(1, 1), 100, obj(1, 11), obj(1, 20)),
            1,
        ),
    );
    assert!(
        draw.reached(Duration::from_secs(3)),
        "the walk did not reach its draw"
    );
    std::thread::sleep(Duration::from_millis(20));
    assert!(
        !held.has_event() && held.scheduled.is_empty(),
        "scheduled before the ask"
    );
    held.send(&device, scheduled_ask(100, 1, 2));
    assert!(
        scheduled_comes(&mut held, (1, 100)),
        "no CB_SCHEDULED at the ask"
    );
    assert_eq!(
        platform.call_log().count("commit"),
        commits,
        "the buffer was committed before its record came"
    );

    draw.open();
    assert_eq!(
        ring_events(&platform, &mut held, 3),
        [
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 5),
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
        ]
    );
    held.send(&device, scheduled_ask(100, 1, 3));
    held.send(&device, at_seqno(asking(obj(1, 1), 101), 4));
    assert_eq!(
        ring_events(&platform, &mut held, 2),
        [
            (RGFX_EVT_CB_SUBMITTED, 101, 0),
            (RGFX_EVT_CB_COMPLETE, 101, u64::from(RGFX_CB_OK)),
        ]
    );
    assert_eq!(
        held.scheduled,
        [(1, 100), (4, 101)],
        "a record posted twice, or out of the queue's order"
    );
}

/// A command buffer whose walk is held inside the platform's draw holds up its process's other
/// queues only while a thread waits for it to be scheduled: before the ask, a buffer of the
/// process's other queue is committed and completed with the draw held, as no thread waits for
/// the held one; once a thread's `SCHEDULED_ASK` has its `CB_SCHEDULED` posted, a buffer of that
/// queue begun after the record is answered its `CB_SUBMITTED` but committed only after the held
/// one ([`decode::sequencer`]), as a `CB_SUBMITTED` at the held one's take would have it. Another
/// process's buffer is committed and completed throughout
#[test]
fn a_held_walk_holds_up_its_process_s_other_queues_only_once_waited_for() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, [mut held, mut beside, mut other]) =
        two_processes_taking(&raised, RGFX_FEATURE_SCHEDULED_ASK);
    walk_on_lanes(&device);
    let draw = hold_next_draw(&platform);
    held.send(
        &device,
        at_seqno(
            render_command_buffer(obj(1, 1), 100, obj(1, 11), obj(1, 20)),
            1,
        ),
    );
    assert!(
        draw.reached(Duration::from_secs(3)),
        "the walk did not reach its draw"
    );

    // No thread waits for it: the process's other queue goes on.
    beside.send(&device, at_seqno(asking(obj(1, 2), 300), 1));
    assert_eq!(
        ring_events(&platform, &mut beside, 2),
        [
            (RGFX_EVT_CB_SUBMITTED, 300, 0),
            (RGFX_EVT_CB_COMPLETE, 300, u64::from(RGFX_CB_OK)),
        ],
        "a buffer of the held process's other queue waited for the held walk before any ask"
    );

    // A thread waits for it: its record comes with the draw still held.
    held.send(&device, scheduled_ask(100, 1, 2));
    assert!(
        scheduled_comes(&mut held, (1, 100)),
        "no CB_SCHEDULED at the ask"
    );
    // Another process's buffer goes on.
    other.send(&device, at_seqno(asking(obj(2, 1), 200), 1));
    assert_eq!(
        ring_events(&platform, &mut other, 2),
        [
            (RGFX_EVT_CB_SUBMITTED, 200, 0),
            (RGFX_EVT_CB_COMPLETE, 200, u64::from(RGFX_CB_OK)),
        ],
        "another process's buffer waited for the held walk"
    );
    // The held process's other queue's buffer, begun after the record: answered, and committed
    // only after the held buffer.
    let commits = platform.call_log().count("commit");
    beside.send(&device, at_seqno(asking(obj(1, 2), 301), 2));
    assert_eq!(
        ring_events(&platform, &mut beside, 1),
        [(RGFX_EVT_CB_SUBMITTED, 301, 0)],
        "the held process's other queue's buffer was not begun beside the held walk"
    );
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        platform.call_log().count("commit"),
        commits,
        "a buffer of the held process begun after the record was committed before the held one"
    );

    draw.open();
    assert_eq!(
        ring_events(&platform, &mut held, 3),
        [
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 5),
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
        ]
    );
    assert_eq!(
        ring_events(&platform, &mut beside, 1),
        [(RGFX_EVT_CB_COMPLETE, 301, u64::from(RGFX_CB_OK))]
    );
}

/// A `SCHEDULED_ASK` of a command buffer that waits for an event changes nothing: its walk held at
/// the gate, the ask posts no `CB_SCHEDULED`, and the record comes at the buffer's scheduling, once
/// it is committed (the fake platform schedules each buffer at its commit), as without the ask.
/// Nor does an ask of a buffer behind it on its queue, which it holds
#[test]
fn an_ask_of_a_buffer_that_waits_for_an_event_changes_nothing() {
    use reims_vgpu_graphics::ops::{RGFX_OP_WAIT_EVENT, RgfxOpEvent};

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, [mut held, _, _]) =
        two_processes_taking(&raised, RGFX_FEATURE_SCHEDULED_ASK);
    let wait = RgfxOpEvent {
        event_obj_id: obj(1, 20),
        value: 1,
    };
    let gate = WalkGate::on(&device);
    let waits = command_buffer_of(obj(1, 1), 100, &[(RGFX_OP_WAIT_EVENT, wait.as_bytes())]);
    held.send(&device, at_seqno(waits, 1));
    assert!(gate.reached(), "the walk did not start");
    held.send(
        &device,
        at_seqno(sampler_command_buffer(obj(1, 1), 101, obj(1, 4)), 2),
    );
    held.send(&device, scheduled_ask(100, 1, 3));
    held.send(&device, scheduled_ask(101, 2, 4));
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        !held.has_event() && held.scheduled.is_empty(),
        "an ask posted the record of a buffer that waits, or of one behind it"
    );
    gate.open();
    assert_eq!(
        ring_events(&platform, &mut held, 2),
        [
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
            (RGFX_EVT_CB_COMPLETE, 101, u64::from(RGFX_CB_OK)),
        ]
    );
    assert_eq!(held.scheduled, [(1, 100), (2, 101)]);
}

/// An ask of a command buffer behind others of its queue that owe their `CB_SCHEDULED` posts
/// theirs first, in the queue's order, then its own: with the first one's walk held inside the
/// platform's draw, both records come before either buffer is committed, and none of a buffer
/// behind them, which no thread waits for. A buffer of the process's other queue sent after the
/// records is committed after both, and each buffer completes in its queue's order
#[test]
fn an_ask_schedules_the_buffers_before_it_on_its_queue_too() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, [mut held, mut beside, _]) =
        two_processes_taking(&raised, RGFX_FEATURE_SCHEDULED_ASK);
    walk_on_lanes(&device);
    let draw = hold_next_draw(&platform);
    let commits = platform.call_log().count("commit");
    held.send(
        &device,
        at_seqno(
            render_command_buffer(obj(1, 1), 100, obj(1, 11), obj(1, 20)),
            1,
        ),
    );
    assert!(
        draw.reached(Duration::from_secs(3)),
        "the walk did not reach its draw"
    );
    for (cb, seqno) in [(101, 2), (102, 3)] {
        let small = sampler_command_buffer(obj(1, 1), cb, obj(1, 4));
        held.send(&device, at_seqno(small, seqno));
    }
    std::thread::sleep(Duration::from_millis(20));
    assert!(
        !held.has_event() && held.scheduled.is_empty(),
        "scheduled before the ask"
    );
    held.send(&device, scheduled_ask(101, 2, 4));
    assert!(
        scheduled_comes(&mut held, (2, 101)),
        "no CB_SCHEDULED at the ask, behind a buffer that owes its own"
    );
    assert_eq!(held.scheduled, [(1, 100), (2, 101)], "the queue's order");

    // Sent after the records: answered, and committed only after both buffers.
    beside.send(&device, at_seqno(asking(obj(1, 2), 300), 1));
    assert_eq!(
        ring_events(&platform, &mut beside, 1),
        [(RGFX_EVT_CB_SUBMITTED, 300, 0)]
    );
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        platform.call_log().count("commit"),
        commits,
        "a buffer was committed before the held one"
    );

    draw.open();
    assert_eq!(
        ring_events(&platform, &mut held, 5),
        [
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 5),
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
            (RGFX_EVT_CB_COMPLETE, 101, u64::from(RGFX_CB_OK)),
            (RGFX_EVT_CB_COMPLETE, 102, u64::from(RGFX_CB_OK)),
        ]
    );
    assert_eq!(
        ring_events(&platform, &mut beside, 1),
        [(RGFX_EVT_CB_COMPLETE, 300, u64::from(RGFX_CB_OK))]
    );
    assert_eq!(
        held.scheduled,
        [(1, 100), (2, 101), (3, 102)],
        "a record posted twice, or out of the queue's order"
    );
}

/// An ask of a buffer behind one of its queue that waits for an event changes nothing, whatever
/// comes before that one: no record goes, and no ticket is out, so the process's other queue is
/// not held up behind the first buffer's held walk, and a buffer of it that signals the event is
/// committed and completed meanwhile. An ask of the first buffer, which waits for nothing, posts
/// its record alone
#[test]
fn an_ask_behind_a_buffer_that_waits_changes_nothing() {
    use reims_vgpu_graphics::ops::{RGFX_OP_SIGNAL_EVENT, RGFX_OP_WAIT_EVENT, RgfxOpEvent};

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, [mut held, mut beside, _]) =
        two_processes_taking(&raised, RGFX_FEATURE_SCHEDULED_ASK);
    guest.send(&device, shared_event_create(obj(1, 21), 0));
    // Answered behind the event's create.
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 5)),
        RGFX_STATUS_OK
    );
    walk_on_lanes(&device);
    let draw = hold_next_draw(&platform);
    held.send(
        &device,
        at_seqno(
            render_command_buffer(obj(1, 1), 100, obj(1, 11), obj(1, 20)),
            1,
        ),
    );
    assert!(
        draw.reached(Duration::from_secs(3)),
        "the walk did not reach its draw"
    );
    let shared = RgfxOpEvent {
        event_obj_id: obj(1, 21),
        value: 1,
    };
    let waits = command_buffer_of(obj(1, 1), 101, &[(RGFX_OP_WAIT_EVENT, shared.as_bytes())]);
    held.send(&device, at_seqno(waits, 2));
    let small = sampler_command_buffer(obj(1, 1), 102, obj(1, 4));
    held.send(&device, at_seqno(small, 3));
    held.send(&device, scheduled_ask(102, 3, 4));
    held.send(&device, scheduled_ask(101, 2, 5));
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        !held.has_event() && held.scheduled.is_empty(),
        "an ask posted a record of a buffer that waits, or of one behind it"
    );

    // The other queue's buffer that signals the event: not held up by the asks.
    let signals = [(RGFX_OP_SIGNAL_EVENT, shared.as_bytes())];
    beside.send(
        &device,
        at_seqno(command_buffer_of(obj(1, 2), 300, &signals), 1),
    );
    assert_eq!(
        ring_events(&platform, &mut beside, 2),
        [
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 21), 1),
            (RGFX_EVT_CB_COMPLETE, 300, u64::from(RGFX_CB_OK)),
        ]
    );
    assert!(held.scheduled.is_empty());
    held.send(&device, scheduled_ask(100, 1, 6));
    assert!(
        scheduled_comes(&mut held, (1, 100)),
        "no CB_SCHEDULED at the ask"
    );
    std::thread::sleep(Duration::from_millis(20));
    assert!(!held.has_event());
    assert_eq!(held.scheduled, [(1, 100)]);

    draw.open();
    assert_eq!(
        ring_events(&platform, &mut held, 5)[2..],
        [
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
            (RGFX_EVT_CB_COMPLETE, 101, u64::from(RGFX_CB_OK)),
            (RGFX_EVT_CB_COMPLETE, 102, u64::from(RGFX_CB_OK)),
        ]
    );
    assert_eq!(held.scheduled, [(1, 100), (2, 101), (3, 102)]);
}

/// A command buffer scheduled at an ask of one behind it, whose walk then fails, still completes
/// with its failure, in its queue's order, and the one behind it as it would have
#[test]
fn a_buffer_scheduled_at_an_ask_behind_it_still_reports_its_failure() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, [mut held, _, _]) =
        two_processes_taking(&raised, RGFX_FEATURE_SCHEDULED_ASK);
    walk_on_lanes(&device);
    let gate = WalkGate::on(&device);
    // It binds a sampler its process does not hold.
    let fails = sampler_command_buffer(obj(1, 1), 100, obj(1, 9));
    held.send(&device, at_seqno(fails, 1));
    assert!(gate.reached(), "the walk did not start");
    let small = sampler_command_buffer(obj(1, 1), 101, obj(1, 4));
    held.send(&device, at_seqno(small, 2));
    held.send(&device, scheduled_ask(101, 2, 3));
    assert!(
        scheduled_comes(&mut held, (2, 101)),
        "no CB_SCHEDULED at the ask"
    );
    gate.open();
    let ends = ring_events(&platform, &mut held, 2);
    assert_eq!(
        (ends[0].0, ends[0].1, ends[1]),
        (
            RGFX_EVT_CB_COMPLETE,
            100,
            (RGFX_EVT_CB_COMPLETE, 101, u64::from(RGFX_CB_OK))
        )
    );
    assert_ne!(ends[0].2, u64::from(RGFX_CB_OK), "its failure");
    assert_eq!(held.scheduled, [(1, 100), (2, 101)]);
}

/// A command buffer answered its `CB_SUBMITTED` whose walk is held inside the platform's draw
/// holds up no other queue's take or begin, and only the commits of its own process's buffers
/// begun after its answer, which come after it ([`decode::sequencer`]): with the draw held,
/// another process's buffer that asks for its `CB_SUBMITTED` is answered, committed and
/// completed, as no tracked resource of one process is another's; a buffer of the held
/// process's other queue is answered, and committed once the held buffer is
#[test]
fn a_held_walk_answered_its_submitted_holds_only_its_process_s_later_commits() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, [mut held, mut beside, mut other]) = two_processes(&raised);
    let draw = hold_next_draw(&platform);
    held.send(
        &device,
        with_ask(render_command_buffer(
            obj(1, 1),
            100,
            obj(1, 11),
            obj(1, 20),
        )),
    );
    assert!(
        draw.reached(Duration::from_secs(3)),
        "the walk did not reach its draw"
    );
    assert_eq!(
        ring_events(&platform, &mut held, 1),
        [(RGFX_EVT_CB_SUBMITTED, 100, 0)]
    );

    // Another process's buffer, begun after the answer: committed with the draw held.
    other.send(&device, asking(obj(2, 1), 200));
    assert_eq!(
        ring_events(&platform, &mut other, 2),
        [
            (RGFX_EVT_CB_SUBMITTED, 200, 0),
            (RGFX_EVT_CB_COMPLETE, 200, u64::from(RGFX_CB_OK)),
        ],
        "another process's buffer waited for the held walk's commit"
    );

    // The held process's other queue's buffer, begun after the answer: answered, and committed
    // only after the held buffer.
    let commits = platform.call_log().count("commit");
    beside.send(&device, asking(obj(1, 2), 300));
    assert_eq!(
        ring_events(&platform, &mut beside, 1),
        [(RGFX_EVT_CB_SUBMITTED, 300, 0)],
        "the held process's other queue's buffer was not begun beside the held walk"
    );
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        platform.call_log().count("commit"),
        commits,
        "a buffer of the held process begun after the held one's answer was committed before it"
    );

    draw.open();
    assert_eq!(
        ring_events(&platform, &mut held, 3),
        [
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(1, 20), 5),
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
        ]
    );
    assert_eq!(
        ring_events(&platform, &mut beside, 1),
        [(RGFX_EVT_CB_COMPLETE, 300, u64::from(RGFX_CB_OK))]
    );
}

/// Two processes that share a surface stay in the order of IOSurface accesses (`decode`'s
/// `sequencer`, `surface_order`): process 1's buffer that writes a surface, answered its
/// `CB_SUBMITTED` and held in its walk, and process 2's buffer that reads the surface after it,
/// naming it in its `SURFACE_ORDER` as the bundle does. The reader, taken with the writer still
/// walking, begins once the writer is prepared, and may be committed before it (`surface_order`,
/// "A buffer named before the host walks it"), and waits on the GPU for the writer's queue's
/// surface timeline to reach the writer's seqno, the signal the writer's commit carries, exactly
/// once, wherever its commit falls against the writer's: the GPU runs the write first, as a
/// Mac orders such accesses (docs/graphics-kext/dgpu-oracle.md, Q16). A write after another
/// process's answered read is the same to the host: the bundle names the reader's queue and seqno
/// from the surface's reader slots, and the host waits for a named buffer whichever slot named it
#[test]
fn a_reader_in_another_process_waits_on_the_gpu_for_an_answered_writer() {
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SURFACE_ORDER,
        RgfxSurfaceOrderWait,
    };

    const WAIT: &str = "encodeWaitForEvent:value:";
    const SIGNAL: &str = "encodeSignalEvent:value:";
    let at = |mut message: Vec<u8>, seqno: u64| {
        message[8..16].copy_from_slice(&seqno.to_le_bytes());
        message
    };
    let events = |calls: &[reims_vgpu_vulkan::core::testkit::calllog::Call], sel: &str| {
        (calls.iter())
            .filter(|c| c.sel == sel)
            .map(|c| (c.args[0].as_obj(), c.args[1].as_u64()))
            .collect::<Vec<_>>()
    };
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, [mut writer, _, mut reader]) = two_processes(&raised);
    let gate = WalkGate::on(&device);
    // Process 1's writer, at seqno 1: it holds the order (it writes a shared surface) and asks
    // for its submission; it stops at the gate.
    let write = command_buffer_of(
        obj(1, 1),
        100,
        &[
            (RGFX_OP_SURFACE_ORDER, &[]),
            (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            (RGFX_OP_ENCODER_END, &[]),
        ],
    );
    writer.send(&device, at(with_ask(write), 1));
    assert!(gate.reached(), "the writer's walk did not start");
    assert_eq!(
        ring_events(&platform, &mut writer, 1),
        [(RGFX_EVT_CB_SUBMITTED, 100, 0)]
    );

    // Process 2's reader names the writer's queue at its seqno: taken with the writer's walk
    // held, the writer is prepared, so the reader may be committed before it.
    let wait = RgfxSurfaceOrderWait {
        queue_obj_id: obj(1, 1),
        seqno: 1,
    };
    let read = command_buffer_of(
        obj(2, 1),
        200,
        &[
            (RGFX_OP_SURFACE_ORDER, wait.as_bytes()),
            (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            (RGFX_OP_ENCODER_END, &[]),
        ],
    );
    let mark = platform.call_log().mark();
    reader.send(&device, at(read, 1));
    std::thread::sleep(Duration::from_millis(50));

    // The writer's commit signals its timeline to its seqno, and the reader, whichever was
    // committed first, waits on the GPU for that value.
    gate.open();
    let committed_ids = committed(&platform, 2);
    let calls = platform.call_log().since(mark);
    let waits = events(&calls, WAIT);
    assert_eq!(
        waits.len(),
        1,
        "the reader does not wait for the writer: {waits:?}"
    );
    assert_eq!(waits[0].1, Some(1), "the reader waits for another seqno");
    let signals = events(&calls, SIGNAL);
    assert!(
        signals.contains(&waits[0]),
        "the writer does not signal what the reader waits for: {signals:?} against {waits:?}"
    );
    // The wait is the reader's own command buffer's, encoded ahead of its work there, and that
    // command buffer is the one committed: wherever its commit falls against the writer's, the
    // GPU runs the write first.
    let wait = (calls.iter()).find(|c| c.sel == WAIT).unwrap();
    let work = (calls.iter())
        .find(|c| c.obj == wait.obj && c.sel == "blitCommandEncoder")
        .expect("the reader's blit encoder, on the command buffer that waits");
    assert!(
        wait.seq < work.seq,
        "the reader's work comes before its wait"
    );
    assert!(
        committed_ids.contains(&wait.obj),
        "the command buffer that waits was not committed: {committed_ids:?}"
    );
    assert_eq!(
        ring_events(&platform, &mut writer, 1),
        [(RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK))]
    );
    assert_eq!(
        ring_events(&platform, &mut reader, 1),
        [(RGFX_EVT_CB_COMPLETE, 200, u64::from(RGFX_CB_OK))]
    );
}

/// A queue is known to the order of IOSurface accesses from its create's answer, before its
/// service thread hands the create to the host and has the decoder make its handle
/// (`surface_order`): with the service thread of a new queue of process 1 held there, as a
/// no-copy buffer of the process being made holds it (`pages_buffers`), process 2's buffer that
/// names the new queue's first buffer, published on its ring, waits on the GPU for that buffer,
/// which signals what it waits for once the service thread goes on and the buffer is taken
#[test]
fn a_queue_s_buffers_are_waited_for_before_its_handle_is_made() {
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SURFACE_ORDER,
        RgfxSurfaceOrderWait,
    };

    const WAIT: &str = "encodeWaitForEvent:value:";
    const SIGNAL: &str = "encodeSignalEvent:value:";
    const RING_DATA: u32 = 0x1_0000;
    let at = |mut message: Vec<u8>, seqno: u64| {
        message[8..16].copy_from_slice(&seqno.to_le_bytes());
        message
    };
    let events = |calls: &[reims_vgpu_vulkan::core::testkit::calllog::Call], sel: &str| {
        (calls.iter())
            .filter(|c| c.sel == sel)
            .map(|c| (c.args[0].as_obj(), c.args[1].as_u64()))
            .collect::<Vec<_>>()
    };
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, [_, _, mut reader]) = two_processes(&raised);

    // Process 1's third queue, answered while its service thread waits for the process's no-copy
    // buffer before it hands the create to the host.
    let made = platform.call_log().mark();
    let pages = &device.control.pages_buffers;
    let held = pages.begin(pages_context(1), 0, device.control.pool.now());
    let (submit, complete) = {
        let at = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 3 * 0x4_0000;
        (at, at + 0x2_0000)
    };
    assert_eq!(
        create_queue(&device, &mut guest, 1, 3, (submit, complete), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    // Its first buffer, which writes a shared surface, on its ring.
    let mut fresh = QueueRing::new(&device, submit, complete, u64::from(RING_DATA));
    let write = command_buffer_of(
        obj(1, 3),
        300,
        &[
            (RGFX_OP_SURFACE_ORDER, &[]),
            (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            (RGFX_OP_ENCODER_END, &[]),
        ],
    );
    fresh.send(&device, at(write, 1));

    // Process 2's reader names it, and is committed with a GPU wait for it.
    let mark = platform.call_log().mark();
    let wait = RgfxSurfaceOrderWait {
        queue_obj_id: obj(1, 3),
        seqno: 1,
    };
    let read = command_buffer_of(
        obj(2, 1),
        200,
        &[
            (RGFX_OP_SURFACE_ORDER, wait.as_bytes()),
            (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            (RGFX_OP_ENCODER_END, &[]),
        ],
    );
    reader.send(&device, at(read, 1));
    assert_eq!(
        ring_events(&platform, &mut reader, 1),
        [(RGFX_EVT_CB_COMPLETE, 200, u64::from(RGFX_CB_OK))]
    );
    let waits = events(&platform.call_log().since(mark), WAIT);
    assert_eq!(
        waits.len(),
        1,
        "the reader does not wait for the new queue's buffer: {waits:?}"
    );
    assert_eq!(waits[0].1, Some(1), "the reader waits for another seqno");

    let sels = platform.call_log().sels_since(made);
    assert!(
        !sels.contains(&COUNTED_QUEUE),
        "the new queue's handle was made: {sels:?}"
    );

    // The service thread goes on: the new queue's handle is made, its buffer taken, and its
    // commit signals what the reader waits for.
    let mark = platform.call_log().mark();
    drop(held);
    assert_eq!(
        ring_events(&platform, &mut fresh, 1),
        [(RGFX_EVT_CB_COMPLETE, 300, u64::from(RGFX_CB_OK))]
    );
    let signals = events(&platform.call_log().since(mark), SIGNAL);
    assert!(
        signals.contains(&waits[0]),
        "the new queue's buffer does not signal what the reader waits for: {signals:?} against \
         {waits:?}"
    );
}

/// A command buffer with the ops `ops`, each a tag and its body, on queue `queue_obj_id`.
fn command_buffer_of(queue_obj_id: u64, cb_obj_id: u64, ops: &[(u16, &[u8])]) -> Vec<u8> {
    use reims_vgpu_graphics::ops::RgfxOpHeader;

    let mut stream = Vec::new();
    for &(tag, body) in ops {
        let header = RgfxOpHeader {
            tag,
            flags: 0,
            len: (8 + body.len()) as u32,
        };
        stream.extend_from_slice(header.as_bytes());
        stream.extend_from_slice(body);
    }
    let mut bytes = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER, 0, 0),
        queue_obj_id,
        cb_obj_id,
        op_bytes: stream.len() as u64,
    }
    .as_bytes()
    .to_vec();
    bytes.extend(stream);
    bytes
}

/// A headless device with queue 1 of process 1 made, its handle among it, its ring, and the
/// process's sampler 4.
fn one_queue(
    raised: &Arc<AtomicU32>,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    Guest,
    QueueRing,
) {
    const RING_DATA: u32 = 0x1_0000;
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    let (device, platform) = headless_on(raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let rings = (SUBMIT_OFF, COMPLETE_OFF);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, rings, RING_DATA, 0),
        RGFX_STATUS_OK
    );
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK
    );
    let ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    handle_made(&device, SUBMIT_OFF);
    (device, platform, guest, ring)
}

/// Two command buffers of one queue are walked at once, and committed in the order they came
/// (`decode`'s `lane`): the second, sent while the first's walk is stopped at the gate, is walked
/// whole beside it, and committed only once the first is. They complete in that order
#[test]
fn a_queue_s_buffers_are_walked_at_once_and_committed_in_order() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let gate = WalkGate::on(&device);
    ring.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
    assert!(gate.reached(), "the first walk did not start");
    ring.send(&device, sampler_command_buffer(obj(1, 1), 101, obj(1, 4)));
    assert!(
        gate.passed(3),
        "the second buffer was not walked beside the first"
    );
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        platform.world().committed().is_empty(),
        "the second was committed before the first"
    );
    gate.open();
    committed(&platform, 2);
    for cb in [100, 101] {
        assert!(complete_until_event(&platform, &mut ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
    }
}

/// Sends `n` command buffers that bind process 1's sampler 4 on its queue `queue_obj_id` through
/// `ring`, their `cb_obj_id`s from `first`, at seqnos from `seqno`.
fn send_sampler_buffers(
    device: &GraphicsDevice<FakePlatform>,
    ring: &mut QueueRing,
    queue_obj_id: u64,
    (first, seqno): (u64, u64),
    n: u64,
) {
    for at in 0..n {
        let message = sampler_command_buffer(queue_obj_id, first + at, obj(1, 4));
        ring.send(device, at_seqno(message, seqno + at));
    }
}

/// The platform's command buffers committed and not completed, waited for until there are `n`,
/// are in the order their buffers were begun: the fake platform numbers its objects as it makes
/// them, and a buffer's command buffer is made at its begin.
fn committed_in_begin_order(platform: &FakePlatform, n: usize) {
    let ids = committed(platform, n);
    let mut sorted = ids.clone();
    sorted.sort_unstable_by_key(|id| id.0);
    assert_eq!(ids, sorted, "committed out of the order they were begun");
}

/// Every command buffer of a queue sent behind one whose walk is held is walked beside it, more
/// than a lane walks at once ([`decode::LANE_THREADS`]), as each walked waits for its turn and a
/// walk waiting so is not among them (`decode`'s `lane`); and none of them is committed before
/// the held one, nor out of the order they came. They complete in that order
#[test]
fn every_buffer_behind_a_held_walk_is_walked_beside_it_and_committed_in_turn() {
    const BEHIND: u64 = 3 * decode::LANE_THREADS as u64;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let gate = WalkGate::on(&device);
    send_sampler_buffers(&device, &mut ring, obj(1, 1), (100, 1), 1);
    assert!(gate.reached(), "the first walk did not start");
    send_sampler_buffers(&device, &mut ring, obj(1, 1), (101, 2), BEHIND);
    assert!(
        gate.passed(3 * BEHIND as u32),
        "{} ops of the buffers behind the held walk were walked beside it",
        gate.passed.load(Ordering::SeqCst)
    );
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        platform.world().committed().is_empty(),
        "a buffer walked beside the held one was committed before it"
    );
    gate.open();
    committed_in_begin_order(&platform, 1 + BEHIND as usize);
    for cb in 100..=100 + BEHIND {
        assert!(complete_until_event(&platform, &mut ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
    }
}

/// A queue's lane holds as many threads at most as the guest's queue holds command buffers,
/// [`decode::DEFAULT_LANE_MOST`] for a queue whose `QUEUE_CREATE` carries no count: of the buffers
/// sent behind a held walk, the first `DEFAULT_LANE_MOST - 1` are walked beside it and the rest
/// wait to start, and all are committed in the order they came, once the held one is
#[test]
fn a_queue_s_buffers_past_its_lane_s_most_threads_wait_to_start_and_commit_in_turn() {
    const WALKED: u64 = decode::DEFAULT_LANE_MOST as u64 - 1;
    const BEHIND: u64 = WALKED + 8;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let gate = WalkGate::on(&device);
    send_sampler_buffers(&device, &mut ring, obj(1, 1), (100, 1), 1);
    assert!(gate.reached(), "the first walk did not start");
    send_sampler_buffers(&device, &mut ring, obj(1, 1), (101, 2), BEHIND);
    assert!(
        gate.passed(3 * WALKED as u32),
        "{} ops of the buffers behind the held walk were walked beside it",
        gate.passed.load(Ordering::SeqCst)
    );
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        gate.passed.load(Ordering::SeqCst),
        3 * WALKED as u32,
        "the lane walked past its most threads"
    );
    assert!(platform.world().committed().is_empty());
    gate.open();
    committed_in_begin_order(&platform, 1 + BEHIND as usize);
    for cb in 100..=100 + BEHIND {
        assert!(complete_until_event(&platform, &mut ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
    }
}

/// The buffers of a process's other queue sent after its answered buffer, whose walk is held,
/// are all walked beside it, more than a lane walks at once, as each waits for the answered
/// buffer's ticket and a walk waiting so is not among them (`decode`'s `lane`); and every one is
/// committed after the answered buffer, in the order they came
#[test]
fn a_process_s_buffers_behind_its_held_answered_one_are_walked_and_committed_after_it() {
    const BEHIND: u64 = 3 * decode::LANE_THREADS as u64;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, [mut held, mut beside, _]) = two_processes(&raised);
    let gate = WalkGate::on(&device);
    held.send(
        &device,
        at_seqno(
            with_ask(sampler_command_buffer(obj(1, 1), 100, obj(1, 4))),
            1,
        ),
    );
    assert!(gate.reached(), "the answered walk did not start");
    assert_eq!(
        ring_events(&platform, &mut held, 1),
        [(RGFX_EVT_CB_SUBMITTED, 100, 0)]
    );
    send_sampler_buffers(&device, &mut beside, obj(1, 2), (300, 1), BEHIND);
    assert!(
        gate.passed(3 * BEHIND as u32),
        "{} ops of the other queue's buffers were walked beside the held one",
        gate.passed.load(Ordering::SeqCst)
    );
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        platform.world().committed().is_empty(),
        "a buffer sent after the answer was committed before the answered one"
    );
    gate.open();
    committed_in_begin_order(&platform, 1 + BEHIND as usize);
    assert_eq!(
        ring_events(&platform, &mut held, 1),
        [(RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK))]
    );
    let completes: Vec<_> = (300..300 + BEHIND)
        .map(|cb| (RGFX_EVT_CB_COMPLETE, cb, u64::from(RGFX_CB_OK)))
        .collect();
    assert_eq!(
        ring_events(&platform, &mut beside, BEHIND as usize),
        completes
    );
}

/// A command buffer that asks for its `CB_SUBMITTED`, sent behind one of its queue that waits for
/// an event and is still being walked, is answered at its scheduling, after that one's, not at its
/// take: the waiting one holds its queue from its begin, as it would from its commit had it been
/// carried out whole first (the fake platform schedules each buffer at its commit)
#[test]
fn a_buffer_behind_one_that_waits_and_is_still_walked_is_answered_at_its_scheduling() {
    use reims_vgpu_graphics::ops::{RGFX_OP_WAIT_EVENT, RgfxOpEvent};

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, mut ring) = one_queue(&raised);
    guest.send(&device, shared_event_create(obj(1, 7), 0));
    let wait = RgfxOpEvent {
        event_obj_id: obj(1, 7),
        value: 1,
    };
    let gate = WalkGate::on(&device);
    let waits = command_buffer_of(obj(1, 1), 100, &[(RGFX_OP_WAIT_EVENT, wait.as_bytes())]);
    ring.send(&device, waits);
    assert!(gate.reached(), "the first walk did not start");
    ring.send(&device, asking(obj(1, 1), 101));
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        !ring.has_event(),
        "answered while the buffer before it is walked"
    );
    gate.open();
    committed(&platform, 2);
    let bytes = ring.event().expect("a CB_SUBMITTED");
    let posted = RgfxCbSubmitted::read_from_bytes(&bytes).unwrap();
    assert_eq!(
        (posted.header.r#type, posted.cb_obj_id),
        (RGFX_EVT_CB_SUBMITTED, 101)
    );
    assert_eq!(
        ring.scheduled.first().map(|&(_, cb)| cb),
        Some(100),
        "the one before it was scheduled first"
    );
}

/// A command buffer that holds a video encoder is walked in its turn, after the buffers of its
/// queue before it, not beside them: its session's work starts as it is walked. Here its walk
/// waits for the stopped first buffer, then faults at the encoder (its process holds no session),
/// and its failure comes after the first's completion
#[test]
fn a_video_buffer_is_walked_in_its_turn() {
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_BEGIN_VIDEO, RGFX_OP_ENCODER_END,
        RgfxOpVideoPass,
    };

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let gate = WalkGate::on(&device);
    ring.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
    assert!(gate.reached(), "the first walk did not start");
    let pass = RgfxOpVideoPass {
        session_obj_id: obj(1, 9),
    };
    let video = command_buffer_of(
        obj(1, 1),
        101,
        &[
            (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            (RGFX_OP_ENCODER_END, &[]),
            (RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes()),
        ],
    );
    ring.send(&device, video);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        gate.passed.load(Ordering::SeqCst),
        0,
        "the video buffer was walked beside the first"
    );
    gate.open();
    assert!(gate.passed(2), "the video buffer was not walked");
    for (cb, ok) in [(100, true), (101, false)] {
        assert!(complete_until_event(&platform, &mut ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status == RGFX_CB_OK), (cb, ok));
    }
}

/// A command buffer that holds a video encoder, sent to a queue with no buffer before it still to
/// be carried out, is walked on the queue's service thread, not handed to a lane thread: its turn
/// is next, so it would wait there for nothing. The one sent behind a buffer still walked goes to
/// the lane ([`a_video_buffer_is_walked_in_its_turn`])
#[test]
fn a_lone_video_buffer_is_walked_on_its_queue_s_service_thread() {
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_BEGIN_VIDEO, RGFX_OP_ENCODER_END,
        RgfxOpVideoPass,
    };

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let threads = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
    let seen = Arc::clone(&threads);
    device
        .control
        .decoder()
        .set_walk_hook(Some(Arc::new(move |index: usize| {
            if index == 0 {
                let name = std::thread::current().name().map(str::to_owned);
                seen.lock().push(name.unwrap_or_default());
            }
        })));
    let pass = RgfxOpVideoPass {
        session_obj_id: obj(1, 9),
    };
    let video = |cb| {
        command_buffer_of(
            obj(1, 1),
            cb,
            &[
                (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
                (RGFX_OP_ENCODER_END, &[]),
                (RGFX_OP_ENCODER_BEGIN_VIDEO, pass.as_bytes()),
            ],
        )
    };
    // Two, one after the other: the second is sent once the first has completed.
    for cb in [100, 101] {
        ring.send(&device, video(cb));
        assert!(complete_until_event(&platform, &mut ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status == RGFX_CB_OK), (cb, false));
    }
    let threads = threads.lock().clone();
    assert_eq!(threads.len(), 2, "walks seen: {threads:?}");
    for name in &threads {
        assert!(
            name.starts_with("reims-vgpu.graphics-queue-"),
            "a lone video buffer walked on {name:?}"
        );
    }
}

/// The names of the threads that walk command buffers on `device`, one a walk, in the order
/// their walks began.
fn walk_threads(
    device: &GraphicsDevice<FakePlatform>,
) -> Arc<reims_vgpu_vulkan::core::sync::Mutex<Vec<String>>> {
    let threads = Arc::new(reims_vgpu_vulkan::core::sync::Mutex::new(Vec::new()));
    let seen = Arc::clone(&threads);
    device
        .control
        .decoder()
        .set_walk_hook(Some(Arc::new(move |index: usize| {
            if index == 0 {
                let name = std::thread::current().name().map(str::to_owned);
                seen.lock().push(name.unwrap_or_default());
            }
        })));
    threads
}

/// A command buffer of queue 1 of process 1 of `passes` empty blit passes, 16 bytes each past
/// its message's header.
fn empty_blits(cb_obj_id: u64, passes: usize) -> Vec<u8> {
    use reims_vgpu_graphics::ops::{RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END};

    let ops: Vec<(u16, &[u8])> = (0..passes)
        .flat_map(|_| {
            [
                (RGFX_OP_ENCODER_BEGIN_BLIT, &[][..]),
                (RGFX_OP_ENCODER_END, &[][..]),
            ]
        })
        .collect();
    command_buffer_of(obj(1, 1), cb_obj_id, &ops)
}

/// The empty blit passes of a long command buffer ([`empty_blits`]): its message is longer than
/// its queue's service thread walks, alone on its ring or not (`GraphicsControl::carry_out`).
const LONG_PASSES: usize = 600;

/// A short command buffer whose commit would wait for nothing is walked and committed on its
/// queue's service thread, not handed to a lane thread that would first be woken: here 8 sent
/// back to back, as a guest's drain. A long one goes to its queue's lane, so the queue's next
/// buffers are taken beside its walk, and so does a short one whose commit would wait: here
/// behind its process's buffer on another queue answered its `CB_SUBMITTED` and still walked
#[test]
fn a_short_buffer_that_waits_for_nothing_is_walked_on_its_queue_s_service_thread() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let threads = walk_threads(&device);
    for cb in 100..108 {
        ring.send(&device, sampler_command_buffer(obj(1, 1), cb, obj(1, 4)));
    }
    for cb in 100..108 {
        assert!(complete_until_event(&platform, &mut ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
    }
    // A long one: past the bound of ops, empty blit passes.
    let long = empty_blits(108, LONG_PASSES);
    assert!(long.len() > super::INLINE_WALK_ALONE_MAX);
    ring.send(&device, long);
    assert!(complete_until_event(&platform, &mut ring), "no completion");
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (108, RGFX_CB_OK));
    let walked = threads.lock().clone();
    assert_eq!(walked.len(), 9, "walks seen: {walked:?}");
    for name in &walked[..8] {
        assert!(
            name.starts_with("reims-vgpu.graphics-queue-"),
            "a short buffer walked on {name:?}"
        );
    }
    assert!(
        walked[8].starts_with("reims-vgpu.graphics-lane-"),
        "a long buffer walked on {:?}",
        walked[8]
    );

    // A short one behind its process's answered buffer still walked on another queue.
    let (device, platform, _guest, [mut held, mut beside, _]) = two_processes(&raised);
    let draw = hold_next_draw(&platform);
    held.send(
        &device,
        with_ask(render_command_buffer(
            obj(1, 1),
            100,
            obj(1, 11),
            obj(1, 20),
        )),
    );
    assert!(
        draw.reached(Duration::from_secs(3)),
        "the walk did not reach its draw"
    );
    assert_eq!(
        ring_events(&platform, &mut held, 1),
        [(RGFX_EVT_CB_SUBMITTED, 100, 0)]
    );
    let threads = walk_threads(&device);
    beside.send(&device, sampler_command_buffer(obj(1, 2), 300, obj(1, 4)));
    eventually(|| !threads.lock().is_empty());
    draw.open();
    assert_eq!(
        ring_events(&platform, &mut beside, 1),
        [(RGFX_EVT_CB_COMPLETE, 300, u64::from(RGFX_CB_OK))]
    );
    let walked = threads.lock().clone();
    assert_eq!(walked.len(), 1, "walks seen: {walked:?}");
    assert!(
        walked[0].starts_with("reims-vgpu.graphics-lane-"),
        "a buffer whose commit waits walked on {:?}",
        walked[0]
    );
}

/// A long command buffer, its queue's lane idle, has the lane's thread that waits for a job woken
/// for it as it is begun (`decode`'s `lane`, "Woken as the buffer is begun"), and is walked on
/// that thread; a short one, walked on the service thread, wakes nothing. One sent behind a
/// buffer whose walk the lane holds finds no thread waiting, wakes none, and is walked beside
/// it and committed after it, in its turn
#[test]
fn a_long_buffer_wakes_its_idle_lane_s_thread_as_it_is_begun() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let threads = walk_threads(&device);
    let long = |cb| empty_blits(cb, LONG_PASSES);
    assert!(long(100).len() > super::INLINE_WALK_ALONE_MAX);
    let wakes = || device.control.decoder().lane_wakes(obj(1, 1)).unwrap();
    let complete = |ring: &mut QueueRing, cb| {
        assert!(complete_until_event(&platform, ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
    };
    // The first makes the lane's thread, which then waits for a job.
    ring.send(&device, long(100));
    complete(&mut ring, 100);
    assert!(
        eventually(|| wakes().2 == 1),
        "the lane's thread: {:?}",
        wakes()
    );
    assert_eq!(
        wakes().1,
        0,
        "an expectation woke a thread before there was one"
    );
    ring.send(&device, long(101));
    complete(&mut ring, 101);
    assert_eq!(wakes().1, 1, "the begin woke no thread for the long buffer");
    // Its completion can be posted before its job ends and its turn passes: sent before, the short
    // buffer's turn would not be next, its commit would wait, and it would go to the lane. Once the
    // lane's thread waits for a job again, the turn has passed.
    assert!(
        eventually(|| wakes().2 == 1),
        "the lane's thread: {:?}",
        wakes()
    );
    ring.send(&device, sampler_command_buffer(obj(1, 1), 102, obj(1, 4)));
    complete(&mut ring, 102);
    assert_eq!(wakes().1, 1, "a short buffer woke a thread");
    let walked = threads.lock().clone();
    assert_eq!(walked.len(), 3, "walks seen: {walked:?}");
    assert!(
        walked[..2]
            .iter()
            .all(|name| name.starts_with("reims-vgpu.graphics-lane-")),
        "a long buffer walked off its lane: {walked:?}"
    );
    assert!(
        walked[2].starts_with("reims-vgpu.graphics-queue-"),
        "the short buffer walked on {:?}",
        walked[2]
    );

    // Behind a held walk on the lane's one thread, woken for it: no thread waits, and none is
    // woken.
    assert!(eventually(|| wakes().2 == 1));
    let gate = WalkGate::on(&device);
    ring.send(&device, long(103));
    assert!(gate.reached(), "the held walk did not start");
    assert_eq!(wakes().1, 2, "the begin woke no thread for the held buffer");
    ring.send(&device, long(104));
    assert!(
        gate.passed(2 * LONG_PASSES as u32),
        "the buffer behind was not walked beside the held one"
    );
    assert_eq!(
        wakes().1,
        2,
        "an expectation woke a thread with none waiting"
    );
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        platform.world().committed().is_empty(),
        "the buffer behind was committed before the held one"
    );
    gate.open();
    committed(&platform, 2);
    complete(&mut ring, 103);
    complete(&mut ring, 104);
}

/// A command buffer longer than its queue's service thread walks beside others, but of
/// `INLINE_WALK_ALONE_MAX` bytes at most, whose commit would wait for nothing, is walked on that
/// thread where the guest has published nothing behind it as it is taken: no buffer of its queue
/// is there to be taken beside a lane thread's walk, and the lane's idle thread is not woken for
/// it. With one published behind it as it is taken, it goes to its lane, whose idle thread it
/// wakes as it is begun (`decode`'s `lane`, "Woken as the buffer is begun")
#[test]
fn a_buffer_alone_on_its_ring_is_walked_on_its_queue_s_service_thread() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let threads = walk_threads(&device);
    // About 4.8 KiB, between the two bounds.
    let mid = |cb| empty_blits(cb, 300);
    assert!((super::INLINE_WALK_MAX + 1..=super::INLINE_WALK_ALONE_MAX).contains(&mid(100).len()));
    let wakes = || device.control.decoder().lane_wakes(obj(1, 1)).unwrap();
    let complete = |ring: &mut QueueRing, cb| {
        assert!(complete_until_event(&platform, ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
    };
    // A long one makes the lane's thread, which then waits for a job.
    ring.send(&device, empty_blits(100, LONG_PASSES));
    complete(&mut ring, 100);
    assert!(
        eventually(|| wakes().2 == 1),
        "the lane's thread: {:?}",
        wakes()
    );
    ring.send(&device, mid(101));
    complete(&mut ring, 101);
    assert_eq!(
        wakes().1,
        0,
        "a buffer alone on its ring woke the lane's thread"
    );
    // Two published before one doorbell: the first is taken with the second behind it.
    ring.publish(mid(102));
    ring.send(&device, mid(103));
    complete(&mut ring, 102);
    complete(&mut ring, 103);
    assert_eq!(
        wakes().1,
        1,
        "the begin woke no thread for the buffer with one behind it"
    );
    let walked = threads.lock().clone();
    assert_eq!(walked.len(), 4, "walks seen: {walked:?}");
    assert!(
        walked[0].starts_with("reims-vgpu.graphics-lane-"),
        "the long buffer walked on {:?}",
        walked[0]
    );
    assert!(
        walked[1].starts_with("reims-vgpu.graphics-queue-"),
        "the buffer alone on its ring walked on {:?}",
        walked[1]
    );
    assert!(
        walked[2..]
            .iter()
            .any(|name| name.starts_with("reims-vgpu.graphics-lane-")),
        "the buffer with one behind it walked off its lane: {walked:?}"
    );
}

/// A command buffer that asks for its `CB_SUBMITTED` behind a short buffer its queue's service
/// thread walks is answered before that walk ends, as behind one a lane's thread walks:
/// published during the walk, rung for, as the guest rings for an asking buffer on a ring the
/// host marked walking, which the service thread marks it through the walk, and answered inside
/// the write; and
/// published before the service thread took the buffer before it, by that thread, before the
/// walk. Each completes after the buffer before it. The service thread held its claim on the
/// queue's messages through the walk, so the write answered nothing and the buffer was answered
/// only at its take, after the walk and the commit before it; and once it let the claim go, it
/// still kept the ring marked busy, so the guest rang no doorbell for a buffer it published
/// during the walk, which was answered after it all the same: a guest's
/// `commitAndWaitUntilSubmitted` behind a buffer of fills waited for them.
///
/// The write answers a buffer only where no thread holds a lock it tries (`answer_on_doorbell`),
/// which the walk's start does not show alone (`a_doorbell_s_answer_allocates_nothing`): where
/// the write left the buffer behind the walk, the service thread answers it after the walk, in
/// order, and a new device's walk is tried, up to 64.
#[test]
fn a_buffer_that_asks_behind_a_walk_on_its_service_thread_is_answered_before_the_walk_ends() {
    let raised = Arc::new(AtomicU32::new(0));
    let ok = u64::from(RGFX_CB_OK);
    // Published, and rung for, during the walk.
    let mut answered = false;
    for _ in 0..64 {
        let (device, platform, _guest, mut ring) = one_queue(&raised);
        let gate = WalkGate::in_place(&device);
        ring.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
        assert!(gate.reached(), "the short buffer's walk did not start");
        let walked_on = gate.taken_on().unwrap_or_default();
        assert!(
            walked_on.starts_with("reims-vgpu.graphics-queue-"),
            "the short buffer walked on {walked_on:?}"
        );
        assert!(
            ring.send_as_guest(&device, asking(obj(1, 1), 101)),
            "the ring was not marked walking during the walk: the guest rang no doorbell"
        );
        answered = ring.has_event();
        if answered {
            let posted = RgfxCbSubmitted::read_from_bytes(&ring.event().unwrap()).unwrap();
            assert_eq!(
                (posted.header.r#type, posted.cb_obj_id),
                (RGFX_EVT_CB_SUBMITTED, 101)
            );
        }
        gate.open();
        if answered {
            assert_eq!(
                ring_events(&platform, &mut ring, 2),
                [
                    (RGFX_EVT_CB_COMPLETE, 100, ok),
                    (RGFX_EVT_CB_COMPLETE, 101, ok)
                ]
            );
        } else {
            // Answered by the service thread once the walk ended: its `CB_SUBMITTED` before its
            // `CB_COMPLETE`, which comes after the buffer before it's.
            let events = ring_events(&platform, &mut ring, 3);
            let at = |event: (u32, u64, u64)| events.iter().position(|&e| e == event);
            let submitted = at((RGFX_EVT_CB_SUBMITTED, 101, 0));
            let (before, behind) = (
                at((RGFX_EVT_CB_COMPLETE, 100, ok)),
                at((RGFX_EVT_CB_COMPLETE, 101, ok)),
            );
            assert!(
                submitted.is_some() && before.is_some() && submitted < behind && before < behind,
                "{events:?}"
            );
        }
        assert_eq!(ring.scheduled, [(0, 100), (0, 101)]);
        if answered {
            break;
        }
    }
    assert!(
        answered,
        "no write of 64 answered the buffer behind the walk"
    );

    // Published, and rung for, before the service thread took the buffer before it.
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let gate = WalkGate::in_place(&device);
    wait_idle(&device, ring.submit_off);
    ring.publish(sampler_command_buffer(obj(1, 1), 200, obj(1, 4)));
    ring.publish(asking(obj(1, 1), 201));
    device.mmio_write(RGFX_REG_DOORBELL.into(), ring.submit_off as u32);
    assert!(gate.reached(), "the short buffer's walk did not start");
    let walked_on = gate.taken_on().unwrap_or_default();
    assert!(
        walked_on.starts_with("reims-vgpu.graphics-queue-"),
        "the short buffer walked on {walked_on:?}"
    );
    assert!(
        ring.has_event(),
        "the buffer behind the walk was not answered before it"
    );
    let posted = RgfxCbSubmitted::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!(
        (posted.header.r#type, posted.cb_obj_id),
        (RGFX_EVT_CB_SUBMITTED, 201)
    );
    gate.open();
    assert_eq!(
        ring_events(&platform, &mut ring, 2),
        [
            (RGFX_EVT_CB_COMPLETE, 200, ok),
            (RGFX_EVT_CB_COMPLETE, 201, ok)
        ]
    );
    assert_eq!(ring.scheduled, [(0, 200), (0, 201)]);
}

/// A command buffer that does not ask for its `CB_SUBMITTED`, published while its queue's service
/// thread walks the buffer before it, rings no doorbell, as the ring is marked walking, not
/// asleep, and is carried out once the walk is done, after that buffer, with no doorbell: the
/// thread takes the ring again after the walk. The service thread marked its ring as it marks it
/// before it sleeps, so the guest rang for each such buffer, a VM exit that answered nothing
/// (26.7.2 guest, 780M host: 11.9 µs a doorbell, two in three commits of a back-to-back run)
#[test]
fn a_buffer_that_does_not_ask_rings_no_doorbell_behind_a_walk() {
    let raised = Arc::new(AtomicU32::new(0));
    let ok = u64::from(RGFX_CB_OK);
    let (device, platform, _guest, mut ring) = one_queue(&raised);
    let gate = WalkGate::in_place(&device);
    ring.send(&device, sampler_command_buffer(obj(1, 1), 100, obj(1, 4)));
    assert!(gate.reached(), "the short buffer's walk did not start");
    assert_eq!(ring.consumer_idle(), RGFX_CONSUMER_WALKING);
    assert!(
        !ring.send_as_guest(&device, sampler_command_buffer(obj(1, 1), 101, obj(1, 4))),
        "the guest rang for a buffer that does not ask behind a walk"
    );
    assert!(!ring.has_event(), "the buffer behind the walk was answered");
    gate.open();
    assert_eq!(
        ring_events(&platform, &mut ring, 2),
        [
            (RGFX_EVT_CB_COMPLETE, 100, ok),
            (RGFX_EVT_CB_COMPLETE, 101, ok)
        ]
    );
}

/// A queue's buffers decide their signals of its surface timeline, and note themselves taken, in
/// their turns: a buffer of another queue that names the first of two buffers, sent while the
/// first is still walked and the second, which holds no `SURFACE_ORDER`, has been walked whole
/// beside it, begins once the first is prepared, and waits on the GPU for the first's signal,
/// exactly once, though it may be committed before the first. Had the second noted itself taken
/// at its walk's end, the order would read the first as taken with no signal: the buffer would
/// begin at once and wait for nothing
#[test]
fn a_buffer_named_while_its_queue_s_later_buffer_is_walked_first_is_waited_for() {
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SURFACE_ORDER,
        RgfxSurfaceOrderWait,
    };

    const WAIT: &str = "encodeWaitForEvent:value:";
    const SIGNAL: &str = "encodeSignalEvent:value:";
    const RING_DATA: u32 = 0x1_0000;
    let at = |mut message: Vec<u8>, seqno: u64| {
        message[8..16].copy_from_slice(&seqno.to_le_bytes());
        message
    };
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, mut first) = one_queue(&raised);
    let rings = (
        RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4_0000,
        RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x6_0000,
    );
    assert_eq!(
        create_queue(&device, &mut guest, 1, 2, rings, RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut second = QueueRing::new(&device, rings.0, rings.1, u64::from(RING_DATA));
    let gate = WalkGate::on(&device);
    // Queue 1's buffer at seqno 1 names the op (it uses a shared surface); it stops at the gate.
    let named = command_buffer_of(
        obj(1, 1),
        100,
        &[
            (RGFX_OP_SURFACE_ORDER, &[]),
            (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            (RGFX_OP_ENCODER_END, &[]),
        ],
    );
    first.send(&device, at(named, 1));
    assert!(gate.reached(), "the first walk did not start");
    // Its buffer at seqno 2 holds no op, and is walked whole beside it.
    first.send(
        &device,
        at(sampler_command_buffer(obj(1, 1), 101, obj(1, 4)), 2),
    );
    assert!(gate.passed(3), "the second buffer was not walked");
    std::thread::sleep(Duration::from_millis(50));
    // Queue 2's buffer names queue 1's at seqno 1.
    let mark = platform.call_log().mark();
    let wait = RgfxSurfaceOrderWait {
        queue_obj_id: obj(1, 1),
        seqno: 1,
    };
    let waiting = command_buffer_of(obj(1, 2), 200, &[(RGFX_OP_SURFACE_ORDER, wait.as_bytes())]);
    second.send(&device, at(waiting, 1));
    std::thread::sleep(Duration::from_millis(50));
    gate.open();
    let committed_ids = committed(&platform, 3);
    let sels = platform.call_log().sels_since(mark);
    assert!(
        sels.contains(&SIGNAL),
        "queue 1's named buffer did not signal its timeline"
    );
    assert_eq!(
        sels.iter().filter(|&&s| s == WAIT).count(),
        1,
        "queue 2's buffer does not wait for queue 1's buffer"
    );
    // Its one wait is for queue 1's buffer at seqno 1, on the timeline and at the value that
    // buffer signals, and is encoded on queue 2's command buffer before its commit, so the GPU
    // runs it after the named buffer wherever the two commits fall.
    let calls = platform.call_log().since(mark);
    let wait = (calls.iter()).find(|c| c.sel == WAIT).unwrap();
    let waited = (wait.args[0].as_obj(), wait.args[1].as_u64());
    assert_eq!(
        waited.1,
        Some(1),
        "queue 2's buffer waits for another seqno"
    );
    assert!(
        (calls.iter())
            .filter(|c| c.sel == SIGNAL)
            .any(|c| (c.args[0].as_obj(), c.args[1].as_u64()) == waited),
        "queue 1's buffer does not signal what queue 2's waits for"
    );
    let commit = (calls.iter())
        .find(|c| c.obj == wait.obj && c.sel == "commit")
        .expect("the commit of the command buffer that waits");
    assert!(wait.seq < commit.seq, "committed before its wait");
    assert!(
        committed_ids.contains(&wait.obj),
        "the command buffer that waits was not committed: {committed_ids:?}"
    );
    for cb in [100, 101] {
        assert!(complete_until_event(&platform, &mut first), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&first.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (cb, RGFX_CB_OK));
    }
    assert!(
        complete_until_event(&platform, &mut second),
        "no completion"
    );
    let done = RgfxCbComplete::read_from_bytes(&second.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (200, RGFX_CB_OK));
}

/// An argument layout query on ring 0 writes the platform's layout into the sender's block and is
/// answered by a `COMPLETE` at its seqno, making no object; one whose block is another process's
/// is refused, with nothing written
#[test]
fn an_argument_layout_query_is_answered_on_ring_0() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1000;
    guest.send(&device, block_grant(1, BLOCK, SIZE));
    let descriptors = [
        RgfxArgumentDescriptor {
            data_type: 58, // MTLDataTypeTexture
            index: 0,
            texture_type: 2,
            ..RgfxArgumentDescriptor::default()
        },
        RgfxArgumentDescriptor {
            data_type: 60, // MTLDataTypePointer
            index: 1,
            array_length: 4,
            ..RgfxArgumentDescriptor::default()
        },
    ];
    let query = |obj_id: u64| {
        let head = RgfxArgumentLayoutQuery {
            header: RgfxMsgHeader::of(RGFX_CMD_ARGUMENT_LAYOUT, 0, 0),
            obj_id,
            reply_offset: BLOCK,
            reply_length: SIZE,
            source: RGFX_ARGUMENT_SOURCE_DESCRIPTORS,
            count: 2,
            descriptors_offset: size_of::<RgfxArgumentLayoutQuery>() as u32,
            ..RgfxArgumentLayoutQuery::default()
        };
        let mut bytes = head.as_bytes().to_vec();
        bytes.extend_from_slice(descriptors.as_bytes());
        bytes
    };
    // Process 2 names process 1's block: refused, and the block keeps its bytes.
    guest.send(&device, query(obj(2, 1)));
    let seqno = guest.seqno;
    assert_ne!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    // SAFETY: as `Guest`'s helpers; the block lies in the region.
    assert_eq!(unsafe { guest.load_u64(BLOCK as usize) }, 0);
    guest.send(&device, query(obj(1, 1)));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    // SAFETY: as above.
    let head = unsafe { guest.read(BLOCK as usize, size_of::<RgfxArgumentLayoutReply>()) };
    let head = RgfxArgumentLayoutReply::read_from_bytes(&head).unwrap();
    assert_eq!((head.layout_count, head.member_count), (1, 2));
    // SAFETY: as above.
    let layout = unsafe {
        guest.read(
            BLOCK as usize + size_of::<RgfxArgumentLayoutReply>(),
            size_of::<RgfxArgumentLayoutRecord>(),
        )
    };
    let layout = RgfxArgumentLayoutRecord::read_from_bytes(&layout).unwrap();
    // The fake's layout: 8 bytes an element, in order.
    assert_eq!((layout.encoded_length, layout.member_count), (40, 2));
    assert_eq!(device.decoder_object_count(), 0);
}

/// The calls the platform had to make a library from bytes.
fn library_makes(platform: &FakePlatform) -> usize {
    platform
        .call_log()
        .calls_to("newLibraryWithData:error:")
        .len()
}

/// A library one process made from keyed bytes is found by another's lookup: the first lookup
/// misses, the create makes the library and keeps it, and the second process's lookup binds its
/// own id to that library, with no bytes sent and nothing made; a pipeline from it compiles
#[test]
fn a_library_lookup_misses_then_hits_across_two_contexts() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let (bytes, key) = keyed_metallib();
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(1, 10), bytes.len(), key)
        ),
        RGFX_STATUS_NOT_FOUND
    );
    assert_eq!(
        answered(
            &device,
            &mut guest,
            keyed_library_create(obj(1, 10), &bytes, Some(key))
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(library_makes(&platform), 1);

    let lookup = library_lookup(obj(2, 10), bytes.len(), key);
    assert_eq!(lookup.len(), size_of::<RgfxLibraryLookup>());
    assert_eq!(answered(&device, &mut guest, lookup), RGFX_STATUS_OK);
    assert_eq!(library_makes(&platform), 1);
    assert_eq!(device.decoder_object_count(), 2);
    // The same key at another size is not that library.
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(2, 11), bytes.len() + 8, key)
        ),
        RGFX_STATUS_NOT_FOUND
    );

    // Each id is a handle of its own: the first process's destroy leaves the second's.
    guest.send(&device, object_destroy(obj(1, 10)));
    guest.send(&device, compute_pipeline_create(obj(2, 12), obj(2, 10)));
    let bytes = next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    let reflection = RgfxPipelineReflection::read_from_bytes(&bytes).unwrap();
    assert_eq!(reflection.obj_id, obj(2, 12));
    assert_eq!(reflection.status, RGFX_PIPELINE_OK);
}

/// A pipeline create that asks for its pipeline key gets it after its reflection where the device
/// made the pipeline and holds every library it names under a key it checked: two processes'
/// equal creates, over their own ids of one keyed library, get one key, which the kext keeps their
/// answer by; a render create is keyed too. A create naming a library held under no key, and one
/// that does not ask, get the plain reflection.
#[test]
fn a_keyed_pipeline_create_answers_its_pipeline_key() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let (bytes, key) = keyed_metallib();
    let made = keyed_library_create(obj(1, 10), &bytes, Some(key));
    assert_eq!(answered(&device, &mut guest, made), RGFX_STATUS_OK);
    let found = library_lookup(obj(2, 10), bytes.len(), key);
    assert_eq!(answered(&device, &mut guest, found), RGFX_STATUS_OK);
    let unkeyed = keyed_library_create(obj(1, 11), &bytes, None);
    assert_eq!(answered(&device, &mut guest, unkeyed), RGFX_STATUS_OK);

    let flagged = |mut message: Vec<u8>, at: usize, flag: u32| {
        let flags = u32::from_le_bytes(message[at..at + 4].try_into().unwrap()) | flag;
        message[at..at + 4].copy_from_slice(&flags.to_le_bytes());
        message
    };
    let compute = |obj_id, library| {
        let at = std::mem::offset_of!(RgfxComputePipelineCreate, flags);
        flagged(
            compute_pipeline_create(obj_id, library),
            at,
            RGFX_COMPUTE_PIPELINE_ANSWER_KEY,
        )
    };
    let render = |obj_id, library| {
        let at = std::mem::offset_of!(RgfxRenderPipelineCreate, flags);
        flagged(
            render_pipeline_create(obj_id, library),
            at,
            RGFX_RENDER_PIPELINE_ANSWER_KEY,
        )
    };
    // The reply to `message`: its reflection, and the key after it where it carries one.
    let mut reply = |message: Vec<u8>| {
        guest.send(&device, message);
        let bytes = next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
        let (r, _) = RgfxPipelineReflection::read_from_prefix(&bytes).unwrap();
        assert_eq!(r.status, RGFX_PIPELINE_OK);
        let at = RGFX_PIPELINE_REFLECTION_KEY_OFFSET as usize;
        let keyed = r.flags & RGFX_PIPELINE_REFLECT_KEYED != 0;
        assert_eq!(r.header.size as usize, if keyed { at + 32 } else { at });
        keyed.then(|| <[u8; 32]>::try_from(&bytes[at..at + 32]).unwrap())
    };

    let first = reply(compute(obj(1, 12), obj(1, 10))).expect("a keyed library's create is keyed");
    let second = reply(compute(obj(2, 12), obj(2, 10)));
    assert_eq!(
        second,
        Some(first),
        "two processes' equal creates have one key"
    );
    let drawn = reply(render(obj(1, 13), obj(1, 10))).expect("a render create is keyed");
    assert_ne!(drawn, first);
    assert_eq!(
        reply(compute(obj(1, 14), obj(1, 11))),
        None,
        "a library held under no key"
    );
    assert_eq!(
        reply(compute_pipeline_create(obj(1, 15), obj(1, 10))),
        None,
        "not asked"
    );
}

/// A create whose key is not the one the host computes from its bytes makes the library for its
/// request, and keeps it under no key: neither key finds it
#[test]
fn a_library_with_a_wrong_key_is_not_kept() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let (bytes, key) = keyed_metallib();
    let mut wrong = key;
    wrong[0] ^= 1;
    assert_eq!(
        answered(
            &device,
            &mut guest,
            keyed_library_create(obj(1, 10), &bytes, Some(wrong))
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(device.decoder_object_count(), 1);
    for key in [wrong, key] {
        assert_eq!(
            answered(
                &device,
                &mut guest,
                library_lookup(obj(2, 10), bytes.len(), key)
            ),
            RGFX_STATUS_NOT_FOUND
        );
    }
    // Bytes with no key are made, and kept under none either.
    assert_eq!(
        answered(
            &device,
            &mut guest,
            keyed_library_create(obj(1, 11), &bytes, None)
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(2, 10), bytes.len(), key)
        ),
        RGFX_STATUS_NOT_FOUND
    );
    assert_eq!(library_makes(&platform), 2);
}

/// A library of at least `KEY_BESIDE_MIN` bytes has its key hashed on a thread of its own beside
/// the platform's make of it, and is stored and answered once both are done, as one hashed first
/// is: sent as the bundle sends a large library, in a chunk from its process's block, it is kept
/// under its key by the time its create is answered, so another process's lookup right after
/// finds it with nothing made again; one sent with another key is made and kept under none.
#[test]
fn a_large_library_keyed_beside_its_make_is_kept_under_its_key_when_answered() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let bitcode: Vec<u8> = (0..decode::TEST_KEY_BESIDE_MIN + 4096)
        .map(|i| (i % 251) as u8)
        .collect();
    let half = bitcode.len() / 2;
    let len = |n: usize| u64::try_from(n).expect("a length");
    let bytes = decode::test_metallib(
        &bitcode,
        &[
            (0, len(half), decode::test_sha(&bitcode[..half])),
            (
                len(half),
                len(bitcode.len() - half),
                decode::test_sha(&bitcode[half..]),
            ),
        ],
    );
    assert!(bytes.len() >= decode::TEST_KEY_BESIDE_MIN);
    let key = decode::test_key(&bytes).expect("the large library's key");
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const AT: u64 = BLOCK + 0x1000;
    // SAFETY: as `Guest`'s helpers; the span lies in the region.
    unsafe { guest.write(AT as usize, &bytes) };
    guest.send(&device, block_grant(1, BLOCK, 0x4_0000));
    let create = |obj_id: u64, key: [u8; 32]| {
        RgfxLibraryFromRegion {
            header: RgfxMsgHeader::of(RGFX_CMD_LIBRARY_FROM_REGION, 0, 0),
            obj_id,
            region_offset: AT,
            byte_length: len(bytes.len()),
            total_length: len(bytes.len()),
            chunk_offset: 0,
            ack_offset: BLOCK,
            ack_value: 7,
            flags: RGFX_LIBRARY_FLAG_KEYED,
            key,
            ..RgfxLibraryFromRegion::default()
        }
        .as_bytes()
        .to_vec()
    };
    assert_eq!(
        answered(&device, &mut guest, create(obj(1, 10), key)),
        RGFX_STATUS_OK
    );
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(2, 10), bytes.len(), key)
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(library_makes(&platform), 1);
    // Another key: made, and kept under neither.
    let mut wrong = key;
    wrong[0] ^= 1;
    assert_eq!(
        answered(&device, &mut guest, create(obj(1, 11), wrong)),
        RGFX_STATUS_OK
    );
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(2, 11), bytes.len(), wrong)
        ),
        RGFX_STATUS_NOT_FOUND
    );
    assert_eq!(library_makes(&platform), 2);
}

/// A library whose tags the host cannot vouch for (Core Image's: they are no SHA-256 of their
/// bitcode) is kept under the key of its whole bytes instead of the guest's: a lookup of the
/// guest's key misses, one of the whole bytes' key, from another process, finds it with nothing
/// made again
#[test]
fn a_library_the_host_cannot_vouch_for_is_kept_under_its_whole_bytes() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let bitcode = b"one module for every function";
    let len = u64::try_from(bitcode.len()).expect("its length");
    let bytes = decode::test_metallib(
        bitcode,
        &[
            (0, len, decode::test_sha(b"not its bitcode")),
            (0, len, decode::test_sha(b"not its bitcode")),
        ],
    );
    assert_eq!(decode::test_key(&bytes), None);
    let whole = decode::test_whole_key(&bytes).expect("the whole bytes' key");
    // The guest's key: the content key it computes, which the host cannot vouch for.
    let mut guest_key = whole;
    guest_key[0] ^= 1;
    assert_eq!(
        answered(
            &device,
            &mut guest,
            keyed_library_create(obj(1, 10), &bytes, Some(guest_key))
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(2, 10), bytes.len(), guest_key)
        ),
        RGFX_STATUS_NOT_FOUND
    );
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(2, 11), bytes.len(), whole)
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(library_makes(&platform), 1);
    // Unkeyed bytes are kept under no key, the whole bytes' neither.
    assert_eq!(
        answered(
            &device,
            &mut guest,
            keyed_library_create(obj(1, 12), &bytes, None)
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(library_makes(&platform), 2);
}

/// A library no id names any more stays in the cache: after its process closes, the next
/// process's lookup still finds it
#[test]
fn a_released_library_stays_in_the_cache() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let (bytes, key) = keyed_metallib();
    assert_eq!(
        answered(
            &device,
            &mut guest,
            keyed_library_create(obj(1, 10), &bytes, Some(key))
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(
        answered(&device, &mut guest, context_close(1)),
        RGFX_STATUS_OK
    );
    assert_eq!(device.decoder_object_count(), 0);
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(2, 10), bytes.len(), key)
        ),
        RGFX_STATUS_OK
    );
    assert_eq!(library_makes(&platform), 1);
    assert_eq!(device.decoder_object_count(), 1);
}

/// A display command behind a library create on ring 0 is answered while the library is made
#[test]
fn a_display_command_behind_a_slow_library_create_is_answered() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    device.control.pool.hold();
    guest.send(&device, library_create(obj(1, 10)));
    let create = guest.seqno;
    guest.send(
        &device,
        RgfxMsgHeader::of(RGFX_CMD_GET_DISPLAYS, 0, 0)
            .as_bytes()
            .to_vec(),
    );
    let displays = next_event(&mut guest, RGFX_EVT_DISPLAYS);
    let (header, _) = RgfxMsgHeader::read_from_prefix(&displays).unwrap();
    assert_eq!(header.seqno, guest.seqno);
    assert_eq!(device.decoder_object_count(), 0);

    device.control.pool.release();
    let done = RgfxComplete::read_from_bytes(&next_event(&mut guest, RGFX_EVT_COMPLETE)).unwrap();
    assert_eq!(done.header.seqno, create);
    assert_eq!(done.status, RGFX_STATUS_OK);
    assert_eq!(device.decoder_object_count(), 1);
}

/// The events of ring 0's completion ring until `n` have come, by type.
fn events(guest: &mut Guest, n: usize) -> Vec<(u32, Vec<u8>)> {
    (0..n)
        .map(|_| {
            let bytes = guest.event().expect("an event on ring 0");
            let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
            (header.r#type, bytes)
        })
        .collect()
}

/// A pipeline create that names a library still being made is prepared at once, ring 0 going on,
/// and compiles once the library is made
#[test]
fn a_pipeline_naming_a_pending_library_waits_for_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    device.control.pool.hold();
    guest.send(&device, library_create(obj(1, 10)));
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    let pipeline = guest.seqno;
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(library_makes(&platform), 0);

    device.control.pool.release();
    let mut got = events(&mut guest, 2);
    got.sort_by_key(|(r#type, _)| *r#type);
    assert_eq!(got[0].0, RGFX_EVT_COMPLETE);
    assert_eq!(
        RgfxComplete::read_from_bytes(&got[0].1).unwrap().status,
        RGFX_STATUS_OK
    );
    assert_eq!(got[1].0, RGFX_EVT_PIPELINE_REFLECTION);
    let reflection = RgfxPipelineReflection::read_from_bytes(&got[1].1).unwrap();
    assert_eq!(reflection.header.seqno, pipeline);
    assert_eq!(reflection.status, RGFX_PIPELINE_OK);
    assert_eq!(device.decoder_object_count(), 2);
}

/// An `OBJECT_DESTROY` of a library still being made keeps ring order: the pipeline created from
/// it before the destroy compiles with it, the one after is refused and answered at once, and the
/// library is not stored
#[test]
fn a_destroy_of_a_pending_library_keeps_the_pipeline_before_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    device.control.pool.hold();
    guest.send(&device, library_create(obj(1, 10)));
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    guest.send(&device, object_destroy(obj(1, 10)));
    // A pipeline create after the destroy names no library.
    guest.send(&device, compute_pipeline_create(obj(1, 12), obj(1, 10)));
    guest.send(&device, library_lookup(obj(1, 0xfff), 0, [0xee; 32]));
    let refused = next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    let refused = RgfxPipelineReflection::read_from_bytes(&refused).unwrap();
    assert_eq!(refused.obj_id, obj(1, 12));
    assert_eq!(refused.status, RGFX_PIPELINE_REFUSED);
    next_event(&mut guest, RGFX_EVT_COMPLETE);
    device.control.pool.release();
    let got = events(&mut guest, 2);
    let reflection = got
        .iter()
        .find(|(r#type, _)| *r#type == RGFX_EVT_PIPELINE_REFLECTION)
        .map(|(_, bytes)| RgfxPipelineReflection::read_from_bytes(bytes).unwrap())
        .expect("the pipeline's reflection");
    assert_eq!(reflection.obj_id, obj(1, 11));
    assert_eq!(reflection.status, RGFX_PIPELINE_OK);
    assert!(guest.quiet_for(200), "a third event");
    assert_eq!(device.decoder_object_count(), 1);
}

/// A pipeline create larger than ring 0 itself, in a block of its process's, makes its pipeline and
/// is answered as one the ring carries. And a reference to a block that holds no such message is
/// answered with what the guest's kext waits for of the message's type, a refusal: none leaves its
/// process waiting.
#[test]
fn a_create_too_large_for_the_ring_is_taken_from_its_block() {
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const SIZE: u64 = 0x4_0000;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let offered = device.mmio_read(RGFX_REG_FEATURES_EXT.into());
    assert_ne!(offered & RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK, 0);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    guest.send(&device, block_grant(1, BLOCK, SIZE));

    // Bytes no field names make it as long as one of hundreds of linked functions is.
    let mut create = compute_pipeline_create(obj(1, 11), obj(1, 10));
    create.resize(4 * RGFX_CONTROL_RING_DATA_SIZE as usize, 0);
    let (mut head, _) = RgfxComputePipelineCreate::read_from_prefix(&create).unwrap();
    head.header.size = create.len() as u32;
    create[..size_of::<RgfxComputePipelineCreate>()].copy_from_slice(head.as_bytes());
    // SAFETY: as `Guest`'s helpers; the block lies in the region.
    unsafe { guest.write(BLOCK as usize, &create) };
    let reference = RgfxMessageInBlock {
        header: RgfxMsgHeader::of(RGFX_CMD_MESSAGE_IN_BLOCK, 0, 0),
        obj_id: obj(1, 11),
        region_offset: BLOCK,
        byte_length: create.len() as u64,
        message_type: RGFX_CMD_COMPUTE_PIPELINE_CREATE,
        ..RgfxMessageInBlock::default()
    };
    guest.send(&device, reference.as_bytes().to_vec());
    let bytes = next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    let reflection = RgfxPipelineReflection::read_from_bytes(&bytes).unwrap();
    assert_eq!(reflection.header.seqno, guest.seqno);
    assert_eq!(reflection.obj_id, obj(1, 11));
    assert_eq!(reflection.status, RGFX_PIPELINE_OK);
    assert_eq!(device.decoder_object_count(), 2);

    for (message_type, answer) in [
        (
            RGFX_CMD_RENDER_PIPELINE_CREATE,
            RGFX_EVT_PIPELINE_REFLECTION,
        ),
        (
            RGFX_CMD_MESH_RENDER_PIPELINE_CREATE,
            RGFX_EVT_PIPELINE_REFLECTION,
        ),
        (
            RGFX_CMD_COMPUTE_PIPELINE_CREATE,
            RGFX_EVT_PIPELINE_REFLECTION,
        ),
        (
            RGFX_CMD_FUNCTION_HANDLE_CREATE,
            RGFX_EVT_FUNCTION_POINTER_STATE,
        ),
        (RGFX_CMD_RATE_MAP_CREATE, RGFX_EVT_RATE_MAP_STATE),
        (RGFX_CMD_RATE_MAP_RESET, RGFX_EVT_RATE_MAP_STATE),
        (RGFX_CMD_ARGUMENT_LAYOUT, RGFX_EVT_COMPLETE),
    ] {
        let missing = RgfxMessageInBlock {
            obj_id: obj(1, 12),
            message_type,
            ..reference
        };
        guest.send(&device, missing.as_bytes().to_vec());
        let bytes = next_event(&mut guest, answer);
        let (header, rest) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
        assert_eq!(header.seqno, guest.seqno, "{message_type:#x}");
        // The reflection alone names its object: the others' status comes first.
        let status = if answer == RGFX_EVT_PIPELINE_REFLECTION {
            assert_eq!(rest[..8], obj(1, 12).to_le_bytes(), "{message_type:#x}");
            RgfxPipelineReflection::read_from_bytes(&bytes)
                .unwrap()
                .status
        } else {
            u32::from_le_bytes(rest[..4].try_into().unwrap())
        };
        assert_ne!(status, RGFX_STATUS_OK, "{message_type:#x}");
    }
    assert_eq!(device.decoder_object_count(), 2);
}

/// A pipeline create refused at its op is answered at once, refused, as its process waits for the
/// reply: one naming another process's library, and one whose function name lies outside it
#[test]
fn a_pipeline_create_refused_at_its_op_is_answered_at_once() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    // A function name past the message's end.
    let mut malformed = compute_pipeline_create(obj(1, 12), obj(1, 10));
    let (mut head, _) = RgfxComputePipelineCreate::read_from_prefix(&malformed).unwrap();
    head.name_len = 0x1_0000;
    malformed[..size_of::<RgfxComputePipelineCreate>()].copy_from_slice(head.as_bytes());
    for (create, obj_id) in [
        (compute_pipeline_create(obj(2, 11), obj(1, 10)), obj(2, 11)),
        (render_pipeline_create(obj(2, 13), obj(1, 10)), obj(2, 13)),
        (malformed, obj(1, 12)),
    ] {
        guest.send(&device, create);
        let bytes = next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
        let reflection = RgfxPipelineReflection::read_from_bytes(&bytes).unwrap();
        assert_eq!(reflection.header.seqno, guest.seqno);
        assert_eq!(reflection.obj_id, obj_id);
        assert_eq!(reflection.status, RGFX_PIPELINE_REFUSED);
    }
    // Only the library.
    assert_eq!(device.decoder_object_count(), 1);
}

/// A process's command buffer names only its own objects, and runs only on the queue whose ring
/// carried it: one naming another process's pipeline, and one naming another process's queue,
/// each fail; a queue's ring carries nothing but command buffers; and the other process's objects
/// are untouched
#[test]
fn a_command_buffer_names_only_its_own_process_s_objects() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT_1: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_1: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const SUBMIT_2: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4_0000;
    const COMPLETE_2: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x6_0000;
    const RING_DATA: u32 = 0x1_0000;
    for (context, submit, complete) in [(1, SUBMIT_1, COMPLETE_1), (2, SUBMIT_2, COMPLETE_2)] {
        assert_eq!(
            create_queue(
                &device,
                &mut guest,
                context,
                1,
                (submit, complete),
                RING_DATA,
                0
            ),
            RGFX_STATUS_OK
        );
    }
    make_library(&device, &mut guest, obj(1, 10));
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);

    let mut ring = QueueRing::new(&device, SUBMIT_2, COMPLETE_2, u64::from(RING_DATA));
    for (cb, message) in [
        (100, compute_command_buffer(obj(2, 1), 100, obj(1, 11))),
        (101, command_buffer(obj(1, 1), 101)),
    ] {
        ring.send(&device, message);
        assert!(
            complete_until_event(&platform, &mut ring),
            "command buffer {cb} was not answered"
        );
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!(done.cb_obj_id, cb);
        assert_ne!(done.status, RGFX_CB_OK, "command buffer {cb} ran");
    }
    // A queue's ring carries only command buffers: a destroy or a create on it, which would pass
    // the kext by, is refused there. Process 2's own empty buffer behind them shows they were
    // taken.
    ring.send(&device, object_destroy(obj(1, 11)));
    ring.send(&device, library_create(obj(2, 30)));
    ring.send(&device, command_buffer(obj(2, 1), 103));
    assert!(complete_until_event(&platform, &mut ring));
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (103, RGFX_CB_OK));
    assert_eq!(library_makes(&platform), 1);
    // Process 1's own buffer on its own queue still runs with its pipeline.
    let mut ring1 = QueueRing::new(&device, SUBMIT_1, COMPLETE_1, u64::from(RING_DATA));
    ring1.send(&device, compute_command_buffer(obj(1, 1), 102, obj(1, 11)));
    assert!(complete_until_event(&platform, &mut ring1));
    let done = RgfxCbComplete::read_from_bytes(&ring1.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (102, RGFX_CB_OK));
}

/// A create the kext posted but whose answer it gave up on is destroyed right behind it, and the
/// process makes it again under a new id: the device then holds the retry alone, though the
/// first was still being made when its destroy came
#[test]
fn a_timed_out_create_s_destroy_leaves_only_the_retry() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    device.control.pool.hold();
    guest.send(&device, library_create(obj(1, 10)));
    guest.send(&device, object_destroy(obj(1, 10)));
    guest.send(&device, library_create(obj(1, 11)));
    let retry = guest.seqno;
    device.control.pool.release();
    let got = events(&mut guest, 2);
    assert!(got.iter().all(|(r#type, _)| *r#type == RGFX_EVT_COMPLETE));
    let retried = got
        .iter()
        .map(|(_, bytes)| RgfxComplete::read_from_bytes(bytes).unwrap())
        .find(|c| c.header.seqno == retry)
        .expect("the retry's answer");
    assert_eq!(retried.status, RGFX_STATUS_OK);
    assert_eq!(library_makes(&platform), 2);
    assert_eq!(device.decoder_object_count(), 1);
    // The retry's id names the library; the destroyed one's names nothing.
    guest.send(&device, compute_pipeline_create(obj(1, 12), obj(1, 11)));
    let ok = RgfxPipelineReflection::read_from_bytes(&next_event(
        &mut guest,
        RGFX_EVT_PIPELINE_REFLECTION,
    ))
    .unwrap();
    assert_eq!(ok.status, RGFX_PIPELINE_OK);
    guest.send(&device, compute_pipeline_create(obj(1, 13), obj(1, 10)));
    let refused = RgfxPipelineReflection::read_from_bytes(&next_event(
        &mut guest,
        RGFX_EVT_PIPELINE_REFLECTION,
    ))
    .unwrap();
    assert_eq!(refused.status, RGFX_PIPELINE_REFUSED);
}

/// A `BLOCK_RELEASE` of context `context`'s block of `size` bytes at `offset`, as the kext posts
/// it.
fn block_release(context: u32, offset: u64, size: u64) -> Vec<u8> {
    RgfxBlockRelease {
        header: RgfxMsgHeader::of(RGFX_CMD_BLOCK_RELEASE, 0, 0),
        context,
        flags: 0,
        offset,
        size,
    }
    .as_bytes()
    .to_vec()
}

/// A `BLOCK_GRANT` of the region block of `size` bytes at `offset` to context `context`, as the
/// kext posts it.
fn block_grant(context: u32, offset: u64, size: u64) -> Vec<u8> {
    let mut grant = block_release(context, offset, size);
    grant[0..4].copy_from_slice(&RGFX_CMD_BLOCK_GRANT.to_le_bytes());
    grant
}

/// A `BLOCK_SHARE` by context `context` of the shared block of `size` bytes at `offset`, or, where
/// not `holds`, its `BLOCK_UNSHARE`, as the kext posts them.
fn block_share(context: u32, offset: u64, size: u64, holds: bool) -> Vec<u8> {
    let r#type = if holds {
        RGFX_CMD_BLOCK_SHARE
    } else {
        RGFX_CMD_BLOCK_UNSHARE
    };
    let mut share = block_release(context, offset, size);
    share[0..4].copy_from_slice(&r#type.to_le_bytes());
    share
}

/// A 16x16 RGBA8 `Managed` texture over the bytes of the Shared buffer `cpu`.
fn managed_texture(obj_id: u64, resource_id: u64, cpu: u64) -> Vec<u8> {
    let (texture, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
    let mut create = RgfxManagedTextureCreate::default();
    create.header.r#type = RGFX_CMD_MANAGED_TEXTURE_CREATE;
    create.obj_id = obj_id;
    create.resource_id = resource_id;
    create.cpu_buffer_obj_id = cpu;
    (
        create.bytes_per_block,
        create.block_width,
        create.block_height,
    ) = (4, 1, 1);
    create.flags = RGFX_MANAGED_TEXTURE_LINEAR;
    create.desc = RgfxTextureDescriptor {
        pixel_format: 70,
        texture_type: 2,
        width: 16,
        height: 16,
        depth: 1,
        mipmap_level_count: 1,
        array_length: 1,
        sample_count: 1,
        options: 1 << 4,
        ..texture.desc
    };
    create.as_bytes().to_vec()
}

/// A `BUFFER_OVER_HOST_MEMORY` of `length` bytes at region offset `offset`.
fn buffer_over_host_memory(obj_id: u64, offset: u64, length: u64) -> Vec<u8> {
    RgfxBufferOverHostMemory {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_OVER_HOST_MEMORY, 0, 0),
        obj_id,
        region_offset: offset,
        length,
        ..RgfxBufferOverHostMemory::default()
    }
    .as_bytes()
    .to_vec()
}

/// A `TEXTURE_FROM_BUFFER`: a 64x64 BGRA8 texture at resource id `resource_id` over the start of
/// `buffer`.
fn texture_from_buffer(obj_id: u64, resource_id: u64, buffer: u64) -> Vec<u8> {
    let (create, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
    RgfxTextureFromBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_FROM_BUFFER, 0, 0),
        obj_id,
        resource_id,
        buffer_obj_id: buffer,
        offset: 0,
        bytes_per_row: 256,
        desc: create.desc,
    }
    .as_bytes()
    .to_vec()
}

/// A `LINEAR_TEXTURE_FROM_BUFFER` is made over its buffer as a `TEXTURE_FROM_BUFFER` is, at the
/// offset and with the bytes per row the guest asked, and lies in the buffer's block as any
/// texture over a buffer does
#[test]
fn a_linear_texture_is_made_as_any_over_a_buffer() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    guest.send(&device, block_grant(1, BLOCK, SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    guest.send(&device, buffer_over_host_memory(obj(1, 1), BLOCK, 0x8000));
    let (create, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
    let linear = RgfxLinearTextureFromBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, 0, 0),
        obj_id: obj(1, 2),
        resource_id: 1,
        buffer_obj_id: obj(1, 1),
        offset: 0x1000,
        bytes_per_row: 256,
        bytes_per_image: 0x4000,
        desc: RgfxTextureDescriptor {
            texture_type: 2,
            width: 16,
            height: 16,
            ..create.desc
        },
    };
    guest.send(&device, linear.as_bytes().to_vec());
    // The block holds the texture until it goes.
    let status = answered(&device, &mut guest, block_release(1, BLOCK, SIZE));
    assert_eq!(
        status, RGFX_STATUS_REFUSED,
        "the buffer and its texture lie in it"
    );
    assert_eq!(device.decoder_object_count(), 2);
    let calls = platform
        .call_log()
        .calls_to("newTextureWithDescriptor:offset:bytesPerRow:");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].args[1..], [Arg::U64(0x1000), Arg::U64(256)]);
}

/// A `PAGES_BUFFER_ADDRESS` of a buffer a `BUFFER_OVER_HOST_MEMORY` made, posted right after the
/// create on ring 0 (as the guest's bundle asks of its copy reserve, which names no address of
/// its own), is carried out after it: `OK` and the address the host gave it. One whose create the
/// host refused answers `REFUSED`, so the guest learns what it would otherwise never learn, that
/// every use of the buffer would be dropped; an id of nothing answers `NOT_FOUND`.
#[test]
fn a_region_buffer_s_address_is_answered_after_its_create() {
    use reims_vgpu_vulkan::core::testkit::Step;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x2_0000;
    guest.send(&device, block_grant(1, BLOCK, SIZE));
    let address_of = |obj_id| {
        RgfxPagesBufferAddress {
            header: RgfxMsgHeader::of(RGFX_CMD_PAGES_BUFFER_ADDRESS, 0, 0),
            obj_id,
        }
        .as_bytes()
        .to_vec()
    };
    let ask = |guest: &mut Guest, obj_id| {
        guest.send(&device, address_of(obj_id));
        let asked = guest.seqno;
        let answer = RgfxPagesAnswer::read_from_bytes(&guest.event().expect("an answer")).unwrap();
        assert_eq!(
            (answer.header.r#type, answer.header.seqno),
            (RGFX_EVT_COMPLETE, asked)
        );
        (answer.status, answer.gpu_address)
    };
    // Made, at the host's address: the ask right behind the create finds it.
    guest.send(&device, buffer_over_host_memory(obj(1, 1), BLOCK, 0x1_0000));
    let (status, address) = ask(&mut guest, obj(1, 1));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_ne!(address, 0, "the host's own address");
    #[cfg(not(windows))]
    assert_eq!(device.decoder_gpu_address(obj(1, 1)), Some(address));
    // Refused by the platform: REFUSED, and 0.
    platform
        .script()
        .push("newBufferWithDescriptor:", Step::Nil);
    guest.send(
        &device,
        buffer_over_host_memory(obj(1, 2), BLOCK + 0x1_0000, 0x1_0000),
    );
    assert_eq!(ask(&mut guest, obj(1, 2)), (RGFX_STATUS_REFUSED, 0));
    // An id of nothing.
    assert_eq!(ask(&mut guest, obj(1, 3)), (RGFX_STATUS_NOT_FOUND, 0));

    // A Private buffer's and a Private heap's, which the guest asks for where it had no Private
    // block to pick an address in: the address it lies at, and 0 for one the platform refused.
    guest.send(&device, buffer_create(obj(1, 4)));
    guest.send(&device, heap_create(obj(1, 6)));
    for obj_id in [obj(1, 4), obj(1, 6)] {
        let (status, address) = ask(&mut guest, obj_id);
        assert_eq!(status, RGFX_STATUS_OK);
        assert_ne!(address, 0);
        #[cfg(not(windows))]
        assert_eq!(device.decoder_gpu_address(obj_id), Some(address));
    }
    platform
        .script()
        .push("newBufferWithDescriptor:", Step::Nil);
    guest.send(&device, buffer_create(obj(1, 5)));
    assert_eq!(ask(&mut guest, obj(1, 5)), (RGFX_STATUS_REFUSED, 0));
    platform.script().push("newHeapWithDescriptor:", Step::Nil);
    guest.send(&device, heap_create(obj(1, 7)));
    assert_eq!(ask(&mut guest, obj(1, 7)), (RGFX_STATUS_REFUSED, 0));
    // Another process's buffer.
    assert_eq!(ask(&mut guest, obj(2, 4)), (RGFX_STATUS_NOT_FOUND, 0));
}

/// The memory the platform's device has left for the guest stands in ring 0's header once the
/// control thread has found the ring empty (`memory_room`: MiB, plus 1). A guest that finds little
/// left asks behind a texture's create, with `PAGES_BUFFER_ADDRESS`, whether the texture was made:
/// `OK` with no address, and `REFUSED` where the platform had no memory for it
#[test]
fn a_guest_told_of_little_memory_learns_whether_a_texture_was_made() {
    use reims_vgpu_vulkan::core::testkit::Step;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let ask = |guest: &mut Guest, obj_id| {
        let m = RgfxPagesBufferAddress {
            header: RgfxMsgHeader::of(RGFX_CMD_PAGES_BUFFER_ADDRESS, 0, 0),
            obj_id,
        };
        guest.send(&device, m.as_bytes().to_vec());
        let answer = RgfxPagesAnswer::read_from_bytes(&guest.event().expect("an answer")).unwrap();
        (answer.status, answer.gpu_address)
    };
    guest.send(&device, resource_id_chunk(1, 0));
    guest.send(&device, texture_create(obj(1, 1), 1));
    assert_eq!(ask(&mut guest, obj(1, 1)), (RGFX_STATUS_OK, 0));
    platform
        .script()
        .push("newTextureWithDescriptor:", Step::OutOfMemory);
    guest.send(&device, texture_create(obj(1, 2), 2));
    assert_eq!(ask(&mut guest, obj(1, 2)), (RGFX_STATUS_REFUSED, 0));
    let at =
        RGFX_CONTROL_SUBMIT_OFFSET as usize + std::mem::offset_of!(RgfxRingHeader, memory_room);
    // SAFETY: the region is the device's, mapped while it lives, and `memory_room` a word of the
    // control submission ring's header, which the host writes atomically.
    let word = unsafe { AtomicU32::from_ptr(device.region_base().add(at).cast()) };
    let told = || word.load(Ordering::Acquire);
    let room = u32::try_from(crate::platform::FAKE_MEMORY_ROOM >> 20).unwrap() + 1;
    assert!(eventually(|| told() == room), "{} told, not {room}", told());
    // A restored header holds the word of the host the VM was saved on: the device has told its
    // own by the time it goes on.
    for _ in 0..50 {
        device.quiesce().unwrap();
        word.store(7, Ordering::Release);
        device.unquiesce();
        assert_eq!(told(), room);
    }
    // A reset leaves none of the guest before it, until the next has been taken from.
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(told(), 0);
}

/// A `TEXTURE_FROM_BUFFER` of more than one level, WindowServer's 54 x 54 BGRA8 of 6 levels at
/// 256 bytes a row, is made by the platform's tiled form with the offset and the bytes per row
/// the guest asked, and one of one level by the public form
#[test]
fn a_texture_of_more_levels_over_a_buffer_is_made_by_the_platform_s_tiled_form() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    guest.send(&device, block_grant(1, BLOCK, SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    guest.send(&device, buffer_over_host_memory(obj(1, 1), BLOCK, 0x8000));
    let (mut tiled, _) =
        RgfxTextureFromBuffer::read_from_prefix(&texture_from_buffer(obj(1, 2), 1, obj(1, 1)))
            .unwrap();
    tiled.offset = 0x4000;
    tiled.desc = RgfxTextureDescriptor {
        width: 54,
        height: 54,
        mipmap_level_count: 6,
        usage: 1,
        ..tiled.desc
    };
    guest.send(&device, tiled.as_bytes().to_vec());
    guest.send(&device, texture_from_buffer(obj(1, 3), 2, obj(1, 1)));
    // The block holds the buffer and both textures until they go.
    let status = answered(&device, &mut guest, block_release(1, BLOCK, SIZE));
    assert_eq!(status, RGFX_STATUS_REFUSED, "the buffer and its textures");
    assert_eq!(device.decoder_object_count(), 3);
    let log = platform.call_log();
    let tiled = log.calls_to("newTiledTextureWithDescriptor:offset:bytesPerRow:");
    assert_eq!(tiled.len(), 1);
    assert_eq!(tiled[0].args[1..], [Arg::U64(0x4000), Arg::U64(256)]);
    let public = log.calls_to("newTextureWithDescriptor:offset:bytesPerRow:");
    assert_eq!(public.len(), 1, "the one of one level");
    assert_eq!(public[0].args[1..], [Arg::U64(0), Arg::U64(256)]);
}

/// A texture's `TEXTURE_DID_MODIFY_DATA` on ring 0 reaches the platform before a command buffer
/// its process commits after it on a queue's own ring, as a `Managed` range does: the texture's
/// `didModifyData` comes before the buffer's commit, so a mipmapped texture over a buffer takes
/// the bytes again at its first use there; one naming no texture reaches no platform call
#[test]
fn a_texture_s_modified_data_is_carried_out_before_a_later_command_buffer() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    guest.send(&device, resource_id_chunk(1, 0));
    guest.send(&device, buffer_over_host_memory(obj(1, 2), BLOCK, 0x8000));
    let (mut tiled, _) =
        RgfxTextureFromBuffer::read_from_prefix(&texture_from_buffer(obj(1, 3), 1, obj(1, 2)))
            .unwrap();
    tiled.desc = RgfxTextureDescriptor {
        width: 54,
        height: 54,
        mipmap_level_count: 6,
        usage: 1,
        ..tiled.desc
    };
    guest.send(&device, tiled.as_bytes().to_vec());
    let modified = |obj_id: u64| RgfxTextureDidModifyData {
        header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_DID_MODIFY_DATA, 0, 0),
        obj_id,
    };
    guest.send(&device, modified(obj(1, 2)).as_bytes().to_vec());
    guest.send(&device, modified(obj(1, 3)).as_bytes().to_vec());
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(1, 1), 100));
    committed(&platform, 1);
    let calls = platform.call_log().calls();
    let at = |sel: &str| calls.iter().position(|c| c.sel == sel);
    let did = at("didModifyData").expect("no didModifyData");
    assert!(did < at("commit").expect("no commit"));
    assert_eq!(
        platform.call_log().calls_to("didModifyData").len(),
        1,
        "the buffer's is no texture's"
    );
}

/// Whether ring 0's completion ring stays without a new event for about 100 ms.
fn quiet(guest: &Guest) -> bool {
    std::thread::sleep(Duration::from_millis(100));
    // SAFETY: as `Guest`'s helpers.
    unsafe { guest.load_u64(RGFX_CONTROL_COMPLETE_OFFSET as usize) == guest.consumed }
}

/// The `COMPLETE` of ring-0 command `seqno`, the next event: its status.
fn answer_of(guest: &mut Guest, seqno: u64) -> u32 {
    let complete = RgfxComplete::read_from_bytes(&next_event(guest, RGFX_EVT_COMPLETE)).unwrap();
    assert_eq!(complete.header.seqno, seqno);
    complete.status
}

/// How many times [`eventually`] polls, a millisecond's sleep apart, for a state the device's
/// own threads reach: at least a minute, since a loaded host starves those threads for seconds
/// (a present's wait was not seen within 2,000 polls, 2.2 s and 3.3 s, on a host beside other
/// lanes' builds, where the test passes in under 0.4 s alone). A test that passes polls only
/// until the state holds.
pub(crate) const PATIENCE: u32 = 60_000;

/// Polls `done` until it holds, [`PATIENCE`] times at most: whether it held. The decoder's tests
/// wait with it too.
pub(crate) fn eventually(mut done: impl FnMut() -> bool) -> bool {
    for _ in 0..PATIENCE {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    done()
}

/// Runs `run` while a thread of the test's completes each command buffer committed on `p`
/// meanwhile, in commit order, as a GPU done with its work: the `n`th it completes (from 0) with
/// status Error and Metal's internal error (`MTLCommandBufferErrorInternal`, 1) where `errs(n)`,
/// else Completed, its wait returning either way. `p`'s world completes no buffer at its commit
/// (no auto-complete). The thread stops once `run` returns or panics. The video arms' tests of a
/// pass or copy that ended in an error use it.
pub(crate) fn completing<T>(
    p: &FakePlatform,
    errs: impl Fn(usize) -> bool + Sync,
    run: impl FnOnce() -> T,
) -> T {
    use reims_vgpu_vulkan::core::platform::types::NsErrorText;
    /// Stops the thread as `run` ends, a panic of its included: the scope joins the thread
    /// before it hands the panic on.
    struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let world = Arc::clone(p.world());
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut n = 0;
            while !done.load(Ordering::SeqCst) {
                for id in world.committed() {
                    let (status, error) = match errs(n) {
                        true => {
                            let error = NsErrorText {
                                domain: "MTLCommandBufferErrorDomain".to_owned(),
                                code: 1,
                                description: "Internal Error".to_owned(),
                            };
                            (CommandBufferStatus::ERROR, Some(error))
                        }
                        false => (CommandBufferStatus::COMPLETED, None),
                    };
                    if world.complete(id, status, error, CompleteOn::Caller) {
                        n += 1;
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let _stop = Stop(&done);
        run()
    })
}

unsafe extern "C" {
    /// The C library's `exit`, which runs the exit handlers ([`host_exit`]).
    #[link_name = "exit"]
    fn c_exit(status: i32) -> !;
}

/// Ends a test's child as a host ends: through the C library's `exit`, which runs the exit
/// handlers, the exit gate's hook among them (`reims_vgpu_vulkan::exit_gate`). That is what
/// `std::process::exit` calls on Unix; on Windows it calls `ExitProcess`, which runs none of them,
/// where QEMU ends through the C library's.
pub(crate) fn host_exit(status: i32) -> ! {
    // SAFETY: the C library's exit, which never returns.
    unsafe { c_exit(status) }
}

/// Waits ([`eventually`]) for the platform to hold `n` committed command buffers not yet
/// completed; their ids, in commit order.
fn committed(platform: &FakePlatform, n: usize) -> Vec<ObjId> {
    let mut ids = Vec::new();
    let held = eventually(|| {
        ids = platform.world().committed();
        ids.len() == n
    });
    assert!(held, "{n} command buffers were not committed");
    ids
}

/// A block is given out again only once nothing the host holds lies in it: its release is refused
/// while a buffer over it lives, and still while a texture made over that buffer lives after the
/// buffer's destroy; once both are destroyed it is answered OK. A block nothing lies in is
/// released at once, whatever lies in the blocks beside it. Only the process the kext granted a
/// block places objects over it
#[test]
fn a_block_is_released_only_once_nothing_lies_in_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    guest.send(&device, block_grant(1, BLOCK, SIZE));
    guest.send(&device, block_grant(1, BLOCK + SIZE, SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    // Process 2's buffer over process 1's block is refused.
    guest.send(&device, buffer_over_host_memory(obj(2, 1), BLOCK, 0x4000));
    guest.send(&device, buffer_over_host_memory(obj(1, 1), BLOCK, 0x4000));
    guest.send(&device, texture_from_buffer(obj(1, 2), 1, obj(1, 1)));
    let status = answered(&device, &mut guest, block_release(1, BLOCK + SIZE, SIZE));
    assert_eq!(status, RGFX_STATUS_OK, "the block beside them");
    assert_eq!(
        device.decoder_object_count(),
        2,
        "process 2's buffer was made"
    );
    let status = answered(&device, &mut guest, block_release(1, BLOCK, SIZE));
    assert_eq!(status, RGFX_STATUS_REFUSED, "the buffer lies in it");
    guest.send(&device, object_destroy(obj(1, 1)));
    let status = answered(&device, &mut guest, block_release(1, BLOCK, SIZE));
    assert_eq!(
        status, RGFX_STATUS_REFUSED,
        "the texture over the buffer lies in it"
    );
    guest.send(&device, object_destroy(obj(1, 2)));
    let status = answered(&device, &mut guest, block_release(1, BLOCK, SIZE));
    assert_eq!(status, RGFX_STATUS_OK);
}

/// A `Managed` buffer's range on ring 0 reaches the platform before a command buffer its process
/// commits after it on a queue's own ring: the range's `didModifyRange:` comes before the
/// buffer's commit
#[test]
fn a_managed_range_is_carried_out_before_a_later_command_buffer() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    let mut managed = buffer_over_host_memory(obj(1, 2), BLOCK, 0x1000);
    let options = std::mem::offset_of!(RgfxBufferOverHostMemory, options);
    managed[options..options + 4].copy_from_slice(&(1u32 << 4).to_le_bytes());
    guest.send(&device, managed);
    let range = RgfxBufferDidModifyRange {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_DID_MODIFY_RANGE, 0, 0),
        obj_id: obj(1, 2),
        location: 0x40,
        length: 0x10,
    };
    guest.send(&device, range.as_bytes().to_vec());
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(1, 1), 100));
    committed(&platform, 1);
    let calls = platform.call_log().calls();
    let at = |sel: &str, arg: Option<Arg>| {
        calls
            .iter()
            .position(|c| c.sel == sel && arg.as_ref().is_none_or(|a| c.args.first() == Some(a)))
            .unwrap_or_else(|| panic!("no {sel}"))
    };
    let modified = at(
        "didModifyRange:",
        Some(Arg::val(
            &reims_vgpu_vulkan::core::platform::types::NsRange::new(0x40, 0x10),
        )),
    );
    assert!(modified < at("commit", None));
}

/// A `Managed` buffer's range sent behind a command buffer of its process answered at its take
/// and still walked holds nothing up on ring 0, which answers the next message meanwhile: its
/// `didModifyRange:` is made once that buffer is committed, and before the commit of a buffer the
/// process sends after it
#[test]
fn a_managed_range_behind_an_answered_walk_holds_up_nothing_on_ring_0() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    let mut managed = buffer_over_host_memory(obj(1, 2), BLOCK, 0x1000);
    let options = std::mem::offset_of!(RgfxBufferOverHostMemory, options);
    managed[options..options + 4].copy_from_slice(&(1u32 << 4).to_le_bytes());
    guest.send(&device, managed);
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    let gate = WalkGate::on(&device);
    ring.send(&device, asking(obj(1, 1), 100));
    assert!(gate.reached(), "the walk did not start");
    let bytes = ring.event().expect("a CB_SUBMITTED");
    assert_eq!(
        RgfxCbSubmitted::read_from_bytes(&bytes).unwrap().cb_obj_id,
        100
    );
    let range = RgfxBufferDidModifyRange {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_DID_MODIFY_RANGE, 0, 0),
        obj_id: obj(1, 2),
        location: 0x40,
        length: 0x10,
    };
    guest.send(&device, range.as_bytes().to_vec());
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK,
        "ring 0 waited for the walk"
    );
    let modified = |calls: &[reims_vgpu_vulkan::core::testkit::calllog::Call]| {
        let range = Arg::val(&reims_vgpu_vulkan::core::platform::types::NsRange::new(
            0x40, 0x10,
        ));
        (calls.iter()).position(|c| c.sel == "didModifyRange:" && c.args.first() == Some(&range))
    };
    assert_eq!(
        modified(&platform.call_log().calls()),
        None,
        "carried out before the answered buffer's commit"
    );
    ring.send(&device, command_buffer(obj(1, 1), 101));
    gate.open();
    committed(&platform, 2);
    let calls = platform.call_log().calls();
    let commits: Vec<usize> = (calls.iter().enumerate())
        .filter(|(_, c)| c.sel == "commit")
        .map(|(i, _)| i)
        .collect();
    let modified = modified(&calls).expect("no didModifyRange:");
    assert!(
        commits[commits.len() - 2] < modified && modified < commits[commits.len() - 1],
        "between the two buffers' commits"
    );
}

/// The ask of a `Managed` texture's place waits for no command buffer: it is answered while one of
/// its process is still walked, whose commit a range message sent before the ask waits for
#[test]
fn a_managed_texture_s_place_is_answered_behind_a_walk() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let take = RGFX_FEATURE_EXT_MANAGED_PLACE;
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), take);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    guest.send(&device, resource_id_chunk(1, 0));
    guest.send(&device, buffer_over_host_memory(obj(1, 2), BLOCK, 0x1000));
    platform.world().answer_in_place(Some(false));
    guest.send(&device, managed_texture(obj(1, 3), 1, obj(1, 2)));
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    let gate = WalkGate::on(&device);
    ring.send(&device, asking(obj(1, 1), 100));
    assert!(gate.reached(), "the walk did not start");
    let bytes = ring.event().expect("a CB_SUBMITTED");
    assert_eq!(
        RgfxCbSubmitted::read_from_bytes(&bytes).unwrap().cb_obj_id,
        100
    );
    let mut replace = RgfxTextureReplaceRegion::default();
    replace.header.r#type = RGFX_CMD_TEXTURE_REPLACE_REGION;
    (replace.obj_id, replace.size) = (obj(1, 3), [16, 16, 1]);
    guest.send(&device, replace.as_bytes().to_vec());
    let mut ask = RgfxManagedTexturePlace::default();
    (ask.header.r#type, ask.obj_id) = (RGFX_CMD_MANAGED_TEXTURE_PLACE, obj(1, 3));
    let status = answered(&device, &mut guest, ask.as_bytes().to_vec());
    assert_eq!(status, RGFX_STATUS_NOT_FOUND);
    let uploads = |platform: &FakePlatform| {
        let sel = "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:";
        platform.call_log().calls_to(sel).len()
    };
    assert_eq!(uploads(&platform), 0, "the walk still holds the range");
    gate.open();
    committed(&platform, 1);
}

/// The bytes a command buffer's `UPLOADS_WRITTEN` names in a `Managed` buffer reach the platform
/// as its `didModifyRange:` from the buffer's start and of no other byte
/// (`did_modify_range_only`), as the buffer begins, before its commit, with no message on ring 0;
/// the walk steps past the op, and the buffer completes
#[test]
fn uploads_written_are_carried_out_before_their_command_buffer_s_commit() {
    use reims_vgpu_graphics::ops::{RGFX_OP_UPLOADS_WRITTEN, RgfxUploadWritten};
    use reims_vgpu_vulkan::core::testkit::impls::resource::MODIFIED_ONLY;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    let options = std::mem::offset_of!(RgfxBufferOverHostMemory, options);
    for (n, at) in [(2, BLOCK), (3, BLOCK + 0x1000)] {
        let mut managed = buffer_over_host_memory(obj(1, n), at, 0x1000);
        managed[options..options + 4].copy_from_slice(&(1u32 << 4).to_le_bytes());
        guest.send(&device, managed);
    }
    let written = [
        RgfxUploadWritten {
            buffer_obj_id: obj(1, 2),
            length: 0x110,
        },
        RgfxUploadWritten {
            buffer_obj_id: obj(1, 3),
            length: 0x1000,
        },
    ];
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(
        &device,
        command_buffer_of(
            obj(1, 1),
            100,
            &[(RGFX_OP_UPLOADS_WRITTEN, written.as_bytes())],
        ),
    );
    committed(&platform, 1);
    let calls = platform.call_log().calls();
    let at = |sel: &str, arg: Option<Arg>| {
        calls
            .iter()
            .position(|c| c.sel == sel && arg.as_ref().is_none_or(|a| c.args.first() == Some(a)))
            .unwrap_or_else(|| panic!("no {sel}"))
    };
    let range = |length| {
        Some(Arg::val(
            &reims_vgpu_vulkan::core::platform::types::NsRange::new(0, length),
        ))
    };
    let commit = at("commit", None);
    assert!(at(MODIFIED_ONLY, range(0x110)) < commit);
    assert!(at(MODIFIED_ONLY, range(0x1000)) < commit);
    assert!(complete_until_event(&platform, &mut ring), "no completion");
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));
}

/// A record of a command buffer's `UPLOADS_WRITTEN` that names an object that is no `Managed`
/// buffer, or bytes past one, is dropped, as a range message the host refuses is, and the buffer
/// runs and completes; the records beside it are carried out
#[test]
fn uploads_written_of_no_managed_buffer_are_dropped() {
    use reims_vgpu_graphics::ops::{RGFX_OP_UPLOADS_WRITTEN, RgfxUploadWritten};
    use reims_vgpu_vulkan::core::testkit::impls::resource::MODIFIED_ONLY;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    let mut managed = buffer_over_host_memory(obj(1, 2), BLOCK, 0x1000);
    let options = std::mem::offset_of!(RgfxBufferOverHostMemory, options);
    managed[options..options + 4].copy_from_slice(&(1u32 << 4).to_le_bytes());
    guest.send(&device, managed);
    guest.send(
        &device,
        buffer_over_host_memory(obj(1, 3), BLOCK + 0x1000, 0x1000),
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    let cases = [
        (obj(1, 3), 0x10, "a Shared buffer"),
        (obj(1, 9), 0x10, "no object"),
        (obj(1, 2), 0x1001, "past the buffer"),
    ];
    for (n, (buffer_obj_id, length, what)) in (100..).zip(cases) {
        // The Managed buffer's bytes, a record beside the dropped one.
        let written = [
            RgfxUploadWritten {
                buffer_obj_id,
                length,
            },
            RgfxUploadWritten {
                buffer_obj_id: obj(1, 2),
                length: 0x20 + n,
            },
        ];
        ring.send(
            &device,
            command_buffer_of(
                obj(1, 1),
                n,
                &[(RGFX_OP_UPLOADS_WRITTEN, written.as_bytes())],
            ),
        );
        assert!(
            complete_until_event(&platform, &mut ring),
            "{what}: no completion"
        );
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (n, RGFX_CB_OK), "{what}");
    }
    let modified: Vec<Arg> = (platform.call_log().calls().iter())
        .filter(|c| c.sel == MODIFIED_ONLY)
        .filter_map(|c| c.args.first().cloned())
        .collect();
    let range = |length| {
        Arg::val(&reims_vgpu_vulkan::core::platform::types::NsRange::new(
            0, length,
        ))
    };
    assert_eq!(
        modified,
        [range(0x20 + 100), range(0x20 + 101), range(0x20 + 102)],
        "the Managed buffer's records alone"
    );
}

/// A process's queue rings at `submit`, `complete` (data `RING_DATA`), queue `n` of context 1,
/// on `device`, after the guest granted their blocks, once the queue's handle is made.
fn managed_order_queue(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    n: u64,
    (submit, complete): (u64, u64),
) -> QueueRing {
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(device, guest, 1, n, (submit, complete), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    handle_made(device, submit);
    QueueRing::new(device, submit, complete, u64::from(RING_DATA))
}

/// `BUFFER_DID_MODIFY_RANGE` of `obj_id`'s 0x10 bytes at `location`.
fn modified_range(obj_id: u64, location: u64) -> Vec<u8> {
    RgfxBufferDidModifyRange {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_DID_MODIFY_RANGE, 0, 0),
        obj_id,
        location,
        length: 0x10,
    }
    .as_bytes()
    .to_vec()
}

/// Where in `calls` the `didModifyRange:` of the 0x10 bytes at `location` was made.
fn modified_at(calls: &[reims_vgpu_vulkan::core::testkit::calllog::Call], location: u64) -> usize {
    let range = Arg::val(&reims_vgpu_vulkan::core::platform::types::NsRange::new(
        location, 0x10,
    ));
    (calls.iter())
        .position(|c| c.sel == "didModifyRange:" && c.args.first() == Some(&range))
        .unwrap_or_else(|| panic!("no didModifyRange: at {location:#x}"))
}

/// Where in `calls` the last `commit` was made.
fn last_commit(calls: &[reims_vgpu_vulkan::core::testkit::calllog::Call]) -> usize {
    (calls.iter().rposition(|c| c.sel == "commit")).expect("no commit")
}

/// A `Managed` buffer's range on ring 0 reaches the platform before the commit of a command
/// buffer its process sends after it that asks for its `CB_SUBMITTED`, Metal's encode,
/// `didModifyRange:` and commit, whose doorbell write may answer it on the guest's vCPU. While the
/// range's `didModifyRange:` is still being made, ring 0 is not carried out through it: the write
/// answers nothing and nothing is committed, and the buffer is answered and committed after it.
/// Once ring 0 is carried out through the next range, the write of a buffer that asks answers it
/// at once, its ticket issued after the range, and its commit still comes after the range.
///
/// The write answers a buffer only where no thread holds a lock it tries (`answer_on_doorbell`),
/// which the range's answer does not show alone (`a_doorbell_s_answer_allocates_nothing`): a
/// buffer the write left is answered, carried out and committed by the queue's thread, after its
/// range all the same, and a next range and buffer are sent, up to 64.
#[test]
fn a_managed_range_comes_before_a_later_buffer_answered_at_its_doorbell() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    let mut guest = Guest::new(&device);
    let mut ring = managed_order_queue(&device, &mut guest, 1, (SUBMIT, COMPLETE));
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    let mut managed = buffer_over_host_memory(obj(1, 2), BLOCK, 0x1000);
    let options = std::mem::offset_of!(RgfxBufferOverHostMemory, options);
    managed[options..options + 4].copy_from_slice(&(1u32 << 4).to_le_bytes());
    guest.send(&device, managed);
    let held = HeldCall::new();
    platform
        .faults()
        .at("MTLBuffer", "didModifyRange:", 0, Fault::Hold(held.clone()));
    guest.send(&device, modified_range(obj(1, 2), 0x40));
    assert!(
        held.reached(Duration::from_secs(60)),
        "the range's didModifyRange: was not made"
    );
    wait_idle(&device, SUBMIT);
    assert!(
        ring.send_as_guest(&device, asking(obj(1, 1), 100)),
        "the guest rang no doorbell for an idle ring"
    );
    assert!(
        !ring.has_event(),
        "answered before ring 0 carried out the range"
    );
    assert!(
        platform.world().committed().is_empty(),
        "committed before the range"
    );
    held.open();
    assert_eq!(
        ring_events(&platform, &mut ring, 2),
        [
            (RGFX_EVT_CB_SUBMITTED, 100, 0),
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK))
        ]
    );
    let calls = platform.call_log().calls();
    assert!(modified_at(&calls, 0x40) < last_commit(&calls));

    let mut answered = false;
    for n in 0..64 {
        // Ranges of their own, within the buffer's 0x1000 bytes, and samplers of their own.
        let location = 0x80 + n * 0x20;
        guest.send(&device, modified_range(obj(1, 2), location));
        assert_eq!(
            sampler_answered(&device, &mut guest, obj(1, 4 + n)),
            RGFX_STATUS_OK,
            "ring 0 carried out through the range"
        );
        wait_idle(&device, SUBMIT);
        assert!(
            ring.send_as_guest(&device, asking(obj(1, 1), 101 + n)),
            "the guest rang no doorbell for an idle ring"
        );
        answered = ring.has_event();
        if answered {
            committed(&platform, 1);
        } else {
            assert_eq!(
                ring_events(&platform, &mut ring, 2),
                [
                    (RGFX_EVT_CB_SUBMITTED, 101 + n, 0),
                    (RGFX_EVT_CB_COMPLETE, 101 + n, u64::from(RGFX_CB_OK))
                ]
            );
        }
        let calls = platform.call_log().calls();
        assert!(modified_at(&calls, location) < last_commit(&calls));
        if answered {
            break;
        }
    }
    assert!(answered, "no write of 64 answered its buffer");
}

/// A `Managed` buffer's range on ring 0 reaches the platform before the commit of a command
/// buffer its process sends after it on another of its queues, as on the queue that used it last
#[test]
fn a_managed_range_comes_before_a_later_buffer_of_another_queue() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    let mut guest = Guest::new(&device);
    let first = (
        RGFX_CONTEXT_ALLOCATIONS_OFFSET,
        RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000,
    );
    let second = (
        RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4_0000,
        RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x6_0000,
    );
    let mut ring = managed_order_queue(&device, &mut guest, 1, first);
    let mut other = managed_order_queue(&device, &mut guest, 5, second);
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    let mut managed = buffer_over_host_memory(obj(1, 2), BLOCK, 0x1000);
    let options = std::mem::offset_of!(RgfxBufferOverHostMemory, options);
    managed[options..options + 4].copy_from_slice(&(1u32 << 4).to_le_bytes());
    guest.send(&device, managed);
    ring.send(&device, command_buffer(obj(1, 1), 100));
    committed(&platform, 1);
    guest.send(&device, modified_range(obj(1, 2), 0x40));
    other.send(&device, asking(obj(1, 5), 101));
    committed(&platform, 2);
    let calls = platform.call_log().calls();
    assert!(modified_at(&calls, 0x40) < last_commit(&calls));
}

/// A `Managed` texture's `TEXTURE_REPLACE_REGION` on ring 0 reaches the platform's texture, the
/// GPU copy of a discrete GPU, before the commit of a command buffer its process sends after it
/// that asks for its `CB_SUBMITTED`, as a `Managed` buffer's range does
#[test]
fn a_managed_texture_s_replaced_region_comes_before_a_later_buffer() {
    let raised = Arc::new(AtomicU32::new(0));
    // The device takes the GPU's memory as it is made.
    let platform = Arc::new(FakePlatform::new());
    platform.device().set_unified_memory(false);
    let (device, platform) = headless_over(&raised, platform);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    let mut guest = Guest::new(&device);
    let mut ring = managed_order_queue(&device, &mut guest, 1, (SUBMIT, COMPLETE));
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    guest.send(&device, resource_id_chunk(1, 0));
    // 16x16 RGBA8, one level, its rows of 256 bytes: 4096 bytes of CPU copy.
    guest.send(&device, buffer_over_host_memory(obj(1, 2), BLOCK, 0x1000));
    let texture = RgfxManagedTextureCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_MANAGED_TEXTURE_CREATE, 0, 0),
        obj_id: obj(1, 3),
        gpu_address: 0,
        resource_id: 1,
        cpu_buffer_obj_id: obj(1, 2),
        bytes_per_block: 4,
        block_width: 1,
        block_height: 1,
        flags: RGFX_MANAGED_TEXTURE_LINEAR,
        desc: RgfxTextureDescriptor {
            pixel_format: 70,
            texture_type: 2,
            width: 16,
            height: 16,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            usage: 1,
            options: 1 << 4,
            ..RgfxTextureDescriptor::default()
        },
    };
    guest.send(&device, texture.as_bytes().to_vec());
    let replace = RgfxTextureReplaceRegion {
        header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_REPLACE_REGION, 0, 0),
        obj_id: obj(1, 3),
        level: 0,
        slice: 0,
        origin: [2, 1, 0],
        size: [4, 3, 1],
    };
    guest.send(&device, replace.as_bytes().to_vec());
    wait_idle(&device, SUBMIT);
    ring.send_as_guest(&device, asking(obj(1, 1), 100));
    committed(&platform, 1);
    let calls = platform.call_log().calls();
    let replaced = (calls.iter())
        .position(|c| {
            c.sel == "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"
        })
        .expect("no replaceRegion:");
    assert!(replaced < last_commit(&calls));
}

/// A library from region chunks is checked against its own process's blocks, whichever process
/// sent the message before it: process 1's chunk over its block, sent after process 2's create,
/// is made; process 2's chunk over process 1's block is refused
#[test]
fn a_library_chunk_is_checked_against_its_sender_s_blocks() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    let bytes = [1u8, 2, 3, 4];
    // SAFETY: as `Guest`'s helpers; the span lies in the region.
    unsafe { guest.write((BLOCK + 0x1000) as usize, &bytes) };
    guest.send(&device, block_grant(1, BLOCK, SIZE));
    let chunk = |obj_id: u64| {
        RgfxLibraryFromRegion {
            header: RgfxMsgHeader::of(RGFX_CMD_LIBRARY_FROM_REGION, 0, 0),
            obj_id,
            region_offset: BLOCK + 0x1000,
            byte_length: bytes.len() as u64,
            total_length: bytes.len() as u64,
            chunk_offset: 0,
            ack_offset: BLOCK,
            ack_value: 7,
            ..RgfxLibraryFromRegion::default()
        }
        .as_bytes()
        .to_vec()
    };
    // Ring 0's message before it is process 2's (refused: its block is not process 2's).
    guest.send(&device, buffer_over_host_memory(obj(2, 1), BLOCK, 0x1000));
    assert_eq!(
        answered(&device, &mut guest, chunk(obj(1, 10))),
        RGFX_STATUS_OK
    );
    // SAFETY: as above.
    assert_eq!(
        unsafe { guest.load_u64(BLOCK as usize) },
        7,
        "the chunk is acked"
    );
    // Now the last message is process 1's.
    assert_eq!(
        answered(&device, &mut guest, chunk(obj(2, 10))),
        RGFX_STATUS_INVALID_ARGUMENT
    );
}

/// A block's release, and a context's close, wait for the command buffers the context committed
/// before them, and only those: another context's in-flight buffer, and the context's own buffer
/// committed after the release, hold neither
#[test]
fn a_release_and_a_close_wait_for_their_context_s_command_buffers() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT_1: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_1: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const SUBMIT_2: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4_0000;
    const COMPLETE_2: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x6_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    for (context, submit, complete) in [(1, SUBMIT_1, COMPLETE_1), (2, SUBMIT_2, COMPLETE_2)] {
        assert_eq!(
            create_queue(
                &device,
                &mut guest,
                context,
                1,
                (submit, complete),
                RING_DATA,
                0
            ),
            RGFX_STATUS_OK
        );
    }
    let mut ring1 = QueueRing::new(&device, SUBMIT_1, COMPLETE_1, u64::from(RING_DATA));
    let mut ring2 = QueueRing::new(&device, SUBMIT_2, COMPLETE_2, u64::from(RING_DATA));
    ring1.send(&device, command_buffer(obj(1, 1), 100));
    let first = committed(&platform, 1)[0];
    ring2.send(&device, command_buffer(obj(2, 1), 200));
    let other = committed(&platform, 2)[1];

    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    assert!(quiet(&guest), "answered with context 1's buffer in flight");
    ring1.send(&device, command_buffer(obj(1, 1), 101));
    let later = committed(&platform, 3)[2];
    let world = platform.world();
    let done = |id| world.complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller);
    assert!(done(other));
    assert!(
        quiet(&guest),
        "answered when another context's buffer finished"
    );
    assert!(done(first));
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);

    // The close waits for the buffer committed after the release.
    guest.send(&device, context_close(1));
    let close = guest.seqno;
    assert!(
        quiet(&guest),
        "the close was answered with its buffer in flight"
    );
    assert!(done(later));
    assert_eq!(answer_of(&mut guest, close), RGFX_STATUS_OK);
}

/// A context's close, and a later release of one of its blocks, wait for the command buffer the
/// context committed before an earlier release, still in flight: each release begins a drain for
/// the buffers after it, and a later drain ends only after the earlier ones
#[test]
fn a_close_waits_for_a_buffer_committed_before_an_earlier_release() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(1, 1), 100));
    let held = committed(&platform, 1)[0];

    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let first = guest.seqno;
    guest.send(&device, block_release(1, BLOCK + 0x1_0000, 0x1_0000));
    let second = guest.seqno;
    guest.send(&device, context_close(1));
    let close = guest.seqno;
    assert!(
        quiet(&guest),
        "answered with a buffer committed before the first release in flight"
    );
    let world = platform.world();
    assert!(world.complete(
        held,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    assert_eq!(answer_of(&mut guest, first), RGFX_STATUS_OK);
    assert_eq!(answer_of(&mut guest, second), RGFX_STATUS_OK);
    assert_eq!(answer_of(&mut guest, close), RGFX_STATUS_OK);
}

/// A release the kext posted behind its context's close waits for the context's command buffer
/// still in flight, as the close does: the kext gives the block out again at its answer. It makes
/// the closed context no state again
#[test]
fn a_release_behind_a_close_waits_for_the_close_s_buffers() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(1, 1), 100));
    let held = committed(&platform, 1)[0];

    guest.send(&device, context_close(1));
    let close = guest.seqno;
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    assert!(
        quiet(&guest),
        "answered with a buffer of the closed context in flight"
    );
    let world = platform.world();
    assert!(world.complete(
        held,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    assert_eq!(answer_of(&mut guest, close), RGFX_STATUS_OK);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    // The release made the closed context no state again.
    assert_eq!(device.control.decoder().context_states(), 0);
}

/// Once the GPU is lost, no release and no close is answered OK, though every command buffer has
/// ended: the GPU may still run them, and the kext would give the pages they write back to the
/// guest's system. Neither one asked before the loss, whose buffer the loss ends, nor one asked
/// after it with nothing in flight, nor one of a block an object lies in, which the kext would
/// else keep for its release's next try
#[test]
fn a_release_and_a_close_after_the_gpu_is_lost_are_answered_lost() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    const RING_DATA: u32 = 0x1_0000;
    guest.send(&device, block_grant(1, BLOCK, SIZE));
    guest.send(&device, block_grant(2, BLOCK + SIZE, SIZE));
    guest.send(&device, block_grant(2, BLOCK + 2 * SIZE, SIZE));
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(1, 1), 100));
    let held = committed(&platform, 1)[0];
    guest.send(&device, block_release(1, BLOCK, SIZE));
    let release = guest.seqno;
    guest.send(&device, context_close(1));
    let close = guest.seqno;
    assert!(quiet(&guest), "answered with the buffer in flight");

    let world = platform.world();
    world.lose();
    assert!(world.complete(held, CommandBufferStatus::ERROR, None, CompleteOn::Caller));
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_LOST);
    assert_eq!(answer_of(&mut guest, close), RGFX_STATUS_LOST);

    guest.send(
        &device,
        buffer_over_host_memory(obj(2, 1), BLOCK + 2 * SIZE, 0x8000),
    );
    for block in [BLOCK + SIZE, BLOCK + 2 * SIZE] {
        assert_eq!(
            answered(&device, &mut guest, block_release(2, block, SIZE)),
            RGFX_STATUS_LOST
        );
    }
    assert_eq!(
        answered(&device, &mut guest, context_close(2)),
        RGFX_STATUS_LOST
    );
}

/// A pipeline create whose compile its context's close cancelled (a process that quit with a
/// create it posted without waiting still compiling) ends after the close and stores nothing: it
/// makes the closed context no state again, as a late buffer or release does not.
#[test]
fn a_compile_ending_after_its_context_s_close_makes_it_no_state() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    device.control.pool.hold();
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    assert_eq!(
        answered(&device, &mut guest, context_close(1)),
        RGFX_STATUS_OK
    );
    assert_eq!(device.control.decoder().context_states(), 0);
    device.control.pool.release();
    next_event(&mut guest, RGFX_EVT_PIPELINE_REFLECTION);
    assert_eq!(device.decoder_object_count(), 0);
    assert_eq!(
        device.control.decoder().context_states(),
        0,
        "the compile's end made the closed context a state again"
    );
}

/// An `ICB_CREATE` made on the ICB worker after its context's close (its process died waiting
/// for the answer, and the kext destroys behind it) stores nothing, and makes the closed context
/// no state again.
#[test]
fn an_icb_made_after_its_context_s_close_makes_it_no_state() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = icb_device(&raised);
    let mut guest = Guest::new(&device);
    let before = device.decoder_object_count();
    device.control.icb_worker.hold();
    guest.send(&device, icb_create(obj(1, 50)));
    assert_eq!(
        answered(&device, &mut guest, context_close(1)),
        RGFX_STATUS_OK
    );
    assert_eq!(device.control.decoder().context_states(), 0);
    guest.send(&device, object_destroy(obj(1, 50)));
    guest.send(&device, library_lookup(obj(1, 0xfff), 0, [0xee; 32]));
    let control = Arc::clone(&device.control);
    let opener = std::thread::Builder::new()
        .spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            control.icb_worker.release();
        })
        .unwrap();
    next_event(&mut guest, RGFX_EVT_ICB_STATE);
    next_event(&mut guest, RGFX_EVT_COMPLETE);
    opener.join().unwrap();
    assert_eq!(device.decoder_object_count(), before);
    assert_eq!(
        device.control.decoder().context_states(),
        0,
        "the ICB's make made the closed context a state again"
    );
}

/// A shared block's release waits for the command buffer an earlier holder committed before its
/// `BLOCK_UNSHARE`, still in flight, as for the releasing context's own: the kext unwired the
/// earlier holder's pages at its unshare and gives the block's memory back at the release's
/// answer, so an answer before the buffer finished would let its GPU work land in memory the
/// guest's system gave out again.
#[test]
fn a_shared_block_s_release_waits_for_an_earlier_holder_s_buffers() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    const RING_DATA: u32 = 0x1_0000;
    guest.send(&device, block_share(1, BLOCK, SIZE, true));
    guest.send(&device, block_share(2, BLOCK, SIZE, true));
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(1, 1), 100));
    let held = committed(&platform, 1)[0];

    guest.send(&device, block_share(1, BLOCK, SIZE, false));
    guest.send(&device, block_release(2, BLOCK, SIZE));
    let release = guest.seqno;
    assert!(
        quiet(&guest),
        "the release was answered with a buffer of an earlier holder's in flight"
    );
    let world = platform.world();
    assert!(world.complete(
        held,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);

    // A later share of the block's span, released by its one holder, waits for nothing.
    guest.send(&device, block_share(2, BLOCK, SIZE, true));
    let status = answered(&device, &mut guest, block_release(2, BLOCK, SIZE));
    assert_eq!(status, RGFX_STATUS_OK);
}

/// A shared block's release waits for the command buffer of a holder whose `BLOCK_UNSHARE` has not
/// come, still in flight: the kext posts an unshare out of its lock, so another holder's last
/// let-go may post the block's release first, and gives the block's memory back at the release's
/// answer. The unshare that comes after the release holds back no later release at the offset.
#[test]
fn a_shared_block_s_release_waits_for_a_holder_whose_unshare_has_not_come() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    const RING_DATA: u32 = 0x1_0000;
    guest.send(&device, block_share(1, BLOCK, SIZE, true));
    guest.send(&device, block_share(2, BLOCK, SIZE, true));
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(1, 1), 100));
    let held = committed(&platform, 1)[0];

    guest.send(&device, block_release(2, BLOCK, SIZE));
    let release = guest.seqno;
    assert!(
        quiet(&guest),
        "the release was answered with a buffer of a holder in flight whose unshare had not come"
    );
    let world = platform.world();
    assert!(world.complete(
        held,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);

    // The holder's unshare comes now, with another buffer of its in flight: a later block at the
    // offset, one context's alone, is released without waiting for it.
    ring.send(&device, command_buffer(obj(1, 1), 101));
    let later = committed(&platform, 1)[0];
    guest.send(&device, block_share(1, BLOCK, SIZE, false));
    guest.send(&device, block_share(2, BLOCK, SIZE, true));
    let status = answered(&device, &mut guest, block_release(2, BLOCK, SIZE));
    assert_eq!(
        status, RGFX_STATUS_OK,
        "the late unshare held back a later release at its offset"
    );
    assert!(world.complete(
        later,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
}

/// A shared block's release by its other holder waits for the command buffer of a holder whose
/// close is not yet answered, still in flight: the kext may let go of the closing context's wire
/// of the block's pages before the close is answered (a close it took for refused), and gives the
/// block's memory back at the release's answer.
#[test]
fn a_shared_block_s_release_waits_for_a_closing_holder_s_buffers() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    const RING_DATA: u32 = 0x1_0000;
    guest.send(&device, block_share(1, BLOCK, SIZE, true));
    guest.send(&device, block_share(2, BLOCK, SIZE, true));
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(1, 1), 100));
    let held = committed(&platform, 1)[0];

    guest.send(&device, context_close(1));
    let close = guest.seqno;
    guest.send(&device, block_release(2, BLOCK, SIZE));
    let release = guest.seqno;
    assert!(
        quiet(&guest),
        "the close or the release was answered with a buffer of the closing holder in flight"
    );
    let world = platform.world();
    assert!(world.complete(
        held,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    let mut answers: Vec<(u64, u32)> = (0..2)
        .map(|_| {
            let bytes = next_event(&mut guest, RGFX_EVT_COMPLETE);
            let complete = RgfxComplete::read_from_bytes(&bytes).unwrap();
            (complete.header.seqno, complete.status)
        })
        .collect();
    answers.sort_unstable();
    assert_eq!(
        answers,
        [(close, RGFX_STATUS_OK), (release, RGFX_STATUS_OK)]
    );
}

/// A block a live queue's ring lies in is not released; once the queue is destroyed, it is
#[test]
fn a_queue_s_rings_keep_their_block() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    for at in [SUBMIT, COMPLETE] {
        let status = answered(&device, &mut guest, block_release(1, at, 0x2_0000));
        assert_eq!(status, RGFX_STATUS_REFUSED, "a ring at {at:#x}");
    }
    guest.send(&device, object_destroy(obj(1, 1)));
    let status = answered(&device, &mut guest, block_release(1, SUBMIT, 0x4_0000));
    assert_eq!(status, RGFX_STATUS_OK);
}

/// A `BUFFER_CREATE` of a 4 KiB Private buffer `obj_id` the host places.
fn buffer_create(obj_id: u64) -> Vec<u8> {
    RgfxBufferCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, 0, 0),
        obj_id,
        length: 0x1000,
        options: 0x20,
        ..RgfxBufferCreate::default()
    }
    .as_bytes()
    .to_vec()
}

/// The reflection the next event of ring 0 is: of pipeline `obj_id`, `status`.
fn expect_reflection(guest: &mut Guest, obj_id: u64, status: u32) {
    let bytes = next_event(guest, RGFX_EVT_PIPELINE_REFLECTION);
    let reflection = RgfxPipelineReflection::read_from_bytes(&bytes).unwrap();
    assert_eq!(reflection.header.seqno, guest.seqno);
    assert_eq!(reflection.obj_id, obj_id);
    assert_eq!(reflection.status, status);
}

/// The platform ending the process at a pipeline's compile or at its function's specialisation
/// (the Vulkan runtime refusing the compile, which ends the process outside a refusal scope)
/// refuses the create in this lane: the reflection is refused, nothing is stored, and the device
/// goes on, the next creates made
#[test]
fn a_compile_the_platform_refuses_is_a_refused_reflection() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    let faults = platform.faults();
    faults.at(
        "MTLDevice",
        "newRenderPipelineStateWithDescriptor:error:",
        0,
        Fault::Crash,
    );
    guest.send(&device, render_pipeline_create(obj(1, 11), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 11), RGFX_PIPELINE_REFUSED);
    faults.at(
        "MTLDevice",
        "newComputePipelineStateWithDescriptor:options:reflection:error:",
        0,
        Fault::Crash,
    );
    guest.send(&device, compute_pipeline_create(obj(1, 12), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 12), RGFX_PIPELINE_REFUSED);
    faults.at(
        "MTLLibrary",
        "newFunctionWithName:constantValues:error:",
        0,
        Fault::Crash,
    );
    guest.send(&device, compute_pipeline_create(obj(1, 13), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 13), RGFX_PIPELINE_REFUSED);
    assert_eq!(device.decoder_object_count(), 1, "only the library");
    // The device goes on: the same creates are made.
    guest.send(&device, render_pipeline_create(obj(1, 21), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 21), RGFX_PIPELINE_OK);
    guest.send(&device, compute_pipeline_create(obj(1, 22), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 22), RGFX_PIPELINE_OK);
    assert_eq!(device.decoder_object_count(), 3);
}

/// With no compile thread, a create's compile runs on its context's lane, where the platform
/// ending the process refuses it as on the pool: the reflection or the `COMPLETE` is refused, and
/// the next creates are made
#[test]
fn a_create_compiled_on_its_lane_the_platform_refuses_is_refused() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.control.pool.stop();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    let faults = platform.faults();
    faults.at(
        "MTLDevice",
        "newRenderPipelineStateWithDescriptor:error:",
        0,
        Fault::Crash,
    );
    guest.send(&device, render_pipeline_create(obj(1, 11), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 11), RGFX_PIPELINE_REFUSED);
    faults.at(
        "MTLDevice",
        "newComputePipelineStateWithDescriptor:options:reflection:error:",
        0,
        Fault::Crash,
    );
    guest.send(&device, compute_pipeline_create(obj(1, 12), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 12), RGFX_PIPELINE_REFUSED);
    faults.at("MTLDevice", "newLibraryWithData:error:", 0, Fault::Crash);
    assert_eq!(
        answered(&device, &mut guest, library_create(obj(1, 13))),
        RGFX_STATUS_REFUSED
    );
    assert_eq!(device.decoder_object_count(), 1, "only the first library");
    guest.send(&device, render_pipeline_create(obj(1, 21), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 21), RGFX_PIPELINE_OK);
    guest.send(&device, compute_pipeline_create(obj(1, 22), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 22), RGFX_PIPELINE_OK);
    make_library(&device, &mut guest, obj(1, 23));
    assert_eq!(device.decoder_object_count(), 4);
}

/// The platform ending the process at a library's make (the Vulkan runtime refusing a library
/// kind it makes none of yet, a Core Image kernel library) refuses the create in this lane: its
/// `COMPLETE` is refused, a pipeline of it is refused, and the next library is made
#[test]
fn a_library_the_platform_refuses_is_a_refused_create() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    platform
        .faults()
        .at("MTLDevice", "newLibraryWithData:error:", 0, Fault::Crash);
    assert_eq!(
        answered(&device, &mut guest, library_create(obj(1, 10))),
        RGFX_STATUS_REFUSED
    );
    guest.send(&device, compute_pipeline_create(obj(1, 11), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 11), RGFX_PIPELINE_REFUSED);
    assert_eq!(device.decoder_object_count(), 0, "nothing made");
    // The device goes on: the same create is made.
    make_library(&device, &mut guest, obj(1, 20));
    guest.send(&device, compute_pipeline_create(obj(1, 21), obj(1, 20)));
    expect_reflection(&mut guest, obj(1, 21), RGFX_PIPELINE_OK);
    assert_eq!(device.decoder_object_count(), 2);
}

/// `create`, a render or compute pipeline create, naming no vertex function or no kernel: library
/// 0 and no name, as the bundle sends a nil function.
fn naming_no_function(mut create: Vec<u8>) -> Vec<u8> {
    let (header, _) = RgfxMsgHeader::read_from_prefix(&create).unwrap();
    if header.r#type == RGFX_CMD_RENDER_PIPELINE_CREATE {
        let (mut m, _) = RgfxRenderPipelineCreate::read_from_prefix(&create).unwrap();
        (m.vertex_library_obj_id, m.vertex_name_len) = (0, 0);
        create[..size_of_val(&m)].copy_from_slice(m.as_bytes());
    } else {
        let (mut m, _) = RgfxComputePipelineCreate::read_from_prefix(&create).unwrap();
        (m.function_library_obj_id, m.name_len) = (0, 0);
        create[..size_of_val(&m)].copy_from_slice(m.as_bytes());
    }
    create
}

/// A pipeline create naming no vertex function or no kernel, as the bundle sends one where the
/// device refused the library its program's functions were to come from, is answered refused and
/// counted as `decode-no-function`, not as the guest protocol error `decode-bad-reference`, which
/// a create naming a library the device never held still is. The first create of each why and
/// kind is logged at warn, naming its kind and its functions, and the rest are folded under it
#[test]
fn a_create_naming_no_function_is_counted_apart_from_a_bad_reference() {
    let count = crate::platform::counted;
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Warn);
    let before = (count("decode-no-function"), count("decode-bad-reference"));
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_library(&device, &mut guest, obj(1, 10));
    for n in 11..=12 {
        let create = naming_no_function(render_pipeline_create(obj(1, n), obj(1, 10)));
        guest.send(&device, create);
        expect_reflection(&mut guest, obj(1, n), RGFX_PIPELINE_REFUSED);
    }
    guest.send(
        &device,
        naming_no_function(compute_pipeline_create(obj(1, 13), obj(1, 10))),
    );
    expect_reflection(&mut guest, obj(1, 13), RGFX_PIPELINE_REFUSED);
    guest.send(&device, compute_pipeline_create(obj(1, 14), obj(1, 99)));
    expect_reflection(&mut guest, obj(1, 14), RGFX_PIPELINE_REFUSED);
    // The library's own creates are still made.
    guest.send(&device, render_pipeline_create(obj(1, 15), obj(1, 10)));
    expect_reflection(&mut guest, obj(1, 15), RGFX_PIPELINE_OK);
    let lines = lines.end();
    assert_eq!(count("decode-no-function") - before.0, 3);
    assert_eq!(count("decode-bad-reference") - before.1, 1);
    let not_carried_out: Vec<String> = (lines.iter())
        .filter(|line| line.contains("was not carried out"))
        .cloned()
        .collect();
    let logged = |kind: &str, why: &str| {
        (not_carried_out.iter())
            .filter(|line| line.starts_with(kind) && line.ends_with(why))
            .count()
    };
    assert_eq!(not_carried_out.len(), 3, "{not_carried_out:?}");
    // Each line ends with the functions its create names, where it names one.
    let named = "NoFunction; by name: fragment fmain";
    assert_eq!(logged("a render pipeline create", named), 1, "{lines:?}");
    assert_eq!(logged("a compute pipeline create", "NoFunction"), 1);
    let named = "BadReference; by name: kernel cmain";
    assert_eq!(logged("a compute pipeline create", named), 1, "{lines:?}");
}

/// A `HEAP_CREATE` of a Private Automatic heap `obj_id` of 1 MiB.
fn heap_create(obj_id: u64) -> Vec<u8> {
    heap_create_of(obj_id, HEAP_PRIVATE)
}

/// `MTLResourceStorageModePrivate`, as a heap's resource options carry it.
const HEAP_PRIVATE: u32 = 0x20;
/// `MTLResourceStorageModeShared`, as a heap's resource options carry it.
const HEAP_SHARED: u32 = 0;

/// A `HEAP_CREATE` of an Automatic heap `obj_id` of 1 MiB, of resource `options`.
fn heap_create_of(obj_id: u64, options: u32) -> Vec<u8> {
    RgfxHeapCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_HEAP_CREATE, 0, 0),
        obj_id,
        gpu_address: 0x6_0000,
        size_bytes: 1 << 20,
        options,
        heap_type: 0,
    }
    .as_bytes()
    .to_vec()
}

/// A `TEXTURE_CREATE` of texture `obj_id` at `offset` in heap `heap`, at `resource_id`: of the
/// Private storage of [`heap_create`]'s heap, as a texture placed in a heap takes its modes.
fn heap_texture_create(obj_id: u64, resource_id: u64, heap: u64, offset: u64) -> Vec<u8> {
    let mut m = RgfxTextureCreate::read_from_bytes(&texture_create(obj_id, resource_id)).unwrap();
    m.heap_obj_id = heap;
    m.heap_offset = offset;
    m.desc.options = HEAP_PRIVATE;
    m.as_bytes().to_vec()
}

/// The platform ending the process at a texture's or a buffer's create, or at a texture's
/// placement in a heap (the Vulkan runtime refusing a placement at an offset in an Automatic
/// heap, which Metal's validation fails), refuses the create: nothing is made, the device goes
/// on, and the next creates are made
#[test]
fn a_create_the_platform_refuses_makes_nothing() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let first = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    guest.send(&device, resource_id_chunk(3, 7));
    guest.send(&device, heap_create(obj(3, 9)));
    let faults = platform.faults();
    faults.at("MTLDevice", "newTextureWithDescriptor:", 0, Fault::Crash);
    faults.at("MTLDevice", "newBufferWithDescriptor:", 0, Fault::Crash);
    faults.at(
        "MTLHeap",
        "newTextureWithDescriptor:offset:",
        0,
        Fault::Crash,
    );
    guest.send(&device, texture_create(obj(3, 1), first));
    guest.send(&device, buffer_create(obj(3, 2)));
    guest.send(
        &device,
        heap_texture_create(obj(3, 5), first + 2, obj(3, 9), 0x4000),
    );
    carried_out_of(&device, &mut guest, 3);
    assert_eq!(
        device.decoder_object_count(),
        1,
        "the three creates refused"
    );
    guest.send(&device, texture_create(obj(3, 3), first + 1));
    guest.send(&device, buffer_create(obj(3, 4)));
    guest.send(
        &device,
        heap_texture_create(obj(3, 6), first + 3, obj(3, 9), 0x4000),
    );
    carried_out_of(&device, &mut guest, 3);
    assert_eq!(
        device.decoder_object_count(),
        4,
        "the heap, and the next texture, buffer and placed texture"
    );
}

/// An x86-64 guest's device makes no Shared heap a `HEAP_CREATE` asks, as the x86 Macs' Metal
/// makes none (the AMD 5300M and the Intel 630 end the process at its descriptor): the create
/// stands refused, and the platform is never asked for it; its Private heap is made. An arm64
/// guest's device makes both, as the M3 Max's Metal does
#[test]
fn an_x86_64_guest_s_device_makes_no_shared_heap() {
    let heaps = |guest_arch: GuestArch| {
        let platform = Arc::new(FakePlatform::new());
        let config = GraphicsConfig {
            guest_arch,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
        device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        let mut guest = Guest::new(&device);
        guest.send(&device, heap_create_of(obj(3, 9), HEAP_SHARED));
        guest.send(&device, heap_create_of(obj(3, 8), HEAP_PRIVATE));
        carried_out_of(&device, &mut guest, 3);
        let asked = (platform.call_log().calls().iter())
            .filter(|c| c.sel == "newHeapWithDescriptor:")
            .count();
        (device.decoder_object_count(), asked)
    };
    assert_eq!(
        heaps(GuestArch::X86_64),
        (1, 1),
        "the Private heap alone, the Shared one never asked"
    );
    assert_eq!(heaps(GuestArch::Arm64), (2, 2), "both heaps");
}

/// An arm64 guest's heap texture size query and heap `TEXTURE_CREATE` of `RGB10A8_2P_XR10`
/// (550), a two-plane XR10 format, reach the platform as the guest sent them. The guest's bundle
/// makes textures of it under an Apple GPU's rules, in heaps too. The query is answered with the
/// platform's size and alignment, and the texture is made at the guest's offset in a Private heap
/// and in a Shared one. The decoder adds no refusal of the format: on the Vulkan platform, it
/// waits only for metal2vulkan-runtime's texture of it, which neither sizes nor makes one yet
/// (`rt-refused-texture-format-550`, answered `REFUSED`, which the guest answers with its own
/// bound). Its sRGB twin (551) stays the runtime's typed refusal, answered `REFUSED` and taken by
/// the guest's bound, as any shape the platform refuses (`decode`'s
/// `heap_texture_sizes_are_the_devices`)
#[test]
fn a_two_plane_xr10_texture_is_sized_and_placed_in_a_heap_by_the_platform() {
    const FORMAT: u32 = 550;
    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        guest_arch: GuestArch::Arm64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let texture = RgfxTextureCreate::read_from_bytes(&texture_create(obj(3, 1), 0)).unwrap();
    let query = RgfxHeapTextureSizeAndAlign {
        header: RgfxMsgHeader::of(RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN, 0, 0),
        obj_id: obj(3, 1),
        desc: RgfxTextureDescriptor {
            pixel_format: FORMAT,
            options: HEAP_PRIVATE,
            ..texture.desc
        },
    };
    guest.send(&device, query.as_bytes().to_vec());
    let bytes = guest.event().expect("a SIZE_AND_ALIGN");
    let answer = RgfxSizeAndAlign::read_from_bytes(&bytes).unwrap();
    // The fake's size of 64 x 64 texels: 4 bytes a texel, at its 16 KiB alignment.
    assert_eq!(
        (answer.status, answer.size, answer.align),
        (RGFX_STATUS_OK, 0x4000, 0x4000)
    );

    let first = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    guest.send(&device, resource_id_chunk(3, 7));
    guest.send(&device, heap_create_of(obj(3, 9), HEAP_PRIVATE));
    guest.send(&device, heap_create_of(obj(3, 8), HEAP_SHARED));
    for (n, heap, options) in [(2, obj(3, 9), HEAP_PRIVATE), (3, obj(3, 8), HEAP_SHARED)] {
        let create = heap_texture_create(obj(3, n), first + n, heap, 0x4000);
        let mut m = RgfxTextureCreate::read_from_bytes(&create).unwrap();
        m.desc.pixel_format = FORMAT;
        m.desc.options = options;
        guest.send(&device, m.as_bytes().to_vec());
    }
    carried_out_of(&device, &mut guest, 3);
    assert_eq!(
        device.decoder_object_count(),
        4,
        "both heaps and both textures"
    );
    let log = platform.call_log();
    let placed = log.calls_to("newTextureWithDescriptor:offset:");
    assert_eq!(placed.len(), 2);
    for call in placed {
        assert_eq!(call.args[1], Arg::U64(0x4000));
        let descriptor = call.args[0].as_obj().expect("a descriptor");
        let formats: Vec<Arg> = (log.calls_on(descriptor).into_iter())
            .filter(|c| c.sel == "setPixelFormat:")
            .flat_map(|c| c.args)
            .collect();
        assert_eq!(formats, [Arg::U64(u64::from(FORMAT))]);
    }
}

/// A `TEXTURE_VIEW` in `pixel_format` of levels `levels` and slices `slices` of texture `parent`,
/// as view `obj_id` at resource id `resource_id`.
fn texture_view(
    obj_id: u64,
    parent: u64,
    resource_id: u64,
    pixel_format: u32,
    levels: (u32, u32),
    slices: (u32, u32),
) -> Vec<u8> {
    RgfxTextureView {
        header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_VIEW, 0, 0),
        obj_id,
        parent_obj_id: parent,
        resource_id,
        pixel_format,
        flags: RGFX_TEXTURE_VIEW_SUBRANGE,
        texture_type: 2,
        level_start: levels.0,
        level_count: levels.1,
        slice_start: slices.0,
        slice_count: slices.1,
        swizzle: 0,
    }
    .as_bytes()
    .to_vec()
}

/// The platform ending the process at a view, as it does at one Metal makes not (levels outside
/// the texture, a format of another class), refuses the view: nothing is made, the device goes
/// on, and the next view of the texture is made
#[test]
fn a_view_the_platform_refuses_makes_nothing() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let first = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    guest.send(&device, resource_id_chunk(3, 7));
    guest.send(&device, texture_create(obj(3, 1), first));
    platform.faults().at(
        "MTLTexture",
        "newTextureViewWithPixelFormat:textureType:levels:slices:resourceIndex:",
        0,
        Fault::Crash,
    );
    guest.send(
        &device,
        texture_view(obj(3, 2), obj(3, 1), first + 1, 80, (3, 1), (0, 1)),
    );
    carried_out_of(&device, &mut guest, 3);
    assert_eq!(device.decoder_object_count(), 1, "the view refused");
    guest.send(
        &device,
        texture_view(obj(3, 3), obj(3, 1), first + 2, 81, (0, 1), (0, 1)),
    );
    carried_out_of(&device, &mut guest, 3);
    assert_eq!(
        device.decoder_object_count(),
        2,
        "the texture and its next view"
    );
}

/// The platform ending the process at an encode in a command buffer fails that command buffer:
/// its completion carries an error, and the queue's next command buffer runs and completes
#[test]
fn an_encode_the_platform_refuses_fails_its_command_buffer() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            3,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            0
        ),
        RGFX_STATUS_OK
    );
    make_library(&device, &mut guest, obj(3, 10));
    guest.send(&device, compute_pipeline_create(obj(3, 11), obj(3, 10)));
    expect_reflection(&mut guest, obj(3, 11), RGFX_PIPELINE_OK);
    platform.faults().at(
        "MTLComputeCommandEncoder",
        "setComputePipelineState:",
        0,
        Fault::Crash,
    );
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    ring.send(&device, compute_command_buffer(obj(3, 1), 100, obj(3, 11)));
    assert!(complete_until_event(&platform, &mut ring), "no completion");
    let failed = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!(failed.cb_obj_id, 100);
    assert_ne!(failed.status, RGFX_CB_OK);
    // It fails as an internal error, `MTLCommandBufferErrorInternal` the code the guest's buffer
    // reports, never `MTLCommandBufferErrorNone` (0).
    assert_eq!((failed.status, failed.error_code), (RGFX_CB_INTERNAL, 1));
    ring.send(&device, compute_command_buffer(obj(3, 1), 101, obj(3, 11)));
    assert!(complete_until_event(&platform, &mut ring), "no completion");
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!(done.cb_obj_id, 101);
    assert_eq!(done.status, RGFX_CB_OK);
}

/// A commit the platform refuses for want of memory fails its command buffer with Metal's
/// out-of-memory error, posted by its stand-in, and by the host itself where the stand-in's commit
/// is refused too; one refused for anything else fails with the internal error both ways. The
/// queue's next command buffer completes.
#[test]
fn a_commit_refused_for_memory_fails_its_command_buffer_out_of_memory() {
    use reims_vgpu_vulkan::core::testkit::Step;
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let rings = (SUBMIT_OFF, COMPLETE_OFF);
    assert_eq!(
        create_queue(&device, &mut guest, 3, 1, rings, RING_DATA, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    let mut next = |cb: u64| {
        ring.send(&device, command_buffer(obj(3, 1), cb));
        assert!(complete_until_event(&platform, &mut ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!(done.cb_obj_id, cb);
        (done.status, done.error_code)
    };
    let other = Step::raise("NSInternalInconsistencyException", "refused");
    let mut cb = 100;
    for (step, code) in [(Step::RaiseMemory, 8), (other, 1)] {
        // Its own commit, then its stand-in's too.
        for refused in [1, 2] {
            platform.script().push_n("commit", refused, step.clone());
            assert_eq!(next(cb), (RGFX_CB_INTERNAL, code), "{step:?} {refused}");
            assert_eq!(next(cb + 1), (RGFX_CB_OK, 0), "{step:?} {refused}");
            cb += 2;
        }
    }
}

/// A `SHARED_EVENT_CREATE` of shared event `obj_id`, at `initial_value`.
fn shared_event_create(obj_id: u64, initial_value: u64) -> Vec<u8> {
    RgfxSharedEventCreate {
        header: RgfxMsgHeader::of(
            RGFX_CMD_SHARED_EVENT_CREATE,
            size_of::<RgfxSharedEventCreate>(),
            0,
        ),
        obj_id,
        initial_value,
    }
    .as_bytes()
    .to_vec()
}

/// A `COMMAND_BUFFER` `cb_obj_id` on queue `queue_obj_id` that signals shared event `event` to 4,
/// draws with render pipeline `pipeline` in a pass of no attachments, and signals `event` to 5.
fn render_command_buffer(queue_obj_id: u64, cb_obj_id: u64, pipeline: u64, event: u64) -> Vec<u8> {
    use reims_vgpu_graphics::ops::render::{
        RGFX_OP_RENDER_DRAW_PRIMITIVES, RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
        RgfxOpDrawPrimitives, RgfxOpSetPipelineState,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END, RGFX_OP_SIGNAL_EVENT,
        RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT, RGFX_PASS_FLAG_RT_SIZE, RgfxOpEvent,
        RgfxOpHeader, RgfxRenderPassDesc,
    };
    let op = |tag: u16, body: &[u8]| {
        let mut bytes = RgfxOpHeader {
            tag,
            flags: 0,
            len: (8 + body.len()) as u32,
        }
        .as_bytes()
        .to_vec();
        bytes.extend_from_slice(body);
        bytes
    };
    let signal = |value: u64| {
        op(
            RGFX_OP_SIGNAL_EVENT,
            RgfxOpEvent {
                event_obj_id: event,
                value,
            }
            .as_bytes(),
        )
    };
    let mut ops = signal(4);
    ops.extend(op(
        RGFX_OP_ENCODER_BEGIN_RENDER,
        RgfxRenderPassDesc {
            flags: RGFX_PASS_FLAG_RT_SIZE | RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT,
            render_target_width: 64,
            render_target_height: 64,
            default_raster_sample_count: 1,
            ..RgfxRenderPassDesc::default()
        }
        .as_bytes(),
    ));
    ops.extend(op(
        RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
        RgfxOpSetPipelineState {
            pipeline_obj_id: pipeline,
        }
        .as_bytes(),
    ));
    ops.extend(op(
        RGFX_OP_RENDER_DRAW_PRIMITIVES,
        RgfxOpDrawPrimitives {
            primitive_type: 3,
            vertex_start: 0,
            vertex_count: 3,
        }
        .as_bytes(),
    ));
    ops.extend(op(RGFX_OP_ENCODER_END, &[]));
    ops.extend(signal(5));
    let mut bytes = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER, 0, 0),
        queue_obj_id,
        cb_obj_id,
        op_bytes: ops.len() as u64,
    }
    .as_bytes()
    .to_vec();
    bytes.extend(ops);
    bytes
}

/// The bytes of op `tag` with `body`.
fn an_op(tag: u16, body: &[u8]) -> Vec<u8> {
    use reims_vgpu_graphics::ops::RgfxOpHeader;

    let len = (size_of::<RgfxOpHeader>() + body.len()) as u32;
    [RgfxOpHeader { tag, flags: 0, len }.as_bytes(), body].concat()
}

/// A `COMMAND_BUFFER_PIECE` that starts buffer `cb_obj_id`, and the bytes of its ops: one op, which
/// opens a render pass of no attachments, and then `more`, written at region offset `at`, a block
/// of the queue's process.
fn first_piece(
    device: &GraphicsDevice<FakePlatform>,
    cb_obj_id: u64,
    at: u64,
    more: &[u8],
) -> (Vec<u8>, u64) {
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT,
        RGFX_PASS_FLAG_RT_SIZE, RgfxRenderPassDesc,
    };

    let pass = RgfxRenderPassDesc {
        flags: RGFX_PASS_FLAG_RT_SIZE | RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT,
        render_target_width: 64,
        render_target_height: 64,
        default_raster_sample_count: 1,
        ..RgfxRenderPassDesc::default()
    };
    let begin = an_op(RGFX_OP_ENCODER_BEGIN_RENDER, pass.as_bytes());
    let ops = [begin.as_slice(), more].concat();
    // SAFETY: the block lies inside the device's region, mapped at its base while the device
    // lives, and nothing else writes it.
    unsafe {
        std::ptr::copy_nonoverlapping(
            ops.as_ptr(),
            device.region_base().add(at as usize),
            ops.len(),
        );
    }
    let piece = RgfxCommandBufferPiece {
        header: RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER_PIECE, 0, 0),
        cb_obj_id,
        region_offset: at,
        before: 0,
        op_bytes: ops.len() as u32,
        flags: 0,
    };
    (piece.as_bytes().to_vec(), ops.len() as u64)
}

/// The `COMMAND_BUFFER` of buffer `cb_obj_id` of queue `queue_obj_id`, whose pieces hold `before`
/// bytes of ops, with `ops` after them.
fn after_pieces(queue_obj_id: u64, cb_obj_id: u64, before: u64, ops: &[u8]) -> Vec<u8> {
    use reims_vgpu_graphics::ops::{RGFX_OP_PIECES_BEFORE, RgfxOpPiecesBefore};

    let pieces = RgfxOpPiecesBefore { op_bytes: before };
    let ops = [&an_op(RGFX_OP_PIECES_BEFORE, pieces.as_bytes()), ops].concat();
    let mut message = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER, 0, 0),
        queue_obj_id,
        cb_obj_id,
        op_bytes: ops.len() as u64,
    }
    .as_bytes()
    .to_vec();
    message.extend(ops);
    message
}

/// The first ops of a buffer its process still encodes are recorded as they come on its queue's
/// ring, and its commit goes on from them and completes; one still open as its queue is destroyed,
/// its process ends or the device is reset is let go of there: its encoder ended, nothing of it
/// committed or kept
#[test]
fn a_buffer_in_pieces_completes_and_one_left_open_goes_with_its_queue_process_or_device() {
    use reims_vgpu_graphics::ops::RGFX_OP_ENCODER_END;

    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const PIECES: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    type End = fn(&GraphicsDevice<FakePlatform>, &mut Guest);
    let ends: [End; 3] = [
        |device, guest| guest.send(device, object_destroy(obj(1, 1))),
        |device, guest| guest.send(device, context_close(1)),
        |device, _| device.reset(),
    ];
    for (n, end) in ends.into_iter().enumerate() {
        let raised = Arc::new(AtomicU32::new(0));
        let (device, platform) = headless_on(&raised);
        device.mmio_write(
            RGFX_REG_DRIVER_FEATURES_EXT.into(),
            RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES,
        );
        device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        let mut guest = Guest::new(&device);
        let rings = (SUBMIT_OFF, COMPLETE_OFF);
        assert_eq!(
            create_queue(&device, &mut guest, 1, 1, rings, RING_DATA, 0),
            RGFX_STATUS_OK
        );
        guest.send(&device, block_grant(1, PIECES, 0x1_0000));
        carried_out_of(&device, &mut guest, 1);
        let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
        let count = |sel: &str| platform.call_log().calls_to(sel).len();
        let opened = |n| eventually(|| count("renderCommandEncoderWithDescriptor:") == n);

        let (piece, before) = first_piece(&device, 100, PIECES, &[]);
        ring.send(&device, piece);
        assert!(opened(1), "the piece was not recorded before its commit");
        assert_eq!(count("commit"), 0);
        let end_pass = an_op(RGFX_OP_ENCODER_END, &[]);
        let message = after_pieces(obj(1, 1), 100, before, &end_pass);
        ring.send(&device, message);
        assert!(complete_until_event(&platform, &mut ring), "no completion");
        let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
        assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));
        assert_eq!((count("endEncoding"), count("commit")), (1, 1));
        assert_eq!(device.control.early.counts(), (0, 0));

        ring.send(&device, first_piece(&device, 101, PIECES + 0x1000, &[]).0);
        assert!(opened(2), "the second buffer was not recorded");
        assert_eq!(device.control.early.counts(), (1, 1));
        end(&device, &mut guest);
        assert!(
            eventually(|| device.control.early.counts() == (0, 0) && count("endEncoding") == 2),
            "end {n} left the open buffer"
        );
        assert_eq!(count("commit"), 1, "end {n} committed the open buffer");
    }
}

/// A buffer in pieces has its place where its `COMMAND_BUFFER` came, behind one committed after its
/// first piece; where every piece was recorded a doorbell's thread answers it there, before its
/// begin, as one of no pieces, and it completes. A fault of a recorded piece fails its buffer after
/// that answer, and the buffer behind it runs. One with a piece that was kept is answered by its
/// queue's thread alone.
///
/// The write answers a buffer only where no thread holds a lock it tries
/// ([`a_doorbell_write_answers_a_command_buffer_on_its_thread`]), so each kind is sent until one is
/// answered there, 64 times at most.
#[test]
fn a_buffer_of_recorded_pieces_is_answered_at_its_doorbell_in_its_place() {
    use reims_vgpu_graphics::ops::render::{
        RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, RgfxOpSetPipelineState,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SUBMITTED,
    };

    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const PIECES: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let raised = Arc::new(super::Mutex::new(Vec::<Option<String>>::new()));
    let record = Arc::clone(&raised);
    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |vector| {
                if vector == 1 {
                    let name = std::thread::current().name().map(str::to_owned);
                    record.lock().push(name);
                }
            })),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let (rings, queue) = ((SUBMIT_OFF, COMPLETE_OFF), obj(1, 1));
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, rings, RING_DATA, 1),
        RGFX_STATUS_OK
    );
    guest.send(&device, block_grant(1, PIECES, 0x1_0000));
    carried_out_of(&device, &mut guest, 1);
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    let here = std::thread::current().name().map(str::to_owned);
    let event = |ring: &mut QueueRing| {
        assert!(complete_until_event(&platform, ring), "no event");
        ring.event().unwrap()
    };

    let end_pass = an_op(RGFX_OP_ENCODER_END, &[]);
    let unknown = RgfxOpSetPipelineState {
        pipeline_obj_id: obj(1, 77),
    };
    let fault = an_op(RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, unknown.as_bytes());
    let blit = [end_pass.clone(), an_op(RGFX_OP_ENCODER_BEGIN_BLIT, &[])].concat();
    let asks = [end_pass, an_op(RGFX_OP_SUBMITTED, &[])].concat();
    let (mut cb, mut committed) = (100, Vec::new());
    // What follows the pass's begin in the piece; whether the piece is recorded; the most sent.
    for (more, recorded, most) in [
        (&[][..], true, 64),
        (&fault[..], true, 64),
        (&blit[..], false, 8),
    ] {
        let mut answered = false;
        for _ in 0..most {
            let (piece, before) = first_piece(&device, cb, PIECES, more);
            ring.send(&device, piece);
            assert!(
                eventually(|| device.control.early.counts() == (1, usize::from(recorded))),
                "the piece was not taken as it is to be"
            );
            // Another buffer, committed between the two.
            ring.send(&device, command_buffer(queue, cb + 1));
            let done = RgfxCbComplete::read_from_bytes(&event(&mut ring)).unwrap();
            assert_eq!((done.cb_obj_id, done.status), (cb + 1, RGFX_CB_OK));

            wait_idle(&device, SUBMIT_OFF);
            ring.arm();
            let raises = raised.lock().len();
            ring.publish(after_pieces(queue, cb, before, &asks));
            device.mmio_write_taking(RGFX_REG_DOORBELL.into(), SUBMIT_OFF as u32);
            answered = raised.lock()[raises..].contains(&here);
            let submitted = RgfxCbSubmitted::read_from_bytes(&event(&mut ring)).unwrap();
            assert_eq!(
                (submitted.header.r#type, submitted.cb_obj_id),
                (RGFX_EVT_CB_SUBMITTED, cb)
            );
            let done = RgfxCbComplete::read_from_bytes(&event(&mut ring)).unwrap();
            assert_eq!(
                (done.header.r#type, done.cb_obj_id),
                (RGFX_EVT_CB_COMPLETE, cb)
            );
            assert_eq!(done.status == RGFX_CB_OK, more != fault, "buffer {cb}");
            committed.extend([cb + 1, cb]);
            cb += 2;
            if answered {
                break;
            }
        }
        assert_eq!(answered, recorded, "at the doorbell, with {more:?}");
    }
    let scheduled: Vec<u64> = ring.scheduled.iter().map(|s| s.1).collect();
    assert_eq!(scheduled, committed, "in the order they were committed");
    assert_eq!(device.control.early.counts(), (0, 0));
}

/// A command buffer whose draw sets a render pipeline the host refused (a create the bundle
/// posts unanswered, as one equal to an accepted create, "Known pipeline creates") is carried out
/// as Metal would carry it out with the pipeline made, but for the draw, which is dropped: it
/// completes in its queue's order, with the shared event values it signals posted ahead of its
/// completion, and the buffer after it runs; its completion tells the guest of the refused
/// pipeline, failing with Metal's invalid-resource error (`decode::refused`).
#[test]
fn a_command_buffer_naming_a_refused_pipeline_drops_its_draw_and_is_told() {
    const DRAW: &str = "drawPrimitives:vertexStart:vertexCount:";
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            3,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            0
        ),
        RGFX_STATUS_OK
    );
    guest.send(&device, shared_event_create(obj(3, 20), 0));
    make_library(&device, &mut guest, obj(3, 10));
    platform.faults().at(
        "MTLDevice",
        "newRenderPipelineStateWithDescriptor:error:",
        0,
        Fault::Crash,
    );
    guest.send(&device, render_pipeline_create(obj(3, 11), obj(3, 10)));
    expect_reflection(&mut guest, obj(3, 11), RGFX_PIPELINE_REFUSED);
    assert_eq!(device.decoder_refused_ids(), [obj(3, 11)]);

    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    ring.send(&device, command_buffer(obj(3, 1), 100));
    ring.send(
        &device,
        render_command_buffer(obj(3, 1), 101, obj(3, 11), obj(3, 20)),
    );
    ring.send(&device, command_buffer(obj(3, 1), 102));
    // Three buffers wait on the GPU, and nothing is answered before the first finishes.
    committed(&platform, 3);
    assert!(
        !ring.has_event(),
        "a buffer was answered before the one before it finished"
    );

    platform.world().complete_all(CompleteOn::Caller);
    let mut got = Vec::new();
    for _ in 0..5 {
        let bytes = ring
            .event()
            .expect("an event on the queue's completion ring");
        let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
        got.push(match header.r#type {
            RGFX_EVT_CB_COMPLETE => {
                let done = RgfxCbComplete::read_from_bytes(&bytes).unwrap();
                (header.r#type, done.cb_obj_id, u64::from(done.status))
            }
            RGFX_EVT_EVENT_SIGNALLED => {
                let signalled = RgfxEventSignalled::read_from_bytes(&bytes).unwrap();
                (header.r#type, signalled.obj_id, signalled.value)
            }
            other => panic!("event {other:#x} on the queue's completion ring"),
        });
    }
    assert_eq!(
        got,
        [
            (RGFX_EVT_CB_COMPLETE, 100, u64::from(RGFX_CB_OK)),
            (RGFX_EVT_EVENT_SIGNALLED, obj(3, 20), 4),
            (RGFX_EVT_EVENT_SIGNALLED, obj(3, 20), 5),
            (
                RGFX_EVT_CB_COMPLETE,
                101,
                u64::from(RGFX_CB_INVALID_RESOURCE)
            ),
            (RGFX_EVT_CB_COMPLETE, 102, u64::from(RGFX_CB_OK)),
        ]
    );
    // All three ran on the GPU; the draw with the refused pipeline did not.
    let scheduled: Vec<u64> = ring.scheduled.iter().map(|&(_, cb)| cb).collect();
    assert_eq!(scheduled, [100, 101, 102]);
    assert_eq!(platform.call_log().count(DRAW), 0);
    assert!(!ring.has_event());
}

/// The op `tag` with `body`, as a command buffer's stream holds it.
fn op_of(tag: u16, body: &[u8]) -> (u16, Vec<u8>) {
    (tag, body.to_vec())
}

/// What names an object whose posted create the host refused is dropped, and the rest of the
/// command buffer that names it runs (`decode::refused`): a pass with it as an attachment is
/// skipped, a binding of it binds nil and the draws after it run, as with nil bound, a copy from
/// it is dropped and the fill beside it is not, a wait for an event of it is dropped, and a
/// signal of a shared event of it still reaches the guest. The buffer's completion tells the
/// guest so, failing with Metal's invalid-resource error. A create over it stands refused in
/// turn, and its destroy lets the id go.
#[test]
fn what_names_a_refused_create_is_dropped_and_its_command_buffer_is_told() {
    use reims_vgpu_graphics::ops::blit::{
        RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RGFX_OP_BLIT_FILL_BUFFER,
        RgfxBlitOpCopyTextureToBuffer, RgfxBlitOpFillBuffer,
    };
    use reims_vgpu_graphics::ops::render::{
        RGFX_OP_RENDER_DRAW_PRIMITIVES, RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
        RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, RgfxOpDrawPrimitives, RgfxOpSetPipelineState,
        RgfxOpSetTexture,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END,
        RGFX_OP_SIGNAL_EVENT, RGFX_OP_WAIT_EVENT, RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT,
        RGFX_PASS_FLAG_RT_SIZE, RGFX_RENDER_PASS_COLOR_OFFSET, RgfxOpEvent,
        RgfxRenderPassColorAttachment, RgfxRenderPassDesc,
    };
    const DRAW: &str = "drawPrimitives:vertexStart:vertexCount:";
    const BIND: &str = "setFragmentTexture:atIndex:";
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, mut ring) = one_queue(&raised);
    let first = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    guest.send(&device, resource_id_chunk(1, 7));
    let (texture, refused_texture, buffer) = (obj(1, 10), obj(1, 11), obj(1, 12));
    let (refused_event, view, pipeline) = (obj(1, 13), obj(1, 14), obj(1, 21));
    guest.send(&device, texture_create(texture, first));
    guest.send(&device, buffer_create(buffer));
    make_library(&device, &mut guest, obj(1, 20));
    guest.send(&device, render_pipeline_create(pipeline, obj(1, 20)));
    expect_reflection(&mut guest, pipeline, RGFX_PIPELINE_OK);
    let faults = platform.faults();
    faults.at("MTLDevice", "newTextureWithDescriptor:", 0, Fault::Nil);
    faults.at("MTLDevice", "newSharedEvent", 0, Fault::Nil);
    guest.send(&device, texture_create(refused_texture, first + 1));
    guest.send(&device, shared_event_create(refused_event, 0));
    guest.send(
        &device,
        texture_view(view, refused_texture, first + 2, 80, (0, 1), (0, 1)),
    );
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(
        device.decoder_refused_ids(),
        [refused_texture, refused_event, view]
    );

    let mut attached = RgfxRenderPassDesc {
        color_count: 1,
        ..RgfxRenderPassDesc::default()
    }
    .as_bytes()
    .to_vec();
    attached.resize(RGFX_RENDER_PASS_COLOR_OFFSET as usize, 0);
    attached.extend_from_slice(
        RgfxRenderPassColorAttachment {
            texture_obj_id: refused_texture,
            ..RgfxRenderPassColorAttachment::default()
        }
        .as_bytes(),
    );
    let sized = RgfxRenderPassDesc {
        flags: RGFX_PASS_FLAG_RT_SIZE | RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT,
        render_target_width: 64,
        render_target_height: 64,
        default_raster_sample_count: 1,
        ..RgfxRenderPassDesc::default()
    };
    let set_pipeline = RgfxOpSetPipelineState {
        pipeline_obj_id: pipeline,
    };
    let draw = RgfxOpDrawPrimitives {
        primitive_type: 3,
        vertex_start: 0,
        vertex_count: 3,
    };
    let bind = |texture_obj_id| RgfxOpSetTexture {
        texture_obj_id,
        index: 0,
    };
    let event = |value| RgfxOpEvent {
        event_obj_id: refused_event,
        value,
    };
    let ops = [
        // A pass with the refused texture as its attachment: skipped whole.
        op_of(RGFX_OP_ENCODER_BEGIN_RENDER, &attached),
        op_of(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            set_pipeline.as_bytes(),
        ),
        op_of(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes()),
        op_of(RGFX_OP_ENCODER_END, &[]),
        // A pass that binds it: nil is bound there, and its draws run, as Metal's do with nil
        // bound (oracle_nilbind).
        op_of(RGFX_OP_ENCODER_BEGIN_RENDER, sized.as_bytes()),
        op_of(
            RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE,
            set_pipeline.as_bytes(),
        ),
        op_of(
            RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
            bind(refused_texture).as_bytes(),
        ),
        op_of(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes()),
        op_of(
            RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE,
            bind(texture).as_bytes(),
        ),
        op_of(RGFX_OP_RENDER_DRAW_PRIMITIVES, draw.as_bytes()),
        op_of(RGFX_OP_ENCODER_END, &[]),
        // A copy from it is dropped; the fill beside it is not.
        op_of(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
        op_of(
            RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER,
            RgfxBlitOpCopyTextureToBuffer {
                source_texture_obj_id: refused_texture,
                destination_buffer_obj_id: buffer,
                source_size_width: 64,
                source_size_height: 1,
                source_size_depth: 1,
                destination_bytes_per_row: 256,
                destination_bytes_per_image: 256,
                ..RgfxBlitOpCopyTextureToBuffer::default()
            }
            .as_bytes(),
        ),
        op_of(
            RGFX_OP_BLIT_FILL_BUFFER,
            RgfxBlitOpFillBuffer {
                buffer_obj_id: buffer,
                range_location: 0,
                range_length: 0x100,
                value: 7,
                ..RgfxBlitOpFillBuffer::default()
            }
            .as_bytes(),
        ),
        op_of(RGFX_OP_ENCODER_END, &[]),
        // The refused shared event: its wait is dropped, its signal reaches the guest.
        op_of(RGFX_OP_WAIT_EVENT, event(1).as_bytes()),
        op_of(RGFX_OP_SIGNAL_EVENT, event(2).as_bytes()),
    ];
    let ops: Vec<(u16, &[u8])> = ops.iter().map(|(tag, body)| (*tag, &body[..])).collect();
    ring.send(&device, command_buffer_of(obj(1, 1), 100, &ops));
    committed(&platform, 1);
    platform.world().complete_all(CompleteOn::Caller);
    let signalled = ring.event().expect("the shared event's value");
    let signalled = RgfxEventSignalled::read_from_bytes(&signalled).unwrap();
    assert_eq!((signalled.obj_id, signalled.value), (refused_event, 2));
    let done = ring.event().expect("the buffer's completion");
    let done = RgfxCbComplete::read_from_bytes(&done).unwrap();
    assert_eq!(
        (done.cb_obj_id, done.status, done.error_code),
        (100, RGFX_CB_INVALID_RESOURCE, 9)
    );

    let log = platform.call_log();
    assert_eq!(
        log.count("renderCommandEncoderWithDescriptor:"),
        1,
        "the pass skipped"
    );
    assert_eq!(
        log.count(DRAW),
        2,
        "the draw while it was bound runs, with nil there"
    );
    let binds: Vec<Vec<Arg>> = (log.calls().into_iter())
        .filter(|c| c.sel == BIND)
        .map(|c| c.args)
        .collect();
    assert_eq!(binds.len(), 2);
    assert_eq!(
        binds[0][0],
        Arg::Obj(None),
        "the refused texture bound as nil"
    );
    assert_ne!(binds[1][0], Arg::Obj(None));
    assert_eq!(log.count("fillBuffer:range:value:"), 1);
    assert_eq!(
        log.count(
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:\
             destinationOffset:destinationBytesPerRow:destinationBytesPerImage:"
        ),
        0
    );
    assert_eq!(log.count("encodeWaitForEvent:value:"), 0);
    assert_eq!(log.count("encodeSignalEvent:value:"), 0);

    // Its destroy lets the id go, as any object's.
    guest.send(&device, object_destroy(refused_texture));
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(device.decoder_refused_ids(), [refused_event, view]);
}

/// A posted create the platform refuses for want of memory stands refused for memory; one it
/// refuses for anything else, and one over a refused object, stand refused for something else
/// (`decode::refused::Cause`).
#[test]
fn a_create_refused_for_memory_stands_refused_for_memory() {
    use decode::refused::Cause;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, _ring) = one_queue(&raised);
    let first = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    guest.send(&device, resource_id_chunk(1, 7));
    let (buffer, heap, texture) = (obj(1, 10), obj(1, 11), obj(1, 12));
    let (refused_texture, view) = (obj(1, 13), obj(1, 14));
    let faults = platform.faults();
    let mut refuse = |sel, fault, create| {
        faults.at("MTLDevice", sel, 0, fault);
        guest.send(&device, create);
        carried_out_of(&device, &mut guest, 1);
    };
    const BUFFER: &str = "newBufferWithDescriptor:";
    const TEXTURE: &str = "newTextureWithDescriptor:";
    refuse(BUFFER, Fault::OutOfMemory, buffer_create(buffer));
    refuse(
        "newHeapWithDescriptor:",
        Fault::OutOfMemory,
        heap_create(heap),
    );
    refuse(TEXTURE, Fault::OutOfMemory, texture_create(texture, first));
    refuse(
        TEXTURE,
        Fault::Nil,
        texture_create(refused_texture, first + 1),
    );
    guest.send(
        &device,
        texture_view(view, texture, first + 2, 80, (0, 1), (0, 1)),
    );
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(
        device.decoder_refused_causes(),
        [
            (buffer, Cause::Memory),
            (heap, Cause::Memory),
            (texture, Cause::Memory),
            (refused_texture, Cause::Other),
            (view, Cause::Other),
        ]
    );
}

/// A `HEAP_OVER_HOST_MEMORY` of a Shared heap `obj_id` of `size_bytes` at region offset
/// `offset`.
fn heap_over_host_memory(obj_id: u64, offset: u64, size_bytes: u64) -> Vec<u8> {
    RgfxHeapOverHostMemory {
        header: RgfxMsgHeader::of(RGFX_CMD_HEAP_OVER_HOST_MEMORY, 0, 0),
        obj_id,
        region_offset: offset,
        size_bytes,
        ..RgfxHeapOverHostMemory::default()
    }
    .as_bytes()
    .to_vec()
}

/// A command buffer that names an object whose posted create the platform refused for want of
/// memory fails with Metal's out-of-memory error, under the internal status, whichever create
/// it was: a Private buffer, a buffer over the guest's memory, a heap, a heap over the guest's
/// memory, a texture (`decode::refused::Cause::Memory`). One that names an object refused for
/// anything else, or one made over a refused object, fails with Metal's invalid-resource error;
/// one that names both, with out-of-memory's; one that names neither completes.
#[test]
fn a_buffer_naming_an_object_refused_for_memory_fails_out_of_memory() {
    use reims_vgpu_graphics::ops::blit::{
        RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, RGFX_OP_BLIT_FILL_BUFFER,
        RgfxBlitOpCopyTextureToBuffer, RgfxBlitOpFillBuffer,
    };
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_USE_HEAPS, RgfxHeapBinding, RgfxOpUseHeaps,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END,
        RgfxComputePassDesc,
    };
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, mut ring) = one_queue(&raised);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    guest.send(&device, block_grant(1, BLOCK, 0x2_0000));
    let first = 1 + 7 * RGFX_RESOURCE_ID_SMALL_CHUNK;
    guest.send(&device, resource_id_chunk(1, 7));
    let made = obj(1, 30);
    guest.send(&device, buffer_create(made));
    carried_out_of(&device, &mut guest, 1);
    let (buffer, over, heap, heap_over) = (obj(1, 10), obj(1, 11), obj(1, 12), obj(1, 13));
    let (texture, other, view) = (obj(1, 14), obj(1, 15), obj(1, 16));
    const BUFFER: &str = "newBufferWithDescriptor:";
    const HEAP: &str = "newHeapWithDescriptor:";
    const TEXTURE: &str = "newTextureWithDescriptor:";
    let faults = platform.faults();
    let mut refuse = |sel, fault, create| {
        faults.at("MTLDevice", sel, 0, fault);
        guest.send(&device, create);
        carried_out_of(&device, &mut guest, 1);
    };
    refuse(BUFFER, Fault::OutOfMemory, buffer_create(buffer));
    refuse(
        BUFFER,
        Fault::OutOfMemory,
        buffer_over_host_memory(over, BLOCK, 0x8000),
    );
    refuse(HEAP, Fault::OutOfMemory, heap_create(heap));
    refuse(
        HEAP,
        Fault::OutOfMemory,
        heap_over_host_memory(heap_over, BLOCK + 0x1_0000, 0x1_0000),
    );
    refuse(TEXTURE, Fault::OutOfMemory, texture_create(texture, first));
    refuse(TEXTURE, Fault::Nil, texture_create(other, first + 1));
    guest.send(
        &device,
        texture_view(view, texture, first + 2, 80, (0, 1), (0, 1)),
    );
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(
        device.decoder_refused_ids(),
        [buffer, over, heap, heap_over, texture, other, view]
    );

    let fill = |buffer_obj_id| {
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id,
            range_location: 0,
            range_length: 0x100,
            value: 7,
            ..RgfxBlitOpFillBuffer::default()
        };
        op_of(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes())
    };
    let copy = |source_texture_obj_id| {
        let copy = RgfxBlitOpCopyTextureToBuffer {
            source_texture_obj_id,
            destination_buffer_obj_id: made,
            source_size_width: 64,
            source_size_height: 1,
            source_size_depth: 1,
            destination_bytes_per_row: 256,
            destination_bytes_per_image: 256,
            ..RgfxBlitOpCopyTextureToBuffer::default()
        };
        op_of(RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER, copy.as_bytes())
    };
    let blit = |op| {
        vec![
            op_of(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
            op,
            op_of(RGFX_OP_ENCODER_END, &[]),
        ]
    };
    let use_heap = |heap_obj_id| {
        let mut body = RgfxOpUseHeaps { count: 1 }.as_bytes().to_vec();
        body.extend_from_slice(RgfxHeapBinding { heap_obj_id }.as_bytes());
        vec![
            op_of(
                RGFX_OP_ENCODER_BEGIN_COMPUTE,
                RgfxComputePassDesc::default().as_bytes(),
            ),
            op_of(RGFX_OP_COMPUTE_USE_HEAPS, &body),
            op_of(RGFX_OP_ENCODER_END, &[]),
        ]
    };
    let memory = (RGFX_CB_INTERNAL, 8);
    let invalid = (RGFX_CB_INVALID_RESOURCE, 9);
    let cases = [
        ("a Private buffer", blit(fill(buffer)), memory),
        ("a buffer over the guest's memory", blit(fill(over)), memory),
        ("a heap", use_heap(heap), memory),
        (
            "a heap over the guest's memory",
            use_heap(heap_over),
            memory,
        ),
        ("a texture", blit(copy(texture)), memory),
        ("a texture refused for else", blit(copy(other)), invalid),
        ("a view of a texture refused", blit(copy(view)), invalid),
        (
            "both",
            [blit(copy(other)), blit(fill(buffer))].concat(),
            memory,
        ),
        ("neither", blit(fill(made)), (RGFX_CB_OK, 0)),
    ];
    for (n, (_, ops, _)) in cases.iter().enumerate() {
        let ops: Vec<(u16, &[u8])> = ops.iter().map(|(tag, body)| (*tag, &body[..])).collect();
        ring.send(&device, command_buffer_of(obj(1, 1), 100 + n as u64, &ops));
    }
    committed(&platform, cases.len());
    platform.world().complete_all(CompleteOn::Caller);
    for (n, (what, _, (status, code))) in cases.iter().enumerate() {
        let done = ring.event().expect("the buffer's completion");
        let done = RgfxCbComplete::read_from_bytes(&done).unwrap();
        assert_eq!(
            (done.cb_obj_id, done.status, done.error_code),
            (100 + n as u64, *status, *code),
            "{what}"
        );
    }
    assert!(!ring.has_event());
}

/// A command buffer told of an object whose posted create the host refused fails only in what
/// its completion says (`decode::refused`): the rest of its work runs, its signals of a plain
/// event and of a shared event are carried out, the shared event's value reaching the guest ahead
/// of the completion, and a later buffer that waits on the plain event runs and completes.
#[test]
fn a_buffer_told_of_a_refused_object_still_signals_and_its_waiter_runs() {
    use reims_vgpu_graphics::ops::blit::{RGFX_OP_BLIT_FILL_BUFFER, RgfxBlitOpFillBuffer};
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SIGNAL_EVENT, RGFX_OP_WAIT_EVENT,
        RgfxOpEvent,
    };
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, mut ring) = one_queue(&raised);
    let (event, shared, buffer, refused) = (obj(1, 10), obj(1, 11), obj(1, 12), obj(1, 13));
    guest.send(&device, event_create(event));
    guest.send(&device, shared_event_create(shared, 0));
    guest.send(&device, buffer_create(buffer));
    carried_out_of(&device, &mut guest, 1);
    (platform.faults()).at("MTLDevice", "newBufferWithDescriptor:", 0, Fault::Nil);
    guest.send(&device, buffer_create(refused));
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(device.decoder_refused_ids(), [refused]);

    let fill = |buffer_obj_id| {
        let fill = RgfxBlitOpFillBuffer {
            buffer_obj_id,
            range_location: 0,
            range_length: 0x100,
            value: 7,
            ..RgfxBlitOpFillBuffer::default()
        };
        op_of(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes())
    };
    let event_op = |tag, event_obj_id, value| {
        op_of(
            tag,
            RgfxOpEvent {
                event_obj_id,
                value,
            }
            .as_bytes(),
        )
    };
    let first = [
        op_of(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
        fill(refused),
        fill(buffer),
        op_of(RGFX_OP_ENCODER_END, &[]),
        event_op(RGFX_OP_SIGNAL_EVENT, event, 1),
        event_op(RGFX_OP_SIGNAL_EVENT, shared, 1),
    ];
    let second = [
        event_op(RGFX_OP_WAIT_EVENT, event, 1),
        op_of(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
        fill(buffer),
        op_of(RGFX_OP_ENCODER_END, &[]),
        event_op(RGFX_OP_SIGNAL_EVENT, shared, 2),
    ];
    for (cb, ops) in [(100, &first[..]), (101, &second[..])] {
        let ops: Vec<(u16, &[u8])> = ops.iter().map(|(tag, body)| (*tag, &body[..])).collect();
        ring.send(&device, command_buffer_of(obj(1, 1), cb, &ops));
    }
    committed(&platform, 2);
    platform.world().complete_all(CompleteOn::Caller);
    let mut got = Vec::new();
    for _ in 0..4 {
        let bytes = ring
            .event()
            .expect("an event on the queue's completion ring");
        let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
        got.push(match header.r#type {
            RGFX_EVT_CB_COMPLETE => {
                let done = RgfxCbComplete::read_from_bytes(&bytes).unwrap();
                (
                    header.r#type,
                    done.cb_obj_id,
                    done.status,
                    done.error_code.into(),
                )
            }
            RGFX_EVT_EVENT_SIGNALLED => {
                let signalled = RgfxEventSignalled::read_from_bytes(&bytes).unwrap();
                (header.r#type, signalled.obj_id, 0, signalled.value)
            }
            other => panic!("event {other:#x} on the queue's completion ring"),
        });
    }
    assert_eq!(
        got,
        [
            (RGFX_EVT_EVENT_SIGNALLED, shared, 0, 1),
            (RGFX_EVT_CB_COMPLETE, 100, RGFX_CB_INVALID_RESOURCE, 9),
            (RGFX_EVT_EVENT_SIGNALLED, shared, 0, 2),
            (RGFX_EVT_CB_COMPLETE, 101, RGFX_CB_OK, 0),
        ]
    );
    assert!(!ring.has_event());
    let log = platform.call_log();
    assert_eq!(
        log.count("fillBuffer:range:value:"),
        2,
        "the fills of the buffer the host holds, the refused one's dropped"
    );
    assert_eq!(log.count("encodeSignalEvent:value:"), 3);
    assert_eq!(log.count("encodeWaitForEvent:value:"), 1);
}

/// A `TEXTURE_FROM_IOSURFACE`: a BGRA8 texture `width` pixels square at resource id
/// `resource_id`, over the start of `buffer`, naming plane 0 of IOSurface `iosurface`, its copy's
/// writers `writers_offset` bytes into the buffer.
fn texture_from_iosurface(
    obj_id: u64,
    resource_id: u64,
    buffer: u64,
    iosurface: u32,
    width: u32,
    writers_offset: u64,
) -> Vec<u8> {
    let (create, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
    RgfxTextureFromIOSurface {
        header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_FROM_IOSURFACE, 0, 0),
        obj_id,
        resource_id,
        buffer_obj_id: buffer,
        offset: 0,
        bytes_per_row: u64::from(width) * 4,
        iosurface_id: iosurface,
        plane: 0,
        desc: RgfxTextureDescriptor {
            width,
            height: width,
            ..create.desc
        },
        writers_offset,
    }
    .as_bytes()
    .to_vec()
}

/// A display pipe's `PRESENT_SURFACE` of IOSurface `id` (0: the scanout), as the kext posts it.
fn present_surface(id: u32) -> Vec<u8> {
    RgfxPresentSurface {
        header: RgfxMsgHeader::of(RGFX_CMD_PRESENT_SURFACE, 0, 0),
        display: 0,
        iosurface_id: id,
        transaction_id: 1,
        flags: 0,
    }
    .as_bytes()
    .to_vec()
}

/// [`command_buffer`] at `seqno` on its queue's ring, as the guest's ring writer numbers it.
fn command_buffer_at(queue_obj_id: u64, cb_obj_id: u64, seqno: u64) -> Vec<u8> {
    let mut message = command_buffer(queue_obj_id, cb_obj_id);
    message[8..16].copy_from_slice(&seqno.to_le_bytes());
    message
}

/// A surface copy's writers, as the guest's processes keep them: `writers` in the first slots.
fn write_writers(device: &GraphicsDevice<FakePlatform>, at: u64, writers: &[(u64, u64)]) {
    let mut record = RgfxSurfaceWriters::default();
    for (slot, &(queue_obj_id, seqno)) in record.writers.iter_mut().zip(writers) {
        *slot = RgfxSurfaceWriter {
            queue_obj_id,
            seqno,
        };
    }
    // SAFETY: the record lies in the device's region, mapped while the device lives, in a block
    // the test granted; the host only reads it.
    unsafe {
        std::ptr::copy_nonoverlapping(
            record.as_bytes().as_ptr(),
            device.region_base().add(at as usize),
            size_of::<RgfxSurfaceWriters>(),
        );
    }
}

/// Waits ([`eventually`]) for `n` presents to wait for their writers.
fn presents_waiting(device: &GraphicsDevice<FakePlatform>, n: usize) {
    assert!(
        eventually(|| device.control.presents.waiting() == n),
        "{n} presents were not waiting, but {}",
        device.control.presents.waiting()
    );
}

/// The width of the texture the display shows; `None` for the scanout.
fn shown_width(device: &GraphicsDevice<FakePlatform>) -> Option<u64> {
    use reims_vgpu_vulkan::core::platform::resource::Texture as _;
    device.control.presented[0]
        .texture
        .lock()
        .as_ref()
        .map(|t| t.texture.width())
}

/// Context 1 with a queue (its rings at `SUBMIT` and `COMPLETE`), resource-id chunk 0, and a
/// buffer over the block at `BLOCK` that a texture over IOSurface 0x77 lies over, its copy's
/// writers at `WRITERS` in the block: the guest's ring 0 and the queue's rings.
const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
const WRITERS: u64 = 0x8000;

fn surface_and_queue(device: &GraphicsDevice<FakePlatform>) -> (Guest, QueueRing) {
    const RING_DATA: u32 = 0x1_0000;
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(device);
    assert_eq!(
        create_queue(device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    make_surface(device, &mut guest);
    let ring = QueueRing::new(device, SUBMIT, COMPLETE, u64::from(RING_DATA));
    handle_made(device, SUBMIT);
    (guest, ring)
}

/// The surface of [`surface_and_queue`], also made on a device with a restored queue.
fn make_surface(device: &GraphicsDevice<FakePlatform>, guest: &mut Guest) {
    guest.send(device, block_grant(1, BLOCK, 0x1_0000));
    guest.send(device, resource_id_chunk(1, 0));
    guest.send(device, buffer_over_host_memory(obj(1, 2), BLOCK, 0x1_0000));
    guest.send(
        device,
        texture_from_iosurface(obj(1, 3), 1, obj(1, 2), 0x77, 64, WRITERS),
    );
}

/// Destroys the surface's writer queue on ring 0. Its sinks go and the present shows without
/// the writer finishing.
fn destroy_writer(device: &GraphicsDevice<FakePlatform>, guest: &mut Guest, present: u64) {
    let queue = obj(1, 1);
    assert_eq!(device.control.presents.waiting(), 1);
    assert_eq!(device.queue_completion_sinks().len(), 1);
    guest.send(device, object_destroy(queue));
    assert_eq!(answer_of(guest, present), RGFX_STATUS_OK);
    assert_eq!(shown_width(device), Some(64));
    assert_eq!(device.graphics_queue_count(), 0);
    assert!(device.control.presents.queue_poster(queue).is_none());
    assert!(eventually(|| device.queue_completion_sinks().is_empty()));
}

/// The destroys the bundle posts together before a command buffer take neither the presents'
/// lock nor the queues' sinks for writing. The queue's own destroy takes both.
#[test]
fn a_batch_of_destroys_waits_for_neither_the_presents_nor_the_queue_sinks() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let (mut guest, mut ring) = surface_and_queue(&device);
    let queue = obj(1, 1);
    let block = BLOCK + 0x1_0000;
    guest.send(&device, block_grant(1, block, 0x1_0000));
    guest.send(&device, resource_id_chunk(1, 1));
    for i in 0..16 {
        let id = obj(1, 4 + 4 * i);
        guest.send(&device, buffer_over_host_memory(id, block + i * 4096, 4096));
        guest.send(&device, texture_create(id + 1, i + 2));
        guest.send(&device, event_create(id + 2));
        assert_eq!(
            sampler_answered(&device, &mut guest, id + 3),
            RGFX_STATUS_OK
        );
    }
    assert_eq!(device.decoder_object_count(), 3 + 64);

    // The queue's own ring refuses a destroy and goes on to the buffer behind it.
    ring.publish(object_destroy(queue));
    ring.send(&device, command_buffer_at(queue, 100, 4));
    committed(&platform, 1);
    let sinks = device.queue_completion_sinks();
    assert_eq!(sinks.len(), 1);
    write_writers(&device, BLOCK + WRITERS, &[(queue, 4)]);
    guest.send(&device, present_surface(0x77));
    let present = guest.seqno;
    presents_waiting(&device, 1);
    {
        let _presents = device.control.presents.hold_state();
        let _sinks = device.control.queue_sinks.read();
        for n in 4..4 + 64 {
            guest.publish(object_destroy(obj(1, n)));
        }
        carried_out_of(&device, &mut guest, 1);
        assert_eq!(device.decoder_object_count(), 3);
    }
    assert_eq!(device.queue_completion_sinks(), sinks);
    destroy_writer(&device, &mut guest, present);
    assert!(holds_objects(&device, 2));
    platform.world().complete_all(CompleteOn::Caller);
}

/// A restored queue's destroy releases a waiting present and drops the sinks its first buffer
/// made, even where the decoder has no handle for the queue.
#[test]
fn a_restored_queue_s_destroy_releases_a_present_without_a_decoder_handle() {
    let raised = Arc::new(AtomicU32::new(0));
    let (source, _, _, _) = one_queue(&raised);
    source.quiesce().unwrap();
    let saved = source.device.export_snapshot();

    // Restore just the queue and its blocks, with fresh control rings and no object replay.
    let device = headless(&raised);
    device.quiesce().unwrap();
    let mut snap = device.device.export_snapshot();
    snap.queues = saved.queues;
    snap.region_blocks = saved.region_blocks;
    device.device.import_snapshot(&snap).unwrap();
    device.unquiesce();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make_surface(&device, &mut guest);
    let queue = obj(1, 1);
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, 0x1_0000);
    ring.send(&device, command_buffer_at(queue, 100, 4));
    let failed = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_ne!(failed.status, RGFX_CB_OK);
    assert!(eventually(|| ring_idle(&device, SUBMIT)));

    ring.publish(command_buffer_at(queue, 101, 5));
    write_writers(&device, BLOCK + WRITERS, &[(queue, 5)]);
    guest.send(&device, present_surface(0x77));
    let present = guest.seqno;
    presents_waiting(&device, 1);
    destroy_writer(&device, &mut guest, present);
}

/// A present of a surface is shown only once the command buffer committed before it that writes
/// the surface's copy has finished, however late the host takes that buffer: a buffer before it
/// on the queue finishing shows nothing, and the present is answered once it is shown. The process
/// that made the surface's texture owns the scanout from the present on: its compiles go first,
/// until its close
#[test]
fn a_present_waits_for_the_command_buffer_that_wrote_its_surface() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let (mut guest, mut ring) = surface_and_queue(&device);
    assert_eq!(device.control.pool.favoured(), None);
    // The guest committed buffers 4 and 5 on the queue, 5 drawing the surface, then presented it;
    // the host has taken neither yet (no doorbell was rung).
    ring.publish(command_buffer_at(obj(1, 1), 100, 4));
    ring.publish(command_buffer_at(obj(1, 1), 101, 5));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 5)]);
    guest.send(&device, present_surface(0x77));
    presents_waiting(&device, 1);
    assert_eq!(device.control.pool.favoured(), Some(1));
    assert!(quiet(&guest), "answered before it was shown");
    assert_eq!(shown_width(&device), None);

    // The host takes both, and buffer 4 finishes: the present still waits.
    device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
    let ids = committed(&platform, 2);
    let world = platform.world();
    let done = |id| world.complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller);
    assert!(done(ids[0]));
    ring.event().expect("buffer 4's CB_COMPLETE");
    presents_waiting(&device, 1);
    assert_eq!(shown_width(&device), None);

    // Buffer 5 finishes: the surface shows, and the present is answered.
    assert!(done(ids[1]));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
    presents_waiting(&device, 0);
    assert_eq!(
        answered(&device, &mut guest, context_close(1)),
        RGFX_STATUS_OK
    );
    assert_eq!(device.control.pool.favoured(), None);
}

/// A VM the host pauses as its disk is full is said in the log, and so is its running again, each
/// time: a device with no window says it nowhere else
#[test]
fn a_pause_for_the_host_s_full_disk_is_said_in_the_log() {
    use reims_vgpu_vulkan::core::logging;
    let lines = Arc::new(super::Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Info,
        Box::new(move |level, _, message| {
            if message.contains("room on the host's disk") {
                seen.lock()
                    .push((level, message.starts_with("the VM is paused: ")));
            }
        }),
    ));
    let (device, _platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    for full in [true, false, true, false] {
        device.disk_full(full);
    }
    logging::clear_hook();
    let info = log::Level::Info;
    assert_eq!(
        *lines.lock(),
        [(info, true), (info, false), (info, true), (info, false)]
    );
}

/// The seconds a log line gives behind `start`, its first words
fn seconds_after(line: &str, start: &str) -> f64 {
    let figure = line.strip_prefix(start).and_then(|l| l.split(' ').next());
    (figure.and_then(|f| f.parse().ok())).unwrap_or_else(|| panic!("{line:?} is not {start:?}.."))
}

/// A window system that holds the call that takes a window's frame is said in the log while it
/// does, by the display's own refreshes, which go on as a present of the guest waits for the GPU
/// work held with it: once, with the present mode, and again as the call returns. A call that
/// returns at once writes nothing, nor does the next one held within the minute
#[test]
fn a_present_the_window_system_holds_is_said_in_the_log() {
    use reims_vgpu_vulkan::core::{logging, present_call, trace};
    let lines = Arc::new(super::Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Info,
        Box::new(move |level, _, message| {
            if message.contains("the window system") {
                seen.lock().push((level, message.to_owned()));
            }
        }),
    ));
    // A copy: an assertion that fails with the lines locked would lock them again to print them.
    let said = || lines.lock().clone();
    trace::set_clock(reims_vgpu_vulkan::gpu::timing::trace_clock);
    let (device, _platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    let (mut guest, mut ring) = surface_and_queue(&device);
    // The guest's frame, whose buffer does not run while the call is held.
    ring.publish(command_buffer_at(obj(1, 1), 100, 5));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 5)]);
    guest.send(&device, present_surface(0x77));
    presents_waiting(&device, 1);
    present_call::say_returned(present_call::begin("FIFO").end());
    let began = reims_vgpu_graphics::trip::now_ns();
    let call = present_call::begin("FIFO_LATEST_READY");
    std::thread::sleep(Duration::from_millis(1000));
    let early = said();
    // Where the host let the test stand meanwhile, a line by now is right.
    assert!(
        early.is_empty() || reims_vgpu_graphics::trip::now_ns() - began >= 2_000_000_000,
        "{early:?}"
    );
    assert!(eventually(|| !said().is_empty()), "said while it is held");
    present_call::say_returned(call.end());
    let call = present_call::begin("MAILBOX");
    std::thread::sleep(Duration::from_millis(2500));
    present_call::say_returned(call.end());
    logging::clear_hook();
    let lines = said();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!((lines.iter()).all(|(level, _)| *level == log::Level::Info));
    let held = seconds_after(&lines[0].1, "the window system holds a window's frame for ");
    assert!(
        held >= 2.0
            && lines[0]
                .1
                .contains("vkQueuePresentKHR with FIFO_LATEST_READY: "),
        "{lines:?}"
    );
    let took = seconds_after(
        &lines[1].1,
        "the window system took the window's frame after ",
    );
    assert!(took >= held, "{lines:?}");
}

/// A display whose first present waits for its writer tells its window that the picture stands once
/// it has waited 3 s of the display's refreshes, not before, and that it goes on as the present is
/// shown, and as a reset drops the present. A present behind it starts its own wait as it comes
/// first. The first device's display does not refresh by itself ([`headless_unrefreshed`]), so the
/// test brings each refresh; the second's does
#[test]
fn a_present_that_waits_long_is_told_to_the_window_until_it_is_shown() {
    let raised = Arc::new(AtomicU32::new(0));
    let opened = |device: &GraphicsDevice<FakePlatform>| {
        let window = Window::new(WindowConfig::default(), 0, "test".to_owned());
        *device.control.presented[0].window.lock() = Some(Arc::clone(&window));
        window
    };
    let (device, platform) = headless_unrefreshed(&raised);
    let window = opened(&device);
    let (mut guest, mut ring) = surface_and_queue(&device);
    let presents = &device.control.presents;
    for (seqno, waiting) in [(4, 1), (5, 2)] {
        ring.publish(command_buffer_at(obj(1, 1), 96 + seqno, seqno));
        write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), seqno)]);
        guest.send(&device, present_surface(0x77));
        presents_waiting(&device, waiting);
    }
    // One look alone may find the state held and leave it to the next.
    let stands_after_looks_of = |period| {
        eventually(|| {
            presents.refreshed(0, period);
            window.awaits_frame()
        })
    };
    presents.refreshed(0, Duration::from_millis(2999));
    assert!(!window.awaits_frame(), "a slow frame is no stand");
    assert!(stands_after_looks_of(Duration::from_secs(1)));

    device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
    let ids = committed(&platform, 2);
    let world = platform.world();
    let done = |id| world.complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller);
    assert!(done(ids[0]));
    presents_waiting(&device, 1);
    assert!(!window.awaits_frame(), "it goes on");
    presents.refreshed(0, Duration::from_millis(2999));
    assert!(!window.awaits_frame(), "the next one's wait is its own");
    assert!(stands_after_looks_of(Duration::from_secs(1)));
    presents.reset();
    assert!(!window.awaits_frame(), "the present went");

    let (device, _platform) = headless_on(&raised);
    let window = opened(&device);
    let (mut guest, mut ring) = surface_and_queue(&device);
    ring.publish(command_buffer_at(obj(1, 1), 100, 4));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 4)]);
    guest.send(&device, present_surface(0x77));
    assert!(eventually(|| window.awaits_frame()), "its own refreshes");
}

/// What stands a VM still is in its windows' titles while it does: the hypervisor that gave up on
/// it, which the log says too, a full disk, and a save from the quiesce to its end
#[test]
fn what_stands_the_vm_still_is_in_the_title() {
    let (device, _platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    let note = reims_vgpu_window::title_note;
    assert_eq!(note(), "");
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Info);
    device.vm_failed(true);
    assert!(note().contains("the VM has stopped"));
    device.vm_failed(false);
    let lines = lines.end();
    let said = |line: &&String| line.contains("hypervisor could not go on with");
    assert_eq!(lines.iter().filter(said).count(), 2, "{lines:?}");
    device.disk_full(true);
    assert!(note().contains("the disk is full"));
    device.disk_full(false);
    device.disk_waits(true);
    assert!(note().contains("disk does not answer"));
    device.disk_waits(false);
    assert_eq!(device.quiesce(), Ok(()));
    assert!(note().contains("being saved"));
    device.unquiesce();
    assert_eq!(note(), "");
}

/// A present that stands is said in the log at a refresh past its 2 s, with the queue and the
/// buffer it waits for, once, and again as it is shown; one shown before writes nothing
#[test]
fn a_present_that_stands_is_said_in_the_log() {
    use reims_vgpu_vulkan::core::logging;
    let lines = Arc::new(super::Mutex::new(Vec::new()));
    let seen = Arc::clone(&lines);
    assert!(logging::set_hook(
        log::LevelFilter::Info,
        Box::new(move |level, _, message| {
            if message.contains("'s present waits for") {
                seen.lock().push((level, message.to_owned()));
            }
        }),
    ));
    let (device, platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    let (mut guest, mut ring) = surface_and_queue(&device);
    // A copy: an assertion that fails with the lines locked would lock them again to print them.
    let said = || lines.lock().clone();
    let refresh = || device.control.presents.say_standing(0);
    for seqno in [5, 6] {
        ring.publish(command_buffer_at(obj(1, 1), 100 + seqno, seqno));
        write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), seqno)]);
        guest.send(&device, present_surface(0x77));
        presents_waiting(&device, 1);
        refresh();
        if seqno == 6 {
            // A look long past the wait's 2 s takes the host to have slept, and leaves the line
            // to a later one.
            assert!(eventually(|| {
                refresh();
                !said().is_empty()
            }));
            refresh();
            let open = said();
            assert_eq!(open.len(), 1, "{open:?}");
        }
        device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
        let id = *committed(&platform, 1).last().expect("a buffer");
        let world = platform.world();
        assert!(world.complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller));
        presents_waiting(&device, 0);
        let asked = guest.seqno;
        assert_eq!(answer_of(&mut guest, asked), RGFX_STATUS_OK);
        if seqno == 5 {
            let open = said();
            assert_eq!(open.len(), 0, "{open:?}");
        }
    }
    logging::clear_hook();
    let lines = said();
    let what = format!(
        "display 0's present waits for queue {:#x}'s buffer 6, finished through 5",
        obj(1, 1)
    );
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        (lines.iter()).all(|(level, line)| *level == log::Level::Info && line.ends_with(&what))
    );
    let open = seconds_after(&lines[0].1, "a wait is open for ");
    assert!(open >= 2.0, "{lines:?}");
    let whole = seconds_after(&lines[1].1, "a wait ended after ");
    assert!(whole >= open, "{lines:?}");
}

/// The host's summary counts a present at the end of the window's first draw of its surface: the
/// time from its take to that end, and from its show to it, on the platform's clock. A second
/// draw of the surface counts nothing more
#[test]
fn the_summary_counts_a_present_at_its_first_draw_s_end() {
    use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
    summary::count_presents();
    drop(summary::take_draws());
    let (device, platform) = windowed();
    let (draw, drawable) = windowed_draw(&device, &platform, 64, 32);
    // The display's window draws its presents, as one with a sink does: the testkit's platform
    // gives none, and a display with no window to draw a present answers it at its show.
    *device.control.presented[0].window.lock() = Some(device.window_of(0).expect("a window"));
    let (mut guest, mut ring) = surface_and_queue(&device);
    let world = platform.world();
    let ms = Duration::from_millis;
    // Taken now; its writer, buffer 5, finishes 3 ms on, and the surface shows.
    ring.publish(command_buffer_at(obj(1, 1), 100, 4));
    ring.publish(command_buffer_at(obj(1, 1), 101, 5));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 5)]);
    guest.send(&device, present_surface(0x77));
    presents_waiting(&device, 1);
    device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
    let ids = committed(&platform, 2);
    world.clock.advance(ms(3));
    let done = |id| world.complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller);
    assert!(done(ids[0]) && done(ids[1]));
    presents_waiting(&device, 0);
    assert_eq!(shown_width(&device), Some(64));

    // The window draws it, the draw ending 5 ms after the show, then draws it again.
    let whole = reims_vgpu_window::PixelRect {
        x: 0,
        y: 0,
        width: 64,
        height: 32,
    };
    let draw_ending_in = |wait| {
        let (command_buffer, presents) = draw.encode(&drawable, whole, None, None).unwrap();
        presents.after(&command_buffer);
        no_catch(command_buffer.commit());
        world.clock.advance(wait);
        assert!(done(command_buffer.id()));
        summary::take_draws()
    };
    assert_eq!(draw_ending_in(ms(5)), [[8_000_000, 5_000_000]]);
    let again = draw_ending_in(ms(2));
    assert!(again.is_empty(), "a second draw counted {again:?}");
}

/// A present shown late logs, at debug on the presents' timing target, its writer that finished
/// last after its take: the buffer's queue, context and seqno, when the host first saw it, when
/// its walk began and its commit returned, when the GPU ran it, as the platform says, whole, when
/// the platform's completed handler of it entered after its GPU end, and when its completion was
/// posted. A writer that finished before that one, of the same queue, is not named. The device's
/// display does not refresh during the test ([`headless_unrefreshed`]), so the line names no
/// refresh between the present's take and its show
#[test]
fn a_present_shown_late_logs_its_last_writer_to_finish() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_unrefreshed(&raised);
    // The platform's clock set to rt's host clock. The line counts the buffer's GPU times back
    // from its completion's post on rt's clock, against the platform's, which stands still: from
    // rt's reading here, they lie after the platform clock's start unless the post comes more
    // than the host's uptime later.
    let now = metal2vulkan_runtime::host_time();
    platform.world().clock.advance(Duration::from_nanos(now));
    let (mut guest, mut ring) = surface_and_queue(&device);
    let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
    ring.publish(command_buffer_at(obj(1, 1), 100, 4));
    ring.publish(command_buffer_at(obj(1, 1), 101, 5));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 5)]);
    guest.send(&device, present_surface(0x77));
    presents_waiting(&device, 1);
    device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
    let ids = committed(&platform, 2);
    let world = platform.world();
    let done = |id| world.complete(id, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller);
    // Buffer 5 ran on the GPU for 2 ms, ending 1 ms ago on rt's clock.
    let start = metal2vulkan_runtime::host_time().saturating_sub(3_000_000);
    assert!(world.set_gpu_times(ids[1], start, start + 2_000_000));
    // A stall of the host's between the GPU times' read and the buffer's completion leaves the
    // line's GPU run as it is: the line counts the run back from the completion's post on rt's
    // clock, which the stall moves on, against the platform's, which stands still.
    std::thread::sleep(Duration::from_millis(20));
    assert!(done(ids[0]));
    assert!(done(ids[1]));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    let lines: Vec<String> = (logs.take().into_iter())
        .filter(|(level, target, line)| {
            *level == log::Level::Debug
                && target == super::present::TIMING
                && line.starts_with("a present shown late")
        })
        .map(|(_, _, line)| line)
        .collect();
    assert_eq!(lines.len(), 1, "one late line: {lines:?}");
    let named = format!(
        "(no median yet, 0 presents shown before it): its last writer to finish, the command \
         buffer seqno 5 of queue {:#x} of context 1, first seen by the host ",
        obj(1, 1)
    );
    for part in [
        named.as_str(),
        ", walked from ",
        " to its commit to rt ",
        ", on the GPU whole from ",
        " the present's take (2000 us), rt's completed handler of it entered ",
        " its GPU end, its completion posted ",
        "; on the host's monotonic clock, in us: the present's take ",
        ", the buffer's first sight ",
        ", its walk ",
        ", its commit ",
        ", its CB_COMPLETE's GPU start ",
        ", its last part's GPU end ",
        ", its handler's entry ",
        ", its completion ",
    ] {
        assert!(lines[0].contains(part), "{part:?} in {:?}", lines[0]);
    }
    for unknown in [
        "first sight unknown",
        "walk unknown",
        "last part's GPU end unknown",
        "entry unknown",
    ] {
        assert!(!lines[0].contains(unknown), "{unknown:?} in {:?}", lines[0]);
    }
}

/// A present shown at its writer's completion, on the platform's thread that runs the buffer's
/// completion handlers, lets go of the texture the display showed before off that thread: the
/// release, held here as a driver that takes long to free an import of the guest's pages holds it,
/// holds up neither the handler nor the present's answer, and comes at the device's next refresh
#[test]
fn a_present_shown_at_a_completion_lets_go_of_the_texture_before_off_the_handler_thread() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let (mut guest, mut ring) = surface_and_queue(&device);
    assert_eq!(
        answered(&device, &mut guest, present_surface(0x77)),
        RGFX_STATUS_OK
    );
    let shown = device.control.presented[0]
        .shown()
        .expect("the surface shown")
        .0
        .id();
    // The surface again, once buffer 4, which draws it, has finished.
    ring.publish(command_buffer_at(obj(1, 1), 100, 4));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 4)]);
    guest.send(&device, present_surface(0x77));
    let present = guest.seqno;
    presents_waiting(&device, 1);
    device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
    let ids = committed(&platform, 1);

    let world = Arc::clone(platform.world());
    let release = HeldCall::new();
    world.hold_at_release(shown, release.clone());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("platform-handler".into())
        .spawn(move || {
            world.complete(
                ids[0],
                CommandBufferStatus::COMPLETED,
                None,
                CompleteOn::Caller,
            );
            let _ = tx.send(());
        })
        .unwrap();
    assert!(
        rx.recv_timeout(Duration::from_secs(5)).is_ok(),
        "the completion handler let go of the texture shown before"
    );
    assert_eq!(answer_of(&mut guest, present), RGFX_STATUS_OK);
    presents_waiting(&device, 0);
    assert!(
        release.reached(Duration::from_secs(5)),
        "the texture shown before was not let go of at a refresh"
    );
    release.open();
    assert_eq!(shown_width(&device), Some(64));
}

/// A present waits for a writer of a queue created just before it whose handle the host has yet to
/// make: the device tells the host of the queue before it answers the create, and the guest names
/// the queue's buffers only after the answer, however late the queue's service thread has the
/// decoder make the handle. With the service thread of process 1's new queue held there, as a
/// no-copy buffer of the process being made holds it (`pages_buffers`), a present whose writer is
/// the queue's first buffer, published on its ring, waits for it; once the thread goes on, the
/// buffer is taken and committed, and the present is shown, and answered, when it finishes
#[test]
fn a_present_waits_for_a_writer_of_a_queue_whose_handle_is_not_yet_made() {
    const RING_DATA: u32 = 0x1_0000;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    // Process 1's messages so far carried out (the texture over the surface made), and its first
    // queue's handle made.
    carried_out_of(&device, &mut guest, 1);
    let log = platform.call_log();
    assert!(eventually(|| log.count(COUNTED_QUEUE) == 1));

    // Process 1's second queue, answered while its service thread waits for the process's no-copy
    // buffer before it hands the create to the host.
    let pages = &device.control.pages_buffers;
    let held = pages.begin(pages_context(1), 0, device.control.pool.now());
    let (submit, complete) = (
        RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4_0000,
        RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x6_0000,
    );
    assert_eq!(
        create_queue(&device, &mut guest, 1, 4, (submit, complete), RING_DATA, 0),
        RGFX_STATUS_OK
    );
    // Its first buffer draws the surface, and the surface is presented.
    let mut fresh = QueueRing::new(&device, submit, complete, u64::from(RING_DATA));
    fresh.publish(command_buffer_at(obj(1, 4), 400, 1));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 4), 1)]);
    guest.send(&device, present_surface(0x77));
    let world = platform.world();
    assert!(
        eventually(|| device.control.presents.waiting() == 1 || shown_width(&device).is_some()),
        "the present was not carried out"
    );
    assert_eq!(shown_width(&device), None, "shown before its writer ran");
    assert_eq!(device.control.presents.waiting(), 1);
    assert!(quiet(&guest), "answered before it was shown");
    assert_eq!(
        log.count(COUNTED_QUEUE),
        1,
        "the new queue's handle was made"
    );

    // The service thread goes on: the new queue's handle is made and its buffer committed, and
    // once the buffer finishes the surface shows and the present is answered.
    drop(held);
    let ids = committed(&platform, 1);
    assert_eq!(log.count(COUNTED_QUEUE), 2);
    presents_waiting(&device, 1);
    assert!(world.complete(
        ids[0],
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
    presents_waiting(&device, 0);
}

/// A failure the host posts at once, ahead of the buffers before it on its queue, says nothing of
/// them: a present waiting for the earlier buffer that wrote its surface still waits for that
/// buffer to finish, and is shown only then
#[test]
fn a_later_buffer_failed_at_once_shows_no_present_of_an_earlier_writer() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let (mut guest, mut ring) = surface_and_queue(&device);
    // Buffer 4 draws the surface; buffer 5, on the same ring, names a queue that is not the
    // ring's, so the host neither carries it out nor stands in for it, and fails it at once.
    ring.publish(command_buffer_at(obj(1, 1), 100, 4));
    ring.publish(command_buffer_at(obj(1, 9), 101, 5));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 4)]);
    guest.send(&device, present_surface(0x77));
    presents_waiting(&device, 1);
    device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
    let ids = committed(&platform, 1);
    let failed =
        RgfxCbComplete::read_from_bytes(&ring.event().expect("buffer 5's failure")).unwrap();
    assert_eq!((failed.cb_obj_id, failed.header.seqno), (101, 5));
    assert_ne!(failed.status, RGFX_CB_OK);
    presents_waiting(&device, 1);
    assert!(quiet(&guest), "answered before buffer 4 finished");
    assert_eq!(shown_width(&device), None, "shown before buffer 4 finished");

    // Buffer 4 finishes: the surface shows, and the present is answered.
    let world = platform.world();
    assert!(world.complete(
        ids[0],
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
    presents_waiting(&device, 0);
}

/// A presented surface's block is given back only once the display is done with it, as a
/// compositor holds the IOSurface it shows: its release, after the texture's and its buffer's
/// destroys, waits while the display shows the texture, and then while a window draw of it (a
/// new layout, the cursor) is on the GPU; once the release is answered, no draw reads the block
#[test]
fn a_presented_surface_s_block_waits_for_the_display() {
    use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    let draw = sink::ScanoutDraw::new(
        Arc::clone(&platform),
        &device.control.region,
        &Arc::new(Shown::default()),
        &device.control.presented[0],
    )
    .unwrap();
    // With no window, the present is answered as it is shown.
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    let (drawable, _, _) = device.control.presented[0]
        .shown()
        .expect("the surface shown");
    let rect = reims_vgpu_window::PixelRect {
        x: 0,
        y: 0,
        width: 64,
        height: 64,
    };
    let (command_buffer, presents) = draw
        .encode(&drawable, rect, None, None)
        .expect("a draw of it");
    presents.after(&command_buffer);
    no_catch(command_buffer.commit());
    let drawing = committed(&platform, 1)[0];

    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    assert!(
        quiet(&guest),
        "the release was answered while the display shows the surface"
    );

    // The scanout is presented: the display lets go of the surface, its draw still on the GPU.
    guest.send(&device, present_surface(0));
    let scanout = guest.seqno;
    assert_eq!(answer_of(&mut guest, scanout), RGFX_STATUS_OK);
    assert!(
        quiet(&guest),
        "the release was answered while a window draw reads the surface"
    );
    // A draw from here reads nothing of the block: the guest set no scanout either.
    assert!(device.control.presented[0].shown().is_none());
    assert!(draw.encode(&drawable, rect, None, None).is_none());

    let world = platform.world();
    assert!(world.complete(
        drawing,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
}

/// A release of a cached surface's block whose texture the display shows is answered with no
/// present after it. The guest's CPU locks of a cached surface, and its next block in place, wait
/// for that release's answer, so an answer that waited for a later present would wait for
/// something only the guest can cause next. With no window the present is answered as it is
/// shown; the guest then destroys the texture and its buffer, releases the block and presents
/// nothing more. The platform completes each command buffer at its commit, on a thread of its
/// own, the display's copy's among them
#[test]
fn a_shown_cached_block_s_release_is_answered_with_no_present_after_it() {
    let features =
        u64::from(RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_SURFACE_CACHE) | pages_16k_here();
    let (device, platform, _ram, page) = surface_device_taking(8, features);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    let mut pages = surface_pages(&device, page, &[(1, 2)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_CACHED,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    device.control.decoder().flush_surfaces();
    assert!(
        device.control.decoder().caches().has(SURFACE_BLOCK),
        "the block has a device cache"
    );
    guest.send(&device, buffer_over_surface_pages(obj(1, 2), 2 * page));
    guest.send(
        &device,
        texture_from_iosurface(obj(1, 3), 1, obj(1, 2), 0x77, 32, RGFX_SURFACE_NO_WRITERS),
    );
    assert!(
        objects_become(&device, 2),
        "the buffer and the texture made"
    );
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(32));

    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let release = guest.seqno;
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
}

/// A device of [`surface_device_paced`] at [`NEVER_MHZ`], whose display runs no refresh during a
/// test and whose guest never turns its `VBLANK` on, with context 1's resource-id chunk 0: the
/// device, its platform, which completes each command buffer at its commit, on a thread of its
/// own, its RAM, its guest and its RAM's page.
fn unrefreshed_surface_device() -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    Guest,
    u64,
) {
    let features =
        u64::from(RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_SURFACE_CACHE) | pages_16k_here();
    let (device, platform, ram, page) =
        surface_device_paced(8, features, None, |_| 0, Some(NEVER_MHZ));
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let mut guest = Guest::new(&device);
    guest.send(&device, resource_id_chunk(1, 0));
    (device, platform, ram, guest, page)
}

/// Context 1's cached IOSurface 0x77 over the block at [`SURFACE_BLOCK`], two pages of guest RAM
/// from its second, with buffer `buffer` over its pages and a 32-texel texture `texture`, of
/// resource id `resource`, over it, shown by a present: the block granted, its pages named
/// cached, its cache made.
fn show_cached_surface(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    page: u64,
    (buffer, texture, resource): (u64, u64, u64),
) {
    guest.send(device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut pages = surface_pages(device, page, &[(1, 2)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_CACHED,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    device.control.decoder().flush_surfaces();
    assert!(
        device.control.decoder().caches().has(SURFACE_BLOCK),
        "the block has a device cache"
    );
    let objects = device.decoder_object_count();
    guest.send(device, buffer_over_surface_pages(buffer, 2 * page));
    guest.send(
        device,
        texture_from_iosurface(texture, resource, buffer, 0x77, 32, RGFX_SURFACE_NO_WRITERS),
    );
    assert!(
        objects_become(device, objects + 2),
        "the buffer and the texture made"
    );
    let status = answered(device, guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(shown_width(device), Some(32));
}

/// Context 1's destroy of `texture` and `buffer`, then its release of the block at
/// [`SURFACE_BLOCK`]: the release's seqno.
fn release_cached_surface(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    (buffer, texture): (u64, u64),
) -> u64 {
    guest.send(device, object_destroy(texture));
    guest.send(device, object_destroy(buffer));
    guest.send(device, block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    guest.seqno
}

/// The fake object of the texture display 0 shows, and the display's view of it, made as a
/// window's draw makes it ([`ShownView::of`]), by a weak reference: a view's object keeps its
/// parent's handle while it lives (as a Metal view retains its parent), so a test that held the
/// view's object would hold the texture with it. `None` for the scanout.
fn shown_objects(
    device: &GraphicsDevice<FakePlatform>,
) -> Option<(
    Arc<reims_vgpu_vulkan::core::testkit::objects::FakeObj>,
    std::sync::Weak<reims_vgpu_vulkan::core::testkit::objects::FakeObj>,
)> {
    let (texture, view, hold) = device.control.presented[0].shown()?;
    let made = Arc::downgrade(view.of(&texture).expect("the display's view").obj());
    let shown = Arc::clone(texture.obj());
    drop((texture, view, hold));
    Some((shown, made))
}

/// A shown cached surface's block let go of after the GPU is lost: its release is answered lost
/// once the copies it waits for have ended, the display's own and its cache's into its pages, so
/// the guest keeps the surface's pages
#[test]
fn a_shown_cached_block_s_release_after_the_gpu_is_lost_is_answered_lost() {
    let (device, platform, _ram, mut guest, page) = unrefreshed_surface_device();
    let surface = (obj(1, 2), obj(1, 3));
    show_cached_surface(&device, &mut guest, page, (surface.0, surface.1, 1));
    platform.world().lose();
    let release = release_cached_surface(&device, &mut guest, surface);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_LOST);
}

/// A shown cached block's release, on a device whose display runs no refresh and whose guest
/// never turned its `VBLANK` on, is answered once the display's copy has finished, with no
/// refresh: the display then shows its own copy, which lies in no block, and by the guest's read
/// of the answer the texture it showed over the block and the display's view of it are let go of,
/// so nothing of the display's reads the block's pages after it. The release is counted as a
/// cached block's whose shape is an image of the platform's own: the fake's caches make none in
/// place
#[test]
fn a_shown_cached_block_s_release_lets_go_of_what_the_display_held_before_its_answer() {
    use reims_vgpu_vulkan::core::platform::resource::Texture as _;
    let (device, _platform, _ram, mut guest, page) = unrefreshed_surface_device();
    let surface = (obj(1, 2), obj(1, 3));
    show_cached_surface(&device, &mut guest, page, (surface.0, surface.1, 1));
    let (texture, view) = shown_objects(&device).expect("the surface shown");
    assert!(
        view.upgrade().is_some_and(|view| view.handle_count() > 0),
        "the display keeps its view of the texture"
    );
    let before = counted(RELEASE_SHOWN_CACHED_OWN);

    let release = release_cached_surface(&device, &mut guest, surface);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    assert!(
        view.upgrade().is_none(),
        "the display's view of the texture was let go of by the answer, and with it the view's \
         hold of the texture"
    );
    assert_eq!(
        texture.handle_count(),
        0,
        "the texture over the block was let go of by the answer"
    );
    let (copy, _, hold) = device.control.presented[0].shown().expect("the copy shown");
    assert_eq!(copy.width(), 32);
    assert!(
        !Arc::ptr_eq(copy.obj(), &texture),
        "a texture of the display's own"
    );
    assert_eq!(hold.span, None, "the copy lies in no block");
    assert_eq!(device.control.presented[0].answers.refreshes(), 0);
    assert_eq!(counted(RELEASE_SHOWN_CACHED_OWN), before + 1);
}

/// A shown cached block's release whose copy completes while the device is being quiesced is
/// answered then, with no refresh: the device's quiesce, which stops its refreshes, waits for the
/// answer and holds back nothing of it
#[test]
fn a_shown_cached_block_s_release_quiesced_before_its_copy_ends_is_answered() {
    let (device, platform, _ram, mut guest, page) = unrefreshed_surface_device();
    let surface = (obj(1, 2), obj(1, 3));
    show_cached_surface(&device, &mut guest, page, (surface.0, surface.1, 1));
    platform.world().set_auto_complete(None);

    let release = release_cached_surface(&device, &mut guest, surface);
    let copy = committed(&platform, 1);
    assert!(
        quiet(&guest),
        "the release was answered before its copy ended"
    );
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            let done = CommandBufferStatus::COMPLETED;
            assert!((platform.world()).complete(copy[0], done, None, CompleteOn::Caller));
        });
        device.quiesce().expect("the device quiesced");
    });
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    assert!(
        device.control.presented[0].shown().is_some(),
        "the copy shown"
    );
    assert_eq!(device.control.presented[0].answers.refreshes(), 0);
    device.unquiesce();
}

/// Where the display's copy of a shown cached surface fails on the GPU, or the platform refuses its
/// texture, the display shows the scanout and the release is answered all the same, counted
/// ([`RELEASE_SHOWN_SCANOUT`])
#[test]
fn a_shown_cached_block_s_release_whose_copy_is_not_made_shows_the_scanout() {
    let (device, platform, _ram, mut guest, page) = unrefreshed_surface_device();
    let surface = (obj(1, 2), obj(1, 3));
    show_cached_surface(&device, &mut guest, page, (surface.0, surface.1, 1));
    let scanouts = counted(RELEASE_SHOWN_SCANOUT);
    platform.world().set_auto_complete(None);
    let release = release_cached_surface(&device, &mut guest, surface);
    let copy = committed(&platform, 1);
    let error = reims_vgpu_vulkan::core::platform::types::NsErrorText {
        domain: "MTLCommandBufferErrorDomain".to_owned(),
        code: 1,
        description: "Internal Error".to_owned(),
    };
    assert!(platform.world().complete(
        copy[0],
        CommandBufferStatus::ERROR,
        Some(error),
        CompleteOn::Caller
    ));
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), None, "the scanout shown");
    assert_eq!(counted(RELEASE_SHOWN_SCANOUT), scanouts + 1);

    let surface = (obj(1, 4), obj(1, 5));
    show_cached_surface(&device, &mut guest, page, (surface.0, surface.1, 2));
    platform
        .faults()
        .at("MTLDevice", "newTextureWithDescriptor:", 0, Fault::Nil);
    let release = release_cached_surface(&device, &mut guest, surface);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), None, "the scanout shown");
    assert_eq!(counted(RELEASE_SHOWN_SCANOUT), scanouts + 2);
}

/// Context 1's cached surface shown ([`show_cached_surface`]), with `ids` its buffer, texture and
/// resource id, and its block released, answered: the fake object of the display's copy, which
/// it then shows.
fn shown_copy_of_release(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    page: u64,
    ids: (u64, u64, u64),
) -> Arc<reims_vgpu_vulkan::core::testkit::objects::FakeObj> {
    show_cached_surface(device, guest, page, ids);
    let release = release_cached_surface(device, guest, (ids.0, ids.1));
    assert_eq!(answer_of(guest, release), RGFX_STATUS_OK);
    let (copy, view, hold) = device.control.presented[0].shown().expect("the copy shown");
    assert_eq!(hold.span, None, "the copy lies in no block");
    let made = Arc::clone(copy.obj());
    drop((copy, view, hold));
    made
}

/// The display's copy is let go of as any texture it shows: at the refresh after the next
/// present, at the device's end, and at its reset; and at the next release that makes a copy,
/// where a present retired it and no refresh came since, so the display holds one copy at most
#[test]
fn the_display_s_copy_is_let_go_of_at_the_next_present_the_end_and_the_reset() {
    let (device, _platform, _ram, mut guest, page) = unrefreshed_surface_device();

    // The next present: retired, then let go of at the refresh after it.
    let first = shown_copy_of_release(&device, &mut guest, page, (obj(1, 2), obj(1, 3), 1));
    assert_eq!(
        answered(&device, &mut guest, present_surface(0)),
        RGFX_STATUS_OK
    );
    assert!(
        first.handle_count() > 0,
        "kept until the refresh after the present"
    );
    device.control.presented[0].refreshed(Duration::from_millis(16));
    assert_eq!(
        first.handle_count(),
        0,
        "let go of at the refresh after the next present"
    );

    // The next release that makes a copy, where a present retired the copy and no refresh came.
    let second = shown_copy_of_release(&device, &mut guest, page, (obj(1, 4), obj(1, 5), 2));
    let third = shown_copy_of_release(&device, &mut guest, page, (obj(1, 6), obj(1, 7), 3));
    assert_eq!(
        second.handle_count(),
        0,
        "the copy a present retired, let go of at the next release's copy"
    );
    assert!(third.handle_count() > 0, "the copy shown");

    // The device's end.
    drop(device);
    assert!(
        eventually(|| third.handle_count() == 0),
        "let go of at the device's end"
    );

    // The device's reset, on a device of its own: the guest's rings start again after it.
    let (device, _platform, _ram, mut guest, page) = unrefreshed_surface_device();
    let fourth = shown_copy_of_release(&device, &mut guest, page, (obj(1, 2), obj(1, 3), 1));
    device.reset();
    assert!(
        eventually(|| fourth.handle_count() == 0),
        "let go of at the device's reset"
    );
}

/// A release of a cached surface's block whose texture the window's plane shows, the window
/// drawing no frame at all from the release on (hidden, or given no frame callbacks by its
/// compositor), and the compositor never releasing what the plane showed: the display's hand-over
/// of the texture has the route's next look, which the window makes with no draw, take the plane's
/// buffer off, and the looks alone, at the times the route asks for them, end the plane's hold of
/// the block within APPLY + FORCE refreshes of that look, so the release is answered with no frame
/// drawn. The plane is unmapped, never the window, and a frame drawn after takes the window's own
/// pass, which shows the display's copy
#[cfg(target_os = "linux")]
#[test]
fn a_shown_cached_block_s_release_is_answered_with_no_frame_drawn() {
    use std::os::fd::OwnedFd;

    use reims_vgpu_window::direct::stand_in::{Request, StandIn};
    use reims_vgpu_window::direct::{Feedback, PlaneLayout, Tranche, XRGB8888};

    use super::direct::{APPLY, Candidate, DirectRoute, FORCE, Frame, Took};
    // A refresh of 60 Hz, and the runtime's GPU, as the route's own tests have them.
    const R: u64 = 16_666_667;
    const GPU: (u32, u32) = (226, 128);
    let layout = PlaneLayout::single(XRGB8888, 0x0300_0000_0060_6014, (64, 32), (0, 256));
    let feedback = Feedback {
        main_device: GPU,
        tranches: vec![Tranche {
            device: GPU,
            formats: vec![(XRGB8888, layout.modifier), (XRGB8888, 0)],
            scanout: false,
        }],
        serial: 1,
    };
    let (device, _platform, _ram, mut guest, page) = unrefreshed_surface_device();
    let surface = (obj(1, 2), obj(1, 3));
    show_cached_surface(&device, &mut guest, page, (surface.0, surface.1, 1));
    // The window's plane shows the surface, its frame holding the display's hold of the block.
    let stand_in = StandIn::new(feedback);
    let mut route = DirectRoute::new(stand_in.plane());
    let (_, _, hold) = device.control.presented[0]
        .shown()
        .expect("the surface shown");
    let life = Arc::new(());
    let here = |node: (u32, u32)| Some(node == GPU);
    let file = || std::fs::File::open("/dev/null").ok().map(OwnedFd::from);
    let took = route.frame(Frame {
        now: R,
        refresh: R,
        candidate: Some(Candidate {
            key: 1,
            life: Arc::downgrade(&life),
            layout,
            file: &file,
            hold,
        }),
        blocked: None,
        here: &here,
        size: (64, 32),
    });
    assert_eq!(took, Took::Plane);

    // The guest releases the block, and the window draws nothing from here.
    let release = release_cached_surface(&device, &mut guest, surface);
    assert!(
        quiet(&guest),
        "the release was answered while the plane shows the surface"
    );
    assert!(
        (device.control.presented[0].shown()).is_some_and(|(_, _, hold)| hold.span.is_none()),
        "the display shows its copy"
    );
    assert!(route.waits(), "the hand-over has the route look");
    // APPLY + FORCE refreshes, to the microsecond.
    let refresh = Duration::from_nanos(R).as_secs_f64();
    let bound = Duration::from_secs_f64((APPLY + FORCE) * refresh) + Duration::from_micros(1);
    let bound = u64::try_from(bound.as_nanos()).unwrap();
    let start = 2 * R;
    let mut now = start;
    while let (Some(wake), _) = route.look(now, R) {
        now += wake;
        assert!(
            now - start <= bound,
            "a look {} ns after the first, past APPLY + FORCE refreshes",
            now - start
        );
    }
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    let requests = stand_in.requests();
    assert!(
        requests.contains(&Request::Detach) && requests.contains(&Request::Unmap),
        "the plane taken off, then unmapped: {requests:?}"
    );

    // A frame drawn after: the copy is no exported surface, so the window's own pass draws it.
    let took = route.frame(Frame {
        now,
        refresh: R,
        candidate: None,
        blocked: None,
        here: &here,
        size: (64, 32),
    });
    assert_eq!(took, Took::Today(None));
}

/// A release of an uncached surface's block whose texture the display shows waits for the
/// display's next present, and is answered once that present shows something else: the display
/// reads the block's own memory while it shows the texture, and the guest's locks and next block
/// of an uncached surface wait for nothing of the release. With no window the present is answered
/// as it is shown; the guest then destroys the texture and its buffer and releases the block, and
/// the release is answered only after the guest's present of the scanout
#[test]
fn a_shown_uncached_block_s_release_waits_for_the_next_present() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));

    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    assert!(
        quiet(&guest),
        "the release was answered while the display shows the surface"
    );

    guest.send(&device, present_surface(0));
    let scanout = guest.seqno;
    assert_eq!(answer_of(&mut guest, scanout), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), None);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
}

/// A release answered while the device is quiesced by a thread that may not raise, as a window's
/// draw is, whose end lets go of the released block: the answer is on its ring as the quiesce
/// returns, since the host that saves the VM writes the ring's page from then on, and the save
/// posts nothing after it
#[test]
fn a_release_a_draw_s_end_answers_is_posted_before_the_quiesce_returns() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    // What a window's draw of the surface holds.
    let drawn = device.control.presented[0]
        .shown()
        .expect("the surface shown");
    let status = answered(&device, &mut guest, present_surface(0));
    assert_eq!(status, RGFX_STATUS_OK);
    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    assert!(quiet(&guest), "answered while a draw reads the surface");

    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            reims_vgpu_graphics::raise_elsewhere(move || drop(drawn));
        });
        device.quiesce().expect("the device quiesced");
    });
    // SAFETY: as `Guest`'s helpers.
    let posted = unsafe { guest.load_u64(RGFX_CONTROL_COMPLETE_OFFSET as usize) };
    assert_ne!(
        posted, guest.consumed,
        "the answer is not on its ring as the quiesce returns"
    );
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    device.unquiesce();
    assert!(quiet(&guest), "answered twice");
}

/// A refresh of 60 Hz, as the window's direct route's own tests have it.
#[cfg(target_os = "linux")]
const ROUTE_R: u64 = 16_666_667;

/// The runtime's GPU's DRM node, as the window's direct route's own tests have it.
#[cfg(target_os = "linux")]
const ROUTE_GPU: (u32, u32) = (226, 128);

/// Whether DRM node `node` is the runtime's GPU's, as a route's frame asks ([`ROUTE_GPU`]).
#[cfg(target_os = "linux")]
fn on_route_gpu(node: (u32, u32)) -> Option<bool> {
    Some(node == ROUTE_GPU)
}

/// A window's direct route whose stand-in plane shows the surface display 0 of `device` shows,
/// 64 by 32 pixels, as the route's own tests make one: the frame that put it there holds the
/// display's hold of the surface's block. With the stand-in, whose requests the test reads, and
/// the surface's life token, by which the route knows it while it lives.
#[cfg(target_os = "linux")]
fn plane_showing(
    device: &GraphicsDevice<FakePlatform>,
) -> (
    reims_vgpu_window::direct::stand_in::StandIn,
    super::direct::DirectRoute,
    Arc<()>,
) {
    use std::os::fd::OwnedFd;

    use reims_vgpu_window::direct::stand_in::StandIn;
    use reims_vgpu_window::direct::{Feedback, PlaneLayout, Tranche, XRGB8888};

    use super::direct::{Candidate, DirectRoute, Frame, Took};
    let layout = PlaneLayout::single(XRGB8888, 0x0300_0000_0060_6014, (64, 32), (0, 256));
    let feedback = Feedback {
        main_device: ROUTE_GPU,
        tranches: vec![Tranche {
            device: ROUTE_GPU,
            formats: vec![(XRGB8888, layout.modifier), (XRGB8888, 0)],
            scanout: false,
        }],
        serial: 1,
    };
    let stand_in = StandIn::new(feedback);
    let mut route = DirectRoute::new(stand_in.plane());
    let (_, _, hold) = device.control.presented[0]
        .shown()
        .expect("the surface shown");
    let life = Arc::new(());
    let file = || std::fs::File::open("/dev/null").ok().map(OwnedFd::from);
    let took = route.frame(Frame {
        now: ROUTE_R,
        refresh: ROUTE_R,
        candidate: Some(Candidate {
            key: 1,
            life: Arc::downgrade(&life),
            layout,
            file: &file,
            hold,
        }),
        blocked: None,
        here: &on_route_gpu,
        size: (64, 32),
    });
    assert_eq!(took, Took::Plane);
    (stand_in, route, life)
}

/// The looks of `route` alone, with no frame drawn: the first two refreshes in, each later one at
/// the time the route asks for it, until it asks for none, each within APPLY + FORCE refreshes of
/// the first. When the last was.
#[cfg(target_os = "linux")]
fn looks_alone(route: &mut super::direct::DirectRoute) -> u64 {
    use super::direct::{APPLY, FORCE};
    // APPLY + FORCE refreshes, to the microsecond.
    let refresh = Duration::from_nanos(ROUTE_R).as_secs_f64();
    let bound = Duration::from_secs_f64((APPLY + FORCE) * refresh) + Duration::from_micros(1);
    let bound = u64::try_from(bound.as_nanos()).unwrap();
    let start = 2 * ROUTE_R;
    let mut now = start;
    while let (Some(wake), _) = route.look(now, ROUTE_R) {
        now += wake;
        assert!(
            now - start <= bound,
            "a look {} ns after the first, past APPLY + FORCE refreshes",
            now - start
        );
    }
    now
}

/// That the looks of `route` took its plane's surface off and then unmapped the plane, never the
/// window ([`plane_showing`]'s `stand_in` saw both), and that a frame drawn after, at `now`, with
/// the display showing the scanout, takes the window's own pass.
#[cfg(target_os = "linux")]
fn taken_off_then_drawn_by_the_window(
    stand_in: &reims_vgpu_window::direct::stand_in::StandIn,
    route: &mut super::direct::DirectRoute,
    now: u64,
) {
    use reims_vgpu_window::direct::stand_in::Request;

    use super::direct::{Frame, Took};
    let requests = stand_in.requests();
    assert!(
        requests.contains(&Request::Detach) && requests.contains(&Request::Unmap),
        "the plane taken off, then unmapped: {requests:?}"
    );
    let took = route.frame(Frame {
        now,
        refresh: ROUTE_R,
        candidate: None,
        blocked: None,
        here: &on_route_gpu,
        size: (64, 32),
    });
    assert_eq!(took, Took::Today(None));
}

/// A release of an uncached surface's block whose texture the window's plane shows, the window
/// drawing no frame at all from the release on (hidden, or given no frame callbacks by its
/// compositor), and the compositor never releasing what the plane showed: once the guest's next
/// present shows something else, the plane's hold of the block is all the release waits for, and
/// the route's looks alone, at the times the route asks for them, end it within APPLY + FORCE
/// refreshes of the first, so the release is answered with no frame drawn. The plane is
/// unmapped, never the window, and a frame drawn after takes the window's own pass, which shows
/// the scanout the guest presented
#[cfg(target_os = "linux")]
#[test]
fn a_shown_uncached_block_s_release_is_answered_with_no_frame_drawn() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    let (stand_in, mut route, _life) = plane_showing(&device);

    // The guest destroys the texture and its buffer, releases the block and presents the
    // scanout, and the window draws nothing from here.
    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    guest.send(&device, present_surface(0));
    let scanout = guest.seqno;
    assert_eq!(answer_of(&mut guest, scanout), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), None);
    assert!(
        quiet(&guest),
        "the release was answered while the plane shows the surface"
    );
    assert!(route.waits(), "the release has the route look");
    let now = looks_alone(&mut route);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    taken_off_then_drawn_by_the_window(&stand_in, &mut route, now);
}

/// A release of the block of a surface the display showed before, whose texture the window's
/// plane still shows, the window drawing no frame from the guest's present of the scanout on:
/// the release finds the display no longer showing the texture, and the route's looks alone, at
/// the times the route asks for them, end the plane's hold within APPLY + FORCE refreshes of the
/// first, so the release is answered with no frame drawn
#[cfg(target_os = "linux")]
#[test]
fn a_release_of_a_block_the_display_showed_before_is_answered_with_no_frame_drawn() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    let (stand_in, mut route, _life) = plane_showing(&device);

    // The guest presents the scanout, and the window draws nothing from here; then it destroys
    // the texture and its buffer and releases the block.
    let status = answered(&device, &mut guest, present_surface(0));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), None);
    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    assert!(
        quiet(&guest),
        "the release was answered while the plane shows the surface"
    );
    assert!(route.waits(), "the release has the route look");
    let now = looks_alone(&mut route);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    taken_off_then_drawn_by_the_window(&stand_in, &mut route, now);
}

/// On the Vulkan platform a release of a cached surface's
/// block whose texture the display shows is answered with no present after it. The shown texture
/// is a view of its shape's image, which lies in place over the surface's pages where the GPU's
/// memory is the host's (`ApiPlatform::shapes_in_place`) and is an image of the platform's own on
/// a GPU of its own memory: the test checks which of the two the shape took, so it runs as one of
/// each kind on a GPU of each kind. The device offers the surface hold where the GPU's memory is
/// the host's, and a shape lies in place only there, unless its driver takes neither the RAM nor
/// the region by its address, as RADV takes no page of a memfd's, and makes there copy nothing: the
/// test checks the offer goes with the way the block's pages were imported. A headless device over guest RAM as QEMU gives it, its driver taking the surface
/// hold where the device offers it, names a cached block of four pages, makes a buffer over them
/// and a 64-texel BGRA8 texture over its IOSurface, rows 256 bytes apart, presents it, destroys
/// the texture and its buffer, releases the block and presents nothing more. The display then
/// shows its own copy of the texture, made on the GPU, and the release is counted by the shape's
/// form. The block holds its hold word, as each block the kexts cache does: its runs lie twice
/// `RGFX_SURFACE_HOLD_ROOM` past its start. Off Linux every import of the pages lies in host
/// memory, so a make in place over a block with no word is declined (`no-lock-hold`). Where the
/// platform names the kind of memory every import of the pages lies in
/// (`ApiPlatform::pages_memory_kind`) and lays no image of the shape's descriptor over that kind,
/// its refusal for that kind alone (`rt-shape-in-place-refused-<kind>`) leaves the shape an image
/// of the platform's own, as on a GPU of its own memory: on KosmicKrisp on Apple silicon, rt lays
/// no linear image of render-target usage over host memory, and refuses this texture's
/// descriptor, of `ShaderRead | RenderTarget`, over the pages' pointer as `host-memory`. Measured
/// there: the test makes no shape in place, counts that refusal alone, once, and counts the
/// release as the own image's. The pages' address is taken first here, as where the host makes no
/// dma-buf of them, so how they were imported says whether the GPU takes it
#[test]
fn on_vulkan_a_shown_cached_block_s_release_is_answered_with_no_present_after_it() {
    use crate::graphics::decode::surface_pages::guest_ram;
    use reims_vgpu_vulkan::core::platform::resource::Texture as _;
    // The count of shapes made in place (`surface_cache::shapes::IN_PLACE`).
    const IN_PLACE: &str = "rt-shape-in-place";
    // The count of cached blocks named with no room for a hold word
    // (`surface_cache::shapes::HOLD_NO_WORD`).
    const HOLD_NO_WORD: &str = "rt-shape-hold-no-word";
    // The block: its header, its hold page, whose first word is its hold word, and its runs.
    const BLOCK_SIZE: u64 = 4 * RGFX_SURFACE_HOLD_ROOM;
    reims_vgpu_vulkan::rt_platform::buffer::take_pointers_first();
    let platform = <DefaultPlatform as ApiPlatform>::process();
    let gpu = platform.metal_device(None).expect("a GPU device");
    let in_place = platform.shapes_in_place(&gpu);
    let page = platform.vm().page_size();
    let ram = guest_ram::guest_ram(8 * page, true);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks::default(),
        window: None,
        memory_map: Some(ram.map.clone()),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    let features =
        u64::from(RGFX_FEATURE_SURFACE_PAGES | RGFX_FEATURE_SURFACE_CACHE) | pages_16k_here();
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (features >> 32) as u32);
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), features as u32);
    let offered = device.mmio_read(RGFX_REG_FEATURES_EXT.into());
    let hold = offered & RGFX_FEATURE_EXT_SURFACE_HOLD != 0;
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        offered & RGFX_FEATURE_EXT_SURFACE_HOLD,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    assert_eq!(
        device.control.decoder().surface_hold_taken(),
        hold,
        "the surface hold taken where the device offers it"
    );
    assert!(
        in_place || !hold,
        "the device offers the surface hold only where shapes lie in place"
    );

    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, BLOCK_SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    // Four pages of the RAM from its second, their run written past the block's hold page.
    let runs = [RgfxPageRun {
        address: guest_ram::RAM + page,
        length: 4 * page,
    }];
    let runs_offset = SURFACE_BLOCK + 2 * RGFX_SURFACE_HOLD_ROOM;
    // SAFETY: the run lies in the block, in the device's region, mapped while it lives; nothing
    // of the host's writes it.
    unsafe {
        std::ptr::copy_nonoverlapping(
            runs.as_bytes().as_ptr(),
            device.region_base().add(runs_offset as usize),
            runs.as_bytes().len(),
        );
    }
    let mut pages = RgfxSurfacePages {
        header: RgfxMsgHeader::of(RGFX_CMD_SURFACE_PAGES, 0, 0),
        context: 1,
        run_count: 1,
        block_offset: SURFACE_BLOCK,
        block_size: BLOCK_SIZE,
        runs_offset,
        length: 4 * page,
    }
    .as_bytes()
    .to_vec();
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_CACHED,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    let no_word = counted(HOLD_NO_WORD);
    guest.send(&device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    assert_eq!(
        counted(HOLD_NO_WORD),
        no_word,
        "the block holds its hold word"
    );
    device.control.decoder().flush_surfaces();
    assert!(
        device.control.decoder().caches().has(SURFACE_BLOCK),
        "the block has a device cache"
    );

    // The refusals in place counted so far, by code, to tell the shape's own from the rest.
    let refusals = || -> Vec<(&'static str, u64)> {
        (reims_vgpu_vulkan::answer::counted_kinds().into_iter())
            .filter(|&(c, _)| c.starts_with("rt-shape-in-place-refused"))
            .collect()
    };
    let refused_before = refusals();
    let made_in_place = counted(IN_PLACE);
    guest.send(&device, buffer_over_surface_pages(obj(1, 2), 4 * page));
    guest.send(
        &device,
        texture_from_iosurface(obj(1, 3), 1, obj(1, 2), 0x77, 64, RGFX_SURFACE_NO_WRITERS),
    );
    assert!(
        eventually(|| device.decoder_object_count() == 2),
        "the buffer and the texture made"
    );
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    assert!(
        device.control.presented[0].shown().is_some(),
        "the display shows the surface"
    );
    let shapes_in_place = counted(IN_PLACE) - made_in_place;
    // Nothing but the block's pages is imported by now, and not even they where the platform
    // refuses the shape over the host's memory, as on a Mac.
    let by_address = counted("rt-imports-pointer") != 0;
    let as_dma_bufs = counted("rt-imports-dma-buf") + counted("rt-imports-dma-bufs") != 0;
    if in_place && (by_address || as_dma_bufs) {
        assert_eq!(
            hold, by_address,
            "the hold offered where the block's pages were imported by their address"
        );
    }
    // The refusals of this shape's make: each code counted since, with its count since.
    let refused: Vec<(&str, u64)> = (refusals().into_iter())
        .filter_map(|(c, n)| {
            let was = (refused_before.iter())
                .find(|&&(b, _)| b == c)
                .map_or(0, |&(_, b)| b);
            (n > was).then_some((c, n - was))
        })
        .collect();
    // The platform's refusal of the shape's descriptor over the kind of memory every import of
    // the pages lies in, where it names one: that refusal alone, once.
    let kind_refusal =
        (platform.pages_memory_kind(&gpu)).map(|kind| format!("rt-shape-in-place-refused-{kind}"));
    let refused_for_kind =
        shapes_in_place == 0 && kind_refusal.is_some_and(|code| refused == [(code.as_str(), 1)]);
    // The form this GPU gives the shape, in the test's output for a leg's record.
    eprintln!(
        "the shown shape: {} ({shapes_in_place} made in place; the surface hold {}; refused in \
         place: {refused:?})",
        if shapes_in_place == 1 {
            "in place over the surface's pages"
        } else {
            "an image of the platform's own"
        },
        if hold {
            "offered and taken"
        } else {
            "not offered"
        }
    );
    if in_place {
        assert!(
            shapes_in_place == 1 || refused_for_kind,
            "the GPU's memory is the host's: the shape lies in place, or the platform lays no \
             image of its descriptor over the kind of memory the pages' import lies in \
             ({shapes_in_place} made in place; refusals: {refused:?})"
        );
    } else {
        assert_eq!(
            shapes_in_place, 0,
            "a GPU of its own memory: the shape is an image of the platform's own"
        );
    }

    let form = if shapes_in_place == 1 {
        RELEASE_SHOWN_CACHED_IN_PLACE
    } else {
        RELEASE_SHOWN_CACHED_OWN
    };
    let (released, scanouts) = (counted(form), counted(RELEASE_SHOWN_SCANOUT));
    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, SURFACE_BLOCK, BLOCK_SIZE));
    let release = guest.seqno;
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    assert_eq!(
        counted(form),
        released + 1,
        "the release counted by the shape's form"
    );
    assert_eq!(
        counted(RELEASE_SHOWN_SCANOUT),
        scanouts,
        "the display's copy made on the GPU"
    );
    let (copy, _, hold) = device.control.presented[0]
        .shown()
        .expect("the display's copy shown");
    assert_eq!(
        (copy.width(), hold.span),
        (64, None),
        "the display's own copy, in no block"
    );
    // The release as a leg's record shows it: its answer, its count and the display's copy.
    eprintln!(
        "the release: answered OK with no present after it, counted as {form} ({released} to \
         {}); the display shows its own copy, {} texels wide, in no block",
        counted(form),
        copy.width()
    );
}

/// The host's read of the display holds a presented surface's block while its draw reads it, and
/// a release of the block that waits for that hold alone is answered once the draw has finished,
/// raising the control vector on a thread the header names for the raise, never inside the read
#[test]
fn a_read_s_hold_answers_a_release_outside_the_read() {
    let raises = Raises::default();
    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(noting_raises(&raises, || true)),
            ..GraphicsCallbacks::default()
        },
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    let (mut guest, _ring) = surface_and_queue(&device);
    // With no window, the present is answered as it is shown.
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);

    // The host reads the display; the read's draw stays on the GPU.
    let device = Arc::new(device);
    let reader = Arc::clone(&device);
    let host = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || (std::thread::current().id(), read_of(&reader, 0).is_ok()))
        .unwrap();
    let reading = committed(&platform, 1)[0];

    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    // The scanout is presented: the display lets go of the surface, the read's draw still on the
    // GPU, whose hold is the block's last.
    guest.send(&device, present_surface(0));
    let scanout = guest.seqno;
    assert_eq!(answer_of(&mut guest, scanout), RGFX_STATUS_OK);
    assert!(
        quiet(&guest),
        "the release was answered while the read's draw reads the surface"
    );

    // The draw finishes: the release is answered, and its record raises the control vector.
    guest.arm();
    let before = raises.lock().len();
    let world = platform.world();
    assert!(world.complete(
        reading,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Thread
    ));
    let (host_thread, read) = host.join().unwrap();
    assert!(read, "the read failed");
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    assert!(
        eventually(|| raises.lock().len() > before),
        "the release's answer raised nothing"
    );
    assert!(
        raises
            .lock()
            .iter()
            .all(|(_, thread, _)| *thread != host_thread),
        "raised inside the read"
    );
}

/// A present waiting for the command buffer that writes its surface holds the surface's block
/// from the present on: a release of the block that comes before the present is shown waits for
/// it to be shown, then for the display to show something else
#[test]
fn a_waiting_present_holds_its_surface_s_block() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let (mut guest, mut ring) = surface_and_queue(&device);
    // What the surface caches ask before they move an image under a texture over the block.
    let held = |device: &GraphicsDevice<_>| device.control.decoder().caches().shown(BLOCK);
    assert!(!held(&device), "nothing presented yet");
    ring.publish(command_buffer_at(obj(1, 1), 100, 4));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 4)]);
    guest.send(&device, present_surface(0x77));
    let present = guest.seqno;
    presents_waiting(&device, 1);
    assert!(held(&device), "held from the present's take");

    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    assert!(
        quiet(&guest),
        "the release was answered while a present of the surface waits"
    );

    // The writer finishes: the surface shows, and the present is answered; the release waits.
    device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
    let ids = committed(&platform, 1);
    let world = platform.world();
    assert!(world.complete(
        ids[0],
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    ring.event().expect("the writer's CB_COMPLETE");
    assert_eq!(answer_of(&mut guest, present), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
    assert!(held(&device), "held while the display shows it");
    assert!(
        quiet(&guest),
        "the release was answered while the display shows the surface"
    );

    guest.send(&device, present_surface(0));
    let scanout = guest.seqno;
    assert_eq!(answer_of(&mut guest, scanout), RGFX_STATUS_OK);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    assert!(!held(&device), "let go of with the display's hold");
}

/// Presents are shown in the order made: one with nothing to wait for, made after one that waits,
/// waits behind it; a present waiting for a queue that is destroyed is shown, as nothing of that
/// queue will finish; and a writer naming no queue the host holds holds nothing
#[test]
fn presents_keep_their_order_and_a_gone_queue_holds_none() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (mut guest, mut ring) = surface_and_queue(&device);
    ring.publish(command_buffer_at(obj(1, 1), 100, 9));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 9), (obj(1, 7), 3)]);
    guest.send(&device, present_surface(0x77));
    presents_waiting(&device, 1);
    // The scanout, presented next, waits behind it.
    guest.send(&device, present_surface(0));
    presents_waiting(&device, 2);
    assert!(quiet(&guest));

    guest.send(&device, object_destroy(obj(1, 1)));
    let first = guest.seqno - 2;
    assert_eq!(answer_of(&mut guest, first), RGFX_STATUS_OK);
    assert_eq!(answer_of(&mut guest, first + 1), RGFX_STATUS_OK);
    presents_waiting(&device, 0);
    assert_eq!(shown_width(&device), None, "the scanout, presented last");
}

/// Checking the surface's one writer can keep the guest's writer list and take no
/// temporary allocation. The queue has published buffer 1 but the host has not taken it.
#[test]
fn a_present_checks_one_published_writer_without_calling_the_allocator() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (_guest, mut ring) = surface_and_queue(&device);
    let queue = obj(1, 1);
    ring.publish(command_buffer_at(queue, 100, 1));
    let writer = RgfxSurfaceWriter {
        queue_obj_id: queue,
        seqno: 1,
    };
    let writers = vec![writer];
    let presents = &device.control.presents;
    let (kept, calls) = crate::counted::allocator_calls_in(|| presents.published(writers));
    assert_eq!(kept, [writer]);
    assert_eq!(calls, (0, 0));

    let absent = RgfxSurfaceWriter {
        queue_obj_id: obj(1, 99),
        ..writer
    };
    assert!(presents.published(vec![absent]).is_empty());
    assert_eq!(presents.published(vec![absent, writer]), [writer]);
}

/// Stops the present after it has read the writers' rings, until the sender is dropped.
fn hold_present(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    message: Vec<u8>,
) -> std::sync::mpsc::Sender<()> {
    let (read, reached) = std::sync::mpsc::channel();
    let (resume, held) = std::sync::mpsc::channel();
    *device.control.presents.before_push.lock() = Some(Box::new(move || {
        let _ = read.send(());
        let _ = held.recv();
    }));
    guest.send(device, message);
    reached
        .recv_timeout(Duration::from_millis(u64::from(PATIENCE)))
        .unwrap();
    resume
}

/// A writer whose queue goes after the present read its ring, before the present joins the
/// display's FIFO, holds neither this present nor the next one.
#[test]
fn a_present_loses_a_writer_before_it_joins_the_fifo() {
    let (device, _platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    let (mut guest, mut ring) = surface_and_queue(&device);
    let queue = obj(1, 1);
    ring.publish(command_buffer_at(queue, 100, 9));
    write_writers(&device, BLOCK + WRITERS, &[(queue, 9)]);
    let held = hold_present(&device, &mut guest, present_surface(0x77));
    let first = guest.seqno;
    guest.send(&device, object_destroy(queue));
    assert!(objects_become(&device, 2), "the queue's handle stayed");
    guest.send(&device, present_surface(0));
    let second = guest.seqno;
    drop(held);
    let presents = &device.control.presents;
    assert!(eventually(
        || presents.waiting() == 2 || guest.event_waiting()
    ));
    assert_eq!(
        presents.waiting(),
        0,
        "both presents waited for a gone queue"
    );
    assert_eq!(answer_of(&mut guest, first), RGFX_STATUS_OK);
    assert_eq!(answer_of(&mut guest, second), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), None);
}

/// A writer that finishes, and whose queue then goes, all after the present read its ring and before
/// the present joins the display's FIFO, holds the present no more: the queue's destroy forgets that
/// the writer finished.
#[test]
fn a_present_does_not_wait_for_a_finished_writer_whose_queue_went() {
    let (device, platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    let (mut guest, mut ring) = surface_and_queue(&device);
    let queue = obj(1, 1);
    ring.publish(command_buffer_at(queue, 100, 9));
    write_writers(&device, BLOCK + WRITERS, &[(queue, 9)]);
    let held = hold_present(&device, &mut guest, present_surface(0x77));
    let seqno = guest.seqno;
    device.mmio_write(RGFX_REG_DOORBELL.into(), ring.submit_off as u32);
    let cb = committed(&platform, 1)[0];
    assert!(platform.world().complete(
        cb,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    guest.send(&device, object_destroy(queue));
    assert!(objects_become(&device, 2), "the queue's handle stayed");
    drop(held);
    let presents = &device.control.presents;
    assert!(eventually(
        || presents.waiting() == 1 || guest.event_waiting()
    ));
    assert_eq!(presents.waiting(), 0, "the present waited for a gone queue");
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
}

/// A command buffer that finishes, or whose failure is posted, once its queue is gone, by its
/// destroy or its context's close, leaves nothing behind it: no present waits for the queue, and
/// its mark would stay until the device's reset.
#[test]
fn a_buffer_that_finishes_after_its_queue_went_leaves_no_mark() {
    let gone: [fn(&PresentQueue<FakePlatform>); 2] = [
        |presents| presents.queue_gone(obj(1, 1)),
        |presents| presents.context_gone(1),
    ];
    for gone in gone {
        let (device, _platform) = headless_on(&Arc::new(AtomicU32::new(0)));
        let (_guest, _ring) = surface_and_queue(&device);
        let (queue, presents) = (obj(1, 1), &device.control.presents);
        let poster = presents.queue_poster(queue).expect("the queue's poster");
        presents.finished(queue, 4, &poster);
        presents.failed_at_once(queue, 6, &poster);
        assert_eq!(presents.marked(), 2, "while the host holds the queue");
        gone(presents);
        assert_eq!(presents.marked(), 0, "gone with the queue");
        presents.finished(queue, 5, &poster);
        presents.failed_at_once(queue, 7, &poster);
        assert_eq!(presents.marked(), 0, "none for a queue gone");
    }
}

/// A present that has read a writer's ring loses the writer on its context's close too.
#[test]
fn a_present_loses_a_writer_as_its_context_closes() {
    let (device, _platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    let (mut guest, mut ring) = surface_and_queue(&device);
    ring.publish(command_buffer_at(obj(1, 1), 100, 9));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 9)]);
    let held = hold_present(&device, &mut guest, present_surface(0x77));
    let seqno = guest.seqno;
    device.control.presents.context_gone(1);
    drop(held);
    assert!(eventually(
        || device.control.presents.waiting() == 1 || guest.event_waiting()
    ));
    assert_eq!(device.control.presents.waiting(), 0);
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
}

/// Another queue of the process over a fresh pair of rings.
fn other_writer_queue(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    n: u64,
) -> QueueRing {
    let rings = (SUBMIT + 0x4_0000, COMPLETE + 0x4_0000);
    assert_eq!(
        create_queue(device, guest, 1, n, rings, 0x1_0000, 0),
        RGFX_STATUS_OK
    );
    handle_made(device, rings.0);
    QueueRing::new(device, rings.0, rings.1, 0x1_0000)
}

/// A queue made after the present looked up its writers holds nothing, whether it takes
/// the id of a writer whose ring the present read or one the host never held.
#[test]
fn a_present_does_not_wait_for_a_queue_that_took_its_writer_s_id() {
    for n in [1, 4] {
        let (device, _platform) = headless_on(&Arc::new(AtomicU32::new(0)));
        let (mut guest, mut ring) = surface_and_queue(&device);
        let queue = obj(1, n);
        if n == 1 {
            ring.publish(command_buffer_at(queue, 100, 9));
        }
        write_writers(&device, BLOCK + WRITERS, &[(queue, 9)]);
        let held = hold_present(&device, &mut guest, present_surface(0x77));
        let seqno = guest.seqno;
        if n == 1 {
            guest.send(&device, object_destroy(queue));
            assert!(objects_become(&device, 2));
        }
        let mut new = other_writer_queue(&device, &mut guest, n);
        new.publish(command_buffer_at(queue, 101, 9));
        drop(held);
        assert!(eventually(
            || device.control.presents.waiting() == 1 || guest.event_waiting()
        ));
        assert_eq!(device.control.presents.waiting(), 0, "queue {n}");
        assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
        assert_eq!(shown_width(&device), Some(64));
    }
}

/// Losing one writer while the present checks its rings leaves the other to finish.
#[test]
fn a_present_that_loses_one_writer_waits_for_the_other() {
    let (device, platform) = headless_on(&Arc::new(AtomicU32::new(0)));
    let (mut guest, mut ring) = surface_and_queue(&device);
    let mut other = other_writer_queue(&device, &mut guest, 4);
    ring.publish(command_buffer_at(obj(1, 1), 100, 9));
    other.publish(command_buffer_at(obj(1, 4), 101, 5));
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 9), (obj(1, 4), 5)]);
    let held = hold_present(&device, &mut guest, present_surface(0x77));
    let seqno = guest.seqno;
    device.control.presents.queue_gone(obj(1, 1));
    drop(held);
    presents_waiting(&device, 1);
    assert_eq!(shown_width(&device), None);
    device.mmio_write(RGFX_REG_DOORBELL.into(), other.submit_off as u32);
    let cb = committed(&platform, 1)[0];
    assert!(platform.world().complete(
        cb,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));
}

/// A present that loses its only writer still waits for the fill of the CPU's generation.
#[test]
fn a_present_that_loses_its_writer_waits_for_its_fill() {
    let (device, platform, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), 0x1_0000, 0),
        RGFX_STATUS_OK
    );
    handle_made(&device, SUBMIT);
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, 0x1_0000);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut pages = surface_pages(&device, page, &[(1, 2)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_CACHED,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    assert_eq!(answered(&device, &mut guest, pages), RGFX_STATUS_OK);
    guest.send(&device, resource_id_chunk(1, 0));
    guest.send(&device, buffer_over_surface_pages(obj(1, 2), 2 * page));
    guest.send(
        &device,
        texture_from_iosurface(obj(1, 3), 1, obj(1, 2), 0x77, 32, 0x800),
    );
    carried_out_of(&device, &mut guest, 1);
    ring.publish(command_buffer_at(obj(1, 1), 100, 9));
    write_writers(&device, SURFACE_BLOCK + 0x800, &[(obj(1, 1), 9)]);
    let mut present = present_surface(0x77);
    present.extend_from_slice(RgfxPresentSurfaceGen { cpu_gen: 2 }.as_bytes());
    let held = hold_present(&device, &mut guest, present);
    let seqno = guest.seqno;
    device.control.presents.queue_gone(obj(1, 1));
    drop(held);
    presents_waiting(&device, 1);
    assert_eq!(shown_width(&device), None);
    let fill = committed(&platform, 1)[0];
    assert!(platform.world().complete(
        fill,
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(32));
}

/// A writer whose seqno is past every seqno its queue's ring has published, taken or not, names
/// no command buffer: the present is shown at once, not held for ever, and so is the one after
/// it; a writer the ring has published holds its present as before
#[test]
fn a_writer_past_what_its_queue_published_holds_nothing() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let (mut guest, mut ring) = surface_and_queue(&device);
    ring.send(&device, command_buffer_at(obj(1, 1), 100, 1));
    let taken = committed(&platform, 1);
    ring.publish(command_buffer_at(obj(1, 1), 101, 2));
    for bogus in [3, u64::MAX] {
        write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), bogus)]);
        guest.send(&device, present_surface(0x77));
        let seqno = guest.seqno;
        assert_eq!(
            answer_of(&mut guest, seqno),
            RGFX_STATUS_OK,
            "seqno {bogus}"
        );
        presents_waiting(&device, 0);
    }
    guest.send(&device, present_surface(0));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);

    // The published buffer 2, not yet taken, holds its present.
    write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 2)]);
    guest.send(&device, present_surface(0x77));
    presents_waiting(&device, 1);
    let world = platform.world();
    assert!(world.complete(
        taken[0],
        CommandBufferStatus::COMPLETED,
        None,
        CompleteOn::Caller
    ));
    ring.event().expect("buffer 1's CB_COMPLETE");
    presents_waiting(&device, 1);
}

/// A present shows the latest texture a process made over its surface, and an earlier one once
/// the latest is destroyed; a surface with no texture is answered invalid at once
#[test]
fn a_present_shows_the_latest_texture_over_its_surface() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    guest.send(
        &device,
        texture_from_iosurface(obj(1, 4), 2, obj(1, 2), 0x77, 32, RGFX_SURFACE_NO_WRITERS),
    );
    guest.send(&device, present_surface(0x77));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(32));

    guest.send(&device, object_destroy(obj(1, 4)));
    guest.send(&device, present_surface(0x77));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    assert_eq!(shown_width(&device), Some(64));

    guest.send(&device, present_surface(0x78));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_INVALID_ARGUMENT);
    assert_eq!(shown_width(&device), Some(64));
}

/// The platform dying at its read of a finished command buffer on its own thread (a failure it has
/// no answer of Metal's for), which ends the process outside a refusal scope, fails that command
/// buffer alone, as a GPU error on Metal fails the buffer it struck: its completion is an internal
/// error, and its context's later work is carried out as any context's, its command buffers,
/// its creates (its sampler creates and its queue creates among them) and its destroys, as is
/// another context's
#[test]
fn a_completion_the_platform_refuses_fails_that_command_buffer_alone() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const SUBMIT_3: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_3: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const SUBMIT_4: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x4_0000;
    const COMPLETE_4: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x6_0000;
    const SUBMIT_NEXT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x8_0000;
    const COMPLETE_NEXT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0xa_0000;
    const RING_DATA: u32 = 0x1_0000;
    for (context, submit, complete) in [(3, SUBMIT_3, COMPLETE_3), (4, SUBMIT_4, COMPLETE_4)] {
        assert_eq!(
            create_queue(
                &device,
                &mut guest,
                context,
                1,
                (submit, complete),
                RING_DATA,
                0
            ),
            RGFX_STATUS_OK
        );
    }
    // Each queue's handle is made on its own service thread, which may start after its create is
    // answered: both are made before the counts below.
    assert!(
        holds_objects(&device, 2),
        "the two queues' handles were not made"
    );
    let mut ring3 = QueueRing::new(&device, SUBMIT_3, COMPLETE_3, u64::from(RING_DATA));
    let mut ring4 = QueueRing::new(&device, SUBMIT_4, COMPLETE_4, u64::from(RING_DATA));
    guest.send(&device, event_create(obj(3, 5)));
    ring3.send(&device, command_buffer(obj(3, 1), 100));
    let cb = committed(&platform, 1)[0];
    assert!(platform.world().complete_dying_read(
        cb,
        "a failure none of Metal's",
        CompleteOn::Thread
    ));
    let failed = ring3.event().expect("the failed buffer's completion");
    let failed = RgfxCbComplete::read_from_bytes(&failed).unwrap();
    assert_eq!((failed.cb_obj_id, failed.status), (100, RGFX_CB_INTERNAL));
    // Its error is `MTLCommandBufferErrorInternal`, which the guest's buffer reports, never 0.
    assert_eq!(failed.error_code, 1);

    // The context's later command buffer runs.
    ring3.send(&device, command_buffer(obj(3, 1), 101));
    assert!(complete_until_event(&platform, &mut ring3), "no completion");
    let done = RgfxCbComplete::read_from_bytes(&ring3.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (101, RGFX_CB_OK));

    // Its creates are carried out: a sampler's, answered with its id, and a queue's.
    let sampler = RgfxSamplerCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_SAMPLER_CREATE, 0, 0),
        obj_id: obj(3, 7),
        max_anisotropy: 1,
        lod_max_clamp_bits: f32::MAX.to_bits(),
        ..RgfxSamplerCreate::default()
    };
    guest.send(&device, sampler.as_bytes().to_vec());
    let answer = guest.event().expect("the sampler create's SAMPLER_STATE");
    let answer = RgfxSamplerState::read_from_bytes(&answer).unwrap();
    assert_eq!(
        (answer.header.seqno, answer.status),
        (guest.seqno, RGFX_STATUS_OK)
    );
    assert_ne!(answer.gpu_resource_id, 0);
    assert_eq!(
        platform
            .call_log()
            .calls_to("newSamplerStateWithDescriptor:")
            .len(),
        1
    );
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            3,
            2,
            (SUBMIT_NEXT, COMPLETE_NEXT),
            RING_DATA,
            0
        ),
        RGFX_STATUS_OK
    );
    let mut next = QueueRing::new(&device, SUBMIT_NEXT, COMPLETE_NEXT, u64::from(RING_DATA));
    next.send(&device, command_buffer(obj(3, 2), 300));
    assert!(complete_until_event(&platform, &mut next), "no completion");
    let done = RgfxCbComplete::read_from_bytes(&next.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (300, RGFX_CB_OK));

    // Another context's work goes on.
    ring4.send(&device, command_buffer(obj(4, 1), 200));
    assert!(complete_until_event(&platform, &mut ring4), "no completion");
    let done = RgfxCbComplete::read_from_bytes(&ring4.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (200, RGFX_CB_OK));

    // Its destroys are carried out.
    let before = device.decoder_object_count();
    guest.send(&device, object_destroy(obj(3, 5)));
    carried_out_of(&device, &mut guest, 3);
    assert_eq!(
        device.decoder_object_count(),
        before - 1,
        "the event destroyed"
    );
}

/// The platform dying as it lets go of an object, at the object's destroy or at its context's
/// close, refuses that release alone: the destroy and the close are carried out whole, the close
/// is answered, and the device goes on
#[test]
fn a_release_the_platform_dies_at_is_refused() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let world = platform.world();
    let before = world.live("MTLEvent");
    for n in 1..=3 {
        guest.send(&device, event_create(obj(3, n)));
    }
    carried_out_of(&device, &mut guest, 3);
    let events: Vec<ObjId> = (world.live("MTLEvent").into_iter())
        .filter(|id| !before.contains(id))
        .collect();
    assert_eq!(events.len(), 3);
    assert_eq!(device.decoder_object_count(), 3);

    // At a destroy.
    world.die_at_release(events[0]);
    guest.send(&device, object_destroy(obj(3, 1)));
    carried_out_of(&device, &mut guest, 3);
    assert_eq!(device.decoder_object_count(), 2, "the destroy carried out");

    // At the close: the context's other objects go all the same.
    world.die_at_release(events[1]);
    assert_eq!(
        answered(&device, &mut guest, context_close(3)),
        RGFX_STATUS_OK
    );
    assert_eq!(device.decoder_object_count(), 0, "the close carried out");

    // The device goes on.
    guest.send(&device, event_create(obj(3, 4)));
    carried_out_of(&device, &mut guest, 3);
    assert_eq!(device.decoder_object_count(), 1);
}

/// With a memory map the device carries out `SURFACE_PAGES`, and `PAGES_BUFFERS` and
/// `ICB_SLOTS_IN_PAGES` (`FEATURES_HI` bit 10) over it, and says so in `FEATURES_LO` and `_HI`: to
/// every guest where the host's page is the guest's 4 KiB, and on a host of 16 KiB pages only to a
/// guest that takes `PAGES_16K` (`FEATURES_HI` bit 2), every other reading the features and the
/// device info of a device with no map; without one it never does. Every device answers a command
/// buffer's ask for its submission (`CB_SUBMITTED`), orders command buffers over the IOSurfaces
/// they share (`SURFACE_ORDER`), makes indirect command buffers (`INDIRECT_COMMAND_BUFFERS`), takes
/// the kext's ask for unshared queues (`UNSHARED_QUEUES`), tells a producer waiting for room on a
/// full submission ring of the device's takes (`SUBMIT_ROOM`), reads indirect command buffers' CPU
/// encodes from slots in the region (`ICB_SLOTS`), lets the guest read the clock its VBLANKs are
/// stamped on (`HOST_TIME`), shows the display pipe's colour (`DISPLAY_COLOR`), posts a waited-for
/// buffer's `CB_SCHEDULED` at a thread's ask (`SCHEDULED_ASK`, `FEATURES_HI` bit 1), and takes the
/// guest's stamps of its command buffers (`GUEST_TIMES`, `FEATURES_HI` bit 12). The fake's GPU
/// shares the CPU's memory, and a device with `SURFACE_PAGES` keeps a device cache of each surface
/// the kext caches all the same (`SURFACE_CACHE`), as a Mac on an Intel GPU keeps its own copy of
/// each surface; defers fresh ones (`SURFACE_DEFERRED`) within a quarter of its GPU's own memory's
/// budget, the few pages a process wrote of one without a lock carried in
/// (`SURFACE_DEFERRED_CARRY`, `FEATURES_HI` bit 0); and has the guest align the surfaces' rows as
/// its GPU's images take them in place (the device info's `linear_row_alignment`), which a device
/// of no surface pages leaves as they were
#[test]
fn a_memory_map_gives_the_surface_pages_feature_on_a_guest_sized_page() {
    use reims_vgpu_vulkan::core::testkit::GuestRam;

    let platform = Arc::new(FakePlatform::new());
    let ram = GuestRam::with_range(0x10_0000, 0x10_0000).unwrap();
    platform.fake_vm().adopt(&ram);
    let mut map = crate::MemoryMap::new();
    for r in ram.ranges() {
        // SAFETY: the fake RAM stays mapped while the test, which holds it, runs.
        unsafe {
            map.push(
                r.physical_address,
                r.physical().physical_length,
                r.host().as_ptr(),
            );
        }
    }
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks::default(),
        window: None,
        memory_map: Some(map),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    let in_place = RGFX_FEATURE_SURFACE_PAGES
        | RGFX_FEATURE_PAGES_BUFFERS
        | RGFX_FEATURE_SURFACE_CACHE
        | RGFX_FEATURE_SURFACE_DEFERRED
        | u32::try_from(RGFX_FEATURE_UNCHANGING_PAGES).unwrap();
    let page = platform.vm().page_size();
    assert!(
        page == 4096 || page == 16384,
        "the hosts the library builds for"
    );
    let sixteen = page == 16384;
    let want = if sixteen { 0 } else { in_place };
    let base = RGFX_FEATURE_CB_SUBMITTED
        | RGFX_FEATURE_QUIET_SCHEDULED
        | RGFX_FEATURE_SURFACE_ORDER
        | RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS
        | RGFX_FEATURE_UNSHARED_QUEUES
        | RGFX_FEATURE_SUBMIT_ROOM
        | RGFX_FEATURE_ICB_SLOTS
        | RGFX_FEATURE_COMMIT_ORDER
        | RGFX_FEATURE_QUEUE_BARRIER
        | RGFX_FEATURE_HOST_TIME
        | RGFX_FEATURE_MANAGED_TEXTURE_SLABS
        | RGFX_FEATURE_MANAGED_BUFFER_SLABS
        | RGFX_FEATURE_SMALL_ID_CHUNKS
        | RGFX_FEATURE_DISPLAY_COLOR
        | RGFX_FEATURE_MESH_PIPELINES
        | RGFX_FEATURE_SHARED_EVENT_NAMES;
    let sixteen_bit = if sixteen { RGFX_FEATURE_PAGES_16K } else { 0 };
    assert_eq!(
        device.mmio_read(RGFX_REG_FEATURES_LO.into()),
        want | RGFX_FEATURE_CB_SUBMITTED
            | RGFX_FEATURE_QUIET_SCHEDULED
            | RGFX_FEATURE_SURFACE_ORDER
            | RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS
            | RGFX_FEATURE_UNSHARED_QUEUES
            | RGFX_FEATURE_SUBMIT_ROOM
            | RGFX_FEATURE_ICB_SLOTS
            | RGFX_FEATURE_COMMIT_ORDER
            | RGFX_FEATURE_QUEUE_BARRIER
            | RGFX_FEATURE_HOST_TIME
            | RGFX_FEATURE_MANAGED_TEXTURE_SLABS
            | RGFX_FEATURE_MANAGED_BUFFER_SLABS
            | RGFX_FEATURE_SMALL_ID_CHUNKS
            | RGFX_FEATURE_DISPLAY_COLOR
            | RGFX_FEATURE_MESH_PIPELINES
            | RGFX_FEATURE_SHARED_EVENT_NAMES
    );
    let carries = want & RGFX_FEATURE_SURFACE_DEFERRED != 0;
    let slots_in_pages = if want != 0 {
        RGFX_FEATURE_ICB_SLOTS_IN_PAGES | RGFX_FEATURE_READ_ONLY_PAGES
    } else {
        0
    };
    assert_eq!(
        u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32,
        RGFX_FEATURE_SCHEDULED_ASK
            | RGFX_FEATURE_DOORBELL_PAGES
            | RGFX_FEATURE_DISPLAY_SCALE
            | RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA
            | RGFX_FEATURE_DISPLAY_POWER
            | RGFX_FEATURE_RATE_MAPS
            | RGFX_FEATURE_FUNCTION_POINTERS
            | RGFX_FEATURE_DYNAMIC_LIBRARIES
            | RGFX_FEATURE_PIPELINE_KEYS
            | RGFX_FEATURE_GUEST_TIMES
            | RGFX_FEATURE_UPLOADS_WRITTEN
            | RGFX_FEATURE_CURSOR_COLOR
            | RGFX_FEATURE_BUFFER_ESCAPED
            | RGFX_FEATURE_SURFACE_REFILL
            | RGFX_FEATURE_PRIVATE_BLOCKS
            | RGFX_FEATURE_IMPORT_ADDRESSES
            | slots_in_pages
            | sixteen_bit
            | if carries {
                RGFX_FEATURE_SURFACE_DEFERRED_CARRY
            } else {
                0
            }
    );
    // The fake's GPU shares the CPU's memory, and defers blocks as a GPU of its own memory does.
    let budget = if want & RGFX_FEATURE_SURFACE_DEFERRED != 0 {
        FAKE_OWN_MEMORY / 4
    } else {
        0
    };
    assert_eq!(
        u64::from(device.mmio_read(RGFX_REG_DEFERRED_BUDGET_LO.into())),
        budget & 0xffff_ffff
    );
    assert_eq!(
        u64::from(device.mmio_read(RGFX_REG_DEFERRED_BUDGET_HI.into())),
        budget >> 32
    );
    let aligned = want & RGFX_FEATURE_SURFACE_PAGES != 0;
    assert_eq!(
        u64::from(device_info_of(&device).linear_row_alignment),
        if aligned {
            FAKE_LINEAR_ROW_ALIGNMENT
        } else {
            0
        },
        "the rows of the surfaces that lie in place in their pages"
    );

    // A guest that takes `PAGES_16K` on a host of 16 KiB pages reads the guest RAM's features,
    // and the deferred blocks' budget with them; the device info, written before, stays.
    if sixteen {
        device.mmio_write(
            RGFX_REG_DRIVER_FEATURES_HI.into(),
            u32::try_from(RGFX_FEATURE_PAGES_16K >> 32).unwrap(),
        );
        assert_eq!(
            device.mmio_read(RGFX_REG_FEATURES_LO.into()),
            in_place | base
        );
        assert_eq!(
            u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32,
            RGFX_FEATURE_SCHEDULED_ASK
                | RGFX_FEATURE_DOORBELL_PAGES
                | RGFX_FEATURE_DISPLAY_SCALE
                | RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA
                | RGFX_FEATURE_DISPLAY_POWER
                | RGFX_FEATURE_RATE_MAPS
                | RGFX_FEATURE_FUNCTION_POINTERS
                | RGFX_FEATURE_DYNAMIC_LIBRARIES
                | RGFX_FEATURE_PIPELINE_KEYS
                | RGFX_FEATURE_GUEST_TIMES
                | RGFX_FEATURE_UPLOADS_WRITTEN
                | RGFX_FEATURE_CURSOR_COLOR
                | RGFX_FEATURE_BUFFER_ESCAPED
                | RGFX_FEATURE_SURFACE_REFILL
                | RGFX_FEATURE_PRIVATE_BLOCKS
                | RGFX_FEATURE_IMPORT_ADDRESSES
                | RGFX_FEATURE_ICB_SLOTS_IN_PAGES
                | RGFX_FEATURE_READ_ONLY_PAGES
                | RGFX_FEATURE_PAGES_16K
                | RGFX_FEATURE_SURFACE_DEFERRED_CARRY
        );
        assert_eq!(
            u64::from(device.mmio_read(RGFX_REG_DEFERRED_BUDGET_LO.into()))
                | u64::from(device.mmio_read(RGFX_REG_DEFERRED_BUDGET_HI.into())) << 32,
            FAKE_OWN_MEMORY / 4
        );
        assert_eq!(device_info_of(&device).linear_row_alignment, 0);
    }

    let (device, _) = headless_on(&Arc::new(AtomicU32::new(0)));
    assert_eq!(device_info_of(&device).linear_row_alignment, 0);
    assert_eq!(
        device.mmio_read(RGFX_REG_FEATURES_LO.into()),
        RGFX_FEATURE_CB_SUBMITTED
            | RGFX_FEATURE_QUIET_SCHEDULED
            | RGFX_FEATURE_SURFACE_ORDER
            | RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS
            | RGFX_FEATURE_UNSHARED_QUEUES
            | RGFX_FEATURE_SUBMIT_ROOM
            | RGFX_FEATURE_ICB_SLOTS
            | RGFX_FEATURE_COMMIT_ORDER
            | RGFX_FEATURE_QUEUE_BARRIER
            | RGFX_FEATURE_HOST_TIME
            | RGFX_FEATURE_MANAGED_TEXTURE_SLABS
            | RGFX_FEATURE_MANAGED_BUFFER_SLABS
            | RGFX_FEATURE_SMALL_ID_CHUNKS
            | RGFX_FEATURE_DISPLAY_COLOR
            | RGFX_FEATURE_MESH_PIPELINES
            | RGFX_FEATURE_SHARED_EVENT_NAMES
    );
    assert_eq!(
        u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32,
        RGFX_FEATURE_SCHEDULED_ASK
            | RGFX_FEATURE_DOORBELL_PAGES
            | RGFX_FEATURE_DISPLAY_SCALE
            | RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA
            | RGFX_FEATURE_DISPLAY_POWER
            | RGFX_FEATURE_RATE_MAPS
            | RGFX_FEATURE_FUNCTION_POINTERS
            | RGFX_FEATURE_DYNAMIC_LIBRARIES
            | RGFX_FEATURE_PIPELINE_KEYS
            | RGFX_FEATURE_GUEST_TIMES
            | RGFX_FEATURE_UPLOADS_WRITTEN
            | RGFX_FEATURE_CURSOR_COLOR
            | RGFX_FEATURE_BUFFER_ESCAPED
            | RGFX_FEATURE_SURFACE_REFILL
            | RGFX_FEATURE_PRIVATE_BLOCKS
            | RGFX_FEATURE_IMPORT_ADDRESSES
    );
    assert_eq!(device.mmio_read(RGFX_REG_DEFERRED_BUDGET_LO.into()), 0);
    assert_eq!(device.mmio_read(RGFX_REG_DEFERRED_BUDGET_HI.into()), 0);
}

/// The device offers `DOORBELL_ASKS` only where it can route its queues' plain doorbells: on
/// Linux, to a host that gives `route_doorbell`. On macOS (QEMU under HVF or TCG, which have no
/// kernel `ioeventfd`), and to a host with no route function, the bit is not offered, so the
/// guest rings every doorbell as before it and every write runs through the device's.
#[test]
fn doorbell_asks_is_offered_only_where_the_host_routes_doorbells_on_linux() {
    let offered = |route_doorbell: Option<GraphicsRouteDoorbellFn>| {
        let config = GraphicsConfig {
            callbacks: GraphicsCallbacks {
                route_doorbell,
                ..GraphicsCallbacks::default()
            },
            window: None,
            memory_map: None,
            guest_arch: GuestArch::X86_64,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
        let word = u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32;
        word & RGFX_FEATURE_DOORBELL_ASKS != 0
    };
    assert!(!offered(None), "offered to a host with no route function");
    let routes: GraphicsRouteDoorbellFn = Arc::new(|_, _, _, _| false);
    assert_eq!(
        offered(Some(routes)),
        cfg!(target_os = "linux"),
        "offered to a host that routes, on Linux alone"
    );
}

/// A device on a GPU of its own memory with a memory map on a guest-sized page offers the
/// surfaces' pages with a device cache of each (`SURFACE_CACHE`), deferring fresh ones
/// (`SURFACE_DEFERRED`, `SURFACE_DEFERRED_CARRY`), and has the guest align the surfaces' rows as
/// its GPU's linear images take them in place (the device info's `linear_row_alignment`), as a
/// device on a GPU that shares the CPU's memory does: a texture over a cache in the pages' layout
/// lies at the guest's rows too. On a host of 16 KiB pages it offers neither to a guest that
/// takes no `PAGES_16K`, and leaves the rows as they were.
#[test]
fn a_gpu_of_its_own_memory_has_the_guest_align_its_surfaces_rows_too() {
    use reims_vgpu_vulkan::core::testkit::GuestRam;

    let platform = Arc::new(FakePlatform::new());
    platform.device().set_unified_memory(false);
    let ram = GuestRam::with_range(0x10_0000, 0x10_0000).unwrap();
    platform.fake_vm().adopt(&ram);
    let mut map = crate::MemoryMap::new();
    for r in ram.ranges() {
        // SAFETY: the fake RAM stays mapped while the test, which holds it, runs.
        unsafe {
            map.push(
                r.physical_address,
                r.physical().physical_length,
                r.host().as_ptr(),
            );
        }
    }
    let config = GraphicsConfig {
        memory_map: Some(map),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    let sixteen = platform.vm().page_size() == 16384;
    let low = device.mmio_read(RGFX_REG_FEATURES_LO.into());
    let high = u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32;
    let pages = RGFX_FEATURE_SURFACE_PAGES
        | RGFX_FEATURE_PAGES_BUFFERS
        | RGFX_FEATURE_SURFACE_CACHE
        | RGFX_FEATURE_SURFACE_DEFERRED;
    assert_eq!(low & pages, if sixteen { 0 } else { pages });
    assert_eq!(
        high & RGFX_FEATURE_SURFACE_DEFERRED_CARRY != 0,
        !sixteen,
        "a deferral's carried pages"
    );
    assert_eq!(
        high & RGFX_FEATURE_ICB_SLOTS_IN_PAGES != 0,
        !sixteen,
        "indirect command buffers' slots in a process's own pages"
    );
    assert_eq!(
        high & RGFX_FEATURE_READ_ONLY_PAGES != 0,
        !sixteen,
        "pages blocks of memory a process maps read-only"
    );
    assert_eq!(
        u64::from(low) & RGFX_FEATURE_UNCHANGING_PAGES != 0,
        !sixteen,
        "read-only pages blocks of a file's pages that never change"
    );
    assert_eq!(
        u64::from(device_info_of(&device).linear_row_alignment),
        if sixteen {
            0
        } else {
            FAKE_LINEAR_ROW_ALIGNMENT
        },
        "the surfaces' rows at the GPU's linear row alignment"
    );
}

/// The deferred blocks' budget is a quarter of the GPU's own memory's where the device offers
/// `SURFACE_DEFERRED`, and 0 where it does not
#[test]
fn the_deferred_budget_is_a_quarter_of_the_gpus_own_memory() {
    let deferred = u64::from(RGFX_FEATURE_SURFACE_CACHE | RGFX_FEATURE_SURFACE_DEFERRED);
    assert_eq!(super::deferred_budget(deferred, 16 << 30), 4 << 30);
    assert_eq!(
        super::deferred_budget(deferred, 0xcf5c_2c000),
        0xcf5c_2c000 / 4
    );
    let cached = u64::from(RGFX_FEATURE_SURFACE_CACHE);
    assert_eq!(super::deferred_budget(cached, 16 << 30), 0);
}

/// Every device cache fits half of the GPU's own memory's budget on a GPU that shares the CPU's
/// memory, twice the deferred blocks' budget, and two thirds of it on a GPU of its own memory
#[test]
fn the_caches_budget_is_half_of_shared_memory_and_two_thirds_of_a_gpus_own() {
    assert_eq!(super::cache_budget(16 << 30, true), 8 << 30);
    assert_eq!(super::cache_budget(0x1_5a80_0000, true), 0x1_5a80_0000 / 2);
    assert_eq!(super::cache_budget(0, true), 0);
    let deferred = u64::from(RGFX_FEATURE_SURFACE_CACHE | RGFX_FEATURE_SURFACE_DEFERRED);
    assert_eq!(
        super::cache_budget(16 << 30, true),
        2 * super::deferred_budget(deferred, 16 << 30)
    );
    assert_eq!(super::cache_budget(3 << 30, false), 2 << 30);
    assert_eq!(super::cache_budget(4 << 30, false), 0xaaaa_aaaa);
    assert_eq!(super::cache_budget(0, false), 0);
    assert_eq!(super::cache_budget(u64::MAX, false), u64::MAX / 3 * 2);
}

/// A device bounds its IOSurface device caches on any GPU, set at its make: at half of the
/// GPU's own memory's budget where the GPU shares the CPU's memory, and at two thirds of it where
/// the GPU has memory of its own; and at the same share of what that budget is then, more or less,
/// once 10 s went by
#[test]
fn a_device_bounds_its_caches_on_a_gpu_of_its_own_memory_too() {
    for unified in [true, false] {
        let raised = Arc::new(AtomicU32::new(0));
        let platform = Arc::new(FakePlatform::new());
        platform.device().set_unified_memory(unified);
        let (device, platform) = headless_over(&raised, platform);
        let expected = if unified {
            FAKE_OWN_MEMORY / 2
        } else {
            FAKE_OWN_MEMORY / 3 * 2
        };
        assert_eq!(
            device.control.decoder().caches().cache_budget(),
            Some(expected),
            "unified memory: {unified}"
        );
        for own_memory in [2 * FAKE_OWN_MEMORY, FAKE_OWN_MEMORY / 4] {
            platform.device().set_own_memory_budget(own_memory);
            platform.virtual_clock().advance(Duration::from_secs(10));
            device.control.decoder().read_cache_budget_again();
            assert_eq!(
                device.control.decoder().caches().cache_budget(),
                Some(super::cache_budget(own_memory, unified)),
                "unified memory: {unified}, {own_memory:#x} bytes"
            );
        }
    }
}

/// What the poison-fill tests write over the guest's memory before the host answers into it: a
/// 32-bit word no field the host writes holds.
const POISON: u32 = 0xa5a5_dead;

/// Fills `len` bytes of the region at `offset` with [`POISON`].
fn poison(device: &GraphicsDevice<FakePlatform>, offset: u64, len: u64) {
    let words: Vec<u8> = (0..len / 4).flat_map(|_| POISON.to_le_bytes()).collect();
    // SAFETY: the region is the device's, mapped at this address while it lives, and the span
    // lies in it; the host writes none of it until the guest's next message.
    unsafe {
        std::ptr::copy_nonoverlapping(
            words.as_ptr(),
            device.region_base().add(offset as usize),
            words.len(),
        )
    };
}

/// The offsets of `bytes`' 32-bit words still [`POISON`]: bytes the host answered for and never
/// wrote.
fn unwritten(bytes: &[u8]) -> Vec<usize> {
    let (words, _) = bytes.as_chunks::<4>();
    words
        .iter()
        .enumerate()
        .filter(|(_, w)| u32::from_le_bytes(**w) == POISON)
        .map(|(i, _)| i * 4)
        .collect()
}

/// Every answer on ring 0's completion ring writes every byte of itself: with the ring's data
/// poisoned before each command, no word of a `COMPLETE`, `PIPELINE_REFLECTION`,
/// `SAMPLER_STATE` or `SIZE_AND_ALIGN` is left as the guest's memory held it, and each is as long
/// as its type's struct
#[test]
fn ring_0_s_answers_write_every_byte_they_name() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    let size_query = RgfxHeapTextureSizeAndAlign {
        header: RgfxMsgHeader::of(RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN, 0, 0),
        obj_id: obj(1, 3),
        desc: RgfxTextureDescriptor {
            pixel_format: 80,
            texture_type: 2,
            width: 256,
            height: 128,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            ..RgfxTextureDescriptor::default()
        },
    }
    .as_bytes()
    .to_vec();
    let layout_query = {
        let descriptor = RgfxArgumentDescriptor {
            data_type: 60, // MTLDataTypePointer
            index: 0,
            ..RgfxArgumentDescriptor::default()
        };
        let mut bytes = RgfxArgumentLayoutQuery {
            header: RgfxMsgHeader::of(RGFX_CMD_ARGUMENT_LAYOUT, 0, 0),
            obj_id: obj(1, 5),
            reply_offset: BLOCK,
            reply_length: 0x1000,
            source: RGFX_ARGUMENT_SOURCE_DESCRIPTORS,
            count: 1,
            descriptors_offset: size_of::<RgfxArgumentLayoutQuery>() as u32,
            ..RgfxArgumentLayoutQuery::default()
        }
        .as_bytes()
        .to_vec();
        bytes.extend_from_slice(descriptor.as_bytes());
        bytes
    };
    guest.send(&device, block_grant(1, BLOCK, 0x1000));
    // The queue's rings lie in blocks its process holds, as the kext grants them.
    let ring_span = u64::from(RGFX_RING_HEADER_SIZE) + 0x1_0000;
    guest.send(&device, block_grant(1, SUBMIT_OFF, ring_span));
    guest.send(&device, block_grant(1, COMPLETE_OFF, ring_span));
    let commands: Vec<(Vec<u8>, u32, usize)> = vec![
        (
            library_create(obj(1, 10)),
            RGFX_EVT_COMPLETE,
            size_of::<RgfxComplete>(),
        ),
        (
            render_pipeline_create(obj(1, 11), obj(1, 10)),
            RGFX_EVT_PIPELINE_REFLECTION,
            size_of::<RgfxPipelineReflection>(),
        ),
        (
            compute_pipeline_create(obj(1, 12), obj(1, 10)),
            RGFX_EVT_PIPELINE_REFLECTION,
            size_of::<RgfxPipelineReflection>(),
        ),
        (
            sampler_create(obj(1, 4)),
            RGFX_EVT_SAMPLER_STATE,
            size_of::<RgfxSamplerState>(),
        ),
        (
            size_query,
            RGFX_EVT_SIZE_AND_ALIGN,
            size_of::<RgfxSizeAndAlign>(),
        ),
        (layout_query, RGFX_EVT_COMPLETE, size_of::<RgfxComplete>()),
        (
            queue_create(1, 1, SUBMIT_OFF, COMPLETE_OFF, 0x1_0000, 0),
            RGFX_EVT_COMPLETE,
            size_of::<RgfxComplete>(),
        ),
        (
            context_close(1),
            RGFX_EVT_COMPLETE,
            size_of::<RgfxComplete>(),
        ),
    ];
    for (command, answer, size) in commands {
        let r#type = u32::from_le_bytes(command[..4].try_into().unwrap());
        poison(&device, RGFX_CONTROL_COMPLETE_OFFSET + 256, RING_DATA);
        guest.send(&device, command);
        let bytes = next_event(&mut guest, answer);
        let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
        assert_eq!(header.seqno, guest.seqno, "command {type:#x}");
        assert_eq!(bytes.len(), size, "command {type:#x}'s answer's length");
        assert_eq!(
            unwritten(&bytes),
            Vec::<usize>::new(),
            "command {type:#x}'s answer left these offsets unwritten"
        );
        // Each answered OK (every status's OK is 0): a refusal would say nothing of what an OK
        // answer writes.
        let status = if answer == RGFX_EVT_PIPELINE_REFLECTION {
            RgfxPipelineReflection::read_from_bytes(&bytes)
                .unwrap()
                .status
        } else {
            u32::from_le_bytes(bytes[16..20].try_into().unwrap())
        };
        assert_eq!(status, 0, "command {type:#x} was not answered OK");
    }
}

/// An argument layout answered OK writes every byte of the answer it says it took (its
/// `needed`), over a block the guest's memory had poisoned; one answered `TOO_SMALL` writes its
/// `needed` alone, as the wire says
#[test]
fn an_argument_layout_writes_every_byte_it_answers() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1000;
    guest.send(&device, block_grant(1, BLOCK, SIZE));
    let descriptors = [
        RgfxArgumentDescriptor {
            data_type: 58, // MTLDataTypeTexture
            index: 0,
            texture_type: 2,
            ..RgfxArgumentDescriptor::default()
        },
        RgfxArgumentDescriptor {
            data_type: 60, // MTLDataTypePointer
            index: 1,
            array_length: 4,
            ..RgfxArgumentDescriptor::default()
        },
    ];
    let query = |reply_length: u64| {
        let mut bytes = RgfxArgumentLayoutQuery {
            header: RgfxMsgHeader::of(RGFX_CMD_ARGUMENT_LAYOUT, 0, 0),
            obj_id: obj(1, 1),
            reply_offset: BLOCK,
            reply_length,
            source: RGFX_ARGUMENT_SOURCE_DESCRIPTORS,
            count: 2,
            descriptors_offset: size_of::<RgfxArgumentLayoutQuery>() as u32,
            ..RgfxArgumentLayoutQuery::default()
        }
        .as_bytes()
        .to_vec();
        bytes.extend_from_slice(descriptors.as_bytes());
        bytes
    };
    poison(&device, BLOCK, SIZE);
    guest.send(&device, query(SIZE));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_OK);
    // SAFETY: as `Guest`'s helpers; the block lies in the region.
    let needed = unsafe { guest.load_u64(BLOCK as usize) };
    assert!(needed > size_of::<RgfxArgumentLayoutReply>() as u64 && needed <= SIZE);
    // SAFETY: as above.
    let answer = unsafe { guest.read(BLOCK as usize, needed as usize) };
    assert_eq!(
        unwritten(&answer),
        Vec::<usize>::new(),
        "the layout's unwritten offsets"
    );

    poison(&device, BLOCK, SIZE);
    let small = size_of::<RgfxArgumentLayoutReply>() as u64;
    guest.send(&device, query(small));
    let seqno = guest.seqno;
    assert_eq!(answer_of(&mut guest, seqno), RGFX_STATUS_TOO_SMALL);
    // SAFETY: as above.
    let answer = unsafe { guest.read(BLOCK as usize, small as usize) };
    assert_eq!(u64::from_le_bytes(answer[..8].try_into().unwrap()), needed);
    assert_eq!(unwritten(&answer), vec![8, 12], "only `needed` is written");
}

/// A command buffer's `CB_COMPLETE` writes every byte of itself over a completion ring the guest's
/// memory had poisoned: its status, its id and its GPU times
#[test]
fn a_command_buffer_s_completion_writes_every_byte() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const DATA: u32 = 0x1_0000;
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            2,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            DATA,
            0
        ),
        RGFX_STATUS_OK
    );
    poison(&device, COMPLETE_OFF + 256, u64::from(DATA));
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(DATA));
    ring.arm();
    ring.send(&device, command_buffer(obj(2, 1), 100));
    assert!(complete_until_event(&platform, &mut ring), "no CB_COMPLETE");
    let bytes = ring.event().expect("a CB_COMPLETE");
    let done = RgfxCbComplete::read_from_bytes(&bytes).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));
    assert_eq!(bytes.len(), size_of::<RgfxCbComplete>());
    assert_eq!(
        unwritten(&bytes),
        Vec::<usize>::new(),
        "the completion's unwritten offsets"
    );
}

/// A reset drops everything the guest's processes made, as each one's close does: every object
/// of every context (a queue, a texture, a buffer over a block at a GPU address its process
/// pinned, a library, another context's event), and the platform's objects go with them, so
/// their resource ids and GPU addresses are free again; the library cache goes too. The device
/// is then as one just made: its queues are gone, the same ids make the same objects again, at
/// the same texture resource id and the same pinned GPU address, and a lookup of the library
/// misses
#[test]
fn a_reset_drops_every_object_the_guest_made() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let world = platform.world();
    let textures_before = world.live("MTLTexture").len();
    let buffers_before = world.live("MTLBuffer").len();
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const SIZE: u64 = 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let (library, key) = keyed_metallib();
    // What a process makes after the device's start, the same before and after the reset.
    let make = |guest: &mut Guest| {
        guest.send(&device, block_grant(1, BLOCK, SIZE));
        assert_eq!(
            answered(
                &device,
                guest,
                queue_create(1, 1, BLOCK, BLOCK + 0x2_0000, RING_DATA, 0)
            ),
            RGFX_STATUS_OK
        );
        guest.send(&device, resource_id_chunk(1, 0));
        guest.send(&device, texture_create(obj(1, 2), 1));
        let pinned = RgfxBufferOverHostMemory {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_OVER_HOST_MEMORY, 0, 0),
            obj_id: obj(1, 3),
            gpu_address: RGFX_CONTEXT_VA_BASE + 0x8000,
            region_offset: BLOCK + 0x8_0000,
            length: 0x4000,
            ..RgfxBufferOverHostMemory::default()
        };
        guest.send(&device, pinned.as_bytes().to_vec());
        assert_eq!(
            answered(
                &device,
                guest,
                library_lookup(obj(1, 4), library.len(), key)
            ),
            RGFX_STATUS_NOT_FOUND,
            "a lookup misses on a new device"
        );
        assert_eq!(
            answered(
                &device,
                guest,
                keyed_library_create(obj(1, 4), &library, Some(key))
            ),
            RGFX_STATUS_OK
        );
        guest.send(&device, event_create(obj(2, 1)));
        eventually(|| device.decoder_object_count() == 5);
        assert_eq!(device.decoder_object_count(), 5);
        assert_eq!(device.graphics_queue_count(), 1);
    };
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make(&mut guest);
    let texture = world.live("MTLTexture")[textures_before..].to_vec();
    assert_eq!(texture.len(), 1);

    device.reset();
    eventually(|| device.decoder_object_count() == 0);
    assert_eq!(
        device.decoder_object_count(),
        0,
        "the reset left the guest's objects"
    );
    assert_eq!(device.graphics_queue_count(), 0);
    assert_eq!(world.live("MTLTexture").len(), textures_before);
    assert_eq!(world.live("MTLBuffer").len(), buffers_before);

    // The guest's driver starts again, from its first command.
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    make(&mut guest);
    let again = world.live("MTLTexture")[textures_before..].to_vec();
    assert_eq!(again.len(), 1);
    assert_ne!(again, texture, "a texture of its own");
}

/// Waits, [`PATIENCE`] polls at most, for the decoder to hold `n` objects; whether it came to. A queue's handle is
/// made on its service thread, which may start after the queue's create is answered.
fn holds_objects(device: &GraphicsDevice<FakePlatform>, n: usize) -> bool {
    eventually(|| device.decoder_object_count() == n)
}

/// Waits, [`PATIENCE`] polls at most, for the decoder's reset, on the control thread, to have dropped every object
/// of the guest's.
fn reset_done(device: &GraphicsDevice<FakePlatform>) {
    assert!(
        eventually(|| device.decoder_object_count() == 0),
        "the reset left the guest's objects"
    );
}

/// Zeroes a queue's ring headers, as the guest's bundle does before its `QUEUE_CREATE`.
fn zero_ring_headers(device: &GraphicsDevice<FakePlatform>, rings: [u64; 2]) {
    for ring in rings {
        // SAFETY: the 256 bytes of each ring header lie in the device's region, mapped while the
        // device lives; no queue of the host's takes these rings now.
        unsafe { std::ptr::write_bytes(device.region_base().add(ring as usize), 0, 256) };
    }
}

/// A command buffer of the guest before a reset whose completion the platform refuses on its own
/// thread fails no context of the rebooted guest, whether it completes before the reset or after
/// it: the kext numbers its contexts from 1 again, and the rebooted guest's context 1 makes its
/// queue
#[test]
fn a_refused_completion_across_a_reset_fails_no_context_of_the_rebooted_guest() {
    const S: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const C: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const DATA: u32 = 0x1_0000;
    for after in [false, true] {
        let raised = Arc::new(AtomicU32::new(0));
        let (device, platform) = headless_on(&raised);
        device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        let mut guest = Guest::new(&device);
        assert_eq!(
            create_queue(&device, &mut guest, 1, 1, (S, C), DATA, 0),
            RGFX_STATUS_OK
        );
        let mut ring = QueueRing::new(&device, S, C, u64::from(DATA));
        ring.send(&device, command_buffer(obj(1, 1), 100));
        let cb = committed(&platform, 1)[0];
        let refuse = || {
            assert!(platform.world().complete_dying_read(
                cb,
                "a failure none of Metal's",
                CompleteOn::Caller
            ));
        };
        if !after {
            refuse();
        }
        // The guest reboots; the host drops what it made, then the buffer may finish.
        device.reset();
        reset_done(&device);
        if after {
            refuse();
        }

        // The rebooted guest's driver starts, and its first process (context 1) makes its queue.
        device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        let mut guest = Guest::new(&device);
        zero_ring_headers(&device, [S, C]);
        assert_eq!(
            create_queue(&device, &mut guest, 1, 1, (S, C), DATA, 0),
            RGFX_STATUS_OK,
            "completed after the reset: {after}"
        );
    }
}

/// A command buffer of the guest before a reset counts for nothing in the rebooted guest's
/// presents, whether it completes before the reset or after it: the rebooted guest's queue takes
/// the same id, its seqnos from the start, so a present whose writer is that queue's buffer 5,
/// published and not yet run, waits for it, though the buffer before the reset was at seqno 9
#[test]
fn a_completion_across_a_reset_shows_no_present_of_the_rebooted_guest_early() {
    for after in [false, true] {
        let raised = Arc::new(AtomicU32::new(0));
        let (device, platform) = headless_on(&raised);
        let (_guest, mut ring) = surface_and_queue(&device);
        ring.send(&device, command_buffer_at(obj(1, 1), 100, 9));
        let cb = committed(&platform, 1)[0];
        let world = platform.world();
        let complete = || {
            assert!(world.complete(cb, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller))
        };
        if !after {
            complete();
        }
        device.reset();
        reset_done(&device);
        if after {
            complete();
        }

        // The rebooted guest: the same process numbering, the same queue id, its own seqnos.
        zero_ring_headers(&device, [SUBMIT, COMPLETE]);
        let (mut guest, mut ring) = surface_and_queue(&device);
        ring.publish(command_buffer_at(obj(1, 1), 200, 5));
        write_writers(&device, BLOCK + WRITERS, &[(obj(1, 1), 5)]);
        guest.send(&device, present_surface(0x77));
        presents_waiting(&device, 1);
        assert!(
            quiet(&guest),
            "completed after the reset: {after}: answered"
        );
        assert_eq!(
            device.control.presents.waiting(),
            1,
            "completed after the reset: {after}: shown before its writer ran"
        );
        assert_eq!(shown_width(&device), None);

        // The new queue's destroy releases the present once its writer has begun, too.
        device.mmio_write(RGFX_REG_DOORBELL.into(), SUBMIT as u32);
        committed(&platform, 1);
        let present = guest.seqno;
        destroy_writer(&device, &mut guest, present);
        world.complete_all(CompleteOn::Caller);
    }
}

/// A reset returns only once the guest's command buffers committed to the GPU before it have
/// completed and run their completed handlers (`Host::reset_settles`): a buffer in flight writes
/// the guest's memory until it completes, as the GPU's DMA does, and a GPU's reset stops its DMA
/// before the reset is done, so none of it writes the rebooted guest's memory
#[test]
fn a_reset_returns_once_the_guest_s_command_buffers_before_it_have_completed() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let world = platform.world();
    world.hold_settles();
    let (_guest, mut ring) = surface_and_queue(&device);
    ring.send(&device, command_buffer_at(obj(1, 1), 100, 9));
    let cb = committed(&platform, 1)[0];

    // The guest reboots while its buffer is on the GPU.
    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let returned = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let says = Arc::clone(&returned);
    let reset = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || {
            resetter.reset();
            says.store(true, Ordering::SeqCst);
        })
        .unwrap();
    assert!(
        eventually(|| world.settles_asked() == 1 || returned.load(Ordering::SeqCst)),
        "the reset neither returned nor waited for the GPU"
    );
    assert!(
        !returned.load(Ordering::SeqCst),
        "the reset returned with the guest's command buffer on the GPU"
    );
    assert!(world.complete(cb, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller));
    reset.join().unwrap();
    assert!(returned.load(Ordering::SeqCst));
    reset_done(&device);
}

/// Advances the world's clock by `d`; where that passes the deadline of the wait the devices'
/// settle is in, waits until the settle took it up: it waits again, or `reset` ended.
fn advance_taken_up<T>(
    world: &reims_vgpu_vulkan::core::testkit::objects::World,
    d: Duration,
    reset: &std::thread::JoinHandle<T>,
) {
    use reims_vgpu_vulkan::core::platform::os::Clock as _;
    let (waits, until) = world.settle_waits();
    world.clock.advance(d);
    if until.is_some_and(|until| world.clock.now_mono() >= until) {
        assert!(
            eventually(|| world.settle_waits().0 > waits || reset.is_finished()),
            "the reset's settle did not take up the clock"
        );
    }
}

/// Completes the command buffer `cb`, then waits until the devices' settle took that up: it
/// waits again, or `reset` ended.
fn complete_taken_up<T>(
    world: &reims_vgpu_vulkan::core::testkit::objects::World,
    cb: ObjId,
    reset: &std::thread::JoinHandle<T>,
) {
    let (waits, _) = world.settle_waits();
    assert!(world.complete(cb, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller));
    assert!(
        eventually(|| world.settle_waits().0 > waits || reset.is_finished()),
        "the reset's settle did not take up the completion"
    );
}

/// A reset whose GPU work from before it has not completed [`RESET_SETTLE_BOUND`] on ends the
/// process there, at the device's reset: the GPU is one no driver recovered, since the drivers
/// end hung work well within the bound as a lost device, whose command buffers the platform then
/// completes, failed. Before the bound it waits
#[test]
fn a_reset_whose_gpu_work_runs_past_the_bound_ends_the_process() {
    use reims_vgpu_vulkan::core::raise::death::{DeathKind, DeathSite};
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let world = platform.world();
    world.hold_settles();
    let (_guest, mut ring) = surface_and_queue(&device);
    ring.send(&device, command_buffer_at(obj(1, 1), 100, 9));
    committed(&platform, 1);

    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let reset = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || catch_death(|| resetter.reset()))
        .unwrap();
    assert!(
        eventually(|| world.settles_asked() == 1),
        "the reset did not wait for the GPU"
    );
    advance_taken_up(world, RESET_SETTLE_BOUND - Duration::from_millis(1), &reset);
    assert!(!reset.is_finished(), "the reset ended before the bound");
    world.clock.advance(Duration::from_millis(1));
    assert_eq!(
        reset.join().unwrap(),
        Err(DeathSite {
            kind: DeathKind::Abort,
            file: "the device's reset",
            line: 0
        })
    );
    world.complete_all(CompleteOn::Caller);
}

/// The tests' VideoToolbox sessions as the reset's settle reads them (`GraphicsControl`'s
/// `sessions_left`): one whose message in hand ends once `ended` is set, each read waiting the
/// time it is given, as `paravirt::Host::sessions_left` does. The reads it took are counted.
fn session_in_hand(
    device: &GraphicsDevice<FakePlatform>,
) -> (Arc<std::sync::atomic::AtomicBool>, Arc<AtomicU32>) {
    let ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reads = Arc::new(AtomicU32::new(0));
    let (says, counts) = (Arc::clone(&ended), Arc::clone(&reads));
    let left: SessionsLeft = Arc::new(move |within: Duration| {
        counts.fetch_add(1, Ordering::SeqCst);
        if says.load(Ordering::SeqCst) {
            return 0;
        }
        std::thread::sleep(within);
        usize::from(!says.load(Ordering::SeqCst))
    });
    *device.control.sessions_left.lock() = Some(left);
    (ended, reads)
}

/// A reset returns only once the VideoToolbox sessions it ended have ended their messages in
/// hand (`paravirt::Host::sessions_left`): such a message may be a decode writing a surface the
/// guest lent, whose pages may be the rebooted guest's once the reset returns
#[test]
fn a_reset_returns_once_the_videotoolbox_sessions_messages_in_hand_have_ended() {
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (ended, reads) = session_in_hand(&device);
    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let reset = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || catch_death(|| resetter.reset()))
        .unwrap();
    // A second read: the first answered a session left, and the reset went on waiting.
    assert!(
        eventually(|| reads.load(Ordering::SeqCst) >= 2 || reset.is_finished()),
        "the reset did not wait for the sessions"
    );
    assert!(
        !reset.is_finished(),
        "the reset ended with a session's message in hand"
    );
    ended.store(true, Ordering::SeqCst);
    assert_eq!(reset.join().unwrap(), Ok(()));
    reset_done(&device);
}

/// A reset whose VideoToolbox session has not ended its message in hand [`RESET_SETTLE_BOUND`] on
/// ends the process there, at the device's reset, as one whose GPU work runs past it does: the
/// write that message may still make, a hardware decoder's or the GPU's copy into a surface the
/// guest lent, is not taken back once begun, and the rebooted guest may use those pages. Before
/// the bound it waits
#[test]
fn a_reset_whose_videotoolbox_session_outlives_the_bound_ends_the_process() {
    use reims_vgpu_vulkan::core::raise::death::{DeathKind, DeathSite};
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let world = platform.world();
    let (ended, reads) = session_in_hand(&device);
    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let reset = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || catch_death(|| resetter.reset()))
        .unwrap();
    assert!(
        eventually(|| reads.load(Ordering::SeqCst) > 0),
        "the reset did not wait for the sessions"
    );
    world
        .clock
        .advance(RESET_SETTLE_BOUND - Duration::from_millis(1));
    // Two reads begun since: the second follows the first's answer read against the time left
    // after the advance, and the reset went on waiting.
    let read = reads.load(Ordering::SeqCst);
    assert!(
        eventually(|| reads.load(Ordering::SeqCst) >= read + 2 || reset.is_finished()),
        "the reset did not read the sessions again"
    );
    assert!(!reset.is_finished(), "the reset ended before the bound");
    world.clock.advance(Duration::from_millis(1));
    assert_eq!(
        reset.join().unwrap(),
        Err(DeathSite {
            kind: DeathKind::Abort,
            file: "the device's reset",
            line: 0
        })
    );
    ended.store(true, Ordering::SeqCst);
}

/// What [`resetting_with_buffers_on_the_gpu`] leaves: the device, its platform, the guest's
/// command buffers on the GPU and the reset's thread.
struct ResettingOnGpu {
    device: Arc<GraphicsDevice<FakePlatform>>,
    platform: Arc<FakePlatform>,
    cbs: Vec<ObjId>,
    reset: std::thread::JoinHandle<Result<(), reims_vgpu_vulkan::core::raise::death::DeathSite>>,
}

/// The device of a reset whose settle waits for the GPU: `n` command buffers of the guest's
/// committed, and the device reset on a thread of its own, as the host's, once its settle waits.
fn resetting_with_buffers_on_the_gpu(n: u64) -> ResettingOnGpu {
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let world = platform.world();
    world.hold_settles();
    let (_guest, mut ring) = surface_and_queue(&device);
    for i in 0..n {
        ring.send(&device, command_buffer_at(obj(1, 1), 100 + i, 9 + i));
    }
    let cbs = committed(&platform, n as usize);
    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let reset = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || catch_death(|| resetter.reset()))
        .unwrap();
    assert!(
        eventually(|| world.settles_asked() == 1),
        "the reset did not wait for the GPU"
    );
    ResettingOnGpu {
        device,
        platform,
        cbs,
        reset,
    }
}

/// A reset waits on for its GPU work from before it while that work completes, each command
/// buffer within [`RESET_SETTLE_BOUND`] of the one before, past the bound in all: the GPU is
/// running it, not stuck. [`RESET_NOTICE`] on, it says on stderr once that it waits and for how
/// many command buffers, and once they completed, that it waited them out
#[test]
fn a_reset_waits_on_while_its_gpu_work_completes() {
    let ResettingOnGpu {
        device,
        platform,
        cbs,
        reset,
    } = resetting_with_buffers_on_the_gpu(3);
    let world = platform.world();
    let step = Duration::from_secs(20);
    let said = || device.control.reset_said.lock().clone();
    let note = reims_vgpu_window::title_note;
    assert!(said().is_empty(), "the reset said it waits before it did");
    for (i, &cb) in cbs.iter().enumerate() {
        advance_taken_up(world, step, &reset);
        assert!(
            !reset.is_finished(),
            "the reset ended {} s on, with its GPU work completing",
            step.as_secs() * (i as u64 + 1)
        );
        assert!(note().contains("waiting for the GPU"), "{}", note());
        complete_taken_up(world, cb, &reset);
    }
    assert_eq!(reset.join().unwrap(), Ok(()));
    assert_eq!(note(), "", "the reset waited it out");
    let said = said();
    assert_eq!(said.len(), 2, "{said:?}");
    assert_eq!(
        said[0],
        format!("{RESET_WAITING}for the GPU work committed before it, 3 command buffers, 2 s on\n")
    );
    assert!(said[1].starts_with(RESET_WAITED), "{said:?}");
    reset_done(&device);
}

/// A reset returns only once the surfaces' copies whose GPU work it waited for have ended on the
/// host's CPU too, which moves their bytes into the guest's memory: a job of theirs that runs as
/// the reset settles holds the reset up until it ends
#[test]
#[allow(clippy::disallowed_methods)] // test scaffolding: a thread that waits
fn a_reset_waits_for_a_surface_s_copy_the_cpu_moves() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let lands_out = device.control.decoder().caches().lands_out();
    let (began, begun) = std::sync::mpsc::channel();
    let (end, ended) = std::sync::mpsc::channel::<()>();
    lands_out.submit_waitless(
        0,
        Box::new(move || {
            began.send(()).unwrap();
            let _ = ended.recv();
        }),
    );
    begun.recv().unwrap();
    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let reset = std::thread::spawn(move || resetter.reset());
    std::thread::sleep(Duration::from_millis(100));
    assert!(!reset.is_finished(), "the reset did not wait for the copy");
    end.send(()).unwrap();
    reset.join().unwrap();
}

/// A reset whose GPU work from before it completes, each command buffer within
/// [`RESET_SETTLE_BOUND`] of the one before, but runs past [`RESET_SETTLE_MOST`] in all ends the
/// process there, at the device's reset, as one that completes none of it for the bound does
#[test]
fn a_reset_whose_gpu_work_completes_past_the_most_ends_the_process() {
    use reims_vgpu_vulkan::core::raise::death::{DeathKind, DeathSite};

    let step = RESET_SETTLE_BOUND - Duration::from_secs(1);
    let steps = RESET_SETTLE_MOST.as_secs().div_ceil(step.as_secs());
    let ResettingOnGpu {
        device,
        platform,
        cbs,
        reset,
    } = resetting_with_buffers_on_the_gpu(steps + 1);
    let world = platform.world();
    for &cb in &cbs[..steps as usize - 1] {
        advance_taken_up(world, step, &reset);
        complete_taken_up(world, cb, &reset);
    }
    assert!(
        !reset.is_finished(),
        "the reset ended before the most it waits, with its GPU work completing"
    );
    world.clock.advance(step);
    assert_eq!(
        reset.join().unwrap(),
        Err(DeathSite {
            kind: DeathKind::Abort,
            file: "the device's reset",
            line: 0
        })
    );
    world.complete_all(CompleteOn::Caller);
    drop(device);
}

/// A reset whose settle has not taken the decoder's locks it takes [`RESET_SETTLE_BOUND`] on, on
/// the platform's clock, ends the process there, as one whose GPU work runs past the bound does:
/// the bound holds the whole of the settle's wait, the locks among it. Before the bound it waits
#[test]
fn a_reset_whose_settle_waits_past_the_bound_for_a_lock_ends_the_process() {
    use reims_vgpu_vulkan::core::raise::death::{DeathKind, DeathSite};
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;

    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    let world = platform.world();
    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    device.control.decoders.with_contexts_held(|| {
        let reset = std::thread::Builder::new()
            .name("host".into())
            .spawn(move || catch_death(|| resetter.reset()))
            .unwrap();
        assert!(
            eventually(|| device.control.settles_begun.load(Ordering::SeqCst) == 1),
            "the reset did not settle"
        );
        world
            .clock
            .advance(RESET_SETTLE_BOUND - Duration::from_millis(1));
        std::thread::sleep(Duration::from_millis(100));
        assert!(!reset.is_finished(), "the reset ended before the bound");
        world.clock.advance(Duration::from_millis(1));
        assert_eq!(
            reset.join().unwrap(),
            Err(DeathSite {
                kind: DeathKind::Abort,
                file: "the device's reset",
                line: 0
            })
        );
    });
    assert_eq!(
        world.settles_asked(),
        0,
        "the GPU's settle came past the bound"
    );
}

/// A reset whose control thread is held, as a ring-0 message waiting for the host's lock around
/// the reset (QEMU's BQL) holds it, still returns once the GPU work committed before it has run,
/// where a buffer of one process waits on the GPU, on another process's queue's surface timeline,
/// for that queue's buffer published and not taken: the reset ends that queue's ring, so the
/// buffer is never taken, and the settle sets the timeline on the CPU to the value waited for
/// (`surface_order`, "Nor across the device's reset"), not waiting for the control thread's
/// reset, which signals it only once it runs
#[test]
fn a_reset_with_its_control_thread_held_releases_a_wait_for_a_buffer_never_taken() {
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SURFACE_ORDER,
        RgfxSurfaceOrderWait,
    };
    use reims_vgpu_vulkan::core::testkit::capture::catch_death;

    const WAIT: &str = "encodeWaitForEvent:value:";
    let at = |mut message: Vec<u8>, seqno: u64| {
        message[8..16].copy_from_slice(&seqno.to_le_bytes());
        message
    };
    let blit: [(u16, &[u8]); 2] = [
        (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
        (RGFX_OP_ENCODER_END, &[]),
    ];
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform, mut guest, [mut writer, _, mut reader]) = two_processes(&raised);
    let world = platform.world();
    world.hold_settles();

    // Process 2's reader names process 1's writer queue at seqno 1, which the writer's ring has
    // not published as the reader's begin looks, so the begin waits for nothing; it is held at
    // its command buffer's make, after that look.
    let begin = HeldCall::new();
    (platform.faults()).at(
        "MTLCommandQueue",
        "commandBuffer",
        0,
        Fault::Hold(begin.clone()),
    );
    let wait = RgfxSurfaceOrderWait {
        queue_obj_id: obj(1, 1),
        seqno: 1,
    };
    let mut ops: Vec<(u16, &[u8])> = vec![(RGFX_OP_SURFACE_ORDER, wait.as_bytes())];
    ops.extend(blit);
    let mark = platform.call_log().mark();
    reader.send(&device, at(command_buffer_of(obj(2, 1), 200, &ops), 1));
    assert!(
        begin.reached(Duration::from_secs(60)),
        "the reader's begin did not make its command buffer"
    );
    // The writer's buffer at seqno 1, published with the writer's ring asleep and no doorbell
    // rung: the host never takes it.
    assert!(
        eventually(|| writer.consumer_idle() == RGFX_CONSUMER_ASLEEP),
        "the writer's ring did not sleep"
    );
    writer.publish(at(command_buffer_of(obj(1, 1), 100, &blit), 1));
    begin.open();
    let cb = committed(&platform, 1)[0];
    let waits: Vec<(Option<ObjId>, Option<u64>)> = (platform.call_log().since(mark).iter())
        .filter(|c| c.sel == WAIT)
        .map(|c| (c.args[0].as_obj(), c.args[1].as_u64()))
        .collect();
    let &[(Some(timeline), Some(1))] = waits.as_slice() else {
        panic!("the reader does not wait on the GPU for the writer's seqno 1: {waits:?}");
    };
    assert_eq!(device.control.decoder().surface_order_counts().ahead, 1);

    // A ring-0 message of process 1's, held in its platform call: the control thread tells the
    // host of the reset only once it returns.
    let held = HeldCall::new();
    (platform.faults()).at(
        "MTLDevice",
        "newSamplerStateWithDescriptor:",
        0,
        Fault::Hold(held.clone()),
    );
    guest.send(&device, sampler_create(obj(1, 5)));
    assert!(
        held.reached(Duration::from_secs(60)),
        "the sampler's create was not held"
    );

    let device = Arc::new(device);
    let resetter = Arc::clone(&device);
    let mark = platform.call_log().mark();
    let reset = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || catch_death(|| resetter.reset()))
        .unwrap();
    // The GPU: the reader's buffer runs once the writer's timeline reaches the value it waits for.
    let set = || {
        (platform.call_log().since(mark).iter()).any(|c| {
            c.obj == timeline
                && c.sel == "setSignaledValue:"
                && c.args[0].as_u64().is_some_and(|value| value >= 1)
        })
    };
    let released = eventually(set);
    if released {
        assert!(world.complete(cb, CommandBufferStatus::COMPLETED, None, CompleteOn::Caller));
    } else {
        world.clock.advance(RESET_SETTLE_BOUND);
    }
    assert_eq!(
        reset.join().unwrap(),
        Ok(()),
        "the reset's settle waited past its bound for a buffer that waits on a timeline only its \
         control thread's reset signals"
    );
    assert!(released, "the settle did not set the writer's timeline");
    let counts = device.control.decoder().surface_order_counts();
    assert_eq!(counts.reset_released, 1, "{counts:?}");
    held.open();
    reset_done(&device);
}

/// A library create taken before a reset whose make finishes after it leaves nothing the
/// rebooted guest meets: no object, and a lookup of its key misses, as on a new device
#[test]
fn a_library_made_across_a_reset_is_not_in_the_new_device_s_cache() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let (bytes, key) = keyed_metallib();
    guest.send(&device, event_create(obj(1, 5)));
    device.control.pool.hold();
    guest.send(&device, keyed_library_create(obj(1, 10), &bytes, Some(key)));
    // Its context's order: once a lookup of its context's is answered, the create is on the
    // compile pool, held.
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(device.decoder_object_count(), 1);

    device.reset();
    reset_done(&device);
    device.control.pool.release();
    eventually(|| library_makes(&platform) == 1);
    assert_eq!(library_makes(&platform), 1, "the held make never ran");
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        device.decoder_object_count(),
        0,
        "the make stored its object"
    );

    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(
        answered(
            &device,
            &mut guest,
            library_lookup(obj(1, 10), bytes.len(), key)
        ),
        RGFX_STATUS_NOT_FOUND,
        "the rebooted guest's lookup hits a library made for the guest before"
    );
}

/// Indirect command buffers through the rings: the device offers them, a create on ring 0 is
/// answered with the platform's `gpuResourceID`, and a command buffer posted after an `ICB_WRITE`
/// executes the commands it wrote: the write's setters reach the platform's buffer before the
/// buffer's execute, and the buffer completes.
#[test]
fn an_icb_is_made_written_and_executed_through_the_rings() {
    icb_through_the_rings(false);
}

/// As [`an_icb_is_made_written_and_executed_through_the_rings`], the guest taking slots: the
/// device offers them, and a command buffer posted after an `ICB_SLOTS` executes the commands
/// its slots, in a block of the process's, hold.
#[test]
fn an_icb_is_written_through_slots_and_executed_through_the_rings() {
    icb_through_the_rings(true);
}

/// A command buffer that executes a range of an indirect command buffer holding a command whose
/// encode named a buffer the platform refused for want of memory fails with Metal's out-of-memory
/// error, as one that names the buffer itself does (`decode::refused`): the command is dropped
/// and the execute runs. One whose range holds no such command completes.
#[test]
fn an_execute_over_a_command_naming_a_refused_buffer_fails_its_buffer() {
    use reims_vgpu_graphics::icb::{
        RGFX_ICB_OP_DISPATCH_THREADGROUPS, RGFX_ICB_OP_KERNEL_BUFFER, RgfxIcbBuffer,
        RgfxIcbDispatch, RgfxIcbRecord,
    };
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER, RgfxComputeOpExecuteCommandsInBuffer,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END, RgfxComputePassDesc,
    };
    use reims_vgpu_vulkan::core::testkit::Step;
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_LO.into(),
        RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let rings = (SUBMIT_OFF, COMPLETE_OFF);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, rings, RING_DATA, 0),
        RGFX_STATUS_OK
    );
    handle_made(&device, SUBMIT_OFF);
    let (refused, icb) = (obj(1, 2), obj(1, 50));
    (platform.faults()).at(
        "MTLDevice",
        "newBufferWithDescriptor:",
        0,
        Fault::OutOfMemory,
    );
    guest.send(&device, buffer_create(refused));
    // Made as the script answers, as in `icb_through_the_rings`.
    platform.script().push(
        "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
        Step::value(()),
    );
    platform
        .script()
        .always("indirectComputeCommandAtIndex:", Step::value(()));
    guest.send(
        &device,
        RgfxIcbCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_ICB_CREATE, 0, 0),
            obj_id: icb,
            max_command_count: 4,
            command_types: 0x20,
            max_kernel_buffer_bind_count: 1,
            ..RgfxIcbCreate::default()
        }
        .as_bytes()
        .to_vec(),
    );
    let state = RgfxIcbState::read_from_bytes(&next_event(&mut guest, RGFX_EVT_ICB_STATE)).unwrap();
    assert_eq!(state.status, RGFX_STATUS_OK);
    // The CPU's encodes of command 1: its kernel buffer, the refused one, then its dispatch.
    let record = |op: u16, body: &[u8]| {
        let mut r = RgfxIcbRecord {
            op,
            size: (8 + body.len()) as u16,
            command_index: 1,
        }
        .as_bytes()
        .to_vec();
        r.extend_from_slice(body);
        r
    };
    let mut write = RgfxIcbWrite {
        header: RgfxMsgHeader::of(RGFX_CMD_ICB_WRITE, 0, 0),
        obj_id: icb,
    }
    .as_bytes()
    .to_vec();
    let kernel_buffer = RgfxIcbBuffer {
        obj_id: refused,
        offset: 0,
        index: 0,
        reserved_14: 0,
    };
    write.extend(record(RGFX_ICB_OP_KERNEL_BUFFER, kernel_buffer.as_bytes()));
    let dispatch = RgfxIcbDispatch {
        grid: [1, 1, 1],
        threadgroup: [32, 1, 1],
    };
    write.extend(record(
        RGFX_ICB_OP_DISPATCH_THREADGROUPS,
        dispatch.as_bytes(),
    ));
    guest.send(&device, write);
    carried_out_of(&device, &mut guest, 1);
    assert_eq!(device.decoder_refused_ids(), [refused]);

    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    for (cb, location, length) in [(100, 0, 4), (101, 2, 2)] {
        let execute = RgfxComputeOpExecuteCommandsInBuffer {
            indirect_command_buffer_obj_id: icb,
            location,
            length,
        };
        let ops = [
            op_of(
                RGFX_OP_ENCODER_BEGIN_COMPUTE,
                RgfxComputePassDesc::default().as_bytes(),
            ),
            op_of(
                RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER,
                execute.as_bytes(),
            ),
            op_of(RGFX_OP_ENCODER_END, &[]),
        ];
        let ops: Vec<(u16, &[u8])> = ops.iter().map(|(tag, body)| (*tag, &body[..])).collect();
        ring.send(&device, command_buffer_of(obj(1, 1), cb, &ops));
    }
    committed(&platform, 2);
    platform.world().complete_all(CompleteOn::Caller);
    for (cb, status, code) in [(100, RGFX_CB_INTERNAL, 8), (101, RGFX_CB_OK, 0)] {
        let done = ring.event().expect("the buffer's completion");
        let done = RgfxCbComplete::read_from_bytes(&done).unwrap();
        assert_eq!(
            (done.cb_obj_id, done.status, done.error_code),
            (cb, status, code)
        );
    }
    assert!(!ring.has_event());
    assert_eq!(
        (platform.call_log()).count("executeCommandsInBuffer:withRange:"),
        2,
        "the executes run"
    );
}

/// An indirect command buffer made, its command 1 written by the CPU (as slots where `slots`, as
/// records else), and executed by a command buffer posted after.
fn icb_through_the_rings(slots: bool) {
    use reims_vgpu_graphics::icb::{
        RGFX_ICB_OP_DISPATCH_THREADGROUPS, RGFX_ICB_OP_KERNEL_BUFFER, RGFX_ICB_SLOT_ACTION,
        RGFX_ICB_SLOT_BUFFER_0, RgfxIcbBuffer, RgfxIcbComputeSlot, RgfxIcbDispatch, RgfxIcbRecord,
        RgfxIcbSlotBuffer,
    };
    use reims_vgpu_graphics::ops::compute::{
        RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER, RgfxComputeOpExecuteCommandsInBuffer,
    };
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_COMPUTE, RGFX_OP_ENCODER_END, RgfxComputePassDesc, RgfxOpHeader,
    };
    use reims_vgpu_vulkan::core::testkit::Step;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    assert_ne!(
        device.mmio_read(RGFX_REG_FEATURES_LO.into()) & RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS,
        0,
        "the host offers indirect command buffers"
    );
    assert_ne!(
        device.mmio_read(RGFX_REG_FEATURES_LO.into()) & RGFX_FEATURE_ICB_SLOTS,
        0,
        "the host offers slots"
    );
    let taken = if slots {
        RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS | RGFX_FEATURE_ICB_SLOTS
    } else {
        RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS
    };
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), taken);
    assert_eq!(
        device.mmio_read(RGFX_REG_DRIVER_FEATURES_LO.into()) & taken,
        taken,
        "the guest may take them"
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);

    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const RING_DATA: u32 = 0x1_0000;
    let context = 3;
    let queue = obj(context, 1);
    let mut guest = Guest::new(&device);
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            0
        ),
        RGFX_STATUS_OK
    );
    let buffer = obj(context, 2);
    guest.send(
        &device,
        RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, 0, 0),
            obj_id: buffer,
            length: 4096,
            ..RgfxBufferCreate::default()
        }
        .as_bytes()
        .to_vec(),
    );
    let icb = obj(context, 50);
    // A buffer of dispatches, which the Vulkan platform refuses: made as the script answers, so
    // the rings' handling of what follows stays covered.
    platform.script().push(
        "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
        Step::value(()),
    );
    // The CPU's takes of its commands, which the Vulkan platform answers nil: carried out as the
    // script answers.
    platform
        .script()
        .always("indirectComputeCommandAtIndex:", Step::value(()));
    guest.send(
        &device,
        RgfxIcbCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_ICB_CREATE, 0, 0),
            obj_id: icb,
            max_command_count: 4,
            command_types: 0x20,
            max_kernel_buffer_bind_count: 1,
            ..RgfxIcbCreate::default()
        }
        .as_bytes()
        .to_vec(),
    );
    let bytes = next_event(&mut guest, RGFX_EVT_ICB_STATE);
    let state = RgfxIcbState::read_from_bytes(&bytes).unwrap();
    assert_eq!(
        (state.header.seqno, state.status),
        (guest.seqno, RGFX_STATUS_OK)
    );
    assert_ne!(state.gpu_resource_id, 0);

    // The CPU's encodes of command 1: its kernel buffer, then its dispatch.
    let record = |op: u16, body: &[u8]| {
        let mut r = RgfxIcbRecord {
            op,
            size: (8 + body.len()) as u16,
            command_index: 1,
        }
        .as_bytes()
        .to_vec();
        r.extend_from_slice(body);
        r
    };
    let mut write = RgfxIcbWrite {
        header: RgfxMsgHeader::of(RGFX_CMD_ICB_WRITE, 0, 0),
        obj_id: icb,
    }
    .as_bytes()
    .to_vec();
    write.extend(record(
        RGFX_ICB_OP_KERNEL_BUFFER,
        RgfxIcbBuffer {
            obj_id: buffer,
            offset: 64,
            index: 0,
            reserved_14: 0,
        }
        .as_bytes(),
    ));
    write.extend(record(
        RGFX_ICB_OP_DISPATCH_THREADGROUPS,
        RgfxIcbDispatch {
            grid: [1, 1, 1],
            threadgroup: [32, 1, 1],
        }
        .as_bytes(),
    ));
    // Command 1's slot, in a block of the process's: its kernel buffer, then its dispatch.
    const SLOTS: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x20_0000;
    const STRIDE: u64 = 88 + 24;
    if slots {
        guest.send(&device, block_grant(context, SLOTS, 0x1000));
        let mut slot = RgfxIcbComputeSlot {
            mask: RGFX_ICB_SLOT_BUFFER_0 | RGFX_ICB_SLOT_ACTION,
            op: RGFX_ICB_OP_DISPATCH_THREADGROUPS,
            dispatch: RgfxIcbDispatch {
                grid: [1, 1, 1],
                threadgroup: [32, 1, 1],
            },
            ..RgfxIcbComputeSlot::default()
        }
        .as_bytes()
        .to_vec();
        slot.extend_from_slice(
            RgfxIcbSlotBuffer {
                obj_id: buffer,
                offset: 64,
                stride: 0,
            }
            .as_bytes(),
        );
        // SAFETY: as `Guest`'s helpers: the block lies in the region, granted to the process.
        unsafe { guest.write((SLOTS + STRIDE) as usize, &slot) };
        let mut message = RgfxIcbSlots {
            header: RgfxMsgHeader::of(RGFX_CMD_ICB_SLOTS, 0, 0),
            obj_id: icb,
            run_count: 1,
            reserved_1c: 0,
        }
        .as_bytes()
        .to_vec();
        message.extend_from_slice(
            RgfxIcbSlotRun {
                icb_obj_id: icb,
                region_offset: SLOTS,
                first_command: 0,
                command_count: 4,
                slot_bytes: STRIDE as u32,
                kind: RGFX_ICB_SLOTS_COMPUTE,
                bindings_a: 1,
                bindings_b: 0,
            }
            .as_bytes(),
        );
        guest.send(&device, message);
    } else {
        guest.send(&device, write);
    }

    // A command buffer that executes commands 0 to 3, posted after the write.
    let op = |tag: u16, body: &[u8]| {
        let mut bytes = RgfxOpHeader {
            tag,
            flags: 0,
            len: (8 + body.len()) as u32,
        }
        .as_bytes()
        .to_vec();
        bytes.extend_from_slice(body);
        bytes
    };
    let mut ops = op(
        RGFX_OP_ENCODER_BEGIN_COMPUTE,
        RgfxComputePassDesc::default().as_bytes(),
    );
    ops.extend(op(
        RGFX_OP_COMPUTE_EXECUTE_COMMANDS_IN_BUFFER,
        RgfxComputeOpExecuteCommandsInBuffer {
            indirect_command_buffer_obj_id: icb,
            location: 0,
            length: 4,
        }
        .as_bytes(),
    ));
    ops.extend(op(RGFX_OP_ENCODER_END, &[]));
    let mut cb = RgfxCommandBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_COMMAND_BUFFER, 0, 0),
        queue_obj_id: queue,
        cb_obj_id: 100,
        op_bytes: ops.len() as u64,
    }
    .as_bytes()
    .to_vec();
    cb.extend(ops);
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    ring.arm();
    ring.send(&device, cb);
    assert!(
        complete_until_event(&platform, &mut ring),
        "the buffer never completed"
    );
    let done = RgfxCbComplete::read_from_bytes(&ring.event().unwrap()).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));

    let sels = platform.call_log().sels_since(0);
    let at = |sel: &str| {
        sels.iter()
            .position(|s| *s == sel)
            .unwrap_or_else(|| panic!("no {sel} in {sels:?}"))
    };
    assert!(at("setKernelBuffer:offset:atIndex:") < at("executeCommandsInBuffer:withRange:"));
    assert!(
        at("concurrentDispatchThreadgroups:threadsPerThreadgroup:")
            < at("executeCommandsInBuffer:withRange:")
    );
    if slots {
        // SAFETY: as `Guest`'s helpers.
        let mask = unsafe { guest.load_u64((SLOTS + STRIDE) as usize) };
        assert_eq!(mask, 0, "the host took the slot");
    }
}

/// A headless device whose guest took indirect command buffers, ready.
fn icb_device(raised: &Arc<AtomicU32>) -> (GraphicsDevice<FakePlatform>, Arc<FakePlatform>) {
    let (device, platform) = headless_on(raised);
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_LO.into(),
        RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    (device, platform)
}

/// An `ICB_CREATE` of 4 indexed draws, each inheriting its pipeline state and binding one vertex
/// buffer, a buffer the Vulkan platform makes, as indirect command buffer `obj_id`.
fn icb_create(obj_id: u64) -> Vec<u8> {
    RgfxIcbCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_ICB_CREATE, 0, 0),
        obj_id,
        max_command_count: 4,
        command_types: 2, // MTLIndirectCommandTypeDrawIndexed
        flags: RGFX_ICB_INHERIT_PIPELINE_STATE,
        max_vertex_buffer_bind_count: 1,
        ..RgfxIcbCreate::default()
    }
    .as_bytes()
    .to_vec()
}

/// A display command behind an `ICB_CREATE` on ring 0 is answered while the buffer is made, off
/// ring 0's threads, and the create is answered at its seqno after
#[test]
fn a_display_command_behind_a_slow_icb_create_is_answered() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = icb_device(&raised);
    let mut guest = Guest::new(&device);
    device.control.icb_worker.hold();
    guest.send(&device, icb_create(obj(1, 50)));
    let create = guest.seqno;
    guest.send(
        &device,
        RgfxMsgHeader::of(RGFX_CMD_GET_DISPLAYS, 0, 0)
            .as_bytes()
            .to_vec(),
    );
    let displays = next_event(&mut guest, RGFX_EVT_DISPLAYS);
    let (header, _) = RgfxMsgHeader::read_from_prefix(&displays).unwrap();
    assert_eq!(header.seqno, guest.seqno);

    device.control.icb_worker.release();
    let bytes = next_event(&mut guest, RGFX_EVT_ICB_STATE);
    let state = RgfxIcbState::read_from_bytes(&bytes).unwrap();
    assert_eq!((state.header.seqno, state.status), (create, RGFX_STATUS_OK));
    assert_ne!(state.gpu_resource_id, 0);
}

/// An `OBJECT_DESTROY` of an indirect command buffer still being made (the kext's destroy behind
/// a create it stopped waiting for) waits for the create, and its context's messages after it wait
/// with it: the create is answered first, then the context's lookup behind the destroy, and the
/// buffer is not kept
#[test]
fn a_destroy_of_an_icb_being_made_waits_for_its_create() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = icb_device(&raised);
    let mut guest = Guest::new(&device);
    let before = device.decoder_object_count();
    device.control.icb_worker.hold();
    guest.send(&device, icb_create(obj(1, 50)));
    let create = guest.seqno;
    guest.send(&device, object_destroy(obj(1, 50)));
    guest.send(&device, library_lookup(obj(1, 0xfff), 0, [0xee; 32]));
    let lookup = guest.seqno;
    // The worker goes on a while later, from another thread: the context's lookup behind the
    // destroy is not answered before the create.
    let control = Arc::clone(&device.control);
    let opener = std::thread::Builder::new()
        .spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            control.icb_worker.release();
        })
        .unwrap();
    let bytes = next_event(&mut guest, RGFX_EVT_ICB_STATE);
    let state = RgfxIcbState::read_from_bytes(&bytes).unwrap();
    assert_eq!((state.header.seqno, state.status), (create, RGFX_STATUS_OK));
    let bytes = next_event(&mut guest, RGFX_EVT_COMPLETE);
    let (header, _) = RgfxMsgHeader::read_from_prefix(&bytes).unwrap();
    assert_eq!(header.seqno, lookup);
    opener.join().unwrap();
    assert_eq!(device.decoder_object_count(), before);
}

/// An id the kext's destroy of an indirect command buffer still being made names, made again by a
/// later create (a context's number is given again after its close, and its ids start again from
/// its base), names the later object: the ICB is made, then destroyed, then the buffer made under
/// its id, which is kept
#[test]
fn a_create_reusing_a_pending_icb_s_id_after_its_destroy_keeps_its_object() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = icb_device(&raised);
    let mut guest = Guest::new(&device);
    let before = device.decoder_object_count();
    let id = obj(1, 50);
    device.control.icb_worker.hold();
    guest.send(&device, icb_create(id));
    guest.send(&device, object_destroy(id));
    guest.send(
        &device,
        RgfxBufferCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, 0, 0),
            obj_id: id,
            length: 4096,
            ..RgfxBufferCreate::default()
        }
        .as_bytes()
        .to_vec(),
    );
    guest.send(&device, library_lookup(obj(1, 0xfff), 0, [0xee; 32]));
    let control = Arc::clone(&device.control);
    let opener = std::thread::Builder::new()
        .spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            control.icb_worker.release();
        })
        .unwrap();
    next_event(&mut guest, RGFX_EVT_ICB_STATE);
    next_event(&mut guest, RGFX_EVT_COMPLETE);
    opener.join().unwrap();
    let calls = platform.call_log().calls();
    let icb = calls
        .iter()
        .position(|c| c.sel == "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:")
        .expect("the ICB's make");
    let buffer = calls
        .iter()
        .rposition(|c| c.sel.starts_with("newBuffer"))
        .expect("the buffer's make");
    assert!(
        icb < buffer,
        "the buffer was made before the ICB its id named first"
    );
    assert_eq!(
        device.decoder_object_count(),
        before + 1,
        "the destroy removed the later buffer"
    );
}

/// A headless device whose memory map holds `pages` host pages of guest RAM from [`SURFACE_RAM`],
/// which its `SURFACE_PAGES` views map, started; the RAM, and the host's page.
fn surface_device(
    pages: u64,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    u64,
) {
    surface_device_taking(pages, 0)
}

/// [`surface_device`], started by a driver that took `features`, their `DRIVER_FEATURES_HI` half
/// written first, as the kext takes `PAGES_16K` before the rest: a host of 16 KiB pages offers
/// the guest RAM's features only once it is taken.
fn surface_device_taking(
    pages: u64,
    features: u64,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    u64,
) {
    surface_device_importing(pages, features, None)
}

/// [`surface_device_taking`] on a platform that imports each pages block's view as a block it
/// knows through `imports`, where given (metal2vulkan-runtime's, `ApiPlatform::view_imports`).
fn surface_device_importing(
    pages: u64,
    features: u64,
    imports: Option<crate::platform::ViewImports<FakePlatform>>,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    u64,
) {
    surface_device_extended(pages, features, imports, 0)
}

/// [`surface_device_importing`], its driver having taken `ext` of the feature bits 64 to 95
/// (`DRIVER_FEATURES_EXT`) too.
fn surface_device_extended(
    pages: u64,
    features: u64,
    imports: Option<crate::platform::ViewImports<FakePlatform>>,
    ext: u32,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    u64,
) {
    surface_device_taking_ext(pages, features, imports, |_| ext)
}

/// [`surface_device_importing`], its driver writing `take` of the feature bits 64 to 95 that
/// `FEATURES_EXT` offers into `DRIVER_FEATURES_EXT` too, as the kexts do.
fn surface_device_taking_ext(
    pages: u64,
    features: u64,
    imports: Option<crate::platform::ViewImports<FakePlatform>>,
    take: impl FnOnce(u32) -> u32,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    u64,
) {
    surface_device_paced(pages, features, imports, take, None)
}

/// [`surface_device_taking_ext`], its display refreshing at `refresh_mhz` where given, else at
/// 60 Hz ([`GraphicsConfig::headless_refresh_mhz`]): at [`NEVER_MHZ`] it runs no refresh during a
/// test.
fn surface_device_paced(
    pages: u64,
    features: u64,
    imports: Option<crate::platform::ViewImports<FakePlatform>>,
    take: impl FnOnce(u32) -> u32,
    refresh_mhz: Option<u32>,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    u64,
) {
    let platform = Arc::new(FakePlatform::new());
    if let Some(imports) = imports {
        crate::platform::fake_view_imports(&platform, imports);
    }
    let page = platform.vm().page_size();
    let ram =
        reims_vgpu_vulkan::core::testkit::GuestRam::with_range(SURFACE_RAM, pages * page).unwrap();
    platform.fake_vm().adopt(&ram);
    let mut map = crate::MemoryMap::new();
    for r in ram.ranges() {
        // SAFETY: the fake RAM stays mapped while the test, which holds it, runs.
        unsafe {
            map.push(
                r.physical_address,
                r.physical().physical_length,
                r.host().as_ptr(),
            );
        }
    }
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks::default(),
        window: None,
        memory_map: Some(map),
        guest_arch: GuestArch::X86_64,
        headless_refresh_mhz: refresh_mhz,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (features >> 32) as u32);
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), features as u32);
    let offered = device.mmio_read(RGFX_REG_FEATURES_EXT.into());
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), take(offered));
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    (device, platform, ram, page)
}

/// `PAGES_16K` on a host of 16 KiB pages, which a guest there takes to be offered the guest RAM's
/// features (the arm64e kext); nothing on a host of 4 KiB pages. The host is the testkit's.
fn pages_16k_here() -> u64 {
    match reims_vgpu_vulkan::core::testkit::guest_ram::PAGE_SIZE {
        16384 => RGFX_FEATURE_PAGES_16K,
        _ => 0,
    }
}

/// The guest RAM's first byte in [`surface_device`].
const SURFACE_RAM: u64 = 0x10_0000;
/// The surface's block in the surface tests, of [`SURFACE_BLOCK_SIZE`] bytes, its runs in its
/// second half.
const SURFACE_BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
const SURFACE_BLOCK_SIZE: u64 = 0x2000;

/// A `SURFACE_PAGES` of the block at [`SURFACE_BLOCK`] for context 1's surface of `runs`, given
/// as (page, pages) of guest RAM, written into the block's second half here.
fn surface_pages<P: ApiPlatform>(
    device: &GraphicsDevice<P>,
    page: u64,
    runs: &[(u64, u64)],
) -> Vec<u8> {
    let runs: Vec<RgfxPageRun> = runs
        .iter()
        .map(|&(at, n)| RgfxPageRun {
            address: SURFACE_RAM + at * page,
            length: n * page,
        })
        .collect();
    let runs_offset = SURFACE_BLOCK + SURFACE_BLOCK_SIZE / 2;
    // SAFETY: the runs lie in the block, in the device's region, mapped while it lives; nothing of
    // the host's writes them.
    unsafe {
        std::ptr::copy_nonoverlapping(
            runs.as_bytes().as_ptr(),
            device.region_base().add(runs_offset as usize),
            runs.as_bytes().len(),
        );
    }
    RgfxSurfacePages {
        header: RgfxMsgHeader::of(RGFX_CMD_SURFACE_PAGES, 0, 0),
        context: 1,
        run_count: runs.len() as u32,
        block_offset: SURFACE_BLOCK,
        block_size: SURFACE_BLOCK_SIZE,
        runs_offset,
        length: runs.iter().map(|r| r.length).sum(),
    }
    .as_bytes()
    .to_vec()
}

/// `pages`, a `SURFACE_PAGES`, naming its block cached, as every surface's is.
fn named_cached(mut pages: Vec<u8>) -> Vec<u8> {
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_CACHED,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    pages
}

/// A `BUFFER_OVER_SURFACE_PAGES` of `length` bytes over the block at [`SURFACE_BLOCK`].
fn buffer_over_surface_pages(obj_id: u64, length: u64) -> Vec<u8> {
    RgfxBufferOverSurfacePages {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_OVER_SURFACE_PAGES, 0, 0),
        obj_id,
        block_offset: SURFACE_BLOCK,
        block_size: SURFACE_BLOCK_SIZE,
        length,
        options: 0,
        reserved_34: 0,
    }
    .as_bytes()
    .to_vec()
}

/// Waits, [`PATIENCE`] polls at most, for the decoder to hold `n` objects; whether it did.
fn objects_become(device: &GraphicsDevice<FakePlatform>, n: usize) -> bool {
    eventually(|| device.decoder_object_count() == n)
}

/// The `COMPLETE` `bytes` is: its seqno and status.
fn complete_of(bytes: &[u8]) -> (u64, u32) {
    let complete = RgfxComplete::read_from_bytes(bytes).unwrap();
    assert_eq!(complete.header.r#type, RGFX_EVT_COMPLETE);
    (complete.header.seqno, complete.status)
}

/// A `SURFACE_PAGES`' device cache is made off ring 0's threads: while it is being made, ring 0
/// goes on with a message that does not name the block, and holds the messages that do, a
/// `BUFFER_OVER_SURFACE_PAGES` and an `OBJECT_DESTROY` of its buffer posted right after it, and
/// the block's `BLOCK_RELEASE`. Each is then carried out as right after the `SURFACE_PAGES`,
/// whose answer comes first: the buffer is the cache's, the release is answered after it, and
/// the decoder holds what it would have
#[test]
fn a_surface_s_cache_is_made_off_ring_0_and_the_messages_naming_it_wait_for_it() {
    let (device, platform, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let worker = device.control.decoder();
    worker.surface_worker().hold();
    let mark = platform.call_log().mark();

    let pages = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    guest.send(&device, named_cached(pages));
    let pages_seqno = guest.seqno;
    guest.send(&device, event_create(obj(1, 10)));
    assert!(objects_become(&device, 1), "ring 0 went on past it");
    guest.send(&device, buffer_over_surface_pages(obj(1, 11), 3 * page));
    guest.send(&device, object_destroy(obj(1, 11)));
    guest.send(&device, block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let release_seqno = guest.seqno;
    guest.send(&device, event_create(obj(1, 12)));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        device.decoder_object_count(),
        1,
        "the messages naming the block wait for its cache, and their context's behind them"
    );
    let buffers = |sels: &[&str]| sels.iter().filter(|s| s.starts_with("newBuffer")).count();
    assert_eq!(
        buffers(&platform.call_log().sels_since(mark)),
        0,
        "no cache made yet"
    );

    worker.surface_worker().release();
    let first = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(first, (pages_seqno, RGFX_STATUS_OK), "answered first");
    let second = complete_of(&guest.event().expect("the BLOCK_RELEASE's answer"));
    assert_eq!(second, (release_seqno, RGFX_STATUS_OK));
    assert!(objects_become(&device, 2), "both events, the buffer gone");
    worker.flush_surfaces();
    let made = platform.call_log().sels_since(mark);
    assert_eq!(
        buffers(&made),
        1,
        "the cache's alone, which the buffer over the surface is: {made:?}"
    );
    assert!(guest.event_now().is_none(), "nothing else answered");
}

/// A `SURFACE_PAGES` the device's reset comes after, before the worker carries it out, makes no
/// view and is not answered; the reset does not wait for it
#[test]
fn a_reset_drops_a_surface_pages_not_yet_carried_out() {
    let (device, platform, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    let worker = device.control.decoder();
    worker.surface_worker().hold();
    let mark = platform.call_log().mark();
    let pages = surface_pages(&device, page, &[(1, 1)]);
    guest.send(&device, named_cached(pages));
    std::thread::sleep(Duration::from_millis(20));
    device.reset();
    let reset = eventually(|| worker.views_of_surfaces().resets() == 1);
    assert!(reset, "the reset waited for the worker");
    worker.surface_worker().release();
    worker.flush_surfaces();
    assert!(
        platform.call_log().sels_since(mark).is_empty(),
        "no view made"
    );
    assert_eq!(worker.views_of_surfaces().len(), (0, 0));
    assert!(guest.event_now().is_none(), "not answered");
}

/// A `BUFFER_OVER_PAGES` of `length` bytes over the pages block at [`SURFACE_BLOCK`], at no GPU
/// address of the guest's.
fn buffer_over_pages(obj_id: u64, length: u64) -> Vec<u8> {
    RgfxBufferOverPages {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_OVER_PAGES, 0, 0),
        obj_id,
        gpu_address: 0,
        block_offset: SURFACE_BLOCK,
        block_size: SURFACE_BLOCK_SIZE,
        offset: 0,
        length,
        options: 0,
        reserved_44: 0,
    }
    .as_bytes()
    .to_vec()
}

/// Where the driver took `SURFACE_HOLD`, which a host whose GPU shares the CPU's memory offers, a
/// `TEXTURE_FROM_BUFFER` or `LINEAR_TEXTURE_FROM_BUFFER` over a buffer a `BUFFER_OVER_PAGES`
/// made is answered by a `COMPLETE` of `OK` once carried out, counted with its time, as the
/// guest's create waits for it ("Answered creates over pages"); one over any other buffer is not
/// answered, nor is any where the driver did not take the hold
#[test]
fn a_texture_over_a_pages_buffer_is_answered_where_the_driver_took_the_hold() {
    for hold in [true, false] {
        let ext = if hold {
            RGFX_FEATURE_EXT_SURFACE_HOLD
        } else {
            0
        };
        let (offered, taken) = creates_over_pages_after_take(|_| ext, hold);
        assert_ne!(offered & RGFX_FEATURE_EXT_SURFACE_HOLD, 0, "offered");
        assert_eq!(taken, ext, "taken");
    }
}

/// The surface hold is offered where the GPU, which shares the CPU's memory, takes the guest's RAM
/// or the device's region by its address, asked of a page of each: only a make in place over such
/// an import copies bytes out and back, so a guest of a device that takes neither (RADV, of a
/// memfd's pages) waits for no make.
#[test]
fn the_hold_is_offered_where_the_gpu_takes_ram_or_the_region_by_address() {
    for (ram, region) in [(true, true), (true, false), (false, true), (false, false)] {
        // The region is asked of only where the RAM is not taken so.
        let answers = if ram { vec![true] } else { vec![false, region] };
        crate::platform::fake_takes_pointers(&answers);
        let (device, _platform, _ram, _) = surface_device_taking_ext(8, 0, None, |offered| offered);
        let offered = device.mmio_read(RGFX_REG_FEATURES_EXT.into());
        assert_eq!(
            offered & RGFX_FEATURE_EXT_SURFACE_HOLD != 0,
            ram || region,
            "RAM taken {ram}, the region {region}"
        );
        assert_eq!(device.control.decoder().surface_hold_taken(), ram || region);
    }
}

/// Starts a device whose driver writes `take` of what `FEATURES_EXT` offers into
/// `DRIVER_FEATURES_EXT`, as the kexts do, checks that the host took the hold where `hold` says,
/// then makes a `TEXTURE_FROM_BUFFER` and a `LINEAR_TEXTURE_FROM_BUFFER` over a buffer a
/// `BUFFER_OVER_PAGES` made and a `TEXTURE_FROM_BUFFER` over a buffer of the device's own, and
/// checks that the host answered the first two, each `OK` and counted, where it took the hold, and
/// nothing else: `FEATURES_EXT`, and `DRIVER_FEATURES_EXT` as the driver reads it back.
fn creates_over_pages_after_take(take: impl FnOnce(u32) -> u32, hold: bool) -> (u32, u32) {
    use crate::graphics::decode::CREATES_ANSWERED;
    let (device, _platform, _ram, page) = surface_device_taking_ext(8, 0, None, take);
    let offered = device.mmio_read(RGFX_REG_FEATURES_EXT.into());
    let taken = device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into());
    assert_eq!(
        device.control.decoder().surface_hold_taken(),
        hold,
        "the host took the hold (or none) as the driver started"
    );
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    let mut pages = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    device.control.decoder().flush_surfaces();
    guest.send(&device, buffer_over_pages(obj(1, 11), 3 * page));
    let was = counted(CREATES_ANSWERED);

    let (create, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
    let desc = RgfxTextureDescriptor {
        width: 16,
        height: 16,
        ..create.desc
    };
    let mut over =
        RgfxTextureFromBuffer::read_from_bytes(&texture_from_buffer(obj(1, 12), 1, obj(1, 11)))
            .unwrap();
    over.desc = desc;
    guest.send(&device, over.as_bytes().to_vec());
    let made = guest.seqno;
    let linear = RgfxLinearTextureFromBuffer {
        header: RgfxMsgHeader::of(RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER, 0, 0),
        obj_id: obj(1, 13),
        resource_id: 2,
        buffer_obj_id: obj(1, 11),
        offset: 0,
        bytes_per_row: 256,
        bytes_per_image: 0x1000,
        desc,
    };
    guest.send(&device, linear.as_bytes().to_vec());
    let linear_made = guest.seqno;
    if hold {
        for seqno in [made, linear_made] {
            let answer = complete_of(&guest.event().expect("the create's answer"));
            assert_eq!(answer, (seqno, RGFX_STATUS_OK));
        }
        assert_eq!(counted(CREATES_ANSWERED) - was, 2);
    }
    // A buffer of the device's own, and a texture over it: no answer.
    guest.send(&device, buffer_create(obj(1, 14)));
    let mut plain =
        RgfxTextureFromBuffer::read_from_bytes(&texture_from_buffer(obj(1, 15), 3, obj(1, 14)))
            .unwrap();
    plain.desc = desc;
    guest.send(&device, plain.as_bytes().to_vec());
    assert!(guest.quiet_for(50), "nothing more answered (hold {hold})");
    assert!(objects_become(&device, 5), "every object made");
    assert_eq!(counted(CREATES_ANSWERED) - was, if hold { 2 } else { 0 });
    (offered, taken)
}

/// Where the driver took the hold, a `TEXTURE_FROM_BUFFER` over a pages buffer whose texture the
/// platform refuses (nil) is answered by a `COMPLETE` of `REFUSED`, counted, so the guest's create
/// answers nil, as Metal answers a texture it does not make: never a copy or a death. The id stands
/// refused until its destroy, and the next such create, made, is answered `OK`
#[test]
fn a_texture_over_a_pages_buffer_the_platform_refuses_is_answered_refused() {
    use crate::graphics::decode::{CREATES_ANSWERED, CREATES_ANSWERED_REFUSED};
    use decode::refused::Cause;
    let (device, platform, _ram, page) =
        surface_device_taking_ext(8, 0, None, |_| RGFX_FEATURE_EXT_SURFACE_HOLD);
    assert!(
        device.control.decoder().surface_hold_taken(),
        "the hold taken"
    );
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    let mut pages = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    device.control.decoder().flush_surfaces();
    guest.send(&device, buffer_over_pages(obj(1, 11), 3 * page));
    let (answered, refused) = (counted(CREATES_ANSWERED), counted(CREATES_ANSWERED_REFUSED));

    let (create, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
    let desc = RgfxTextureDescriptor {
        width: 16,
        height: 16,
        ..create.desc
    };
    let over = |obj_id, resource_id| {
        let mut over = RgfxTextureFromBuffer::read_from_bytes(&texture_from_buffer(
            obj_id,
            resource_id,
            obj(1, 11),
        ))
        .unwrap();
        over.desc = desc;
        over.as_bytes().to_vec()
    };
    // The platform's first texture over a buffer is nil.
    (platform.faults()).at(
        "MTLBuffer",
        "newTextureWithDescriptor:offset:bytesPerRow:",
        0,
        Fault::Nil,
    );
    guest.send(&device, over(obj(1, 12), 1));
    let refused_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the refused create's answer"));
    assert_eq!(answer, (refused_seqno, RGFX_STATUS_REFUSED));
    assert_eq!(counted(CREATES_ANSWERED_REFUSED) - refused, 1);
    assert_eq!(
        device.decoder_refused_causes(),
        [(obj(1, 12), Cause::Other)],
        "the id stands refused"
    );
    // The next is made, and answered OK.
    guest.send(&device, over(obj(1, 13), 2));
    let made_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the made create's answer"));
    assert_eq!(answer, (made_seqno, RGFX_STATUS_OK));
    assert_eq!(counted(CREATES_ANSWERED) - answered, 2);
    assert_eq!(counted(CREATES_ANSWERED_REFUSED) - refused, 1);
    assert!(guest.quiet_for(50), "nothing more answered");
}

/// A texture over a `Managed` buffer over a pages buffer is not answered; the guest's bundle asks
/// for it right behind its create (`PAGES_BUFFER_ADDRESS`), and that is answered only once the
/// platform's make of the texture returned, `OK`, or `REFUSED` where it made none. The make may
/// copy the pages' bytes out and back, so the guest's thread writes them only after it
#[test]
fn an_ask_behind_a_texture_over_managed_pages_is_answered_once_it_is_made() {
    use reims_vgpu_graphics::wire::{RGFX_CMD_MANAGED_BUFFER_CREATE, RgfxManagedBufferCreate};
    use reims_vgpu_vulkan::core::testkit::Step;

    let (device, platform, _ram, page) =
        surface_device_taking_ext(8, 0, None, |_| RGFX_FEATURE_EXT_SURFACE_HOLD);
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    let mut pages = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (guest.seqno, RGFX_STATUS_OK));
    guest.send(&device, buffer_over_pages(obj(1, 11), 3 * page));
    let managed = RgfxManagedBufferCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_MANAGED_BUFFER_CREATE, 0, 0),
        obj_id: obj(1, 12),
        gpu_address: 0,
        cpu_buffer_obj_id: obj(1, 11),
        length: 3 * page,
        options: 1 << 4,
        reserved_34: 0,
    };
    guest.send(&device, managed.as_bytes().to_vec());

    let (create, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
    let ask_behind = |guest: &mut Guest, texture: u64, index: u64| {
        let mut over = RgfxTextureFromBuffer::read_from_bytes(&texture_from_buffer(
            texture,
            index,
            obj(1, 12),
        ))
        .unwrap();
        over.desc = RgfxTextureDescriptor {
            width: 16,
            height: 16,
            ..create.desc
        };
        guest.send(&device, over.as_bytes().to_vec());
        let ask = RgfxPagesBufferAddress {
            header: RgfxMsgHeader::of(RGFX_CMD_PAGES_BUFFER_ADDRESS, 0, 0),
            obj_id: texture,
        };
        guest.send(&device, ask.as_bytes().to_vec());
    };
    let answer = |guest: &mut Guest| {
        let answer = RgfxPagesAnswer::read_from_bytes(&guest.event().expect("an answer")).unwrap();
        (answer.header.seqno, answer.status, answer.gpu_address)
    };
    let make = "newTextureWithDescriptor:offset:bytesPerRow:";
    let held = HeldCall::new();
    (platform.faults()).at("MTLBuffer", make, 0, Fault::Hold(held.clone()));
    ask_behind(&mut guest, obj(1, 13), 1);
    assert!(held.reached(Duration::from_secs(10)), "the make begun");
    assert!(guest.quiet_for(50), "nothing answered while it is made");
    held.open();
    assert_eq!(answer(&mut guest), (guest.seqno, RGFX_STATUS_OK, 0));
    platform.script().push(make, Step::Nil);
    ask_behind(&mut guest, obj(1, 14), 2);
    assert_eq!(answer(&mut guest), (guest.seqno, RGFX_STATUS_REFUSED, 0));
    assert!(guest.quiet_for(50), "nothing more answered");
}

/// Two `BUFFER_OVER_PAGES` over one pages block, as the guest sends for two no-copy buffers over
/// the same bytes (Apple's OpenCL makes one over its staging pages at each write), lie in
/// its one view: the view and its import are made once, and a buffer over the view for each. The
/// block's release is refused while either lives, and answered once both are destroyed
#[test]
fn two_buffers_over_one_pages_block_lie_in_its_one_view() {
    let (device, platform, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut pages = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    let worker = device.control.decoder();
    worker.flush_surfaces();
    let mark = platform.call_log().mark();

    guest.send(&device, buffer_over_pages(obj(1, 11), 3 * page));
    guest.send(&device, buffer_over_pages(obj(1, 12), 3 * page));
    assert!(objects_become(&device, 2), "both buffers made");
    worker.flush_surfaces();
    let made = platform.call_log().sels_since(mark);
    let buffers = made
        .iter()
        .filter(|&&s| s == "newBufferWithDescriptor:")
        .count();
    assert_eq!(
        buffers, 3,
        "the view's import, and a buffer over it for each: {made:?}"
    );
    assert_eq!(worker.views_of_surfaces().counts().private, 1, "one view");

    let release = || block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE);
    assert_eq!(
        answered(&device, &mut guest, release()),
        RGFX_STATUS_REFUSED,
        "both lie in it"
    );
    guest.send(&device, object_destroy(obj(1, 11)));
    assert_eq!(
        answered(&device, &mut guest, release()),
        RGFX_STATUS_REFUSED,
        "the second lies in it"
    );
    guest.send(&device, object_destroy(obj(1, 12)));
    assert_eq!(answered(&device, &mut guest, release()), RGFX_STATUS_OK);
}

/// Where the guest took `IMPORT_ADDRESSES`, a pages block's `SURFACE_PAGES` is answered with the
/// address the host gave its view, a `COMPLETE` of 32 bytes (`RgfxPagesAnswer`), and a
/// `BUFFER_OVER_PAGES` at it lies there; the block's release, once its buffer is destroyed, gives
/// the address back, and the next block's answer carries another. A guest that did not take it
/// reads the 24 bytes of a `COMPLETE`
#[test]
fn a_pages_block_s_answer_carries_its_view_s_address_where_the_guest_took_import_addresses() {
    use crate::pool::{IMPORT_BASE, IMPORT_END};
    let pages_answer = |bytes: &[u8]| {
        let answer = RgfxPagesAnswer::read_from_bytes(bytes).unwrap();
        assert_eq!(answer.header.r#type, RGFX_EVT_COMPLETE);
        (answer.header.seqno, answer.status, answer.gpu_address)
    };
    let send_pages = |device: &GraphicsDevice<FakePlatform>, guest: &mut Guest, page| {
        guest.send(device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
        let mut pages = surface_pages(device, page, &[(5, 2), (1, 1)]);
        pages.extend_from_slice(
            RgfxSurfacePagesCache {
                flags: RGFX_SURFACE_PAGES_PRIVATE,
                reserved_04: 0,
            }
            .as_bytes(),
        );
        guest.send(device, pages);
        (
            guest.seqno,
            guest.event().expect("the SURFACE_PAGES' answer"),
        )
    };
    let (device, _platform, _ram, page) = surface_device_taking(8, RGFX_FEATURE_IMPORT_ADDRESSES);
    let mut guest = Guest::new(&device);
    let (seqno, answer) = send_pages(&device, &mut guest, page);
    let (answered_seqno, status, at) = pages_answer(&answer);
    assert_eq!((answered_seqno, status), (seqno, RGFX_STATUS_OK));
    assert!((IMPORT_BASE..IMPORT_END).contains(&at), "{at:#x}");
    let mut over =
        RgfxBufferOverPages::read_from_bytes(&buffer_over_pages(obj(1, 11), 2 * page)).unwrap();
    over.gpu_address = at + 0x123;
    over.offset = 0x123;
    guest.send(&device, over.as_bytes().to_vec());
    assert!(objects_become(&device, 1));
    #[cfg(not(windows))]
    assert_eq!(device.decoder_gpu_address(obj(1, 11)), Some(at + 0x123));
    guest.send(&device, object_destroy(obj(1, 11)));
    let release = block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE);
    assert_eq!(answered(&device, &mut guest, release), RGFX_STATUS_OK);
    let decoder = device.control.decoder();
    decoder.flush_surfaces();
    assert_eq!(decoder.views_of_surfaces().view_addresses_held(), 0);
    let (_, answer) = send_pages(&device, &mut guest, page);
    let (_, status, next) = pages_answer(&answer);
    assert_eq!(status, RGFX_STATUS_OK);
    assert!(
        (IMPORT_BASE..IMPORT_END).contains(&next) && next != at,
        "{next:#x}"
    );

    let (device, _platform, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    let (seqno, answer) = send_pages(&device, &mut guest, page);
    assert_eq!(complete_of(&answer), (seqno, RGFX_STATUS_OK));
    assert_eq!(
        device
            .control
            .decoder()
            .views_of_surfaces()
            .view_addresses_held(),
        0
    );
}

/// Where the platform imports a pages block's view as a block it knows (metal2vulkan-runtime's) and
/// the guest took `IMPORT_ADDRESSES_LATER` beside `IMPORT_ADDRESSES`, a pages block's
/// `SURFACE_PAGES` is answered OK with no address while its view's import is held, so the guest's
/// call waits for none of it. A `BUFFER_OVER_PAGES` at 0 over the block, a texture over that
/// buffer and the guest's `PAGES_BUFFER_ADDRESS` wait for the block to settle, on the host's
/// side: then the buffer lies at the import's address plus its offset, where the guest would have
/// placed it from an answer that carried the address, and the address' answer gives it. The
/// texture is answered as made, with no address, and an id that names no object of the sender's
/// as not found. A device on a platform that knows no imports does not offer the bit. The bit is
/// one of the guest RAM's features, which a guest on a host of 16 KiB pages reads once it takes
/// `PAGES_16K`
#[test]
fn a_pages_block_is_answered_before_its_view_s_import_where_the_guest_took_import_addresses_later()
{
    const IMPORTS: u64 = 0x6_0000_0000;
    let later = u64::from(RGFX_FEATURE_IMPORT_ADDRESSES_LATER);
    // While it holds true, the view's import waits.
    let gate = Arc::new((parking_lot::Mutex::new(true), parking_lot::Condvar::new()));
    let held = Arc::clone(&gate);
    let imports: crate::platform::ViewImports<FakePlatform> = Arc::new(move |_, _, _, _, then| {
        let (shut, opened) = &*held;
        let mut shut = shut.lock();
        while *shut {
            opened.wait(&mut shut);
        }
        Some((IMPORTS, then, crate::platform::fake_known_switch()))
    });
    let features = RGFX_FEATURE_IMPORT_ADDRESSES | later | pages_16k_here();
    let (device, _platform, _ram, page) = surface_device_importing(8, features, Some(imports));
    assert_eq!(
        u64::from(device.mmio_read(RGFX_REG_FEATURES_LO.into())) & later,
        later
    );
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    guest.send(&device, resource_id_chunk(1, 0));
    let mut pages = surface_pages(&device, page, &[(1, 6)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let seqno = guest.seqno;
    let answer = guest
        .event()
        .expect("the SURFACE_PAGES' answer, its import held");
    let answer = RgfxPagesAnswer::read_from_bytes(&answer).unwrap();
    assert_eq!(
        (answer.header.r#type, answer.header.seqno),
        (RGFX_EVT_COMPLETE, seqno)
    );
    assert_eq!((answer.status, answer.gpu_address), (RGFX_STATUS_OK, 0));
    // A buffer at the host's address a page into the view, a texture over it, and its address
    // asked: none carried out while the import is held.
    let mut over =
        RgfxBufferOverPages::read_from_bytes(&buffer_over_pages(obj(1, 11), 4 * page)).unwrap();
    over.offset = page;
    guest.send(&device, over.as_bytes().to_vec());
    guest.send(&device, texture_from_buffer(obj(1, 12), 1, obj(1, 11)));
    let address_of = |obj_id| {
        RgfxPagesBufferAddress {
            header: RgfxMsgHeader::of(RGFX_CMD_PAGES_BUFFER_ADDRESS, 0, 0),
            obj_id,
        }
        .as_bytes()
        .to_vec()
    };
    guest.send(&device, address_of(obj(1, 11)));
    let asked = guest.seqno;
    assert!(guest.quiet_for(50), "the address waits for the buffer");
    assert_eq!(
        device.decoder_object_count(),
        0,
        "the buffer and the texture wait for the block's view"
    );
    *gate.0.lock() = false;
    gate.1.notify_all();
    let answer = guest.event().expect("the address' answer");
    let answer = RgfxPagesAnswer::read_from_bytes(&answer).unwrap();
    assert_eq!(
        (answer.header.seqno, answer.status, answer.gpu_address),
        (asked, RGFX_STATUS_OK, IMPORTS + page)
    );
    assert!(objects_become(&device, 2));
    #[cfg(not(windows))]
    assert_eq!(device.decoder_gpu_address(obj(1, 11)), Some(IMPORTS + page));
    // The texture, which was made; another context's id, and an id of nothing.
    for (obj_id, status) in [
        (obj(1, 12), RGFX_STATUS_OK),
        (obj(2, 11), RGFX_STATUS_NOT_FOUND),
        (obj(1, 13), RGFX_STATUS_NOT_FOUND),
    ] {
        guest.send(&device, address_of(obj_id));
        let answer = RgfxPagesAnswer::read_from_bytes(&guest.event().unwrap()).unwrap();
        assert_eq!(
            (answer.status, answer.gpu_address),
            (status, 0),
            "{obj_id:#x}"
        );
    }

    // The guest RAM's features offered, this one not among them.
    let (device, _platform, _ram, _page) = surface_device_taking(8, features);
    let offered = u64::from(device.mmio_read(RGFX_REG_FEATURES_LO.into()));
    let pages = u64::from(RGFX_FEATURE_SURFACE_PAGES);
    assert_eq!(
        (offered & pages, offered & later),
        (pages, 0),
        "offered only where the platform knows the views' imports"
    );
}

/// View imports, as metal2vulkan-runtime's make a pages block's view's
/// (`ApiPlatform::view_imports`), each at an address of its own, that wait while held: what a
/// test gives [`surface_device_importing`]. Its drop lets them go on. A stretch of the region, which
/// the device's own make asks for (`decode::region_stretch`), is refused at once.
struct HeldImports {
    /// Shut while it holds true.
    gate: Arc<(parking_lot::Mutex<bool>, parking_lot::Condvar)>,
    /// How many imports began.
    begun: Arc<std::sync::atomic::AtomicUsize>,
}

impl HeldImports {
    /// Imports that wait until [`Self::open`], and what makes them.
    fn held() -> (HeldImports, crate::platform::ViewImports<FakePlatform>) {
        const IMPORTS: u64 = 0x6_0000_0000;
        let gate = Arc::new((parking_lot::Mutex::new(true), parking_lot::Condvar::new()));
        let begun = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (held, counted) = (Arc::clone(&gate), Arc::clone(&begun));
        let imports: crate::platform::ViewImports<FakePlatform> =
            Arc::new(move |_, _, length, _, then| {
                if length == 4 << 20 {
                    return None;
                }
                let n = counted.fetch_add(1, Ordering::SeqCst) as u64;
                let (shut, opened) = &*held;
                let mut shut = shut.lock();
                while *shut {
                    opened.wait(&mut shut);
                }
                Some((
                    IMPORTS + (n << 24),
                    then,
                    crate::platform::fake_known_switch(),
                ))
            });
        (HeldImports { gate, begun }, imports)
    }

    /// The imports go on, those waiting and those to come.
    fn open(&self) {
        *self.gate.0.lock() = false;
        self.gate.1.notify_all();
    }

    /// How many imports began.
    fn begun(&self) -> usize {
        self.begun.load(Ordering::SeqCst)
    }
}

/// Where an import may write bytes of its pages back as it found them (a Windows host's), a device's
/// make imports the first 16 MiB of the kext's blocks, 4 MiB at a time, before it returns, and lets
/// go of them with the device. A platform whose imports write nothing imports none ahead, and
/// neither does a device made to load a VM's state (`decode::region_stretch`, "Ahead of the guest")
#[test]
fn a_device_imports_the_first_blocks_ahead_where_imports_write() {
    const FIRST: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    let made = |loads_snapshot| {
        let platform = Arc::new(FakePlatform::new());
        let asked = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let freed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (asks, frees) = (Arc::clone(&asked), Arc::clone(&freed));
        crate::platform::fake_view_imports(
            &platform,
            Arc::new(move |_, at, length, _, then| {
                asks.lock().push((at.as_ptr::<u8>().addr() as u64, length));
                let frees = Arc::clone(&frees);
                let forget: Box<dyn FnOnce() + Send> = Box::new(move || {
                    frees.fetch_add(1, Ordering::SeqCst);
                    then();
                });
                let at = 0x6_0000_0000 + ((asks.lock().len() as u64) << 24);
                Some((at, forget, crate::platform::fake_known_switch()))
            }),
        );
        let config = GraphicsConfig {
            loads_snapshot,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(platform, config).unwrap();
        let base = device.region_base().addr() as u64;
        let asked: Vec<(u64, u64)> = (asked.lock().iter())
            .map(|&(at, length)| (at - base, length))
            .collect();
        assert_eq!(freed.load(Ordering::SeqCst), 0);
        drop(device);
        let all = asked.len();
        assert!(eventually(|| freed.load(Ordering::SeqCst) == all));
        asked
    };
    assert_eq!(made(false), []);
    crate::platform::fake_imports_write_pages();
    let ahead: Vec<_> = (0..4).map(|n| (FIRST + (n << 22), 4 << 20)).collect();
    assert_eq!(made(false), ahead);
    assert_eq!(made(true), []);
}

impl Drop for HeldImports {
    fn drop(&mut self) {
        self.open();
    }
}

/// Where an import may write bytes of its pages back as it found them (a Windows host's), the
/// device offers no `IMPORT_ADDRESSES_LATER`, and a driver that would take it has a pages block's
/// `SURFACE_PAGES` answered only once the block's view is imported, with the view's address, so
/// the guest writes no page of it before its no-copy call returns. The wait is counted
/// (`rt-pages-import-waits`)
#[test]
fn a_pages_block_is_answered_after_an_import_that_may_write_its_pages() {
    let code = "rt-pages-import-waits";
    let counted = || crate::platform::counted(code);
    crate::platform::fake_imports_write_pages();
    let later = u64::from(RGFX_FEATURE_IMPORT_ADDRESSES_LATER);
    let (imports, importing) = HeldImports::held();
    let features = RGFX_FEATURE_IMPORT_ADDRESSES | later | pages_16k_here();
    let (device, _platform, _ram, page) = surface_device_importing(8, features, Some(importing));
    let offered = u64::from(device.mmio_read(RGFX_REG_FEATURES_LO.into()));
    let pages = u64::from(RGFX_FEATURE_SURFACE_PAGES);
    assert_eq!((offered & pages, offered & later), (pages, 0));
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut pages = surface_pages(&device, page, &[(1, 6)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    let was = counted();
    guest.send(&device, pages);
    assert!(eventually(|| imports.begun() == 1), "the import began");
    assert!(guest.quiet_for(50), "no answer before the import is made");
    imports.open();
    let answer = guest.event().expect("the SURFACE_PAGES' answer");
    let answer = RgfxPagesAnswer::read_from_bytes(&answer).unwrap();
    assert_eq!(
        (answer.status, answer.gpu_address),
        (RGFX_STATUS_OK, 0x6_0000_0000)
    );
    assert_eq!(counted() - was, 1, "its wait counted");
}

/// Where an import may write bytes of its pages back as it found them (a Windows host's), a pages
/// block that shares a page with one another process has a buffer over is imported only once that
/// process's command buffers begun before have finished, and its later ones wait for the import. A
/// block that shares none is imported at once. Past the bound the wait ends with the work in
/// flight, counted (`decode::surface_pages`, "An import over pages imported already"). A
/// platform whose imports write nothing waits for none
#[test]
fn an_import_over_imported_pages_waits_for_their_writers() {
    const SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    let counted = || crate::platform::counted("rt-pages-import-over-work");
    for writes in [false, true] {
        if writes {
            crate::platform::fake_imports_write_pages();
        }
        let (imports, importing) = HeldImports::held();
        imports.open();
        let features = RGFX_FEATURE_IMPORT_ADDRESSES | pages_16k_here();
        let (device, platform, _ram, page) = surface_device_importing(8, features, Some(importing));
        let mut guest = Guest::new(&device);
        let block = |n: u64| SURFACE_BLOCK + n * SURFACE_BLOCK_SIZE;
        for (context, n) in [(1, 0), (2, 1), (2, 2), (2, 3)] {
            guest.send(&device, block_grant(context, block(n), SURFACE_BLOCK_SIZE));
        }
        assert_eq!(
            create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), RING_DATA, 0),
            RGFX_STATUS_OK
        );
        let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, u64::from(RING_DATA));
        let (_, status, _) = pages_answered(&device, &mut guest, block(0), page, 1);
        assert_eq!((status, imports.begun()), (RGFX_STATUS_OK, 1));
        ring.send(&device, command_buffer(obj(1, 1), 100));
        let first = committed(&platform, 1)[0];

        // Context 2's pages block `n`, of two pages from page `at`; the first's are 1 and 2.
        let name = |guest: &mut Guest, n: u64, at: u64| {
            let mut pages = surface_pages_of(&device, 2, block(n), page, &[(at, 2)]);
            pages.extend_from_slice(
                RgfxSurfacePagesCache {
                    flags: RGFX_SURFACE_PAGES_PRIVATE,
                    reserved_04: 0,
                }
                .as_bytes(),
            );
            guest.send(&device, pages);
        };
        let status = |guest: &mut Guest| {
            let answer = guest.event().expect("the SURFACE_PAGES' answer");
            RgfxPagesAnswer::read_from_bytes(&answer).unwrap().status
        };
        name(&mut guest, 1, 5);
        assert_eq!(status(&mut guest), RGFX_STATUS_OK, "no page shared");
        assert_eq!(imports.begun(), 2);

        name(&mut guest, 2, 2);
        if !writes {
            assert_eq!(status(&mut guest), RGFX_STATUS_OK, "at once");
            assert_eq!(imports.begun(), 3);
            continue;
        }
        assert!(quiet(&guest), "answered with the writer in flight");
        ring.send(&device, command_buffer(obj(1, 1), 101));
        assert!(quiet(&guest));
        assert_eq!(imports.begun(), 2, "not imported");
        let world = platform.world();
        assert_eq!(world.committed(), [first], "the later buffer waits");
        let was = counted();
        assert!(world.complete(
            first,
            CommandBufferStatus::COMPLETED,
            None,
            CompleteOn::Caller
        ));
        assert_eq!(status(&mut guest), RGFX_STATUS_OK);
        assert_eq!(imports.begun(), 3);
        let later = committed(&platform, 1)[0];
        assert_ne!(later, first, "committed after the import");
        assert_eq!(counted(), was, "imported over no work");

        name(&mut guest, 3, 2);
        assert!(quiet(&guest), "answered with the writer in flight");
        assert!(
            eventually(|| {
                world.clock.advance(IMPORT_WAIT / 4);
                counted() > was
            }),
            "the wait ends at its bound"
        );
        assert_eq!(status(&mut guest), RGFX_STATUS_OK);
        assert_eq!((imports.begun(), counted() - was), (4, 1));
    }
}

/// Where an import may write bytes of its pages back as it found them (a Windows host's), a
/// `SET_SCANOUT` is answered only once the scanout's pages are imported, so before the guest draws
/// into them; a scanout those pages cover, the same again, a smaller one or one after the display
/// was blanked, imports nothing, and a larger one is imported before its answer too. On a platform
/// whose imports write nothing, a `SET_SCANOUT` imports nothing
#[test]
fn a_scanout_is_imported_before_its_answer_where_an_import_may_write_its_pages() {
    let (imports, importing) = HeldImports::held();
    let (device, _platform, _ram, _page) = surface_device_importing(8, 0, Some(importing));
    let mut guest = Guest::new(&device);
    let sent = answered(&device, &mut guest, set_scanout(64, 32, 256));
    assert_eq!((sent, imports.begun()), (RGFX_STATUS_OK, 0));

    crate::platform::fake_imports_write_pages();
    let (imports, importing) = HeldImports::held();
    let (device, _platform, _ram, _page) = surface_device_importing(8, 0, Some(importing));
    let mut guest = Guest::new(&device);
    guest.send(&device, set_scanout(1280, 720, 1280 * 4));
    assert!(eventually(|| imports.begun() == 1), "the import began");
    assert!(guest.quiet_for(50), "no answer before the import is made");
    imports.open();
    let answer = RgfxComplete::read_from_bytes(&guest.event().unwrap()).unwrap();
    assert_eq!(answer.status, RGFX_STATUS_OK);
    for (width, height, begun) in [
        (1280, 720, 1),
        (64, 32, 1),
        (0, 0, 1),
        (1280, 720, 1),
        (1920, 1080, 2),
        (1280, 720, 2),
    ] {
        let sent = answered(&device, &mut guest, set_scanout(width, height, width * 4));
        let is = (sent, imports.begun());
        assert_eq!(is, (RGFX_STATUS_OK, begun), "{width} x {height}");
    }
}

/// A device on a platform that imports pages blocks' views through `imports`, started by a
/// driver that took `IMPORT_ADDRESSES_LATER` beside `IMPORT_ADDRESSES`, with 16 pages of guest
/// RAM and `blocks` of [`SURFACE_BLOCK_SIZE`] bytes from [`SURFACE_BLOCK`] granted to context 1.
fn later_device(
    imports: crate::platform::ViewImports<FakePlatform>,
    blocks: usize,
) -> (
    GraphicsDevice<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    Guest,
    Vec<u64>,
    u64,
) {
    let later = u64::from(RGFX_FEATURE_IMPORT_ADDRESSES_LATER);
    let features = RGFX_FEATURE_IMPORT_ADDRESSES | later | pages_16k_here();
    let (device, _platform, ram, page) = surface_device_importing(16, features, Some(imports));
    let mut guest = Guest::new(&device);
    let blocks: Vec<u64> = (0..blocks as u64)
        .map(|i| SURFACE_BLOCK + i * SURFACE_BLOCK_SIZE)
        .collect();
    for &block in &blocks {
        guest.send(&device, block_grant(1, block, SURFACE_BLOCK_SIZE));
    }
    (device, ram, guest, blocks, page)
}

/// Context 1's `SURFACE_PAGES` of its pages block at `block`, of two pages of guest RAM from
/// page `at`, sent, and its answer's seqno, status and address.
fn pages_answered(
    device: &GraphicsDevice<FakePlatform>,
    guest: &mut Guest,
    block: u64,
    page: u64,
    at: u64,
) -> (u64, u32, u64) {
    let mut pages = surface_pages_of(device, 1, block, page, &[(at, 2)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(device, pages);
    let answer = guest.event().expect("the SURFACE_PAGES' answer");
    let answer = RgfxPagesAnswer::read_from_bytes(&answer).unwrap();
    assert_eq!(answer.header.seqno, guest.seqno);
    (answer.header.seqno, answer.status, answer.gpu_address)
}

/// A `BUFFER_OVER_PAGES` of a page over the pages block at `block`.
fn buffer_over_block(obj_id: u64, block: u64, page: u64) -> Vec<u8> {
    let mut over = RgfxBufferOverPages::read_from_bytes(&buffer_over_pages(obj_id, page)).unwrap();
    over.block_offset = block;
    over.as_bytes().to_vec()
}

/// Where the guest took `IMPORT_ADDRESSES_LATER`, a pages block's view, made after its
/// `SURFACE_PAGES`' answer, is made on the views worker, off the surface worker's threads: while
/// the views of as many blocks as the surface worker has threads are being made, their imports
/// held, another block's `SURFACE_PAGES` is answered at once, waiting for no thread. Its view
/// waits for a thread of the views worker's, which runs no more than that. A
/// `BUFFER_OVER_PAGES` over a block whose view is being made is made after the view, the block's
/// jobs in their order. On an RTX 3090 an OpenCL benchmark's boot had such answers wait up to
/// 133 ms for a surface worker's thread behind other blocks' views (12-02)
#[test]
fn a_pages_block_s_answer_waits_for_no_other_block_s_view() {
    use crate::graphics::decode::worker::POOL_THREADS;
    let (imports, importing) = HeldImports::held();
    let (device, _ram, mut guest, blocks, page) = later_device(importing, POOL_THREADS + 1);
    let decoder = device.control.decoder();
    let (busy, other) = blocks.split_at(POOL_THREADS);
    for (i, &block) in busy.iter().enumerate() {
        let at = 1 + 2 * i as u64;
        let (_, status, address) = pages_answered(&device, &mut guest, block, page, at);
        assert_eq!((status, address), (RGFX_STATUS_OK, 0), "a busy block");
    }
    assert!(
        eventually(|| imports.begun() == POOL_THREADS),
        "each busy block's view's import is held"
    );
    let at = 1 + 2 * POOL_THREADS as u64;
    let (_, status, address) = pages_answered(&device, &mut guest, other[0], page, at);
    assert_eq!((status, address), (RGFX_STATUS_OK, 0), "the other block");
    assert_eq!(
        decoder.surface_worker().cap_hits(),
        0,
        "no SURFACE_PAGES waited for a thread"
    );
    assert_eq!(decoder.view_worker().threads(), POOL_THREADS);
    assert_eq!(imports.begun(), POOL_THREADS, "the other view waits");

    guest.send(&device, buffer_over_block(obj(1, 11), busy[0], page));
    guest.send(&device, event_create(obj(2, 12)));
    assert!(objects_become(&device, 1), "ring 0 went on past the buffer");
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        device.decoder_object_count(),
        1,
        "the buffer waits for its block's view"
    );
    imports.open();
    assert!(objects_become(&device, 2), "the buffer, after its view");
    decoder.view_worker().flush();
    assert_eq!(imports.begun(), POOL_THREADS + 1, "each block's view, once");
    for &block in &blocks {
        assert!(!decoder.surface_unsettled(block), "{block:#x} settled");
    }
}

/// A device's reset while a pages block's view, made after its answer, is being made waits for
/// it, as it holds the reset gate shared; another block's view that waits on the views worker for
/// its turn, and a `BUFFER_OVER_PAGES` over that block behind it, make nothing once their turn
/// comes after the reset. Both blocks settle, and the views go with the reset
#[test]
fn a_reset_ends_pages_views_made_after_their_answers_cleanly() {
    let (imports, importing) = HeldImports::held();
    let (device, _ram, mut guest, blocks, page) = later_device(importing, 2);
    let decoder = device.control.decoder();
    let (made, waiting) = (blocks[0], blocks[1]);
    let (_, status, _) = pages_answered(&device, &mut guest, made, page, 1);
    assert_eq!(status, RGFX_STATUS_OK);
    assert!(eventually(|| imports.begun() == 1), "its import is held");
    decoder.view_worker().hold();
    let (_, status, _) = pages_answered(&device, &mut guest, waiting, page, 3);
    assert_eq!(status, RGFX_STATUS_OK);
    guest.send(&device, buffer_over_block(obj(1, 11), waiting, page));
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(device.decoder_object_count(), 0, "the buffer waits");

    device.reset();
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        decoder.views_of_surfaces().resets(),
        0,
        "the reset waits for the view being made"
    );
    imports.open();
    assert!(
        eventually(|| decoder.views_of_surfaces().resets() == 1),
        "the reset, once the view was made"
    );
    decoder.view_worker().release();
    decoder.view_worker().flush();
    decoder.flush_surfaces();
    assert_eq!(imports.begun(), 1, "no view made after the reset");
    assert_eq!(device.decoder_object_count(), 0, "nor the buffer");
    assert_eq!(decoder.views_of_surfaces().len(), (0, 0));
    assert!(!decoder.surface_unsettled(made) && !decoder.surface_unsettled(waiting));
}

/// A quiesce waits for a pages block's view made after its `SURFACE_PAGES`' answer: the view is an
/// object of the guest's a snapshot is to hold, made on a worker that ring 0's stop does not wait
/// for
#[test]
fn a_quiesce_waits_for_a_pages_view_made_after_its_answer() {
    let (imports, importing) = HeldImports::held();
    let (device, _ram, mut guest, blocks, page) = later_device(importing, 1);
    let (_, status, _) = pages_answered(&device, &mut guest, blocks[0], page, 1);
    assert_eq!(status, RGFX_STATUS_OK);
    assert!(eventually(|| imports.begun() == 1), "its import is held");
    let opened = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(100));
            opened.store(true, Ordering::SeqCst);
            imports.open();
        });
        assert_eq!(kind(device.quiesce()), Ok(()));
        assert!(
            opened.load(Ordering::SeqCst),
            "the quiesce ended while the view was being made"
        );
        assert!(!device.control.decoder().surface_unsettled(blocks[0]));
    });
    device.unquiesce();
}

/// A quiesce while a queue's walk is under way whose buffer has left its queue's count, as one
/// that faulted does while it waits for the video work it handed off, is refused, with an error
/// line that names it: its failure is still to be posted, and a snapshot would not record it
#[test]
fn a_quiesce_is_refused_while_a_walk_is_under_way() {
    let device = headless(&Arc::new(AtomicU32::new(0)));
    let walk = device.control.walks.begin(obj(1, 1), 10);
    let (refused, lines) = with_error_lines(|| kind(device.quiesce()));
    assert_eq!(refused, Err(Error::HostResources));
    assert!(!device.device.is_quiesced());
    let said = "still waits for 0 answer(s) and 1 command buffer(s)";
    assert_eq!(
        lines.iter().filter(|line| line.contains(said)).count(),
        1,
        "{lines:?}"
    );
    drop(walk);
    assert_eq!(kind(device.quiesce()), Ok(()));
    device.unquiesce();
}

/// A device released while a pages block's view, made after its answer, is being made, and
/// another block's waits on the views worker for its turn, ends clean: the release waits for
/// neither, both views' jobs end once the import goes on, and the last hold of the device's
/// control goes with them
#[test]
fn a_device_released_while_pages_views_are_made_after_their_answers_ends_clean() {
    let (imports, importing) = HeldImports::held();
    let (device, _ram, mut guest, blocks, page) = later_device(importing, 2);
    let decoder = device.control.decoder();
    let (_, status, _) = pages_answered(&device, &mut guest, blocks[0], page, 1);
    assert_eq!(status, RGFX_STATUS_OK);
    assert!(eventually(|| imports.begun() == 1), "its import is held");
    decoder.view_worker().hold();
    let (_, status, _) = pages_answered(&device, &mut guest, blocks[1], page, 3);
    assert_eq!(status, RGFX_STATUS_OK);
    let control = Arc::downgrade(&device.control);
    drop(guest);
    drop(device);
    assert!(
        control.upgrade().is_some(),
        "the views' jobs hold the control"
    );
    imports.open();
    decoder.view_worker().release();
    decoder.view_worker().flush();
    assert!(
        eventually(|| control.strong_count() == 0),
        "the control outlived the views' jobs"
    );
    assert!(!decoder.surface_unsettled(blocks[0]) && !decoder.surface_unsettled(blocks[1]));
}

/// A reset drops a real context while its private pages job has not begun.
/// It must not wait for the group under the reset gate. The stale job then
/// retires both keys without publishing a view or an answer.
#[test]
fn a_reset_skips_a_held_private_pages_group_of_a_live_context() {
    let (device, _, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    let decoder = device.control.decoder();
    guest.send(&device, event_create(obj(1, 11)));
    assert!(objects_become(&device, 1));
    let mut message = surface_pages(&device, page, &[(1, 1)]);
    message.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    let worker = decoder.surface_worker();
    worker.submit(7, Box::new(|| {}));
    worker.flush();
    worker.hold();
    guest.send(&device, message);
    let pending = eventually(|| decoder.surface_unsettled(SURFACE_BLOCK));
    let grouped = decoder.surface_unsettled(pages_context(1));
    device.reset();
    let progressed =
        eventually(|| decoder.saw_pages_wait() || decoder.views_of_surfaces().resets() == 1);
    let waited = decoder.saw_pages_wait();
    worker.release();
    assert!(pending && grouped);
    assert!(
        progressed && !waited,
        "a reset waited for the private pages group"
    );
    decoder.flush_surfaces();
    assert!(!decoder.surface_unsettled(SURFACE_BLOCK));
    assert!(!decoder.surface_unsettled(pages_context(1)));
    assert_eq!(decoder.views_of_surfaces().private_len(), 0);
    assert_eq!(device.decoder_object_count(), 0);
    assert!(guest.event_now().is_none());
}

/// The run list is valid, but its page lies beyond the fake RAM. Refusal
/// on the worker must release the same two keys as success.
#[test]
fn a_refused_private_pages_registration_leaves_no_group_behind() {
    let (device, _, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    let decoder = device.control.decoder();
    let mut message = surface_pages(&device, page, &[(9, 1)]);
    message.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, message);
    let first = complete_of(&guest.event().expect("refusal"));
    assert_eq!(first.0, guest.seqno);
    assert_ne!(first.1, RGFX_STATUS_OK);
    decoder.flush_surfaces();
    assert!(!decoder.surface_unsettled(SURFACE_BLOCK));
    assert!(!decoder.surface_unsettled(pages_context(1)));
    assert_eq!(decoder.views_of_surfaces().private_len(), 0);
    assert_eq!(
        answered(&device, &mut guest, context_close(1)),
        RGFX_STATUS_OK
    );
    assert!(guest.event_now().is_none());
}

/// A view made after the answer keeps its owner's group until the import
/// itself ends. A different context can close independently.
#[test]
fn a_close_waits_only_for_its_private_pages_view_after_the_answer() {
    let (imports, importing) = HeldImports::held();
    let (device, _ram, mut guest, _, page) = later_device(importing, 0);
    let decoder = device.control.decoder();
    let (_, status, address) = pages_answered(&device, &mut guest, SURFACE_BLOCK, page, 1);
    let importing = eventually(|| imports.begun() == 1);
    guest.send(&device, context_close(1));
    let closing = guest.seqno;
    let reached = eventually(|| decoder.saw_pages_wait() || guest.event_waiting());
    let early = guest.event_now();
    guest.send(&device, context_close(2));
    let unrelated = guest.seqno;
    let other = guest.event();
    imports.open();
    assert_eq!((status, address), (RGFX_STATUS_OK, 0));
    assert!(importing && reached);
    assert!(early.is_none(), "the owner closed during the late import");
    assert_eq!(
        complete_of(&other.expect("the unrelated close")),
        (unrelated, RGFX_STATUS_OK)
    );
    assert_eq!(
        complete_of(&guest.event().expect("the owner close")),
        (closing, RGFX_STATUS_OK)
    );
    decoder.flush_surfaces();
    assert!(!decoder.surface_unsettled(SURFACE_BLOCK));
    assert_eq!(decoder.views_of_surfaces().view_addresses_held(), 0);
    assert_eq!(decoder.views_of_surfaces().private_len(), 0);
    assert!(guest.event_now().is_none());
}

/// A guest interrupted while waiting for SURFACE_PAGES may close without
/// either granting the block or sending a release. Keep the worker before the
/// private-table insertion until the close has either replied or actually waited.
#[test]
fn a_close_cannot_pass_ungranted_private_pages() {
    for warm in [false, true] {
        let (device, _, _ram, page) = surface_device(8);
        let mut guest = Guest::new(&device);
        let decoder = device.control.decoder();
        let worker = decoder.surface_worker();
        if warm {
            worker.submit(7, Box::new(|| {}));
            worker.flush();
        }
        let mut pages = surface_pages(&device, page, &[(1, 1)]);
        pages.extend_from_slice(
            RgfxSurfacePagesCache {
                flags: RGFX_SURFACE_PAGES_PRIVATE,
                reserved_04: 0,
            }
            .as_bytes(),
        );
        worker.hold();
        guest.send(&device, pages);
        let registered = guest.seqno;
        let pending = eventually(|| decoder.surface_unsettled(SURFACE_BLOCK));
        guest.send(&device, context_close(1));
        let closing = guest.seqno;
        let progressed = eventually(|| guest.event_waiting() || decoder.saw_pages_wait());
        let early = guest.event_now().map(|bytes| complete_of(&bytes));
        worker.release();
        decoder.flush_surfaces();
        let stale = decoder.views_of_surfaces().private_len() != 0;
        assert!(pending && progressed);
        assert_eq!(
            early, None,
            "close passed an ungranted block (warm={warm}, stale private entry={stale})"
        );
        let first = complete_of(&guest.event().expect("pages answer"));
        let second = complete_of(&guest.event().expect("close answer"));
        assert_eq!(first, (registered, RGFX_STATUS_OK));
        assert_eq!(second, (closing, RGFX_STATUS_OK));
        assert!(!decoder.surface_unsettled(SURFACE_BLOCK));
        assert_eq!(decoder.views_of_surfaces().private_len(), 0);
        assert!(guest.event_now().is_none());
    }
}

/// The try path marks the block before returning. A buffer and its destroy
/// still follow the view, and its release still answers last.
#[test]
fn small_pages_offer_publishes_before_use_destroy_and_release() {
    let (device, _, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    let decoder = device.control.decoder();
    let worker = decoder.surface_worker();
    let msg = surface_pages(&device, page, &[(1, 1)]);
    let pages = RgfxSurfacePages::read_from_bytes(&msg).unwrap();
    let offer = || {
        device.control.start_surface_pages(
            pages,
            vec![RgfxPageRun {
                address: SURFACE_RAM + page,
                length: page,
            }],
            RGFX_SURFACE_PAGES_PRIVATE,
            None,
            CompleteAnswer::of_none(),
            true,
        )
    };
    // Empty worker: no spawn on the control thread.
    assert!(!offer());
    assert!(!decoder.surface_unsettled(SURFACE_BLOCK));
    worker.submit(7, Box::new(|| {}));
    worker.flush();
    let pending =
        device
            .control
            .pages_buffers
            .begin(SURFACE_BLOCK, 0, decoder.surface_pages_begun());
    assert!(!offer());
    assert!(!decoder.surface_unsettled(SURFACE_BLOCK));
    drop(pending);
    worker.hold();
    let accepted = offer();
    if !accepted {
        worker.release();
    }
    assert!(accepted);
    let registered = decoder.surface_unsettled(SURFACE_BLOCK);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    guest.send(&device, buffer_over_pages(obj(1, 11), page));
    guest.send(&device, object_destroy(obj(1, 11)));
    guest.send(&device, block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let release_seqno = guest.seqno;
    guest.send(&device, event_create(obj(2, 15)));
    let other = objects_become(&device, 1);
    let early = guest.event_now();
    worker.release();
    assert!(registered);
    assert!(other, "a different context did not progress");
    assert!(early.is_none(), "release preceded the view");
    let answer = complete_of(&guest.event().expect("release"));
    assert_eq!(answer, (release_seqno, RGFX_STATUS_OK));
    decoder.flush_surfaces();
    assert_eq!(device.decoder_object_count(), 1);
    assert!(!decoder.surface_unsettled(SURFACE_BLOCK));
    assert!(guest.event_now().is_none());
}

/// A warm worker held inside an import that can change guest memory delays
/// its true address, while a different control request completes.
#[test]
fn small_pages_offer_never_answers_a_write_capable_import_early() {
    let (imports, importing) = HeldImports::held();
    crate::platform::fake_imports_write_pages();
    let features = RGFX_FEATURE_IMPORT_ADDRESSES | pages_16k_here();
    let (device, _, _ram, page) = surface_device_importing(8, features, Some(importing));
    let mut guest = Guest::new(&device);
    let decoder = device.control.decoder();
    let worker = decoder.surface_worker();
    worker.submit(7, Box::new(|| {}));
    worker.flush();
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut msg = surface_pages(&device, page, &[(1, 1)]);
    msg.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, msg);
    let seqno = guest.seqno;
    let began = eventually(|| imports.begun() == 1);
    guest.send(&device, event_create(obj(2, 10)));
    let other = objects_become(&device, 1);
    let early = guest.event_now();
    imports.open();
    assert!(began);
    assert!(other, "ring 0 waited for the import");
    assert!(early.is_none());
    let msg = guest.event().expect("pages");
    let answer = RgfxPagesAnswer::read_from_bytes(&msg).unwrap();
    assert_eq!(
        (answer.header.seqno, answer.status, answer.gpu_address),
        (seqno, RGFX_STATUS_OK, 0x6_0000_0000)
    );
    decoder.flush_surfaces();
    assert!(!decoder.surface_unsettled(SURFACE_BLOCK));
    assert!(guest.event_now().is_none());
}

/// A pages block's view, which its first `BUFFER_OVER_PAGES` makes, is made off ring 0's threads:
/// while it is being made, ring 0 goes on with another context's messages, before and after the
/// buffer's context's next messages, an object's create and the buffer's destroy, and the block's
/// `BLOCK_RELEASE`, which wait for it. Each is then carried out as right after the buffer: the view
/// and the buffer are made first, then the create, the destroy and the release, which is answered
#[test]
fn a_pages_block_s_view_is_made_off_ring_0_and_its_context_waits_for_it() {
    let (device, platform, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut pages = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    let worker = device.control.decoder();
    worker.flush_surfaces();
    worker.surface_worker().hold();
    let mark = platform.call_log().mark();

    guest.send(&device, buffer_over_pages(obj(1, 11), 3 * page));
    guest.send(&device, event_create(obj(2, 10)));
    assert!(objects_become(&device, 1), "ring 0 went on past it");
    guest.send(&device, event_create(obj(1, 12)));
    guest.send(&device, object_destroy(obj(1, 11)));
    guest.send(&device, block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let release_seqno = guest.seqno;
    guest.send(&device, event_create(obj(2, 13)));
    assert!(
        objects_become(&device, 2),
        "ring 0 went on with the other context"
    );
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        device.decoder_object_count(),
        2,
        "the buffer's context waits for its view, and no other context"
    );
    let buffers = |sels: &[&str]| {
        sels.iter()
            .filter(|&&s| s == "newBufferWithDescriptor:")
            .count()
    };
    assert_eq!(
        buffers(&platform.call_log().sels_since(mark)),
        0,
        "no view made yet"
    );
    assert!(guest.event_now().is_none(), "nothing answered yet");

    worker.surface_worker().release();
    let release = complete_of(&guest.event().expect("the BLOCK_RELEASE's answer"));
    assert_eq!(release, (release_seqno, RGFX_STATUS_OK));
    assert!(
        objects_become(&device, 3),
        "the three events, the buffer gone"
    );
    worker.flush_surfaces();
    let made = platform.call_log().sels_since(mark);
    assert_eq!(
        buffers(&made),
        2,
        "the view's import and the buffer over it: {made:?}"
    );
    assert_eq!(worker.views_of_surfaces().counts().private, 1);
    assert!(guest.event_now().is_none(), "nothing else answered");
}

/// A command buffer of a context whose no-copy buffer is being made on the surface worker is not
/// answered at its doorbell, though it asks for its `CB_SUBMITTED` and need wait for nothing
/// else: the doorbell write returns with nothing on its queue's ring, and the queue's thread
/// waits for the buffer's make. Once the worker has made it, the queue's thread begins the
/// command buffer and posts its `CB_SUBMITTED`, and it completes
#[test]
fn a_buffer_of_a_context_making_a_pages_buffer_is_not_answered_at_its_doorbell() {
    let (device, platform, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    let (context, queue) = (1, obj(1, 1));
    assert_eq!(
        create_queue(
            &device,
            &mut guest,
            context,
            1,
            (SUBMIT_OFF, COMPLETE_OFF),
            RING_DATA,
            1
        ),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(RING_DATA));
    wait_idle(&device, SUBMIT_OFF);
    ring.arm();
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut pages = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    let worker = device.control.decoder();
    worker.flush_surfaces();
    worker.surface_worker().hold();
    let mark = platform.call_log().mark();

    guest.send(&device, buffer_over_pages(obj(1, 11), 3 * page));
    let handed = eventually(|| {
        device
            .control
            .pages_buffers
            .any(std::iter::once(pages_context(context)))
    });
    assert!(handed, "ring 0 handed the buffer to the worker");
    ring.publish(asking(queue, 100));
    device.mmio_write_taking(RGFX_REG_DOORBELL.into(), SUBMIT_OFF as u32);
    assert!(!ring.has_event(), "not answered at the doorbell");
    std::thread::sleep(Duration::from_millis(50));
    assert!(!ring.has_event(), "the queue's thread waits for the make");
    let buffers = |sels: &[&str]| {
        sels.iter()
            .filter(|&&s| s == "newBufferWithDescriptor:")
            .count()
    };
    assert_eq!(buffers(&platform.call_log().sels_since(mark)), 0);

    worker.surface_worker().release();
    let submitted = ring.event();
    let posted = RgfxCbSubmitted::read_from_bytes(&submitted.expect("a CB_SUBMITTED")).unwrap();
    assert_eq!(
        (posted.header.r#type, posted.cb_obj_id),
        (RGFX_EVT_CB_SUBMITTED, 100)
    );
    let made = platform.call_log().sels_since(mark);
    assert_eq!(
        buffers(&made),
        2,
        "the view's import and the buffer over it, before the command buffer: {made:?}"
    );
    eventually(|| {
        platform.world().complete_all(CompleteOn::Caller);
        ring.has_event()
    });
    let done = ring.event();
    let done = RgfxCbComplete::read_from_bytes(&done.expect("a CB_COMPLETE")).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));
}

/// The submission ring of [`block_buffer_on_a_queue`]'s queue.
const PAGES_QUEUE_SUBMIT: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;

/// [`surface_device`] with context 1's queue 1, its completion ring armed and its service thread
/// asleep, its plain buffer `obj(1, 12)`, and its block at [`SURFACE_BLOCK`] over guest pages 5, 6
/// and 1 with buffer `obj(1, 11)` over the block's first three pages: a pages block
/// (`RGFX_SURFACE_PAGES_PRIVATE`) and a `BUFFER_OVER_PAGES` where `pages`, else an IOSurface's
/// block and a `BUFFER_OVER_SURFACE_PAGES`. The device, its platform, the guest's RAM, the page
/// size, ring 0's guest and the queue's ring.
fn block_buffer_on_a_queue(
    pages: bool,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
    u64,
    Guest,
    QueueRing,
) {
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    const RING_DATA: u32 = 0x1_0000;
    let (device, platform, ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    let rings = (PAGES_QUEUE_SUBMIT, COMPLETE_OFF);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, rings, RING_DATA, 1),
        RGFX_STATUS_OK
    );
    let ring = QueueRing::new(&device, rings.0, rings.1, u64::from(RING_DATA));
    wait_idle(&device, PAGES_QUEUE_SUBMIT);
    ring.arm();
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut message = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    let flags = match pages {
        true => RGFX_SURFACE_PAGES_PRIVATE,
        false => RGFX_SURFACE_PAGES_CACHED,
    };
    message.extend_from_slice(
        RgfxSurfacePagesCache {
            flags,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, message);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    let over = match pages {
        true => buffer_over_pages(obj(1, 11), 3 * page),
        false => buffer_over_surface_pages(obj(1, 11), 3 * page),
    };
    guest.send(&device, over);
    guest.send(&device, buffer_create(obj(1, 12)));
    carried_out_of(&device, &mut guest, 1);
    (device, platform, ram, page, guest, ring)
}

/// Command buffer 100 on context 1's queue 1, at seqno 1 of its ring: a blit pass that fills the
/// plain buffer of [`block_buffer_on_a_queue`].
fn filling_buffer() -> Vec<u8> {
    use reims_vgpu_graphics::ops::blit::{RGFX_OP_BLIT_FILL_BUFFER, RgfxBlitOpFillBuffer};
    use reims_vgpu_graphics::ops::{RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END};
    let fill = RgfxBlitOpFillBuffer {
        buffer_obj_id: obj(1, 12),
        range_location: 0,
        range_length: 0x100,
        value: 7,
        ..RgfxBlitOpFillBuffer::default()
    };
    let ops = [
        op_of(RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
        op_of(RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()),
        op_of(RGFX_OP_ENCODER_END, &[]),
    ];
    let ops: Vec<(u16, &[u8])> = ops.iter().map(|(tag, body)| (*tag, &body[..])).collect();
    at_seqno(command_buffer_of(obj(1, 1), 100, &ops), 1)
}

/// A block's `BLOCK_RELEASE` is answered only after the command buffers its context's queues
/// published before it, a pages block's and an IOSurface's alike. A buffer is published on the
/// queue's ring, its doorbell not yet rung, as ring 0 carries out the destroy of the buffer over
/// the block and then the block's release: the table keeps the destroyed buffer for the buffer
/// published before it (its work may reach the block's pages through the destroyed object, a
/// pages block's buffer by its GPU address, a texture over a surface's shape in place over its
/// pages by its resource index, which the fill here stands for), and the release's refusal does
/// not see it, so the release is answered OK; the kext unwires the block's pages at that answer.
/// So the answer comes after the buffer's work: its fill encoded and committed, then its
/// completion, then the answer
#[test]
fn a_block_s_release_is_answered_after_a_buffer_published_before_it() {
    for pages in [true, false] {
        a_release_is_answered_after_a_buffer_published_before_it(pages);
    }
}

/// [`a_block_s_release_is_answered_after_a_buffer_published_before_it`] for a pages block where
/// `pages`, else for an IOSurface's block.
fn a_release_is_answered_after_a_buffer_published_before_it(pages: bool) {
    const FILL: &str = "fillBuffer:range:value:";
    let (device, platform, _ram, _page, mut guest, mut ring) = block_buffer_on_a_queue(pages);
    let committed_before = platform.world().committed().len();
    ring.publish(filling_buffer());
    guest.send(&device, object_destroy(obj(1, 11)));
    guest.send(&device, block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let release_seqno = guest.seqno;
    let (mut order, mut answers) = (Vec::new(), Vec::new());
    // Ring 0 is done with the release long before the buffer is begun.
    for _ in 0..100 {
        note_answer(&mut guest, &mut answers, &mut order);
        std::thread::sleep(Duration::from_millis(1));
    }
    device.mmio_write(RGFX_REG_DOORBELL.into(), PAGES_QUEUE_SUBMIT as u32);
    let committed = eventually(|| platform.world().committed().len() == committed_before + 1);
    assert!(committed, "the buffer was never committed");
    assert_eq!(platform.call_log().count(FILL), 1, "its fill");
    note_answer(&mut guest, &mut answers, &mut order);
    order.push("fill");
    note_answer(&mut guest, &mut answers, &mut order);
    assert!(
        complete_until_event(&platform, &mut ring),
        "the buffer never completed"
    );
    let done = RgfxCbComplete::read_from_bytes(&ring.event().expect("a CB_COMPLETE")).unwrap();
    assert_eq!((done.cb_obj_id, done.status), (100, RGFX_CB_OK));
    order.push("complete");
    if answers.is_empty() {
        let event = guest.event().expect("the BLOCK_RELEASE's answer");
        answers.push(complete_of(&event));
        order.push("answer");
    }
    assert_eq!(answers, [(release_seqno, RGFX_STATUS_OK)], "pages: {pages}");
    assert_eq!(
        order,
        ["fill", "complete", "answer"],
        "the release's answer and the work of the buffer published before it, pages: {pages}"
    );
    assert!(guest.event_now().is_none(), "nothing else answered");
}

/// Notes the event ring 0's guest has now, where it has one: a `COMPLETE` into `answers`, and an
/// answer into `order`.
fn note_answer(guest: &mut Guest, answers: &mut Vec<(u64, u32)>, order: &mut Vec<&str>) {
    if let Some(event) = guest.event_now() {
        answers.push(complete_of(&event));
        order.push("answer");
    }
}

/// A block's `BLOCK_RELEASE` that waits for a command buffer its context's queue published before
/// it, never begun, is answered once the queue is gone, by its destroy or by its context's close,
/// as a process's death ends its queues: none of the buffer runs after that. The buffer is never
/// committed. So for a pages block and for an IOSurface's
#[test]
fn a_block_s_release_is_answered_once_the_queue_of_a_buffer_it_waits_for_is_gone() {
    for (close, pages) in [(false, true), (true, true), (false, false), (true, false)] {
        let (device, platform, _ram, _page, mut guest, mut ring) = block_buffer_on_a_queue(pages);
        let committed_before = platform.world().committed().len();
        ring.publish(filling_buffer());
        guest.send(&device, object_destroy(obj(1, 11)));
        guest.send(&device, block_release(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
        let release_seqno = guest.seqno;
        assert!(guest.quiet_for(50), "answered with the buffer waited for");
        let gone = if close {
            context_close(1)
        } else {
            object_destroy(obj(1, 1))
        };
        guest.send(&device, gone);
        let gone_seqno = guest.seqno;
        let mut answers = Vec::new();
        let wanted = if close { 2 } else { 1 };
        while answers.len() < wanted {
            let event = guest.event().expect("the BLOCK_RELEASE's answer");
            answers.push(complete_of(&event));
        }
        answers.sort_unstable();
        let mut expected = vec![(release_seqno, RGFX_STATUS_OK)];
        if close {
            expected.push((gone_seqno, RGFX_STATUS_OK));
        }
        assert_eq!(answers, expected, "close: {close}, pages: {pages}");
        assert_eq!(
            platform.world().committed().len(),
            committed_before,
            "the buffer ran"
        );
    }
}

/// A `SURFACE_PAGES` of context `context`'s block at `block` (of [`SURFACE_BLOCK_SIZE`] bytes) of
/// `runs`, given as (page, pages) of guest RAM, written into the block's second half here.
fn surface_pages_of(
    device: &GraphicsDevice<FakePlatform>,
    context: u32,
    block: u64,
    page: u64,
    runs: &[(u64, u64)],
) -> Vec<u8> {
    let runs: Vec<RgfxPageRun> = runs
        .iter()
        .map(|&(at, n)| RgfxPageRun {
            address: SURFACE_RAM + at * page,
            length: n * page,
        })
        .collect();
    let runs_offset = block + SURFACE_BLOCK_SIZE / 2;
    // SAFETY: the runs lie in the block, in the device's region, mapped while it lives; nothing of
    // the host's writes them.
    unsafe {
        std::ptr::copy_nonoverlapping(
            runs.as_bytes().as_ptr(),
            device.region_base().add(runs_offset as usize),
            runs.as_bytes().len(),
        );
    }
    RgfxSurfacePages {
        header: RgfxMsgHeader::of(RGFX_CMD_SURFACE_PAGES, 0, 0),
        context,
        run_count: runs.len() as u32,
        block_offset: block,
        block_size: SURFACE_BLOCK_SIZE,
        runs_offset,
        length: runs.iter().map(|r| r.length).sum(),
    }
    .as_bytes()
    .to_vec()
}

/// A close lets go of its pages blocks' views with no lock held. While the platform takes long
/// to let go of a view's import of the guest's pages (held here, as a driver's unpin of them), a
/// `SURFACE_PAGES` of another context's block is answered; the close is answered once the import
/// is let go of.
#[test]
fn a_close_s_slow_release_of_a_pages_view_holds_up_no_other_context_s_pages() {
    let (device, platform, _ram, page) = surface_device(8);
    let mut guest = Guest::new(&device);
    guest.send(&device, block_grant(1, SURFACE_BLOCK, SURFACE_BLOCK_SIZE));
    let mut pages = surface_pages(&device, page, &[(5, 2), (1, 1)]);
    pages.extend_from_slice(
        RgfxSurfacePagesCache {
            flags: RGFX_SURFACE_PAGES_PRIVATE,
            reserved_04: 0,
        }
        .as_bytes(),
    );
    guest.send(&device, pages);
    let pages_seqno = guest.seqno;
    let answer = complete_of(&guest.event().expect("the SURFACE_PAGES' answer"));
    assert_eq!(answer, (pages_seqno, RGFX_STATUS_OK));
    guest.send(&device, buffer_over_pages(obj(1, 11), 3 * page));
    guest.send(&device, object_destroy(obj(1, 11)));
    guest.send(&device, event_create(obj(1, 12)));
    assert!(objects_become(&device, 1), "the buffer made and gone");
    let worker = device.control.decoder();
    worker.flush_surfaces();
    assert_eq!(worker.views_of_surfaces().counts().private, 1);
    let world = platform.world();
    // The buffer over the view goes once the walks and workers that saw it let it go.
    let mut imports = world.live("MTLBuffer");
    eventually(|| {
        imports = world.live("MTLBuffer");
        imports.len() == 1
    });
    assert_eq!(imports.len(), 1, "the view's import alone: {imports:?}");
    let release = HeldCall::new();
    world.hold_at_release(imports[0], release.clone());
    // The other context's first message, before the close: a context's first message waits for
    // every close not yet carried out.
    const OTHER: u64 = SURFACE_BLOCK + 0x10_0000;
    guest.send(&device, block_grant(2, OTHER, SURFACE_BLOCK_SIZE));

    guest.send(&device, context_close(1));
    let close = guest.seqno;
    assert!(
        release.reached(Duration::from_secs(2)),
        "the close let go of the view's import"
    );
    guest.send(
        &device,
        named_cached(surface_pages_of(&device, 2, OTHER, page, &[(3, 1)])),
    );
    let other = guest.seqno;
    let answer = complete_of(
        &guest
            .event()
            .expect("the other context's SURFACE_PAGES' answer"),
    );
    assert_eq!(answer, (other, RGFX_STATUS_OK));
    assert!(guest.event_now().is_none(), "the close is not answered yet");

    release.open();
    let answer = complete_of(&guest.event().expect("the close's answer"));
    assert_eq!(answer, (close, RGFX_STATUS_OK));
    assert!(
        !world.live("MTLBuffer").contains(&imports[0]),
        "the close let go of the view's import"
    );
}

/// A shared block's `BLOCK_RELEASE` posted behind an earlier holder's `CONTEXT_CLOSE` waits only
/// for the close to take the holder's objects out of the tables: while the platform takes long to
/// let go of one (held here), the release is answered, and so is a later message of the releasing
/// context's, which its lane carries out behind the release. The close is answered once the
/// object is let go of, as the kext gives the holder's texture resource ids and GPU addresses out
/// again at the answer. A compositor that releases a surface's block an app shared with it, right
/// after the app quits, does not wait out the app's releases.
#[test]
fn a_shared_block_s_release_behind_a_holder_s_close_waits_for_none_of_its_releases() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    const SIZE: u64 = 0x1_0000;
    guest.send(&device, block_share(1, BLOCK, SIZE, true));
    guest.send(&device, block_share(2, BLOCK, SIZE, true));
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK
    );
    let world = platform.world();
    let samplers = world.live("MTLSamplerState");
    assert_eq!(samplers.len(), 1, "{samplers:?}");
    let release = HeldCall::new();
    world.hold_at_release(samplers[0], release.clone());

    guest.send(&device, context_close(1));
    let close = guest.seqno;
    assert!(
        release.reached(Duration::from_secs(2)),
        "the close let go of the sampler"
    );
    guest.send(&device, block_release(2, BLOCK, SIZE));
    let block = guest.seqno;
    guest.send(&device, sampler_create(obj(2, 4)));
    let later = guest.seqno;
    let answered: Vec<(u32, u64, u32)> = events(&mut guest, 2)
        .into_iter()
        .map(|(r#type, bytes)| match r#type {
            RGFX_EVT_COMPLETE => {
                let (seqno, status) = complete_of(&bytes);
                (r#type, seqno, status)
            }
            _ => {
                let state = RgfxSamplerState::read_from_bytes(&bytes).unwrap();
                (r#type, state.header.seqno, state.status)
            }
        })
        .collect();
    assert_eq!(
        answered,
        [
            (RGFX_EVT_COMPLETE, block, RGFX_STATUS_OK),
            (RGFX_EVT_SAMPLER_STATE, later, RGFX_STATUS_OK),
        ]
    );
    assert!(quiet(&guest), "the close answered before its release");

    release.open();
    let answer = complete_of(&guest.event().expect("the close's answer"));
    assert_eq!(answer, (close, RGFX_STATUS_OK));
}

/// A reset waits for the closes before it to let go of their objects, as the guest's driver,
/// starting again, may take the texture resource ids and GPU addresses they held at once: while
/// the platform takes long to let go of a closed context's object (held here), the reset drops
/// no other context's objects, and it does once the object is let go of.
#[test]
fn a_reset_waits_for_a_close_s_slow_release() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(1, 4)),
        RGFX_STATUS_OK
    );
    let world = platform.world();
    let samplers = world.live("MTLSamplerState");
    assert_eq!(samplers.len(), 1, "{samplers:?}");
    let release = HeldCall::new();
    world.hold_at_release(samplers[0], release.clone());
    assert_eq!(
        sampler_answered(&device, &mut guest, obj(2, 4)),
        RGFX_STATUS_OK
    );
    guest.send(&device, context_close(1));
    assert!(
        release.reached(Duration::from_secs(2)),
        "the close let go of the sampler"
    );
    assert_eq!(device.decoder_object_count(), 1, "context 2's sampler");

    device.reset();
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        device.decoder_object_count(),
        1,
        "the reset went on before the close let go of its sampler"
    );
    release.open();
    eventually(|| device.decoder_object_count() == 0);
    assert_eq!(
        device.decoder_object_count(),
        0,
        "the reset left context 2's sampler"
    );
    // The reset takes a context's objects out of the tables first and lets go of them after
    // (`GraphicsDecoder::drop_context`), so the count reaches 0 before the platform's releases return.
    eventually(|| world.live("MTLSamplerState").is_empty());
    assert!(world.live("MTLSamplerState").is_empty());
}

/// A colour matrix of `rows` for display 0's transaction 1, in one `DISPLAY_COLOR` part.
fn color_matrix(rows: [[f32; 4]; 3]) -> Vec<u8> {
    let mut bytes = RgfxDisplayColor {
        header: RgfxMsgHeader {
            r#type: RGFX_CMD_DISPLAY_COLOR,
            size: 40 + 16 * 3,
            seqno: 0,
        },
        display: 0,
        transaction_id: 1,
        stage: RGFX_COLOR_MATRIX,
        entry_count: 3,
        first_entry: 0,
        part_entries: 3,
    }
    .as_bytes()
    .to_vec();
    for row in rows {
        let [x, y, z, w] = row.map(f32::to_bits);
        bytes.extend_from_slice(RgfxColorEntry { x, y, z, w }.as_bytes());
    }
    bytes
}

/// On the Vulkan platform, a display colour of the identity matrix reads as no colour: the
/// bytes of a scanout of the display's mode as the guest wrote them, its alpha included (a colour
/// pass would make it opaque), with each of blue, green and red taking all 256 values in its first
/// rows; a matrix off the identity still draws through the colour, which swaps red and blue here
/// and makes every pixel opaque
#[test]
fn on_vulkan_an_identity_colour_matrix_reads_as_no_colour() {
    let platform = crate::singleton::platform();
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: None,
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(platform, config).unwrap();
    // The pattern's 256 × 4 pixels at the top left of a scanout of the mode's size.
    let (width, height, stride) = (256usize, 4usize, 1920 * 4usize);
    let pixel = |x: usize, y: usize| -> [u8; 4] {
        let x = x as u8;
        let y = y as u8;
        [x, x.wrapping_mul(37).wrapping_add(y), 255 - x, x ^ 0x5a ^ y]
    };
    // SAFETY: the scanout lies in the device's region, mapped while the device lives.
    unsafe {
        let base = device.region_base().add(RGFX_ALLOCATIONS_OFFSET as usize);
        for y in 0..height {
            for x in 0..width {
                let p = pixel(x, y);
                std::ptr::copy_nonoverlapping(p.as_ptr(), base.add(y * stride + x * 4), 4);
            }
        }
    }
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(
        answered(&device, &mut guest, set_scanout(1920, 1080, 1920 * 4)),
        RGFX_STATUS_OK
    );
    let keep = || {
        let mut present = RgfxPresentSurface::read_from_bytes(&present_surface(0)).unwrap();
        present.flags = RGFX_PRESENT_KEEP;
        present.as_bytes().to_vec()
    };
    let read = || {
        let (size, dst) = read_of(&device, 0).unwrap();
        assert_eq!(size, (1920, 1080));
        (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| <[u8; 4]>::try_from(&dst[(y * 1920 + x) * 4..][..4]).unwrap())
            .collect::<Vec<_>>()
    };
    let guest_pixels: Vec<[u8; 4]> = (0..height)
        .flat_map(|y| (0..width).map(move |x| pixel(x, y)))
        .collect();
    assert_eq!(read(), guest_pixels, "with no colour");

    guest.send(
        &device,
        color_matrix([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, -0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]),
    );
    assert_eq!(answered(&device, &mut guest, keep()), RGFX_STATUS_OK);
    assert!(device.control.presented[0].color().1.is_identity());
    assert_eq!(read(), guest_pixels, "with the identity matrix");

    guest.send(
        &device,
        color_matrix([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ]),
    );
    assert_eq!(answered(&device, &mut guest, keep()), RGFX_STATUS_OK);
    let swapped: Vec<[u8; 4]> = guest_pixels
        .iter()
        .map(|&[b, g, r, _]| [r, g, b, 0xff])
        .collect();
    assert_eq!(read(), swapped, "with red and blue swapped");
}

/// A `SET_SCANOUT` of display 0: `width` × `height` pixels, `stride` bytes a row, at the region's
/// allocations.
fn set_scanout(width: u32, height: u32, stride: u32) -> Vec<u8> {
    RgfxSetScanout {
        header: RgfxMsgHeader::of(RGFX_CMD_SET_SCANOUT, 0, 0),
        display: 0,
        width,
        height,
        stride,
        offset: RGFX_ALLOCATIONS_OFFSET,
    }
    .as_bytes()
    .to_vec()
}

/// The size and the pixels of a new frame of display `display`, as the host reads it
/// ([`GraphicsDevice::display_frame_at`]).
fn read_of<P: ApiPlatform>(
    device: &GraphicsDevice<P>,
    display: u32,
) -> Result<((u32, u32), Vec<u8>), Error> {
    let frame = device.display_frame_at(display, 0)?;
    let frame = frame.expect("a frame for a host that names none");
    Ok((frame.size(), frame.pixels().to_vec()))
}

/// The host's read of the display has the display's mode, 1920 × 1080 without a window. With no
/// scanout the display shows black, and the read draws nothing. With one of the mode's size, the
/// read samples it into its texture of the mode's size, kept from the read before, through a
/// texture over its pixels, as the window draws it, and waits for that draw and the copy of the
/// texture into the frame, its one copy. A smaller scanout, a smaller mode's, is sampled over the
/// whole texture the same way, through a texture over its pixels of its own shape. A presented
/// surface is drawn into the read's texture in place of the scanout: this one, smaller than the
/// mode, sampled over it through the display's view of it. The guest is told nothing of any read
#[test]
fn a_read_of_the_display_draws_what_it_shows() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let log = platform.call_log();
    let mode = (1920, 1080);
    let length = 1920 * 1080 * 4;

    let mark = log.mark();
    let (size, pixels) = read_of(&device, 0).unwrap();
    assert_eq!((size, pixels.len()), (mode, length));
    assert!(pixels.chunks(4).all(|p| p == [0, 0, 0, 0xff]), "not black");
    let sels = log.sels_since(mark);
    assert!(!sels.contains(&"commit"), "a read of nothing drew");
    assert_eq!(
        sels.iter()
            .filter(|s| **s == "newTextureWithDescriptor:")
            .count(),
        1,
        "the read's texture"
    );

    let (mut guest, _ring) = surface_and_queue(&device);
    assert_eq!(
        answered(&device, &mut guest, set_scanout(1920, 1080, 1920 * 4)),
        RGFX_STATUS_OK
    );
    let mark = log.mark();
    assert_eq!(read_of(&device, 0).unwrap().0, mode);
    let sels = log.sels_since(mark);
    let count = |sel: &str| sels.iter().filter(|s| **s == sel).count();
    assert_eq!(
        count("newTextureWithDescriptor:"),
        0,
        "a read of the same size made a texture"
    );
    assert_eq!(count(BLIT_ENCODER), 1, "the copy into the frame");
    assert_eq!(count(TEXTURE_OVER_BUFFER), 1, "the texture over its pixels");
    assert_eq!(count("renderCommandEncoderWithDescriptor:"), 1);
    assert_eq!(count("commit"), 1);
    assert_eq!(count("waitUntilCompleted"), 1);
    assert!(quiet(&guest), "a read told the guest something");

    assert_eq!(
        answered(&device, &mut guest, set_scanout(64, 32, 256)),
        RGFX_STATUS_OK
    );
    let mark = log.mark();
    assert_eq!(read_of(&device, 0).unwrap().0, mode);
    let sels = log.sels_since(mark);
    let count = |sel: &str| sels.iter().filter(|s| **s == sel).count();
    assert_eq!(count(BLIT_ENCODER), 1, "the copy into the frame");
    assert_eq!(count(TEXTURE_OVER_BUFFER), 1, "the texture over its pixels");
    assert_eq!(count("renderCommandEncoderWithDescriptor:"), 1);
    assert_eq!(count("commit"), 1);
    assert_eq!(count("waitUntilCompleted"), 1);
    assert!(quiet(&guest), "a read told the guest something");

    assert_eq!(
        answered(&device, &mut guest, present_surface(0x77)),
        RGFX_STATUS_OK
    );
    let (surface, view, _) = device.control.presented[0].shown().unwrap();
    let mark = log.mark();
    assert_eq!(read_of(&device, 0).unwrap().0, mode);
    let sels = log.sels_since(mark);
    let count = |sel: &str| sels.iter().filter(|s| **s == sel).count();
    assert_eq!(count(BLIT_ENCODER), 1, "the copy into the frame");
    assert!(!sels.contains(&TEXTURE_OVER_BUFFER));
    let viewed = view.made().expect("the display's view of the surface");
    assert_ne!(viewed.id(), surface.id());
    let drawn: Vec<_> = (log.since(mark).into_iter())
        .filter(|c| c.sel == "setFragmentTexture:atIndex:")
        .map(|c| c.args[0].clone())
        .collect();
    assert_eq!(drawn, [Arg::obj(viewed)]);
    assert!(quiet(&guest), "a read told the guest something");
}

/// `newTextureWithDescriptor:offset:bytesPerRow:`, a texture over a buffer's bytes: the one over
/// the scanout's pixels, which a draw of the display samples.
const TEXTURE_OVER_BUFFER: &str = "newTextureWithDescriptor:offset:bytesPerRow:";

/// Where the platform refuses a pass or a command of a read's draw with no death (the fake's nil:
/// the pass that samples a scanout of the mode's size over the texture, then its draw; and so
/// for a smaller scanout and a smaller presented surface), the read fails as a refused
/// draw does, with nothing committed: it never answers the last read's pixels, which its texture
/// holds. The next read, refused nothing, draws and reads again
#[test]
fn a_read_whose_draw_the_platform_refuses_fails() {
    use reims_vgpu_vulkan::core::testkit::Step;
    const PASS: &str = "renderCommandEncoderWithDescriptor:";
    const DRAW: &str = "drawPrimitives:vertexStart:vertexCount:";
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let log = platform.call_log();
    let (mut guest, _ring) = surface_and_queue(&device);
    for (shown, message, refusals) in [
        (
            "the mode's scanout, sampled",
            set_scanout(1920, 1080, 1920 * 4),
            &[PASS, DRAW][..],
        ),
        (
            "a smaller scanout, sampled",
            set_scanout(64, 32, 256),
            &[PASS, DRAW][..],
        ),
        (
            "a smaller presented surface, sampled",
            present_surface(0x77),
            &[PASS, DRAW][..],
        ),
    ] {
        assert_eq!(answered(&device, &mut guest, message), RGFX_STATUS_OK);
        assert!(read_of(&device, 0).is_ok(), "{shown}: the first");
        for refused in refusals {
            platform.script().push(refused, Step::Nil);
            let mark = log.mark();
            let read = read_of(&device, 0);
            assert_eq!(read, Err(Error::Metal), "{shown}: {refused}");
            let sels = log.sels_since(mark);
            assert!(sels.contains(refused), "{shown}: {sels:?}");
            assert!(!sels.contains(&"commit"), "{shown}: {refused}: {sels:?}");
        }
        let mark = log.mark();
        assert!(read_of(&device, 0).is_ok(), "{shown}: the last");
        assert!(log.sels_since(mark).contains(&"commit"), "{shown}");
    }
    assert!(quiet(&guest), "a read told the guest something");
}

/// While the display's panel is off (`SET_DISPLAY_POWER`), a read of the display clears its
/// texture to black and reads neither the scanout nor the presented surface; the guest's presents
/// are answered as with the panel on. Once the panel is on, the read draws the presented surface
/// again, sampled through the display's view of it, as it is smaller than the display's mode.
/// The guest is told nothing of any read
#[test]
fn a_read_of_the_display_is_black_while_its_panel_is_off() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    platform.world().set_auto_complete(Some(CompleteOn::Thread));
    let log = platform.call_log();
    let (mut guest, _ring) = surface_and_queue(&device);
    assert_eq!(
        answered(&device, &mut guest, set_scanout(64, 32, 256)),
        RGFX_STATUS_OK
    );
    assert_eq!(
        answered(&device, &mut guest, present_surface(0x77)),
        RGFX_STATUS_OK
    );
    assert_eq!(
        answered(&device, &mut guest, display_power(0)),
        RGFX_STATUS_OK
    );
    assert_eq!(
        answered(&device, &mut guest, present_surface(0x77)),
        RGFX_STATUS_OK,
        "a present while the panel is off"
    );
    let mark = log.mark();
    assert_eq!(read_of(&device, 0).unwrap().0, (1920, 1080));
    let sels = log.sels_since(mark);
    let count = |sel: &str| sels.iter().filter(|s| **s == sel).count();
    assert_eq!(count(BLIT_ENCODER), 1, "the copy into the frame");
    assert_eq!(count("renderCommandEncoderWithDescriptor:"), 1, "the clear");
    assert_eq!(count("commit"), 1);
    assert_eq!(count("waitUntilCompleted"), 1);
    assert!(quiet(&guest), "a read told the guest something");

    assert_eq!(
        answered(&device, &mut guest, display_power(1)),
        RGFX_STATUS_OK
    );
    let mark = log.mark();
    assert_eq!(read_of(&device, 0).unwrap().0, (1920, 1080));
    let (_, view, _) = device.control.presented[0].shown().unwrap();
    let viewed = view.made().expect("the display's view of the surface");
    let drawn: Vec<_> = (log.since(mark).into_iter())
        .filter(|c| c.sel == "setFragmentTexture:atIndex:")
        .map(|c| c.args[0].clone())
        .collect();
    assert_eq!(drawn, [Arg::obj(viewed)]);
    assert!(quiet(&guest), "a read told the guest something");
}

/// On the Vulkan platform, the read gives the guest's pixels: a scanout of the display's mode
/// reads as the guest wrote it, B, G, R and A, pixel for pixel. A smaller scanout, a smaller
/// mode's, is drawn scaled over the whole read: each of the read's corners is the scanout's corner
/// pixel, alpha included, and no pixel is the black of a read with nothing to show. While the
/// display's panel is off the read is black all over, and once it is on the scanout shows again
#[test]
fn on_vulkan_a_read_of_the_display_gives_the_scanout_s_pixels() {
    let platform = crate::singleton::platform();
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: None,
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(platform, config).unwrap();
    let write =
        |width: usize, height: usize, stride: usize, pixel: &dyn Fn(usize, usize) -> [u8; 4]| {
            // SAFETY: the scanout lies in the device's region, mapped while the device lives.
            unsafe {
                let base = device.region_base().add(RGFX_ALLOCATIONS_OFFSET as usize);
                for y in 0..height {
                    for x in 0..width {
                        let p = pixel(x, y);
                        std::ptr::copy_nonoverlapping(p.as_ptr(), base.add(y * stride + x * 4), 4);
                    }
                }
            }
        };
    let full = |x: usize, y: usize| [x as u8, y as u8, (x ^ y) as u8, 0xff - x as u8];
    write(1920, 1080, 1920 * 4, &full);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    assert_eq!(
        answered(&device, &mut guest, set_scanout(1920, 1080, 1920 * 4)),
        RGFX_STATUS_OK
    );
    let read = || {
        let (size, pixels) = read_of(&device, 0).unwrap();
        assert_eq!((size, pixels.len()), ((1920, 1080), 1920 * 1080 * 4));
        pixels
    };
    let dst = read();
    let unlike = (0..1080)
        .flat_map(|y| (0..1920).map(move |x| (x, y)))
        .find(|&(x, y)| dst[(y * 1920 + x) * 4..][..4] != full(x, y));
    assert_eq!(unlike, None, "the first pixel unlike the guest's");

    // A smaller mode's scanout, 64 × 32 pixels at 256 bytes a row, none of them black.
    let small = |x: usize, y: usize| [(x * 4 + 1) as u8, (y * 8 + 1) as u8, 0x80, 0xff - x as u8];
    write(64, 32, 256, &small);
    assert_eq!(
        answered(&device, &mut guest, set_scanout(64, 32, 256)),
        RGFX_STATUS_OK
    );
    let filled = |dst: &[u8], when: &str| {
        let at = |x: usize, y: usize| &dst[(y * 1920 + x) * 4..][..4];
        for ((x, y), (sx, sy)) in [
            ((0, 0), (0, 0)),
            ((1919, 0), (63, 0)),
            ((0, 1079), (0, 31)),
            ((1919, 1079), (63, 31)),
        ] {
            assert_eq!(at(x, y), small(sx, sy), "({x}, {y}) {when}");
        }
        assert!(
            dst.chunks(4).all(|p| p != [0, 0, 0, 0xff]),
            "black in the read {when}"
        );
    };
    filled(&read(), "at the smaller mode");

    assert_eq!(
        answered(&device, &mut guest, display_power(0)),
        RGFX_STATUS_OK
    );
    assert!(
        read().chunks(4).all(|p| p == [0, 0, 0, 0xff]),
        "a read while the panel is off is not black"
    );
    assert_eq!(
        answered(&device, &mut guest, display_power(1)),
        RGFX_STATUS_OK
    );
    filled(&read(), "once the panel is on");
}

/// The pixel the odd-width reads put at `(x, y)`, B, G, R and A: no two alike within 7 rows
fn odd_width_pixel(x: usize, y: usize) -> [u8; 4] {
    let v = x * 7 + y * 131;
    [v as u8, (v >> 8) as u8, (x ^ y) as u8, 0xff]
}

/// How a read of `width` × `height` pixels, rows of `width * 4` bytes, differs from `want`: the
/// count and the first, or `None` where every pixel is `want`'s
fn read_differs(
    dst: &[u8],
    (width, height): (usize, usize),
    want: impl Fn(usize, usize) -> [u8; 4],
) -> Option<String> {
    let got = |x: usize, y: usize| <[u8; 4]>::try_from(&dst[(y * width + x) * 4..][..4]).unwrap();
    let differ: Vec<(usize, usize)> = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .filter(|&(x, y)| got(x, y) != want(x, y))
        .collect();
    let &(x, y) = differ.first()?;
    Some(format!(
        "{} pixels differ, the first at ({x}, {y}): {:?} for {:?}",
        differ.len(),
        got(x, y),
        want(x, y)
    ))
}

/// On the Vulkan platform, a read at a mode of the scanout's size, as a window that size reads,
/// gives the guest's pixels row for row at widths that are not a multiple of 4, with rows of the
/// width's bytes or padded to 64 or 256 bytes: through no colour (the blit), a matrix that swaps
/// red and blue (the colour's fragment), and a post-gamma ramp that inverts every channel (the
/// table's fragment)
#[test]
fn on_vulkan_a_read_at_an_odd_width_gives_the_scanout_row_for_row() {
    let platform = crate::singleton::platform();
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks::default(),
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(platform, config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let keep = || {
        let mut present = RgfxPresentSurface::read_from_bytes(&present_surface(0)).unwrap();
        present.flags = RGFX_PRESENT_KEEP;
        present.as_bytes().to_vec()
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    let swap = [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ];
    // Each colour's name, its messages, and what it makes of a pixel.
    type Colour = (&'static str, Vec<Vec<u8>>, fn([u8; 4]) -> [u8; 4]);
    let colours: [Colour; 3] = [
        ("no colour", vec![], |p| p),
        (
            "red and blue swapped",
            vec![color_matrix(swap)],
            |[b, g, r, _]| [r, g, b, 0xff],
        ),
        (
            "inverted by a ramp",
            vec![
                color_matrix(identity),
                display_color_entries(RGFX_COLOR_POST_GAMMA, &[[1.0; 3], [0.0; 3]]),
            ],
            |[b, g, r, _]| [255 - b, 255 - g, 255 - r, 0xff],
        ),
    ];
    let height = 7usize;
    let mut wrong = Vec::new();
    for (width, stride) in [
        (3662usize, 3662usize * 4),
        (3662, 14656),
        (3662, 14848),
        (1831, 7360),
        (1001, 1001 * 4),
    ] {
        // SAFETY: the scanout lies in the device's region, mapped while the device lives.
        unsafe {
            let base = device.region_base().add(RGFX_ALLOCATIONS_OFFSET as usize);
            for y in 0..height {
                for x in 0..width {
                    let p = odd_width_pixel(x, y);
                    std::ptr::copy_nonoverlapping(p.as_ptr(), base.add(y * stride + x * 4), 4);
                }
            }
        }
        let scanout = set_scanout(width as u32, height as u32, stride as u32);
        assert_eq!(answered(&device, &mut guest, scanout), RGFX_STATUS_OK);
        let mode = Mode {
            width: width as u32,
            height: height as u32,
            refresh_mhz: 60_000,
            scale_120ths: 0,
        };
        let read = device.reads[0].at_screen(Arc::new(reims_vgpu_graphics::FixedScreen(mode)));
        for (name, messages, want) in &colours {
            if !messages.is_empty() {
                for m in messages {
                    guest.send(&device, m.clone());
                }
                assert_eq!(answered(&device, &mut guest, keep()), RGFX_STATUS_OK);
            }
            let frame = read.frame(0, false).unwrap().unwrap();
            assert!(!frame.in_host_memory());
            assert_eq!(frame.size(), (width as u32, height as u32));
            let expected = |x: usize, y: usize| want(odd_width_pixel(x, y));
            if let Some(differ) = read_differs(frame.pixels(), (width, height), expected) {
                wrong.push(format!(
                    "{width} wide, rows of {stride} bytes, {name}: {differ}"
                ));
            }
        }
        // No colour again for the next scanout.
        guest.send(&device, color_matrix(identity));
        guest.send(&device, display_color_entries(RGFX_COLOR_POST_GAMMA, &[]));
        assert_eq!(answered(&device, &mut guest, keep()), RGFX_STATUS_OK);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// On the Vulkan platform, a presented IOSurface at a width that is not a multiple of 4, its rows
/// padded to 64 bytes as a guest's IOSurface rows are, reads row for row at a mode of its size,
/// rendered to (shadowed) and read only (in place): copied as the guest wrote it with no colour,
/// and drawn through a matrix that swaps red and blue
#[test]
fn on_vulkan_a_presented_surface_at_an_odd_width_reads_row_for_row() {
    const RING_DATA: u32 = 0x1_0000;
    let platform = crate::singleton::platform();
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks::default(),
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(platform, config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let span = u64::from(RGFX_RING_HEADER_SIZE + RING_DATA);
    guest.send(&device, block_grant(1, SUBMIT, span));
    guest.send(&device, block_grant(1, COMPLETE, span));
    let create = queue_create(1, 1, SUBMIT, COMPLETE, RING_DATA, 0);
    assert_eq!(answered(&device, &mut guest, create), RGFX_STATUS_OK);
    guest.send(&device, resource_id_chunk(1, 0));
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    let swap = [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ];
    let height = 16usize;
    let sizes = [(3662usize, 14656usize), (1831, 7360), (1001, 4032)];
    // MTLTextureUsageShaderRead | RenderTarget, then ShaderRead alone.
    let cases = [5u32, 1]
        .into_iter()
        .flat_map(|usage| sizes.map(|s| (s, usage)));
    let mut wrong = Vec::new();
    let mut at = BLOCK;
    for (i, ((width, stride), usage)) in cases.enumerate() {
        let n = i as u64;
        let length = ((stride * height) as u64).next_multiple_of(0x1_0000);
        guest.send(&device, block_grant(1, at, length));
        guest.send(
            &device,
            buffer_over_host_memory(obj(1, 10 + 2 * n), at, length),
        );
        // The buffer's import may write the first byte of a page back as it found it
        // (`ApiPlatform::imports_write_pages`), so the pixels come after it.
        carried_out_of(&device, &mut guest, 1);
        // SAFETY: the surface lies in the block just granted, in the device's region.
        unsafe {
            let base = device.region_base().add(at as usize);
            for y in 0..height {
                for x in 0..width {
                    let p = odd_width_pixel(x, y);
                    std::ptr::copy_nonoverlapping(p.as_ptr(), base.add(y * stride + x * 4), 4);
                }
            }
        }
        let (create, _) = RgfxTextureCreate::read_from_prefix(&texture_create(0, 0)).unwrap();
        let id = 0x100 + i as u32;
        let mut texture = RgfxTextureFromIOSurface {
            header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_FROM_IOSURFACE, 0, 0),
            obj_id: obj(1, 11 + 2 * n),
            resource_id: 1 + n,
            buffer_obj_id: obj(1, 10 + 2 * n),
            offset: 0,
            bytes_per_row: stride as u64,
            iosurface_id: id,
            plane: 0,
            desc: RgfxTextureDescriptor {
                width: width as u32,
                height: height as u32,
                usage,
                ..create.desc
            },
            writers_offset: RGFX_SURFACE_NO_WRITERS,
        }
        .as_bytes()
        .to_vec();
        texture.resize(RGFX_SURFACE_FACTS_OFFSET as usize, 0);
        texture.extend_from_slice(
            RgfxSurfaceFacts {
                surface_pixel_format: u32::from_be_bytes(*b"BGRA"),
                plane_count: 0,
                width: width as u32,
                height: height as u32,
                chroma_offset: 0,
                chroma_bytes_per_row: 0,
                ycbcr_matrix: RGFX_YCBCR_MATRIX_NONE,
                reserved_24: 0,
            }
            .as_bytes(),
        );
        guest.send(&device, texture);
        let mode = Mode {
            width: width as u32,
            height: height as u32,
            refresh_mhz: 60_000,
            scale_120ths: 0,
        };
        let read = device.reads[0].at_screen(Arc::new(reims_vgpu_graphics::FixedScreen(mode)));
        for (name, rows, swapped) in [
            ("no colour", identity, false),
            ("red and blue swapped", swap, true),
        ] {
            guest.send(&device, color_matrix(rows));
            let present = present_surface(id);
            assert_eq!(answered(&device, &mut guest, present), RGFX_STATUS_OK);
            let frame = read.frame(0, false).unwrap().unwrap();
            assert!(!frame.in_host_memory());
            assert_eq!(frame.size(), (width as u32, height as u32));
            let want = |x: usize, y: usize| match odd_width_pixel(x, y) {
                [b, g, r, _] if swapped => [r, g, b, 0xff],
                p => p,
            };
            if let Some(differ) = read_differs(frame.pixels(), (width, height), want) {
                wrong.push(format!(
                    "{width} wide, rows of {stride} bytes, usage {usage}, {name}: {differ}"
                ));
            }
        }
        at += length;
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Queue 1 of process 1 on a headless device, as [`one_queue`] makes it, with both its rings of
/// `data` bytes and the device raising through `raise`.
fn one_queue_raising(
    data: u32,
    raise: GraphicsRaiseFn,
) -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    Guest,
    QueueRing,
) {
    const SUBMIT_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET;
    const COMPLETE_OFF: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x2_0000;
    let platform = Arc::new(FakePlatform::new());
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(raise),
            ..GraphicsCallbacks::default()
        },
        window: None,
        memory_map: None,
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let rings = (SUBMIT_OFF, COMPLETE_OFF);
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, rings, data, 0),
        RGFX_STATUS_OK
    );
    let ring = QueueRing::new(&device, SUBMIT_OFF, COMPLETE_OFF, u64::from(data));
    handle_made(&device, SUBMIT_OFF);
    (device, platform, guest, ring)
}

/// The threads a device raised on, each with what its raise `found`.
type Raises = Arc<Mutex<Vec<(Option<String>, std::thread::ThreadId, bool)>>>;

/// A raise callback that notes each raise's thread in `raises`, with what `found` answers there.
fn noting_raises(
    raises: &Raises,
    found: impl Fn() -> bool + Send + Sync + 'static,
) -> GraphicsRaiseFn {
    let raises = Arc::clone(raises);
    Arc::new(move |vector| {
        assert_eq!(vector, 0);
        let thread = std::thread::current();
        let seen = found();
        raises
            .lock()
            .push((thread.name().map(str::to_owned), thread.id(), seen));
    })
}

/// A `COMMAND_BUFFER` `cb_obj_id` on queue `queue_obj_id` that waits for shared event `event` to
/// reach `value` and asks for its `CB_SUBMITTED`: its records go at its scheduling, from its
/// submission handler.
fn waiting_and_asking(queue_obj_id: u64, cb_obj_id: u64, event: u64, value: u64) -> Vec<u8> {
    use reims_vgpu_graphics::ops::{RGFX_OP_SUBMITTED, RGFX_OP_WAIT_EVENT, RgfxOpEvent};

    let wait = RgfxOpEvent {
        event_obj_id: event,
        value,
    };
    command_buffer_of(
        queue_obj_id,
        cb_obj_id,
        &[
            (RGFX_OP_WAIT_EVENT, wait.as_bytes()),
            (RGFX_OP_SUBMITTED, &[]),
        ],
    )
}

/// The next `CB_SUBMITTED` on `ring` (none other comes first) and then the `CB_SCHEDULED`, both
/// of command buffer `cb_obj_id`.
fn submitted_then_scheduled(ring: &mut QueueRing, cb_obj_id: u64) {
    let bytes = ring.event().expect("a CB_SUBMITTED");
    let submitted = RgfxCbSubmitted::read_from_bytes(&bytes).unwrap();
    assert_eq!(
        (submitted.header.r#type, submitted.cb_obj_id),
        (RGFX_EVT_CB_SUBMITTED, cb_obj_id)
    );
    let scheduled = eventually(|| {
        ring.has_event();
        ring.scheduled.iter().any(|&(_, cb)| cb == cb_obj_id)
    });
    assert!(scheduled, "no CB_SCHEDULED of {cb_obj_id:#x}");
}

/// The host's read of the display calls nothing back and waits for no room on a completion ring:
/// it returns while a queue's completion ring is full, posts nothing onto it and raises nothing
#[test]
fn a_read_of_the_display_calls_nothing_back_and_waits_for_no_full_ring() {
    use reims_vgpu_graphics::ops::{RGFX_OP_SIGNAL_EVENT, RgfxOpEvent};

    const DATA: u32 = 0x1000;
    const SIGNALS: u64 = 150;
    let raises = Raises::default();
    let (device, platform, mut guest, mut ring) =
        one_queue_raising(DATA, noting_raises(&raises, || true));
    platform
        .world()
        .set_auto_complete(Some(CompleteOn::Detached));
    assert_eq!(
        answered(&device, &mut guest, set_scanout(64, 32, 256)),
        RGFX_STATUS_OK
    );
    guest.send(&device, shared_event_create(obj(1, 7), 0));
    // A buffer that signals the event 150 times: its completion posts each value, 32 bytes, more
    // than the ring holds: what finds no room it hands, with its completion, to the queue's service
    // thread, which waits for room the guest does not make.
    let signals: Vec<RgfxOpEvent> = (1..=SIGNALS)
        .map(|value| RgfxOpEvent {
            event_obj_id: obj(1, 7),
            value,
        })
        .collect();
    let ops: Vec<(u16, &[u8])> = (signals.iter())
        .map(|s| (RGFX_OP_SIGNAL_EVENT, s.as_bytes()))
        .collect();
    ring.arm();
    ring.send(&device, command_buffer_of(obj(1, 1), 100, &ops));
    // SAFETY: the completion ring's producer count is its header's first field, in the region.
    let produced = |ring: &QueueRing| unsafe { ring.load_u64(ring.complete_off as usize) };
    assert!(
        eventually(|| produced(&ring) > u64::from(DATA) - 40),
        "the ring did not fill: {} of {DATA} bytes",
        produced(&ring)
    );
    std::thread::sleep(Duration::from_millis(50));
    let full = produced(&ring);
    let handed = device.handed_over();
    assert!(handed > 0, "the completion posted onto a full ring");

    let device = Arc::new(device);
    let reader = Arc::clone(&device);
    let (read_tx, read_rx) = std::sync::mpsc::channel();
    let host = std::thread::Builder::new()
        .name("host".into())
        .spawn(move || {
            let read = read_of(&reader, 0).is_ok();
            let _ = read_tx.send((std::thread::current().id(), read));
        })
        .unwrap();
    let (host_thread, read) = read_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the read waited for the full ring");
    host.join().unwrap();
    assert!(read, "the read failed");
    assert_eq!(produced(&ring), full, "posted onto a full ring");
    assert!(
        raises
            .lock()
            .iter()
            .all(|(_, thread, _)| *thread != host_thread),
        "raised inside the read"
    );
    platform.world().complete_all(CompleteOn::Thread);
}

/// A host's hardware video for [`video_caps`]: one HEVC decode.
struct CapsVideo;

impl GraphicsVideo<FakePlatform> for CapsVideo {
    fn caps(&self) -> Vec<RgfxVideoCodecCaps> {
        vec![RgfxVideoCodecCaps {
            codec: RGFX_VIDEO_CODEC_HEVC,
            direction: RGFX_VIDEO_DECODE,
            ..RgfxVideoCodecCaps::default()
        }]
    }

    fn session(
        &self,
        _codec: u32,
        _direction: u32,
    ) -> Option<Arc<dyn GraphicsVideoSession<FakePlatform>>> {
        None
    }
}

/// The guest is to ask a decode's outputs cached, as it caches every surface, and is given no
/// layout to lay them out by. The decode entry carries the codec crate's bounds beyond it, HEVC's
/// narrowest tile column.
#[test]
fn a_video_s_outputs_are_cached_with_no_layout() {
    let caps = video_caps(&CapsVideo);
    assert_eq!(caps.codec_count, 1);
    assert_eq!(caps.codecs[0].codec, RGFX_VIDEO_CODEC_HEVC);
    assert_eq!(
        caps.decode[0].min_tile_width,
        reims_vgpu_video::codec::hevc::MIN_TILE_COLUMN_WIDTH
    );
    assert_eq!(caps.flags, RGFX_VIDEO_CAPS_OUTPUT_CACHED);
    assert_eq!(caps.layouts[0], RgfxVideoOutputLayout::default());
}

/// A host encodes ordinary H.264 where an H.264 encode entry lists a rate control: not a
/// decoder's or another codec's.
#[test]
fn an_encoder_of_ordinary_h264_lists_a_rate_control() {
    let of = |codec, direction, rate_controls| {
        let mut caps = RgfxVideoCaps {
            codec_count: 1,
            ..video_caps(&CapsVideo)
        };
        (caps.codecs[0].codec, caps.codecs[0].direction) = (codec, direction);
        caps.encode[0].rate_controls = rate_controls;
        encodes_ordinary_h264(&caps)
    };
    assert!(of(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE, 1));
    assert!(!of(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE, 0));
    assert!(!of(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_DECODE, 0));
    assert!(!of(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_ENCODE, 1));
}

/// A codec the video finds after its caps are written is added behind them, once, however often
/// it is told, and nothing else of the caps changes; past the last slot it is dropped. Found gone,
/// the caps are as they were written: a guest that reads them then is told of no encoder, as on a
/// host that never had one.
#[test]
fn a_codec_found_later_is_added_to_the_written_caps() {
    let region = Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap();
    let read = || {
        let bytes = region.read(RGFX_VIDEO_CAPS_OFFSET, size_of::<RgfxVideoCaps>());
        let bytes = bytes.unwrap();
        RgfxVideoCaps::read_from_bytes(&bytes).unwrap()
    };
    let written = video_caps(&CapsVideo);
    region.write(RGFX_VIDEO_CAPS_OFFSET, written.as_bytes());
    let codec = RgfxVideoCodecCaps {
        codec: RGFX_VIDEO_CODEC_H264,
        direction: RGFX_VIDEO_ENCODE,
        max_size: [4096, 2304],
        ..RgfxVideoCodecCaps::default()
    };
    let encode = RgfxVideoEncodeCaps {
        rate_controls: 1,
        ..RgfxVideoEncodeCaps::default()
    };
    set_later_codec(&region, written, Some(&(codec, encode)));
    let mut want = written;
    want.codec_count = 2;
    want.codecs[1] = codec;
    want.encode[1] = encode;
    assert_eq!(read(), want);

    set_later_codec(&region, written, None);
    assert_eq!(read(), written);
    set_later_codec(&region, written, Some(&(codec, encode)));
    assert_eq!(read(), want);

    // Caps that list the codec already.
    set_later_codec(&region, want, Some(&(codec, encode)));
    assert_eq!(read(), want);

    let full = RgfxVideoCaps {
        codec_count: RGFX_VIDEO_CAPS_CODECS as u32,
        ..written
    };
    set_later_codec(&region, full, Some(&(codec, encode)));
    assert_eq!(read(), want);
}

/// The display's scale goes to the guest in 120ths of a pixel a point, rounded to nearest, and as
/// 0 where the window's backing scale is not a positive number
#[test]
fn a_backing_scale_is_told_in_120ths() {
    for (scale, told) in [
        (1.0, 120),
        (1.25, 150),
        (1.5, 180),
        (2.0, 240),
        (2.1, 252),
        (3.0, 360),
        (0.0, 0),
        (-2.0, 0),
        (f64::NAN, 0),
        (f64::INFINITY, 0),
    ] {
        assert_eq!(scale_in_120ths(scale), told, "{scale}");
    }
}

/// A lent surface whose record has a run table takes the table's entries as its runs, as many as
/// hold its bytes, read from the guest RAM the table's runs name; one whose table does not read,
/// has an empty entry or holds fewer bytes is refused, and one without a table keeps its runs.
#[test]
fn a_lent_surfaces_run_table_gives_its_runs() {
    let surface = |length: u64, runs: Vec<(u64, u64)>, table: bool| VtSurface {
        surface: RgfxVtSurface {
            lend: 3,
            length,
            run_count: u32::try_from(runs.len()).unwrap() | RGFX_VT_SURFACE_RUN_TABLE,
            ..RgfxVtSurface::default()
        },
        runs,
        table,
    };
    let entries = |runs: &[(u64, u64)]| -> Vec<u8> {
        let mut bytes: Vec<u8> = (runs.iter())
            .flat_map(|&(address, length)| RgfxPageRun { address, length }.as_bytes().to_vec())
            .collect();
        // The rest of the table's page, zeros.
        bytes.resize(0x4000, 0);
        bytes
    };
    let pieces = [
        (0x10_0000, 0x4000),
        (0x20_0000, 0x8000),
        (0x40_0000, 0x4000),
    ];
    let table = entries(&pieces);
    let read = |runs: &[(u64, u64)], n: u64| {
        assert_eq!(runs, [(0x9000_0000, 0x4000)]);
        Some(table[..usize::try_from(n).unwrap()].to_vec())
    };
    let resolved =
        with_table_runs(surface(0x10000, vec![(0x9000_0000, 0x4000)], true), read).unwrap();
    assert_eq!(resolved.runs, pieces);
    assert!(!resolved.table);
    // A surface of fewer bytes takes the entries that hold them.
    let resolved =
        with_table_runs(surface(0xc000, vec![(0x9000_0000, 0x4000)], true), read).unwrap();
    assert_eq!(resolved.runs, pieces[..2]);
    // More bytes than the entries hold: the next entry is empty.
    assert!(with_table_runs(surface(0x10001, vec![(0x9000_0000, 0x4000)], true), read).is_none());
    // A table that does not read.
    assert!(
        with_table_runs(
            surface(0x4000, vec![(0x9000_0000, 0x4000)], true),
            |_, _| None
        )
        .is_none()
    );
    // Without a table, the runs are the surface's own, and nothing is read.
    let own = with_table_runs(surface(0x4000, vec![(0x10_0000, 0x4000)], false), |_, _| {
        panic!("read")
    })
    .unwrap();
    assert_eq!(own.runs, [(0x10_0000, 0x4000)]);
}

/// A lent surface's run table is read only as far as its entries hold the surface's bytes, a page
/// of the table at a time (`RUN_TABLE_READ`), however much guest RAM the table's runs name: each
/// read is given the table's runs from its first byte on, across the runs, and a table whose
/// entries end before they hold the surface's bytes is refused once its runs are read.
#[test]
fn a_lent_surface_s_run_table_is_read_only_as_far_as_its_entries_hold_its_bytes() {
    // The table's two runs, of 512 KiB each, at two places in guest RAM.
    const FIRST: u64 = 0x9000_0000;
    const SECOND: u64 = 0xa000_0000;
    const HALF: u64 = 0x8_0000;
    let surface = |length: u64| VtSurface {
        surface: RgfxVtSurface {
            lend: 3,
            length,
            run_count: 2 | RGFX_VT_SURFACE_RUN_TABLE,
            ..RgfxVtSurface::default()
        },
        runs: vec![(FIRST, HALF), (SECOND, HALF)],
        table: true,
    };
    // 300 entries of a page each, 4800 bytes, past the table's first page; zeros after them.
    let pieces: Vec<(u64, u64)> = (0..300).map(|i| (0x10_0000 + i * 0x2000, 0x1000)).collect();
    let mut table: Vec<u8> = (pieces.iter())
        .flat_map(|&(address, length)| RgfxPageRun { address, length }.as_bytes().to_vec())
        .collect();
    table.resize(usize::try_from(2 * HALF).unwrap(), 0);
    // The second page of entries at the second run's start too, for a table of a page and then
    // that run.
    table.copy_within(0x1000..0x2000, usize::try_from(HALF).unwrap());
    let asked = std::cell::Cell::new(0u64);
    let read = |runs: &[(u64, u64)], n: u64| {
        asked.set(asked.get() + n);
        let mut bytes = Vec::new();
        for &(address, length) in runs {
            let at = if address >= SECOND {
                address - SECOND + HALF
            } else {
                address - FIRST
            };
            let at = usize::try_from(at).unwrap();
            bytes.extend_from_slice(&table[at..at + usize::try_from(length).unwrap()]);
        }
        bytes.truncate(usize::try_from(n).unwrap());
        Some(bytes)
    };
    // Two entries' surface: the table's first page alone is read.
    let resolved = with_table_runs(surface(0x2000), read).unwrap();
    assert_eq!(resolved.runs, pieces[..2]);
    assert_eq!(asked.replace(0), 0x1000);
    // All 300 entries: the table's second page holds the last 44, and nothing past it is read.
    let resolved = with_table_runs(surface(300 * 0x1000), read).unwrap();
    assert_eq!(resolved.runs, pieces);
    assert_eq!(asked.replace(0), 0x2000);
    // A read past the first run goes on in the second, from its first byte.
    let mut whole = surface(0);
    whole.runs = vec![(FIRST, 0x1000), (SECOND, HALF)];
    whole.surface.length = 300 * 0x1000;
    let resolved = with_table_runs(whole, read).unwrap();
    assert_eq!(resolved.runs, pieces);
    assert_eq!(asked.replace(0), 0x2000);
    // A surface of more bytes than the entries hold meets an empty entry in the second page.
    assert!(with_table_runs(surface(300 * 0x1000 + 1), read).is_none());
    assert_eq!(asked.replace(0), 0x2000);
}

/// The host offers `VT_MESSAGES` where VideoToolbox's paravirtual path lists a decoder, and not
/// where it lists none: a host whose video arm lands no picture in the guest's surfaces.
#[test]
fn vt_messages_are_offered_where_a_decoder_is_listed() {
    assert_eq!(vt_features(&paravirt::Host::default()), 0);
    let listed = paravirt::Host::new(vec![paravirt::Decoder {
        codec: paravirt::Codec::H264,
        profiles: vec![66],
        max_level: 52,
    }]);
    assert_eq!(vt_features(&listed), RGFX_FEATURE_VT_MESSAGES);
}

/// The host counts the lends of the guest's surfaces it holds as the `VT_MESSAGE`s lend them and
/// as its sent `rels` give them back: with the kext's 64 lent, it holds 64; one given back, 63,
/// and the lend the kext then makes again in its room brings it back to 64, the most at once still
/// 64; every one given back, it holds none, and each is counted given back once. A message that
/// is no `rels`, or a box whose size is not its length, gives none back
#[test]
fn the_host_counts_the_lends_it_holds_and_gives_back() {
    use crate::platform::counted;
    use reims_vgpu_vulkan::answer::live_now;
    let held = live_now(VT_LENDS);
    let back = counted(VT_LENDS_GIVEN_BACK);

    count_lent(64);
    assert_eq!(live_now(VT_LENDS), held + 64);
    let most = counted(VT_LENDS.live_most);
    assert!(most >= held + 64, "{most}");
    count_given_back(&paravirt::surface_release(&[1]));
    assert_eq!(live_now(VT_LENDS), held + 63);
    count_lent(1);
    assert_eq!(
        live_now(VT_LENDS),
        held + 64,
        "the room given back, lent again"
    );
    assert_eq!(counted(VT_LENDS.live_most), most);

    let mut cut = paravirt::surface_release(&[2, 3]);
    cut.truncate(16);
    count_given_back(&cut);
    count_given_back(b"\0\0\0\x10vtpvdfrm\0\0\0\0");
    assert_eq!(live_now(VT_LENDS), held + 64);

    let rest: Vec<u64> = (2..=65).collect();
    count_given_back(&paravirt::surface_release(&rest));
    assert_eq!(live_now(VT_LENDS), held);
    assert_eq!(counted(VT_LENDS_GIVEN_BACK), back + 65);
}

/// A lent surface the host drops without letting go of it, so that no `rels` names it, is counted
/// as a lend dropped held, the leak of the kext's lends a counts line shows whatever sessions are
/// open; one the host let go of is not, its `rels` sent or not
#[test]
fn a_lend_dropped_without_its_let_go_is_counted() {
    use crate::platform::counted;
    use paravirt::LentSurface as _;
    fn surface(lend: u64) -> GuestSurface {
        GuestSurface::new(VtSurface {
            surface: RgfxVtSurface {
                lend,
                ..RgfxVtSurface::default()
            },
            runs: Vec::new(),
            table: false,
        })
    }
    let dropped = counted(VT_LENDS_DROPPED_HELD);
    let let_go = surface(4);
    let_go.letting_go();
    drop(let_go);
    assert_eq!(counted(VT_LENDS_DROPPED_HELD), dropped);
    drop(surface(5));
    assert_eq!(counted(VT_LENDS_DROPPED_HELD), dropped + 1);
}

/// VideoToolbox's paravirtual path lists a decoder for each decode entry of the caps of H.264 or
/// HEVC with a profile, its profiles as VideoToolbox numbers them and its level the caps': no
/// encode entry, no entry with no profile, and no codec past the caps' count.
#[test]
fn vt_decoders_are_the_caps_decode_entries() {
    let entry = |codec, direction, profiles, max_level| RgfxVideoCodecCaps {
        codec,
        direction,
        profiles,
        max_level,
        ..RgfxVideoCodecCaps::default()
    };
    let mut caps = RgfxVideoCaps {
        version: RGFX_VIDEO_CAPS_VERSION,
        codec_count: 4,
        ..RgfxVideoCaps::default()
    };
    caps.codecs[0] = entry(
        RGFX_VIDEO_CODEC_H264,
        RGFX_VIDEO_DECODE,
        RGFX_VIDEO_H264_BASELINE | RGFX_VIDEO_H264_MAIN | RGFX_VIDEO_H264_HIGH,
        52,
    );
    caps.codecs[1] = entry(
        RGFX_VIDEO_CODEC_H264,
        RGFX_VIDEO_ENCODE,
        RGFX_VIDEO_H264_HIGH,
        51,
    );
    caps.codecs[2] = entry(
        RGFX_VIDEO_CODEC_HEVC,
        RGFX_VIDEO_DECODE,
        RGFX_VIDEO_HEVC_MAIN | RGFX_VIDEO_HEVC_MAIN_10,
        153,
    );
    caps.codecs[3] = entry(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_DECODE, 0, 153);
    // Past the count: not listed.
    caps.codecs[4] = entry(
        RGFX_VIDEO_CODEC_H264,
        RGFX_VIDEO_DECODE,
        RGFX_VIDEO_H264_MAIN,
        40,
    );
    assert_eq!(
        vt_decoders(&caps),
        vec![
            paravirt::Decoder {
                codec: paravirt::Codec::H264,
                profiles: vec![66, 77, 100],
                max_level: 52,
            },
            paravirt::Decoder {
                codec: paravirt::Codec::Hevc,
                profiles: vec![1, 2, 3],
                max_level: 153,
            },
        ]
    );
    let main10 = RgfxVideoCaps {
        codec_count: 1,
        codecs: {
            let mut codecs = [RgfxVideoCodecCaps::default(); RGFX_VIDEO_CAPS_CODECS];
            codecs[0] = entry(
                RGFX_VIDEO_CODEC_HEVC,
                RGFX_VIDEO_DECODE,
                RGFX_VIDEO_HEVC_MAIN_10,
                120,
            );
            codecs
        },
        ..caps
    };
    assert_eq!(vt_decoders(&main10)[0].profiles, vec![2]);
}

/// A newer host's caps list VP9 decode beside H.264 and HEVC, as codec 3, an added entry: the
/// paravirtual path lists `vp09` with its profiles as `vpcC` numbers them, and the H.264 and
/// HEVC decoders as an older host's caps give them. Caps with no VP9 entry, an older host's, list
/// no `vp09`, so a newer guest's VideoToolbox finds none there.
#[test]
fn vt_decoders_list_vp9_beside_the_others_where_the_caps_decode_it() {
    let entry = |codec, profiles, max_level| RgfxVideoCodecCaps {
        codec,
        direction: RGFX_VIDEO_DECODE,
        profiles,
        max_level,
        ..RgfxVideoCodecCaps::default()
    };
    let mut older = RgfxVideoCaps {
        version: RGFX_VIDEO_CAPS_VERSION,
        codec_count: 2,
        ..RgfxVideoCaps::default()
    };
    older.codecs[0] = entry(RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_H264_HIGH, 62);
    older.codecs[1] = entry(RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_HEVC_MAIN_10, 186);
    let mut newer = older;
    newer.codec_count = 3;
    newer.codecs[2] = entry(
        RGFX_VIDEO_CODEC_VP9,
        RGFX_VIDEO_VP9_PROFILE_0 | RGFX_VIDEO_VP9_PROFILE_2,
        62,
    );
    let listed = vt_decoders(&newer);
    assert_eq!(listed[..2], vt_decoders(&older)[..]);
    assert_eq!(
        listed[2],
        paravirt::Decoder {
            codec: paravirt::Codec::Vp9,
            profiles: vec![0, 2],
            max_level: 62,
        }
    );
    assert!(
        (vt_decoders(&older).iter()).all(|d| d.codec != paravirt::Codec::Vp9),
        "an older host's caps list no vp09"
    );
    // Profile 2 alone lists 2; no profile lists nothing.
    newer.codecs[2].profiles = RGFX_VIDEO_VP9_PROFILE_2;
    assert_eq!(vt_decoders(&newer)[2].profiles, vec![2]);
    newer.codecs[2].profiles = 0;
    assert_eq!(vt_decoders(&newer).len(), 2);
}

/// VideoToolbox's paravirtual path lists an arm64 guest every decoder and encoder of the host's.
/// An x86-64 guest is listed the AV1 decoder alone, the one its AppleGVA lacks, so its H.264 and
/// HEVC stay AppleGVA's, and none where the host decodes no AV1, so its kext publishes no service
/// (`vt_features`).
#[test]
fn an_x86_64_guest_is_listed_the_host_s_av1_decoder_alone() {
    use paravirt::Codec::{Av1, H264, Hevc, Vp9};
    let decoders = [H264, Hevc, Vp9, Av1].map(|codec| paravirt::Decoder {
        codec,
        profiles: vec![0],
        max_level: 62,
    });
    let encoders = vec![paravirt::Encoder {
        codec: H264,
        profiles: Vec::new(),
        max_width: 4096,
        max_height: 4096,
        takes_plans: false,
    }];
    assert_eq!(
        vt_lists(GuestArch::Arm64, decoders.to_vec(), encoders.clone()),
        (decoders.to_vec(), encoders.clone())
    );
    let (listed, no_encoders) = vt_lists(GuestArch::X86_64, decoders.to_vec(), encoders.clone());
    assert_eq!(listed, decoders[3..]);
    assert!(no_encoders.is_empty());
    assert_eq!(
        vt_features(&paravirt::Host::new(listed)),
        RGFX_FEATURE_VT_MESSAGES
    );
    // The same host without AV1's decoder.
    let (none, _) = vt_lists(GuestArch::X86_64, decoders[..3].to_vec(), encoders);
    assert!(none.is_empty());
    assert_eq!(vt_features(&paravirt::Host::new(none)), 0);
}

/// The pool takes as many of the addresses its config gives as the GPU's memory heaps hold,
/// every heap summed, rounded up to 2 MiB, from their start, and stops at their end where they
/// hold less; a device with no pool answers no range
#[test]
fn the_pool_s_range_is_the_gpu_s_memory_heaps_at_most_the_addresses_given() {
    const BASE: u64 = 52 << 30;
    let range = |room: u64| {
        let config = GraphicsConfig {
            callbacks: GraphicsCallbacks {
                pool_add: Some(Arc::new(|_, _, _| {})),
                pool_remove: Some(Arc::new(|_, _| {})),
                ..GraphicsCallbacks::default()
            },
            pool: Some(PoolConfig {
                physical_address: BASE,
                physical_length: room,
            }),
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
        device.pool_range()
    };
    assert_eq!(FAKE_MEMORY_HEAPS % (2 << 20), 1 << 20);
    let heaps = FAKE_MEMORY_HEAPS + (1 << 20);
    assert_eq!(
        range(43 << 30),
        Some(PoolConfig {
            physical_address: BASE,
            physical_length: heaps,
        })
    );
    assert_eq!(
        range(16 << 30),
        Some(PoolConfig {
            physical_address: BASE,
            physical_length: 16 << 30,
        })
    );
    let raised = Arc::new(AtomicU32::new(0));
    assert_eq!(headless(&raised).pool_range(), None);
}

/// The pool's range holds the GPU's memory heaps at most the guest's RAM that the config's memory
/// map holds, rounded up to 2 MiB: the 1 MiB of RAM the fake GPU's guest has, not its 24 GiB of
/// heaps
#[test]
fn the_pool_s_range_is_the_gpu_s_memory_heaps_at_most_the_guest_s_ram() {
    use reims_vgpu_vulkan::core::testkit::GuestRam;

    const BASE: u64 = 52 << 30;
    let platform = Arc::new(FakePlatform::new());
    let ram = GuestRam::with_range(0x10_0000, 0x10_0000).unwrap();
    platform.fake_vm().adopt(&ram);
    let mut map = crate::MemoryMap::new();
    for r in ram.ranges() {
        // SAFETY: the fake RAM stays mapped while the test, which holds it, runs.
        unsafe {
            map.push(
                r.physical_address,
                r.physical().physical_length,
                r.host().as_ptr(),
            );
        }
    }
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            pool_add: Some(Arc::new(|_, _, _| {})),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        memory_map: Some(map),
        pool: Some(PoolConfig {
            physical_address: BASE,
            physical_length: 43 << 30,
        }),
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(platform, config).unwrap();
    assert_eq!(
        device.pool_range(),
        Some(PoolConfig {
            physical_address: BASE,
            physical_length: 2 << 20,
        })
    );
}

/// The device tells its platform the guest's RAM that the config's memory map holds as the most
/// host memory the platform's device may hold for the guest, before it asks for that device,
/// which takes the limit as it is made: the 1 MiB of RAM the fake GPU's guest has
#[test]
fn the_host_memory_limit_is_the_guest_s_ram_told_before_the_device() {
    use reims_vgpu_vulkan::core::testkit::GuestRam;

    let platform = Arc::new(FakePlatform::new());
    let ram = GuestRam::with_range(0x10_0000, 0x10_0000).unwrap();
    platform.fake_vm().adopt(&ram);
    let mut map = crate::MemoryMap::new();
    for r in ram.ranges() {
        // SAFETY: the fake RAM stays mapped while the test, which holds it, runs.
        unsafe {
            map.push(
                r.physical_address,
                r.physical().physical_length,
                r.host().as_ptr(),
            );
        }
    }
    let config = GraphicsConfig {
        memory_map: Some(map),
        ..GraphicsConfig::default()
    };
    let _device = GraphicsDevice::with_platform(platform, config).unwrap();
    assert_eq!(
        crate::platform::fake_host_memory_limits(),
        [(Some(1 << 20), false)]
    );
}

/// Without a memory map the device tells its platform no limit of the host memory its device
/// may hold for the guest, before it asks for that device
#[test]
fn with_no_memory_map_the_host_memory_has_no_limit() {
    let raised = Arc::new(AtomicU32::new(0));
    let _device = headless(&raised);
    assert_eq!(crate::platform::fake_host_memory_limits(), [(None, false)]);
}

/// A device with no Shared pool writes one warning at its start that says why, whatever kept it
/// from one; a device with a pool writes none
#[test]
fn a_device_with_no_pool_warns_once_at_its_start_with_why() {
    let no_pool_lines = |lines: Vec<reims_vgpu_vulkan::core::testkit::logs::Line>| {
        (lines.into_iter())
            .filter(|(level, _, line)| {
                *level == log::Level::Warn && line.starts_with("pool: the guest has no Shared pool")
            })
            .map(|(_, target, line)| (target, line))
            .collect::<Vec<_>>()
    };
    let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    assert_eq!(device.pool_range(), None);
    assert_eq!(
        no_pool_lines(logs.take()),
        [(
            "reims_vgpu::graphics".to_owned(),
            "pool: the guest has no Shared pool: the host gave the device no guest addresses for \
             one; the device offers no POOL or SURFACE_CACHE_EVERY"
                .to_owned()
        )]
    );
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            pool_add: Some(Arc::new(|_, _, _| {})),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: 52 << 30,
            physical_length: 16 << 30,
        }),
        ..GraphicsConfig::default()
    };
    let pooled = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    assert!(pooled.pool_range().is_some());
    assert_eq!(no_pool_lines(logs.take()), []);
}

/// The release closes the pool at its start, before the windows close: a `pool_add` the pool's
/// thread began before it runs to its end, and the release waits for it before it goes on; no
/// `pool_add` or `pool_remove` begins once the release has begun
#[test]
fn the_release_closes_the_pool_before_its_windows() {
    /// Says, as it drops, that the window let go of its callbacks: at its close.
    struct WindowCloses(Arc<Mutex<Vec<&'static str>>>);
    impl Drop for WindowCloses {
        fn drop(&mut self) {
            self.0.lock().push("the window closes");
        }
    }
    let steps = Arc::new(Mutex::new(Vec::new()));
    let (began, adds) = std::sync::mpsc::channel();
    let (go, gone) = std::sync::mpsc::channel::<()>();
    let (began, gone) = (Mutex::new(began), Mutex::new(gone));
    let (added, removed) = (Arc::clone(&steps), Arc::clone(&steps));
    let closes = WindowCloses(Arc::clone(&steps));
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            pool_add: Some(Arc::new(move |_, _, _| {
                added.lock().push("pool_add begins");
                let _ = began.lock().send(());
                let _ = gone.lock().recv();
                added.lock().push("pool_add ends");
            })),
            pool_remove: Some(Arc::new(move |_, _| {
                removed.lock().push("pool_remove");
            })),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: 52 << 30,
            physical_length: 4 << 30,
        }),
        window: Some(WindowConfig {
            callbacks: reims_vgpu_window::WindowCallbacks {
                close: Some(Arc::new(move || {
                    let _ = &closes;
                })),
                ..reims_vgpu_window::WindowCallbacks::default()
            },
            ..WindowConfig::default()
        }),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    device.pool_grow(1);
    adds.recv_timeout(Duration::from_secs(10)).unwrap();
    // The pool's thread is inside the host's pool_add as the release begins. The add returns
    // 200 ms later: a window that closed first would have closed by then.
    #[allow(clippy::disallowed_methods)] // a test's own thread, holding the host's add back
    let returns = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        let _ = go.send(());
    });
    drop(device);
    returns.join().unwrap();
    assert_eq!(
        *steps.lock(),
        ["pool_add begins", "pool_add ends", "the window closes"]
    );
}

/// The pool's blocks are the platform's, the GPU's own memory, unless the host says its
/// hypervisor takes no cacheable mapping of the GPU's own memory as guest memory, and a host that
/// says nothing, as every host built before the word and every host but QEMU under Linux's KVM on
/// arm64, keeps them so (the config's default); on a platform that gives no blocks they are host
/// memory, whatever the host says. The device's start line names the form taken.
#[test]
fn the_pool_s_blocks_are_the_gpu_s_memory_unless_the_host_s_hypervisor_maps_none() {
    assert!(!GraphicsConfig::default().pool_host_memory);
    let start_lines = |host_memory, blocks: bool| {
        let logs = reims_vgpu_vulkan::core::testkit::logs::capture();
        let config = GraphicsConfig {
            callbacks: GraphicsCallbacks {
                pool_add: Some(Arc::new(|_, _, _| {})),
                pool_remove: Some(Arc::new(|_, _| {})),
                ..GraphicsCallbacks::default()
            },
            pool: Some(PoolConfig {
                physical_address: 52 << 30,
                physical_length: 16 << 30,
            }),
            pool_host_memory: host_memory,
            ..GraphicsConfig::default()
        };
        let platform = Arc::new(FakePlatform::new());
        if blocks {
            let source = Arc::new(crate::pool::HostBlocks::new());
            crate::platform::fake_block_source(&platform, source);
        }
        let device = GraphicsDevice::with_platform(platform, config);
        assert!(device.unwrap().pool_range().is_some());
        (logs.take().into_iter())
            .filter(|(_, _, line)| line.contains("its blocks are"))
            .map(|(level, _, line)| (level, line.split("; ").last().map(str::to_owned)))
            .collect::<Vec<_>>()
    };
    for (host_memory, blocks, form) in [
        (false, true, PoolMemory::Gpu),
        (true, true, PoolMemory::ImportedHost),
        (false, false, PoolMemory::ImportedHost),
        (true, false, PoolMemory::ImportedHost),
    ] {
        assert_eq!(
            start_lines(host_memory, blocks),
            [(log::Level::Info, Some(format!("its blocks are {form}")))]
        );
    }
}

/// The no-pool line names each reason a device offers no pool for, and none where it offers one
#[test]
fn the_no_pool_line_names_why_the_device_offers_no_pool() {
    assert_eq!(no_pool(true, true), None);
    assert_eq!(
        no_pool(false, false),
        Some("the host gave the device no guest addresses for one")
    );
    assert_eq!(no_pool(true, false), Some("the GPU answers no memory heap"));
}

/// A `POOL_TAKE` by context `context` of `length` bytes, as the kext posts it.
fn pool_take(context: u32, length: u64) -> Vec<u8> {
    RgfxPoolTake {
        header: RgfxMsgHeader::of(RGFX_CMD_POOL_TAKE, 0, 0),
        context,
        reserved_14: 0,
        length,
    }
    .as_bytes()
    .to_vec()
}

/// A `POOL_GIVE` by context `context` of its block of `length` bytes at pool offset `offset`.
fn pool_give(context: u32, offset: u64, length: u64) -> Vec<u8> {
    RgfxPoolGive {
        header: RgfxMsgHeader::of(RGFX_CMD_POOL_GIVE, 0, 0),
        context,
        reserved_14: 0,
        pool_offset: offset,
        length,
    }
    .as_bytes()
    .to_vec()
}

/// A `HEAP_OVER_POOL` of `size_bytes` at pool offset `offset`.
fn heap_over_pool(obj_id: u64, offset: u64, size_bytes: u64) -> Vec<u8> {
    RgfxHeapOverHostMemory {
        header: RgfxMsgHeader::of(RGFX_CMD_HEAP_OVER_POOL, 0, 0),
        obj_id,
        gpu_address: 0x2_0000_0000,
        region_offset: offset,
        size_bytes,
        ..RgfxHeapOverHostMemory::default()
    }
    .as_bytes()
    .to_vec()
}

/// A take's `POOL_BLOCK`: its status, offset, length and GPU address.
fn pool_block(guest: &mut Guest) -> (u32, u64, u64, u64) {
    let bytes = next_event(guest, RGFX_EVT_POOL_BLOCK);
    let block = RgfxPoolBlock::read_from_bytes(&bytes).unwrap();
    assert_eq!(block.header.seqno, guest.seqno);
    (
        block.status,
        block.pool_offset,
        block.length,
        block.gpu_address,
    )
}

/// An x86-64 guest that took `POOL` takes a zeroed block of the device's Shared pool from the
/// piece its take of `POOL` asked for, once the host mapped it, makes a heap over it, and gives it
/// back only once the heap is gone; a heap over bytes the context does not hold is made never; and
/// the context's close gives its blocks back to the pool. It did not take `POOL_ADDRESSES`: its
/// blocks' GPU addresses read 0
#[test]
fn a_guest_s_pool_block_is_taken_held_by_its_heap_and_given_back() {
    const BASE: u64 = 52 << 30;
    let raised = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&raised);
    let (added, adds) = std::sync::mpsc::channel();
    let added = Mutex::new(added);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(move |_| {
                counted.fetch_add(1, Ordering::SeqCst);
            })),
            pool_add: Some(Arc::new(move |at, _, _| {
                let _ = added.lock().send(at);
            })),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: BASE,
            physical_length: 4 << 30,
        }),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    let offered = (u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32)
        | u64::from(device.mmio_read(RGFX_REG_FEATURES_LO.into()));
    assert_eq!(offered & RGFX_FEATURE_POOL, RGFX_FEATURE_POOL);
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POOL >> 32) as u32,
    );
    // The take of `POOL` asks for the headroom's pieces ahead of the first take, the lowest first.
    let at = adds.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(at, BASE);
    device.pool_added(at).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let ledger = device
        .control
        .shared_pool
        .clone()
        .expect("the pool is offered");
    guest.send(&device, pool_take(1, 0x1_8000));
    assert_eq!(pool_block(&mut guest), (RGFX_STATUS_OK, 0, 0x2_0000, 0));
    // A heap over another's bytes, or past the block, is made never; one inside it is.
    guest.send(&device, heap_over_pool(obj(2, 1), 0, 0x1_0000));
    guest.send(&device, heap_over_pool(obj(1, 2), 0x1_0000, 0x2_0000));
    guest.send(&device, heap_over_pool(obj(1, 1), 0, 0x1_0000));
    let status = answered(&device, &mut guest, pool_give(1, 0, 0x2_0000));
    assert_eq!(status, RGFX_STATUS_REFUSED, "the heap lies in it");
    assert_eq!(device.decoder_object_count(), 1);
    assert_eq!(ledger.counts(), (1, 0x2_0000));
    guest.send(&device, object_destroy(obj(1, 1)));
    let status = answered(&device, &mut guest, pool_give(1, 0, 0x2_0000));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(ledger.counts(), (0, 0));
    let status = answered(&device, &mut guest, pool_give(1, 0, 0x2_0000));
    assert_eq!(status, RGFX_STATUS_NOT_FOUND);
    // The context's close gives back the blocks it held, its heaps' among them.
    guest.send(&device, pool_take(1, 0x1_0000));
    assert_eq!(pool_block(&mut guest), (RGFX_STATUS_OK, 0, 0x1_0000, 0));
    guest.send(&device, pool_take(1, 0x1_0000));
    assert_eq!(
        pool_block(&mut guest),
        (RGFX_STATUS_OK, 0x1_0000, 0x1_0000, 0)
    );
    guest.send(&device, heap_over_pool(obj(1, 3), 0x1_0000, 0x1_0000));
    assert_eq!(ledger.counts(), (2, 0x2_0000));
    let status = answered(&device, &mut guest, context_close(1));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(ledger.counts(), (0, 0));
    assert_eq!(device.decoder_object_count(), 0);
}

/// The pool learns of the guest's work, which its empty pieces wait for: of each command buffer
/// the host commits and each surface presented, and of neither before the first
#[test]
fn the_pool_is_told_of_each_commit_and_present() {
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(|_| {})),
            pool_add: Some(Arc::new(|_, _, _| {})),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: 52 << 30,
            physical_length: 4 << 30,
        }),
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    let ledger = (device.control.shared_pool.clone()).expect("the pool is offered");
    let (mut guest, mut ring) = surface_and_queue(&device);
    assert_eq!(ledger.told(), (false, false));
    ring.send(&device, command_buffer_at(obj(1, 1), obj(1, 9), 1));
    assert!(
        eventually(|| ledger.told() == (false, true)),
        "the commit was not told"
    );
    guest.send(&device, present_surface(0x77));
    assert!(
        eventually(|| ledger.told() == (true, true)),
        "the present was not told"
    );
}

/// A heap over a block of the Shared pool whose create the platform refuses for want of memory
/// stands refused for memory (`decode::refused::Cause::Memory`), so a command buffer that names it
/// fails with Metal's out-of-memory error, as a heap's over the guest's memory does
/// (`a_buffer_naming_an_object_refused_for_memory_fails_out_of_memory`); one refused for anything
/// else stands refused for something else.
#[test]
fn a_heap_over_the_pool_refused_for_memory_stands_refused_for_memory() {
    use decode::refused::Cause;
    const BASE: u64 = 52 << 30;
    let (added, adds) = std::sync::mpsc::channel();
    let added = Mutex::new(added);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(|_| {})),
            pool_add: Some(Arc::new(move |at, _, _| {
                let _ = added.lock().send(at);
            })),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: BASE,
            physical_length: 4 << 30,
        }),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let platform = Arc::new(FakePlatform::new());
    let device = GraphicsDevice::with_platform(Arc::clone(&platform), config).unwrap();
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POOL >> 32) as u32,
    );
    let at = adds.recv_timeout(Duration::from_secs(10)).unwrap();
    device.pool_added(at).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    guest.send(&device, pool_take(1, 0x2_0000));
    assert_eq!(pool_block(&mut guest), (RGFX_STATUS_OK, 0, 0x2_0000, 0));
    let faults = platform.faults();
    for (obj_id, offset, fault) in [
        (obj(1, 1), 0, Fault::OutOfMemory),
        (obj(1, 2), 0x1_0000, Fault::Nil),
    ] {
        faults.at("MTLDevice", "newHeapWithDescriptor:", 0, fault);
        guest.send(&device, heap_over_pool(obj_id, offset, 0x1_0000));
        carried_out_of(&device, &mut guest, 1);
    }
    assert_eq!(
        device.decoder_refused_causes(),
        [(obj(1, 1), Cause::Memory), (obj(1, 2), Cause::Other)]
    );
}

/// A guest of either architecture is offered the pool where its device has one, and a guest of a
/// device with none is offered none
#[test]
fn a_guest_of_either_architecture_is_offered_the_pool() {
    let pool_of = |guest_arch: GuestArch| {
        let config = GraphicsConfig {
            callbacks: GraphicsCallbacks {
                pool_add: Some(Arc::new(|_, _, _| {})),
                pool_remove: Some(Arc::new(|_, _| {})),
                ..GraphicsCallbacks::default()
            },
            pool: Some(PoolConfig {
                physical_address: 52 << 30,
                physical_length: 4 << 30,
            }),
            guest_arch,
            ..GraphicsConfig::default()
        };
        let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
        let offered = u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32;
        (
            offered & RGFX_FEATURE_POOL != 0,
            device.control.shared_pool.is_some(),
        )
    };
    assert_eq!(pool_of(GuestArch::Arm64), (true, true));
    assert_eq!(pool_of(GuestArch::X86_64), (true, true));
    let raised = Arc::new(AtomicU32::new(0));
    assert!(headless(&raised).control.shared_pool.is_none());
}

/// The guest's driver's take of `POOL` asks the host for the headroom's pieces ahead of its
/// processes' first take, which that take is carved from with no piece of its own asked; a take
/// of `POOL` again after a reset, with those pieces still empty, asks none; a driver that takes
/// other features and not `POOL` asks none
#[test]
fn the_driver_s_take_of_the_pool_asks_the_headroom_ahead_of_the_first_take() {
    const BASE: u64 = 52 << 30;
    use crate::pool::{BLOCK_LEN, HEADROOM};
    let kept = HEADROOM.div_ceil(BLOCK_LEN);
    let (added, adds) = std::sync::mpsc::channel();
    let added = Mutex::new(added);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(|_| {})),
            pool_add: Some(Arc::new(move |at, _, _| {
                let _ = added.lock().send(at);
            })),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: BASE,
            physical_length: 4 << 30,
        }),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    // No add within 300 ms, where a block takes the pool's thread tens of ms to make.
    let quiet = |adds: &std::sync::mpsc::Receiver<u64>| {
        assert_eq!(
            adds.recv_timeout(Duration::from_millis(300)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        );
    };
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POOL_ADDRESSES >> 32) as u32,
    );
    quiet(&adds);
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POOL >> 32) as u32,
    );
    for i in 0..kept {
        assert_eq!(
            adds.recv_timeout(Duration::from_secs(10)),
            Ok(BASE + i * BLOCK_LEN)
        );
    }
    quiet(&adds);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_POOL >> 32) as u32,
    );
    quiet(&adds);
    device.pool_added(BASE).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    guest.send(&device, pool_take(1, 0x1_0000));
    assert_eq!(pool_block(&mut guest), (RGFX_STATUS_OK, 0, 0x1_0000, 0));
    // Its piece used, the pool asks for one more as headroom, as it did before the take of `POOL`.
    assert_eq!(
        adds.recv_timeout(Duration::from_secs(10)),
        Ok(BASE + kept * BLOCK_LEN)
    );
}

/// The device's quiesce stops the pool's give-backs with its rings, and its end lets them go on,
/// as does a quiesce refused and a save of a device that was not quiesced
#[test]
fn a_quiesce_s_end_lets_the_pool_s_pieces_go_back_again() {
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(|_| {})),
            pool_add: Some(Arc::new(|_, _, _| {})),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: 52 << 30,
            physical_length: 4 << 30,
        }),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    let still = || device.pool.as_ref().is_some_and(|pool| pool.is_still());
    assert!(!still());
    device.quiesce().unwrap();
    assert!(still());
    let _ = saved(&device);
    assert!(still(), "a save leaves the quiesce it found");
    device.unquiesce();
    assert!(!still());

    let walk = device.control.walks.begin(obj(1, 1), 10);
    let (refused, _) = with_error_lines(|| kind(device.quiesce()));
    assert_eq!(refused, Err(Error::HostResources));
    assert!(!still(), "after a quiesce refused");
    drop(walk);

    let _ = saved(&device);
    assert!(!still(), "after a save of a device that ran");
}

/// `SURFACE_CACHE_EVERY` is offered only where the device offers the Shared pool: not without it
/// (a Windows host's)
#[test]
fn surface_cache_every_is_offered_only_with_the_pool() {
    assert_eq!(cache_every(true), RGFX_FEATURE_SURFACE_CACHE_EVERY);
    assert_eq!(cache_every(false), 0);
}

/// `MANAGED_AT_COPY` is offered only where the GPU shares the CPU's memory, the platform keeps a
/// pin only in a block it knows and the slabs lie in such blocks: the rt platform on such a GPU,
/// with the Shared pool, or with none where it imports the region a block at a time (Windows).
/// Never on a platform that pins each buffer at the guest's pick, with the pool or without, on any
/// GPU; never on a GPU of its own memory, whose `Managed` buffers keep two copies; never without
/// the pool where the region is imported a stretch at a time or not at all; and never by the fake
/// platform, which keeps every pin.
#[test]
fn managed_at_copy_is_offered_only_on_a_unified_gpu_of_rt_whose_slabs_lie_in_known_blocks() {
    use decode::Unit::{Block, Stretch};
    let regions = [None, Some(Stretch), Some(Block)];
    let rt = <reims_vgpu_vulkan::RtPlatform as ApiPlatform>::PINS_IN_BLOCKS;
    assert!(rt);
    for region in regions {
        for pool in [false, true] {
            for unified in [false, true] {
                let offered = managed_at_copy(unified, false, pool, region);
                assert_eq!(offered, 0, "every pin kept: {unified} {pool} {region:?}");
            }
            let offered = managed_at_copy(false, rt, pool, region);
            assert_eq!(offered, 0, "two copies: {pool} {region:?}");
            let known = pool || region == Some(Block);
            assert_eq!(
                managed_at_copy(true, rt, pool, region),
                if known {
                    RGFX_FEATURE_MANAGED_AT_COPY
                } else {
                    0
                },
                "{pool} {region:?}"
            );
        }
    }
    // The fake platform answers a GPU that shares the CPU's memory: with the pool, no such bit.
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            pool_add: Some(Arc::new(|_, _, _| {})),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: 52 << 30,
            physical_length: 4 << 30,
        }),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    let offered = u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32;
    assert_eq!(offered & RGFX_FEATURE_MANAGED_AT_COPY, 0);
}

/// `MANAGED_PLACE` and `MANAGED_OWN_COPY` are offered where the GPU shares the CPU's memory, where a
/// `Managed` texture may lie over its CPU copy, and not on a GPU of its own memory, where each is two copies with nothing
/// to pick or ask
#[test]
fn managed_places_are_offered_only_where_the_gpu_shares_the_cpu_s_memory() {
    for unified in [true, false] {
        let platform = Arc::new(FakePlatform::new());
        platform.device().set_unified_memory(unified);
        let (device, _platform) = headless_over(&Arc::new(AtomicU32::new(0)), platform);
        let offered = device.mmio_read(RGFX_REG_FEATURES_EXT.into());
        let place = RGFX_FEATURE_EXT_MANAGED_PLACE | RGFX_FEATURE_EXT_MANAGED_OWN_COPY;
        assert_eq!(offered & place, u32::from(unified) * place);
        device.mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), place);
        let taken = device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into());
        assert_eq!(taken, u32::from(unified) * place);
    }
}

/// An x86-64 guest that took `POOL_ADDRESSES` beside `POOL` is answered each block's GPU address,
/// its piece's block's at its offset in it; a heap over the block at that address is pinned there
#[test]
fn a_guest_that_took_pool_addresses_is_answered_each_block_s_gpu_address() {
    const BASE: u64 = 52 << 30;
    let (added, adds) = std::sync::mpsc::channel();
    let added = Mutex::new(added);
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt: Some(Arc::new(|_| {})),
            pool_add: Some(Arc::new(move |at, _, _| {
                let _ = added.lock().send(at);
            })),
            pool_remove: Some(Arc::new(|_, _| {})),
            ..GraphicsCallbacks::default()
        },
        pool: Some(PoolConfig {
            physical_address: BASE,
            physical_length: 4 << 30,
        }),
        guest_arch: GuestArch::X86_64,
        ..GraphicsConfig::default()
    };
    let device = GraphicsDevice::with_platform(Arc::new(FakePlatform::new()), config).unwrap();
    let offered = (u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32)
        | u64::from(device.mmio_read(RGFX_REG_FEATURES_LO.into()));
    let wanted = RGFX_FEATURE_POOL | RGFX_FEATURE_POOL_ADDRESSES;
    assert_eq!(offered & wanted, wanted);
    device.mmio_write(RGFX_REG_DRIVER_FEATURES_HI.into(), (wanted >> 32) as u32);
    let at = adds.recv_timeout(Duration::from_secs(10)).unwrap();
    device.pool_added(at).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    guest.send(&device, pool_take(1, 0x1_8000));
    let first = crate::pool::HOST_BLOCK_ADDRESSES;
    assert_eq!(pool_block(&mut guest), (RGFX_STATUS_OK, 0, 0x2_0000, first));
    guest.send(&device, pool_take(2, 0x1_0000));
    assert_eq!(
        pool_block(&mut guest),
        (RGFX_STATUS_OK, 0x2_0000, 0x1_0000, first + 0x2_0000)
    );
    let mut heap = heap_over_pool(obj(1, 1), 0, 0x2_0000);
    heap[24..32].copy_from_slice(&first.to_le_bytes());
    guest.send(&device, heap);
    assert!(eventually(|| device.decoder_object_count() == 1));
    assert_eq!(device.decoder_gpu_address(obj(1, 1)), Some(first));
}

/// A `PRIVATE_TAKE` by context `context` of `length` bytes, as the kext posts it.
#[cfg(not(windows))]
fn private_take(context: u32, length: u64) -> Vec<u8> {
    private_take_for(context, length, RGFX_PRIVATE_HOLDS_ANYTHING)
}

/// [`private_take`], of a block for what `holds` says.
#[cfg(not(windows))]
fn private_take_for(context: u32, length: u64, holds: u32) -> Vec<u8> {
    RgfxPrivateTake {
        header: RgfxMsgHeader::of(RGFX_CMD_PRIVATE_TAKE, 0, 0),
        context,
        holds,
        length,
    }
    .as_bytes()
    .to_vec()
}

/// A `PRIVATE_GIVE` by context `context` of its block of `length` bytes at `gpu_address`.
#[cfg(not(windows))]
fn private_give(context: u32, gpu_address: u64, length: u64) -> Vec<u8> {
    RgfxPrivateGive {
        header: RgfxMsgHeader::of(RGFX_CMD_PRIVATE_GIVE, 0, 0),
        context,
        reserved_14: 0,
        gpu_address,
        length,
    }
    .as_bytes()
    .to_vec()
}

/// A take's `PRIVATE_BLOCK`: its status, GPU address and length.
#[cfg(not(windows))]
fn private_block(guest: &mut Guest) -> (u32, u64, u64) {
    let bytes = next_event(guest, RGFX_EVT_PRIVATE_BLOCK);
    let block = RgfxPrivateBlock::read_from_bytes(&bytes).unwrap();
    assert_eq!(block.header.seqno, guest.seqno);
    (block.status, block.gpu_address, block.length)
}

/// A `BUFFER_CREATE` of a Private buffer `obj_id` of `length` bytes at `gpu_address`.
#[cfg(not(windows))]
fn private_buffer_at(obj_id: u64, gpu_address: u64, length: u64) -> Vec<u8> {
    RgfxBufferCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_BUFFER_CREATE, 0, 0),
        obj_id,
        gpu_address,
        length,
        options: 0x20,
        ..RgfxBufferCreate::default()
    }
    .as_bytes()
    .to_vec()
}

/// A `HEAP_CREATE` of a Private Automatic heap `obj_id` of `size_bytes` at `gpu_address`.
#[cfg(not(windows))]
fn private_heap_at(obj_id: u64, gpu_address: u64, size_bytes: u64) -> Vec<u8> {
    RgfxHeapCreate {
        header: RgfxMsgHeader::of(RGFX_CMD_HEAP_CREATE, 0, 0),
        obj_id,
        gpu_address,
        size_bytes,
        options: 0x20,
        heap_type: 0,
    }
    .as_bytes()
    .to_vec()
}

/// Every device offers `PRIVATE_BLOCKS`; a guest that took it takes Private blocks, each the
/// host's pick from 2^44 up on a platform whose blocks have none (each block's span its pages and
/// a guard page on the 32 KiB granule), a take of no bytes invalid; a buffer at an address in the
/// block is pinned there, and the block is given back only once nothing lies in it, by its own
/// context alone; a context's close gives back its blocks, its heaps' among them; and the device's
/// reset frees every block
#[cfg(not(windows))]
#[test]
fn a_guest_s_private_block_is_taken_held_by_its_objects_and_given_back() {
    use crate::pool::PRIVATE_BASE;
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    let offered = u64::from(device.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32;
    assert_eq!(
        offered & RGFX_FEATURE_PRIVATE_BLOCKS,
        RGFX_FEATURE_PRIVATE_BLOCKS
    );
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_PRIVATE_BLOCKS >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let blocks = device.control.private_blocks.clone();
    guest.send(&device, private_take(1, 0x1_8000));
    assert_eq!(
        private_block(&mut guest),
        (RGFX_STATUS_OK, PRIVATE_BASE, 0x2_0000)
    );
    let second = PRIVATE_BASE + 0x2_8000;
    guest.send(&device, private_take(2, 0x1_0000));
    assert_eq!(
        private_block(&mut guest),
        (RGFX_STATUS_OK, second, 0x1_0000)
    );
    guest.send(&device, private_take(1, 0));
    assert_eq!(
        private_block(&mut guest),
        (RGFX_STATUS_INVALID_ARGUMENT, 0, 0)
    );
    // A buffer in the block is pinned at its address, and holds the block.
    guest.send(
        &device,
        private_buffer_at(obj(1, 1), PRIVATE_BASE + 0x1000, 0x1000),
    );
    assert!(eventually(|| device.decoder_object_count() == 1));
    assert_eq!(
        device.decoder_gpu_address(obj(1, 1)),
        Some(PRIVATE_BASE + 0x1000)
    );
    let status = answered(&device, &mut guest, private_give(1, PRIVATE_BASE, 0x2_0000));
    assert_eq!(status, RGFX_STATUS_REFUSED, "the buffer lies in it");
    let status = answered(&device, &mut guest, private_give(2, PRIVATE_BASE, 0x2_0000));
    assert_eq!(status, RGFX_STATUS_NOT_FOUND, "another context's");
    guest.send(&device, object_destroy(obj(1, 1)));
    let status = answered(&device, &mut guest, private_give(1, PRIVATE_BASE, 0x2_0000));
    assert_eq!(status, RGFX_STATUS_OK);
    assert_eq!(blocks.held(), [(second, 2, 0x1_0000, false)]);
    let status = answered(&device, &mut guest, private_give(1, PRIVATE_BASE, 0x2_0000));
    assert_eq!(status, RGFX_STATUS_NOT_FOUND);
    // The context's close gives back the blocks it held, its heaps' among them.
    guest.send(&device, private_heap_at(obj(2, 1), second, 0x1_0000));
    assert!(eventually(|| device.decoder_object_count() == 1));
    assert_eq!(device.decoder_gpu_address(obj(2, 1)), Some(second));
    let status = answered(&device, &mut guest, context_close(2));
    assert_eq!(status, RGFX_STATUS_OK);
    assert!(blocks.held().is_empty());
    assert_eq!(device.decoder_object_count(), 0);
    // The device's reset frees every block.
    guest.send(&device, private_take(3, 0x1_0000));
    assert_eq!(private_block(&mut guest).0, RGFX_STATUS_OK);
    assert_eq!(blocks.held().len(), 1);
    // The control thread carries out the host's side of the reset after `reset` returns.
    device.reset();
    assert!(eventually(|| blocks.held().is_empty()));
}

/// A `PRIVATE_TAKE`'s word of what its block holds stays with the block: a heap in one for buffers
/// alone makes nothing, where a buffer is made; a word the device does not know, or none, takes a
/// block for anything, whose heap is made
#[cfg(not(windows))]
#[test]
fn a_private_take_s_word_keeps_heaps_out_of_a_block_for_buffers() {
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_PRIVATE_BLOCKS >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    let words = [
        (RGFX_PRIVATE_HOLDS_ANYTHING, true),
        (RGFX_PRIVATE_HOLDS_BUFFERS, false),
        (RGFX_PRIVATE_HOLDS_BUFFERS + 1, true),
        (u32::MAX, true),
    ];
    for (n, (word, heap_made)) in (1..).step_by(2).zip(words) {
        guest.send(&device, private_take_for(1, 0x1_0000, word));
        let (status, block, _) = private_block(&mut guest);
        assert_eq!(status, RGFX_STATUS_OK);
        guest.send(&device, private_heap_at(obj(1, n), block, 0x4000));
        let buffer = obj(1, n + 1);
        guest.send(&device, private_buffer_at(buffer, block + 0x8000, 0x1000));
        assert!(eventually(|| device.decoder_gpu_address(buffer).is_some()));
        let heap = device.decoder_gpu_address(obj(1, n));
        assert_eq!(heap, heap_made.then_some(block), "word {word}");
    }
}

/// A context's give of its Private block asks only whether an object of its own lies in it:
/// another context's buffer pinned at an address in the block, its own pick there, which the
/// testkit's platform keeps as it keeps every pin, does not keep the block from its holder.
#[cfg(not(windows))]
#[test]
fn a_private_give_is_held_by_the_giver_s_objects_alone() {
    use crate::pool::PRIVATE_BASE;
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_HI.into(),
        (RGFX_FEATURE_PRIVATE_BLOCKS >> 32) as u32,
    );
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    guest.send(&device, private_take(1, 0x1_0000));
    assert_eq!(
        private_block(&mut guest),
        (RGFX_STATUS_OK, PRIVATE_BASE, 0x1_0000)
    );
    guest.send(
        &device,
        private_buffer_at(obj(2, 1), PRIVATE_BASE + 0x1000, 0x1000),
    );
    assert!(eventually(|| device.decoder_object_count() == 1));
    assert_eq!(
        device.decoder_gpu_address(obj(2, 1)),
        Some(PRIVATE_BASE + 0x1000),
        "the testkit's platform keeps the pin"
    );
    let status = answered(&device, &mut guest, private_give(1, PRIVATE_BASE, 0x1_0000));
    assert_eq!(
        status, RGFX_STATUS_OK,
        "no object of context 1's lies in it"
    );
    assert!(device.control.private_blocks.held().is_empty());
}

/// On the rt platform a display's window has a sink, the rt platform's (`rt_window`), on rt's
/// device, and making it refuses nothing.
#[test]
fn rt_s_window_has_a_sink_on_vulkan() {
    use reims_vgpu_vulkan::RtPlatform;
    let refused = || {
        (reims_vgpu_vulkan::answer::counts().into_iter())
            .filter(|(c, _)| c.starts_with("rt-"))
            .collect::<Vec<_>>()
    };
    let before = refused();
    let platform = crate::rt_test_end::platform();
    let region = Arc::new(Region::new(reims_vgpu_graphics::REGION_SIZE as usize).unwrap());
    let presented = Arc::new(Presented::<RtPlatform>::default());
    let shown = Arc::new(Shown::default());
    assert!(scanout_sink(&platform, &region, &shown, &presented).is_some());
    assert_eq!(refused(), before);
}

/// A snapshot's save leaves the device's quiesce as it found it, whatever it answers: a host that
/// did not quiesce the device finds it running again, and one that did (QEMU's migration notifier,
/// which ends it at the migration's end) finds it still quiesced.
#[test]
fn a_snapshot_save_leaves_the_device_s_quiesce_as_it_found_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    let _ = saved(&device);
    assert!(!device.device.is_quiesced());
    device.quiesce().unwrap();
    let _ = saved(&device);
    assert!(device.device.is_quiesced());
    device.unquiesce();
    assert!(!device.device.is_quiesced());
}

/// A snapshot's save is refused, with one error line, while the guest holds a GPU object no record
/// makes again, as none is kept on a platform that gives no blocks, ahead of the pool's and the
/// Private blocks' checks and of any readback; a device that holds none still saves
#[test]
fn a_snapshot_save_is_refused_while_the_guest_holds_an_object() {
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Error);
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let empty = saved(&device);
    let mut guest = Guest::new(&device);
    guest.send(&device, event_create(obj(1, 10)));
    assert!(eventually(|| device.decoder_object_count() == 1));
    let held = saved(&device);
    let lines = lines.end();
    assert!(empty.is_ok_and(|bytes| !bytes.is_empty()));
    let held = held.unwrap_err();
    assert_eq!(held.error(), Error::HostResources);
    assert!(held.why().contains("1 GPU object(s) (1 event)"), "{held:?}");
    assert!(!device.device.is_quiesced());
    let refused: Vec<&String> = (lines.iter())
        .filter(|line| line.contains("snapshot refused"))
        .collect();
    assert_eq!(refused.len(), 1, "{lines:?}");
    assert!(
        refused[0].contains("1 GPU object(s) (1 event)"),
        "{lines:?}"
    );
}

/// A snapshot's save is refused, with one error line, while a `BLOCK_RELEASE` the device took is
/// not yet answered, the guest holding no object and no IOSurface: the guest holds the block
/// until the answer, which a snapshot does not record, so after a load no answer would come. The
/// release of an uncached surface's block the display shows is owed until the guest's
/// next present shows something else: a save before it is refused, its line naming the release,
/// and once the release is answered none is owed, its count falling just after the answer on the
/// thread that gave it
#[test]
fn a_snapshot_save_is_refused_while_a_block_release_is_owed_its_answer() {
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Error);
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    let (mut guest, _ring) = surface_and_queue(&device);
    let status = answered(&device, &mut guest, present_surface(0x77));
    assert_eq!(status, RGFX_STATUS_OK);
    // The guest destroys the texture, its buffer and the queue, and releases the block, which
    // the display still shows.
    guest.send(&device, object_destroy(obj(1, 3)));
    guest.send(&device, object_destroy(obj(1, 2)));
    guest.send(&device, object_destroy(obj(1, 1)));
    guest.send(&device, block_release(1, BLOCK, 0x1_0000));
    let release = guest.seqno;
    assert!(
        holds_objects(&device, 0),
        "the guest's objects were not destroyed"
    );
    assert!(
        quiet(&guest),
        "the release was answered while the display shows the surface"
    );
    let owed = saved(&device);

    guest.send(&device, present_surface(0));
    let scanout = guest.seqno;
    assert_eq!(answer_of(&mut guest, scanout), RGFX_STATUS_OK);
    assert_eq!(answer_of(&mut guest, release), RGFX_STATUS_OK);
    let lines = lines.end();
    assert_eq!(kind(owed).err(), Some(Error::HostResources));
    assert!(!device.device.is_quiesced());
    // The thread that answered the release lets go of its count just after the answer.
    assert!(
        eventually(|| device.device.answers_owed() == 0),
        "the release is still owed after its answer"
    );
    let refused: Vec<&String> = (lines.iter())
        .filter(|line| line.contains("snapshot refused"))
        .collect();
    assert_eq!(refused.len(), 1, "{lines:?}");
    assert!(
        refused[0].contains("still waits for 1 answer(s) and 0 command buffer(s)"),
        "{lines:?}"
    );
}

/// Every host offers `QUEUE_BARRIER` in `FEATURES_LO`, and the guest's driver takes it or not: a
/// `DRIVER_FEATURES_LO` write of the offer reads back with it, and one of the offer without it, as
/// a kext built before the feature writes, reads back without it.
#[test]
fn queue_barrier_is_offered_and_taken_only_where_written() {
    let raised = Arc::new(AtomicU32::new(0));
    let device = headless(&raised);
    let offered = device.mmio_read(RGFX_REG_FEATURES_LO.into());
    assert_ne!(offered & RGFX_FEATURE_QUEUE_BARRIER, 0);
    for wanted in [offered, offered & !RGFX_FEATURE_QUEUE_BARRIER] {
        device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
        device.mmio_write(RGFX_REG_DRIVER_FEATURES_LO.into(), wanted);
        let taken = device.mmio_read(RGFX_REG_DRIVER_FEATURES_LO.into());
        assert_eq!(
            taken & RGFX_FEATURE_QUEUE_BARRIER,
            wanted & RGFX_FEATURE_QUEUE_BARRIER,
            "{wanted:#x} written"
        );
    }
}

/// A snapshot's load takes the driver features the saving device's guest took: a device made as
/// it was loads a snapshot whose guest took nothing, and one whose guest took every feature
/// offered (`QUEUE_BARRIER` among them), and reads back what was taken. A snapshot whose guest
/// took a feature the device does not offer is refused as not this device's, with a reason naming
/// the bit, one error line, and the device as it was, nothing taken and nothing quiesced:
/// `MULTI_DISPLAY`, which a device of one display does not offer, and each bit an older library
/// offered and none does now.
#[test]
fn a_snapshot_load_is_refused_where_its_guest_took_a_feature_the_device_does_not_offer() {
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Error);
    let raised = Arc::new(AtomicU32::new(0));
    let taken = |device: &GraphicsDevice<FakePlatform>| {
        let lo = device.mmio_read(RGFX_REG_DRIVER_FEATURES_LO.into());
        let hi = device.mmio_read(RGFX_REG_DRIVER_FEATURES_HI.into());
        let ext = device.mmio_read(RGFX_REG_DRIVER_FEATURES_EXT.into());
        (u64::from(lo) | (u64::from(hi) << 32), ext)
    };
    let saved_by = |take_all: bool| {
        let saver = headless(&raised);
        saver.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
        if take_all {
            for (offer, take) in [
                (RGFX_REG_FEATURES_LO, RGFX_REG_DRIVER_FEATURES_LO),
                (RGFX_REG_FEATURES_HI, RGFX_REG_DRIVER_FEATURES_HI),
                (RGFX_REG_FEATURES_EXT, RGFX_REG_DRIVER_FEATURES_EXT),
            ] {
                saver.mmio_write(take.into(), saver.mmio_read(offer.into()));
            }
        }
        saver.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
        (saved(&saver).unwrap(), taken(&saver))
    };

    let (none, none_taken) = saved_by(false);
    assert_eq!(none_taken, (0, 0));
    let loader = headless(&raised);
    assert_eq!(loaded(&loader, &none), Ok(()));
    assert_eq!(taken(&loader), (0, 0));

    let (all, all_taken) = saved_by(true);
    let loader = headless(&raised);
    assert_eq!(loaded(&loader, &all), Ok(()));
    assert_eq!(taken(&loader), all_taken);

    // `MANAGED_TWO_COPIES` was `FEATURES_EXT`'s bit 9, `MANAGED_AT_OFFSET` bit 14 and
    // `HEAP_OVER_PAGES` bit 15, and `PIPELINE_ANSWERS` bit 47.
    for (lo_hi, ext) in [
        (RGFX_FEATURE_MULTI_DISPLAY, 0),
        (0, 1 << 9),
        (1 << 14, 0),
        (1 << 15, 0),
        (1 << 47, 0),
    ] {
        let mut snap = header_of(&all);
        let mut dev_slice: &[u8] = &snap.device_snapshot;
        let mut dev_snap =
            reims_vgpu_graphics::snapshot::DeviceSnapshot::decode(&mut dev_slice).unwrap();
        dev_snap.driver_features |= lo_hi;
        dev_snap.driver_features_ext |= ext;
        snap.device_snapshot.clear();
        dev_snap.encode(&mut snap.device_snapshot);
        let loader = headless(&raised);
        let offered = u64::from(loader.mmio_read(RGFX_REG_FEATURES_HI.into())) << 32
            | u64::from(loader.mmio_read(RGFX_REG_FEATURES_LO.into()));
        assert_eq!(offered & lo_hi, 0);
        assert_eq!(loader.mmio_read(RGFX_REG_FEATURES_EXT.into()) & ext, 0);
        let refused = loaded(&loader, &bytes_of(&snap)).unwrap_err();
        assert_eq!(refused.error(), Error::InvalidArgument);
        assert!(!loader.device.is_quiesced());
        assert_eq!(taken(&loader), (0, 0));
        let bit = if lo_hi != 0 {
            format!("{lo_hi:#x}")
        } else {
            format!("{ext:#x}")
        };
        assert!(refused.why().contains(&bit), "{bit}: {refused:?}");
    }
    // The refusals are of one kind, whose first line alone is an error's.
    let lines = lines.end();
    let refusals: Vec<&String> = (lines.iter())
        .filter(|line| line.contains("snapshot load refused"))
        .collect();
    assert_eq!(refusals.len(), 1, "{lines:?}");
    assert!(
        refusals[0].contains(&format!("{RGFX_FEATURE_MULTI_DISPLAY:#x}")),
        "{lines:?}"
    );
    assert_ne!(all_taken.0 & u64::from(RGFX_FEATURE_QUEUE_BARRIER), 0);
}

/// A snapshot's check gives the save's refusal of a device whose guest holds a GPU object, with
/// the save's one error line, and passes one that holds none, each without stopping the device
#[test]
fn a_snapshot_check_is_refused_while_the_guest_holds_an_object_and_stops_nothing() {
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Error);
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let empty = kind(device.snapshot_check());
    let empty_quiesced = device.device.is_quiesced();
    let mut guest = Guest::new(&device);
    guest.send(&device, event_create(obj(1, 10)));
    assert!(eventually(|| device.decoder_object_count() == 1));
    let held = kind(device.snapshot_check());
    let lines = lines.end();
    assert_eq!(empty, Ok(()));
    assert!(!empty_quiesced);
    assert_eq!(held, Err(Error::HostResources));
    assert!(!device.device.is_quiesced());
    let refused: Vec<&String> = (lines.iter())
        .filter(|line| line.contains("snapshot refused"))
        .collect();
    assert_eq!(refused.len(), 1, "{lines:?}");
    assert!(
        refused[0].contains("1 GPU object(s) (1 event)"),
        "{lines:?}"
    );
}

/// A quiesce, a snapshot's save and its load are refused while the GPU's work does not end, as a
/// command buffer's that waits for an event the stopped guest would signal does not. The save's
/// refusal is the quiesce's, whose error line the process writes once, and the load's has a line
/// of its own. The quiesce and the save leave the device running
#[test]
fn a_snapshot_is_refused_while_the_gpu_s_work_does_not_end() {
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Error);
    let raised = Arc::new(AtomicU32::new(0));
    let (device, platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let bytes = saved(&device).unwrap();
    platform.world().keep_gpu_busy(true);
    let quiesce = kind(device.quiesce());
    assert!(!device.device.is_quiesced());
    let save = kind(saved(&device));
    assert!(!device.device.is_quiesced());
    let load = kind(loaded(&device, &bytes));
    let lines = lines.end();
    assert_eq!(quiesce, Err(Error::HostResources));
    assert_eq!(save.err(), Some(Error::HostResources));
    assert_eq!(load, Err(Error::HostResources));
    let refused = |what: &str| {
        (lines.iter())
            .filter(|line| line.starts_with(what) && line.contains("the GPU's work"))
            .count()
    };
    assert_eq!(refused("snapshot refused"), 1, "{lines:?}");
    assert_eq!(refused("snapshot load refused"), 1, "{lines:?}");
}

/// A load has the platform free what it was given back and has yet to free, whose GPU addresses
/// the snapshot's blocks may need
#[test]
fn a_load_has_the_imports_given_back_freed() {
    use reims_vgpu_vulkan::core::host::HostPtr;
    use reims_vgpu_vulkan::core::platform::HostRange;
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let bytes = saved(&device).unwrap();

    let (loader, platform) = headless_on(&raised);
    platform.world().run_deallocators_late();
    let mut memory = vec![0u64; 512];
    let freed = Arc::new(AtomicBool::new(false));
    let done = Arc::clone(&freed);
    // SAFETY: the memory outlives the buffer and its deallocator, which runs below at the latest.
    let host = unsafe { HostRange::new(HostPtr::from_ptr(memory.as_mut_ptr()), 4096) };
    let free = Box::new(move || done.store(true, Ordering::SeqCst));
    let made = (platform.device()).new_buffer_over_host_memory(host, 0, Some(free));
    drop(made.expect("a buffer over the memory"));
    assert!(!freed.load(Ordering::SeqCst));
    assert_eq!(kind(loaded(&loader, &bytes)), Ok(()));
    assert!(freed.load(Ordering::SeqCst));
}

/// `device`'s snapshot, whole.
pub(super) fn saved<P: ApiPlatform>(device: &GraphicsDevice<P>) -> Result<Vec<u8>, Refused> {
    let mut bytes = Vec::new();
    device.snapshot_save(&mut |next| {
        bytes.extend_from_slice(next);
        true
    })?;
    Ok(bytes)
}

/// `device`'s load of the snapshot `bytes`, all of which a load that succeeds takes.
fn loaded<P: ApiPlatform>(device: &GraphicsDevice<P>, bytes: &[u8]) -> Result<(), Refused> {
    let mut left = bytes;
    device.snapshot_load(&mut |into| {
        let Some((next, rest)) = left.split_at_checked(into.len()) else {
            return false;
        };
        into.copy_from_slice(next);
        left = rest;
        true
    })?;
    assert_eq!(left.len(), 0, "bytes the load did not take");
    Ok(())
}

/// The header of a snapshot's `bytes` ([`crate::snapshot_bytes`]).
fn header_of(bytes: &[u8]) -> snapshot::VgpuSnapshot {
    let length = u64::from_le_bytes(*bytes.first_chunk().unwrap());
    let end = 8 + usize::try_from(length).unwrap();
    snapshot::VgpuSnapshot::decode(&bytes[8..end]).unwrap()
}

/// A snapshot's bytes of the header `snap`, which names no block that has bytes.
fn bytes_of(snap: &snapshot::VgpuSnapshot) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut to = |next: &[u8]| {
        bytes.extend_from_slice(next);
        true
    };
    let mut writer = Writer::new(&mut to);
    writer.header(&snap.encode()).unwrap();
    writer.raw(&snapshot::SNAPSHOT_END).unwrap();
    bytes
}

/// The copy of a cached surface into the guest's pages, in the fake's log.
const COPY_INTO_PAGES: &str = "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";

/// [`unrefreshed_surface_device`] with context 1's cached IOSurface shown
/// ([`show_cached_surface`]) and then written by a command buffer that has completed, a blit into
/// the buffer over the surface, so its cache holds bytes the guest's pages lack; with the
/// platform and the RAM.
fn written_cached_surface() -> (
    GraphicsDevice<FakePlatform>,
    Arc<FakePlatform>,
    reims_vgpu_vulkan::core::testkit::GuestRam,
) {
    use reims_vgpu_graphics::ops::blit::{RGFX_OP_BLIT_FILL_BUFFER, RgfxBlitOpFillBuffer};
    use reims_vgpu_graphics::ops::{
        RGFX_OP_ENCODER_BEGIN_BLIT, RGFX_OP_ENCODER_END, RGFX_OP_SURFACE_USE,
        RGFX_SURFACE_USE_WRITES, RgfxOpSurfaceUse,
    };

    let (device, platform, ram, mut guest, page) = unrefreshed_surface_device();
    show_cached_surface(&device, &mut guest, page, (obj(1, 2), obj(1, 3), 1));
    assert_eq!(
        create_queue(&device, &mut guest, 1, 1, (SUBMIT, COMPLETE), 0x1_0000, 0),
        RGFX_STATUS_OK
    );
    let mut ring = QueueRing::new(&device, SUBMIT, COMPLETE, 0x1_0000);
    let writes = RgfxOpSurfaceUse {
        block_offset: SURFACE_BLOCK,
        cpu_gen: 0,
        flags: RGFX_SURFACE_USE_WRITES,
        reserved_14: 0,
    };
    let fill = RgfxBlitOpFillBuffer {
        buffer_obj_id: obj(1, 2),
        range_location: 0,
        range_length: page,
        value: 7,
        ..RgfxBlitOpFillBuffer::default()
    };
    let ops: [(u16, &[u8]); 4] = [
        (RGFX_OP_SURFACE_USE, writes.as_bytes()),
        (RGFX_OP_ENCODER_BEGIN_BLIT, &[]),
        (RGFX_OP_BLIT_FILL_BUFFER, fill.as_bytes()),
        (RGFX_OP_ENCODER_END, &[]),
    ];
    ring.send(&device, command_buffer_of(obj(1, 1), 100, &ops));
    ring.event().expect("the command buffer's CB_COMPLETE");
    (device, platform, ram)
}

/// The copies of cached surfaces into the guest's pages asked of the platform since `mark`.
fn copies_into_pages(platform: &FakePlatform, mark: u64) -> usize {
    (platform.call_log().since(mark).iter())
        .filter(|call| call.sel == COPY_INTO_PAGES)
        .count()
}

/// What `run` answers, and the error lines it logs.
fn with_error_lines<T>(run: impl FnOnce() -> T) -> (T, Vec<String>) {
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Error);
    let answer = run();
    let lines = lines.end();
    (answer, lines)
}

/// A quiesce while the guest is part way through sending a library is refused, with its reason, and
/// leaves the device running, so that a save is refused before it writes any of the guest's memory.
/// The check of the running device lets it pass, and once the library is whole and gone, so does
/// the quiesce
#[test]
fn a_quiesce_is_refused_while_a_library_is_still_being_sent() {
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut guest = Guest::new(&device);
    const BLOCK: u64 = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000;
    // SAFETY: as `Guest`'s helpers; the span lies in the region.
    unsafe { guest.write((BLOCK + 0x1000) as usize, &[1u8, 2, 3, 4]) };
    guest.send(&device, block_grant(1, BLOCK, 0x1_0000));
    let half = |at: u64| {
        RgfxLibraryFromRegion {
            header: RgfxMsgHeader::of(RGFX_CMD_LIBRARY_FROM_REGION, 0, 0),
            obj_id: obj(1, 10),
            region_offset: BLOCK + 0x1000 + at,
            byte_length: 2,
            total_length: 4,
            chunk_offset: at,
            ack_offset: BLOCK,
            ack_value: at + 1,
            ..RgfxLibraryFromRegion::default()
        }
        .as_bytes()
        .to_vec()
    };
    guest.send(&device, half(0));
    // SAFETY: as above.
    let acked = || unsafe { guest.load_u64(BLOCK as usize) } == 1;
    assert!(eventually(acked), "the first half was not taken");
    assert_eq!(kind(device.snapshot_check()), Ok(()));
    let refused = device.quiesce().unwrap_err();
    assert_eq!(refused.error(), Error::HostResources);
    let why = refused.why();
    assert!(why.contains("a library still being sent"), "{why}");
    assert!(!device.device.is_quiesced());

    let made = answered(&device, &mut guest, half(2));
    assert_eq!(made, RGFX_STATUS_OK);
    guest.send(&device, object_destroy(obj(1, 10)));
    assert!(holds_objects(&device, 0), "the library was not destroyed");
    assert_eq!(kind(device.quiesce()), Ok(()));
    device.unquiesce();
}

/// A quiesce whose copy of a cached surface's last GPU write into the guest's pages the platform
/// refuses is refused, with an error line, and leaves the device running: a snapshot of the pages
/// would lack the write. The next quiesce copies it
#[test]
fn a_quiesce_whose_surface_copy_is_refused_is_refused() {
    use reims_vgpu_vulkan::core::testkit::Step;

    let (device, platform, _ram) = written_cached_surface();
    platform.script().push(COPY_INTO_PAGES, Step::Nil);
    let (refused, lines) = with_error_lines(|| kind(device.quiesce()));
    assert_eq!(refused, Err(Error::HostResources));
    assert!(!device.device.is_quiesced());
    let said = "snapshot refused: the last GPU writes of 1 IOSurface(s) were not copied";
    assert_eq!(
        lines.iter().filter(|line| line.starts_with(said)).count(),
        1,
        "{lines:?}"
    );

    let mark = platform.call_log().mark();
    assert_eq!(device.quiesce(), Ok(()));
    assert_eq!(copies_into_pages(&platform, mark), 1, "copied again");
    device.unquiesce();
}

/// A quiesce whose copy of a cached surface the GPU does not end is refused 5 s after it was asked,
/// with an error line, and leaves the device running: the host's main loop waits in it, so a copy
/// waited for without a bound would hold the VM's window, its QMP socket and its end. The next
/// quiesce, once the GPU goes on, copies it
#[test]
fn a_quiesce_whose_surface_copy_does_not_end_is_refused() {
    let (device, platform, _ram) = written_cached_surface();
    let world = platform.world();
    let ends = world.auto_complete();
    world.set_auto_complete(None);
    let mark = platform.call_log().mark();
    let (refused, lines) = with_error_lines(|| {
        std::thread::scope(|scope| {
            let quiesce = scope.spawn(|| kind(device.quiesce()));
            let asked = eventually(|| copies_into_pages(&platform, mark) == 1);
            std::thread::sleep(Duration::from_millis(50));
            let waited = !quiesce.is_finished();
            world.clock.advance(GPU_IDLE_WITHIN);
            // Ends a quiesce with no bound, which the lines then tell.
            let ended = eventually(|| quiesce.is_finished());
            world.complete_all(CompleteOn::Caller);
            let refused = quiesce.join().expect("the quiesce");
            assert!(asked && waited && ended, "{asked} {waited} {ended}");
            refused
        })
    });
    assert_eq!(refused, Err(Error::HostResources));
    assert!(!device.device.is_quiesced());
    let said = "snapshot refused: the last GPU writes of 1 IOSurface(s) were not copied";
    assert_eq!(
        lines.iter().filter(|line| line.starts_with(said)).count(),
        1,
        "{lines:?}"
    );
    world.set_auto_complete(ends);
    assert_eq!(device.quiesce(), Ok(()));
    device.unquiesce();
}

/// A quiesce while the GPU's work does not end is refused before it asks for any copy of a cached
/// surface, whose end it would wait for behind that work with no bound; the write is copied by
/// the next quiesce, once the work has ended
#[test]
fn a_quiesce_asks_for_no_surface_copy_behind_work_that_does_not_end() {
    let (device, platform, _ram) = written_cached_surface();
    platform.world().keep_gpu_busy(true);
    let mark = platform.call_log().mark();
    let (refused, lines) = with_error_lines(|| kind(device.quiesce()));
    assert_eq!(refused, Err(Error::HostResources));
    assert!(!device.device.is_quiesced());
    let said = "snapshot refused: the GPU's work under way had not ended";
    assert_eq!(
        lines.iter().filter(|line| line.starts_with(said)).count(),
        1,
        "{lines:?}"
    );
    assert_eq!(copies_into_pages(&platform, mark), 0);

    platform.world().keep_gpu_busy(false);
    assert_eq!(device.quiesce(), Ok(()));
    assert_eq!(copies_into_pages(&platform, mark), 1);
    device.unquiesce();
}

/// A snapshot whose blocks were captured on another GPU, driver or build is refused, with one
/// error line that says so, before the load stops the device, makes anything on the platform or
/// reads past the snapshot's header
#[test]
fn a_snapshot_load_is_refused_where_another_gpu_driver_or_build_saved_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let (saver, _platform) = headless_on(&raised);
    saver.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut snap = header_of(&saved(&saver).unwrap());
    assert!(snap.replay_identity.bytes.is_empty());
    snap.replay_identity.bytes = b"another GPU's".to_vec();
    snap.replay_identity.card = "Card A".to_owned();
    let (loader, platform) = headless_on(&raised);
    let bytes = bytes_of(&snap);
    let header = bytes.len() - snapshot::SNAPSHOT_END.len();
    let (mark, mut read) = (platform.call_log().mark(), 0);
    let (refused, lines) = with_error_lines(|| {
        kind(loader.snapshot_load(&mut |into| {
            into.copy_from_slice(&bytes[read..read + into.len()]);
            read += into.len();
            true
        }))
    });
    assert_eq!(refused, Err(Error::InvalidArgument));
    assert_eq!(read, header);
    let made = platform.call_log().sels_since(mark);
    assert!(!made.iter().any(|sel| sel.starts_with("new")), "{made:?}");
    assert!(!loader.device.is_quiesced());
    let said = "snapshot load refused: the VM was suspended on other graphics (Card A;";
    assert_eq!(
        lines.iter().filter(|line| line.starts_with(said)).count(),
        1,
        "{lines:?}"
    );
    snap.replay_identity = crate::pool::ReplayIdentity::default();
    assert_eq!(loaded(&loader, &bytes_of(&snap)), Ok(()));
}

/// A load makes the guest's objects on a thread of its own, with a driver's stack, not on the
/// host's, which in QEMU is a coroutine with 1 MiB
#[test]
fn a_snapshot_load_makes_the_guest_s_objects_off_the_host_s_stack() {
    let raised = Arc::new(AtomicU32::new(0));
    let (saver, _platform) = headless_on(&raised);
    saver.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let mut snap = header_of(&saved(&saver).unwrap());
    snap.libraries = vec![snapshot::SavedLibrary(b"a library".to_vec())];
    let (loader, platform) = headless_on(&raised);
    let mark = platform.call_log().mark();
    assert_eq!(loaded(&loader, &bytes_of(&snap)), Ok(()));
    let made: Vec<Option<String>> = (platform.call_log().since(mark).into_iter())
        .filter(|call| call.sel == "newLibraryWithData:error:")
        .map(|call| call.thread)
        .collect();
    assert_eq!(made, [Some(super::LOAD_THREAD.to_owned())]);
}

/// A snapshot of another version's layout is refused in words that say so, whatever its blocks'
/// GPU, driver and build say, before the load stops the device or makes anything on the platform;
/// bytes that name no snapshot are refused as damaged
#[test]
fn a_snapshot_load_is_refused_where_another_version_saved_it() {
    let raised = Arc::new(AtomicU32::new(0));
    let (saver, _platform) = headless_on(&raised);
    saver.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let bytes = saved(&saver).unwrap();
    let (loader, platform) = headless_on(&raised);
    let refused = |at: usize, new: &[u8]| {
        let mut bytes = bytes.clone();
        bytes[at..at + new.len()].copy_from_slice(new);
        let (mark, mut read) = (platform.call_log().mark(), 0);
        let refused = (loader.snapshot_load(&mut |into| {
            into.copy_from_slice(&bytes[read..read + into.len()]);
            read += into.len();
            true
        }))
        .unwrap_err();
        assert_eq!(refused.error(), Error::InvalidArgument);
        let made = platform.call_log().sels_since(mark);
        assert!(!made.iter().any(|sel| sel.starts_with("new")), "{made:?}");
        assert!(!loader.device.is_quiesced());
        refused.why().to_owned()
    };
    // The header's length, its name, then its version.
    let version = 8 + snapshot::SNAPSHOT_MAGIC.len();
    for other in [
        0,
        snapshot::SNAPSHOT_VERSION - 1,
        snapshot::SNAPSHOT_VERSION + 1,
    ] {
        assert_eq!(
            refused(version, &other.to_le_bytes()),
            "the VM was suspended by another version of reims-vgpu"
        );
    }
    assert!(refused(8, b"RVGSNAP0").contains("damaged"));
    assert_eq!(loaded(&loader, &bytes), Ok(()));
}

/// A snapshot's load is refused, with one error line, into a device whose guest already made an
/// object, and leaves that device as it was: running, the object still there
#[test]
fn a_snapshot_load_is_refused_into_a_device_a_guest_already_used() {
    let lines = reims_vgpu_vulkan::core::testkit::logs::written(log::LevelFilter::Error);
    let raised = Arc::new(AtomicU32::new(0));
    let (device, _platform) = headless_on(&raised);
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    let bytes = saved(&device).unwrap();
    let mut guest = Guest::new(&device);
    guest.send(&device, event_create(obj(1, 10)));
    assert!(eventually(|| device.decoder_object_count() == 1));
    let refused = kind(loaded(&device, &bytes));
    let lines = lines.end();
    assert_eq!(refused, Err(Error::HostResources));
    assert!(!device.device.is_quiesced());
    assert_eq!(device.decoder_object_count(), 1);
    let refusals: Vec<&String> = (lines.iter())
        .filter(|line| line.contains("snapshot load refused"))
        .collect();
    assert_eq!(refusals.len(), 1, "{lines:?}");
    assert!(refusals[0].contains("1 GPU object(s)"), "{lines:?}");
}
