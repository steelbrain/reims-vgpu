//! The graphics device: the host side of the reims-graphics device (PCI 1234:5247, our own
//! protocol, `docs/graphics-kext/design.md`), [`RvgGraphicsDeviceConfig`], and the
//! `rvg_graphics_device_*` functions.
//!
//! The host makes the device, maps its region into the guest as BAR 2 (64-bit, prefetchable),
//! sends BAR 0's accesses and BAR 4's (the doorbell pages) to it, hands it the
//! `ioeventfd` it registers on `DOORBELL`, and raises MSI-X vector 0 when it asks. The guest's protocol is the wire header's
//! (`reims_graphics_wire.h`); this API needs none of it.

use std::ffi::{c_char, c_void};
use std::sync::Arc;

use reims_vgpu::{
    DisplayFrame, GraphicsCallbacks, GraphicsConfig, GraphicsDevice, GraphicsRaiseFn, GuestArch,
    GuestHoldFn, GuestSetsClockFn, PoolAddFn, PoolConfig, PoolRemoveFn, RawDoorbell, Refused,
    RegionMemory, ScanoutWrittenFn,
};
#[cfg(not(windows))]
use reims_vgpu::{DoorbellAt, GraphicsRouteDoorbellFn};

use crate::cursor::{
    RvgCursorGlyphFn, RvgCursorMoveFn, RvgCursorShowFn, RvgDisplayCoord, cursor_glyph, cursor_move,
    cursor_show,
};
use crate::ffi;
use crate::handle;
use crate::memory::{RvgMemoryMap, RvgMemoryRangeFile, memory_map};
use crate::sized::{self, HostStruct};
use crate::status::{RVG_ERR_INVALID_ARGUMENT, RVG_OK, RvgStatus, status};
use crate::table::Ctx;
use crate::window::{RvgWindowConfig, window_callbacks};
use crate::{Plat, null_handle};

/// The PCI vendor ID of the graphics device: a placeholder until its own is picked.
pub const RVG_GRAPHICS_PCI_VENDOR_ID: u16 = 0x1234;

/// The PCI device ID of the graphics device: a placeholder, as the vendor ID is.
pub const RVG_GRAPHICS_PCI_DEVICE_ID: u16 = 0x5247;

/// The PCI class of the graphics device: a display controller of class "other".
pub const RVG_GRAPHICS_PCI_CLASS: u16 = 0x0380;

/// The BAR of the graphics device's registers: 32-bit MMIO accesses, which the host sends to
/// rvg_graphics_device_mmio_read and rvg_graphics_device_mmio_write_taking, below the MSI-X
/// table.
pub const RVG_GRAPHICS_PCI_BAR_REGISTERS: u32 = 0;

/// The size of BAR 0.
pub const RVG_GRAPHICS_REGISTERS_SIZE: u32 = 0x1000;

/// Where in BAR 0 the MSI-X table starts, the PBA after it: the host's, not the library's.
pub const RVG_GRAPHICS_MSIX_OFFSET: u32 = 0x800;

/// The graphics device's MSI-X vectors.
pub const RVG_GRAPHICS_MSIX_VECTORS: u32 = 1;

/// The BAR of the graphics device's region (rvg_graphics_device_region): 64-bit and
/// prefetchable, over the region's memory, which the guest maps write-back.
pub const RVG_GRAPHICS_PCI_BAR_REGION: u32 = 2;

/// The size of BAR 2, what rvg_graphics_device_region answers.
pub const RVG_GRAPHICS_REGION_SIZE: u64 = 0x4000_0000;

/// The register the guest writes a ring's id to as its doorbell: the host's `ioeventfd` for it
/// matches the value RVG_GRAPHICS_DOORBELL_CONTROL, 4 bytes wide.
pub const RVG_GRAPHICS_REG_DOORBELL: u32 = 0x020;

/// The control ring's id, which the guest writes to RVG_GRAPHICS_REG_DOORBELL.
pub const RVG_GRAPHICS_DOORBELL_CONTROL: u32 = 0;

/// The most command queues' doorbells the device routes to the host at once (route_doorbell,
/// RvgGraphicsCallbacks).
pub const RVG_GRAPHICS_DOORBELL_ROUTES: u32 = 128;

/// Where the guest's allocations start in the region, the scanout among them: below it are the
/// control rings.
pub const RVG_GRAPHICS_ALLOCATIONS_OFFSET: u64 = 0x40_0000;

/// The BAR of the graphics device's doorbell pages: 32-bit MMIO, not prefetchable,
/// RVG_GRAPHICS_DOORBELLS_SIZE bytes. The guest's kext maps each process's own page into it, and
/// the process rings its queues there with no call into the kext. The host sends its 32-bit writes
/// to rvg_graphics_device_doorbell_write and answers its reads 0 itself.
pub const RVG_GRAPHICS_PCI_BAR_DOORBELLS: u32 = 4;

/// The BAR of the scanouts of displays 1 and up (rvg_graphics_device_scanouts), on a device whose
/// displays have a connected state (RvgGraphicsDeviceConfig's `connected_displays`) and on no
/// other: 32-bit and prefetchable, over the scanouts' memory, which the guest maps write-back,
/// and which the host maps into the BAR only while rvg_graphics_device_scanouts_open answers 1.
pub const RVG_GRAPHICS_PCI_BAR_SCANOUTS: u32 = 5;

/// The size of BAR 5, what rvg_graphics_device_scanouts answers.
pub const RVG_GRAPHICS_SCANOUTS_SIZE: u64 = 0x1000_0000;

/// The size of BAR 4: RVG_GRAPHICS_DOORBELL_PAGES pages of RVG_GRAPHICS_DOORBELL_PAGE_SIZE bytes.
pub const RVG_GRAPHICS_DOORBELLS_SIZE: u32 = 0x40_0000;

/// The bytes of one doorbell page; page `n`'s doorbell is its first byte, at
/// `n * RVG_GRAPHICS_DOORBELL_PAGE_SIZE` in BAR 4.
pub const RVG_GRAPHICS_DOORBELL_PAGE_SIZE: u32 = 0x4000;

/// How many doorbell pages BAR 4 holds.
pub const RVG_GRAPHICS_DOORBELL_PAGES: u32 = 256;

/// The `page` route_doorbell gives for a doorbell at RVG_GRAPHICS_REG_DOORBELL, on no page.
pub const RVG_GRAPHICS_DOORBELL_REGISTER: u32 = u32::MAX;

/// The most displays a graphics device has (RvgGraphicsDeviceConfig's `display_count`).
pub const RVG_GRAPHICS_DISPLAYS_MAX: u32 = 4;

const _: () = {
    use reims_vgpu_graphics::wire;
    assert!(RVG_GRAPHICS_PCI_VENDOR_ID == wire::RGFX_PCI_VENDOR_ID);
    assert!(RVG_GRAPHICS_PCI_DEVICE_ID == wire::RGFX_PCI_DEVICE_ID);
    assert!(RVG_GRAPHICS_PCI_CLASS == wire::RGFX_PCI_CLASS);
    assert!(RVG_GRAPHICS_PCI_BAR_REGISTERS == wire::RGFX_PCI_BAR_REGISTERS);
    assert!(RVG_GRAPHICS_REGISTERS_SIZE == wire::RGFX_REGISTERS_SIZE);
    assert!(RVG_GRAPHICS_MSIX_OFFSET == wire::RGFX_MSIX_OFFSET);
    assert!(RVG_GRAPHICS_MSIX_VECTORS == wire::RGFX_MSIX_VECTORS);
    assert!(RVG_GRAPHICS_PCI_BAR_REGION == wire::RGFX_PCI_BAR_REGION);
    assert!(RVG_GRAPHICS_REGION_SIZE == reims_vgpu_graphics::REGION_SIZE);
    assert!(RVG_GRAPHICS_REG_DOORBELL == wire::RGFX_REG_DOORBELL);
    assert!(RVG_GRAPHICS_DOORBELL_CONTROL == wire::RGFX_CONTROL_RING_ID);
    assert!(RVG_GRAPHICS_DOORBELL_ROUTES == reims_vgpu_graphics::device::MAX_DOORBELL_ROUTES);
    assert!(RVG_GRAPHICS_ALLOCATIONS_OFFSET == wire::RGFX_ALLOCATIONS_OFFSET);
    assert!(RVG_GRAPHICS_PCI_BAR_DOORBELLS == wire::RGFX_PCI_BAR_DOORBELLS);
    assert!(RVG_GRAPHICS_PCI_BAR_SCANOUTS == wire::RGFX_PCI_BAR_SCANOUTS);
    assert!(RVG_GRAPHICS_SCANOUTS_SIZE == wire::RGFX_SCANOUTS_SPAN);
    assert!(RVG_GRAPHICS_DOORBELLS_SIZE == wire::RGFX_DOORBELLS_SIZE);
    assert!(RVG_GRAPHICS_DOORBELL_PAGE_SIZE == wire::RGFX_DOORBELL_PAGE_SIZE);
    assert!(RVG_GRAPHICS_DOORBELL_PAGES == wire::RGFX_DOORBELL_PAGES);
    assert!(RVG_GRAPHICS_DISPLAYS_MAX == wire::RGFX_DISPLAYS_MAX);
};

/// `raise_interrupt(ctx, vector)`: raise the device's MSI-X vector `vector` (0).
///
/// Thread: the one that posts the event it raises for: the device's control thread
/// (`reims-vgpu.graphics-control`), one of ring 0's threads (`reims-vgpu.graphics-ring0-<i>`),
/// which carry out a guest process's control messages, its presents and a block's pages and
/// downloads, each on its lane, a display's refresh thread
/// (`reims-vgpu.graphics-refresh`, and `reims-vgpu.graphics-refresh-<i>` for display i from 1),
/// a command queue's service thread
/// (`reims-vgpu.graphics-queue-<id>`) or one of its lane's threads, which walk and commit its
/// command buffers (`reims-vgpu.graphics-lane-<id>`), a pipeline compile's thread
/// (`reims-vgpu.graphics-compile-<n>`), a thread that makes IOSurfaces' and pages blocks' views
/// (`reims-vgpu.graphics-surfaces-<i>`, and `reims-vgpu.graphics-views-<i>` for a pages block's
/// view made after its answer), a thread that makes indirect command buffers
/// (`reims-vgpu.icb-create-<i>`), a thread that lets go of a closed process's objects and answers
/// its close (`reims-vgpu.graphics-closes-<i>`), a thread that moves a staged copy of a surface's
/// device cache into its pages and answers what waited for it
/// (`reims-vgpu.graphics-into-pages-<i>`), the thread that paces releases' copies of their
/// surfaces' device caches into their pages, which answers a BLOCK_RELEASE as its turn comes
/// (`reims-vgpu.graphics-release-pace`), the thread that tries again the EVENT_SIGNALLED to a
/// shared event's other holders that their rings had no room for
/// (`reims-vgpu.graphics-shared-events`), a take worker of the guest's Shared pool or of its
/// Private blocks, which answers a POOL_TAKE or a PRIVATE_TAKE
/// (`reims-vgpu.graphics-pool-take`, `reims-vgpu.graphics-private-take`), the windows' UI thread,
/// which tells the guest of the host's pointer and scrolling (POINTER_OVER, POINTER_MOTION and
/// SCROLL; on macOS the process's main thread, on Linux and Windows `reims-vgpu.ui`), a video
/// session's picture landing thread, which posts a decode's completion as the decode is done
/// (`reims-vgpu.graphics-video-land`), or the platform's thread that runs a command buffer's
/// scheduled or completed handler; or the host's own, inside
/// rvg_graphics_device_mmio_write_taking, rvg_graphics_device_doorbell_write,
/// rvg_graphics_device_quiesce, rvg_graphics_device_snapshot_save or rvg_graphics_device_resumed.
/// Never inside another call of the host's into the library. The library may hold locks of its
/// own around it (docs/api.md section 5 names them), but none that a function it may call waits
/// for, directly or through a thread of the library's, so it may call them at once. It may wait
/// for a lock the host holds while it calls the device (QEMU's BQL), but not for one the host
/// holds while it calls rvg_graphics_device_mmio_write_taking or
/// rvg_graphics_device_doorbell_write, nor, on any thread, for one the host holds around
/// rvg_graphics_device_reset or a write of 0 to STATUS: those wait for the platform's completed
/// handlers while the GPU work before them completes, and at most 30 s for locks of the library's
/// it may hold around this (docs/api.md section 5). Several threads may call it at once, each after
/// the event it raises for is on its ring. May call: rvg_status_message and the
/// rvg_graphics_device_* functions, except the release of its own device; a reset called here waits
/// for none of the GPU work committed before it (rvg_graphics_device_reset). Without it the guest
/// gets no interrupt.
pub type RvgGraphicsRaiseFn = Option<unsafe extern "C-unwind" fn(ctx: *mut c_void, vector: u32)>;

/// `route_doorbell(ctx, route, page, ring_id, bell)`: with `bell` 0 or more, route a command
/// queue's plain doorbell into the file `bell`: from then on the host takes a write of exactly
/// `ring_id` at the queue's doorbell with no call of the library's, and makes `bell` readable
/// (QEMU: memory_region_add_eventfd there, matching `ring_id`, which KVM's ioeventfd takes in the
/// kernel). The doorbell is `page`'s, at `page * RVG_GRAPHICS_DOORBELL_PAGE_SIZE` in BAR 4, for a
/// queue whose guest process has that doorbell page, which its process writes; else `page` is
/// RVG_GRAPHICS_DOORBELL_REGISTER, and the doorbell RVG_GRAPHICS_REG_DOORBELL. `bell` is an eventfd
/// the queue's thread sleeps on, which the host duplicates during the call; `route` names the
/// route, a number the device gives no other. A route of a `ring_id` at the doorbell another route
/// holds replaces that one. Return true where the host takes the route, during the call or after
/// it: until then a write comes through rvg_graphics_device_mmio_write_taking, or for a page
/// through rvg_graphics_device_doorbell_write, as before. Return false to refuse it: the queue's
/// writes all come through there. With `bell` -1, drop route `route` (of `ring_id` at `page`),
/// whose queue ended or whose page was bound to another context, before returning: no write reaches
/// the host's copy once the call returns, as the ring may be a later queue's; the answer is not
/// read. The device offers the reims-graphics wire's DOORBELL_ASKS only where the host gives this
/// function, on Linux (a host on macOS or Windows has no kernel ioeventfd, and its guest's
/// doorbells stay as they were; a device on Windows never calls it), and routes a queue only where
/// the guest's driver took it, whose write for a command buffer the device may answer at its
/// doorbell holds bit 0 beside the ring's id and so matches no route; at most
/// RVG_GRAPHICS_DOORBELL_ROUTES at once; and it drops none at its end: the host drops those it
/// holds as it releases the device.
///
/// Thread: to route a queue, the queue's own thread (`reims-vgpu.graphics-queue-<id>`), once the
/// host has the queue's create, before or after the guest has the create's answer; to drop a route,
/// one of ring 0's threads (`reims-vgpu.graphics-ring0-<i>`) or the control thread
/// (`reims-vgpu.graphics-control`) as a queue is made, destroyed or its process closed, or the
/// queue's own thread, for the route it asked for where the queue ended or its page was bound to
/// another context meanwhile, which it drops once the host has taken it, after the reset that ended
/// the queue has returned. On each it may wait for a lock the host holds while it calls the device
/// (QEMU's BQL): no function of this header the host calls under that lock waits for a thread
/// inside it, but the release of the process's last device, rvg_graphics_device_quiesce and
/// rvg_graphics_device_snapshot_save, each at most 5 s, the quiesce and the save then refused. With
/// `bell` -1 also the host's own inside rvg_graphics_device_mmio_write_taking (a write of 0 to
/// STATUS, or a DOORBELL_PAGE_BIND write that binds the page to another context) or
/// rvg_graphics_device_reset, where it must not wait for a lock the host holds around that call;
/// and, to route the queues it makes again, the host's own inside
/// rvg_graphics_device_snapshot_load. Several threads may call it at once. A queue's route is
/// dropped before its destroy or its process's close is answered. The library holds no lock around
/// it that a function of this header waits for, and it may call nothing of the library's. Without
/// it every doorbell write comes through rvg_graphics_device_mmio_write_taking or
/// rvg_graphics_device_doorbell_write.
pub type RvgGraphicsRouteDoorbellFn = Option<
    unsafe extern "C-unwind" fn(
        ctx: *mut c_void,
        route: u64,
        page: u32,
        ring_id: u32,
        bell: i32,
    ) -> bool,
>;

/// `pool_add(ctx, physical_address, host_address, length)`: map `length` bytes of host memory
/// from `host_address` into the guest at `physical_address`, a piece of the guest's Shared pool
/// (RvgGraphicsDeviceConfig's `pool_physical_address` and `pool_physical_length`, which hold the
/// piece), and call rvg_graphics_device_pool_added with `physical_address` once the guest's
/// address space has it (QEMU: a RAM region over the memory, added on its main loop, unmergeable
/// with its neighbours). The memory stays mapped, and the device asks no other piece over its
/// addresses, until the host has said the piece is removed (rvg_graphics_device_pool_removed).
/// `physical_address`, `host_address` and `length` are multiples of 2 MiB, 4 KiB and 64 KiB: a
/// piece's length is its block's, the length the device asked for rounded up to 64 KiB (or to the
/// GPU's `bufferImageGranularity` where that is larger), so a piece can end short of a 2 MiB
/// boundary, and the next piece starts at the first 2 MiB boundary past it.
///
/// Thread: the device's pool thread (`reims-vgpu.graphics-pool`), or, for each piece a load takes
/// again, the host's own inside rvg_graphics_device_snapshot_load; never inside another call of the
/// host's, and with no lock of the library's held. It must not wait for a lock the host holds while
/// it calls the device (QEMU's BQL): QEMU queues the add for its main loop. One piece at a time,
/// in the order the device places them, each before its pool_remove. Not called once
/// rvg_graphics_device_release has closed the pool, at its start; a call the pool thread began
/// before that may still be running, and the release waits for it. May call: nothing of the
/// library's. Needed with a pool.
pub type RvgGraphicsPoolAddFn = Option<
    unsafe extern "C-unwind" fn(
        ctx: *mut c_void,
        physical_address: u64,
        host_address: *mut c_void,
        length: u64,
    ),
>;

/// `pool_remove(ctx, physical_address, length)`: unmap the piece of the pool at
/// `physical_address` that pool_add mapped, and call rvg_graphics_device_pool_removed with
/// `physical_address` once it is out of the guest's address space and no thread of the host's
/// touches its memory (QEMU: once its region's last reference goes, past its RCU grace period).
/// The device frees the memory only after that. A remove of a piece whose add the host has not
/// carried out yet follows that add: the host carries out the add, then the remove.
///
/// Thread: the device's pool thread (`reims-vgpu.graphics-pool`), before it gives the piece's
/// block back, never inside a call of the host's, with no lock of the library's held. It must not
/// wait for a lock the host holds while it calls the device (QEMU queues the remove for its main
/// loop). Once a piece, after its pool_add. Not called once rvg_graphics_device_release has
/// closed the pool, at its start; a call the pool thread began before that may still be running,
/// and the release waits for it. The host removes every piece it added before it releases the
/// device. May call: nothing of the library's. Needed with a pool.
pub type RvgGraphicsPoolRemoveFn =
    Option<unsafe extern "C-unwind" fn(ctx: *mut c_void, physical_address: u64, length: u64)>;

/// `scanout_written(ctx, display, bar, offset, length)`: whether the guest may have written any of
/// the `length` bytes at `offset` in BAR `bar` (display `display`'s scanout: in
/// RVG_GRAPHICS_PCI_BAR_REGION, or for display 1 and up on a device whose displays have a
/// connected state in RVG_GRAPHICS_PCI_BAR_SCANOUTS) since the display's last call, from the
/// host's dirty log of those pages (QEMU: DIRTY_MEMORY_VGA over the BAR's memory, as its VGA keeps
/// one). The display's window draws the scanout again at a refresh only where it answered true
/// since the scanout last drew, and at most 60 times a second whatever the refresh rate. The
/// first call of a watch starts the host's log and answers true; so does a call the host cannot
/// tell (QEMU under WHPX where Hyper-V tracks no writes), and false is only a log that saw no
/// write. With `length` 0 (`bar` and `offset` 0) the display's watch ends and the host stops its
/// log; the answer is not read. The device ends a watch once the display's window shows a
/// presented surface, its panel goes off or the guest blanks the scanout, so an accelerated
/// desktop keeps no log, and starts a new one once the window shows the scanout again; the host
/// ends every watch as it releases the device, which ends none. A display with no window keeps
/// no watch.
///
/// Thread: the display's refresh thread (`reims-vgpu.graphics-refresh`, and
/// `reims-vgpu.graphics-refresh-<i>` for display i from 1), with no lock of the library's held,
/// never inside a call of the host's; the displays' threads may call it at once, each for its own.
/// It must not block: the display's `VBLANK` follows it, so a host whose log is read under a lock
/// it holds while it calls the device (QEMU's BQL) takes the log on its own loop, and answers with
/// what the log held as of its last take there (one refresh behind the guest's writes). May call:
/// nothing of the library's. Without it, the window draws the scanout again at every refresh while
/// it shows it, at most 60 times a second.
pub type RvgGraphicsScanoutWrittenFn = Option<
    unsafe extern "C-unwind" fn(
        ctx: *mut c_void,
        display: u32,
        bar: u32,
        offset: u64,
        length: u64,
    ) -> bool,
>;

/// `guest_sets_clock(ctx, sets)`: whether the guest sets its wall clock itself each time it is told
/// that time passed which its clock may not have counted (rvg_graphics_device_resumed), from now on.
/// True as the guest's graphics driver says so, which an arm64 macOS guest's does once a start,
/// where it found the step macOS's kernel takes at a wake; false as the driver says otherwise, and at
/// each reset, whatever the last call said. For such a guest the host keeps the guest's CPU counter
/// from counting the time the VM was stopped or the host slept: the guest's waits are by that counter
/// too, and time counted by both is counted twice. Every other guest's counter counts that time, as
/// nothing else puts its clock right.
///
/// rvg_graphics_device_snapshot_load calls nothing: the host saves what the guest last said with the
/// VM's own state.
///
/// Thread: the host's own, inside rvg_graphics_device_mmio_write_taking or
/// rvg_graphics_device_reset, with no lock of the library's held. It may wait for a lock (QEMU's BQL),
/// but not for one the host holds around that call. May call: nothing of the library's. Without it
/// the guest is told of the time all the same.
pub type RvgGraphicsGuestSetsClockFn =
    Option<unsafe extern "C-unwind" fn(ctx: *mut c_void, sets: bool)>;

/// `guest_hold(ctx, hold)`: with `hold` true, stops every vCPU of the guest and returns whether it
/// did; with `hold` false, after a call with true that returned true, lets them go and returns
/// whether none ran in between, which a host may let them do after a long one. The device
/// holds the guest while bytes of the guest's RAM go to the host's GPU in a way that writes them
/// back as they were found, so that no write of the guest's in between is lost: once as an app's
/// memory is given to the GPU (on Windows, whose kernel writes back the first byte of each page
/// meanwhile), and once as a texture is laid over it (on a GPU that shares the CPU's memory). A
/// hold lasts as long as that one call of the driver's or that one copy of the texture's bytes,
/// and the device leaves the guest as long between two, up to 16 ms, unless a hold's turn has not
/// come within 50 ms and a write would be lost without it. A host may have
/// the guest's clocks leave out a hold.
///
/// Thread: any of the library's that imports the guest's memory or makes a texture over it, with
/// locks of the library's held; never inside a call of the host's on a thread that holds the BQL.
/// It must not wait for a lock the host holds while it calls the device (QEMU's BQL), nor for a
/// vCPU that carries out a device access outside the guest, which may wait for the library: such
/// a vCPU writes nothing of the guest's, and it is enough that it does not enter the guest again
/// (QEMU: a gate before the hypervisor's run call, `system/vcpu-gate.h`). Calls may overlap, from
/// several threads: the guest runs again once each hold is let go. May call: nothing of the
/// library's. Where it returns false for 300 ms, an app's memory goes to the GPU as a copy on
/// Windows, and a texture is laid over it with the guest running. Without it the guest runs over
/// both, and a write of its own to those bytes can be lost, which the log says once.
pub type RvgGraphicsGuestHoldFn =
    Option<unsafe extern "C-unwind" fn(ctx: *mut c_void, hold: bool) -> bool>;

/// The graphics device's callbacks.
///
/// The cursor's three tell the host the guest's cursor on each of the device's displays, which
/// they name, for a host that draws it (QEMU's console, for its SPICE, VNC, GTK and D-Bus
/// displays); the device's windows show it either way. Thread, and what they may call: as
/// RvgCursorGlyphFn's, on the display thread, one at a time with every display callback of the
/// process, in the order the device took the guest's cursor and display power commands and
/// resets. The guest sees nothing of whether the host gives them.
#[repr(C)]
#[derive(Clone, Copy)]
#[expect(
    missing_docs,
    reason = "the fields' names say what they hold, as the header shows them"
)]
pub struct RvgGraphicsCallbacks {
    /// sizeof(RvgGraphicsCallbacks) as the host was compiled.
    pub struct_size: u32,
    /// The host's own pointer, which every callback gets as its `ctx`. A callback of one of the
    /// device's threads can still run after rvg_graphics_device_release has returned, which waits
    /// for them only for the process's last device, and then at most 5 s: the host keeps it
    /// usable to the process's exit.
    pub ctx: *mut c_void,
    pub raise_interrupt: RvgGraphicsRaiseFn,
    /// The guest set a display's cursor's image: `rgba` holds its pixels as straight-alpha RGBA (the
    /// guest gives them premultiplied, BGRA), each side 1 to 256 pixels, the hot spot inside.
    /// Followed by `cursor_show` where whether the cursor shows changed.
    pub cursor_glyph: RvgCursorGlyphFn,
    /// Whether the cursor shows, where that changed: 1 once the guest has an image while it
    /// shows its cursor and its display is awake; 0 once it hides it, removes its image, which a
    /// reset removes, or its display sleeps (the panel off). It is hidden until the first call.
    pub cursor_show: RvgCursorShowFn,
    /// The guest moved a display's cursor, or a reset put it at (0, 0):
    /// rvg_graphics_device_cursor_position reads where its hot spot is.
    pub cursor_move: RvgCursorMoveFn,
    /// Routes a command queue's plain doorbell into its bell, or drops the route.
    pub route_doorbell: RvgGraphicsRouteDoorbellFn,
    /// Maps a piece of the guest's Shared pool. Without it the device has no pool.
    pub pool_add: RvgGraphicsPoolAddFn,
    /// Unmaps a piece of the guest's Shared pool.
    pub pool_remove: RvgGraphicsPoolRemoveFn,
    /// Whether the guest wrote a display's scanout since the last call, from the host's dirty
    /// log. Without it every refresh draws the scanout again while the window shows it.
    pub scanout_written: RvgGraphicsScanoutWrittenFn,
    /// Whether the guest sets its wall clock itself after a stop and after the host's sleep.
    pub guest_sets_clock: RvgGraphicsGuestSetsClockFn,
    /// Stops the guest's vCPUs for a moment, or lets them go. NULL where the host can't: a write of the
    /// guest's to memory an app gives the GPU can then be lost as it is given.
    pub guest_hold: RvgGraphicsGuestHoldFn,
}

// SAFETY: repr(C), a u32 first; a pointer and optional function pointers.
unsafe impl HostStruct for RvgGraphicsCallbacks {}

/// The architecture of the macOS guest a graphics device serves: one of RVG_GUEST_ARCH_*.
pub type RvgGuestArch = u32;

// The constants below are RvgGuestArch values, typed `u32` so that cbindgen writes them with the
// header's other constants, ahead of its types.

/// An x86-64 guest: the default.
pub const RVG_GUEST_ARCH_X86_64: u32 = 0;

/// An arm64 guest.
pub const RVG_GUEST_ARCH_ARM64: u32 = 1;

/// The graphics device's config.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RvgGraphicsDeviceConfig {
    /// sizeof(RvgGraphicsDeviceConfig) as the host was compiled.
    pub struct_size: u32,
    /// NULL is a table with every callback absent.
    pub callbacks: *const RvgGraphicsCallbacks,
    /// NULL is no window: the display offers its headless mode (`headless_modes`, else
    /// `headless_mode_width` x `headless_mode_height`) at 60 Hz and shows nothing. Otherwise the
    /// library opens a window for the display, with its input as the window's callbacks, sized
    /// for its mode (1920 x 1080 where it has none). The window keeps its size: the display
    /// offers the guest the window's size in pixels and smaller ones, at the refresh rates of the
    /// host screen it is on, and tells the guest when the person resizes it. While the display
    /// shows no presented surface, the guest's scanout is blitted out of the region into the
    /// window's drawables on the GPU as the guest writes it (scanout_written), at most 60 times a
    /// second.
    pub window: *const RvgWindowConfig,
    /// The guest's RAM, or NULL. With it, where the host's page is the guest's 4 KiB, or 16 KiB
    /// for a guest that lays its pages out in 16 KiB (`RGFX_FEATURE_PAGES_16K`), the GPU uses an
    /// IOSurface's own pages in place, through views of them; without it each surface's GPU view
    /// is a copy of its pages in the region. On a host GPU that shares the CPU's memory the device
    /// answers `recommendedMaxWorkingSetSize` as three quarters of the RAM the map holds, rounded
    /// down to 16 KiB, or the host GPU's answer where that is less; with no map, and on a GPU of
    /// its own memory, the host GPU's. With a map, the host memory the device holds for the
    /// guest's GPU memory beside the map (its Shared buffers, and its Private ones the GPU's own
    /// memory does not hold) is at most the RAM the map holds: the device refuses, as out of
    /// memory, an allocation of the guest's past it. The map's pages stay the guest's RAM, mapped,
    /// until the process exits (`RvgMemoryRange`): a host that discards guest RAM (a balloon,
    /// virtio-mem, hot-unplug) passes NULL. Its ranges may not overlap: a map whose ranges
    /// overlap, or one of whose ranges runs past the address space, is refused
    /// (RVG_ERR_INVALID_ARGUMENT).
    pub memory_map: *const RvgMemoryMap,
    /// With `memory_map`: the files behind its ranges, NULL for none, one entry per range, each
    /// duplicated during the create. Refused (RVG_ERR_INVALID_ARGUMENT), in this order: files
    /// without a map; an entry whose `fd` is below -1 or whose `flags` are not 0; for an `fd` of
    /// 0 or more, a file `fstat` cannot read, one holding fewer than its `offset` and the range's
    /// length in bytes, or an `offset` that is not a multiple of the host's page size; a file that
    /// cannot be duplicated. A refusal logs a line saying which. On Windows each entry names a
    /// section by its `handle`, NULL for none, and its `fd` checks are a `handle`'s: a handle of
    /// which no view the library may write maps its `offset` and the range's length in bytes (one
    /// that names no section, a section it may not map so, or one holding fewer bytes) is
    /// refused where a file `fstat` cannot read or one holding fewer bytes is.
    pub memory_files: *const RvgMemoryRangeFile,
    /// The guest's architecture, RVG_GUEST_ARCH_*, which the device's answers to the guest's Metal
    /// follow where an Apple silicon Mac's GPU and an Intel or AMD Mac's answer apart: an arm64
    /// guest's device answers `isFramebufferReadSupported` as the host's GPU can, an x86-64
    /// guest's no; and the GPU's results that Metal leaves to the Mac's GPU (what a new Private
    /// texture reads before anything writes it, the encoding a blit through a compressed texture
    /// writes, a half NaN clear's sign, how far a Clear load reaches past the render area) are an
    /// Apple silicon Mac's for an arm64 guest and an Intel or AMD Mac's for an x86-64 guest,
    /// whatever the host's GPU. Those results are the process's: the guest of its first graphics
    /// device decides them for every device it makes. Refused (RVG_ERR_INVALID_ARGUMENT): any
    /// other value.
    pub guest_arch: RvgGuestArch,
    /// How many displays the device has: 0 and 1 are one display; 2 to RVG_GRAPHICS_DISPLAYS_MAX
    /// make a device of that many, each with its own scanout, mode, cursor, presents and colour,
    /// which the guest's driver sees where it takes the reims-graphics wire's MULTI_DISPLAY (one
    /// that does not sees display 0 alone). Each display's scanout keeps to an even share of the
    /// scanout's room, and is offered the largest mode of its window's ratio that fits there.
    /// Refused (RVG_ERR_INVALID_ARGUMENT): any other value.
    pub display_count: u32,
    /// The window configs of displays 1 to `display_count - 1`, an array of that many pointers,
    /// each to a window config read as `window` is, its window opened as `window`'s, on the window
    /// crate's port of its display (titled "Reims vGPU (port N)" and placed on host screen N, as
    /// REIMS_VGPU_WINDOW_SCREENS picks), given exactly where `window` is: with `window` and more
    /// than one display, `display_count - 1` non-NULL pointers; otherwise NULL. Refused
    /// (RVG_ERR_INVALID_ARGUMENT): one given where `window` is NULL or the device has one
    /// display, missing where `window` is given and it has several, or a NULL entry.
    pub display_windows: *const *const RvgWindowConfig,
    /// The first guest physical address of the range the host can give the guest's Shared pool,
    /// with no RAM or device under it, which the device fills with blocks of host memory as the
    /// pool grows (pool_add). The device takes from its start as many bytes as its GPU's memory
    /// heaps hold, every heap summed, at most the guest's RAM that `memory_map` holds (the heaps
    /// alone where it is NULL), rounded up to 2 MiB, at most `pool_physical_length`, and none where
    /// the GPU answers no heap; rvg_graphics_device_pool_range answers what it took, which
    /// the host keeps free while the device lives. 0, with `pool_physical_length` 0, for none.
    /// Refused (RVG_ERR_INVALID_ARGUMENT): a range not in whole multiples of 2 MiB, one past the
    /// address space, one a range of `memory_map` overlaps, and one given without both pool_add and
    /// pool_remove.
    pub pool_physical_address: u64,
    /// The range's length in bytes, the most the pool may take: 0 for none.
    pub pool_physical_length: u64,
    /// A fact of the host's, which it finds by asking its hypervisor and sets from nothing else:
    /// 1 where the hypervisor takes no cacheable mapping of the GPU's own memory as guest memory,
    /// as QEMU finds under Linux's KVM on arm64 where the VM does not answer
    /// KVM_CAP_ARM_CACHEABLE_PFNMAP_SUPPORTED (KVM then refuses a cacheable VM_PFNMAP mapping as a
    /// memory slot); 0 where it takes one, and on every other host.
    /// At 1 each of the pool's blocks is ordinary memory of the library's own (on Linux a memfd
    /// it maps shared) that the GPU imports as a dma-buf, which pool_add then maps; at 0 the
    /// GPU's own memory. Nothing without a pool. Refused (RVG_ERR_INVALID_ARGUMENT): any other
    /// value, and 1 on a platform that makes no such blocks (macOS and Windows); refused
    /// (RVG_ERR_HOST_RESOURCES): 1 where the GPU refuses host memory as a dma-buf (NVIDIA's
    /// driver, or a Linux host without udmabuf), which the create finds by importing one block.
    pub pool_host_memory: u32,
    /// Where `window` is NULL, the mode each display offers the guest first, in pixels, as a
    /// window config's `mode_width` gives the mode its window opens for: its width rounded down
    /// to a multiple of 16 and its height to even, at 60 Hz (no host screen shows the display,
    /// so none sets its rate), sized to each display's scanout room on a device of several. 0 in
    /// either is 1920 x 1080. Unread where `window` is given: the window's size is then the mode.
    pub headless_mode_width: u16,
    /// As `headless_mode_width`.
    pub headless_mode_height: u16,
    /// Where `window` is NULL, each display's own first mode, in place of `headless_mode_width`
    /// x `headless_mode_height` for every display: an array of `display_count` sizes (one where
    /// it is 0), display i's at i, its `x` the width and `y` the height, each taken as
    /// `headless_mode_width` and `headless_mode_height` are (a 0 in either is 1920 x 1080). NULL
    /// is those two for every display. Unread where `window` is given.
    pub headless_modes: *const RvgDisplayCoord,
    /// Which displays are plugged in at the start, display i where bit i is set, on a device whose
    /// displays the host plugs in and out while it runs (rvg_graphics_device_set_display_connected),
    /// an x86-64 guest's of two displays or more. 0 is no connected state: every display plugged
    /// in from the device's start to its end. With one, the device offers the guest the wire's
    /// DISPLAY_CONNECT; display 0 keeps its scanout room, and displays 1 and up scan out in BAR 5
    /// (RVG_GRAPHICS_PCI_BAR_SCANOUTS, rvg_graphics_device_scanouts), each in a room of its own,
    /// whichever displays are plugged in. Each display offers the largest mode of its window's
    /// ratio its room holds, and a window opens only for a display plugged in: display 0's at the
    /// creation, the others' once the guest has taken DISPLAY_CONNECT (the write that takes it
    /// opens them before it returns), so a guest whose driver never takes it shows display 0's
    /// window alone. Refused (RVG_ERR_INVALID_ARGUMENT): a mask without bit 0 (display 0 is always
    /// plugged in), with a bit at or past `display_count`, on a device of one display, or for an
    /// arm64 guest.
    pub connected_displays: u32,
    /// Whether the host loads a snapshot into the device
    /// (rvg_graphics_device_snapshot_load) before its guest runs: 0 or 1. The load takes the guest's
    /// GPU memory again at the addresses it holds, one of which the GPU's driver may have given to
    /// anything the device took before, so a device made with 1 takes none until the load has it all:
    /// its windows open at the load, and a read of a display is black until then. A device made
    /// with 0 refuses a snapshot whose guest holds GPU memory. Refused (RVG_ERR_INVALID_ARGUMENT):
    /// any other value.
    pub loads_snapshot: u32,
    /// Whether the guest's CPU is emulated (QEMU's TCG), not the host's own: 0 or 1. At 1 a guest
    /// whose mouse the window drives is sent motion with no press, release or scrolling at most
    /// every 4 ms, and at a refresh of its displays, what moved meanwhile added up: macOS works
    /// through each move in several processes, which takes an emulated guest much CPU time. At
    /// 0 it is sent each move as it comes. Refused (RVG_ERR_INVALID_ARGUMENT): any other value.
    pub guest_cpu_emulated: u32,
    /// The memory the device's region lies in, for a host that cannot map the library's memory
    /// into the guest and backs BAR 2 with memory of its own that both reach: its first byte, on a
    /// page boundary of the host's (16 KiB on an arm64 Mac, else 4 KiB). RVG_GRAPHICS_REGION_SIZE
    /// bytes from it are the region (rvg_graphics_device_region) and, with `connected_displays`,
    /// the RVG_GRAPHICS_SCANOUTS_SIZE bytes after them the scanouts
    /// (rvg_graphics_device_scanouts). The library cannot tell where the host's memory ends, and
    /// writes them all: the create zeroes them, before a load's host puts BAR 2's saved bytes there
    /// (rvg_graphics_device_snapshot_load). They stay mapped, readable and writable, until the
    /// process exits, and nothing else of the host's touches them while the device lives. Another
    /// device may take them once the release of this one has let go of its threads and GPU work,
    /// which the release of the process's last device waits for (rvg_graphics_device_release). NULL
    /// is memory the library makes. Refused (RVG_ERR_INVALID_ARGUMENT): memory off such a boundary.
    pub region_memory: *mut c_void,
    /// Start with clipboard sharing off (1) or on (0). The current host preference applies
    /// even when loading a snapshot. Other values are RVG_ERR_INVALID_ARGUMENT.
    pub clipboard_disabled: u32,
}

// SAFETY: repr(C), a u32 first; pointers and u32s.
unsafe impl HostStruct for RvgGraphicsDeviceConfig {}

/// The graphics device.
pub struct RvgGraphicsDevice {
    device: GraphicsDevice<Plat>,
}

/// The graphics device behind a handle, or the process's end for NULL.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
unsafe fn live<'a>(device: *const RvgGraphicsDevice, call: &'static str) -> &'a RvgGraphicsDevice {
    // SAFETY: the caller's contract.
    unsafe { handle::get(device) }.unwrap_or_else(|| null_handle(call))
}

/// A new graphics device, its region mapped and zeroed, its threads started, with a window for
/// each display where the config gives them. Refusals: RVG_ERR_INVALID_ARGUMENT,
/// RVG_ERR_HOST_RESOURCES (the host refused the region's memory, a pipe or a thread, or has no GPU
/// device the library can use: none, or one its driver refused; or the GPU refused the pool's host
/// memory, `pool_host_memory`). A refusal lets go of the GPU device it opened, as the release of
/// the process's last graphics device does and with its wait, since the host's next step may be its
/// exit. Calls back: never.
///
/// # Safety
/// `config` is NULL or a live config; `device` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_create(
    config: *const RvgGraphicsDeviceConfig,
    device: *mut *mut RvgGraphicsDevice,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { create(config, device) }
    })
}

/// rvg_graphics_device_create's body.
///
/// # Safety
/// As rvg_graphics_device_create's.
unsafe fn create(
    config: *const RvgGraphicsDeviceConfig,
    device: *mut *mut RvgGraphicsDevice,
) -> RvgStatus {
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
    // SAFETY: the config's contract: NULL or a live window config.
    let window = match unsafe { sized::read(c.window) } {
        Ok(w) => w,
        Err(s) => return s,
    };
    let window = match window {
        None => None,
        // SAFETY: the window config's contract: NULL or a live table.
        Some(w) => match unsafe { sized::read_or_zero(w.callbacks) } {
            Ok(t) => Some((w, t)),
            Err(s) => return s,
        },
    };
    // The windows of displays 1 and up, read as display 0's where it has one and the count is
    // one the device takes; a NULL entry and a count it does not take are refused below.
    let count = c.display_count.max(1);
    let more = match window {
        Some(_) if count <= RVG_GRAPHICS_DISPLAYS_MAX && !c.display_windows.is_null() => count - 1,
        _ => 0,
    };
    let mut display_windows = Vec::new();
    for i in 0..more as usize {
        // SAFETY: the config's contract: `display_count - 1` readable pointers.
        let entry = unsafe { c.display_windows.add(i).read() };
        // SAFETY: the entry's contract: NULL or a live window config.
        let w = match unsafe { sized::read(entry) } {
            Ok(w) => w,
            Err(s) => return s,
        };
        let Some(w) = w else {
            display_windows.push(None);
            continue;
        };
        // SAFETY: the window config's contract: NULL or a live table.
        match unsafe { sized::read_or_zero(w.callbacks) } {
            Ok(t) => display_windows.push(Some((w, t))),
            Err(s) => return s,
        }
    }
    if device.is_null() {
        return RVG_ERR_INVALID_ARGUMENT;
    }
    // Windows given exactly where display 0's is: one for each display from 1, none without it.
    let windows_given = !c.display_windows.is_null();
    let windows_wanted = window.is_some() && count > 1;
    if count > RVG_GRAPHICS_DISPLAYS_MAX
        || windows_given != windows_wanted
        || display_windows.iter().any(Option::is_none)
    {
        return RVG_ERR_INVALID_ARGUMENT;
    }
    let guest_arch = match c.guest_arch {
        RVG_GUEST_ARCH_X86_64 => GuestArch::X86_64,
        RVG_GUEST_ARCH_ARM64 => GuestArch::Arm64,
        _ => return RVG_ERR_INVALID_ARGUMENT,
    };
    let loads_snapshot = match c.loads_snapshot {
        0 => false,
        1 => true,
        _ => return RVG_ERR_INVALID_ARGUMENT,
    };
    let guest_cpu_emulated = match c.guest_cpu_emulated {
        0 => false,
        1 => true,
        _ => return RVG_ERR_INVALID_ARGUMENT,
    };
    let clipboard_disabled = match c.clipboard_disabled {
        0 => false,
        1 => true,
        _ => return RVG_ERR_INVALID_ARGUMENT,
    };
    let pool_host_memory = match c.pool_host_memory {
        0 => false,
        1 => true,
        _ => return RVG_ERR_INVALID_ARGUMENT,
    };
    // Each display's own headless mode, one for each of the `count` displays checked above.
    let headless_modes = (window.is_none() && !c.headless_modes.is_null()).then(|| {
        // SAFETY: the config's contract: `display_count` readable sizes, one where it is 0.
        let modes = unsafe { std::slice::from_raw_parts(c.headless_modes, count as usize) };
        modes.iter().map(|m| (m.x, m.y)).collect()
    });
    // SAFETY: the config's contract: NULL or a live map, and NULL or its files.
    let memory_map = match unsafe { memory_map(c.memory_map, c.memory_files) } {
        Ok(m) => m,
        Err(s) => return s,
    };
    let pool = match (c.pool_physical_address, c.pool_physical_length) {
        (0, 0) => None,
        (physical_address, physical_length) => Some(PoolConfig {
            physical_address,
            physical_length,
        }),
    };
    let t = Ctx::new(callbacks.ctx);
    let raise_interrupt = callbacks.raise_interrupt.map(|f| {
        let raise: GraphicsRaiseFn = Arc::new(move |vector| {
            // SAFETY: the host's function over its ctx.
            ffi::host_call("raise_interrupt", || unsafe { f(t.get(), vector) });
        });
        raise
    });
    // A Windows device makes no bell to route a queue's doorbell into (the host has no kernel
    // ioeventfd there; `reims-vgpu-graphics`'s `wake::bell`), so it calls no route function,
    // and none is handed to it.
    #[cfg(windows)]
    let route_doorbell = None;
    #[cfg(not(windows))]
    let route_doorbell = callbacks.route_doorbell.map(|f| {
        let route: GraphicsRouteDoorbellFn = Arc::new(move |route, at, ring_id, bell| {
            let page = match at {
                DoorbellAt::Register => RVG_GRAPHICS_DOORBELL_REGISTER,
                DoorbellAt::Page(page) => page,
            };
            // SAFETY: the host's function over its ctx.
            ffi::host_call("route_doorbell", || unsafe {
                f(t.get(), route, page, ring_id, bell.unwrap_or(-1))
            })
        });
        route
    });
    // Each window's config, refused where its ratio is no shape a window keeps.
    let Ok(window_configs) = (window.iter().chain(display_windows.iter().flatten()))
        .map(|(w, wc)| w.to_config(window_callbacks(wc)))
        .collect::<Result<Vec<_>, _>>()
    else {
        return RVG_ERR_INVALID_ARGUMENT;
    };
    let mut window_configs = window_configs.into_iter();
    let config = GraphicsConfig {
        callbacks: GraphicsCallbacks {
            raise_interrupt,
            cursor_glyph: cursor_glyph(t, callbacks.cursor_glyph),
            cursor_show: cursor_show(t, callbacks.cursor_show),
            cursor_move: cursor_move(t, callbacks.cursor_move),
            route_doorbell,
            pool_add: pool_add(t, callbacks.pool_add),
            pool_remove: pool_remove(t, callbacks.pool_remove),
            scanout_written: scanout_written(t, callbacks.scanout_written),
            guest_sets_clock: guest_sets_clock(t, callbacks.guest_sets_clock),
            guest_hold: guest_hold(t, callbacks.guest_hold),
        },
        window: window.is_some().then(|| window_configs.next()).flatten(),
        display_count: c.display_count,
        display_windows: window_configs.collect(),
        memory_map,
        guest_arch,
        guest_cpu_emulated,
        clipboard_disabled,
        pool,
        pool_host_memory,
        headless_mode: Some((c.headless_mode_width, c.headless_mode_height)),
        headless_modes,
        connected_displays: (c.connected_displays != 0).then_some(c.connected_displays),
        loads_snapshot,
        region_memory: (!c.region_memory.is_null()).then(|| RegionMemory(c.region_memory.cast())),
    };
    match GraphicsDevice::with_platform(<Plat as reims_vgpu::ApiPlatform>::process(), config) {
        Ok(d) => {
            let h = handle::new(RvgGraphicsDevice { device: d });
            // SAFETY: checked non-NULL; the caller's contract.
            unsafe { device.write(h) };
            RVG_OK
        }
        Err(e) => {
            // The host knows of no device to release, and may exit on the refusal: no GPU device
            // of the platform's stays live for the driver's exit handlers.
            let _ = GraphicsDevice::<Plat>::let_go_of_gpu(reims_vgpu::LET_GO_BOUND);
            status(e)
        }
    }
}

/// The host's pool_add, called with the table's ctx.
fn pool_add(t: Ctx, f: RvgGraphicsPoolAddFn) -> Option<PoolAddFn> {
    let f = f?;
    let add: PoolAddFn = Arc::new(move |physical_address, host, length| {
        // SAFETY: the host's function over its ctx.
        ffi::host_call("pool_add", || unsafe {
            f(t.get(), physical_address, host.cast(), length)
        });
    });
    Some(add)
}

/// The host's pool_remove, called with the table's ctx.
fn pool_remove(t: Ctx, f: RvgGraphicsPoolRemoveFn) -> Option<PoolRemoveFn> {
    let f = f?;
    let remove: PoolRemoveFn = Arc::new(move |physical_address, length| {
        // SAFETY: the host's function over its ctx.
        ffi::host_call("pool_remove", || unsafe {
            f(t.get(), physical_address, length)
        });
    });
    Some(remove)
}

/// The host's scanout_written, called with the table's ctx: a span at a region offset from
/// `RGFX_SCANOUTS_OFFSET` lies in BAR 5 (RVG_GRAPHICS_PCI_BAR_SCANOUTS), named by its offset
/// there; any other in BAR 2 (RVG_GRAPHICS_PCI_BAR_REGION). A watch's end is BAR 0, offset 0 and
/// length 0.
fn scanout_written(t: Ctx, f: RvgGraphicsScanoutWrittenFn) -> Option<ScanoutWrittenFn> {
    let f = f?;
    let written: ScanoutWrittenFn = Arc::new(move |display, span| {
        let (bar, offset, length) = scanout_bar(span);
        // SAFETY: the host's function over its ctx.
        ffi::host_call("scanout_written", || unsafe {
            f(t.get(), display, bar, offset, length)
        })
    });
    Some(written)
}

/// The host's guest_sets_clock, called with the table's ctx.
fn guest_sets_clock(t: Ctx, f: RvgGraphicsGuestSetsClockFn) -> Option<GuestSetsClockFn> {
    let f = f?;
    let sets_clock: GuestSetsClockFn = Arc::new(move |sets| {
        // SAFETY: the host's function over its ctx.
        ffi::host_call("guest_sets_clock", || unsafe { f(t.get(), sets) });
    });
    Some(sets_clock)
}

/// The host's guest_hold, called with the table's ctx.
fn guest_hold(t: Ctx, f: RvgGraphicsGuestHoldFn) -> Option<GuestHoldFn> {
    let f = f?;
    let hold: GuestHoldFn = Arc::new(move |hold| {
        // SAFETY: the host's function over its ctx.
        ffi::host_call("guest_hold", || unsafe { f(t.get(), hold) })
    });
    Some(hold)
}

/// The BAR, the offset in it and the length scanout_written names a span at a region offset by,
/// as [`scanout_written`] says; `None`, a watch's end, as `(0, 0, 0)`.
fn scanout_bar(span: Option<(u64, u64)>) -> (u32, u64, u64) {
    let Some((offset, length)) = span else {
        return (0, 0, 0);
    };
    match offset.checked_sub(reims_vgpu_graphics::wire::RGFX_SCANOUTS_OFFSET) {
        Some(in_bar) => (RVG_GRAPHICS_PCI_BAR_SCANOUTS, in_bar, length),
        None => (RVG_GRAPHICS_PCI_BAR_REGION, offset, length),
    }
}

/// The host mapped the pool's piece at `physical_address` that pool_add asked for: the guest's
/// address space has it from now on. RVG_ERR_INVALID_ARGUMENT for a device without a pool, an
/// address the device asked no add at, or one the host said it added already. On any thread, the
/// host's lock (QEMU's BQL) held or not: waits for nothing. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_pool_added(
    device: *mut RvgGraphicsDevice,
    physical_address: u64,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { pool_call(device, |d| d.pool_added(physical_address)) }
    })
}

/// The host took the pool's piece at `physical_address` out of the guest's address space, and no
/// thread of its own touches its memory: asked to by pool_remove, or of its own, as it does with
/// every piece it added before it releases the device. The device may free the piece's memory
/// from now on. RVG_ERR_INVALID_ARGUMENT for a device without a pool, or an address the device
/// asked no add at. On any thread, the host's lock (QEMU's BQL) held or not: waits for nothing.
/// Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_pool_removed(
    device: *mut RvgGraphicsDevice,
    physical_address: u64,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { pool_call(device, |d| d.pool_removed(physical_address)) }
    })
}

/// The range of guest physical addresses the device's Shared pool took, of those its config gave
/// (`pool_physical_address`, `pool_physical_length`): its first address, and, through `length`
/// where it is not NULL, its length, a multiple of 2 MiB; 0 and 0 for a device without a pool. The
/// device takes it at its creation: from the config's address, as many bytes as the GPU's memory
/// heaps hold, every heap summed, whatever memory lies under each (their sizes in
/// VkPhysicalDeviceMemoryProperties), at most the guest's RAM that the config's `memory_map` holds
/// (the heaps alone without one), rounded up to 2 MiB, at most the config's length, and logs a
/// warning where the config's length holds less; none, with a warning, where the GPU answers no
/// heap. QEMU reserves it at realize, after the create, and gives the firmware its end. Calls back:
/// never.
///
/// # Safety
/// `device` is a live graphics device handle; `length` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_pool_range(
    device: *const RvgGraphicsDevice,
    length: *mut u64,
) -> u64 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_graphics_device_pool_range") };
        let range = d.device.pool_range().unwrap_or_default();
        // SAFETY: the caller's contract.
        unsafe { handle::write_out(length, range.physical_length) };
        range.physical_address
    })
}

/// The body of the pool's functions, and of the functions that change a display
/// (rvg_graphics_device_set_display_connected, rvg_graphics_device_set_headless_mode and
/// rvg_graphics_device_set_headless_refresh), inside their `ffi::export`: `call` on the device, its
/// answer as a status; RVG_ERR_INVALID_ARGUMENT for a NULL `device`, as for every function that
/// answers a status.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
unsafe fn pool_call(
    device: *mut RvgGraphicsDevice,
    call: impl FnOnce(&GraphicsDevice<Plat>) -> Result<(), reims_vgpu::Error>,
) -> RvgStatus {
    // SAFETY: the caller's contract.
    let Some(d) = (unsafe { handle::get(device) }) else {
        return RVG_ERR_INVALID_ARGUMENT;
    };
    match call(&d.device) {
        Ok(()) => RVG_OK,
        Err(e) => status(e),
    }
}

/// Drops the host's reference; the last one closes the device's pool first, waiting for a pool_add
/// or pool_remove the pool's thread began, then closes the window, waiting for nothing, and ends
/// the device's threads without waiting for them, so a callback of theirs can still run after this
/// returns; the region stays mapped until both have ended and the window's GPU work has let it go.
/// The release of the process's last graphics device then waits, at most 5 s, for its threads, its
/// objects and their GPU work to let go of the GPU device, and lets go of every GPU device the
/// library keeps for the process, so that none is live as the process exits: on NVIDIA's driver an
/// exit with one live can end in SIGSEGV inside the driver's exit handler. A device callback still
/// running holds the wait up, one that waits for a lock the host holds around this call for the
/// whole 5 s; past them the library keeps the GPU device for the process, and logs a warning saying
/// what held it. A device created after it runs on a new GPU device. The host unmaps BAR 2 from the
/// guest first. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle, not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_release(device: *mut RvgGraphicsDevice) {
    ffi::export(|| {
        if device.is_null() {
            return;
        }
        // A block's release that a display hold let go of here answers is posted, and raised
        // for, by the device's control thread: the device's release calls nothing of the host's
        // back.
        // SAFETY: the caller's contract.
        reims_vgpu_graphics::raise_elsewhere(|| unsafe { handle::release(device) });
        // Where that ended the process's last device, the GPU devices go: the Rust API decides
        // and logs (`GraphicsDevice::let_go_of_gpu`).
        let _ = GraphicsDevice::<Plat>::let_go_of_gpu(reims_vgpu::LET_GO_BOUND);
    })
}

/// Quiesces the library ahead of the process's exit: the host's last call before it exits, made on
/// the thread that then exits, whether its graphics devices were released or kept to the exit. Not
/// from an exit handler, where the runtime supports no quiesce: a host whose exit reaches one with
/// no call made and a graphics device unreleased ends with `_exit` there instead. It takes no
/// handle: the GPU devices the library keeps are the process's. Its answer is whether the host may
/// then call `exit`. The library's threads park for good at their next call into it, and its calls
/// in progress on other threads are waited for. Then, where a GPU device is still live, the
/// runtime's threads end and the GPU completes what was submitted, and GPU work asked for on this
/// thread after it is refused. Nothing is freed, and a call on another thread after it never
/// returns. Every wait ends within `timeout_ms`. True where the calls ended in time and the library
/// keeps no GPU device: none was opened in the process, or the release of the last graphics device
/// let go of it. False otherwise, the device stopped or not: the library then writes its
/// degradation counts, and the host runs its own exit work and ends with `_exit` rather than
/// `exit`, since the runtime supports no `exit` with a device live (on NVIDIA's driver one can end
/// in SIGSEGV inside the driver's exit handler). A second call on the same thread answers at once,
/// with the first answer. Calls back: never.
#[unsafe(no_mangle)]
pub extern "C" fn rvg_quiesce_for_exit(timeout_ms: u64) -> bool {
    ffi::export(|| {
        GraphicsDevice::<Plat>::quiesce_for_exit(std::time::Duration::from_millis(timeout_ms))
    })
}

/// Writes the library's counts on stderr now, as a device's reset and the process's exit do:
/// `reims-vgpu: degradation counts: <code> <n>, ...`, every degradation counted since the process
/// began, and after it `reims-vgpu: counts: <code> <n>, ...`, every measure of its work, where any
/// was counted and where either changed since the library last wrote them, then the log's count of
/// its repeated lines. Then the lines only the ask writes: the library's build,
/// `reims-vgpu: build <commit> on metal2vulkan <commit>`, the late frames of each window that showed
/// any frame, `reims-vgpu: late frames of display <n>: ...`, and, where the ask before this one was 2
/// to 60 s earlier, the pacing line of the span between the two: presents a second, the GPU's time
/// a frame and the CPU time of the guest's vCPU threads, of the library's by role and of the rest
/// of the process (docs/conventions.md). For a host asked for them while its guest runs, so that a
/// log read then has them: QEMU calls it for its device's `x-write-counts` property, which
/// `reims-ctl report` sets twice, 10 s apart. The library's log thread puts the lines on stderr, in
/// their order, so they may reach it after the call returned, and the caller waits for no disk. It
/// takes no handle: the counts are the process's. It reads each of the process's threads' CPU time,
/// and waits for no thread of the library's. Calls back: never.
#[unsafe(no_mangle)]
pub extern "C" fn rvg_write_counts() {
    ffi::export(|| {
        GraphicsDevice::<Plat>::write_counts();
    })
}

/// Checks that the host's GPU and its driver compute, draw, sample, decode and read back right,
/// and writes what each check says on stdout, a line at a time, each flushed: the library's build
/// and the GPU with its driver, then a line a check: its name, which is written before the check
/// runs, `right`, `wrong` with the first wrong word and both values, or `not run` and why, and its
/// milliseconds. It makes the GPU device the library's graphics devices of this process would use,
/// so the process's environment picks the GPU, and lets go of it again. Each check's work on the
/// GPU is a few milliseconds'; a check that never returns is the host's to end, so the host calls
/// it in a process of its own, with a time limit. Answers whether every check that ran was right.
/// For `reims-ctl report`: QEMU's `reims-gpu-check` object calls it, then rvg_quiesce_for_exit.
/// Calls back: never.
#[unsafe(no_mangle)]
pub extern "C" fn rvg_check_gpu() -> bool {
    ffi::export(|| {
        // On the product's platform alone, whatever this crate's unit tests' is.
        reims_vgpu::check_gpu(&mut std::io::stdout()).unwrap_or(false)
    })
}

/// The device's region: its first byte, page-aligned, and, through `size` where it is not NULL,
/// its size, a power of two. The host maps it into the guest as BAR 2, once; it is memory of the
/// host's process (on Linux a shared mapping of a memfd of the library's, on macOS private
/// anonymous memory, or what RvgGraphicsDeviceConfig's `region_memory` gives), zeroed, mapped
/// while the device lives (rvg_graphics_device_release). Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle; `size` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_region(
    device: *const RvgGraphicsDevice,
    size: *mut u64,
) -> *mut c_void {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_graphics_device_region") };
        // SAFETY: the caller's contract.
        unsafe { handle::write_out(size, d.device.region_size()) };
        d.device.region_base().cast()
    })
}

/// The device's scanouts, those of displays 1 and up on a device whose displays have a connected
/// state (RvgGraphicsDeviceConfig's `connected_displays`): their first byte, page-aligned, right
/// past the region's last (rvg_graphics_device_region), and, through `size` where it is not NULL,
/// their size, 256 MiB; NULL and 0 for a device without a connected state. The host gives the
/// device BAR 5 (RVG_GRAPHICS_PCI_BAR_SCANOUTS) of that size at its creation, and maps this
/// memory into it only while rvg_graphics_device_scanouts_open answers 1. It is memory of the
/// host's process, as the region's is (on Linux in the region's memfd, past BAR 2's bytes; on
/// Windows reserved, and committed at the guest's first take of DISPLAY_CONNECT, which the
/// device refuses where the commit fails), zeroed, and mapped while the device lives. Calls back:
/// never.
///
/// # Safety
/// `device` is a live graphics device handle; `size` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_scanouts(
    device: *const RvgGraphicsDevice,
    size: *mut u64,
) -> *mut c_void {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_graphics_device_scanouts") };
        let (base, length) = d.device.scanouts().unwrap_or((std::ptr::null_mut(), 0));
        // SAFETY: the caller's contract.
        unsafe { handle::write_out(size, length) };
        base.cast()
    })
}

/// 1 while the guest may reach the scanouts (rvg_graphics_device_scanouts), else 0: from the
/// moment the guest's write to the wire's DRIVER_FEATURES_EXT that takes DISPLAY_CONNECT returns
/// from rvg_graphics_device_mmio_write_taking, until its write without the bit, a STATUS write
/// of 0 or rvg_graphics_device_reset returns; always 0 for a device without a connected state.
/// The host reads it after each of those calls and maps the scanouts into BAR 5 while it answers
/// 1, before the guest's write that opened them retires, so the guest never reaches BAR 5
/// unmapped once it took the bit. Once open, the scanouts' memory stays committed until the
/// device's release, whatever this answers, so the host may unmap BAR 5 after the call that
/// closed them returns. On any thread, the vCPU's included. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_scanouts_open(
    device: *const RvgGraphicsDevice,
) -> u32 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_graphics_device_scanouts_open") };
        u32::from(d.device.scanouts_open())
    })
}

/// Whether the host permits clipboard sharing (1 or 0), independent of keyboard focus.
/// On any thread, with or without the host lock. Waits for nothing and never calls back.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_clipboard_enabled(
    device: *const RvgGraphicsDevice,
) -> u32 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_graphics_device_clipboard_enabled") };
        u32::from(d.device.clipboard_enabled())
    })
}

/// Allow clipboard sharing (1) or stop it (0), leaving both clipboards intact. Other values
/// or a NULL device give RVG_ERR_INVALID_ARGUMENT. Guest resets and snapshot loads preserve
/// the preference. On any thread, with or without the host lock. Never calls back.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_set_clipboard_enabled(
    device: *mut RvgGraphicsDevice,
    enabled: u32,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { handle::get(device) }) else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        match enabled {
            0 | 1 => d.device.set_clipboard_enabled(enabled == 1),
            _ => return RVG_ERR_INVALID_ARGUMENT,
        }
        RVG_OK
    })
}

/// Plugs display `display` in (`connected` 1) or out (0), on a device whose displays have a
/// connected state (RvgGraphicsDeviceConfig's `connected_displays`). A guest whose driver took the
/// wire's DISPLAY_CONNECT is told at the display's next refresh (DISPLAY_CHANGED), and asks for the
/// displays again. Where the device has windows, a plug opens the display's window as the
/// device's creation opens one, and an unplug closes it without asking anything, as the release
/// does; the display offers the mode it last offered while it is unplugged, and its reads go on
/// (rvg_graphics_device_display_frame_at). A plug of a display plugged in, or an unplug of one
/// unplugged, does nothing. QEMU calls it for its device's `connected` property. Refused
/// (RVG_ERR_INVALID_ARGUMENT): a device without a connected state, a display at or past the
/// device's count, an unplug of display 0, a `connected` other than 0 or 1, and a plug while
/// the guest has not taken DISPLAY_CONNECT (rvg_graphics_device_scanouts_open answers 0): its
/// driver has not started, or does not take display changes, and would not see the display,
/// so no window opens. On any thread, the host's lock held or not: waits for nothing (the
/// window opens and closes on the windows' own thread). Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_set_display_connected(
    device: *mut RvgGraphicsDevice,
    display: u32,
    connected: u32,
) -> RvgStatus {
    ffi::export(|| {
        let connected = match connected {
            0 => false,
            1 => true,
            _ => return RVG_ERR_INVALID_ARGUMENT,
        };
        // SAFETY: the caller's contract.
        unsafe { pool_call(device, |d| d.set_display_connected(display, connected)) }
    })
}

/// Has display `display`, which shows no window, offer `width` x `height` first in place of the
/// mode it offers: at first the config's (RvgGraphicsDeviceConfig's `headless_mode_width` and
/// `headless_mode_height`, or its own of `headless_modes`). It is for a host that shows the
/// display in a window of its own, which calls it as that window resizes. The refresh rate stays
/// (rvg_graphics_device_set_headless_refresh). Each side is rounded down to even, and a 0 in
/// either is 1920 x 1080. The width is not rounded to a multiple of 16, as a config's is, so that
/// the image covers a window of any size but for a last odd column or row; a host whose GPU draws
/// the guest's desktop in place, over the guest's own pages, which takes a multiple of 16, asks for
/// one. Where what the display offers changes, the guest is told at the display's next refresh
/// (DISPLAY_CHANGED), as at a window's resize, and asks for the displays again; the display's
/// frames (rvg_graphics_device_display_frame_at) are of the new mode from then on. The mode it
/// offers already changes nothing. Refused (RVG_ERR_INVALID_ARGUMENT): a display at or past the
/// device's count, and one with a window (RvgGraphicsDeviceConfig's `window` or
/// `display_windows`), open or not, whose mode is the window's size. On any thread, the host's
/// lock held or not: waits for nothing. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_set_headless_mode(
    device: *mut RvgGraphicsDevice,
    display: u32,
    width: u16,
    height: u16,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { pool_call(device, |d| d.set_headless_mode(display, width, height)) }
    })
}

/// Refreshes display `display`, which shows no window, at `refresh_mhz` thousandths of a hertz in
/// place of the rate it offers (60 Hz at first): for a host that shows the display in a window of
/// its own, the rate of the screen that window is on. The display offers its sizes at that rate
/// first, and then at those of 120 and 60 Hz below it. Its size stays, and
/// rvg_graphics_device_set_headless_mode keeps the rate. The guest is told as there, and the rate
/// the display offers already changes nothing. Refused (RVG_ERR_INVALID_ARGUMENT): a rate below
/// 1000 or above 1000000, and the displays rvg_graphics_device_set_headless_mode refuses. On any
/// thread, the host's lock held or not: waits for nothing. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_set_headless_refresh(
    device: *mut RvgGraphicsDevice,
    display: u32,
    refresh_mhz: u32,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { pool_call(device, |d| d.set_headless_refresh(display, refresh_mhz)) }
    })
}

/// A 32-bit read of BAR 0 at `offset`, below RVG_GRAPHICS_MSIX_OFFSET; offsets with no register
/// read 0. On any thread, the vCPU's included. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_mmio_read(
    device: *mut RvgGraphicsDevice,
    offset: u64,
) -> u32 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_graphics_device_mmio_read") }
            .device
            .mmio_read(offset)
    })
}

/// A 32-bit write of BAR 0 at `offset`, below RVG_GRAPHICS_MSIX_OFFSET: STATUS, and DOORBELL
/// where the host's ioeventfd did not take the write; other offsets are ignored. A write of 0 to
/// STATUS resets the device, and waits for the command the device is taking, which waits for
/// nothing of the host's, and then for the GPU work committed before it, as
/// rvg_graphics_device_reset does.
///
/// A write to RVG_GRAPHICS_REG_DOORBELL of a command queue's ring (any value but
/// RVG_GRAPHICS_DOORBELL_CONTROL) wakes the queue's thread, and may answer the queue's next command
/// buffer on the calling thread, ahead of the queue's own thread (where the guest's driver took the
/// wire's DOORBELL_ASKS, only a write that holds bit 0 beside the ring's id, which no
/// route_doorbell route matches), posting the event that says it is submitted there:
/// raise_interrupt is then called on the calling thread, inside this call, after that event is
/// published. The host's raise_interrupt must therefore not wait for a lock the host holds while it
/// calls this. A buffer is answered only where nothing need be waited for (each lock the answer
/// needs is tried, and the queue's thread holds none of the queue's messages), and the answer
/// allocates nothing; the queue's thread then takes the buffer, as it takes any. A write of
/// RVG_GRAPHICS_DOORBELL_CONTROL may likewise take the control ring's next message on the calling
/// thread and answer it there, raising the interrupt inside the call, where it is a surface
/// download whose pages hold the surface's GPU copy already and the control thread sleeps with
/// every earlier message carried out (each lock tried, nothing allocated); else the control thread
/// takes it. What the guest sees is the same either way but for when the event comes. On any
/// thread, the vCPU's included. Calls back: raise_interrupt, as above; and on the calling thread
/// guest_sets_clock, as the guest's driver says so and at a STATUS write of 0, and
/// route_doorbell, dropping the routes of the queues a STATUS write of 0 ends, and those on a
/// doorbell page a DOORBELL_PAGE_BIND write binds to another context.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_mmio_write_taking(
    device: *mut RvgGraphicsDevice,
    offset: u64,
    value: u32,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_graphics_device_mmio_write_taking") }
            .device
            .mmio_write_taking(offset, value);
    })
}

/// A 32-bit write of BAR 4, the doorbell pages, at `offset`, that no route_doorbell route took.
/// A write of a command queue's ring's id at a page's doorbell (`page *
/// RVG_GRAPHICS_DOORBELL_PAGE_SIZE`) does what that write to RVG_GRAPHICS_REG_DOORBELL through
/// rvg_graphics_device_mmio_write_taking does, where the ring is one of the queues of the guest
/// process the page is bound to: it wakes the queue's thread, and may answer its next command
/// buffer on the calling thread, calling raise_interrupt there inside this call. Every other
/// write is dropped and counted, logged once a kind: an unbound page's, one at another offset,
/// and one of the control ring's id or of another process's ring. On any thread, the vCPU's
/// included. Calls back: raise_interrupt, as rvg_graphics_device_mmio_write_taking does.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_doorbell_write(
    device: *mut RvgGraphicsDevice,
    offset: u64,
    value: u32,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_graphics_device_doorbell_write") }
            .device
            .doorbell_write(offset, value);
    })
}

/// Hands the device the host's doorbell for the control ring: `fd`, readable once the guest
/// writes RVG_GRAPHICS_DOORBELL_CONTROL to RVG_GRAPHICS_REG_DOORBELL (QEMU: the read side of
/// the EventNotifier of memory_region_add_eventfd, an eventfd, or a pipe where the host has
/// none). The device takes a copy of it, and reads what it holds when it wakes; the host may
/// close its own. RVG_ERR_INVALID_ARGUMENT where `fd` is not open or the device has one already.
/// Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[cfg(not(windows))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_set_doorbell(
    device: *mut RvgGraphicsDevice,
    fd: i32,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { set_doorbell(device, fd) }
    })
}

/// Hands the device the host's doorbell for the control ring, on Windows: `event`, a handle to an
/// event that is set once the guest writes RVG_GRAPHICS_DOORBELL_CONTROL to
/// RVG_GRAPHICS_REG_DOORBELL (QEMU: the event of the EventNotifier of memory_region_add_eventfd,
/// a manual-reset event, which QEMU sets for a write it matches). The device takes a copy of it
/// (DuplicateHandle), waits for it, and resets it when it wakes; the host may close its own.
/// RVG_ERR_INVALID_ARGUMENT where `event` is not a handle of this process or the device has one
/// already. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_set_doorbell(
    device: *mut RvgGraphicsDevice,
    event: *mut c_void,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { set_doorbell(device, event) }
    })
}

/// The body of `rvg_graphics_device_set_doorbell` on each OS, inside its `ffi::export`:
/// `doorbell` is its `fd`, or on Windows its `event`; RVG_ERR_INVALID_ARGUMENT for a NULL
/// `device`, as for every function that answers a status.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
unsafe fn set_doorbell(device: *mut RvgGraphicsDevice, doorbell: RawDoorbell) -> RvgStatus {
    // SAFETY: the caller's contract.
    let Some(d) = (unsafe { handle::get(device) }) else {
        return RVG_ERR_INVALID_ARGUMENT;
    };
    if d.device.set_doorbell(doorbell) {
        RVG_OK
    } else {
        RVG_ERR_INVALID_ARGUMENT
    }
}

/// The guest's bus reset: as a write of 0 to STATUS, the device is as one just made. It takes no
/// command until the guest writes 1, its rings are as new, the display keeps its scanout but has no
/// cursor image or VBLANK, its panel is on, and the device drops every object the guest's processes
/// made, on its control thread before it takes the guest's next command. Waits for the command the
/// device is taking, and for a take of a queue's ring or a post onto one under way. Then it waits,
/// within 30 s, for each walk of a queue's command buffer begun before it to end, its work
/// committed, and until every command buffer committed to the host's GPU before it has completed
/// and run its completed handlers, so none of the guest's work from before the reset writes the
/// guest's memory after this returns, as a GPU's reset stops its DMA: while that work completes,
/// each command buffer within 30 s of the one before, and 10 min at most in all. Of the device's
/// threads it waits only for those walks, which call back only raise_interrupt, and within 30 s
/// for the locks of the library's it takes. Waiting 2 s on for the GPU, it writes a line on stderr
/// that it waits, and one once it is done (docs/api.md, "The reset's lines"). A walk still running
/// after 30 s, a GPU that completes none of that work for 30 s or runs it past 10 min, or such a
/// lock still held after 30 s, is one no driver recovered, and the process ends there. So it does
/// where the device's GPU is lost, before the call or in it: the guest would start again with
/// nothing to draw it (a write of 0 to STATUS, which a guest that runs makes, does not end it).
/// Called inside raise_interrupt, it is the one reset that waits for none of that work,
/// which may then write the guest's memory after it returns: the raise's thread may hold those
/// locks, and the work it raises for began before the reset and ends only once this returns. QEMU's
/// raise_interrupt never resets the device. Calls back, on the calling thread: guest_sets_clock with
/// false, and route_doorbell, dropping the routes of the queues it ends; no other callback.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_reset(device: *mut RvgGraphicsDevice) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_graphics_device_reset") }
            .device
            .reset();
    })
}

/// Asks the guest to shut down: 1 where the guest's driver took the wire's STOP_REQUEST since the
/// device's last reset, which our kexts do, and the device then posts the request to the
/// guest once, at display 0's next refresh after the driver's start; 0, with nothing posted, where
/// it did not (the option ROM, a kext built before the bit). The guest's kext
/// then has a launchd job of the guest's run macOS's own `/sbin/shutdown -h now`, where the
/// guest's system has loaded that job (docs/graphics-kext/design.md, "The stop request"). A reset
/// before the post drops the request, so none reaches the guest's next boot. QEMU calls it for its
/// device's `x-stop-request` property. On any thread, the host's lock held or not: waits for
/// nothing. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_request_stop(device: *mut RvgGraphicsDevice) -> u32 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_graphics_device_request_stop") };
        u32::from(d.device.request_stop())
    })
}

/// The display the guest's cursor is on, as the guest's last moves of it told: the one the guest
/// scales its pointing device's positions over. 0 from a reset, and for a guest that sees one
/// display. QEMU calls it for its device's `cursor-display` property. On any thread, the host's
/// lock held or not: waits for nothing. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_cursor_display(
    device: *const RvgGraphicsDevice,
) -> u32 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_graphics_device_cursor_display") };
        d.device.cursor_display()
    })
}

/// Has the guest move its cursor to the middle of display `display`, so that the guest's pointing
/// device's next positions land there: for a host that moves that device with no window's pointer,
/// which moves the cursor by itself. 1 where the guest is told, or its cursor is there; the guest
/// has moved it once rvg_graphics_device_cursor_display names the display. 0, with nothing told,
/// where the guest can't: its driver did not take the wire's POINTER_OVER or has not started, or it
/// does not see the display or shows nothing on it. QEMU calls it for its device's `cursor-display`
/// property. On any thread, the host's lock held or not: waits for nothing. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_bring_cursor(
    device: *mut RvgGraphicsDevice,
    display: u32,
) -> u32 {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let d = unsafe { live(device, "rvg_graphics_device_bring_cursor") };
        u32::from(d.device.bring_cursor(display))
    })
}

/// Tells the guest that time passed which its clock may not have counted: the host slept, or the
/// VM was stopped and runs again. Where the guest's driver took the wire's RESUMED since the
/// device's last reset and has started, which the x86-64 kext does, the device posts it, and the
/// guest's kernel sets its wall clock forward to the machine's clock, never back
/// (docs/graphics-kext/design.md, "The resume"); elsewhere nothing happens. A guest whose clock is
/// right keeps it, so the host need not know whether the guest's counter counted the time. Not for
/// a load: rvg_graphics_device_snapshot_load tells the guest itself. On any thread, the host's
/// lock held or not: waits for nothing. Calls back: `raise_interrupt`, on the calling thread.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_resumed(device: *mut RvgGraphicsDevice) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_graphics_device_resumed") }
            .device
            .resumed();
    })
}

/// Tells the device's windows that the host stopped the VM because its disk is full (`full`), and
/// holds the write that found it so, or that the VM runs again. While it waits, each window's title
/// says so, and a dialog over one of them offers Resume, the default, which calls that window's
/// `resume`, and Turn Off, which calls its `close`: a window that keeps its last picture looks like
/// a guest that hangs, and turning the VM off loses what it holds. Called again with `full` where the
/// VM stops again. On any thread, the host's lock held or not: waits for nothing. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_disk_full(device: *mut RvgGraphicsDevice, full: bool) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_graphics_device_disk_full") }
            .device
            .disk_full(full);
    })
}

/// Tells the device's windows that the host has the VM stand still because its disk does not answer
/// (`waits`), or that the VM runs again, which it does by itself once the disk answers. While it
/// waits, each window's title says so. On any thread, the host's lock held or not: waits for
/// nothing. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_disk_waits(
    device: *mut RvgGraphicsDevice,
    waits: bool,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_graphics_device_disk_waits") }
            .device
            .disk_waits(waits);
    })
}

/// Tells the device's windows that the host stopped the VM because the hypervisor could not go on
/// with it (`failed`), or, called with false, that the VM runs again, which a reset alone does not
/// say. While it stands, each window's title says so, and a dialog over one of them says what is
/// left to do, with Turn Off, which calls that window's `close`: a window that keeps its last picture
/// looks like a guest that hangs, and this one goes on by nothing. On any thread, the host's lock
/// held or not: waits for nothing. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_vm_failed(
    device: *mut RvgGraphicsDevice,
    failed: bool,
) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { live(device, "rvg_graphics_device_vm_failed") }
            .device
            .vm_failed(failed);
    })
}

/// What a display showed at one moment, in memory the host shows and reads as it is
/// (rvg_graphics_device_display_frame_at).
pub struct RvgDisplayFrame {
    /// Its pixels, given back at the release, which drops it.
    _frame: DisplayFrame<Plat>,
}

/// What display `display` of the device shows now: the guest's scanout, or the IOSurface its
/// display pipe presents, through the display's colour, drawn as the device's window draws it into
/// a drawable of the display's mode, the size the guest is told for it (the window's size in
/// pixels, or with no window its headless mode, 1920 x 1080 where the config gives none); black
/// where the guest shows nothing, and while the guest's display sleeps (the panel off). The GPU
/// draws the display and copies it into memory of the library's, which `*frame` holds. `*pixels` is
/// that memory: `*height` rows of `*width * 4` bytes, B, G, R and A in memory, pixman's x8r8g8b8 on
/// a little-endian host. The host reads it as it
/// reads its own and does not write it. It is one whole picture and stays as it is until the
/// host's rvg_display_frame_release of `*frame`: the device draws its next frame elsewhere, and a
/// reset, another mode, a loss of the GPU and the device's release leave it be. A host that
/// releases one frame as it shows the next has the device keep two frames' memory in all.
///
/// `count` names the frame the host shows: on the call the count an earlier call gave for this
/// display, or 0 for none, and after RVG_OK the count of what the display shows now. Where that is
/// the host's frame still, `*count` is as it was, `*frame` and `*pixels` are NULL, `*width` and
/// `*height` are 0, and the GPU did nothing: no present was shown since, no colour, scanout,
/// panel or mode set, and the device was neither reset nor loaded. A display that shows the
/// guest's scanout, before the guest's first present, gives a new frame at each call, as the
/// guest writes it with no command.
///
/// RVG_ERR_INVALID_ARGUMENT for a NULL `device`, `count`, `frame` or `pixels` and for a display at
/// or past the device's count; RVG_ERR_METAL where the platform refuses the draw, the copy, or its
/// texture or buffer; RVG_ERR_GPU where the draw ended with an error. `*count` is then as it was,
/// `*frame` and `*pixels` are NULL, and `*width` and `*height` 0. Waits on the calling thread for
/// the draw on the GPU, and for no lock the device's callbacks may wait on, so the host may hold
/// its own (QEMU's BQL) but need not: QEMU calls it on a thread of its pool. The frames of one
/// display are drawn one at a time. The guest sees nothing of it: no present is answered, and the
/// mode is only asked. On any thread. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle; `count`, `frame` and `pixels` are each NULL
/// or writable, and `count` readable; `width` and `height` are each NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_display_frame_at(
    device: *mut RvgGraphicsDevice,
    display: u32,
    count: *mut u64,
    frame: *mut *mut RvgDisplayFrame,
    pixels: *mut *mut u8,
    width: *mut u32,
    height: *mut u32,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe {
            handle::write_out(frame, std::ptr::null_mut());
            handle::write_out(pixels, std::ptr::null_mut());
            handle::write_out(width, 0);
            handle::write_out(height, 0);
        }
        // SAFETY: the caller's contract.
        let (Some(d), Some(has)) = (unsafe { (handle::get(device), handle::get(count)) }) else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        if frame.is_null() || pixels.is_null() {
            return RVG_ERR_INVALID_ARGUMENT;
        }
        let shown = match d.device.display_frame_at(display, *has) {
            Ok(Some(shown)) => shown,
            Ok(None) => return RVG_OK,
            Err(e) => return status(e),
        };
        let (w, h) = shown.size();
        let (at, now) = (shown.pixels().as_ptr().cast_mut(), shown.count());
        // SAFETY: the caller's contract.
        unsafe {
            handle::write_out(frame, handle::new(RvgDisplayFrame { _frame: shown }));
            handle::write_out(pixels, at);
            handle::write_out(width, w);
            handle::write_out(height, h);
            handle::write_out(count, now);
        }
        RVG_OK
    })
}

/// Gives back a frame of rvg_graphics_device_display_frame_at, whose pixels the host reads no
/// more. A release of NULL does nothing. Before or after its device's release, but before
/// rvg_quiesce_for_exit, and before the release of the process's last device where that is to let
/// go of the GPU: a frame holds the GPU device. Waits for nothing. On any thread. Calls back:
/// never.
///
/// # Safety
/// `frame` is NULL or a frame of rvg_graphics_device_display_frame_at not yet released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_display_frame_release(frame: *mut RvgDisplayFrame) {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        unsafe { handle::release(frame) };
    })
}

/// Where the guest last put display `display`'s cursor's hot spot, in that display's pixels, each
/// axis kept to 0 to 65535: (0, 0) before the guest moved it, after a reset, and for a display at or
/// past the device's count. The host reads it at its cursor_move (RvgGraphicsCallbacks). On any
/// thread. Calls back: never.
///
/// # Safety
/// `device` is a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_cursor_position(
    device: *const RvgGraphicsDevice,
    display: u32,
) -> RvgDisplayCoord {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let (x, y) = unsafe { live(device, "rvg_graphics_device_cursor_position") }
            .device
            .cursor_position(display);
        RvgDisplayCoord { x, y }
    })
}

/// The most bytes a refusal's reason takes with its NUL ([`rvg_graphics_device_quiesce`]'s `why`).
pub const RVG_WHY_LENGTH: usize = 1024;

/// The status of `refused`, its reason written to `why` as [`rvg_graphics_device_quiesce`] says.
fn refused_as(refused: &Refused, why: *mut c_char, why_length: usize) -> RvgStatus {
    write_why(refused.why(), why, why_length);
    status(refused.error())
}

/// Writes `text` with a NUL to the `length` bytes at `why`, as much of it as fits, cut between
/// characters; nothing where `why` is NULL or `length` is 0.
fn write_why(text: &str, why: *mut c_char, length: usize) {
    let length = length.min(RVG_WHY_LENGTH);
    let Some(room) = length.checked_sub(1).filter(|_| !why.is_null()) else {
        return;
    };
    let text = &text[..text.floor_char_boundary(room)];
    // SAFETY: the exports' contract: `length` writable bytes at `why`, and the text with its NUL
    // is at most that long.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), why.cast::<u8>(), text.len());
        why.cast::<u8>().add(text.len()).write(0);
    }
}

/// Whether a save asked now ([`rvg_graphics_device_snapshot_save`]) would pass the refusals
/// the guest's state answers, without stopping the device: for a host to refuse a save before it
/// stops anything, as QEMU's migration notifier does at a migration's setup. An early answer, not
/// the authority: the guest may make an object after it, and the save asks every refusal again.
/// RVG_OK, or RVG_ERR_HOST_RESOURCES, with the save's error line, while the guest holds a GPU
/// object or an IOSurface a load could not make again as the guest holds it; where the GPU or its
/// driver gives no block of memory again at its GPU address; and where a pool piece or Private
/// block has no capture of its block. A refusal's reason is written to `why`, as
/// [`rvg_graphics_device_quiesce`] says. On any thread. Waits only for the locks of the state it
/// reads. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle; `why` is NULL or points to `why_length`
/// writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_snapshot_check(
    device: *const RvgGraphicsDevice,
    why: *mut c_char,
    why_length: usize,
) -> RvgStatus {
    ffi::export(|| {
        write_why("", why, why_length);
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { handle::get(device) }) else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        match d.device.snapshot_check() {
            Ok(()) => RVG_OK,
            Err(refused) => refused_as(&refused, why, why_length),
        }
    })
}

/// Stops the device for a save of the VM. Its threads take no more of the guest's work and its
/// displays raise no VBLANK; what the guest has published by then is taken and carried out,
/// on the calling thread and the device's, so the call may call `raise_interrupt` on the
/// calling thread for an answer it posts there. It then waits for the device's work under way
/// (5 s at most), the guest's Shared pool's takes (5 s at most), its compiles (10 s at most) and
/// workers, and the GPU's work, and writes the surface caches the GPU holds back into the guest's
/// memory. The device stays stopped until [`rvg_graphics_device_unquiesce`]. Refusals:
/// RVG_ERR_HOST_RESOURCES, the device left running if it was, where the device's work under way
/// has not ended after 5 s (a callback of the device's may wait for a lock the host holds around
/// this call, as QEMU's `route_doorbell` waits for the BQL), a completion ring of the guest's has
/// had no room for the device's answers by then, the pool's takes or the GPU's work are still busy
/// after 5 s, a pipeline is still being compiled after 10 s, the guest still waits for an answer or
/// a completion of the device's 1 s after that, a surface cache could not be written back, or the
/// guest is part way through sending a library.
///
/// `why`, where it is not NULL, takes the reason of a refusal in words, for the host to show its
/// user: UTF-8 with a NUL, as much of it as fits `why_length` bytes and RVG_WHY_LENGTH. It is for
/// people to read, not for the host to parse, and names nothing of the guest's: its words change.
/// It is the empty string where the call refuses for no reason of the device's, or succeeds.
///
/// # Safety
/// `device` is NULL or a live graphics device handle; `why` is NULL or points to `why_length`
/// writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_quiesce(
    device: *mut RvgGraphicsDevice,
    why: *mut c_char,
    why_length: usize,
) -> RvgStatus {
    ffi::export(|| {
        write_why("", why, why_length);
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { handle::get(device) }) else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        match d.device.quiesce() {
            Ok(()) => RVG_OK,
            Err(refused) => refused_as(&refused, why, why_length),
        }
    })
}

/// Lets a device stopped by [`rvg_graphics_device_quiesce`] or by a load run again: its threads
/// take the guest's work and its displays raise VBLANK again. RVG_OK, or RVG_ERR_INVALID_ARGUMENT
/// for a NULL device. On any thread. Waits for nothing. Calls back: never.
///
/// # Safety
/// `device` is NULL or a live graphics device handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_unquiesce(
    device: *mut RvgGraphicsDevice,
) -> RvgStatus {
    ffi::export(|| {
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { handle::get(device) }) else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        d.device.unquiesce();
        RVG_OK
    })
}

/// `write(ctx, data, length)`: take the next `length` bytes of a snapshot, at `data`, which the
/// library may use again once the call returns. Return false where the host takes no more (its
/// file failed or its disk is full): the save then ends, refused, with no further call.
///
/// Thread: the one that called rvg_graphics_device_snapshot_save, inside that call, with no lock
/// of the library's held that a callback waits for. It may block. May call: nothing of the
/// library's.
pub type RvgSnapshotWriteFn =
    Option<unsafe extern "C-unwind" fn(ctx: *mut c_void, data: *const u8, length: usize) -> bool>;

/// `read(ctx, data, length)`: fill the `length` bytes at `data` with a snapshot's next bytes, in
/// the order `write` was given them. Return false where there are no such many more: the load then
/// ends, refused, with no further call.
///
/// Thread: the one that called rvg_graphics_device_snapshot_load, inside that call, as `write` is
/// called. It must return on the thread's own stack before anything else runs on the thread (in
/// QEMU, a coroutine that calls the load must not yield in it).
pub type RvgSnapshotReadFn =
    Option<unsafe extern "C-unwind" fn(ctx: *mut c_void, data: *mut u8, length: usize) -> bool>;

/// Writes the device's state through `write`, a piece at a time: its registers, rings, displays
/// (which are plugged in, and BAR 5's bytes where the guest may have used them) and queues, the
/// guest's Shared pool's pieces and Private blocks with their bytes, what makes its GPU objects
/// again, and the values of the GPU's that a load sets again. BAR 2's bytes are the host's to save.
/// It stops the device as [`rvg_graphics_device_quiesce`] does, with its waits and
/// `raise_interrupt`s, then waits for the Private blocks' takes (5 s at most), and leaves the
/// device stopped or running as it found it. What `write` took of a save that is refused is no
/// snapshot. Refusals: RVG_ERR_INVALID_ARGUMENT for a NULL `write`; RVG_ERR_HOST_RESOURCES while
/// the guest holds a GPU object or an IOSurface a load could not make again as the guest holds it,
/// or a library it has not sent whole; where the GPU or its driver gives no block of memory again
/// at its GPU address, or a pool piece or Private block has no capture of its block, which a load
/// could not take again there; where the device's work under way has not ended, or the pool's or
/// the Private blocks' takes are still busy, after 5 s, or a pipeline is still being compiled after
/// 10 s, or the guest still waits for an answer or a completion of the device's 1 s after that,
/// which no snapshot carries; where a read of the GPU's memory or values is refused; and where
/// `write` returns false; RVG_ERR_GPU where a read of the GPU's memory ends in an error.
/// [`rvg_graphics_device_snapshot_check`] gives the refusals of the guest's state without stopping
/// the device. A refusal's reason is written to `why`, as [`rvg_graphics_device_quiesce`] says.
///
/// # Safety
/// `device` is NULL or a live graphics device handle; `write` is NULL or a function that takes
/// `ctx`; `why` is NULL or points to `why_length` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_snapshot_save(
    device: *mut RvgGraphicsDevice,
    write: RvgSnapshotWriteFn,
    ctx: *mut c_void,
    why: *mut c_char,
    why_length: usize,
) -> RvgStatus {
    ffi::export(|| {
        write_why("", why, why_length);
        let Some(write) = write else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { handle::get(device) }) else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        let mut to = |bytes: &[u8]| {
            ffi::host_call("snapshot write", || {
                // SAFETY: the caller's contract: `write` takes `ctx`, and live bytes.
                unsafe { write(ctx, bytes.as_ptr(), bytes.len()) }
            })
        };
        match d.device.snapshot_save(&mut to) {
            Ok(()) => RVG_OK,
            Err(refused) => refused_as(&refused, why, why_length),
        }
    })
}

/// Loads a snapshot [`rvg_graphics_device_snapshot_save`] wrote, whose bytes `read` gives, into a
/// device made for it in a new process, before the guest runs, once the host has loaded BAR 2's
/// bytes: the device's state, the Shared pool's pieces and the Private blocks, each block taken
/// again at its GPU address and given its bytes, and the guest's GPU objects, made again. Each
/// display is plugged in or out as it was saved, whatever `connected_displays` the device was made
/// with, its window opened where it is plugged in; the host asks
/// [`rvg_graphics_device_scanouts_open`] after it, as after a register write. It calls `pool_add`
/// on the calling thread for each pool piece, at its guest address, and `route_doorbell`
/// there for each command queue it makes again where the guest took
/// DOORBELL_ASKS, and waits for the GPU's work. A load that succeeds has read every byte the save
/// wrote and none past them, and leaves the device running. Bytes that are not a snapshot, a
/// snapshot whose guest took a device feature this device does not offer, one of a device with
/// another count of displays or without this one's connected state, one saved on another GPU,
/// driver version or build of the library, and a load into a device whose guest already made an
/// object or took a block are refused with the device as it was, and any later refusal leaves it
/// stopped. Refusals: RVG_ERR_INVALID_ARGUMENT for a NULL `read`, bytes that are not a snapshot,
/// end early or are not one of this device's form, a snapshot whose guest took a device feature
/// this device does not offer, one of a device with other displays, one saved on another GPU,
/// driver version or build, and a pool piece with no capture of its block; RVG_ERR_HOST_RESOURCES
/// where the device already holds a guest's objects or blocks, the host has no memory for BAR 5,
/// the device has no pool and the snapshot has pieces, or a block, object or shown surface cannot
/// be made again, where a write of the GPU's memory is refused, or where the GPU's work has not
/// ended after 5 s; RVG_ERR_GPU where a write of the GPU's memory ends in an error. A refusal's
/// reason is written to `why`, as [`rvg_graphics_device_quiesce`] says.
///
/// # Safety
/// `device` is NULL or a live graphics device handle; `read` is NULL or a function that takes
/// `ctx`; `why` is NULL or points to `why_length` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rvg_graphics_device_snapshot_load(
    device: *mut RvgGraphicsDevice,
    read: RvgSnapshotReadFn,
    ctx: *mut c_void,
    why: *mut c_char,
    why_length: usize,
) -> RvgStatus {
    ffi::export(|| {
        write_why("", why, why_length);
        let Some(read) = read else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { handle::get(device) }) else {
            return RVG_ERR_INVALID_ARGUMENT;
        };
        let mut from = |bytes: &mut [u8]| {
            ffi::host_call("snapshot read", || {
                // SAFETY: the caller's contract: `read` takes `ctx`, and live, writable bytes.
                unsafe { read(ctx, bytes.as_mut_ptr(), bytes.len()) }
            })
        };
        match d.device.snapshot_load(&mut from) {
            Ok(()) => RVG_OK,
            Err(refused) => refused_as(&refused, why, why_length),
        }
    })
}

#[cfg(test)]
mod tests;
