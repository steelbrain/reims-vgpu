//! [`GraphicsDevice`]: the reims-graphics device (PCI 1234:5247), `reims-vgpu-graphics`'s host side
//! with its display shown in a window of the library's, made from a [`GraphicsConfig`].
//!
//! The device's region (BAR 2) is made here and shared: the device takes the guest's commands
//! from its rings, and the window's sink imports the region's pages under the scanout as a
//! no-copy buffer on the Vulkan platform and draws the scanout from it into each drawable by a
//! render pass, on the GPU, with no copy on the CPU (`sink`). The buffer's deallocator holds the
//! region, so it stays mapped until the GPU has let the buffer go, after the device and the
//! window.
//!
//! **The window** ([`WindowScreen`]) is a display window of `reims-vgpu-window`, which keeps its
//! size: the guest follows it. It opens sized for the config's mode,
//! else 1920 × 1080, and the display then offers the guest first the window's size in pixels as
//! its render thread last drew into it, its width rounded down to a multiple of 16 and its height
//! to even, so each row of a guest surface of the mode's width starts and ends on a 64-byte line of
//! the GPU's memory (`geometry::offered_mode`; a window of other pixels shows the guest's mode
//! unscaled, beside up to 15 columns and a row of black; one that fills its screen but for a
//! fraction of a point is offered the screen's size, `geometry::offered_mode_filling`), then the
//! smaller modes of its ratio and,
//! on a screen above 1x, one or two larger ones (`reims-vgpu-graphics`' `display::offered_modes`),
//! which the window shows scaled to fill it,
//! keeping its size (`sink`, "Sizes"), every one at the refresh rate of the host screen it is on
//! (the one it opens on, until the window system says it is on another); when that size or rate
//! changes (the person resized the window, or moved it to a screen of another rate) the device
//! tells the guest (`DISPLAY_CHANGED`). The guest's scanout shows in the window at once and then
//! again at each of the display's refreshes, at the screen's rate, while no presented surface
//! shows in its place;
//! the window draws it at the screen's pace. While a surface shows, a refresh draws nothing: the
//! guest's presents draw it ([`Presented`]). The guest's cursor image is the host's cursor over
//! the image, shown while the guest shows its cursor, at the host's pointer, which moves the
//! guest's. The window takes each place the guest puts its cursor's hot spot (`MOVE_CURSOR`):
//! where the guest moves its cursor with no pointer event of the window's just before (a mouse
//! passed through to the guest with QEMU's `usb-host`, or a warp of the guest's own), the window
//! draws the guest's cursor into its image there itself, and the host's cursor is invisible over
//! the image (`reims_vgpu_window::handle`'s module doc; `sink`, "The guest's cursor").
//!
//! **Without a window** the display offers the config's headless mode first
//! ([`GraphicsConfig::headless_mode`], or the display's own of [`GraphicsConfig::headless_modes`],
//! QEMU's `resolution` property; 1920 × 1080 where it gives none), its width rounded down to a
//! multiple of 16 and its height to even as a window's size is, at 60 Hz, and shows nothing. No
//! host screen shows the display, so none sets its rate.
//!
//! **Several displays** ([`GraphicsConfig::display_count`], docs/graphics-kext/design.md,
//! "Multiple displays"): each display has what display 0 has, its own window (display `i`'s on the
//! window crate's port `i`, titled and placed as that port's), or none where display 0 has none,
//! its own presented surface, colour, host's reads and host cursor, and its mode sized to its
//! scanout room (`reims-vgpu-graphics`' `display::offered_in`). The presents of all of them
//! share one queue, each display's in its own order ([`PresentQueue`]). A device of one display
//! is what a device was before the count.
//!
//! **The host is told the guest's cursor**, with a window or without one, where it takes it
//! ([`GraphicsCallbacks`]' `cursor_*`, [`HostCursor`]): its image, whether it shows and where the
//! guest put its hot spot, on the display thread. QEMU's console draws it for QEMU's own displays.
//!
//! **The host reads what the display shows** ([`GraphicsDevice::display_frame_at`], `read`): the
//! window's draw, into a texture of the display's mode, with a window or without one, as a frame
//! in memory of its own, with no CPU copy, which QEMU's console shows and its screendump saves.
//!
//! Every public method runs as an entry ([`crate::entry`]).

use std::borrow::Cow;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use metal2vulkan_runtime::host_time;
use parking_lot::lock_api::ArcRwLockReadGuard;
use parking_lot::{RawRwLock, RwLock};
use reims_vgpu_graphics::open_wait;
use reims_vgpu_graphics::ops::RgfxCommandBuffer;
use reims_vgpu_graphics::region::Region;
use reims_vgpu_graphics::snapshot::DisplaySnapshot;
use reims_vgpu_graphics::wire::{
    RGFX_CMD_ARGUMENT_LAYOUT, RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_COMMAND_BUFFER,
    RGFX_CMD_COMPUTE_PIPELINE_CREATE, RGFX_CMD_DYNAMIC_LIBRARY_CREATE,
    RGFX_CMD_FUNCTION_HANDLE_CREATE, RGFX_CMD_FUNCTION_TABLE_CREATE,
    RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN, RGFX_CMD_ICB_CREATE, RGFX_CMD_ICB_SLOTS,
    RGFX_CMD_ICB_SLOTS_IN_PAGES, RGFX_CMD_ICB_WRITE, RGFX_CMD_LIBRARY_CREATE,
    RGFX_CMD_LIBRARY_FROM_REGION, RGFX_CMD_LIBRARY_LOOKUP, RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER,
    RGFX_CMD_MANAGED_TEXTURE_PLACE, RGFX_CMD_MESH_RENDER_PIPELINE_CREATE, RGFX_CMD_OBJECT_DESTROY,
    RGFX_CMD_PAGES_BUFFER_ADDRESS, RGFX_CMD_PIPELINE_AWAIT, RGFX_CMD_RATE_MAP_CREATE,
    RGFX_CMD_RATE_MAP_QUERY, RGFX_CMD_RATE_MAP_RESET, RGFX_CMD_RENDER_PIPELINE_CREATE,
    RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_SHARED_EVENT_IMPORT, RGFX_CMD_SHARED_EVENT_NAME,
    RGFX_CMD_SHARED_EVENT_UNNAME, RGFX_CMD_SHARED_TEXTURE_IMPORT, RGFX_CMD_SHARED_TEXTURE_NAME,
    RGFX_CMD_SHARED_TEXTURE_UNNAME, RGFX_CMD_TEXTURE_FROM_BUFFER, RGFX_CMD_VIDEO_SESSION_CREATE,
    RGFX_CONTEXT_OBJ_ID_SHIFT, RGFX_DEVICE_INFO_MAX_BUFFER_LENGTH, RGFX_DEVICE_INFO_OFFSET,
    RGFX_DISPLAYS_MAX, RGFX_EVT_COMPLETE, RGFX_FEATURE_BUFFER_ESCAPED, RGFX_FEATURE_CB_SUBMITTED,
    RGFX_FEATURE_COMMIT_ORDER, RGFX_FEATURE_CURSOR_COLOR, RGFX_FEATURE_DISPLAY_COLOR,
    RGFX_FEATURE_DISPLAY_POWER, RGFX_FEATURE_DISPLAY_SCALE, RGFX_FEATURE_DOORBELL_ASKS,
    RGFX_FEATURE_DOORBELL_PAGES, RGFX_FEATURE_DYNAMIC_LIBRARIES, RGFX_FEATURE_EXT_BATTERY,
    RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES, RGFX_FEATURE_EXT_DISPLAY_RATE,
    RGFX_FEATURE_EXT_MANAGED_OWN_COPY, RGFX_FEATURE_EXT_MANAGED_PLACE,
    RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK, RGFX_FEATURE_EXT_PAGES_NO_MEMORY,
    RGFX_FEATURE_EXT_PIPELINE_AWAIT, RGFX_FEATURE_EXT_QUEUE_COUNT,
    RGFX_FEATURE_EXT_RENDER_BARRIER_RESOURCES, RGFX_FEATURE_EXT_RESUMED,
    RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES, RGFX_FEATURE_EXT_STOP_REQUEST,
    RGFX_FEATURE_EXT_SURFACE_HOLD, RGFX_FEATURE_EXT_TEXTURE_CREATOR,
    RGFX_FEATURE_EXT_VT_SOURCE_CACHES, RGFX_FEATURE_FUNCTION_POINTERS, RGFX_FEATURE_GUEST_TIMES,
    RGFX_FEATURE_HOST_TIME, RGFX_FEATURE_ICB_SLOTS, RGFX_FEATURE_ICB_SLOTS_IN_PAGES,
    RGFX_FEATURE_IMPORT_ADDRESSES, RGFX_FEATURE_IMPORT_ADDRESSES_LATER,
    RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS, RGFX_FEATURE_MANAGED_AT_COPY,
    RGFX_FEATURE_MANAGED_BUFFER_SLABS, RGFX_FEATURE_MANAGED_TEXTURE_SLABS,
    RGFX_FEATURE_MESH_PIPELINES, RGFX_FEATURE_OPENCL_MODE, RGFX_FEATURE_PAGES_16K,
    RGFX_FEATURE_PAGES_BUFFERS, RGFX_FEATURE_PIPELINE_KEYS, RGFX_FEATURE_POINTER_MOTION,
    RGFX_FEATURE_POOL, RGFX_FEATURE_POOL_ADDRESSES, RGFX_FEATURE_PRIVATE_BLOCKS,
    RGFX_FEATURE_PRIVATE_RENDER_STATE, RGFX_FEATURE_QUEUE_BARRIER, RGFX_FEATURE_QUIET_SCHEDULED,
    RGFX_FEATURE_RATE_MAPS, RGFX_FEATURE_READ_ONLY_PAGES, RGFX_FEATURE_SCHEDULED_ASK,
    RGFX_FEATURE_SHARED_EVENT_NAMES, RGFX_FEATURE_SMALL_ID_CHUNKS, RGFX_FEATURE_SUBMIT_ROOM,
    RGFX_FEATURE_SURFACE_CACHE, RGFX_FEATURE_SURFACE_CACHE_EVERY, RGFX_FEATURE_SURFACE_DEFERRED,
    RGFX_FEATURE_SURFACE_DEFERRED_CARRY, RGFX_FEATURE_SURFACE_ORDER, RGFX_FEATURE_SURFACE_PAGES,
    RGFX_FEATURE_SURFACE_REFILL, RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA,
    RGFX_FEATURE_UNCHANGING_PAGES, RGFX_FEATURE_UNSHARED_QUEUES, RGFX_FEATURE_UPLOADS_WRITTEN,
    RGFX_FEATURE_VT_MESSAGES, RGFX_PIECE_ABANDONED, RGFX_PRIVATE_HOLDS_BUFFERS,
    RGFX_RESOURCE_ID_SMALL_CHUNK, RGFX_RESOURCE_ID_SMALL_CHUNKS, RGFX_SCANOUTS_SPAN,
    RGFX_STATUS_INVALID_ARGUMENT, RGFX_STATUS_LOST, RGFX_STATUS_NOT_FOUND, RGFX_STATUS_OK,
    RGFX_STATUS_REFUSED, RGFX_VIDEO_CAPS_CODECS, RGFX_VIDEO_CAPS_OFFSET,
    RGFX_VIDEO_CAPS_OUTPUT_CACHED, RGFX_VIDEO_CAPS_VERSION, RGFX_VIDEO_CODEC_H264,
    RGFX_VIDEO_CODEC_HEVC, RGFX_VIDEO_CODEC_VP9, RGFX_VIDEO_DECODE, RGFX_VIDEO_ENCODE,
    RGFX_VIDEO_H264_BASELINE, RGFX_VIDEO_H264_HIGH, RGFX_VIDEO_H264_MAIN, RGFX_VIDEO_HEVC_MAIN,
    RGFX_VIDEO_HEVC_MAIN_10, RGFX_VIDEO_VP9_PROFILE_0, RGFX_VIDEO_VP9_PROFILE_2,
    RGFX_VT_STATUS_MALFORMED, RGFX_VT_STATUS_PAGES_FIRST, RgfxBlockGrant, RgfxBlockRelease,
    RgfxBufferOverPages, RgfxCbComplete, RgfxCbScheduled, RgfxCbSubmitted, RgfxColorEntry,
    RgfxCommandBufferPiece, RgfxComplete, RgfxDisplayColor, RgfxEventSignalled, RgfxLibraryLookup,
    RgfxMsgHeader, RgfxPageRun, RgfxPoolGive, RgfxPoolTake, RgfxPrivateGive, RgfxPrivateTake,
    RgfxScheduledAsk, RgfxSharedEventName, RgfxSurfacePages, RgfxSurfacePagesLayout, RgfxVideoCaps,
};
use reims_vgpu_graphics::{
    CompleteAnswer, CompletionPoster, CursorImage, DoorbellAt, Host, Mode, PoolAnswer,
    PresentAnswer, PrivateAnswer, QueueClaim, RawDoorbell, RingDegradation, Scanout, ScanoutRoom,
    Screen, ScreenWake, VtAnswer, VtLink, VtMessage, VtSurface,
};
use reims_vgpu_video::paravirt;
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::memory::map::MemoryMap as CoreMemoryMap;
use reims_vgpu_vulkan::core::num::ToU64;
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::command::{
    CommandBuffer as _, CommandQueue as _, CompletedInfo,
};
use reims_vgpu_vulkan::core::platform::device::{GpuDevice, Owner, SettleBounds};
use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;
use reims_vgpu_vulkan::core::platform::made_again::{self, Number};
use reims_vgpu_vulkan::core::platform::os::clock::{Clock as _, Deadline, MonoTime};
use reims_vgpu_vulkan::core::platform::resource::Texture;
use reims_vgpu_vulkan::core::platform::stage::{self, FillEnd, Held};
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::platform::values::TextureDesc;
use reims_vgpu_vulkan::core::platform::{Handle, Platform};
use reims_vgpu_vulkan::core::present_call;
use reims_vgpu_vulkan::core::raise::{Raise, RaiseId, RaiseResult};
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::core::work::{SerialQueue, standby};
use reims_vgpu_vulkan::first_time;
use reims_vgpu_vulkan::rt_platform::RestoreFence;
use reims_vgpu_vulkan::rt_platform::device::serves_a_device;
use reims_vgpu_vulkan::rt_platform::fault::Role;
use reims_vgpu_window::{FrameSink, Window, WindowConfig, geometry};
use zerocopy::{FromBytes, IntoBytes};

use crate::DefaultPlatform;
use crate::battery::BatteryWatch;
use crate::cursor::{CursorGlyph, CursorGlyphFn, CursorMoveFn, CursorShowFn};
use crate::entry;
use crate::error::Error;
use crate::graphics::color::{ColorChange, ColorStaging, DisplayColor};
use crate::graphics::compile::{CompileKind, CompileOf, CompilePool, Pending, Ticket};
#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) use crate::graphics::compile::{
    IN_FLIGHT_BYTES, InFlight, THREAD_PREFIX as COMPILE_THREAD_PREFIX,
};
use crate::graphics::completion::{cb_failed, cb_out_of_memory};
use crate::graphics::decode::answers::Answer;
use crate::graphics::decode::early::EarlyBuffers;
use crate::graphics::decode::prepass::{Ahead, Prepass, WalkEnd};
use crate::graphics::decode::shares::ListenSink;
use crate::graphics::decode::surface_pages::{PagesOf, copy_room};
use crate::graphics::decode::worker::{Job, Settle, Unsettled, Worker};
use crate::graphics::decode::{
    AheadSinks, Begun, CacheImports, CompiledPipeline, CompletionSink, DecodeError, Decoders,
    DrainAnswer, EncodeEntry, FinishedSink, GraphicsDecoder, IMPORT_WAIT, LentFrame, LetGoAfter,
    LibraryJob, LibraryStart, MadeLibrary, PipelineJob, PipelineReply, ReflectionSink,
    ScheduledSink, SignalSink, Sinks, SubmittedSink, SurfacePresent, Then, WantedSink,
    compile_refusing, complete, make_library, refused_reply, refusing,
};
use crate::graphics::device_info::device_info;
use crate::graphics::fault_walk::HostObject;
use crate::graphics::present::{Drawing, LetGo, PresentAnswers, PresentQueue};
pub use crate::graphics::read::DisplayFrame;
use crate::graphics::read::DisplayRead;
use crate::graphics::slow_answers::{
    CloseFrees, CloseMarks, Freed, ReleaseMarks, Split, answering, writing_back,
};
use crate::memory::{GuestMemoryLease, MemoryMap};
use crate::platform::ApiPlatform;
use crate::polled::polled;
use crate::pool::{
    BlockHolds, Give, Pool, PoolAddFn, PoolConfig, PoolHost, PoolLedger, PoolRemoveFn,
    PrivateBlocks, PrivateGive, PrivateTakeAnswer, PrivateTakeError, TAKE_MAX,
};
use crate::refused::Refused;
use crate::snapshot_bytes::{Reader, SnapshotRead, SnapshotWrite, Writer, damaged};
use crate::trail;
use crate::window::WindowLink;

mod av1;
mod cb_times;
mod color;
mod compile;
mod completion;
mod copy_counts;
mod create_waits;
#[cfg(any(windows, test))]
mod d3d_removed;
mod decode;
#[cfg(any(target_os = "linux", windows))]
mod decode_sizes;
mod device_info;
#[cfg(target_os = "linux")]
mod direct;
#[cfg(windows)]
mod drawn;
mod every;
mod fault_walk;
#[cfg(any(target_os = "linux", windows, test))]
mod gather;
pub(crate) mod gpu_check;
mod guest_drivers;
mod late_frames;
mod makes;
#[cfg(windows)]
mod media_foundation;
#[cfg(any(target_os = "linux", windows))]
mod nvidia;
mod present;
mod read;
mod refused_creates;
mod rt_window;
mod sink;
mod slow_answers;
mod snapshot;
mod standstill;
mod summary;
mod trip;
#[cfg(any(target_os = "linux", windows))]
mod vaapi;
mod video_blit;
mod video_choice;
#[cfg(test)]
mod video_harness;
mod video_host;
#[cfg(any(target_os = "linux", windows, test))]
mod video_pass;
#[cfg(target_os = "macos")]
mod videotoolbox;
mod vt;
mod vt_encode;
mod vt_stage;
mod walks;

/// The helper program's trials of the driver's H.264 encoder and of its HEVC one (`vaapi`'s
/// `tried_hevc`).
#[cfg(windows)]
pub(crate) use media_foundation::work_of as try_h264_encode;
#[cfg(windows)]
pub(crate) use vaapi::try_hevc_encode;
pub(crate) use video_choice::rt_graphics_video;
#[cfg(any(target_os = "linux", windows))]
pub use video_choice::{VideoLanding, video_landing_check};

pub use decode::{GraphicsVideo, GraphicsVideoSession, PlanePages, VideoDecode, VideoPlane};

/// Raises MSI-X vector `vector`: the device's interrupt.
pub type GraphicsRaiseFn = Arc<dyn Fn(u32) + Send + Sync>;

/// `(route, at, ring_id, bell)`: with `Some(bell)`, routes a command queue's plain doorbell, a
/// write of `ring_id` at `at`, into the file `bell` (an eventfd the queue's thread sleeps on)
/// where the host takes such a write with no thread of its running it (QEMU: a KVM
/// `ioeventfd`), as route number `route`, and answers whether it took it; with `None`, drops
/// route `route` (of `ring_id` at `at`), whose queue ended, and its answer is not read: once the
/// call returns no write reaches `bell`, as the ring may be a later queue's. `at` is `DOORBELL`,
/// or the first byte of a doorbell page in BAR 4 for a queue whose context has that page. A route
/// of a `ring_id` at the `at` another route holds replaces that one. The host takes a copy of
/// `bell` and may take the route after the call; until then, and where it refuses it, the writes
/// come through [`GraphicsDevice::mmio_write_taking`], or for a page through
/// [`GraphicsDevice::doorbell_write`]. The device offers `RGFX_FEATURE_DOORBELL_ASKS` only
/// where the host gives this function, on Linux, and routes only where the guest's driver took
/// it, at most `reims_vgpu_graphics::device::MAX_DOORBELL_ROUTES` at once, and drops none at its
/// end: those it holds then are the host's to drop. Called with no lock held that a function of
/// the device's waits for: with `Some`, on the queue's own thread
/// (`reims-vgpu.graphics-queue-<id>`) once the host has the queue's create, before or after the
/// guest has its answer; with `None`, on one of ring 0's threads (`reims-vgpu.graphics-ring0-<i>`)
/// or the control thread (`reims-vgpu.graphics-control`) as a queue is made, destroyed or its
/// process closed, or on the queue's own thread for the route it asked for where the queue ended
/// meanwhile (or its page was bound to another context); on each it may wait for a lock the host
/// holds while it calls the device (QEMU's BQL). With `None` also on the host's own inside a
/// `STATUS` 0 write or [`GraphicsDevice::reset`], where it must not wait for a lock the host holds
/// around that call.
pub type GraphicsRouteDoorbellFn =
    Arc<dyn Fn(u64, DoorbellAt, u32, Option<RawDoorbell>) -> bool + Send + Sync>;

/// `(display, span)`: with `Some((offset, length))`, whether the guest may have written any of the
/// `length` bytes at region offset `offset` (display `display`'s scanout: in BAR 2, or in BAR 5
/// from `RGFX_SCANOUTS_OFFSET`) since the display's last ask, from the host's dirty log of those
/// pages (QEMU: `DIRTY_MEMORY_VGA` over the scanout's BAR, as QEMU's VGA keeps). The display's
/// window draws the scanout again at a refresh only where it answered true since the scanout last
/// drew, and at most 60 times a second whatever the refresh rate. The first ask of a
/// watch starts the host's log and answers true, as does an ask the host cannot tell (QEMU under
/// WHPX where Hyper-V tracks no writes); false is a log that saw no write. With `None`, the
/// display's watch ends, and the host stops its log: the device asks it once the window shows a
/// presented surface or its panel is off, or the guest blanks the scanout, so an accelerated
/// desktop's refreshes keep no log, and asks again, starting a new watch, once the window shows the
/// scanout again. The host ends every watch as the device is released. Called on the display's
/// refresh thread (`reims-vgpu.graphics-refresh`, `reims-vgpu.graphics-refresh-<i>` for display `i`
/// from 1), with no lock held that a function of the device's waits for; it must not block (QEMU
/// takes the log on its main loop, so its answer is the log as the refresh before left it). Without
/// it, the window draws the scanout again at every refresh while it shows it, at most 60 times a
/// second.
pub type ScanoutWrittenFn = Arc<dyn Fn(u32, Option<(u64, u64)>) -> bool + Send + Sync>;

/// `(sets)`: whether the guest sets its wall clock itself at each `RESUMED`
/// ([`GraphicsDevice::resumed`]) from now on: true as its kext says so, false as the kext says
/// otherwise and at each reset, whatever the last call said. A load of a saved VM calls nothing: what
/// the guest had said comes with the host's own state. Called on the host's thread inside
/// [`GraphicsDevice::mmio_write_taking`] or [`GraphicsDevice::reset`], with no lock of the device's
/// held; it must not wait for a lock the host holds around that call.
pub type GuestSetsClockFn = Arc<dyn Fn(bool) + Send + Sync>;

/// `(hold)`: with `true`, stops every vCPU of the guest and answers whether it did; with `false`,
/// after a `true` it answered yes to, lets them go and answers whether none ran in between. The
/// library holds the guest while bytes of the
/// guest's RAM go to the GPU in a way that writes them back as they were found, so that no write
/// of the guest's in between is lost (`reims_vgpu_vulkan::guest_hold`): the import of an app's
/// memory, and the make of a texture over it, once each in its life, for the length of the copy.
/// Called on whichever thread of the library's makes them, with locks of the library's held: it
/// must not wait for the lock the host holds while it calls the device, nor for a vCPU that
/// carries out an access to a device, which may wait for one of those locks. Holds may overlap;
/// the guest runs once each is let go. A host with no such way gives none: a write of the guest's
/// to those bytes meanwhile can then be lost, which the log says once.
pub type GuestHoldFn = Arc<dyn Fn(bool) -> bool + Send + Sync>;

/// Whether the device offers `DOORBELL_ASKS`, on which it routes its queues' plain doorbells to
/// the host ([`GraphicsCallbacks::route_doorbell`]): where the host gives the route function, on
/// Linux, whose eventfds the queues' threads sleep on and KVM's `ioeventfd` writes. A host on
/// macOS (QEMU under HVF or TCG, with no `ioeventfd` of the kernel's), and one with no route
/// function, is not offered it: its guest rings every doorbell as before the bit, every write
/// runs through [`GraphicsDevice::mmio_write_taking`], and nothing changes for the guest.
fn offers_doorbell_asks(callbacks: &GraphicsCallbacks) -> bool {
    cfg!(target_os = "linux") && callbacks.route_doorbell.is_some()
}

/// A graphics device's callbacks. `raise_interrupt` is called on the thread that posts the event
/// it raises for: the device's control thread (`reims-vgpu.graphics-control`), one of ring 0's
/// threads (`reims-vgpu.graphics-ring0-<i>`), which carry out a guest process's control messages,
/// its presents and a block's pages and downloads, each on its lane, a display's refresh thread, a
/// command queue's service thread (`reims-vgpu.graphics-queue-<id>`) or one of its lane's threads
/// (`reims-vgpu.graphics-lane-<id>`), a pipeline compile's thread
/// (`reims-vgpu.graphics-compile-<n>`), the surface worker (`reims-vgpu.graphics-surfaces-<i>`)
/// and the views worker (`reims-vgpu.graphics-views-<i>`), the indirect command buffers' worker
/// (`reims-vgpu.icb-create-<i>`), the worker that lets go of a closed process's objects and
/// answers its close (`reims-vgpu.graphics-closes-<i>`), or the platform's thread that runs a
/// command buffer's scheduled or completed handler; or the host's own, inside
/// [`GraphicsDevice::mmio_write_taking`].
/// It is called never inside another call of the host's into the device, and with no lock held
/// that a function of the device's waits for, directly or through a thread of the library's, so
/// it may call it at once. It may run under these: a command queue's claim on its next message,
/// on the queue's service thread and inside `mmio_write_taking`; there, at a command buffer's
/// `CB_SUBMITTED` answered on the calling thread, the decoder's contexts' lock, the buffer's
/// context's table read, its queue's answer slot and the reset gate read; the device caches'
/// lock, with the download's answer slot, at a `SURFACE_DOWNLOAD` answered at once; a command
/// buffer's `CB_SUBMITTED` latch, wherever that is posted; and the presents' queue, at a present
/// answered at once with no window. No function of the device takes any of them, and
/// `mmio_write_taking` only tries the claim and the decoder's locks.
///
/// The cursor's three run on the process's display thread (`reims-vgpu.display`, the
/// `platform` module's), one at a time with every display callback of the process, in the order
/// the device took the guest's cursor commands and resets (`HostCursor`): never inside a call of
/// the host's, and the device never waits for them. The guest sees nothing of whether the host
/// takes them. Each names the display.
#[derive(Clone, Default)]
pub struct GraphicsCallbacks {
    /// Raises the device's interrupt. Without it the guest gets no interrupt.
    pub raise_interrupt: Option<GraphicsRaiseFn>,
    /// The guest set a display's cursor's image, `(display, glyph)`: its pixels as straight-alpha
    /// RGBA, which the guest gave premultiplied BGRA (`reims-vgpu-graphics`' `display`), and its
    /// hot spot.
    pub cursor_glyph: Option<CursorGlyphFn>,
    /// Whether a display's cursor shows changed, `(display, show)`, hidden until the first call: 1
    /// once the guest has an image while it shows its cursor, 0 once it has none or hides it.
    pub cursor_show: Option<CursorShowFn>,
    /// The guest moved a display's cursor, `(display)`: [`GraphicsDevice::cursor_position`] reads
    /// where.
    pub cursor_move: Option<CursorMoveFn>,
    /// Routes a command queue's plain doorbell into its bell, or drops the route. Without it every
    /// doorbell write comes through [`GraphicsDevice::mmio_write_taking`] or
    /// [`GraphicsDevice::doorbell_write`].
    pub route_doorbell: Option<GraphicsRouteDoorbellFn>,
    /// Maps a piece of the guest's Shared pool into the guest ([`PoolAddFn`]); needed with
    /// [`GraphicsConfig::pool`], on the pool's thread.
    pub pool_add: Option<PoolAddFn>,
    /// Unmaps a piece of the pool ([`PoolRemoveFn`]); needed with [`GraphicsConfig::pool`].
    pub pool_remove: Option<PoolRemoveFn>,
    /// Answers whether the guest wrote a display's scanout since its last ask
    /// ([`ScanoutWrittenFn`]). Without it, every refresh draws the scanout again while the window
    /// shows it, at most 60 times a second.
    pub scanout_written: Option<ScanoutWrittenFn>,
    /// Whether the guest sets its wall clock itself ([`GuestSetsClockFn`]). Without it the guest is
    /// told of every stop all the same.
    pub guest_sets_clock: Option<GuestSetsClockFn>,
    /// Holds the guest still for a moment ([`GuestHoldFn`]). Without it a write of the guest's to
    /// memory an app gives the GPU can be lost as it is given.
    pub guest_hold: Option<GuestHoldFn>,
}

/// A graphics device's config.
#[derive(Clone, Default)]
pub struct GraphicsConfig {
    /// Its callbacks.
    pub callbacks: GraphicsCallbacks,
    /// The display's window: its input callbacks and the mode it opens sized for; `None` is no
    /// window. The window keeps its size whatever this says (the module doc). Display 0's on a
    /// device of several displays.
    pub window: Option<WindowConfig>,
    /// How many displays the device has: 0 and 1 are one display, as a config made before the
    /// field has; 2 to `RGFX_DISPLAYS_MAX` (4) make a device of that many, which offers the
    /// guest `RGFX_FEATURE_MULTI_DISPLAY` and `RGFX_FEATURE_POINTER_OVER`. Any other count is
    /// [`Error::InvalidArgument`].
    pub display_count: u32,
    /// The windows of displays 1 to `display_count - 1`, given exactly where
    /// [`Self::window`] is: `display_count - 1` of them with it, none without it; otherwise
    /// [`Error::InvalidArgument`].
    pub display_windows: Vec<WindowConfig>,
    /// The guest's RAM, with the files behind it, through which the GPU uses an IOSurface's own
    /// pages in place (`RGFX_FEATURE_SURFACE_PAGES`, where the host's page is the guest's 4 KiB, or
    /// 16 KiB for a guest that takes `RGFX_FEATURE_PAGES_16K`); `None` keeps each surface's GPU
    /// view a copy of its pages in the region. On a GPU that shares the CPU's memory the device
    /// answers `recommendedMaxWorkingSetSize` from the RAM the map holds (`device_info`'s
    /// `lane_working_set`). The host memory the GPU's device holds for the guest beside the map
    /// is at most the RAM the map holds (`ApiPlatform::limit_host_memory`), and unbounded with
    /// none. The pages stay the guest's RAM, mapped, while the device lives and after it, as
    /// [`MemoryMap::push_with_file`] says: a host that discards guest RAM (a balloon,
    /// hot-unplug) gives none.
    pub memory_map: Option<MemoryMap>,
    /// The guest's architecture, which the device's answer of `isFramebufferReadSupported` follows
    /// (`device_info`'s `lane_flags`).
    pub guest_arch: GuestArch,
    /// Whether the guest's CPU is emulated, not the host's own: the device then sends the guest a
    /// fast mouse's motion in fewer, longer moves (`PointerLink::motion`).
    pub guest_cpu_emulated: bool,
    /// The guest physical addresses the host can give the guest's Shared pool, with no RAM
    /// under them, which the device fills with blocks as the pool grows (`crate::pool`); `None`
    /// is no pool. The device takes from their start as many as its GPU's memory heaps hold,
    /// every heap summed, at most the guest's RAM that [`Self::memory_map`] holds, the heaps alone
    /// without a map ([`PoolConfig::sized`]), at most all of them, and none where the GPU answers
    /// no heap: [`GraphicsDevice::pool_range`] answers the range it took, which the host keeps
    /// free for the device's life. Given, it needs [`GraphicsCallbacks::pool_add`] and
    /// `pool_remove`, a range [`PoolConfig::is_valid`] takes, and none of
    /// [`Self::memory_map`]'s ranges overlapping it: otherwise [`Error::InvalidArgument`].
    pub pool: Option<PoolConfig>,
    /// A fact of the host's, which the host finds by asking its hypervisor and from nothing else:
    /// the hypervisor takes no cacheable mapping of the GPU's own memory as guest memory (Linux's
    /// KVM on arm64 without stage-2 forced write-back). The pool's blocks are then memory of the
    /// process's own that the GPU imports (`ApiPlatform::host_memory_block_source`; on Linux
    /// `crate::pool::HostMemoryBlocks`), where they would be the GPU's (`PoolMemory`); the guest's
    /// Private blocks keep the GPU's memory. Nothing without [`Self::pool`].
    /// [`Error::InvalidArgument`] on a platform that makes no such blocks while its pool's blocks
    /// would be the GPU's; [`Error::HostResources`] where the GPU refuses the first, at the
    /// device's start.
    pub pool_host_memory: bool,
    /// The mode each display offers first where the device has no window ([`Self::window`]
    /// `None`), `(width, height)` in pixels, as a window's [`WindowConfig::mode`] is the mode it
    /// opens for: its width rounded down to a multiple of 16 and its height to even
    /// (`geometry::offered_mode`), at 60 Hz, sized to each display's scanout room on a device of
    /// several. `None` is 1920 × 1080, as a config made before the field has. Unread where the
    /// device has a window, whose size is its displays' mode.
    pub headless_mode: Option<(u16, u16)>,
    /// Each display's own first mode where the device has no window, in place of
    /// [`Self::headless_mode`] for every display: display `i`'s at `i`, each taken as
    /// `headless_mode` is (a 0 in either is 1920 × 1080). `None` is `headless_mode` for every
    /// display, as a config made before the field has. Unread where the device has a window;
    /// without one, [`Error::InvalidArgument`] where it holds another count of modes than the
    /// device has displays.
    pub headless_modes: Option<Vec<(u16, u16)>>,
    /// Which displays are plugged in at the start where the displays have a connected state,
    /// which the host changes while the device runs ([`GraphicsDevice::set_display_connected`]):
    /// display `i` where bit `i` is set. `None` is no connected state, as a config made before
    /// the field has: every display plugged in from the device's start to its end. With one, the
    /// device offers the guest `RGFX_FEATURE_EXT_DISPLAY_CONNECT`, and the scanouts of displays 1
    /// and up lie in BAR 5 ([`GraphicsDevice::scanouts`]); a window opens only for a display
    /// plugged in, display 0's at the start and the others' once the guest has taken the bit
    /// ([`GraphicsDevice::mmio_write`]). [`Error::InvalidArgument`] for a mask without bit 0
    /// (display 0 is always plugged in), with a bit at or past the count, on a device of fewer
    /// than two displays, or for an arm64 guest, whose processes count their displays once.
    pub connected_displays: Option<u32>,
    /// Whether the device is made to load a snapshot ([`GraphicsDevice::snapshot_load`]) before
    /// its guest runs. The load takes the guest's blocks again at the GPU addresses it holds, and
    /// a driver may have given one of them to anything the device took before. Such a device
    /// takes nothing of the GPU until the load has them all: display 0's window, and each
    /// display's on a device without a connected state, opens at the load, and a host's read of a
    /// display is black until then. A device made without it refuses a snapshot that has blocks.
    pub loads_snapshot: bool,
    /// The memory of the host's the region lies in, where the host cannot map the library's into
    /// the guest ([`RegionMemory`]). `None` is memory the library makes.
    /// [`Error::InvalidArgument`] for memory off a page boundary of the host's.
    pub region_memory: Option<RegionMemory>,
    /// For the tests: the refresh rate of each display where the device has no window, in
    /// thousandths of a hertz, in place of the headless modes' 60 Hz; `None` is 60 Hz. Each
    /// display's refresh thread paces its refreshes by it from its start.
    #[cfg(test)]
    pub(crate) headless_refresh_mhz: Option<u32>,
    /// For the tests: the host's side of VideoToolbox's paravirtual path, in place of the one
    /// over the platform's video, whose sessions the test opens itself.
    #[cfg(test)]
    pub(crate) vt: Option<Arc<paravirt::Host>>,
}

/// The first byte of the host's memory a graphics device's region lies in
/// ([`GraphicsConfig::region_memory`]), on a page boundary of the host's
/// ([`reims_vgpu_vulkan::core::memory::PAGE_SIZE`]): [`reims_vgpu_graphics::REGION_SIZE`] bytes
/// from it and, on a device with a connected state, the `RGFX_SCANOUTS_SPAN` bytes of the
/// scanouts' tail after them, all mapped readable and writable until the process exits, and
/// reached by nothing else of the process while the device lives. It is for a host whose
/// hypervisor maps no memory of a process's into the guest, but lets the process reach the memory
/// it backs BAR 2 with. The device zeroes them as it is made.
#[derive(Clone, Copy, Debug)]
pub struct RegionMemory(pub *mut u8);

// SAFETY: the address of memory nothing but the device reaches (the type's doc).
unsafe impl Send for RegionMemory {}
// SAFETY: as for `Send`.
unsafe impl Sync for RegionMemory {}

/// The architecture of the macOS guest a graphics device serves ([`GraphicsConfig::guest_arch`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GuestArch {
    /// An x86-64 guest, whose frameworks were written against Intel and AMD Macs' GPUs.
    #[default]
    X86_64,
    /// An arm64 guest, whose frameworks were written against Apple silicon's GPUs.
    Arm64,
}

/// The bytes of the host GPU's memory deferred blocks' device caches may hold, which
/// `DEFERRED_BUDGET_LO` and `_HI` read, of a device offering `features` on a GPU whose own memory's
/// budget is `own_memory` ([`GpuDevice::own_memory_budget`]): a quarter of it, as the wire gives
/// it (`RGFX_REG_DEFERRED_BUDGET_LO`), whether the GPU shares the CPU's memory or not; 0 without
/// `SURFACE_DEFERRED`.
fn deferred_budget(features: u64, own_memory: u64) -> u64 {
    if features & u64::from(RGFX_FEATURE_SURFACE_DEFERRED) == 0 {
        return 0;
    }
    own_memory / 4
}

/// The bytes every IOSurface device cache may hold together (`SurfaceCaches::set_cache_budget`),
/// of a GPU whose own memory's budget is `own_memory` ([`GpuDevice::own_memory_budget`], read
/// at the device's start, past the guest's RAM where QEMU preallocated it, and again while the VM
/// runs, `SurfaceCaches`'s "Within a budget"): half of it where the GPU shares the CPU's memory
/// (`unified`), two thirds of it where the GPU has memory of its own.
///
/// Where the GPU shares the CPU's memory the caches are host RAM beside the guest's pages. A
/// quarter, the deferred blocks' budget, held Safari's and a WebGL page's surfaces in place on a
/// Radeon 780M with an 8 GiB guest (1385 MiB, 454 blocks past it), and its WebGL frames fell from
/// 33.0 to 24.6 a second; with no bound, the caches held 1762 MiB at most (jobs 38033 and
/// 38034).
///
/// Where the GPU has memory of its own the caches are that memory, beside everything else the
/// platform places there for the guest. The budget trims only clean shapes no
/// texture references, never a dirty or plane one (`decode::surface_cache`, "Within a budget"): the
/// caches' buffers and their other shapes are a floor it does not go under. On a 4 GiB Radeon RX
/// 550 (RADV) with no budget, QEMU asked the card for more than it has in a browser's 3D page (by
/// 201-270 MiB) and in a video (by up to 1283 MiB, most of it the host's video decoder's), the
/// caches' buffers and referenced shapes holding 2912-3634 MiB at each such moment (jobs
/// 63976 and 64138). Two thirds of the card, about 2.7 GB, is under that, so there the
/// budget trims every shape it may; in those walks it would have trimmed elsewhere only where QEMU
/// asked within 415 MiB of the card's room, where half would have trimmed in a scroll that asked
/// 2.2 GB of it too. With it, a walk trimmed 193 MiB, and the 3D page still asked 169-203 MiB past
/// the card: its 462 MiB of unreferenced shapes were dirty or planes, which stay until a copy out
/// writes them back (job 64350).
fn cache_budget(own_memory: u64, unified: bool) -> u64 {
    if unified {
        own_memory / 2
    } else {
        own_memory / 3 * 2
    }
}

/// The mode a display offers before its window has a size, and without a window where the config
/// gives no headless mode: no screen shows it, so it has no scale.
const FALLBACK_MODE: Mode = Mode {
    width: 1920,
    height: 1080,
    refresh_mhz: 60_000,
    scale_120ths: 0,
};

/// The displays `config` makes ([`GraphicsConfig::display_count`]): 0 and 1 are one;
/// [`Error::InvalidArgument`] for a count past `RGFX_DISPLAYS_MAX`, display windows that are
/// not one for each display from 1 where display 0 has a window, and none where it has none, or,
/// without a window, headless modes that are not one for each display
/// ([`GraphicsConfig::headless_modes`]).
fn display_count(config: &GraphicsConfig) -> Result<usize, Error> {
    let count = config.display_count.max(1);
    if count > RGFX_DISPLAYS_MAX {
        return Err(Error::InvalidArgument);
    }
    let count = count as usize;
    let windows = if config.window.is_some() {
        count - 1
    } else {
        0
    };
    if config.display_windows.len() != windows {
        return Err(Error::InvalidArgument);
    }
    if config.window.is_none()
        && let Some(modes) = &config.headless_modes
        && modes.len() != count
    {
        return Err(Error::InvalidArgument);
    }
    if let Some(mask) = config.connected_displays
        && (count < 2
            || mask & 1 == 0
            || mask >> count != 0
            || config.guest_arch != GuestArch::X86_64)
    {
        return Err(Error::InvalidArgument);
    }
    Ok(count)
}

/// The pool `config` gives, with the host's side of it: `None` without one;
/// [`Error::InvalidArgument`] for a range [`PoolConfig::is_valid`] refuses, one a range of the
/// memory map overlaps, or one without both of the host's pool callbacks.
fn pool_host(config: &GraphicsConfig) -> Result<Option<(PoolConfig, PoolHost)>, Error> {
    let Some(range) = config.pool else {
        return Ok(None);
    };
    let (Some(add), Some(remove)) = (&config.callbacks.pool_add, &config.callbacks.pool_remove)
    else {
        return Err(Error::InvalidArgument);
    };
    let mut ram = (config.memory_map.iter()).flat_map(|m| m.ranges());
    if !range.is_valid() || ram.any(|r| range.overlaps(r.physical_address, r.physical_length)) {
        return Err(Error::InvalidArgument);
    }
    let host = PoolHost {
        add: Arc::clone(add),
        remove: Arc::clone(remove),
    };
    Ok(Some((range, host)))
}

/// The range the device's pool takes of `room`, the addresses the host can give it, on a GPU
/// whose memory heaps hold `heaps` bytes, every heap summed, for a guest of `guest_ram` bytes of
/// RAM where the host says ([`PoolConfig::sized`]: the heaps, at most the guest's RAM), with a
/// warning where the room holds less, and the range stops at the room's end; the device's start
/// line gives it with the room's size and its blocks' form ([`PoolMemory`]). `None`, and no pool,
/// where the GPU answers no heap, which the device's line of no pool says ([`no_pool`]).
fn pool_range(room: PoolConfig, heaps: u64, guest_ram: Option<u64>) -> Option<PoolConfig> {
    let range = room.sized(heaps, guest_ram)?;
    let want = guest_ram.map_or(heaps, |ram| heaps.min(ram));
    if range.physical_length < want {
        log::warn!(
            "pool: the guest's {} MiB of addresses at {:#x} hold less than the {} MiB the pool \
             may take: the pool's range stops there",
            room.physical_length >> 20,
            room.physical_address,
            want >> 20
        );
    }
    Some(range)
}

/// What the guest's Shared pool's blocks are: the device's start line names it
/// ([`pool_source`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolMemory {
    /// The platform's blocks, the GPU's own memory (`ApiPlatform::block_source`,
    /// metal2vulkan-runtime's), which the host maps into the guest.
    Gpu,
    /// Memory of the process's own that the GPU imports
    /// (`ApiPlatform::host_memory_block_source`), where the host's hypervisor takes no cacheable
    /// mapping of the GPU's own memory as guest memory ([`GraphicsConfig::pool_host_memory`]).
    ImportedHost,
}

impl std::fmt::Display for PoolMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PoolMemory::Gpu => "the GPU's own memory",
            PoolMemory::ImportedHost => {
                "host memory the GPU imports as dma-bufs, as the host's hypervisor maps no cached \
                 GPU memory into the guest"
            }
        })
    }
}

/// The source of the guest's Shared pool's blocks on `platform`'s `device`, and their form: the
/// platform's `blocks`, the GPU's own memory, unless the host says its hypervisor takes no
/// cacheable mapping of it (`gpu_memory_unmapped`, [`GraphicsConfig::pool_host_memory`]) or the
/// platform gives none (the testkit's), then host memory. Where the platform makes no blocks of
/// host memory (macOS, Windows), [`Error::InvalidArgument`]; where the GPU refuses its first
/// import, [`Error::HostResources`]: each with one line, and never the GPU's own memory, which the
/// host's hypervisor would refuse.
fn pool_source<P: ApiPlatform>(
    platform: &P,
    device: &P::Device,
    gpu_memory_unmapped: bool,
    blocks: Option<Arc<dyn crate::pool::BlockSource>>,
) -> Result<(Arc<dyn crate::pool::BlockSource>, PoolMemory), Error> {
    if let Some(blocks) = blocks.filter(|_| !gpu_memory_unmapped) {
        return Ok((blocks, PoolMemory::Gpu));
    }
    match platform.host_memory_block_source(device) {
        Some(Ok(source)) => Ok((source, PoolMemory::ImportedHost)),
        Some(Err(why)) => {
            log::warn!(
                "pool: the host's hypervisor maps no cached GPU memory into the guest, and the \
                 GPU refused host memory in its place ({why}): the device is refused"
            );
            Err(Error::HostResources)
        }
        None => {
            log::warn!(
                "pool: the host's hypervisor maps no cached GPU memory into the guest, and this \
                 platform makes no pool blocks of host memory: the device is refused"
            );
            Err(Error::InvalidArgument)
        }
    }
}

/// Why the device offers the guest no Shared pool, of a device whose host gave it addresses for
/// one (`given`, [`GraphicsConfig::pool`]) and whose GPU's memory heaps took a range of them
/// (`ranged`, [`pool_range`]); `None` where it offers one. The device writes it once, at its
/// start, at warn: without the pool it offers no `POOL`, and so no `SURFACE_CACHE_EVERY`
/// ([`cache_every`]). QEMU gives no addresses on a machine that is neither a PC machine (an x86
/// target whose PCI host answers `pci-hole64-end`) nor vmapple, on a vmapple machine whose room is
/// 0, and on a PC machine where no whole GiB of addresses lies from the end of the PCI host's
/// 64-bit window to the top quarter of the guest's physical addresses (under KVM and WHPX, to the
/// host's at most) (`reims_graphics_pool_room` and `reims_graphics_pool_room_machine` in
/// `hw/display/reims-graphics-pci.c`).
fn no_pool(given: bool, ranged: bool) -> Option<&'static str> {
    match (given, ranged) {
        (_, true) => None,
        (false, false) => Some("the host gave the device no guest addresses for one"),
        (true, false) => Some("the GPU answers no memory heap"),
    }
}

/// The reims-graphics device.
pub struct GraphicsDevice<P: ApiPlatform = DefaultPlatform> {
    /// The displays' windows, display `i`'s at index `i`: `None` for a display without one, and
    /// for one unplugged ([`GraphicsConfig::connected_displays`]). Each closes when its link
    /// drops: at its display's unplug, else before the device.
    windows: Mutex<Vec<Option<WindowLink>>>,
    /// What a plug or an unplug of a display opens or closes its window with.
    plugs: Plugs<P>,
    /// The device.
    device: reims_vgpu_graphics::Device,
    /// Each display's guest cursor as the host is told it, display `i`'s at index `i`.
    cursors: Vec<Arc<HostCursor>>,
    /// The Metal decoder and the device handle it drives, shared with the device's [`Host`],
    /// which feeds it the control ring's Metal messages; held here for the tests' look at it.
    #[cfg(any(test, feature = "testkit"))]
    control: Arc<GraphicsControl<P>>,
    /// What display 0's window shows, where there is one: the tests draw it.
    #[cfg(test)]
    shown: Option<Arc<Shown>>,
    /// The host's reads of what each display shows ([`GraphicsDevice::display_frame_at`]),
    /// display `i`'s at index `i`.
    reads: Vec<DisplayRead<P>>,
    /// The Metal decoder's state while it lives: once the device ended, what holds the GPU
    /// device until its threads, its objects and their GPU work let go ([`ENDING`]).
    ending: Weak<GraphicsControl<P>>,
    /// The guest's Shared pool, where the host reserved one.
    pool: Option<Pool>,
    /// The platform the decoder runs on.
    platform: PhantomData<fn() -> P>,
    /// What a device made to load a snapshot puts off until its load.
    awaits: Awaits<P>,
    /// What reads the host's battery for the guest, on the process's own platform.
    battery: Option<BatteryWatch>,
    /// The guest, which what writes its memory back as it found it holds meanwhile.
    _guest: reims_vgpu_vulkan::guest_hold::Guest,
    /// The threads that stand ready for what the guest asks, on the process's own platform.
    _ready: Option<standby::Ready>,
}

/// What a device made to load a snapshot ([`GraphicsConfig::loads_snapshot`]) puts off until the
/// load has taken the guest's blocks again, as it would take GPU memory before them.
struct Awaits<P: ApiPlatform> {
    /// Whether the device was made to load one.
    made_to: bool,
    /// Whether the load is still to take the blocks.
    blocks: AtomicBool,
    /// The host's video whose way with the device caches of two planes is still to be chosen
    /// ([`choose_video_caches`]), which asks the GPU for a cache's memory.
    video: Mutex<Option<Arc<dyn crate::GraphicsVideo<P>>>>,
}

/// How many graphics devices live in the process, of every platform: made and not dropped
/// ([`GraphicsDevice::let_go_of_gpu`]).
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// The decoder states of the graphics devices that ended, while one lives
/// ([`GraphicsDevice::let_go_of_gpu`]'s warning).
static ENDING: Mutex<Vec<Weak<dyn std::any::Any + Send + Sync>>> = Mutex::new(Vec::new());

/// How long the C API's release of the process's last graphics device waits for the device's
/// threads, objects and GPU work to let go of the GPU device ([`GraphicsDevice::let_go_of_gpu`]).
pub const LET_GO_BOUND: std::time::Duration = std::time::Duration::from_secs(5);

/// How long a snapshot's save or load, and a quiesce for one, waits for the GPU's work under way
/// before it is refused. A command buffer that waits for an event the guest signals never ends
/// while the VM is stopped.
pub(crate) const GPU_IDLE_WITHIN: std::time::Duration = std::time::Duration::from_secs(5);

/// How long a load waits for the platform to have Shared memory ready for the guest's first takes
/// ([`GpuDevice::wait_shared_ready`]). A make took up to 1.6 s on a Radeon 780M (measured, 12-28).
/// The VM's picture stands still for the wait, as it would for the make once the guest runs.
///
/// [`GpuDevice::wait_shared_ready`]: reims_vgpu_vulkan::core::platform::device::GpuDevice::wait_shared_ready
const SHARED_READY_WITHIN: std::time::Duration = std::time::Duration::from_secs(1);

/// How long a snapshot's save, and a quiesce for one, waits for the pipelines being compiled before
/// it is refused. A cold compile can take a minute, and the VM's picture stands still meanwhile.
const COMPILES_WITHIN: std::time::Duration = std::time::Duration::from_secs(10);

/// How long a save waits for the VideoToolbox sessions, those the guest closed among them, to end
/// the message each has in hand ([`GraphicsDevice::videos_stand`]): a decode or an encode of one
/// picture.
const VIDEOS_STAND_WITHIN: std::time::Duration = std::time::Duration::from_secs(5);
/// The shortest such wait that is logged.
const VIDEOS_STAND_SAID: std::time::Duration = std::time::Duration::from_millis(100);

/// How long a save waits, once the GPU's work has ended, for what the device still owes the guest
/// ([`GraphicsDevice::answers_given`]): the work of the threads that give it, and no more.
const ANSWERS_WITHIN: std::time::Duration = std::time::Duration::from_secs(1);

/// How long the device's reset waits for the decoder's locks its settle takes and for the queue
/// walks begun before it, which commit their work as they end, from its start; and for the
/// guest's work committed to the GPU before it with none of that work completing
/// (`GraphicsControl::settle_for_reset`): while the work completes, one command buffer within
/// this of the one before, it waits on, at most [`RESET_SETTLE_MOST`] in all. A GPU that
/// completes none of that work this long is one no driver recovered: the drivers end hung work
/// within it as a lost device, whose command buffers the platform then completes, failed.
/// amdgpu's job timeout defaults to 2 s (`lockup_timeout`, read with `modinfo` on Linux 7.3.3,
/// 2026-12-02). i915's last resort, its heartbeat's reset of the engine, comes at most 25 s after
/// work hangs: a pulse at the next 2.5 s tick, raised one level a tick to the highest three ticks
/// later, then twice the engine's 7.5 s preempt timeout (`intel_engine_heartbeat.c`, read from
/// code; its defaults, docs/qemu.md, "a reset of QEMU's context"). One command buffer that runs
/// longer on a driver that never ends it is a stuck GPU to the reset (docs/known-issues.md).
pub(crate) const RESET_SETTLE_BOUND: std::time::Duration = std::time::Duration::from_secs(30);

/// The most the device's reset waits for the guest's work committed to the GPU before it, while
/// that work completes ([`RESET_SETTLE_BOUND`]): the longest a pipeline compile's helper process
/// runs, its time cap (`reims-vgpu-vulkan`'s `os::compile_helper`).
pub(crate) const RESET_SETTLE_MOST: std::time::Duration =
    reims_vgpu_vulkan::os::COMPILE_HELPER_TIME_MOST;

/// What the process says as it ends at a reset of the device whose GPU is lost
/// ([`GraphicsDevice::reset`]), which reims-ctl shows after `stopped:`.
const LOST_AT_RESET: &str = "the host's GPU stopped before macOS restarted, and the VM can't draw \
                             with it any more: start the VM again";

/// How long an import of pages waits for the command buffers that may write them at a time, between
/// its reads of the platform's clock ([`GraphicsControl::hold_importers`]).
const IMPORT_WAIT_SLICE: std::time::Duration = std::time::Duration::from_millis(10);

/// How long the device's reset waits for VideoToolbox's paravirtual sessions at a time, between
/// its reads of the platform's clock ([`GraphicsControl::sessions_ended`]).
const RESET_SESSIONS_POLL: std::time::Duration = std::time::Duration::from_millis(10);

/// What the tests' reset reads as the VideoToolbox sessions left
/// ([`GraphicsControl::sessions_ended`]).
#[cfg(test)]
type SessionsLeft = Arc<dyn Fn(std::time::Duration) -> usize + Send + Sync>;

/// How long the device's reset waits for the GPU work committed before it before it writes
/// [`RESET_WAITING`]'s line, once: the guest is held meanwhile, as QEMU holds its lock around the
/// reset.
pub(crate) const RESET_NOTICE: std::time::Duration = std::time::Duration::from_secs(2);

/// How the line starts that the device's reset still waits for the GPU work committed before it,
/// [`RESET_NOTICE`] on (docs/api.md, "The reset's lines"), written on stderr whatever
/// `REIMS_VGPU_LOG` says.
pub const RESET_WAITING: &str = "reims-vgpu: reset waiting: ";

/// How the line starts that the device's reset, having said [`RESET_WAITING`]'s line, waited out
/// that work (docs/api.md, "The reset's lines").
pub const RESET_WAITED: &str = "reims-vgpu: reset waited: ";

impl<P: ApiPlatform> std::fmt::Debug for GraphicsDevice<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphicsDevice")
            .field("device", &self.device)
            .field("windows", &self.windows.lock().iter().flatten().count())
            .finish()
    }
}

impl GraphicsDevice<DefaultPlatform> {
    /// A device on the process's platform.
    pub fn new(config: GraphicsConfig) -> Result<GraphicsDevice, Error> {
        GraphicsDevice::with_platform(DefaultPlatform::process(), config)
    }
}

/// The start of the counts' thread ([`start_counts_thread`]), once a process.
static COUNTS_THREAD: std::sync::Once = std::sync::Once::new();

/// Starts the thread that looks every [`reims_vgpu_vulkan::answer::COUNTS_REWRITE`] whether to
/// write the process's counts lines again (`answer::write_changed_counts`), so that a
/// host killed or crashed, which writes nothing at its end, leaves in its log every kind counted
/// until then (docs/api.md, "The degradation counts"). The process's first graphics device on its
/// own platform starts it, whichever constructor made it ([`GraphicsDevice::with_platform`],
/// [`ApiPlatform::is_process`]), and it runs as long as the process, as the counts are the
/// process's: each look is an entry ([`entry::run`]), so once the process's exit began the thread
/// parks for good at its next one. A device on a test's platform starts none. Where the host
/// refuses the thread, the counts are written at the devices' resets and the process's exit alone,
/// and a warning says so. At each look it writes the line of each window's frames that were much
/// later than the guest draws, too, where there were any ([`late_frames::look`]), and the line of
/// the pipelines the guest's dispatches waited for (`rt_platform::variant_waits`).
fn start_counts_thread() {
    COUNTS_THREAD.call_once(|| {
        #[expect(
            clippy::disallowed_types,
            reason = "no driver runs on it: it writes the counts' lines"
        )]
        let made = std::thread::Builder::new()
            .name("reims-vgpu.counts".into())
            .spawn(rewrite_counts);
        if let Err(e) = made {
            log::warn!("no thread to write the counts again as they change: {e}");
        }
    });
}

/// The counts' thread ([`start_counts_thread`]). Between its looks it says in the log the answers
/// the guest has waited for since long ([`open_wait::owed`]): it wakes for that at most once each 2 s,
/// and only while such answers are owed.
fn rewrite_counts() {
    let mut looks = 0;
    loop {
        let next = open_wait::after(reims_vgpu_vulkan::answer::COUNTS_REWRITE);
        while open_wait::sleep_owed(next) {
            entry::run(open_wait::say_owed);
        }
        entry::run(|| {
            reims_vgpu_vulkan::answer::write_changed_counts(&mut looks);
            late_frames::look();
            reims_vgpu_vulkan::rt_platform::variant_waits::look();
        });
    }
}

/// Whether `device` takes a page of the guest's RAM or of the device's `region` by its address
/// ([`ApiPlatform::takes_pointer`]): the first of each range of `map`, as a range may have a file
/// behind it and another none, and the region's first.
fn takes_pointers<P: ApiPlatform>(
    platform: &Arc<P>,
    device: &P::Device,
    map: Option<&MemoryMap>,
    region: &Arc<Region>,
) -> bool {
    let ram = map.into_iter().flat_map(MemoryMap::ranges);
    let starts = ram.filter(|range| range.physical_length != 0);
    let mut firsts =
        (starts.map(|range| range.host_address)).chain([HostPtr::from_ptr(region.base())]);
    firsts.any(|at| {
        let region = Arc::clone(region);
        // SAFETY: a range's memory stays mapped, readable and writable, for as long as the
        // platform's imports of it may live (`MemoryMap::push_with_file`), and the region's until
        // the clone drops with the closure.
        unsafe { platform.takes_pointer(device, at, Box::new(move || drop(region))) }
    })
}

impl<P: ApiPlatform> GraphicsDevice<P> {
    /// A device whose window draws on `platform`. [`Error::HostResources`] where the host
    /// refuses the region's memory, a pipe or a thread, or has no GPU device the platform can use
    /// (none, or one its driver refused).
    pub fn with_platform(platform: Arc<P>, config: GraphicsConfig) -> Result<Self, Error> {
        entry::run(|| {
            // Before the GPU's driver is loaded.
            let ready = P::is_process(&platform).then(standby::keep_ready);
            let count = display_count(&config)?;
            let pool_host = pool_host(&config)?;
            let pool_host_memory = config.pool_host_memory;
            let guest_cpu_emulated = config.guest_cpu_emulated;
            let size = usize::try_from(reims_vgpu_graphics::REGION_SIZE)
                .map_err(|_| Error::HostResources)?;
            // A device with a connected state has the scanouts' tail past BAR 2: BAR 5.
            let tail = match config.connected_displays {
                Some(_) => usize::try_from(RGFX_SCANOUTS_SPAN).map_err(|_| Error::HostResources)?,
                None => 0,
            };
            let region = match config.region_memory {
                Some(RegionMemory(base)) => {
                    let page = reims_vgpu_vulkan::core::memory::PAGE_SIZE;
                    if base.is_null() || base.addr().to_u64() % page != 0 {
                        return Err(Error::InvalidArgument);
                    }
                    // SAFETY: the host's contract (`RegionMemory`): `size + tail` bytes from the
                    // page-aligned `base`, mapped readable and writable until the process exits
                    // and reached by nothing else of it; `Region::over_with_tail` takes zeros.
                    unsafe {
                        std::ptr::write_bytes(base, 0, size + tail);
                        Region::over_with_tail(base, size, tail, Box::new(()))
                    }
                }
                None => {
                    (platform.graphics_region(size, tail)).or_else(|| Region::with_tail(size, tail))
                }
            }
            .ok_or(Error::HostResources)?;
            let region = Arc::new(region);
            // The guest's RAM, as much of it as the host maps: the working set a GPU that shares
            // the CPU's memory answers follows it (`device_info`'s `lane_working_set`), it bounds
            // the pool's range, whose blocks are the host's RAM, and it bounds the host memory
            // the GPU's device holds for the guest beside it (`ApiPlatform::limit_host_memory`).
            let guest_ram = (config.memory_map.as_ref())
                .map(|map| map.ranges().iter().map(|r| r.physical_length).sum::<u64>())
                .filter(|&bytes| bytes > 0);
            // Before the device is made, which takes the limit as it is made.
            platform.limit_host_memory(guest_ram);
            // The device the decoder drives, and its caps blob, which the guest bundle reads
            // before it makes any queue. A host with no GPU device cannot run the lane.
            let gpu_device = platform.metal_device(None).ok_or(Error::HostResources)?;
            if P::is_process(&platform) {
                platform.keep_code_in_memory(&gpu_device);
            }
            // Before the first import of the guest's memory.
            let guest = reims_vgpu_vulkan::guest_hold::guest(config.callbacks.guest_hold.clone());
            // Before anything else of this device makes a queue or a texture on it.
            reserve_guest_texture_ids(platform.as_ref(), &gpu_device, !config.loads_snapshot);
            let clock = Arc::clone(&platform);
            let pool = CompilePool::new(Box::new(move || clock.clock().now_mono()));
            let identity = gpu_device.identity_caps();
            // The GPU's memory heaps, summed, which size the guest's Shared pool's range below,
            // at most the guest's RAM.
            let memory_heaps = gpu_device.memory_heaps_total();
            // The source of the guest's pool's blocks and of its contexts' Private blocks: the
            // platform's where it gives blocks (metal2vulkan-runtime's), else its host memory for
            // the pool and the host's picks of Private addresses.
            let block_source = platform.block_source(&gpu_device);
            // The guest's Shared pool, its blocks the source's. Its range is what the GPU's
            // memory heaps hold, at most the guest's RAM, of the addresses the host can give.
            let shared_pool = match pool_host {
                Some((room, host)) => match pool_range(room, memory_heaps, guest_ram) {
                    Some(range) => {
                        let clock = Arc::clone(&platform);
                        let now = Box::new(move || clock.clock().now_mono());
                        let (source, form) = pool_source(
                            platform.as_ref(),
                            &gpu_device,
                            pool_host_memory,
                            block_source.clone(),
                        )?;
                        let ram = match guest_ram {
                            Some(ram) => format!("at most the guest's {} MiB of RAM", ram >> 20),
                            None => "the host saying nothing of the guest's RAM".to_owned(),
                        };
                        log::info!(
                            "pool: {} MiB of guest addresses at {:#x}, of {} MiB the host can \
                             give, for the GPU's {} MiB of memory heaps, {ram}; its blocks are \
                             {form}",
                            range.physical_length >> 20,
                            range.physical_address,
                            room.physical_length >> 20,
                            memory_heaps >> 20
                        );
                        Some(Pool::new(range, guest_ram, host, now, source)?)
                    }
                    None => None,
                },
                None => None,
            };
            // The guest's processes take blocks of it for their buffers' slabs (`POOL`). An
            // arm64 guest's processes use the blocks write-back, as an x86-64 guest's do: arm64
            // boots under TCG and HVF ran on them with no fault (docs/graphics-kext/design.md,
            // "The Shared pool"), and on Windows `vmapple` TCG maps each pool block through
            // `memory_region_init_ram_device_ptr` and `memory_region_add_subregion` as Linux TCG
            // does (`reims_graphics_pool_add` in `hw/display/reims-graphics-pci.c`).
            let pool_ledger = shared_pool.as_ref().map(Pool::ledger);
            // The one line of a device with no pool, whatever kept it from one.
            if let Some(why) = no_pool(config.pool.is_some(), shared_pool.is_some()) {
                log::warn!(
                    "pool: the guest has no Shared pool: {why}; the device offers no POOL \
                     or SURFACE_CACHE_EVERY"
                );
            }
            // `Managed` resources are one copy where the platform answers that the GPU shares the
            // CPU's memory, else two, which hold Metal's contract on any GPU: the guest's device
            // answers `hasUnifiedMemory` alike, from the blob.
            let unified_memory = identity.flags.has_unified_memory.unwrap_or(false);
            let meshes = device_info::makes_mesh_pipelines(&identity);
            let makes_rate_maps = device_info::makes_rate_maps(&identity);
            let mut info = device_info(&gpu_device.caps(), identity, config.guest_arch, guest_ram);
            let mut decoder = GraphicsDecoder::new(Arc::clone(&platform), Arc::clone(&region));
            // The device walks the decoder's tables at its loss, placing the driver's fault
            // among their live objects (`fault_walk`).
            fault_walk::watch::<P>(&gpu_device, decoder.table_walk());
            decoder.set_unified_memory(unified_memory);
            // An x86-64 guest's Mac makes no Shared heap: the decoder refuses one unmade.
            if !device_info::makes_shared_heaps(config.guest_arch) {
                decoder.set_refuses_shared_heaps();
            }
            if let Some(ledger) = &pool_ledger {
                decoder.set_pool(ledger.clone());
            }
            // The guest's `maxBufferLength`, past which the decoder refuses a buffer over a
            // process's own pages, whose length the guest writes.
            decoder.set_max_buffer_length(info.sizes[RGFX_DEVICE_INFO_MAX_BUFFER_LENGTH]);
            // The platform's lease on the guest's RAM, held by the views of the surfaces' pages
            // made through the map and by the deallocators of the platform's imports of its
            // bytes, so it outlives the last of them.
            if let Some(map) = &config.memory_map {
                let lease: GuestMemoryLease = Arc::from(platform.guest_memory(map));
                let memory = CoreMemoryMap::new(Arc::clone(&platform), &map.to_core())
                    .ok_or(Error::InvalidArgument)?;
                decoder.set_guest_memory(memory, lease);
                if !decoder.surface_pages_available() {
                    log::warn!(
                        "the host's memory pages are {} KiB: the guest's surfaces and buffers are \
                         copied, not used in place, which is slower (a kernel of 4 or 16 KiB \
                         pages uses them in place)",
                        platform.vm().page_size() >> 10
                    );
                }
                // The views' cache lets go of the views no block took for a while on a timer of
                // its own, as the guest may make no new view (`decode::surface_pages`, "The
                // cache", Age).
                decoder.start_views_age();
            }
            // What each feature lets the guest ask is its constant's doc; the reasons here are of
            // those a host does not always offer.
            let when = |offered: bool, bits: u64| if offered { bits } else { 0 };
            let view_imports = platform.view_imports();
            // The guest writes a stretch of the region while it is imported, and no block of it that
            // it was just given (`decode::region_stretch`).
            let region_unit =
                (view_imports.as_ref()).map(|_| decode::Unit::of(platform.imports_write_pages()));
            let in_place = u64::from(RGFX_FEATURE_SURFACE_PAGES)
                | u64::from(RGFX_FEATURE_PAGES_BUFFERS)
                | RGFX_FEATURE_ICB_SLOTS_IN_PAGES
                | RGFX_FEATURE_READ_ONLY_PAGES
                | RGFX_FEATURE_UNCHANGING_PAGES
                // On a platform that imports a pages block's view as a block it knows, a block's
                // `SURFACE_PAGES` is answered before the view and its import are made, so the
                // guest's call waits for neither (`start_surface_pages`). Not where an import may
                // write bytes of its pages back as it found them
                // (`ApiPlatform::imports_write_pages`): the process may write the memory it gave
                // `newBufferWithBytesNoCopy:` once the call returns, so the call waits.
                | when(
                    view_imports.is_some() && !platform.imports_write_pages(),
                    u64::from(RGFX_FEATURE_IMPORT_ADDRESSES_LATER),
                );
            let features = u64::from(RGFX_FEATURE_CB_SUBMITTED)
                | u64::from(RGFX_FEATURE_QUIET_SCHEDULED)
                | u64::from(RGFX_FEATURE_SURFACE_ORDER)
                | u64::from(RGFX_FEATURE_COMMIT_ORDER)
                | u64::from(RGFX_FEATURE_QUEUE_BARRIER)
                | u64::from(RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS)
                | u64::from(RGFX_FEATURE_UNSHARED_QUEUES)
                | u64::from(RGFX_FEATURE_SUBMIT_ROOM)
                | u64::from(RGFX_FEATURE_ICB_SLOTS)
                | u64::from(RGFX_FEATURE_HOST_TIME)
                | u64::from(RGFX_FEATURE_MANAGED_TEXTURE_SLABS)
                | u64::from(RGFX_FEATURE_MANAGED_BUFFER_SLABS)
                | u64::from(RGFX_FEATURE_SMALL_ID_CHUNKS)
                | u64::from(RGFX_FEATURE_DISPLAY_COLOR)
                | u64::from(RGFX_FEATURE_SHARED_EVENT_NAMES)
                | RGFX_FEATURE_SCHEDULED_ASK
                | RGFX_FEATURE_DISPLAY_SCALE
                | RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA
                | RGFX_FEATURE_DISPLAY_POWER
                // Of the layer counts the device info answers: rt makes none.
                | when(makes_rate_maps, RGFX_FEATURE_RATE_MAPS)
                | RGFX_FEATURE_FUNCTION_POINTERS
                | RGFX_FEATURE_DYNAMIC_LIBRARIES
                | RGFX_FEATURE_PIPELINE_KEYS
                | RGFX_FEATURE_GUEST_TIMES
                | RGFX_FEATURE_UPLOADS_WRITTEN
                | RGFX_FEATURE_CURSOR_COLOR
                | RGFX_FEATURE_BUFFER_ESCAPED
                | RGFX_FEATURE_SURFACE_REFILL
                // A host that routes queues' doorbells takes the doorbell of a buffer that asks
                // for its `CB_SUBMITTED` apart from the rest, so it may take the rest where it
                // runs nothing of the device's.
                | when(offers_doorbell_asks(&config.callbacks), RGFX_FEATURE_DOORBELL_ASKS)
                | RGFX_FEATURE_DOORBELL_PAGES
                | when(
                    gpu_device.makes_opencl_mode_pipelines(),
                    u64::from(RGFX_FEATURE_OPENCL_MODE),
                )
                // The private render state is what Apple's OpenGL renderer sets.
                | when(
                    gpu_device.takes_private_render_state(),
                    u64::from(RGFX_FEATURE_PRIVATE_RENDER_STATE),
                )
                | when(meshes, u64::from(RGFX_FEATURE_MESH_PIPELINES))
                // A `Managed` buffer at its CPU copy's address ([`managed_at_copy`]).
                | managed_at_copy(
                    unified_memory,
                    P::PINS_IN_BLOCKS,
                    pool_ledger.is_some(),
                    region_unit,
                )
                | when(
                    pool_ledger.is_some(),
                    RGFX_FEATURE_POOL | RGFX_FEATURE_POOL_ADDRESSES,
                )
                // The contexts' Private blocks, ranges of addresses the host picks, which need
                // no memory: on every host and for every guest.
                | RGFX_FEATURE_PRIVATE_BLOCKS
                // The pages blocks' views' addresses, the host's picks too
                // (`decode::surface_pages`, "Addresses the host gives").
                | RGFX_FEATURE_IMPORT_ADDRESSES
                // A window's pointer drives the guest's own mouse while a game hides
                // the cursor ([`crate::window`]); a device with no window has no pointer to.
                | when(config.window.is_some(), RGFX_FEATURE_POINTER_MOTION);
            // Every host that maps the surfaces' pages keeps a device cache of each surface the
            // kext caches, and keeps fresh surfaces in them alone where the kext defers their
            // pages, the few a process wrote without a lock carried in. A GPU that shares the
            // CPU's memory does so too, as a Mac on an Intel GPU keeps its own copy of each
            // surface the GPU uses and copies it into the pages at a CPU lock after a GPU write
            // (**measured** on a MacBook Pro's UHD 630, docs/graphics-kext/design.md, Decided
            // 14): its textures over the surfaces the GPU draws and the CPU never locks (the
            // compositor's) lie in its own memory rather than over the guest's pages. Where the
            // pool is offered, the guest is told that every
            // surface's GPU form is its device cache (`SURFACE_CACHE_EVERY`, [`cache_every`]).
            let pages_features = if decoder.surface_pages_available() {
                in_place
                    | u64::from(RGFX_FEATURE_SURFACE_CACHE)
                    | u64::from(RGFX_FEATURE_SURFACE_DEFERRED)
                    | RGFX_FEATURE_SURFACE_DEFERRED_CARRY
                    | cache_every(pool_ledger.is_some())
            } else {
                0
            };
            // A device of one memory may make an image in place over the guest's pages it imports by
            // their address by copying the bytes out and back, so it offers the hold that orders a
            // guest's CPU writes around such a make (`decode::surface_cache`'s `shapes`, "The
            // hold"). One whose driver takes neither the guest's RAM nor the region by address
            // copies nothing, and does not.
            let offers_hold = unified_memory
                && decoder.surface_pages_available()
                && takes_pointers(&platform, &gpu_device, config.memory_map.as_ref(), &region);
            // A host of 16 KiB pages offers the guest RAM's features only to a guest that takes
            // `PAGES_16K`, whose runs are whole 16 KiB pages: the device reads them in
            // `FEATURES_LO` and `_HI` once it is taken, and every other guest reads the features
            // without them, as from a host with no guest RAM
            // (`device::Host::features_with_16k_pages`).
            let (features, features_16k) =
                if pages_features != 0 && decoder.surface_pages_need_16k() {
                    (features | RGFX_FEATURE_PAGES_16K, pages_features)
                } else {
                    (features | pages_features, 0)
                };
            // The decoder carries out each feature the device may offer; the device's registers
            // read the budget only where it offers the deferred blocks.
            let offerable = features | features_16k;
            let own_memory = gpu_device.own_memory_budget();
            let deferred_budget = deferred_budget(offerable, own_memory);
            decoder.set_deferred_budget(deferred_budget);
            // A platform that keeps pins only in its known blocks has the decoder count the
            // others by kind (`decode::unkept`).
            if P::PINS_IN_BLOCKS {
                decoder.set_pins_in_blocks();
            }
            // One that knows a pages block's view's import as a block answers the view's address
            // with the import's (`decode::surface_pages`, "Addresses the host gives").
            if let (Some(imports), Some(unit)) = (view_imports, region_unit) {
                decoder.set_region_imports(Arc::clone(&imports), unit);
                decoder.set_view_imports(imports);
            }
            if let Some(run_imports) = platform.view_run_imports() {
                decoder.set_view_run_imports(run_imports);
            }
            // The host's copies of a program's read-only pages leave it memory of its own, and the
            // GPU's device some of what it may hold there.
            let host = reims_vgpu_vulkan::os::host_memory();
            decoder.set_copy_room(
                copy_room::CopyRoom::new(
                    Arc::new(reims_vgpu_vulkan::os::free_memory),
                    Arc::new(reims_vgpu_vulkan::os::free_memory_beside_guest),
                    reims_vgpu_vulkan::os::kept_for_host(host),
                ),
                P::memory_room,
            );
            // Each texture over a device cache is a view of its shape's image, the platform's
            // (`ApiPlatform::shape_image`, `decode::surface_shapes`).
            let in_place = Arc::clone(&platform);
            let images = Arc::clone(&platform);
            decoder.set_surface_shapes(
                Arc::new(
                    move |device: &P::Device, desc: &TextureDesc, placed: bool| match placed {
                        true => images.placed_shape_image(device, desc),
                        false => images.shape_image(device, desc),
                    },
                ),
                P::PLACED_SHAPE_IMAGES,
            );
            // A platform whose device makes a shape's image in place over its surface's pages
            // has each new shape ask for one first (`ApiPlatform::shapes_in_place`,
            // `decode::surface_cache::shapes`, "In place").
            if in_place.shapes_in_place(&gpu_device) {
                let memory = in_place.pages_memory_kind(&gpu_device);
                let (platform, asked) = (Arc::clone(&in_place), in_place);
                decoder.set_surface_in_place(
                    Arc::new(
                        move |device: &P::Device,
                              over: &P::Buffer,
                              desc: &TextureDesc,
                              rows: (u64, u64),
                              fence: &mut dyn RestoreFence| {
                            platform.shape_image_in_place(device, over, desc, rows, fence)
                        },
                    ),
                    memory,
                );
                // Each asks before it imports the pages (`ApiPlatform::shape_image_refused`).
                decoder.set_surface_refused_ahead(Arc::new(
                    move |device: &P::Device, length: u64, desc: &TextureDesc, rows: (u64, u64)| {
                        asked.shape_image_refused(device, length, desc, rows)
                    },
                ));
            }
            // Their age rule runs on a timer too, so the shapes no texture references go
            // while the guest uses no surface (`decode::surface_cache::shapes`, "The bound").
            decoder.start_shape_age_timer();
            // The reset gate ([`GraphicsControl::reset_gate`]), which the makes ahead of the
            // video caches' surfaces and of large surfaces' images hold shared too.
            let reset_gate: Arc<RwLock<()>> = Arc::default();
            decoder.make_staging_pieces_ahead();
            decoder.make_surface_images_ahead(Arc::clone(&reset_gate));
            // Every device cache fits one budget together, on any GPU (`decode::surface_cache`,
            // "Within a budget"): where the GPU shares the CPU's memory they are host RAM beside
            // the guest's pages, so the copies stay bounded on a small host; where it has memory
            // of its own they are that memory, beside what the platform places there for the
            // guest, so the caches leave it room.
            let cache_budget = cache_budget(own_memory, unified_memory);
            decoder.set_cache_budget(cache_budget);
            // What is free of that memory changes while the VM runs, as a game beside it ends, and
            // the caches' budget follows it.
            let device = gpu_device.clone_ref();
            decoder.follow_cache_budget(move || {
                self::cache_budget(device.own_memory_budget(), unified_memory)
            });
            if deferred_budget != 0 {
                log::info!(
                    "IOSurface device caches: {} MiB at most, of the {} MiB of memory the GPU {}",
                    cache_budget >> 20,
                    own_memory >> 20,
                    if unified_memory {
                        "shares with the CPU"
                    } else {
                        "has of its own"
                    }
                );
            }
            if offerable & RGFX_FEATURE_SURFACE_DEFERRED_CARRY != 0 {
                decoder.set_deferred_carries();
            }
            // The processes read the features from the device info, as no register is theirs:
            // those every guest reads, written before any takes `PAGES_16K`.
            info.features_lo = u8::try_from(features & 0xff).unwrap_or_default();
            // A host that offers the surfaces' pages has the guest align their rows as its GPU's
            // linear images take them in place, on any GPU: a texture over a surface lies over its
            // pages, or over a device cache in the pages' layout, and the GPU's own linear image
            // holds it there only at the GPU's pitch (on RADV exactly `round_up(row, 256)`). One
            // that offers its pages only once a guest takes `PAGES_16K` leaves the guest's rows as
            // they were, as the device info is written before it does.
            if decoder.surface_pages_available() && features_16k == 0 {
                info.linear_row_alignment =
                    u32::try_from(gpu_device.linear_row_alignment()).unwrap_or_default();
            }
            // Whether the host's GPU is an integrated one. Nothing in the guest reads it: the
            // bundle's `rgfxMetalNameOf` gives every type the same prefix.
            info.integrated = u8::from(gpu_device.is_integrated());
            region.write(RGFX_DEVICE_INFO_OFFSET, info.as_bytes());
            // The host's hardware video, whose codecs the video caps after the device info list
            // for the guest's video driver, and whose decoders and encoders VideoToolbox's
            // paravirtual path lists, as `vt_lists` keeps them for the guest's architecture.
            let mut vt = paravirt::Host::default();
            let mut awaited_video = None;
            let mut encodes_h264 = false;
            // The video is told as the guest's displays sleep and wake.
            let sleeps = Arc::new(Sleeps::new(count));
            let video_runtime = crate::video::runtime::PlatformRuntime::of(&platform);
            if let Some(video) = platform.graphics_video(&gpu_device, video_runtime) {
                let caps = video_caps(&*video);
                debug_assert!(caps.codec_count as usize <= RGFX_VIDEO_CAPS_CODECS);
                encodes_h264 = encodes_ordinary_h264(&caps);
                let told = Arc::downgrade(&video);
                sleeps.tell(Box::new(move |asleep| {
                    if let Some(video) = told.upgrade() {
                        video.displays_asleep(asleep);
                    }
                }));
                video.gives_back_memory(decoder.gives_back_memory());
                region.write(RGFX_VIDEO_CAPS_OFFSET, caps.as_bytes());
                // A codec the video finds later: the thread that found it adds its entry, or takes
                // it out where the video finds the codec gone.
                let into = Arc::downgrade(&region);
                // The one codec an arm finds later is an H.264 encoder.
                encodes_h264 |= video.on_later_codec(Box::new(move |found| {
                    if let Some(region) = into.upgrade() {
                        set_later_codec(&region, caps, found);
                    }
                }));
                let from = Arc::downgrade(&region);
                video.on_encodes_refused(Box::new(move || {
                    if let Some(region) = from.upgrade() {
                        drop_encodes(&region, &caps);
                    }
                }));
                // VideoToolbox's decoders are listed where the arm lands their pictures in the
                // surfaces the guest lends: each session decodes on the arm.
                // Its encoders, where the arm encodes the source frames the guest lends.
                if video.guest_decodes() {
                    let runtime = crate::video::runtime::PlatformRuntime::of(&platform);
                    let backend = vt::VtBackend::new(
                        Arc::clone(&video),
                        decoder.lent_views(),
                        gpu_device.clone_ref(),
                        Arc::clone(&runtime),
                    );
                    let mut decoders =
                        (video.guest_decoder_list()).unwrap_or_else(|| vt_decoders(&caps));
                    decoders.extend(video.guest_av1().map(|_| av1::vt_decoder()));
                    let (decoders, encoders) =
                        vt_lists(config.guest_arch, decoders, video.guest_encoders());
                    vt = paravirt::Host::with_backend(decoders, Arc::new(backend), runtime);
                    if !encoders.is_empty() {
                        let backend = vt::VtEncoderBackend::new(
                            Arc::clone(&video),
                            decoder.lent_views(),
                            gpu_device.clone_ref(),
                        );
                        vt = vt.with_encoders(
                            encoders,
                            Arc::new(backend),
                            crate::video::runtime::PlatformRuntime::of(&platform),
                        );
                    }
                }
                if config.loads_snapshot {
                    awaited_video = Some(Arc::clone(&video));
                } else {
                    choose_video_caches(&decoder, &*video, &reset_gate);
                }
                decoder.set_video(video);
            }
            // No guest reads the device info before this returns.
            if config.guest_arch == GuestArch::X86_64 && !encodes_h264 {
                device_info::place_built_in(&mut info);
                region.write(RGFX_DEVICE_INFO_OFFSET, info.as_bytes());
            }
            let vt = Arc::new(vt);
            #[cfg(test)]
            let vt = config.vt.clone().unwrap_or(vt);
            // Each display's presented surface, display `i`'s at index `i`.
            let presented: Vec<Arc<Presented<P>>> = (0..count)
                .map(|display| {
                    let clock = Arc::clone(&platform);
                    let now = Box::new(move || clock.clock().now_mono());
                    Arc::new(Presented::new(now, display))
                })
                .collect();
            // No surface's image moves under a texture over it that a display holds
            // (`decode::surface_cache::shapes`, "A surface the display holds").
            let holds: Vec<Arc<HeldBlocks>> =
                (presented.iter()).map(|p| Arc::clone(&p.holds)).collect();
            decoder.set_surface_shown(Arc::new(move |block| {
                holds.iter().any(|held| held.holds(block))
            }));
            let presents = Arc::new(PresentQueue::new(presented.clone()));
            presents.drawn_by_the_windows();
            // A present that waits for its surface's fill is shown as the fill finishes.
            let waiting = Arc::downgrade(&presents);
            decoder.on_fill_done(Arc::new(move || {
                if let Some(presents) = waiting.upgrade() {
                    presents.filled();
                }
            }));
            // The contexts' Private blocks, whose blocks the decoder names to the platform as the
            // ones a sender's pins lie in (`decode::GraphicsDecoder::pin_block`).
            let private_blocks = {
                let clock = Arc::clone(&platform);
                PrivateBlocks::new(block_source, Box::new(move || clock.clock().now_mono()))
            };
            decoder.set_private_blocks(private_blocks.clone());
            // Where a suspended guest's GPU memory can be given back in another process, each
            // object keeps what makes it again there (`decode::record`).
            if private_blocks.replays() {
                decoder.keep_records();
                vt.keep_for_save();
            } else if !config.loads_snapshot {
                // No one else has the region yet (`decode::region_stretch`, "Ahead of the guest").
                decoder.prepare_region_imports(&gpu_device);
            }
            let control = Arc::new(GraphicsControl {
                decoders: decoder.decoders(),
                device: gpu_device,
                vt: Arc::downgrade(&vt),
                presents,
                queue_sinks: RwLock::default(),
                early: EarlyBuffers::default(),
                presented,
                colors: (0..count).map(|_| Mutex::default()).collect(),
                pool,
                pending: Pending::default(),
                #[cfg(test)]
                region: Arc::clone(&region),
                icb_worker: Worker::new("reims-vgpu.icb-create"),
                icbs: Arc::default(),
                pages_buffers: Arc::default(),
                imports_write: platform.imports_write_pages(),
                reset_gate,
                walks: Arc::default(),
                platform: Arc::clone(&platform),
                #[cfg(test)]
                settles_begun: AtomicUsize::new(0),
                #[cfg(test)]
                reset_said: Mutex::default(),
                #[cfg(test)]
                sessions_left: Mutex::default(),
                inline_walk_max: AtomicUsize::new(INLINE_WALK_MAX),
                inline_walk_alone_max: AtomicUsize::new(INLINE_WALK_ALONE_MAX),
                shared_pool: pool_ledger,
                private_blocks,
                create_waits: {
                    let clock = Arc::clone(&platform);
                    create_waits::CreateWaits::new(Box::new(move || clock.clock().now_mono()))
                },
            });
            let cursors: Vec<Arc<HostCursor>> = (0..count)
                .map(|display| Arc::new(HostCursor::new(&platform, &config.callbacks, display)))
                .collect();
            let features_ext = RGFX_FEATURE_EXT_SHARED_TEXTURE_NAMES
                | RGFX_FEATURE_EXT_DISPLAY_RATE
                | RGFX_FEATURE_EXT_STOP_REQUEST
                | RGFX_FEATURE_EXT_QUEUE_COUNT
                | RGFX_FEATURE_EXT_TEXTURE_CREATOR
                | RGFX_FEATURE_EXT_RESUMED
                | RGFX_FEATURE_EXT_PIPELINE_AWAIT
                | RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES
                | RGFX_FEATURE_EXT_RENDER_BARRIER_RESOURCES
                | RGFX_FEATURE_EXT_PAGES_NO_MEMORY
                | RGFX_FEATURE_EXT_MESSAGE_IN_BLOCK
                | RGFX_FEATURE_EXT_BATTERY
                | managed_features(unified_memory)
                | if offers_hold {
                    RGFX_FEATURE_EXT_SURFACE_HOLD
                } else {
                    0
                }
                | if vt.encoders().is_empty() {
                    0
                } else {
                    RGFX_FEATURE_EXT_VT_SOURCE_CACHES
                };
            let host = Box::new(CallbackHost {
                callbacks: config.callbacks,
                features: features | vt_features(&vt),
                features_ext,
                features_16k,
                deferred_budget,
                guest_cpu_emulated,
                control: Arc::clone(&control),
                vt,
                vt_seen: Arc::default(),
                bundle_told: guest_drivers::Told::default(),
            });
            // Display 0's window, then those of displays 1 and up, or none, each display at its
            // headless mode.
            let headless: Vec<Mode> = (0..count)
                .map(|display| {
                    headless_mode(match &config.headless_modes {
                        Some(modes) => modes.get(display).copied(),
                        None => config.headless_mode,
                    })
                })
                .collect();
            #[cfg(test)]
            let headless: Vec<Mode> = match config.headless_refresh_mhz {
                Some(refresh_mhz) => (headless.into_iter())
                    .map(|mode| Mode {
                        refresh_mhz,
                        ..mode
                    })
                    .collect(),
                None => headless,
            };
            let window_configs: Vec<Option<WindowConfig>> = match config.window {
                Some(first) => std::iter::once(first)
                    .chain(config.display_windows)
                    .map(Some)
                    .collect(),
                None => (0..count).map(|_| None).collect(),
            };
            let displays = u32::try_from(count).unwrap_or(u32::MAX);
            // A window opens at the device's start for each display of a device without a
            // connected state, and for display 0 of one with it; that device opens the windows of
            // the others plugged in at the guest's take of DISPLAY_CONNECT
            // (`open_taken_windows`), so a guest that never takes it shows no window for a display
            // it does not see.
            let opens_at_start =
                |display: usize| opens_first(display, config.connected_displays.is_some());
            // Where each window's pointer tells the guest it moved the tablet, several displays'
            // windows tell the guest which one the pointer is over and carry a drag's pointer
            // past their edges, and each window's pointer drives the guest's mouse: the
            // device's link, once it is made.
            let pointer = Arc::new(OnceLock::new());
            let desktop = crate::window::Desktop::new(Arc::clone(&pointer));
            let mut by_display = Vec::with_capacity(count);
            let mut windows = Vec::with_capacity(count);
            let mut prepared = Vec::with_capacity(count);
            let mut slots = Vec::with_capacity(count);
            let mut screens: Vec<Arc<dyn Screen>> = Vec::with_capacity(count);
            let mut reads = Vec::with_capacity(count);
            let mut first_shown = None;
            for (display, window_config) in window_configs.into_iter().enumerate() {
                let id = u32::try_from(display).unwrap_or(u32::MAX);
                // What the display shows, which its window draws and the host's reads read,
                // whichever window shows it over the device's life: black while the guest drives
                // nothing on a display after display 0 with a window, as before; a device without
                // windows draws nothing then.
                let shown = Arc::new(Shown {
                    black_undriven: display > 0 && window_config.is_some(),
                    ..Shown::default()
                });
                let window_config = window_config.map(|mut window_config| {
                    crate::window::give_motion(&mut window_config, &pointer);
                    crate::window::tell_tablet(&mut window_config, id, &pointer);
                    if displays > 1 {
                        crate::window::tell_pointer(&mut window_config, id, &pointer);
                        desktop.give(&mut window_config, id);
                    }
                    window_config
                });
                let screen: Arc<dyn Screen> = match &window_config {
                    Some(window_config) if opens_at_start(display) && !config.loads_snapshot => {
                        let (link, screen) = WindowScreen::open(
                            &platform,
                            &region,
                            &control.presented[display],
                            window_config.clone(),
                            display.to_u64(),
                            &shown,
                            false,
                        );
                        log::info!("display {display}'s window opens at the device's start");
                        by_display.push(Some(link.weak()));
                        windows.push(Some(link));
                        Arc::new(screen)
                    }
                    // A display whose window waits for the guest's take, a plug or a snapshot's
                    // load offers the mode its window would open for until then.
                    Some(window_config) => {
                        by_display.push(None);
                        windows.push(None);
                        Arc::new(HeadlessScreen {
                            shown: Arc::clone(&shown),
                            mode: headless_mode(window_config.mode),
                            rates: Vec::new(),
                        })
                    }
                    None => {
                        by_display.push(None);
                        windows.push(None);
                        Arc::new(HeadlessScreen {
                            shown: Arc::clone(&shown),
                            mode: headless[display],
                            rates: Vec::new(),
                        })
                    }
                };
                let import = sink::KnownScanout::new(&platform, &region).map(|known| {
                    Box::new(move |scanout: &Scanout| known.import(scanout)) as ImportScanout
                });
                let cursor = Arc::clone(&cursors[display]);
                let slot = ScreenSlot::new(screen, cursor, import);
                let slot = Arc::new(slot.sleeping(Arc::clone(&sleeps), display));
                let room = match config.connected_displays {
                    Some(_) => ScanoutRoom::connected(id),
                    None => ScanoutRoom::split(id, displays),
                };
                reads.push(DisplayRead::new(
                    &platform,
                    &region,
                    &shown,
                    &control.presented[display],
                    Arc::clone(&slot) as Arc<dyn Screen>,
                    room,
                ));
                if window_config.is_some() {
                    first_shown.get_or_insert(Arc::clone(&shown));
                }
                screens.push(Arc::clone(&slot) as Arc<dyn Screen>);
                prepared.push(window_config);
                slots.push(DisplaySlot { slot, shown });
            }
            #[cfg(test)]
            let shown = first_shown;
            #[cfg(not(test))]
            drop(first_shown);
            let plug_region = Arc::clone(&region);
            let device = match config.connected_displays {
                Some(mask) => {
                    reims_vgpu_graphics::Device::with_connected_screens(region, host, screens, mask)
                }
                None => reims_vgpu_graphics::Device::with_screens(region, host, screens),
            }
            .ok_or(Error::HostResources)?;
            // A make in place that lowers a surface's hold word a lock waits on wakes the lock
            // through the control ring's vector (`decode::surface_cache`'s `shapes`, "The hold").
            let waker = device.hold_waker();
            (control.decoder()).set_surface_hold_wake(Arc::new(move |block| waker.lowered(block)));
            desktop.set_windows(by_display);
            let _ = pointer.set(device.pointer_link());
            let battery = if P::is_process(&platform) {
                start_counts_thread();
                BatteryWatch::start(device.battery_link())
            } else {
                None
            };
            LIVE.fetch_add(1, Ordering::SeqCst);
            Ok(GraphicsDevice {
                windows: Mutex::new(windows),
                plugs: Plugs {
                    platform: Arc::clone(&platform),
                    region: plug_region,
                    configs: prepared,
                    slots,
                    desktop,
                    presented: control.presented.clone(),
                    lock: Mutex::new(()),
                },
                device,
                cursors,
                ending: Arc::downgrade(&control),
                #[cfg(any(test, feature = "testkit"))]
                control,
                #[cfg(test)]
                shown,
                reads,
                pool: shared_pool,
                platform: PhantomData,
                awaits: Awaits {
                    made_to: config.loads_snapshot,
                    blocks: AtomicBool::new(config.loads_snapshot),
                    video: Mutex::new(awaited_video),
                },
                battery,
                _guest: guest,
                _ready: ready,
            })
        })
    }

    /// The host mapped the pool's piece at `physical_address` it was asked to add
    /// ([`GraphicsCallbacks::pool_add`]): the guest's address space has it from now on. Any
    /// thread, the host's lock held or not; waits for nothing and calls back never.
    /// [`Error::InvalidArgument`] without a pool, or for an address the device asked no add at,
    /// or one the host said it added already.
    pub fn pool_added(&self, physical_address: u64) -> Result<(), Error> {
        (self.pool.as_ref())
            .ok_or(Error::InvalidArgument)?
            .added(physical_address)
    }

    /// The host took the pool's piece at `physical_address` out of the guest's address space,
    /// and no thread of its own touches it: asked to ([`GraphicsCallbacks::pool_remove`]), or of
    /// its own, as it does with every piece before the device's release. Any thread, the host's
    /// lock held or not; waits for nothing and calls back never. [`Error::InvalidArgument`]
    /// without a pool, or for an address the device asked no add at.
    pub fn pool_removed(&self, physical_address: u64) -> Result<(), Error> {
        (self.pool.as_ref())
            .ok_or(Error::InvalidArgument)?
            .removed(physical_address)
    }

    /// The range of guest physical addresses the device's Shared pool took of the addresses its
    /// config gave ([`GraphicsConfig::pool`]); `None` without a pool. Any thread; waits for
    /// nothing and calls back never.
    pub fn pool_range(&self) -> Option<PoolConfig> {
        self.pool.as_ref().map(Pool::range)
    }

    /// Tests: asks for a piece of `length` bytes, as the pool's headroom does ([`Pool::grow`]).
    #[cfg(any(test, feature = "testkit"))]
    pub fn pool_grow(&self, length: u64) {
        if let Some(pool) = &self.pool {
            pool.grow(length);
        }
    }

    /// Asks the guest to shut down (the wire's `STOP_REQUEST`): true where the guest's driver took
    /// the bit since the last reset, and the device posts the request at display 0's next refresh
    /// after the driver's start, once; false, with nothing posted, where it did not. A reset
    /// before the post drops it. Waits for nothing and calls back never.
    pub fn request_stop(&self) -> bool {
        self.device.request_stop()
    }

    /// The display the guest's cursor is on, which its pointing device's positions are scaled
    /// over (`reims-vgpu-graphics`' `Device::cursor_display`). Waits for nothing.
    pub fn cursor_display(&self) -> u32 {
        self.device.cursor_display()
    }

    /// Has the guest move its cursor to the middle of display `display`, for a host that moves the
    /// guest's pointing device itself: true where the guest is told or its cursor is there, false
    /// where it can't be (`reims-vgpu-graphics`' `Device::bring_cursor`). Waits for nothing and
    /// calls back never.
    pub fn bring_cursor(&self, display: u32) -> bool {
        self.device.bring_cursor(display)
    }

    /// Tells the guest to set its clock forward to the machine's (the wire's `RESUMED`), where its
    /// driver took the bit and has started, as a load of the VM tells it: the host slept, or the
    /// VM was stopped and runs again. The guest is told the host's battery again with it, read anew.
    /// Waits for nothing.
    pub fn resumed(&self) {
        self.device.resumed();
        if let Some(battery) = &self.battery {
            battery.read_again();
        }
    }

    /// The host stopped the VM as its disk is full (`full`), or the VM runs again: the device's
    /// windows say so ([`reims_vgpu_window::vm_disk_full`]), and the log, as a VM paused so stands
    /// still. Waits for nothing.
    pub fn disk_full(&self, full: bool) {
        let said = if full {
            "the VM is paused: a write of its disk found no room on the host's disk"
        } else {
            "the VM paused for want of room on the host's disk runs again"
        };
        log::info!("{said}");
        reims_vgpu_window::vm_disk_full(full);
        self.tell_windows();
    }

    /// The host has the VM stand still as its disk does not answer (`waits`), or the VM runs again:
    /// the device's windows say so ([`reims_vgpu_window::vm_disk_waits`]), and the log. Waits for
    /// nothing.
    pub fn disk_waits(&self, waits: bool) {
        let said = if waits {
            "the VM stands still: the host's disk has not answered it for a long time"
        } else {
            "the host's disk answered, and the VM runs again"
        };
        log::info!("{said}");
        reims_vgpu_window::vm_disk_waits(waits);
        self.tell_windows();
    }

    /// The hypervisor could not go on with the VM and the host stopped it (`failed`), or the VM runs
    /// again: the device's windows say so ([`reims_vgpu_window::vm_failed`]), and the log. Waits for
    /// nothing.
    pub fn vm_failed(&self, failed: bool) {
        let said = if failed {
            "the VM is stopped: the computer's hypervisor could not go on with it"
        } else {
            "the VM the hypervisor could not go on with runs again"
        };
        log::info!("{said}");
        reims_vgpu_window::vm_failed(failed);
        self.tell_windows();
    }

    /// Has the windows show why the VM stands ([`reims_vgpu_window::Window::standing_changed`]).
    fn tell_windows(&self) {
        for window in self.windows.lock().iter().flatten() {
            if let Some(window) = window.weak().upgrade() {
                window.standing_changed();
            }
        }
    }

    /// The region's first byte: BAR 2's memory, which the host maps into the guest, write-back.
    /// It stays mapped until the device and its window's GPU work have ended.
    pub fn region_base(&self) -> *mut u8 {
        self.device.region_base()
    }

    /// How many of the guest's completion records were handed over to the queues' threads to
    /// post, from threads that may not wait for room on their ring.
    #[cfg(any(test, feature = "testkit"))]
    pub fn handed_over(&self) -> u64 {
        self.device.handed_over()
    }

    /// The objects the Metal decoder holds: the tests check a create reached it.
    #[cfg(any(test, feature = "testkit"))]
    pub fn decoder_object_count(&self) -> usize {
        self.control
            .decoders
            .sender(None, Sinks::default())
            .object_count()
    }

    /// The GPU address of the Metal decoder's buffer or heap `obj_id`, where it holds one.
    #[cfg(test)]
    pub(crate) fn decoder_gpu_address(&self, obj_id: u64) -> Option<u64> {
        self.control
            .decoders
            .sender(None, Sinks::default())
            .gpu_address_of(obj_id)
    }

    /// The objects the Metal decoder holds, each with its kind's name: what
    /// [`Self::decoder_object_count`] counts (for the tests' failure messages).
    #[cfg(test)]
    pub(crate) fn decoder_objects(&self) -> Vec<(u64, &'static str)> {
        self.control
            .decoders
            .sender(None, Sinks::default())
            .object_kinds()
    }

    /// The ids that stand for a create the Metal decoder refused (`decode::refused`).
    #[cfg(test)]
    pub(crate) fn decoder_refused_ids(&self) -> Vec<u64> {
        self.control
            .decoders
            .sender(None, Sinks::default())
            .refused_ids()
    }

    /// The ids that stand for a create the Metal decoder refused, each with what it was refused
    /// for (`decode::refused::Cause`).
    #[cfg(test)]
    pub(crate) fn decoder_refused_causes(&self) -> Vec<(u64, decode::refused::Cause)> {
        self.control
            .decoders
            .sender(None, Sinks::default())
            .refused_causes()
    }

    /// How many command queues have a per-queue ring and service thread: the tests check a
    /// `QUEUE_CREATE` with valid ring parameters made one.
    #[cfg(any(test, feature = "testkit"))]
    pub fn graphics_queue_count(&self) -> usize {
        self.device.queue_count()
    }

    /// By queue id, where the completion sink its command buffers are begun with lies
    /// (`GraphicsControl::queue_sinks`): the tests check a queue's buffers share one.
    #[cfg(test)]
    pub(crate) fn queue_completion_sinks(&self) -> Vec<(u64, usize)> {
        let sinks = self.control.queue_sinks.read();
        let at = |sinks: &Sinks| {
            sinks
                .completion
                .as_ref()
                .map(|c| Arc::as_ptr(c).cast::<()>())
        };
        (sinks.iter())
            .map(|(&queue, (_, s))| (queue, at(s).map_or(0, |p| p as usize)))
            .collect()
    }

    /// The region's size: BAR 2's, a power of two.
    pub fn region_size(&self) -> u64 {
        self.device.region_size()
    }

    /// What display `display` shows now, as a frame the host shows as it is (`read`'s module doc,
    /// "A frame"): the guest's scanout, or the IOSurface its display pipe presents, through the
    /// display's colour, as the window draws it into a drawable of the display's mode, the one the
    /// guest is told (sized to its scanout room on a device of several displays), BGRA8, black
    /// where the guest shows nothing, in memory that stays as it is until the host drops the
    /// frame, which it does before it releases the process's last device. `has` is the count of the
    /// frame the host has ([`DisplayFrame::count`]), 0 for none: `None`, with no use of the GPU,
    /// where the display still shows that one. [`Error::InvalidArgument`] for a display at or past
    /// the device's count; [`Error::Metal`] where the platform refuses the draw, its texture or its
    /// buffer;
    /// [`Error::Gpu`] where the draw ended with an error. Waits for the draw on the GPU, and for no
    /// lock a callback of the device's may wait on; the guest sees nothing of it.
    pub fn display_frame_at(
        &self,
        display: u32,
        has: u64,
    ) -> Result<Option<DisplayFrame<P>>, Error> {
        entry::run(|| {
            let read = (self.reads.get(display as usize)).ok_or(Error::InvalidArgument)?;
            read.frame(has, self.awaits.blocks.load(Ordering::SeqCst))
        })
    }

    /// How many displays the device has: 1 to `RGFX_DISPLAYS_MAX`
    /// ([`GraphicsConfig::display_count`]).
    pub fn display_count(&self) -> u32 {
        u32::try_from(self.reads.len()).unwrap_or(u32::MAX)
    }

    /// Plugs display `display` in (`connected`) or out, on a device made with a connected state
    /// ([`GraphicsConfig::connected_displays`]). A guest that took
    /// `RGFX_FEATURE_EXT_DISPLAY_CONNECT` is told at the display's next refresh, with a
    /// `DISPLAY_CHANGED` of it (`reims-vgpu-graphics`' `Device::set_connected`). Where the device
    /// has windows, a plug opens the display's window as the device's start opens one, and an
    /// unplug closes it, asking nothing, as the device's release does: the display offers the
    /// mode it last offered while it is unplugged, its owed presents are answered at its
    /// refreshes, and the host's reads of it go on. A plug of a display plugged in, or an unplug
    /// of one unplugged, does nothing. Any thread, the host's lock held or not; waits for nothing
    /// (the window opens and closes on the windows' own thread) and calls back never.
    /// [`Error::InvalidArgument`] for a device without a connected state, a display at or past
    /// the count, an unplug of display 0, and a plug while the guest has not taken
    /// `RGFX_FEATURE_EXT_DISPLAY_CONNECT` ([`Self::scanouts_open`]): its driver has not started,
    /// or does not take display changes, and would not see the display, so no window opens.
    pub fn set_display_connected(&self, display: u32, connected: bool) -> Result<(), Error> {
        entry::run(|| {
            let plugs = &self.plugs;
            let _one_at_a_time = plugs.lock.lock();
            let was = self
                .device
                .connected(display)
                .ok_or(Error::InvalidArgument)?;
            if self.device.scanouts().is_none() || (display == 0 && !connected) {
                return Err(Error::InvalidArgument);
            }
            if was == connected {
                return Ok(());
            }
            if connected && !self.device.scanouts_open() {
                return Err(Error::InvalidArgument);
            }
            let at = display as usize;
            // A plug opens the window before the guest is told, so the mode it then asks for is
            // the window's; an unplug tells the guest before the window closes.
            if connected {
                log::info!("display {at}'s window opens at a plug");
                self.open_window(at, None);
            }
            (self.device.set_connected(display, connected)).map_err(|_| Error::InvalidArgument)?;
            if !connected {
                self.close_window(at);
            }
            Ok(())
        })
    }

    /// Has display `display`, which shows no window, offer `width` × `height` first in place of
    /// the mode it offers: at first the config's ([`GraphicsConfig::headless_mode`], or its own of
    /// [`GraphicsConfig::headless_modes`]). It is for a host that shows the display in a window of
    /// its own, which calls it as that window resizes. The rate stays, each side is rounded down
    /// to even, and a 0 in either is 1920 × 1080 ([`set_mode`]). Where what the display offers
    /// changes, the guest is told at its next refresh with `DISPLAY_CHANGED`, as at a window's
    /// resize, and the display's frames are of the new mode from then on
    /// ([`Self::display_frame_at`]); the mode it offers already changes nothing. Any thread, the
    /// host's lock held or not; waits for nothing and calls back never. [`Error::InvalidArgument`]
    /// for a display at or past the device's count, and for one with a window
    /// ([`GraphicsConfig::window`], [`GraphicsConfig::display_windows`]), open or not, whose mode
    /// is the window's size.
    pub fn set_headless_mode(&self, display: u32, width: u16, height: u16) -> Result<(), Error> {
        entry::run(|| {
            let (width, height) = set_mode(width, height);
            self.change_headless(display, |offered| Mode {
                width,
                height,
                ..offered
            })
        })
    }

    /// Refreshes display `display`, which shows no window, at `refresh_mhz` thousandths of a
    /// hertz, from 1 to 1000 Hz, in place of the rate it offers (60 Hz at first): for a host that
    /// shows the display in a window of its own, the rate of the screen that window is on. The
    /// display offers its sizes at that rate first, and then at those of 120 and 60 Hz below it
    /// ([`headless_rates`]). Its size stays, and [`Self::set_headless_mode`] keeps the rate. The
    /// guest is told as there, and the rate the display offers already changes nothing.
    /// [`Error::InvalidArgument`] for a rate out of that range, and for the displays
    /// [`Self::set_headless_mode`] refuses.
    pub fn set_headless_refresh(&self, display: u32, refresh_mhz: u32) -> Result<(), Error> {
        entry::run(|| {
            if !(1_000..=1_000_000).contains(&refresh_mhz) {
                return Err(Error::InvalidArgument);
            }
            self.change_headless(display, |offered| Mode {
                refresh_mhz,
                ..offered
            })
        })
    }

    /// Offers on display `display`, which shows no window, the mode `change` makes of the one it
    /// offers, where that is another.
    fn change_headless(
        &self,
        display: u32,
        change: impl FnOnce(Mode) -> Mode,
    ) -> Result<(), Error> {
        let plugs = &self.plugs;
        let _one_at_a_time = plugs.lock.lock();
        let at = display as usize;
        let slot = plugs.slots.get(at).ok_or(Error::InvalidArgument)?;
        if plugs.configs.get(at).is_some_and(Option::is_some) {
            return Err(Error::InvalidArgument);
        }
        let offered = slot.slot.screen().mode();
        let mode = change(offered);
        if mode != offered {
            let headless = HeadlessScreen {
                shown: Arc::clone(&slot.shown),
                mode,
                rates: headless_rates(mode.refresh_mhz),
            };
            drop(slot.slot.swap(Arc::new(headless), &slot.shown));
        }
        Ok(())
    }

    /// Opens display `at`'s window, where the device has windows, and gives the display's screen
    /// to it, told what the guest last told the display ([`ScreenSlot::swap`]). At a load, `told`
    /// is the mode the guest was told of it before the save, the window's size then, which it opens
    /// at in place of its config's: so the guest keeps its mode, and a window the person had
    /// resized its size. The guest is told of no other mode until the window has drawn
    /// ([`WindowScreen::loaded`]).
    fn open_window(&self, at: usize, told: Option<Mode>) {
        let plugs = &self.plugs;
        let (Some(Some(config)), Some(display)) = (plugs.configs.get(at), plugs.slots.get(at))
        else {
            return;
        };
        let mut config = config.clone();
        if let Some(told) = told {
            let side = |side: u32| u16::try_from(side).unwrap_or(u16::MAX);
            config.mode = Some((side(told.width), side(told.height)));
        }
        // The window's first mode is its config's until it draws.
        *display.shown.drawable.lock() = None;
        let (link, screen) = WindowScreen::open(
            &plugs.platform,
            &plugs.region,
            &plugs.presented[at],
            config,
            at.to_u64(),
            &display.shown,
            told.is_some(),
        );
        plugs.desktop.set_window(at, Some(link.weak()));
        drop(display.slot.swap(Arc::new(screen), &display.shown));
        if let Some(window) = self.windows.lock().get_mut(at) {
            *window = Some(link);
        }
    }

    /// Closes display `at`'s window, where it has one open, quietly, as the device's release
    /// does: the display's screen is the headless one at the mode the window offered last, the
    /// display's presents are answered at its refreshes, and the window's draws let go of
    /// theirs as they end.
    fn close_window(&self, at: usize) {
        let plugs = &self.plugs;
        let link = self.windows.lock().get_mut(at).and_then(Option::take);
        let (Some(link), Some(display)) = (link, plugs.slots.get(at)) else {
            return;
        };
        let headless = HeadlessScreen {
            shown: Arc::clone(&display.shown),
            mode: display.slot.screen().mode(),
            rates: Vec::new(),
        };
        drop(display.slot.swap(Arc::new(headless), &display.shown));
        *plugs.presented[at].window.lock() = None;
        plugs.desktop.set_window(at, None);
        drop(link);
    }

    /// The scanouts' memory, which the host maps into the guest as BAR 5
    /// (`RGFX_PCI_BAR_SCANOUTS`): its first byte, right past the region's `region_size` bytes
    /// from [`Self::region_base`], and its length, `RGFX_SCANOUTS_SPAN`; `None` for a device
    /// without a connected state ([`GraphicsConfig::connected_displays`]). It stays mapped until
    /// the device and its window's GPU work have ended, as the region does. The host maps it
    /// into the guest only while [`Self::scanouts_open`]. Any thread; waits for nothing.
    pub fn scanouts(&self) -> Option<(*mut u8, u64)> {
        self.device.scanouts()
    }

    /// Whether the guest may reach the scanouts now ([`Self::scanouts`]): from the moment the
    /// guest's `DRIVER_FEATURES_EXT` write that takes `RGFX_FEATURE_EXT_DISPLAY_CONNECT` returns
    /// from [`Self::mmio_write`], until its write without the bit or a reset returns. The host
    /// checks it after each of those calls, and maps BAR 5 while it is true. The scanouts' pages
    /// stay the host's to the device's release once open, whatever it reads: a host may unmap
    /// BAR 5 after the call that closed them returns. Any thread; waits for nothing.
    pub fn scanouts_open(&self) -> bool {
        self.device.scanouts_open()
    }

    /// Display `display`'s window while it is open, for the tests' look at it.
    #[cfg(test)]
    pub(crate) fn window_of(&self, display: usize) -> Option<Arc<Window>> {
        let windows = self.windows.lock();
        windows.get(display)?.as_ref()?.weak().upgrade()
    }

    /// A 32-bit read of BAR 0 at `offset`.
    pub fn mmio_read(&self, offset: u64) -> u32 {
        entry::run(|| self.device.mmio_read(offset))
    }

    /// A 32-bit write of BAR 0 at `offset`. A reset (`STATUS` 0) waits for the command the
    /// device is taking, which waits for nothing of the host's. A `DRIVER_FEATURES_EXT` write
    /// that takes `RGFX_FEATURE_EXT_DISPLAY_CONNECT` opens the windows of the displays after
    /// display 0 plugged in, before it returns ([`Self::open_taken_windows`]).
    pub fn mmio_write(&self, offset: u64, value: u32) {
        entry::run(|| {
            self.device.mmio_write(offset, value);
            self.open_taken_windows(offset);
        });
    }

    /// After a write to BAR 0 at `offset`: where it was `DRIVER_FEATURES_EXT` and the guest has
    /// taken `RGFX_FEATURE_EXT_DISPLAY_CONNECT` ([`Self::scanouts_open`]), opens the window of
    /// each display after display 0 that is plugged in and has none, as a plug would. A device
    /// with a connected state opens them there, not at its start, so a guest whose driver
    /// never takes the bit (one from before it) sees display 0 alone and shows no window for
    /// the others. The windows open before the guest's next read, so the modes it asks for are
    /// theirs; they stay open across a reset, as a plugged-in display's does. Waits for nothing:
    /// the windows open on their own thread.
    fn open_taken_windows(&self, offset: u64) {
        if offset == u64::from(reims_vgpu_graphics::wire::RGFX_REG_DRIVER_FEATURES_EXT)
            && self.device.scanouts_open()
        {
            self.open_plugged_windows("the guest's take of display changes", &[]);
        }
    }

    /// Opens the window of each display after display 0 that is plugged in and has none, as a plug
    /// would, at `when`: at a load, of the saved `displays` ([`Self::open_window`]).
    fn open_plugged_windows(&self, when: &str, displays: &[DisplaySnapshot]) {
        let _one_at_a_time = self.plugs.lock.lock();
        for at in 1..self.reads.len() {
            let id = u32::try_from(at).unwrap_or(u32::MAX);
            let plugged = self.device.connected(id) == Some(true);
            let open = self.windows.lock().get(at).is_some_and(Option::is_some);
            if plugged && !open {
                log::info!("display {at}'s window opens at {when}");
                self.open_window(at, displays.get(at).and_then(told_first));
            }
        }
    }

    /// Opens the windows a device made to load a snapshot did not open at its start
    /// ([`GraphicsConfig::loads_snapshot`]), of the saved `displays` ([`Self::open_window`]).
    fn open_awaited_windows(&self, displays: &[DisplaySnapshot]) {
        if !self.awaits.made_to {
            return;
        }
        let _one_at_a_time = self.plugs.lock.lock();
        let connectable = self.device.scanouts().is_some();
        for at in 0..self.reads.len() {
            let open = self.windows.lock().get(at).is_some_and(Option::is_some);
            if opens_first(at, connectable) && !open {
                self.open_window(at, displays.get(at).and_then(told_first));
            }
        }
    }

    /// [`Self::mmio_write`], but a `DOORBELL` write of a command queue's ring may answer the
    /// queue's next command buffer on the calling thread, posting its `CB_SUBMITTED` there and
    /// calling `raise_interrupt` inside this call (`reims-vgpu-graphics`'s `Device::mmio_write_taking`),
    /// allocating nothing; the queue's thread then takes it as it takes any. A write of ring 0's
    /// may take and answer the control ring's next message there, where it is a
    /// `SURFACE_DOWNLOAD` whose pages hold the surface's device cache already
    /// ([`GraphicsControl::downloaded_at_doorbell`]), allocating nothing either. It waits for no
    /// lock but the queues' table, as `mmio_write`'s doorbell does.
    pub fn mmio_write_taking(&self, offset: u64, value: u32) {
        entry::run(|| {
            self.device.mmio_write_taking(offset, value);
            self.open_taken_windows(offset);
        });
    }

    /// A 32-bit write of BAR 4, the doorbell pages (`RGFX_PCI_BAR_DOORBELLS`), at `offset`, that no
    /// route took: a write of a ring's id at a
    /// page's first byte is that `DOORBELL` write through [`Self::mmio_write_taking`] for a ring of
    /// the context the page is bound to, and may answer its next command buffer and call
    /// `raise_interrupt` inside this call; every other is dropped and counted
    /// (`reims-vgpu-graphics`'s `Device::doorbell_write`). It waits for no lock but the queues'
    /// table.
    pub fn doorbell_write(&self, offset: u64, value: u32) {
        entry::run(|| self.device.doorbell_write(offset, value));
    }

    /// Takes a copy of `doorbell`, the host's `ioeventfd` for `DOORBELL` with ring 0: a file on
    /// Linux and macOS, an event on Windows ([`RawDoorbell`]). False where `doorbell` is not open
    /// or the device has one already.
    pub fn set_doorbell(&self, doorbell: RawDoorbell) -> bool {
        entry::run(|| self.device.set_doorbell(doorbell))
    }

    /// The host's reset of the device (the guest's bus reset). Where its GPU is lost, before the
    /// reset or by the work the reset waited for, the process ends here: the guest that restarts
    /// would draw nothing, its firmware and its login among it, as the platform makes no device
    /// again, and nothing of the guest's runs now that an end could cost. A write of 0 to `STATUS`
    /// ends nothing: a kext that starts or stops writes it in a guest that runs.
    pub fn reset(&self) {
        entry::run(|| {
            self.device.reset();
            if (self.ending.upgrade()).is_some_and(|control| control.device.is_lost()) {
                reims_vgpu_vulkan::core::raise::death::fatal_with_detail(
                    reims_vgpu_vulkan::core::raise::death::DeathId::Platform {
                        kind: reims_vgpu_vulkan::core::raise::death::DeathKind::Abort,
                        call: "the device's reset",
                    },
                    LOST_AT_RESET,
                );
            }
        });
    }

    /// Where the guest last put display `display`'s cursor's hot spot, in the display's pixels,
    /// each axis kept to 0 to 65535: (0, 0) before it moved it, after a reset, and for a display at
    /// or past the device's count. The host reads it at its `cursor_move`
    /// ([`GraphicsCallbacks`]).
    pub fn cursor_position(&self, display: u32) -> (u16, u16) {
        entry::run(|| {
            (self.cursors.get(display as usize)).map_or((0, 0), |cursor| cursor.position())
        })
    }

    fn quiesce_device(&self, control: Option<&GraphicsControl<P>>) -> Result<(), Refused> {
        self.quiesce_rings()?;
        if let Some(pool) = &self.pool {
            pool.quiesce()?;
        }
        let Some(control) = control else {
            return Ok(());
        };
        // Before the GPU's work is waited for, which such a session may still give it.
        Self::videos_stand(control)?;
        (control.pool.wait_idle_within(COMPILES_WITHIN)).map_err(|compiles| {
            Refused::save(
                Error::HostResources,
                format!(
                    "{compiles} pipeline(s) of the VM's apps are still being compiled after {} s; \
                     try again",
                    COMPILES_WITHIN.as_secs()
                ),
            )
        })?;
        control.icb_worker.flush();
        // No command buffer still encoded is left recorded: its pieces' ops are walked at its commit.
        control.early.end_recordings();
        let decoder = control.decoder();
        decoder.flush_workers();
        // Before the flush too, which waits for the work that may write a cache with no bound.
        Self::gpu_idle(control, Refused::save)?;
        self.answers_given(control)?;
        let refused = decoder.flush_all_surface_caches(&control.device);
        if refused > 0 {
            return Err(Refused::save(
                Error::HostResources,
                format!(
                    "the last GPU writes of {refused} IOSurface(s) were not copied into the \
                     guest's memory"
                ),
            ));
        }
        Self::gpu_idle(control, Refused::save)?;
        // An answer or a completion given since the rings stopped, by a thread that may not raise
        // (a window's draw, whose end lets go of a released block) or onto a ring with no room, was
        // handed over: posted here, as the host writes the rings' pages from here on.
        self.quiesce_rings()
    }

    /// Has the VideoToolbox sessions a save can write stand still, as the guest does, until
    /// [`Self::go_on`], and waits for each to end the message it has in hand, and for the threads
    /// of those the guest closed: one still at a message may write a surface the guest lent it,
    /// which the save has read by then, and owes the guest what it was lent, of which the guest's
    /// kext holds a bounded number and which nothing would give back after a load. Refused where
    /// one goes on past [`VIDEOS_STAND_WITHIN`].
    fn videos_stand(control: &GraphicsControl<P>) -> Result<(), Refused> {
        let Some(vt) = control.vt.upgrade() else {
            return Ok(());
        };
        let step = std::time::Duration::from_millis(1);
        let began = reims_vgpu_graphics::trip::now_ns();
        let mut waited_for = None;
        vt.stand();
        let stood = polled(VIDEOS_STAND_WITHIN, step, || {
            match (vt.sessions_closing(), vt.sessions_at_work()) {
                (0, 0) => Ok(()),
                at_work => Err(*waited_for.insert(at_work)),
            }
        });
        let waited = std::time::Duration::from_nanos(
            reims_vgpu_graphics::trip::now_ns().saturating_sub(began),
        );
        if let Some((closing, at_work)) = waited_for
            && waited >= VIDEOS_STAND_SAID
        {
            log::info!(
                "the save waited {} ms for VideoToolbox's sessions to end the picture in hand, last \
                 for {closing} the guest closed and {at_work} open",
                waited.as_millis()
            );
        }
        stood.map_err(|(closing, at_work)| {
            Refused::save(
                Error::HostResources,
                format!(
                    "an app is still at a picture of its video: suspend the VM again in a moment. \
                     {at_work} VideoToolbox session(s), and {closing} the guest closed, had not \
                     ended the picture in hand after {} s",
                    VIDEOS_STAND_WITHIN.as_secs()
                ),
            )
        })
    }

    /// Waits until the device owes the guest nothing it waits for: the completion of a command
    /// buffer taken, its failure where its walk faulted, a pipeline's reply, its store and the
    /// awaits its store answers, or a command's answer, a present's or a block release's among
    /// them, which their displays, whose refreshes have stopped, give here. A snapshot records
    /// none, so after a load none would come. Refused where one is still owed after
    /// [`ANSWERS_WITHIN`]: a block release's that waits for the guest's next present, a present's
    /// whose writer the guest has not submitted, or a pipeline's whose stage is still being
    /// compiled outside the process ([`GraphicsControl::compile`]), which the compile pool's idle
    /// does not wait for.
    fn answers_given(&self, control: &GraphicsControl<P>) -> Result<(), Refused> {
        let step = std::time::Duration::from_millis(1);
        polled(ANSWERS_WITHIN, step, || {
            for presented in &control.presented {
                presented.answer_stopped();
            }
            // A pipeline's await is owed until it is answered, after its pipeline's store.
            let answers = (self.device.answers_owed()).saturating_add(control.pending.awaited());
            let pipelines = control.pending.to_store();
            // A walk under way holds its buffer's place among those in flight but where it
            // faulted: its failure is posted once the video work it handed off has ended.
            let walks = control.walks.under_way();
            let buffers = control.decoder().buffers_in_flight().max(walks);
            if answers == 0 && buffers == 0 && pipelines == 0 {
                return Ok(());
            }
            Err((answers, buffers, pipelines))
        })
        .map_err(|(answers, buffers, pipelines)| {
            Refused::save(
                Error::HostResources,
                format!(
                    "the VM's graphics driver still waits for {answers} answer(s) and \
                     {buffers} command buffer(s) of this computer's, and {pipelines} \
                     pipeline(s) of its apps are still being compiled; try again"
                ),
            )
        })
    }

    /// Waits for the GPU's work under way: refused, by `refused` ([`Refused::save`] or
    /// [`Refused::load`]), where it has not ended within [`GPU_IDLE_WITHIN`].
    fn gpu_idle(
        control: &GraphicsControl<P>,
        refused: fn(Error, String) -> Refused,
    ) -> Result<(), Refused> {
        if control.device.wait_idle(GPU_IDLE_WITHIN) {
            return Ok(());
        }
        Err(refused(
            Error::HostResources,
            format!(
                "the GPU's work under way had not ended after {} s, or its device is lost",
                GPU_IDLE_WITHIN.as_secs()
            ),
        ))
    }

    /// The device's stop of its rings and displays ([`reims_vgpu_graphics::Device::quiesce`]),
    /// refused, with an error line, where its work under way does not end within 5 s.
    fn quiesce_rings(&self) -> Result<(), Refused> {
        (self.device.quiesce()).map_err(|why| Refused::save(Error::HostResources, why.to_string()))
    }

    /// Quiesces the graphics device prior to VM RAM & state snapshotting: pauses VBLANK/rings,
    /// drains pending compiles and workers, flushes dirty device-cached IOSurfaces back to Guest
    /// RAM, and waits for GPU idle. Fails (HostResources), with an error line, where the
    /// device's work under way, ring 0's take and its lanes' jobs, has not ended after 5 s, the
    /// pool's takes are still busy after 5 s, a pipeline is still being compiled after 10 s
    /// ([`COMPILES_WITHIN`]), the platform refused a surface's flush, the GPU's work has not ended
    /// after 5 s, the guest still waits for an answer or a completion a second after that
    /// ([`Self::answers_given`]), or it is part way through sending a library, which only the
    /// stopped device can tell from one a lane still makes: refused here, a save has written none
    /// of the guest's memory yet. A refusal leaves the device's quiesce as it found it.
    /// From here to [`Self::unquiesce`] the windows end no VM: their titles say that it is being
    /// saved, and so does a close ([`reims_vgpu_window::vm_saving`]), and they hold neither the
    /// keyboard nor the pointer.
    pub fn quiesce(&self) -> Result<(), Refused> {
        entry::run(|| {
            let was_quiesced = self.device.is_quiesced();
            reims_vgpu_window::vm_saving(true);
            self.tell_windows();
            let control = self.ending.upgrade();
            let quiesced =
                (self.quiesce_device(control.as_deref())).and_then(|()| match &control {
                    Some(control) if control.decoder().library_under_way() => {
                        self.refuse_held(control, true)
                    }
                    _ => Ok(()),
                });
            if quiesced.is_err() && !was_quiesced {
                self.go_on();
                reims_vgpu_window::vm_saving(false);
                self.tell_windows();
            }
            quiesced
        })
    }

    /// Resumes VBLANK and ring service threads after a snapshot completes or aborts.
    pub fn unquiesce(&self) {
        entry::run(|| {
            self.go_on();
            reims_vgpu_window::vm_saving(false);
            self.tell_windows();
        });
    }

    /// Ends [`Self::quiesce_device`]: the rings, the displays, the pool's give-backs and the
    /// VideoToolbox sessions go on.
    fn go_on(&self) {
        self.device.unquiesce();
        if let Some(vt) = (self.ending.upgrade()).and_then(|control| control.vt.upgrade()) {
            vt.go_on();
        }
        if let Some(pool) = &self.pool {
            pool.go_on();
        }
    }

    /// The device's state as a snapshot (the `snapshot` module's `RVGSNAP1` codec), for a save of
    /// the VM: its registers, rings, displays and queues, the guest's Shared pool's pieces and
    /// Private blocks with their bytes, and the GPU's values a load sets again (`LiveValues`).
    ///
    /// It holds the guest's GPU objects as what makes each again (`decode::record`), kept with
    /// the object where the GPU's driver gives blocks again at their addresses.
    ///
    /// Refused, with one error line naming how many of each kind, first of all while the guest
    /// holds a GPU object or an IOSurface this build can't make again as the guest holds it
    /// (`refuse_held`).
    ///
    /// It holds which displays are plugged in, and BAR 5's bytes where a display after display 0
    /// may have used them.
    ///
    /// Refused too, with one error line naming the piece or block, where a live pool piece or a
    /// Private block of the runtime's has no capture of its block: a load would take another
    /// block for it, at GPU addresses other than those the guest holds; and, with one error line
    /// too, where the GPU or its driver gives no block again at its address
    /// ([`crate::pool::BlockSource::replay_identity`]). [`Self::snapshot_check`]
    /// gives these refusals without stopping the device.
    ///
    /// Refused, with an error line, where its quiesce is ([`Self::quiesce`]).
    ///
    /// The snapshot's bytes go to `to` as they are read, the blocks' among them: refused where it
    /// takes no more, and what it took of a save refused is no snapshot.
    ///
    /// The device's quiesce is left as the save found it, so a host that did not quiesce the
    /// device first finds it running again whatever the answer, and one that did (QEMU's
    /// migration notifier) ends it itself.
    pub fn snapshot_save(&self, to: SnapshotWrite<'_>) -> Result<(), Refused> {
        entry::run(|| {
            let was_quiesced = self.device.is_quiesced();
            let saved = self.snapshot_save_quiesced(&mut Writer::new(to));
            if !was_quiesced {
                self.go_on();
            }
            saved
        })
    }

    /// [`Self::snapshot_save`], which leaves the device quiesced.
    fn snapshot_save_quiesced(&self, to: &mut Writer<'_>) -> Result<(), Refused> {
        entry::run(|| {
            let control = self.ending.upgrade().ok_or(Error::HostResources)?;
            let started = control.pool.now();
            // Asked once the rings stop, ahead of any readback, and the objects again once the
            // device is quiesced, for a create its lanes were still carrying out at the first ask.
            self.quiesce_rings()?;
            self.snapshot_refusals(&control)?;
            self.quiesce_device(Some(&control))?;
            self.refuse_held(&control, true)?;
            (control.device.settle_managed_copies())
                .map_err(|why| Refused::save(Error::Gpu, why))?;
            // An answer the device's flushes gave after its rings stopped, a release's among them,
            // may be handed to the control thread rather than posted: posted here, so the
            // completion ring's count the export reads holds it.
            self.quiesce_rings()?;
            let decoder = control.decoder();

            let replay_identity = control.private_blocks.replay_identity(Refused::save)?;
            let mut device_snapshot = Vec::new();
            let device_state = self.device.export_snapshot();
            let scanouts_used = device_state.scanouts_used;
            device_state.encode(&mut device_snapshot);
            let shared_pool = self
                .pool
                .as_ref()
                .map(|p| p.export_snapshot())
                .transpose()?;
            let private_blocks = control.private_blocks.export_snapshot()?;
            let id_chunks = decoder.export_id_chunks();

            let mut imports = decoder.imports(self.block_ranges(&control));
            let live_values = decoder
                .export_live_values(&control.device, &imports.ranges)
                .map_err(|why| Refused::save(Error::HostResources, why.to_owned()))?;
            let objects = (decoder.export_records(&imports))
                .map_err(|why| Refused::save(Error::HostResources, why))?;
            let textures = (decoder.texture_contents())
                .map_err(|why| Refused::save(Error::HostResources, why))?;

            // Every session was asked and stands still since the quiesce ([`Self::refuse_held`]).
            let paravirtual_videos = match control.vt.upgrade() {
                Some(vt) => vt.saved().ok_or_else(|| {
                    Refused::save(
                        Error::HostResources,
                        "an app is recording or playing a video that a suspend can't save: end it \
                         or quit the app, and suspend the VM again"
                            .to_owned(),
                    )
                })?,
                None => Vec::new(),
            };

            let mut surface_pages = std::mem::take(&mut imports.pages.blocks);
            surface_pages.append(&mut imports.surfaces.blocks);

            let snap = snapshot::VgpuSnapshot {
                device_snapshot,
                replay_identity,
                shared_pool,
                private_blocks,
                id_chunks,
                surface_pages,
                libraries: objects.libraries,
                shares: objects.shares,
                live_records: objects.records,
                storages: objects.storages,
                texture_contents: (textures.iter()).map(|&(of, _, info)| (of, info)).collect(),
                object_blocks: decoder.object_blocks(),
                command_zeros: (decoder.command_zeros())
                    .map_err(|why| Refused::save(Error::HostResources, why))?,
                dropped_commands: decoder.dropped_commands(),
                kept_commands: (decoder.kept_commands(&control.device))
                    .map_err(|why| Refused::save(Error::HostResources, why))?,
                next_identifier: control.device.next_unique_identifier(),
                displays: (control.presented.iter().zip(&control.colors))
                    .map(|(presented, staging)| snapshot::SavedDisplay {
                        surface: presented.surface_shown(&decoder),
                        color: DisplayColor::clone(&presented.color().1),
                        staging: staging.lock().clone(),
                    })
                    .collect(),
                early: control.early.saved(),
                live_values,
                paravirtual_videos,
            };
            let export_time = control.pool.now().saturating_duration_since(started);
            let n_caches = snap.live_values.surface_caches.len();
            let cache_bytes: usize = snap
                .live_values
                .surface_caches
                .iter()
                .map(|(_, b)| b.len())
                .sum();
            let (n_records, n_libraries) = (snap.live_records.len(), snap.libraries.len());
            let header = snap.encode();
            snapshot::VgpuSnapshot::read_back(&header, self.pool_starts())
                .map_err(|why| Self::not_whole(&why))?;
            to.header(&header)?;
            drop(header);
            let header = to.written;
            if scanouts_used {
                let (scanouts, length) = self.scanouts_memory(Refused::save)?;
                // SAFETY: the tail's `length` committed bytes, mapped while the device lives; the
                // device is quiesced and the guest stopped, so nothing writes them.
                to.memory(unsafe { std::slice::from_raw_parts(scanouts, length) })?;
            }
            let scanout_bytes = to.written - header;
            if let (Some(pool), Some(ps)) = (&self.pool, &snap.shared_pool) {
                pool.write_bytes(ps, to)?;
            }
            let pool_bytes = to.written - header - scanout_bytes;
            control
                .private_blocks
                .write_bytes(&snap.private_blocks, to)?;
            decoder.write_object_blocks(&snap.object_blocks, to)?;
            let private_bytes = to.written - header - scanout_bytes - pool_bytes;
            let ahead = to.written;
            snapshot::write_contents::<P>(&textures, to)?;
            let texture_bytes = to.written - ahead;
            to.raw(&snapshot::SNAPSHOT_END)?;
            log::info!(
                "snapshot_save done in {:.2}s (export={:.2}s): total={} B, header={header} B, records={n_records}, libraries={n_libraries}, scanouts={scanout_bytes} B, pool={pool_bytes} B, private={private_bytes} B, textures={} ({texture_bytes} B), unattached_caches={} ({:.1} MiB), objects: {}",
                control
                    .pool
                    .now()
                    .saturating_duration_since(started)
                    .as_secs_f64(),
                export_time.as_secs_f64(),
                to.written,
                snap.texture_contents.len(),
                n_caches,
                cache_bytes as f64 / (1024.0 * 1024.0),
                decoder.census(),
            );
            Ok(())
        })
    }

    /// Whether a save asked now ([`Self::snapshot_save`]) would pass the refusals the device's
    /// state answers without stopping it, for a host to refuse a save before it stops anything
    /// (QEMU's migration notifier, at a migration's setup): refused, with the save's error line,
    /// while the guest holds a GPU object or an IOSurface a load can't make again; and where a live
    /// pool piece or a Private block has no capture of its block. An early answer, not the
    /// authority: the guest may make an object after it, and the save asks every refusal again.
    /// Waits only for the locks of the state it reads: the guest's contexts' tables, the surface
    /// views', the pool's and the Private blocks'.
    pub fn snapshot_check(&self) -> Result<(), Refused> {
        entry::run(|| {
            let control = self.ending.upgrade().ok_or(Error::HostResources)?;
            self.snapshot_refusals(&control)
        })
    }

    /// The refusals of a save the device's state answers without stopping it
    /// ([`Self::snapshot_check`]), in the save's order, each with its error line.
    fn snapshot_refusals(&self, control: &GraphicsControl<P>) -> Result<(), Refused> {
        // First, as it holds whatever the guest does, and is the reason of the blocks' own.
        control.private_blocks.replay_identity(Refused::save)?;
        self.refuse_held(control, false)?;
        if let Some(pool) = &self.pool {
            pool.snapshot_check()?;
        }
        control.private_blocks.snapshot_check()
    }

    /// BAR 5's memory, its first byte and its length, for a save's read or a load's write: `refuse`
    /// says where the host has no memory for it.
    fn scanouts_memory(
        &self,
        refuse: fn(Error, String) -> Refused,
    ) -> Result<(*mut u8, usize), Refused> {
        let memory = self.device.scanouts_committed();
        (memory.and_then(|(first, length)| Some((first, usize::try_from(length).ok()?))))
            .ok_or_else(|| {
                refuse(
                    Error::HostResources,
                    "the host has no memory for the displays' pictures".to_owned(),
                )
            })
    }

    /// A load makes the guest's objects again from the records kept with them
    /// (`decode::record`): refused, with one error line naming how many of each kind, while the
    /// guest holds a GPU object no record makes again as the guest holds it or a pages block whose
    /// view does not come back at its address (`decode::imports`), sends a library, holds an
    /// IOSurface's block with no device cache a load gives it again
    /// (`decode::surface_cache::saved`), or has a session of VideoToolbox's paravirtual path open
    /// that a save can't write ([`paravirt::Host::unsavable_sessions`]), which it would send its
    /// next picture to after the load and find gone; ahead of the blocks' refusals.
    fn refuse_held(&self, control: &GraphicsControl<P>, quiesced: bool) -> Result<(), Refused> {
        Self::refuse_held_in(control, quiesced, || self.block_ranges(control))
    }

    /// [`Self::refuse_held`], `ranges` reading [`Self::block_ranges`].
    ///
    /// Of a device not quiesced the guest goes on: an app takes a block and makes a heap in it
    /// after the blocks were read and before the objects are, and the heap looks lost. So what
    /// the first reading refuses is read once more, blocks and objects, and only what both refuse
    /// is refused: what the first met was made before the second read its block, and what came
    /// since the first is not its to refuse. A quiesced device is read once.
    fn refuse_held_in(
        control: &GraphicsControl<P>,
        quiesced: bool,
        mut ranges: impl FnMut() -> Vec<(u64, u64)>,
    ) -> Result<(), Refused> {
        let decoder = control.decoder();
        let mut read = || {
            let imports = decoder.imports(ranges());
            let unmade = decoder.unmade_again(&imports);
            let videos = (control.vt.upgrade()).map_or_else(Vec::new, |vt| vt.unsavable_sessions());
            (unmade, imports.pages.lost, imports.lost_surfaces, videos)
        };
        let (mut unmade, mut lost, mut surfaces, mut videos) = read();
        let held = unmade.objects() > 0 || lost > 0 || !surfaces.is_empty() || !videos.is_empty();
        if !quiesced && held {
            let (later, lost_later, surfaces_later, videos_later) = read();
            unmade = unmade.still(later);
            lost = lost.min(lost_later);
            surfaces.retain(|block| surfaces_later.contains(block));
            videos.retain(|video| videos_later.contains(video));
        }
        let (mut census, surfaces) = (unmade.census(), surfaces.len());
        // Every one no save writes is refused, whatever its kind.
        for (_, kind) in videos {
            census.add_paravirtual(kind);
        }
        // One a lane is making is made once the device is quiesced; one whose bytes are still
        // coming is not.
        let library = quiesced && decoder.library_under_way();
        let objects = census.objects();
        if objects == 0 && lost == 0 && surfaces == 0 && !library {
            return Ok(());
        }
        // What the VM's user can do about it comes first, and what the guest holds after it.
        let user = census.advice(lost + surfaces);
        let kinds = if objects > 0 {
            format!(" ({census})")
        } else {
            String::new()
        };
        let lost = if lost > 0 {
            format!(" and {lost} block(s) of an app's own memory")
        } else {
            String::new()
        };
        let surfaces = if surfaces > 0 {
            format!(" and {surfaces} IOSurface(s)")
        } else {
            String::new()
        };
        let library = if library {
            " and a library still being sent"
        } else {
            ""
        };
        // The rules they are refused by, for whoever reads a report of it.
        let whys = if census.all_video() || objects == 0 {
            String::new()
        } else {
            format!(": {}", census.whys())
        };
        Err(Refused::save(
            Error::HostResources,
            format!(
                "{user}. The guest holds {objects} GPU object(s){kinds}{lost}{surfaces}{library}, \
                 which this build can't make again in a resumed VM{whys}"
            ),
        ))
    }

    /// Where the guest's Shared pool starts, in its physical addresses.
    fn pool_starts(&self) -> Option<u64> {
        self.pool_range().map(|range| range.physical_address)
    }

    /// The refusal of a save a load would refuse for `why`
    /// ([`snapshot::VgpuSnapshot::read_back`]), with its error line.
    fn not_whole(why: &str) -> Refused {
        log::error!(
            kind:% = why;
            "a load would refuse the finished snapshot: {why}"
        );
        // The tests have no log.
        #[cfg(test)]
        eprintln!("a load would refuse it: {why}");
        Refused::save(
            Error::HostResources,
            "a resumed VM could not make one of its apps' GPU objects again: quit some of its \
             apps, or shut it down instead"
                .to_owned(),
        )
    }

    /// The GPU ranges, each its first address and length, of the pool's pieces and the Private
    /// blocks, whose memory a save carries and a load takes again at its addresses.
    fn block_ranges(&self, control: &GraphicsControl<P>) -> Vec<(u64, u64)> {
        let mut ranges = control.private_blocks.gpu_ranges();
        ranges.extend(self.pool.iter().flat_map(Pool::gpu_ranges));
        ranges.retain(|&(first, _)| first != 0);
        ranges
    }

    /// A load gives the device the snapshot's objects and blocks and takes none away, so one into
    /// a device that holds any would leave the guest both, or drop a block the source still
    /// counts as given: refused, with one error line, while it holds an object, registered
    /// IOSurface pages, a pool piece or a Private block.
    fn refuse_used(&self, control: &GraphicsControl<P>) -> Result<(), Refused> {
        let (census, pages) = control.decoder().held_for_snapshot();
        let pool = self.pool.as_ref().is_some_and(Pool::holds_blocks);
        let private = control.private_blocks.holds_blocks();
        if census.objects() == 0 && !pages && !pool && !private {
            return Ok(());
        }
        Err(Refused::load(
            Error::HostResources,
            format!(
                "a guest already used this device: it holds {} GPU object(s), registered \
                 IOSurface pages: {pages}, pool pieces: {pool}, Private blocks: {private}",
                census.objects()
            ),
        ))
    }

    /// Loads a snapshot [`Self::snapshot_save`] wrote, whose bytes `from` gives in their order,
    /// into a device made for it in a new host process: the device's state, its displays plugged in
    /// as they were with their windows open, the pool's pieces and the Private blocks, each block
    /// taken again at its GPU address and given its bytes, the imports of the guest's own pages
    /// made again at theirs, and the guest's GPU objects made again, each of which has to answer
    /// what the guest read of it (the `snapshot` module's doc).
    /// Bytes that are not a snapshot, a snapshot whose guest's driver took a feature this device
    /// does not offer
    /// ([`reims_vgpu_graphics::Device::snapshot_unoffered`], with one error line naming the
    /// bits), one of a device with other displays
    /// ([`reims_vgpu_graphics::Device::snapshot_other_displays`]), one that has blocks into a
    /// device not made to load it ([`GraphicsConfig::loads_snapshot`]), a device that already holds a
    /// guest's objects or blocks (`refuse_used`), a snapshot saved on another GPU, driver or build
    /// of the library, with one error line naming the one that differs, and a quiesce refused
    /// ([`Self::quiesce`]), are refused with the device as it was; any later refusal leaves it quiesced, and a load that succeeds leaves it running.
    pub fn snapshot_load(&self, from: SnapshotRead<'_>) -> Result<(), Refused> {
        entry::run(|| {
            let mut from = Reader::new(from);
            let header = from.header()?;
            snapshot::VgpuSnapshot::of_this_version(&header)?;
            let snap = snapshot::VgpuSnapshot::decode(&header).ok_or_else(damaged)?;
            drop(header);
            let mut dev_slice: &[u8] = &snap.device_snapshot;
            let dev_snap = reims_vgpu_graphics::snapshot::DeviceSnapshot::decode(&mut dev_slice)
                .ok_or_else(damaged)?;
            if !dev_slice.is_empty() {
                return Err(damaged());
            }
            if let Some((lo_hi, ext)) = self.device.snapshot_unoffered(&dev_snap) {
                return Err(Refused::load(
                    Error::InvalidArgument,
                    format!(
                        "its guest's driver took feature bits {lo_hi:#x} and extended feature \
                         bits {ext:#x}, which this device does not offer"
                    ),
                ));
            }
            if let Some(why) = self.device.snapshot_other_displays(&dev_snap) {
                return Err(Refused::load(Error::InvalidArgument, why));
            }
            let control = self.ending.upgrade().ok_or(Error::HostResources)?;
            self.refuse_used(&control)?;
            (snap.whole(self.pool_starts()))
                .map_err(|why| GraphicsControl::<P>::not_made_again(&why))?;
            // The captures of the saved blocks mean something on the same GPU, driver and build
            // alone.
            let blocks = !snap.private_blocks.blocks.is_empty()
                || (snap.shared_pool.as_ref()).is_some_and(|pool| !pool.pieces.is_empty());
            if blocks && !self.awaits.blocks.load(Ordering::SeqCst) {
                return Err(Refused::load(
                    Error::InvalidArgument,
                    "the VM's graphics device was not made to load a suspended VM".to_owned(),
                ));
            }
            let here = control.private_blocks.replay_identity(Refused::load)?;
            if let Some(why) = snap.replay_identity.differs(&here) {
                return Err(Refused::load(Error::InvalidArgument, why));
            }

            // Keep device rings and VBLANK paused until full object table replay finishes.
            // Any error below returns without unquiescing so partial restores never report success.
            self.quiesce_rings()?;

            // Ahead of the displays, whose screens show what lies there.
            if dev_snap.scanouts_used {
                let (scanouts, length) = self.scanouts_memory(Refused::load)?;
                // SAFETY: as in the save; the guest has not run yet, and no display scans out of
                // BAR 5 before the device's state is loaded, below.
                from.memory(unsafe { std::slice::from_raw_parts_mut(scanouts, length) })?;
            }

            // What the device gave back since its start may lie at the address of a block until
            // the platform frees it (an import tried and given back, `pool::HostMemoryBlocks`).
            control.platform.free_given_back();
            // The guest's blocks first, before the device takes anything else of the GPU, which
            // could lie at the address of one ([`GraphicsConfig::loads_snapshot`]).
            match (&self.pool, &snap.shared_pool) {
                (Some(pool), Some(ps)) => pool.import_snapshot(ps, &snap.replay_identity.bytes)?,
                (None, Some(ps)) if !ps.pieces.is_empty() => {
                    return Err(Refused::load(
                        Error::HostResources,
                        "the VM was saved with a pool of GPU memory, and this device has none"
                            .to_owned(),
                    ));
                }
                _ => {}
            }
            control
                .private_blocks
                .import_snapshot(&snap.private_blocks, &snap.replay_identity.bytes)?;
            control
                .decoder()
                .take_object_blocks(&snap, &snap.replay_identity.bytes)?;
            // The creates of the guest's no-copy objects name blocks of the region.
            self.device.import_region_blocks(&dev_snap);
            on_driver_stack(|| control.replay_imports(&snap))??;
            self.awaits.blocks.store(false, Ordering::SeqCst);
            // Before anything of the host's takes a number the guest's objects had.
            let samplers: Vec<u32> = (snap.live_records.iter())
                .filter_map(|record| match record.number() {
                    Some(Number::SamplerIndex(index)) => Some(index),
                    _ => None,
                })
                .collect();
            if !control.device.hold_sampler_indices(&samplers) {
                return Err(Refused::load(
                    Error::HostResources,
                    "a number of one of the guest's sampler states is taken".to_owned(),
                ));
            }
            let states: Vec<(u64, u64)> = (snap.live_records.iter())
                .filter_map(|record| match record.number() {
                    Some(Number::UniqueIdentifier(id)) => Some((id, record.numbers[1])),
                    _ => None,
                })
                .filter(|&(_, resource_id)| resource_id != 0)
                .collect();
            if !control.device.hold_pipeline_ids(&states) {
                return Err(Refused::load(
                    Error::HostResources,
                    "a number of one of the guest's pipeline states is taken".to_owned(),
                ));
            }
            (control.device).unique_identifiers_from(snap.next_identifier);
            let video = self.awaits.video.lock().take();
            if let Some(video) = video {
                on_driver_stack(|| {
                    choose_video_caches(&control.decoder(), &*video, &control.reset_gate);
                })?;
            }

            self.device
                .import_snapshot(&dev_snap)
                .map_err(|_| Error::InvalidArgument)?;
            reims_vgpu_window::guest_resumed();
            self.open_awaited_windows(&dev_snap.displays);
            // A window of a display after display 0 opens at the guest's take or a later plug, each
            // of which uses BAR 5, and stays open across a reset.
            if dev_snap.scanouts_used {
                self.open_plugged_windows("the VM's load", &dev_snap.displays);
            }
            control.decoder().import_id_chunks(&snap.id_chunks);
            on_driver_stack(|| control.replay_objects(&snap))??;

            let n_surface_pages = snap.surface_pages.len();
            let n_records = snap.live_records.len();

            // The replay's zeroing of new buffers ends first, then the saved bytes are written.
            Self::gpu_idle(&control, Refused::load)?;
            if let (Some(pool), Some(ps)) = (&self.pool, &snap.shared_pool) {
                pool.read_bytes(ps, &mut from)?;
            }
            (control.private_blocks).read_bytes(&snap.private_blocks, &mut from)?;
            (control.decoder()).keep_commands_again(&control.device, &snap.kept_commands)?;
            (control.decoder()).read_object_blocks(
                &snap.object_blocks,
                &snap.dropped_commands,
                &mut from,
            )?;
            Self::gpu_idle(&control, Refused::load)?;
            {
                let decoder = control.decoder();
                let made = |of| decoder.holder_made_again(of);
                snapshot::read_contents::<P>(&snap.texture_contents, made, &mut from)?;
            }
            let mut end = [0; snapshot::SNAPSHOT_END.len()];
            from.raw(&mut end)?;
            if end != snapshot::SNAPSHOT_END {
                return Err(damaged());
            }

            {
                let decoder = control.decoder();
                decoder
                    .import_live_values(&control.device, &snap.live_values)
                    .map_err(|why| Refused::load(Error::HostResources, why.to_owned()))?;
                for qs in &dev_snap.queues {
                    let q = reims_vgpu_graphics::wire::RgfxQueueCreate::read_from_bytes(
                        &qs.create_bytes,
                    )
                    .map_err(|_| Error::InvalidArgument)?;
                    let watermark = qs.taken_seqno.max(qs.taken_buffer_seqno);
                    if watermark > 0 {
                        log::info!(
                            "restoring queue {:#x} watermark={watermark} (taken={} buf={})",
                            q.obj_id,
                            qs.taken_seqno,
                            qs.taken_buffer_seqno
                        );
                        decoder.restore_queue_watermark(q.obj_id, watermark);
                        control.presents.restore_finished(q.obj_id, watermark);
                    }
                }
                // Each display shows what it showed, through the colour it showed it through, as
                // if the guest presented it again.
                for (display, shown) in snap.displays.iter().enumerate() {
                    let iosurface_id = shown.surface;
                    let of = (control.presented.get(display)).zip(control.colors.get(display));
                    let (presented, staging) = of.ok_or(Error::InvalidArgument)?;
                    presented.color_again(shown.color.clone());
                    *staging.lock() = shown.staging.clone();
                    if iosurface_id != 0 {
                        let generation = decoder.surface_generation(iosurface_id);
                        let none = PresentAnswer::of_none();
                        control.present_surface(display, iosurface_id, generation, none);
                    }
                }
            }

            // Each stands still until the device goes on, below.
            if let Some(vt) = control.vt.upgrade() {
                let link: Arc<dyn paravirt::Link> =
                    Arc::new(GuestLink(self.device.vt_link(), Arc::default()));
                if !vt.restore(&snap.paravirtual_videos, &link, &GuestSurface::lent_again) {
                    return Err(Refused::load(
                        Error::HostResources,
                        "a video one of its apps was playing could not be made again".to_owned(),
                    ));
                }
            }

            // The memory the guest's first copies of its surfaces take, made while nothing of the
            // guest's is submitted: a driver may hold every submission for the whole of a make. Of
            // 32 makes of 20 ms or more after a resume, 23 came within 2 s of it, most at these
            // pieces, and held up command buffers for 55 to 190 ms (measured, 12-29). The save says
            // whether the device had any: a guest whose surfaces lie in place needs none.
            let clock = control.platform.clock();
            let began = clock.now_mono();
            if snap.live_values.copy_pieces {
                control.decoder().make_staging_pieces_now(&control.device);
            }
            let ready = !blocks || control.device.wait_shared_ready(SHARED_READY_WITHIN);
            // Last, as nothing makes memory now: on Linux a page's first touch beside a make can hold
            // up every thread that asks for the address space, the vCPUs among them, until the make
            // ends. In 37 resumes on a Radeon 780M the vCPUs stood so three times, for 68 to 80 ms,
            // about when the first copies wrote into these pieces (measured, 12-30). Left to those
            // copies where the platform still makes memory: a touch would wait for that make.
            if snap.live_values.copy_pieces && ready {
                control.decoder().map_staging_pieces();
            }

            log::info!(
                "snapshot_load summary: dev_queues={} surface_pages={} records={} presented={:?} events={} shared_events={} bufs={} caches={}, the first copies' memory {} in {} ms",
                dev_snap.queues.len(),
                n_surface_pages,
                n_records,
                snap.displays.iter().map(|d| d.surface).collect::<Vec<_>>(),
                snap.live_values.events.len(),
                snap.live_values.shared_events.len(),
                snap.live_values.buffers.len(),
                snap.live_values.surface_caches.len(),
                if snap.live_values.copy_pieces {
                    "made"
                } else {
                    "not needed"
                },
                clock
                    .now_mono()
                    .saturating_duration_since(began)
                    .as_millis(),
            );
            Self::gpu_idle(&control, Refused::load)?;
            for presented in &control.presented {
                presented.answers.loaded();
            }
            self.go_on();
            control.decoder().post_owed(&snap.shares);
            self.device.resumed();
            Ok(())
        })
    }
}

impl<P: ApiPlatform> Drop for GraphicsDevice<P> {
    /// The pool closes first, waiting for a `pool_add` or `pool_remove` its thread began, so that
    /// none begins once the release has begun; then the windows close, display 0's first, then the
    /// device ends, neither waiting (`reims-vgpu-graphics`'s `device`). The device no longer counts
    /// among those alive ([`GraphicsDevice::let_go_of_gpu`]).
    fn drop(&mut self) {
        // The host removed every piece of the pool before the release: the pool's thread ends,
        // past a host call it began before (the release waits for it), each block goes back to
        // the source once no thread of the device's holds it and the platform freed every import
        // of its bytes (`pool`'s keeps), and the source frees them; past the release's 5 s, one
        // still held stays out, and the source is kept to the exit.
        drop(self.pool.take());
        entry::run(|| {
            drop(std::mem::take(&mut *self.windows.lock()));
        });
        // The contexts' Private takes in flight end unanswered, and their workers go, each
        // giving back the block it was taking: none calls the source past the release.
        if let Some(control) = self.ending.upgrade() {
            control.private_blocks.close();
        }
        let ending: Weak<dyn std::any::Any + Send + Sync> = self.ending.clone();
        let mut ended = ENDING.lock();
        ended.retain(|state| state.strong_count() > 0);
        ended.push(ending);
        drop(ended);
        LIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

impl<P: ApiPlatform> GraphicsDevice<P> {
    /// Where no graphics device lives in the process, lets go of the GPU devices the platform
    /// keeps for it ([`ApiPlatform::let_go_of_devices`]): what the C API's release of the last
    /// one does, with [`LET_GO_BOUND`], so that no runtime device is live as the process exits
    /// (on NVIDIA's driver an exit with one live can end in `SIGSEGV` inside the driver's exit
    /// handler, `reims_vgpu_vulkan::let_go`). It waits, at most `bound`, for the ended devices'
    /// threads, their objects and their GPU work to let go of the GPU devices; a device callback
    /// still running holds them up, one blocked on a lock the caller holds until the bound. Past
    /// the bound it lets go of nothing, says what still held them in a warning, and answers it as
    /// `Err`. `Ok(false)` where a graphics device lives, letting go of nothing; `Ok(true)` once
    /// let go of. A device made after it runs on a new GPU device of the platform's.
    pub fn let_go_of_gpu(bound: std::time::Duration) -> Result<bool, String> {
        if LIVE.load(Ordering::SeqCst) != 0 {
            return Ok(false);
        }
        entry::run(|| {
            let let_go = P::process().let_go_of_devices(bound);
            let_go.map(|()| true).map_err(|held| held_up(bound, &held))
        })
    }

    /// Quiesces the process's platform ahead of its exit (core's `Platform::quiesce`), whether a
    /// graphics device lives or was released: what the C API's `rvg_quiesce_for_exit` does, as
    /// the last call of the host's before its exit, on the thread that then exits. Its answer is
    /// whether the host may then call `exit`. The library's threads park at their next step and the
    /// steps in progress on other threads are waited for; then, where a GPU device is still live,
    /// rt's threads end and its GPU work completes, and the process's GPU work after it is refused.
    /// Nothing is freed. True where the library keeps no GPU device (none was opened, or the
    /// release of the last graphics device let go of it, [`Self::let_go_of_gpu`]) and the steps
    /// ended in time; false where it keeps one, stopped or not, since rt supports no `exit` with a
    /// device live. False also where a step outlasted the wait, with a warning. On false the
    /// process's counts are written then (`reims_vgpu_vulkan::exit_gate::write_counts_ahead`),
    /// since the host ends with `_exit`, which runs no exit handler. Every wait ends by `bound`. A
    /// later call on the same thread answers at once, with the first answer.
    pub fn quiesce_for_exit(bound: std::time::Duration) -> bool {
        static ANSWER: OnceLock<bool> = OnceLock::new();
        entry::run(|| {
            *ANSWER.get_or_init(|| {
                late_frames::look();
                reims_vgpu_vulkan::rt_platform::variant_waits::look();
                let may_exit = P::process().quiesce(bound);
                if !may_exit {
                    reims_vgpu_vulkan::exit_gate::write_counts_ahead();
                }
                may_exit
            })
        })
    }

    /// Writes the process's degradation counts on stderr now, as a device's reset and the
    /// process's exit do (`reims_vgpu_vulkan::answer::write_counts`): the line of every kind
    /// counted since the process began, where any was and where it changed since it was last
    /// written, and the log's count of its repeated lines; then, as neither of those writes them,
    /// the answers the guest has waited for for a minute or more (`open_wait::say_standing`), the
    /// library's build line (`reims-vgpu: build <commit> on metal2vulkan <pin>`,
    /// `reims_vgpu_vulkan::stamp::line`), the lines of each window's late frames, where one showed
    /// frames ([`late_frames`]), and, where the ask before this one was from 2 to 60 s earlier, the
    /// pacing line of the span between them (`reims_vgpu_vulkan::pacing`). What the
    /// C API's `rvg_write_counts` does, for a host asked for them while its guest runs: QEMU's
    /// device's `x-write-counts` property, which `reims-ctl report` sets twice, 10 s apart, before
    /// it zips QEMU's log. It waits for no thread of the library's.
    pub fn write_counts() {
        entry::run(|| {
            reims_vgpu_vulkan::answer::write_counts();
            open_wait::say_standing();
            let build = reims_vgpu_vulkan::stamp::line();
            reims_vgpu_vulkan::core::logging::write_stderr(&build);
            // Ahead of the pacing line, which `reims-ctl report` waits for before it takes the log.
            late_frames::write();
            reims_vgpu_vulkan::pacing::write_at_ask();
        });
    }
}

/// The warning of a let-go that waited out its `bound` ([`GraphicsDevice::let_go_of_gpu`]), `held`
/// the platform's account of the devices still held: it names the ended graphics devices whose
/// decoder still lives, too. Logged, and answered.
fn held_up(bound: std::time::Duration, held: &str) -> String {
    let ending = (ENDING.lock().iter())
        .filter(|state| state.strong_count() > 0)
        .count();
    let decoders = match ending {
        0 => String::new(),
        n => format!(
            "the decoder of {n} ended graphics devices still lives (its threads, a callback \
             among them, its objects or their GPU work), and "
        ),
    };
    let line = format!(
        "the GPU device stays for the process: after {bound:?}, {decoders}{held} still held it"
    );
    log::warn!("{line}");
    line
}

/// The Metal decoder and the device handle it drives, shared by the device's [`Host`], which
/// feeds it ring 0's object lifecycle on each context's lane (`reims-vgpu-graphics`' device) and the
/// command queues' own rings' messages on their service threads. Each message is carried out on a
/// decoder of its own over the shared state ([`Decoders::sender`]), whose locks are each held for a
/// short section (`decode`'s module doc): no thread holds one across a command buffer's walk, so a
/// walk holds up neither ring 0 nor another queue. A command buffer's completion, which runs on a
/// GPU thread of its own, never touches the decoder: it only posts through the queue's poster.
struct GraphicsControl<P: ApiPlatform> {
    /// The decoder's state, which each message's decoder is made over, and which a doorbell's
    /// thread's answer reads with no decoder made ([`Self::answer_command_buffer`]).
    decoders: Decoders<P>,
    /// The GPU device it drives.
    device: P::Device,
    /// The host's side of VideoToolbox's paravirtual path, which the device's [`CallbackHost`]
    /// keeps: a save writes the sessions the guest has open there, and a load makes them again.
    vt: Weak<paravirt::Host>,
    /// The surface each display's pipe shows, shared with its window's sink, display `i`'s at
    /// index `i`.
    presented: Vec<Arc<Presented<P>>>,
    /// The presents waiting for the command buffers that write their surfaces.
    presents: Arc<PresentQueue<P>>,
    /// By queue id: the sinks a command queue's buffers are begun with, and the poster they were
    /// made for ([`Self::queue_sinks`]). An entry goes with its queue's destroy, its context's
    /// close or the device's reset.
    queue_sinks: RwLock<HashMap<u64, (CompletionPoster, Sinks)>>,
    /// The command buffers whose first ops came and which are not committed yet (`decode::early`).
    /// A buffer goes with its queue's destroy, its context's close and a reset too.
    early: EarlyBuffers<P>,
    /// Each display colour's `DISPLAY_COLOR` parts staged since the display's last present, which
    /// its next one takes (`color`): on the display's presents' lane, in ring order with them.
    /// Display `i`'s at index `i`.
    colors: Vec<Mutex<ColorStaging>>,
    /// The threads ring 0's pipeline and library creates compile on (`compile`, `make`).
    pool: CompilePool,
    /// The pipelines being compiled, from their create's hand-over to the pool to their store,
    /// which a command buffer naming one waits for.
    pending: Pending,
    /// The device's region (for the tests).
    #[cfg(test)]
    region: Arc<Region>,
    /// The thread ring 0's `ICB_CREATE`s are made on, in the order their lanes hand them over, off
    /// the lanes: the platform's make of a large buffer can take seconds (measured: about 24 s
    /// near 11.7 million commands on the Vulkan runtime on an RTX 5080), which would hold the
    /// process's later control messages ([`Self::start_icb`]).
    icb_worker: Worker,
    /// The indirect command buffers whose create was handed to [`Self::icb_worker`] and is not
    /// yet answered, by object id.
    icbs: Arc<Unsettled>,
    /// The no-copy buffers whose `BUFFER_OVER_PAGES` was handed to the surface worker and is not
    /// yet made ([`Self::start_over_pages`]): by their context ([`pages_context`]), and by their
    /// pages block's offset. The contexts whose GPU work may write pages being imported too, until
    /// they are ([`Self::hold_importers`]).
    pages_buffers: Arc<Unsettled>,
    /// Whether an import of the guest's pages may write bytes of them back as it found them
    /// (`ApiPlatform::imports_write_pages`), read once as the device is made.
    imports_write: bool,
    /// What the device's reset waits for ([`Self::reset`]): held shared by each message carried
    /// out off ring 0's threads, a queue's command buffer, create or destroy, from before it
    /// asks whether its poster is stale to its end, by each compile's and library make's store,
    /// and by each `SURFACE_PAGES` the surface worker carries out ([`Self::start_surface_pages`]);
    /// held alone by the reset. So a reset comes after everything of the guest's that
    /// began before it, as under one lock over the decoder, and whatever begins after it finds
    /// its poster stale (or its compile cancelled), and none of it outlives the reset. Ring 0's
    /// own messages are carried out in order with the reset: the device tells the host of it, on
    /// its control thread, once every message a lane began before it has returned.
    reset_gate: Arc<RwLock<()>>,
    /// The queues' command buffers walked and committed, from before each asks whether its poster
    /// is stale to its end, as long as it holds the reset gate ([`Self::begin_command_buffer`]):
    /// what the host's settle at the reset waits for ([`Self::settle_for_reset`]), as it cannot
    /// take the gate.
    walks: Arc<walks::Walks>,
    /// The platform, whose clock times the settle's waits ([`Self::settle_for_reset`]).
    platform: Arc<P>,
    /// The resets' settles begun (for the tests).
    #[cfg(test)]
    settles_begun: AtomicUsize,
    /// The reset's lines its settles wrote on stderr (for the tests).
    #[cfg(test)]
    reset_said: Mutex<Vec<String>>,
    /// What the reset's settle reads as the VideoToolbox sessions left, in place of the paravirtual
    /// host's ([`Self::sessions_ended`]): the tests' sessions, whose messages in hand end when the
    /// tests say.
    #[cfg(test)]
    sessions_left: Mutex<Option<SessionsLeft>>,
    /// The longest `COMMAND_BUFFER` message, in bytes, carried out on its queue's service thread
    /// where it would wait for nothing ([`Self::carry_out`]): [`INLINE_WALK_MAX`]; the tests that
    /// hold a walk to stand for a long one set it to 0, as a long buffer goes to its lane.
    inline_walk_max: AtomicUsize,
    /// The longest `COMMAND_BUFFER` message, in bytes, carried out on its queue's service thread
    /// where it would wait for nothing and its queue's ring holds nothing more
    /// ([`Self::carry_out`]): [`INLINE_WALK_ALONE_MAX`]; set to 0 with [`Self::inline_walk_max`]
    /// by the tests whose buffers go to their lanes.
    inline_walk_alone_max: AtomicUsize,
    /// The ledger of the contexts' blocks of the guest's Shared pool, where the device offers it
    /// (`POOL_TAKE`, `POOL_GIVE`, [`Self::take_pool_block`]).
    shared_pool: Option<PoolLedger>,
    /// The ledger of the contexts' Private blocks (`PRIVATE_TAKE`, `PRIVATE_GIVE`,
    /// [`Self::take_private_block`]): the host's picks of addresses until the device runs on
    /// metal2vulkan-runtime, whose Private blocks then fill it.
    private_blocks: PrivateBlocks,
    /// The pipeline creates waiting for their replies, timed for the counts line
    /// (`create_waits`): from their take ([`Self::handle_metal`]) to their reply's post.
    create_waits: create_waits::CreateWaits,
}

/// The longest `COMMAND_BUFFER` message, in bytes, that is walked and committed on its queue's
/// service thread where its commit would wait for nothing ([`GraphicsControl::carry_out`]): a
/// few dozen ops, whose walk takes about what a lane thread's wake does (about 2 us an op on the
/// Vulkan platform on an RTX 5080 laptop host, against 80 to 90 us a wake there), so a longer
/// buffer, a compositor's frame, goes to its lane and the queue's next buffers are taken beside
/// its walk.
const INLINE_WALK_MAX: usize = 2048;

/// The longest `COMMAND_BUFFER` message, in bytes, that is walked and committed on its queue's
/// service thread where its commit would wait for nothing and its queue's ring holds nothing
/// more as it is taken ([`GraphicsControl::carry_out`]): no buffer of the queue is there to be
/// taken beside its walk, so a lane's thread would be woken only to walk it while the service
/// thread sleeps. Over Geekbench 7.1's Metal compute pass on an RTX 5080 Laptop host, a compute
/// buffer longer than [`INLINE_WALK_MAX`] went from its begin to its walk's start on its lane in
/// 73.7 us at the mean and 90.3 at the median, most of it the lane thread's wake, where one walked
/// on the service thread started 3.0 us after its begin (4127 and 5655 buffers with copies of
/// their `Managed` bytes in; potluck job 62499's trace; measured). A walk of 2 to 8 KiB
/// took 51 to 72 us at the median there: about a wake, which is what a buffer the guest
/// publishes during the walk waits for its take, its commit coming after this one's in its turn
/// either way.
const INLINE_WALK_ALONE_MAX: usize = 8192;

/// A `COMMAND_BUFFER` message as its queue's service thread began it
/// ([`GraphicsDecoder::begin_taken`]), with its pre-pass where it hands one
/// ([`GraphicsControl::hand_prepass`]) and where the thread meant its walk to go: what
/// [`GraphicsControl::carry_out`] walks and closes.
/// What a queue's `COMMAND_BUFFER` holds to the end of its work ([`GraphicsControl::carry_out`]):
/// the reset gate, shared ([`GraphicsControl::reset_gate`]), and its place among the walks under
/// way ([`GraphicsControl::walks`]).
struct Carried {
    _gate: ArcRwLockReadGuard<RawRwLock, ()>,
    _walk: walks::Walk,
}

type BegunBuffer<P> = (
    RaiseResult<Result<Begun<P>, DecodeError>>,
    Option<Prepass<P>>,
    Walk,
);

/// Where a `COMMAND_BUFFER` message's queue's service thread meant its walk to go as it began
/// it ([`GraphicsControl::begin_command_buffer`]), and what the walk waits for first, for
/// [`GraphicsControl::carry_out`].
struct Walk {
    /// The lane's idle thread was woken for it as its turn was taken
    /// ([`GraphicsControl::goes_to_lane`]), the buffer not alone.
    to_lane: bool,
    /// Its message is [`INLINE_WALK_ALONE_MAX`] bytes at most, and the guest had published
    /// nothing behind it on its queue's ring as it was taken ([`QueueClaim::nothing_published`]).
    alone: bool,
    /// It runs no compute encoder, or its pre-pass found every dispatch it runs made
    /// (`decode::prepass`, "Whether every dispatch is made"): its walk waits for no make, nor
    /// for a stage's fill. False for one whose pre-pass runs on its lane ([`Walk::read_on_lane`]),
    /// which the service thread never walks whatever this says.
    made: bool,
    /// Its pre-pass runs as its job starts, on its lane, not on the queue's service thread
    /// ([`GraphicsControl::begin_command_buffer`]): it computes, and the service thread would not
    /// walk it whatever the pre-pass found ([`GraphicsControl::walks_here_if_made`]).
    read_on_lane: bool,
    /// The pipelines it names that were pending as it was begun ([`Pending::named_by`]), which its
    /// walk waits for on its lane ([`Pending::wait_on_lane`]); empty for most.
    awaited: Vec<u64>,
    /// Its count among its queue's buffers that wait for a compile, until that wait ends, or until
    /// its job does where it waits at a dispatch (`QueueCounts::compiles`); `None` for one that
    /// waits for none, or of the process that draws the display.
    compiling: Option<Arc<()>>,
}

/// A pipeline create compiled off its ring ([`GraphicsControl::compile`]): what its settling
/// needs of it once its make has run ([`GraphicsControl::settle`]).
#[derive(Clone, Copy)]
struct Creating {
    /// The pipeline's id.
    obj_id: u64,
    /// The create's seqno.
    seqno: u64,
    /// The clock of its table as the create was prepared ([`PipelineJob::seen_from`]).
    seen_from: u64,
    /// Its ticket, taken as its compile began ([`Pending::begin`]).
    ticket: Ticket,
}

impl Creating {
    /// The create `job` is of, its compile begun with `ticket`.
    fn of<P: Platform>(job: &PipelineJob<P>, ticket: Ticket) -> Creating {
        Creating {
            obj_id: job.obj_id,
            seqno: job.seqno,
            seen_from: job.seen_from,
            ticket,
        }
    }
}

/// The display's hold of the region block a surface's texture lies over, as a compositor holds
/// the IOSurface it shows: made as the present is taken ([`Presented::hold`]), and held by the
/// present until it is shown, by the display while it shows the texture, and by each window draw
/// of it until the draw has finished on the GPU, so the block's memory stays while any of them
/// may read it. A `BLOCK_RELEASE` of a block that meets the span is answered only once every hold
/// of it has gone ([`Presented::after_shown`]); where the block is a cached surface's, the display
/// first shows a copy of its own of what it shows, which lies in no block, and lets go of the
/// texture over the block ([`Presented::copy_shown`]).
pub(crate) struct DisplayHold {
    /// The block the texture lies in, its offset and size; `None` for one in none.
    span: Option<(u64, u64)>,
    /// Given when the hold goes.
    answers: Mutex<Vec<DrainAnswer>>,
    /// Whether every write of the bytes the texture reads is the platform's work, queued behind
    /// a window draw of it scheduled before ([`SurfacePresent`]'s `queued`): a draw of it
    /// then holds the presents' answers until it is scheduled, not until it has finished
    /// ([`DrawnPresents::after`]).
    queued: bool,
    /// The present's take and show, and its first draw's end, for the host's summary: a hold is
    /// one present's, made as it is taken ([`Presented::show`], [`DrawnPresents::after`]).
    stamps: summary::DrawStamps,
    /// The display handed the texture over: it no longer shows it, and a release of the block it
    /// lies in waits for its hold. At the release of a cached surface's block the display shows
    /// its own copy in the texture's place ([`Presented::shown_copied`]); a present that shows
    /// something else in place of a texture whose block's release waits ([`Presented::show`]),
    /// and a release of the block of a texture the display showed before
    /// ([`Presented::after_shown`]), hand it over too. A window's plane that still shows the
    /// texture takes it off at its next look, whether or not the window draws (`direct`, "A
    /// surface the display let go of").
    handed: AtomicBool,
    /// Whether the display shows the texture before its writers have finished on the GPU
    /// (`present`'s module doc, "Drawn behind its writers"): only the platform's queue may read it.
    unfinished: AtomicBool,
}

impl DisplayHold {
    /// A hold of no block: a present's of a texture that lies in none, or of the display's own
    /// copy ([`Presented::copy_shown`]).
    fn of_no_block() -> DisplayHold {
        DisplayHold {
            span: None,
            answers: Mutex::default(),
            queued: false,
            stamps: summary::DrawStamps::default(),
            handed: AtomicBool::new(false),
            unfinished: AtomicBool::new(false),
        }
    }

    /// Whether the texture's writers may still run on the GPU ([`DisplayHold`]'s `unfinished`).
    #[cfg_attr(
        all(not(test), not(target_os = "linux")),
        expect(dead_code, reason = "only Linux's window has a plane")
    )]
    pub(crate) fn unfinished(&self) -> bool {
        self.unfinished.load(Ordering::Acquire)
    }

    /// Whether the display handed the texture over ([`DisplayHold`]'s `handed`).
    #[cfg_attr(
        not(target_os = "linux"),
        expect(dead_code, reason = "only Linux's window has a plane")
    )]
    pub(crate) fn handed(&self) -> bool {
        self.handed.load(Ordering::Acquire)
    }

    /// Hands the texture over where a release waits for this hold, for a texture the display no
    /// longer shows ([`DisplayHold`]'s `handed`): whether it did. A release's wait for the hold
    /// is pushed before the release looks at what the display shows ([`Presented::after_shown`]),
    /// and a present replaces what the display shows before it asks this, so of the two, at
    /// least the later finds the other's work.
    fn hand_over_if_awaited(&self) -> bool {
        let awaited = !self.answers.lock().is_empty();
        if awaited {
            self.handed.store(true, Ordering::Release);
        }
        awaited
    }

    /// Whether the block it holds meets the `size` bytes at region offset `offset`.
    fn meets(&self, offset: u64, size: u64) -> bool {
        (self.span).is_some_and(|span| spans_meet(span, (offset, size)))
    }
}

/// Whether two spans of the region, each an offset and a size, share a byte.
fn spans_meet((a, a_size): (u64, u64), (b, b_size): (u64, u64)) -> bool {
    a < b.saturating_add(b_size) && b < a.saturating_add(a_size)
}

/// A display's holds of region blocks made and not yet gone ([`DisplayHold`]), each with its
/// block's span beside it, so that a look for a block takes no hold of its own: one let go of
/// last gives the hold's answers where it is let go of.
#[derive(Default)]
pub(crate) struct HeldBlocks(Mutex<Vec<HeldBlock>>);

/// A hold of [`HeldBlocks`], with the offset and size of the block it holds.
struct HeldBlock {
    span: (u64, u64),
    hold: Weak<DisplayHold>,
}

impl HeldBlocks {
    /// Keeps `hold`, of the block at `span`, until it goes.
    fn keep(&self, span: (u64, u64), hold: &Arc<DisplayHold>) {
        let mut held = self.0.lock();
        held.retain(|h| h.hold.strong_count() > 0);
        held.push(HeldBlock {
            span,
            hold: Arc::downgrade(hold),
        });
    }

    /// The holds of blocks that meet the `size` bytes at region offset `offset`.
    fn meeting(&self, offset: u64, size: u64) -> Vec<Arc<DisplayHold>> {
        let held = self.0.lock();
        (held.iter())
            .filter(|h| spans_meet(h.span, (offset, size)))
            .filter_map(|h| h.hold.upgrade())
            .collect()
    }

    /// Whether a hold of the block at region offset `block` lives: a present of a surface there
    /// waits or shows, or a draw of it has not finished on the GPU. Under a lock of its own
    /// alone, which nothing is let go of under, so it is asked with the surface caches' held.
    pub(crate) fn holds(&self, block: u64) -> bool {
        (self.0.lock().iter()).any(|h| h.hold.strong_count() > 0 && spans_meet(h.span, (block, 1)))
    }
}

impl Drop for DisplayHold {
    fn drop(&mut self) {
        if let Some((at, size)) = self.span {
            trail::record(
                trail::Kind::HoldEnded { size },
                trail::Held::at(None, Some(at)),
            );
        }
        for answer in self.answers.get_mut().drain(..) {
            answer();
        }
    }
}

/// A texture over a surface a present shows, with the display's view of it and its hold of its
/// block.
pub(crate) struct ShownTexture<P: Platform> {
    /// The texture.
    pub(crate) texture: P::Texture,
    /// The display's view of it, which every present of the texture shares ([`ShownView`]).
    view: Arc<ShownView<P>>,
    /// The hold of the block it lies in.
    hold: Arc<DisplayHold>,
}

impl<P: Platform> ShownTexture<P> {
    /// The size of the block it lies in, where it lies in one (the presents' late-show lines).
    pub(crate) fn block_len(&self) -> Option<u64> {
        self.hold.span.map(|(_, size)| size)
    }

    /// Whether every write of it is the platform's work ([`DisplayHold`]'s `queued`).
    pub(crate) fn queued(&self) -> bool {
        self.hold.queued
    }
}

/// A texture the display showed before ([`Presented`]'s `retired`).
struct RetiredTexture<P: Platform> {
    /// Its surface's id.
    id: u32,
    /// The texture.
    texture: P::Texture,
    /// The display's view of it.
    view: Arc<ShownView<P>>,
    /// The block it lies in, its offset and size, as its hold held it; `None` for one in none.
    span: Option<(u64, u64)>,
}

/// The texture the display shows, the display's view of it and the hold of its block
/// ([`Presented::shown`]).
pub(crate) type ShownRefs<P> = (
    <P as Platform>::Texture,
    Arc<ShownView<P>>,
    Arc<DisplayHold>,
);

/// The display's own view of a texture over a surface it shows: the whole texture in its own
/// pixel format, or for an 8-bit sRGB format in its unorm twin's ([`raw_view_format`]), which the
/// platform places at one of its own indices, never at one the guest places (on the Vulkan
/// platform, `rt_platform::texture`'s `OwnIndices`). The window's draws that sample the texture
/// (the present shaders' and the colour's) read it through this view (`sink`'s module doc, "The
/// display's view"): the texture's own index is the guest's, which goes
/// back to the guest's kext as the process that made the texture ends (a logout, a window
/// server's restart), and the next texture made at that index takes its element at once, which a
/// draw of the texture through its index would then read. Made at the first such draw of the
/// texture, and kept while the decoder holds the texture (its entry, `decode::tables`'s
/// `Entry::shown_view`) and while the display does (each [`ShownTexture`] of it), so a later
/// present of the texture makes nothing; let go of with the last of them, its index given back
/// by the platform's rule for its own indices.
pub(crate) struct ShownView<P: Platform>(OnceLock<P::Texture>);

impl<P: Platform> Default for ShownView<P> {
    fn default() -> Self {
        ShownView(OnceLock::new())
    }
}

impl<P: Platform> ShownView<P> {
    /// The view of `texture`, the texture this view is of, made at the first ask; `None`, with
    /// nothing kept, where the platform refuses it, so the next draw asks again.
    pub(crate) fn of(&self, texture: &P::Texture) -> Option<&P::Texture> {
        if let Some(view) = self.0.get() {
            return Some(view);
        }
        let view =
            texture.new_texture_view_for(Owner::Host, raw_view_format(texture.pixel_format()))?;
        // A lost device's lines name it so (`fault_walk::name_role`).
        fault_walk::name_role::<P>(Role::DisplayView, HostObject::Texture(&view));
        // A draw on another thread that made one first keeps its own: this one goes.
        Some(self.0.get_or_init(|| view))
    }

    /// The view made, if any (for the tests).
    #[cfg(test)]
    pub(crate) fn made(&self) -> Option<&P::Texture> {
        self.0.get()
    }

    /// Whether the view was made (the host's summary, `summary::kept`).
    pub(crate) fn is_made(&self) -> bool {
        self.0.get().is_some()
    }
}

/// The pixel format of the display's view of a texture of `format` ([`ShownView`]): an 8-bit sRGB
/// format's unorm twin (`BGRA8Unorm_sRGB` 81 to `BGRA8Unorm` 80, `RGBA8Unorm_sRGB` 71 to
/// `RGBA8Unorm` 70), so a pass that samples the surface reads its bytes as they are, undecoded,
/// as the display shows a scanout's; `format` itself for any other. Metal views a texture in its
/// sRGB sibling's format whatever its usage (`MTLTextureUsagePixelFormatView`: "Don't set this
/// option if your texture view only converts between linear space and sRGB"), and so does the
/// Vulkan platform, whose images list the sibling among their views' formats
/// (metal2vulkan-runtime's `view_formats`).
pub(crate) fn raw_view_format(format: u64) -> u64 {
    match format {
        81 => 80,
        71 => 70,
        other => other,
    }
}

/// What a present shows: a surface's texture (`None`: the scanout), by the surface's id, or what the
/// display shows already (`RGFX_PRESENT_KEEP`), with only its colour changed.
pub(crate) enum Shows<P: Platform> {
    /// The surface `id`'s texture, or the scanout for `None`.
    Surface(u32, Option<ShownTexture<P>>),
    /// What the display shows already.
    Kept,
}

/// A present shown before its writers finished ([`Presented::show_unfinished`]): its number among
/// the presents shown, its surface's hold, and that of the surface shown before.
type ShownUnfinished = (u64, Arc<DisplayHold>, Option<Arc<DisplayHold>>);

/// What a present's show takes, given back where nothing was shown.
type NotShown<P> = (Shows<P>, Option<ColorChange>, PresentAnswer);

/// The IOSurface the display pipe shows in place of the scanout (`PRESENT_SURFACE`): the texture
/// the decoder made over it, which the window's sink draws into the next drawable (`sink`), and
/// the presents' answers, given at the first refresh of the device's display after their show,
/// once no draw of the window that may read the surface of a present before them holds them: a
/// draw holds them until the guest's next write of that surface is queued behind it, or until it
/// has finished ([`PresentAnswers`], [`DrawnPresents::after`]). The window draws a present when
/// it is made, or once the GPU's queue has the work that writes it (`present`'s module doc, "Drawn
/// behind its writers"), and again where the window needs a frame (a new layout, the cursor): each
/// present is the guest's own, and none is batched or repeated by the GPU's work. The texture's block is
/// held until the next present, the device's reset or the device's end, and each draw of it until
/// it has finished ([`DisplayHold`]); the texture itself is let go of at the device's refresh
/// after the next present, or at its reset (`retired`). At the release of a cached surface's
/// block it shows, the display shows a copy of its own in place of the texture over the block,
/// and lets go of that texture on the let-go worker, the release answered after it
/// ([`Self::copy_shown`]): the copy, over no block, is let go of as any texture shown, and at the
/// next such release, so the display holds one at most.
pub(crate) struct Presented<P: Platform> {
    /// The texture shown; `None` shows the scanout.
    pub(crate) texture: Mutex<Option<ShownTexture<P>>>,
    /// The textures the display showed before, by their surface's id, with the display's views
    /// of them, let go of at the device's next refresh ([`Self::refreshed`]) or its reset: a
    /// present is shown on the platform's thread that runs its writer's completion handlers,
    /// which waits for nothing, and the release of a texture's last hold is the platform's work,
    /// which may wait (a driver that frees an import of the guest's pages).
    retired: Mutex<Vec<RetiredTexture<P>>>,
    /// The holds made and not yet gone, for a release to find those of its block, and for the
    /// surface caches, which move no image under one (`decode::surface_cache::shapes`, "A
    /// surface the display holds").
    holds: Arc<HeldBlocks>,
    /// The surface's IOSurface ID, 0 for none.
    surface_id: AtomicU32,
    /// How many times what it shows changed, the surface or the colour, which tells the host's
    /// reads that the display shows something else ([`Self::changed`]).
    changes: AtomicU64,
    /// The window while it is open: from its opening, at the device's start or its display's
    /// plug, to its display's unplug ([`GraphicsDevice::set_display_connected`]).
    window: Mutex<Option<Arc<Window>>>,
    /// A surface the sink could not draw was logged ([`Self::refuse_draw`]).
    refused: AtomicBool,
    /// The presents' answers, owed until the device's display shows them.
    answers: PresentAnswers<PresentAnswer>,
    /// The late frames of its window ([`late_frames`]).
    late: Arc<late_frames::LateFrames>,
    /// The last (surface, drawable) pixel formats logged.
    formats: Mutex<Option<(u64, u64)>>,
    /// The display's colour (`color`), and how many times a present or the reset changed it,
    /// which the sink's buffers of it are named by.
    color: Mutex<(u64, Arc<DisplayColor>)>,
    /// The command queue the display's copies of what it shows are made on at a release of a
    /// cached surface's block ([`Self::copy_shown`]), made at the first; `None` within where the
    /// platform made none. It runs no work but those copies.
    copies: OnceLock<Option<P::CommandQueue>>,
    /// The display's view of the copy it shows, or showed last, by which a release finds that
    /// copy among the textures it showed before (`retired`) ([`Self::copy_for_release`]).
    copy_view: Mutex<Weak<ShownView<P>>>,
    /// The presents not yet shown, and the display's number among theirs, once there are any.
    waits_in: OnceLock<(Weak<PresentQueue<P>>, usize)>,
    /// Whether its window draws a present behind its writers (`present`'s module doc, "Drawn
    /// behind its writers"): its frames go to the platform's queue, and its plane takes none.
    behind: AtomicBool,
}

/// For the tests: the timing lines' clock stays at 0.
#[cfg(test)]
impl<P: Platform> Default for Presented<P> {
    fn default() -> Self {
        Presented::new(
            Box::new(reims_vgpu_vulkan::core::platform::os::clock::MonoTime::default),
            0,
        )
    }
}

impl<P: Platform> Presented<P> {
    /// Nothing shown yet on display `display`: the scanout, with every colour stage off; the
    /// presents' timing lines read `now`, the platform's monotonic clock.
    fn new(now: compile::Now, display: usize) -> Self {
        Presented {
            texture: Mutex::new(None),
            retired: Mutex::default(),
            holds: Arc::default(),
            surface_id: AtomicU32::new(0),
            changes: AtomicU64::new(0),
            window: Mutex::new(None),
            refused: AtomicBool::new(false),
            formats: Mutex::new(None),
            answers: PresentAnswers::new(now),
            late: late_frames::LateFrames::new(display),
            color: Mutex::new((0, Arc::default())),
            copies: OnceLock::new(),
            copy_view: Mutex::new(Weak::new()),
            waits_in: OnceLock::new(),
            behind: AtomicBool::new(false),
        }
    }

    /// The presents of display `display` not yet shown wait in `queue`.
    pub(crate) fn waits_in(&self, queue: Weak<PresentQueue<P>>, display: usize) {
        let _ = self.waits_in.set((queue, display));
    }

    /// Whether the window draws a present behind its writers from now on: said by its render
    /// thread at each draw.
    pub(crate) fn draw_behind(&self, behind: bool) {
        self.behind.store(behind, Ordering::Release);
    }

    /// A present may be drawn behind its writers now: the window is asked for a frame, where it
    /// draws one so. Waits for nothing.
    pub(crate) fn ask_behind(&self) {
        if !self.behind.load(Ordering::Acquire) {
            return;
        }
        let window = self.window.lock().clone();
        if let Some(window) = window {
            window.new_frame();
        }
    }

    /// How many frames the window was asked for, where the display has one.
    pub(crate) fn frames_asked(&self) -> Option<u64> {
        (self.window.lock().as_ref()).map(|window| window.frames_asked())
    }

    /// The window's draw showed what the display had once `frames` were asked of it, so they ask for
    /// no other: a present asks for one as it may be drawn, and again as its writers finish where
    /// the draw had not come to it.
    pub(crate) fn frames_drawn(&self, frames: Option<u64>) {
        let window = self.window.lock().clone();
        if let (Some(window), Some(frames)) = (window, frames) {
            window.frames_drawn(frames);
        }
    }

    /// The window's render thread draws a frame now that goes to the platform's queue: the
    /// presents whose writers' work the GPU's queue has are shown first
    /// ([`PresentQueue::show_behind`]). How many frames were asked of it by then, all of which a
    /// draw answers that reads what the display shows after this ([`Self::frames_drawn`]). Called
    /// with none of the display's locks held.
    pub(crate) fn show_behind(&self) -> Option<u64> {
        if self.behind.load(Ordering::Acquire)
            && let Some((queue, display)) = self.waits_in.get()
            && let Some(queue) = queue.upgrade()
        {
            return queue.show_behind(*display);
        }
        self.frames_asked()
    }

    /// What the display shows changed: a present was shown, the colour was set, or a surface's
    /// texture was let go of with no copy to show in its place. Told once the change is made, so a
    /// read of the display (`read`'s module doc, "Which frame") that counted before it looks again.
    fn changed(&self) {
        self.changes.fetch_add(1, Ordering::Release);
    }

    /// The count of the changes ([`Self::changed`]).
    pub(crate) fn changes(&self) -> u64 {
        self.changes.load(Ordering::Acquire)
    }

    /// `texture`, over a surface whose present was taken, held for the display from now, with
    /// `view`, the display's view of it ([`ShownView`]): the block at `span` it lies in is not
    /// given back until the display is done with it ([`DisplayHold`]). `queued`: every write of
    /// the bytes it reads is the platform's work ([`DisplayHold`]'s `queued`). From now, a lost
    /// device's lines name the texture as a presented surface's, beside its guest id
    /// (`fault_walk::name_role`).
    fn hold(
        &self,
        texture: P::Texture,
        view: Arc<ShownView<P>>,
        span: Option<(u64, u64)>,
        queued: bool,
    ) -> ShownTexture<P> {
        fault_walk::name_role::<P>(Role::Presented, HostObject::Texture(&texture));
        let hold = Arc::new(DisplayHold {
            span,
            answers: Mutex::default(),
            queued,
            stamps: summary::DrawStamps::default(),
            handed: AtomicBool::new(false),
            unfinished: AtomicBool::new(false),
        });
        if let Some((at, size)) = span {
            self.holds.keep((at, size), &hold);
            trail::record(
                trail::Kind::HoldBegun { size },
                trail::Held::at(None, Some(at)),
            );
        }
        ShownTexture {
            texture,
            view,
            hold,
        }
    }

    /// `answer`, the answer to the release of the `size` bytes at region offset `offset`, given
    /// once every hold of a block that meets them has gone too ([`DisplayHold`]): `answer` itself
    /// where the display holds none. A hold of a texture the display no longer shows (a present
    /// came before the release) is handed over, and the window asked for a look: a plane that
    /// still shows the texture takes it off at that look, whether or not the window draws
    /// (`direct`, "A surface the display let go of").
    fn after_shown(&self, offset: u64, size: u64, answer: DrainAnswer) -> DrainAnswer {
        // Taken out of the list first: a hold whose other holders go meanwhile gives its answers
        // where it is let go of here, with no lock held.
        let held = self.holds.meeting(offset, size);
        if held.is_empty() {
            return answer;
        }
        let join = Arc::new(DisplayHold::of_no_block());
        join.answers.lock().push(answer);
        for hold in &held {
            let join = Arc::clone(&join);
            hold.answers.lock().push(Box::new(move || drop(join)));
        }
        // What the display shows, read once the waits are pushed: a present that replaces it
        // from here finds them, and hands its hold over itself ([`Self::show`]). Compared by
        // address alone: each hold compared lives, held in `held`.
        let shown = (self.texture.lock().as_ref()).map(|s| Arc::as_ptr(&s.hold));
        let mut handed = false;
        for hold in &held {
            if shown != Some(Arc::as_ptr(hold)) {
                hold.handed.store(true, Ordering::Release);
                handed = true;
            }
        }
        if handed {
            let window = self.window.lock().clone();
            if let Some(window) = window {
                window.look_now();
            }
        }
        drop(held);
        Box::new(move || drop(join))
    }

    /// The pixel size and format of the texture the display shows, where it lies in a block that
    /// meets the `size` bytes at region offset `offset` ([`DisplayHold`]): what a release of that
    /// block finds the display reading; `None` where it shows none such.
    fn shows_block(&self, offset: u64, size: u64) -> Option<(u64, u64, u64)> {
        let shown = (self.texture.lock().as_ref())
            .filter(|shown| shown.hold.meets(offset, size))
            .map(|shown| Handle::clone_ref(&shown.texture))?;
        Some((shown.width(), shown.height(), shown.pixel_format()))
    }

    /// Makes ready the display's copy of what it shows, `width` by `height` pixels of pixel format
    /// `format`, for the release of the cached surface's block it shows ([`Self::copy_shown`]):
    /// the display's copy queue, made at the first, and a texture of the display's own on `device`
    /// ([`COPY_USAGE`], [`COPY_STORAGE`]), returned; `None` where the platform made either not, and
    /// the release's copy shows the scanout. The copy the display showed before, where it keeps it
    /// still (`retired`), is let go of first, so the display keeps one copy at most. On the
    /// release's thread, which may wait: a copy is the display's own texture, over none of the
    /// guest's pages.
    fn copy_for_release(
        &self,
        platform: &P,
        device: &P::Device,
        (width, height, format): (u64, u64, u64),
    ) -> Option<P::Texture> {
        let copy_view = self.copy_view.lock().clone();
        let earlier: Vec<RetiredTexture<P>> = {
            let mut retired = self.retired.lock();
            let (copies, others) = (std::mem::take(&mut *retired).into_iter())
                .partition(|r| std::ptr::eq(Arc::as_ptr(&r.view), copy_view.as_ptr()));
            *retired = others;
            copies
        };
        if let Err(refusal) =
            reims_vgpu_vulkan::core::raise::refusals::refusing(move || drop(earlier))
        {
            log::warn!(
                kind:% = refusal;
                "the display's earlier copy was let go of at a release, and its release was \
                 refused: {refusal}"
            );
        }
        (self
            .copies
            .get_or_init(|| device.new_command_queue_for(Owner::Host)))
        .as_ref()?;
        let descriptor = platform.texture_descriptor(&TextureDesc {
            pixel_format: format,
            width,
            height,
            usage: COPY_USAGE,
            resource_options: Some(COPY_STORAGE),
            ..TextureDesc::default()
        });
        let made = refusing(|| Ok(device.new_texture_for(Owner::Host, &descriptor)));
        let texture = made.unwrap_or_else(|raise| {
            log::debug!(
                kind:% = raise;
                "the display's copy's texture, {width}x{height} of pixel format {format}, was \
                 refused: {raise}"
            );
            None
        })?;
        fault_walk::name_role::<P>(Role::Presented, HostObject::Texture(&texture));
        Some(texture)
    }

    /// A release's copy, once the writers of the released block have finished
    /// ([`GraphicsControl::release_block`]): where the display still shows a texture over the `size`
    /// bytes at region offset `at.0`, copies it, on the display's copy queue, into `made`, the
    /// texture made ready for it ([`Self::copy_for_release`]), and once the copy has finished
    /// shows the copy in its place ([`Self::shown_copied`]); shows the scanout instead where the
    /// copy's texture or queue was not made, the texture shown is not of the copy's size and
    /// format, the platform refused the copy or its command buffer failed, a lost device's among
    /// them ([`RELEASE_SHOWN_SCANOUT`]). Where the display shows something else by now (a present
    /// came), the copy is not made. `then` runs once what the display held over the block is let
    /// go of, on the let-go worker (`let_go`). The bound of the wait: the copy's command buffer,
    /// the one on its queue, completed or failed, behind the GPU's work committed before it.
    fn copy_shown(
        self: &Arc<Self>,
        made: Option<P::Texture>,
        at: (u64, u64),
        let_go: LetGoAfter,
        then: DrainAnswer,
    ) {
        let source = (self.texture.lock().as_ref())
            .filter(|shown| shown.hold.meets(at.0, at.1))
            .map(|shown| Handle::clone_ref(&shown.texture));
        let Some(source) = source else {
            let_go.submit(at.0, made, then);
            return;
        };
        let queue = (self.copies.get().and_then(Option::as_ref)).map(|queue| queue.clone_ref());
        let (Some(copy), Some(queue)) = (made, queue) else {
            drop(source);
            copy_not_shown("the platform made no texture or queue for it");
            self.shown_copied(at, None, None, let_go, then);
            return;
        };
        // Made for the texture shown at the release's ask: one of another size or format shown
        // since takes no copy of it.
        let size = |t: &P::Texture| (t.width(), t.height(), t.pixel_format());
        if size(&copy) != size(&source) {
            drop(source);
            copy_not_shown("the texture shown is not the one it was made for");
            self.shown_copied(at, None, Some(copy), let_go, then);
            return;
        }
        let target = Handle::clone_ref(&copy);
        let handed = Arc::new(Mutex::new(Some((copy, let_go, then))));
        let committed = refusing(|| {
            let Some(cb) = queue.command_buffer() else {
                return Ok(false);
            };
            let Some(blit) = cb.blit_encoder() else {
                return Ok(false);
            };
            let copy = BlitCmd::CopyTextureRegion {
                source_texture: &source,
                source_slice: 0,
                source_level: 0,
                source_origin: MtlOrigin::new(0, 0, 0),
                source_size: MtlSize::new(source.width(), source.height(), 1),
                destination_texture: &target,
                destination_slice: 0,
                destination_level: 0,
                destination_origin: MtlOrigin::new(0, 0, 0),
            };
            for command in [copy, BlitCmd::EndEncoding] {
                if !blit.encode(command).recorded() {
                    return Ok(false);
                }
            }
            let presented = Arc::clone(self);
            let finished = Arc::clone(&handed);
            cb.add_completed_handler(Box::new(move |info: CompletedInfo| {
                let Some((copy, let_go, then)) = finished.lock().take() else {
                    return;
                };
                if info.status == CommandBufferStatus::COMPLETED {
                    presented.shown_copied(at, Some(copy), None, let_go, then);
                } else {
                    copy_not_shown(&format!(
                        "its command buffer ended with status {:?} ({:?})",
                        info.status, info.error
                    ));
                    presented.shown_copied(at, None, Some(copy), let_go, then);
                }
            }));
            // The command buffer holds the two textures from its encode to its end: these go
            // before its commit, so no hold of this thread's outlives the release's answer.
            drop((source, target));
            cb.commit()?;
            Ok(true)
        });
        let why = match committed {
            Ok(true) => return,
            Ok(false) => {
                "the platform made no command buffer for it or refused the copy".to_owned()
            }
            Err(raise) => raise.to_string(),
        };
        // Not committed: its handler may never run, so whichever of the two comes first shows the
        // scanout.
        let unrun = handed.lock().take();
        if let Some((copy, let_go, then)) = unrun {
            copy_not_shown(&why);
            self.shown_copied(at, None, Some(copy), let_go, then);
        }
    }

    /// The display's copy over the `size` bytes at region offset `at.0` was made: shows `copy` in
    /// place of the texture over them, or the scanout where it is `None`, the copy not made
    /// ([`Self::copy_shown`]); `unused`, a copy not shown, goes too. The texture over them, the
    /// display's view of it, and each texture over them the display showed before and keeps still
    /// (`retired`), are handed to `let_go`, which lets go of them, the textures then the views,
    /// and then runs `then`; the display's hold of the block goes here, after the hand-over. Where
    /// the display no longer shows a texture over the block (a present came), nothing it shows
    /// changes: `copy` and `unused` are handed over alone. On the copy's completed handler's
    /// thread, which waits for nothing: whatever may wait goes to the let-go worker.
    fn shown_copied(
        &self,
        at: (u64, u64),
        copy: Option<P::Texture>,
        unused: Option<P::Texture>,
        let_go: LetGoAfter,
        then: DrainAnswer,
    ) {
        let (offset, size) = at;
        let view: Arc<ShownView<P>> = Arc::default();
        let next = copy.map(|texture| ShownTexture {
            texture,
            view: Arc::clone(&view),
            hold: Arc::new(DisplayHold::of_no_block()),
        });
        let showing_copy = next.is_some();
        let mut shown = self.texture.lock();
        let Some(old) = shown.take_if(|shown| shown.hold.meets(offset, size)) else {
            drop(shown);
            let_go.submit(offset, (next.map(|s| (s.texture, s.view)), unused), then);
            return;
        };
        *shown = next;
        drop(shown);
        if showing_copy {
            *self.copy_view.lock() = Arc::downgrade(&view);
            log::debug!(
                target: "reims_vgpu::graphics::shown",
                "the display shows its own copy of IOSurface {}, whose block was released",
                self.surface_id.load(Ordering::Acquire)
            );
        } else {
            let id = self.surface_id.swap(0, Ordering::AcqRel);
            self.changed();
            log::info!(
                "the display shows IOSurface 0 (was {id}; 0 is the scanout): its block was \
                 released and no copy of it was made"
            );
        }
        drop(view);
        let end = offset.saturating_add(size);
        let kept: Vec<RetiredTexture<P>> = {
            let mut retired = self.retired.lock();
            let (over, others) = (std::mem::take(&mut *retired).into_iter()).partition(|r| {
                r.span
                    .is_some_and(|(o, n)| o < end && offset < o.saturating_add(n))
            });
            *retired = others;
            over
        };
        let ShownTexture {
            texture,
            view,
            hold,
        } = old;
        // Before the look the window is asked for: a plane that still shows the texture takes it
        // off at that look, whether or not the window draws, so its hold goes within the route's
        // bound (`direct`, "A surface the display let go of").
        hold.handed.store(true, Ordering::Release);
        let_go.submit(offset, (texture, view, kept, unused), then);
        drop(hold);
        let window = self.window.lock().clone();
        if let Some(window) = window {
            window.new_frame();
            window.look_now();
        }
    }

    /// Shows `texture` (the surface `id`'s), or the scanout for `None`, or keeps what the display
    /// shows where `shows` is [`Shows::Kept`], with the colour stages `color` sets
    /// ([`DisplayColor::apply`]), and asks the window for a frame; `answer` is given at the vblank
    /// the display first shows it ([`PresentAnswers`]), or at once without a window to draw it (a
    /// headless device, or a window with no sink: [`PresentAnswers::answered_at_show`]), and the
    /// present's timing, from when it was `taken`, logged there at debug and counted in the host's
    /// summary. The hold of
    /// the texture shown before is returned, for the caller to let go of with no lock held: a
    /// release waiting for it may be answered there.
    #[must_use]
    fn show(
        &self,
        shows: Shows<P>,
        color: Option<ColorChange>,
        answer: PresentAnswer,
        taken: present::Taken,
    ) -> Option<Arc<DisplayHold>> {
        let (stamped, anew) = (Self::stamped(&shows), matches!(shows, Shows::Surface(..)));
        let (hold, handed) = self.shows_now(shows, color, taken);
        let window = self.window.lock().clone();
        match window {
            Some(window) => {
                let shown = self.answers.shown_as(answer, taken, anew);
                if let Some(stamped) = stamped {
                    stamped.stamps.shown(taken.at(), shown);
                }
                window.new_frame();
                window.await_frame(false);
                if handed {
                    window.look_now();
                }
            }
            None => self.answers.answered_at_show(answer, taken),
        }
        hold
    }

    /// [`Self::show`] of a surface's present, by the window's render thread as it is about to draw
    /// it, whose writers the GPU's queue has and may still run: its number among the presents
    /// shown, its surface's hold and that of the one shown before. Its answer waits for
    /// [`Self::finished`], and so does the word that the picture stands no more. Given back with
    /// nothing changed where no window draws it so.
    pub(crate) fn show_unfinished(
        &self,
        shows: Shows<P>,
        color: Option<ColorChange>,
        answer: PresentAnswer,
        taken: present::Taken,
    ) -> Result<ShownUnfinished, Box<NotShown<P>>> {
        let window = self.window.lock().clone();
        let of = match &shows {
            Shows::Surface(_, Some(shown)) => Some(Arc::clone(&shown.hold)),
            _ => None,
        };
        let (Some(window), Some(of)) = (window, of) else {
            return Err(Box::new((shows, color, answer)));
        };
        of.unfinished.store(true, Ordering::Release);
        let stamped = Self::stamped(&shows);
        let (hold, handed) = self.shows_now(shows, color, taken);
        let (shown, number) = self.answers.shown_unfinished(answer, taken);
        if let Some(stamped) = stamped {
            stamped.stamps.shown(taken.at(), shown);
        }
        if handed {
            window.look_now();
        }
        Ok((number, of, hold))
    }

    /// The writers of present `number`, whose surface `hold` holds, have finished: it is answered
    /// as one shown now ([`Self::show_unfinished`]).
    pub(crate) fn finished(&self, number: u64, hold: &DisplayHold) {
        hold.unfinished.store(false, Ordering::Release);
        self.answers.finished(number);
        self.await_frame(false);
    }

    /// The hold that keeps the show of `shows` for the summary's draws, where the summary is on.
    fn stamped(shows: &Shows<P>) -> Option<Arc<DisplayHold>> {
        match shows {
            Shows::Surface(_, Some(shown)) if summary::on() => Some(Arc::clone(&shown.hold)),
            _ => None,
        }
    }

    /// The display shows `shows`, of a present `taken` then, from now, through the colour stages
    /// `color` sets: the hold of the texture shown before, and whether a release of its block waits
    /// for it, so the window is to look.
    fn shows_now(
        &self,
        shows: Shows<P>,
        color: Option<ColorChange>,
        taken: present::Taken,
    ) -> (Option<Arc<DisplayHold>>, bool) {
        let anew = matches!(shows, Shows::Surface(..));
        if let Some(change) = color {
            let mut shown = self.color.lock();
            let mut next = DisplayColor::clone(&shown.1);
            next.apply(change);
            if next.is_identity() != shown.1.is_identity() {
                log::info!(
                    "the display's colour is {}",
                    if next.is_identity() {
                        "the identity again"
                    } else {
                        "no longer the identity: the window draws through it"
                    }
                );
            }
            *shown = (shown.0.wrapping_add(1), Arc::new(next));
        }
        if let Shows::Surface(_, Some(shown)) = &shows {
            reims_vgpu_vulkan::recorder::present(&shown.texture);
        }
        let hold = match shows {
            Shows::Kept => None,
            Shows::Surface(id, texture) => self.swap(id, texture),
        };
        self.changed();
        if anew {
            self.say_first_since_load(taken);
        }
        // The texture shown before, where a release of its block waits for it, is handed over
        // once the display no longer shows it, and the window asked for a look: a plane that
        // still shows it takes it off at that look, whether or not the window draws (`direct`,
        // "A surface the display let go of"). A present whose texture no release waits for asks
        // nothing more.
        let handed = hold
            .as_ref()
            .is_some_and(|hold| hold.hand_over_if_awaited());
        (hold, handed)
    }

    /// The display shows a picture of a present `taken` then: the first since the VM's load has a
    /// line, which tells a report how long the person looked at the picture of the save, and whether
    /// the guest was late with a new one or its drawing took long
    /// ([`PresentAnswers::first_since_load`]).
    fn say_first_since_load(&self, taken: present::Taken) {
        if let Some([came, shown]) = self.answers.first_since_load(taken) {
            log::info!(
                "the guest's first picture since the VM's load is shown {} ms after the load ended: \
                 the guest presented it after {} ms",
                shown.as_millis(),
                came.as_millis()
            );
        }
    }

    /// The display shows `texture` (the surface `id`'s), or the scanout for `None`: the hold of
    /// the texture shown before, for [`Self::show`]'s caller. That texture is retired with the
    /// display's view of it, let go of at the next refresh (`retired`).
    fn swap(&self, id: u32, texture: Option<ShownTexture<P>>) -> Option<Arc<DisplayHold>> {
        let previous = self.surface_id.swap(id, Ordering::AcqRel);
        // A guest that draws into a few IOSurfaces in turn (WindowServer's three) changes the
        // surface shown at every present, so each change is a debug line of its own target, which
        // a run that counts the display's flips names (`reims_vgpu::graphics::shown=debug`); only
        // a change between the scanout and a surface is an info line too.
        if previous != id && (previous == 0 || id == 0) {
            log::info!("the display shows IOSurface {id} (was {previous}; 0 is the scanout)");
        } else if previous != id {
            log::debug!(
                target: "reims_vgpu::graphics::shown",
                "the display shows IOSurface {id} (was {previous}; 0 is the scanout)"
            );
        }
        let shown = std::mem::replace(&mut *self.texture.lock(), texture);
        let (shown, hold) = shown
            .map(|s| ((s.texture, s.view, s.hold.span), s.hold))
            .unzip();
        if let Some((texture, view, span)) = shown {
            self.retired.lock().push(RetiredTexture {
                id: previous,
                texture,
                view,
                span,
            });
        }
        hold
    }

    /// Lets go of the textures the display showed before (`retired`), each with the display's
    /// view of it in a refusal scope: one may be the last hold of a closed context's, so a
    /// release the platform dies at is refused, logged, and the display goes on. `at` names the
    /// event, for the log line.
    fn let_go_of_retired(&self, at: &str) {
        let retired = std::mem::take(&mut *self.retired.lock());
        for RetiredTexture {
            id, texture, view, ..
        } in retired
        {
            if let Err(refusal) =
                reims_vgpu_vulkan::core::raise::refusals::refusing(move || drop((texture, view)))
            {
                log::warn!(
                    kind:% = refusal;
                    "the texture of IOSurface {id} was let go of at {at}, and its release was \
                     refused: {refusal}"
                );
            }
        }
    }

    /// The display's colour, and the count of its changes, which names it.
    pub(crate) fn color(&self) -> (u64, Arc<DisplayColor>) {
        let color = self.color.lock();
        (color.0, Arc::clone(&color.1))
    }

    /// The display's colour is `color`, a saved display's, at a load.
    fn color_again(&self, color: DisplayColor) {
        {
            let mut shown = self.color.lock();
            *shown = (shown.0.wrapping_add(1), Arc::new(color));
        }
        self.changed();
        let window = self.window.lock().clone();
        if let Some(window) = window {
            window.new_frame();
        }
    }

    /// The device's reset: the display shows the scanout, which the reset keeps, in place of any
    /// surface, whose texture is let go of in a refusal scope, as are those retired before it
    /// (`retired`), with every colour stage off; the
    /// answers still owed are given as they come, and dropped, as each is of a present taken
    /// before the reset. The scanout is the guest's own pixels, still in the region, but the
    /// colour is what the transactions of a display pipe the reset ended set: kept, a reset in the
    /// middle of a fade would leave the window black, with no transaction left to undo it. The
    /// guest's next transaction that sets a stage sets it again.
    fn reset(&self) {
        {
            let mut color = self.color.lock();
            *color = (color.0.wrapping_add(1), Arc::default());
        }
        self.let_go_of_retired("the device's reset");
        let previous = self.surface_id.swap(0, Ordering::AcqRel);
        let shown = self.texture.lock().take();
        self.changed();
        let (shown, hold) = shown.map(|s| ((s.texture, s.view), s.hold)).unzip();
        if let Err(refusal) =
            reims_vgpu_vulkan::core::raise::refusals::refusing(move || drop(shown))
        {
            log::warn!(
                kind:% = refusal;
                "the texture of IOSurface {previous} was let go of at the device's reset, and its \
                 release was refused: {refusal}"
            );
        }
        drop(hold);
        let window = self.window.lock().clone();
        if let Some(window) = window {
            window.new_frame();
        }
    }

    /// The window draws the latest present: the presents shown after it are answered once the
    /// draw lets go of them, as it is scheduled or has finished ([`DrawnPresents::after`]), or
    /// once it is dropped undone.
    pub(crate) fn drawn(self: &Arc<Self>) -> DrawnPresents<P> {
        self.drawing(self.answers.drawn())
    }

    /// [`Self::drawn`], where present `latest` is still the latest shown
    /// ([`PresentAnswers::drawn_if`]).
    fn drawn_if(self: &Arc<Self>, latest: Option<u64>) -> Option<DrawnPresents<P>> {
        self.answers.drawn_if(latest).map(|d| self.drawing(d))
    }

    /// What a draw holds that took `drawing`.
    fn drawing(self: &Arc<Self>, drawing: Drawing) -> DrawnPresents<P> {
        DrawnPresents {
            answers: HeldAnswers {
                presented: Arc::clone(self),
                drawing,
                how: LetGo::Finished,
            },
            hold: None,
        }
    }

    /// The surface the display shows, for a save: 0 where it shows the scanout, or a surface over
    /// which `decoder` holds no texture any more, whose copy no load shows.
    fn surface_shown(&self, decoder: &GraphicsDecoder<P>) -> u32 {
        let id = self.surface_id.load(Ordering::Acquire);
        if self.shows_surface() && !decoder.surface_textures(id).is_empty() {
            id
        } else {
            0
        }
    }

    /// Whether the display shows a presented surface's texture in place of the scanout.
    pub(crate) fn shows_surface(&self) -> bool {
        self.texture.lock().is_some()
    }

    /// The texture shown, the display's view of it and the hold of its block, for a window draw
    /// of it; `None` for the scanout.
    pub(crate) fn shown(&self) -> Option<ShownRefs<P>> {
        (self.texture.lock().as_ref()).map(|s| {
            let texture = Handle::clone_ref(&s.texture);
            (texture, Arc::clone(&s.view), Arc::clone(&s.hold))
        })
    }

    /// A refresh of the device's display, on its refresh thread, its grid's period `period`: the
    /// presents it now shows are answered, then the textures it showed before them are let go of
    /// (`retired`).
    fn refreshed(&self, period: std::time::Duration) {
        self.answers.refreshed(period);
        self.let_go_of_retired("a refresh");
    }

    /// The display's next frame has waited for some seconds, or waits no more: its window is told
    /// ([`Window::await_frame`]), where it has one.
    fn await_frame(&self, waits: bool) {
        let window = self.window.lock().clone();
        if let Some(window) = window {
            window.await_frame(waits);
        }
    }

    /// The presents shown are answered and the textures shown before them let go of, as at a
    /// refresh ([`Self::refreshed`]), for a save, whose display's refreshes have stopped.
    fn answer_stopped(&self) {
        self.answers.answered_stopped();
        self.let_go_of_retired("a save");
    }

    /// The sink draws a surface of pixel format `surface` into a drawable of `drawable`: logged
    /// when the pair changes.
    pub(crate) fn seen_format(&self, surface: u64, drawable: u64) {
        let mut formats = self.formats.lock();
        if *formats != Some((surface, drawable)) {
            *formats = Some((surface, drawable));
            log::info!(
                "the presented IOSurface's texture has pixel format {surface}, the window's \
                 drawable {drawable}"
            );
        }
    }

    /// The platform refused what a draw of a surface of pixel format `surface` into a drawable of
    /// `drawable` takes (a pipeline, a buffer, the pass): logged once.
    pub(crate) fn refuse_draw(&self, surface: u64, drawable: u64) {
        if !self.refused.swap(true, Ordering::AcqRel) {
            log::warn!(
                "the platform refused the draw of the presented IOSurface's texture (pixel \
                 format {surface}) into the window's drawable (pixel format {drawable}): the \
                 scanout shows instead until a later draw goes through"
            );
        }
    }
}

/// What a window's draw holds ([`DrawnPresents::after`]): the answers of the presents shown after
/// the latest one when it began, whose surface it may read ([`PresentAnswers::drawn`]), and the
/// hold of the block of the surface it draws. Both go where it is dropped before its commit.
pub(crate) struct DrawnPresents<P: Platform> {
    /// The answers it holds.
    answers: HeldAnswers<P>,
    /// The hold of the block of the surface the draw reads, where it reads one.
    hold: Option<Arc<DisplayHold>>,
}

/// The answers a window's draw holds ([`DrawnPresents`]), let go of as they drop.
struct HeldAnswers<P: Platform> {
    /// Where they are answered.
    presented: Arc<Presented<P>>,
    /// The presents the draw took, and the answers it holds.
    drawing: Drawing,
    /// How the draw let go of them, for their timing lines: [`LetGo::Finished`] but where its
    /// scheduled handler lets go of them.
    how: LetGo,
}

impl<P: Platform> Drop for HeldAnswers<P> {
    fn drop(&mut self) {
        let drawing = std::mem::take(&mut self.drawing);
        self.presented.answers.let_go(drawing, self.how);
    }
}

impl<P: Platform> DrawnPresents<P> {
    /// The draw reads the surface whose block `hold` holds, where it reads one: it holds it until
    /// it has finished.
    pub(crate) fn over(mut self, hold: Option<Arc<DisplayHold>>) -> Self {
        self.hold = hold;
        self
    }

    /// The number of the latest present shown when the draw began, whose surface or a later
    /// one's it reads, and how many presents it took ([`present::Drawing::latest`]), for the
    /// window's line of the shown frame's middle row (`sink`'s module doc).
    pub(crate) fn latest(&self) -> (Option<u64>, u64) {
        self.answers.drawing.latest()
    }

    /// The draw showed the surface on the window's plane, with no command buffer of its own
    /// (`direct`): the answers it holds go at once, as a draw's go at its scheduling, the
    /// compositor reading the surface in the guest's next write's place no sooner than the guest
    /// could (`direct`'s module doc, "Answers"). The block's hold is the plane's to keep, until
    /// the compositor releases the surface.
    #[cfg(target_os = "linux")]
    pub(crate) fn shown_on_plane(self) {
        let DrawnPresents { mut answers, hold } = self;
        answers.how = LetGo::Scheduled;
        drop((answers, hold));
    }

    /// Lets go of what the draw holds as `command_buffer`, the draw, which reads the surface,
    /// runs, through its handlers. Called before its commit; where a handler is refused, or the
    /// buffer is never committed, what it holds goes as if it had finished.
    ///
    /// The surface's block goes once the draw has finished on the GPU, its last read of the
    /// block's memory: a completed handler holds it.
    ///
    /// The answers go once the draw is scheduled, in its scheduled handler, where every write of
    /// the surface is the platform's work ([`DisplayHold`]'s `queued`: a device cache's), or
    /// where it reads none. The guest writes a surface again only once an answer the draw held
    /// has freed it (`present`'s module doc), so the write is committed after the draw's
    /// scheduling, and runs after the draw on the GPU, by the rule of the platform's queue: rt
    /// submits every command queue's work, the sink's queue's ([`sink::ScanoutDraw`]'s
    /// `queue`) as the guest's and the caches' transfer queue's, to its device's one `VkQueue`
    /// in commit order, from one thread, each command buffer's segments ending with a global
    /// memory barrier that runs every later command after its own (metal2vulkan-runtime's
    /// docs, "Queues, command buffers and events"); and the draw, which presents the window's
    /// drawable (`rt_window`), is never held in a group, and is scheduled only once its
    /// submission has passed `vkQueueSubmit2` (the docs, "Presenting"), so a command buffer
    /// committed after it goes in a later submission. The swapchain's presents go on the device's
    /// one `VkQueue` too, under the lock every submission of rt's takes. `reims-vgpu-vulkan`'s
    /// `rt_platform::command` test `work_committed_after_a_scheduling_runs_after_it_on_vulkan`
    /// fails where the sink's queue and the guest's stop sharing that order. Where a write of
    /// the surface may go around the queue (the guest's CPU writing the pages or the copy the
    /// texture lies over, the host's video writing a cache), the answers go once the draw has
    /// finished, with the block.
    ///
    /// Where the host's summary is on, the completed handler of a draw that reads a surface and
    /// completed stamps its end in the surface's hold, for the summary's draws
    /// ([`summary::DrawStamps`]).
    pub(crate) fn after(self, command_buffer: &P::CommandBuffer) {
        let DrawnPresents { answers, hold } = self;
        // The draw's end, for the summary's draws, where it reads a surface and the summary is
        // on: the clock its present's take and show were read on.
        let clock = (hold.is_some() && summary::on()).then(|| Arc::clone(&answers.presented));
        let held = !answers.drawing.is_empty();
        let at_scheduling = hold.as_ref().is_none_or(|hold| hold.queued);
        let answers = if held && at_scheduling {
            // rt's one queue (above): the guest's next write of the surface runs after the draw.
            let let_go = move || {
                let mut answers = answers;
                answers.how = LetGo::Scheduled;
                drop(answers);
            };
            command_buffer.add_scheduled_handler(Box::new(let_go));
            None
        } else {
            held.then_some(answers)
        };
        if answers.is_none() && hold.is_none() {
            return;
        }
        let finished = Box::new(move |info: CompletedInfo| {
            if let (Some(clock), Some(hold)) = (&clock, &hold)
                && info.status == CommandBufferStatus::COMPLETED
            {
                hold.stamps.drawn(clock.answers.now());
            }
            drop((answers, hold));
        });
        command_buffer.add_completed_handler(finished);
    }
}

/// Why a load did not make an object again.
struct NotMade {
    why: String,
    /// Whether the GPU's or the host's memory ran out.
    memory: bool,
}

impl From<String> for NotMade {
    fn from(why: String) -> NotMade {
        NotMade { why, memory: false }
    }
}

impl<P: ApiPlatform> GraphicsControl<P> {
    /// The device made the command queue `poster` posts for, before its create is answered
    /// ([`Host::queue_made`]): what its ring publishes bounds what a present waits for of it, and
    /// what a buffer of another queue waits for of it (`surface_order`, `commit_order`), from
    /// before the guest can name its buffers, however late its service thread has the decoder make
    /// its handle; and whether the device's reset ended it says what the settle at a reset sets of
    /// its surface timeline ([`Self::settle_for_reset`]). Nothing of a queue the device's reset
    /// ended.
    fn queue_made(&self, poster: &CompletionPoster) {
        let Some(queue) = poster.queue_obj_id() else {
            return;
        };
        let _carried = self.reset_gate.read();
        if poster.stale() {
            return;
        }
        self.presents.queue_made(queue, poster.clone());
        let ring = poster.clone();
        let decoder = self.decoder();
        decoder.surface_order_queue_made(queue, Arc::new(move || ring.published_seqno()));
        let ring = poster.clone();
        decoder.queue_buffers_made(queue, Arc::new(move || ring.published_buffer_seqno()));
        let ring = poster.clone();
        decoder.surface_order_reset_ends(queue, Arc::new(move || ring.stale()));
    }

    /// Takes every object of context `context` (its process closed the device or died) out of
    /// the decoder's tables, with the surfaces' entries whose objects went with them, and lets go
    /// of them on the decoder's close worker, so the context's lane is done with the close, and
    /// the jobs of other lanes that wait for it go on, while the platform lets them go. `answer`
    /// is given once they are let go of and every command buffer of the context the decoder has
    /// begun has finished: the kext then gives the context's blocks, texture resource ids and GPU
    /// addresses out again. A command buffer posted on a ring and not yet begun is not waited for.
    /// After the GPU's loss the kext is told to keep them ([`or_lost`]).
    fn close_context(&self, context: u32, answer: CompleteAnswer) {
        // Its waits' ends and its frees, for a slow answer's line (`slow_answers`).
        let marks = Arc::new(CloseMarks::asked());
        let owed = open_wait::owed("close", move || {
            format!(
                "context {context}'s close waits for its command buffers, or its objects' release"
            )
        });
        // After its no-copy buffers being made, so none lands in the table its close empties.
        self.pages_buffers.wait(pages_context(context));
        marks.pages();
        entry::run(|| {
            let decoder = self.decoder();
            // Before its compiles end, so a command buffer that waited for one, and now finds no
            // pipeline, is known as a closed context's ([`Self::report`]).
            decoder.mark_closed(context);
            // Its compiles first, so none stores a pipeline in the table its close empties.
            self.pending.cancel_context(context);
            let (dropped, closed) = decoder.close_guest_tables(&self.device, context);
            self.pool.context_closed(context);
            self.presents.context_gone(context);
            self.queue_sinks
                .write()
                .retain(|&queue, _| decode::context_of(queue) != context);
            // The command buffers its processes were still encoding, before its blocks go: what is
            // recorded of them names some.
            self.early.close(context);
            // Its blocks of the Shared pool go back to it once its command buffers have finished,
            // before the kext hears of the close's end.
            let gone = (self.shared_pool.as_ref())
                .map(|ledger| (ledger.clone(), ledger.context_closed(context)));
            // And so do its Private blocks.
            let private = self.private_blocks.clone();
            let private_gone = private.context_closed(context);
            let m = Arc::clone(&marks);
            let device = self.device.clone_ref();
            let drain = decoder.drain_context(
                context,
                true,
                Box::new(move || {
                    drop(owed);
                    let drained = host_time();
                    let mut shared = Freed::default();
                    if let Some((ledger, gone)) = gone {
                        shared.blocks = gone.len();
                        ledger.free(&gone);
                    }
                    let shared_freed = host_time();
                    // rt's release of its Private blocks, apart from the ledger's free.
                    let releasing = private.free(&private_gone);
                    let ledger = host_time();
                    let freed = Freed {
                        blocks: releasing.blocks(),
                        bytes: releasing.bytes(),
                    };
                    drop(releasing);
                    let split = m.split(CloseFrees {
                        drained,
                        shared,
                        shared_freed,
                        ledger,
                        released: host_time(),
                        private: freed,
                    });
                    let status = or_lost::<P>(&device, RGFX_STATUS_OK);
                    answering(split, || answer.answer(status));
                }),
            );
            marks.closed();
            let m = Arc::clone(&marks);
            decoder.let_go_later(closed, drain, move |closed| {
                m.letting_go(closed.objects(), || closed.let_go());
            });
            log::info!("context {context} closed: {dropped} objects dropped");
        });
    }

    /// The device's reset, on the thread that resets it, before the reset returns
    /// (`Host::reset_settles`, which a reset made inside the device's raise does not ask for): so
    /// none of the guest's work begun before the reset writes the guest's memory after it, as a
    /// GPU's reset stops its DMA.
    ///
    /// - It first cuts short every wait the control thread's reset cuts short, as that one does:
    ///   the waits for other queues' buffers and their events ([`Decoders::resetting`]), for a
    ///   compile outside the process ([`GpuDevice::reset_begins`]), and for a pipeline still
    ///   compiling ([`Pending::resetting`]). Every event the guest's command buffers could wait
    ///   for is set past every value, and each surface timeline of a queue the reset ended to
    ///   what they wait for of it ([`GraphicsDecoder::release_waits_for_reset`]).
    /// - Then it waits for the queue walks begun before the reset to end ([`Self::walks`]), each
    ///   having committed its work, and sets the events and timelines again, for those the walks
    ///   made or waited for meanwhile.
    /// - Then it waits until every command buffer committed before then has completed and run its
    ///   completed handlers ([`GpuDevice::settle`]), and ends its cut-shorts, which nest with the
    ///   control thread's reset's.
    ///
    /// Before all of it, it waits for the threads of VideoToolbox's paravirtual sessions, which the
    /// reset ended (`paravirt::Host::end_sessions`): `sessions_left` answers how many have not
    /// ended, waiting up to the time it is given ([`Self::sessions_ended`]). A session's message
    /// in hand may still write a surface the guest lent, in pages the rebooted guest may use, and
    /// its GPU work then committed is the GPU's settle's.
    ///
    /// The decoder's locks it takes and the walks it waits for within [`RESET_SETTLE_BOUND`] of
    /// its start, on the platform's clock. The GPU work it waits for while that work completes,
    /// each command buffer within [`RESET_SETTLE_BOUND`] of the one before, and
    /// [`RESET_SETTLE_MOST`] at most in all; [`RESET_NOTICE`] on, it says on stderr that it waits
    /// and for how many command buffers ([`RESET_WAITING`]), and once it has waited them out, that
    /// it has ([`RESET_WAITED`]). The reset that drops the guest's objects comes on the control
    /// thread ([`Self::reset`]), before this or after it; this waits for no message of ring 0's
    /// and for no other thread of the device's, as the host may hold a lock around the reset that
    /// one of them waits for (QEMU's BQL, which ring 0's queue creates and destroys take). Its
    /// time, how many walks and command buffers it waited for and the longest it waited with none
    /// of those completing are logged. A lock held or a walk under way past the bound, or a GPU
    /// that completes none of that work for that long, or runs it past the most, is one no driver
    /// recovered, and the process ends there, naming the lock or the oldest walk or command buffer;
    /// so does a session whose message in hand has not ended within the bound.
    fn settle_for_reset(&self, sessions_left: &dyn Fn(std::time::Duration) -> usize) {
        entry::run(|| {
            let began = reims_vgpu_graphics::trip::now_ns();
            let clock = self.platform.clock();
            let start = clock.now_mono();
            let left = || {
                RESET_SETTLE_BOUND.saturating_sub(clock.now_mono().saturating_duration_since(start))
            };
            let until = Deadline::Mono(start.saturating_add(RESET_SETTLE_BOUND));
            #[cfg(test)]
            self.settles_begun.fetch_add(1, Ordering::SeqCst);
            let bounds = SettleBounds {
                quiet: RESET_SETTLE_BOUND,
                ceiling: RESET_SETTLE_MOST,
                notice: RESET_NOTICE,
            };
            let mut told = false;
            self.decoders.resetting();
            self.device.reset_begins();
            self.pending.resetting();
            let decoder = self.decoder();
            let release = || {
                (decoder.release_waits_for_reset(&self.device, &left))
                    .map_err(|lock| format!("after {RESET_SETTLE_BOUND:?}, {lock} was not taken"))
            };
            let mut walks_ns = 0;
            let sessions = self.sessions_ended(sessions_left, &left);
            let settled = sessions.and_then(|()| release()).and_then(|()| {
                let walks = (self.walks.wait_begun_before(clock, until))
                    .map_err(|why| format!("after {RESET_SETTLE_BOUND:?}, {why}"))?;
                walks_ns = reims_vgpu_graphics::trip::now_ns().saturating_sub(began);
                release()?;
                let mut waiting = |left: usize| {
                    told = true;
                    self.restart_waits(true);
                    self.say_reset(format!(
                        "{RESET_WAITING}for the GPU work committed before it, {left} command \
                         buffers, {} s on\n",
                        RESET_NOTICE.as_secs()
                    ));
                };
                let settled = (self.device.settle(bounds, &mut waiting)).map_err(|left| {
                    format!("the GPU had not run the work committed before the reset: {left}")
                })?;
                // Then the surfaces' copies whose GPU work that was, whose bytes the host's CPU
                // moves into the pages: one on its way ends here, the others move none.
                let from = clock.now_mono();
                let landed = decoder.copies_landed_for_reset(&|| {
                    RESET_SETTLE_BOUND
                        .saturating_sub(clock.now_mono().saturating_duration_since(from))
                });
                if !landed {
                    log::warn!(
                        "the device's reset waited {RESET_SETTLE_BOUND:?} for the surfaces' \
                         copies into the guest's memory begun before it, and went on without them"
                    );
                }
                Ok((walks, settled))
            });
            drop(decoder);
            self.pending.resetting_ends();
            self.device.reset_ends();
            self.decoders.reset_done();
            let ms = reims_vgpu_graphics::trip::now_ns().saturating_sub(began) as f64 / 1e6;
            match settled {
                Ok((walks, settled)) => {
                    if told {
                        self.restart_waits(false);
                        self.say_reset(format!(
                            "{RESET_WAITED}{:.1} s for the GPU work committed before it\n",
                            ms / 1e3
                        ));
                    }
                    log::info!(
                        "the device's reset waited {ms:.1} ms for the {walks} queue walks begun \
                         before it ({:.1} ms) and the {} command buffers committed to the GPU \
                         before it, {:.1} ms at most with none of them completing",
                        walks_ns as f64 / 1e6,
                        settled.waited,
                        settled.quiet.as_secs_f64() * 1e3
                    );
                }
                Err(why) => reims_vgpu_vulkan::core::raise::death::fatal_with_detail(
                    reims_vgpu_vulkan::core::raise::death::DeathId::Platform {
                        kind: reims_vgpu_vulkan::core::raise::death::DeathKind::Abort,
                        call: "the device's reset",
                    },
                    &why,
                ),
            }
        });
    }

    /// Waits, while `left` of the reset's bound is left, for the threads of VideoToolbox's
    /// paravirtual sessions the reset ended (`sessions_left`, which waits up to the time it is
    /// given: `paravirt::Host::sessions_left`), [`RESET_SESSIONS_POLL`] at a time, so a bound on
    /// the platform's clock ends it. Err past the bound, naming how many are left, which the reset
    /// dies of, as of GPU work that outlives it: a session's message in hand may be a hardware
    /// decoder's write into a surface the guest lent, or the GPU's copy into it, which nothing
    /// takes back once begun, and past the reset its pages may be the rebooted guest's.
    fn sessions_ended(
        &self,
        sessions_left: &dyn Fn(std::time::Duration) -> usize,
        left: &dyn Fn() -> std::time::Duration,
    ) -> Result<(), String> {
        #[cfg(test)]
        let stand_in = self.sessions_left.lock().clone();
        #[cfg(test)]
        let sessions_left: &dyn Fn(std::time::Duration) -> usize = match &stand_in {
            Some(stand_in) => &**stand_in,
            None => sessions_left,
        };
        loop {
            let ending = sessions_left(left().min(RESET_SESSIONS_POLL));
            if ending == 0 {
                return Ok(());
            }
            if left().is_zero() {
                return Err(format!(
                    "after {RESET_SETTLE_BOUND:?}, {ending} VideoToolbox sessions had not ended \
                     their messages in hand"
                ));
            }
        }
    }

    /// Has the windows' titles say that the guest's restart waits for the GPU, or has waited it out
    /// ([`reims_vgpu_window::vm_resetting`]): the picture stands still meanwhile, and the host with
    /// it, but the windows' thread runs on.
    fn restart_waits(&self, waits: bool) {
        reims_vgpu_window::vm_resetting(waits);
        for presented in &self.presented {
            let window = presented.window.lock().clone();
            if let Some(window) = window {
                window.standing_changed();
            }
        }
    }

    /// Writes `line`, one of the reset's lines ([`RESET_WAITING`], [`RESET_WAITED`]), on stderr
    /// in one write.
    fn say_reset(&self, line: String) {
        guest_drivers::write(&line);
        #[cfg(test)]
        self.reset_said.lock().push(line);
    }

    /// The device's reset (`Host::device_reset`): every context's objects dropped as at its close
    /// ([`Self::close_context`]), with no answer owed, and everything else the decoder keeps for
    /// the guest's processes ([`GraphicsDecoder::reset`]); the pipelines compiling are not stored,
    /// a dispatch that waits for its stage's compile outside the process is refused, that compile
    /// cancelled, the presents waiting are dropped, and the display shows the scanout in place of
    /// any surface. The device is then as one just made, to the guest: the ids it picks, the
    /// texture resource ids and samplers' ids it is handed, and what a library lookup finds.
    /// Where it dropped live objects, the trail of the holds on the guest's memory is written
    /// before its line, and emptied ([`crate::trail`]).
    fn reset(&self) {
        entry::run(|| {
            let (contexts, dropped) = {
                // After everything of the guest's that began before the reset has ended, its
                // waits for other queues' buffers cut short, and its dispatches' waits for a
                // compile outside the process (`GpuDevice::reset_begins`).
                self.decoders.resetting();
                self.device.reset_begins();
                // And command buffers' waits on their lanes for pipelines still compiling, which
                // hold the gate.
                self.pending.resetting();
                let _alone = self.reset_gate.write();
                self.pending.reset();
                let decoder = self.decoder();
                // After the closes before it let go of their objects, as the guest's next creates
                // may take the texture resource ids and GPU addresses they held.
                decoder.closes_let_go();
                let (contexts, dropped) = decoder.reset(&self.device);
                for &context in &contexts {
                    self.pool.context_closed(context);
                }
                // Every block of the Shared pool goes back to it, the objects over them dropped.
                if let Some(ledger) = &self.shared_pool {
                    ledger.reset();
                }
                // And every Private block, the objects in them dropped.
                self.private_blocks.reset();
                self.presents.reset();
                self.queue_sinks.write().clear();
                self.early.end(|_| true);
                for color in &self.colors {
                    color.lock().reset();
                }
                self.decoders.reset_done();
                self.device.reset_ends();
                (contexts, dropped)
            };
            for presented in &self.presented {
                presented.reset();
            }
            // A reset that dropped live objects is a guest's reboot after a panic, or the
            // host's hard reset.
            if dropped > 0 {
                trail::write();
            }
            log::info!(
                "the device was reset: {dropped} objects of {} contexts dropped",
                contexts.len()
            );
            // What the boot before the reset degraded, and the lines it repeated
            // (docs/conventions.md).
            reims_vgpu_vulkan::answer::write_counts();
        });
    }

    /// `BLOCK_RELEASE` (`Host::block_released`): refused at once where an object the decoder
    /// holds lies in the block, else answered once every command buffer of the block's context
    /// the decoder has begun has finished, every one it began for another holder's context
    /// before its `BLOCK_UNSHARE`, its close, or the release where neither came first, which the
    /// device hands on as an unshare ([`Self::unshare_block`]), and once the display no longer
    /// shows or draws a surface's texture over the block ([`DisplayHold`]); where the display
    /// shows a cached surface's texture over it, the display shows a copy of its own in its place
    /// once the block's writers have finished, and the answer comes once that texture and the
    /// display's view of it are let go of, with no present after it ([`Presented::copy_shown`]).
    /// Every answer also waits for every command buffer the context's queues' rings published
    /// before the release, begun or not, to be committed, stood in for or failed, or its queue to
    /// end, and then for it to finish as above
    /// ([`GraphicsDecoder::drain_context_after_published`]). Each waits too for
    /// the host to let go of what it does not keep of the block's view: a pages block's import,
    /// which the platform that knows it as a block forgets before the answer whether the cache
    /// keeps the view or not, so no pin resolves in it once the kext gives the pages back
    /// ([`GraphicsDecoder::block_released_keeping`]). After the GPU's loss every answer tells the
    /// kext to keep the block and its pages ([`or_lost`]).
    fn release_block(&self, release: &RgfxBlockRelease, answer: CompleteAnswer) {
        // Its waits' ends, for a slow answer's line (`slow_answers`).
        let marks = Arc::new(ReleaseMarks::asked());
        // Until only a display's show holds the block, which ends with the guest's next present.
        let (context, at) = (release.context, release.offset);
        let owed = open_wait::owed("release", move || {
            format!(
                "context {context}'s release of block {at:#x} waits for the command buffers that \
                 may use it, or for its surface's copy"
            )
        });
        let block = trail::Held::at(Some(release.context), Some(release.offset));
        let size = release.size;
        trail::record(trail::Kind::ReleaseAsked { size }, block);
        // After the no-copy buffers being made over it, which keep it.
        self.pages_buffers.wait(release.offset);
        marks.pages();
        let decoder = self.decoder();
        if decoder.span_in_use(release.offset, release.size) {
            drop(decoder);
            log::warn!(
                "context {} freed its block of {:#x} bytes at {:#x} while an object lies in it: \
                 the block is kept",
                release.context,
                release.size,
                release.offset
            );
            let refused = trail::Kind::ReleaseAnswered {
                refused: true,
                waited_us: marks.waited_us(),
                in_flight: None,
            };
            trail::record(refused, block);
            answer.answer(or_lost::<P>(&self.device, RGFX_STATUS_REFUSED));
            return;
        }
        // Each display that shows a texture over the block, counted by the block's kind; where it
        // is a cached surface's, the display's copy of what it shows, made ready here and made
        // once the block's writers have finished ([`Presented::copy_for_release`],
        // [`Presented::copy_shown`]).
        let cached = decoder.cache_in_place(release.offset);
        let copies: Vec<_> = (self.presented.iter())
            .filter_map(|presented| {
                let shown = presented.shows_block(release.offset, release.size)?;
                reims_vgpu_vulkan::answer::count_kind(release_shown_code(cached));
                cached.is_some().then(|| {
                    let made = presented.copy_for_release(&self.platform, &self.device, shown);
                    (Arc::clone(presented), made)
                })
            })
            .collect();
        // Once no display shows or draws a surface over the block, with what was in flight then.
        let m = Arc::clone(&marks);
        let in_flight = decoder.in_flight_read(release.context);
        let device = self.device.clone_ref();
        let answer: DrainAnswer = Box::new(move || {
            let split = m.split();
            let status = or_lost::<P>(&device, RGFX_STATUS_OK);
            let answered = trail::Kind::ReleaseAnswered {
                refused: status != RGFX_STATUS_OK,
                waited_us: m.waited_us(),
                in_flight: in_flight.read(),
            };
            trail::record(answered, block);
            answering(split, || answer.answer(status));
        });
        let answer = (self.presented.iter()).fold(answer, |answer, presented| {
            presented.after_shown(release.offset, release.size, answer)
        });
        // Before that, each display that shows a cached surface's texture over the block shows its
        // copy in its place and lets go of what it held over the block.
        let at = (release.offset, release.size);
        let answer = (copies.into_iter()).fold(answer, |then, (presented, made)| {
            let let_go = decoder.let_go_after();
            let copied: DrainAnswer =
                Box::new(move || presented.copy_shown(made, at, let_go, then));
            copied
        });
        let m = Arc::clone(&marks);
        let answer: DrainAnswer = Box::new(move || {
            m.unshared();
            drop(owed);
            answer();
        });
        let answer = decoder.after_unshares(release.offset, answer);
        let m = Arc::clone(&marks);
        let answer: DrainAnswer = Box::new(move || {
            m.drained();
            answer();
        });
        // After the command buffers its context's rings published before the release, begun or
        // not: one of them may write the block's pages through an object its process destroyed
        // before the release, a pages block's buffer by its GPU address or a texture over a
        // surface's shape in place over its pages by its resource index, and the kext unwires
        // the pages at the answer.
        let drain = decoder.drain_context_after_published(release.context, answer);
        // No buffer lies over the block's surface view any more: it goes with the block, and its
        // device cache once the surface's pages hold what was written of it, which the answer
        // waits for. The copy is made once the buffers still walked that may write the cache
        // have finished, on the last one's thread: the context's lane goes on.
        let held = Arc::clone(&drain);
        // And once its view is let go of: a pages block's goes with its import, which the
        // platform that knows it as a block forgets, so nothing of the host's names the pages
        // the kext unwires at the answer.
        let viewed = Box::new(Arc::clone(&drain));
        let (flags, offset) = (release.flags, release.offset);
        let m = Arc::clone(&marks);
        entry::run(|| {
            decoder.block_released_keeping(
                &self.device,
                offset,
                flags,
                || marks.settled(),
                Box::new(move || {
                    m.written();
                    writing_back(|| drop(held));
                }),
                Box::new(move |raise| {
                    log::warn!(
                        kind:% = raise;
                        "the block at {offset:#x}: the platform raised at its device cache's \
                         write back ({raise:?})"
                    );
                }),
                viewed,
            );
        });
        marks.released();
        drop(decoder);
        drop(drain);
    }

    /// `POOL_TAKE` (`Host::pool_take`): context `take.context`'s block of the Shared pool, carved
    /// now where a piece has room and answered from the context's take worker once it is zeroed
    /// ([`PoolLedger::take`]); refused where the pool has no room, or the device offers none.
    fn take_pool_block(&self, take: &RgfxPoolTake, answer: PoolAnswer) {
        let Some(ledger) = &self.shared_pool else {
            answer.answer(RGFX_STATUS_REFUSED, 0, 0, 0);
            return;
        };
        if take.length == 0 || take.length > TAKE_MAX {
            answer.answer(RGFX_STATUS_INVALID_ARGUMENT, 0, 0, 0);
            return;
        }
        let (context, length) = (take.context, take.length);
        let given = ledger.take(
            context,
            length,
            Box::new(move |block| match block {
                Some(block) => answer.answer(
                    RGFX_STATUS_OK,
                    block.offset,
                    block.length,
                    block.gpu_address,
                ),
                None => {
                    log::warn!(
                        "context {context} asked for {length:#x} bytes of the Shared pool, which \
                         has no room for them: refused"
                    );
                    answer.answer(RGFX_STATUS_REFUSED, 0, 0, 0);
                }
            }),
        );
        debug_assert!(given.is_ok(), "a take's length was checked");
    }

    /// `POOL_GIVE` (`Host::pool_give`): not found where context `give.context` holds no such block
    /// of the Shared pool, refused at once where an object the decoder holds lies in it, else
    /// answered, and the block freed, once every command buffer of the context the decoder has
    /// begun has finished ([`PoolLedger::give`]). A command buffer posted on a ring and not yet
    /// begun is not waited for.
    fn give_pool_block(&self, give: &RgfxPoolGive, answer: CompleteAnswer) {
        // For a slow answer's line (`slow_answers`).
        let asked = host_time();
        let Some(ledger) = &self.shared_pool else {
            answer.answer(RGFX_STATUS_NOT_FOUND);
            return;
        };
        let decoder = self.decoder();
        let given = ledger.give(
            give.context,
            give.pool_offset,
            give.length,
            |offset, length| {
                decode::POOL_SPANS
                    .checked_add(offset)
                    .is_some_and(|span| decoder.span_in_use(span, length))
            },
        );
        match given {
            Give::NotFound => answer.answer(RGFX_STATUS_NOT_FOUND),
            Give::InUse => {
                log::warn!(
                    "context {} gave back its block of the Shared pool of {:#x} bytes at {:#x} \
                     while an object lies in it: the block is kept",
                    give.context,
                    give.length,
                    give.pool_offset
                );
                answer.answer(RGFX_STATUS_REFUSED);
            }
            Give::Given(carve) => {
                let given = host_time();
                let (context, pool_offset, length) = (give.context, give.pool_offset, give.length);
                let ledger = ledger.clone();
                let in_flight = decoder.in_flight_read(context);
                let owed = open_wait::owed("pool give", move || {
                    format!(
                        "context {context}'s give of pool memory {pool_offset:#x} waits for its \
                         command buffers"
                    )
                });
                let drain = decoder.drain_context(
                    context,
                    false,
                    Box::new(move || {
                        drop(owed);
                        let drained = host_time();
                        ledger.free(&[carve]);
                        let split = Split::Give {
                            asked,
                            given,
                            drained,
                            freed: host_time(),
                            bytes: length,
                        };
                        let answered = trail::Kind::GiveAnswered {
                            block: trail::Given::Pool { pool_offset },
                            length,
                            in_flight: in_flight.read(),
                        };
                        trail::record(answered, trail::Held::at(Some(context), None));
                        answering(split, || answer.answer(RGFX_STATUS_OK));
                    }),
                );
                drop(decoder);
                drop(drain);
            }
        }
    }

    /// `PRIVATE_TAKE` (`Host::private_take`): context `take.context`'s new Private block
    /// ([`PrivateBlocks::take`]): the host's pick answered at once, the source's block on the
    /// context's take worker, after its earlier takes; invalid for a length of 0 or past the
    /// wire's longest, refused where no block or address is left for it. Its word of what the block
    /// holds goes with it, an unknown one as none, and the answer says whether the blocks hold
    /// anything all the same ([`PrivateBlocks::mixes`]).
    fn take_private_block(&self, take: &RgfxPrivateTake, answer: PrivateAnswer) {
        let (context, asked) = (take.context, take.length);
        let mixes = self.private_blocks.mixes();
        let answer: PrivateTakeAnswer = Box::new(move |taken| match taken {
            Ok((gpu_address, length)) => {
                if first_time!() {
                    log::info!(
                        "the first Private block: context {context}'s, {length:#x} bytes at \
                         {gpu_address:#x}"
                    );
                }
                answer.answer(RGFX_STATUS_OK, gpu_address, length, mixes);
            }
            Err(PrivateTakeError::Invalid) => {
                answer.answer(RGFX_STATUS_INVALID_ARGUMENT, 0, 0, false);
            }
            Err(PrivateTakeError::Refused) => {
                log::warn!(
                    "context {context} asked for a Private block of {asked:#x} bytes, for which \
                     no block or address is left: refused"
                );
                answer.answer(RGFX_STATUS_REFUSED, 0, 0, false);
            }
        });
        let holds = match take.holds {
            RGFX_PRIVATE_HOLDS_BUFFERS => BlockHolds::Buffers,
            _ => BlockHolds::Anything,
        };
        self.private_blocks.take(context, asked, holds, answer);
    }

    /// `PRIVATE_GIVE` (`Host::private_give`): not found where context `give.context` holds no
    /// such Private block, refused at once where a buffer or heap of the context's lies in it,
    /// else answered, and the block freed, once every command buffer of the context the decoder
    /// has begun has finished ([`PrivateBlocks::give`]). A command buffer posted on a ring and
    /// not yet begun is not waited for.
    fn give_private_block(&self, give: &RgfxPrivateGive, answer: CompleteAnswer) {
        // For a slow answer's line (`slow_answers`).
        let asked = host_time();
        let decoder = self.decoder();
        let given =
            (self.private_blocks).give(give.context, give.gpu_address, give.length, |at, len| {
                decoder.addresses_in_use(give.context, at, len)
            });
        match given {
            PrivateGive::NotFound => answer.answer(RGFX_STATUS_NOT_FOUND),
            PrivateGive::InUse => {
                log::warn!(
                    "context {} gave back its Private block of {:#x} bytes at {:#x} while an \
                     object lies in it: the block is kept",
                    give.context,
                    give.length,
                    give.gpu_address
                );
                answer.answer(RGFX_STATUS_REFUSED);
            }
            PrivateGive::Given(block) => {
                let given = host_time();
                let blocks = self.private_blocks.clone();
                let (context, gpu_address, length) = (give.context, give.gpu_address, give.length);
                let in_flight = decoder.in_flight_read(context);
                let drain = decoder.drain_context(
                    context,
                    false,
                    Box::new(move || {
                        let drained = host_time();
                        // rt's release of the block, apart from the ledger's free.
                        let releasing = blocks.free(&[block]);
                        let ledger = host_time();
                        let freed = Freed {
                            blocks: releasing.blocks(),
                            bytes: releasing.bytes(),
                        };
                        drop(releasing);
                        let split = Split::PrivateGive {
                            asked,
                            given,
                            drained,
                            ledger,
                            released: host_time(),
                            freed,
                        };
                        let answered = trail::Kind::GiveAnswered {
                            block: trail::Given::Private { gpu_address },
                            length,
                            in_flight: in_flight.read(),
                        };
                        trail::record(answered, trail::Held::at(Some(context), None));
                        answering(split, || answer.answer(RGFX_STATUS_OK));
                    }),
                );
                drop(decoder);
                drop(drain);
            }
        }
    }

    /// `BLOCK_UNSHARE` (`Host::block_unshared`): the block's release, by its last holder, waits
    /// for the command buffers the decoder began for `unshare.context` before this, which may
    /// still use the block ([`GraphicsDecoder::block_unshared`]). A command buffer posted on a
    /// ring and not yet begun is not waited for.
    fn unshare_block(&self, unshare: &RgfxBlockGrant) {
        let drain = self
            .decoder()
            .block_unshared(unshare.context, unshare.offset);
        drop(drain);
    }

    /// `SURFACE_PAGES` (`Host::surface_pages`): begun here, in ring order, and carried out on the
    /// surface worker (`decode::surface_pages`), so ring 0 goes on meanwhile, under the reset
    /// gate, held shared recursively, as a queue that holds it may wait for the block. There it
    /// first waits for the copies into its pages still in flight
    /// ([`GraphicsDecoder::wait_copies_into`]), 10 s at most for each: a make in place's copy of
    /// the block's pages out and back, and each copy of a released block's device cache into them.
    /// It waits outside the reset gate, so a reset waits for none of it; the messages
    /// that name the block wait for it as for the rest of the `SURFACE_PAGES`, and ring 0 goes on
    /// meanwhile. Answered
    /// there once the block's view and device cache are made, before the block settles, so a
    /// message that names the block and waited for it is answered after it. A pages block of a
    /// guest that took `IMPORT_ADDRESSES_LATER` is answered as soon as its runs are carried out,
    /// with no address ([`CompleteAnswer::answers_later`]), and its view is made and given its
    /// address after the answer, on the views worker, off the surface worker's threads
    /// ([`GraphicsDecoder::hand_off_surface_pages_for`]), before the block settles: the messages that
    /// name the block wait for that on the host's side, and the guest's call for none of it, nor
    /// another block's `SURFACE_PAGES` for a thread behind it.
    fn start_surface_pages(
        self: &Arc<Self>,
        pages: RgfxSurfacePages,
        runs: Vec<RgfxPageRun>,
        flags: u32,
        layout: Option<RgfxSurfacePagesLayout>,
        answer: CompleteAnswer,
        offer: bool,
    ) -> bool {
        let begun = self.decoder().surface_pages_begun();
        // After the no-copy buffers being made over the block it describes again, which see it as
        // before, and whose make on the surface worker would else wait for it, behind them there.
        if offer {
            if self
                .pages_buffers
                .try_any(std::iter::once(pages.block_offset))
                != Some(false)
            {
                return false;
            }
        } else {
            self.pages_buffers.wait(pages.block_offset);
        }
        let me = Arc::clone(self);
        let block = pages.block_offset;
        let job = move |mut settle: Settle| -> Option<Job> {
            // Its debug line times ring 0's wait before the begin from it.
            settle.asked = Some(begun);
            // After the copies of a released block's device cache into the same pages, which would
            // land over what the new block's buffers write. Wait on the surface worker rather than
            // stalling ring 0 for unrelated contexts; runs before `reset_gate` so a reset cannot
            // wait on this wait.
            (me.decoder()).wait_copies_into(block, &runs);
            // Where an import may write its pages, after the GPU work that may write them through an
            // earlier one, which is held off until the view is made (`decode::surface_pages`, "An
            // import over pages imported already"); outside the reset gate too.
            let held = (me.imports_write)
                .then(|| me.decoder().imports_anew(&pages, &runs, flags))
                .flatten()
                .map(|over| {
                    let contexts = me.hold_importers(&over);
                    (contexts, me.decoder().hold_surface_writers(&over))
                });
            let wants_address = answer.wants_address();
            let (status, at, answer) = {
                let _carried = me.reset_gate.read_recursive();
                let status = (me.decoder())
                    .carry_out_surface_pages(&me.device, &pages, &runs, flags, layout, &settle);
                // Where the guest took IMPORT_ADDRESSES_LATER, answered now, with no address,
                // before the view is made and given one after it.
                let answer = match status {
                    Some(status) if answer.answers_later() => {
                        me.decoder().surface_pages_answered(begun);
                        answer.answer_at(status, 0);
                        None
                    }
                    _ => Some(answer),
                };
                // A pages block's view's address, where the guest took IMPORT_ADDRESSES and its
                // answer carries it.
                let at = match (status, &answer) {
                    (Some(RGFX_STATUS_OK), Some(_)) if wants_address => {
                        (me.decoder()).pages_address_told(&me.device, block)
                    }
                    _ => 0,
                };
                (status, at, answer)
            };
            drop(held);
            match (status, answer) {
                (Some(status), Some(answer)) => {
                    me.decoder().surface_pages_answered(begun);
                    answer.answer_at(status, at);
                }
                // Answered above: the view is made after it, on the views worker, holding the
                // settle until it is, but where it is left to a buffer's first use
                // (`decode::late_pages`).
                (Some(RGFX_STATUS_OK), None)
                    if wants_address
                        && (me.imports_write || !me.decoder().leave_late(&me.device, block)) =>
                {
                    return Some(Box::new(move || {
                        {
                            let _carried = me.reset_gate.read_recursive();
                            (me.decoder()).pages_view_after_answer(&me.device, block, &settle);
                        }
                        drop(settle);
                    }));
                }
                // Nothing is owed where the device was reset since.
                _ => {}
            }
            drop(settle);
            None
        };
        // A close returns the guest's pages even for an abandoned request
        // that never reached BLOCK_GRANT. Track private registrations in
        // the decoder's block tracker until their last (possibly late) view.
        let group = (flags & reims_vgpu_graphics::wire::RGFX_SURFACE_PAGES_PRIVATE != 0)
            .then(|| pages_context(pages.context));
        if offer {
            return self.decoder().try_hand_off_surface_pages(block, group, job);
        }
        entry::run(|| {
            self.decoder().hand_off_surface_pages_for(block, group, job);
        });
        true
    }

    /// Waits, on the surface worker, for every command buffer begun for a context whose GPU work
    /// may write the pages `over` through a pages block's import, [`IMPORT_WAIT`] at most in all,
    /// and holds the contexts' later messages back, as those behind a no-copy buffer being made
    /// ([`Self::pages_buffers`]), until what it returns drops: for an import of the pages, which
    /// would undo those writes (`decode::surface_pages`, "An import over pages imported already").
    /// Past the bound (a buffer that waits for the guest, or for one of those messages) it goes on,
    /// counted. Called outside the reset gate and with no lock held; the jobs of other blocks and
    /// the messages of other contexts wait for none of it but ring 0's, behind a message of such
    /// a context there.
    fn hold_importers(&self, over: &PagesOf) -> Vec<Settle> {
        let decoder = self.decoder();
        let contexts = decoder.importers(over);
        let begun = self.pool.now();
        let held = (contexts.iter())
            .map(|&context| (self.pages_buffers).begin(pages_context(context), 0, begun))
            .collect();
        let (ended, ends) = std::sync::mpsc::channel();
        for &context in &contexts {
            let ended = ended.clone();
            let told = Box::new(move || {
                let _ = ended.send(());
            });
            drop(decoder.drain_context(context, false, told));
        }
        let mut left = contexts.len();
        while left > 0 {
            match ends.recv_timeout(IMPORT_WAIT_SLICE) {
                Ok(()) => left -= 1,
                Err(_) if self.pool.now().saturating_duration_since(begun) < IMPORT_WAIT => {}
                Err(_) => {
                    decode::import_over_work("a command buffer of a process with a buffer there");
                    break;
                }
            }
        }
        held
    }

    /// `SURFACE_DOWNLOAD` of the block at `block`: answered once the surface's pages hold its
    /// device cache ([`GraphicsDecoder::surface_download`]), which is copied once the buffers
    /// still walked that may write it have finished, on the last one's thread: the block's lane
    /// goes on.
    fn download_surface(&self, block: u64, answer: CompleteAnswer) {
        let (answer, done, failed) = download_answers(block, answer);
        entry::run(|| {
            (self.decoder()).surface_download(&self.device, block, done, failed);
        });
        drop(answer);
    }

    /// [`Self::download_surface`], on the control thread, where the block's lane has nothing
    /// left ([`Host::try_surface_download`]): carried out here where it waits for nothing
    /// ([`GraphicsDecoder::try_surface_download`]), else `answer` back, for the lane.
    fn try_download_surface(
        &self,
        block: u64,
        answer: CompleteAnswer,
    ) -> Result<(), CompleteAnswer> {
        let (answer, done, failed) = download_answers(block, answer);
        let taken =
            entry::run(|| (self.decoder()).try_surface_download(&self.device, block, done, failed));
        if taken {
            return Ok(());
        }
        // Untouched where left: the answers were dropped ungiven.
        answer.lock().take().map_or(Ok(()), Err)
    }

    /// [`Self::try_download_surface`] on a doorbell's thread, the guest's vCPU
    /// ([`Host::surface_downloaded`]): whether the download of the block at `block` is carried
    /// out already, nothing to copy or wait for ([`Decoders::downloaded_at_doorbell`]), with no
    /// reset under way (the reset gate tried). Allocates and frees nothing.
    fn downloaded_at_doorbell(&self, block: u64) -> bool {
        let Some(_gate) = self.reset_gate.try_read() else {
            return false;
        };
        self.decoders.downloaded_at_doorbell(block)
    }

    /// The refusal of a load that did not make `what` again, with its error line.
    fn not_made_again(what: &str) -> Refused {
        log::error!(
            kind:% = what;
            "a load could not make one of the guest's GPU objects again: {what}"
        );
        // The tests have no log.
        #[cfg(test)]
        eprintln!("not made again: {what}");
        Refused::load(
            Error::HostResources,
            "the VM's graphics could not be restored: this computer did not make one of its \
             apps' GPU objects again"
                .to_owned(),
        )
    }

    /// The refusal of a load whose host no longer decodes a video an app has open. The replay
    /// identity names the Vulkan driver alone, and the video's is often a package of its own,
    /// which an update or its removal changes beside it.
    fn no_video_again() -> Refused {
        Refused::load(
            Error::HostResources,
            "one of the VM's apps has a video open that this computer's graphics card doesn't \
             decode any more: its video driver, which can be a package of its own (VA-API's), was \
             changed or removed since the VM was suspended. Put it back as it was and start the \
             VM again"
                .to_owned(),
        )
    }

    /// Makes the imports of the guest's own pages of `snap` again, each at its GPU address, for
    /// [`GraphicsDevice::snapshot_load`], on the calling thread: the pages blocks and their views,
    /// then the objects whose create makes one, which name no other object. Before anything else
    /// takes GPU memory, which could lie at one of the addresses.
    fn replay_imports(&self, snap: &snapshot::VgpuSnapshot) -> Result<(), Refused> {
        let decoder = self.decoder();
        for (at, block) in snap.surface_pages.iter().enumerate() {
            if !block.is_pages_block() {
                continue;
            }
            let next = snap.surface_pages.get(at + 1).and_then(|next| next.view);
            let shared =
                (next.zip(block.view)).is_some_and(|(next, view)| next.import == view.import);
            (decoder.pages_block_again(&self.device, block, shared)).map_err(|why| {
                Self::not_made_again(&format!("block {:#x}: {why}", block.pages.block_offset))
            })?;
        }
        for record in snap.live_records.iter().filter(|r| r.import.is_some()) {
            self.replay_record(record, &[], &[])?;
        }
        // Those the platform places, once nothing of the guest's is left to take.
        for block in snap.surface_pages.iter().filter(|b| b.view_elsewhere) {
            decoder.pages_address(&self.device, block.pages.block_offset);
        }
        Ok(())
    }

    /// Makes the guest's objects of `snap` again but for those [`Self::replay_imports`] made, for
    /// [`GraphicsDevice::snapshot_load`], on the calling thread: its libraries, named shared
    /// events and shared textures' storages first, which the records name, and its IOSurfaces'
    /// device caches, which they lie over, then each record in its order
    /// ([`Self::replay_record`]).
    fn replay_objects(&self, snap: &snapshot::VgpuSnapshot) -> Result<(), Refused> {
        let refused = |what: String| Self::not_made_again(&what);
        let mut libraries = Vec::with_capacity(snap.libraries.len());
        for (at, library) in snap.libraries.iter().enumerate() {
            let made = refusing(|| Ok(self.device.new_library(&library.0)));
            let Ok(Ok(Some(made))) = made else {
                return Err(refused(format!("library {at} was refused")));
            };
            libraries.push(made);
        }
        let mut events = Vec::with_capacity(snap.shares.len());
        for share in &snap.shares {
            let event = self.device.new_shared_event();
            let event = event.ok_or_else(|| refused("a shared event was refused".to_owned()))?;
            refusing(|| {
                event.set_signaled_value(share.value);
                Ok(())
            })
            .map_err(|raise| refused(format!("a shared event's value: {raise}")))?;
            events.push(event);
        }
        (self.decoder().storages_again(&self.device, &snap.storages)).map_err(refused)?;
        for block in snap.surface_pages.iter().filter(|b| !b.is_pages_block()) {
            (self.decoder().surface_again(&self.device, block)).map_err(|why| {
                let at = block.pages.block_offset;
                refused(format!("IOSurface block {at:#x}: {why}"))
            })?;
        }
        for record in snap.live_records.iter().filter(|r| r.import.is_none()) {
            self.replay_record(record, &libraries, &events)?;
        }
        let listen = |queue: u64| {
            self.presents.queue_poster(queue).map(|ring| {
                Arc::new(move |m: &RgfxEventSignalled| ring.try_post(m.as_bytes())) as ListenSink
            })
        };
        self.decoder()
            .restore_shares(&snap.shares, &events, &listen);
        self.early.restore(&snap.early);
        Ok(())
    }

    /// Carries out `record`, which names a library of `libraries` and a shared event of `events`.
    /// The object it makes has to answer the numbers the guest read of it.
    fn replay_record(
        &self,
        record: &snapshot::LogRecord,
        libraries: &[P::Library],
        events: &[P::SharedEvent],
    ) -> Result<(), Refused> {
        let obj_id = record.obj_id;
        let made = match &record.replay {
            snapshot::Replay::Message(message) => {
                let number = record.number();
                made_again::with(number, || self.replay_message(record, message))
            }
            snapshot::Replay::Library { at, key } => {
                let library = usize::try_from(*at).ok().and_then(|at| libraries.get(at));
                library
                    .map(|library| {
                        self.decoder().replay_library(obj_id, library, *key);
                    })
                    .ok_or_else(|| NotMade::from("no such library".to_owned()))
            }
            snapshot::Replay::SharedEvent(at) => {
                let event = usize::try_from(*at).ok().and_then(|at| events.get(at));
                event
                    .map(|event| self.decoder().replay_shared_event(obj_id, event))
                    .ok_or_else(|| NotMade::from("no such shared event".to_owned()))
            }
            snapshot::Replay::SharedTexture { at, resource_id } => (self
                .decoder()
                .shared_texture_again(obj_id, *at, *resource_id))
            .map_err(NotMade::from),
            snapshot::Replay::Refused { kind, memory } => {
                self.decoder().replay_refused(obj_id, *kind, *memory);
                Ok(())
            }
        };
        let named = |why: &str| {
            Self::not_made_again(&format!("object {obj_id:#x}, {}: {why}", record.kind()))
        };
        made.map_err(|not| {
            let refused = named(&not.why);
            if not.memory {
                Refused::no_memory()
            } else if matches!(&record.replay, snapshot::Replay::Message(message)
                if decode::record::type_of(message) == RGFX_CMD_VIDEO_SESSION_CREATE)
            {
                Self::no_video_again()
            } else {
                refused
            }
        })?;
        if record.numbers != [0, 0] && !self.decoder().answers_numbers(obj_id, record.numbers) {
            return Err(named("it answers other numbers than the guest holds"));
        }
        Ok(())
    }

    /// Carries out `message` of `rec`, which made one of the guest's objects or changed it, posting
    /// no answer to the guest. Err: why it was not.
    fn replay_message(&self, rec: &snapshot::LogRecord, message: &[u8]) -> Result<(), NotMade> {
        let decoder = self.decoders.sender(Some(rec.context), Sinks::default());
        let mut decoder = decoder.making_again();
        match decode::record::type_of(message) {
            RGFX_CMD_RENDER_PIPELINE_CREATE
            | RGFX_CMD_MESH_RENDER_PIPELINE_CREATE
            | RGFX_CMD_COMPUTE_PIPELINE_CREATE => {
                let job = (decoder.prepare_pipeline(message)).map_err(|e| format!("{e:?}"))?;
                let seen_from = job.seen_from;
                let (compiled, _) = stage::making(|| compile_refusing::<P>(&self.device, job));
                if let Some(why) = compiled.refusal() {
                    return Err(why.to_owned().into());
                }
                compiled.finish(0);
                decoder.finish_pipeline_if(compiled, Some(seen_from), || true);
                Ok(())
            }
            kind @ (RGFX_CMD_RATE_MAP_CREATE | RGFX_CMD_RATE_MAP_RESET) => {
                let reset = kind == RGFX_CMD_RATE_MAP_RESET;
                match refusing(|| decoder.rate_map_state(&self.device, message, reset)) {
                    Ok(Some(state)) if state.status == RGFX_STATUS_OK => Ok(()),
                    other => Err(format!("{other:?}").into()),
                }
            }
            RGFX_CMD_FUNCTION_HANDLE_CREATE | RGFX_CMD_FUNCTION_TABLE_CREATE => {
                match refusing(|| decoder.function_pointer_state(message)) {
                    Ok(Some(state)) if state.status == RGFX_STATUS_OK => Ok(()),
                    other => Err(format!("{other:?}").into()),
                }
            }
            RGFX_CMD_DYNAMIC_LIBRARY_CREATE => {
                match refusing(|| decoder.dynamic_library_create(&self.device, message)) {
                    Ok(Some((_, RGFX_STATUS_OK))) => Ok(()),
                    other => Err(format!("{other:?}").into()),
                }
            }
            _ => match refusing(|| decoder.decode(&self.device, message)) {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) => Err(NotMade {
                    why: format!("{e:?}"),
                    memory: e == DecodeError::OutOfMemory,
                }),
                Err(raise) => Err(raise.to_string().into()),
            },
        }
    }

    /// Carries out one Metal message under a library entry: from ring 0 an object-lifecycle create
    /// or destroy, from a command queue's own submission ring a `COMMAND_BUFFER` (or the queue's
    /// own create and destroy). The decoder's completion and reflection sinks are pointed at that
    /// ring's completion ring (through `poster`) for the decode, so a buffer's completion handler,
    /// running on a GPU thread, posts its `CB_COMPLETE` on its queue's ring, and a pipeline
    /// create's reflection lands on ring 0's, each raising its ring's MSI-X vector. A command
    /// buffer that names another queue than its ring's is not carried out, and its failure is
    /// posted here, at once.
    ///
    /// A pipeline or library create is made on the compile pool instead
    /// ([`Self::start_pipeline`], [`Self::start_library`]), and a command buffer that names a
    /// pipeline still compiling is begun here all the same, and waits for it on its queue's lane,
    /// where it is then walked and committed ([`Self::begin_command_buffer`]). An indirect command
    /// buffer's create is made on the ICB worker ([`Self::start_icb`]), and the destroy of one
    /// still being made waits for it. A library lookup is answered here
    /// ([`Self::lookup_library`]).
    ///
    /// `bytes` is the message, borrowed, or the device's own copy of a command buffer's
    /// ([`Host::command_buffer`]), which goes to the buffer's lane as it is, with `claim`, its
    /// queue's claim on its messages, which a buffer carried out here lets go once begun
    /// ([`Self::carry_out`]).
    fn handle_metal(
        self: &Arc<Self>,
        poster: &CompletionPoster,
        bytes: Cow<'_, [u8]>,
        claim: Option<&mut QueueClaim<'_>>,
    ) {
        let message: &[u8] = &bytes;
        let r#type = RgfxMsgHeader::read_from_prefix(message).map_or(0, |(h, _)| h.r#type);
        // A texture over a buffer, which may be answered once made (`answers_create`), and the ask
        // of a Managed texture's place: its wait counted from here.
        let taken_at = matches!(
            r#type,
            RGFX_CMD_TEXTURE_FROM_BUFFER
                | RGFX_CMD_LINEAR_TEXTURE_FROM_BUFFER
                | RGFX_CMD_MANAGED_TEXTURE_PLACE
        )
        .then(|| self.pool.now());
        // A queue's command buffer taken from its ring: the presents' late-show lines keep when
        // the host first saw it (`present`), and its take's stamp is written where it is on
        // (`cb_times`).
        if r#type == RGFX_CMD_COMMAND_BUFFER
            && let Some(queue) = poster.queue_obj_id()
        {
            let seqno = message_identity(message).1;
            self.presents.buffer_seen(queue, seqno);
            cb_times::taken(Some(queue), seqno);
        }
        // A pipeline create waits for its reply from its take, here (`create_waits`).
        if create_waits::is_pipeline_create(r#type) {
            let (ty, seqno, obj_id) = message_identity(message);
            let me = Arc::downgrade(self);
            let names = decode::function_names(message);
            self.create_waits.taken(obj_id, seqno, move || {
                let place = (me.upgrade()).map_or_else(String::new, |me| me.pool.place(obj_id));
                format!(
                    "context {}'s create of {} pipeline {obj_id:#x} ({names}) waits for its reply: \
                     {place}",
                    decode::context_of(obj_id),
                    pipeline_create_kind(ty)
                )
            });
        }
        if r#type == RGFX_CMD_BUFFER_OVER_PAGES && self.start_over_pages(poster, message) {
            return;
        }
        // A message of a context whose no-copy buffer is being made on the surface worker, which
        // it may name, is carried out after it.
        self.wait_for_pages_buffers(poster, message);
        match r#type {
            RGFX_CMD_RENDER_PIPELINE_CREATE
            | RGFX_CMD_MESH_RENDER_PIPELINE_CREATE
            | RGFX_CMD_COMPUTE_PIPELINE_CREATE => {
                self.start_pipeline(poster, message);
                return;
            }
            RGFX_CMD_LIBRARY_CREATE | RGFX_CMD_LIBRARY_FROM_REGION => {
                self.start_library(poster, message);
                return;
            }
            RGFX_CMD_LIBRARY_LOOKUP => {
                self.lookup_library(poster, message);
                return;
            }
            RGFX_CMD_HEAP_TEXTURE_SIZE_AND_ALIGN => {
                self.heap_texture_size(poster, message);
                return;
            }
            RGFX_CMD_ARGUMENT_LAYOUT => {
                self.argument_layout(poster, message);
                return;
            }
            RGFX_CMD_PAGES_BUFFER_ADDRESS => {
                self.pages_buffer_address(poster, message);
                return;
            }
            RGFX_CMD_MANAGED_TEXTURE_PLACE => {
                self.managed_texture_place(poster, message, taken_at);
                return;
            }
            RGFX_CMD_PIPELINE_AWAIT => {
                self.pipeline_await(poster, message);
                return;
            }
            RGFX_CMD_RATE_MAP_CREATE | RGFX_CMD_RATE_MAP_RESET => {
                self.rate_map_state(poster, message);
                return;
            }
            RGFX_CMD_RATE_MAP_QUERY => {
                self.rate_map_query(poster, message);
                return;
            }
            RGFX_CMD_FUNCTION_HANDLE_CREATE | RGFX_CMD_FUNCTION_TABLE_CREATE => {
                self.function_pointer_state(poster, message);
                return;
            }
            RGFX_CMD_DYNAMIC_LIBRARY_CREATE => {
                self.dynamic_library_create(poster, message);
                return;
            }
            RGFX_CMD_SAMPLER_CREATE => {
                self.create_sampler(poster, message);
                return;
            }
            RGFX_CMD_ICB_CREATE => {
                self.start_icb(poster, message);
                return;
            }
            RGFX_CMD_SHARED_EVENT_NAME
            | RGFX_CMD_SHARED_EVENT_IMPORT
            | RGFX_CMD_SHARED_EVENT_UNNAME => {
                self.share_event(poster, message);
                return;
            }
            RGFX_CMD_SHARED_TEXTURE_NAME
            | RGFX_CMD_SHARED_TEXTURE_IMPORT
            | RGFX_CMD_SHARED_TEXTURE_UNNAME => {
                self.share_texture(poster, message);
                return;
            }
            RGFX_CMD_COMMAND_BUFFER if foreign_queue(poster, message) => {
                // Of a queue the device's reset ended, nothing is owed.
                let stale = {
                    let _carried = self.reset_gate.read();
                    poster.stale()
                };
                if !stale {
                    let outcome = Ok(Err(DecodeError::BadReference));
                    entry::run(|| self.report(poster, message, outcome, false));
                }
                return;
            }
            RGFX_CMD_COMMAND_BUFFER => {
                self.begin_command_buffer(poster, bytes.into_owned(), claim);
                return;
            }
            RGFX_CMD_ICB_WRITE => self.pending.wait_for_icb_write(&self.pool, message),
            // The sender's decoder finds the buffers its runs name, and the blocks their slots lie
            // in, as it would carry the message out.
            RGFX_CMD_ICB_SLOTS | RGFX_CMD_ICB_SLOTS_IN_PAGES => {
                self.pending.wait_for_named(&self.pool, |pending| {
                    let _carried = self.reset_gate.read();
                    if poster.stale() {
                        return Vec::new();
                    }
                    let decoder = self.sender(poster, message);
                    if r#type == RGFX_CMD_ICB_SLOTS {
                        decoder.icb_slots_pipelines(message, pending)
                    } else {
                        decoder.icb_slots_in_pages_pipelines(&self.device, message, pending)
                    }
                })
            }
            // The destroy of an indirect command buffer still being made (the kext destroys
            // behind a create whose submitting thread was aborted before the answer, or one made
            // for a context that had closed) waits for its create, so it and everything after it
            // keep their places in ring order.
            RGFX_CMD_OBJECT_DESTROY => self.icbs.wait(message_identity(message).2),
            _ => {}
        }
        entry::run(|| {
            let sinks = self.sinks(poster);
            let outcome = {
                let _carried = self.reset_gate.read();
                // Of a queue the device's reset ended, which the decoder's reset dropped, or is to
                // drop: nothing of it is carried out, and nothing is owed.
                if poster.stale() {
                    return;
                }
                let mut decoder =
                    (self.decoders).sender(Some(sender_context(poster, message)), sinks);
                // A texture over a pages buffer whose create the guest waits for, where it took
                // the hold: answered once carried out, made (OK) or refused (REFUSED).
                let answers = taken_at.is_some() && decoder.answers_create(message);
                if r#type == RGFX_CMD_OBJECT_DESTROY {
                    let (_, _, obj_id) = message_identity(message);
                    if self.pending.cancel(obj_id) {
                        decoder.makes().destroyed(obj_id);
                    }
                    // Ring 0 ends the queue's service. The queue's thread hands us its destroy
                    // with its own poster, even where the decoder made no handle for it.
                    if poster.queue_obj_id() == Some(obj_id) {
                        self.presents.queue_gone(obj_id);
                        self.queue_sinks.write().remove(&obj_id);
                        self.early.end(|queue| queue == obj_id);
                    }
                }
                // An ICB_WRITE's records and an ICB_SLOTS's slots run on the control ring, ahead
                // of the process's later command buffers: how long they take is logged
                // (diagnostics).
                let icb_start = matches!(
                    r#type,
                    RGFX_CMD_ICB_WRITE | RGFX_CMD_ICB_SLOTS | RGFX_CMD_ICB_SLOTS_IN_PAGES
                )
                .then(|| self.pool.now());
                let outcome = decoder.decode_refusing(&self.device, message);
                if let Some(start) = icb_start {
                    log::debug!(
                        target: "reims_vgpu::graphics::icb",
                        "{} of {} bytes applied in {} us",
                        match r#type {
                            RGFX_CMD_ICB_SLOTS => "ICB_SLOTS",
                            RGFX_CMD_ICB_SLOTS_IN_PAGES => "ICB_SLOTS_IN_PAGES",
                            _ => "ICB_WRITE",
                        },
                        message.len(),
                        self.pool.now().saturating_duration_since(start).as_micros()
                    );
                }
                (outcome, answers)
            };
            let (outcome, answers) = outcome;
            let made = matches!(outcome, Ok(Ok(())));
            self.report(poster, message, outcome, false);
            if answers {
                // Made, OK; not carried out (refused, malformed or faulted), REFUSED, which the
                // guest's driver answers nil for, as Metal answers a texture it does not make.
                let (_, seqno, _) = message_identity(message);
                let complete = RgfxComplete {
                    header: RgfxMsgHeader::of(RGFX_EVT_COMPLETE, size_of::<RgfxComplete>(), seqno),
                    status: if made {
                        RGFX_STATUS_OK
                    } else {
                        RGFX_STATUS_REFUSED
                    },
                    ..RgfxComplete::default()
                };
                let ns = taken_at.map_or(0, |at| {
                    let waited = self.pool.now().saturating_duration_since(at).as_nanos();
                    u64::try_from(waited).unwrap_or(u64::MAX)
                });
                decode::count_create_answered(ns, made);
                poster.post(complete.as_bytes());
            }
        });
    }

    /// A decoder over the shared state for what is no context's message, posting nothing.
    fn decoder(&self) -> GraphicsDecoder<P> {
        self.decoders.sender(None, Sinks::default())
    }

    /// A decoder for `message`'s sender, of the ring `poster` posts onto, posting nothing.
    fn sender(&self, poster: &CompletionPoster, message: &[u8]) -> GraphicsDecoder<P> {
        (self.decoders).sender(Some(sender_context(poster, message)), Sinks::default())
    }

    /// The sinks of the ring `poster` posts onto, for a message from it ([`Self::handle_metal`]):
    /// a buffer's completion, with the present waiting for it, its shared events' values, its
    /// `CB_SCHEDULED` and `CB_SUBMITTED`, and a pipeline's reflection.
    fn sinks(&self, poster: &CompletionPoster) -> Sinks {
        let queue_poster = poster.clone();
        let presents = Arc::clone(&self.presents);
        let queue = poster.queue_obj_id();
        // Each posted waiting for nothing, on whichever thread finds the buffer complete
        // (`CompletionPoster::post_unwaiting`).
        let completion: CompletionSink = Arc::new(move |record: RgfxCbComplete, then: Then| {
            let seqno = record.header.seqno;
            let gpu = (record.gpu_start_ns, record.gpu_end_ns);
            let handled = present::handled();
            let (presents, poster) = (Arc::clone(&presents), queue_poster.clone());
            let then: Then = Box::new(move || {
                // Its completion written: the answer's stamp, where it is on (`cb_times`).
                cb_times::answered(queue, seqno, gpu);
                // A present waiting for the buffer is shown once its completion is posted; the
                // buffer's GPU run goes with it to the presents' late-show lines, where they are
                // on.
                if let Some(queue) = queue {
                    let ran = present::late_lines()
                        .then(|| ran_before_now(gpu, handled))
                        .flatten();
                    presents.finished_ran(queue, seqno, &poster, ran);
                }
                then();
            });
            queue_poster.post_unwaiting(record.as_bytes(), Some(then));
        });
        let signal_poster = poster.clone();
        let signal: SignalSink = Arc::new(move |record: RgfxEventSignalled, then: Then| {
            signal_poster.post_unwaiting(record.as_bytes(), Some(then));
        });
        // A buffer's submission handler posts these, on rt's completion thread, or, for a buffer rt
        // fails before it takes its work, its completion handler. A buffer's transition to
        // scheduled, and every later one of its queue, waits for its submission handlers, and a wait
        // for room there would hold the record's mutex, which the buffer's completion handler takes:
        // none waits.
        let scheduled_poster = poster.clone();
        let scheduled: ScheduledSink = Arc::new(move |record: RgfxCbScheduled| {
            scheduled_poster.post_unwaiting(record.as_bytes(), None);
        });
        let wanted_poster = poster.clone();
        let wanted: WantedSink = Arc::new(move |seqno| wanted_poster.want_scheduled(seqno));
        let submitted_poster = poster.clone();
        let submitted: SubmittedSink = Arc::new(move |record: RgfxCbSubmitted| {
            submitted_poster.post_unwaiting(record.as_bytes(), None);
        });
        let reflection_poster = poster.clone();
        let reflection: ReflectionSink = Arc::new(move |reply: PipelineReply| {
            reflection_poster.post(&reply.bytes());
        });
        // A completion posted at its decode shows no present: one waiting for the buffer is shown
        // at its end, once its decode's copy is done.
        let ahead = queue.map(|queue| {
            let ahead_poster = poster.clone();
            let post: CompletionSink = Arc::new(move |record: RgfxCbComplete, then: Then| {
                // Its completion written: the answer's stamp, where it is on (`cb_times`).
                let then: Then = match cb_times::on() {
                    true => {
                        let seqno = record.header.seqno;
                        let gpu = (record.gpu_start_ns, record.gpu_end_ns);
                        Box::new(move || {
                            cb_times::answered(Some(queue), seqno, gpu);
                            then();
                        })
                    }
                    false => then,
                };
                ahead_poster.post_unwaiting(record.as_bytes(), Some(then));
            });
            let (presents, finished_poster) = (Arc::clone(&self.presents), poster.clone());
            let finished: FinishedSink = Arc::new(move |seqno| {
                presents.finished(queue, seqno, &finished_poster);
            });
            AheadSinks { post, finished }
        });
        Sinks {
            completion: Some(completion),
            signal: Some(signal),
            scheduled: Some(scheduled),
            wanted: Some(wanted),
            submitted: Some(submitted),
            reflection: Some(reflection),
            taken: queue.and_then(|queue| self.presents.queue_taken(queue)),
            ahead,
        }
    }

    /// [`Self::sinks`] of a command queue's `poster`, for a buffer begun on the queue's service
    /// thread ([`Self::begin_command_buffer`]): made at the queue's first buffer, and shared by
    /// each buffer after it whose poster posts as theirs does ([`CompletionPoster::posts_as`]).
    /// What sinks post depends on their poster and the presents alone, so shared ones post what
    /// new ones would. Made at each begin, they would cost the begin seven closures and eight
    /// posters (measured with five and six: 0.30 us of a buffer's 14.9 us from its take to its
    /// begin on an Iris Xe's queue thread, in Geekbench 7's Super Resolution), and its lane their
    /// release after the walk.
    fn queue_sinks(&self, poster: &CompletionPoster) -> Sinks {
        let Some(queue) = poster.queue_obj_id() else {
            return self.sinks(poster);
        };
        if let Some((made_for, sinks)) = self.queue_sinks.read().get(&queue)
            && made_for.posts_as(poster)
        {
            return sinks.clone();
        }
        let sinks = self.sinks(poster);
        self.queue_sinks
            .write()
            .insert(queue, (poster.clone(), sinks.clone()));
        sinks
    }

    /// Logs a Metal `message` the decoder did not carry out (`outcome`), and posts its command
    /// buffer's failure onto its ring through `poster` where no stand-in (`stood_in`) posts it.
    fn report(
        &self,
        poster: &CompletionPoster,
        message: &[u8],
        outcome: RaiseResult<Result<(), DecodeError>>,
        stood_in: bool,
    ) {
        match outcome {
            Ok(Ok(())) => {}
            // Its queue ended at the close, so nothing posted onto it would reach the guest.
            Ok(Err(DecodeError::ContextClosed)) => {
                let (ty, seqno, obj_id) = message_identity(message);
                log::debug!(
                    "a message (type {ty:#x}, seqno {seqno}, object {obj_id:#x}) of a context \
                     closed before it came was dropped"
                );
            }
            Ok(Err(e)) => {
                let (ty, seqno, obj_id) = message_identity(message);
                log::warn!(
                    kind:? = e;
                    "a message (type {ty:#x}, seqno {seqno}, object {obj_id:#x}) was not \
                     carried out: {e:?}"
                );
                e.count();
                if !stood_in {
                    self.fail_queue_command_buffer(poster, message, false);
                }
            }
            // Its context closed as it was carried out, and what it named went with the close, a
            // pipeline whose compile it waited for among it. As above, nobody is left to tell.
            Err(raise) if self.sender(poster, message).closed_since() => {
                let (ty, seqno, obj_id) = message_identity(message);
                log::debug!(
                    "a message (type {ty:#x}, seqno {seqno}, object {obj_id:#x}) faulted as its \
                     context closed: {raise}"
                );
            }
            Err(raise) => {
                let (ty, seqno, obj_id) = message_identity(message);
                log::warn!(
                    kind:% = raise;
                    "a message (type {ty:#x}, seqno {seqno}, object {obj_id:#x}) faulted: \
                     {raise}"
                );
                reims_vgpu_vulkan::answer::count_kind(decode::FAULTED);
                if !stood_in {
                    let memory = raise.id() == RaiseId::Memory;
                    self.fail_queue_command_buffer(poster, message, memory);
                }
            }
        }
    }

    /// A `COMMAND_BUFFER` `message` of the process's own queue, which `poster` posts onto, on the
    /// queue's service thread ([`Self::handle_metal`]): begun here, its turn in its queue's lane
    /// taken first and its `CB_SUBMITTED` posted where it gets it at its take
    /// ([`GraphicsDecoder::begin_taken`]), then walked and committed on the lane, in its turn
    /// ([`Self::carry_out`]), so the thread goes on to the queue's next buffer meanwhile, `message`
    /// going there as it is. A buffer longer than [`INLINE_WALK_MAX`] has the lane's idle thread
    /// woken for it as its turn is taken, so the thread wakes during the rest of its begin
    /// (`decode::lane`, "Woken as the buffer is begun"), unless it is alone on its queue's ring:
    /// [`INLINE_WALK_ALONE_MAX`] bytes at most, with nothing published behind it as it is taken
    /// ([`QueueClaim::nothing_published`]), so that it is walked here where its commit would wait
    /// for nothing. One that names a pipeline still compiling is begun all the same, and waits for
    /// it on its lane before its walk ([`Self::carry_out`]).
    ///
    /// A buffer that computes has its dispatches read here ([`Self::hand_prepass`]) only where
    /// what the read finds may have it walked here ([`Self::walks_here_if_made`]); any other has
    /// them read as its job starts on its lane ([`Walk::read_on_lane`]), so the queue's next take
    /// waits for none of the read. Read here, a GL benchmark's long buffers held the thread from
    /// their begin to the take of the buffer after them for 529 us at the median (p90 838), about
    /// 0.3 us a dispatch, while the guest waited in `commitAndWaitUntilSubmitted` for that next
    /// buffer's `CB_SUBMITTED` (on an RTX 3090 host; the library's trace; measured).
    fn begin_command_buffer(
        self: &Arc<Self>,
        poster: &CompletionPoster,
        message: Vec<u8>,
        claim: Option<&mut QueueClaim<'_>>,
    ) {
        entry::run(|| {
            // Held to the end of the buffer's work, on its lane ([`Self::reset_gate`]), and under
            // way among the walks from before it asks whether its poster is stale, so the host's
            // settle at the reset waits for every walk that found it not ([`Self::walks`]).
            let (_, seqno, _) = message_identity(&message);
            let carried = Carried {
                _gate: self.reset_gate.read_arc(),
                _walk: (self.walks).begin(poster.queue_obj_id().unwrap_or(0), seqno),
            };
            // Of a queue the device's reset ended, which the decoder's reset dropped, or is to
            // drop: nothing of it is carried out, and nothing is owed.
            if poster.stale() {
                return;
            }
            // Its first ops, where they came before it.
            let (message, early) = match poster.queue_obj_id() {
                Some(queue) => self.early.commit(queue, message),
                None => (message, None),
            };
            let sinks = self.queue_sinks(poster);
            let mut decoder = (self.decoders).sender(Some(sender_context(poster, &message)), sinks);
            // Alone on its ring as it is taken: nothing behind it waits for the service thread.
            let alone = message.len() <= self.inline_walk_alone_max.load(Ordering::Relaxed)
                && claim
                    .as_ref()
                    .is_some_and(|claim| claim.nothing_published());
            let to_lane = self.goes_to_lane(&message) && !alone;
            let queue = poster.queue_obj_id();
            // Before the begin takes the message's views of the tables: a pipeline stored between
            // the two is in both, and none is in neither.
            let awaited = self.pending.named_by(&message);
            // One that uses an IOSurface, of a process that does not draw the display, waits for
            // its compiles, and those of the buffers before it on its queue, before it is
            // answered: a pipeline's one names, or one a dispatch waits for, which the begin reads.
            // A pipeline whose equal lives is stored with nothing compiled ([`Pending::compiles`]).
            let holds = self.pool.favoured() != Some(sender_context(poster, &message));
            let compiles = self.pending.compiles(&awaited);
            (decoder.hold_for_makes).set(holds && !compiles);
            // From before its begin, which reads it, until that wait ends.
            let compiling =
                (queue.filter(|_| holds && compiles)).and_then(|queue| decoder.compiling(queue));
            let mut begun =
                refusing(|| decoder.begin_taken(&self.device, &message, queue, to_lane));
            let read = match &mut begun {
                Ok(Ok(b)) => {
                    if let Some(early) = early {
                        b.pieces(early);
                    }
                    b.take_read()
                }
                _ => None,
            };
            let (ahead, waits) = read.unwrap_or_default();
            let compiling = compiling.or(waits);
            let (prepass, made, read_on_lane) = match &begun {
                Ok(Ok(_)) if ahead.is_some() => {
                    let (prepass, made) = self.hand_read(ahead);
                    (prepass, made, false)
                }
                Ok(Ok(b)) if b.computes() && self.walks_here_if_made(b, &message, alone) => {
                    let (prepass, made) = self.hand_prepass(&decoder, &message);
                    (prepass, made, false)
                }
                Ok(Ok(b)) if b.computes() => (None, false, true),
                _ => (None, true, false),
            };
            let walk = Walk {
                to_lane,
                alone,
                made,
                read_on_lane,
                awaited,
                compiling,
            };
            let begun = (begun, prepass, walk);
            self.carry_out(decoder, begun, carried, poster.clone(), message, claim);
        });
    }

    /// Whether the `COMMAND_BUFFER` `message`, begun as `begun` and `alone` on its ring as it was
    /// taken, may be walked on its queue's service thread where its pre-pass finds every dispatch
    /// made ([`Self::carry_out`]): one walked in its turn ([`Begun::ordered`]), one of
    /// [`INLINE_WALK_MAX`] bytes at most, or one alone. Any other goes to its lane whatever its
    /// pre-pass finds.
    fn walks_here_if_made(&self, begun: &Begun<P>, message: &[u8], alone: bool) -> bool {
        begun.ordered() || message.len() <= self.inline_walk_max.load(Ordering::Relaxed) || alone
    }

    /// The pre-pass of the `COMMAND_BUFFER` `message` `decoder` began
    /// ([`GraphicsDecoder::prepass`]), and whether every dispatch the buffer runs is made: each
    /// shape it hands over is one compile of the pool's, which its walk does not wait for. A
    /// shape the pool takes no compile of, its threads gone, is left to the walk. On the queue's
    /// service thread as the buffer is begun, or on its lane as its job starts
    /// ([`Walk::read_on_lane`]).
    fn hand_prepass(
        &self,
        decoder: &GraphicsDecoder<P>,
        message: &[u8],
    ) -> (Option<Prepass<P>>, bool) {
        self.hand_read(Some(decoder.prepass(message)))
    }

    /// Hands the pool what a pre-pass read ([`Self::hand_prepass`]), read in the buffer's begin
    /// where its answer could wait for it ([`Begun::take_read`]).
    fn hand_read(&self, ahead: Option<Ahead<P>>) -> (Option<Prepass<P>>, bool) {
        let Some(Ahead { prepass, made, .. }) = ahead else {
            return (None, false);
        };
        if let Some(prepass) = &prepass {
            let of = CompileOf::new(CompileKind::Prepass, prepass.cb_obj_id());
            for _ in 0..prepass.handed() {
                if self.pool.submit_noted(of, prepass.job()).is_err() {
                    break;
                }
            }
        }
        (prepass, made)
    }

    /// The rest of the `COMMAND_BUFFER` `message`'s work once it is begun (`begun`, on `decoder`,
    /// with its pre-pass, where it hands one), on its queue's lane where it took a turn there
    /// ([`GraphicsDecoder::lane`]), else here: it
    /// is walked and committed in its turn ([`GraphicsDecoder::finish_command_buffer`]), its
    /// pre-pass then closed before the decoder lets go of anything ([`Prepass::close`]), stood in
    /// for where it was not carried out, and reported through `poster` as
    /// [`Self::handle_metal`] reports a message, its failure posted in its turn too. The decoder
    /// lets go of what the message holds, and `carried` of the reset gate and of its place among
    /// the walks under way, before the report, which may wait for room on the ring.
    ///
    /// A buffer walked in its turn ([`Begun::ordered`], one that holds a video encoder) whose
    /// turn is next is carried out here, on the queue's service thread, rather than on the lane:
    /// it waits there for no buffer of its queue, and a lane's thread would first have to be
    /// woken or made for it (measured on the RTX 5080 host: 80 to 90 µs a picture). Its queue's
    /// next buffer is begun once it is committed; on the video driver's
    /// queues, a session's own each, that one holds a video encoder too and would have waited for
    /// this one's turn before its walk anyway.
    ///
    /// So is a short buffer, its message of [`INLINE_WALK_MAX`] bytes at most, whose commit would
    /// wait for nothing ([`GraphicsDecoder::may_commit_now`]): its turn is next, and no buffer of
    /// its process it is committed after is still to be committed. Its walk takes about what the
    /// lane thread's wake would, and its commit then follows at once, where on the lane each
    /// buffer of a drain (a guest's buffers committed back to back and waited for) paid a wake
    /// for its walk and another for the turn its commit waited on. The queue's next buffer is
    /// begun once it is committed, a walk of a few dozen ops later.
    ///
    /// So is a buffer of [`INLINE_WALK_ALONE_MAX`] bytes at most whose commit would wait for
    /// nothing and which was alone on its queue's ring as it was taken ([`Walk::alone`]): no
    /// buffer of the queue was there to be taken beside a lane's walk of it,
    /// and the lane's thread was not woken for it. Where its commit would wait after all, it
    /// goes to the lane as a short buffer does, its thread woken there.
    ///
    /// None of these is walked here where a dispatch of its runs a pipeline its pre-pass did not
    /// find made ([`Walk::made`]): that walk may wait for the pipeline's make, or for its stage's
    /// fill, a minute or two (`reims_vgpu_vulkan::core::platform::stage`), and here the queue's
    /// next messages would wait behind it. It goes to the lane, whose thread waits out of the
    /// lane's walks (`decode::lane`), the queue's next buffers taken and walked meanwhile. So does
    /// one that names a pipeline still compiling as it was begun ([`Walk::awaited`]), whose
    /// compile may wait for its stage's fill as long: its walk first waits there for the
    /// compile's store, or its cancel, or the device's reset ([`Pending::wait_on_lane`]), and its
    /// views of the tables then name the pipelines stored since
    /// ([`GraphicsDecoder::see_stored`]), as views taken after the stores would.
    ///
    /// A buffer carried out here lets its queue's `claim` go first, once begun
    /// ([`QueueClaim::let_go`]): a buffer the guest published behind it and asked `CB_SUBMITTED`
    /// of is offered to the host then, and one rung for during the walk at its doorbell, each
    /// answered where it waits for nothing, as while a lane's thread walks the one before it.
    /// Held through the walk, the claim kept the doorbell from answering it, and the answer came
    /// only at the service thread's take after the walk and the commit: measured on the RTX
    /// 5080 laptop host, a guest's `commitAndWaitUntilSubmitted` of a tiny buffer behind one of
    /// fills took 32-36 µs at the median and 70-240 at the 90th percentile, against 18 and
    /// 27-35 with that walk on the lane.
    fn carry_out(
        self: &Arc<Self>,
        decoder: GraphicsDecoder<P>,
        (begun, prepass, walk): BegunBuffer<P>,
        carried: Carried,
        poster: CompletionPoster,
        message: Vec<u8>,
        claim: Option<&mut QueueClaim<'_>>,
    ) {
        let lane = decoder.lane();
        let expected = walk.to_lane;
        let begun_whole = matches!(&begun, Ok(Ok(_)));
        let here = match &begun {
            Ok(Ok(_)) if !walk.made || !walk.awaited.is_empty() => false,
            Ok(Ok(b)) if !b.pieces_idle() => false,
            Ok(Ok(b)) if b.ordered() => decoder.turn_is_next(),
            Ok(Ok(_)) => {
                (message.len() <= self.inline_walk_max.load(Ordering::Relaxed) || walk.alone)
                    && decoder.may_commit_now()
            }
            _ => false,
        };
        let control = Arc::clone(self);
        let read_on_lane = walk.read_on_lane;
        let (awaited, compiling) = (walk.awaited, walk.compiling);
        // The trip's stamps (`trip`): the buffer's take and its begin here, on the queue's thread,
        // and its hand to the lane's.
        let (trip_taken, trip_begun) = reims_vgpu_graphics::trip::up();
        let trip_chain = reims_vgpu_graphics::trip::chain();
        let on_lane = lane.is_some() && !here;
        let trip_handed = if trip_begun != 0 && on_lane {
            reims_vgpu_graphics::trip::now_ns()
        } else {
            0
        };
        let job = move || {
            // Its job's start on its lane, where the presents' late-show lines are on: the
            // walk's, the wait for the pipelines it names among it (`present`).
            let walked = control.presents.late_now();
            let trip_start = if trip_begun != 0 {
                let start = reims_vgpu_graphics::trip::now_ns();
                trip::started(start, trip_begun, trip_handed);
                reims_vgpu_graphics::trip::set_job(trip_taken, start);
                reims_vgpu_graphics::trip::set_chain(trip_chain);
                start
            } else {
                0
            };
            entry::run(|| {
                let mut decoder = decoder;
                // The pipelines it names that were still compiling as it was begun, waited for out
                // of the lane's walks; its views then name those stored since.
                if matches!(&begun, Ok(Ok(_))) && !awaited.is_empty() {
                    control.pool.prioritize(&awaited);
                    let from = compile::made_line_on().then(|| control.pool.now());
                    decoder.waiting(|| control.pending.wait_on_lane(&awaited, &control.pool));
                    drop(compiling);
                    if let Some(from) = from {
                        let waited = control.pool.now().saturating_duration_since(from);
                        compile::lane_waited(&awaited, waited);
                    }
                    // Of a queue the device's reset ended as it waited: nothing of it is carried
                    // out, and nothing is owed.
                    if poster.stale() {
                        if let Some(prepass) = prepass {
                            prepass.close(WalkEnd::Unwalked, || control.pool.now());
                        }
                        drop(begun);
                        drop(decoder);
                        drop(carried);
                        return;
                    }
                    decoder.see_stored(&awaited);
                }
                // One the service thread never walks has its dispatches read now, before its walk,
                // through the views it walks with (those stored since its begin among them).
                let prepass = match &begun {
                    Ok(Ok(_)) if read_on_lane => control.hand_prepass(&decoder, &message).0,
                    _ => prepass,
                };
                // Its walk makes, at its first dispatch, the shapes no compile thread took.
                decoder.make_at_first_dispatch(prepass.as_ref().map(Prepass::untaken));
                let outcome = match begun {
                    Ok(Ok(begun)) => {
                        refusing(|| decoder.finish_command_buffer(&control.device, &message, begun))
                    }
                    Ok(Err(e)) => Ok(Err(e)),
                    Err(raise) => Err(raise),
                };
                // The pool gives its empty pieces back between the guest's work (`pool`, "While the
                // guest draws").
                if let Some(pool) = &control.shared_pool {
                    pool.committed();
                }
                // Committed to rt: the presents' late-show lines keep when, with its walk's start.
                if let (Some(walked), Some(queue)) = (walked, poster.queue_obj_id())
                    && matches!(outcome, Ok(Ok(())))
                {
                    let seqno = message_identity(&message).1;
                    control.presents.buffer_committed(queue, seqno, walked);
                }
                decoder.make_at_first_dispatch(None);
                // Nothing of its pre-pass outlives the views of the table its message holds.
                if let Some(prepass) = prepass {
                    prepass.close(WalkEnd::of(&outcome), || control.pool.now());
                }
                // A buffer of a context closed before it came is owed nothing: its queue ended.
                // A failure posted below comes after the video work its walk handed off, which
                // writes or reads the guest's surfaces, and after the commits of the buffers
                // before it.
                let failed = !matches!(outcome, Ok(Ok(())));
                let may = !matches!(outcome, Ok(Err(DecodeError::ContextClosed)));
                let stood_in = decoder.stand_in_or_wait(&control.device, &message, &outcome, may);
                if failed && !stood_in {
                    decoder.wait_turn();
                }
                let turn = decoder.take_turn();
                drop(decoder);
                drop(carried);
                control.report(&poster, &message, outcome, stood_in);
                drop(turn);
            });
            if trip_start != 0 {
                reims_vgpu_graphics::trip::set_job(0, 0);
                reims_vgpu_graphics::trip::set_chain(reims_vgpu_graphics::trip::Chain::NONE);
            }
        };
        match lane {
            Some(lane) if !here => lane.run(Box::new(job)),
            lane => {
                // A long buffer walked in its turn here: the lane's thread woken for it as it was
                // begun waits for it no more.
                if let Some(lane) = lane.filter(|_| expected) {
                    lane.withdraw();
                }
                // Begun, its place among the queue's buffers taken: the queue's next buffer may
                // be answered while this one is walked here, as while a lane's thread walks it.
                if let Some(claim) = claim.filter(|_| begun_whole) {
                    claim.let_go();
                }
                job();
            }
        }
    }

    /// Whether the `COMMAND_BUFFER` `message` goes to its queue's lane wherever it is not walked
    /// in its turn with its turn next, nor alone on its ring ([`Self::carry_out`]): it is longer
    /// than the service thread walks itself, [`INLINE_WALK_MAX`] bytes.
    fn goes_to_lane(&self, message: &[u8]) -> bool {
        message.len() > self.inline_walk_max.load(Ordering::Relaxed)
    }

    /// [`Host::answer_command_buffer`]: answers the last of the `COMMAND_BUFFER`s `messages` of
    /// the queue `poster` posts onto `CB_SUBMITTED`, on a doorbell's thread or on the lane's
    /// thread that ends
    /// its queue's thread's wait for ring 0, before the queue's service thread hands it over,
    /// where it gets that at its take and nothing need be waited for or allocated (`decode`'s
    /// [`Decoders::answer_at_doorbell`]): each runs on that queue, no
    /// reset is under way, every lock it takes is free, each tried, no pipeline one names is still
    /// compiling but one whose equal lives ([`Pending::no_compile_named_by`]), and no no-copy
    /// buffer of its context is being made on the surface worker
    /// ([`Self::start_over_pages`]), which its begin waits for. Its `CB_SUBMITTED` is
    /// posted through `poster` waiting for nothing, and its `CB_SCHEDULED` after it where no buffer
    /// before it on its queue owes its own, once
    /// its turn in its queue's lane and its ticket in the commit order are taken, after those of
    /// the buffers ahead of it, which each one's begin
    /// on the service thread takes in their place ([`Self::begin_command_buffer`]), so the
    /// guest's later buffers are committed after it as they would be had it been answered there.
    /// How many of `messages`, from the first, took theirs.
    fn answer_command_buffer(&self, poster: &CompletionPoster, messages: &[&[u8]]) -> usize {
        use reims_vgpu_graphics::trip::{Count, note};
        let placed = self.answer_buffers(poster, messages, false);
        note(match placed {
            Ok(placed) if placed == messages.len() => Count::Answered,
            Ok(_) => Count::AskQueue,
            Err(why) => why,
        });
        placed.unwrap_or(0)
    }

    /// [`Host::place_command_buffer`]: the `COMMAND_BUFFER` `message`'s place among its queue's
    /// buffers as the queue's service thread takes it, and its answer where it asks for one
    /// (`decode`'s [`Decoders::place_at_take`]), under [`Self::answer_command_buffer`]'s
    /// conditions.
    fn place_command_buffer(&self, poster: &CompletionPoster, message: &[u8]) -> bool {
        self.answer_buffers(poster, &[message], true) == Ok(1)
    }

    /// [`Self::answer_command_buffer`], or, `taken`, [`Self::place_command_buffer`] of the one:
    /// how many took their places, or what kept them.
    fn answer_buffers(
        &self,
        poster: &CompletionPoster,
        messages: &[&[u8]],
        taken: bool,
    ) -> Result<usize, reims_vgpu_graphics::trip::Count> {
        use reims_vgpu_graphics::trip::Count;
        let Some(asker) = messages.last() else {
            return Ok(0);
        };
        // The host sees the buffers: the presents' late-show lines keep when (`present`).
        if let Some(queue) = poster.queue_obj_id() {
            for message in messages {
                self.presents
                    .buffer_seen(queue, message_identity(message).1);
            }
        }
        if (messages.iter()).any(|message| {
            foreign_queue(poster, message) || !self.pending.no_compile_named_by(message)
        }) {
            return Err(Count::AskCompile);
        }
        // One whose first ops came before it, and are not all with its recording, is answered as it
        // is begun: what its begin waits for is in them, and nothing here has read them.
        if let Some(queue) = poster.queue_obj_id()
            && !(messages.iter()).all(|message| self.early.recorded_whole(queue, message))
        {
            return Err(Count::AskPlain);
        }
        let context = sender_context(poster, asker);
        if (self.pages_buffers).try_any(std::iter::once(pages_context(context))) != Some(false) {
            return Err(Count::AskSurface);
        }
        // No reset under way: the decoder's reset lets go of what the answer keeps on the queue.
        let Some(_gate) = self.reset_gate.try_read() else {
            return Err(Count::AskCompile);
        };
        if poster.stale() {
            return Err(Count::AskCompile);
        }
        let post = |record: &[u8]| poster.try_post(record);
        let want = |seqno| poster.want_scheduled(seqno);
        match taken {
            true => {
                let placed = (self.decoders).place_at_take(context, asker, post, want);
                Ok(usize::from(placed))
            }
            false => (self.decoders).answer_at_doorbell(context, messages, post, want),
        }
    }

    /// [`Host::command_buffer_piece`]: takes `ops`, those of `piece`, of a command buffer the
    /// process of the queue `poster` posts onto still encodes, on the queue's service thread, and
    /// has the queue's lane record them where they may be (`decode::early`); or lets go of the
    /// buffer, where the piece says it is abandoned.
    fn command_buffer_piece(
        &self,
        poster: &CompletionPoster,
        piece: &RgfxCommandBufferPiece,
        ops: Vec<u8>,
    ) {
        let Some(queue) = poster.queue_obj_id() else {
            return;
        };
        entry::run(|| {
            // As a command buffer's ([`Self::begin_command_buffer`]): held to the end of its walk.
            let carried = Carried {
                _gate: self.reset_gate.read_arc(),
                _walk: (self.walks).begin(queue, piece.header.seqno),
            };
            if poster.stale() {
                return;
            }
            if piece.flags & RGFX_PIECE_ABANDONED != 0 {
                self.early.abandon(queue, piece.cb_obj_id);
                return;
            }
            // Asked before the piece's view of the tables is taken: a pipeline stored between the
            // two is in it.
            let compiles = self.pending.named_in(&ops);
            let context = decode::context_of(queue);
            let decoder = (self.decoders).sender(Some(context), self.queue_sinks(poster));
            let taken = (self.early).take(&decoder, queue, piece, ops, compiles);
            if let Some((early, lane)) = taken {
                lane.run(Box::new(move || {
                    entry::run(|| {
                        early.record();
                        drop(early);
                        drop(carried);
                    });
                }));
            }
        });
    }

    /// [`Host::scheduled_ask`]: a thread of the process of the queue `poster` posts onto waits for
    /// the queue's command buffer the `SCHEDULED_ASK` `message` names to be scheduled, on the
    /// queue's service thread, which began that buffer before it: its `CB_SCHEDULED` is posted
    /// through `poster` where it may be now ([`GraphicsDecoder::ask_scheduled`]). Nothing is
    /// posted for the ask itself, nor where a reset ended the queue.
    fn scheduled_ask(&self, poster: &CompletionPoster, message: &[u8]) {
        let (Ok((ask, _)), Some(queue)) = (
            RgfxScheduledAsk::read_from_prefix(message),
            poster.queue_obj_id(),
        ) else {
            return;
        };
        // On a quiet queue the buffer's `CB_SCHEDULED` raises once posted, or its ring's vector
        // is raised now where the record is posted already (`CompletionPoster::want_scheduled`).
        poster.want_scheduled(ask.cb_seqno);
        entry::run(|| {
            let _carried = self.reset_gate.read();
            if poster.stale() {
                return;
            }
            let decoder = self.sender(poster, message);
            decoder.ask_scheduled(queue, ask.cb_seqno, ask.cb_obj_id);
        });
    }

    /// A pipeline create from ring 0: prepared here, on its context's lane, with the decoder's
    /// table (a malformed create or one naming no library is refused here, as the decoder refuses
    /// it, and answered refused at once), marked pending, and compiled on the compile pool, so
    /// ring 0 goes on meanwhile; its reply goes through `poster` when the compile has made its
    /// answers, before its store ([`Self::compile`], [`Self::settle`]).
    fn start_pipeline(self: &Arc<Self>, poster: &CompletionPoster, message: &[u8]) {
        let prepared = entry::run(|| {
            let decoder = self.sender(poster, message);
            let prepared = decoder
                .prepare_pipeline(message)
                .map(|job| (self.pending.begin(job.obj_id, job.key()), job));
            // One the bundle posted unanswered stands refused: its draws are dropped, and the
            // command buffers that name it run the rest and fail with Metal's invalid-resource
            // error (`decode::refused`). Under the reset gate, as every store is.
            if prepared.is_err() {
                let _carried = self.reset_gate.read();
                if !poster.stale() {
                    let (ty, _, obj_id) = message_identity(message);
                    decoder.refuse(obj_id, ty, decode::refused::Cause::Other);
                }
            }
            prepared
        });
        let (ticket, job) = match prepared {
            Ok(prepared) => prepared,
            Err(e) => {
                let (ty, seqno, obj_id) = message_identity(message);
                // The first of each why and kind of create at warn, and the rest counted under
                // both, so the counts' line says which kinds were folded.
                let made = pipeline_create_kind(ty);
                refused_creates::say(
                    &format!("{e:?} of a {made} create"),
                    &decode::function_names(message),
                    &format!(
                        "a {made} pipeline create (type {ty:#x}, seqno {seqno}, object \
                         {obj_id:#x}) was not carried out: {e:?}"
                    ),
                );
                e.count();
                // Refused at its op, and answered at once: its process waits for the reply.
                if let Some(refused) = refused_reply(message) {
                    poster.post(refused.as_bytes());
                    self.create_waits.replied(obj_id, seqno);
                } else {
                    self.create_waits.let_go(obj_id, seqno);
                }
                return;
            }
        };
        let of = CompileOf::new(CompileKind::Pipeline, job.obj_id);
        let what = job.what().to_owned();
        let again = job.key().is_some_and(|key| self.pending.made_lives(key));
        self.decoder().makes().created(job.obj_id, &what, again);
        let me = Arc::clone(self);
        let poster = poster.clone();
        if let Err(compile) = self.pool.submit_described(
            of,
            what,
            Box::new(move || me.compile(job, ticket, poster, false)),
        ) {
            compile();
        }
    }

    /// Compiles a prepared pipeline create, pending under `ticket`, under a library
    /// entry, with no lock held, and settles it ([`Self::settle`]).
    ///
    /// A compute create whose make the platform refused for a stage whose compile runs outside the
    /// process, naming the stage's fill ([`stage::making`]), is held instead: it stays pending, the
    /// pool's thread let go, until that fill ends ([`Self::held_end`]), and is then made again,
    /// `remade`, once; or, after a guess's fill (`FillEnd::Guessed`), as for the first time, as the
    /// store may have let go of what that filled. The guesses the platform hands out with the
    /// refusal, at the creates that may follow, go to the pool behind every other compile. A remade
    /// create settles whatever its make answers, a refusal counted
    /// ([`compile::HELD_CREATE_REFUSED`]).
    fn compile(
        self: &Arc<Self>,
        job: PipelineJob<P>,
        ticket: Ticket,
        poster: CompletionPoster,
        remade: bool,
    ) {
        entry::run(|| {
            let creating = Creating::of(&job, ticket);
            let again = if remade { None } else { job.again() };
            let (compiled, held) = stage::making(|| compile_refusing::<P>(&self.device, job));
            match (held, again) {
                (Some(Held { fill, guesses }), Some(again)) if compiled.is_refused() => {
                    log::info!(
                        "a pipeline create (seqno {}, object {:#x}) waits for its stage's fill: {}",
                        creating.seqno,
                        creating.obj_id,
                        again.names()
                    );
                    // What asks for it meanwhile moves its make again ahead.
                    self.pool.hold_create(creating.obj_id);
                    for guess in guesses {
                        // Its fill waits for nothing here: one the pool has no thread for is not
                        // made.
                        let of = CompileOf::new(CompileKind::Guess, creating.obj_id);
                        let _ = self
                            .pool
                            .submit(of, Box::new(move || Self::guess_alone(guess)));
                    }
                    let me = Arc::clone(self);
                    fill.on_end(move |end| me.held_end(end, again, creating, poster, compiled));
                }
                _ => {
                    if remade && compiled.is_refused() {
                        reims_vgpu_vulkan::answer::count_kind(compile::HELD_CREATE_REFUSED);
                    }
                    self.settle(compiled, creating, &poster)
                }
            }
        });
    }

    /// Runs `guess`, at a create that may follow a held one, in a refusal scope of its own: a death
    /// or a panic in it, over a kernel no program asked for yet, ends that guess alone, and the
    /// create it guessed at, if one comes, says what it met.
    fn guess_alone(guess: stage::Guess) {
        entry::run(|| {
            if let Err(refusal) = reims_vgpu_vulkan::core::raise::refusals::refusing(guess) {
                log::info!("a guess at a later pipeline create ended: {refusal}");
            }
        });
    }

    /// The end of the fill a held compute create waits for ([`Self::compile`]), on the thread
    /// that ends it, or at once where it had ended. Where it filled the store, for the create or
    /// for a guess at it, and no destroy,
    /// close or reset cancelled the create, its make, `again`, is made again on the pool; after a
    /// breach or a failed fill, or the create's cancel, the make's first refusal, `first`,
    /// settles it there ([`Self::settle`]), counted after a breach or a failed fill
    /// ([`compile::HELD_CREATE_REFUSED`]); and after a cancelled fill (the device's reset, the
    /// process's exit) the create is let go of here, unstored and its answer not kept, its
    /// reply posted where the ring has room, waiting for nothing.
    fn held_end(
        self: &Arc<Self>,
        end: FillEnd,
        again: PipelineJob<P>,
        creating: Creating,
        poster: CompletionPoster,
        first: CompiledPipeline<P>,
    ) {
        if end == FillEnd::Cancelled {
            entry::run(|| {
                self.pool.let_go_of_create(creating.obj_id);
                self.pending.finish(creating.ticket);
                if !poster.try_post(&first.reply().bytes()) {
                    log::debug!(
                        "a pipeline create (seqno {}, object {:#x}) let go of at its fill's \
                         cancel: its reply found no room",
                        creating.seqno,
                        creating.obj_id
                    );
                    self.create_waits.let_go(creating.obj_id, creating.seqno);
                } else {
                    self.create_waits.replied(creating.obj_id, creating.seqno);
                }
                drop(again);
                drop(first);
            });
            return;
        }
        let what = again.what().to_owned();
        let me = Arc::clone(self);
        let settle = move || {
            let filled = matches!(end, FillEnd::Filled | FillEnd::Guessed);
            if filled && me.pending.live(creating.ticket) {
                drop(first);
                me.compile(again, creating.ticket, poster, end == FillEnd::Filled);
            } else {
                entry::run(|| {
                    drop(again);
                    if !filled {
                        reims_vgpu_vulkan::answer::count_kind(compile::HELD_CREATE_REFUSED);
                    }
                    me.settle(first, creating, &poster);
                });
            }
        };
        let of = CompileOf::new(CompileKind::Pipeline, creating.obj_id);
        if let Err(settle) = self.pool.submit_described(of, what, Box::new(settle)) {
            settle();
        }
    }

    /// Settles a pipeline create's compile, `compiled`, of the create `creating`, in two steps
    /// (the `compile` module's docs, "Order"): first posting the reflection/refusal reply on the
    /// current thread ([`Self::post_reply`]) so ring 0 unblocks immediately, then submitting
    /// [`Self::store_made`] (driver `finish` + table insert) as a lower-priority [`CompileKind::Finish`]
    /// job so synchronous pipeline replies never wait behind unreferenced `vkCreate*Pipelines` work.
    fn settle(
        self: &Arc<Self>,
        compiled: CompiledPipeline<P>,
        creating: Creating,
        poster: &CompletionPoster,
    ) {
        self.post_reply(&compiled, creating, poster);
        if compiled.is_refused() || !self.pending.live(creating.ticket) {
            self.store_made(compiled, creating);
            return;
        }
        let of =
            CompileOf::new(CompileKind::Finish, creating.obj_id).of_compute(compiled.is_compute());
        let me = Arc::clone(self);
        let store: crate::graphics::compile::CompileJob =
            Box::new(move || entry::run(|| me.store_made(compiled, creating)));
        if let Err(store) = self.pool.submit(of, store) {
            store();
        }
    }

    /// The reply step of a create's settling ([`Self::settle`]): logs the refusal of `compiled`,
    /// the create `creating`'s compile, with its functions' names ([`refused_creates`]), and posts
    /// its reply through `poster`, which ends the create's wait for the counts line
    /// (`create_waits`). Every answer the reply carries was made by the make's first step; the
    /// pipeline stays pending, so whatever names it from now on waits for its store.
    fn post_reply(
        &self,
        compiled: &CompiledPipeline<P>,
        creating: Creating,
        poster: &CompletionPoster,
    ) {
        let Creating { obj_id, seqno, .. } = creating;
        if let Some(reason) = compiled.refusal() {
            refused_creates::say(
                reason,
                compiled.names(),
                &format!(
                    "a pipeline create (seqno {seqno}, object {obj_id:#x}) was refused: {reason}"
                ),
            );
        }
        poster.post(&compiled.reply().bytes());
        self.create_waits.replied(obj_id, seqno);
    }

    /// The store step of a create's settling ([`Self::settle`]), after its reply: finishes the
    /// make of `compiled`, the create `creating`'s compile, on this thread
    /// ([`CompiledPipeline::finish`]), where no destroy, close or reset cancelled it since its
    /// compile began and no later create of its id took the id's entry ([`Pending::live`]); and
    /// stores the pipeline where it is still live, as made where its finish failed (the late
    /// failure, [`decode::FINISH_FAILED`]), its draws and dispatches making what the finish left
    /// again at their encode. A create no longer live has its finish skipped and its pipeline
    /// never stored.
    fn store_made(&self, compiled: CompiledPipeline<P>, creating: Creating) {
        let Creating {
            seqno,
            seen_from,
            ticket,
            ..
        } = creating;
        let live = || self.pending.live(ticket);
        if live() && compiled.finish(seqno) {
            compiled.hold(|key| self.pending.made(key));
        }
        // Stored where no destroy, close or reset cancelled it and its ticket is its id's newest,
        // under the lock of its table, which its destroy removes from after cancelling it; a reset
        // waits for the store.
        let _carried = self.reset_gate.read();
        (self.decoder()).finish_pipeline_if(compiled, Some(seen_from), live);
        self.pending.finish(ticket);
    }

    /// A library lookup from ring 0, answered at once: a hit binds the library's new id to the
    /// library the device keeps under its key, and no bytes cross.
    fn lookup_library(&self, poster: &CompletionPoster, message: &[u8]) {
        let (seqno, status) = entry::run(|| self.sender(poster, message).lookup_library(message));
        let (obj_id, size) = RgfxLibraryLookup::read_from_prefix(message)
            .map_or((0, 0), |(m, _)| (m.obj_id, m.slice_size));
        // Each guest process's library lookups: a debug line of its own target, which a run that
        // times the guest's launches names (`reims_vgpu::graphics::library=debug`).
        log::debug!(
            target: "reims_vgpu::graphics::library",
            "library lookup (object {obj_id:#x}, {size} bytes): {}",
            if status == RGFX_STATUS_OK { "hit" } else { "miss" }
        );
        if let Some(seqno) = seqno {
            poster.post(complete(seqno, status).as_bytes());
        }
    }

    /// A `PAGES_BUFFER_ADDRESS` from ring 0, answered at once through `poster` with the GPU
    /// address of the sender's buffer or heap it names, or whether its texture was made
    /// ([`GraphicsDecoder::pages_buffer_address`]). It is carried out after the sender's
    /// messages before it: the object's create in ring order, and a pages buffer's make on
    /// the surface worker ([`Self::wait_for_pages_buffers`]), which waits for its block's view's
    /// address: the address is the one the buffer lies at.
    fn pages_buffer_address(&self, poster: &CompletionPoster, message: &[u8]) {
        let answer = entry::run(|| self.sender(poster, message).pages_buffer_address(message));
        if let Some(answer) = answer {
            poster.post(answer.as_bytes());
        }
    }

    /// A `MANAGED_TEXTURE_PLACE` from ring 0, answered at once through `poster`: whether the
    /// sender's `Managed` texture lies over its CPU copy
    /// ([`GraphicsDecoder::managed_texture_place`]). It is carried out after the sender's messages
    /// before it, the texture's create among them, and waits for no command buffer. Counted, with
    /// its wait since `taken_at`, on the copies' line (`copy_counts`).
    fn managed_texture_place(
        &self,
        poster: &CompletionPoster,
        message: &[u8],
        taken_at: Option<MonoTime>,
    ) {
        let answer = entry::run(|| self.sender(poster, message).managed_texture_place(message));
        if let Some((seqno, status)) = answer {
            poster.post(complete(seqno, status).as_bytes());
        }
        copy_counts::place_asked(|| {
            taken_at.map_or(std::time::Duration::ZERO, |at| {
                self.pool.now().saturating_duration_since(at)
            })
        });
    }

    /// A `PIPELINE_AWAIT` from ring 0: answered through `poster` once the pipeline it names is no
    /// longer pending ([`Pending::on_end`]), at once where it is not now. It is carried out after
    /// the sender's messages before it, so the create it follows is pending or has ended. The
    /// answer waits for nothing where it is given, with the reset's gate held or on a lane, and
    /// says OK however the compile ended: a refusal is the create's reply. Counted, with its wait
    /// and whether the scanout's owner asked (`create_waits`).
    fn pipeline_await(self: &Arc<Self>, poster: &CompletionPoster, message: &[u8]) {
        let (_, seqno, _) = message_identity(message);
        let Some(pipeline) = compile::awaited_pipeline(message) else {
            poster.post(complete(seqno, RGFX_STATUS_INVALID_ARGUMENT).as_bytes());
            return;
        };
        let asked = self.pool.now();
        create_waits::await_asked(self.pool.favoured() == Some(sender_context(poster, message)));
        let me = Arc::downgrade(self);
        let poster = poster.clone();
        self.pending.on_end(
            pipeline,
            Box::new(move || {
                poster.post_unwaiting(complete(seqno, RGFX_STATUS_OK).as_bytes(), None);
                if let Some(me) = me.upgrade() {
                    let waited = me.pool.now().saturating_duration_since(asked);
                    create_waits::await_answered(waited);
                }
            }),
        );
    }

    /// A heap texture size query from ring 0, answered at once through `poster`: the device's
    /// size and alignment, or a refusal, which the guest answers by a bound of its own.
    fn heap_texture_size(&self, poster: &CompletionPoster, message: &[u8]) {
        let answer = entry::run(|| {
            self.sender(poster, message)
                .heap_texture_size_and_align(&self.device, message)
        });
        if let Some(answer) = answer {
            poster.post(answer.as_bytes());
        }
    }

    /// A shared event's name, import or unname from ring 0, the kext's for a process that hands
    /// its event to another or makes one of its own from another's, and for the port it gave out
    /// gone (`decode::shares`), a name and an import answered at once through `poster`: a name's
    /// `COMPLETE`, an import's `SHARED_EVENT_VALUE`. The values other holders give the event go to
    /// the sender's listen queue's completion ring, posted there waiting for nothing.
    fn share_event(&self, poster: &CompletionPoster, message: &[u8]) {
        let (ty, _, obj_id) = message_identity(message);
        if ty == RGFX_CMD_SHARED_EVENT_UNNAME {
            let decoder = (self.decoders).sender(Some(0), Sinks::default());
            entry::run(|| decoder.unname_shared_event(message));
            return;
        }
        // Both messages name the listen queue after the name.
        let listen_queue = RgfxSharedEventName::read_from_prefix(message)
            .map_or(0, |(m, _)| m.listen_queue_obj_id);
        let listen = self.presents.queue_poster(listen_queue).map(|ring| {
            Arc::new(move |m: &RgfxEventSignalled| ring.try_post(m.as_bytes())) as ListenSink
        });
        let decoder = self.sender(poster, message);
        if ty == RGFX_CMD_SHARED_EVENT_NAME {
            let (seqno, status) = entry::run(|| decoder.name_shared_event(message, listen));
            log::debug!("shared event {obj_id:#x} named for other processes: status {status}");
            if let Some(seqno) = seqno {
                poster.post(complete(seqno, status).as_bytes());
            }
        } else {
            let answer = entry::run(|| decoder.import_shared_event(message, listen));
            if let Some(answer) = answer {
                log::debug!(
                    "shared event {obj_id:#x} made from another process's: status {}, value {}",
                    answer.status,
                    answer.value
                );
                poster.post(answer.as_bytes());
            }
        }
    }

    /// A shared texture's name, import or unname from ring 0, the kext's for a process that hands
    /// its texture to another or opens one another process handed it, and for the handle it named
    /// gone (`decode::shared_textures`), a name and an import answered at once through `poster`:
    /// a name's `COMPLETE`, an import's `SHARED_TEXTURE`. An import the platform raises or dies at
    /// is answered `NOT_FOUND`, as one it refuses, and makes nothing.
    fn share_texture(&self, poster: &CompletionPoster, message: &[u8]) {
        let (ty, _, obj_id) = message_identity(message);
        if ty == RGFX_CMD_SHARED_TEXTURE_UNNAME {
            let decoder = (self.decoders).sender(Some(0), Sinks::default());
            entry::run(|| decoder.unname_shared_texture(message));
            return;
        }
        if ty == RGFX_CMD_SHARED_TEXTURE_NAME {
            let (seqno, status) =
                entry::run(|| self.sender(poster, message).name_shared_texture(message));
            log::debug!("shared texture {obj_id:#x} named for other processes: status {status}");
            if let Some(seqno) = seqno {
                poster.post(complete(seqno, status).as_bytes());
            }
            return;
        }
        let what = "a shared texture's import";
        let ask = |decoder: &GraphicsDecoder<P>| decoder.import_shared_texture(message);
        let answer = self.answer_of(poster, message, what, RGFX_STATUS_NOT_FOUND, ask);
        if let Some(answer) = answer {
            log::debug!(
                "shared texture {obj_id:#x} opened from another process's: status {}",
                answer.status
            );
            poster.post(answer.as_bytes());
        }
    }

    /// The answer to `message`, `what` of ring 0's, that `ask` has the sender's decoder make: one
    /// of status `raised` where the platform raises or dies at it, logged. `None` for a message
    /// too short to carry its seqno.
    fn answer_of<A: Answer>(
        &self,
        poster: &CompletionPoster,
        message: &[u8],
        what: &str,
        raised: u32,
        ask: impl FnOnce(&GraphicsDecoder<P>) -> RaiseResult<Option<A>>,
    ) -> Option<A> {
        let decoder = self.sender(poster, message);
        let answer = entry::run(|| refusing(|| ask(&decoder)));
        answer.unwrap_or_else(|raise| {
            let (ty, seqno, obj_id) = message_identity(message);
            log::warn!(
                kind:% = format_args!("{what}: {raise}");
                "{what} (type {ty:#x}, seqno {seqno}, object {obj_id:#x}) faulted: {raise}"
            );
            let (header, _) = RgfxMsgHeader::read_from_prefix(message).ok()?;
            Some(A::of(header.seqno, raised))
        })
    }

    /// Answers `message` through `poster` as [`Self::answer_of`] says, refused where the platform
    /// raises, and logs a status that is not `RGFX_STATUS_OK` ([`not_ok_said`]).
    fn answer_with<A: Answer>(
        &self,
        poster: &CompletionPoster,
        message: &[u8],
        what: &str,
        ask: impl FnOnce(&GraphicsDecoder<P>) -> RaiseResult<Option<A>>,
    ) {
        if let Some(answer) = self.answer_of(poster, message, what, RGFX_STATUS_REFUSED, ask) {
            not_ok_said(what, message, answer.status());
            poster.post(answer.as_bytes());
        }
    }

    /// A rasterization rate map's create or reset from ring 0, answered at once through `poster`
    /// with the map's state (`RATE_MAP_STATE`), the map stored under its id before the answer
    /// (`decode::rate_map`). A create or reset the platform raises or dies at is answered refused,
    /// as one it refuses, and makes nothing.
    fn rate_map_state(&self, poster: &CompletionPoster, message: &[u8]) {
        let what = "a rate map's create or reset";
        let reset = message_identity(message).0 == RGFX_CMD_RATE_MAP_RESET;
        self.answer_with(poster, message, what, |decoder| {
            decoder.rate_map_state(&self.device, message, reset)
        });
    }

    /// A compute pipeline state's function handle or visible function table from ring 0
    /// (`FUNCTION_HANDLE_CREATE`, `FUNCTION_TABLE_CREATE`), made and answered at once through
    /// `poster` (`FUNCTION_POINTER_STATE`, `decode::function_table`), after the compile of the
    /// state it names where that is still under way. A create the platform raises at is answered
    /// refused.
    fn function_pointer_state(&self, poster: &CompletionPoster, message: &[u8]) {
        if let Some(pipeline) = decode::function_table_pipeline(message) {
            self.pool.prioritize(&[pipeline]);
            self.pending.wait_for_ids(&[pipeline]);
        }
        let what = "a function handle's or table's create";
        let ask = |decoder: &GraphicsDecoder<P>| decoder.function_pointer_state(message);
        let Some(answer) = self.answer_of(poster, message, what, RGFX_STATUS_REFUSED, ask) else {
            return;
        };
        // A handle Metal answers nil for (a function the state does not link) is not found, as
        // asked; the rest are logged.
        let handle = message_identity(message).0 == RGFX_CMD_FUNCTION_HANDLE_CREATE;
        if !(handle && answer.status == RGFX_STATUS_NOT_FOUND) {
            not_ok_said(what, message, answer.status);
        }
        poster.post(answer.as_bytes());
    }

    /// A dynamic library's create from ring 0, answered through `poster` (`COMPLETE`,
    /// `decode::dynamic_library`) once the library it names is made. A create the platform raises
    /// at is answered refused.
    fn dynamic_library_create(&self, poster: &CompletionPoster, message: &[u8]) {
        let what = "a dynamic library create";
        let ask = |decoder: &GraphicsDecoder<P>| {
            let answer = decoder.dynamic_library_create(&self.device, message)?;
            Ok(answer.map(|(seqno, status)| complete(seqno, status)))
        };
        let Some(answer) = self.answer_of(poster, message, what, RGFX_STATUS_REFUSED, ask) else {
            return;
        };
        if answer.status != RGFX_STATUS_OK {
            let (ty, seqno, obj_id) = message_identity(message);
            dynamic_library_failed(ty, seqno, obj_id, answer.status);
        }
        poster.post(answer.as_bytes());
    }

    /// A rasterization rate map's query from ring 0, answered at once through `poster`
    /// (`RATE_MAP_ANSWER`, `decode::rate_map`). A query the platform raises or dies at, where
    /// Metal ends the process, is answered refused.
    fn rate_map_query(&self, poster: &CompletionPoster, message: &[u8]) {
        let ask = |decoder: &GraphicsDecoder<P>| decoder.rate_map_answer(message);
        let what = "a rate map's query";
        if let Some(answer) = self.answer_of(poster, message, what, RGFX_STATUS_REFUSED, ask) {
            poster.post(answer.as_bytes());
        }
    }

    /// A sampler create from ring 0, answered at once through `poster` with the sampler's
    /// `gpuResourceID` (`SAMPLER_STATE`), which the guest's sampler answers and its argument
    /// buffers hold: the id the platform numbers it by, in the one space the host's own samplers
    /// and its pipelines' take theirs from, so none is held twice. The sampler is stored under its
    /// id before the answer. A create the platform raises at is answered refused, as one it
    /// refuses.
    fn create_sampler(&self, poster: &CompletionPoster, message: &[u8]) {
        self.answer_with(poster, message, "a sampler create", |decoder| {
            decoder.sampler_state(&self.device, message)
        });
    }

    /// Waits for the no-copy buffers and heaps of `message`'s context being made on the surface
    /// worker ([`Self::start_over_pages`]), which it may name.
    fn wait_for_pages_buffers(&self, poster: &CompletionPoster, message: &[u8]) {
        let context = sender_context(poster, message);
        let key = pages_context(context);
        if !self.pages_buffers.any(std::iter::once(key)) {
            return;
        }
        let begun = self.pool.now();
        let ring_0 = poster.queue_obj_id().is_none();
        self.pages_buffers.wait(key);
        let (ty, seqno, _) = message_identity(message);
        log::debug!(
            target: "reims_vgpu::graphics::surface_pages",
            "a message (type {ty:#x}, seqno {seqno}) of context {context} on {} waited {} us for \
             its no-copy buffers being made",
            if ring_0 { "ring 0" } else { "its queue's ring" },
            self.pool.now().saturating_duration_since(begun).as_micros()
        );
    }

    /// A `BUFFER_OVER_PAGES` from ring 0 that makes its pages block's view (the block's first),
    /// follows its block's `SURFACE_PAGES` still on the surface worker, or follows another of its
    /// context's still being made: begun here, in ring order, and carried out on the surface worker
    /// behind its block's jobs handed to it before (another block's may be made first:
    /// `decode::worker`), or on the views worker behind its block's view still being made there
    /// after its `SURFACE_PAGES`' answer ([`GraphicsDecoder::on_surface_worker`]), so the view's
    /// mapping and import hold neither ring 0 nor the views' lock (`decode::surface_pages`). Until
    /// it is made its context and its block are unsettled ([`Self::pages_buffers`]): every later
    /// message of the context waits for it ([`Self::handle_metal`]), none of its command buffers
    /// is answered at a doorbell ([`Self::answer_command_buffer`]), and its block's release, a new
    /// `SURFACE_PAGES` of its block and its context's close wait for it, so each sees the buffer as
    /// right after its create. Made under the reset gate, held shared recursively, as the surface
    /// worker's other jobs are; where the device was reset since, nothing is made. Whether it was
    /// handed over; else it is carried out here.
    fn start_over_pages(self: &Arc<Self>, poster: &CompletionPoster, message: &[u8]) -> bool {
        let Some(block) = over_pages_block(message) else {
            return false;
        };
        let context = pages_context(sender_context(poster, message));
        let decoder = self.decoder();
        if !self.pages_buffers.any([context, block].into_iter())
            && !decoder.over_pages_makes(message)
        {
            return false;
        }
        let begun = self.pool.now();
        let settles = (
            self.pages_buffers.begin(context, 0, begun),
            self.pages_buffers.begin(block, 0, begun),
        );
        let carry = (poster.clone(), message.to_vec(), block, settles);
        decoder.on_surface_worker(block, Arc::clone(self).over_pages_job(carry));
        true
    }

    /// The carrying out of a `BUFFER_OVER_PAGES` handed to the surface worker
    /// ([`Self::start_over_pages`]): `carry` is its poster, the message, its block and its settles,
    /// which drop once it is made. Made under the reset gate, held shared recursively; where the
    /// device was reset since, nothing is made. Its debug line says how long after its begin it was
    /// made, and how long after it the worker took it up (its wait behind the worker's other jobs).
    fn over_pages_job(
        self: Arc<Self>,
        carry: (CompletionPoster, Vec<u8>, u64, (Settle, Settle)),
    ) -> Job {
        const TARGET: &str = "reims_vgpu::graphics::surface_pages";
        let (poster, message, block, settles) = carry;
        Box::new(move || {
            // When the worker took it up, for its line: read only where the line is on.
            let started =
                log::log_enabled!(target: TARGET, log::Level::Debug).then(|| self.pool.now());
            let outcome = {
                let _carried = self.reset_gate.read_recursive();
                if poster.stale() {
                    return;
                }
                let mut decoder = (self.decoders)
                    .sender(Some(sender_context(&poster, &message)), self.sinks(&poster));
                decoder.decode_refusing(&self.device, &message)
            };
            self.report(&poster, &message, outcome, false);
            let begun = settles.0.begun;
            log::debug!(
                target: TARGET,
                "BUFFER_OVER_PAGES of the block at {block:#x} made on the worker {} us after its \
                 begin, taken up {} us after it",
                self.pool.now().saturating_duration_since(begun).as_micros(),
                started.map_or_else(
                    || "unknown".to_owned(),
                    |s| s.saturating_duration_since(begun).as_micros().to_string()
                )
            );
            drop(settles);
        })
    }

    /// An `ICB_CREATE` from ring 0: unsettled here, in ring order, and made on the ICB worker,
    /// behind its context's creates handed to it before ([`Self::create_icb`]), so ring 0 goes on
    /// meanwhile. Its answer goes through `poster` before it settles. Nothing of the guest's
    /// names the buffer before that answer: the bundle waits for it, for the buffer's
    /// `gpuResourceID`, before it hands the buffer out. So only the kext's destroy behind a create
    /// it stopped waiting for can name it while it is made, and that destroy waits for it
    /// ([`Self::handle_metal`]). Made under the reset gate, held shared (recursively, as for the
    /// surface worker's jobs); where the device was reset since its begin, nothing is made and
    /// nothing answered.
    fn start_icb(self: &Arc<Self>, poster: &CompletionPoster, message: &[u8]) {
        let (_, seqno, obj_id) = message_identity(message);
        // The poster's epoch says whether the device was reset since: the settle's count of
        // resets is not read.
        let settle = self.icbs.begin(obj_id, 0, self.pool.now());
        // Its context opened here, in ring order: a close the worker's make comes after leaves it
        // no state to store into.
        self.decoder().open_for_create(obj_id);
        // Behind its process's creates, beside other processes'.
        let key = u64::from(sender_context(poster, message));
        let (me, poster, message) = (Arc::clone(self), poster.clone(), message.to_vec());
        let job = Box::new(move || {
            {
                let _carried = me.reset_gate.read_recursive();
                if !poster.stale() {
                    me.create_icb(&poster, &message);
                }
            }
            log::debug!(
                target: "reims_vgpu::graphics::icb",
                "ICB_CREATE (seqno {seqno}, object {obj_id:#x}) answered {} us after its begin",
                me.pool
                    .now()
                    .saturating_duration_since(settle.begun)
                    .as_micros()
            );
            drop(settle);
        });
        self.icb_worker.submit(key, job);
    }

    /// An indirect command buffer's create from ring 0, on the ICB worker ([`Self::start_icb`]),
    /// answered through `poster` with its `gpuResourceID` (`ICB_STATE`), which the guest's buffer answers and its argument
    /// buffers hold, so a kernel encoding through one reaches this buffer: the id the platform
    /// numbers it by. The buffer is stored under its id before the answer. A create the platform
    /// raises at is answered refused, as one it refuses.
    fn create_icb(&self, poster: &CompletionPoster, message: &[u8]) {
        let ask = |decoder: &GraphicsDecoder<P>| decoder.icb_state(&self.device, message);
        let what = "an indirect command buffer create";
        if let Some(answer) = self.answer_of(poster, message, what, RGFX_STATUS_REFUSED, ask) {
            poster.post(answer.as_bytes());
        }
    }

    /// An argument buffer's layout from ring 0, answered at once: written into the sender's
    /// block, then its `COMPLETE` (`GraphicsDecoder::argument_layout`). The platform's encoder
    /// is made in the refusal scope, so one Metal raises at is refused, as a create is.
    fn argument_layout(&self, poster: &CompletionPoster, message: &[u8]) {
        let (ty, seqno, obj_id) = message_identity(message);
        let answer = entry::run(|| {
            let decoder = self.sender(poster, message);
            refusing(|| Ok(decoder.argument_layout(&self.device, message)))
        });
        let (seqno, status) = answer.unwrap_or((Some(seqno), RGFX_STATUS_REFUSED));
        if status != RGFX_STATUS_OK {
            log::warn!(
                kind:% = status;
                "an argument layout (type {ty:#x}, object {obj_id:#x}) was answered status \
                 {status}"
            );
        }
        if let Some(seqno) = seqno {
            poster.post(complete(seqno, status).as_bytes());
        }
    }

    /// A library create from ring 0 (a `LIBRARY_CREATE`, or a `LIBRARY_FROM_REGION` chunk):
    /// prepared here, on its context's lane, with the decoder's table (a malformed message is
    /// refused here, as the decoder refuses it, and answered where the guest waits), then made on
    /// the compile pool ([`Self::make`]), so ring 0 goes on meanwhile.
    fn start_library(self: &Arc<Self>, poster: &CompletionPoster, message: &[u8]) {
        let start = entry::run(|| self.sender(poster, message).prepare_library(message));
        let job = match start {
            LibraryStart::Make(job) => job,
            LibraryStart::Chunk => return,
            LibraryStart::Refused { error, answer } => {
                let (ty, seqno, obj_id) = message_identity(message);
                log::warn!(
                    kind:? = error;
                    "a library create (type {ty:#x}, seqno {seqno}, object {obj_id:#x}) was not \
                     carried out: {error:?}"
                );
                error.count();
                if let Some(seqno) = answer {
                    poster.post(complete(seqno, RGFX_STATUS_INVALID_ARGUMENT).as_bytes());
                }
                return;
            }
        };
        let obj_id = job.obj_id;
        let of = CompileOf::new(CompileKind::Library, obj_id);
        let me = Arc::clone(self);
        let poster = poster.clone();
        // Its process waits for the answer, said in the log where it stands.
        let owed = open_wait::owed("library-create", move || {
            let context = decode::context_of(obj_id);
            format!("context {context}'s create of library {obj_id:#x} waits for its make")
        });
        if let Err(make) = self.pool.submit(
            of,
            Box::new(move || {
                me.make(job, &poster);
                drop(owed);
            }),
        ) {
            make();
        }
    }

    /// Makes a prepared library under a library entry, with no lock held; stores it, hands it to
    /// the pipeline creates waiting on it, and posts the create's `COMPLETE` through `poster`.
    fn make(&self, job: LibraryJob<P>, poster: &CompletionPoster) {
        entry::run(|| {
            let (obj_id, seqno) = (job.obj_id, job.seqno);
            let made = match refusing(|| Ok(make_library::<P>(&self.device, &job))) {
                Ok(made) => made,
                Err(raise) => MadeLibrary::refused(job, raise.to_string()),
            };
            let reason = made.refusal().map(str::to_owned);
            // A reset waits for the store ([`Self::reset_gate`]).
            let status = {
                let _carried = self.reset_gate.read();
                self.decoder().finish_library(made)
            };
            if status != RGFX_STATUS_OK {
                let reason = reason.as_deref().unwrap_or("it was cancelled");
                log::warn!(
                    kind:% = reason;
                    "a library create (seqno {seqno}, object {obj_id:#x}) was refused: {reason}"
                );
            }
            poster.post(complete(seqno, status).as_bytes());
        });
    }

    /// Shows the IOSurface `iosurface_id` (0: the scanout) on display `display` once the command
    /// buffers committed that write its copy have finished, after the display's presents before
    /// it ([`PresentQueue`]), with the colour stages staged for it since its last present
    /// ([`ColorStaging::take`]), answering once its window shows it; answered invalid at once,
    /// with nothing changed and the colour still staged, where the decoder holds no texture over
    /// it, counted ([`PRESENT_SURFACE_NO_TEXTURE`]), or the device has no such display (which the
    /// device never hands on).
    fn present_surface(
        &self,
        display: usize,
        iosurface_id: u32,
        generation: Option<u64>,
        answer: PresentAnswer,
    ) {
        let (Some(presented), Some(staging)) =
            (self.presented.get(display), self.colors.get(display))
        else {
            answer.answer(RGFX_STATUS_INVALID_ARGUMENT);
            return;
        };
        // The pool keeps its empty pieces while the guest draws (`pool`, "While the guest draws").
        if let Some(pool) = &self.shared_pool {
            pool.presented();
        }
        if iosurface_id == 0 {
            let color = staging.lock().take();
            self.presents
                .present(display, 0, None, color, answer, Vec::new(), None);
            return;
        }
        let decoder = self.decoder();
        let found = decoder.surface_present(iosurface_id);
        match found {
            Some(SurfacePresent {
                texture,
                view,
                span,
                writers,
                owner,
                queued,
            }) => {
                // The process that made the texture over the surface the display shows owns the
                // scanout (WindowServer): its compiles go first.
                self.pool.favour(owner);
                // The rt platform's boot diagnostics count over-copies a frame, and name the
                // compositor by it.
                reims_vgpu_vulkan::rt_platform::diag::presented(owner);
                // Its block is held from here, before the texture's destroy and the block's
                // release can come: the present shows it later. Held before its fill looks at the
                // surface's cache, too: from then on the cache moves no image under the texture,
                // and the fill waits for the copy of a move made before
                // (`decode::surface_cache::shapes`, "A surface the display holds").
                let shown = presented.hold(texture, view, span, queued);
                // The pages as of the present's generation, where the surface has a device cache:
                // the fill is committed here, and the present waits for it in the present queue.
                let fill = generation.and_then(|generation| {
                    let filled = entry::run(|| {
                        decoder.fill_presented(&self.device, iosurface_id, generation)
                    });
                    filled.unwrap_or_else(|raise| {
                        log::warn!(
                            kind:% = raise;
                            "IOSurface {iosurface_id}: the platform raised at its device cache's \
                             fill for a present ({raise:?})"
                        );
                        None
                    })
                });
                drop(decoder);
                let color = staging.lock().take();
                self.presents.present(
                    display,
                    iosurface_id,
                    Some(shown),
                    color,
                    answer,
                    writers,
                    fill,
                );
            }
            None => {
                present_without_texture(display, iosurface_id);
                answer.answer(RGFX_STATUS_INVALID_ARGUMENT);
            }
        }
    }

    /// A present that keeps what display `display` shows (`RGFX_PRESENT_KEEP`), with the colour
    /// stages staged for it since its last present, after its presents before it, answered once
    /// its window shows it; at once where the device has no such display (which the device never
    /// hands on).
    fn present_kept(&self, display: usize, answer: PresentAnswer) {
        let Some(staging) = self.colors.get(display) else {
            answer.answer(RGFX_STATUS_OK);
            return;
        };
        let color = staging.lock().take();
        self.presents.present_kept(display, color, answer);
    }

    /// One `DISPLAY_COLOR` part, staged for its display's next present ([`ColorStaging::part`]);
    /// one the staging refuses is logged.
    fn display_color(&self, color: &RgfxDisplayColor, entries: &[RgfxColorEntry]) {
        let Some(staging) = self.colors.get(color.display as usize) else {
            return;
        };
        if let Err(dropped) = staging.lock().part(color, entries) {
            log::warn!(
                kind:? = dropped;
                "a display colour part of transaction {} (stage {}, entries {} on of {}, {} \
                 carried) was dropped ({dropped:?}): the stage keeps its table",
                color.transaction_id,
                color.stage,
                color.first_entry,
                color.entry_count,
                entries.len()
            );
        }
    }

    /// Posts an internal-error completion onto a queue's own completion ring for a `COMMAND_BUFFER`
    /// its service thread took but the decode failed, an out-of-memory one where that was for want
    /// of `memory`, so a guest blocked on the buffer unblocks.
    fn fail_queue_command_buffer(&self, poster: &CompletionPoster, message: &[u8], memory: bool) {
        let Ok((header, _)) = RgfxMsgHeader::read_from_prefix(message) else {
            return;
        };
        if header.r#type != RGFX_CMD_COMMAND_BUFFER {
            return;
        }
        let Ok((cb, _)) = RgfxCommandBuffer::read_from_prefix(message) else {
            return;
        };
        let record = match memory {
            true => cb_out_of_memory(cb.cb_obj_id, header.seqno),
            false => cb_failed(cb.cb_obj_id, header.seqno),
        };
        poster.post(record.as_bytes());
        cb_times::answered(poster.queue_obj_id(), header.seqno, (0, 0));
        // Ahead of the buffers before it, which may still run: it finishes alone.
        if let Some(queue) = poster.queue_obj_id() {
            self.presents.failed_at_once(queue, header.seqno, poster);
        }
    }
}

/// The guest's presents of an IOSurface over which the decoder held no live texture, each
/// answered `RGFX_STATUS_INVALID_ARGUMENT` with nothing shown
/// ([`GraphicsControl::present_surface`], [`present_without_texture`]). Such a present is a
/// refusal the guest can meet, whose answer only the guest's kext reads, and which the kext writes
/// to the guest's own log only within the first 48 lines its display pipe's client logs: this code
/// is the host's record of it. It is counted apart from `rt-presents`, which counts every present
/// that asks the decoder for a texture where the surfaces' device caches are staged, found or not.
const PRESENT_SURFACE_NO_TEXTURE: &str = "present-surface-no-texture";

/// The releases of an uncached surface's block a display showed, which wait for the display's
/// next present, as each display's hold of the block goes only with it
/// ([`GraphicsControl::release_block`]). Counted once a display; no degradation, a record of how
/// often a release met the display's hold.
const RELEASE_SHOWN_UNCACHED: &str = "release-shown-uncached";

/// The releases of a cached surface's block a display showed, the cache's shape an image of the
/// platform's own: the display shows its own copy of it and the release is answered once the copy
/// is shown ([`Presented::copy_shown`]). Counted once a display; no degradation.
const RELEASE_SHOWN_CACHED_OWN: &str = "release-shown-cached-own";

/// The releases of a cached surface's block a display showed, the cache's shape in place over the
/// surface's pages: the display shows its own copy of it and the release is answered once the copy
/// is shown and nothing of the display's reads the pages ([`Presented::copy_shown`]). Counted once
/// a display; no degradation.
const RELEASE_SHOWN_CACHED_IN_PLACE: &str = "release-shown-cached-in-place";

/// The display's copies of a cached surface at its block's release that were not shown: the
/// platform made no texture, queue or command buffer for one, refused it, or its command buffer
/// failed (a lost device's among them). The display shows the scanout until the guest's next
/// present, and the release is answered as with a copy ([`Presented::copy_shown`]).
const RELEASE_SHOWN_SCANOUT: &str = "release-shown-scanout";

/// The count of a release of a block a display shows, by the block's kind `cached`
/// ([`GraphicsDecoder::cache_in_place`]): no cache, a shape in place, or a shape of the
/// platform's own.
fn release_shown_code(cached: Option<bool>) -> &'static str {
    match cached {
        None => RELEASE_SHOWN_UNCACHED,
        Some(true) => RELEASE_SHOWN_CACHED_IN_PLACE,
        Some(false) => RELEASE_SHOWN_CACHED_OWN,
    }
}

/// Counts a display's copy at a release that was not shown, for `why`
/// ([`RELEASE_SHOWN_SCANOUT`]), and logs it once a boot (docs/conventions.md).
fn copy_not_shown(why: &str) {
    reims_vgpu_vulkan::counted_warn!(
        RELEASE_SHOWN_SCANOUT,
        "the display's copy of a surface whose block was released was not made ({why}): the \
         display shows the scanout until the guest's next present"
    );
}

/// `MTLResourceStorageModePrivate`: the storage of the display's copies
/// ([`Presented::copy_for_release`]).
const COPY_STORAGE: u64 = 0x20;

/// `MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView`: a window's draw samples a copy,
/// through a view in its format's unorm twin where it is sRGB ([`ShownView`]).
const COPY_USAGE: u64 = 0x11;

/// Counts a present of IOSurface `iosurface_id` on display `display` that found no live texture
/// over it ([`PRESENT_SURFACE_NO_TEXTURE`]), and logs it once a boot (docs/conventions.md).
fn present_without_texture(display: usize, iosurface_id: u32) {
    reims_vgpu_vulkan::counted_warn!(
        PRESENT_SURFACE_NO_TEXTURE,
        "a present of IOSurface {iosurface_id} on display {display} found no live texture over it, \
         so it was answered INVALID_ARGUMENT with nothing shown"
    );
}

/// The host's callbacks and its Metal decoder as the device's [`Host`].
struct CallbackHost<P: ApiPlatform> {
    /// The host's callbacks: the device raises its interrupt through them.
    callbacks: GraphicsCallbacks,
    /// The `RGFX_FEATURE_*` the decoder carries out, fixed at the device's make: the guest reads
    /// them on a vCPU, which takes no lock of the decoder's.
    features: u64,
    /// The `RGFX_FEATURE_EXT_*` it carries out, fixed at the device's make.
    features_ext: u32,
    /// Those it carries out only for a guest that takes `RGFX_FEATURE_PAGES_16K`, also fixed at
    /// the make: the guest RAM's on a host of 16 KiB pages, else none.
    features_16k: u64,
    /// The deferred blocks' budget ([`deferred_budget`]), read once at the device's make, so the
    /// kext's one read holds.
    deferred_budget: u64,
    /// The guest's CPU is emulated ([`GraphicsConfig::guest_cpu_emulated`]).
    guest_cpu_emulated: bool,
    /// The Metal decoder, fed the Metal messages of ring 0 and of the queues' rings.
    control: Arc<GraphicsControl<P>>,
    /// The host's side of VideoToolbox's paravirtual messages ([`paravirt`]), over the decoders
    /// of the host's hardware video.
    vt: Arc<paravirt::Host>,
    /// The kinds of VideoToolbox message each way the log named (diagnostics, [`vt_first`]).
    vt_seen: VtSeen,
    /// What the guest drivers' lines told of the guest's bundle ([`guest_drivers`]).
    bundle_told: guest_drivers::Told,
}

impl<P: ApiPlatform> Host for CallbackHost<P> {
    fn raise_interrupt(&self, vector: u32) {
        if let Some(f) = &self.callbacks.raise_interrupt {
            f(vector);
        }
    }

    fn guest_driver_left(&self) {
        guest_drivers::write(&guest_drivers::left_line());
    }

    fn guest_bundle(&self, bundle: reims_vgpu_graphics::GuestBundle) {
        log::info!("the guest's accelerator found {bundle:?}");
        if let Some(line) = self.bundle_told.line(bundle) {
            guest_drivers::write(&line);
        }
    }

    fn guest_clock(&self, set: bool) {
        guest_drivers::write(&guest_drivers::clock_line(set));
    }

    fn guest_sets_clock(&self, sets: bool) {
        if let Some(f) = &self.callbacks.guest_sets_clock {
            f(sets);
        }
    }

    fn route_doorbell(&self, route: u64, at: DoorbellAt, ring_id: u32, bell: RawDoorbell) -> bool {
        (self.callbacks.route_doorbell.as_ref()).is_some_and(|f| f(route, at, ring_id, Some(bell)))
    }

    fn scanout_written(&self, display: u32, span: Option<(u64, u64)>) -> bool {
        self.callbacks
            .scanout_written
            .as_ref()
            .is_none_or(|f| f(display, span))
    }

    fn unroute_doorbell(&self, route: u64, at: DoorbellAt, ring_id: u32) {
        if let Some(f) = &self.callbacks.route_doorbell {
            f(route, at, ring_id, None);
        }
    }

    fn trace(&self, kind: &'static str, values: &[u64]) {
        reims_vgpu_vulkan::core::trace::event(kind, values);
    }

    /// Where the trace is on, on the runtime's threads: those of its completion side, which run a
    /// command buffer's handlers but the completed ones handed on (`reims-vgpu.rt-handed-on`),
    /// post onto the buffer's queue's ring and raise its vector inline; the others run no
    /// handler.
    fn times_posts_here(&self) -> bool {
        reims_vgpu_vulkan::core::trace::on()
            && std::thread::current().name().is_some_and(serves_a_device)
    }

    fn ring_degraded(&self, kind: RingDegradation) {
        reims_vgpu_vulkan::answer::count_kind(kind.code());
    }

    fn answer_slow(&self, kind: u32, took_ns: u64) {
        slow_answers::slow(kind, took_ns);
    }

    fn answer_late(&self, kind: u32, took_ns: u64) {
        slow_answers::late(kind, took_ns);
    }

    /// Counted on the rt platform's timed take parts' line, which a walk reads for how many of a
    /// boot's queues ran routed and how many plain doorbells each took through the device's
    /// write before its route.
    fn queue_routed(&self, routed: bool, bells_before: u64) {
        reims_vgpu_vulkan::rt_platform::diag::queue_routed(routed, bells_before);
    }

    fn present_surface(
        &self,
        display: u32,
        iosurface_id: u32,
        generation: Option<u64>,
        answer: PresentAnswer,
    ) {
        stepped(|| {
            self.control
                .present_surface(display as usize, iosurface_id, generation, answer);
        });
    }

    fn present_keep(&self, display: u32, answer: PresentAnswer) {
        stepped(|| self.control.present_kept(display as usize, answer));
    }

    fn display_color(&self, color: &RgfxDisplayColor, entries: &[RgfxColorEntry]) {
        stepped(|| self.control.display_color(color, entries));
    }

    fn surface_textures(&self, iosurface_id: u32) -> Vec<u64> {
        self.control.decoder().surface_textures(iosurface_id)
    }

    fn refreshed(&self, display: u32, period_ns: u64) {
        // First, as it takes no lock.
        present_call::say_standing();
        if let Some(presented) = self.control.presented.get(display as usize) {
            let period = std::time::Duration::from_nanos(period_ns);
            stepped(|| {
                presented.refreshed(period);
                self.control.presents.refreshed(display as usize, period);
            });
            self.control.presents.say_standing(display as usize);
        }
    }

    fn context_closed(&self, context: u32, answer: CompleteAnswer) {
        stepped(|| self.control.close_context(context, answer));
    }

    fn block_released(&self, release: &RgfxBlockRelease, answer: CompleteAnswer) {
        stepped(|| self.control.release_block(release, answer));
    }

    fn block_unshared(&self, unshare: &RgfxBlockGrant) {
        stepped(|| self.control.unshare_block(unshare));
    }

    fn pool_range(&self) -> (u64, u64) {
        (self.control.shared_pool.as_ref()).map_or((0, 0), PoolLedger::range)
    }

    fn memory_room(&self) -> Option<u64> {
        P::memory_room(&self.control.device)
    }

    fn pool_taken(&self) {
        if let Some(ledger) = &self.control.shared_pool {
            let _ = ledger.keep_headroom();
        }
    }

    fn driver_ready(&self, taken: u64, taken_ext: u32) {
        reims_vgpu_window::guest_started();
        let decoder = self.control.decoder();
        decoder.set_managed_at_copy(taken & RGFX_FEATURE_MANAGED_AT_COPY != 0);
        decoder.set_surface_hold(taken_ext & RGFX_FEATURE_EXT_SURFACE_HOLD != 0);
        let own_copies = RGFX_FEATURE_EXT_MANAGED_PLACE | RGFX_FEATURE_EXT_MANAGED_OWN_COPY;
        decoder.set_own_copies(taken_ext & own_copies == own_copies);
    }

    fn pool_take(&self, take: &RgfxPoolTake, answer: PoolAnswer) {
        stepped(|| self.control.take_pool_block(take, answer));
    }

    fn pool_give(&self, give: &RgfxPoolGive, answer: CompleteAnswer) {
        stepped(|| self.control.give_pool_block(give, answer));
    }

    fn private_take(&self, take: &RgfxPrivateTake, answer: PrivateAnswer) {
        stepped(|| self.control.take_private_block(take, answer));
    }

    fn private_give(&self, give: &RgfxPrivateGive, answer: CompleteAnswer) {
        stepped(|| self.control.give_private_block(give, answer));
    }

    /// VideoToolbox's paravirtual sessions end first, as at `-all`: the guest's kext let go of
    /// every lend at its stop, and the rebooted guest may use the pages a lent surface named.
    fn device_reset(&self) {
        self.vt.end_sessions();
        stepped(|| self.control.reset());
    }

    /// The sessions end here too, the reset's settle waiting for their threads, whichever of the
    /// two comes first.
    fn reset_settles(&self) {
        self.vt.end_sessions();
        let sessions_left = |within| self.vt.sessions_left(within);
        stepped(|| self.control.settle_for_reset(&sessions_left));
    }

    fn features(&self) -> u64 {
        self.features
    }

    fn features_with_16k_pages(&self) -> u64 {
        self.features_16k
    }

    /// Shared textures' names (`decode::shared_textures`), which every host carries out, and the
    /// hold of a surface's pages where the GPU's memory is the host's (`SURFACE_HOLD`).
    fn features_ext(&self) -> u32 {
        self.features_ext
    }

    fn deferred_budget(&self) -> u64 {
        self.deferred_budget
    }

    fn guest_cpu_emulated(&self) -> bool {
        self.guest_cpu_emulated
    }

    fn surface_pages(
        &self,
        pages: &RgfxSurfacePages,
        runs: Vec<RgfxPageRun>,
        flags: u32,
        layout: Option<RgfxSurfacePagesLayout>,
        answer: CompleteAnswer,
    ) {
        stepped(|| {
            self.control
                .start_surface_pages(*pages, runs, flags, layout, answer, false);
        });
    }

    fn try_hand_off_pages(
        &self,
        pages: &RgfxSurfacePages,
        runs: Vec<RgfxPageRun>,
        answer: CompleteAnswer,
    ) -> bool {
        // Only the worker makes the GPU calls, inside its usual library entry.
        // No exit-gate wait, import or emergency synchronous path on ring 0.
        self.control.start_surface_pages(
            *pages,
            runs,
            reims_vgpu_graphics::wire::RGFX_SURFACE_PAGES_PRIVATE,
            None,
            answer,
            true,
        )
    }

    fn surface_download(&self, block_offset: u64, answer: CompleteAnswer) {
        stepped(|| self.control.download_surface(block_offset, answer));
    }

    fn try_surface_download(
        &self,
        block_offset: u64,
        answer: CompleteAnswer,
    ) -> Result<(), CompleteAnswer> {
        stepped(|| self.control.try_download_surface(block_offset, answer))
    }

    fn surface_downloaded(&self, block_offset: u64) -> bool {
        stepped(|| self.control.downloaded_at_doorbell(block_offset))
    }

    fn metal_message(&self, completion: &CompletionPoster, message: &[u8]) {
        stepped(|| {
            self.control
                .handle_metal(completion, Cow::Borrowed(message), None);
        });
    }

    fn queue_made(&self, completion: &CompletionPoster) {
        stepped(|| self.control.queue_made(completion));
    }

    fn command_buffer(
        &self,
        completion: &CompletionPoster,
        message: Vec<u8>,
        claim: &mut QueueClaim<'_>,
    ) {
        stepped(|| (self.control).handle_metal(completion, Cow::Owned(message), Some(claim)));
    }

    fn answer_command_buffer(&self, completion: &CompletionPoster, messages: &[&[u8]]) -> usize {
        stepped(|| self.control.answer_command_buffer(completion, messages))
    }

    fn place_command_buffer(&self, completion: &CompletionPoster, message: &[u8]) -> bool {
        stepped(|| self.control.place_command_buffer(completion, message))
    }

    fn command_buffer_piece(
        &self,
        completion: &CompletionPoster,
        piece: &RgfxCommandBufferPiece,
        ops: Vec<u8>,
    ) {
        stepped(|| {
            (self.control).wait_for_pages_buffers(completion, piece.as_bytes());
            (self.control).command_buffer_piece(completion, piece, ops);
        });
    }

    fn scheduled_ask(&self, completion: &CompletionPoster, message: &[u8]) {
        stepped(|| self.control.scheduled_ask(completion, message));
    }

    fn vt_message(&self, message: VtMessage, answer: VtAnswer, link: VtLink) {
        let length = message.message.length;
        let decoder = self.control.decoder();
        let lends: Vec<u64> = (message.surfaces.iter())
            .map(|surface| surface.surface.lend)
            .collect();
        // Refused: the lends go back, as for a message the device could not read. Each is counted as
        // the message is refused or taken, not where the guest sends it again with them.
        let refuse = |why: &str, answer: VtAnswer| {
            count_lent(lends.len());
            vt_message_refused(length, why);
            if !lends.is_empty() {
                let release = paravirt::surface_release(&lends);
                if link.send(&release) {
                    count_given_back(&release);
                }
            }
            answer.answer(RGFX_VT_STATUS_MALFORMED);
        };
        let Some(surfaces) = (message.surfaces.into_iter())
            .map(|surface| with_table_runs(surface, |runs, n| decoder.guest_bytes(runs, n)))
            .collect::<Option<Vec<_>>>()
        else {
            return refuse(
                "a surface's run table lies outside the guest RAM the host maps, or does not \
                 hold its bytes",
                answer,
            );
        };
        // Where each surface whose cache the guest names holds its frame. One that can't be read
        // so has the guest send the message again, its lends still held.
        let views = decoder.lent_views();
        let frames = (surfaces.iter())
            .map(|surface| match surface.cache {
                Some(block) => vt::lent_frame(&views, block, surface),
                None => Some(LentFrame::Pages),
            })
            .collect::<Option<Vec<_>>>();
        let Some(frames) = frames else {
            reims_vgpu_vulkan::answer::count_measure(vt::VT_SOURCES_PAGES_FIRST);
            return answer.answer(RGFX_VT_STATUS_PAGES_FIRST);
        };
        let Some(bytes) = decoder.guest_bytes(&message.runs, length) else {
            return refuse("its runs lie outside the guest RAM the host maps", answer);
        };
        count_lent(lends.len());
        let lent: Vec<Arc<dyn paravirt::LentSurface>> = (surfaces.into_iter().zip(frames))
            .map(|(surface, frame)| {
                let cached = match frame {
                    LentFrame::Pages => None,
                    LentFrame::Cache(planes) => Some(Box::new(planes) as _),
                };
                Arc::new(GuestSurface(surface, AtomicBool::new(false), cached))
                    as Arc<dyn paravirt::LentSurface>
            })
            .collect();
        let guest: Arc<dyn paravirt::Link> =
            Arc::new(GuestLink(link.clone(), Arc::clone(&self.vt_seen)));
        let answered = self.vt.deliver_lending(&bytes, lent, Some(guest));
        vt_first(
            &self.vt_seen,
            false,
            &bytes,
            Some((answered.status, answered.replies.len())),
        );
        for reply in &answered.replies {
            vt_first(&self.vt_seen, true, reply, None);
            if !link.send(reply) {
                log::warn!(
                    "a {}-byte VideoToolbox message to the guest was not sent",
                    reply.len()
                );
            }
        }
        answer.answer(answered.status);
    }
}

/// How many bytes of a lent surface's run table are read at a time ([`with_table_runs`]): a
/// page's entries, so the table is read no more than a page past the entries that hold the
/// surface's bytes, however much guest RAM its runs name. A multiple of an entry's size, so no
/// entry lies across two reads.
const RUN_TABLE_READ: u64 = 0x1000;

/// `surface` with its own runs: where its record has a run table
/// ([`RGFX_VT_SURFACE_RUN_TABLE`](reims_vgpu_graphics::wire::RGFX_VT_SURFACE_RUN_TABLE)), the
/// table's entries, in order, as many as hold the surface's `length` bytes, of the table's bytes
/// as `read` gives them (the first `n` bytes the runs it is given hold, as the decoder's
/// `guest_bytes` reads them), [`RUN_TABLE_READ`] bytes at a time from the table's start, each
/// read given the table's runs from its first byte on, until the entries read hold `length`
/// bytes. `None` where a read of the table fails, an entry is empty, or the table's entries do
/// not hold `length` bytes.
fn with_table_runs(
    mut surface: VtSurface,
    mut read: impl FnMut(&[(u64, u64)], u64) -> Option<Vec<u8>>,
) -> Option<VtSurface> {
    if !surface.table {
        return Some(surface);
    }
    let held = (surface.runs.iter()).try_fold(0u64, |sum, &(_, n)| sum.checked_add(n))?;
    let mut runs = Vec::new();
    let (mut sum, mut read_to) = (0u64, 0u64);
    // The first read is made whatever the surface's length, so a table that does not read is
    // refused.
    loop {
        let n = RUN_TABLE_READ.min(held - read_to);
        let piece = read(&runs_from(&surface.runs, read_to), n)?;
        read_to += n;
        for entry in piece.as_chunks::<{ size_of::<RgfxPageRun>() }>().0 {
            if sum >= surface.surface.length {
                break;
            }
            let run = RgfxPageRun::read_from_bytes(entry).ok()?;
            if run.length == 0 {
                return None;
            }
            sum = sum.checked_add(run.length)?;
            runs.push((run.address, run.length));
        }
        if sum >= surface.surface.length || read_to == held {
            break;
        }
    }
    (sum >= surface.surface.length).then(|| {
        // Diagnostics: the first surface of a boot whose runs came in a run table.
        if first_time!() {
            log::info!(
                "VideoToolbox: a lent surface of {} bytes came with a run table of {} runs \
                 (told once)",
                surface.surface.length,
                runs.len()
            );
        }
        surface.runs = runs;
        surface.table = false;
        surface
    })
}

/// `runs` from their `from`th byte on ([`with_table_runs`]): all of them where `from` is 0.
fn runs_from(runs: &[(u64, u64)], mut from: u64) -> Vec<(u64, u64)> {
    let mut rest = Vec::with_capacity(runs.len());
    for &(address, length) in runs {
        if from == 0 {
            rest.push((address, length));
        } else if from >= length {
            from -= length;
        } else {
            rest.push((address.saturating_add(from), length - from));
            from = 0;
        }
    }
    rest
}

/// A surface a `VT_MESSAGE` lent, as the device read it: its record and its runs of guest RAM,
/// which the host may write until it lets go of the lend, whether the host let go of it, and where
/// its frame lies in its device cache ([`LentFrame::Cache`]), the planes there. Dropped before the
/// host let go of it, it is a lend the host lost hold of with no `rels`, which the guest's kext
/// holds to its stop: counted ([`VT_LENDS_DROPPED_HELD`]), each kind's first logged.
#[derive(Debug)]
struct GuestSurface(
    VtSurface,
    AtomicBool,
    Option<Box<dyn std::any::Any + Send + Sync>>,
);

impl GuestSurface {
    /// The surface `surface`, its frame in its pages, not let go of.
    fn new(surface: VtSurface) -> Self {
        Self(surface, AtomicBool::new(false), None)
    }

    /// The surface [`paravirt::LentSurface::saved`] wrote as `bytes`, still lent.
    fn lent_again(bytes: &[u8]) -> Option<Arc<dyn paravirt::LentSurface>> {
        let (surface, runs) =
            reims_vgpu_graphics::wire::RgfxVtSurface::read_from_prefix(bytes).ok()?;
        let (runs, rest) = runs.as_chunks::<{ size_of::<RgfxPageRun>() }>();
        let run = |run: &[u8; size_of::<RgfxPageRun>()]| {
            let run = RgfxPageRun::read_from_bytes(run).ok()?;
            Some((run.address, run.length))
        };
        let surface = VtSurface {
            surface,
            runs: runs.iter().map(run).collect::<Option<_>>()?,
            table: false,
            cache: None,
        };
        (rest.is_empty()).then(|| Arc::new(Self::new(surface)) as Arc<dyn paravirt::LentSurface>)
    }
}

impl paravirt::LentSurface for GuestSurface {
    fn id(&self) -> u64 {
        self.0.surface.lend
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// Its record, then its runs, which a run table's were read into ([`with_table_runs`]).
    fn saved(&self) -> Vec<u8> {
        let mut bytes = self.0.surface.as_bytes().to_vec();
        for &(address, length) in &self.0.runs {
            bytes.extend_from_slice(RgfxPageRun { address, length }.as_bytes());
        }
        bytes
    }

    fn letting_go(&self) {
        self.1.store(true, Ordering::Relaxed);
    }
}

impl Drop for GuestSurface {
    fn drop(&mut self) {
        if !self.1.load(Ordering::Relaxed) {
            reims_vgpu_vulkan::counted_warn!(
                VT_LENDS_DROPPED_HELD,
                "VideoToolbox: the host dropped lend {} of the guest's surfaces with no rels: the \
                 kext holds it to its stop",
                self.0.surface.lend
            );
        }
    }
}

/// The device's link, as VideoToolbox's paravirtual host sends on it, and the kinds of message
/// the log named. A `rels` it sent counts its lends given back ([`count_given_back`]).
struct GuestLink(VtLink, VtSeen);

impl paravirt::Link for GuestLink {
    fn send(&self, message: &[u8]) -> bool {
        vt_first(&self.1, true, message, None);
        let sent = self.0.send(message);
        if sent {
            count_given_back(message);
        }
        sent
    }

    fn count_degradation(&self, code: &'static str) {
        reims_vgpu_vulkan::answer::count_kind(code);
    }

    fn trace(&self, kind: &'static str, values: &[u64]) {
        reims_vgpu_vulkan::core::trace::event(kind, values);
    }
}

/// The lends of the guest's surfaces that `VT_MESSAGE`s gave the host, counted in the degradation
/// counts as each message comes (`vt-lends`), with the most the host held at once
/// (`vt-lends-live-most`), and each lend the host's `rels` gave back once sent
/// ([`VT_LENDS_GIVEN_BACK`]): no degradation. The guest's kext holds at most 64 lends at once and
/// answers a message past them `kVTParameterErr`, posting nothing (`RgfxVtRoutes.hpp`'s
/// `kRgfxVtLendsMax`), so a lend the host never gives back takes room the guest's hardware video
/// does not get back before the kext's stop. `vt-lends` less `vt-lends-given-back` is what the host
/// holds of the lends, with those whose `rels` went on a link a reset or the device's end had
/// closed, which the kext let go of at its stop.
const VT_LENDS: reims_vgpu_vulkan::answer::MadeCodes = reims_vgpu_vulkan::answer::MadeCodes {
    made: "vt-lends",
    live_most: "vt-lends-live-most",
    addressed: false,
};

/// The lends the host's `rels` gave back, sent ([`VT_LENDS`]). No degradation.
const VT_LENDS_GIVEN_BACK: &str = "vt-lends-given-back";

/// The lends the host dropped without letting go of them ([`GuestSurface`]): no `rels` named
/// them, sent or not, so the guest's kext holds each to its stop, and a walk's counts line with
/// one is a leak of the kext's 64, whatever sessions were open as it was written.
const VT_LENDS_DROPPED_HELD: &str = "vt-lends-dropped-held";

/// The `VT_MESSAGE`s the device refused, whose bytes or surfaces lie outside the guest RAM the
/// host maps, each answered `RGFX_VT_STATUS_MALFORMED` ([`vt_message_refused`]).
const VT_MESSAGE_REFUSED: &str = "vt-message-refused";

/// Counts a `VT_MESSAGE` of `length` bytes the device refused for `why`
/// ([`VT_MESSAGE_REFUSED`]), and logs it once a boot for each kind of reason
/// (docs/conventions.md).
fn vt_message_refused(length: u64, why: &str) {
    reims_vgpu_vulkan::counted_warn!(
        VT_MESSAGE_REFUSED, kind: why,
        "a VT_MESSAGE of {length} bytes: {why}"
    );
}

/// Counts `lends` lends a `VT_MESSAGE` gave the host ([`VT_LENDS`]).
fn count_lent(lends: usize) {
    for _ in 0..lends {
        reims_vgpu_vulkan::answer::count_made(VT_LENDS);
    }
}

/// Counts each lend the `rels` box `message` names given back, where it is one, once the link
/// sent it ([`VT_LENDS_GIVEN_BACK`]); any other message counts nothing.
fn count_given_back(message: &[u8]) {
    let Some(lends) = released_lends(message) else {
        return;
    };
    for _ in 0..lends {
        reims_vgpu_vulkan::answer::count_gone(VT_LENDS);
    }
    reims_vgpu_vulkan::answer::count_measure_by(VT_LENDS_GIVEN_BACK, lends.to_u64());
}

/// How many lends the `rels` box `message` names (`paravirt::surface_release`): its big-endian
/// size, which is its length, `rels`, then 8 bytes a lend. `None` for any other message.
fn released_lends(message: &[u8]) -> Option<usize> {
    let size = u32::from_be_bytes(message.get(..4)?.try_into().ok()?);
    let length = message.len();
    let rels = message.get(4..8)? == b"rels";
    let whole = u64::from(size) == length.to_u64() && length.is_multiple_of(8);
    (rels && whole).then_some(length.saturating_sub(8) / 8)
}

/// The kinds of VideoToolbox message the log named, each with whether it went to the guest.
type VtSeen = Arc<Mutex<Vec<(bool, [u8; 4])>>>;

/// Logs the first VideoToolbox message of each kind each way at info (diagnostics): a `vtpv`
/// message's type, or a box's (`rels`), its bytes, and for the guest's its status and replies.
fn vt_first(seen: &VtSeen, to_guest: bool, bytes: &[u8], answered: Option<(i32, usize)>) {
    let at = if bytes.get(4..8) == Some(b"vtpv".as_slice()) {
        8
    } else {
        4
    };
    let kind: [u8; 4] = (bytes.get(at..at + 4))
        .and_then(|k| k.try_into().ok())
        .unwrap_or(*b"????");
    {
        let mut seen = seen.lock();
        if seen.contains(&(to_guest, kind)) {
            return;
        }
        seen.push((to_guest, kind));
    }
    let kind = String::from_utf8_lossy(&kind);
    match answered {
        Some((status, replies)) => log::info!(
            "VideoToolbox: the guest's first '{kind}' ({} bytes): status {status}, {replies} \
             replies",
            bytes.len()
        ),
        None => log::info!(
            "VideoToolbox: the host's first '{kind}' to the guest ({} bytes)",
            bytes.len()
        ),
    }
}

/// The features VideoToolbox's paravirtual path adds: `VT_MESSAGES` where `vt` lists a decoder,
/// whose sessions decode on the host's video arm; the guest's kext, x86-64's and arm64e's alike,
/// then serves the guest's VideoToolbox. None where it lists none.
fn vt_features(vt: &paravirt::Host) -> u64 {
    if vt.decoders().is_empty() {
        0
    } else {
        RGFX_FEATURE_VT_MESSAGES
    }
}

/// The decoders and encoders VideoToolbox's paravirtual path lists to a guest of `arch`, of the
/// host's `decoders` and `encoders`.
///
/// An arm64 guest's every one, as its hardware video takes this route alone.
///
/// An x86-64 guest's hardware video is AppleGVA's, which has no AV1. So the path lists it the
/// host's AV1 decoder alone, and nothing where the host has none: macOS 14's VideoToolbox, the one
/// whose guests' kext publishes the service (`rgfxVtServesRelease`,
/// `guest/kext/src/RgfxVtRoutes.hpp`), keeps AppleGVA's decoders and encoders beside a paravirtual
/// one, and would take the path's over AppleGVA's where both have a codec (docs/video/devices.md,
/// "VideoToolbox's paravirtual path on x86-64 guests").
fn vt_lists(
    arch: GuestArch,
    mut decoders: Vec<paravirt::Decoder>,
    encoders: Vec<paravirt::Encoder>,
) -> (Vec<paravirt::Decoder>, Vec<paravirt::Encoder>) {
    match arch {
        GuestArch::Arm64 => (decoders, encoders),
        GuestArch::X86_64 => {
            decoders.retain(|d| d.codec == paravirt::Codec::Av1);
            (decoders, Vec::new())
        }
    }
}

/// The decoders VideoToolbox's paravirtual path lists ([`paravirt::Host`]): one for each decode
/// entry of `caps` of H.264, HEVC or VP9 with a profile, its profiles as VideoToolbox numbers them
/// (H.264's `profile_idc`; HEVC's `general_profile_idc`, Main Still Picture where Main is, whose
/// decoder takes its streams; VP9's profile, as `vpcC` numbers it) and its level the caps'.
fn vt_decoders(caps: &RgfxVideoCaps) -> Vec<paravirt::Decoder> {
    let count = usize::try_from(caps.codec_count)
        .unwrap_or(usize::MAX)
        .min(RGFX_VIDEO_CAPS_CODECS);
    let numbered = |bits: u32, numbers: &[(u32, u32)]| -> Vec<u32> {
        numbers
            .iter()
            .filter(|&&(bit, _)| bits & bit != 0)
            .map(|&(_, number)| number)
            .collect()
    };
    caps.codecs
        .iter()
        .take(count)
        .filter(|c| c.direction == RGFX_VIDEO_DECODE)
        .filter_map(|c| {
            let (codec, profiles) = match c.codec {
                RGFX_VIDEO_CODEC_H264 => (
                    paravirt::Codec::H264,
                    numbered(
                        c.profiles,
                        &[
                            (RGFX_VIDEO_H264_BASELINE, 66),
                            (RGFX_VIDEO_H264_MAIN, 77),
                            (RGFX_VIDEO_H264_HIGH, 100),
                        ],
                    ),
                ),
                RGFX_VIDEO_CODEC_HEVC => (
                    paravirt::Codec::Hevc,
                    numbered(
                        c.profiles,
                        &[
                            (RGFX_VIDEO_HEVC_MAIN, 1),
                            (RGFX_VIDEO_HEVC_MAIN_10, 2),
                            (RGFX_VIDEO_HEVC_MAIN, 3),
                        ],
                    ),
                ),
                RGFX_VIDEO_CODEC_VP9 => (
                    paravirt::Codec::Vp9,
                    numbered(
                        c.profiles,
                        &[(RGFX_VIDEO_VP9_PROFILE_0, 0), (RGFX_VIDEO_VP9_PROFILE_2, 2)],
                    ),
                ),
                _ => return None,
            };
            (!profiles.is_empty()).then_some(paravirt::Decoder {
                codec,
                profiles,
                max_level: c.max_level,
            })
        })
        .collect()
}

/// Runs `f`, a callback of the device's that may call the GPU's driver, as a step of the exit
/// gate's ([`reims_vgpu_vulkan::exit_gate`]): the process's exit waits for it, and one called
/// once the exit began parks its thread for good, on any thread but the exiting one (as an entry
/// does, [`entry`]'s module doc).
fn stepped<T>(f: impl FnOnce() -> T) -> T {
    let Some(_step) = reims_vgpu_vulkan::exit_gate::step() else {
        reims_vgpu_vulkan::exit_gate::stay()
    };
    f()
}

/// The GPU run of a `CB_COMPLETE` whose GPU start and end are `times`, as long before now as they
/// lie, with what its completed handler read, `handled`, on that clock, for the presents'
/// late-show lines ([`present::Ran`]): now is read on the clock the record's times count
/// ([`rt_now`]). `None` where the record holds no run.
fn ran_before_now(times: (u64, u64), handled: present::Handled) -> Option<present::Ran> {
    present::Ran::before(rt_now(), times.0, times.1, handled)
}

/// rt's host clock now, the clock a completion record's GPU times count (`decode/cmdbuf.rs`),
/// for the presents' late-show lines.
fn rt_now() -> u64 {
    host_time()
}

/// What the window and its sink share: the scanout the guest set, whether the display's panel is
/// off, the drawable the window's render thread last drew into (its size in pixels, and its
/// pixels a point), and whether the window draws black while the guest shows nothing.
#[derive(Debug, Default)]
pub(crate) struct Shown {
    /// The guest's scanout; `None` shows black. Set by [`Self::set_scanout`].
    pub(crate) scanout: Mutex<Option<Scanout>>,
    /// The display's panel is off (`SET_DISPLAY_POWER`, the guest's display asleep): the window
    /// and the host's reads show black, whatever the scanout or the presented surface. Set by
    /// [`Self::set_asleep`].
    pub(crate) asleep: AtomicBool,
    /// How many times the scanout was set, or the panel went off or on, which tells the host's
    /// reads that the display shows something else (`read`'s module doc, "Which frame").
    changes: AtomicU64,
    /// The window's drawable, once drawn into.
    pub(crate) drawable: Mutex<Option<Drawable>>,
    /// A display after display 0, whose window draws black while the guest shows nothing on it
    /// (no scanout, no presented surface; `sink`'s module doc, "A display the guest does not
    /// drive"). Display 0's draws nothing then, as before: the option ROM drives it at once.
    pub(crate) black_undriven: bool,
    /// The device's wake of the display's refresh thread, once a window's screen holds it
    /// ([`WindowScreen`]'s `watch`): a draw into a drawable of another size or scale changes the
    /// display's mode ([`Self::drawn`]).
    pub(crate) wake: OnceLock<ScreenWake>,
}

impl Shown {
    /// The guest set its scanout, or blanked it.
    fn set_scanout(&self, scanout: Option<Scanout>) {
        *self.scanout.lock() = scanout;
        self.changes.fetch_add(1, Ordering::Release);
    }

    /// The display's panel went off (`asleep`) or on.
    fn set_asleep(&self, asleep: bool) {
        self.asleep.store(asleep, Ordering::Release);
        self.changes.fetch_add(1, Ordering::Release);
    }

    /// The count of the changes ([`Self::set_scanout`], [`Self::set_asleep`]), each counted once
    /// made.
    pub(crate) fn changes(&self) -> u64 {
        self.changes.load(Ordering::Acquire)
    }

    /// Whether the display's panel is off.
    pub(crate) fn asleep(&self) -> bool {
        self.asleep.load(Ordering::Acquire)
    }

    /// The window's render thread draws into `drawable`: where its size or scale is not the
    /// last's, the display's mode changes ([`WindowScreen`]'s `mode`), so its refresh thread
    /// looks again ([`ScreenWake`]).
    pub(crate) fn drawn(&self, drawable: Drawable) {
        let before = self.drawable.lock().replace(drawable);
        if before != Some(drawable)
            && let Some(wake) = self.wake.get()
        {
            wake.wake();
        }
    }
}

/// A drawable the window's render thread drew into.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Drawable {
    /// Its size in pixels, width then height: the window's size.
    pub(crate) pixels: (u64, u64),
    /// Its pixels a point: the backing scale of the screen the window is on.
    pub(crate) scale: f64,
}

/// `scale` pixels a point in 120ths, as `RgfxDisplayScale` carries it: rounded to nearest, and 0
/// where it is not a positive number.
fn scale_in_120ths(scale: f64) -> u32 {
    if !(scale.is_finite() && scale > 0.0) {
        return 0;
    }
    #[expect(
        clippy::as_conversions,
        reason = "a backing scale of a few units, rounded to nearest; a cast saturates"
    )]
    let scale = (scale * 120.0).round() as u32;
    scale
}

/// The display's window as the device's [`Screen`] (the module doc).
pub(crate) struct WindowScreen {
    /// The window.
    window: Arc<Window>,
    /// What it shows.
    shown: Arc<Shown>,
    /// Whether it shows a presented surface in place of the scanout ([`Presented`]).
    shows_surface: Box<dyn Fn() -> bool + Send + Sync>,
    /// The refresh rate of the host screen it opens on, in thousandths of a hertz: the window's
    /// rate until its OS's side finds the screen it is on (`Window::screen`), titled or
    /// borderless, whose rate it is from then on.
    refresh_mhz: u32,
    /// A load opened it for a guest that was told the display's modes before the save.
    loaded: bool,
    /// The guest's cursor, as last told.
    cursor: Mutex<CursorState>,
}

/// The mode the guest was told first of the display `saved` is of, which it prefers.
fn told_first(saved: &DisplaySnapshot) -> Option<Mode> {
    saved.told.as_ref()?.first().copied()
}

/// The guest's cursor, as the window shows it: over the image while the guest has an image and
/// shows it, and the display's panel is on.
#[derive(Debug)]
struct CursorState {
    /// The guest has an image.
    image: bool,
    /// The guest shows its cursor: until it says otherwise, it does.
    visible: bool,
    /// The display's panel is off: no cursor shows.
    asleep: bool,
    /// What the window was last told, once told.
    shown: Option<bool>,
}

impl CursorState {
    /// Whether the cursor shows, where that changed since it was last told.
    fn changed(&mut self) -> Option<bool> {
        let show = self.image && self.visible && !self.asleep;
        if self.shown == Some(show) {
            return None;
        }
        self.shown = Some(show);
        Some(show)
    }

    /// Tells `window` whether the cursor shows, where that changed.
    fn update(&mut self, window: &Window) {
        if let Some(show) = self.changed() {
            window.cursor_show(show);
        }
    }
}

/// The guest's cursor as the host is told it ([`GraphicsCallbacks`]' `cursor_*`), beside what
/// the screen shows of it. Each change is queued onto the display thread under the state's lock,
/// so the host's callbacks run in the order the device took the guest's commands, and never
/// inside a call of the host's: the device's reset tells the screen inside the host's reset or
/// the guest's `STATUS` write.
struct HostCursor {
    /// The display whose cursor it is, which each callback names.
    display: u32,
    /// The host's `cursor_glyph`.
    glyph: Option<CursorGlyphFn>,
    /// The host's `cursor_show`.
    show: Option<CursorShowFn>,
    /// The host's `cursor_move`.
    moved: Option<CursorMoveFn>,
    /// The display thread, where the host takes any of them.
    queue: Option<SerialQueue>,
    /// What the host was told: hidden until the guest shows it.
    state: Mutex<CursorState>,
    /// Where the guest last put its cursor's hot spot, each axis kept to 0 to 65535: x in the
    /// high 16 bits, y in the low.
    position: AtomicU32,
}

impl HostCursor {
    /// The host cursor of display `display`, told by the host's `callbacks` on `platform`'s display
    /// thread, which is made here where the host takes any of the three.
    fn new<P: ApiPlatform>(
        platform: &Arc<P>,
        callbacks: &GraphicsCallbacks,
        display: usize,
    ) -> HostCursor {
        let glyph = callbacks.cursor_glyph.clone();
        let show = callbacks.cursor_show.clone();
        let moved = callbacks.cursor_move.clone();
        let takes = glyph.is_some() || show.is_some() || moved.is_some();
        HostCursor {
            display: u32::try_from(display).unwrap_or(u32::MAX),
            glyph,
            show,
            moved,
            queue: takes.then(|| platform.display_thread()),
            state: Mutex::new(CursorState {
                image: false,
                visible: true,
                asleep: false,
                shown: Some(false),
            }),
            position: AtomicU32::new(0),
        }
    }

    /// Queues `job` onto the display thread.
    fn queue(&self, job: impl FnOnce() + Send + 'static) {
        if let Some(queue) = &self.queue {
            queue.exec_async(job);
        }
    }

    /// Tells the host whether the cursor shows, where that changed: each change a debug line of
    /// its own target (`reims_vgpu::graphics::cursor`), which a boot's check of the display's
    /// sleep reads.
    fn tell_shown(&self, state: &mut CursorState) {
        let show = state.changed();
        if let Some(show) = show {
            log::debug!(
                target: "reims_vgpu::graphics::cursor",
                "the host is told the guest's cursor {}",
                if show { "shows" } else { "is hidden" }
            );
        }
        if let Some(show) = show
            && let Some(f) = &self.show
        {
            let f = Arc::clone(f);
            let display = self.display;
            self.queue(move || f(display, u8::from(show)));
        }
    }

    /// The guest set its cursor image, or removed it (`None`).
    fn image(&self, image: Option<&CursorImage>) {
        let mut state = self.state.lock();
        state.image = image.is_some();
        if let (Some(image), Some(f)) = (image, &self.glyph) {
            let (f, image, display) = (Arc::clone(f), image.clone(), self.display);
            self.queue(move || {
                let hot = |v: u32| u16::try_from(v).unwrap_or(u16::MAX);
                let glyph = CursorGlyph {
                    width: image.width,
                    height: image.height,
                    hot_spot: (hot(image.hot_spot.0), hot(image.hot_spot.1)),
                    rgba: &image.rgba,
                };
                f(display, &glyph);
            });
        }
        self.tell_shown(&mut state);
    }

    /// The guest moved its cursor's hot spot to (`x`, `y`), and shows it where `visible`.
    fn moved(&self, x: i32, y: i32, visible: bool) {
        let mut state = self.state.lock();
        state.visible = visible;
        let axis = |v: i32| u32::from(u16::try_from(v.max(0)).unwrap_or(u16::MAX));
        self.position
            .store((axis(x) << 16) | axis(y), Ordering::Release);
        if let Some(f) = &self.moved {
            let (f, display) = (Arc::clone(f), self.display);
            self.queue(move || f(display));
        }
        self.tell_shown(&mut state);
    }

    /// The display's panel went off (`on` false) or on: while it is off, the host is told the
    /// cursor does not show.
    fn power(&self, on: bool) {
        let mut state = self.state.lock();
        state.asleep = !on;
        self.tell_shown(&mut state);
    }

    /// Where the guest last put its cursor's hot spot.
    fn position(&self) -> (u16, u16) {
        let p = self.position.load(Ordering::Acquire);
        let half = |v: u32| u16::try_from(v & 0xffff).unwrap_or(u16::MAX);
        (half(p >> 16), half(p))
    }
}

/// The display's screen without a window: the mode it offers without one, and nothing shown on
/// the host. It keeps the guest's scanout for the host's reads of the display (`read`).
struct HeadlessScreen {
    /// The guest's scanout.
    shown: Arc<Shown>,
    /// The mode it offers ([`headless_mode`]).
    mode: Mode,
    /// The rates it offers beside the mode's ([`headless_rates`]): of a rate the host set alone,
    /// and none behind a window that is closed or not yet open, whose own rate the mode may have.
    rates: Vec<u32>,
}

/// The mode a display without a window offers for the config's `headless_mode`
/// ([`GraphicsConfig::headless_mode`]): its size as a window's first mode is
/// (`geometry::offered_mode`, at least 1 by 1), [`FALLBACK_MODE`]'s where it gives none or a 0 in
/// either, at [`FALLBACK_MODE`]'s 60 Hz and with no scale.
fn headless_mode(asked: Option<(u16, u16)>) -> Mode {
    let Some((width, height)) = asked.filter(|&(w, h)| w != 0 && h != 0) else {
        return FALLBACK_MODE;
    };
    let (width, height) = geometry::offered_mode((u64::from(width), u64::from(height)));
    let clamp = |v: u64| u32::try_from(v.max(1)).unwrap_or(u32::MAX);
    Mode {
        width: clamp(width),
        height: clamp(height),
        ..FALLBACK_MODE
    }
}

/// The size [`GraphicsDevice::set_headless_mode`] offers for `width` × `height`: each side rounded
/// down to even, so that a HiDPI mode halves (a side of 1 is kept), and [`FALLBACK_MODE`]'s where
/// either is 0.
///
/// The width is not rounded to [`geometry::MODE_WIDTH_STEP`], as a window's mode is. That step
/// lets a GPU that shares the CPU's memory draw a desktop surface in place, and leaves up to 15
/// black columns beside the image in a window of the host's that is not a multiple of it wide. Not
/// every host's GPU can draw in place, and the host picks its window's size, so it is the host's
/// to ask for such a width.
fn set_mode(width: u16, height: u16) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (FALLBACK_MODE.width, FALLBACK_MODE.height);
    }
    let even = |pixels: u16| u32::from(if pixels > 1 { pixels & !1 } else { pixels });
    (even(width), even(height))
}

/// The rates a display without a window offers beside `refresh_mhz`, its own: 120 and 60 Hz where
/// they are below it, for a guest whose user would rather have fewer frames. None at 60 Hz, the
/// rate until a host sets another ([`GraphicsDevice::set_headless_refresh`]).
fn headless_rates(refresh_mhz: u32) -> Vec<u32> {
    [120_000, 60_000]
        .into_iter()
        .filter(|&rate| rate < refresh_mhz)
        .collect()
}

impl Screen for HeadlessScreen {
    fn mode(&self) -> Mode {
        self.mode
    }

    fn rates(&self) -> Vec<u32> {
        self.rates.clone()
    }

    fn host_rate(&self) -> Option<u32> {
        None
    }

    fn scanout(&self, scanout: Option<Scanout>) {
        self.shown.set_scanout(scanout);
    }

    /// No window draws it: the host's reads read the scanout as they come, with no watch.
    fn shows_scanout(&self) -> bool {
        false
    }

    fn present(&self) {}

    fn cursor_image(&self, _image: Option<CursorImage>) {}

    fn cursor_moved(&self, _x: i32, _y: i32, _visible: bool) {}

    /// The host's reads of the display show black while the panel is off.
    fn power(&self, on: bool) {
        self.shown.set_asleep(!on);
    }
}

/// What imports a scanout's pages ([`sink::KnownScanout::import`]).
type ImportScanout = Box<dyn Fn(&Scanout) + Send + Sync>;

/// A display's screen, which the host's reads of the display share, and which a plug or an unplug
/// of the display swaps ([`GraphicsDevice::set_display_connected`]): its window's while the window
/// is open, else the headless one. The cursor's calls go to the host as well ([`HostCursor`]),
/// before the screen's lock is taken, as a scanout's import does. Each call goes to the screen it
/// holds now, under its lock, and a swap tells the new screen what the guest last told the display
/// under the same lock, so nothing the guest tells the display between the two is lost.
struct ScreenSlot {
    state: Mutex<SlotState>,
    /// The cursor as the host is told it.
    cursor: Arc<HostCursor>,
    /// What imports a scanout's pages before the guest is told it shows, where the platform's
    /// imports may write them ([`sink::KnownScanout`]).
    import: Option<ImportScanout>,
    /// The device's wake of the display's refresh thread ([`Screen::watch`]), which each screen
    /// it holds is given, and which a swap wakes: the new screen offers other modes.
    wake: OnceLock<ScreenWake>,
    /// The displays' sleep, which this one's is part of, and its number among them.
    sleeps: Option<(Arc<Sleeps>, usize)>,
}

/// Whether every display of the guest sleeps, for who is told of it ([`Sleeps::tell`]). A display
/// after display 0 counts while it shows a scanout: one no guest drives never sleeps.
struct Sleeps {
    state: Mutex<SleepState>,
    told: OnceLock<Box<dyn Fn(bool) + Send + Sync>>,
}

/// [`Sleeps`]' state.
struct SleepState {
    displays: Vec<SleepOf>,
    asleep: bool,
}

/// What [`Sleeps`] keeps of a display.
#[derive(Clone, Copy, Default)]
struct SleepOf {
    /// Its panel is off.
    off: bool,
    /// It shows a scanout.
    shows: bool,
}

impl Sleeps {
    /// The sleep of `count` displays, all awake.
    fn new(count: usize) -> Sleeps {
        Sleeps {
            state: Mutex::new(SleepState {
                displays: vec![SleepOf::default(); count],
                asleep: false,
            }),
            told: OnceLock::new(),
        }
    }

    /// Has `told` called as the last display falls asleep and as the first wakes, in their order.
    /// It returns at once, and calls nothing of the device's.
    fn tell(&self, told: Box<dyn Fn(bool) + Send + Sync>) {
        let _ = self.told.set(told);
    }

    /// `change`s what is kept of `display`.
    fn change(&self, display: usize, change: impl FnOnce(&mut SleepOf)) {
        let mut state = self.state.lock();
        if let Some(of) = state.displays.get_mut(display) {
            change(of);
        }
        let mut displays = state.displays.iter().enumerate();
        let asleep = displays.all(|(display, of)| of.off || display > 0 && !of.shows);
        if std::mem::replace(&mut state.asleep, asleep) != asleep
            && let Some(told) = self.told.get()
        {
            told(asleep);
        }
    }
}

/// [`ScreenSlot`]'s state.
struct SlotState {
    /// The screen.
    screen: Arc<dyn Screen>,
    /// The guest's cursor image, as last told; `None` for none.
    image: Option<CursorImage>,
    /// Where the guest last put its cursor, and whether it shows it, once told.
    moved: Option<(i32, i32, bool)>,
    /// Whether the display's panel is on, once told.
    on: Option<bool>,
    /// The size of the last scanout it was given, which the log names at each change.
    size: Option<(u32, u32)>,
}

impl ScreenSlot {
    /// The slot holding `screen`, told nothing yet, whose cursor the host is told by `cursor` and
    /// whose scanouts `import` imports.
    fn new(
        screen: Arc<dyn Screen>,
        cursor: Arc<HostCursor>,
        import: Option<ImportScanout>,
    ) -> ScreenSlot {
        ScreenSlot {
            state: Mutex::new(SlotState {
                screen,
                image: None,
                moved: None,
                on: None,
                size: None,
            }),
            cursor,
            import,
            wake: OnceLock::new(),
            sleeps: None,
        }
    }

    /// The slot as display `display`'s, whose sleep is part of `sleeps`.
    fn sleeping(self, sleeps: Arc<Sleeps>, display: usize) -> ScreenSlot {
        ScreenSlot {
            sleeps: Some((sleeps, display)),
            ..self
        }
    }

    /// `change`s what the displays' sleep keeps of this one.
    fn sleep(&self, change: impl FnOnce(&mut SleepOf)) {
        if let Some((sleeps, display)) = &self.sleeps {
            sleeps.change(*display, change);
        }
    }

    /// The screen it holds now.
    fn screen(&self) -> Arc<dyn Screen> {
        Arc::clone(&self.state.lock().screen)
    }

    /// Holds `screen` in place of the one it held, which it returns, having told it the scanout
    /// `shown` keeps, the guest's cursor and the display's panel as the guest last told them.
    fn swap(&self, screen: Arc<dyn Screen>, shown: &Shown) -> Arc<dyn Screen> {
        let mut state = self.state.lock();
        let scanout = *shown.scanout.lock();
        screen.scanout(scanout);
        if let Some(image) = &state.image {
            screen.cursor_image(Some(image.clone()));
        }
        if let Some((x, y, visible)) = state.moved {
            screen.cursor_moved(x, y, visible);
        }
        if let Some(on) = state.on {
            screen.power(on);
        }
        if let Some(wake) = self.wake.get() {
            screen.watch(wake.clone());
        }
        let before = std::mem::replace(&mut state.screen, screen);
        drop(state);
        if let Some(wake) = self.wake.get() {
            wake.wake();
        }
        before
    }
}

impl Screen for ScreenSlot {
    fn mode(&self) -> Mode {
        self.state.lock().screen.mode()
    }

    fn watch(&self, wake: ScreenWake) {
        let state = self.state.lock();
        if self.wake.set(wake.clone()).is_ok() {
            state.screen.watch(wake);
        }
    }

    fn rates(&self) -> Vec<u32> {
        self.state.lock().screen.rates()
    }

    fn fixed_rate(&self) -> Option<u32> {
        self.state.lock().screen.fixed_rate()
    }

    fn host_rate(&self) -> Option<u32> {
        self.state.lock().screen.host_rate()
    }

    fn shape_step(&self) -> Option<(u32, u32)> {
        self.state.lock().screen.shape_step()
    }

    fn settled(&self) -> bool {
        self.state.lock().screen.settled()
    }

    fn scanout(&self, scanout: Option<Scanout>) {
        let (offset, span) = scanout.map(|s| (s.offset, s.span())).unzip();
        let (span, at) = (span.unwrap_or(0), trail::Held::at(None, offset));
        trail::record(trail::Kind::Scanout { span }, at);
        if let (Some(import), Some(scanout)) = (&self.import, &scanout) {
            import(scanout);
        }
        self.sleep(|of| of.shows = scanout.is_some());
        let mut state = self.state.lock();
        // The firmware's mode, then the guest's: a guest that restarts or stops as it starts may
        // do so for the size of a window, which nothing else in the log tells.
        if let Some(size) = scanout.map(|s| (s.width, s.height))
            && state.size.replace(size) != Some(size)
        {
            let display = self.sleeps.as_ref().map_or(0, |(_, display)| *display);
            let offered = state.screen.mode();
            log::info!(
                "display {display} shows a mode of {}x{}, and offers {}x{}",
                size.0,
                size.1,
                offered.width,
                offered.height
            );
        }
        state.screen.scanout(scanout);
    }

    fn shows_scanout(&self) -> bool {
        self.state.lock().screen.shows_scanout()
    }

    fn present(&self) {
        self.state.lock().screen.present();
    }

    fn cursor_image(&self, image: Option<CursorImage>) {
        self.cursor.image(image.as_ref());
        let mut state = self.state.lock();
        state.image.clone_from(&image);
        state.screen.cursor_image(image);
    }

    fn cursor_moved(&self, x: i32, y: i32, visible: bool) {
        self.cursor.moved(x, y, visible);
        let mut state = self.state.lock();
        state.moved = Some((x, y, visible));
        state.screen.cursor_moved(x, y, visible);
    }

    fn power(&self, on: bool) {
        self.cursor.power(on);
        let mut state = self.state.lock();
        state.on = Some(on);
        state.screen.power(on);
        drop(state);
        self.sleep(|of| of.off = !on);
    }
}

/// A display's screen ([`ScreenSlot`]) and what it shows, which every screen it holds shares.
struct DisplaySlot {
    slot: Arc<ScreenSlot>,
    shown: Arc<Shown>,
}

/// What a plug or an unplug of a display opens or closes its window with
/// ([`GraphicsDevice::set_display_connected`]).
struct Plugs<P: ApiPlatform> {
    /// The platform the windows' sinks draw on.
    platform: Arc<P>,
    /// The device's region, whose scanouts the sinks import.
    region: Arc<Region>,
    /// Each display's window's config as the device's start prepared it (its pointer, tablet and
    /// desktop callbacks given), display `i`'s at index `i`; `None` for a device without windows.
    configs: Vec<Option<WindowConfig>>,
    /// Each display's screen and what it shows.
    slots: Vec<DisplaySlot>,
    /// The guest's desktop, which a drag crosses through the displays' windows.
    desktop: Arc<crate::window::Desktop>,
    /// Each display's presented surfaces.
    presented: Vec<Arc<Presented<P>>>,
    /// Held through a plug or an unplug, so they run one at a time.
    lock: Mutex<()>,
}

impl WindowScreen {
    /// The window of the display on `port` (its id) over `region`, opened with its sink on
    /// `platform` where the platform draws one (no sink: the window never opens), and the screen
    /// over it, which draws what `shown` keeps. The window is titled as the port's, and opens on
    /// the port's host screen (`reims-vgpu-window`'s `handle::title` and
    /// `screens::screen_for_port`). `loaded` where a load opens it ([`Self::loaded`]).
    fn open<P: ApiPlatform>(
        platform: &Arc<P>,
        region: &Arc<Region>,
        presented: &Arc<Presented<P>>,
        config: WindowConfig,
        port: u64,
        shown: &Arc<Shown>,
        loaded: bool,
    ) -> (WindowLink, WindowScreen) {
        // A window that keeps a shape opens at whole steps of it: inside the size it is given,
        // else at the shape's own (`geometry::Shape::opening`).
        let first = match config.shape {
            Some(shape) => {
                let (w, h) = shape.opening(config.mode);
                let side = |v: u64| u16::try_from(v).unwrap_or(u16::MAX);
                (side(w), side(h))
            }
            None => config.mode.unwrap_or((1920, 1080)),
        };
        let window = Window::new(config, port, reims_vgpu_window::handle::title(port));
        window.offered_mode(first.0, first.1);
        let shown = Arc::clone(shown);
        // The sink is attached before the host's screens are asked for: on Linux the first
        // window's attach starts the windows' UI thread, which chooses the window system the
        // windows open through by the sink's GPU (`reims_vgpu_window::winsys`).
        if let Some(sink) = scanout_sink(platform, region, &shown, presented) {
            window.attach(sink);
            // Presents wait for the window's draw only where it has a sink to draw them.
            *presented.window.lock() = Some(Arc::clone(&window));
        }
        // In the crate's tests the display runs at 60 Hz, asking the host for no screen: on Linux
        // the ask starts the windows' UI thread where no attach did.
        let refresh_mhz = if cfg!(test) {
            FALLBACK_MODE.refresh_mhz
        } else {
            reims_vgpu_window::screens::screen_for_port(port)
                .map_or(FALLBACK_MODE.refresh_mhz, |s| hz_to_mhz(s.refresh_hz))
        };
        // The window draws the guest's cursor's changes at most once a refresh of that screen.
        window.screen_refresh(refresh_mhz);
        let presented = Arc::clone(presented);
        let screen = WindowScreen {
            window: Arc::clone(&window),
            shown,
            shows_surface: Box::new(move || presented.shows_surface()),
            refresh_mhz,
            loaded,
            cursor: Mutex::new(CursorState {
                image: false,
                visible: true,
                asleep: false,
                shown: None,
            }),
        };
        (WindowLink::new(window), screen)
    }
}

/// Whether display `display`'s window opens with the device's first windows: display 0's does, and
/// every display's where none has a connected state (`connectable`).
fn opens_first(display: usize, connectable: bool) -> bool {
    display == 0 || !connectable
}

/// Runs `body`, a part of a load, on a thread with a driver's stack, as a part of the load's entry,
/// which waits for it: every part that may have the driver compile, the making of the guest's
/// objects and the contents of its multisample textures. The load runs on the host's thread, in
/// QEMU a coroutine, whose stack is 1 MiB. It reads the snapshot there, as the host is promised,
/// and beside those reads it allocates, copies and waits.
fn on_driver_stack<T: Send>(body: impl FnOnce() -> T + Send) -> Result<T, Refused> {
    let run = || entry::run_within(body);
    reims_vgpu_vulkan::core::work::on_driver_stack(LOAD_THREAD, run).map_err(|e| {
        let why = format!("no thread could be started to restore the VM's graphics on: {e}");
        Refused::load(Error::HostResources, why)
    })
}

/// The name of the thread a load makes the guest's objects on ([`on_driver_stack`]).
const LOAD_THREAD: &str = "reims-vgpu.graphics-load";

/// Chooses, once, how `decoder`'s caches of two planes are made for the host's `video`, from its
/// arm's answers: exportable where it imports them (NVIDIA's, where the device read right what CUDA
/// wrote into the memory its check exported, on Linux and Windows hosts alike; with no
/// surfaces where only their images read wrong), dma-bufs where it writes into them
/// (VA-API's on Linux), and on Windows, drawn over Direct3D 11 textures where it draws its
/// pictures (VA-API's there, which answers neither of the others, so a Windows cache off an NVIDIA
/// GPU never asks for an exported surface).
fn choose_video_caches<P: Platform>(
    decoder: &GraphicsDecoder<P>,
    video: &dyn crate::GraphicsVideo<P>,
    reset_gate: &Arc<RwLock<()>>,
) {
    let imports = video.imports_device_caches();
    if imports != CacheImports::None {
        decoder.set_exportable_caches(imports);
    } else if video.writes_into_device_caches() {
        decoder.set_dma_buf_caches();
    }
    #[cfg(windows)]
    if let Some(draw) = video.plane_draws() {
        decoder.set_drawn_caches(draw, Arc::clone(reset_gate));
    }
    #[cfg(not(windows))]
    let _ = reset_gate;
}

/// The texture resource ids the kext hands the guest's processes in chunks: 1 to
/// `RGFX_RESOURCE_ID_SMALL_CHUNKS * RGFX_RESOURCE_ID_SMALL_CHUNK` (docs/graphics-kext/design.md,
/// "Texture resource ids").
fn guest_texture_ids() -> std::ops::RangeInclusive<u64> {
    1..=u64::from(RGFX_RESOURCE_ID_SMALL_CHUNKS) * RGFX_RESOURCE_ID_SMALL_CHUNK
}

/// How many plain textures the reservation's check makes: Metal's texture pool's first range,
/// which it hands out a second time where a reservation follows the device's first queue.
const RESERVATION_CHECKS: usize = 16;

/// Keeps the guest's texture resource ids ([`guest_texture_ids`]) from every texture the process
/// numbers itself on `device`: the window's drawables and cursor, and any other the host makes.
/// The guest places each of its textures at its own id, and Metal hands out a placed id again to
/// plain allocation, so without the reservation two textures share it; a texture placed past
/// the ids the device's table has grown to corrupts Metal's heap. The reservation grows the table
/// to hold them. Measured on an M3 Max, macOS 27; metal2vulkan imitates both.
///
/// Metal takes a texture reservation only before the device's first texture (it ignores a later
/// one, logging so), and one after the device's first command queue keeps the pool's first range
/// beside the ids it leaves, which it hands out twice. So this is the first call on the device,
/// and a few plain textures check it took: one whose index lies inside the guest's ids is logged
/// as an error. The index is a resource id's low word: rt's ids carry its word for the texture's
/// descriptor in the high one (metal2vulkan-runtime's `ResourceId`). `check` is false on a device
/// that is to take nothing of the GPU yet ([`GraphicsConfig::loads_snapshot`]).
fn reserve_guest_texture_ids<P: Platform>(platform: &P, device: &P::Device, check: bool) {
    let ids: Vec<u64> = guest_texture_ids().collect();
    if let Err(raise) = refusing(|| {
        device.reserve_resource_indices(0, &ids);
        Ok(())
    }) {
        log::error!(
            kind:% = raise;
            "the guest's texture resource ids are not reserved ({raise}): its textures may \
             share ids with the host's"
        );
        return;
    }
    if !check {
        return;
    }
    let descriptor = platform.texture_descriptor(&TextureDesc {
        pixel_format: 80,
        width: 1,
        height: 1,
        usage: 1,
        resource_options: Some(0x20),
        ..TextureDesc::default()
    });
    let made: Vec<P::Texture> = (0..RESERVATION_CHECKS)
        .filter_map(|_| refusing(|| Ok(device.new_texture_for(Owner::Host, &descriptor))).ok()?)
        .collect();
    if let Some(id) = made
        .iter()
        .map(|t| t.gpu_resource_id() & 0xffff_ffff)
        .find(|id| guest_texture_ids().contains(id))
    {
        log::error!(
            "a texture of the host's took resource index {id}, one of the guest's ({} to {}): \
             something made a texture or a command queue on the device before the guest's ids \
             were reserved, and the guest's textures may share ids with the host's",
            guest_texture_ids().start(),
            guest_texture_ids().end()
        );
    }
}

/// `hz` in thousandths of a hertz: 60 Hz where it is not a positive rate.
fn hz_to_mhz(hz: f64) -> u32 {
    if !(hz.is_finite() && hz > 0.0) {
        return FALLBACK_MODE.refresh_mhz;
    }
    #[expect(
        clippy::as_conversions,
        reason = "a rate up to 1000 Hz, rounded to nearest"
    )]
    let mhz = (hz * 1000.0).round() as u32;
    mhz
}

impl Screen for WindowScreen {
    /// The window's size in pixels as last drawn into, else the mode it opened for, its width
    /// rounded down to a multiple of 16 and its height to even ([`geometry::offered_mode`]), or
    /// for a window that keeps a shape the largest whole steps of it inside that size
    /// ([`geometry::offered_mode_shaped`]: the whole window where the window is whole steps), or
    /// for one that fills its screen but for a fraction of a point, the screen's size
    /// ([`geometry::offered_mode_filling`]), at
    /// the rate of the host screen it is on now, titled or borderless (`Window::screen`, as its
    /// OS's side last found it; before that, the screen it opens on), with the backing scale it
    /// was last drawn at (none before its first draw): the display's first mode, which its
    /// smaller modes follow. A window moved to a screen of another rate changes the mode once,
    /// which the device tells the guest (`DISPLAY_CHANGED`).
    fn mode(&self) -> Mode {
        let drawn = *self.shown.drawable.lock();
        let pixels = drawn.map_or_else(
            || {
                let (w, h) = self.window.offered().unwrap_or((1920, 1080));
                (u64::from(w), u64::from(h))
            },
            |d| d.pixels,
        );
        let (width, height) = match (self.window.shape(), self.window.filled_screen()) {
            (Some(shape), _) => geometry::offered_mode_shaped(pixels, shape),
            (None, Some(screen)) => geometry::offered_mode_filling(
                pixels,
                (screen.pixels.0.into(), screen.pixels.1.into()),
                drawn.map_or(screen.scale, |d| d.scale),
            ),
            (None, None) => geometry::offered_mode(pixels),
        };
        let clamp = |v: u64| u32::try_from(v.max(1)).unwrap_or(u32::MAX);
        Mode {
            width: clamp(width),
            height: clamp(height),
            refresh_mhz: self.host_rate().unwrap_or(self.refresh_mhz),
            scale_120ths: drawn.map_or(0, |d| scale_in_120ths(d.scale)),
        }
    }

    /// For a window that fills its screen, borderless or full screen (`Window::filled_screen`),
    /// the rates the screen lists at its size
    /// (`HostScreen::rates_hz`), which the display offers below the screen's own; none for a
    /// titled window, whose display offers the rate of the screen it is on alone.
    fn rates(&self) -> Vec<u32> {
        self.window.filled_screen().map_or_else(Vec::new, |s| {
            s.rates_hz.iter().map(|&hz| hz_to_mhz(hz)).collect()
        })
    }

    /// The VM's refresh rate where one is set (`REIMS_VGPU_WINDOW_REFRESH_RATE`), titled or
    /// borderless: the display offers every size at it alone, at most the screen's rate.
    fn fixed_rate(&self) -> Option<u32> {
        reims_vgpu_window::env::settings().refresh_mhz
    }

    /// The rate of the host screen the window is on now, as its OS's side last found it.
    fn host_rate(&self) -> Option<u32> {
        self.window.screen().map(|s| hz_to_mhz(s.refresh_hz))
    }

    /// Its mode changes with the drawable the window last drew into ([`Shown::drawn`]) and with
    /// the host screen the window is on (`Window::watch_screen`): each wakes the display's
    /// refresh thread.
    fn watch(&self, wake: ScreenWake) {
        let _ = self.shown.wake.set(wake.clone());
        self.window.watch_screen(Arc::new(move || wake.wake()));
    }

    /// The step of the shape the window keeps, where it keeps one (`WindowConfig::shape`): the
    /// display then offers whole numbers of steps alone, so every mode is of the shape.
    fn shape_step(&self) -> Option<(u32, u32)> {
        let (w, h) = self.window.shape()?.step();
        Some((u32::try_from(w).ok()?, u32::try_from(h).ok()?))
    }

    /// A window a load opened knows its scale, and its screen's rates, once it has drawn
    /// ([`Shown::drawn`], which wakes the display's refresh thread).
    fn settled(&self) -> bool {
        !self.loaded || self.shown.drawable.lock().is_some()
    }

    /// The window takes the scanout's size as the guest's mode, and draws it.
    fn scanout(&self, scanout: Option<Scanout>) {
        self.shown.set_scanout(scanout);
        if let Some(s) = scanout {
            let mode = |v: u32| u16::try_from(v).unwrap_or(u16::MAX);
            self.window.guest_mode(mode(s.width), mode(s.height));
        }
        self.window.new_frame();
    }

    /// It shows the scanout while it shows no presented surface (`Presented`) and the display's
    /// panel is on.
    fn shows_scanout(&self) -> bool {
        !self.shown.asleep() && !(self.shows_surface)()
    }

    /// The window draws the scanout again where it shows it; while it shows a presented surface,
    /// or black while the display's panel is off, a refresh draws nothing, and the guest's
    /// presents draw (`Presented`).
    fn present(&self) {
        if self.shows_scanout() {
            self.window.new_frame();
        }
    }

    /// The host's cursor over the image takes the guest's image; with none, nothing shows
    /// there.
    fn cursor_image(&self, image: Option<CursorImage>) {
        let mut cursor = self.cursor.lock();
        cursor.image = image.is_some();
        if let Some(image) = image {
            let hot = |v: u32| u16::try_from(v).unwrap_or(u16::MAX);
            self.window.cursor_glyph(
                image.width,
                image.height,
                (hot(image.hot_spot.0), hot(image.hot_spot.1)),
                &image.rgba,
            );
        }
        cursor.update(&self.window);
    }

    /// The window shows or hides the guest's cursor as the guest does, and takes the place the
    /// guest put its hot spot, each axis kept to 0 to 65535 (`Window::cursor_at`): where the
    /// guest moved it on its own, the window draws it (the module doc).
    fn cursor_moved(&self, x: i32, y: i32, visible: bool) {
        let mut cursor = self.cursor.lock();
        cursor.visible = visible;
        cursor.update(&self.window);
        drop(cursor);
        let axis = |v: i32| u16::try_from(v.max(0)).unwrap_or(u16::MAX);
        self.window.cursor_at((axis(x), axis(y)));
    }

    /// The window shows black, and no guest cursor, while the panel is off, and what the guest
    /// shows again once it is on: a frame is drawn at each change.
    fn power(&self, on: bool) {
        self.shown.set_asleep(!on);
        let mut cursor = self.cursor.lock();
        cursor.asleep = !on;
        cursor.update(&self.window);
        drop(cursor);
        self.window.new_frame();
    }
}

/// The window's sink over `region` on `platform` ([`sink::ScanoutDraw`]): the rt platform's
/// swapchain presenter (`rt_window`); `None` on any other platform (the testkit's), or where the
/// platform refuses a command queue.
fn scanout_sink<P: ApiPlatform>(
    platform: &Arc<P>,
    region: &Arc<Region>,
    shown: &Arc<Shown>,
    presented: &Arc<Presented<P>>,
) -> Option<Arc<dyn FrameSink>> {
    let any: Arc<dyn std::any::Any + Send + Sync> = Arc::clone(platform) as _;
    let presented_any: Arc<dyn std::any::Any + Send + Sync> = Arc::clone(presented) as _;
    if let (Ok(rt), Ok(presented)) = (
        Arc::clone(&any).downcast::<reims_vgpu_vulkan::RtPlatform>(),
        Arc::clone(&presented_any).downcast::<Presented<reims_vgpu_vulkan::RtPlatform>>(),
    ) {
        return rt_window::sink(rt, region, shown, &presented);
    }
    let _ = (any, presented_any, region, shown);
    None
}

/// `SURFACE_CACHE_EVERY` where the device offers the Shared pool (`pool`), as every surface is
/// cached: the guest's kext then names every block in place cached, its tables grow rather than
/// refuse, and it and the bundle count each copy block of a surface, a second copy beside the
/// surface's device cache. A device with no pool offers it never: its guest keeps the surfaces'
/// blocks as before.
fn cache_every(pool: bool) -> u64 {
    if pool {
        RGFX_FEATURE_SURFACE_CACHE_EVERY
    } else {
        0
    }
}

/// `MANAGED_AT_COPY` where the GPU shares the CPU's memory (`unified`), the platform keeps a pin
/// only inside a block it knows (`pins_in_blocks`, [`ApiPlatform::PINS_IN_BLOCKS`]) and the slabs
/// lie in such blocks: the Shared pool's (`pool`), or, with no pool, the region's, where the
/// platform imports each block of it whole as one it knows (`region`, [`decode::Unit::Block`]: a
/// Windows host's, VMware's among them). A `Managed` buffer is then its bytes, at its CPU copy's
/// address, and every CPU copy lies in a block the platform knows, a slab's in a pool block at the
/// address the host gave it (`POOL_ADDRESSES`) or in a heap over a region block at the address the
/// host answers for it (`PAGES_BUFFER_ADDRESS`), a no-copy one's in a pages block's view at its
/// import's (`IMPORT_ADDRESSES`), so the platform keeps the pin. A GPU of its own memory keeps a
/// `Managed` buffer's GPU copy elsewhere; a platform that keeps every pin where the guest picks
/// (the testkit's) knows no block a CPU copy lies in; and with no pool, on a platform that imports
/// the region a stretch at a time, a slab's heap has an import of its own, which the platform does
/// not know: none offers it, and their guests pick each buffer an address of its own.
fn managed_at_copy(
    unified: bool,
    pins_in_blocks: bool,
    pool: bool,
    region: Option<decode::Unit>,
) -> u64 {
    if unified && pins_in_blocks && (pool || region == Some(decode::Unit::Block)) {
        RGFX_FEATURE_MANAGED_AT_COPY
    } else {
        0
    }
}

/// `MANAGED_PLACE` and `MANAGED_OWN_COPY` where the GPU shares the CPU's memory (`unified`): a one-level 2D `Managed`
/// texture there lies over its CPU copy only where the GPU uses the copy's bytes in place, which
/// the host picks as it makes the texture (`decode::managed`), and may pick again once a pass draws
/// into it (`decode::own_copy`). On a GPU of its own memory every
/// `Managed` texture is two copies, and there is nothing to pick.
fn managed_features(unified: bool) -> u32 {
    if unified {
        RGFX_FEATURE_EXT_MANAGED_PLACE | RGFX_FEATURE_EXT_MANAGED_OWN_COPY
    } else {
        0
    }
}

/// The video caps of the host's hardware video `video`: its codecs, each with what an encode
/// takes beyond it, and `RGFX_VIDEO_CAPS_OUTPUT_CACHED` with no output layout, as every surface is
/// cached: the guest asks its outputs cached, with their layout as for any other surface, and a
/// picture lands in their device caches.
fn video_caps<P: Platform>(video: &dyn GraphicsVideo<P>) -> RgfxVideoCaps {
    let mut caps = RgfxVideoCaps {
        version: RGFX_VIDEO_CAPS_VERSION,
        flags: RGFX_VIDEO_CAPS_OUTPUT_CACHED,
        ..RgfxVideoCaps::default()
    };
    let slots = caps
        .codecs
        .iter_mut()
        .zip(&mut caps.encode)
        .zip(&mut caps.decode);
    for (((slot, encode), decode), codec) in slots.zip(video.caps()) {
        *encode = video.encode_caps(&codec);
        *decode = video.decode_caps(&codec);
        *slot = codec;
        caps.codec_count += 1;
    }
    caps
}

/// Whether `caps`, as the video opens, list an H.264 encoder of sessions with no low latency.
fn encodes_ordinary_h264(caps: &RgfxVideoCaps) -> bool {
    (caps.codecs.iter().zip(&caps.encode))
        .take(caps.codec_count as usize)
        .any(|(c, encode)| {
            (c.codec, c.direction) == (RGFX_VIDEO_CODEC_H264, RGFX_VIDEO_ENCODE)
                && encode.rate_controls != 0
        })
}

/// Has the video caps in `region` list `found` behind those `written` as the video opened, or
/// them alone for `None`: an entry comes before the count that has a guest read it, and goes after
/// it, as a guest may read the caps meanwhile. Nothing where the caps written list the codec
/// already or are full.
fn set_later_codec(region: &Region, written: RgfxVideoCaps, found: Option<&EncodeEntry>) {
    let mut caps = written;
    let Some((codec, encode)) = found else {
        let count = std::mem::offset_of!(RgfxVideoCaps, codec_count) as u64;
        region.write(RGFX_VIDEO_CAPS_OFFSET + count, caps.codec_count.as_bytes());
        region.write(RGFX_VIDEO_CAPS_OFFSET, caps.as_bytes());
        return;
    };
    let index = caps.codec_count as usize;
    let listed = (caps.codecs.iter().take(index))
        .any(|c| (c.codec, c.direction) == (codec.codec, codec.direction));
    if listed {
        return;
    }
    let (Some(slot), Some(encodes)) = (caps.codecs.get_mut(index), caps.encode.get_mut(index))
    else {
        return;
    };
    (*slot, *encodes) = (*codec, *encode);
    region.write(RGFX_VIDEO_CAPS_OFFSET, caps.as_bytes());
    caps.codec_count += 1;
    let count = std::mem::offset_of!(RgfxVideoCaps, codec_count) as u64;
    region.write(RGFX_VIDEO_CAPS_OFFSET + count, caps.codec_count.as_bytes());
}

/// Has the video caps in `region`, `written` as the video opened, list no encoder any more, as the
/// hardware finishes no encode: a guest's process that reads them from then on takes macOS's own
/// software encoder, as on a host that never had one. The decode entries come first
/// ([`GraphicsVideo::on_encodes_refused`]), so the count alone changes.
fn drop_encodes(region: &Region, written: &RgfxVideoCaps) {
    let decodes = (written.codecs.iter())
        .take(written.codec_count as usize)
        .take_while(|c| c.direction != RGFX_VIDEO_ENCODE)
        .count();
    let count = u32::try_from(decodes).unwrap_or(0);
    region.write(
        RGFX_VIDEO_CAPS_OFFSET + std::mem::offset_of!(RgfxVideoCaps, codec_count) as u64,
        count.as_bytes(),
    );
    if first_time!() {
        log::error!(
            "hardware video: the GPU finished no picture of two encode sessions: the guest is told \
             of no encoder from here on, and macOS encodes in software in each program started \
             from now on, until the VM restarts"
        );
    }
}

#[cfg(test)]
mod tests;

/// `status`, the answer of a `BLOCK_RELEASE` or a `CONTEXT_CLOSE`, or
/// [`RGFX_STATUS_LOST`] where the GPU is lost ([`GpuDevice::is_lost`]): from the loss on every wait
/// for the device's command buffers ends at once, though the card may still run those submitted
/// before it, and Vulkan marks no moment after which it does not. An OK would have the guest reuse
/// the memory while they write it, a file's pages among it. Asked as the answer is given, since the
/// loss may be what ended the last of them. Logged once.
fn or_lost<P: Platform>(device: &P::Device, status: u32) -> u32 {
    if !device.is_lost() {
        return status;
    }
    if first_time!() {
        log::warn!(
            "the GPU is lost: the guest keeps from use every block it lets go of from now on, as \
             the GPU may still write them, and what its processes that end held. Its wired memory \
             grows until the VM restarts"
        );
    }
    RGFX_STATUS_LOST
}

/// A download's answer, kept until one of its two ends gives it, and the two: OK once the pages
/// hold the block at `block`'s cache, or refused where the platform raised at the copy, logged.
/// Neither given, the answer is still in the first.
#[allow(clippy::type_complexity)] // the answer and its two ends
fn download_answers(
    block: u64,
    answer: CompleteAnswer,
) -> (
    Arc<Mutex<Option<CompleteAnswer>>>,
    Box<dyn FnOnce() + Send>,
    Box<dyn FnOnce(Raise) + Send>,
) {
    let answer = Arc::new(Mutex::new(Some(answer)));
    let (give, refuse) = (Arc::clone(&answer), Arc::clone(&answer));
    let done: Box<dyn FnOnce() + Send> = Box::new(move || {
        if let Some(answer) = give.lock().take() {
            answer.answer(RGFX_STATUS_OK);
        }
    });
    let failed: Box<dyn FnOnce(Raise) + Send> = Box::new(move |raise| {
        log::warn!(
            "the block at {block:#x}: the platform raised at its device cache's download \
             ({raise:?})"
        );
        if let Some(answer) = refuse.lock().take() {
            answer.answer(RGFX_STATUS_REFUSED);
        }
    });
    (answer, done, failed)
}

/// The context (the process) `message` came from: for a message off a queue's ring, the queue's;
/// on ring 0, that of the object it creates or destroys, which the kext checked is the sender's.
fn sender_context(poster: &CompletionPoster, message: &[u8]) -> u32 {
    let obj_id = poster
        .queue_obj_id()
        .unwrap_or_else(|| message_identity(message).2);
    (obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32
}

/// The key the no-copy buffers of context `context` being made are unsettled under in
/// `GraphicsControl::pages_buffers`, and its pages blocks' `SURFACE_PAGES` in the decoder's
/// `unsettled`, apart from their blocks' offsets, which lie below 2^63.
fn pages_context(context: u32) -> u64 {
    1 << 63 | u64::from(context)
}

/// The pages block's offset of the `BUFFER_OVER_PAGES` `message`; `None` for any other message.
fn over_pages_block(message: &[u8]) -> Option<u64> {
    let header = RgfxMsgHeader::read_from_prefix(message).ok()?.0;
    if header.r#type != RGFX_CMD_BUFFER_OVER_PAGES {
        return None;
    }
    let (m, _) = RgfxBufferOverPages::read_from_prefix(message).ok()?;
    Some(m.block_offset)
}

/// Whether `message` is a `COMMAND_BUFFER` off a queue's ring that names another queue to run on:
/// a buffer runs on the queue whose ring carried it.
fn foreign_queue(poster: &CompletionPoster, message: &[u8]) -> bool {
    match (
        poster.queue_obj_id(),
        RgfxCommandBuffer::read_from_prefix(message),
    ) {
        (Some(queue), Ok((cb, _))) => {
            cb.header.r#type == RGFX_CMD_COMMAND_BUFFER && cb.queue_obj_id != queue
        }
        _ => false,
    }
}

/// What a pipeline create of message type `ty`, one of the three ring 0 starts
/// ([`GraphicsControl::start_pipeline`]), makes, as its refusal's log line names it.
fn pipeline_create_kind(ty: u32) -> &'static str {
    match ty {
        RGFX_CMD_RENDER_PIPELINE_CREATE => "render",
        RGFX_CMD_MESH_RENDER_PIPELINE_CREATE => "mesh render",
        _ => "compute",
    }
}

/// The dynamic libraries' creates answered other than `RGFX_STATUS_OK`
/// ([`dynamic_library_failed`]).
const DYNAMIC_LIBRARY_CREATE_FAILED: &str = "dynamic-library-create-failed";

/// Logs that `message`, `what` of ring 0's, was answered `status`, where it is not
/// `RGFX_STATUS_OK`: the first of each `what` once a boot (docs/conventions.md).
fn not_ok_said(what: &str, message: &[u8], status: u32) {
    if status == RGFX_STATUS_OK {
        return;
    }
    let (ty, seqno, obj_id) = message_identity(message);
    log::warn!(
        kind:% = what;
        "{what} (type {ty:#x}, seqno {seqno}, object {obj_id:#x}) was answered status {status}"
    );
}

/// Counts a dynamic library's create, of message type `ty`, `seqno` and object `obj_id`, answered
/// `status`, not `RGFX_STATUS_OK` ([`DYNAMIC_LIBRARY_CREATE_FAILED`]), and logs it once a boot
/// for each status (docs/conventions.md).
fn dynamic_library_failed(ty: u32, seqno: u64, obj_id: u64, status: u32) {
    let name = status_name(status);
    reims_vgpu_vulkan::counted_warn!(
        DYNAMIC_LIBRARY_CREATE_FAILED, kind: name,
        "a dynamic library create (type {ty:#x}, seqno {seqno}, object {obj_id:#x}) was answered \
         {name} ({status})"
    );
}

/// The name of `COMPLETE`'s status `status` (`RGFX_STATUS_*`) where it is one a create is
/// answered with, for a line's kind.
fn status_name(status: u32) -> &'static str {
    match status {
        RGFX_STATUS_OK => "OK",
        RGFX_STATUS_INVALID_ARGUMENT => "INVALID_ARGUMENT",
        RGFX_STATUS_NOT_FOUND => "NOT_FOUND",
        RGFX_STATUS_REFUSED => "REFUSED",
        _ => "another status",
    }
}

/// A message's type and seqno (its header) and the object id that follows the header in every
/// create, destroy and command buffer (0 where the message is shorter), for a refusal's log line.
fn message_identity(message: &[u8]) -> (u32, u64, u64) {
    let word = |at: usize, len: usize| {
        message.get(at..at + len).map_or(0, |b| {
            let mut v = [0u8; 8];
            v[..len].copy_from_slice(b);
            u64::from_le_bytes(v)
        })
    };
    (word(0, 4) as u32, word(8, 8), word(16, 8))
}
