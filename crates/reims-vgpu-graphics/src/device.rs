//! [`Device`]: the device's host side, as the host's process runs it. It owns the region (BAR 2),
//! answers the registers (BAR 0), takes the guest's control commands on a thread of its own,
//! carries each process's out on a thread of the process's, and sends each display's events on
//! another.
//!
//! **Threads.** `reims-vgpu.graphics-control` takes the control submission ring: woken by a
//! doorbell (the host's `ioeventfd`, or a `DOORBELL` write through [`Device::mmio_write`]) or by
//! the guest's `STATUS`, it takes every message the guest has published, answers each on the
//! completion ring, then sleeps with the ring's `consumer_idle` handshake (`ring`). While the
//! completion ring has no room, it waits for the guest to take more (`Room`), and takes no
//! command meanwhile. The guest's kexts are its sole producer, under one lock: the framebuffer's
//! display commands, and the object lifecycle the accelerator posts for the guest's processes
//! (creates and destroys, `QUEUE_CREATE`, `CONTEXT_CLOSE`), which the control thread hands, with
//! no ring held, to the lane of the process's context (`lanes`): the context's lane carries its
//! messages out in ring order, handing its creates and destroys to the host's decoder
//! ([`Host::metal_message`]), so one context's slow message holds up only its own later ones.
//! Each display's presents' lane carries its `PRESENT_SURFACE`s out, in ring order, and a block's
//! lane the block's `SURFACE_PAGES` and `SURFACE_DOWNLOAD`s, whichever process posted them, but for
//! a download the host carries out on the control thread, where the block's lane has nothing left
//! and the host need wait for nothing ([`Host::try_surface_download`]). Ring 0's threads,
//! `reims-vgpu.graphics-ring0-*`, serve the lanes, each lane with a job on one of them.
//! The replies (a pipeline's reflection, a `COMPLETE`) come back on the control completion ring.
//! A queue's thread that waits for ring 0's messages while no thread takes ring 0 takes those of
//! contexts' lanes itself, as the control thread would (below): ring 0's take
//! (`Shared::taking`) is held by one thread at a time, from a message's take until it is handed
//! and counted, so ring 0 is taken and handed in ring order whichever thread takes it.
//! Every other ring is a command queue's own (below), so each ring keeps a single producer and
//! one consumer at a time, one thread sleeps on each, and their `consumer_idle` handshakes never
//! race.
//! `reims-vgpu.graphics-refresh` runs at the display's refresh rate (`Shared::refresh_period_ns`:
//! its screen's, [`Screen::mode`], or the lower one the guest set where it took
//! `RGFX_FEATURE_EXT_DISPLAY_RATE` and the display offers it): at each
//! refresh it has the screen show the scanout again ([`Screen::present`]) where the guest has
//! one, the screen shows it ([`Screen::shows_scanout`]) and the host's dirty log of its pages says
//! the guest wrote it since the scanout last showed ([`Host::scanout_written`], a watch the
//! refreshes keep only while the screen shows the scanout), at most
//! [`SCANOUT_REDRAWS_A_SECOND`] times a second ([`ScanoutWatch`]), sends `VBLANK` while the guest
//! has it on, whatever the log said and whether the scanout showed, stamped with the refresh's
//! time on its grid (`RefreshGrid`) as a panel's hardware stamps its vblank (dropping one the
//! completion ring has no room for), sends
//! `DISPLAY_CHANGED` once the display's modes are not those the guest was last told (its size,
//! scale or rate, or the screen's other rates, `Shared::offered_modes`), and then
//! tells the host of the refresh ([`Host::refreshed`]), which answers there the presents the
//! display first shows at it. A device of several displays has a refresh thread for each, on a
//! grid of its own at its own screen's rate (`reims-vgpu.graphics-refresh-<i>` for display `i`
//! from 1), whose events name the display, and go only to a guest that took
//! `RGFX_FEATURE_MULTI_DISPLAY` (`crate::display`'s module doc, "Several displays"). On a
//! device whose displays have a connected state, a display unplugged sends no `VBLANK`, and its
//! thread refreshes it only while a refresh owes something (a `DISPLAY_CHANGED` the guest is to
//! be told, a present's answer the host gives there): otherwise it waits with no timer until a
//! plug, a present of the display, or the device's end wakes it (`Shared::wait_unplugged`).
//! A display plugged in with nothing a refresh would give (`VBLANK` off, no change to tell, no
//! present since its last refresh or answer the host holds, no scanout its screen shows, nothing
//! a refresh retries) waits with no timer too, as an idle desktop's display does between the
//! guest's short spans of `VBLANK`: its grid's ticks pass meanwhile, counted at its next refresh,
//! which lands on the grid's first tick after the wake (`Shared::wait_idle`). What ends that
//! wait wakes it: the guest's display commands, a present, its screen ([`ScreenWake`]), a plug,
//! the driver's features and start, and the host's pointer and stop request.
//!
//! **Per-queue rings.** A `QUEUE_CREATE` on ring 0, where its ring parameters are valid (each
//! ring whole in one block its process holds, among them), makes the
//! queue's own submission+completion ring pair at the guest-given region offsets and starts a
//! service thread of its own (`reims-vgpu.graphics-queue-*`) before it is answered, so the process
//! may write the ring once the create returns. The host is told of the queue then too, before the
//! answer ([`Host::queue_made`]): a buffer of another queue may name the queue's buffers from the
//! answer on, before the queue's thread has had the host make its handle. The thread first has
//! the host make the queue's handle (the `QUEUE_CREATE` handed to [`Host::metal_message`]), then
//! takes the queue's
//! submission ring with the same `consumer_idle` handshake the control thread uses, hands each
//! `COMMAND_BUFFER` to the host with a [`CompletionPoster`] onto the queue's completion ring (a
//! `COMMAND_BUFFER_IN_REGION`'s message is taken from the process's block it names, with the
//! reference's seqno; a message of any other type is refused there and goes no further:
//! lifecycle messages ride ring 0, through the kext, which checks that their sender owns what
//! they name), and the host
//! posts what it owes there (a buffer's completion), raising the queue's own MSI-X vector. Its
//! doorbell is the submission ring's region offset (the value the guest writes to `DOORBELL`, as
//! the control ring's is 0). A command buffer is handed to the host only once every ring-0 message
//! of the buffer's context's published before the thread took the buffer is carried out by the
//! context's lane, and the control thread has taken every message before those (`backlog`:
//! another context's backlog holds it up only where it lies before one of its own, and only for
//! as long as the control thread takes to hand it to its lane), so the creates it names are made,
//! or, for a pipeline the host compiles on threads of its own, known to the host, which holds a
//! buffer that names it until it is made. The thread sleeps for those at the gate, which wakes
//! it only once they are done, whatever other processes' messages (`gate`), but where its
//! context's lane holds a `BUFFER_AT_OFFSET` or an `OBJECT_DESTROY` of no queue it waits for that
//! no thread of the lane's carries out yet, the creates and destroys the bundle posts ahead of
//! each commit: it carries that out itself, as the lane's job, in place of sleeping while a
//! ring-0 thread is woken for it (`lanes`, "A command buffer's thread"); and where the control
//! thread has not taken the ring-0 messages it waits for and no thread takes ring 0, it takes
//! them itself, in ring order, those of contexts' lanes, handing each to its lane as the control
//! thread would, in place of sleeping while the control thread is woken for them. An
//! `OBJECT_DESTROY` of the queue, a
//! `CONTEXT_CLOSE` of its process (the host then
//! drops the process's objects, [`Host::context_closed`]), a reset and the device's end, end a
//! queue's service.
//!
//! **The host's calls.** No call of the host's into the device waits for its threads but
//! [`Device::quiesce`], for a save of the VM, which waits for them within 5 s and refuses past that
//! ([`QuiesceRefused`]), and no callback of the host's runs inside one but
//! [`Device::mmio_write_taking`]'s and `quiesce`'s, which takes the guest's messages on the calling
//! thread and may raise there: each runs on a thread of the device's, or, for
//! [`Host::raise_interrupt`], on the thread that posts its event, with no lock held that a call of
//! the device's waits for, directly or through a thread of the device's ([`Host`]), so a callback
//! may call the device at once, and may wait for something the host holds while it calls the device
//! (QEMU's BQL). [`Device::mmio_write`]'s reset waits only for the message the control thread is
//! taking, which never waits for the host, and for the host's settle ([`Host::reset_settles`]),
//! which waits for no thread of the device's, and which a reset made inside the device's raise does
//! not ask for. A completion record a thread that may not wait finds no room for, or finds records
//! handed over before ([`CompletionPoster::post_unwaiting`]), is posted, and raised for, by its
//! queue's service thread, or by the next thread of the device's that posts onto that ring, which
//! posts it first. A command's answer the host gives off the control thread
//! ([`CompleteAnswer::answer`]) waits for no room either: one the control completion ring has no
//! room for, that finds answers handed over before it, or that is given where its thread may not
//! raise ([`raise_elsewhere`]), is posted by the control thread, ahead of its own posts.
//!
//! **An answer on the doorbell's thread.** A `DOORBELL` write of a command queue's ring through
//! [`Device::mmio_write_taking`] offers the queue's next `COMMAND_BUFFER` to the host on the
//! writing thread (the guest's vCPU), ahead of the queue's service thread
//! ([`Host::answer_command_buffer`]), which the host may answer there: it posts the buffer's
//! `CB_SUBMITTED`, raising the queue's vector inside the call. The buffer stays on the ring, and
//! the service thread takes it next, as it takes any, and hands it to the host
//! ([`Host::metal_message`]) without waiting for ring 0 again: the doorbell's thread found ring 0
//! carried out as far as the buffer waits for. Buffers that do not ask may lie ahead of it on the
//! ring, published just before it (macOS's OpenGL commits a buffer that rewrites a draw's indices
//! ahead of the one that draws): up to `DOORBELL_BUFFERS` less one of them go to the host with it,
//! which gives each its place among the queue's buffers first, and the service thread hands them
//! over waiting for ring 0 no more either. The offer is made only where nothing need be
//! waited for and nothing allocated: no lock of the device's is held elsewhere (each is tried; the
//! queues' table, held elsewhere, is waited for as [`Device::mmio_write`] waits for it, and no
//! offer is made), the service thread holds no message of the queue's, none answered is left for
//! it to take, the buffers fit the thread's copy of them (`DOORBELL_MESSAGE_MAX`), at most
//! `DOORBELL_READS` of ring 0's messages are left to read, and every ring-0 message the buffer
//! waits for is carried out. Otherwise the service thread takes the buffer as it takes any, so
//! the queue's events keep its order either way. The service thread's hold on the queue's
//! messages lasts until the buffer it hands over has its place among the queue's ([`QueueClaim`]):
//! the host gives it that first where it need wait for nothing ([`Host::place_command_buffer`]),
//! else at its begin. The thread then lets the hold go, and offers the queue's next buffer there,
//! as a doorbell's thread does, so a buffer published meanwhile is answered before the rest of the
//! begin, and before the walk where this thread carries that out, not after them.
//! Until it takes the hold back the thread marks the ring walking (`RGFX_CONSUMER_WALKING`): the
//! guest rings for a buffer it publishes meanwhile that asks for its `CB_SUBMITTED`, and the
//! doorbell's write answers it there; it rings for nothing else, which the thread takes after the
//! buffer as it would with no doorbell.
//!
//! **Routed doorbells.** Where the guest's driver took `RGFX_FEATURE_DOORBELL_ASKS`, it rings a
//! queue's doorbell for a buffer that asks for its `CB_SUBMITTED` with the ring's id and
//! `RGFX_DOORBELL_ASKS`, and for anything else with the id alone, and only the asking write is
//! offered to the host. Each queue then has a bell, an eventfd its service thread sleeps on
//! beside its wake, and the host is asked to route the ring's plain doorbell into it
//! ([`Host::route_doorbell`]; QEMU: a KVM `ioeventfd` matching the ring's id), so a plain
//! doorbell wakes the queue's thread with no exit of the vCPU to the host's process and nothing
//! of the device's run on it. The asking write matches no route and comes through
//! [`Device::mmio_write_taking`] as every doorbell did. The writes a wake coalesces cost nothing:
//! a woken thread takes every message the guest published. At most [`MAX_DOORBELL_ROUTES`]
//! queues are routed at once; a queue past them, a route the host refuses, and every write
//! before the host takes the route, keep the device's write, as before.
//!
//! **Doorbell pages.** Where the host maps BAR 4 and the guest's driver took
//! `RGFX_FEATURE_DOORBELL_PAGES`, the kext binds a doorbell page to each context it opens
//! (`DOORBELL_PAGE_BIND`, a register write before the process learns of the page) and maps the
//! page into the context's process, which writes its rings' ids there as it would hand them to
//! the kext's doorbell call. A page's write ([`Device::doorbell_write`]) is that `DOORBELL` write
//! through [`Device::mmio_write_taking`] for a ring of the bound context's queues, and is dropped
//! and counted for any other (ring 0's, another context's, an unbound page's): the device trusts
//! the page's address for the context, never the value written. A queue whose context has a
//! page is routed there ([`DoorbellAt::Page`]); any other on
//! `DOORBELL`, as before. A page bound to another context reaches that context's rings from the
//! bind on, and the routes on it of its old context's queues go, their doorbells left to
//! `DOORBELL`: the host wakes no ring at a page but its context's. A reset unbinds every page.
//!
//! The host's route function may wait for the host's own lock (QEMU's BQL), so the device calls
//! them holding no lock of its own but a queue's `routing` (below), and no function a host calls
//! under that lock waits for a thread inside one. The calls, and what their thread holds:
//! - a queue's service thread routes its queue once it has handed the host the queue's create,
//!   holding the queue's `routing` alone, so neither the `QUEUE_CREATE`'s answer nor its lane
//!   waits for the host's lock: until the host takes the route, the queue's doorbells come
//!   through the device's write, counted ([`Host::queue_routed`]). A route that lands after its
//!   queue ended, or after its page was bound to another context, is dropped on that thread, and
//!   the queue serving the ring then is woken: a doorbell the late route took meanwhile is not
//!   lost. That queue's route is asked for again ([`Shared::route_again`]): the host may have let
//!   the late route replace it, and the drop then took it;
//! - a `QUEUE_CREATE` drops the route of a queue it remakes or of one whose service thread could
//!   not start; an `OBJECT_DESTROY` of a queue and a `CONTEXT_CLOSE` drop their queues' routes.
//!   Each runs on the context's lane, on one of ring 0's threads or the control thread
//!   ([`lanes`]), which holds no lock of the device's as it carries out a lane's job, and the
//!   call comes after the queues' table and the ended queues' rings are let go. It takes the
//!   queue's `routing` first, so the drop comes after a route the queue's thread has under way,
//!   and before the lane's next job (and a close's answer): a queue made again over the ring gets
//!   every write of its own.
//!   Waiting there, the lane waits for the host's lock through that one route, as it would
//!   calling the host itself, and another lane's job waits for it only where that job waits for
//!   the lane's earlier jobs ([`lanes`]);
//! - a reset (`STATUS` 0 through [`Device::mmio_write`] or [`Device::mmio_write_taking`], or
//!   [`Device::reset`]) drops every ended queue's route on the host's thread that resets, after
//!   the reset let go of ring 0, the display, the completion ring, the queues' table and each
//!   ended queue's rings. QEMU's registers run with no BQL (a lockless region), and its reset
//!   holds it already, which its route function sees (`bql_locked`);
//! - a `DOORBELL_PAGE_BIND` write that binds a page to another context (through
//!   [`Device::mmio_write`] or [`Device::mmio_write_taking`]) drops the routes on the page of its
//!   old context's queues on the host's thread that writes it, after the queues' table is let go.
//!
//! The lock order: a queue's `routing` is taken only by its service thread, around its route, by
//! a lane, around a drop, and by the thread of a queue that ended while it routed, around the
//! route again of its ring's new queue; never by a thread that may hold the host's lock (the reset's and
//! the bind's drops take none, and leave a late route to its own thread's drop, above). Holding
//! it, a thread takes nothing but what the route or the drop takes: the host's lock inside the
//! host's call, and the queues' table, to wake the ring's queue after a late drop. Debug builds
//! assert it ([`Routing`]): no thread inside a host's call into the device takes a `routing`,
//! none holding one takes another or calls into the device as the host, and a route is asked
//! for holding its queue's `routing`, or inside a host's call (a snapshot's load, which routes the
//! queues it makes again).
//!
//! The device's functions a host calls under its lock wait at most for ring 0's message the
//! control thread holds (a display message, which waits for no thread of the device's), for a
//! take of a queue's ring or a post onto one under way, and, in a reset, for the queues' table and
//! for the host's settle ([`Host::reset_settles`]), which waits for no thread of the device's:
//! none of these is held across a route call, and none waits for a lane. The release of the
//! process's last device waits for the device's threads, a route call among them, at most 5 s
//! (docs/api.md, "The process's exit"), and a quiesce ([`Device::quiesce`]) for the lanes' jobs,
//! a lane's drop waiting for its queue's route among them, at most 5 s, refused past that. Tested
//! by
//! `the_host_s_lock_held_around_its_calls_while_a_route_waits_for_it_holds_up_nothing`.
//!
//! A `DOORBELL` write of ring 0 through [`Device::mmio_write_taking`] answers ring 0's next
//! message on the writing thread where it is a `SURFACE_DOWNLOAD` the host has carried out
//! already ([`Host::surface_downloaded`]: a CPU lock of a surface whose pages hold its device
//! cache, as where nothing wrote it since its last copy out landed), and the
//! control thread sleeps with every answer of what it took posted: the doorbell's thread takes
//! the download, posts its `COMPLETE` and raises the control vector, so the lock's answer no
//! longer waits for the control thread's wake. In every other case, and where any lock it tries
//! is held, the control thread takes the message as it takes any. A host whose ring-0 doorbell
//! is a file the control thread polls (QEMU's ioeventfd, [`Device::set_doorbell`]) never calls
//! the write for it, and so never answers there.
//!
//! **An answer on a lane's thread.** A buffer the service thread takes and must wait for ring 0
//! for is filed at the queue gate with its message ([`gate`]'s offer). The lane whose move ends
//! the wait offers it to the host on the lane's thread ([`Host::answer_command_buffer`]) before
//! it wakes the service thread, where ring 0 is carried out as far as the buffer waits for, so
//! the host may post its `CB_SUBMITTED` there, as on a doorbell's thread, and the queue's
//! thread's wake no longer comes before it. The service thread hands the buffer over once no
//! offer of it is under way, as it hands any.
//!
//! **The end.** The last [`Device`] handle's drop ends its threads without waiting for them: each
//! sees the end at its next wake (the control thread and the lanes' at once, or once the message
//! a lane carries out returns, the refresh thread within a refresh, or within
//! [`REFRESH_SLEEP_PART`] where a refresh is longer, or at once where it waits with no timer), and
//! the last of them to let go drops its
//! reference to the region and the host's callbacks.
//!
//! **Reset.** Writing `STATUS` 0, and the host's reset, put the device back as it was made, as a
//! device's function reset does: no command is taken until the guest writes `STATUS` 1, the
//! guest's driver has taken no feature (`DRIVER_FEATURES` reads 0), both rings are as nothing
//! had passed through them (the submission ring's `consumer_idle` 1, so the guest rings for its
//! first message), each display keeps its scanout (below) but has no cursor image (and shows its
//! cursor once it has one) and no `VBLANK`, and its refresh count is 0. Every command queue ends,
//! and once a take of its ring or a post onto it under way has finished nothing touches its rings
//! again; no block is any process's (the kext grants them again), and the host drops everything
//! it made for the guest's processes ([`Host::device_reset`], on the control thread before it
//! takes anything the guest publishes after the reset, and once every message a lane began before
//! it has returned; a lane's message not yet begun is dropped). Nothing begun before the reset
//! reaches
//! the guest after it: its answers and events are dropped, and a queue made before it hands the
//! host nothing more, not even its own destroy, which the host's reset stands for. Last, on the
//! thread that resets, the host waits for the guest's work it committed to the GPU before the
//! reset ([`Host::reset_settles`]), so none of it writes the guest's memory after the reset
//! returns, as a GPU's reset stops its DMA.
//! What the guest wrote in its allocations stays.
//!
//! **The scanout across a reset.** A reset leaves the display's scanout as the last `SET_SCANOUT`
//! set it, as a GPU's display engine goes on scanning out across a reset of its driver: the
//! screen is told nothing, and each refresh shows the guest's writes there as before, until the
//! guest sets another scanout or blanks it (width 0). So a guest driver that resets the device
//! and then fails leaves the host's window showing what the guest draws next: the kext's start
//! resets the device to take it, and where it fails after that (the device lists no usable
//! display, `IOFramebuffer`'s start fails) it resets it again, and the OS falls back to the
//! firmware's framebuffer, which the firmware's scanout, kept through both resets, shows. The
//! display's panel is on after a reset, whatever `SET_DISPLAY_POWER` last set: the screen is told
//! where it was off.
//!
//! **A broken ring.** A count or a message size the protocol refuses (`ring::Broken`) is logged,
//! and the device takes nothing more from the ring until it is reset; the guest's driver sees its
//! commands go unanswered. A completion ring whose guest count is out of reach gets no event
//! until the reset.

use std::collections::{HashMap, VecDeque};
use std::mem::offset_of;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use parking_lot::{Condvar, Mutex, MutexGuard};
use zerocopy::{FromBytes, IntoBytes};

use crate::answer_times::AnswerTimes;
use crate::battery::{self, Battery, BatteryTold};
use crate::clock::now_ns;
use crate::control;
use crate::device::backlog::Backlog;
use crate::device::desktop::{Bounds, Place};
use crate::device::gate::{Gate, Look, Offer, Waited};
use crate::device::lanes::{Hand, Key, Lanes};
use crate::display::cursor_color::CursorColor;
use crate::display::{
    CursorImage, Mode, Scanout, ScanoutRoom, Screen, fixed_rate_mode, offered_modes_shaped_in,
};
use crate::ops::{RGFX_COMMAND_BUFFER_OPS_OFFSET, RgfxCommandBuffer, ends_in_ask};
use crate::rate_log::{Chosen, Rate, RateLog};
use crate::region::Region;
use crate::ring::{Consumer, Message, Posted, Producer, RingAt, reached, sized};
use crate::size_log::{SizeLog, Sizes};
use crate::snapshot::{
    DeviceSnapshot, DisplayPointerSnapshot, DisplaySnapshot, PointerSnapshot, QueueSnapshot,
};
use crate::trip;
use crate::wake::{self, Doorbell, RawDoorbell, Wake};
use crate::wire::*;
pub use guest_drivers::GuestBundle;

mod backlog;
mod desktop;
mod gate;
mod guest_drivers;
mod guest_times;
mod lanes;
mod vt;

pub use vt::{VtAnswer, VtLink, VtMessage, VtSurface};
pub(crate) use vt::{
    read_message as vt_read, unread_lends_release as vt_unread_release, vt_status,
};

/// How many of ring 0's messages a doorbell's take reads ([`Backlog::read`]) before it leaves the
/// buffer to its queue's thread.
const DOORBELL_READS: usize = 32;

/// The most command queues whose plain doorbells the device routes to the host at once
/// ([`Host::route_doorbell`]); a queue made past them keeps its doorbell on the device's write
/// (on the guest's vCPU), and is counted. KVM keeps at most 1000 devices on a VM's MMIO bus, every
/// `ioeventfd` of every device among them (each queue's route is one), and QEMU ends the VM where
/// KVM refuses one, so the device takes a share of them that leaves the rest of the VM's devices
/// theirs.
pub const MAX_DOORBELL_ROUTES: u32 = 128;

/// The region's size: the control rings, the framebuffer's scanout span and cursor, and room for
/// the guest processes' rings, buffers, heaps and surfaces (a 3840x2400 BGRA8 surface is 37 MB);
/// a power of two, as a BAR's size is.
///
/// 1 GiB is the most an x86-64 macOS guest takes (measured on macOS 26, q35, OVMF): macOS's PCI
/// configurator lays the bus out again at boot and places every 64-bit prefetchable BAR below
/// 4 GiB, never in the host bridge's 64-bit window, and it misreads a 4 GiB BAR. Below 4 GiB the
/// window ends at 0xE000_0000 (the ECAM area follows), so a 1 GiB BAR needs the window to start
/// at or below 0x4000_0000: the host caps the guest's RAM below 4 GiB at 1 GiB (QEMU's
/// `-machine max-ram-below-4g=1G`). With q35's default of 2 GiB there the BAR gets no address.
pub const REGION_SIZE: u64 = 1 << 30;

// BAR 5's bytes are named right past BAR 2's (`RGFX_FEATURE_EXT_DISPLAY_CONNECT`).
const _: () = assert!(RGFX_SCANOUTS_OFFSET == REGION_SIZE);

/// The longest the refresh thread sleeps at once: a longer wait for its next tick is slept in
/// parts, so the thread, which holds the region and the host's callbacks, sees the device's end
/// within this of it whatever the mode's refresh (the tests' is once in 1000 s). A refresh at
/// 20 Hz or more is one sleep, as before. Windows charges the region to the host's commit limit
/// whole for as long as it lives (`region.rs`).
const REFRESH_SLEEP_PART: Duration = Duration::from_millis(50);

/// How long a post waits for room in a full completion ring before it looks again, where nothing
/// wakes it sooner ([`Room`]): the guest makes room by moving the ring's consumer count, which
/// rings nothing.
const ROOM_POLL: Duration = Duration::from_millis(1);

/// Where the posts onto one full completion ring wait for room, each on the thread that posts
/// it. The guest makes room by moving the ring's consumer count, a write to the region that
/// wakes nothing, so a waiting post looks again after the device's poll ([`ROOM_POLL`]); what
/// the host does see wakes it at once: the device's reset, the queue's end and the device's, and
/// the ring's doorbell, which the guest rings for what it publishes while the ring's consumer
/// sleeps (`consumer_idle`; the bundle also once as it finds a queue's submission ring full). So a
/// queue's doorbell wakes a post of a GPU thread's when the process submits again, and ring 0's,
/// rung through [`Device::mmio_write`] or the host's doorbell file, a post of a thread other than
/// the control thread (a compile's reflection, an answer given on a GPU thread) when the kext posts
/// while the control thread sleeps. The guest's take of a full ring rings nothing, so the control
/// thread's own post, and any post while its ring's consumer is awake, looks again only at the
/// poll.
#[derive(Default)]
struct Room {
    /// Moved on at each wake, so a wake between a post's look and its wait ends the wait.
    wakes: AtomicU64,
    /// Held around a wait's look at `wakes` and by a wake's notify.
    lock: Mutex<()>,
    /// Notified at each wake.
    woken: Condvar,
}

impl Room {
    /// The wakes so far, read before a post looks for room.
    fn wakes(&self) -> u64 {
        self.wakes.load(Ordering::Acquire)
    }

    /// Wakes the posts waiting for room: they look again at once.
    fn wake(&self) {
        self.wakes.fetch_add(1, Ordering::AcqRel);
        drop(self.lock.lock());
        self.woken.notify_all();
    }

    /// Waits for a wake after `seen` ([`Self::wakes`] before the post that found no room), or
    /// for `poll`.
    fn wait(&self, seen: u64, poll: Duration) {
        let mut held = self.lock.lock();
        if self.wakes.load(Ordering::Acquire) == seen {
            self.woken.wait_for(&mut held, poll);
        }
    }
}

/// The smallest a command queue's data ring may be: a power of two large enough to hold a
/// completion record with room to spare. A `QUEUE_CREATE` with a smaller ring gets no per-queue
/// ring.
const MIN_QUEUE_RING_DATA: u64 = 4096;

/// The feature bits 64 to 95 a `DRIVER_FEATURES_EXT` write may take, of those `FEATURES_EXT`
/// offers: the `RGFX_FEATURE_EXT_*` that are taken, where the others are used with no take.
pub(crate) const TAKEN_EXT_FEATURES: u32 = RGFX_FEATURE_EXT_SURFACE_HOLD
    | RGFX_FEATURE_EXT_DISPLAY_RATE
    | RGFX_FEATURE_EXT_DISPLAY_CONNECT
    | RGFX_FEATURE_EXT_STOP_REQUEST
    | RGFX_FEATURE_EXT_QUEUE_COUNT
    | RGFX_FEATURE_EXT_TEXTURE_CREATOR
    | RGFX_FEATURE_EXT_RESUMED
    | RGFX_FEATURE_EXT_MANAGED_PLACE
    | RGFX_FEATURE_EXT_MANAGED_OWN_COPY
    | RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES
    | RGFX_FEATURE_EXT_BATTERY;

/// The `RGFX_QUEUE_*` flags the host carries out, each with the feature of bits 0 to 63 the guest's
/// driver must take for a `QUEUE_CREATE` to ask for it: [`RGFX_QUEUE_QUIET_SCHEDULED`] (the
/// device's own: the queue's completion ring posts its `CB_SCHEDULED`s quiet, `ring`'s module
/// doc) and [`RGFX_QUEUE_UNSHARED`]; with [`QUEUE_FLAGS_EXT`], every flag the host carries out, so
/// a create that asks for any other flag is refused. The host hands a queue's flags to
/// [`Host::metal_message`] in its `QUEUE_CREATE`'s tail.
const QUEUE_FLAGS: &[(u32, u64)] = &[
    (
        RGFX_QUEUE_QUIET_SCHEDULED,
        RGFX_FEATURE_QUIET_SCHEDULED as u64,
    ),
    (RGFX_QUEUE_UNSHARED, RGFX_FEATURE_UNSHARED_QUEUES as u64),
];

/// [`QUEUE_FLAGS`]' flags whose feature is of bits 64 to 95 (`DRIVER_FEATURES_EXT`):
/// [`RGFX_QUEUE_COUNT`], with the queue's `maxCommandBufferCount` in the tail.
const QUEUE_FLAGS_EXT: &[(u32, u32)] = &[(RGFX_QUEUE_COUNT, RGFX_FEATURE_EXT_QUEUE_COUNT)];

/// The control submission ring.
const SUBMIT: RingAt = RingAt {
    header: RGFX_CONTROL_SUBMIT_OFFSET,
    data_size: RGFX_CONTROL_RING_DATA_SIZE as u64,
};
/// The control completion ring.
const COMPLETE: RingAt = RingAt {
    header: RGFX_CONTROL_COMPLETE_OFFSET,
    data_size: RGFX_CONTROL_RING_DATA_SIZE as u64,
};
/// The VideoToolbox ring ([`RGFX_FEATURE_VT_RING`]).
const VT_RING: RingAt = RingAt {
    header: RGFX_VT_RING_OFFSET,
    data_size: RGFX_VT_RING_DATA_SIZE as u64,
};

/// What the device asks of the host that runs it (QEMU, through the C API's callbacks). Each is
/// called on one of the device's threads, or, for [`Host::raise_interrupt`], on the thread that
/// posts the event it raises for; never inside a call of the host's into the device but
/// [`Device::mmio_write_taking`], which calls [`Host::answer_command_buffer`] and
/// [`Host::surface_downloaded`] and may raise there. Each is called with no lock held that a call
/// of the device's waits for, directly or through a thread of the device's, so each may call the
/// device at once, but [`Host::surface_downloaded`], which waits for nothing and calls nothing
/// of the device's: it is asked with the control rings' locks held (a reset waits for the
/// submission ring's). Of its own the device holds otherwise only a command queue's claim on its
/// messages, around [`Host::metal_message`] and [`Host::answer_command_buffer`] of the queue's
/// messages and the raises inside them; a call of the device's only tries it.
pub trait Host: Send + Sync + 'static {
    /// Raise MSI-X vector `vector`, the vector of the completion ring an event was published on
    /// (0 for the control ring's; a queue's, as its `QUEUE_CREATE` gives it), after the event. On
    /// the thread that posts it: the control, refresh or a queue's service thread, one of ring 0's
    /// threads, which serve the lanes (`reims-vgpu.graphics-ring0-*`), the host's inside
    /// [`Device::mmio_write_taking`], or one of the host's that holds a
    /// [`CompletionPoster`] or a [`CompleteAnswer`]. Locks may be held around it, none that a call
    /// of the device's waits for: a queue's claim on its messages, on its service thread and
    /// inside [`Device::mmio_write_taking`], and those the host holds while it posts or answers
    /// (`reims-vgpu`'s decoder, at a command buffer's `CB_SUBMITTED` posted as the buffer is
    /// answered or taken). One is held that the device's reset waits for, the VideoToolbox
    /// ring's, around the raise for its `VT_RING` ([`VtLink`]): the raise resets no device, nor
    /// waits for a thread that does.
    fn raise_interrupt(&self, vector: u32);

    /// Context `context` was closed (its process closed the device or died): the host drops every
    /// object whose id lies in the context's range (`context << RGFX_CONTEXT_OBJ_ID_SHIFT` and up,
    /// below the next context's), and gives `answer` ([`RGFX_STATUS_OK`]) once every command
    /// buffer of the context it had committed has finished, from any thread: the kext then gives
    /// the context's blocks out again. Once the host's GPU is lost it gives
    /// [`RGFX_STATUS_LOST`] instead, and the kext keeps them. Called on the context's lane, in ring
    /// order, after the context's queues were ended. The default drops nothing and answers at once,
    /// for a host with no Metal decoder.
    fn context_closed(&self, context: u32, answer: CompleteAnswer) {
        let _ = context;
        answer.answer(RGFX_STATUS_OK);
    }

    /// `BLOCK_RELEASE`: context `release.context` freed its region block (`release.offset`,
    /// `release.size`), in which no live queue's ring lies. The host gives `answer` from any
    /// thread: [`RGFX_STATUS_REFUSED`] at once where an object it holds lies in the block, else
    /// [`RGFX_STATUS_OK`] once every command buffer of the context it had committed has finished,
    /// and, of a shared block, every one each other holder had committed before its
    /// `BLOCK_UNSHARE`, its close, or this release where neither came first, each of which the
    /// device hands the host as an unshare first ([`Host::block_unshared`]), and once the host's
    /// display no longer reads a surface's texture over the block. Once the host's GPU is lost it
    /// gives [`RGFX_STATUS_LOST`] in the place of either: the
    /// command buffers have ended, but their work may still write the block. The kext gives the
    /// block out again only on OK, and the memory of a surface's block in place back to the guest's
    /// system. Called on the
    /// context's lane, in ring order, after the lanes of the other contexts that held the block,
    /// and the block's own lane, have carried out what they were handed before it.
    /// The default answers OK at once, for a host with no Metal decoder.
    fn block_released(&self, release: &RgfxBlockRelease, answer: CompleteAnswer) {
        let _ = release;
        answer.answer(RGFX_STATUS_OK);
    }

    /// `BLOCK_UNSHARE`: context `unshare.context` let go of the shared block of `unshare.size`
    /// bytes at `unshare.offset`, which it no longer names, and the kext unwired the block's pages
    /// in its process. The command buffers of the context's the host had committed before this
    /// may still use the block: the host's answer to the block's `BLOCK_RELEASE`, by whichever
    /// holder, waits for them too ([`Host::block_released`]). Called once the region has ended
    /// the context's hold, and before the block's release: on the context's lane, in ring order,
    /// for its unshare and its close, and on the releasing context's lane for a holder whose
    /// unshare comes after the release, once that holder's lane has carried out what it was
    /// handed before the release. Never twice for one hold: an unshare that comes after the
    /// release or the close is not handed on.
    /// The default does nothing, for a host with no Metal decoder.
    fn block_unshared(&self, unshare: &RgfxBlockGrant) {
        let _ = unshare;
    }

    /// The device's Shared pool's guest physical range, its first address and its length, which
    /// `POOL_BASE_LO` to `POOL_LENGTH_HI` read where the guest took [`RGFX_FEATURE_POOL`]: the
    /// same for the device's life, so the kext's one read at its start holds. A host that offers
    /// the feature answers its pool's. The default is none, `(0, 0)`.
    fn pool_range(&self) -> (u64, u64) {
        (0, 0)
    }

    /// The bytes of memory the host has left for the guest's GPU objects before it refuses one,
    /// which the control thread tells the guest whenever it found ring 0 empty
    /// ([`RgfxRingHeader::memory_room`](crate::wire::RgfxRingHeader::memory_room)); `None` where
    /// it holds them to no limit. Called before each sleep of the thread, so it waits for
    /// nothing. The default is no limit.
    fn memory_room(&self) -> Option<u64> {
        None
    }

    /// The guest's driver took [`RGFX_FEATURE_POOL`] (a `DRIVER_FEATURES` write): its processes'
    /// `POOL_TAKE`s may come from now on, and a host with a pool makes room ahead of the first.
    /// Called on the writing thread, inside the write, each time the bit goes from not taken to
    /// taken: once a boot, and again after a reset. It waits for nothing. The default does
    /// nothing, for a host with no pool.
    fn pool_taken(&self) {}

    /// The guest's driver wrote `STATUS` `DRIVER_READY`: `taken` is the feature bits it took
    /// (`DRIVER_FEATURES`), and `taken_ext` those of bits 64 to 95 (`DRIVER_FEATURES_EXT`), which
    /// hold from now to the next reset, for the host's decoder to carry out those whose messages
    /// it reads differently where they are taken ([`RGFX_FEATURE_MANAGED_AT_COPY`],
    /// [`RGFX_FEATURE_EXT_SURFACE_HOLD`]). Called on the writing thread, inside the write, before
    /// the device takes any message after it, at each write that makes the driver ready: once a
    /// boot, and again after a reset. It waits for nothing. The default does nothing.
    fn driver_ready(&self, taken: u64, taken_ext: u32) {
        let _ = (taken, taken_ext);
    }

    /// `POOL_TAKE`, where the guest took [`RGFX_FEATURE_POOL`]: context `take.context` asks for a
    /// zeroed block of the pool of at least `take.length` bytes. The host gives `answer` from any
    /// thread: the block's offset in the pool, its length, `take.length` rounded up to
    /// [`RGFX_POOL_BLOCK_ALIGN`], every byte zero, and the GPU address of its first byte, which the
    /// answer gives the guest where it took [`RGFX_FEATURE_POOL_ADDRESSES`];
    /// [`RGFX_STATUS_INVALID_ARGUMENT`] for a length
    /// of 0 or past [`RGFX_POOL_TAKE_MAX`]; or [`RGFX_STATUS_REFUSED`] where its pool has no room.
    /// It answers each context's takes in their order, and none of a context closed or a device
    /// reset since, whose block it gives back itself. Called on the context's lane, in ring
    /// order; it waits for nothing there. The default refuses at once, for a host with no pool.
    fn pool_take(&self, take: &RgfxPoolTake, answer: PoolAnswer) {
        let _ = take;
        answer.answer(RGFX_STATUS_REFUSED, 0, 0, 0);
    }

    /// `POOL_GIVE`, where the guest took [`RGFX_FEATURE_POOL`]: context `give.context` gives
    /// back its pool block of `give.length` bytes at pool offset `give.pool_offset`. The host
    /// gives `answer` from any thread: [`RGFX_STATUS_NOT_FOUND`] at once where the context holds
    /// no such block, [`RGFX_STATUS_REFUSED`] at once where an object it holds lies in the block,
    /// which the context keeps, else [`RGFX_STATUS_OK`] once every command buffer of the context
    /// it had committed has finished, and only then does the block go back to the pool. Called
    /// on the context's lane, in ring order. The default finds no block, for a host with no
    /// pool.
    fn pool_give(&self, give: &RgfxPoolGive, answer: CompleteAnswer) {
        let _ = give;
        answer.answer(RGFX_STATUS_NOT_FOUND);
    }

    /// `PRIVATE_TAKE`, where the guest took [`RGFX_FEATURE_PRIVATE_BLOCKS`]: context
    /// `take.context` asks for a block of GPU addresses for its Private objects of at least
    /// `take.length` bytes. The host gives `answer` from any thread: the GPU address of the
    /// block's first byte, never 0, and its length, `take.length` rounded up to
    /// [`RGFX_PRIVATE_BLOCK_ALIGN`]; [`RGFX_STATUS_INVALID_ARGUMENT`] for a length of 0 or past
    /// [`RGFX_PRIVATE_TAKE_MAX`]; or [`RGFX_STATUS_REFUSED`] where it has no block or address
    /// left for it. It answers each context's takes in their order, and none of a context closed
    /// or a device reset since, whose block it gives back itself. Called on the context's lane, in
    /// ring order; it waits for nothing there.
    /// The default refuses at once, for a host that gives no blocks.
    fn private_take(&self, take: &RgfxPrivateTake, answer: PrivateAnswer) {
        let _ = take;
        answer.answer(RGFX_STATUS_REFUSED, 0, 0, false);
    }

    /// `PRIVATE_GIVE`, where the guest took [`RGFX_FEATURE_PRIVATE_BLOCKS`]: context
    /// `give.context` gives back its Private block of `give.length` bytes at GPU address
    /// `give.gpu_address`. The host gives `answer` from any thread: [`RGFX_STATUS_NOT_FOUND`] at
    /// once where the context holds no such block, [`RGFX_STATUS_REFUSED`] at once where an object
    /// it holds lies in the block, which the context keeps, else [`RGFX_STATUS_OK`] once every
    /// command buffer of the context it had committed has finished, and only then does the block
    /// go back. Called on the context's lane, in ring order. The default finds no block, for a
    /// host that gives none.
    fn private_give(&self, give: &RgfxPrivateGive, answer: CompleteAnswer) {
        let _ = give;
        answer.answer(RGFX_STATUS_NOT_FOUND);
    }

    /// The device was reset ([`Device::reset`], or the guest's `STATUS` 0): the host drops every
    /// object of every context, as each context's close does ([`Host::context_closed`]), with no
    /// answer owed, and everything else it keeps for the guest's processes, so that the device is
    /// as one just made (the module doc). Called on the control thread once the reset's queues
    /// have ended and their rings are no longer touched and every ring-0 message a lane began
    /// before the reset has returned, and before any ring-0 message the guest publishes after the
    /// reset is carried out; resets in a row may be told once. A
    /// queue's service thread that has not yet seen its end may still hand the host a message of
    /// the queue's after this: its poster is then [`CompletionPoster::stale`], which the host
    /// checks under the lock this takes, and carries nothing of it out. The default does
    /// nothing, for a host with no Metal decoder.
    fn device_reset(&self) {}

    /// The device was reset ([`Device::reset`], or the guest's `STATUS` 0): before the reset
    /// returns, the host waits until none of the guest's work it committed to the GPU before the
    /// reset can write the guest's memory any more, as a GPU's reset stops its DMA. Called on the
    /// thread that resets the device, last, once its queues have ended and their routes are
    /// dropped, with no lock of the device's held; it must not wait for ring 0's threads or the
    /// control thread, since the host may hold a lock around the reset that a route callback on
    /// one of them waits for (QEMU's BQL). Before [`Host::device_reset`] or after it. Never for a
    /// reset made inside a raise of the device's ([`Host::raise_interrupt`]) on the thread that
    /// raises: the host may hold around the raise what this takes, and the work the raise is part
    /// of began before the reset and ends only once the reset returns. The default does nothing,
    /// for a host that commits nothing to a GPU.
    fn reset_settles(&self) {}

    /// The device's feature bits, which `FEATURES_LO` and `FEATURES_HI` read: the
    /// `RGFX_FEATURE_*` the host carries out. The default is none, for a host with no Metal
    /// decoder.
    fn features(&self) -> u64 {
        0
    }

    /// The feature bits 64 to 95 the host carries out, which `FEATURES_EXT` reads: the
    /// `RGFX_FEATURE_EXT_*` a guest uses with no take, and those it takes in
    /// `DRIVER_FEATURES_EXT` ([`TAKEN_EXT_FEATURES`]). The default is none, for a host with no
    /// Metal decoder.
    fn features_ext(&self) -> u32 {
        0
    }

    /// The feature bits the host offers only to a guest whose driver took
    /// [`RGFX_FEATURE_PAGES_16K`], which [`Host::features`] then offers: from the
    /// `DRIVER_FEATURES` write that takes it to the next reset, `FEATURES_LO` and `_HI` read them
    /// beside [`Host::features`], and a write may take them. A host whose page is 16 KiB offers
    /// its features over the guest's RAM so, as the guest's runs are whole pages of its own only
    /// where they are whole 16 KiB pages. The default is none.
    fn features_with_16k_pages(&self) -> u64 {
        0
    }

    /// Whether the guest's CPU is emulated: it is then sent a fast mouse's motion in fewer,
    /// longer moves ([`PointerLink::motion`]). The same for the device's life. The default is no.
    fn guest_cpu_emulated(&self) -> bool {
        false
    }

    /// The bytes of the host GPU's memory the device caches of deferred blocks may hold
    /// ([`RGFX_FEATURE_SURFACE_DEFERRED`]), which `DEFERRED_BUDGET_LO` and `_HI` read: the same
    /// for the device's life, so the kext's one read at its start holds, and 0 where the host
    /// does not offer the feature. The default is 0.
    fn deferred_budget(&self) -> u64 {
        0
    }

    /// `SURFACE_PAGES`: the guest RAM runs of the IOSurface whose shared block `pages` names,
    /// read out of the block, before its first `BLOCK_SHARE`. The host maps them as one view for
    /// the block's `BUFFER_OVER_SURFACE_PAGES` buffers, until the block's `BLOCK_RELEASE`, where
    /// it carries out [`RGFX_FEATURE_SURFACE_PAGES`], and answers [`RGFX_STATUS_OK`]; else
    /// [`RGFX_STATUS_REFUSED`], with no view. `flags` are the message's `RGFX_SURFACE_PAGES_*`
    /// ([`RgfxSurfacePagesCache::flags`], 0 for a message without them):
    /// [`RGFX_SURFACE_PAGES_CACHED`], where a host that carries out
    /// [`RGFX_FEATURE_SURFACE_CACHE`] gives the block a device cache, which its buffers are,
    /// placed by the surface's `layout` where the message carries one, and
    /// with it [`RGFX_SURFACE_PAGES_DEFERRED`], no runs and a cache of zeros alone, or
    /// [`RGFX_SURFACE_PAGES_ATTACH`], the runs of such a block's pages
    /// ([`RGFX_FEATURE_SURFACE_DEFERRED`]); and [`RGFX_SURFACE_PAGES_PRIVATE`], where the block is
    /// a process's pages block, whose view a host that carries out [`RGFX_FEATURE_PAGES_BUFFERS`]
    /// keeps for its `BUFFER_OVER_PAGES` buffers alone. The host refuses a flag it does not know.
    /// It gives `answer` from any thread once it has carried the message
    /// out, and carries out every later message that names the block as if after it. Called on
    /// the block's lane (on one of ring 0's threads), in ring order, after the messages of
    /// its context's published before it that name the block. The default maps nothing, and
    /// refuses at once.
    fn surface_pages(
        &self,
        pages: &RgfxSurfacePages,
        runs: Vec<RgfxPageRun>,
        flags: u32,
        layout: Option<RgfxSurfacePagesLayout>,
        answer: CompleteAnswer,
    ) {
        let _ = (pages, runs, flags, layout);
        answer.answer(RGFX_STATUS_REFUSED);
    }

    /// Takes a small private pages block from ring 0 only by placing its usual job on an
    /// idle worker. The block has no earlier lane job or unresolved edge. No driver call,
    /// wait, thread creation or completion is permitted on this thread. On success the
    /// block is already unsettled and the worker owns its answer. On refusal leave no
    /// work behind and drop the unused answer. The block's lane handles it in that case.
    /// Only `RGFX_SURFACE_PAGES_PRIVATE` is set, without a layout.
    fn try_hand_off_pages(
        &self,
        pages: &RgfxSurfacePages,
        runs: Vec<RgfxPageRun>,
        answer: CompleteAnswer,
    ) -> bool {
        let _ = (pages, runs, answer);
        false
    }

    /// `SURFACE_DOWNLOAD`: the device cache of the IOSurface whose block lies at `block_offset`
    /// written into its pages ([`RGFX_FEATURE_SURFACE_CACHE`]); the host gives `answer`
    /// ([`RGFX_STATUS_OK`]) from any thread once the pages hold it. Called on the block's lane, in
    /// ring order, after the block's `SURFACE_PAGES` published before it. The default answers at
    /// once, for a host that keeps no caches.
    fn surface_download(&self, block_offset: u64, answer: CompleteAnswer) {
        let _ = block_offset;
        answer.answer(RGFX_STATUS_OK);
    }

    /// [`Host::surface_download`], offered on the control thread where the block's lane has
    /// nothing left to carry out, so the download keeps its place after the block's
    /// `SURFACE_PAGES`: the host carries it out here, giving `answer` as `surface_download`
    /// does, where it can without waiting (every lock it needs is tried, and it commits no copy
    /// now: nothing to copy, or a copy already on its way), and gives `answer` back, having done
    /// nothing, otherwise. The device then hands the download to the block's lane, so ring 0 goes
    /// on meanwhile. A lock's download of a surface the host already copied is so answered with
    /// no lane thread woken between. The default carries out none.
    ///
    /// # Errors
    /// `answer`, untouched, where the host leaves the download to the block's lane.
    fn try_surface_download(
        &self,
        block_offset: u64,
        answer: CompleteAnswer,
    ) -> Result<(), CompleteAnswer> {
        let _ = block_offset;
        Err(answer)
    }

    /// A `SURFACE_DOWNLOAD` of the block at `block_offset`, at ring 0's head, offered on the
    /// thread of a `DOORBELL` write of ring 0 through [`Device::mmio_write_taking`] (the guest's
    /// vCPU), where the device would hand it to [`Host::try_surface_download`] next: the control
    /// thread sleeps with every message before it carried out, and the block's lane has nothing
    /// left. Whether the surface's pages hold its device cache already, so the download is
    /// carried out with nothing to copy and nothing to wait for; where so, the host does here
    /// what that download does, and the device answers it ([`RGFX_STATUS_OK`]) on this thread.
    /// Where not, nothing is done, and the control thread takes the download as it takes any. It
    /// waits for nothing (each lock tried) and allocates and frees nothing. The default carries
    /// out none.
    fn surface_downloaded(&self, block_offset: u64) -> bool {
        let _ = block_offset;
        false
    }

    /// Hands a Metal message to the host's decoder: from ring 0, on its context's lane, an
    /// object-lifecycle create or destroy (on one of ring 0's threads, or, for a
    /// `BUFFER_AT_OFFSET` or an `OBJECT_DESTROY` of no queue, on the service thread of a queue of
    /// the context whose command buffer waits for it, `lanes`); for a command queue, on its
    /// service thread, its
    /// `QUEUE_CREATE` first and its `OBJECT_DESTROY` last, its `COMMAND_BUFFER`s between them
    /// coming through [`Host::command_buffer`]. Each ring's messages come whole, in the
    /// order the guest published them (ring 0's, each context's in that order, on one thread at a
    /// time), with `completion` to post what the host owes onto that
    /// ring's completion ring (a pipeline's reflection on the control one, a buffer's
    /// `CB_COMPLETE` on the queue's), raising its MSI-X vector; this returns nothing. A ring-0
    /// message may be carried out after this returns (a pipeline compile on the host's own
    /// threads, so ring 0 goes on meanwhile): the host then posts its reply when it is done, from
    /// that thread, and holds a later command buffer that names its object until it is. The
    /// default does nothing, for a host with no Metal decoder.
    fn metal_message(&self, completion: &CompletionPoster, message: &[u8]) {
        let _ = (completion, message);
    }

    /// A `VT_MESSAGE` of the guest's VideoToolbox ([`RGFX_FEATURE_VT_MESSAGES`]), its runs,
    /// length and lent surfaces checked ([`VtMessage`]): the host reads its bytes from guest RAM,
    /// hands them and the surfaces to its side of VideoToolbox's paravirtual protocol, which lets
    /// go of each surface with a `rels` sent on `link`, and gives `answer` the status that side
    /// returns, from any thread; `link` sends that side's messages to the guest, from any thread,
    /// while no reset has come since. Called on the control thread with no lock of the device's
    /// held, so the host carries the message out on a thread of its own where it waits for
    /// anything, the guest's own messages among them. The default answers
    /// [`RGFX_VT_STATUS_MALFORMED`], for a host with no such side, which offers no
    /// `VT_MESSAGES`.
    fn vt_message(&self, message: VtMessage, answer: VtAnswer, link: VtLink) {
        let _ = (message, link);
        answer.answer(RGFX_VT_STATUS_MALFORMED);
    }

    /// A `QUEUE_CREATE` made the command queue `completion` posts for: its rings and its service
    /// thread are the device's. Called on the context's lane with no lock held, before the create
    /// is answered, so before the guest's processes know the queue, whose buffers a buffer of
    /// another queue may name from the answer on. The queue's service thread hands the host the
    /// queue's create ([`Host::metal_message`]), and the buffers published before it, only once
    /// this has returned, so this must not wait for that thread.
    /// [`CompletionPoster::published_seqno`] reads what the queue's submission ring has published,
    /// until the queue ends. Not called for a create the device refuses. The default does nothing.
    fn queue_made(&self, completion: &CompletionPoster) {
        let _ = completion;
    }

    /// Routes a command queue's plain doorbell into `bell`, a file its service thread sleeps on
    /// (an eventfd): from then on the host takes a write of `ring_id` (the queue's submission
    /// ring's region offset) at `at` where no thread of its runs the write, and makes `bell`
    /// readable, which wakes the thread as the write through [`Device::mmio_write_taking`] or
    /// [`Device::doorbell_write`] would (QEMU: a KVM `ioeventfd` that matches the value at the
    /// address). `at` is `DOORBELL` ([`DoorbellAt::Register`]), or, for a queue whose context has a
    /// doorbell page ([`RGFX_FEATURE_DOORBELL_PAGES`]), that page's first byte in BAR 4
    /// ([`DoorbellAt::Page`]).
    /// A write of `ring_id` with [`RGFX_DOORBELL_ASKS`], for a buffer the host may answer at its
    /// doorbell, matches no route and reaches the device's write as every write did. `route`
    /// names the route, a number the device gives no other: [`Host::unroute_doorbell`] drops it,
    /// and a route of a `ring_id` at `at` another route of the host's holds replaces that one.
    /// The host takes a copy of `bell` and may take the route after the call: until then, and
    /// where it refuses it, the writes reach the device's write. Whether it took the route, so
    /// the device counts it among its [`MAX_DOORBELL_ROUTES`]; false where it refuses it. Asked
    /// only where the guest's driver took [`RGFX_FEATURE_DOORBELL_ASKS`], on the queue's service
    /// thread once it has handed the host the queue's create ([`Host::metal_message`]), before
    /// or after the create is answered, holding no lock of the device's but the queue's
    /// `routing`, which no function a host calls takes: it may wait for a lock the host holds
    /// while it calls the device (the module doc, "Routed doorbells"). A snapshot's load
    /// ([`Device::import_snapshot`]) asks it on the host's thread for the queues it makes again.
    /// The default takes none.
    fn route_doorbell(&self, route: u64, at: DoorbellAt, ring_id: u32, bell: RawDoorbell) -> bool {
        let _ = (route, at, ring_id, bell);
        false
    }

    /// A command queue's service thread asked for its doorbell's route ([`Self::route_doorbell`])
    /// and has the host's answer: `routed` whether the host took it, `bells_before` the queue's
    /// plain doorbells the device's write took before then, from the queue's make on, each an
    /// exit of the guest's vCPU to the host that a route would have taken in the kernel. Called
    /// once a queue that has a bell, on its service thread, with no lock of the device's held. A
    /// diagnostic; the default does nothing.
    fn queue_routed(&self, routed: bool, bells_before: u64) {
        let _ = (routed, bells_before);
    }

    /// Drops the route [`Host::route_doorbell`] took as `route`, of ring `ring_id` at `at`, once
    /// its queue has ended, or, at a doorbell page, once the page is bound to another context:
    /// once this returns no write reaches the file, as the ring may be a later queue's, and the
    /// host closes its copy. On the thread that ends the queue: the context's lane (an
    /// `OBJECT_DESTROY` of the queue, its context's `CONTEXT_CLOSE`, or a `QUEUE_CREATE` that
    /// remakes it), holding no lock of the device's but the queue's `routing`, where it may wait
    /// for a lock the host holds while it calls the device, or the host's own inside
    /// [`Device::mmio_write`], [`Device::mmio_write_taking`] (a `STATUS` 0 write, or a
    /// `DOORBELL_PAGE_BIND` write that binds a page to another context) or [`Device::reset`], with
    /// no lock of the device's held, where it must not wait for a lock the host holds around that
    /// call; or the queue's service thread, holding its `routing`, for a route that landed after
    /// the queue ended or its page was bound to another context. The routes the device holds at
    /// its end are the host's to drop: no call drops them. The default does nothing.
    fn unroute_doorbell(&self, route: u64, at: DoorbellAt, ring_id: u32) {
        let _ = (route, at, ring_id);
    }

    /// Hands a `COMMAND_BUFFER` from a command queue's own submission ring, or from the block a
    /// `COMMAND_BUFFER_IN_REGION` there names, to the host's decoder, on the queue's service
    /// thread, as [`Host::metal_message`] hands a message: `message` is the copy the device took
    /// of it out of the region (the region's module doc), which the host keeps for as long as it
    /// carries the buffer out (on a thread of its own, after this returns), so it copies the
    /// message no more. `claim` is the queue's claim on its ring's messages, held into the call:
    /// a host that carries out more of the buffer here than its begin, which places it among the
    /// queue's buffers, lets it go first ([`QueueClaim::let_go`]), so the queue's next buffer is
    /// answered meanwhile as it would be with that work on a thread of the host's. The default
    /// hands the message to [`Host::metal_message`], the claim held.
    fn command_buffer(
        &self,
        completion: &CompletionPoster,
        message: Vec<u8>,
        claim: &mut QueueClaim<'_>,
    ) {
        let _ = claim;
        self.metal_message(completion, &message);
    }

    /// Hands a `SCHEDULED_ASK` from a command queue's own submission ring to the host, on the
    /// queue's service thread: a thread of the queue's process waits for the queue's command
    /// buffer the ask names, which the service thread handed over before it
    /// ([`Host::command_buffer`]), to be scheduled. The host posts the
    /// buffer's `CB_SCHEDULED` through `completion` where the buffer may be scheduled now, and
    /// otherwise changes nothing; the device posts nothing for the ask. It waits for nothing of
    /// ring 0's: the buffer it names was begun after what it waited for. The default does
    /// nothing.
    fn scheduled_ask(&self, completion: &CompletionPoster, message: &[u8]) {
        let _ = (completion, message);
    }

    /// Hands a `COMMAND_BUFFER_PIECE` from a command queue's own submission ring to the host, on the
    /// queue's service thread, in the ring's order with the queue's command buffers: `ops` is the
    /// copy the device took of its ops out of the region (the region's module doc), once ring 0's
    /// messages before it are carried out, as [`Host::command_buffer`]'s message is taken; empty
    /// for one that says its buffer is abandoned. Nothing is posted for it. The default drops it.
    fn command_buffer_piece(
        &self,
        completion: &CompletionPoster,
        piece: &RgfxCommandBufferPiece,
        ops: Vec<u8>,
    ) {
        let _ = (completion, piece, ops);
    }

    /// Offers the host the `COMMAND_BUFFER`s `messages` at the head of a command queue's
    /// submission ring, in ring order, on the thread of a `DOORBELL` write through
    /// [`Device::mmio_write_taking`] (the module doc), or, one alone, on the lane's thread that
    /// ends the queue's service thread's wait for ring 0 with the message taken, with
    /// `completion` onto the queue's completion ring: the last asks for its `CB_SUBMITTED` as its
    /// last op, and those before it, at most [`DOORBELL_BUFFERS`] less one, do not. The
    /// queue's service thread hands the messages to [`Host::command_buffer`] next, as it hands
    /// any. The host answers the last here where it may post its `CB_SUBMITTED` before then: it
    /// gives each buffer its place among the queue's, in their order, posts the last's record
    /// through `completion` waiting for nothing ([`CompletionPoster::try_post`]), and keeps what
    /// it took for each for its hand-over. How many of them, from the first, it gave their
    /// places: 0, with nothing done, where it does not answer. It waits for nothing (no lock held
    /// elsewhere, no room on a ring) and allocates nothing, on the guest's vCPU. A message given
    /// its place is not offered again; one that was not may be, at a later doorbell. The default
    /// answers none.
    fn answer_command_buffer(&self, completion: &CompletionPoster, messages: &[&[u8]]) -> usize {
        let _ = (completion, messages);
        0
    }

    /// Offers the host the `COMMAND_BUFFER` `message` its queue's service thread took and is about
    /// to hand over ([`Host::command_buffer`]), with ring 0 carried out as far as it waits for:
    /// the host may give it its place among the queue's buffers here, ahead of the rest of its
    /// begin, and post its `CB_SUBMITTED` where it asks for it, under
    /// [`Host::answer_command_buffer`]'s conditions. True where the buffer has its place, given
    /// here or as a lane offered it at the gate, and owes no `CB_SUBMITTED`: the queue's claim is
    /// then let go before the hand-over ([`QueueClaim::let_go`]), so the queue's next buffer may
    /// be answered while this one is begun. False otherwise, with the claim held through its
    /// begin. The default gives none.
    fn place_command_buffer(&self, completion: &CompletionPoster, message: &[u8]) -> bool {
        let _ = (completion, message);
        false
    }

    /// The objects the host names IOSurface `iosurface_id` by: the live textures over its plane 0,
    /// one of which a `PRESENT_SURFACE` of it shows ([`Host::present_surface`]). Asked on the
    /// control thread as it hands a present to its display's presents' lane, with the lanes' lock
    /// held, so the present waits for the lanes whose messages before it change them
    /// (`device::lanes`): it waits for nothing and calls nothing of the device's. The default names
    /// none, for a host with no Metal decoder.
    fn surface_textures(&self, iosurface_id: u32) -> Vec<u64> {
        let _ = iosurface_id;
        Vec::new()
    }

    /// A refresh of display `display`, on its refresh thread, after its `VBLANK` (while the guest
    /// has them on): the vblank at which the presents the window has shown on it since the last
    /// one are first on the display, which the host answers here ([`Host::present_surface`]). A
    /// display has one after each present, and at each tick of its grid while an answer is owed;
    /// with nothing to refresh, none (the module doc). `period_ns` is the display's period, its
    /// grid's, in nanoseconds: the one its refresh thread stepped to this refresh by
    /// (`Shared::refresh_period_ns` as the thread read it), not the time since the refresh
    /// before, which a thread woken late for one tick and on time for the next makes short. The
    /// default does nothing.
    fn refreshed(&self, display: u32, period_ns: u64) {
        let _ = (display, period_ns);
    }

    /// Whether the guest may have written any of the `span.1` bytes at region offset `span.0`
    /// (display `display`'s scanout: in BAR 2, or in BAR 5 from [`RGFX_SCANOUTS_OFFSET`]) since
    /// the display's last ask, from the host's dirty log of those pages: the device shows the
    /// scanout again at a refresh only where this answered true since the refresh that last
    /// showed it, and at most [`SCANOUT_REDRAWS_A_SECOND`] times a second, however many refreshes
    /// ask ([`ScanoutWatch`]). The first ask of a watch starts
    /// the host's log and answers true, as does an ask the host cannot tell (a hypervisor with no
    /// dirty tracking): an answer of false is a log that saw no write. `None` ends the display's
    /// watch: the device asks it once its screen stops showing the scanout
    /// ([`Screen::shows_scanout`]: a presented surface shows, or the panel is off) or the guest
    /// blanks it, and the host stops its log there, so a desktop pays for none. The device asks
    /// again, starting a new watch, once the screen shows the scanout again. On the display's
    /// refresh thread, with no lock of the device's held; it must not block. The default answers
    /// true and keeps no log: the scanout shows again at every refresh, at most
    /// [`SCANOUT_REDRAWS_A_SECOND`] times a second.
    fn scanout_written(&self, display: u32, span: Option<(u64, u64)>) -> bool {
        let _ = (display, span);
        true
    }

    /// Shows the IOSurface of global ID `iosurface_id` on display `display` (one the guest sees,
    /// below the device's count) in place of its scanout
    /// (`PRESENT_SURFACE`; 0 shows the scanout again), on the display's presents' lane, in ring
    /// order, once the lanes have carried out the messages before it that change the textures over
    /// the surface ([`Host::surface_textures`]), and gives `answer`
    /// once the display shows it: [`RGFX_STATUS_OK`], or [`RGFX_STATUS_INVALID_ARGUMENT`], with
    /// nothing changed, where the host holds no texture over that surface. The guest's display
    /// pipe completes its transaction on that answer, so it is given when the surface is shown,
    /// not before. `generation`, where the present carries one, is the CPU's generation of the
    /// surface ([`RgfxPresentSurfaceGen`]): a surface with a device cache shows its pages as of
    /// it. The default shows nothing and answers at once, refusing every surface but 0, for a
    /// host with no Metal decoder.
    fn present_surface(
        &self,
        display: u32,
        iosurface_id: u32,
        generation: Option<u64>,
        answer: PresentAnswer,
    ) {
        let _ = (display, generation);
        answer.answer(if iosurface_id == 0 {
            RGFX_STATUS_OK
        } else {
            RGFX_STATUS_INVALID_ARGUMENT
        });
    }

    /// A present that keeps what display `display` shows (`PRESENT_SURFACE` with
    /// [`RGFX_PRESENT_KEEP`]), on the display's presents' lane, in ring order: the colour staged
    /// for it since its last present ([`Host::display_color`]) applies as the display shows it, and
    /// `answer` is given then, as [`Host::present_surface`] gives its. The default answers
    /// [`RGFX_STATUS_OK`] at once.
    fn present_keep(&self, display: u32, answer: PresentAnswer) {
        let _ = display;
        answer.answer(RGFX_STATUS_OK);
    }

    /// Part of one colour stage of display `color.display` (`DISPLAY_COLOR`, of a display the
    /// guest sees), its fields and the entries it carries, on the display's presents' lane, in ring
    /// order with its presents: the host stages it, and that display's next present
    /// ([`Host::present_surface`], [`Host::present_keep`]) sets the stages staged whole, as the
    /// display shows that present. Not answered. The default drops it, for a host with no window.
    fn display_color(&self, color: &RgfxDisplayColor, entries: &[RgfxColorEntry]) {
        let _ = (color, entries);
    }

    /// One event of the device's timeline for the host's profiling trace, `kind` and its `values`,
    /// timed by the host as it is called, on the thread it happened on: a diagnostic, which
    /// changes nothing the device does. Ring 0's events and their values:
    /// - `r0wake`: the control thread woke from its sleep (a doorbell, a `STATUS` write or the
    ///   device's end);
    /// - `r0take type seqno obj_id`: the control thread took a message (`obj_id` the 8 bytes after
    ///   its header, 0 for a message shorter);
    /// - `r0job type seqno`, `r0jobdone seqno`: a lane's job began and was carried out;
    /// - `r0pages`: a private pages job handed straight to a waiting worker.
    /// - `r0post type seqno raise`: an answer or event went on the control completion ring,
    ///   `raise` 1 where its interrupt is raised next.
    ///
    /// And one of each command buffer a queue's thread takes, where the guest stamps them
    /// ([`RGFX_FEATURE_GUEST_TIMES`]), on that thread, as it hands the buffer to the host:
    /// - `cbguest queue seqno encode post_wait queued transport bound held`: the buffer's spans
    ///   before its take, in nanoseconds ([`guest_times`]), `queued`, `transport` and the clocks'
    ///   `bound` only where the guest holds the offset of its clock from the host's, and `held`,
    ///   from its take to the event.
    ///
    /// And, on a thread where the host times the device's posts ([`Self::times_posts_here`]):
    /// - `qraise queue ns`: queue `queue`'s vector raised, the nanoseconds of the raise, the
    ///   host's own call among them;
    /// - `qhanded queue posted ns`: the records handed over on queue `queue`'s ring posted on
    ///   that thread ([`Shared::post_handed`]), how many (0 where another thread posts them, or
    ///   the first found no room), and their nanoseconds, their raises (each a `qraise` before
    ///   it) and what follows each record among them.
    ///
    /// The default writes nothing.
    fn trace(&self, kind: &'static str, values: &[u64]) {
        let _ = (kind, values);
    }

    /// Whether the host's trace times the device's posts onto a queue's completion ring on this
    /// thread (`qraise` and `qhanded`, [`Self::trace`]): asked at each raise and each post of
    /// records handed over, so a host whose trace is off pays the call alone. The default
    /// answers false.
    fn times_posts_here(&self) -> bool {
        false
    }

    /// The device met `kind` on a completion ring ([`RingDegradation`]): the host counts it with
    /// the process's degradations. Called on the thread that posted, with no lock of the device's
    /// held, after the device logged the kind's line. The default does nothing.
    fn ring_degraded(&self, kind: RingDegradation) {
        let _ = kind;
    }

    /// A ring-0 command's answer given through a [`CompleteAnswer`], a [`PoolAnswer`] or a
    /// [`PrivateAnswer`] went on the ring [`SLOW_ANSWER_NS`] or more after the answer was made for
    /// it: `kind` the command's type (`RGFX_CMD_*`, never `PRESENT_SURFACE`, whose answer waits for
    /// the display's refresh), `took_ns` the nanoseconds from the answer's make to its post. Called
    /// on the thread that gave the answer, right after the post. A diagnostic; the default does
    /// nothing.
    fn answer_slow(&self, kind: u32, took_ns: u64) {
        let _ = (kind, took_ns);
    }

    /// A command of ring 0's of type `kind` (`RGFX_CMD_*`) was answered `took_ns` after its take,
    /// [`LATE_ANSWER_NS`] or longer, a present's among them: whichever thread gave the answer, on
    /// it, right after the post, with none of the device's locks held of its own. A diagnostic.
    /// The default does nothing.
    ///
    /// [`LATE_ANSWER_NS`]: crate::LATE_ANSWER_NS
    fn answer_late(&self, kind: u32, took_ns: u64) {
        let _ = (kind, took_ns);
    }

    /// A driver of the guest read `VERSION` while the device was started (`STATUS` 1, as the
    /// option ROM or Ambrosia's module leaves it), and read or wrote no other register in the 60 s
    /// after: it left the device at its version check, as a kext of another wire version does, so
    /// the guest runs on the firmware's framebuffer, without Metal (docs/graphics-kext/design.md,
    /// "The guest's bundle, told to the host"). Called at most once a reset, on display 0's
    /// refresh thread. The default does nothing.
    fn guest_driver_left(&self) {}

    /// The guest's accelerator wrote `GUEST_BUNDLE`: what it found of its Metal bundle as
    /// WindowServer opened the display, and RgfxGate's install pass, once a boot. Called on the
    /// writing thread, inside the write; it waits for nothing. The default does nothing.
    fn guest_bundle(&self, bundle: GuestBundle) {
        let _ = bundle;
    }

    /// The guest's kext wrote `GUEST_CLOCK`: whether it `set` the guest's wall clock at a `RESUMED`
    /// ([`Device::resumed`]), once for each. Called on the writing thread, inside the write; it
    /// waits for nothing. The default does nothing.
    fn guest_clock(&self, set: bool) {
        let _ = set;
    }

    /// Whether the guest sets its wall clock itself at each `RESUMED` from now on: true where its
    /// kext wrote [`RGFX_GUEST_CLOCK_SETS`] to `GUEST_CLOCK`, false where it wrote
    /// [`RGFX_GUEST_CLOCK_NOT_SET`], and at each reset, whatever the last call said. Called on the
    /// writing thread, inside the write, or on the thread of a [`Device::reset`], with no lock of the
    /// device's held; it may wait for a lock the host holds while it calls the device, but at a
    /// reset not for one the host holds around that. The default does nothing.
    fn guest_sets_clock(&self, sets: bool) {
        let _ = sets;
    }
}

/// How long after its make a ring-0 answer given through a [`CompleteAnswer`], a [`PoolAnswer`] or
/// a [`PrivateAnswer`] is told to the host ([`Host::answer_slow`]): a frame at 60 Hz, 16.7 ms.
pub const SLOW_ANSWER_NS: u64 = 16_700_000;

/// When a ring-0 answer given through a [`CompleteAnswer`], a [`PoolAnswer`] or a
/// [`PrivateAnswer`] was made, and of which command type (`RGFX_CMD_*`): what
/// [`Host::answer_slow`] is told where the answer is slow. One clock read
/// at the make, and one at the post; a `PRESENT_SURFACE`'s answer reads none.
#[derive(Clone, Copy, Debug)]
struct Asked {
    /// The command's type.
    kind: u32,
    /// The clock ([`now_ns`]) at the answer's make; 0 for an answer not timed.
    at_ns: u64,
}

impl Asked {
    /// An answer to a command of type `kind` made now.
    fn now(kind: u32) -> Asked {
        let at_ns = if kind == RGFX_CMD_PRESENT_SURFACE {
            0
        } else {
            now_ns()
        };
        Asked { kind, at_ns }
    }

    /// The answer was posted onto `shared`'s ring: the host is told where it came
    /// [`SLOW_ANSWER_NS`] or more after its make.
    fn posted(self, shared: &Shared) {
        if self.at_ns == 0 {
            return;
        }
        let took_ns = now_ns().saturating_sub(self.at_ns);
        if took_ns >= SLOW_ANSWER_NS {
            shared.host.answer_slow(self.kind, took_ns);
        }
    }
}

/// Why [`Device::set_connected`] refused a display's plug or unplug.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectRefusal {
    /// The device was made without a connected state ([`Device::with_screens`]).
    NoConnectedState,
    /// The device has no display of the id.
    NoSuchDisplay,
    /// Display 0 is always plugged in.
    DisplayZero,
    /// A plug while the guest has not taken `DISPLAY_CONNECT`: its driver has not started yet,
    /// or does not take display changes, and would not see the display.
    NotTaken,
}

/// How long [`Device::quiesce`] waits for the device's work under way before it refuses
/// ([`QuiesceRefused`]).
const QUIESCE_WITHIN: Duration = Duration::from_secs(5);

/// Why [`Device::quiesce`] refused: the device's work under way, ring 0's take, a job of one of
/// ring 0's lanes, a queue's thread handing the host a message, or the post of an answer or a
/// completion its ring has no room for, did not end within its bound, 5 s. A lane's job may wait
/// for a lock the host holds while it calls the quiesce (QEMU's BQL, which its
/// [`Host::route_doorbell`] takes), and would then end only once the quiesce returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuiesceRefused {
    /// The bound it waited.
    pub within: Duration,
}

impl std::fmt::Display for QuiesceRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the device's work under way did not end within {} s",
            self.within.as_secs_f64()
        )
    }
}

/// Where the guest writes a command queue's doorbell, which the host routes there
/// ([`Host::route_doorbell`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorbellAt {
    /// `DOORBELL` in BAR 0 ([`RGFX_REG_DOORBELL`]).
    Register,
    /// The first byte of doorbell page `n` in BAR 4 ([`RGFX_PCI_BAR_DOORBELLS`]), at
    /// `n * RGFX_DOORBELL_PAGE_SIZE`: the page bound to the queue's context.
    Page(u32),
}

/// What the device tells its host of its completion rings ([`Host::ring_degraded`]). Every
/// process's ring-0 answers, the `PRESENT_SURFACE` answers and the display's events share the
/// control completion ring, which the guest's kext drains on its work loop; a command queue's
/// ring takes its command buffers' records, which the guest's process drains on its completion
/// thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingDegradation {
    /// A post found the ring with no room where the post before it on the ring found room: a
    /// spell begins in which the control thread takes no ring-0 command until its answer is
    /// posted (or queued behind the answers another thread is posting), the other posts that
    /// wait for room wait, the answers given elsewhere wait for the control thread to post them
    /// ([`CompleteAnswer::answer`]), and a `VBLANK` is dropped.
    ControlRingFull,
    /// A post that waits for room found none at its first look, and went on once the guest took
    /// more, the device was reset or it ended.
    ControlPostWaited,
    /// A `VBLANK` found no room and was dropped: the guest gets no event for that refresh, and the
    /// next `VBLANK` carries the count.
    VblankDropped,
    /// A message of the host's side to the guest's VideoToolbox found the VideoToolbox ring
    /// ([`RGFX_FEATURE_VT_RING`]) with no room, or broken, where the message before it went in: a
    /// spell begins in which each such message goes onto the control completion ring as a
    /// `VT_MESSAGE` event, until one finds room.
    VtRingFull,
    /// A post that waits for room found a command queue's completion ring with none where the
    /// post that waited on it before had gone on: a spell begins in which the queue's posts that
    /// wait for room wait for the guest's process to take more.
    QueueRingFull,
    /// A post onto a command queue's completion ring that waits for room found none at its first
    /// look, and went on once the guest took more, the queue ended, the device was reset or it
    /// ended.
    QueuePostWaited,
}

impl RingDegradation {
    /// The kind's code, which the process's degradation counts name.
    pub const fn code(self) -> &'static str {
        match self {
            Self::ControlRingFull => "control-ring-full",
            Self::ControlPostWaited => "control-ring-post-waited",
            Self::VblankDropped => "vblank-dropped",
            Self::VtRingFull => "vt-ring-full",
            Self::QueueRingFull => "queue-ring-full",
            Self::QueuePostWaited => "queue-ring-post-waited",
        }
    }
}

/// The largest `COMMAND_BUFFER` message a doorbell's thread offers the host
/// ([`Device::mmio_write_taking`]), with those ahead of it that go with it: the size of the
/// thread's copy of the messages, on its stack, and a bound on the host's scans of their op
/// streams there.
const DOORBELL_MESSAGE_MAX: usize = 16 << 10;

/// The most command buffers a doorbell's thread offers the host at once
/// ([`Shared::answer_on_doorbell`]): the one that asks for its `CB_SUBMITTED` and those ahead of
/// it on its ring, which do not.
pub const DOORBELL_BUFFERS: usize = 4;

/// The device.
pub struct Device {
    /// What its threads share.
    shared: Arc<Shared>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("region", &self.shared.region)
            .field("status", &self.shared.status.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// What the device's handle and its threads share.
pub(crate) struct Shared {
    /// The host's callbacks.
    pub(crate) host: Box<dyn Host>,
    /// The displays, display `i` at index `i`: 1 to [`RGFX_DISPLAYS_MAX`], fixed at the make.
    pub(crate) displays: Box<[Display]>,
    /// The displays have a connected state, which the host changes while the device runs
    /// ([`Device::set_connected`]): the device offers [`RGFX_FEATURE_EXT_DISPLAY_CONNECT`], and
    /// its region has the scanouts' tail (BAR 5). Fixed at the make.
    pub(crate) connect: bool,
    /// A display after display 0 was plugged in while the guest held the scanouts' tail: a plug
    /// after the take ([`Device::set_connected`]), or a take with one plugged in
    /// ([`Self::take_driver_features_ext`]). The kext writes a room only of a display it was told
    /// is plugged in, so a tail never so used holds no byte of the guest's, and a snapshot says so
    /// ([`DeviceSnapshot::scanouts_used`](crate::snapshot::DeviceSnapshot)). Never cleared: the
    /// tail's pages stay until the device drops.
    tail_used: AtomicBool,
    /// BAR 2, which what shows the displays may hold too.
    pub(crate) region: Arc<Region>,
    /// `STATUS`.
    status: AtomicU32,
    /// `DRIVER_FEATURES`: the feature bits the guest's driver took, each one the host
    /// offers ([`Self::offered_to`]); 0 from a reset to the driver's write.
    driver_features: AtomicU64,
    /// `DRIVER_FEATURES_EXT`: the feature bits 64 to 95 the guest's driver took, each one the host
    /// offers that is taken ([`TAKEN_EXT_FEATURES`]); 0 from a reset to the driver's write.
    driver_features_ext: AtomicU32,
    /// Moved on at each reset: work begun before one drops what it would send.
    epoch: AtomicU64,
    /// The host's request that the guest shut down ([`Device::request_stop`]) not yet posted:
    /// the [`Self::epoch`] it was made in, plus 1; 0 for none. Display 0's refresh posts it in
    /// that epoch alone, so a request a reset came after never reaches the next boot's driver.
    stop_asked: AtomicU64,
    /// The host's battery, and what the guest was told of it ([`Device::set_battery`]). Display
    /// 0's refresh posts what is due.
    battery: Mutex<BatteryTold>,
    /// A reset the host has not been told of yet ([`Host::device_reset`]): set with the control
    /// submission ring held, so the control thread sees it before any message published after
    /// the reset.
    reset_owed: AtomicBool,
    /// A driver that leaves the device at `VERSION` ([`Host::guest_driver_left`]).
    version_watch: guest_drivers::VersionWatch,
    /// The guest's last `GUEST_BUNDLE` since the reset; 0 for none.
    guest_bundle: AtomicU32,
    /// Set at the device's end.
    ending: AtomicBool,
    /// Set while quiesced for checkpointing.
    quiesced: AtomicBool,
    /// The control thread's own wake.
    wake: Wake,
    /// The host's doorbell file for ring 0, once given.
    doorbell: OnceLock<Doorbell>,
    /// The control submission ring, held while the control thread takes a message.
    submit: Mutex<Submit>,
    /// Ring 0's take ([`Shared::take_one`]): held by the thread that takes a message off the
    /// control submission ring from before its take until it is carried out or handed to its
    /// lane, counted and its answers posted, and while a reset is told to the host
    /// ([`Shared::tell_reset`]), so ring 0's messages are carried out and handed in ring order,
    /// each after the host is told of every reset before it, whichever thread takes them: the
    /// control thread, a queue's thread waiting at the gate while no thread takes ring 0
    /// ([`Shared::take_for`]), or a doorbell's ([`Shared::download_on_doorbell`]). Taken before
    /// the control submission ring's lock, and only tried off the control thread, but by a
    /// quiesce, which waits for it within its bound ([`Shared::quiesce`]).
    taking: Mutex<()>,
    /// The control completion ring.
    completion: Mutex<Producer>,
    /// Where posts onto the control completion ring wait for room.
    room: Room,
    /// How long a post waits for room before it looks again, in nanoseconds: [`ROOM_POLL`]; the
    /// tests make it long to see what wakes a post.
    room_poll_ns: AtomicU64,
    /// Whether the last post onto the control completion ring found no room: set and cleared with
    /// the ring held, so a full spell is told once, at its first post that found no room
    /// ([`RingDegradation::ControlRingFull`]).
    control_full: AtomicBool,
    /// When the control completion ring's full spell began ([`now_ns`]) whose end the log has not
    /// told yet, 0 with none: set and cleared with the ring held ([`Self::control_ring_goes_on`]).
    control_full_since: AtomicU64,
    /// The `VBLANK`s dropped in that spell.
    control_full_dropped: AtomicU64,
    /// The control completion ring's count through the last message posted, written with the ring
    /// held: what the guest has to take for it to have taken a message posted before
    /// ([`Shared::post_from_pointer`]).
    control_posted: AtomicU64,
    /// When the guest last took from the control completion ring and when its interrupt was last
    /// raised for a post, for the line of a full spell ([`Self::control_ring_filled`]).
    control_seen: ControlRingSeen,
    /// How long ring 0's commands take to be answered ([`Host::answer_late`]).
    control_times: AnswerTimes,
    /// The VideoToolbox ring ([`RGFX_FEATURE_VT_RING`]), held while a host message is written
    /// into it and its `VT_RING` posted, so the `VT_RING`s go out in the order of their counts.
    /// Taken before the control completion ring's locks, never while one is held.
    vt_ring: Mutex<Producer>,
    /// Whether the last host message for the VideoToolbox ring found no room there, or the ring
    /// broken: set and cleared with the ring held, so a full spell is told once
    /// ([`RingDegradation::VtRingFull`]).
    vt_full: AtomicBool,
    /// The answers a thread that may not wait for room on the control completion ring handed
    /// over ([`CompleteAnswer::answer`]), for the control thread, or the next thread that posts
    /// onto the ring waiting for room, to post in their order.
    control_handed: Mutex<Handed>,
    /// Whether `control_handed` holds an answer or a thread is posting them: every post onto the
    /// control completion ring then goes behind them.
    control_handing: AtomicBool,
    /// The answers ring 0's commands owe the guest, each from its make until it is posted or
    /// dropped ([`OwedAnswer`]).
    answers_owed: Arc<AtomicU32>,
    /// Where the host's pointer and the guest's cursor are, for `POINTER_OVER` ([`Pointer`]).
    pointer: Mutex<Pointer>,
    /// Held by the thread that posts the owed `POINTER_OVER` ([`Shared::post_pointer`]), from its
    /// look at what is owed until that is no longer, so no other posts the same one again; a
    /// thread that finds it held leaves it to its holder.
    pointer_posting: Mutex<()>,
    /// Whether the host has a touchpad whose gestures it tells ([`PointerLink::has_touchpad`]).
    touchpad: AtomicBool,
    /// Held by the thread that posts the owed `POINTER_MOTION`s ([`Shared::post_motion`]), so
    /// they go out in their order; a thread that finds it held leaves them to its holder.
    motion_posting: Mutex<()>,
    /// The control submission ring's count through the last message the control thread, or a
    /// thread that held ring 0's take ([`Self::taking`]), has carried out, handed to the host or
    /// handed to a lane: a command buffer waits for it to pass
    /// the last message published before it that is its context's or every buffer's
    /// ([`backlog`]), and for its context's lane to carry out its context's ([`lanes`]).
    control_done: AtomicU64,
    /// Where a queue's thread waits for `control_done` and its context's lane, woken only by the
    /// move it waits for, a reset or the end ([`gate`]).
    gate: Gate,
    /// Ring 0's lanes, which carry out each context's object-lifecycle messages, and the
    /// presents, off the control thread ([`lanes`]).
    lanes: Arc<Lanes>,
    /// The command queues' own rings and service threads, by queue id and by ring id.
    queues: Mutex<Queues>,
    /// The queues' doorbells the host routes now ([`Host::route_doorbell`]), at most
    /// [`MAX_DOORBELL_ROUTES`].
    routes: AtomicU32,
    /// The last route's number: each route takes the next.
    last_route: AtomicU64,
    /// The context each doorbell page is bound to ([`RGFX_REG_DOORBELL_PAGE_BIND`]), 0 for none:
    /// [`RGFX_DOORBELL_PAGES`] of them, all 0 after a reset.
    pages: Box<[AtomicU32]>,
    /// How many doorbell page writes were dropped ([`Shared::page_doorbell`]): of an unbound page,
    /// at another offset than a page's first byte, or of a ring not the page's context's.
    pub(crate) pages_dropped: AtomicU64,
    /// Whether the guest bound a doorbell page yet: its first bind is logged, a diagnostic that
    /// says the guest's processes ring at their pages.
    pages_bound: AtomicBool,
    /// A weak handle to this shared state, set at the device's make: a queue's service thread and
    /// its completion poster hold it, so neither keeps the device alive.
    weak_self: OnceLock<Weak<Shared>>,
    /// How many completion records were handed over to the queues' threads to post
    /// ([`CompletionPoster::post_unwaiting`]).
    handed_over: AtomicU64,
    /// When the last line of `handed_over` was written, on the host's monotonic clock
    /// ([`Shared::tell_queue_ring`]).
    handed_logged_ns: AtomicU64,
    /// The longest a record handed over waited for a thread to take it to post, in nanoseconds,
    /// since that line ([`Shared::tell_queue_ring`]).
    handed_wait_ns: AtomicU64,
    /// The command buffers' guest times since the last line of them ([`guest_times`]), kept
    /// while that line's target logs.
    guest_times: Mutex<guest_times::Window>,
    /// Where the tests stop the control thread once it has found no reset came since it took a
    /// message it carried out or handed on with no ring held, before it moves `control_done` past
    /// it: called with the count it moves to.
    #[cfg(test)]
    before_count: Mutex<Option<Stop>>,
    /// Where the tests stop a thread that posts a queue's records handed over once one found no
    /// room, before it puts the record back: called with the queue's id.
    #[cfg(test)]
    before_put_back: Mutex<Option<Stop>>,
    /// How long a quiesce waits for the device's work under way: [`QUIESCE_WITHIN`], but where a
    /// test sets another ([`Device::set_quiesce_within`]).
    #[cfg(test)]
    quiesce_within: Mutex<Duration>,
}

/// What [`Shared::before_count`] and [`Shared::before_put_back`] hold.
#[cfg(test)]
type Stop = Arc<dyn Fn(u64) + Send + Sync>;

/// The command queues' per-queue rings, keyed both by the queue's guest-picked id (for a destroy)
/// and by its ring id — the submission ring's region offset, the `DOORBELL` value (for a wake).
#[derive(Default)]
struct Queues {
    /// By the queue's guest-picked `obj_id`.
    by_obj: HashMap<u64, Arc<QueueShared>>,
    /// By the queue's ring id (its submission ring's region offset).
    by_ring: HashMap<u64, Arc<QueueShared>>,
    /// Every queue whose service thread has not yet handed its `OBJECT_DESTROY`, ended ones
    /// among them: a `CONTEXT_CLOSE` marks those of its context ([`QueueShared::context_closed`]).
    serving: Vec<Arc<QueueShared>>,
}

impl Queues {
    /// Forgets `queue` and ends its service.
    fn remove(&mut self, queue: &Arc<QueueShared>) {
        if self
            .by_obj
            .get(&queue.obj_id)
            .is_some_and(|q| Arc::ptr_eq(q, queue))
        {
            self.by_obj.remove(&queue.obj_id);
        }
        if self
            .by_ring
            .get(&queue.ring_id)
            .is_some_and(|q| Arc::ptr_eq(q, queue))
        {
            self.by_ring.remove(&queue.ring_id);
        }
        queue.end();
    }
}

/// How long a crossing holds the pointer's positions back from the guest's pointing device
/// ([`Shared::pointer_at`]), in nanoseconds: until the guest's cursor shows on the pointer's
/// display, or this long after the `POINTER_OVER` that moves it there, should the guest not show
/// it (a hidden cursor) or be slow to; a cursor hidden where the guest shows it nowhere (a
/// recording's or a share's) until the `POINTER_OVER` is posted ([`Pointer::crossed_hidden`]).
/// A position handed on before the cursor shows there lands at
/// its mirror on the display the cursor is on, and the arm64e kext's crossing takes up to four
/// posts 250 ms apart (its `kRgfxCrossingPosts` and `kRgfxLandingWaitNs`): an arm64 guest under
/// TCG had not shown the cursor on display 1 100 ms after the `POINTER_OVER` while the pointer
/// went on over display 1's window, and the positions handed on then put the cursor at their
/// mirror on display 0, where it stayed (macOS 26.6.2 at two displays, lane a64ptr, potluck job
/// 37089).
const CROSSING_HOLD_NS: u64 = 1_000_000_000;

/// How long after a `POINTER_OVER` the guest's cursor hidden on every display, while the guest has
/// yet to show it on the pointer's display, is taken for the cursor going there
/// ([`Shared::cursor_hidden_for`]), in nanoseconds: the guest hides it on the display it leaves
/// before it shows it on the next. An arm64 guest under TCG showed it there up to 491 ms after
/// the `POINTER_OVER`, and its crossing gives up after four posts 250 ms apart (the arm64e kext's
/// `kRgfxCrossingPosts` and `kRgfxLandingWaitNs`); counted as a game's hide, that hide passed
/// the window's 50 ms in captured drags across displays of arm64 14 and 15.6.1 under TCG, and
/// the drag drove the guest's mouse, which the guest accelerates, instead of going on (lane
/// a64ptr, potluck jobs 36283, 36434 and 36435).
const CROSSING_HIDE_NS: u64 = 1_000_000_000;

/// How often, at most, the device sends `POINTER_LOOK` in one hide ([`Shared::look_at_hidden`]),
/// in nanoseconds: the guest looks for 150 ms after each, so a tablet that keeps moving keeps it
/// looking.
const LOOK_EVERY_NS: u64 = 50_000_000;

/// What the hidden cursor of a guest that reports its places ([`RGFX_CMD_HIDDEN_PLACES`]) did in
/// one hide ([`Shared::cursor_hidden_for`]). macOS hides the hardware cursor for as long as the
/// guest's screen is recorded and draws the cursor into the picture itself, and then leaves the
/// hidden cursor's place in the framebuffer's shared cursor state where it was, whatever moves
/// the cursor; while a game hides it, the tablet's positions move that place. Measured on x86-64
/// macOS 26.7.2 (lane sharecur): a game's hidden cursor, disassociated from the mouse, associated,
/// warped and on a captured display, moved under the tablet (potluck jobs 78716 and
/// 78811); a system recording's stayed where the recording hid it while the tablet and
/// the guest's mouse moved the cursor (job 78811). So a hide is a game's once the guest
/// reports its hidden cursor at a new place: a `MOVE_CURSOR` of a cursor hidden already, which
/// the guest sends where it reads one after a `POINTER_LOOK`.
#[derive(Clone, Copy, Debug, Default)]
struct HiddenPlace {
    /// The guest reported its hidden cursor at a new place in this hide.
    followed: bool,
    /// When this hide's last `POINTER_LOOK` went, on the device's clock.
    looked_at: Option<u64>,
}

/// The most `POINTER_MOTION`s owed at once ([`Pointer::motion`]): each press or release makes
/// one, and motion joins the last. A guest that takes none for that long has the last take the
/// next buttons too, so that what it is sent once it takes them again ends where the host's
/// buttons are.
///
/// More than the presses and releases of a person who clicks as fast as they can for the 5 s a
/// window keeps the pointer of a guest that takes nothing.
const MOTION_OWED_MAX: usize = 512;

/// The most owed at which notches and distances still wait apart ([`keeps_order`]). The rest of
/// [`MOTION_OWED_MAX`] is for presses and releases, which a person scrolling and moving at once
/// would else push out: a click lost costs more than a notch told late.
const MOTION_OWED_APART: usize = MOTION_OWED_MAX / 2;

/// Whether motion of `by` counts and `wheel` notches, the buttons as they were, joins the owed
/// `last` with nothing told out of order: neither notches after a distance nor a distance after
/// notches, as an event does both at once and a game takes the notches where the pointer is.
fn keeps_order(last: &RgfxPointerMotion, by: (i32, i32), wheel: i32) -> bool {
    (wheel == 0 || (last.dx, last.dy) == (0, 0)) && (last.wheel == 0 || by == (0, 0))
}

/// The most events of the host's pointer posted and not taken by the guest
/// ([`Shared::post_from_pointer`]): 32 `POINTER_MOTION`s are 1 KiB of the 32 KiB control completion
/// ring, and 32 ms of a mouse that reports 1,000 times a second. Past them, what the pointer does
/// is owed and joined as while the ring has no room, so a guest that takes nothing for a while
/// keeps its ring's room for its answers and `VBLANK`s, however long and fast the mouse moves.
const POINTER_POSTED_MAX: usize = 32;

/// How long after a `POINTER_MOTION` a guest whose CPU is emulated ([`Host::guest_cpu_emulated`])
/// is sent no further one for motion alone, in nanoseconds: what moves meanwhile is held and
/// joined, 250 moves a second in place of a mouse's 1,000. macOS works through each move in several
/// processes, which takes such a guest much CPU time (docs/graphics-kext/design.md, "A pointer for
/// games").
const MOTION_HOLD_NS: u64 = 4_000_000;

/// The most of the time between two answers counted as time the guest answered ([`Settle`]), in
/// nanoseconds: over a refresh at 60 Hz, which looks where the pointer stands still, and far
/// under the settle a window asks for, so a guest that stood still for any length and answers
/// again has still to answer for most of the settle.
const ANSWER_COUNTS_NS: u64 = 20_000_000;

/// The time a window's lock of the pointer waits for ([`PointerLink::settle`]): not how long the
/// guest's cursor has been hidden, but for how much of it the guest could have shown it. A guest
/// that stands still, as one under emulation or on a loaded host does, hides its cursor for
/// longer than it means to. The device asks the guest again and again, one ask at a time, each an
/// event it only has to take ([`submit_room`]), and counts the time from each ask to the look that
/// finds it taken, [`ANSWER_COUNTS_NS`] of it at most.
#[derive(Clone, Copy, Debug, Default)]
struct Settle {
    /// The time the guest is to have answered, in nanoseconds.
    wanted: u64,
    /// The time it has.
    answered: u64,
    /// The ask not seen taken yet: the ring's count through it, and when it went, on the
    /// device's clock.
    asked: Option<(u64, u64)>,
}

impl Settle {
    /// Looks at the guest's count, `taken`, at `now`: whether another ask is to go.
    fn look(&mut self, taken: u64, now: u64) -> bool {
        if let Some((through, at)) = self.asked {
            if !reached(taken, through) {
                return false;
            }
            self.asked = None;
            let time = now.saturating_sub(at).min(ANSWER_COUNTS_NS);
            self.answered = self.answered.saturating_add(time);
        }
        !self.is_done()
    }

    /// Whether the guest has answered for as long as it was to.
    fn is_done(&self) -> bool {
        self.answered >= self.wanted
    }
}

/// What `POINTER_OVER` follows ([`Shared::pointer_at`]): the display the guest's cursor last
/// showed on, what the guest was told, the displays' places in the guest's desktop, and where a
/// drag's pointer that went past its window's edge is ([`Away`]), each of one reset count. A
/// reset makes it new: the cursor on display 0, the guest told nothing, no display placed.
#[derive(Default)]
struct Pointer {
    /// The reset count it is of.
    epoch: u64,
    /// What a thread that read the reset count before the last reset finds and writes
    /// ([`Self::at`]): nothing reads it again.
    past: Option<Box<Pointer>>,
    /// The display of the guest's last `MOVE_CURSOR` that showed its cursor, or of the
    /// `POINTER_OVER` posted since that took its cursor hidden there ([`Pointer::crossed_hidden`]).
    cursor: u32,
    /// The (pointer's display, cursor's display) the guest was last told the pointer is over the
    /// first while its cursor is on the second, until the cursor shows on the pointer's display,
    /// the pointer is over the cursor's display again, or the crossing of a cursor shown nowhere
    /// is posted ([`Pointer::crossed_hidden`]).
    told: Option<(u32, u32)>,
    /// When it was told, on the device's clock: the pointer's positions over that display are
    /// held back while it is told, for [`CROSSING_HOLD_NS`] at most.
    told_at: u64,
    /// That `POINTER_OVER`, until it is posted: one that found the ring held by another thread,
    /// full, or behind answers handed over goes at the next refresh of any display.
    owed: Option<RgfxPointerOver>,
    /// The buttons of the last position handed on to the guest's pointing device: a position
    /// whose buttons differ is never held back.
    buttons: u32,
    /// Each display's rectangle in the guest's desktop, as its last `DISPLAY_BOUNDS` gave it.
    bounds: [Option<Bounds>; RGFX_DISPLAYS_MAX as usize],
    /// A drag's pointer gone past its window's edge, while it is.
    away: Option<Away>,
    /// Each display's cursor as the guest's last `MOVE_CURSOR` of it left it: shown, hidden, or
    /// `None` before the guest moved it ([`Shared::cursor_hidden_for`]).
    shown: [Option<bool>; RGFX_DISPLAYS_MAX as usize],
    /// Each display's cursor image, its size and hot spot, as its last `SET_CURSOR` gave them.
    shapes: [Option<CursorShape>; RGFX_DISPLAYS_MAX as usize],
    /// Each display whose last `MOVE_CURSOR` that showed its cursor showed only the part of the
    /// image over its edge ([`CursorShape::over_edge`]).
    over_edge: [bool; RGFX_DISPLAYS_MAX as usize],
    /// Since when, on the device's clock, the guest has hidden its cursor on every display it
    /// sees, while it has.
    hidden_since: Option<u64>,
    /// Each display's cursor's place as the guest's last `MOVE_CURSOR` of it put it.
    places: [Option<(i32, i32)>; RGFX_DISPLAYS_MAX as usize],
    /// Whether the guest reports where its hidden cursor goes, as its last `HIDDEN_PLACES` said.
    hidden_places: bool,
    /// What its hidden cursor did in this hide, where it reports that.
    place: HiddenPlace,
    /// The `POINTER_MOTION`s not posted yet, oldest first: one that found the ring held by
    /// another thread, full, or behind answers handed over goes at the next motion or the next
    /// refresh of any display ([`Shared::pointer_motion`]).
    motion: VecDeque<RgfxPointerMotion>,
    /// When the last `POINTER_MOTION` was posted, on the device's clock, and its buttons.
    motion_sent: Option<(u64, u32)>,
    /// Whether what is owed of the motion waits for [`MOTION_HOLD_NS`] alone, not for the ring
    /// ([`Pointer::holds_motion`]).
    motion_held: bool,
    /// The control completion ring's count through each event of the pointer's posted and not seen
    /// taken, oldest first, about [`POINTER_POSTED_MAX`] at most.
    posted: VecDeque<u64>,
    /// The guest's count of that ring at the last `POINTER_MOTION` made, and since when, on the
    /// device's clock, it has stood there while there was one to take ([`Shared::unanswered_for`]).
    stood: Option<(u64, u64)>,
    /// What a window's lock of the pointer waits for in this hide, where it asked
    /// ([`Shared::settle`]).
    settle: Option<Settle>,
    /// The guest's devices that scroll, as its last `SCROLL_DEVICES` named them
    /// (`RGFX_SCROLL_DEVICE_*`).
    scroll_devices: u32,
    /// The scrolling not posted yet, oldest first, posted after the owed motion as it is
    /// ([`Shared::scroll`]).
    scroll: VecDeque<ScrollStep>,
    /// Where the fingers on the guest's trackpad were, not posted yet, oldest first, posted after
    /// the owed scrolling as it is ([`Shared::touches`]).
    touches: VecDeque<RgfxTouches>,
    /// Until when what was scrolled last may still glide or coast in the guest, on the device's
    /// clock: none once its end is sent ([`Shared::end_glide`]).
    glides_until: Option<u64>,
    /// A precise device's distance, up and right in 1/256 point, not yet a notch, for a guest
    /// with no precise device ([`FINE_PER_NOTCH`]).
    fine_left: (i64, i64),
}

/// One step of the host's scrolling ([`PointerLink::scroll`]), each distance up, then right.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrollStep {
    /// The wheel's notches.
    pub notches: (i32, i32),
    /// A precise device's (a trackpad's) distance, in 1/256 point.
    pub fine: (i32, i32),
    /// Whether the host's notches are lines it accelerated itself, as a Mac's are: a guest whose
    /// tablet takes distances ([`RGFX_SCROLL_DEVICE_NOTCHES`]) scrolls them there, once.
    pub accelerated: bool,
    /// Whether the notches glide in a guest that glides them; else they turn its wheel whole.
    pub glide: bool,
    /// Whether what the guest still glides ends before it.
    pub end: bool,
    /// Whether the guest coasts on from it: `fine` is then the speed the gesture ended at, in
    /// 1/256 point a second, and no distance.
    pub coast: bool,
    /// The gesture's phase, `RGFX_SCROLL_PHASE_*`.
    pub phase: u32,
    /// The momentum's phase, `RGFX_SCROLL_PHASE_*`.
    pub momentum: u32,
}

impl ScrollStep {
    /// Whether it scrolls nothing and says nothing.
    fn is_empty(&self) -> bool {
        self.scrolls_nothing() && !self.end && !self.changes_phase()
    }

    /// Whether it scrolls no distance.
    fn scrolls_nothing(&self) -> bool {
        self.notches == (0, 0) && (self.coast || self.fine == (0, 0))
    }

    /// Whether a gesture or its momentum begins or ends with it.
    fn changes_phase(&self) -> bool {
        [self.phase, self.momentum]
            .iter()
            .any(|p| ![RGFX_SCROLL_PHASE_NONE, RGFX_SCROLL_PHASE_CHANGED].contains(p))
    }

    /// Joins `next`'s scrolling to this step's, where the two are alike and in the middle of a
    /// gesture or in none, so that no beginning, end or whole notch is lost. Whether it did.
    fn join(&mut self, next: &ScrollStep) -> bool {
        let alike = (self.glide, self.phase, self.momentum, self.coast)
            == (next.glide, next.phase, next.momentum, next.coast);
        if !alike || next.end || next.changes_phase() {
            return false;
        }
        self.add(next);
        true
    }

    /// Adds `next`'s distances, saturating.
    fn add(&mut self, next: &ScrollStep) {
        for (to, by) in [
            (&mut self.notches.0, next.notches.0),
            (&mut self.notches.1, next.notches.1),
            (&mut self.fine.0, next.fine.0),
            (&mut self.fine.1, next.fine.1),
        ] {
            *to = to.saturating_add(by);
        }
    }
}

/// `step` as a [`RgfxScrollStep`].
fn scroll_step_event(step: &ScrollStep) -> RgfxScrollStep {
    RgfxScrollStep {
        header: event_header(RGFX_EVT_SCROLL_STEP),
        notches_up: step.notches.0,
        notches_right: step.notches.1,
        fine_up: step.fine.0,
        fine_right: step.fine.1,
        flags: if step.glide {
            RGFX_SCROLL_STEP_GLIDE
        } else {
            0
        } | if step.end { RGFX_SCROLL_STEP_END } else { 0 }
            | if step.coast {
                RGFX_SCROLL_STEP_COAST
            } else {
                0
            },
        phase: step.phase,
        momentum: step.momentum,
        reserved_2c: 0,
    }
}

/// `step`'s distances as a [`RgfxScroll`], for a guest that glides none.
fn scroll_event(step: &ScrollStep) -> RgfxScroll {
    RgfxScroll {
        header: event_header(RGFX_EVT_SCROLL),
        notches_up: step.notches.0,
        notches_right: step.notches.1,
        fine_up: step.fine.0,
        fine_right: step.fine.1,
    }
}

/// A finger of a gesture on the host's touchpad ([`PointerLink::touches`]), on the trackpad the
/// guest has: its place right of the middle and above it, in 1/100 mm, within
/// [`RGFX_TOUCH_HALF_WIDTH`] and [`RGFX_TOUCH_HALF_HEIGHT`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Touch {
    /// Which finger it is, from its touch to its lift.
    pub finger: u32,
    /// Its place right of the middle.
    pub x: i32,
    /// Its place above the middle.
    pub y: i32,
}

/// `fingers`, at `time_us`, as a [`RgfxTouches`]: the first [`RGFX_TOUCHES_MAX`] of them.
fn touches_event(fingers: &[Touch], time_us: u32) -> RgfxTouches {
    let mut event = RgfxTouches {
        header: event_header(RGFX_EVT_TOUCHES),
        count: fingers.len().min(RGFX_TOUCHES_MAX as usize) as u32,
        time_us,
        ..RgfxTouches::default()
    };
    for (to, from) in event.fingers.iter_mut().zip(fingers) {
        *to = RgfxTouch {
            finger: from.finger,
            x: from.x.clamp(-RGFX_TOUCH_HALF_WIDTH, RGFX_TOUCH_HALF_WIDTH),
            y: from
                .y
                .clamp(-RGFX_TOUCH_HALF_HEIGHT, RGFX_TOUCH_HALF_HEIGHT),
        };
    }
    event
}

/// Whether `a` and `b` have the same fingers.
fn same_fingers(a: &RgfxTouches, b: &RgfxTouches) -> bool {
    a.fingers.map(|f| f.finger) == b.fingers.map(|f| f.finger) && a.count == b.count
}

/// How many `TOUCHES` wait for room before a later one of the same fingers takes the last's place:
/// what the guest reads a finger's speed from.
const TOUCHES_KEPT: usize = 8;

/// The guest's devices that glide a wheel's notches, and are sent `SCROLL_STEP`.
const GLIDING_DEVICES: u32 = RGFX_SCROLL_DEVICE_GLIDE | RGFX_SCROLL_DEVICE_NOTCHES;

/// How long after a notch that glides a key or a button still ends its glide
/// ([`PointerLink::end_glide`]): past the longest a guest glides one.
const GLIDE_NS: u64 = 500_000_000;

/// The same after a gesture's end the guest coasts on from: past the longest it coasts.
const COAST_NS: u64 = 5_000_000_000;

/// The distance, in 1/256 point, of a notch counted in a precise device's scrolling for a guest
/// with no precise device of its own: 10 points, a line of a host that reports lines (SDL's), so
/// a touchpad there turns the guest's wheel a notch a line, as SDL counts the tablet's.
pub const FINE_PER_NOTCH: i64 = 10 * 256;

/// The notches in `left` and `fine` on, the rest left in `left`: counted afresh where `fine` goes
/// the other way, each notch toward zero.
fn count_notches(left: &mut i64, fine: i32) -> i32 {
    let fine = i64::from(fine);
    if *left * fine < 0 {
        *left = 0;
    }
    *left += fine;
    let notches = *left / FINE_PER_NOTCH;
    *left -= notches * FINE_PER_NOTCH;
    notches as i32
}

/// A display's cursor image as `SET_CURSOR` gave it: its size and its hot spot, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CursorShape {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) hot_spot: (u32, u32),
}

impl CursorShape {
    /// The shape of `image`.
    pub(crate) fn of(image: &CursorImage) -> CursorShape {
        CursorShape {
            width: image.width,
            height: image.height,
            hot_spot: image.hot_spot,
        }
    }

    /// Whether this image with its hot spot at pixel (`x`, `y`) of a scanout of `pixels` is the
    /// part of the cursor over the scanout's edge from the display beside it, not its hot spot:
    /// the hot spot on the image's first column (or row) at the scanout's first, or on its last
    /// at the scanout's last. An arm64 guest's WindowServer gives each display a cursor near
    /// their edge the part of the image on it, and the display not holding the hot spot one whose
    /// hot spot is held to the image's column at that edge (measured on arm64 macOS 27.0.1, the
    /// 28 x 40 arrow, hot spot 5,5, at 1915 of display 0, 1920 wide: display 1 showed its last 18
    /// columns at pixel 0, hot spot 0,5, 17 ms after display 0's; lane a64ptr, potluck job
    /// 35746). A hot spot exactly at the edge shows the same on both displays.
    pub(crate) fn over_edge(&self, at: (i32, i32), pixels: (u32, u32)) -> bool {
        let held = |at: i32, hot: u32, extent: u32, pixels: u32| {
            (hot == 0 && at == 0)
                || (hot + 1 == extent && pixels > 0 && i64::from(at) == i64::from(pixels) - 1)
        };
        held(at.0, self.hot_spot.0, self.width, pixels.0)
            || held(at.1, self.hot_spot.1, self.height, pixels.1)
    }
}

/// A window's pointer, in a drag, gone past the image's edge onto the guest's desktop
/// ([`PointerLink::leave`]): where it is, and how its moves are scaled.
#[derive(Clone, Copy, Debug)]
struct Away {
    /// The desktop's points a pixel of the window's mode spans, across and down: the window's
    /// moves, in those pixels, move the pointer that far, wherever it is.
    per_pixel: (f64, f64),
    /// The pointer's point in the desktop.
    at: (f64, f64),
    /// The display it is on.
    on: u32,
}

/// Where a drag's pointer is on the guest's desktop ([`PointerLink::away_moved`]): a
/// display, and the pixel of its scanout, which is `width` by `height`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spot {
    /// The display's id.
    pub display: u32,
    /// The pixel's column.
    pub x: u16,
    /// The pixel's row.
    pub y: u16,
    /// The scanout's width.
    pub width: u16,
    /// The scanout's height.
    pub height: u16,
}

impl Pointer {
    /// How many events of the pointer's are posted and not taken, the guest's count at `taken`.
    fn untaken(&mut self, taken: u64) -> usize {
        while self.posted.front().is_some_and(|&at| reached(taken, at)) {
            self.posted.pop_front();
        }
        self.posted.len()
    }

    /// The state of reset count `epoch`: made new where it is of an earlier one. A thread whose
    /// `epoch` is from before a reset, read before it and asked with after it, gets one of its own
    /// with nothing in it ([`Self::past`]), so what the guest that started again has named stays.
    fn at(&mut self, epoch: u64) -> &mut Pointer {
        if epoch < self.epoch {
            return self.past.insert(Box::new(Pointer {
                epoch,
                ..Pointer::default()
            }));
        }
        if self.epoch != epoch {
            *self = Pointer {
                epoch,
                ..Pointer::default()
            };
        }
        self
    }

    /// What a snapshot keeps of it, of a device of `displays` displays: what the guest told the
    /// device, which it tells once. A crossing or a drag under way, the events not posted yet and
    /// what still glides are of the windows the save ends, and the cursor's images are the
    /// displays' (`DisplaySnapshot::cursor_image`). The buttons down on the guest's own mouse are
    /// kept for the load to let go of. A field added here is kept or let go of by
    /// name.
    fn saved(&self, displays: usize) -> PointerSnapshot {
        let Pointer {
            epoch: _,
            past: _,
            cursor,
            told: _,
            told_at: _,
            owed: _,
            buttons: _,
            bounds,
            away: _,
            shown,
            shapes: _,
            over_edge,
            // Counted from the load, where the displays' cursors are hidden.
            hidden_since: _,
            places,
            hidden_places,
            place:
                HiddenPlace {
                    followed,
                    looked_at: _,
                },
            motion: _,
            motion_sent,
            motion_held: _,
            posted: _,
            stood: _,
            settle: _,
            scroll_devices,
            scroll: _,
            touches: _,
            glides_until: _,
            fine_left: _,
        } = self;
        PointerSnapshot {
            scroll_devices: *scroll_devices,
            hidden_places: *hidden_places,
            followed: *followed,
            cursor: *cursor,
            buttons: motion_sent.map_or(0, |(_, buttons)| buttons),
            displays: (0..displays.min(bounds.len()))
                .map(|i| DisplayPointerSnapshot {
                    bounds: bounds[i].map(|bounds| bounds.edges()),
                    moved: shown[i].zip(places[i]).map(|(shown, (x, y))| (x, y, shown)),
                    over_edge: over_edge[i],
                })
                .collect(),
        }
    }

    /// The state of reset count `epoch` that `snap` keeps ([`Self::saved`]), loaded at `now` on
    /// the device's clock into a device whose guest sees `seen` displays. A cursor the guest hides
    /// on every one of them is hidden from now.
    fn loaded(epoch: u64, snap: &DeviceSnapshot, seen: usize, now: u64) -> Pointer {
        let saved = &snap.pointer;
        let mut pointer = Pointer {
            epoch,
            cursor: saved.cursor,
            hidden_places: saved.hidden_places,
            place: HiddenPlace {
                followed: saved.followed,
                looked_at: None,
            },
            scroll_devices: saved.scroll_devices,
            ..Pointer::default()
        };
        let count = pointer.bounds.len();
        for (i, display) in saved.displays.iter().enumerate().take(count) {
            pointer.bounds[i] = display.bounds.and_then(|[min_x, min_y, max_x, max_y]| {
                Bounds::of(&RgfxDisplayBounds {
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                    ..Default::default()
                })
            });
            pointer.shown[i] = display.moved.map(|(_, _, shown)| shown);
            pointer.places[i] = display.moved.map(|(x, y, _)| (x, y));
            pointer.over_edge[i] = display.over_edge;
        }
        for (shape, display) in pointer.shapes.iter_mut().zip(&snap.displays) {
            *shape = display.cursor_image.as_ref().map(CursorShape::of);
        }
        let shown = &pointer.shown[..seen.min(count)];
        if !shown.contains(&Some(true)) && shown.contains(&Some(false)) {
            pointer.hidden_since = Some(now);
        }
        // No button of the host's is down in the window the guest comes back in.
        if saved.buttons != 0 {
            pointer.motion.push_back(motion_event(0, 0, 0, 0));
        }
        pointer
    }

    /// Forgets the distances of the motion and the scrolling owed, which waited out the device's
    /// quiesce: a guest that goes on is not to jump by them. The buttons as they were left stay
    /// owed, and so do the beginnings and ends of gestures and the end of a glide, so nothing is
    /// left held or begun in the guest.
    fn forget_owed_distances(&mut self) {
        self.motion.drain(..self.motion.len().saturating_sub(1));
        for motion in &mut self.motion {
            (motion.dx, motion.dy, motion.wheel) = (0, 0, 0);
        }
        self.scroll.retain_mut(|step| {
            *step = ScrollStep {
                end: step.end,
                phase: step.phase,
                momentum: step.momentum,
                ..ScrollStep::default()
            };
            !step.is_empty()
        });
        // Each says where every finger is, so the last is all there is to know.
        self.touches.drain(..self.touches.len().saturating_sub(1));
    }

    /// Whether the motion owed at `now` is held for more to join it: it is motion alone, with the
    /// buttons the guest knows, nothing of it waits for the ring, and the guest was sent the last
    /// under [`MOTION_HOLD_NS`] ago. `first` where nothing was owed before it.
    fn holds_motion(&self, first: bool, now: u64) -> bool {
        let (Some(motion), Some((at, buttons))) = (self.motion.front(), self.motion_sent) else {
            return false;
        };
        (first || self.motion_held)
            && self.motion.len() == 1
            && motion.wheel == 0
            && motion.buttons == buttons
            && now.saturating_sub(at) < MOTION_HOLD_NS
    }

    /// Forgets the distances of the motion owed, for a window that let the pointer go: they were
    /// the guest's mouse's, and the pointer is where the tablet puts it now. Each press and
    /// release owed stays, in its order; the first owed may be one.
    fn forget_owed_motion(&mut self) {
        let mut buttons = None;
        self.motion.retain_mut(|motion| {
            (motion.dx, motion.dy, motion.wheel) = (0, 0, 0);
            buttons.replace(motion.buttons) != Some(motion.buttons)
        });
    }

    /// The `POINTER_OVER` told of display `display` is posted: where the guest reports where its
    /// hidden cursor goes and hides it on every display, in a hide that is no game's, it is the
    /// crossing carried out, the cursor on `display` and the pointer's positions over it going
    /// on. Whether it was taken so.
    ///
    /// macOS hides the cursor on every display for as long as it records or shares the screen,
    /// and shows it on none: no `MOVE_CURSOR` shows it on the display the `POINTER_OVER` took it
    /// to, nor does the guest report where it went, as WindowServer leaves the hidden cursor's
    /// place put through a recording ([`HiddenPlace`]). Kept on the display it last showed on,
    /// the cursor left the crossing back onto that display untold, and the tablet scaled the
    /// pointer over the display the cursor had gone to; and each crossing held the positions for
    /// the whole [`CROSSING_HOLD_NS`]. The x86-64 kext, the guest that reports hidden places,
    /// carries out a `POINTER_OVER` with one post of IOHIDSystem's, and the tablet's next
    /// position follows the host's next pointer event, so a position reaching WindowServer before
    /// that post lands at its mirror on the display the cursor left until the post moves it
    /// (inferred, not seen). A game's hide, whose hidden cursor the guest reported following the
    /// tablet, and a guest that reports no hidden places (the arm64e kext, whose crossing takes
    /// up to four posts) keep the crossing until the cursor shows.
    fn crossed_hidden(&mut self, display: u32) -> bool {
        let hidden_away = self.hidden_places && self.hidden_since.is_some() && !self.place.followed;
        if !hidden_away || !self.told.is_some_and(|(over, _)| over == display) {
            return false;
        }
        self.cursor = display;
        self.told = None;
        true
    }
}

/// A handle a display's screen wakes the display's refresh thread through, from any thread
/// ([`Screen::watch`]), where what the screen answers the device changed on its own: the thread
/// looks again at once, as it does at each refresh, so the guest is told of the change within a
/// refresh period, though the thread waits with no timer while it has nothing to refresh
/// ([`Shared::wait_idle`]). It holds the device weakly, so it keeps it alive no longer.
#[derive(Clone)]
pub struct ScreenWake {
    /// The device's shared state, weakly.
    shared: Weak<Shared>,
    /// The display.
    display: u32,
}

impl std::fmt::Debug for ScreenWake {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScreenWake")
            .field("display", &self.display)
            .finish_non_exhaustive()
    }
}

impl ScreenWake {
    /// What the screen answers the device ([`Screen::mode`], [`Screen::rates`],
    /// [`Screen::fixed_rate`], [`Screen::shape_step`], [`Screen::shows_scanout`]) may have
    /// changed: the display's refresh thread looks again. Waits only for the display's lock,
    /// which is held for no call of the host's or the screen's; does nothing once the device has
    /// ended.
    pub fn wake(&self) {
        if let Some(shared) = self.shared.upgrade()
            && let Some(display) = shared.displays.get(self.display as usize)
        {
            display.wake_idle();
        }
    }
}

/// A handle that tells the guest the host's battery, from any thread: what reads the battery holds
/// one. It holds the device weakly, so it keeps it alive no longer.
#[derive(Clone)]
pub struct BatteryLink {
    /// The device's shared state, weakly.
    shared: Weak<Shared>,
}

impl BatteryLink {
    /// [`Device::set_battery`], and whether the device still lives.
    pub fn set(&self, battery: Option<Battery>) -> bool {
        let shared = self.shared.upgrade();
        if let Some(shared) = &shared {
            shared.set_battery(battery);
        }
        shared.is_some()
    }
}

/// A handle that tells the guest where the host's pointer is, from any thread ([`Self::pointer_at`]):
/// a display's window holds one. It holds the device weakly, so it keeps it alive no longer.
#[derive(Clone)]
pub struct PointerLink {
    /// The device's shared state, weakly.
    shared: Weak<Shared>,
}

impl PointerLink {
    /// The host's pointer is at (`x`, `y`) in display `display`'s pixels of its mode, over the
    /// display (its window), with the `RGFX_POINTER_BUTTON_*` `buttons` held: where the guest took
    /// [`RGFX_FEATURE_POINTER_OVER`] and [`RGFX_FEATURE_MULTI_DISPLAY`] and its cursor shows on
    /// another display, the guest is sent `POINTER_OVER`, once for that display and the display
    /// the cursor is on, until the pointer is over the cursor's display again
    /// ([`RgfxPointerOver`]). Call it before the position goes to the guest's
    /// pointing device, so the guest moves its cursor onto the display first. Waits for no other
    /// thread: a `POINTER_OVER` that finds the ring held or full goes at the next refresh. Does
    /// nothing on a device of one display, for a guest that sees one or did not take
    /// `POINTER_OVER`, for a display it does not see, or once the device has ended.
    ///
    /// Whether the position goes on to the guest's pointing device now: not while the guest has
    /// yet to move its cursor onto the display, after the `POINTER_OVER` that has it do so, for up
    /// to a second, so that the guest never takes the position as one of the display its cursor is
    /// still on (where its tablet's place would land at the same spot of the other display), but
    /// for a position whose buttons differ from the last that went on. A cursor the guest hides
    /// on every display while it records or shares the screen shows nowhere: where the guest
    /// reports its hidden cursor's places, the crossing's own position is held and the next goes
    /// on once the `POINTER_OVER` is posted. True wherever nothing is told.
    pub fn pointer_at(&self, display: u32, x: i32, y: i32, buttons: u32) -> bool {
        self.shared
            .upgrade()
            .is_none_or(|shared| shared.pointer_at(display, x, y, buttons))
    }

    /// The host's pointer over display `display`'s window moved the guest's tablet: where the
    /// guest reports where its hidden cursor goes (`HIDDEN_PLACES`) and hides its cursor, in a
    /// hide that has yet to show its hidden cursor following the tablet, it is sent
    /// `POINTER_LOOK` ([`RgfxPointerLook`]), one at most every 50 ms, so that it reads where that
    /// cursor goes. Call it for each event of a window's pointer that goes on to the guest's
    /// tablet, on a device of any number of displays. Waits for no other thread, and does nothing
    /// once the device has ended.
    pub fn tablet_moved(&self, display: u32) {
        if let Some(shared) = self.shared.upgrade() {
            shared.look_at_hidden(display);
        }
    }

    /// Whether the guest's desktop puts another display past display `display`'s edge toward
    /// `outward` (each of across and down -1, 0 or 1; both for the corner), at the row or column
    /// of its pixel `at` of the window's `mode`: where the window's pointer, in a drag moving
    /// toward its image's edge there, goes on onto that display ([`Self::leave`]). False where the
    /// guest did not take [`RGFX_FEATURE_POINTER_OVER`] and [`RGFX_FEATURE_DISPLAY_BOUNDS`] or
    /// gave no rectangle of the displays, and on a device of one display.
    pub fn adjoins(
        &self,
        display: u32,
        at: (u16, u16),
        mode: (u16, u16),
        outward: (i8, i8),
    ) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.adjoins(display, at, mode, outward))
    }

    /// The pointer, in a drag, of display `display`'s window, at its pixel `at` of the window's
    /// `mode`, leaves the window for the guest's desktop, from that pixel: its moves go on there
    /// ([`Self::away_moved`]) until [`Self::come_back`]. False, and nothing done, where the
    /// desktop has no place for the display ([`Self::adjoins`]).
    pub fn leave(&self, display: u32, at: (u16, u16), mode: (u16, u16)) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.leave(display, at, mode))
    }

    /// The pointer gone onto the desktop moved by (`dx`, `dy`), in pixels of the mode of the
    /// window it left: it goes onto the display whose rectangle holds where it lands, or is held
    /// at the edge of the one it is on where no display does (`desktop::step`). Where it is now;
    /// `None` where it is not away, or the guest reset the device or gave no place for the
    /// display it is on, when the window takes it back.
    pub fn away_moved(&self, dx: f64, dy: f64) -> Option<Spot> {
        self.shared.upgrade()?.away_moved(dx, dy)
    }

    /// The pointer is its window's again: back over the window's display, or capture let go.
    pub fn come_back(&self) {
        if let Some(shared) = self.shared.upgrade() {
            shared.come_back();
        }
    }

    /// How long, in nanoseconds, the guest has hidden its cursor on every display it sees (its
    /// last `MOVE_CURSOR` of each that it moved said hidden), where it took
    /// [`RGFX_FEATURE_POINTER_MOTION`]: a window's pointer then drives the guest's
    /// relative pointing device ([`Self::motion`]), as a game that hides the cursor reads its
    /// motion. While a `POINTER_OVER` has yet to show the cursor on the pointer's display, it is
    /// counted from a second after that at the earliest: the guest hides it on the display it
    /// leaves before it shows it there. `None` where the cursor shows on a display,
    /// the guest has yet to move it since its start, did not take the feature or is not started,
    /// and once the device has ended.
    pub fn cursor_hidden_for(&self) -> Option<u64> {
        self.shared.upgrade()?.cursor_hidden_for()
    }

    /// The host's pointing device moved by (`dx`, `dy`) of its counts, turned its wheel `wheel`
    /// notches up, and holds the `RGFX_POINTER_BUTTON_*` `buttons` after it: where the guest took
    /// [`RGFX_FEATURE_POINTER_MOTION`], it is sent `POINTER_MOTION` ([`RgfxPointerMotion`]).
    /// Waits for no other thread: motion that finds the ring held or full, or
    /// [`POINTER_POSTED_MAX`] events of the pointer's not taken yet, joins the next of the same
    /// buttons, and goes with it, or at the next refresh. So does motion alone that comes within
    /// [`MOTION_HOLD_NS`] of the last sent, for a guest whose CPU is emulated
    /// ([`Host::guest_cpu_emulated`]). Whether the guest takes it: false,
    /// and nothing sent, where the guest did not take the feature or is not started, and once the
    /// device has ended.
    pub fn motion(&self, dx: i32, dy: i32, wheel: i32, buttons: u32) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.pointer_motion(dx, dy, wheel, buttons))
    }

    /// Counts, from now, the time the guest answers, until it has for `ns` nanoseconds
    /// ([`Self::settled`]) or shows its cursor: a window asks at a hide's first move, as a guest
    /// that stands still just then has yet to show the cursor that move is to show. Nothing where
    /// the guest does not hide its cursor.
    pub fn settle(&self, ns: u64) {
        if let Some(shared) = self.shared.upgrade() {
            shared.settle(ns);
        }
    }

    /// Whether the guest has answered for the time the last [`Self::settle`] of this hide asked
    /// for.
    pub fn settled(&self) -> bool {
        (self.shared.upgrade()).is_some_and(|shared| shared.settled())
    }

    /// How long, in nanoseconds, the guest has taken nothing off its ring while there was motion
    /// to take: 0 where it took something since the last [`Self::motion`].
    pub fn unanswered_for(&self) -> u64 {
        (self.shared.upgrade()).map_or(0, |shared| shared.unanswered_for())
    }

    /// The pointer drives the guest's mouse no longer: the distances of [`Self::motion`] the guest
    /// has not been sent are forgotten, so a guest that took nothing for a while does not move its
    /// cursor away from the pointer once it goes on. The presses and releases still go.
    pub fn end_motion(&self) {
        if let Some(shared) = self.shared.upgrade() {
            shared.end_motion();
        }
    }

    /// The host scrolled by `step`: where the guest's devices take scrolling (`SCROLL_DEVICES`),
    /// it is sent `SCROLL_STEP` ([`RgfxScrollStep`]) where it glides, else `SCROLL`
    /// ([`RgfxScroll`]), a precise device's distance as it is where the guest has a precise
    /// device, else as the notches in it, one per [`FINE_PER_NOTCH`]. Waits for no other thread,
    /// as [`Self::motion`]. Whether the guest takes it: false, and nothing sent, where its devices
    /// do not, it is not started, and once the device has ended; the host's own pointing device
    /// scrolls then.
    pub fn scroll(&self, step: ScrollStep) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.scroll(step))
    }

    /// The fingers of a gesture on the host's touchpad were at `fingers` at `time_us`, on a clock of
    /// the caller's in microseconds that may wrap, or 0 for now, or lifted where there are none: where the guest has a trackpad of its own (`SCROLL_DEVICES`), it is sent `TOUCHES`
    /// ([`RgfxTouches`]), and macOS makes of them what it makes of any trackpad's. One that finds
    /// the ring held or full goes at the next refresh, or a later one of the same fingers in its
    /// place. Waits for no other thread, as [`Self::motion`]. Whether the guest takes it: false,
    /// and nothing sent, where it has no trackpad, it is not started, and once the device has
    /// ended; the host's own scrolling goes on then.
    pub fn touches(&self, fingers: &[Touch], time_us: u32) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.touches(fingers, time_us))
    }

    /// The host has a touchpad whose gestures it can tell ([`Self::touches`]): a guest that can have
    /// a trackpad of its own makes it now, or as it next starts, so that it is there for the first
    /// gesture. Whether the device was there to be told.
    pub fn has_touchpad(&self) -> bool {
        self.shared
            .upgrade()
            .map(|shared| shared.has_touchpad())
            .is_some()
    }

    /// Whether the guest has a trackpad of its own ([`Self::touches`]) now.
    pub fn takes_touches(&self) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.takes_touches())
    }

    /// The person pressed a key or a button: what the guest still glides of a wheel's notches, or
    /// coasts of a gesture, ends (`SCROLL_STEP`'s `RGFX_SCROLL_STEP_END`), where either may still
    /// go on.
    pub fn end_glide(&self) {
        if let Some(shared) = self.shared.upgrade() {
            shared.end_glide();
        }
    }
}

/// One command queue's own rings, shared by its service thread and its completion poster.
pub(crate) struct QueueShared {
    /// The queue's guest-picked id.
    obj_id: u64,
    /// The context (the process) it belongs to: its id's bits from [`RGFX_CONTEXT_OBJ_ID_SHIFT`].
    context: u32,
    /// The `QUEUE_CREATE` that made it, which the host is handed first.
    create: RgfxQueueCreate,
    /// The `RGFX_QUEUE_*` flags its create asked for, all of them ones the host carries out
    /// ([`QUEUE_FLAGS`]): the host is handed them in the create's tail.
    flags: u32,
    /// The queue's `maxCommandBufferCount` its create carried ([`RGFX_QUEUE_COUNT`]), 1 or more;
    /// 0 where it carried none. The host is handed it in the create's tail.
    max_command_buffer_count: u32,
    /// The reset count its `QUEUE_CREATE` was taken at: a reset since ends it, and its posts are
    /// dropped.
    epoch: u64,
    /// The ring id: the submission ring's region offset, the `DOORBELL` value that wakes it.
    ring_id: u64,
    /// The completion ring's MSI-X vector.
    vector: u32,
    /// The submission ring, held while the service thread takes a message.
    submit: Mutex<Submit>,
    /// The highest `seqno` of a message taken off the submission ring, 0 before one is.
    taken_seqno: AtomicU64,
    /// The highest `seqno` of a command buffer (`COMMAND_BUFFER` or `COMMAND_BUFFER_IN_REGION`)
    /// taken off the submission ring, 0 before one is.
    taken_buffer_seqno: AtomicU64,
    /// Held by whoever takes the submission ring's messages or offers them to the host: the
    /// service thread, from its take of a message to its hand-over, or to the host's begin of a
    /// command buffer where the host lets it go there ([`QueueClaim`]), or a doorbell's thread,
    /// which tries it and offers the host messages only where it holds it. It holds the submission
    /// ring's count through the last message at its head the host gave its place on a doorbell's
    /// thread ([`Host::answer_command_buffer`]), until the service thread has taken that message.
    consuming: Mutex<Option<u64>>,
    /// The completion ring.
    complete: Mutex<Producer>,
    /// Where posts onto the completion ring wait for room.
    room: Room,
    /// Whether a post that waits for room found none on the completion ring, and no post onto
    /// it has gone in since: a full spell is told once, at its first such post
    /// ([`RingDegradation::QueueRingFull`]).
    full: AtomicBool,
    /// What the posts that hand records over noted of the ring's full spells and waits, for the
    /// service thread to tell.
    untold: Mutex<Untold>,
    /// The records a thread that may not wait for room on the completion ring handed over
    /// ([`CompletionPoster::post_unwaiting`]), for the service thread, or the next thread of the
    /// device's that posts onto the ring, to post in their order.
    handed: Mutex<Handed>,
    /// Whether `handed` holds a record or a thread is posting them: every post onto the
    /// completion ring then goes behind them ([`Shared::post_behind_handed`],
    /// [`Shared::post_queue_unwaiting`]).
    handing: AtomicBool,
    /// The service thread's own wake.
    wake: Wake,
    /// Its bell, which the service thread sleeps on beside `wake`, where the guest's driver took
    /// [`RGFX_FEATURE_DOORBELL_ASKS`] and the host has eventfds ([`wake::bell`]): the file the
    /// host makes readable for the ring's plain doorbell where it routes it.
    bell: Option<Doorbell>,
    /// The route of its plain doorbell the host took ([`Host::route_doorbell`]), 0 where none:
    /// the queue's end takes it and drops it ([`Shared::unroute`]).
    route: AtomicU64,
    /// Where that route is: `u32::MAX` for `DOORBELL`, else the doorbell page's index. Stored
    /// before `route`, whose SeqCst store and swap order it for the queue's ender.
    route_page: AtomicU32,
    /// Held by its service thread while it routes the queue's doorbell ([`Shared::route`]), which
    /// may wait for the host's lock: a lane that ends the queue takes it before it drops the
    /// route ([`Shared::unroute_routed`]), so the drop comes after a route under way, and before
    /// the lane's next job.
    routing: Mutex<()>,
    /// Set once its route was asked for and answered, taken or not ([`Shared::queue_service`]).
    route_asked: AtomicBool,
    /// Its plain doorbells the device's write took before that ([`Self::rung`]), told to the host
    /// then ([`Host::queue_routed`]): what the queue ran unrouted.
    bells_before_route: AtomicU64,
    /// Set when the queue is destroyed, or at a reset or the device's end.
    ending: AtomicBool,
    /// Whether its context's `CONTEXT_CLOSE` was carried out ([`Shared::close_context`]) before
    /// its service thread handed the host its `OBJECT_DESTROY`, which the thread hands holding
    /// this lock, and does not hand once it is set: the host dropped the queue with the context's
    /// objects then, and a destroy handed after the close could reach the host once the kext has
    /// given the context's number to another process, ending that process's queue of the same id.
    context_closed: Mutex<bool>,
    /// Its part of the timed trip ([`trip`]), a diagnostic.
    trip: trip::Queue,
}

/// What follows a record posted through [`CompletionPoster::post_unwaiting`]: run once, right
/// after the record is posted, or dropped (a reset since its work began, the queue's end or the
/// device's), on the thread that posted it.
pub type Then = Box<dyn FnOnce() + Send>;

/// A queue's records handed over to be posted onto its completion ring
/// ([`CompletionPoster::post_unwaiting`]).
#[derive(Default)]
struct Handed {
    /// The records, oldest first.
    records: VecDeque<HandedRecord>,
    /// Whether a thread is posting them now: a post onto the ring then joins them, and that
    /// thread posts it in its turn.
    posting: bool,
    /// Set as the queue's service thread ends, with every record left let go of: a record handed
    /// over after it would never be posted, so it is dropped where it is handed over, and what
    /// follows it run there ([`Shared::close_handed`]).
    closed: bool,
}

/// One record handed over ([`Handed`]).
struct HandedRecord {
    message: Vec<u8>,
    /// The reset count it was posted at.
    epoch: u64,
    /// When it was handed over, on the host's monotonic clock; 0 for a post that joined them.
    at: u64,
    /// What follows its post ([`Then`]).
    then: Option<Then>,
    /// When it began to wait for room, on the host's monotonic clock: a post of it found the ring
    /// with none, or it was handed over behind others in a full spell of the ring; 0 where
    /// neither.
    no_room_since: u64,
    /// For a command buffer's completion with the trip timed, when rt's handler entered
    /// ([`trip::Stage::Down`]); else 0.
    trip_from: u64,
}

/// A buffer's completion this thread posted, handed over or posted at `entered`, rt's handler of
/// it having entered at `from`: its post and its whole trip down, where the trip is timed
/// ([`trip::Stage::Post`], [`trip::Stage::Down`]).
fn trip_posted(entered: u64, from: u64) {
    let (written, end) = trip::posted();
    trip::time(trip::Stage::Post, written.saturating_sub(entered));
    trip::time(trip::Stage::Down, end.saturating_sub(from));
}

/// What a queue's posts noted of its full completion ring for its service thread to tell
/// ([`Shared::tell_queue_ring`]).
#[derive(Default)]
struct Untold {
    /// Full spells begun.
    spells: u32,
    /// Records handed over that found no room, posted since.
    waits: u32,
    /// The longest of their waits, in nanoseconds.
    longest_ns: u64,
}

impl QueueShared {
    /// The queue's command buffer of message `header` is begun, before anything of it is handed
    /// to the host: taken off the submission ring, or offered at a doorbell. On a queue created
    /// with [`RGFX_QUEUE_QUIET_SCHEDULED`], a want of its `CB_SCHEDULED` is then kept until the
    /// record is posted, and a want of a seqno no buffer begun holds raises at once (`ring`'s
    /// module doc, [`Producer::begun`]). A `COMMAND_BUFFER` too short to hold its `cb_obj_id` is
    /// not begun: no record can name it, so none would let it go. Takes the completion ring's
    /// lock.
    fn begun(&self, header: &RgfxMsgHeader) {
        let names_its_buffer = header.r#type != RGFX_CMD_COMMAND_BUFFER
            || header.size as usize >= size_of::<RgfxCommandBuffer>();
        if self.flags & RGFX_QUEUE_QUIET_SCHEDULED != 0 && names_its_buffer {
            self.complete.lock().begun(header.seqno);
        }
    }

    /// The queue's command buffer at submission `seqno`, begun, is refused with nothing posted:
    /// on a queue created with [`RGFX_QUEUE_QUIET_SCHEDULED`], it is forgotten
    /// ([`Producer::forget`]). Takes the completion ring's lock.
    fn forget(&self, seqno: u64) {
        if self.flags & RGFX_QUEUE_QUIET_SCHEDULED != 0 {
            self.complete.lock().forget(seqno);
        }
    }

    /// The `QUEUE_CREATE` the host is handed: the create as the guest sent it, with the tail of
    /// its flags where it has any, as the kext sends it.
    fn create_message(&self) -> Vec<u8> {
        let mut message = self.create.as_bytes().to_vec();
        if self.flags != 0 {
            let tail = RgfxQueueCreateFlags {
                flags: self.flags,
                max_command_buffer_count: self.max_command_buffer_count,
            };
            message.extend_from_slice(tail.as_bytes());
        }
        message
    }

    /// The queue's service is ending (a destroy, a reset, or the device's end).
    fn ended(&self) -> bool {
        self.ending.load(Ordering::Acquire)
    }

    /// Takes its `routing`, in the lock order the module doc states ([`Routing`]).
    fn take_routing(&self) -> Routing<'_> {
        Routing::take(&self.routing)
    }

    /// Ends the queue's service: its thread stops at its next wake, and a post waiting for room
    /// on its completion ring stops waiting.
    fn end(&self) {
        // SeqCst, as the route's store and swap are ([`Shared::route`]): either the queue's router
        // sees the end after it stored its route, or the ender sees the route.
        self.ending.store(true, Ordering::SeqCst);
        self.wake.wake();
        self.room.wake();
    }

    /// A message of `seqno` and `type` was taken off its submission ring.
    fn took(&self, seqno: u64, r#type: u32) {
        self.taken_seqno.fetch_max(seqno, Ordering::AcqRel);
        if is_command_buffer(r#type) {
            self.taken_buffer_seqno.fetch_max(seqno, Ordering::AcqRel);
        }
    }

    /// The highest `seqno` the guest has published on its submission ring: of a message the host
    /// took, or of one it has yet to take; `None` where the queue has ended. Waits for a take of
    /// the ring under way, which waits for nothing.
    fn published_seqno(&self, region: &Region) -> Option<u64> {
        let submit = self.submit.lock();
        if self.ended() {
            return None;
        }
        let waiting = submit.consumer.highest_published_seqno(region);
        Some(
            self.taken_seqno
                .load(Ordering::Acquire)
                .max(waiting.unwrap_or(0)),
        )
    }

    /// [`Self::published_seqno`], of a command buffer alone (`COMMAND_BUFFER` or
    /// `COMMAND_BUFFER_IN_REGION`): no command buffer of a greater seqno is on the ring, taken or
    /// not; 0 where none was published.
    fn published_buffer_seqno(&self, region: &Region) -> Option<u64> {
        let submit = self.submit.lock();
        if self.ended() {
            return None;
        }
        let waiting = (submit.consumer).highest_published_seqno_of(region, is_command_buffer);
        Some(
            self.taken_buffer_seqno
                .load(Ordering::Acquire)
                .max(waiting.unwrap_or(0)),
        )
    }

    /// Its doorbell was rung through the device's write, `plain` where the write asked for nothing
    /// at the doorbell: its service thread wakes, and so does a post waiting for room on its
    /// completion ring, as the guest may have taken completions before it rang. A plain write of a
    /// queue that has a bell before its route was asked for is counted
    /// ([`Self::bells_before_route`]).
    fn rung(&self, plain: bool) {
        if plain && self.bell.is_some() && !self.route_asked.load(Ordering::Acquire) {
            self.bells_before_route.fetch_add(1, Ordering::Relaxed);
        }
        if trip::on() {
            trip::count(trip::Count::MmioBells);
        }
        self.wake.wake();
        self.room.wake();
    }

    /// Waits out a take of the submission ring or a post onto the completion ring that was under
    /// way when the queue ended: each checks [`Self::ended`] with its ring held, so none starts
    /// after this, and the queue's rings are not touched again.
    fn fence(&self) {
        debug_assert!(self.ended());
        drop(self.submit.lock());
        drop(self.complete.lock());
    }
}

/// The host's end of the control submission ring.
struct Submit {
    /// The consumer.
    consumer: Consumer,
    /// The ring is broken: nothing is taken until a reset.
    broken: bool,
    /// Ring 0's messages, by whose each is, for the command buffers' waits ([`Backlog`]); empty
    /// on a queue's ring.
    backlog: Backlog,
    /// Ring 0's: the control thread sleeps with nothing in flight, every answer of what it took
    /// posted, from its look that found the ring empty to its wake (`control_thread`): a
    /// doorbell's thread may then take the ring's next message ([`Shared::download_on_doorbell`]).
    /// False on a queue's ring.
    asleep: bool,
}

/// Who takes a message off ring 0 ([`Shared::take_one`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Taker {
    /// The control thread: every message, in turn.
    Control,
    /// A queue's thread, its queue made at this reset count, waiting at the gate for ring 0's
    /// count ([`Shared::take_for`]): only a message of a context's lane
    /// ([`Shared::queue_takes`]).
    Queue(u64),
}

/// What a take of ring 0 did ([`Shared::take_one`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Took {
    /// It took a message, carried it out or handed it to its lane, counted it, and posted its
    /// answers.
    One,
    /// Nothing: a reset is owed, which the control thread tells the host before it takes more
    /// ([`Shared::tell_reset`]).
    Reset,
    /// Nothing: the ring is empty, broken, or the device not started or ended; or, for a queue's
    /// thread, the next message is one it leaves to the control thread, or its queue was made
    /// before a reset.
    Stop,
}

/// One of the device's displays: what shows it, and what the guest set of it.
pub(crate) struct Display {
    /// What shows it.
    pub(crate) screen: Arc<dyn Screen>,
    /// What the guest set of it, and what the device told it.
    pub(crate) state: Mutex<DisplayState>,
    /// The screen's rate, in thousandths of a hertz, that the display's set rate
    /// ([`Screen::fixed_rate`]) was last logged lowered to; 0 while it is not lowered.
    pub(crate) lowered_mhz: AtomicU32,
    /// What the log was last told of the rate it refreshes at.
    pub(crate) rate_log: RateLog,
    /// What the log was last told of the sizes of the guest's picture and its window.
    pub(crate) size_log: SizeLog,
    /// It is plugged in: always, but on a device with a connected state ([`Shared::connect`]),
    /// where the host plugs it in and out ([`Device::set_connected`]).
    pub(crate) connected: AtomicBool,
    /// Its presents whose answers the host still holds ([`OwedPresent`]): the host gives them at
    /// its refreshes, so its refresh thread refreshes it unplugged while any is owed.
    owed: Arc<AtomicU32>,
    /// Wakes its refresh thread from its waits with no timer ([`Shared::wait_unplugged`],
    /// [`Shared::wait_idle`]): notified under `state`'s lock, or after taking and dropping it,
    /// once what ends the wait is stored.
    woken: Condvar,
    /// Moved on at each wake of its refresh thread ([`Self::wake_refresh`]), before the wake's
    /// notify: a wake for what `state` does not hold (its screen's modes, a pointer's event the
    /// window's thread could not post), between the thread's look at it and its wait, ends the
    /// wait ([`Shared::wait_idle`]).
    nudges: AtomicU64,
    /// Its watch of the scanout's pages with the host ([`Host::scanout_written`]), which its
    /// refreshes keep; locked for no call of the host's.
    watch: Mutex<ScanoutWatch>,
    /// Its refresh thread's wakes, from a sleep or its wait while unplugged.
    #[cfg(test)]
    pub(crate) wakes: AtomicU64,
    /// Its refresh thread waits unplugged ([`Shared::wait_unplugged`]).
    #[cfg(test)]
    pub(crate) waiting: AtomicBool,
    /// While its refresh thread waits plugged in, with nothing a refresh would give
    /// ([`Shared::wait_idle`]), one past the count of [`Self::nudges`] it looked at last, so a
    /// test sees it wait after a given wake; 0 while it does not.
    #[cfg(test)]
    pub(crate) idle: AtomicU64,
}

impl Display {
    /// Its refresh thread woke, from a sleep or its wait: counted for the tests.
    fn woke(&self) {
        #[cfg(test)]
        self.wakes.fetch_add(1, Ordering::SeqCst);
    }

    /// Wakes its refresh thread where it waits with no timer, to look again at what a refresh
    /// would give.
    pub(crate) fn wake_refresh(&self) {
        self.nudges.fetch_add(1, Ordering::AcqRel);
        drop(self.state.lock());
        self.woken.notify_all();
    }

    /// Wakes its refresh thread where it waits plugged in with nothing to refresh
    /// ([`Shared::wait_idle`]), to look again; a display unplugged waits for none of what this
    /// wakes it for ([`Shared::wait_unplugged`]), and is not woken.
    pub(crate) fn wake_idle(&self) {
        if self.connected.load(Ordering::Acquire) {
            self.wake_refresh();
        }
    }

    /// A present of it was made: its refresh thread refreshes it after the present
    /// ([`DisplayState::presented`]), woken where it waits with no timer.
    fn presented(&self) {
        self.nudges.fetch_add(1, Ordering::AcqRel);
        self.state.lock().presented = true;
        self.woken.notify_all();
    }
}

/// A present of a display, counted in the display's [`Display::owed`] from its answer's make
/// until the answer is given or dropped.
struct OwedPresent(Arc<AtomicU32>);

/// An answer a ring-0 command owes, counted in the device's `answers_owed` from its make until it
/// is posted or dropped: a snapshot records none, so a save waits for them all
/// ([`Device::answers_owed`]).
struct OwedAnswer(Arc<AtomicU32>);

impl OwedAnswer {
    /// One more answer owed, of `owed`'s count.
    fn of(owed: &Arc<AtomicU32>) -> OwedAnswer {
        owed.fetch_add(1, Ordering::AcqRel);
        OwedAnswer(Arc::clone(owed))
    }
}

impl Drop for OwedAnswer {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for OwedPresent {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The most times a second a display's refreshes show its scanout again ([`Screen::present`]),
/// whatever its refresh rate: the scanout the screen shows before the guest's first present and
/// after its last (the firmware's, the boot's, an installer's frames), not the guest's presents,
/// which the window draws as they come. Each such redraw is one draw of the whole scanout by the
/// window, which on a discrete GPU copies the scanout's pages into the GPU's memory: 33,177,600
/// bytes at 3840 x 2160. A host whose dirty log answers at every ask that the guest wrote the
/// scanout ([`Host::scanout_written`]), as one that cannot tell does, had it redrawn at every
/// refresh: on a user's RTX 3080 at 240 Hz, 95% of the refreshes before the guest's first present
/// drew, about 7.6 GB a second (issue 262). The cap makes that 60 draws a second, about 2 GB. A
/// guest's writes the log sees at most this often show as before; faster ones (a desktop drawn in
/// software on a screen above this rate) show this often.
pub(crate) const SCANOUT_REDRAWS_A_SECOND: u64 = 60;

/// The slot of the scanout's redraws that `now`, on the monotonic clock, lies in: its count of
/// [`SCANOUT_REDRAWS_A_SECOND`]ths of a second, at most one redraw in each. A display's refreshes
/// at a rate at or above the cap find a refresh in every slot, so they show a scanout written at
/// every refresh exactly [`SCANOUT_REDRAWS_A_SECOND`] times a second, at 75 Hz as at 240 Hz; below
/// it, at every refresh.
fn redraw_slot(now: u64) -> u64 {
    let slot = u128::from(now) * u128::from(SCANOUT_REDRAWS_A_SECOND) / 1_000_000_000;
    u64::try_from(slot).unwrap_or(u64::MAX)
}

/// A display's watch of its scanout's pages ([`Host::scanout_written`]): from the first refresh
/// that asks the host whether the guest wrote the scanout to the refresh that ends it, which finds
/// its screen showing no scanout ([`Screen::shows_scanout`]) or the guest's scanout blanked. A
/// refresh shows the scanout again where a write is owed and no refresh of its slot
/// ([`redraw_slot`]) showed it: a write the host saw in a slot that showed the scanout stays owed
/// to the slot's next, so it shows at most a slot late and is never lost, though the host's log,
/// cleared by the ask that found it, says nothing of it again.
#[derive(Debug, Default)]
struct ScanoutWatch {
    /// The refresh time it began at, on the monotonic clock; `None` while no watch runs.
    since_ns: Option<u64>,
    /// The refreshes that asked the host in it.
    asked: u64,
    /// Those the host answered that the guest wrote the scanout.
    written: u64,
    /// The host said the guest wrote the scanout since the refresh that last showed it.
    owed: bool,
    /// The slot ([`redraw_slot`]) of the refresh that last showed the scanout in it.
    shown_slot: Option<u64>,
    /// The refreshes that showed the scanout again in it.
    shown: u64,
}

/// A display, as the guest has set it, and what the device has told it.
#[derive(Debug, Default)]
pub(crate) struct DisplayState {
    /// The pixels it shows.
    pub(crate) scanout: Option<Scanout>,
    /// The earliest tick that may send a `VBLANK`, on the host's clock. None while off.
    vblank_since: Option<u64>,
    /// When a rig enables interrupts on its own refresh grid.
    #[cfg(test)]
    vblank_time: u64,
    /// The panel is off (`SET_DISPLAY_POWER`): the screen shows black.
    pub(crate) asleep: bool,
    /// The ticks of its refresh grid since the last reset, as its refreshes counted them
    /// ([`Shared::refresh_ticks`]): `VBLANK`'s count.
    refreshes: u64,
    /// The modes the guest was last told, in a `DISPLAYS` or a `DISPLAY_CHANGED`'s wake.
    pub(crate) told: Option<Vec<Mode>>,
    /// The rate of the mode the guest set, in thousandths of a hertz, as its last
    /// `SET_DISPLAY_RATE` named it: the display's refreshes run at it while it offers a mode at
    /// it (`Shared::refresh_period_ns`).
    pub(crate) rate_mhz: Option<u32>,
    /// A `DISPLAY_CHANGED` is owed.
    changed: bool,
    /// Its plugs and unplugs since the last reset: a refresh whose `DISPLAY_CHANGED` finds one
    /// made since it looked owes the guest another.
    plugs: u64,
    /// A present of it was made since its last refresh ([`Shared::present_answer`]): the host
    /// lets go at a refresh of what the display showed before ([`Host::refreshed`]), so the
    /// display has a refresh after each present, though the host may owe no answer by then.
    presented: bool,
    /// The cursor's image as the guest's last `SET_CURSOR` set it, straight RGBA, before its
    /// colour chain: what a new chain converts again.
    pub(crate) cursor_image: Option<CursorImage>,
    /// The cursor's colour chain (`CURSOR_COLOR`), `None` while it is off.
    pub(crate) cursor_color: Option<CursorColor>,
}

impl DisplayState {
    /// Record the enable under the same lock as the refresh thread's check. A repeated
    /// request must still let the guest see a tick the thread has yet to wake for.
    pub(crate) fn set_vblank(&mut self, enabled: bool) {
        if !enabled {
            self.vblank_since = None;
        } else if self.vblank_since.is_none() {
            #[cfg(test)]
            let now = self.vblank_time;
            #[cfg(not(test))]
            let now = now_ns();
            self.vblank_since = Some(now);
        }
    }
}

/// A rate in thousandths of a hertz, in hertz: whole, or with as many decimals as it needs.
fn hz(mhz: u32) -> String {
    if mhz.is_multiple_of(1000) {
        (mhz / 1000).to_string()
    } else {
        let decimals = format!("{:03}", mhz % 1000);
        format!("{}.{}", mhz / 1000, decimals.trim_end_matches('0'))
    }
}

impl Device {
    /// A device over `region` (BAR 2: [`REGION_SIZE`] bytes, of which what shows a display may hold
    /// a reference to read the scanout from) and `host`, of `screens.len()` displays, display `i`
    /// shown by `screens[i]` (docs/graphics-kext/design.md, "Multiple displays"), with its threads
    /// started. `None` where there are no screens or more than [`RGFX_DISPLAYS_MAX`], where the
    /// region is smaller than the rings and a page of allocations, or where the host refuses a pipe
    /// or a thread. A device of two or more offers [`RGFX_FEATURE_MULTI_DISPLAY`]; one of one is
    /// what a device was before displays had rooms of their own.
    pub fn with_screens(
        region: Arc<Region>,
        host: Box<dyn Host>,
        screens: Vec<Arc<dyn Screen>>,
    ) -> Option<Device> {
        Device::with_lanes(region, host, screens, None, Lanes::default())
    }

    /// [`Self::with_screens`], for a device whose displays have a connected state, which the host
    /// changes while it runs ([`Self::set_connected`]): display `i` plugged in at the start where
    /// bit `i` of `connected` is set. It offers [`RGFX_FEATURE_EXT_DISPLAY_CONNECT`], and the
    /// displays after display 0 scan out in the region's scanouts' tail, BAR 5
    /// ([`Region::with_tail`]). `None` also where `connected` lacks bit 0 (display 0 is always
    /// plugged in) or sets one at or past the count, where there are fewer than two displays,
    /// and where the region is not [`REGION_SIZE`] bytes with an `RGFX_SCANOUTS_SPAN` tail.
    pub fn with_connected_screens(
        region: Arc<Region>,
        host: Box<dyn Host>,
        screens: Vec<Arc<dyn Screen>>,
        connected: u32,
    ) -> Option<Device> {
        Device::with_lanes(region, host, screens, Some(connected), Lanes::default())
    }

    /// [`Self::with_screens`], over `lanes`, whose threads wait as long as they keep (the tests;
    /// else [`crate::keep::KEEP`]).
    fn with_lanes(
        region: Arc<Region>,
        host: Box<dyn Host>,
        screens: Vec<Arc<dyn Screen>>,
        connected: Option<u32>,
        lanes: Lanes,
    ) -> Option<Device> {
        if region.size() < RGFX_ALLOCATIONS_OFFSET + 4096
            || screens.is_empty()
            || screens.len() > RGFX_DISPLAYS_MAX as usize
        {
            return None;
        }
        if let Some(mask) = connected {
            let count = screens.len() as u32;
            if count < 2
                || mask & 1 == 0
                || mask >> count != 0
                || region.size() != REGION_SIZE
                || region.tail().map(|(_, length)| length) != Some(RGFX_SCANOUTS_SPAN)
            {
                return None;
            }
        }
        let mask = connected.unwrap_or(u32::MAX);
        let displays = screens
            .into_iter()
            .enumerate()
            .map(|(i, screen)| Display {
                screen,
                state: Mutex::new(DisplayState::default()),
                lowered_mhz: AtomicU32::new(0),
                rate_log: RateLog::default(),
                size_log: SizeLog::default(),
                connected: AtomicBool::new(mask & (1 << i) != 0),
                owed: Arc::default(),
                woken: Condvar::new(),
                nudges: AtomicU64::new(0),
                watch: Mutex::new(ScanoutWatch::default()),
                #[cfg(test)]
                wakes: AtomicU64::new(0),
                #[cfg(test)]
                waiting: AtomicBool::new(false),
                #[cfg(test)]
                idle: AtomicU64::new(0),
            })
            .collect();
        let mut consumer = Consumer::new(SUBMIT);
        consumer.reset(&region);
        let mut producer = Producer::new(COMPLETE);
        producer.reset(&region);
        let mut vt_ring = Producer::new(VT_RING);
        vt_ring.reset(&region);
        let shared = Arc::new(Shared {
            host,
            displays,
            connect: connected.is_some(),
            tail_used: AtomicBool::new(false),
            region,
            status: AtomicU32::new(RGFX_STATUS_RESET),
            driver_features: AtomicU64::new(0),
            driver_features_ext: AtomicU32::new(0),
            epoch: AtomicU64::new(0),
            stop_asked: AtomicU64::new(0),
            battery: Mutex::default(),
            reset_owed: AtomicBool::new(false),
            version_watch: guest_drivers::VersionWatch::default(),
            guest_bundle: AtomicU32::new(0),
            ending: AtomicBool::new(false),
            quiesced: AtomicBool::new(false),
            wake: Wake::new()?,
            doorbell: OnceLock::new(),
            submit: Mutex::new(Submit {
                consumer,
                broken: false,
                backlog: Backlog::with_room(),
                asleep: false,
            }),
            taking: Mutex::new(()),
            completion: Mutex::new(producer),
            room: Room::default(),
            room_poll_ns: AtomicU64::new(u64::try_from(ROOM_POLL.as_nanos()).unwrap_or(u64::MAX)),
            control_full: AtomicBool::new(false),
            control_full_since: AtomicU64::new(0),
            control_full_dropped: AtomicU64::new(0),
            control_posted: AtomicU64::new(0),
            control_seen: ControlRingSeen::default(),
            control_times: AnswerTimes::new(),
            vt_ring: Mutex::new(vt_ring),
            vt_full: AtomicBool::new(false),
            control_handed: Mutex::new(Handed::default()),
            control_handing: AtomicBool::new(false),
            answers_owed: Arc::default(),
            pointer: Mutex::new(Pointer::default()),
            pointer_posting: Mutex::new(()),
            touchpad: AtomicBool::new(false),
            motion_posting: Mutex::new(()),
            control_done: AtomicU64::new(0),
            gate: Gate::default(),
            lanes: Arc::new(lanes),
            queues: Mutex::new(Queues::default()),
            routes: AtomicU32::new(0),
            last_route: AtomicU64::new(0),
            pages: (0..RGFX_DOORBELL_PAGES)
                .map(|_| AtomicU32::new(0))
                .collect(),
            pages_dropped: AtomicU64::new(0),
            pages_bound: AtomicBool::new(false),
            weak_self: OnceLock::new(),
            handed_over: AtomicU64::new(0),
            handed_logged_ns: AtomicU64::new(0),
            handed_wait_ns: AtomicU64::new(0),
            guest_times: Mutex::new(guest_times::Window::default()),
            #[cfg(test)]
            before_count: Mutex::new(None),
            #[cfg(test)]
            before_put_back: Mutex::new(None),
            #[cfg(test)]
            quiesce_within: Mutex::new(QUIESCE_WITHIN),
        });
        // A queue's service thread and completion poster reach the shared state weakly.
        let _ = shared.weak_self.set(Arc::downgrade(&shared));
        for (display, shown) in (0_u32..).zip(shared.displays.iter()) {
            shown.screen.watch(ScreenWake {
                shared: Arc::downgrade(&shared),
                display,
            });
        }
        let control = Arc::clone(&shared);
        crate::threads::spawn("reims-vgpu.graphics-control", move || {
            control.control_thread();
        })
        .ok()?;
        for display in 0..shared.display_count() {
            let refresh = Arc::clone(&shared);
            let name = match display {
                0 => "reims-vgpu.graphics-refresh".to_owned(),
                _ => format!("reims-vgpu.graphics-refresh-{display}"),
            };
            let started = crate::threads::spawn(name, move || {
                refresh.refresh_thread(display);
            });
            if started.is_err() {
                shared.end();
                return None;
            }
        }
        Some(Device { shared })
    }

    /// The region's first byte, which the host maps into the guest as BAR 2.
    pub fn region_base(&self) -> *mut u8 {
        self.shared.region.base()
    }

    /// How many completion records were handed over to the queues' threads to post, from threads
    /// that may not wait for room ([`CompletionPoster::post_unwaiting`]).
    pub fn handed_over(&self) -> u64 {
        self.shared.handed_over.load(Ordering::Relaxed)
    }

    /// The region's size: BAR 2's.
    pub fn region_size(&self) -> u64 {
        self.shared.region.size()
    }

    /// Asks the guest to shut down ([`RGFX_FEATURE_EXT_STOP_REQUEST`]): where the guest's driver
    /// took the bit, display 0's next refresh after the driver's start posts `STOP_REQUEST` onto
    /// the control completion ring, once, and true; false, with nothing posted, where it did not
    /// take it (the option ROM, a kext built before the bit, the arm64e kext, or no driver since a
    /// reset). A reset before the post drops the request. Waits for nothing; any thread.
    pub fn request_stop(&self) -> bool {
        let shared = &self.shared;
        // The epoch first: a reset after this load moves it on, and the refresh then posts
        // nothing of this request, whatever the next driver takes.
        let epoch = shared.epoch.load(Ordering::Acquire);
        if !shared.driver_took_ext(RGFX_FEATURE_EXT_STOP_REQUEST) {
            return false;
        }
        shared.stop_asked.store(epoch + 1, Ordering::Release);
        // Display 0's refresh sends it: its thread may wait with no timer.
        if let Some(display) = shared.displays.first() {
            display.wake_refresh();
        }
        log::info!("the host asked the guest to shut down (STOP_REQUEST)");
        true
    }

    /// The host's battery is `battery` now, `None` for a host without one
    /// ([`RGFX_FEATURE_EXT_BATTERY`]): where that is another than the guest's driver was told since
    /// its start, display 0's next refresh posts it a `BATTERY`, if it took the bit. A guest shows
    /// none until it is told of one. Waits for nothing; any thread.
    pub fn set_battery(&self, battery: Option<Battery>) {
        self.shared.set_battery(battery);
    }

    /// The handle the host's battery is told through ([`BatteryLink::set`]).
    pub fn battery_link(&self) -> BatteryLink {
        BatteryLink {
            shared: Arc::downgrade(&self.shared),
        }
    }

    /// A link that sends the guest's VideoToolbox its host's messages until the next reset, as the
    /// one each `VT_MESSAGE` comes with does: for the host's sessions that go on from a snapshot,
    /// whose guest has sent this device none.
    pub fn vt_link(&self) -> VtLink {
        (self.shared).vt_link(self.shared.epoch.load(Ordering::Acquire))
    }

    /// Tells the guest that time passed which its clock may not have counted
    /// ([`RGFX_FEATURE_EXT_RESUMED`]): posts one `RESUMED` onto the control completion ring where
    /// the guest's driver took the bit and has started, and nothing where it did not. Called at a
    /// load of a suspended VM, once the device runs again, at the host's wake from sleep, and as a
    /// stopped VM runs again. The guest is told the host's battery again with it
    /// ([`Self::set_battery`]), or that there is none, as it may show another host's. Waits for
    /// nothing.
    pub fn resumed(&self) {
        let shared = &self.shared;
        shared.battery.lock().resumed();
        shared.wake_for_battery();
        let epoch = shared.epoch.load(Ordering::Acquire);
        if !shared.started() || !shared.driver_took_ext(RGFX_FEATURE_EXT_RESUMED) {
            return;
        }
        let event = RgfxResumed {
            header: event_header(RGFX_EVT_RESUMED),
        };
        shared.post_unwaiting(&sized(&event), epoch);
    }

    /// The region's scanouts' tail, which the host maps into the guest as BAR 5
    /// ([`RGFX_PCI_BAR_SCANOUTS`]): its first byte and its length, `RGFX_SCANOUTS_SPAN`; `None`
    /// for a device without a connected state ([`Self::with_connected_screens`]).
    pub fn scanouts(&self) -> Option<(*mut u8, u64)> {
        self.shared
            .connect
            .then(|| self.shared.region.tail())
            .flatten()
    }

    /// Whether the guest may reach the scanouts' tail now: from the moment `DRIVER_FEATURES_EXT`'s
    /// write that takes [`RGFX_FEATURE_EXT_DISPLAY_CONNECT`] returns, until a write without it or
    /// a reset. The host maps BAR 5 into the guest while it is open, and checks after each write
    /// to the registers, whose handler a change of it is a write of. The tail's pages are
    /// committed at its first open and stay so until the device drops: a close only refuses the
    /// guest's spans, so no vCPU reaches memory the host gave back while BAR 5 is still mapped.
    pub fn scanouts_open(&self) -> bool {
        self.shared.connect && self.shared.region.tail_is_open()
    }

    /// Plugs display `id` in or out (`connected`), on a device whose displays have a connected
    /// state ([`Self::with_connected_screens`]): whether its state changed. A change is told to a
    /// guest that took [`RGFX_FEATURE_EXT_DISPLAY_CONNECT`] with a `DISPLAY_CHANGED` of the
    /// display at its next refresh, once its new state is what `GET_DISPLAYS` answers. Waits for
    /// nothing; any thread. Refused: a device without a connected state
    /// ([`ConnectRefusal::NoConnectedState`]), an `id` at or past the count, display 0 out
    /// ([`ConnectRefusal::NoSuchDisplay`], [`ConnectRefusal::DisplayZero`]), and a plug of a
    /// display unplugged while the guest has not taken the bit ([`Self::scanouts_open`]), which
    /// it could not be told of ([`ConnectRefusal::NotTaken`]).
    pub fn set_connected(&self, id: u32, connected: bool) -> Result<bool, ConnectRefusal> {
        let shared = &self.shared;
        if !shared.connect {
            return Err(ConnectRefusal::NoConnectedState);
        }
        let display = shared
            .displays
            .get(id as usize)
            .ok_or(ConnectRefusal::NoSuchDisplay)?;
        if id == 0 && !connected {
            return Err(ConnectRefusal::DisplayZero);
        }
        // Under the display's lock, so the refresh that posts the change sees the state it tells.
        let mut state = display.state.lock();
        if connected && !display.connected.load(Ordering::Acquire) && !self.scanouts_open() {
            return Err(ConnectRefusal::NotTaken);
        }
        let was = display.connected.swap(connected, Ordering::AcqRel);
        if was == connected {
            return Ok(false);
        }
        if connected && self.scanouts_open() {
            shared.tail_used.store(true, Ordering::Release);
        }
        state.changed = true;
        state.plugs = state.plugs.wrapping_add(1);
        drop(state);
        // A plug wakes its refresh thread from its wait ([`Shared::wait_unplugged`]).
        display.woken.notify_all();
        log::info!(
            "display {id} {}",
            if connected { "plugged in" } else { "unplugged" }
        );
        Ok(true)
    }

    /// Whether display `id` is plugged in ([`Self::set_connected`]); `None` for no such display.
    pub fn connected(&self, id: u32) -> Option<bool> {
        let display = self.shared.displays.get(id as usize)?;
        Some(display.connected.load(Ordering::Acquire))
    }

    /// The scanouts' tail ([`Self::scanouts`]) for the host's read of its bytes into a snapshot, or
    /// its write of a snapshot's into it, its pages committed: `None` for a device without a
    /// connected state, or where the host refuses the memory. A snapshot's bytes of it go beside
    /// the snapshot, where [`DeviceSnapshot::scanouts_used`](crate::snapshot::DeviceSnapshot)
    /// says it holds any of the guest's.
    pub fn scanouts_committed(&self) -> Option<(*mut u8, u64)> {
        self.scanouts().filter(|_| self.shared.region.commit_tail())
    }

    /// Why this device cannot be the one `snap` is of, in words for a user, where its displays are
    /// others: another count of them, or a connected state on one of the two alone. `None` where
    /// they are the same.
    pub fn snapshot_other_displays(&self, snap: &DeviceSnapshot) -> Option<String> {
        let what = |count: usize, connect: bool| {
            let plugs = if connect {
                ", which can be plugged in and out"
            } else {
                ""
            };
            format!("{count} display(s){plugs}")
        };
        let saved = (snap.displays.len(), snap.connect);
        let here = (self.shared.displays.len(), self.shared.connect);
        (saved != here).then(|| {
            format!(
                "the VM was saved with {}, and this one has {}",
                what(saved.0, saved.1),
                what(here.0, here.1)
            )
        })
    }

    /// The driver feature bits a snapshot ([`Self::export_snapshot`]) holds taken that this device
    /// does not offer a driver that took them: the `DRIVER_FEATURES` bits outside those it offers
    /// ([`Host::features`]), and the `DRIVER_FEATURES_EXT` bits outside those
    /// it offers to take ([`TAKEN_EXT_FEATURES`]). The guest's driver uses what it took, and this
    /// device would not carry it out, so [`Self::import_snapshot`] refuses such a snapshot. But
    /// `SURFACE_HOLD`: its host offers it by what the GPU's driver answers as the device is made,
    /// and carries it out for any guest that took it.
    /// `None` where it offers them all, as it does for every snapshot a device made as it was
    /// wrote.
    pub fn snapshot_unoffered(&self, snap: &DeviceSnapshot) -> Option<(u64, u32)> {
        let shared = &self.shared;
        let taken = snap.driver_features;
        let lo_hi = taken & !shared.offered_to(taken);
        let offered = (shared.features_ext() & TAKEN_EXT_FEATURES) | RGFX_FEATURE_EXT_SURFACE_HOLD;
        let ext = snap.driver_features_ext & !offered;
        (lo_hi != 0 || ext != 0).then_some((lo_hi, ext))
    }

    /// How many command queues have a per-queue ring and service thread: the tests check a
    /// `QUEUE_CREATE` with valid ring parameters made one.
    pub fn queue_count(&self) -> usize {
        self.shared.queues.lock().by_obj.len()
    }

    /// How many queues' service threads have not yet passed their queue's `OBJECT_DESTROY`
    /// ([`Queues::serving`]), ended queues' among them.
    #[cfg(test)]
    pub(crate) fn queues_serving(&self) -> usize {
        self.shared.queues.lock().serving.len()
    }

    /// Whether the control thread sleeps with no wake pending ([`Wake::parked`]): it takes no lock
    /// until it is woken.
    #[cfg(test)]
    pub(crate) fn control_parked(&self) -> bool {
        let doorbell = self.shared.doorbell.get().map(wake::raw);
        self.shared.wake.parked(doorbell)
    }

    /// Whether the control thread and every queue's service thread sleep with no wake pending
    /// ([`Wake::parked`]), no lane has a message to carry out, and each of ring 0's threads waits
    /// for a lane with the lanes' lock let go ([`Lanes::parked`]): what they write of the rings
    /// stays as it is until the guest acts, and until then none takes a lock that a doorbell's
    /// thread tries ([`Shared::download_on_doorbell`], [`Shared::answer_on_doorbell`]) but a ring-0
    /// thread that has waited [`crate::keep::KEEP`] for a lane, and goes.
    #[cfg(test)]
    pub(crate) fn parked(&self) -> bool {
        self.control_parked()
            && self.shared.lanes.parked()
            && self
                .shared
                .queues
                .lock()
                .by_obj
                .values()
                .all(|queue| queue.wake.parked(None))
    }

    /// Whether the service thread of the queue whose submission ring is at region offset `ring`
    /// sleeps with no wake pending ([`Wake::parked`]): it has looked at the ring for the last
    /// time until the doorbell wakes it, where the ring's `consumer_idle` of 1 says only that it
    /// is about to. False where there is no such queue.
    #[cfg(any(test, feature = "testkit"))]
    pub fn queue_parked(&self, ring: u64) -> bool {
        let queues = self.shared.queues.lock();
        (queues.by_ring.get(&ring)).is_some_and(|queue| queue.wake.parked(None))
    }

    /// A 32-bit read of BAR 0 at `offset`. Offsets with no register read 0, and so do
    /// `HOST_TIME_LO` and `_HI` where the driver did not take `HOST_TIME`, and `POOL_BASE_LO` to
    /// `POOL_LENGTH_HI` where it did not take `POOL`.
    pub fn mmio_read(&self, offset: u64) -> u32 {
        let size = self.shared.region.size();
        let host_time = || {
            self.shared.driver_features.load(Ordering::Acquire) & u64::from(RGFX_FEATURE_HOST_TIME)
                != 0
        };
        let pool = || {
            if self.shared.driver_took(RGFX_FEATURE_POOL) {
                self.shared.host.pool_range()
            } else {
                (0, 0)
            }
        };
        let at = u32::try_from(offset).unwrap_or(u32::MAX);
        match at {
            RGFX_REG_MAGIC => {}
            RGFX_REG_VERSION => {
                let watched = self.shared.version_watch.version_read(
                    self.shared.started(),
                    self.shared.epoch.load(Ordering::Acquire),
                    now_ns(),
                );
                // Display 0's refreshes watch it: its thread may wait with no timer.
                if watched && let Some(display) = self.shared.displays.first() {
                    display.wake_refresh();
                }
            }
            _ => self.shared.other_access(),
        }
        match at {
            RGFX_REG_MAGIC => RGFX_MAGIC,
            RGFX_REG_VERSION => RGFX_VERSION,
            RGFX_REG_FEATURES_LO => (self.shared.offered() & 0xffff_ffff) as u32,
            RGFX_REG_FEATURES_HI => (self.shared.offered() >> 32) as u32,
            RGFX_REG_STATUS => self.shared.status.load(Ordering::Acquire),
            RGFX_REG_DRIVER_FEATURES_LO => {
                (self.shared.driver_features.load(Ordering::Acquire) & 0xffff_ffff) as u32
            }
            RGFX_REG_DRIVER_FEATURES_HI => {
                (self.shared.driver_features.load(Ordering::Acquire) >> 32) as u32
            }
            RGFX_REG_REGION_SIZE_LO => (size & 0xffff_ffff) as u32,
            RGFX_REG_REGION_SIZE_HI => (size >> 32) as u32,
            RGFX_REG_DEFERRED_BUDGET_LO => (self.shared.deferred_budget() & 0xffff_ffff) as u32,
            RGFX_REG_DEFERRED_BUDGET_HI => (self.shared.deferred_budget() >> 32) as u32,
            // The clock the refresh thread's grid stamps each VBLANK on.
            RGFX_REG_HOST_TIME_LO if host_time() => (now_ns() & 0xffff_ffff) as u32,
            RGFX_REG_HOST_TIME_HI if host_time() => (now_ns() >> 32) as u32,
            RGFX_REG_POOL_BASE_LO => (pool().0 & 0xffff_ffff) as u32,
            RGFX_REG_POOL_BASE_HI => (pool().0 >> 32) as u32,
            RGFX_REG_POOL_LENGTH_LO => (pool().1 & 0xffff_ffff) as u32,
            RGFX_REG_POOL_LENGTH_HI => (pool().1 >> 32) as u32,
            RGFX_REG_FEATURES_EXT => self.shared.features_ext(),
            RGFX_REG_DRIVER_FEATURES_EXT => self.shared.driver_features_ext.load(Ordering::Acquire),
            _ => 0,
        }
    }

    /// A 32-bit write of BAR 0 at `offset`: `STATUS` 0 resets the device and 1 starts it taking
    /// commands; `DRIVER_FEATURES_LO` and `_HI` take, before `STATUS` 1, the bits written that the
    /// host offers and knows; `DOORBELL` with a ring's id wakes its consumer;
    /// `DOORBELL_PAGE_BIND` binds a doorbell page to a context where the driver took
    /// [`RGFX_FEATURE_DOORBELL_PAGES`]; `GUEST_BUNDLE` tells the host what the accelerator found
    /// of its Metal bundle ([`Host::guest_bundle`]), and `GUEST_CLOCK` whether the kext set its
    /// clock ([`Host::guest_clock`]) or sets it from now on ([`Host::guest_sets_clock`]). Other
    /// values and offsets are ignored. A reset
    /// waits for the message the control thread is taking from the ring, and for the host's settle
    /// of the GPU work committed before it
    /// ([`Host::reset_settles`]); no write waits for the host's decoder.
    pub fn mmio_write(&self, offset: u64, value: u32) {
        let _call = HostCall::enter();
        self.shared.other_access();
        match u32::try_from(offset).unwrap_or(u32::MAX) {
            RGFX_REG_STATUS if value == RGFX_STATUS_RESET => self.reset(),
            RGFX_REG_GUEST_BUNDLE => self.shared.take_guest_bundle(value),
            RGFX_REG_GUEST_CLOCK if value == RGFX_GUEST_CLOCK_SET => {
                self.shared.host.guest_clock(true);
            }
            RGFX_REG_GUEST_CLOCK if value == RGFX_GUEST_CLOCK_NOT_SET => {
                self.shared.host.guest_sets_clock(false);
                self.shared.host.guest_clock(false);
            }
            RGFX_REG_GUEST_CLOCK if value == RGFX_GUEST_CLOCK_SETS => {
                self.shared.host.guest_sets_clock(true);
            }
            RGFX_REG_DRIVER_FEATURES_LO => self.shared.take_driver_features(0, value),
            RGFX_REG_DRIVER_FEATURES_HI => self.shared.take_driver_features(32, value),
            RGFX_REG_DRIVER_FEATURES_EXT => self.shared.take_driver_features_ext(value),
            RGFX_REG_STATUS if value == RGFX_STATUS_DRIVER_READY => {
                // The features are fixed from here (`take_driver_features`): the host has them
                // before the first message the device takes.
                if !self.shared.started() {
                    let taken = self.shared.driver_features.load(Ordering::Acquire);
                    let taken_ext = self.shared.driver_features_ext.load(Ordering::Acquire);
                    self.shared.host.driver_ready(taken, taken_ext);
                    self.shared.battery.lock().driver_ready(taken, taken_ext);
                }
                self.shared
                    .status
                    .store(RGFX_STATUS_DRIVER_READY, Ordering::Release);
                self.shared.wake.wake();
                self.shared.wake_refreshes();
                for queue in self.shared.queues.lock().by_obj.values() {
                    queue.wake.wake();
                }
            }
            RGFX_REG_DOORBELL => self.shared.ring_doorbell(u64::from(value)),
            RGFX_REG_DOORBELL_PAGE_BIND => self.shared.bind_page(value),
            _ => {}
        }
    }

    /// [`Self::mmio_write`], but a `DOORBELL` write of a command queue's ring (with
    /// [`RGFX_DOORBELL_ASKS`], where the guest's driver took [`RGFX_FEATURE_DOORBELL_ASKS`]) first
    /// offers the queue's next `COMMAND_BUFFER` to the host on the calling thread
    /// ([`Host::answer_command_buffer`]; the module doc): the host may post its `CB_SUBMITTED`
    /// there, calling [`Host::raise_interrupt`] inside this call. A write of ring 0's
    /// (`RGFX_CONTROL_RING_ID`) first answers the ring's next message there where it is a
    /// `SURFACE_DOWNLOAD` the host has carried out already ([`Host::surface_downloaded`]),
    /// posting its `COMPLETE` and raising the control vector inside this call. It waits for the
    /// queues' table where it is held, as `mmio_write` does, and for nothing else, and the offer
    /// allocates nothing.
    pub fn mmio_write_taking(&self, offset: u64, value: u32) {
        let _call = HostCall::enter();
        match u32::try_from(offset).unwrap_or(u32::MAX) {
            RGFX_REG_DOORBELL => {
                self.shared.other_access();
                self.shared.ring_taking(u64::from(value));
            }
            _ => self.mmio_write(offset, value),
        }
    }

    /// A 32-bit write of BAR 4, the doorbell pages ([`RGFX_PCI_BAR_DOORBELLS`]), at `offset`. A
    /// write at a page's first byte of a ring of the command queues of the context the page is
    /// bound to does what that `DOORBELL` write through [`Self::mmio_write_taking`] does: it wakes
    /// the queue's thread, and where it asks, offers the queue's next `COMMAND_BUFFER` to the host
    /// on the calling thread, which may raise inside this call. Any other write is dropped and
    /// counted, logged once a kind: one of an unbound page or at another offset (`unbound`), and
    /// one of ring 0's id or of another context's ring (`foreign`), so a process reaches no ring
    /// but its own context's through its page. A ring of no queue is ignored, as at `DOORBELL`.
    /// It waits for the queues' table where it is held, and for nothing else.
    pub fn doorbell_write(&self, offset: u64, value: u32) {
        let _call = HostCall::enter();
        self.shared.page_doorbell(offset, value);
    }

    /// Takes a copy of `doorbell`, the host's doorbell for ring 0 (its `ioeventfd`'s, readable
    /// or set once the guest writes 0 to `DOORBELL`: a file on Linux and macOS, an event on
    /// Windows), which the control thread then sleeps on too. False where `doorbell` is not open,
    /// or the device has one already.
    pub fn set_doorbell(&self, doorbell: RawDoorbell) -> bool {
        let Some(copy) = wake::duplicate(doorbell) else {
            return false;
        };
        if self.shared.doorbell.set(copy).is_err() {
            return false;
        }
        self.shared.wake.wake();
        true
    }

    /// The handle the host wakes the guest's CPU locks waiting on a surface's hold word through
    /// ([`HoldWaker::lowered`]).
    pub fn hold_waker(&self) -> HoldWaker {
        HoldWaker {
            shared: Arc::downgrade(&self.shared),
        }
    }

    /// The handle a display's window tells the guest of the host's pointer through
    /// ([`PointerLink::pointer_at`]).
    pub fn pointer_link(&self) -> PointerLink {
        PointerLink {
            shared: Arc::downgrade(&self.shared),
        }
    }

    /// The display the guest's cursor is on, as its last moves told: the one its pointing
    /// device's positions are scaled over; 0 from a reset.
    pub fn cursor_display(&self) -> u32 {
        self.shared.cursor_display()
    }

    /// Has the guest move its cursor to the middle of display `display`, for a host that moves the
    /// guest's pointing device itself, with no window's pointer: true once the guest is told, with
    /// a `POINTER_OVER` each time, or where the cursor is there. The guest has carried it out once
    /// [`Self::cursor_display`] names the display. False, and nothing told, where the guest can't:
    /// it did not take [`RGFX_FEATURE_POINTER_OVER`], has not started, or does not see or show the
    /// display. Waits for nothing; any thread.
    pub fn bring_cursor(&self, display: u32) -> bool {
        self.shared.bring_cursor(display)
    }

    /// The host's reset of the device, as `STATUS` 0 (the module doc).
    pub fn reset(&self) {
        let _call = HostCall::enter();
        self.shared.reset();
    }

    /// Stops the device for a save of the VM: its threads take no more of the guest's messages and
    /// it posts no event, a display's VBLANK among them, until [`Self::unquiesce`]. What the guest
    /// has published by then is taken on the calling thread, which may raise there, and the
    /// device's work under way, ring 0's take and the lanes' jobs, is waited for, within 5 s:
    /// refused past that ([`QuiesceRefused`]), the device's quiesce left as the call found it.
    pub fn quiesce(&self) -> Result<(), QuiesceRefused> {
        let _call = HostCall::enter();
        let was_quiesced = self.is_quiesced();
        let quiesced = self.shared.quiesce();
        if quiesced.is_err() && !was_quiesced {
            self.shared.unquiesce();
        }
        quiesced
    }

    /// Sets how long [`Self::quiesce`] waits for the device's work under way: the tests' own bound
    /// for a quiesce that is refused, and [`QUIESCE_WITHIN`] again for the one after it.
    #[cfg(test)]
    pub(crate) fn set_quiesce_within(&self, within: Duration) {
        *self.shared.quiesce_within.lock() = within;
    }

    /// Resumes VBLANK ticks and ring consumption after quiesce.
    pub fn unquiesce(&self) {
        let _call = HostCall::enter();
        self.shared.unquiesce();
    }

    /// Whether the device is quiesced: from [`Self::quiesce`] (or a snapshot's import) until
    /// [`Self::unquiesce`].
    pub fn is_quiesced(&self) -> bool {
        self.shared.quiesced.load(Ordering::Acquire)
    }

    /// How many answers the host still holds of ring 0's commands: each a [`CompleteAnswer`], a
    /// [`PoolAnswer`] or a [`PrivateAnswer`] neither posted nor dropped. A snapshot records none,
    /// so a guest saved with one owed would wait for it without end.
    pub fn answers_owed(&self) -> u32 {
        self.shared.answers_owed.load(Ordering::Acquire)
    }

    /// Exports the quiescent device's BAR0/ring/display/queue/region state.
    pub fn export_snapshot(&self) -> DeviceSnapshot {
        let _call = HostCall::enter();
        self.shared.export_snapshot()
    }

    /// The region's blocks of `snap` and their holders alone, ahead of
    /// [`Self::import_snapshot`], for a host that makes objects over them before it.
    pub fn import_region_blocks(&self, snap: &DeviceSnapshot) {
        self.shared.region.import_blocks(&snap.region_blocks);
    }

    /// Restores device state on a freshly created device (after QEMU restored BAR2). Each display
    /// is plugged in or out as the snapshot's was, whatever the device was made with, and where the
    /// guest held the scanouts' tail it is open ([`Self::scanouts_open`]), which the host follows as
    /// after a write to the registers. Refused, with the device as it was, where the snapshot
    /// holds a driver feature taken that this device does not offer ([`Self::snapshot_unoffered`]),
    /// is of a device with other displays ([`Self::snapshot_other_displays`]), or its guest held
    /// the scanouts' tail and the host refuses its memory.
    pub fn import_snapshot(&self, snap: &DeviceSnapshot) -> Result<(), &'static str> {
        let _call = HostCall::enter();
        if self.snapshot_unoffered(snap).is_some() {
            return Err("snapshot's driver took a feature this device does not offer");
        }
        if self.snapshot_other_displays(snap).is_some() {
            return Err("snapshot of a device with other displays");
        }
        if snap.driver_features_ext & RGFX_FEATURE_EXT_DISPLAY_CONNECT != 0
            && !self.shared.region.open_tail()
        {
            return Err("no memory for the scanouts' tail");
        }
        self.shared.import_snapshot(snap)
    }
}

/// What tells the guest's CPU locks that the host lowered a cached surface's hold word they wait
/// on ([`RGFX_FEATURE_EXT_SURFACE_HOLD`]), from any library thread that makes an image in place.
#[derive(Clone)]
pub struct HoldWaker {
    shared: Weak<Shared>,
}

impl HoldWaker {
    /// Posts a [`RGFX_EVT_SURFACE_HOLD_LOWERED`] of the block at `block_offset` onto the control
    /// completion ring, which raises its vector, waiting for nothing: where another thread posts
    /// onto the ring, an answer is handed over before it, the device is quiesced, or the ring has
    /// no room, nothing is posted, and the lock looks at the word again within 1 ms. Nothing where
    /// the device has ended or is not started.
    pub fn lowered(&self, block_offset: u64) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let event = RgfxSurfaceHoldLowered {
            header: event_header(RGFX_EVT_SURFACE_HOLD_LOWERED),
            block_offset,
        };
        let epoch = shared.epoch.load(Ordering::Acquire);
        let _ = shared.post_event(&sized(&event), epoch, false);
    }
}

/// The `COMPLETE` a ring-0 command owes, which the host gives from any thread once it has carried
/// the command out: a `PRESENT_SURFACE` once the display shows the surface
/// ([`Host::present_surface`]), a `CONTEXT_CLOSE` and a `BLOCK_RELEASE` once the command buffers
/// they wait for have finished ([`Host::context_closed`], [`Host::block_released`]), a
/// `SURFACE_PAGES` once its view is made ([`Host::surface_pages`]). It holds a
/// weak reference to the device; an answer after the device has ended, or for a command taken
/// before a reset, is dropped, and so is one never given. A pages block's `SURFACE_PAGES`
/// ([`RGFX_SURFACE_PAGES_PRIVATE`]), where the guest took [`RGFX_FEATURE_IMPORT_ADDRESSES`], is
/// answered with the block's GPU address ([`Self::wants_address`], [`Self::answer_at`]), and
/// where it took [`RGFX_FEATURE_IMPORT_ADDRESSES_LATER`] too, before the block's view is given
/// one ([`Self::answers_later`]).
pub struct CompleteAnswer {
    /// The device's shared state, weakly.
    shared: Weak<Shared>,
    /// The command's `seqno`.
    seqno: u64,
    /// The reset count the command was taken at.
    epoch: u64,
    /// A pages block's `SURFACE_PAGES` of a guest that took `IMPORT_ADDRESSES`: answered as an
    /// [`RgfxPagesAnswer`].
    pages: bool,
    /// Such an answer of a guest that took `IMPORT_ADDRESSES_LATER` too: given before the block's
    /// view has its address, which it carries none of.
    later: bool,
    /// Its command's type and its make's time, which a slow answer tells the host.
    asked: Asked,
    /// A `PRESENT_SURFACE`'s: counted in its display's presents owed while it lives.
    _owed: Option<OwedPresent>,
    /// Counted among the answers owed while it lives.
    _counted: OwedAnswer,
}

/// A `PRESENT_SURFACE`'s answer.
pub type PresentAnswer = CompleteAnswer;

/// The `POOL_BLOCK` a `POOL_TAKE` owes ([`Host::pool_take`]), which the host gives from any thread
/// once the block is zeroed, or once it knows the pool has no room. As a [`CompleteAnswer`], it
/// holds a weak reference to the device, and an answer after the device has ended, or for a take
/// before a reset, is dropped, and so is one never given.
pub struct PoolAnswer {
    /// The device's shared state, weakly.
    shared: Weak<Shared>,
    /// The take's `seqno`.
    seqno: u64,
    /// The reset count the take was taken at.
    epoch: u64,
    /// Its make's time, which a slow answer tells the host.
    asked: Asked,
    /// Counted among the answers owed while it lives.
    _counted: OwedAnswer,
}

impl std::fmt::Debug for PoolAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolAnswer")
            .field("seqno", &self.seqno)
            .finish_non_exhaustive()
    }
}

impl PoolAnswer {
    /// Posts the `POOL_BLOCK` with `status`, and with the block's `pool_offset` and `length`
    /// where `status` is [`RGFX_STATUS_OK`] (0 otherwise), and its `gpu_address` where the guest
    /// also took [`RGFX_FEATURE_POOL_ADDRESSES`] (0 otherwise), onto the control completion ring,
    /// waiting for nothing, as [`CompleteAnswer::answer`] posts.
    pub fn answer(self, status: u32, pool_offset: u64, length: u64, gpu_address: u64) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let (pool_offset, length, gpu_address) = if status != RGFX_STATUS_OK {
            (0, 0, 0)
        } else if !shared.driver_took(RGFX_FEATURE_POOL_ADDRESSES) {
            (pool_offset, length, 0)
        } else {
            (pool_offset, length, gpu_address)
        };
        let block =
            crate::control::pool_block(self.seqno, status, pool_offset, length, gpu_address);
        shared.post_unwaiting(&block, self.epoch);
        self.asked.posted(&shared);
    }
}

/// The `PRIVATE_BLOCK` a `PRIVATE_TAKE` owes ([`Host::private_take`]), which the host gives from
/// any thread. As a [`CompleteAnswer`], it holds a weak reference to the device, and an answer
/// after the device has ended, or for a take before a reset, is dropped, and so is one never
/// given.
pub struct PrivateAnswer {
    /// The device's shared state, weakly.
    shared: Weak<Shared>,
    /// The take's `seqno`.
    seqno: u64,
    /// The reset count the take was taken at.
    epoch: u64,
    /// Its make's time, which a slow answer tells the host.
    asked: Asked,
    /// Counted among the answers owed while it lives.
    _counted: OwedAnswer,
}

impl std::fmt::Debug for PrivateAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrivateAnswer")
            .field("seqno", &self.seqno)
            .finish_non_exhaustive()
    }
}

impl PrivateAnswer {
    /// Posts the `PRIVATE_BLOCK` with `status`, and with the block's `gpu_address` and `length`,
    /// and whether every block of the host's holds anything (`mixes`, `RGFX_PRIVATE_MIXES`), where
    /// `status` is [`RGFX_STATUS_OK`] (0 otherwise), onto the control completion ring, waiting for
    /// nothing, as [`CompleteAnswer::answer`] posts.
    pub fn answer(self, status: u32, gpu_address: u64, length: u64, mixes: bool) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let (gpu_address, length, mixes) = if status == RGFX_STATUS_OK {
            (gpu_address, length, mixes)
        } else {
            (0, 0, false)
        };
        let block = crate::control::private_block(self.seqno, status, gpu_address, length, mixes);
        shared.post_unwaiting(&block, self.epoch);
        self.asked.posted(&shared);
    }
}

impl std::fmt::Debug for CompleteAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompleteAnswer")
            .field("seqno", &self.seqno)
            .finish_non_exhaustive()
    }
}

/// A command queue's claim on its submission ring's messages, which its service thread holds as
/// it hands a `COMMAND_BUFFER` to the host ([`Host::command_buffer`]). While it is held no
/// doorbell's thread offers the host the queue's next message
/// ([`Device::mmio_write_taking`]), so the next buffer is not answered ahead of the one handed
/// over, which takes its place among the queue's buffers at its begin. A buffer that has its
/// place before then, answered on a doorbell's thread or placed as it was taken
/// ([`Host::place_command_buffer`]), is handed over with the claim let go ([`Self::let_go`]), and
/// a host that carries out more of any other on the service thread than its begin (its walk and
/// its commit) lets it go once it is begun: the queue's next buffer may then be answered as it
/// would be with that work on another thread, at its doorbell or here.
pub struct QueueClaim<'a> {
    /// The device's shared state.
    shared: &'a Shared,
    /// The queue whose messages it claims.
    queue: &'a Arc<QueueShared>,
    /// The queue's `consuming`, until the claim is let go.
    held: Option<MutexGuard<'a, Option<u64>>>,
    /// Whether the let-go marked the queue's submission ring walking, which the retake clears.
    walking: bool,
}

impl<'a> QueueClaim<'a> {
    /// Lets go of the claim, marks the queue's submission ring walking
    /// ([`RGFX_CONSUMER_WALKING`]) until the claim is taken back, then offers the queue's next
    /// message to the host on this thread as a doorbell's thread does
    /// ([`Host::answer_command_buffer`]): a buffer the guest published before the claim was let
    /// go, and now waits for its `CB_SUBMITTED`, is answered here where it need wait for nothing,
    /// not after the work this thread carries out next. The guest rings a walking ring's doorbell
    /// for a buffer that asks for its `CB_SUBMITTED` alone, which the doorbell's thread offers
    /// the host in the write; the rest it publishes during that work this thread takes after it,
    /// with no doorbell. Once let go, it stays so for the call.
    pub fn let_go(&mut self) {
        if self.held.take().is_some() {
            self.walking = self.shared.mark_walking(self.queue);
            let _ = self.shared.answer_on_doorbell(self.queue);
        }
    }

    /// Whether the guest has published nothing on the queue's submission ring past the buffer
    /// handed over: no message the service thread would take next, as it would beside work a
    /// lane's thread carries out. False on a ring that is broken, or whose count is.
    pub fn nothing_published(&self) -> bool {
        let submit = self.queue.submit.lock();
        !submit.broken && submit.consumer.has_pending(&self.shared.region) == Ok(false)
    }

    /// The queue's `consuming` again, taken where the claim was let go, with the queue's
    /// submission ring no longer marked walking, as while this thread takes.
    fn retake(self) -> MutexGuard<'a, Option<u64>> {
        let QueueClaim {
            shared,
            queue,
            held,
            walking,
        } = self;
        let consuming = held.unwrap_or_else(|| queue.consuming.lock());
        if walking {
            shared.mark_awake(queue);
        }
        consuming
    }
}

impl CompleteAnswer {
    /// The answer of what no command of the guest's asked for, which posts nothing: a present the
    /// host makes for itself.
    pub fn of_none() -> CompleteAnswer {
        CompleteAnswer {
            shared: Weak::new(),
            seqno: 0,
            epoch: 0,
            pages: false,
            later: false,
            asked: Asked::now(RGFX_CMD_PRESENT_SURFACE),
            _owed: None,
            _counted: OwedAnswer::of(&Arc::default()),
        }
    }

    /// Posts the `COMPLETE` with `status` onto the control completion ring, waiting for nothing,
    /// on whichever thread gives it: the platform's that run a command buffer's handlers, where a
    /// drain's or a display hold's answer is given as the buffer completes, hold up every queue's
    /// work behind them while they wait. Where the ring has room, no answer is handed over before
    /// it and the thread may raise ([`raise_elsewhere`]), it is posted here, and the control
    /// vector raised here; otherwise it is handed to the control thread, which posts the answers
    /// in their order before its own posts, waiting for room, and every post onto the ring that
    /// waits goes behind them.
    pub fn answer(self, status: u32) {
        self.answer_at(status, 0);
    }

    /// Whether the answer carries a GPU address: a pages block's `SURFACE_PAGES` of a guest that
    /// took [`RGFX_FEATURE_IMPORT_ADDRESSES`].
    pub fn wants_address(&self) -> bool {
        self.pages
    }

    /// Whether the answer is given before the block's view has its address, with none: a pages
    /// block's `SURFACE_PAGES` of a guest that took [`RGFX_FEATURE_IMPORT_ADDRESSES_LATER`]
    /// beside [`RGFX_FEATURE_IMPORT_ADDRESSES`], which the host gives the view after the answer.
    pub fn answers_later(&self) -> bool {
        self.later
    }

    /// Posts the answer as [`Self::answer`] does, with `gpu_address`, the GPU address of the
    /// first byte of the block's view, where it [wants one](Self::wants_address) and `status`
    /// is [`RGFX_STATUS_OK`] (an [`RgfxPagesAnswer`], whose address is 0 otherwise, or where
    /// `gpu_address` is 0: the block has none); else the `COMPLETE` alone.
    pub fn answer_at(self, status: u32, gpu_address: u64) {
        if let Some(shared) = self.shared.upgrade() {
            let message = if self.pages {
                crate::control::pages_answer(self.seqno, status, gpu_address)
            } else {
                crate::control::complete(self.seqno, status)
            };
            shared.post_unwaiting(&message, self.epoch);
            self.asked.posted(&shared);
        }
    }
}

/// A handle that posts events from any thread onto the completion ring of the ring a Metal
/// message came from: a command queue's (the decoder's command-buffer completions for buffers
/// submitted on that queue, which the GPU raises on a thread of its own), or the control one (a
/// pipeline create's reflection). It writes the message and raises the ring's MSI-X vector where
/// the guest armed it, through that ring's `Producer`. It holds weak references to the device
/// and the queue, so it keeps neither alive; a post after the device has ended, after the queue is
/// destroyed, or after a reset that came since the message it posts for was taken (since the
/// queue was made, for a queue's), is dropped.
#[derive(Clone)]
pub struct CompletionPoster {
    /// The device's shared state, weakly.
    shared: Weak<Shared>,
    /// The queue's own rings, weakly, and its id; `None` for the control completion ring.
    queue: Option<(Weak<QueueShared>, u64)>,
    /// The reset count the work it posts for began at.
    epoch: u64,
}

impl CompletionPoster {
    /// Tests: on a quiet queue's ring, how many buffers begun it keeps, and how many of them are
    /// wanted (`ring`'s `Producer::quiet_kept`); `None` on any other ring.
    #[cfg(test)]
    pub(crate) fn quiet_kept(&self) -> Option<(usize, usize)> {
        let queue = self.queue.as_ref()?.0.upgrade()?;
        queue.complete.lock().quiet_kept()
    }

    /// The id of the queue whose ring the poster posts on; `None` for the control ring. A message
    /// the host takes off a queue's submission ring is handed with that queue's poster, so this
    /// names the queue (and the context) the message came from, whatever the message says.
    pub fn queue_obj_id(&self) -> Option<u64> {
        self.queue.as_ref().map(|(_, obj_id)| *obj_id)
    }

    /// Whether `other` posts as this does: onto the same ring of the same device, for work begun
    /// at the same reset count. What either posts, and whether it is dropped, is then the same.
    pub fn posts_as(&self, other: &CompletionPoster) -> bool {
        let same_queue = match (&self.queue, &other.queue) {
            (None, None) => true,
            (Some((a, a_id)), Some((b, b_id))) => a_id == b_id && Weak::ptr_eq(a, b),
            _ => false,
        };
        same_queue && self.epoch == other.epoch && Weak::ptr_eq(&self.shared, &other.shared)
    }

    /// The highest `seqno` the guest has published on the submission ring of the queue this posts
    /// for, of a message the host has taken or of one it has yet to take: no command buffer of a
    /// greater seqno is on the ring. `None` for the control ring's poster, or where the device or
    /// the queue has ended. Waits for a take of the ring under way, which waits for nothing.
    pub fn published_seqno(&self) -> Option<u64> {
        let shared = self.shared.upgrade()?;
        let (queue, _) = self.queue.as_ref()?;
        queue.upgrade()?.published_seqno(&shared.region)
    }

    /// [`Self::published_seqno`], of a command buffer alone (`COMMAND_BUFFER` or
    /// `COMMAND_BUFFER_IN_REGION`): no command buffer of a greater seqno is on the ring, taken or
    /// not, so one the host is still to take or carry out is at most this; 0 where the guest
    /// published none. What a destroy of the queue's process waits for of the queue before its
    /// object is let go of (`reims-vgpu`'s decoder, `tables`).
    pub fn published_buffer_seqno(&self) -> Option<u64> {
        let shared = self.shared.upgrade()?;
        let (queue, _) = self.queue.as_ref()?;
        queue.upgrade()?.published_buffer_seqno(&shared.region)
    }

    /// Whether the device was reset since the work this posts for began (or has ended): what it
    /// would post is dropped, and the host carries out nothing more of that work
    /// ([`Host::device_reset`]).
    pub fn stale(&self) -> bool {
        self.shared
            .upgrade()
            .is_none_or(|shared| shared.epoch.load(Ordering::Acquire) != self.epoch)
    }

    /// Posts `message` (a whole event, its `size` set and a multiple of 8) onto the ring's
    /// completion ring, waiting for room while the device (and the queue) live and the device is
    /// not reset, and raising the ring's MSI-X vector where the guest armed it. Does nothing where
    /// the device has ended or the queue is gone.
    pub fn post(&self, message: &[u8]) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let epoch = self.epoch;
        match &self.queue {
            None => shared.post_waiting(message, epoch),
            Some((queue, _)) => {
                if let Some(queue) = queue.upgrade() {
                    shared.post_queue_waiting(&queue, message, epoch);
                }
            }
        }
    }

    /// [`Self::post`], waiting for nothing: false, with nothing posted, where another thread is
    /// posting onto the ring, it has no room, or the device is quiesced; true where `message` is
    /// posted, or dropped as `post` drops it.
    pub fn try_post(&self, message: &[u8]) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return true;
        };
        let epoch = self.epoch;
        let posted = match &self.queue {
            None => shared.post_event(message, epoch, false),
            Some((queue, _)) => match queue.upgrade() {
                Some(queue) => shared.post_queue_on(&queue, message, epoch, false),
                None => Post::Dropped,
            },
        };
        !matches!(posted, Post::NoRoom | Post::Busy)
    }

    /// [`Self::post`], waiting for no room and for no other thread, from a thread that may not wait
    /// (a platform's thread that runs a command buffer's submission or completion handlers, or its
    /// shared events' notifications, whose waits hold up every queue's work behind them), then
    /// `then` ([`Then`]). Where no record is handed over before it on the ring (by an earlier call
    /// of this) and the ring has room, `message` is posted here, the ring's vector raised here as
    /// [`Self::post`] raises it, and `then` run here. Otherwise it is handed to the queue's service
    /// thread, behind those records, which posts it, raises the vector and runs `then` there, in
    /// their order, waiting for room as it waits for its own posts; every post onto the ring from
    /// then on goes after it. The only locks it takes are the ring's, held elsewhere only across a
    /// write into it, and the records', held only across a hand-over or a take of one. Where the
    /// device has ended, the queue is gone, or a reset came since the work began, `message` is
    /// dropped and `then` run here. A poster of the control ring posts as
    /// [`CompleteAnswer::answer`] posts, then runs `then` here.
    pub fn post_unwaiting(&self, message: &[u8], then: Option<Then>) {
        let Some(shared) = self.shared.upgrade() else {
            return run(then);
        };
        match &self.queue {
            None => {
                shared.post_unwaiting(message, self.epoch);
                run(then);
            }
            Some((queue, _)) => match queue.upgrade() {
                Some(queue) => shared.post_queue_unwaiting(&queue, message, self.epoch, then),
                None => run(then),
            },
        }
    }

    /// The guest wants the `CB_SCHEDULED` of the queue's command buffer at submission `seqno` to
    /// raise the ring's vector ([`RGFX_FEATURE_QUIET_SCHEDULED`]): the buffer holds
    /// `SCHEDULED_WANTED`, or a thread of its process asked to wait for it (`SCHEDULED_ASK`). On
    /// a queue created with [`RGFX_QUEUE_QUIET_SCHEDULED`] the record raises once posted, or,
    /// posted already, the vector is raised here where the guest armed the ring and has not
    /// taken every record (`ring`'s module doc); told before the record can be posted, nothing
    /// is raised here. Nothing on any other ring, or where the device has ended, the queue is gone
    /// or a reset came since the work began. Takes the ring's lock, held elsewhere only across a
    /// write into it.
    pub fn want_scheduled(&self, seqno: u64) {
        let (Some(shared), Some((queue, _))) = (self.shared.upgrade(), &self.queue) else {
            return;
        };
        if let Some(queue) = queue.upgrade() {
            shared.want_scheduled(&queue, seqno, self.epoch);
        }
    }
}

thread_local! {
    /// How many [`raise_elsewhere`] scopes this thread is in.
    static RAISE_ELSEWHERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// How many of the device's raises ([`Host::raise_interrupt`]) this thread is inside.
    static RAISING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// How many of the host's calls into the device ([`HostCall`]) this thread is inside, counted
    /// in debug builds.
    static IN_HOST_CALL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Whether this thread holds a queue's `routing` ([`Routing`]), marked in debug builds.
    static HOLDS_ROUTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A host's call into the device ([`Device::mmio_write`], [`Device::reset`] and the other
/// functions a host calls under its lock), which may run with the host's own lock held (QEMU's
/// BQL): its thread is counted inside it, in debug builds, until it returns or unwinds, for the
/// lock order's assertions (the module doc, "Routed doorbells"; [`Routing`]).
struct HostCall;

impl HostCall {
    /// Enters the call on this thread. A thread that holds a queue's `routing` is inside the
    /// host's route function, which calls nothing of the device's.
    fn enter() -> Self {
        if cfg!(debug_assertions) {
            debug_assert!(
                !Routing::held(),
                "the host called into the device on a thread holding a queue's routing"
            );
            IN_HOST_CALL.with(|depth| depth.set(depth.get().saturating_add(1)));
        }
        Self
    }

    /// Whether this thread is inside a host's call into the device; false in release builds,
    /// which count none.
    fn inside() -> bool {
        cfg!(debug_assertions) && IN_HOST_CALL.with(|depth| depth.get() != 0)
    }
}

impl Drop for HostCall {
    fn drop(&mut self) {
        if cfg!(debug_assertions) {
            IN_HOST_CALL.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
}

/// A queue's `routing` held ([`QueueShared::take_routing`]), in the lock order the module doc
/// states ("Routed doorbells"), which debug builds assert: a thread inside a host's call into the
/// device ([`HostCall`]), which may hold the host's lock that a route waits for, takes none, and a
/// thread takes one at a time. The thread is marked as holding it until the guard goes.
struct Routing<'a> {
    _held: MutexGuard<'a, ()>,
}

impl<'a> Routing<'a> {
    fn take(routing: &'a Mutex<()>) -> Self {
        if cfg!(debug_assertions) {
            debug_assert!(
                !HostCall::inside(),
                "a queue's routing taken inside a host's call into the device, which may hold the \
                 host's lock a route waits for"
            );
            debug_assert!(!Self::held(), "a queue's routing taken holding another's");
        }
        let held = routing.lock();
        if cfg!(debug_assertions) {
            HOLDS_ROUTING.with(|holds| holds.set(true));
        }
        Self { _held: held }
    }

    /// Whether this thread holds a queue's `routing`; false in release builds, which mark none.
    fn held() -> bool {
        cfg!(debug_assertions) && HOLDS_ROUTING.with(std::cell::Cell::get)
    }
}

impl Drop for Routing<'_> {
    fn drop(&mut self) {
        if cfg!(debug_assertions) {
            HOLDS_ROUTING.with(|holds| holds.set(false));
        }
    }
}

/// Raises `vector` through `host` ([`Host::raise_interrupt`]), this thread counted inside the
/// raise until it returns or unwinds ([`raising`]).
fn raise_through(host: &dyn Host, vector: u32) {
    /// Leaves the raise, at its return or unwind.
    struct Inside;
    impl Drop for Inside {
        fn drop(&mut self) {
            RAISING.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    RAISING.with(|depth| depth.set(depth.get().saturating_add(1)));
    let _inside = Inside;
    host.raise_interrupt(vector);
}

/// What the posts onto the control completion ring saw of the guest's takes and raised for them,
/// at [`now_ns`], 0 for never: written with the ring held.
#[derive(Default)]
struct ControlRingSeen {
    /// The guest's `consumer` count at the last post.
    consumer: AtomicU64,
    /// The first post that found it there, at most the time between two posts after the take.
    taken_at: AtomicU64,
    /// The last post that raised the ring's interrupt.
    raised_at: AtomicU64,
}

impl ControlRingSeen {
    /// A post reads the guest's count.
    fn consumer(&self, region: &Region) {
        let at = RGFX_CONTROL_COMPLETE_OFFSET + offset_of!(RgfxRingHeader, consumer) as u64;
        let count = region.atomic_u64(at).load(Ordering::Relaxed);
        if self.consumer.swap(count, Ordering::Relaxed) != count {
            self.taken_at.store(now_ns(), Ordering::Relaxed);
        }
    }

    /// A post raises the ring's interrupt.
    fn raised(&self) {
        self.raised_at.store(now_ns(), Ordering::Relaxed);
    }

    /// Nothing passed through the ring yet.
    fn reset(&self) {
        for word in [&self.consumer, &self.taken_at, &self.raised_at] {
            word.store(0, Ordering::Relaxed);
        }
    }

    /// The ring as it stands, `producer` the host's count.
    fn stands(&self, region: &Region, producer: u64) -> ControlRingStands {
        let now = now_ns();
        let ago = |at: &AtomicU64| match at.load(Ordering::Relaxed) {
            0 => None,
            at => Some(now.saturating_sub(at)),
        };
        let armed = RGFX_CONTROL_COMPLETE_OFFSET + offset_of!(RgfxRingHeader, armed) as u64;
        ControlRingStands {
            armed: region.atomic_u32(armed).load(Ordering::Relaxed),
            producer,
            consumer: self.consumer.load(Ordering::Relaxed),
            taken_ago: ago(&self.taken_at),
            raised_ago: ago(&self.raised_at),
        }
    }
}

/// The control completion ring at a full spell's beginning, as the log says it: the guest's
/// `armed`, both counts, and how long ago, in nanoseconds, the guest last took from the ring and its
/// interrupt was last raised.
struct ControlRingStands {
    armed: u32,
    producer: u64,
    consumer: u64,
    taken_ago: Option<u64>,
    raised_ago: Option<u64>,
}

impl std::fmt::Display for ControlRingStands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let last = |what: &str, ago: Option<u64>| match ago {
            None => format!("no {what} yet"),
            Some(ns) => format!("last {what} {:.1} ms ago", ns as f64 / 1e6),
        };
        write!(
            f,
            "armed {}, producer {}, consumer {}, {}, {}",
            self.armed,
            self.producer,
            self.consumer,
            last("take", self.taken_ago),
            last("interrupt", self.raised_ago)
        )
    }
}

/// Whether this thread is inside a raise of the device's ([`raise_through`]): a call the host's
/// raise makes into the device runs here.
fn raising() -> bool {
    RAISING.with(|depth| depth.get() != 0)
}

/// Runs `f` where this thread may not raise the device's vectors: the host's, inside a call of
/// its into the library that calls nothing of the host's back (its read of a display, its release
/// of the device), or a thread of the library's the host's raise is not named for (a window's
/// draw). An answer given inside it ([`CompleteAnswer::answer`]) is handed to the control thread,
/// which posts it and raises the control vector, as one that finds the ring full is.
pub fn raise_elsewhere<T>(f: impl FnOnce() -> T) -> T {
    /// Leaves the scope, at `f`'s return or unwind.
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) {
            RAISE_ELSEWHERE.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    RAISE_ELSEWHERE.with(|depth| depth.set(depth.get().saturating_add(1)));
    let _scope = Scope;
    f()
}

/// Whether this thread may raise the device's vectors here: it is in no [`raise_elsewhere`].
fn raises_here() -> bool {
    RAISE_ELSEWHERE.with(|depth| depth.get() == 0)
}

/// Whether a block may hold a ring-0 message of type `r#type` ([`RGFX_CMD_MESSAGE_IN_BLOCK`]): those
/// whose length a process's own counts decide, which can pass what the ring takes. The guest's kext
/// keeps the same list (`rgfxLiesInBlock`, `guest/kext/src/RgfxSubmitGate.hpp`).
fn lies_in_block(r#type: u32) -> bool {
    matches!(
        r#type,
        RGFX_CMD_RENDER_PIPELINE_CREATE
            | RGFX_CMD_MESH_RENDER_PIPELINE_CREATE
            | RGFX_CMD_COMPUTE_PIPELINE_CREATE
            | RGFX_CMD_ARGUMENT_LAYOUT
            | RGFX_CMD_FUNCTION_HANDLE_CREATE
            | RGFX_CMD_RATE_MAP_CREATE
            | RGFX_CMD_RATE_MAP_RESET
    )
}

/// Whether a message of `type` on a queue's submission ring is a command buffer, which the host
/// carries out: a `COMMAND_BUFFER`, or a `COMMAND_BUFFER_IN_REGION`.
fn is_command_buffer(r#type: u32) -> bool {
    r#type == RGFX_CMD_COMMAND_BUFFER || r#type == RGFX_CMD_COMMAND_BUFFER_IN_REGION
}

/// When a record handed over behind others starts to wait for room: now where `queue`'s ring is in
/// a full spell, so it counts among the posts that waited ([`RingDegradation::QueuePostWaited`]),
/// else 0.
fn behind_since(queue: &QueueShared) -> u64 {
    if queue.full.load(Ordering::Relaxed) {
        now_ns()
    } else {
        0
    }
}

/// Runs `then`, where there is one.
fn run(then: Option<Then>) {
    if let Some(then) = then {
        then();
    }
}

impl Drop for Device {
    /// The device's end: its threads end without being waited for (the module doc).
    fn drop(&mut self) {
        self.shared.end();
    }
}

/// What a post into the completion ring did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
enum Post {
    /// Published, and the interrupt raised where the guest had armed the ring.
    Done,
    /// No room until the guest takes more.
    NoRoom,
    /// Dropped: a reset came after the work began, the device is not started, or the ring is
    /// broken.
    Dropped,
    /// Not posted: another thread held the ring, and the post waits for nothing, or the device is
    /// quiesced, and the post is an event's ([`Shared::post_event`]).
    Busy,
}

impl Shared {
    /// The device's end: every thread stops at its next wake.
    fn end(&self) {
        self.ending.store(true, Ordering::Release);
        self.wake.wake();
        for display in &*self.displays {
            display.wake_refresh();
        }
        for queue in self.queues.lock().by_obj.values() {
            queue.end();
        }
        self.lanes.end();
        self.gate.every();
        self.room.wake();
    }

    fn ending(&self) -> bool {
        self.ending.load(Ordering::Acquire)
    }

    fn started(&self) -> bool {
        self.status.load(Ordering::Acquire) == RGFX_STATUS_DRIVER_READY
    }

    /// A register access other than a read of `MAGIC` or `VERSION`: a driver that read `VERSION`
    /// went on ([`guest_drivers::VersionWatch`]). Where it ends a watched read, it says at info how
    /// long after that read it came, which bounds [`guest_drivers::LEFT_AFTER`]'s margin.
    fn other_access(&self) {
        if let Some(gap) = self.version_watch.other_access(now_ns) {
            log::info!(
                "the guest's driver went on {} us after its read of VERSION",
                gap / 1000
            );
        }
    }

    /// `GUEST_BUNDLE`, as the guest writes `value` or as a load brings its last back: the host is
    /// told.
    fn take_guest_bundle(&self, value: u32) {
        self.guest_bundle.store(value, Ordering::Release);
        self.host.guest_bundle(GuestBundle::from_register(value));
    }

    /// At `now`, on display 0's refresh: tells the host once a reset of a driver that left the
    /// device at its read of `VERSION` ([`Host::guest_driver_left`]).
    fn watch_version_leave(&self, now: u64) {
        let epoch = self.epoch.load(Ordering::Acquire);
        if self.version_watch.left(self.started(), epoch, now) {
            log::info!(
                "the guest's driver read VERSION and touched no other register for {} s: it left \
                 the device",
                guest_drivers::LEFT_AFTER.as_secs()
            );
            self.host.guest_driver_left();
        }
    }

    /// [`Device::quiesce`]: stops the device's threads, takes what the guest has published, and
    /// waits for ring 0's take, a reset's tell ([`Self::tell_reset`]) and the lanes' jobs until
    /// the bound ([`QUIESCE_WITHIN`]) from its start, refused past it with the device still
    /// quiesced. A lane's job may wait for the host's lock the caller holds
    /// ([`Host::route_doorbell`]), and so may a thread holding ring 0's take, where it carries out
    /// a lane's job itself or waits for one before it tells the host of a reset.
    fn quiesce(&self) -> Result<(), QuiesceRefused> {
        let within = self.quiesce_within();
        let by =
            Some(now_ns().saturating_add(u64::try_from(within.as_nanos()).unwrap_or(u64::MAX)));
        let refused = QuiesceRefused { within };
        self.quiesced.store(true, Ordering::Release);
        self.wake.wake();
        let active_queues: Vec<Arc<QueueShared>> =
            { self.queues.lock().by_obj.values().cloned().collect() };
        // An event whose post looked at the flag before it was set is whole on its ring once that
        // ring's lock has been held here, and none goes on after ([`Self::post_event`]).
        drop(self.completion.lock());
        for q in &active_queues {
            drop(q.complete.lock());
            q.wake.wake();
        }
        drop(self.take_ring0(by).ok_or(refused)?);
        if !self.take_messages(by) || !self.lanes.wait_idle(by) {
            return Err(refused);
        }
        for q in &active_queues {
            let poster = self.queue_poster(q);
            if !self.take_queue_messages(q, &poster, by) {
                return Err(refused);
            }
        }
        if !self.lanes.wait_idle(by) || !self.post_all_handed(&active_queues, by) {
            return Err(refused);
        }
        Ok(())
    }

    /// Posts here every record handed over on the control completion ring and on `queues`' until
    /// none is held and no other thread is posting one: false where `by` came first, a ring with
    /// no room for one among the reasons. What is left stays handed over, in its order, for the
    /// threads that post them once the device goes on ([`Self::unquiesce`]).
    fn post_all_handed(&self, queues: &[Arc<QueueShared>], by: Option<u64>) -> bool {
        loop {
            if self.control_handing.load(Ordering::Acquire) {
                self.post_behind_control_handed(None);
            }
            for queue in queues {
                if queue.handing.load(Ordering::Acquire) {
                    self.post_handed(queue);
                }
            }
            let held = self.control_handing.load(Ordering::Acquire)
                || queues.iter().any(|q| q.handing.load(Ordering::Acquire));
            if !held {
                return true;
            }
            if by.is_some_and(|by| now_ns() >= by) {
                return false;
            }
            std::thread::sleep(ROOM_POLL);
        }
    }

    /// How long a quiesce waits for the device's work under way ([`QUIESCE_WITHIN`]).
    fn quiesce_within(&self) -> Duration {
        #[cfg(test)]
        {
            *self.quiesce_within.lock()
        }
        #[cfg(not(test))]
        {
            QUIESCE_WITHIN
        }
    }

    /// Ring 0's take ([`Self::taking`]), waited for until `by` on [`now_ns`]'s clock where given:
    /// `None` where `by` came first.
    fn take_ring0(&self, by: Option<u64>) -> Option<MutexGuard<'_, ()>> {
        lock_by(&self.taking, by)
    }

    /// The device goes on, a save or its refusal behind it, with the distances the person moved
    /// and scrolled meanwhile forgotten ([`Pointer::forget_owed_distances`]), and the memory left
    /// for the guest's objects told anew before it takes a message: a restored ring's header holds
    /// what the saved VM's host had.
    fn unquiesce(&self) {
        if self.quiesced.load(Ordering::Acquire) {
            let _posting = self.motion_posting.lock();
            let epoch = self.epoch.load(Ordering::Acquire);
            self.pointer.lock().at(epoch).forget_owed_distances();
        }
        let room = self.host.memory_room();
        {
            let submit = self.submit.lock();
            if self.started() && !submit.broken {
                submit.consumer.tell_memory_room(&self.region, room);
            }
        }
        self.quiesced.store(false, Ordering::Release);
        self.wake.wake();
        self.wake_refreshes();
        let active_queues: Vec<Arc<QueueShared>> =
            { self.queues.lock().by_obj.values().cloned().collect() };
        for q in &active_queues {
            q.wake.wake();
        }
    }

    fn export_snapshot(&self) -> DeviceSnapshot {
        let status = self.status.load(Ordering::Acquire);
        let driver_features = self.driver_features.load(Ordering::Acquire);
        let control_done = self.control_done.load(Ordering::Acquire);
        let (control_submit_count, control_submit_broken) = {
            let s = self.submit.lock();
            (s.consumer.consumed(), s.broken)
        };
        let control_completion_count = self.completion.lock().produced();
        let vt_ring_count = self.vt_ring.lock().produced();
        let pages: Vec<u32> = self
            .pages
            .iter()
            .map(|p| p.load(Ordering::Acquire))
            .collect();
        let displays: Vec<DisplaySnapshot> = self
            .displays
            .iter()
            .map(|d| {
                let st = d.state.lock();
                // By name, so a field added is kept or let go of here.
                let DisplayState {
                    scanout,
                    vblank_since,
                    #[cfg(test)]
                        vblank_time: _,
                    asleep,
                    refreshes,
                    told,
                    rate_mhz,
                    changed,
                    plugs: _,
                    // The load shows what the display showed as a present of its own.
                    presented: _,
                    cursor_image,
                    cursor_color,
                } = &*st;
                DisplaySnapshot {
                    connected: d.connected.load(Ordering::Acquire),
                    scanout: *scanout,
                    vblank: vblank_since.is_some(),
                    asleep: *asleep,
                    refreshes: *refreshes,
                    told: told.clone(),
                    changed: *changed,
                    cursor_image: cursor_image.clone(),
                    rate_mhz: *rate_mhz,
                    cursor_color: cursor_color.as_ref().map(|color| *color.command()),
                }
            })
            .collect();
        let pointer = {
            let epoch = self.epoch.load(Ordering::Acquire);
            self.pointer.lock().at(epoch).saved(self.displays.len())
        };
        let region_blocks = self.region.export_blocks();
        let mut queue_list: Vec<Arc<QueueShared>> =
            self.queues.lock().by_obj.values().cloned().collect();
        queue_list.sort_by_key(|q| q.obj_id);
        let queues: Vec<QueueSnapshot> = queue_list
            .iter()
            .map(|q| {
                let s = q.submit.lock();
                let c = q.complete.lock();
                QueueSnapshot {
                    create_bytes: q.create.as_bytes().to_vec(),
                    flags: q.flags,
                    max_command_buffer_count: q.max_command_buffer_count,
                    taken_seqno: q.taken_seqno.load(Ordering::Acquire),
                    taken_buffer_seqno: q.taken_buffer_seqno.load(Ordering::Acquire),
                    submit_count: s.consumer.consumed(),
                    submit_broken: s.broken,
                    complete_count: c.produced(),
                }
            })
            .collect();
        DeviceSnapshot {
            status,
            driver_features,
            driver_features_ext: self.driver_features_ext.load(Ordering::Acquire),
            control_done,
            control_submit_count,
            control_submit_broken,
            control_completion_count,
            vt_ring_count,
            pages,
            displays,
            region_blocks,
            queues,
            connect: self.connect,
            scanouts_used: self.tail_used.load(Ordering::Acquire),
            guest_bundle: self.guest_bundle.load(Ordering::Acquire),
            driver_left: (self.version_watch).told(self.epoch.load(Ordering::Acquire)),
            pointer,
        }
    }

    fn import_snapshot(&self, snap: &DeviceSnapshot) -> Result<(), &'static str> {
        self.quiesced.store(true, Ordering::Release);
        self.region.import_blocks(&snap.region_blocks);
        self.lanes.loaded(&snap.region_blocks);
        self.driver_features
            .store(snap.driver_features, Ordering::Release);
        self.driver_features_ext
            .store(snap.driver_features_ext, Ordering::Release);
        // It shows the battery of the host it was saved on.
        {
            let mut battery = self.battery.lock();
            battery.resumed();
            if snap.status == RGFX_STATUS_DRIVER_READY {
                battery.driver_ready(snap.driver_features, snap.driver_features_ext);
            }
        }
        if snap.driver_features != 0 || snap.driver_features_ext != 0 {
            self.host
                .driver_ready(snap.driver_features, snap.driver_features_ext);
        }
        // The guest says neither again.
        if snap.driver_left {
            (self.version_watch).left_before(self.epoch.load(Ordering::Acquire));
            self.host.guest_driver_left();
        }
        if snap.guest_bundle != 0 {
            self.take_guest_bundle(snap.guest_bundle);
        }
        let mut any_page = false;
        for (dst, &val) in self.pages.iter().zip(snap.pages.iter()) {
            dst.store(val, Ordering::Release);
            if val != 0 {
                any_page = true;
            }
        }
        if any_page {
            self.pages_bound.store(true, Ordering::Release);
        }
        {
            let mut submit = self.submit.lock();
            submit.consumer.set_count(snap.control_submit_count);
            submit.broken = snap.control_submit_broken;
            submit.backlog.clear();
        }
        self.control_done
            .store(snap.control_done, Ordering::Release);
        self.completion
            .lock()
            .set_count(snap.control_completion_count);
        self.vt_ring.lock().set_count(snap.vt_ring_count);
        self.reset_owed.store(false, Ordering::Release);
        self.tail_used.store(snap.scanouts_used, Ordering::Release);
        *self.pointer.lock() = Pointer::loaded(
            self.epoch.load(Ordering::Acquire),
            snap,
            self.displays_seen() as usize,
            now_ns(),
        );
        for (i, (display, ds)) in self.displays.iter().zip(snap.displays.iter()).enumerate() {
            let cursor_color = (ds.cursor_color.as_ref())
                .and_then(|command| CursorColor::read(command).ok())
                .flatten();
            let shown = (ds.cursor_image.as_ref())
                .map(|image| control::converted(image, cursor_color.as_ref()));
            {
                let mut st = display.state.lock();
                display.connected.store(ds.connected, Ordering::Release);
                st.scanout = ds.scanout;
                // An enabled display resumes on a new grid, possibly on another host's clock.
                st.vblank_since = ds.vblank.then_some(0);
                st.asleep = ds.asleep;
                st.refreshes = ds.refreshes;
                st.told = ds.told.clone();
                st.rate_mhz = ds.rate_mhz;
                st.changed = ds.changed;
                st.cursor_image = ds.cursor_image.clone();
                st.cursor_color = cursor_color;
            }
            display.screen.scanout(ds.scanout);
            display.screen.cursor_image(shown);
            if let Some((x, y, visible)) = (snap.pointer.displays.get(i)).and_then(|p| p.moved) {
                display.screen.cursor_moved(x, y, visible);
            }
            display.screen.power(!ds.asleep);
            // Its refresh thread may wait as the display it was made as.
            display.wake_refresh();
        }
        self.status.store(snap.status, Ordering::Release);
        let epoch = self.epoch.load(Ordering::Acquire);
        for qs in &snap.queues {
            let Ok(q) = RgfxQueueCreate::read_from_bytes(&qs.create_bytes) else {
                return Err("malformed RgfxQueueCreate in snapshot");
            };
            let Some((submit_at, complete_at)) = self.validate_rings(&q) else {
                return Err("queue rings invalid against restored BAR2 block ledger");
            };
            let Some(me) = self.weak_self.get().and_then(Weak::upgrade) else {
                return Err("device weak_self missing");
            };
            let Some(wake) = Wake::new() else {
                return Err("queue wake allocation failed");
            };
            let bell = if self.driver_took(RGFX_FEATURE_DOORBELL_ASKS) {
                wake::bell()
            } else {
                None
            };
            let mut consumer = Consumer::new(submit_at);
            consumer.set_count(qs.submit_count);
            let mut producer = Producer::new(complete_at);
            producer.set_count(qs.complete_count);
            // Restored with nothing begun, wanted or posted. A want of a record posted before the
            // snapshot names no buffer begun since, so it raises at once where the guest armed the
            // ring and has a record untaken. A buffer taken before the snapshot whose record was
            // not yet posted is not begun again here (the service thread takes only what follows
            // the restored consumer count), so its want is not told again: its record, posted
            // quiet, reaches the process at the next record that raises, its buffer's
            // `CB_COMPLETE` at the latest.
            if qs.flags & RGFX_QUEUE_QUIET_SCHEDULED != 0 {
                producer.set_quiet();
            }
            let queue = Arc::new(QueueShared {
                obj_id: q.obj_id,
                context: (q.obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32,
                create: q,
                flags: qs.flags,
                max_command_buffer_count: qs.max_command_buffer_count,
                epoch,
                ring_id: q.submit_offset,
                vector: q.vector,
                submit: Mutex::new(Submit {
                    consumer,
                    broken: qs.submit_broken,
                    backlog: Backlog::default(),
                    asleep: false,
                }),
                taken_seqno: AtomicU64::new(qs.taken_seqno),
                taken_buffer_seqno: AtomicU64::new(qs.taken_buffer_seqno),
                consuming: Mutex::new(None),
                complete: Mutex::new(producer),
                room: Room::default(),
                full: AtomicBool::new(false),
                untold: Mutex::new(Untold::default()),
                handed: Mutex::new(Handed::default()),
                handing: AtomicBool::new(false),
                wake,
                bell,
                route: AtomicU64::new(0),
                route_page: AtomicU32::new(u32::MAX),
                routing: Mutex::new(()),
                route_asked: AtomicBool::new(true),
                bells_before_route: AtomicU64::new(0),
                ending: AtomicBool::new(false),
                context_closed: Mutex::new(false),
                trip: trip::Queue::default(),
            });
            {
                let mut queues = self.queues.lock();
                queues.by_obj.insert(q.obj_id, Arc::clone(&queue));
                queues.by_ring.insert(q.submit_offset, Arc::clone(&queue));
                queues.serving.push(Arc::clone(&queue));
            }
            let service = Arc::clone(&queue);
            let started = crate::threads::spawn(
                format!("reims-vgpu.graphics-queue-{:#x}", q.obj_id),
                move || {
                    me.queue_served(&service, &me.queue_poster(&service));
                },
            );
            if started.is_err() {
                let mut queues = self.queues.lock();
                queues.remove(&queue);
                queues.serving.retain(|q| !Arc::ptr_eq(q, &queue));
                return Err("failed to spawn restored queue thread");
            }
            self.route(&queue);
            self.host.queue_made(&self.queue_poster(&queue));
        }
        Ok(())
    }

    /// The reset (the module doc). It waits for the message the control thread is taking, and
    /// for a take of a queue's ring or a post onto one under way, none of which waits for the
    /// host, then, last, for the host's settle ([`Host::reset_settles`]); the host is told on the
    /// control thread ([`Self::tell_reset`]).
    fn reset(&self) {
        self.status.store(RGFX_STATUS_RESET, Ordering::Release);
        self.driver_features.store(0, Ordering::Release);
        self.driver_features_ext.store(0, Ordering::Release);
        self.stop_asked.store(0, Ordering::Release);
        // Until the next driver says so: a guest that restarts may be another system.
        self.host.guest_sets_clock(false);
        self.region.close_tail();
        self.version_watch.reset();
        self.guest_bundle.store(0, Ordering::Release);
        // No page is any context's: the kext binds them again as its contexts open.
        for page in &self.pages {
            page.store(0, Ordering::Release);
        }
        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        // After the count, by which a `BATTERY` posted before it knows not to count as told.
        self.battery.lock().reset();
        // Nothing the lanes were handed before it is begun now.
        self.lanes.reset(epoch);
        // The VideoToolbox ring as new. Its lock comes before the control completion ring's, so
        // it is taken here with no other ring held. A link that takes it after this finds the new
        // reset count and writes nothing; what one wrote before is dropped with its `VT_RING`.
        {
            let mut vt_ring = self.vt_ring.lock();
            vt_ring.reset(&self.region);
            self.vt_full.store(false, Ordering::Relaxed);
        }
        let mut submit = self.submit.lock();
        let mut states: Vec<MutexGuard<'_, DisplayState>> =
            self.displays.iter().map(|d| d.state.lock()).collect();
        let mut completion = self.completion.lock();
        submit.consumer.reset(&self.region);
        submit.broken = false;
        submit.backlog.clear();
        self.control_done.store(0, Ordering::Release);
        completion.reset(&self.region);
        // A full spell ends here with no line of its end: the guest took nothing more.
        self.control_full.store(false, Ordering::Relaxed);
        self.control_full_since.store(0, Ordering::Relaxed);
        self.control_seen.reset();
        // Each display's scanout stays (the module doc): its screen is told nothing of it. Its
        // panel is on.
        let woken: Vec<bool> = (states.iter_mut())
            .map(|state| {
                let woken = state.asleep;
                **state = DisplayState {
                    scanout: state.scanout,
                    // The refresh after a present before the reset still lets go of what the
                    // display showed before it.
                    presented: state.presented,
                    ..DisplayState::default()
                };
                woken
            })
            .collect();
        // With the ring held: the control thread tells the host before any message after this.
        self.reset_owed.store(true, Ordering::Release);
        drop(completion);
        drop(states);
        drop(submit);
        // The per-queue rings are the guest's to make again after a reset: end their services.
        let ended: Vec<Arc<QueueShared>> = {
            let mut queues = self.queues.lock();
            queues.by_ring.clear();
            queues.by_obj.drain().map(|(_, queue)| queue).collect()
        };
        for queue in &ended {
            queue.end();
        }
        // No ended queue's thread reads or writes its rings past this, and no block is any
        // process's: the guest's kext gives its blocks out again.
        for queue in &ended {
            queue.fence();
            self.unroute(queue);
        }
        self.region.revoke_all();
        self.gate.every();
        self.room.wake();
        self.wake.wake();
        for (display, woken) in self.displays.iter().zip(woken) {
            display.screen.cursor_image(None);
            display.screen.cursor_moved(0, 0, true);
            if woken {
                display.screen.power(true);
            }
        }
        // Last, with no lock held: the guest's work on the host's GPU from before the reset writes
        // its memory no more once this returns. Not for a reset the host's raise makes on this
        // thread: the host may hold around the raise what its settle takes (`reims-vgpu`'s
        // decoder's locks, at a command buffer's `CB_SUBMITTED`), and the work the raise is part
        // of began before the reset and ends only once the reset returns.
        if !raising() {
            self.host.reset_settles();
        }
    }

    /// The feature bits the device offers a guest whose driver took `taken`: the host's
    /// ([`Host::features`]), [`RGFX_FEATURE_MULTI_DISPLAY`], [`RGFX_FEATURE_POINTER_OVER`] and
    /// [`RGFX_FEATURE_DISPLAY_BOUNDS`] on a device of two displays or more, and
    /// [`RGFX_FEATURE_VT_RING`] where the host offers [`RGFX_FEATURE_VT_MESSAGES`] (the device's to
    /// offer, whatever the host's answer), and where `taken` holds [`RGFX_FEATURE_PAGES_16K`] and
    /// the host offers it, those it offers only then ([`Host::features_with_16k_pages`]).
    fn offered_to(&self, taken: u64) -> u64 {
        let displays =
            RGFX_FEATURE_MULTI_DISPLAY | RGFX_FEATURE_POINTER_OVER | RGFX_FEATURE_DISPLAY_BOUNDS;
        let host = self.host.features() & !(displays | RGFX_FEATURE_VT_RING);
        let features =
            host | if self.display_count() > 1 {
                displays
            } else {
                0
            } | if host & RGFX_FEATURE_VT_MESSAGES != 0 {
                RGFX_FEATURE_VT_RING
            } else {
                0
            };
        if taken & features & RGFX_FEATURE_PAGES_16K != 0 {
            features | self.host.features_with_16k_pages()
        } else {
            features
        }
    }

    /// The feature bits `FEATURES_LO` and `_HI` read: those offered to the guest's driver as it
    /// took them so far ([`Self::offered_to`]).
    fn offered(&self) -> u64 {
        self.offered_to(self.driver_features.load(Ordering::Acquire))
    }

    /// Whether the guest's driver took `feature`.
    pub(crate) fn driver_took(&self, feature: u64) -> bool {
        self.driver_features.load(Ordering::Acquire) & feature != 0
    }

    /// Whether the guest's driver took `feature`, a taken bit of `FEATURES_EXT`
    /// ([`TAKEN_EXT_FEATURES`]), since the last reset.
    pub(crate) fn driver_took_ext(&self, feature: u32) -> bool {
        self.driver_features_ext.load(Ordering::Acquire) & feature != 0
    }

    /// How many displays the device has: 1 to [`RGFX_DISPLAYS_MAX`], fixed at its make.
    pub(crate) fn display_count(&self) -> u32 {
        u32::try_from(self.displays.len()).unwrap_or(RGFX_DISPLAYS_MAX)
    }

    /// How many displays the guest sees: every one where its driver took
    /// [`RGFX_FEATURE_MULTI_DISPLAY`], and on a device whose displays have a connected state
    /// [`RGFX_FEATURE_EXT_DISPLAY_CONNECT`] too, else display 0 alone, as on a device of one
    /// display.
    pub(crate) fn displays_seen(&self) -> u32 {
        if self.driver_took(RGFX_FEATURE_MULTI_DISPLAY)
            && (!self.connect || self.driver_took_ext(RGFX_FEATURE_EXT_DISPLAY_CONNECT))
        {
            self.display_count()
        } else {
            1
        }
    }

    /// Display `id`'s scanout room ([`ScanoutRoom`]): on a device whose displays have a connected
    /// state [`ScanoutRoom::connected`], display 0's the whole span whatever the guest took;
    /// otherwise its even share of the span ([`ScanoutRoom::split`]).
    pub(crate) fn room(&self, id: u32) -> ScanoutRoom {
        if self.connect {
            ScanoutRoom::connected(id)
        } else {
            ScanoutRoom::split(id, self.display_count())
        }
    }

    /// Whether display `id` is plugged in, as `DISPLAYS` tells the guest.
    pub(crate) fn is_connected(&self, id: u32) -> bool {
        (self.displays.get(id as usize)).is_some_and(|d| d.connected.load(Ordering::Acquire))
    }

    /// Display `id`, where the guest sees it ([`Self::displays_seen`]): a command naming any other
    /// is refused `NO_DISPLAY`, as by a device without it.
    pub(crate) fn seen_display(&self, id: u32) -> Option<&Display> {
        (id < self.displays_seen())
            .then(|| self.displays.get(id as usize))
            .flatten()
    }

    /// `SET_CURSOR`: display `id`'s cursor image is `shape`, or there is none.
    pub(crate) fn cursor_shape(&self, id: u32, shape: Option<CursorShape>) {
        let epoch = self.epoch.load(Ordering::Acquire);
        if let Some(slot) = self.pointer.lock().at(epoch).shapes.get_mut(id as usize) {
            *slot = shape;
        }
    }

    /// The guest's `MOVE_CURSOR` showed its cursor's hot spot at pixel (`x`, `y`) of display
    /// `id`, one it sees: the display `POINTER_OVER` follows ([`Self::pointer_at`]). A display that
    /// shows only the part of the image over its edge from the display beside it
    /// ([`CursorShape::over_edge`]) leaves the cursor on the display it is on while that one shows
    /// it: on its hot spot, or, where both show the image's edge (a hot spot exactly at the edge),
    /// unless a crossing told the guest the pointer is over this one.
    pub(crate) fn cursor_shown_on(&self, id: u32, x: i32, y: i32) {
        let pixels = self
            .seen_display(id)
            .and_then(|display| display.state.lock().scanout)
            .map(|scanout| (scanout.width, scanout.height));
        let epoch = self.epoch.load(Ordering::Acquire);
        let mut pointer = self.pointer.lock();
        let pointer = pointer.at(epoch);
        let Some(&shape) = pointer.shapes.get(id as usize) else {
            return;
        };
        let over_edge = matches!((shape, pixels), (Some(shape), Some(pixels)) if shape.over_edge((x, y), pixels));
        pointer.over_edge[id as usize] = over_edge;
        let on = pointer.cursor as usize;
        let told_here = pointer.told.is_some_and(|(over, _)| over == id);
        if over_edge
            && on != id as usize
            && pointer.shown.get(on).copied().flatten() == Some(true)
            && (!pointer.over_edge[on] || !told_here)
        {
            return;
        }
        pointer.cursor = id;
        if told_here {
            // The guest moved its cursor where it was told: a later move elsewhere is told anew.
            log::debug!(
                "the guest's cursor showed on display {id} {} us after the POINTER_OVER",
                now_ns().saturating_sub(pointer.told_at) / 1000
            );
            pointer.told = None;
            pointer.owed = None;
        }
    }

    /// `DISPLAY_BOUNDS`: display `command.display`'s rectangle in the guest's desktop, kept until
    /// the next of it or a reset; one of no area forgets it. Dropped for a display the guest does
    /// not see.
    pub(crate) fn display_bounds(&self, command: &RgfxDisplayBounds) {
        if self.seen_display(command.display).is_none() {
            return;
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let mut pointer = self.pointer.lock();
        if let Some(slot) = pointer.at(epoch).bounds.get_mut(command.display as usize) {
            *slot = Bounds::of(command);
        }
    }

    /// Whether the window's pointer, in a drag, may go past its image's edge onto the guest's
    /// desktop: the guest sees several displays, took `POINTER_OVER`, which moves its cursor
    /// there, and `DISPLAY_BOUNDS`, which places them, and runs the device.
    fn carries_beyond(&self) -> bool {
        let wanted = RGFX_FEATURE_POINTER_OVER | RGFX_FEATURE_DISPLAY_BOUNDS;
        self.displays_seen() > 1
            && self.driver_features.load(Ordering::Acquire) & wanted == wanted
            && self.started()
    }

    /// Each display's scanout size, of those the guest sees, read before the pointer's lock.
    fn scanout_sizes(&self) -> Vec<Option<(u32, u32)>> {
        (0..self.displays_seen())
            .map(|id| {
                let display = self.displays.get(id as usize)?;
                // A display unplugged has no place in the desktop the pointer crosses into.
                if !display.connected.load(Ordering::Acquire) {
                    return None;
                }
                let scanout = display.state.lock().scanout?;
                (scanout.width > 0 && scanout.height > 0).then_some((scanout.width, scanout.height))
            })
            .collect()
    }

    /// The displays' places in the desktop: a display's where the guest gave its rectangle and
    /// it has a scanout.
    fn places(sizes: &[Option<(u32, u32)>], bounds: &[Option<Bounds>]) -> Vec<Option<Place>> {
        sizes
            .iter()
            .zip(bounds)
            .map(|(&pixels, &bounds)| {
                Some(Place {
                    bounds: bounds?,
                    pixels: pixels?,
                })
            })
            .collect()
    }

    /// [`PointerLink::adjoins`].
    pub(crate) fn adjoins(
        &self,
        id: u32,
        at: (u16, u16),
        mode: (u16, u16),
        outward: (i8, i8),
    ) -> bool {
        if !self.carries_beyond() || mode.0 == 0 || mode.1 == 0 {
            return false;
        }
        let sizes = self.scanout_sizes();
        let epoch = self.epoch.load(Ordering::Acquire);
        let mut pointer = self.pointer.lock();
        let places = Self::places(&sizes, &pointer.at(epoch).bounds);
        let Some(place) = places.get(id as usize).copied().flatten() else {
            return false;
        };
        let centre = place.point_of(pixel_centre(at, mode, place.pixels));
        let half = place.points_per_pixel();
        let past = |toward: i8, at: f64, min: f64, max: f64, half: f64| match toward.signum() {
            1 => max + half / 2.0,
            -1 => min - half / 2.0,
            _ => at,
        };
        let bounds = place.bounds;
        let point = (
            past(outward.0, centre.0, bounds.min.0, bounds.max.0, half.0),
            past(outward.1, centre.1, bounds.min.1, bounds.max.1, half.1),
        );
        desktop::display_at(&places, id as usize, point).is_some_and(|d| d != id as usize)
    }

    /// [`PointerLink::leave`].
    pub(crate) fn leave(&self, id: u32, at: (u16, u16), mode: (u16, u16)) -> bool {
        if !self.carries_beyond() || mode.0 == 0 || mode.1 == 0 {
            return false;
        }
        let sizes = self.scanout_sizes();
        let epoch = self.epoch.load(Ordering::Acquire);
        let mut pointer = self.pointer.lock();
        let pointer = pointer.at(epoch);
        let places = Self::places(&sizes, &pointer.bounds);
        let Some(place) = places.get(id as usize).copied().flatten() else {
            return false;
        };
        let per_scanout_pixel = place.points_per_pixel();
        pointer.away = Some(Away {
            per_pixel: (
                per_scanout_pixel.0 * f64::from(place.pixels.0) / f64::from(mode.0),
                per_scanout_pixel.1 * f64::from(place.pixels.1) / f64::from(mode.1),
            ),
            at: place.point_of(pixel_centre(at, mode, place.pixels)),
            on: id,
        });
        true
    }

    /// [`PointerLink::away_moved`].
    pub(crate) fn away_moved(&self, dx: f64, dy: f64) -> Option<Spot> {
        let carries = self.carries_beyond();
        let sizes = self.scanout_sizes();
        let epoch = self.epoch.load(Ordering::Acquire);
        let mut pointer = self.pointer.lock();
        let pointer = pointer.at(epoch);
        let away = pointer.away.take()?;
        if !carries {
            return None;
        }
        let places = Self::places(&sizes, &pointer.bounds);
        let to = (
            away.at.0 + dx * away.per_pixel.0,
            away.at.1 + dy * away.per_pixel.1,
        );
        let (on, at) = desktop::step(&places, away.on as usize, away.at, to)?;
        let place = places.get(on).copied().flatten()?;
        let on = u32::try_from(on).ok()?;
        pointer.away = Some(Away { at, on, ..away });
        let pixel = place.pixel_of(at);
        let narrow = |v: u32| u16::try_from(v).unwrap_or(u16::MAX);
        Some(Spot {
            display: on,
            x: narrow(pixel.0),
            y: narrow(pixel.1),
            width: narrow(place.pixels.0),
            height: narrow(place.pixels.1),
        })
    }

    /// [`PointerLink::come_back`].
    pub(crate) fn come_back(&self) {
        let epoch = self.epoch.load(Ordering::Acquire);
        self.pointer.lock().at(epoch).away = None;
    }

    /// The guest's `MOVE_CURSOR` showed (`visible`) or hid its cursor on display `id`, one it
    /// sees, at (`x`, `y`): where that leaves it hidden on every display it moved it on, and shown
    /// on none, the cursor is hidden from now ([`Self::cursor_hidden_for`]). Whether it moved a
    /// cursor hidden already on that display, and leaves it hidden: nothing of it shows, and the
    /// display's screen is not told. Such a move to a new place is the guest's report of its
    /// hidden cursor ([`HiddenPlace`]).
    pub(crate) fn cursor_visible(&self, id: u32, x: i32, y: i32, visible: bool) -> bool {
        let epoch = self.epoch.load(Ordering::Acquire);
        let seen = self.displays_seen() as usize;
        let mut pointer = self.pointer.lock();
        let pointer = pointer.at(epoch);
        let Some(slot) = pointer.shown.get_mut(id as usize) else {
            return false;
        };
        let hidden_move = !visible && *slot == Some(false);
        *slot = Some(visible);
        let moved = pointer.places[id as usize].replace((x, y)) != Some((x, y));
        let hidden = pointer.shown[..seen.min(pointer.shown.len())]
            .iter()
            .all(|shown| *shown != Some(true));
        if !hidden {
            pointer.hidden_since = None;
            pointer.place = HiddenPlace::default();
            pointer.settle = None;
        } else if pointer.hidden_since.is_none() {
            pointer.hidden_since = Some(now_ns());
            pointer.place = HiddenPlace::default();
        } else if hidden_move && moved {
            pointer.place.followed = true;
        }
        hidden_move
    }

    /// `HIDDEN_PLACES`: the guest reports where its hidden cursor goes (`reports`), or does not,
    /// until the next reset.
    pub(crate) fn hidden_places(&self, reports: bool) {
        let epoch = self.epoch.load(Ordering::Acquire);
        self.pointer.lock().at(epoch).hidden_places = reports;
    }

    /// [`PointerLink::tablet_moved`]: the host's pointer over display `id`'s window moved the
    /// guest's tablet. Where the guest reports its hidden cursor's places and hides its cursor, in
    /// a hide that has not shown its hidden cursor following the tablet, it is sent
    /// `POINTER_LOOK` ([`RgfxPointerLook`]), one at most every [`LOOK_EVERY_NS`]: it reads where
    /// its hidden cursor goes for a while, and reports each new place. Waits for no other thread:
    /// one that finds the ring held, full or behind answers handed over, or too many of the
    /// pointer's events not taken ([`Self::post_from_pointer`]), is not sent, and the next move
    /// sends it.
    pub(crate) fn look_at_hidden(&self, id: u32) {
        if !self.driver_took(RGFX_FEATURE_POINTER_MOTION) || !self.started() {
            return;
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let now = now_ns();
        {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            let due = pointer
                .place
                .looked_at
                .is_none_or(|at| now.saturating_sub(at) >= LOOK_EVERY_NS);
            if !pointer.hidden_places
                || pointer.hidden_since.is_none()
                || pointer.place.followed
                || !due
            {
                return;
            }
        }
        if self.control_handing.load(Ordering::Acquire) {
            return;
        }
        let look = RgfxPointerLook {
            header: event_header(RGFX_EVT_POINTER_LOOK),
            display: id,
            reserved_14: 0,
        };
        if self.post_from_pointer(&sized(&look), epoch, false) == Post::Done {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            if pointer.hidden_since.is_some() {
                pointer.place.looked_at = Some(now);
            }
        }
    }

    /// [`PointerLink::cursor_hidden_for`]: counted from the hide, or, while a `POINTER_OVER` told
    /// has yet to show the cursor on the pointer's display, from [`CROSSING_HIDE_NS`] after it at
    /// the earliest, the cursor hidden as it goes from one display to the next. For a guest that
    /// reports its hidden cursor's places, `None` until it has reported one in this hide
    /// ([`HiddenPlace`]): a hide whose cursor stays where it was as the tablet moves is a
    /// recording's, not a game's.
    pub(crate) fn cursor_hidden_for(&self) -> Option<u64> {
        if !self.driver_took(RGFX_FEATURE_POINTER_MOTION) || !self.started() {
            return None;
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let mut pointer = self.pointer.lock();
        let pointer = pointer.at(epoch);
        let mut since = pointer.hidden_since?;
        if pointer.hidden_places && !pointer.place.followed {
            return None;
        }
        if pointer.told.is_some() {
            since = since.max(pointer.told_at.saturating_add(CROSSING_HIDE_NS));
        }
        Some(now_ns().saturating_sub(since))
    }

    /// [`PointerLink::motion`]: the motion joins the last owed `POINTER_MOTION` where that loses no
    /// order ([`keeps_order`]), else is owed after it, and the owed go out in order. For a guest whose
    /// CPU is emulated, motion alone may be held ([`Pointer::holds_motion`]) until the motion that
    /// comes after [`MOTION_HOLD_NS`], a press, a release or scrolling, each of which goes after
    /// it, or the next refresh. Whether the guest takes it.
    pub(crate) fn pointer_motion(&self, dx: i32, dy: i32, wheel: i32, buttons: u32) -> bool {
        if !self.driver_took(RGFX_FEATURE_POINTER_MOTION) || !self.started() {
            return false;
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let taken = COMPLETE.taken(&self.region);
        let held = {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            if pointer.stood.is_none_or(|(at, _)| at != taken) {
                pointer.stood = Some((taken, now_ns()));
            }
            let owed = &mut pointer.motion;
            let first = owed.is_empty();
            let (full, apart) = (
                owed.len() >= MOTION_OWED_MAX,
                owed.len() < MOTION_OWED_APART,
            );
            match owed.back_mut() {
                Some(last)
                    if full
                        || last.buttons == buttons
                            && (!apart || keeps_order(last, (dx, dy), wheel)) =>
                {
                    last.dx = last.dx.saturating_add(dx);
                    last.dy = last.dy.saturating_add(dy);
                    last.wheel = last.wheel.saturating_add(wheel);
                    last.buttons = buttons;
                }
                _ => {
                    owed.push_back(motion_event(dx, dy, wheel, buttons));
                }
            }
            pointer.motion_held =
                self.host.guest_cpu_emulated() && pointer.holds_motion(first, now_ns());
            pointer.motion_held
        };
        if !held {
            self.post_motion(epoch, false);
        }
        self.wake_for_pointer();
        true
    }

    /// [`PointerLink::end_motion`]: holds the posts of the motion, each short, so none under way
    /// takes back a distance forgotten. Motion held for more to join it goes first: the guest did
    /// not keep it waiting.
    pub(crate) fn end_motion(&self) {
        let epoch = self.epoch.load(Ordering::Acquire);
        let held = self.pointer.lock().at(epoch).motion_held;
        if held {
            self.post_motion(epoch, false);
        }
        let _posting = self.motion_posting.lock();
        self.pointer.lock().at(epoch).forget_owed_motion();
    }

    /// [`PointerLink::unanswered_for`].
    pub(crate) fn unanswered_for(&self) -> u64 {
        let epoch = self.epoch.load(Ordering::Acquire);
        let taken = COMPLETE.taken(&self.region);
        match self.pointer.lock().at(epoch).stood {
            Some((at, since)) if at == taken => now_ns().saturating_sub(since),
            _ => 0,
        }
    }

    /// [`PointerLink::settle`]: display 0's refreshes look at the asks too, while there is one to
    /// take ([`Self::pointer_owed`]), so a pointer that stands still settles as one that moves.
    pub(crate) fn settle(&self, ns: u64) {
        let epoch = self.epoch.load(Ordering::Acquire);
        {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            if pointer.hidden_since.is_none() {
                return;
            }
            pointer.settle = Some(Settle {
                wanted: ns,
                ..Settle::default()
            });
        }
        self.ask_for_settle(epoch, false);
        self.wake_for_pointer();
    }

    /// [`PointerLink::settled`].
    pub(crate) fn settled(&self) -> bool {
        let epoch = self.epoch.load(Ordering::Acquire);
        self.ask_for_settle(epoch, false);
        (self.pointer.lock().at(epoch).settle).is_some_and(|settle| settle.is_done())
    }

    /// Counts the time the guest answered since the last ask of the [`Settle`] under way, where it
    /// took it, and asks again until that is as long as it is to be. An ask that finds the ring
    /// held, where not `wait`, or full goes at the next look.
    fn ask_for_settle(&self, epoch: u64, wait: bool) {
        {
            let mut pointer = self.pointer.lock();
            let Some(settle) = &mut pointer.at(epoch).settle else {
                return;
            };
            if !settle.look(COMPLETE.taken(&self.region), now_ns()) {
                return;
            }
        }
        // Before the post, so the time to its interrupt counts too.
        let at = now_ns();
        if self.post_from_pointer(&submit_room(), epoch, wait) == Post::Done {
            let through = self.control_posted.load(Ordering::Acquire);
            if let Some(settle) = &mut self.pointer.lock().at(epoch).settle {
                settle.asked = Some((through, at));
            }
        }
    }

    /// Posts `message`, an event the host's pointer makes, as [`Self::post_event`] does. It finds
    /// no room while the guest has yet to take [`POINTER_POSTED_MAX`] of them: a pointer makes
    /// events as fast as the host's device reports, and the ring's room is for the guest's
    /// answers and `VBLANK`s first. Every event the pointer makes goes through here.
    fn post_from_pointer(&self, message: &[u8], epoch: u64, wait: bool) -> Post {
        let taken = COMPLETE.taken(&self.region);
        if self.pointer.lock().at(epoch).untaken(taken) >= POINTER_POSTED_MAX {
            return Post::NoRoom;
        }
        let post = self.post_event(message, epoch, wait);
        if post == Post::Done {
            let through = self.control_posted.load(Ordering::Acquire);
            self.pointer.lock().at(epoch).posted.push_back(through);
        }
        post
    }

    /// `SCROLL_DEVICES`: the guest's devices that scroll are `devices` until the next reset. Where
    /// the host has a touchpad for the trackpad among them, the guest is told.
    pub(crate) fn scroll_devices(&self, devices: u32) {
        let epoch = self.epoch.load(Ordering::Acquire);
        let had = std::mem::replace(&mut self.pointer.lock().at(epoch).scroll_devices, devices);
        if had & !devices & RGFX_SCROLL_DEVICE_TOUCHES != 0 {
            log::warn!(
                "the guest's macOS did not take the guest's trackpad: the host's touchpad scrolls \
                 it and does no more"
            );
        }
        if self.touchpad.load(Ordering::Acquire) {
            self.make_trackpad(epoch);
        }
    }

    /// [`PointerLink::has_touchpad`].
    pub(crate) fn has_touchpad(&self) {
        if !self.touchpad.swap(true, Ordering::AcqRel) {
            self.make_trackpad(self.epoch.load(Ordering::Acquire));
        }
    }

    /// Owes a guest that can make a trackpad the `TOUCHES` of no finger it makes it at, which goes at
    /// the next refresh.
    fn make_trackpad(&self, epoch: u64) {
        {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            if pointer.scroll_devices & RGFX_SCROLL_DEVICE_TOUCHES == 0 {
                return;
            }
            pointer.touches.push_back(touches_event(&[], 0));
        }
        self.wake_for_pointer();
    }

    /// [`PointerLink::scroll`]: the step joins the last owed one where the two are alike, else is
    /// owed after it, and the owed go out in order after the owed motion. Whether the guest takes
    /// it.
    pub(crate) fn scroll(&self, mut step: ScrollStep) -> bool {
        if !self.started() {
            return false;
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            let devices = pointer.scroll_devices;
            // The guest's mouse takes a wheel's own notches alone beside a tablet that takes the
            // rest, and the end of their glide.
            let taken = devices & RGFX_SCROLL_DEVICE_WHEEL != 0
                || devices & RGFX_SCROLL_DEVICE_NOTCHES != 0
                    && (step.end || step.notches != (0, 0) && !step.accelerated);
            if !taken {
                return false;
            }
            if devices & RGFX_SCROLL_DEVICE_PRECISE == 0 {
                let (up, right) = if step.coast {
                    step.coast = false;
                    step.fine = (0, 0);
                    (0, 0)
                } else {
                    std::mem::take(&mut step.fine)
                };
                for (notches, left, fine) in [
                    (&mut step.notches.0, &mut pointer.fine_left.0, up),
                    (&mut step.notches.1, &mut pointer.fine_left.1, right),
                ] {
                    *notches = notches.saturating_add(count_notches(left, fine));
                }
            }
            if devices & GLIDING_DEVICES == 0 {
                (step.glide, step.end) = (false, false);
            }
            if devices & RGFX_SCROLL_DEVICE_PHASES == 0 {
                (step.phase, step.momentum) = (RGFX_SCROLL_PHASE_NONE, RGFX_SCROLL_PHASE_NONE);
                if step.coast {
                    (step.fine, step.coast) = ((0, 0), false);
                }
            }
            if step.is_empty() {
                return true;
            }
            if step.end {
                pointer.glides_until = None;
            }
            if step.coast {
                pointer.glides_until = Some(now_ns().saturating_add(COAST_NS));
            } else if step.glide && step.notches != (0, 0) {
                pointer.glides_until = Some(now_ns().saturating_add(GLIDE_NS));
            }
            let full = pointer.scroll.len() >= MOTION_OWED_MAX;
            match pointer.scroll.back_mut() {
                Some(last) => {
                    if !last.join(&step) {
                        if full {
                            if !step.coast && !last.coast {
                                last.add(&step);
                            }
                            (last.phase, last.momentum) = (step.phase, step.momentum);
                        } else {
                            pointer.scroll.push_back(step);
                        }
                    }
                }
                None => pointer.scroll.push_back(step),
            }
        }
        self.post_motion(epoch, false);
        self.wake_for_pointer();
        true
    }

    /// [`PointerLink::takes_touches`].
    pub(crate) fn takes_touches(&self) -> bool {
        let epoch = self.epoch.load(Ordering::Acquire);
        self.started()
            && self.pointer.lock().at(epoch).scroll_devices & RGFX_SCROLL_DEVICE_TOUCHES != 0
    }

    /// [`PointerLink::touches`]: owed after the scrolling, and gone in order after it.
    pub(crate) fn touches(&self, fingers: &[Touch], time_us: u32) -> bool {
        if !self.takes_touches() {
            return false;
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let event = touches_event(fingers, time_us);
        {
            let mut pointer = self.pointer.lock();
            let owed = &mut pointer.at(epoch).touches;
            if owed.len() >= TOUCHES_KEPT
                && let Some(last) = owed.back_mut()
                && same_fingers(last, &event)
            {
                *last = event;
            } else {
                // Each says where every finger is: where too many wait, the last is enough.
                if owed.len() >= MOTION_OWED_MAX {
                    owed.clear();
                }
                owed.push_back(event);
            }
        }
        self.post_motion(epoch, false);
        self.wake_for_pointer();
        true
    }

    /// [`PointerLink::end_glide`]: a step that ends the glide or the coast, where one may still go
    /// on.
    pub(crate) fn end_glide(&self) {
        let epoch = self.epoch.load(Ordering::Acquire);
        let glides = self
            .pointer
            .lock()
            .at(epoch)
            .glides_until
            .is_some_and(|until| now_ns() < until);
        if glides {
            self.scroll(ScrollStep {
                end: true,
                ..ScrollStep::default()
            });
        }
    }

    /// Posts the `POINTER_MOTION`s owed at reset count `epoch`, oldest first, waiting for the
    /// ring held elsewhere where `wait` ([`Self::post_from_pointer`]); stops at the first not posted, which stays
    /// owed with those after it, as does one that finds answers handed over before it. Where
    /// another thread posts them, it leaves them to it: that thread posts all it finds, and the
    /// next refresh any it did not.
    fn post_motion(&self, epoch: u64, wait: bool) {
        let Some(_posting) = self.motion_posting.try_lock() else {
            return;
        };
        loop {
            let owed = {
                let mut pointer = self.pointer.lock();
                let pointer = pointer.at(epoch);
                pointer.motion_held = false;
                pointer.motion.front().copied()
            };
            let Some(event) = owed else {
                self.post_scroll(epoch, wait);
                return;
            };
            if self.control_handing.load(Ordering::Acquire) {
                return;
            }
            if !matches!(
                self.post_from_pointer(&sized(&event), epoch, wait),
                Post::Done | Post::Dropped
            ) {
                return;
            }
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            pointer.motion_sent = Some((now_ns(), event.buttons));
            let owed = &mut pointer.motion;
            let Some(front) = owed.front_mut() else {
                return;
            };
            if *front == event {
                owed.pop_front();
            } else {
                // Motion joined it while it was posted, the only change to the first owed while
                // this thread posts: the guest has the event as it was, and what joined stays
                // owed.
                front.dx = front.dx.saturating_sub(event.dx);
                front.dy = front.dy.saturating_sub(event.dy);
                front.wheel = front.wheel.saturating_sub(event.wheel);
            }
        }
    }

    /// Posts the scrolling owed at reset count `epoch`, oldest first, as [`Self::post_motion`] does
    /// the motion, whose lock its caller holds: what joined a step while it was posted stays owed.
    fn post_scroll(&self, epoch: u64, wait: bool) {
        loop {
            let (step, glides) = {
                let mut pointer = self.pointer.lock();
                let pointer = pointer.at(epoch);
                let Some(step) = pointer.scroll.front().copied() else {
                    break;
                };
                (step, pointer.scroll_devices & GLIDING_DEVICES != 0)
            };
            if self.control_handing.load(Ordering::Acquire) {
                return;
            }
            let posted = if glides {
                self.post_from_pointer(&sized(&scroll_step_event(&step)), epoch, wait)
            } else {
                self.post_from_pointer(&sized(&scroll_event(&step)), epoch, wait)
            };
            if !matches!(posted, Post::Done | Post::Dropped) {
                return;
            }
            let mut pointer = self.pointer.lock();
            let owed = &mut pointer.at(epoch).scroll;
            let Some(front) = owed.front_mut() else {
                return;
            };
            // Scrolling joined it while it was posted, the only change to the first owed while this
            // thread posts: the guest has the step as it was, and what joined stays owed.
            for (left, sent) in [
                (&mut front.notches.0, step.notches.0),
                (&mut front.notches.1, step.notches.1),
                (&mut front.fine.0, step.fine.0),
                (&mut front.fine.1, step.fine.1),
            ] {
                *left = left.saturating_sub(sent);
            }
            (front.end, front.coast) = (false, false);
            if front.scrolls_nothing() {
                owed.pop_front();
            }
        }
        self.post_touches(epoch, wait);
    }

    /// Posts the `TOUCHES` owed at reset count `epoch`, oldest first, as [`Self::post_scroll`] does
    /// the scrolling: one replaced while it was posted stays owed.
    fn post_touches(&self, epoch: u64, wait: bool) {
        loop {
            let Some(event) = self.pointer.lock().at(epoch).touches.front().copied() else {
                return;
            };
            if self.control_handing.load(Ordering::Acquire)
                || !matches!(
                    self.post_from_pointer(&sized(&event), epoch, wait),
                    Post::Done | Post::Dropped
                )
            {
                return;
            }
            let mut pointer = self.pointer.lock();
            let owed = &mut pointer.at(epoch).touches;
            if owed.front() == Some(&event) {
                owed.pop_front();
            }
        }
    }

    /// [`PointerLink::pointer_at`]: the host's pointer is over display `id` at (`x`, `y`), with
    /// `buttons` held. Whether the position goes on to the guest's pointing device now.
    pub(crate) fn pointer_at(&self, id: u32, x: i32, y: i32, buttons: u32) -> bool {
        let seen = self.displays_seen();
        if seen < 2 || id >= seen || !self.driver_took(RGFX_FEATURE_POINTER_OVER) || !self.started()
        {
            return true;
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let now = now_ns();
        let goes_on = {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            let buttons_changed = std::mem::replace(&mut pointer.buttons, buttons) != buttons;
            if pointer.cursor == id {
                // Over the display the cursor is on: a crossing told of another display, which
                // the guest has not carried out, is over, and the pointer over that display is
                // told anew.
                pointer.told = None;
                pointer.owed = None;
                return true;
            }
            if pointer.told == Some((id, pointer.cursor)) {
                // Told already: held until the cursor shows there, for a while at most.
                return buttons_changed || now.saturating_sub(pointer.told_at) >= CROSSING_HOLD_NS;
            }
            pointer.told = Some((id, pointer.cursor));
            pointer.told_at = now;
            pointer.owed = Some(RgfxPointerOver {
                header: event_header(RGFX_EVT_POINTER_OVER),
                display: id,
                x,
                y,
                buttons,
            });
            buttons_changed
        };
        self.post_pointer(epoch, false);
        self.wake_for_pointer();
        goes_on
    }

    /// [`Device::cursor_display`].
    pub(crate) fn cursor_display(&self) -> u32 {
        let epoch = self.epoch.load(Ordering::Acquire);
        self.pointer.lock().at(epoch).cursor
    }

    /// [`Device::bring_cursor`].
    pub(crate) fn bring_cursor(&self, id: u32) -> bool {
        let size = self.scanout_sizes().get(id as usize).copied().flatten();
        let Some((width, height)) = size.filter(|_| self.started()) else {
            return false;
        };
        let epoch = self.epoch.load(Ordering::Acquire);
        {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            if pointer.cursor == id {
                // As in `pointer_at`: a crossing told of another display is over.
                pointer.told = None;
                pointer.owed = None;
                return true;
            }
            if !self.driver_took(RGFX_FEATURE_POINTER_OVER) {
                return false;
            }
            // Told anew each time, as the guest may not have carried out the last one.
            pointer.told = Some((id, pointer.cursor));
            pointer.told_at = now_ns();
            pointer.owed = Some(RgfxPointerOver {
                header: event_header(RGFX_EVT_POINTER_OVER),
                display: id,
                x: i32::try_from(width / 2).unwrap_or(0),
                y: i32::try_from(height / 2).unwrap_or(0),
                buttons: pointer.buttons,
            });
        }
        self.post_pointer(epoch, false);
        self.wake_for_pointer();
        true
    }

    /// Whether a pointer's event of the current reset count is owed: a `POINTER_OVER`,
    /// `POINTER_MOTION` or `SCROLL` the window's thread could not post, which a refresh posts, or
    /// an ask of a window's settle, which a refresh finds taken ([`Self::settle`]).
    fn pointer_owed(&self) -> bool {
        let epoch = self.epoch.load(Ordering::Acquire);
        let mut pointer = self.pointer.lock();
        let pointer = pointer.at(epoch);
        pointer.owed.is_some()
            || !pointer.motion.is_empty()
            || !pointer.scroll.is_empty()
            || pointer.settle.is_some_and(|settle| !settle.is_done())
            || !pointer.touches.is_empty()
    }

    /// After a post of the window's thread: where it left a pointer's event owed, display 0's
    /// refresh thread is woken where it waits with no timer ([`Self::wait_idle`]), to post it at
    /// its next refresh.
    fn wake_for_pointer(&self) {
        if self.pointer_owed()
            && let Some(display) = self.displays.first()
        {
            display.wake_refresh();
        }
    }

    /// Posts the `POINTER_OVER` owed at reset count `epoch`, where one is ([`Pointer::owed`]),
    /// waiting for the ring held elsewhere and for room where `wait`. One that finds answers
    /// handed over before it, or that is not posted, stays owed. One posted while the guest hides
    /// its cursor where no `MOVE_CURSOR` will show it ([`Pointer::crossed_hidden`]) is the
    /// crossing carried out. Where another thread posts it, it leaves it to that one, so the guest
    /// is told once; one owed in its place meanwhile goes at the next refresh, which the thread
    /// that owes it wakes ([`Self::wake_for_pointer`]).
    fn post_pointer(&self, epoch: u64, wait: bool) {
        let Some(_posting) = self.pointer_posting.try_lock() else {
            return;
        };
        let Some(event) = self.pointer.lock().at(epoch).owed else {
            return;
        };
        if self.control_handing.load(Ordering::Acquire) {
            return;
        }
        let post = self.post_from_pointer(&sized(&event), epoch, wait);
        if matches!(post, Post::Done | Post::Dropped) {
            let mut pointer = self.pointer.lock();
            let pointer = pointer.at(epoch);
            if pointer.owed == Some(event) {
                pointer.owed = None;
                if post == Post::Done && pointer.crossed_hidden(event.display) {
                    log::debug!(
                        "the guest's cursor, hidden on every display in a hide that is no \
                         game's, is taken to be on display {} once its POINTER_OVER is posted",
                        event.display
                    );
                }
            }
        }
    }

    /// The number of `display`, one of the device's.
    fn id_of(&self, display: &Display) -> usize {
        (self.displays.iter())
            .position(|d| std::ptr::eq(d, display))
            .unwrap_or(0)
    }

    /// The modes `display` offers its guest now
    /// ([`offered_modes`](crate::display::offered_modes)): first its screen's
    /// ([`Screen::mode`]), sized to its scanout room on a device of more than one display, then
    /// its smaller sizes, then, where the guest took `RGFX_FEATURE_EXT_DISPLAY_RATE`, each size
    /// again at the screen's other rates ([`Screen::rates`]), and last, where the guest took
    /// `DISPLAY_SCALE` and the screen is above 1x, the larger modes at those rates. Where such a
    /// guest's display has a rate set ([`Screen::fixed_rate`]), every size is at that one rate
    /// alone, at most the screen's ([`fixed_rate_mode`]), which the guest's `SET_DISPLAY_RATE`
    /// then has its refreshes run at; a rate lowered to the screen's is logged as a warning,
    /// which a host that keeps warnings alone shows, once for each screen rate it is lowered to.
    /// A guest that did not take the bit sends no rate, and its display offers the screen's
    /// alone, set rate or none, as its refreshes run at the screen's.
    pub(crate) fn offered_modes(&self, display: &Display) -> Vec<Mode> {
        let screen = &display.screen;
        let id = self.id_of(display);
        let room = self.room(id as u32);
        let told = self.driver_took(RGFX_FEATURE_DISPLAY_SCALE);
        let step = screen.shape_step();
        if !self.driver_took_ext(RGFX_FEATURE_EXT_DISPLAY_RATE) {
            return offered_modes_shaped_in(screen.mode(), &[], room, told, step);
        }
        let Some(fixed) = screen.fixed_rate() else {
            return offered_modes_shaped_in(screen.mode(), &screen.rates(), room, told, step);
        };
        let (mode, lowered) = fixed_rate_mode(screen.mode(), fixed);
        let to = if lowered { mode.refresh_mhz } else { 0 };
        if display.lowered_mhz.swap(to, Ordering::Relaxed) != to && lowered {
            log::warn!(
                "display {id}: the refresh rate set for it, {} Hz, is above its screen's, {} Hz: \
                 it offers {} Hz",
                hz(fixed),
                hz(mode.refresh_mhz),
                hz(mode.refresh_mhz)
            );
        }
        offered_modes_shaped_in(mode, &[], room, told, step)
    }

    /// The time between `display`'s refreshes, in nanoseconds: the period of the rate the guest
    /// set (`SET_DISPLAY_RATE`) while the display offers a mode at it, the modes the guest was
    /// last told among them, and otherwise of its screen's mode ([`Screen::mode`]). A rate the
    /// display no longer offers (the window moved to a screen that lists it not) gives way to
    /// the screen's at the refresh that finds the change. Once the guest set a rate, the log has
    /// the one the display refreshes at, and each change of it ([`RateLog`]), and the sizes of
    /// what it shows ([`SizeLog`]).
    pub(crate) fn refresh_period_ns(&self, display: &Display) -> u64 {
        let screen = display.screen.mode();
        let (set, offered, scanout) = {
            let state = display.state.lock();
            let offered = |rate: u32| {
                (state.told.as_ref()).is_some_and(|told| told.iter().any(|m| m.refresh_mhz == rate))
            };
            (
                state.rate_mhz,
                state.rate_mhz.is_some_and(offered),
                state.scanout,
            )
        };
        let Some(set) = set else {
            return screen.period_ns();
        };
        let mode = Mode {
            refresh_mhz: if offered { set } else { screen.refresh_mhz },
            ..screen
        };
        if (display.rate_log).differs(mode.refresh_mhz, screen.refresh_mhz) {
            self.say_rate(display, mode.refresh_mhz, screen.refresh_mhz, set);
        }
        if let Some(scanout) = scanout
            && display.screen.settled()
        {
            let sizes = Sizes {
                guest: (scanout.width, scanout.height),
                window: (screen.width, screen.height),
            };
            (display.size_log).found(self.id_of(display), sizes, now_ns());
        }
        mode.period_ns()
    }

    /// Tells the log that `display` refreshes at `at`, its screen's mode at `screen` and the rate
    /// its guest set `set`, all in thousandths of a hertz ([`RateLog::say`]): once its screen's
    /// modes are its own ([`Screen::settled`]).
    fn say_rate(&self, display: &Display, at: u32, screen: u32, set: u32) {
        if !display.screen.settled() {
            return;
        }
        let id = self.id_of(display);
        let chosen = match display.screen.fixed_rate() {
            _ if at != set => Chosen::Neither(set),
            Some(fixed) => Chosen::Settings(fixed),
            None => Chosen::Guest,
        };
        let rate = Rate {
            display: at,
            screen: display.screen.host_rate(),
            chosen,
        };
        display.rate_log.say(id, screen, &rate, now_ns());
    }

    /// Whether `len` bytes at `offset` lie in display `id`'s scanout room ([`Self::room`]: the
    /// whole of [`RGFX_SCANOUT_SPAN`] at [`RGFX_ALLOCATIONS_OFFSET`] on a device of one display,
    /// and on a device with a connected state display 0's, the later displays' in the scanouts'
    /// tail), before the next display's room or the accelerator kext's blocks
    /// ([`RGFX_CONTEXT_ALLOCATIONS_OFFSET`]), and in the region, `offset` a multiple of 4: a room
    /// in the tail only while the guest took [`RGFX_FEATURE_EXT_DISPLAY_CONNECT`], which opens
    /// it. A scanout past its room would show another display's, or the processes' blocks.
    pub(crate) fn in_scanout_room(&self, id: u32, offset: u64, len: u64) -> bool {
        offset.is_multiple_of(4)
            && self.room(id).holds(offset, len)
            && self.region.contains(offset, len)
    }

    /// What `DEFERRED_BUDGET_LO` and `_HI` read: the host's budget where the device offers
    /// [`RGFX_FEATURE_SURFACE_DEFERRED`], else 0.
    fn deferred_budget(&self) -> u64 {
        if self.offered() & u64::from(RGFX_FEATURE_SURFACE_DEFERRED) != 0 {
            self.host.deferred_budget()
        } else {
            0
        }
    }

    /// A write of `DRIVER_FEATURES`' half at bit `shift` (0 for `_LO`, 32 for `_HI`): that half
    /// becomes the bits of `value` the device offers, the other half kept, where the offer is the
    /// one to the bits taken after the write ([`Self::offered_to`]): a write that takes
    /// [`RGFX_FEATURE_PAGES_16K`] may take what it offers in the same write, and one that lets it
    /// go lets those go too. A write that takes [`RGFX_FEATURE_POOL`] tells the host
    /// ([`Host::pool_taken`]). Ignored once the driver is ready: the features are fixed from
    /// `STATUS` 1 to the next reset.
    fn take_driver_features(&self, shift: u32, value: u32) {
        if self.status.load(Ordering::Acquire) == RGFX_STATUS_DRIVER_READY {
            return;
        }
        let half = 0xffff_ffff_u64 << shift;
        let written = u64::from(value) << shift;
        let before = self
            .driver_features
            .try_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                let asked = (old & !half) | written;
                Some(asked & self.offered_to(asked))
            });
        if let Ok(old) = before
            && old & RGFX_FEATURE_POOL == 0
            && self.driver_took(RGFX_FEATURE_POOL)
        {
            self.host.pool_taken();
        }
        self.wake_refreshes();
    }

    /// `DRIVER_FEATURES_EXT` written `value`: the bits of it the host offers in `FEATURES_EXT`
    /// that are taken ([`TAKEN_EXT_FEATURES`]), in place of those taken before. Ignored once the
    /// driver is ready, as [`Self::take_driver_features`] is.
    fn take_driver_features_ext(&self, value: u32) {
        if self.status.load(Ordering::Acquire) == RGFX_STATUS_DRIVER_READY {
            return;
        }
        let mut taken = value & self.features_ext() & TAKEN_EXT_FEATURES;
        // The scanouts' tail is the guest's from the take: where the host cannot commit its
        // pages, the bit is not taken, and the guest drives display 0 alone.
        if taken & RGFX_FEATURE_EXT_DISPLAY_CONNECT != 0 && !self.region.open_tail() {
            taken &= !RGFX_FEATURE_EXT_DISPLAY_CONNECT;
        }
        if taken & RGFX_FEATURE_EXT_DISPLAY_CONNECT == 0 {
            self.region.close_tail();
        } else if (1..self.display_count()).any(|id| self.is_connected(id)) {
            self.tail_used.store(true, Ordering::Release);
        }
        self.driver_features_ext.store(taken, Ordering::Release);
        self.wake_refreshes();
    }

    /// After a take of the driver's features, which may show the guest more displays
    /// ([`Self::displays_seen`]) and change the modes they offer, the driver's start, or the end
    /// of a quiesce: each display's refresh thread is woken where it waits with no timer, to look
    /// again at what a refresh owes, plugged in ([`Self::wait_idle`]), or unplugged with a
    /// `DISPLAY_CHANGED` owed to tell the guest that now sees the display
    /// ([`Self::wait_unplugged`]).
    fn wake_refreshes(&self) {
        for display in &*self.displays {
            if display.connected.load(Ordering::Acquire) {
                display.wake_refresh();
            } else if self.connect && display.state.lock().changed {
                display.woken.notify_all();
            }
        }
    }

    /// The feature bits 64 to 95 `FEATURES_EXT` reads: the host's ([`Host::features_ext`]), and
    /// [`RGFX_FEATURE_EXT_DISPLAY_CONNECT`] on a device whose displays have a connected state,
    /// the device's to offer.
    pub(crate) fn features_ext(&self) -> u32 {
        let host = self.host.features_ext() & !RGFX_FEATURE_EXT_DISPLAY_CONNECT;
        if self.connect {
            host | RGFX_FEATURE_EXT_DISPLAY_CONNECT
        } else {
            host
        }
    }

    /// The `RGFX_QUEUE_*` flags a `QUEUE_CREATE` may ask for: those the host carries out
    /// ([`QUEUE_FLAGS`], [`QUEUE_FLAGS_EXT`]) whose feature the guest's driver took.
    fn queue_flags_allowed(&self) -> u32 {
        let taken = self.driver_features.load(Ordering::Acquire);
        let taken_ext = self.driver_features_ext.load(Ordering::Acquire);
        let lo_hi = (QUEUE_FLAGS.iter())
            .filter(|&&(_, feature)| taken & feature != 0)
            .fold(0, |allowed, &(flag, _)| allowed | flag);
        (QUEUE_FLAGS_EXT.iter())
            .filter(|&&(_, feature)| taken_ext & feature != 0)
            .fold(lo_hi, |allowed, &(flag, _)| allowed | flag)
    }

    /// Tells the host of a reset it has not been told of ([`Host::device_reset`]), on the control
    /// thread, or a quiesce's, before the thread takes anything the guest published after it,
    /// and with ring 0's take held ([`Self::taking`]), so no other thread takes such a message
    /// meanwhile. A quiesce's waits until `by`: false where `by` came first, the reset still
    /// owed.
    fn tell_reset(&self, by: Option<u64>) -> bool {
        if !self.reset_owed.load(Ordering::Acquire) {
            return true;
        }
        let Some(_taking) = self.take_ring0(by) else {
            return false;
        };
        if self.reset_owed.swap(false, Ordering::AcqRel) {
            // After every message a lane began before the reset, as the message of ring 0's in
            // flight, whichever thread took it, comes before it.
            if !self
                .lanes
                .wait_begun(self.epoch.load(Ordering::Acquire), by)
            {
                self.reset_owed.store(true, Ordering::Release);
                return false;
            }
            self.host.device_reset();
            // At debug: reims-vgpu's own line of the reset, at info, carries its counts.
            log::debug!("the device was reset");
        }
        true
    }

    /// The control thread (the module doc).
    fn control_thread(&self) {
        while !self.ending() {
            if self.quiesced.load(Ordering::Acquire) {
                self.wake.sleep_for(None, Some(Duration::from_millis(20)));
                continue;
            }
            // The answers handed over to it, posted first, as a post onto the ring would.
            if self.control_handing.load(Ordering::Acquire) {
                self.post_behind_control_handed(None);
            }
            self.tell_reset(None);
            self.take_messages(None);
            let room = self.host.memory_room();
            // Asleep with `consumer_idle` set only while the device takes the ring.
            let (idle, epoch) = {
                let mut submit = self.submit.lock();
                let epoch = self.epoch.load(Ordering::Acquire);
                if !self.started() || submit.broken {
                    (false, epoch)
                } else {
                    submit.consumer.tell_memory_room(&self.region, room);
                    if submit.consumer.sleep_or_pending(&self.region) {
                        continue;
                    }
                    submit.asleep = true;
                    (true, epoch)
                }
            };
            if self.ending() {
                break;
            }
            self.wake.sleep(self.doorbell.get().map(wake::raw));
            self.host.trace("r0wake", &[]);
            // A doorbell may follow the guest's take of completions.
            self.room.wake();
            // A reset while it slept set the ring up anew, its `consumer_idle` 1, so the guest
            // rings for its first message: that stands. The reset moves the count before it takes
            // the ring, so one that has not yet set the ring up sets it after this.
            if idle {
                let mut submit = self.submit.lock();
                submit.asleep = false;
                if self.epoch.load(Ordering::Acquire) == epoch {
                    submit.consumer.awake(&self.region);
                }
            }
        }
    }

    /// Takes and answers every message the guest has published, while the device is started and
    /// the ring is not broken. A display command but `PRESENT_SURFACE` is taken and done with the
    /// ring held, so a reset comes before or after it whole. An object-lifecycle message and a
    /// `PRESENT_SURFACE` are taken with it held and carried out with nothing held, so a reset never
    /// waits for the host, which may wait for its decoder there, or answer a present at once. An
    /// answer is posted with nothing of the device's held, so the interrupt is raised with no lock
    /// of the device's held, and dropped where a reset came after its message was taken. A reset
    /// is told to the host before any message published after it is taken ([`Self::tell_reset`]).
    /// A quiesce's waits for ring 0's take and a reset's tell until `by`: false where `by` came
    /// first.
    fn take_messages(&self, by: Option<u64>) -> bool {
        loop {
            if !self.tell_reset(by) {
                return false;
            }
            let Some(taking) = self.take_ring0(by) else {
                return false;
            };
            let took = self.take_one(Taker::Control);
            drop(taking);
            if took == Took::Stop {
                return true;
            }
        }
    }

    /// One take of ring 0's ([`Self::take_messages`]) by `taker`, which holds ring 0's take
    /// ([`Self::taking`]): the next message the guest published, carried out or handed to its
    /// lane and counted, and its answers posted. A queue's thread takes only a message of a
    /// context's lane ([`Self::queue_takes`]), at its queue's reset count; what it leaves, an empty
    /// ring and a broken one among them, stays on the ring for the control thread, which finds it
    /// as it would have.
    fn take_one(&self, taker: Taker) -> Took {
        let (answer, epoch, room) = {
            let mut submit = self.submit.lock();
            if !self.started() || submit.broken || self.ending() {
                return Took::Stop;
            }
            if self.reset_owed.load(Ordering::Acquire) {
                return Took::Reset;
            }
            let epoch = self.epoch.load(Ordering::Acquire);
            let next = match taker {
                Taker::Control => submit.consumer.next(&self.region),
                Taker::Queue(at) if at == epoch => match submit.consumer.peek(&self.region) {
                    Ok(Some(message)) if Self::queue_takes(&message) => {
                        submit.consumer.take(&self.region, &message);
                        Ok(Some(message))
                    }
                    _ => return Took::Stop,
                },
                Taker::Queue(_) => return Took::Stop,
            };
            // A guest post waiting for room, told with no ring held: after this take, or
            // after the last, where the ring is empty.
            let room = next.is_ok() && submit.consumer.room_wanted(&self.region);
            if let Ok(Some(message)) = &next {
                let through = submit.consumer.consumed();
                submit.backlog.took(message, through);
                let header = &message.header;
                (self.control_times).taken(header.seqno, header.r#type, now_ns());
                let obj_id = message
                    .bytes
                    .get(16..24)
                    .and_then(|b| <[u8; 8]>::try_from(b).ok())
                    .map_or(0, u64::from_le_bytes);
                self.host.trace(
                    "r0take",
                    &[
                        u64::from(message.header.r#type),
                        message.header.seqno,
                        obj_id,
                    ],
                );
            }
            match next {
                Ok(Some(message)) if control::is_unheld(&message) => {
                    let through = submit.consumer.consumed();
                    drop(submit);
                    if room {
                        self.post_room(epoch);
                    }
                    // A context's object-lifecycle message and a present go to their lane,
                    // which answers them; the rest is carried out here.
                    let answer = match Key::of(&message) {
                        Some(key) => {
                            if let Some(message) = self.download_here(key, message, epoch) {
                                self.hand(key, message, through, epoch);
                            }
                            None
                        }
                        None => control::unheld(self, &message, epoch),
                    };
                    // A reset meanwhile restarted the count; this message's is moot. The look
                    // and the move are made with the ring held, as a reset's move to 0 is, so
                    // no reset comes between them.
                    let submit = self.submit.lock();
                    if self.epoch.load(Ordering::Acquire) == epoch {
                        #[cfg(test)]
                        {
                            let stop = self.before_count.lock().clone();
                            if let Some(stop) = stop {
                                stop(through);
                            }
                        }
                        self.control_done.store(through, Ordering::Release);
                        self.gate.counted(through);
                    }
                    drop(submit);
                    (answer, epoch, false)
                }
                Ok(Some(message)) => {
                    let answer = control::answer(self, &message);
                    let done = submit.consumer.consumed();
                    self.control_done.store(done, Ordering::Release);
                    self.gate.counted(done);
                    (answer, epoch, room)
                }
                Ok(None) => {
                    drop(submit);
                    if room {
                        self.post_room(epoch);
                    }
                    return Took::Stop;
                }
                Err(broken) => {
                    log::error!(
                        kind:% = broken;
                        "the control submission ring is broken ({broken}): it takes nothing \
                         more until the device is reset"
                    );
                    submit.broken = true;
                    return Took::Stop;
                }
            }
        };
        if room {
            self.post_room(epoch);
        }
        if let Some(answer) = answer {
            self.post_waiting(&answer, epoch);
        }
        Took::One
    }

    /// What the `MESSAGE_IN_BLOCK` `message` stands for: the message in the block it names, copied
    /// out once, with the reference's seqno. Called as the reference is carried out, on its
    /// context's lane, so the block's grant came before it and its release comes after it. Where the
    /// span lies in no block of the sender's ([`Region::held_by`]), or holds no whole message of the
    /// reference's type, length, object and reply span, it stands for a message of its type cut off
    /// after its `obj_id`, which the host refuses and answers as its process waits for. `None` for a
    /// reference too short, or of a type no block holds ([`lies_in_block`]).
    pub(crate) fn message_in_block(&self, message: &Message) -> Option<Message> {
        let (r, _) = RgfxMessageInBlock::read_from_prefix(&message.bytes).ok()?;
        if !lies_in_block(r.message_type) {
            return None;
        }
        if let Some(whole) = self.whole_in_block(&r) {
            return Some(whole);
        }
        log::warn!(
            "ring 0 carried a MESSAGE_IN_BLOCK (seqno {}) that names no whole message of type \
             {:#x} in a block of its process's: refused",
            message.header.seqno,
            r.message_type
        );
        let header = RgfxMsgHeader::of(
            r.message_type,
            size_of::<RgfxMsgHeader>() + 8,
            r.header.seqno,
        );
        let mut bytes = header.as_bytes().to_vec();
        bytes.extend_from_slice(&r.obj_id.to_le_bytes());
        Some(Message { header, bytes })
    }

    /// The message `r` names ([`Self::message_in_block`]); `None` where it names no whole one.
    fn whole_in_block(&self, r: &RgfxMessageInBlock) -> Option<Message> {
        // The header and the `obj_id` every such message starts with.
        let least = size_of::<RgfxMsgHeader>() + 8;
        let length = usize::try_from(r.byte_length).ok()?;
        if !r.region_offset.is_multiple_of(8)
            || !r.byte_length.is_multiple_of(8)
            || length < least
            || r.byte_length > RGFX_MESSAGE_IN_BLOCK_MAX
        {
            return None;
        }
        let context = (r.obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32;
        let mut bytes = self.region.read_held(context, r.region_offset, length)?;
        let (mut header, _) = RgfxMsgHeader::read_from_prefix(&bytes).ok()?;
        let reply = match r.message_type {
            RGFX_CMD_ARGUMENT_LAYOUT => {
                let (m, _) = RgfxArgumentLayoutQuery::read_from_prefix(&bytes).ok()?;
                (m.reply_offset, m.reply_length)
            }
            _ => (0, 0),
        };
        if header.r#type != r.message_type
            || u64::from(header.size) != r.byte_length
            || bytes.get(least - 8..least)? != r.obj_id.to_le_bytes()
            || reply != (r.reply_offset, r.reply_length)
        {
            return None;
        }
        header.seqno = r.header.seqno;
        bytes[..size_of::<RgfxMsgHeader>()].copy_from_slice(header.as_bytes());
        Some(Message { header, bytes })
    }

    /// Whether every ring-0 message of context `context`'s through count `through` is carried out:
    /// taken by the control thread, and carried out by it or by the context's lane.
    fn carried_out(&self, context: u32, through: u64) -> bool {
        self.control_done.load(Ordering::Acquire) >= through && self.lanes.through(context, through)
    }

    /// A `SURFACE_DOWNLOAD` for the lane `key` of a block with nothing left to carry out on it,
    /// taken at reset count `epoch`, offered to the host here, on the control thread
    /// ([`Host::try_surface_download`]): `None` where the host carried it out, else `message`
    /// back, for the lane. The control thread alone hands the block's lane its jobs, so it stays
    /// with none until this returns, and every message of the block's before the download is
    /// carried out, as on the lane; nothing waits on the lanes for a download.
    fn download_here(&self, key: Key, message: Message, epoch: u64) -> Option<Message> {
        if message.header.r#type != RGFX_CMD_SURFACE_DOWNLOAD || !self.lanes.lane_idle(key) {
            return Some(message);
        }
        let Ok((download, _)) = RgfxSurfaceDownload::read_from_prefix(&message.bytes) else {
            return Some(message);
        };
        let answer = self.complete_answer(message.header.seqno, epoch, message.header.r#type);
        match self
            .host
            .try_surface_download(download.block_offset, answer)
        {
            Ok(()) => None,
            Err(_) => Some(message),
        }
    }

    /// The validated shape limits the control-thread copy to sixteen run descriptors.
    /// Full run validation, all waits, registration and the answer stay on the worker.
    fn offer_pages(&self, pages: RgfxSurfacePages, epoch: u64) -> bool {
        if self.ending() || self.epoch.load(Ordering::Acquire) != epoch {
            return false;
        }
        let Some(runs) = page_runs(&self.region, &pages) else {
            return false;
        };
        // Neither the lanes nor the submission ring is locked during the copy.
        // An end or reset observed here leaves the offer unpublished. A later reset
        // still invalidates the worker's settle and its answer in the usual way.
        if self.ending() || self.epoch.load(Ordering::Acquire) != epoch {
            return false;
        }
        let answer = self.pages_answer(pages.header.seqno, epoch, RGFX_SURFACE_PAGES_PRIVATE);
        if !self.host.try_hand_off_pages(&pages, runs, answer) {
            return false;
        }
        self.host.trace("r0pages", &[]);
        true
    }

    /// Hands `message`, taken at reset count `epoch`, ring 0's count through it `through`, to the
    /// lane `key` ([`lanes`]), starting one of ring 0's threads for the lane where it has none and
    /// none waits for a lane. Where no thread can be started, the lane's jobs are carried out
    /// here.
    fn hand(&self, key: Key, message: Message, through: u64, epoch: u64) {
        let hand = self.lanes.hand(key, message, through, epoch, self);
        let Hand::Start(index, key) = hand else {
            return;
        };
        let lanes = Arc::clone(&self.lanes);
        let shared = self.weak_self.get().cloned().unwrap_or_default();
        let started = crate::threads::spawn(lanes::thread_name(index), move || {
            serve_ring0(&lanes, &shared, index, key);
        });
        if let Err(e) = started {
            log::warn!(
                "{} could not be started ({e}): the messages of {key:?}'s lane are carried out on \
                 the control thread",
                lanes::thread_name(index)
            );
            self.lanes.unstarted(index, key);
            let shared = self.weak_self.get().cloned().unwrap_or_default();
            serve_lane(&self.lanes, &shared, key, None);
        }
    }

    /// Posts ring 0's `SUBMIT_ROOM` record on the control completion ring, for work begun at reset
    /// count `epoch`: the guest's posts waiting for room on ring 0 look again.
    fn post_room(&self, epoch: u64) {
        log::debug!(target: "reims_vgpu_graphics::room", "SUBMIT_ROOM posted for the control ring");
        self.post_waiting(&submit_room(), epoch);
    }

    /// Posts `message`, waiting for room ([`Room`]) while the device is not reset or ended,
    /// behind the answers handed over before it ([`Self::post_unwaiting`]). A post that waited is
    /// told to the host ([`RingDegradation::ControlPostWaited`]). One that finds no room while the
    /// device is quiesced waits no longer, as the guest that would make room may be stopped: it is
    /// handed over, and the quiesce posts it or is refused ([`Self::quiesce`]).
    fn post_waiting(&self, message: &[u8], epoch: u64) {
        if self.control_handing.load(Ordering::Acquire)
            && self.post_behind_control_handed(Some((message, epoch)))
        {
            return;
        }
        if !self.post_waiting_now(message, epoch) {
            self.hand_over_control(message, epoch);
        }
    }

    /// [`Self::post_waiting`] of `message` with no answer handed over before it. False, with
    /// nothing posted, where the ring has no room while the device is quiesced.
    fn post_waiting_now(&self, message: &[u8], epoch: u64) -> bool {
        let mut waited_since = None;
        loop {
            let seen = self.room.wakes();
            if self.post(message, epoch) != Post::NoRoom || self.ending() {
                if let Some(since) = waited_since {
                    self.post_waited(since);
                }
                return true;
            }
            if self.quiesced.load(Ordering::Acquire) {
                return false;
            }
            waited_since.get_or_insert_with(now_ns);
            self.room.wait(seen, self.room_poll());
        }
    }

    /// A post onto the control completion ring that waited for room since `since_ns`
    /// ([`now_ns`]) went on.
    fn post_waited(&self, since_ns: u64) {
        log::warn!(
            "a post onto the full control completion ring waited {:.1} ms for room",
            now_ns().saturating_sub(since_ns) as f64 / 1e6
        );
        self.host.ring_degraded(RingDegradation::ControlPostWaited);
    }

    /// The first post of a full spell of the control completion ring found no room for
    /// `message`, the guest having yet to take the messages `untaken`
    /// ([`Producer::untaken_types`]), the ring as `stands` says. The kext arms the ring right after
    /// each take, so an interrupt raised since the last take is the usual end: it went out, and no
    /// take followed it. With none since, and `armed` 0, the guest took and hasn't armed the ring
    /// again.
    fn control_ring_filled(
        &self,
        message: &[u8],
        untaken: &[(u32, u32)],
        stands: &ControlRingStands,
    ) {
        let ty = RgfxMsgHeader::read_from_prefix(message).map_or(0, |(header, _)| header.r#type);
        log::warn!(
            "the control completion ring is full: a message of type {ty:#x} found no room, and \
             ring 0's answers and events wait for the guest to take more; it has yet to take {} \
             ({stands})",
            named_untaken(untaken)
        );
        self.host.ring_degraded(RingDegradation::ControlRingFull);
    }

    /// A post onto the control completion ring found room again after a full spell of `full_ns`,
    /// in which `dropped` `VBLANK`s were dropped. A guest whose kernel stood still for a while
    /// has this line in its host's log, and one whose kernel stopped for good only the spell's
    /// first ([`Self::control_ring_filled`]).
    fn control_ring_goes_on(full_ns: u64, dropped: u64) {
        log::warn!(
            "the control completion ring has room again: it was full for {:.1} ms, with {dropped} \
             VBLANKs dropped",
            full_ns as f64 / 1e6
        );
    }

    /// How long a post waits for room before it looks again ([`ROOM_POLL`]).
    fn room_poll(&self) -> Duration {
        Duration::from_nanos(self.room_poll_ns.load(Ordering::Relaxed))
    }

    /// Posts `message` into the completion ring, for work begun at reset count `epoch`, and
    /// raises the ring's interrupt where the guest armed it, with no lock held. A full spell of
    /// the ring is told at its first post that finds no room
    /// ([`RingDegradation::ControlRingFull`]).
    fn post(&self, message: &[u8], epoch: u64) -> Post {
        self.post_held(self.completion.lock(), message, epoch, true)
    }

    /// [`Self::post`] of `message`, an event: what the device tells the guest unasked, and no
    /// answer a snapshot's quiesce waits for. It waits for the ring held elsewhere where `wait`,
    /// and else is [`Post::Busy`], as it is where an answer is handed over before it. It is
    /// [`Post::Busy`] while the device is quiesced too: the host that saves the VM may have
    /// written the ring's page by then, and the snapshot's count of the ring would hold an event
    /// the page does not, so the resumed guest would read what lay there before as events.
    fn post_event(&self, message: &[u8], epoch: u64, wait: bool) -> Post {
        if !wait && self.control_handing.load(Ordering::Acquire) {
            return Post::Busy;
        }
        let Some(completion) = lock_ring(&self.completion, wait) else {
            return Post::Busy;
        };
        // With the ring held, as [`Self::quiesce`] holds it once it has set the flag.
        if self.quiesced.load(Ordering::Acquire) {
            return Post::Busy;
        }
        self.post_held(completion, message, epoch, true)
    }

    /// [`Self::post`] onto the ring held as `completion`, let go of before the raise, which tells
    /// a full spell that begins at this post, or one that ended, only where `tells`: an answer
    /// that waits for nothing leaves the beginning to the control thread's post of it and the end
    /// to the next post that tells, so neither line is written on the platform's threads.
    fn post_held(
        &self,
        mut completion: MutexGuard<'_, Producer>,
        message: &[u8],
        epoch: u64,
        tells: bool,
    ) -> Post {
        if self.epoch.load(Ordering::Acquire) != epoch || !self.started() {
            return Post::Dropped;
        }
        let mut full_ended = None;
        self.control_seen.consumer(&self.region);
        let raise = match completion.post(&self.region, message) {
            Posted::Yes { raise } => {
                self.control_posted
                    .store(completion.produced(), Ordering::Release);
                self.control_full.store(false, Ordering::Relaxed);
                let since = self.control_full_since.load(Ordering::Relaxed);
                if tells && since != 0 {
                    self.control_full_since.store(0, Ordering::Relaxed);
                    full_ended = Some((
                        now_ns().saturating_sub(since),
                        self.control_full_dropped.load(Ordering::Relaxed),
                    ));
                }
                if raise {
                    self.control_seen.raised();
                }
                raise
            }
            Posted::NoRoom => {
                let began = tells && !self.control_full.swap(true, Ordering::Relaxed);
                // One whose end is not told yet goes on as the same.
                if began && self.control_full_since.load(Ordering::Relaxed) == 0 {
                    self.control_full_dropped.store(0, Ordering::Relaxed);
                    self.control_full_since.store(now_ns(), Ordering::Relaxed);
                }
                let full = began.then(|| {
                    let stands = (self.control_seen).stands(&self.region, completion.produced());
                    (completion.untaken_types(&self.region), stands)
                });
                drop(completion);
                if let Some((untaken, stands)) = full {
                    self.control_ring_filled(message, &untaken, &stands);
                }
                return Post::NoRoom;
            }
            Posted::Broken(broken) => {
                log::warn!(
                    kind:% = broken;
                    "the control completion ring is broken ({broken}): an event is dropped"
                );
                return Post::Dropped;
            }
        };
        drop(completion);
        let mut late = None;
        if let Ok((header, _)) = RgfxMsgHeader::read_from_prefix(message) {
            let raised = u64::from(raise);
            (self.host).trace("r0post", &[u64::from(header.r#type), header.seqno, raised]);
            if header.seqno != 0 {
                late = self.control_times.posted(header.seqno, now_ns());
            }
        }
        if raise {
            raise_through(&*self.host, RGFX_CONTROL_VECTOR);
        }
        if let Some((full_ns, dropped)) = full_ended {
            Self::control_ring_goes_on(full_ns, dropped);
        }
        if let Some((kind, took_ns)) = late {
            self.host.answer_late(kind, took_ns);
        }
        Post::Done
    }

    /// `CONTEXT_CLOSE` of `context` (the module doc), on its lane: its queues end, then
    /// the host drops its objects and gives `answer` once its command buffers have finished.
    pub(crate) fn close_context(&self, context: u32, answer: CompleteAnswer) {
        let (ended, serving): (Vec<Arc<QueueShared>>, Vec<Arc<QueueShared>>) = {
            let mut queues = self.queues.lock();
            let ended: Vec<Arc<QueueShared>> = queues
                .by_obj
                .values()
                .filter(|q| q.context == context)
                .cloned()
                .collect();
            for queue in &ended {
                queues.remove(queue);
            }
            let serving = (queues.serving.iter())
                .filter(|q| q.context == context)
                .cloned()
                .collect();
            (ended, serving)
        };
        // Each of its queues' threads that has not handed the host its destroy (a queue the
        // guest destroyed before the close among them) hands none from here, or has handed it
        // already: the host drops the queues with the context's objects below, and a destroy
        // handed after the close could reach a later process's queue of the same id once the
        // kext gives the number out again.
        for queue in &serving {
            *queue.context_closed.lock() = true;
        }
        // No ended queue's thread reads or writes its rings past this, so the kext may give
        // their blocks out again once the close is answered.
        for queue in &ended {
            queue.fence();
            self.unroute_routed(queue);
        }
        // Their threads waiting for ring 0 look again, and go.
        if !ended.is_empty() {
            self.gate.every();
        }
        // Every shared block it held is let go of as by its BLOCK_UNSHARE, so the block's
        // release, by whichever holder is last, waits for the context's command buffers as well:
        // the kext may let go of the context's wire of the block's pages before this close is
        // answered (a close it took for refused), and the other holders' wires go at that
        // release's answer. Those it alone held too: another holder's BLOCK_SHARE runs on that
        // holder's lane, which the close does not wait for, so it may come after this.
        for (offset, size) in self.region.revoke_context(context) {
            self.host.block_unshared(&RgfxBlockGrant {
                header: RgfxMsgHeader::of(RGFX_CMD_BLOCK_UNSHARE, size_of::<RgfxBlockGrant>(), 0),
                context,
                offset,
                size,
                ..RgfxBlockGrant::default()
            });
        }
        self.host.context_closed(context, answer);
        // At debug: reims-vgpu's own line of the close, at info, says what it let go of.
        log::debug!("context {context} closed");
    }

    /// `BLOCK_GRANT`: the region keeps the block as its context's, where it lies in the
    /// processes' part of the region (past the device info and the scanout, before the cursor),
    /// or in the scanout's span, which the kext grants to the context that draws the display into
    /// it.
    pub(crate) fn grant_block(&self, grant: &RgfxBlockGrant) {
        let end = self.region.size().saturating_sub(RGFX_CURSOR_SPAN);
        let grant_end = grant.offset.checked_add(grant.size);
        let within =
            |from: u64, to: u64| grant.offset >= from && grant_end.is_some_and(|e| e <= to);
        if !within(RGFX_CONTEXT_ALLOCATIONS_OFFSET, end)
            && !within(RGFX_ALLOCATIONS_OFFSET, RGFX_CONTEXT_ALLOCATIONS_OFFSET)
        {
            log::warn!(
                "a BLOCK_GRANT of {:#x} bytes at {:#x} lies outside the processes' blocks and the \
                 scanout: ignored",
                grant.size,
                grant.offset
            );
            return;
        }
        self.region.grant(grant.context, grant.offset, grant.size);
    }

    /// `BLOCK_SHARE` and `BLOCK_UNSHARE`: the region keeps, or ends, the context's hold of the
    /// shared block, where it lies in the processes' part of the region; the host is told of an
    /// unshare ([`Host::block_unshared`]).
    pub(crate) fn share_block(&self, share: &RgfxBlockGrant, holds: bool) {
        let end = self.region.size().saturating_sub(RGFX_CURSOR_SPAN);
        if share.offset < RGFX_CONTEXT_ALLOCATIONS_OFFSET
            || share.offset.checked_add(share.size).is_none_or(|e| e > end)
        {
            log::warn!(
                "a {} of {:#x} bytes at {:#x} lies outside the processes' blocks: ignored",
                if holds {
                    "BLOCK_SHARE"
                } else {
                    "BLOCK_UNSHARE"
                },
                share.size,
                share.offset
            );
            return;
        }
        if holds {
            self.region.share(share.context, share.offset, share.size);
        } else if self.region.unshare(share.context, share.offset, share.size) {
            // Only where it ended a hold: one the block's release or the context's close ended
            // first let the host wait for the context's buffers there already, and the block's
            // offset may be another block's by now.
            self.host.block_unshared(share);
        }
    }

    /// `SURFACE_PAGES` (`seqno`, taken at reset count `epoch`): its runs read out of its block
    /// for the host ([`Host::surface_pages`]), which answers it, where the block lies in the
    /// processes' blocks and its runs, whole, in the block, and `None`; else logged and
    /// [`RGFX_STATUS_INVALID_ARGUMENT`], with no view. `flags`: the message's
    /// `RGFX_SURFACE_PAGES_*`, 0 for one without them; `layout`: the surface's, where the message
    /// asks whether its block needs a device cache.
    pub(crate) fn surface_pages(
        &self,
        pages: &RgfxSurfacePages,
        flags: u32,
        layout: Option<RgfxSurfacePagesLayout>,
        seqno: u64,
        epoch: u64,
    ) -> Option<u32> {
        let Some(runs) = page_runs(&self.region, pages) else {
            log::warn!(
                "a SURFACE_PAGES of {} runs at {:#x} for the block of {:#x} bytes at {:#x} lies \
                 outside it: the block gets no view of its surface's pages",
                pages.run_count,
                pages.runs_offset,
                pages.block_size,
                pages.block_offset
            );
            return Some(RGFX_STATUS_INVALID_ARGUMENT);
        };
        let answer = self.pages_answer(seqno, epoch, flags);
        (self.host).surface_pages(pages, runs, flags, layout, answer);
        None
    }

    /// Both routes retain the negotiated reply format, including refusals.
    fn pages_answer(&self, seqno: u64, epoch: u64, flags: u32) -> CompleteAnswer {
        let mut answer = self.complete_answer(seqno, epoch, RGFX_CMD_SURFACE_PAGES);
        answer.pages = flags & RGFX_SURFACE_PAGES_PRIVATE != 0
            && self.driver_took(RGFX_FEATURE_IMPORT_ADDRESSES);
        answer.later =
            answer.pages && self.driver_took(u64::from(RGFX_FEATURE_IMPORT_ADDRESSES_LATER));
        answer
    }

    /// Whether a live queue's submission or completion ring lies in the `size` bytes at `offset`
    /// (a `BLOCK_RELEASE` of a block that holds one is refused).
    pub(crate) fn rings_in(&self, offset: u64, size: u64) -> bool {
        let end = offset.saturating_add(size);
        let meets = |at: u64, data: u32| {
            let ring_end = at.saturating_add(u64::from(RGFX_RING_HEADER_SIZE) + u64::from(data));
            at < end && offset < ring_end
        };
        self.queues.lock().by_obj.values().any(|q| {
            meets(q.create.submit_offset, q.create.submit_data_size)
                || meets(q.create.complete_offset, q.create.complete_data_size)
        })
    }

    /// A completion poster onto the control completion ring, for the replies of a ring-0 message
    /// taken at reset count `epoch`.
    pub(crate) fn control_poster(&self, epoch: u64) -> CompletionPoster {
        CompletionPoster {
            shared: self.weak_self.get().cloned().unwrap_or_else(Weak::new),
            queue: None,
            epoch,
        }
    }

    /// A doorbell write of `value`, a ring's id ([`Self::doorbell_value`]): wakes the control
    /// thread (ring id 0) or the service thread of the queue whose submission ring is at that
    /// region offset; an unknown id is ignored.
    fn ring_doorbell(&self, value: u64) {
        let (ring_id, asks) = self.doorbell_value(value);
        if ring_id == u64::from(RGFX_CONTROL_RING_ID) {
            self.wake.wake();
            self.room.wake();
            return;
        }
        if let Some(queue) = self.queues.lock().by_ring.get(&ring_id) {
            queue.rung(!asks);
        }
    }

    /// The ring a `DOORBELL` write of `value` rings, and whether the guest rang it for a buffer
    /// the device may answer at the doorbell: where the guest's driver took
    /// [`RGFX_FEATURE_DOORBELL_ASKS`], the write that holds [`RGFX_DOORBELL_ASKS`] alone, the rest
    /// of it the ring's id; otherwise any write, as before the feature.
    fn doorbell_value(&self, value: u64) -> (u64, bool) {
        if self.driver_took(RGFX_FEATURE_DOORBELL_ASKS) {
            let asks = u64::from(RGFX_DOORBELL_ASKS);
            (value & !asks, value & asks != 0)
        } else {
            (value, true)
        }
    }

    /// [`Self::ring_doorbell`], after the rung ring's next message is offered to the host on this
    /// thread: a command queue's, where the guest rang for a buffer that asks
    /// ([`Self::doorbell_value`], [`Self::answer_on_doorbell`]), or ring 0's, where it is a
    /// `SURFACE_DOWNLOAD` the host has carried out already ([`Self::download_on_doorbell`]).
    /// The queues' table, held elsewhere, is waited for as `ring_doorbell` waits for it, and
    /// nothing is offered.
    fn ring_taking(&self, value: u64) {
        let (ring_id, asks) = self.doorbell_value(value);
        if ring_id == u64::from(RGFX_CONTROL_RING_ID) {
            self.download_on_doorbell();
            self.wake.wake();
            self.room.wake();
            return;
        }
        let queue = match self.queues.try_lock() {
            Some(queues) => queues.by_ring.get(&ring_id).cloned(),
            None => return self.ring_doorbell(value),
        };
        if let Some(queue) = queue {
            if asks {
                self.answer_rung(&queue);
            }
            queue.rung(!asks);
        }
    }

    /// [`Self::answer_on_doorbell`] for a doorbell rung for a buffer that asks, counting what kept
    /// it from the host, or that it was answered, where the trip is timed ([`trip`]).
    fn answer_rung(&self, queue: &Arc<QueueShared>) {
        if let Err(kept) = self.answer_on_doorbell(queue) {
            trip::note(kept);
        }
    }

    /// A `DOORBELL_PAGE_BIND` write of `value` ([`RGFX_REG_DOORBELL_PAGE_BIND`]): binds its page to
    /// its context, or unbinds it for context 0, where the guest's driver took
    /// [`RGFX_FEATURE_DOORBELL_PAGES`]; ignored otherwise.
    fn bind_page(&self, value: u32) {
        if !self.driver_took(RGFX_FEATURE_DOORBELL_PAGES) {
            return;
        }
        let page = value & 0xff;
        let context = value >> RGFX_DOORBELL_PAGE_BIND_CONTEXT_SHIFT;
        let Some(bound) = self.pages.get(page as usize) else {
            return;
        };
        // SeqCst, as a route's look at its page is ([`Self::route`]): a queue routed on the page
        // meanwhile is seen below, or sees the page's new context and drops its route itself.
        if bound.swap(context, Ordering::SeqCst) == context {
            return;
        }
        if context != 0 && !self.pages_bound.swap(true, Ordering::Relaxed) {
            log::info!(
                "the guest binds its first doorbell page, {page}, to context {context}: its \
                 processes ring their queues at their pages"
            );
        }
        // The routes on the page of a context it is no longer bound to go, so the host wakes no
        // ring on the page but its new context's: the kext unbinds a page only once its context's
        // queues are gone, and a page bound again under live queues of its old context leaves
        // their doorbells to `DOORBELL`.
        let moved: Vec<Arc<QueueShared>> = self
            .queues
            .lock()
            .by_obj
            .values()
            .filter(|queue| {
                queue.route.load(Ordering::SeqCst) != 0
                    && queue.route_page.load(Ordering::Relaxed) == page
                    && queue.context != context
            })
            .cloned()
            .collect();
        for queue in moved {
            self.unroute(&queue);
        }
    }

    /// The doorbell page bound to `context`, where one is: a queue of the context's is routed
    /// there ([`Self::route`]).
    fn page_of(&self, context: u32) -> Option<u32> {
        if context == 0 || !self.driver_took(RGFX_FEATURE_DOORBELL_PAGES) {
            return None;
        }
        self.pages
            .iter()
            .position(|bound| bound.load(Ordering::Acquire) == context)
            .and_then(|page| u32::try_from(page).ok())
    }

    /// A write of `value` at `offset` in BAR 4 ([`Device::doorbell_write`]).
    fn page_doorbell(&self, offset: u64, value: u32) {
        let page_size = u64::from(RGFX_DOORBELL_PAGE_SIZE);
        let page = offset / page_size;
        let context = self
            .pages
            .get(usize::try_from(page).unwrap_or(usize::MAX))
            .map_or(0, |bound| bound.load(Ordering::Acquire));
        if context == 0 || !offset.is_multiple_of(page_size) {
            self.pages_dropped.fetch_add(1, Ordering::Relaxed);
            log::warn!(
                kind = "unbound";
                "a doorbell page write at {offset:#x} names no bound page's doorbell: dropped"
            );
            return;
        }
        let (ring_id, asks) = self.doorbell_value(u64::from(value));
        // The table tried first, as `ring_taking` tries it: held elsewhere, it is waited for, and
        // nothing is offered.
        let (queue, offer) = match self.queues.try_lock() {
            Some(queues) => (queues.by_ring.get(&ring_id).cloned(), true),
            None => (self.queues.lock().by_ring.get(&ring_id).cloned(), false),
        };
        let foreign = ring_id == u64::from(RGFX_CONTROL_RING_ID)
            || queue.as_ref().is_some_and(|queue| queue.context != context);
        if foreign {
            self.pages_dropped.fetch_add(1, Ordering::Relaxed);
            log::warn!(
                kind = "foreign";
                "doorbell page {page}, context {context}'s: a write of ring {ring_id:#x}, not one \
                 of the context's, is dropped"
            );
            return;
        }
        let Some(queue) = queue else {
            return;
        };
        if asks && offer {
            self.answer_rung(&queue);
        }
        queue.rung(!asks);
    }

    /// Marks `queue`'s submission ring walking while its service thread works on something other
    /// than its take ([`QueueClaim::let_go`]), where the device is started, the ring is not broken
    /// and the queue lives: whether it was marked.
    fn mark_walking(&self, queue: &QueueShared) -> bool {
        let submit = queue.submit.lock();
        if !self.started() || submit.broken || self.ending() || queue.ended() {
            return false;
        }
        submit.consumer.mark_walking(&self.region);
        true
    }

    /// Clears the walking mark of [`Self::mark_walking`] where the queue still lives: an ended queue's
    /// rings may be another process's block by now ([`QueueShared::fence`]).
    fn mark_awake(&self, queue: &QueueShared) {
        let submit = queue.submit.lock();
        if !queue.ended() {
            submit.consumer.awake(&self.region);
        }
    }

    /// Takes ring 0's next message on this thread, a doorbell's (the module doc), and answers it
    /// here, where it is a `SURFACE_DOWNLOAD` the host has carried out already
    /// ([`Host::surface_downloaded`]): its `COMPLETE` is posted, and the control vector raised
    /// with no lock held, before the doorbell write returns. Only where nothing need be waited
    /// for, and in ring 0's order, as the control thread would take it ([`Self::download_here`]):
    /// the device is started, not reset since the host was last told, and the ring not broken;
    /// the control thread sleeps with every answer of what it took posted (`asleep`), so the
    /// download is the next message after all it carried out, and no answer of its comes after
    /// this one; no answer given elsewhere waits to be posted ([`CompleteAnswer::answer`]); the
    /// block's lane has nothing left; the control completion ring has room; and
    /// each lock is tried, ring 0's take ([`Self::taking`]), the control submission ring's, the
    /// completion ring's and the lanes'.
    /// Otherwise the message stays, and the control thread, which the write wakes, takes it as
    /// it takes any. No buffer waits for a download's count (`backlog`: a download is no
    /// buffer's), so the queue gate is not told of it. Allocates and frees nothing.
    fn download_on_doorbell(&self) {
        let raise = {
            // Not while a queue's thread takes ring 0 ([`Self::take_for`]), whose message in
            // flight comes before the download.
            let Some(_taking) = self.taking.try_lock() else {
                return;
            };
            let Some(mut submit) = self.submit.try_lock() else {
                return;
            };
            if !submit.asleep
                || !self.started()
                || submit.broken
                || self.ending()
                || self.reset_owed.load(Ordering::Acquire)
                // Its answer goes behind the answers handed over, which the control thread posts.
                || self.control_handing.load(Ordering::Acquire)
            {
                return;
            }
            let epoch = self.epoch.load(Ordering::Acquire);
            let mut words = [0u64; size_of::<RgfxSurfaceDownload>().div_ceil(8)];
            let bytes = words.as_mut_bytes();
            let Ok(Some(header)) = submit.consumer.peek_into(&self.region, bytes) else {
                return;
            };
            if header.r#type != RGFX_CMD_SURFACE_DOWNLOAD || header.size as usize > bytes.len() {
                return;
            }
            let Ok((download, _)) = RgfxSurfaceDownload::read_from_prefix(bytes) else {
                return;
            };
            if self.lanes.try_lane_idle(Key::Block(download.block_offset)) != Some(true) {
                return;
            }
            let Some(mut completion) = self.completion.try_lock() else {
                return;
            };
            // As a post checks it ([`Self::post_held`]): a reset under way drops the answer.
            if self.epoch.load(Ordering::Acquire) != epoch || !self.started() {
                return;
            }
            let answer = RgfxComplete {
                header: RgfxMsgHeader::of(
                    RGFX_EVT_COMPLETE,
                    size_of::<RgfxComplete>(),
                    header.seqno,
                ),
                status: RGFX_STATUS_OK,
                reserved_14: 0,
            };
            if !completion.has_room(&self.region, answer.as_bytes().len())
                || !self.host.surface_downloaded(download.block_offset)
            {
                return;
            }
            submit.consumer.take_header(&self.region, &header);
            let through = submit.consumer.consumed();
            submit.backlog.took_unowned(through);
            self.control_done.store(through, Ordering::Release);
            self.control_seen.consumer(&self.region);
            let raise = match completion.post(&self.region, answer.as_bytes()) {
                Posted::Yes { raise } => raise,
                Posted::NoRoom | Posted::Broken(_) => false,
            };
            if raise {
                self.control_seen.raised();
            }
            raise
        };
        if raise {
            raise_through(&*self.host, RGFX_CONTROL_VECTOR);
        }
    }

    /// Offers the host `queue`'s next message on this thread, a doorbell's (the module doc), where
    /// it is a `COMMAND_BUFFER` that asks for its `CB_SUBMITTED` as its last op, or the first such
    /// behind at most [`DOORBELL_BUFFERS`] less one `COMMAND_BUFFER`s that do not, with those: of
    /// at most [`DOORBELL_MESSAGE_MAX`] bytes together, where none answered is
    /// left for the service thread to take, the device is started and the queue lives, and nothing
    /// need be waited for: `queue`'s `consuming`, its submission ring and the control submission
    /// ring are each free, at most
    /// [`DOORBELL_READS`] of ring 0's messages are left to read, which ring 0's index has room for,
    /// and the control thread has carried out every ring-0 message the buffers wait for, as the
    /// service thread waits for before it hands a buffer over. The messages stay on the ring (but
    /// for pads before the first, which carry nothing), copied onto this thread's stack for the
    /// host; where the host gives them their places, the service thread, which takes them next,
    /// hands them over waiting for ring 0 no more. Allocates nothing. `Err` where nothing was
    /// offered, with what kept the buffer that asks from the host.
    fn answer_on_doorbell(&self, queue: &Arc<QueueShared>) -> Result<(), trip::Count> {
        let mut consuming = (queue.consuming.try_lock()).ok_or(trip::Count::AskTaking)?;
        if consuming.is_some() {
            return Err(trip::Count::AskBehind);
        }
        let submit = (queue.submit.try_lock()).ok_or(trip::Count::AskTaking)?;
        if !self.started() || submit.broken || self.ending() || queue.ended() {
            return Err(trip::Count::AskTaking);
        }
        let mut words = [0u64; DOORBELL_MESSAGE_MAX / 8];
        let bytes = words.as_mut_bytes();
        // Each buffer's header, the end of its bytes in `bytes` and its message's on the ring.
        let mut found = [(RgfxMsgHeader::default(), 0, 0); DOORBELL_BUFFERS];
        let (mut count, mut used, mut at) = (0, 0, submit.consumer.consumed());
        loop {
            let Ok(Some(header)) =
                (submit.consumer).look_into(&self.region, &mut at, &mut bytes[used..])
            else {
                return Err(match count {
                    0 => trip::Count::AskTaking,
                    _ => trip::Count::AskPlain,
                });
            };
            let size = header.size as usize;
            if header.r#type != RGFX_CMD_COMMAND_BUFFER || size > bytes.len() - used {
                return Err(trip::Count::AskLong);
            }
            let message = &bytes[used..used + size];
            used += size;
            found[count] = (header, used, at);
            count += 1;
            let ops = message.get(RGFX_COMMAND_BUFFER_OPS_OFFSET as usize..);
            if ops.is_some_and(ends_in_ask) {
                break;
            }
            if count == DOORBELL_BUFFERS {
                return Err(trip::Count::AskPlain);
            }
        }
        let found = &found[..count];
        // The order the service thread keeps (`take_queue_messages`), read after the looks, of as
        // much of ring 0 as a doorbell reads.
        {
            let mut control = (self.submit.try_lock()).ok_or(trip::Count::AskGate)?;
            let control = &mut *control;
            if !control.backlog.room_for(DOORBELL_READS) {
                return Err(trip::Count::AskGate);
            }
            let done = self.control_done.load(Ordering::Acquire);
            let read = (control.backlog).read(
                &control.consumer,
                &self.region,
                |context, through| {
                    done >= through && self.lanes.try_through(context, through) == Some(true)
                },
                DOORBELL_READS,
            );
            if !read
                || done < control.backlog.waits_for(queue.context)
                || (self.lanes).try_through(queue.context, control.backlog.own(queue.context))
                    != Some(true)
            {
                return Err(trip::Count::AskGate);
            }
        }
        // The host may raise inside its answer, which waits for no lock a call of the device's
        // waits for (a reset fences the ring): the queue's claim alone is held there, as around
        // the service thread's hand-overs.
        drop(submit);
        let poster = self.queue_poster(queue);
        let mut messages: [&[u8]; DOORBELL_BUFFERS] = [&[]; DOORBELL_BUFFERS];
        let mut from = 0;
        for (message, (header, end, _)) in messages.iter_mut().zip(found) {
            queue.begun(header);
            *message = &bytes[from..*end];
            from = *end;
        }
        let placed = (self.host).answer_command_buffer(&poster, &messages[..count]);
        if let Some((_, _, through)) = placed.checked_sub(1).and_then(|last| found.get(last)) {
            *consuming = Some(*through);
        }
        Ok(())
    }

    /// A `QUEUE_CREATE`'s ring pair, where its parameters are valid: each data ring a power of two
    /// no smaller than [`MIN_QUEUE_RING_DATA`], each ring 8-aligned in the guest's allocations and
    /// within the region, the two not overlapping, and each whole in one block the queue's context
    /// holds ([`Region::held_by`]), as the kext checked: the host posts its completions there and
    /// reads its counts, which must be the process's own memory, not another's or the scanout's.
    /// `None` where any is refused, so the queue is refused.
    fn validate_rings(&self, q: &RgfxQueueCreate) -> Option<(RingAt, RingAt)> {
        let submit_data = u64::from(q.submit_data_size);
        let complete_data = u64::from(q.complete_data_size);
        if !submit_data.is_power_of_two() || !complete_data.is_power_of_two() {
            return None;
        }
        if submit_data < MIN_QUEUE_RING_DATA || complete_data < MIN_QUEUE_RING_DATA {
            return None;
        }
        if !q.submit_offset.is_multiple_of(8) || !q.complete_offset.is_multiple_of(8) {
            return None;
        }
        if q.submit_offset < RGFX_ALLOCATIONS_OFFSET || q.complete_offset < RGFX_ALLOCATIONS_OFFSET
        {
            return None;
        }
        let header = u64::from(RGFX_RING_HEADER_SIZE);
        let submit_span = header + submit_data;
        let complete_span = header + complete_data;
        if !self.region.contains(q.submit_offset, submit_span)
            || !self.region.contains(q.complete_offset, complete_span)
        {
            return None;
        }
        // The two rings must not overlap each other.
        let (s0, s1) = (q.submit_offset, q.submit_offset + submit_span);
        let (c0, c1) = (q.complete_offset, q.complete_offset + complete_span);
        if s0 < c1 && c0 < s1 {
            return None;
        }
        let context = (q.obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32;
        if !self.region.held_by(context, q.submit_offset, submit_span)
            || !self
                .region
                .held_by(context, q.complete_offset, complete_span)
        {
            return None;
        }
        Some((
            RingAt {
                header: q.submit_offset,
                data_size: submit_data,
            },
            RingAt {
                header: q.complete_offset,
                data_size: complete_data,
            },
        ))
    }

    /// `QUEUE_CREATE` (the module doc), taken at reset count `epoch` with its tail's `flags` (0
    /// where it has none): makes a command queue's own submission+completion ring pair and starts
    /// its service thread, where the flags are ones the host carries out for the features the
    /// driver took and the ring parameters are valid; the status its `COMPLETE` carries. A queue
    /// made is told to the host before this returns ([`Host::queue_made`]), which is all of the
    /// host's it waits for; it waits for no thread of the device's.
    pub(crate) fn create_queue(
        &self,
        q: &RgfxQueueCreate,
        tail: RgfxQueueCreateFlags,
        epoch: u64,
    ) -> u32 {
        let flags = tail.flags;
        let refused_flags = flags & !self.queue_flags_allowed();
        if refused_flags != 0 {
            log::warn!(
                "queue {:#x}: it asks for flags {refused_flags:#x}, which the host does not \
                 carry out or whose feature the driver did not take, so it is refused",
                q.obj_id
            );
            return RGFX_STATUS_INVALID_ARGUMENT;
        }
        // Metal's queue holds at least one command buffer (the runtime refuses a queue of none,
        // metal2vulkan-runtime's `Device::new_command_queue`); any count of 32 bits but 0 is
        // the guest's.
        let max_command_buffer_count = if flags & RGFX_QUEUE_COUNT != 0 {
            if tail.max_command_buffer_count == 0 {
                log::warn!(
                    "queue {:#x}: its create carries a maxCommandBufferCount of 0, so it is \
                     refused",
                    q.obj_id
                );
                return RGFX_STATUS_INVALID_ARGUMENT;
            }
            tail.max_command_buffer_count
        } else {
            0
        };
        let Some((submit_at, complete_at)) = self.validate_rings(q) else {
            log::warn!(
                "queue {:#x}: its ring parameters are refused (submit {:#x}/{}, complete \
                 {:#x}/{}; a ring must lie whole in one block of its process's)",
                q.obj_id,
                q.submit_offset,
                q.submit_data_size,
                q.complete_offset,
                q.complete_data_size
            );
            return RGFX_STATUS_INVALID_ARGUMENT;
        };
        let Some(me) = self.weak_self.get().and_then(Weak::upgrade) else {
            return RGFX_STATUS_INVALID_ARGUMENT;
        };
        let Some(wake) = Wake::new() else {
            log::error!("queue {:#x}: no wake pipe; it is refused", q.obj_id);
            return RGFX_STATUS_INVALID_ARGUMENT;
        };
        // A guest that rings an asking buffer's doorbell apart from the rest lets the host take
        // the rest where it runs nothing of the device's ([`Host::route_doorbell`]).
        let bell = if self.driver_took(RGFX_FEATURE_DOORBELL_ASKS) {
            wake::bell()
        } else {
            None
        };
        // Take the ring headers as the guest left them: it zeroes both before the create, and may
        // publish its first command buffer on the submission ring before the host gets here (the
        // create rides ring 0, the buffer the queue's own). A reset here would clear that producer
        // count and lose the buffer, and the guest, seeing `consumer_idle` 0, rang no doorbell for
        // it. The service thread takes what is published before it first sleeps, and sets
        // `consumer_idle` itself when it does.
        let consumer = Consumer::new(submit_at);
        let mut producer = Producer::new(complete_at);
        if flags & RGFX_QUEUE_QUIET_SCHEDULED != 0 {
            producer.set_quiet();
        }
        let queue = Arc::new(QueueShared {
            obj_id: q.obj_id,
            context: (q.obj_id >> RGFX_CONTEXT_OBJ_ID_SHIFT) as u32,
            create: *q,
            flags,
            max_command_buffer_count,
            epoch,
            ring_id: q.submit_offset,
            vector: q.vector,
            submit: Mutex::new(Submit {
                consumer,
                broken: false,
                backlog: Backlog::default(),
                asleep: false,
            }),
            taken_seqno: AtomicU64::new(0),
            taken_buffer_seqno: AtomicU64::new(0),
            consuming: Mutex::new(None),
            complete: Mutex::new(producer),
            room: Room::default(),
            full: AtomicBool::new(false),
            untold: Mutex::new(Untold::default()),
            handed: Mutex::new(Handed::default()),
            handing: AtomicBool::new(false),
            wake,
            bell,
            route: AtomicU64::new(0),
            route_page: AtomicU32::new(u32::MAX),
            routing: Mutex::new(()),
            route_asked: AtomicBool::new(false),
            bells_before_route: AtomicU64::new(0),
            ending: AtomicBool::new(false),
            context_closed: Mutex::new(false),
            trip: trip::Queue::default(),
        });
        let ended: Vec<Arc<QueueShared>> = {
            let mut queues = self.queues.lock();
            // A reset since the create was taken ended every queue: this one is not made.
            if self.epoch.load(Ordering::Acquire) != epoch {
                return RGFX_STATUS_REFUSED;
            }
            // A re-open under the same queue id or ring offset ends the old one first.
            let ended: Vec<Arc<QueueShared>> = [
                queues.by_obj.get(&q.obj_id).cloned(),
                queues.by_ring.get(&q.submit_offset).cloned(),
            ]
            .into_iter()
            .flatten()
            .collect();
            for old in &ended {
                queues.remove(old);
            }
            queues.by_obj.insert(q.obj_id, Arc::clone(&queue));
            queues.by_ring.insert(q.submit_offset, Arc::clone(&queue));
            queues.serving.push(Arc::clone(&queue));
            ended
        };
        for old in &ended {
            old.fence();
            self.unroute_routed(old);
        }
        if !ended.is_empty() {
            self.gate.every();
        }
        let service = Arc::clone(&queue);
        // The service thread waits here until the host has been told of the queue: the guest may have
        // published the first buffer already, and a host handed it before would keep what it makes
        // for the queue's ring without the queue's record of what the ring has published. It waits
        // with no lock of the device's or of the ring's held, and this thread never waits for it.
        let announcement = Arc::new(Mutex::new(()));
        let announced = announcement.lock();
        let service_announcement = Arc::clone(&announcement);
        let started = crate::threads::spawn(
            format!("reims-vgpu.graphics-queue-{:#x}", q.obj_id),
            move || {
                drop(service_announcement.lock());
                me.queue_service(&service);
            },
        );
        if started.is_err() {
            {
                let mut queues = self.queues.lock();
                queues.remove(&queue);
                queues.serving.retain(|q| !Arc::ptr_eq(q, &queue));
            }
            self.unroute(&queue);
            log::error!("queue {:#x}: no service thread; it is refused", q.obj_id);
            return RGFX_STATUS_INVALID_ARGUMENT;
        }
        // Before the answer: a buffer of another queue may name this one's from then on. Its
        // doorbell's route is its service thread's to take ([`Self::queue_service`]).
        self.host.queue_made(&self.queue_poster(&queue));
        drop(announced);
        RGFX_STATUS_OK
    }

    /// Has the host route `queue`'s plain doorbell into its bell ([`Host::route_doorbell`]), where
    /// it has one, while the device routes fewer than [`MAX_DOORBELL_ROUTES`]. A queue past them,
    /// or whose route the host refuses, keeps its doorbell on the device's write, as every queue
    /// had it, and the first of each is logged, the rest counted. A queue ended meanwhile drops
    /// the route it took at once.
    fn route(&self, queue: &QueueShared) {
        debug_assert!(
            Routing::held() || HostCall::inside(),
            "queue {:#x}'s route asked for holding no routing, outside a host's call",
            queue.obj_id
        );
        let Some(bell) = &queue.bell else {
            return;
        };
        // A queue that ended before its route was asked for takes none: its ender, holding
        // [`QueueShared::routing`] after the end, found none to drop.
        if queue.ended() {
            return;
        }
        // The guest writes a ring's id as 32 bits: a ring past them is never rung.
        let Ok(ring_id) = u32::try_from(queue.ring_id) else {
            return;
        };
        // On its context's doorbell page where it has one, which its process writes.
        let at = (self.page_of(queue.context)).map_or(DoorbellAt::Register, DoorbellAt::Page);
        if self
            .routes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < MAX_DOORBELL_ROUTES).then_some(n + 1)
            })
            .is_err()
        {
            log::warn!(
                kind = "full";
                "queue {:#x}: the device routes {MAX_DOORBELL_ROUTES} queues' doorbells to the \
                 host already, so this one's runs on the guest's vCPU", queue.obj_id
            );
            return;
        }
        let route = self.last_route.fetch_add(1, Ordering::AcqRel) + 1;
        if !self
            .host
            .route_doorbell(route, at, ring_id, wake::raw(bell))
        {
            self.routes.fetch_sub(1, Ordering::AcqRel);
            log::warn!(
                kind = "refused";
                "queue {:#x}: the host refused its doorbell's route, so its doorbell runs on the \
                 guest's vCPU", queue.obj_id
            );
            return;
        }
        queue.route_page.store(
            match at {
                DoorbellAt::Register => u32::MAX,
                DoorbellAt::Page(page) => page,
            },
            Ordering::Relaxed,
        );
        // SeqCst, as the end's store is ([`QueueShared::end`]) and a bind's ([`Self::bind_page`]):
        // a queue that ended meanwhile, or a page bound to another context, is seen here, or its
        // ender or binder sees the route.
        queue.route.store(route, Ordering::SeqCst);
        let moved = match at {
            DoorbellAt::Register => false,
            DoorbellAt::Page(page) => {
                self.pages[page as usize].load(Ordering::SeqCst) != queue.context
            }
        };
        if moved || queue.ending.load(Ordering::SeqCst) {
            self.unroute(queue);
            // The route landed after the queue's end (a reset's, whose thread may hold the host's
            // lock and so takes no [`QueueShared::routing`]) or its page's bind to another
            // context: a doorbell of its ring written before the drop reached this queue's bell,
            // which no thread serves now. The queue serving the ring now (one the guest made again
            // over it after the reset) looks at its ring, and takes what that doorbell rang for.
            self.wake_ring(queue.ring_id);
        }
    }

    /// Wakes the queue serving ring `ring_id` now, where one does: it takes what the guest
    /// published on its ring.
    fn wake_ring(&self, ring_id: u64) {
        let queue = self.queues.lock().by_ring.get(&ring_id).cloned();
        if let Some(queue) = queue {
            queue.wake.wake();
        }
    }

    /// After `ended`'s route was asked for, the queue ended meanwhile: the queue serving its ring
    /// now (one the guest made again over it after a reset) has its route asked for again where
    /// it holds one. The host may have let the ended queue's late route replace it (a route of a
    /// ring at a place replaces the one there) before that route's drop ([`Self::route`]) took it,
    /// which would leave the new queue's doorbells on the device's write for its life.
    fn route_again(&self, ended: &Arc<QueueShared>) {
        let queue = self.queues.lock().by_ring.get(&ended.ring_id).cloned();
        let Some(queue) = queue.filter(|queue| !Arc::ptr_eq(queue, ended)) else {
            return;
        };
        let _routing = queue.take_routing();
        if queue.route.load(Ordering::SeqCst) != 0 {
            self.unroute(&queue);
            self.route(&queue);
        }
    }

    /// Drops the route of `queue`'s doorbell the host took ([`Host::unroute_doorbell`]), once,
    /// where it took one; called once the queue has ended, or to route it again
    /// ([`Self::route_again`]).
    fn unroute(&self, queue: &QueueShared) {
        let route = queue.route.swap(0, Ordering::SeqCst);
        if route != 0 {
            let at = match queue.route_page.load(Ordering::Relaxed) {
                u32::MAX => DoorbellAt::Register,
                page => DoorbellAt::Page(page),
            };
            // A routed ring's id is 32 bits ([`Self::route`]).
            self.host.unroute_doorbell(route, at, queue.ring_id as u32);
            self.routes.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// [`Self::unroute`] on a lane, once its service thread's route of `queue` under way is
    /// taken or refused ([`QueueShared::routing`]): the route goes before the lane's next job, so
    /// a queue the guest makes again over the same ring gets every write of its own. It may wait
    /// for the host's lock, as the route does; a lane holds no lock of the device's here.
    fn unroute_routed(&self, queue: &QueueShared) {
        let _routed = queue.take_routing();
        self.unroute(queue);
    }

    /// Ends and forgets the queue `obj_id`'s per-queue service, where it has one (an
    /// `OBJECT_DESTROY` of it); false where `obj_id` is no queue's.
    pub(crate) fn destroy_queue(&self, obj_id: u64) -> bool {
        let queue = {
            let mut queues = self.queues.lock();
            let Some(queue) = queues.by_obj.get(&obj_id).cloned() else {
                return false;
            };
            queues.remove(&queue);
            queue
        };
        // Its rings are no longer a live queue's (`rings_in`): nothing touches them past this.
        queue.fence();
        self.unroute_routed(&queue);
        // Its thread, where it waits for ring 0, looks again and goes.
        self.gate.every();
        true
    }

    /// The answer ring-0 command `seqno` of type `kind`, taken at reset count `epoch`, owes
    /// ([`CompleteAnswer`]).
    pub(crate) fn complete_answer(&self, seqno: u64, epoch: u64, kind: u32) -> CompleteAnswer {
        CompleteAnswer {
            shared: self.weak_self.get().cloned().unwrap_or_else(Weak::new),
            seqno,
            epoch,
            pages: false,
            later: false,
            asked: Asked::now(kind),
            _owed: None,
            _counted: OwedAnswer::of(&self.answers_owed),
        }
    }

    /// The answer `PRESENT_SURFACE` `seqno` of display `display`, taken at reset count `epoch`,
    /// owes ([`Self::complete_answer`]): counted in the display's presents owed until it is
    /// given or dropped, and its refresh thread woken where it waits with no timer, as the host
    /// gives it at a refresh of the display ([`Host::refreshed`]), which the display has after
    /// the present however soon the host gives it ([`Display::presented`]).
    pub(crate) fn present_answer(&self, display: u32, seqno: u64, epoch: u64) -> CompleteAnswer {
        let mut answer = self.complete_answer(seqno, epoch, RGFX_CMD_PRESENT_SURFACE);
        if let Some(shown) = self.displays.get(display as usize) {
            shown.owed.fetch_add(1, Ordering::AcqRel);
            answer._owed = Some(OwedPresent(Arc::clone(&shown.owed)));
            shown.presented();
        }
        answer
    }

    /// The answer `POOL_TAKE` `seqno`, taken at reset count `epoch`, owes ([`PoolAnswer`]).
    pub(crate) fn pool_answer(&self, seqno: u64, epoch: u64) -> PoolAnswer {
        PoolAnswer {
            shared: self.weak_self.get().cloned().unwrap_or_else(Weak::new),
            seqno,
            epoch,
            asked: Asked::now(RGFX_CMD_POOL_TAKE),
            _counted: OwedAnswer::of(&self.answers_owed),
        }
    }

    /// The answer `PRIVATE_TAKE` `seqno`, taken at reset count `epoch`, owes ([`PrivateAnswer`]).
    pub(crate) fn private_answer(&self, seqno: u64, epoch: u64) -> PrivateAnswer {
        PrivateAnswer {
            shared: self.weak_self.get().cloned().unwrap_or_else(Weak::new),
            seqno,
            epoch,
            asked: Asked::now(RGFX_CMD_PRIVATE_TAKE),
            _counted: OwedAnswer::of(&self.answers_owed),
        }
    }

    /// A completion poster onto `queue`'s completion ring, held by its service thread (the module
    /// doc and [`CompletionPoster`]).
    fn queue_poster(&self, queue: &Arc<QueueShared>) -> CompletionPoster {
        CompletionPoster {
            shared: self.weak_self.get().cloned().unwrap_or_else(Weak::new),
            queue: Some((Arc::downgrade(queue), queue.obj_id)),
            epoch: queue.epoch,
        }
    }

    /// A queue's service thread (the module doc): it takes the queue's submission ring with the
    /// control thread's `consumer_idle` handshake, hands each message to the host, and sleeps on
    /// the queue's own wake, woken by its doorbell or its end.
    fn queue_service(&self, queue: &Arc<QueueShared>) {
        let poster = self.queue_poster(queue);
        // The host makes the queue's handle first, so a command buffer on it can name it.
        self.host.metal_message(&poster, &queue.create_message());
        // Then its doorbell's route, which may wait for the host's lock (QEMU's BQL): here, so the
        // create's answer and its lane wait for none of it. Until the host takes the route, the
        // guest's doorbells come through the device's write.
        {
            let _routing = queue.take_routing();
            self.route(queue);
            queue.route_asked.store(true, Ordering::Release);
        }
        if queue.ended() {
            self.route_again(queue);
        }
        if queue.bell.is_some() {
            let routed = queue.route.load(Ordering::SeqCst) != 0;
            let bells = queue.bells_before_route.load(Ordering::Relaxed);
            self.host.queue_routed(routed, bells);
        }
        self.queue_served(queue, &poster);
    }

    /// A queue's service from its host's handle on, made at its create or by a load: its loop,
    /// then its end.
    fn queue_served(&self, queue: &Arc<QueueShared>, poster: &CompletionPoster) {
        self.queue_loop(queue, poster);
        // Nothing is posted onto its ring any more: what follows the records handed over is run.
        self.close_handed(queue);
        // A closed queue's handle goes with it (a process's other objects go at its context's
        // close). Nothing is posted for it: the queue has ended. A reset's queue's goes with the
        // host's reset ([`Host::device_reset`]), and one whose context's close was carried out
        // first went with the context's objects: its destroy is handed before that close reaches
        // the host, or not at all ([`QueueShared::context_closed`]).
        {
            let context_closed = queue.context_closed.lock();
            if !*context_closed
                && !self.ending()
                && self.epoch.load(Ordering::Acquire) == queue.epoch
            {
                let destroy = RgfxObjectDestroy {
                    header: RgfxMsgHeader::of(
                        RGFX_CMD_OBJECT_DESTROY,
                        size_of::<RgfxObjectDestroy>(),
                        0,
                    ),
                    obj_id: queue.obj_id,
                };
                self.host.metal_message(poster, destroy.as_bytes());
            }
        }
        self.queues
            .lock()
            .serving
            .retain(|q| !Arc::ptr_eq(q, queue));
    }

    /// The loop of a queue's service thread: take, then sleep, until the queue or the device ends.
    fn queue_loop(&self, queue: &Arc<QueueShared>, poster: &CompletionPoster) {
        while !self.ending() && !queue.ended() {
            if self.quiesced.load(Ordering::Acquire) {
                queue.wake.sleep_for(None, Some(Duration::from_millis(20)));
                continue;
            }
            // The records handed over to it, posted first, as far as its ring has room: those
            // left wait for its next look, while it takes the guest's buffers meanwhile.
            if queue.handing.load(Ordering::Acquire) {
                self.post_handed(queue);
            }
            self.tell_queue_ring(queue);
            self.take_queue_messages(queue, poster, None);
            let idle = {
                let submit = queue.submit.lock();
                if !self.started() || submit.broken || queue.ended() {
                    false
                } else if submit.consumer.sleep_or_pending(&self.region) {
                    continue;
                } else {
                    true
                }
            };
            if self.ending() || queue.ended() {
                break;
            }
            // On its bell too, which the host makes readable for a doorbell it routes: the
            // writes it holds wake the thread once, and the take finds every buffer they rang for.
            // With records handed over left, it looks again after the device's poll, as a post
            // waiting for room does: the guest's take of its completions rings nothing.
            let poll = queue
                .handing
                .load(Ordering::Acquire)
                .then(|| self.room_poll());
            let woke = queue
                .wake
                .sleep_for(queue.bell.as_ref().map(wake::raw), poll);
            if trip::on() {
                trip::count(trip::Count::Sleeps);
                trip::add(trip::Count::Bells, woke.bells);
                queue.trip.woke(now_ns());
            }
            // A doorbell may follow the guest's take of completions, as the control thread's
            // may: a routed one rings nothing of the device's but the bell.
            queue.room.wake();
            if idle {
                // An ended queue's rings may be another process's block by now (`fence`).
                let submit = queue.submit.lock();
                if !queue.ended() {
                    submit.consumer.awake(&self.region);
                }
            }
        }
    }

    /// Takes and hands to the host every message the guest has published on `queue`'s submission
    /// ring, while the device is started and the ring is not broken. Each message is taken with
    /// the ring held and handed over with only the queue's `consuming` held, which the host may
    /// let go once a `COMMAND_BUFFER` is begun ([`QueueClaim`]); the completion the host owes is
    /// posted onto the queue's completion ring through `poster`, from the GPU's thread. A
    /// quiesce waits until `by` for the thread that hands one over: false, with nothing taken,
    /// where `by` came first.
    fn take_queue_messages(
        &self,
        queue: &Arc<QueueShared>,
        poster: &CompletionPoster,
        by: Option<u64>,
    ) -> bool {
        let Some(mut consuming) = lock_by(&queue.consuming, by) else {
            return false;
        };
        // Where the guest stamps its buffers ([`guest_times`]): when this thread came back to the
        // ring after the buffer it handed over before, on the host's clock; 0 before its first.
        let guest_times = self.driver_took(RGFX_FEATURE_GUEST_TIMES);
        let timed = trip::on();
        let mut ring_free_ns = 0;
        loop {
            let (next, through, room, taken_ns) = {
                let mut submit = queue.submit.lock();
                if !self.started() || submit.broken || self.ending() || queue.ended() {
                    return true;
                }
                let next = submit.consumer.next(&self.region);
                // The buffer's take, before it waits at the gate.
                let taken_ns = if guest_times || timed { now_ns() } else { 0 };
                // A commit waiting for room: after this take, a doorbell's thread's before it, or
                // the last, where the ring is empty.
                let room = next.is_ok() && submit.consumer.room_wanted(&self.region);
                if let Ok(Some(message)) = &next {
                    queue.took(message.header.seqno, message.header.r#type);
                }
                if let Err(broken) = &next {
                    log::error!(
                        kind:% = broken;
                        "queue {:#x}'s submission ring is broken ({broken}): it takes nothing \
                         more until the device is reset", queue.obj_id
                    );
                    submit.broken = true;
                }
                (next, submit.consumer.consumed(), room, taken_ns)
            };
            // Told with nothing held, on the queue's completion ring.
            if room {
                log::debug!(
                    target: "reims_vgpu_graphics::room",
                    "SUBMIT_ROOM posted for queue {:#x}'s submission ring", queue.obj_id
                );
                self.post_queue_waiting(queue, &submit_room(), queue.epoch);
            }
            let message = match next {
                Ok(Some(message)) if is_command_buffer(message.header.r#type) => message,
                // The first ops of a buffer still encoded: they name what ring 0 made before
                // them, so they wait for it below as a buffer does.
                Ok(Some(message))
                    if message.header.r#type == RGFX_CMD_COMMAND_BUFFER_PIECE
                        && self.driver_took_ext(RGFX_FEATURE_EXT_COMMAND_BUFFER_PIECES) =>
                {
                    message
                }
                // A thread waits for a buffer of the queue handed over before it to be
                // scheduled: handed to the host at once, with the queue's claim held, as the
                // buffer it names is begun.
                Ok(Some(message)) if message.header.r#type == RGFX_CMD_SCHEDULED_ASK => {
                    self.host.scheduled_ask(poster, &message.bytes);
                    continue;
                }
                Ok(Some(message)) => {
                    // A queue's ring carries only its process's command buffers, and the asks
                    // of its threads that wait for them; every other message rides ring 0,
                    // through the kext, which checks that its sender owns the object it names.
                    // Refused here, and the ring goes on.
                    log::warn!(
                        "queue {:#x}'s submission ring carried a message of type {:#x} \
                         (seqno {}), which it may not carry: refused",
                        queue.obj_id,
                        message.header.r#type,
                        message.header.seqno
                    );
                    continue;
                }
                Ok(None) | Err(_) => return true,
            };
            let piece = message.header.r#type == RGFX_CMD_COMMAND_BUFFER_PIECE;
            if !piece {
                queue.begun(&message.header);
            }
            let take = if timed {
                queue.trip.took(taken_ns)
            } else {
                trip::Take::default()
            };
            // Order this command buffer after the creates its process posted before it. Creates
            // ride ring 0, which the control thread takes; command buffers ride the queues' own
            // rings (this thread). A create a buffer uses is posted before it in guest order, so
            // it is within ring 0's producer at the moment this thread takes the buffer. Wait for
            // every message up to the last of them, of the buffer's context's or every buffer's
            // ([`Backlog`]), to be carried out or handed to a lane, and for the context's lane to
            // have carried out the context's ([`lanes`]), so the resource is registered before
            // the buffer's ops name it. It sleeps at the gate, woken once `control_done` reaches
            // what it waits for, then once its context's lane has carried out its own, or at a
            // reset, the queue's end or the device's ([`gate`]), but carries out itself a job of
            // the lane's it waits for that no thread of the lane's carries out yet, where it may
            // ([`Self::helps`]), and takes ring 0's messages it waits for itself where no thread
            // takes ring 0, as the control thread would ([`Self::take_for`]): it takes them with
            // ring 0's take held, as one consumer, and leaves ring 0's `consumer_idle` handshake
            // to the control thread, which alone sleeps on it. A buffer the host answered on a
            // doorbell's thread waits no more, nor one it gave its place there ahead of that one:
            // that thread found ring 0 carried out through what the buffers wait for.
            let answered = consuming.is_some_and(|placed| through <= placed);
            if consuming.is_some_and(|placed| through >= placed) {
                *consuming = None;
            }
            let (waits_for, own) = if answered {
                (0, 0)
            } else {
                let mut control = self.submit.lock();
                let control = &mut *control;
                (control.backlog).read(
                    &control.consumer,
                    &self.region,
                    |context, through| self.carried_out(context, through),
                    usize::MAX,
                );
                let backlog = &control.backlog;
                (backlog.waits_for(queue.context), backlog.own(queue.context))
            };
            // A buffer that waits files itself at the gate with its message, which the lane whose
            // move ends the wait offers to the host before it wakes this thread
            // ([`Self::answer_offered`]), as a doorbell's thread offers one that need wait for
            // nothing; then this thread hands it over as any, and the host takes the answer
            // there in place of its own.
            let mut message = message;
            let waits = self.control_done.load(Ordering::Acquire) < waits_for
                || !self.lanes.through(queue.context, own);
            if timed && waits {
                trip::count(trip::Count::GateWaits);
            }
            let offer = (waits && message.header.r#type == RGFX_CMD_COMMAND_BUFFER).then(|| {
                let bytes = std::mem::take(&mut message.bytes);
                Arc::new(Offer::new(Arc::clone(queue), bytes, waits_for, own))
            });
            // A job of its context's lane it waits for, which no thread of the lane's carries out
            // yet, it carries out itself, in place of sleeping while a ring-0 thread is woken for
            // it ([`Self::help_lane`]); and ring 0's messages it waits for, where no thread takes
            // ring 0, it takes itself, in place of sleeping while the control thread is woken for
            // them ([`Self::take_for`]), but not again at the count it last stopped short at,
            // where it waits for the control thread to take the message it left.
            let mut left_at = None;
            loop {
                let waited = self.gate.wait_offering(
                    || {
                        let done = self.control_done.load(Ordering::Acquire);
                        if self.ending()
                            || queue.ended()
                            || self.epoch.load(Ordering::Acquire) != queue.epoch
                        {
                            Look::Done
                        } else if (self.lanes).has_help(queue.context, own, |m| self.helps(m)) {
                            Look::Help
                        } else if done < waits_for {
                            if left_at != Some(done) && !self.taking.is_locked() {
                                Look::Take
                            } else {
                                Look::Count(waits_for)
                            }
                        } else if !self.lanes.through(queue.context, own) {
                            Look::Lane(queue.context, own)
                        } else {
                            Look::Done
                        }
                    },
                    offer.as_ref(),
                    |look| {
                        let (id, context) = (queue.obj_id, queue.context);
                        let what = match look {
                            Look::Count(n) => format!("the control thread to take message {n}"),
                            _ => self.lanes.carries_out(context),
                        };
                        format!("context {context}'s queue {id:#x} waits, on ring 0, for {what}")
                    },
                );
                match waited {
                    Waited::Done => break,
                    Waited::Help => self.help_lane(queue.context, own),
                    Waited::Take => {
                        if !self.take_for(queue.epoch, waits_for) {
                            left_at = Some(self.control_done.load(Ordering::Acquire));
                        }
                    }
                }
            }
            if let Some(offer) = &offer {
                message.bytes = offer.withdraw();
            }
            // A reset since the queue was made ended it: nothing more of it goes to the host.
            if self.epoch.load(Ordering::Acquire) != queue.epoch {
                return true;
            }
            if piece {
                self.command_buffer_piece(queue, poster, &message);
                continue;
            }
            // A buffer too large for the ring: its message, from the block, with nothing held,
            // once the block's grant (posted before the buffer) has been carried out.
            let message = if message.header.r#type == RGFX_CMD_COMMAND_BUFFER_IN_REGION {
                match self.command_buffer_in_region(queue, &message) {
                    Some(message) => message,
                    None => {
                        log::warn!(
                            "queue {:#x}'s submission ring carried a COMMAND_BUFFER_IN_REGION \
                             (seqno {}) that names no whole COMMAND_BUFFER in a block of its \
                             process's: refused",
                            queue.obj_id,
                            message.header.seqno
                        );
                        queue.forget(message.header.seqno);
                        continue;
                    }
                }
            } else {
                message
            };
            let committed = if guest_times {
                self.note_guest_times(queue, &message, taken_ns, ring_free_ns, take)
            } else {
                0
            };
            // The host may let the claim go once the buffer is begun ([`QueueClaim`]); a buffer
            // a doorbell's thread answered meanwhile is the ring's next, which this takes next.
            let mut claim = QueueClaim {
                shared: self,
                queue,
                held: Some(consuming),
                walking: false,
            };
            if timed {
                let begun = now_ns();
                trip::time(trip::Stage::Gate, begun.saturating_sub(taken_ns));
                trip::set_up(taken_ns, begun);
                trip::set_chain(trip::Chain {
                    gpu_end: take.serial_gpu_end,
                    raised: take.serial_from,
                    committed,
                    taken: taken_ns,
                });
            }
            // Its place among the queue's buffers first, where nothing keeps it from it: the rest
            // of its begin holds up neither its own answer nor the next buffer's.
            if self.host.place_command_buffer(poster, &message.bytes) {
                claim.let_go();
            }
            self.host.command_buffer(poster, message.bytes, &mut claim);
            if timed {
                trip::set_up(0, 0);
                trip::set_chain(trip::Chain::NONE);
            }
            consuming = claim.retake();
            if guest_times {
                ring_free_ns = now_ns();
            }
        }
    }

    /// The guest's times of the `COMMAND_BUFFER` `message` ([`guest_times`]), taken off `queue`'s
    /// ring at `taken_ns` by a thread that came back to the ring at `ring_free_ns`: its `cbguest`
    /// event in the host's trace, its spans in the once-a-second line where its target logs, and
    /// in the trip where it is timed, with what its `take` found ([`trip::guest`]). Nothing for a
    /// buffer whose stream does not start with its times. The guest's commit call on the host's
    /// clock, where the trip is timed and the guest held its clock's offset; else 0.
    fn note_guest_times(
        &self,
        queue: &QueueShared,
        message: &Message,
        taken_ns: u64,
        ring_free_ns: u64,
        take: trip::Take,
    ) -> u64 {
        let Some(times) = guest_times::of(&message.bytes) else {
            return 0;
        };
        let clock = guest_times::clock(&self.region);
        let noted_ns = now_ns();
        let spans = guest_times::spans(&times, clock, taken_ns, ring_free_ns, noted_ns);
        let mut committed = 0;
        if trip::on() {
            let host = spans.host.zip(clock).map(|(host, clock)| trip::OnHost {
                queued: host.queued,
                transport: host.transport,
                began: guest_times::on_host(times.began_ns, clock),
                committed: guest_times::on_host(times.committed_ns, clock),
            });
            trip::guest(spans.encode, spans.post_wait, host, taken_ns, take);
            committed = host.map_or(0, |host| host.committed);
        }
        self.host
            .trace("cbguest", &spans.event(queue.obj_id, message.header.seqno));
        if log::log_enabled!(target: guest_times::TARGET, log::Level::Debug)
            && let Some(line) = self.guest_times.lock().add(&spans, noted_ns)
        {
            log::debug!(target: guest_times::TARGET, "{line}");
        }
        committed
    }

    /// On the thread of a queue made at reset count `epoch` whose command buffer waits for ring
    /// 0's count `waits_for`, where no thread takes ring 0 ([`Self::taking`]): takes ring 0's
    /// messages itself, in ring order, as the control thread would, while the count is short of
    /// `waits_for` and the next message is one of a context's lane ([`Self::queue_takes`]), in
    /// place of sleeping until the control thread is woken to take them. Answers false where it
    /// stopped short of `waits_for`, at a message it leaves or a reset, so the thread waits for
    /// the control thread's count from there; true where it took through `waits_for`, or another
    /// thread held ring 0's take.
    fn take_for(&self, epoch: u64, waits_for: u64) -> bool {
        let Some(_taking) = self.taking.try_lock() else {
            return true;
        };
        while self.control_done.load(Ordering::Acquire) < waits_for {
            if self.take_one(Taker::Queue(epoch)) != Took::One {
                return false;
            }
        }
        true
    }

    /// Whether a queue's thread may take ring-0 `message` ([`Self::take_for`]): one the control
    /// thread hands to a context's lane with no ring held, asking nothing of the host where a
    /// lane's thread can be started ([`Self::hand`]). A present (whose hand asks the host for its
    /// surface's textures), a block's message (a download may be carried out at its take), a
    /// display command and anything the control thread carries out itself are left to it.
    fn queue_takes(message: &Message) -> bool {
        control::is_unheld(message) && matches!(Key::of(message), Some(Key::Context(_)))
    }

    /// On the thread of a queue of context `context` whose command buffer waits for the context's
    /// lane through ring 0's count `own`: carries out the lane's front job, where the lane's thread
    /// carries none out and it is one the buffer waits for and [`Self::helps`] takes
    /// ([`Lanes::help`]), as the lane's thread would ([`carry_out_job`]).
    fn help_lane(&self, context: u32, own: u64) {
        if let Some(job) = self.lanes.help(context, own, |m| self.helps(m)) {
            carry_out_job(&self.lanes, self, Key::Context(context), job);
        }
    }

    /// Whether a command buffer's thread may carry out ring-0 `message` of its context's lane
    /// ([`Lanes::help`]): a `BUFFER_AT_OFFSET`, or an `OBJECT_DESTROY` of no queue, which the host
    /// carries out with no thread of the device's to wait for. A queue's destroy routes its
    /// doorbell (the host's lock) and ends a queue's thread, and a close, a block's release or a
    /// create the host makes elsewhere may wait long or for a queue's buffers: each is left to
    /// the lane's thread. The bundle holds these two kinds and posts them in one call ahead of
    /// each command buffer it commits (docs/graphics-kext/design.md, "Destroys and creates no
    /// one waits for go together"), so they are what a buffer finds left on its lane.
    fn helps(&self, message: &Message) -> bool {
        match message.header.r#type {
            RGFX_CMD_BUFFER_AT_OFFSET => true,
            RGFX_CMD_OBJECT_DESTROY => RgfxObjectDestroy::read_from_prefix(&message.bytes)
                .is_ok_and(|(m, _)| !self.queues.lock().by_obj.contains_key(&m.obj_id)),
            _ => false,
        }
    }

    /// Offers the host, on the lane's thread whose move ended its queue's thread's wait at the
    /// gate, the `COMMAND_BUFFER` the waiting thread holds ([`Offer`]), before that thread wakes:
    /// where ring 0 is carried out as far as the buffer waits for and the device and its queue go
    /// on, the host may post its `CB_SUBMITTED` here ([`Host::answer_command_buffer`]), a
    /// thread's wake sooner than its queue's thread would at its take. Whether it was offered:
    /// not where the thread still waits for more than this lane's move.
    fn answer_offered(&self, offer: &Offer) -> bool {
        let queue = &offer.queue;
        if self.control_done.load(Ordering::Acquire) < offer.waits_for
            || !self.lanes.through(queue.context, offer.own)
        {
            return false;
        }
        if self.started()
            && !self.ending()
            && !queue.ended()
            && self.epoch.load(Ordering::Acquire) == queue.epoch
        {
            let poster = self.queue_poster(queue);
            self.host
                .answer_command_buffer(&poster, &[&offer.message()]);
        }
        true
    }

    /// Hands the host the `COMMAND_BUFFER_PIECE` `message` of `queue`'s ring, its ops copied out of
    /// their block once ([`Host::command_buffer_piece`]). One that names no whole ops in a block of
    /// the queue's process ([`Region::held_by`]) is refused, and its buffer then fails at its
    /// `COMMAND_BUFFER`, which counts the ops of its pieces.
    fn command_buffer_piece(
        &self,
        queue: &QueueShared,
        poster: &CompletionPoster,
        message: &Message,
    ) {
        let piece = RgfxCommandBufferPiece::read_from_prefix(&message.bytes).ok();
        let read = piece.and_then(|(piece, _)| {
            if piece.flags & RGFX_PIECE_ABANDONED != 0 {
                return Some((piece, Vec::new()));
            }
            let whole = piece.region_offset.is_multiple_of(8)
                && piece.op_bytes != 0
                && piece.op_bytes.is_multiple_of(8);
            let length = usize::try_from(piece.op_bytes).ok().filter(|_| whole)?;
            let ops = (self.region).read_held(queue.context, piece.region_offset, length)?;
            Some((piece, ops))
        });
        match read {
            Some((piece, ops)) => self.host.command_buffer_piece(poster, &piece, ops),
            None => log::warn!(
                "queue {:#x}'s submission ring carried a COMMAND_BUFFER_PIECE (seqno {}) that \
                 names no whole ops in a block of its process's: refused",
                queue.obj_id,
                message.header.seqno
            ),
        }
    }

    /// The `COMMAND_BUFFER` message a `COMMAND_BUFFER_IN_REGION` `reference` on `queue`'s ring
    /// names, copied out of the block once, as a ring's message is, with the reference's seqno;
    /// `None` where the span lies in no block of the queue's process ([`Region::held_by`]) or
    /// holds no whole `COMMAND_BUFFER` of its length.
    fn command_buffer_in_region(
        &self,
        queue: &QueueShared,
        reference: &Message,
    ) -> Option<Message> {
        let (r, _) = RgfxCommandBufferInRegion::read_from_prefix(&reference.bytes).ok()?;
        if !r.region_offset.is_multiple_of(8)
            || !r.byte_length.is_multiple_of(8)
            || r.byte_length < size_of::<RgfxCommandBuffer>() as u64
            || r.byte_length > u64::from(u32::MAX)
        {
            return None;
        }
        let mut bytes = self.region.read_held(
            queue.context,
            r.region_offset,
            usize::try_from(r.byte_length).ok()?,
        )?;
        let (mut header, _) = RgfxMsgHeader::read_from_prefix(&bytes).ok()?;
        if header.r#type != RGFX_CMD_COMMAND_BUFFER || u64::from(header.size) != r.byte_length {
            return None;
        }
        header.seqno = reference.header.seqno;
        bytes[..size_of::<RgfxMsgHeader>()].copy_from_slice(header.as_bytes());
        Some(Message { header, bytes })
    }

    /// Posts `message` onto `queue`'s completion ring, waiting for room ([`Room`]) while the
    /// device is not reset or ended and the queue lives.
    /// Behind records handed over before it, it is handed over too, posted in its turn
    /// ([`Self::post_behind_handed`]), and waits for nothing.
    fn post_queue_waiting(&self, queue: &QueueShared, message: &[u8], epoch: u64) {
        if queue.handing.load(Ordering::Acquire) && self.post_behind_handed(queue, message, epoch) {
            return;
        }
        self.post_queue_now(queue, message, epoch);
    }

    /// [`Self::post_queue_waiting`] of `message` with no record handed over before it, which is
    /// handed over where the ring has no room while the device is quiesced, as
    /// [`Self::post_waiting`]'s is. A full
    /// spell of the ring is told at its first post that found no room, and each post that
    /// waited once it goes on ([`RingDegradation::QueueRingFull`],
    /// [`RingDegradation::QueuePostWaited`]).
    fn post_queue_now(&self, queue: &QueueShared, message: &[u8], epoch: u64) {
        let mut waited_since = None;
        loop {
            let seen = queue.room.wakes();
            if self.post_queue(queue, message, epoch) != Post::NoRoom
                || self.ending()
                || queue.ended()
            {
                if let Some(since) = waited_since {
                    self.queue_post_waited(queue, since);
                }
                return;
            }
            if waited_since.is_none() {
                waited_since = Some(now_ns());
                if !queue.full.swap(true, Ordering::Relaxed) {
                    self.queue_ring_filled(queue, message);
                }
            }
            if self.quiesced.load(Ordering::Acquire) {
                let since = waited_since.unwrap_or(0);
                return self.hand_over(queue, message, epoch, None, since, 0);
            }
            queue.room.wait(seen, self.room_poll());
        }
    }

    /// The first post that waits for room in a full spell of `queue`'s completion ring found
    /// none for `message`. The line names the thread that waits, as a wait on a thread that runs
    /// the platform's handlers holds up the work behind them there.
    fn queue_ring_filled(&self, queue: &QueueShared, message: &[u8]) {
        let ty = RgfxMsgHeader::read_from_prefix(message).map_or(0, |(header, _)| header.r#type);
        let thread = std::thread::current();
        log::warn!(
            "queue {:#x}'s completion ring is full: a message of type {ty:#x} found no room, and \
             its posts that wait for room wait for the guest to take more, on {}",
            queue.obj_id,
            thread.name().unwrap_or("an unnamed thread")
        );
        self.host.ring_degraded(RingDegradation::QueueRingFull);
    }

    /// A post onto `queue`'s completion ring that waited for room since `since_ns` ([`now_ns`])
    /// went on.
    fn queue_post_waited(&self, queue: &QueueShared, since_ns: u64) {
        let thread = std::thread::current();
        log::warn!(
            "a post onto queue {:#x}'s full completion ring waited {:.1} ms for room, on {}",
            queue.obj_id,
            now_ns().saturating_sub(since_ns) as f64 / 1e6,
            thread.name().unwrap_or("an unnamed thread")
        );
        self.host.ring_degraded(RingDegradation::QueuePostWaited);
    }

    /// Posts `message` into `queue`'s completion ring, for work begun at reset count `epoch`, and
    /// raises the queue's MSI-X vector where the guest armed it, with no lock held.
    fn post_queue(&self, queue: &QueueShared, message: &[u8], epoch: u64) -> Post {
        self.post_queue_on(queue, message, epoch, true)
    }

    /// [`Self::post_queue`], which waits for the ring held elsewhere where `wait`, and else is
    /// [`Post::Busy`], as it is while the device is quiesced: the poster keeps what it did not
    /// post, and a snapshot takes it from there ([`Self::post_event`]).
    fn post_queue_on(&self, queue: &QueueShared, message: &[u8], epoch: u64, wait: bool) -> Post {
        // A post that waits for nothing goes behind no record handed over: busy until they are
        // posted.
        if !wait && queue.handing.load(Ordering::Acquire) {
            return Post::Busy;
        }
        let timed = trip::on();
        let raise = {
            let Some(mut completion) = lock_ring(&queue.complete, wait) else {
                return Post::Busy;
            };
            if !wait && self.quiesced.load(Ordering::Acquire) {
                return Post::Busy;
            }
            if self.epoch.load(Ordering::Acquire) != epoch || !self.started() || queue.ended() {
                return Post::Dropped;
            }
            match completion.post(&self.region, message) {
                Posted::Yes { raise } => {
                    queue.full.store(false, Ordering::Relaxed);
                    raise
                }
                Posted::NoRoom => return Post::NoRoom,
                Posted::Broken(broken) => {
                    log::warn!(
                        kind:% = broken;
                        "queue {:#x}'s completion ring is broken ({broken}): an event is dropped",
                        queue.obj_id
                    );
                    return Post::Dropped;
                }
            }
        };
        if !timed {
            if raise {
                self.raise_queue(queue);
            }
            return Post::Done;
        }
        let written = now_ns();
        let end = if raise {
            self.raise_queue(queue);
            let end = now_ns();
            trip::time(trip::Stage::Raise, end.saturating_sub(written));
            trip::count(trip::Count::Raised);
            end
        } else {
            trip::count(trip::Count::Unarmed);
            written
        };
        trip::count(trip::Count::Records);
        if RgfxMsgHeader::read_from_prefix(message)
            .is_ok_and(|(header, _)| header.r#type == RGFX_EVT_CB_COMPLETE)
        {
            trip::count(trip::Count::Completions);
            queue.trip.completed(end, trip::posting());
        }
        trip::set_posted(written, end);
        Post::Done
    }

    /// [`CompletionPoster::want_scheduled`] on `queue`, for work begun at reset count `epoch`.
    fn want_scheduled(&self, queue: &QueueShared, seqno: u64, epoch: u64) {
        if queue.flags & RGFX_QUEUE_QUIET_SCHEDULED == 0 {
            return;
        }
        let raise = {
            let mut completion = queue.complete.lock();
            if self.epoch.load(Ordering::Acquire) != epoch || !self.started() || queue.ended() {
                return;
            }
            completion.want(&self.region, seqno)
        };
        if raise {
            self.raise_queue(queue);
        }
    }

    /// Raises `queue`'s vector, timed for the host's trace where it times posts on this thread
    /// (`qraise`, [`Host::trace`]).
    fn raise_queue(&self, queue: &QueueShared) {
        if !self.host.times_posts_here() {
            return raise_through(&*self.host, queue.vector);
        }
        let began = now_ns();
        raise_through(&*self.host, queue.vector);
        let ns = now_ns().saturating_sub(began);
        self.host.trace("qraise", &[queue.obj_id, ns]);
    }

    /// Display `display`'s refresh thread (the module doc): a refresh at each tick of its grid
    /// ([`RefreshGrid`]), stamped with the tick's time however late the thread woke for it. While
    /// the display is unplugged and owes nothing, the thread waits with no timer
    /// ([`Self::wait_unplugged`]); its refreshes start again a period after its wake, on a grid
    /// of their own.
    fn refresh_thread(&self, display: u32) {
        let Some(shown) = self.displays.get(display as usize) else {
            return;
        };
        self.refresh_loop(display, shown);
        // The host ends its watches as it releases the device: the watch's line alone is owed.
        self.end_watch(display, shown, now_ns(), "the device ended", false);
    }

    /// [`Self::refresh_thread`]'s refreshes of display `display` (`shown`), until the device
    /// ends.
    fn refresh_loop(&self, display: u32, shown: &Display) {
        let mut grid = RefreshGrid::new(now_ns());
        // The period read before a wait with no timer, which the ticks passed in it and the first
        // refresh after it keep, as a refresh the thread sleeps to keeps the period read before
        // its sleep: a rate set meanwhile applies from the refresh after.
        let mut held = None;
        while !self.ending() {
            if self.wait_unplugged(display, shown) {
                grid = RefreshGrid::new(now_ns());
                held = None;
                continue;
            }
            let period = held.take().unwrap_or_else(|| self.refresh_period_ns(shown));
            if self.wait_idle(display, shown) {
                grid.pass(period, now_ns());
                held = Some(period);
                continue;
            }
            let now = now_ns();
            let wait = |tick| self.sleep_to_tick(shown, now, tick);
            if !self.refresh_on_grid(display, &mut grid, period, now, wait) {
                break;
            }
        }
    }

    /// One step of display `display`'s refresh thread on its grid (`grid`), asked at `now` on the
    /// monotonic clock at the display's period `period`: the grid's next tick
    /// ([`RefreshGrid::advance`]), `wait` until it (the thread's sleep, [`Self::sleep_to_tick`],
    /// which says whether the device goes on), then the display's refresh at that tick, its count
    /// moved on by every tick of the grid since its last refresh ([`Self::refresh_ticks`]).
    /// Whether it refreshed.
    fn refresh_on_grid(
        &self,
        display: u32,
        grid: &mut RefreshGrid,
        period: u64,
        now: u64,
        wait: impl FnOnce(u64) -> bool,
    ) -> bool {
        let (tick, ticks) = grid.advance(period, now);
        if !wait(tick) {
            return false;
        }
        self.refresh_ticks(display, tick, ticks, period);
        true
    }

    /// Sleeps display `shown`'s refresh thread from `now` to `tick` on the monotonic clock, in
    /// parts of [`REFRESH_SLEEP_PART`] at most, so that it sees the device's end within one:
    /// whether the device goes on.
    fn sleep_to_tick(&self, shown: &Display, now: u64, tick: u64) -> bool {
        let part = u64::try_from(REFRESH_SLEEP_PART.as_nanos()).unwrap_or(u64::MAX);
        let mut left = tick.saturating_sub(now);
        while left > part {
            std::thread::sleep(REFRESH_SLEEP_PART);
            shown.woke();
            if self.ending() {
                return false;
            }
            left = tick.saturating_sub(now_ns());
        }
        if left > 0 {
            std::thread::sleep(Duration::from_nanos(left));
            shown.woke();
        }
        !self.ending()
    }

    /// Waits, with no timer, while display `id` (`display`) is unplugged and owes nothing a
    /// refresh gives: no `DISPLAY_CHANGED` is owed to a guest that sees it, and the host holds no
    /// answer of a present of it ([`Display::owed`]), which it gives at the display's refreshes.
    /// A display that is not there has no refresh: its thread wakes for nothing until its plug
    /// ([`Device::set_connected`]), a present of it ([`Self::present_answer`]), a take that shows
    /// the guest a display with a change owed ([`Self::wake_refreshes`]), or the device's end.
    /// A change of the modes it offers while it waits is told with its plug's. Whether it waited.
    fn wait_unplugged(&self, id: u32, display: &Display) -> bool {
        if !self.connect {
            return false;
        }
        let mut state = display.state.lock();
        let mut waited = false;
        while !self.ending()
            && !display.connected.load(Ordering::Acquire)
            && display.owed.load(Ordering::Acquire) == 0
            && !(state.changed && id < self.displays_seen())
        {
            #[cfg(test)]
            display.waiting.store(true, Ordering::SeqCst);
            display.woken.wait(&mut state);
            display.woke();
            waited = true;
        }
        #[cfg(test)]
        display.waiting.store(false, Ordering::SeqCst);
        waited
    }

    /// Waits, with no timer, while display `id` (`display`), plugged in, has nothing a refresh
    /// would give: no `VBLANK` to send, no `DISPLAY_CHANGED` owed or due, no present since its
    /// last refresh, no scanout a refresh would show, and nothing else a refresh sends or tells
    /// ([`Self::idle_now`], [`Self::idle_state`], [`Self::told_modes`],
    /// [`Self::idle_scanout`]). The ticks of its grid pass meanwhile ([`RefreshGrid::pass`]),
    /// counted in the next refresh's, so its `VBLANK`s keep the grid's phase and count. Its thread
    /// wakes ([`Display::wake_refresh`]) for a
    /// `SET_VBLANK`, `SET_SCANOUT`, `SET_DISPLAY_POWER` or `SET_DISPLAY_RATE` of the display, a
    /// present of it ([`Self::present_answer`]), a change of what its screen answers
    /// ([`ScreenWake`]), a plug or an unplug, a take of the driver's features, the driver's
    /// start, the device's quiesce's end, and on display 0 the host's ask that the guest shut
    /// down, a read of `VERSION` the device watches, and a pointer's event the window's thread
    /// could not post; and for the device's end. Whether it waited.
    fn wait_idle(&self, id: u32, display: &Display) -> bool {
        let mut waited = false;
        loop {
            let nudged = display.nudges.load(Ordering::Acquire);
            if self.ending()
                || !self.idle_now(id, display)
                || !self.idle_state(id, display, &display.state.lock())
            {
                break;
            }
            // Asked with no lock held, as a refresh asks them, and in its order.
            let settled = display.screen.settled();
            let modes = self.offered_modes(display);
            let shows = display.screen.shows_scanout();
            let mut state = display.state.lock();
            if display.nudges.load(Ordering::Acquire) != nudged {
                continue;
            }
            let told = !settled || Self::told_modes(&state, &modes);
            if !self.idle_state(id, display, &state) || !told || !Self::idle_scanout(&state, shows)
            {
                break;
            }
            #[cfg(test)]
            display.idle.store(nudged + 1, Ordering::SeqCst);
            display.woken.wait(&mut state);
            display.woke();
            waited = true;
        }
        #[cfg(test)]
        display.idle.store(0, Ordering::SeqCst);
        waited
    }

    /// What of display `id`'s (`display`'s) wait ([`Self::wait_idle`]) its state does not hold:
    /// the host holds no answer of a present of it ([`Display::owed`]), no watch of its scanout
    /// runs, which a refresh keeps or ends, and on display 0, whose refreshes send them, no
    /// `STOP_REQUEST` waits to go ([`Self::post_stop`]), nor a `BATTERY`
    /// ([`Self::post_battery`]), no read of `VERSION` is watched
    /// ([`Self::watch_version_leave`]), and no pointer's event the window's thread could not post
    /// is owed ([`Self::pointer_owed`]).
    fn idle_now(&self, id: u32, display: &Display) -> bool {
        display.owed.load(Ordering::Acquire) == 0
            && display.watch.lock().since_ns.is_none()
            && (id != 0
                || (self.stop_asked.load(Ordering::Acquire) == 0
                    && self.battery_due().is_none()
                    && !self.version_watch.watching()
                    && !self.pointer_owed()))
    }

    /// What of display `id`'s (`display`'s) wait ([`Self::wait_idle`]) `state`, its state, holds:
    /// it is plugged in, sends no `VBLANK` (off, or a display the guest does not see), owes no
    /// `DISPLAY_CHANGED` the guest sees, and had no present since its last refresh.
    fn idle_state(&self, id: u32, display: &Display, state: &DisplayState) -> bool {
        let seen = id < self.displays_seen();
        display.connected.load(Ordering::Acquire)
            && !(state.vblank_since.is_some() && seen)
            && !(state.changed && seen)
            && !state.presented
    }

    /// Whether `modes`, those a display of state `state` offers now, are those the guest was last
    /// told, or it was told none, so no `DISPLAY_CHANGED` is due once its screen is settled
    /// ([`Screen::settled`]).
    fn told_modes(state: &DisplayState, modes: &[Mode]) -> bool {
        state.told.as_deref().is_none_or(|told| told == modes)
    }

    /// Whether a display of state `state` has no scanout a refresh would show: none, or a screen
    /// that shows none (`shows`).
    fn idle_scanout(state: &DisplayState, shows: bool) -> bool {
        state.scanout.is_none() || !shows
    }

    /// Whether display `id`'s (`display`'s) refresh at `now` shows its scanout again
    /// ([`Screen::present`]): where the guest has a scanout, the screen shows it
    /// ([`Screen::shows_scanout`]), the host's dirty log said the guest wrote it since the refresh
    /// that last showed it ([`Host::scanout_written`], asked once at every such refresh, which
    /// starts the display's watch where none runs), and no refresh of `now`'s slot showed it
    /// ([`redraw_slot`]): at most [`SCANOUT_REDRAWS_A_SECOND`] times a second, whatever the
    /// display's rate. A write found in a slot that showed the scanout shows at the slot's next
    /// ([`ScanoutWatch`]). A refresh that finds no scanout, or a screen that shows none, ends the
    /// watch, telling the host, so that its log stops ([`Self::end_watch`]). Called with no lock
    /// held.
    fn redraws_scanout(
        &self,
        id: u32,
        display: &Display,
        scanout: Option<Scanout>,
        now: u64,
    ) -> bool {
        let Some(scanout) = scanout else {
            self.end_watch(id, display, now, "the guest set no scanout", true);
            return false;
        };
        if !display.screen.shows_scanout() {
            self.end_watch(id, display, now, "the screen shows no scanout", true);
            return false;
        }
        display.watch.lock().since_ns.get_or_insert(now);
        let span = (scanout.offset, scanout.span());
        let written = self.host.scanout_written(id, Some(span));
        let mut watch = display.watch.lock();
        watch.asked = watch.asked.saturating_add(1);
        watch.written = watch.written.saturating_add(u64::from(written));
        watch.owed |= written;
        let slot = redraw_slot(now);
        if !watch.owed || watch.shown_slot == Some(slot) {
            return false;
        }
        watch.owed = false;
        watch.shown_slot = Some(slot);
        watch.shown = watch.shown.saturating_add(1);
        true
    }

    /// Ends display `id`'s (`display`'s) watch of its scanout's pages, at `now` on the monotonic
    /// clock, where one runs: it tells the host where `tell` ([`Host::scanout_written`] with
    /// `None`), whose log stops there, and logs how long the watch ran and what its asks found,
    /// for `why`. Nothing where no watch runs. Called with no lock held.
    fn end_watch(&self, id: u32, display: &Display, now: u64, why: &str, tell: bool) {
        let watch = std::mem::take(&mut *display.watch.lock());
        let Some(since_ns) = watch.since_ns else {
            return;
        };
        if tell {
            self.host.scanout_written(id, None);
        }
        log::info!(
            "display {id}: the watch of the scanout's pages ended after {:.3} s ({why}): {} \
             refreshes asked the host's dirty log, {} found the scanout written, {} showed it (at \
             most {SCANOUT_REDRAWS_A_SECOND} a second)",
            now.saturating_sub(since_ns) as f64 / 1e9,
            watch.asked,
            watch.written,
            watch.shown,
        );
    }

    /// One refresh of display `id`, one tick of its grid after its last ([`Self::refresh_ticks`]),
    /// at the display's period.
    #[cfg(test)]
    pub(crate) fn refresh(&self, id: u32, now: u64) {
        let period = (self.displays.get(id as usize)).map_or(0, |d| self.refresh_period_ns(d));
        self.refresh_ticks(id, now, 1, period);
    }

    /// One refresh of display `id`, at `now` on the monotonic clock, `ticks` ticks of its grid
    /// after its last refresh, at least one ([`RefreshGrid::advance`]). Its count moves on by each
    /// tick, as a panel's vblank counter does over vblanks whose interrupt was missed, so the
    /// guest's period (the stamps' gap over the counts' gap, the kext's `RgfxVblankClock`) stays
    /// the mode's period. Its events go to a guest that sees it ([`Self::displays_seen`]) alone: a
    /// guest that did not take [`RGFX_FEATURE_MULTI_DISPLAY`] gets none of a display but 0's. A
    /// display unplugged raises no `VBLANK`, as a panel that is not there has no vblank, whatever
    /// `SET_VBLANK` set. The host is told of it with the grid's `period`, in nanoseconds
    /// ([`Host::refreshed`]).
    pub(crate) fn refresh_ticks(&self, id: u32, now: u64, ticks: u64, period: u64) {
        if self.quiesced.load(Ordering::Acquire) {
            return;
        }
        let Some(display) = self.displays.get(id as usize) else {
            return;
        };
        if id == 0 {
            self.watch_version_leave(now);
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        // Before the modes, so those of a screen that settles meanwhile are not taken for its own.
        let settled = display.screen.settled();
        let modes = self.offered_modes(display);
        let seen = id < self.displays_seen();
        // Read under the display's lock, which a plug or an unplug changes it under.
        let connected = &display.connected;
        let (scanout, vblank, changed, plugs) = {
            let mut display = display.state.lock();
            display.presented = false;
            display.refreshes = display.refreshes.wrapping_add(ticks);
            if settled && !Self::told_modes(&display, &modes) {
                display.told = Some(modes);
                display.changed = true;
            }
            let plugged = connected.load(Ordering::Acquire);
            (
                display.scanout,
                (seen && plugged && display.vblank_since.is_some_and(|since| now >= since))
                    .then_some(display.refreshes),
                display.changed && seen,
                display.plugs,
            )
        };
        if self.redraws_scanout(id, display, scanout, now) {
            display.screen.present();
        }
        if let Some(count) = vblank {
            let event = RgfxVblank {
                header: event_header(RGFX_EVT_VBLANK),
                display: id,
                reserved_14: 0,
                count,
                host_time_ns: now,
            };
            // One the ring has no room for is dropped, as is one that finds answers handed over
            // before it, which wait for room; the next carries the count.
            let posted = if self.control_handing.load(Ordering::Acquire) {
                Post::NoRoom
            } else {
                self.post_event(&sized(&event), epoch, true)
            };
            if posted == Post::NoRoom {
                self.control_full_dropped.fetch_add(1, Ordering::Relaxed);
                log::warn!(
                    "the VBLANK of refresh {count} found the control completion ring full and \
                     was dropped: the next carries the count"
                );
                self.host.ring_degraded(RingDegradation::VblankDropped);
            }
        }
        if changed {
            let event = RgfxDisplayChanged {
                header: event_header(RGFX_EVT_DISPLAY_CHANGED),
                display: id,
                reserved_14: 0,
            };
            // Told again at the next refresh where answers handed over wait before it.
            if !self.control_handing.load(Ordering::Acquire)
                && self.post_event(&sized(&event), epoch, true) == Post::Done
            {
                let mut display = display.state.lock();
                // The guest may have looked before a plug or an unplug made since: told next.
                if display.plugs == plugs {
                    display.changed = false;
                }
            }
        }
        if id == 0 {
            self.post_stop(epoch);
            self.post_battery(epoch);
        }
        // A POINTER_OVER the window's thread could not post, the motion, and a settle's asks.
        self.post_pointer(epoch, true);
        self.post_motion(epoch, true);
        self.ask_for_settle(epoch, true);
        self.host.refreshed(id, period);
    }
}

impl Shared {
    /// [`Device::set_battery`].
    fn set_battery(&self, battery: Option<Battery>) {
        if self.battery.lock().set(battery) {
            self.wake_for_battery();
        }
    }

    /// What the guest's driver has to be told of the host's battery now: it has started, took
    /// [`RGFX_FEATURE_EXT_BATTERY`], and was told something else ([`BatteryTold::due`]).
    fn battery_due(&self) -> Option<Option<Battery>> {
        if !self.started() || !self.driver_took_ext(RGFX_FEATURE_EXT_BATTERY) {
            return None;
        }
        self.battery.lock().due()
    }

    /// Wakes display 0's refresh, which may wait with no timer, where it has a `BATTERY` to post.
    fn wake_for_battery(&self) {
        if self.battery_due().is_some()
            && let Some(display) = self.displays.first()
        {
            display.wake_refresh();
        }
    }

    /// Posts the host's battery where the guest's driver has to be told it: told at the next
    /// refresh where answers handed over wait before it, or the ring has no room. So a guest that
    /// takes nothing for long gets the last one alone.
    fn post_battery(&self, epoch: u64) {
        let Some(battery) = self.battery_due() else {
            return;
        };
        if self.control_handing.load(Ordering::Acquire) {
            return;
        }
        let event = RgfxBattery {
            header: event_header(RGFX_EVT_BATTERY),
            ..battery::event(battery)
        };
        if self.post_event(&sized(&event), epoch, true) == Post::Done {
            let mut link = self.battery.lock();
            // A reset since has the next driver told anew.
            if self.epoch.load(Ordering::Acquire) == epoch {
                link.told(battery);
            }
        }
    }

    /// Posts the host's request that the guest shut down ([`Device::request_stop`]) where one
    /// made in `epoch` waits and the driver has started: told again at the next refresh where
    /// answers handed over wait before it, or the ring has no room.
    fn post_stop(&self, epoch: u64) {
        if self.stop_asked.load(Ordering::Acquire) != epoch + 1
            || !self.started()
            || !self.driver_took_ext(RGFX_FEATURE_EXT_STOP_REQUEST)
            || self.control_handing.load(Ordering::Acquire)
        {
            return;
        }
        let event = RgfxStopRequest {
            header: event_header(RGFX_EVT_STOP_REQUEST),
        };
        if self.post_event(&sized(&event), epoch, true) == Post::Done {
            let _ = (self.stop_asked).compare_exchange(
                epoch + 1,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }
}

/// The times of a display's refreshes on the monotonic clock: each a period of the display's mode
/// after the one before, as a panel's vblanks come, however late the refresh thread wakes for one.
/// Where the next is past already (the thread was held over a period), the grid skips to its last
/// tick not after now, so it keeps its phase and takes no refreshes in a burst.
pub(crate) struct RefreshGrid {
    /// The last tick's time.
    last: u64,
    /// The ticks up to `last` that passed with no refresh ([`Self::pass`]).
    passed: u64,
}

impl RefreshGrid {
    /// A grid whose ticks follow `start`.
    pub(crate) fn new(start: u64) -> Self {
        Self {
            last: start,
            passed: 0,
        }
    }

    /// The grid's ticks up to `now`, at `period`, pass with no refresh, its thread having
    /// waited with no timer ([`Shared::wait_idle`]): its next tick is its first after `now`, in
    /// the grid's phase, and the next [`Self::advance`] counts them in its ticks.
    pub(crate) fn pass(&mut self, period: u64, now: u64) {
        if period == 0 || now <= self.last {
            return;
        }
        let ticks = (now - self.last) / period;
        self.last += ticks * period;
        self.passed += ticks;
    }

    /// The next tick's time, `period` after the last, or the grid's last tick not after `now`
    /// where that one is past; and how many ticks of the grid that is past the last one
    /// refreshed: 1, or more where the thread was held over a period and the grid skipped ticks,
    /// or ticks passed with no refresh ([`Self::pass`]). A panel's vblank counter counts each of
    /// those, refreshed or not.
    pub(crate) fn advance(&mut self, period: u64, now: u64) -> (u64, u64) {
        let mut tick = self.last.saturating_add(period);
        let mut ticks = 1 + std::mem::take(&mut self.passed);
        if tick <= now && period > 0 {
            let skipped = (now - tick) / period;
            tick += skipped * period;
            ticks += skipped;
        }
        self.last = tick;
        (tick, ticks)
    }
}

/// Limit control-thread work to small, writable private blocks with no other mode bits.
/// The normal path handles every other case, including short and malformed messages.
fn small_private_pages(message: &Message) -> Option<RgfxSurfacePages> {
    let (pages, rest) = RgfxSurfacePages::read_from_prefix(&message.bytes).ok()?;
    let (cache, _) = RgfxSurfacePagesCache::read_from_prefix(rest).ok()?;
    (cache.flags == RGFX_SURFACE_PAGES_PRIVATE
        && (1..=16).contains(&pages.run_count)
        && (1..=65536).contains(&pages.length))
    .then_some(pages)
}

/// The runs a `SURFACE_PAGES` lists, read out of its block in `region`, where the block lies in
/// the processes' blocks and its runs, whole, in the block; else `None`.
fn page_runs(region: &Region, pages: &RgfxSurfacePages) -> Option<Vec<RgfxPageRun>> {
    let end = region.size().saturating_sub(RGFX_CURSOR_SPAN);
    let block_end = pages.block_offset.checked_add(pages.block_size);
    let runs_bytes = u64::from(pages.run_count) * size_of::<RgfxPageRun>() as u64;
    let runs_end = pages.runs_offset.checked_add(runs_bytes);
    let fits = pages.block_offset >= RGFX_CONTEXT_ALLOCATIONS_OFFSET
        && block_end.is_some_and(|e| e <= end)
        && pages.runs_offset >= pages.block_offset
        && pages.runs_offset.is_multiple_of(8)
        && runs_end.zip(block_end).is_some_and(|(r, b)| r <= b);
    if !fits {
        return None;
    }
    let bytes = region.read(pages.runs_offset, usize::try_from(runs_bytes).ok()?)?;
    let runs = bytes
        .as_chunks::<{ size_of::<RgfxPageRun>() }>()
        .0
        .iter()
        .filter_map(|run| RgfxPageRun::read_from_bytes(run).ok())
        .collect();
    Some(runs)
}

/// Ring 0's thread `index` ([`lanes`], "Threads"): serves the lane `first`, then each lane it is
/// given, until it has waited [`crate::keep::KEEP`] for one, or the device ends.
fn serve_ring0(lanes: &Lanes, shared: &Weak<Shared>, index: usize, first: Key) {
    let mut key = first;
    loop {
        serve_lane(lanes, shared, key, Some(index));
        match lanes.park(index) {
            Some(next) => key = next,
            None => return,
        }
    }
}

/// Serves the lane `key` ([`lanes`]): carries out each of its jobs in turn, with no lock of the
/// device's held, as the control thread carries out an object-lifecycle message, and posts its
/// answer, until the lane has no job left or the device ends; on ring 0's thread `spare`, which
/// then waits for another lane, or, where `None`, on the control thread. A job taken before a
/// reset is not carried out.
fn serve_lane(lanes: &Lanes, shared: &Weak<Shared>, key: Key, spare: Option<usize>) {
    while let Some(job) = lanes.next(key, spare) {
        let Some(shared) = shared.upgrade() else {
            lanes.finished(key);
            return;
        };
        carry_out_job(lanes, &shared, key, job);
    }
}

/// Carries out `job`, which the lane `key` gave this thread ([`Lanes::next`], or [`Lanes::help`]
/// on a command buffer's thread), with no lock of the device's held: tells the lanes it is done,
/// offers the host each command buffer its carrying out ends the wait of at the gate, then posts
/// its answer. A job taken before a reset is not carried out.
fn carry_out_job(lanes: &Lanes, shared: &Shared, key: Key, job: lanes::Job) {
    let seqno = job.message.header.seqno;
    (shared.host).trace("r0job", &[u64::from(job.message.header.r#type), seqno]);
    let answer = if shared.epoch.load(Ordering::Acquire) == job.epoch {
        control::unheld(shared, &job.message, job.epoch)
    } else {
        None
    };
    (shared.host).trace("r0jobdone", &[seqno]);
    if let Some((context, done)) = lanes.finished(key) {
        (shared.gate).carried_out_offering(context, done, |offer| shared.answer_offered(offer));
    }
    if let Some(answer) = answer {
        shared.post_waiting(&answer, job.epoch);
    }
}

impl Shared {
    /// Posts `message`, for work begun at reset count `epoch`, onto the control completion ring,
    /// waiting for nothing ([`CompleteAnswer::answer`]): here where no answer is handed over before
    /// it, the ring has room and this thread may raise ([`raise_elsewhere`]), else handed to the
    /// control thread behind those, which it wakes unless a thread is posting them already.
    fn post_unwaiting(&self, message: &[u8], epoch: u64) {
        if !self.control_handing.load(Ordering::Acquire)
            && raises_here()
            && self.post_held(self.completion.lock(), message, epoch, false) != Post::NoRoom
        {
            return;
        }
        self.hand_over_control(message, epoch);
    }

    /// Hands `message`, posted at reset count `epoch`, to the control thread to post, after the
    /// answers handed over before it, and wakes that thread unless a thread is posting them
    /// already. Waits for nothing.
    fn hand_over_control(&self, message: &[u8], epoch: u64) {
        let wake = {
            let mut handed = self.control_handed.lock();
            handed.records.push_back(HandedRecord {
                message: message.to_vec(),
                epoch,
                at: now_ns(),
                then: None,
                no_room_since: 0,
                trip_from: 0,
            });
            self.control_handing.store(true, Ordering::Release);
            !handed.posting
        };
        if wake {
            self.wake.wake();
        }
    }

    /// [`Self::post_behind_handed`] on the control completion ring: `message` (where given)
    /// joins the answers handed over where a thread is posting them; else this thread posts them,
    /// oldest first, then it, waiting for room; but where the ring has none while the device is
    /// quiesced, those left stay handed over, in their order. False, with nothing done, where none
    /// is held.
    fn post_behind_control_handed(&self, message: Option<(&[u8], u64)>) -> bool {
        {
            let mut handed = self.control_handed.lock();
            if handed.records.is_empty() && !handed.posting {
                self.control_handing.store(false, Ordering::Release);
                return false;
            }
            if let Some((message, epoch)) = message {
                handed.records.push_back(HandedRecord {
                    message: message.to_vec(),
                    epoch,
                    at: 0,
                    then: None,
                    no_room_since: 0,
                    trip_from: 0,
                });
            }
            if handed.posting {
                return true;
            }
            handed.posting = true;
        }
        loop {
            let record = {
                let mut handed = self.control_handed.lock();
                match handed.records.pop_front() {
                    Some(next) => next,
                    None => {
                        handed.posting = false;
                        self.control_handing.store(false, Ordering::Release);
                        return true;
                    }
                }
            };
            if !self.post_waiting_now(&record.message, record.epoch) {
                let mut handed = self.control_handed.lock();
                handed.records.push_front(record);
                handed.posting = false;
                return true;
            }
        }
    }

    /// Hands `message`, posted at reset count `epoch`, to `queue`'s service thread to post, after
    /// the records handed over before it, and wakes that thread unless a thread is posting them
    /// already. Waits for nothing. `then` is run once `message` is posted or dropped ([`Then`]);
    /// `no_room_since` is since when the post that handed it found the ring with no room, 0 where
    /// it did not look. `message` is dropped at once, and `then` run here, where the queue's
    /// service thread has ended. `trip_from` is [`HandedRecord::trip_from`].
    fn hand_over(
        &self,
        queue: &QueueShared,
        message: &[u8],
        epoch: u64,
        then: Option<Then>,
        no_room_since: u64,
        trip_from: u64,
    ) {
        let wake = {
            let mut handed = queue.handed.lock();
            if handed.closed {
                drop(handed);
                return run(then);
            }
            handed.records.push_back(HandedRecord {
                message: message.to_vec(),
                epoch,
                at: now_ns(),
                then,
                no_room_since,
                trip_from,
            });
            queue.handing.store(true, Ordering::Release);
            !handed.posting
        };
        self.handed_over.fetch_add(1, Ordering::Relaxed);
        if wake {
            queue.wake.wake();
        }
    }

    /// [`CompletionPoster::post_unwaiting`] onto `queue`'s ring: posted here where no record is
    /// handed over before it and the ring has room; else handed over behind them, and as many of
    /// them as the ring takes now posted here, in order ([`Self::post_handed`]).
    fn post_queue_unwaiting(
        &self,
        queue: &QueueShared,
        message: &[u8],
        epoch: u64,
        then: Option<Then>,
    ) {
        // A buffer's completion, where the trip is timed: when rt's handler entered, its GPU end,
        // and the post.
        let (trip_from, trip_end) = trip::take_down();
        let entered = if trip_from != 0 { now_ns() } else { 0 };
        if queue.handing.load(Ordering::Acquire) {
            if trip_from != 0 {
                trip::count(trip::Count::HandedOver);
            }
            self.hand_over(queue, message, epoch, then, behind_since(queue), trip_from);
            if !self.post_handed(queue) {
                queue.wake.wake();
            }
            return;
        }
        if trip_end != 0 {
            trip::set_posting(trip_end);
        }
        let post = self.post_queue(queue, message, epoch);
        if trip_end != 0 {
            trip::set_posting(0);
        }
        if post != Post::NoRoom {
            if post == Post::Done && trip_from != 0 {
                trip_posted(entered, trip_from);
            }
            return run(then);
        }
        self.note_no_room(queue);
        if trip_from != 0 {
            trip::count(trip::Count::HandedOver);
        }
        self.hand_over(queue, message, epoch, then, now_ns(), trip_from);
    }

    /// `queue`'s service thread has ended: no record handed over from now on is posted
    /// ([`Handed::closed`]), and those left are dropped, what follows each run in their order:
    /// here, or by the thread posting them, where one is, which drops them behind the one it took.
    fn close_handed(&self, queue: &QueueShared) {
        let left = {
            let mut handed = queue.handed.lock();
            handed.closed = true;
            if handed.posting {
                return;
            }
            queue.handing.store(false, Ordering::Release);
            std::mem::take(&mut handed.records)
        };
        for record in left {
            run(record.then);
        }
    }

    /// Hands `message` over behind the records handed over on `queue`'s ring, for a post that
    /// may wait, and posts as many of them as the ring takes now, in order, waking the service
    /// thread for the rest. False, with nothing done, where none is held any more: the caller
    /// posts it at once.
    fn post_behind_handed(&self, queue: &QueueShared, message: &[u8], epoch: u64) -> bool {
        {
            let mut handed = queue.handed.lock();
            if handed.records.is_empty() && !handed.posting {
                queue.handing.store(false, Ordering::Release);
                return false;
            }
            handed.records.push_back(HandedRecord {
                message: message.to_vec(),
                epoch,
                at: 0,
                then: None,
                no_room_since: behind_since(queue),
                trip_from: 0,
            });
        }
        if !self.post_handed(queue) {
            queue.wake.wake();
        }
        true
    }

    /// Posts the records handed over on `queue`'s ring, oldest first, as far as the ring has room
    /// now, waiting for no room, with no lock held across a post, and runs what follows each
    /// right after it ([`Then`]); one posted after a reset since it was handed over is dropped as a
    /// post drops it, and so is each once the queue's service thread has ended
    /// ([`Self::close_handed`]). True where none is left; false where one found no room (it is
    /// kept, first, for a later look) or another thread is posting them (which posts any handed
    /// over meanwhile in its turn). A record that found no room, and its spell of the ring, are
    /// noted for the service thread to tell ([`Self::tell_queue_ring`]). Timed for the host's trace
    /// where it times posts on this thread (`qhanded`, [`Host::trace`]).
    fn post_handed(&self, queue: &QueueShared) -> bool {
        if !self.host.times_posts_here() {
            return self.post_handed_counted(queue).0;
        }
        let began = now_ns();
        let (none_left, posted) = self.post_handed_counted(queue);
        let ns = now_ns().saturating_sub(began);
        self.host.trace("qhanded", &[queue.obj_id, posted, ns]);
        none_left
    }

    /// [`Self::post_handed`], and how many records it took off the hand-over and posted (or
    /// dropped as a post drops it).
    fn post_handed_counted(&self, queue: &QueueShared) -> (bool, u64) {
        let mut posted = 0;
        {
            let mut handed = queue.handed.lock();
            if handed.posting {
                return (false, posted);
            }
            if handed.records.is_empty() {
                queue.handing.store(false, Ordering::Release);
                return (true, posted);
            }
            handed.posting = true;
        }
        loop {
            let (mut record, closed) = {
                let mut handed = queue.handed.lock();
                match handed.records.pop_front() {
                    Some(next) => (next, handed.closed),
                    None => {
                        handed.posting = false;
                        queue.handing.store(false, Ordering::Release);
                        return (true, posted);
                    }
                }
            };
            let post = if closed {
                Post::Dropped
            } else {
                self.post_queue(queue, &record.message, record.epoch)
            };
            if post == Post::NoRoom {
                if record.no_room_since == 0 {
                    record.no_room_since = now_ns();
                    self.note_no_room(queue);
                }
                #[cfg(test)]
                {
                    let stop = self.before_put_back.lock().clone();
                    if let Some(stop) = stop {
                        stop(queue.obj_id);
                    }
                }
                let mut handed = queue.handed.lock();
                // Closed meanwhile, no thread looks at the records again: this one is dropped.
                if !handed.closed {
                    handed.records.push_front(record);
                    handed.posting = false;
                    return (false, posted);
                }
            }
            posted += 1;
            if post == Post::Done && record.trip_from != 0 {
                trip_posted(record.at, record.trip_from);
            }
            if record.at != 0 {
                let waited = now_ns().saturating_sub(record.at);
                self.handed_wait_ns.fetch_max(waited, Ordering::Relaxed);
            }
            if record.no_room_since != 0 {
                let mut untold = queue.untold.lock();
                untold.waits += 1;
                untold.longest_ns = untold
                    .longest_ns
                    .max(now_ns().saturating_sub(record.no_room_since));
            }
            run(record.then);
        }
    }

    /// A post found `queue`'s completion ring with no room and handed its record over: where the
    /// ring had room at its post before, a full spell begins, noted for the service thread to
    /// tell ([`Self::tell_queue_ring`]).
    fn note_no_room(&self, queue: &QueueShared) {
        if !queue.full.swap(true, Ordering::Relaxed) {
            queue.untold.lock().spells += 1;
        }
    }

    /// On `queue`'s service thread: tells the host of the full spells and the posts that waited
    /// for room noted since it last told ([`RingDegradation::QueueRingFull`],
    /// [`RingDegradation::QueuePostWaited`]), with a line each, and at most once a second how many
    /// records were handed over in all, and the longest one waited for a thread to post it since
    /// the last such line: the process's first at info, a path a guest's load takes, and the later
    /// ones at debug. Told here, not where they were noted: the platform's threads that hand
    /// records over write no line.
    fn tell_queue_ring(&self, queue: &QueueShared) {
        let untold = std::mem::take(&mut *queue.untold.lock());
        if untold.spells > 0 {
            log::warn!(
                "queue {:#x}'s completion ring is full: posts that wait for nothing hand their \
                 records to its service thread, which posts them as the guest takes more",
                queue.obj_id
            );
            for _ in 0..untold.spells {
                self.host.ring_degraded(RingDegradation::QueueRingFull);
            }
        }
        if untold.waits > 0 {
            log::warn!(
                "{} records handed over onto queue {:#x}'s full completion ring waited for room, \
                 the longest {:.1} ms",
                untold.waits,
                queue.obj_id,
                untold.longest_ns as f64 / 1e6
            );
            for _ in 0..untold.waits {
                self.host.ring_degraded(RingDegradation::QueuePostWaited);
            }
        }
        let now = now_ns();
        let last = self.handed_logged_ns.load(Ordering::Relaxed);
        let over = self.handed_over.load(Ordering::Relaxed);
        if over > 0
            && now.saturating_sub(last) >= 1_000_000_000
            && self
                .handed_logged_ns
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let waited = self.handed_wait_ns.swap(0, Ordering::Relaxed);
            let level = if last == 0 {
                log::Level::Info
            } else {
                log::Level::Debug
            };
            log::log!(
                target: "reims_vgpu_graphics::handed",
                level,
                "{over} completion records handed over to the queues' threads in all, from \
                 threads that may not post them or wait for room; the longest wait for a thread \
                 to post one since the last line: {} us",
                waited / 1_000
            );
        }
    }
}

/// `lock` held, waited for until `by` on [`now_ns`]'s clock where given: `None` where `by` came
/// first.
fn lock_by<T>(lock: &Mutex<T>, by: Option<u64>) -> Option<MutexGuard<'_, T>> {
    match by {
        None => Some(lock.lock()),
        Some(by) => lock.try_lock_for(Duration::from_nanos(by.saturating_sub(now_ns()))),
    }
}

/// A completion ring locked: waiting for it where `wait`, else only where no other thread holds
/// it.
fn lock_ring(ring: &Mutex<Producer>, wait: bool) -> Option<MutexGuard<'_, Producer>> {
    if wait {
        Some(ring.lock())
    } else {
        ring.try_lock()
    }
}

/// The centre of pixel `at` of a window's `mode`, as a place over a scanout of `pixels`: the
/// window's mode is the scanout's but while the two change.
fn pixel_centre(at: (u16, u16), mode: (u16, u16), pixels: (u32, u32)) -> (f64, f64) {
    (
        (f64::from(at.0) + 0.5) * f64::from(pixels.0) / f64::from(mode.0),
        (f64::from(at.1) + 0.5) * f64::from(pixels.1) / f64::from(mode.1),
    )
}

/// A `POINTER_MOTION` of `dx`, `dy` and `wheel`, the buttons `buttons` down.
fn motion_event(dx: i32, dy: i32, wheel: i32, buttons: u32) -> RgfxPointerMotion {
    RgfxPointerMotion {
        header: event_header(RGFX_EVT_POINTER_MOTION),
        dx,
        dy,
        wheel,
        buttons,
    }
}

/// The header of an event that answers no command: `seqno` 0, the size set when it is sized.
fn event_header(r#type: u32) -> RgfxMsgHeader {
    RgfxMsgHeader::of(r#type, 0, 0)
}

/// The messages a guest has yet to take, `untaken`, by `type`, the most numerous first
/// ([`Producer::untaken_types`]), as the log says them: the three most common types each with its
/// number, the others with one.
fn named_untaken(untaken: &[(u32, u32)]) -> String {
    let (named, others) = untaken.split_at(untaken.len().min(3));
    let mut parts: Vec<String> = (named.iter())
        .map(|(r#type, count)| format!("{count} of type {type:#x}"))
        .collect();
    let others: u32 = others.iter().map(|(_, count)| count).sum();
    if others > 0 {
        parts.push(format!("{others} of others"));
    }
    if parts.is_empty() {
        parts.push("none".into());
    }
    parts.join(", ")
}

/// A `SUBMIT_ROOM` record: its header alone, `seqno` 0. One the guest's posts wait for nothing of
/// only has them look again, so it is a window's settle's ask too ([`Settle`]).
fn submit_room() -> Vec<u8> {
    sized(&event_header(RGFX_EVT_SUBMIT_ROOM))
}

#[cfg(test)]
pub(crate) mod tests;
