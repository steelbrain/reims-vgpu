//! The rt platform's command buffers ([`RtCommandBuffer`]): rt's, each recorded as it is encoded
//! and handed to rt's submit thread at its commit.
//!
//! - **Handlers.** rt runs a command buffer's scheduled handlers once its submit thread has
//!   scheduled it (for one that presents a drawable, once its submission has gone to the driver),
//!   and its completed handlers after them, once the GPU has finished it, each kind in the order
//!   added. All run on the threads of rt's completion side, called its completion thread here: the
//!   one that waits on the GPU, `m2v-complete`, `m2v-host` for what comes due while it waits, or an
//!   `m2v-standby` while a handler keeps one of those. A queue's handlers run one at a time, in its
//!   order. Between those of two queues, and notifications, no order is kept, as Metal keeps none,
//!   not even where one's work waited on the GPU for the other's: so nothing that a handler owes
//!   another queue is left to it (`super::owed_merges`). Core's
//!   submission handlers run before its scheduled handlers, and its completion-seen handlers before
//!   its completed handlers, whatever the order they were added in: so the command buffer holds
//!   each kind until its commit, which hands rt one scheduled handler that runs the submission
//!   handlers and then the scheduled ones, and one completed handler that runs the completion-seen
//!   handlers and then the completed ones. A submission handler therefore runs on rt's completion
//!   thread, never inside the commit, and does not hold the submission back. A handler added after
//!   the commit is Metal's refusal (its validation stops it): counted (`rt-refused-metal`), and it
//!   never runs.
//! - **What a completed handler learns**: rt's status and error then, and its GPU times, in
//!   nanoseconds of rt's host clock (`metal2vulkan_runtime::host_time`); none where either is 0,
//!   as for a command buffer that ended with an error. rt's errors are Metal's
//!   `MTLCommandBufferErrorDomain` codes, as Metal answers its GPU's recovery (measured on the M3
//!   Max, macOS 27.0.1, the bundle's `rgfxCommandBufferError`): of the work a lost device ends,
//!   the hang `Timeout` (2) and its victims `Internal` (1). Metal's hang is the oldest command
//!   buffer not complete: here the earliest submitted of those rt ends as in flight
//!   (`DeviceLost { in_flight: true }`), which is the first of them it ends, as its completion
//!   thread ends the work in flight in its order of submission. It is answered as the hang, once
//!   for the device ([`RtDevice::loss`]); every other command buffer rt ends at the loss or after
//!   (in flight after it, held, not yet submitted or committed later) is a victim, so where none
//!   was in flight every one is. A command buffer rt ended without running (its device quiesced,
//!   its queue abandoned) is `Internal` (1) too. One rt failed for a command that used a texture
//!   of `Memoryless` storage as Metal fails it (rt's `InvalidResource`: a blit that reads or
//!   writes one, mipmaps of one past its first level, a draw or a dispatch whose function uses a
//!   texture slot that holds one, a `useResource:` of one, a pass that resolves into one) is
//!   `InvalidResource` (9), as Metal's is (metal2vulkan's probes `memoryless_uses.m` and
//!   `memoryless_bind.m`, an M3 Max under macOS 27.0.1). One rt ended because the submission of
//!   a part of it ran out of memory twice, its device kept (rt's `OutOfMemory`), is
//!   `OutOfMemory` (8), the code Metal names for it. Each command buffer's answer is made as it
//!   completes, by a completed handler its commit adds ahead of core's ([`Failure`]), and kept:
//!   its handlers and `error` read the same one.
//! - **The signals of one ended out of memory.** rt never runs a command buffer whose submission
//!   ran out of memory, and withdraws its event signals: each event keeps its value, and the
//!   command buffers that wait for a withdrawn one would be held until something signals past it,
//!   which nothing may. Its device lives, so nothing ends them either. So the first completed
//!   handler of such a command buffer raises each event it was to signal to its value
//!   ([`signal_unrun`]), before core's handlers tell the guest of the signals and of the error, as
//!   a stand-in signals for a command buffer whose commit is refused. The work that waited goes
//!   on, over what the command buffer did not write. Counted ([`SIGNALS_UNRUN`]).
//! - **Ended at its commit.** A command buffer whose commit rt refuses runs none of its handlers and
//!   makes none of its signals, and its caller stands in for it. One nothing stands in for is
//!   committed with `commit_or_end`: refused, it ends in error behind its queue's earlier work,
//!   as one ended out of memory does (`end_refused`).
//! - **A lost device's line.** rt writes nothing at a loss, and nothing makes the device again:
//!   the first of its command buffers that fails with the device lost writes one line on stderr
//!   for the device, naming its GPU (name, PCI vendor and device IDs), the Vulkan call the device
//!   was first lost at and what it returned (rt's `Device::loss`, set before any command buffer
//!   ends with the device lost: rt's own call, or a window swapchain's that met the loss first,
//!   which the swapchain reports to rt, rt's `Device::report_loss`), and how many of its command
//!   buffers were committed and not complete then, the one failing among them ([`DeviceLoss`]).
//!   A line right after it says when the loss came against the GPU's last completion rt saw
//!   (rt's `Device::loss_timing`, set with `Device::loss`): how long before the loss the
//!   completion thread last saw the device's work complete, and how many command buffers were in
//!   flight then, or that it saw none complete; who met the loss (rt's `LossMetBy`: its submit
//!   thread, its completion thread, or this crate, which reported it); how long the failing call
//!   was inside the driver, where rt timed it (its submit thread's `vkQueueSubmit2`, its completion
//!   thread's wait), and, for a failing `vkQueueSubmit2`, whether one of rt's frees ran beside it;
//!   rt's frees in flight at the loss; the ranges rt freed in the second before the loss, as a
//!   fault report names them; and the command buffers in flight, the oldest first, each with how
//!   far the GPU came in it (rt's `GpuProgress`: not begun, begun and not ended, ended, or that the
//!   driver gave no timestamps) and the pipelines it holds (or that rt gave no time of the loss,
//!   which it gives for every loss it knows). The next names the device's driver with its version
//!   and the host's system with its own ([`DeviceLoss::driven_by`]), as a report made later may
//!   come from a host updated since. Where rt named the call, the fault's lines follow
//!   (`super::fault`): the driver's report of the fault (rt's `DeviceLoss::fault`, or that rt read
//!   none, then rt's record of the last command buffers, read from the device), and each address it
//!   names placed among the decoders' live objects, with the nearest below and above where none
//!   holds it, and among the tables' objects' ranges released before the loss. Two lines
//!   follow, whether rt named the call or not: the command buffers committed and
//!   not complete, the oldest committed first, each with its context, its commit's time and its
//!   encoders' kinds, and, for one of the host's own, what its encoders render into and bind and
//!   what its blits read and write, by the guest's ids and the host's roles (a window
//!   swapchain's image, the scanout's import, ...); and what the oldest's encoders name: its
//!   render passes' attachments, the heaps and resources they declare and the buffers they bind
//!   (`super::fault`'s docs, "The command buffers in flight"). Then come the lines of what each
//!   decoder kept of the guest's pipeline states, those the command buffers not complete set and
//!   those created or ended near the last completion (`super::fault`'s docs, "The guest's
//!   pipeline states"). Then, where the library set one
//!   ([`at_loss`]), a line of what the GPU's other users in the process answer, given the
//!   device's DXGI adapter: on Windows, why each Direct3D device the library's video holds on
//!   that adapter was removed, read there and nowhere else. Each commit adds its command buffer
//!   to its device's list before rt has it, and its first completed handler takes it off; a
//!   window swapchain's clear at its retire, which the swapchain commits on rt itself, is listed
//!   from before its commit until the swapchain's wait for it returns ([`DeviceLoss::listing`]).
//!   Each command buffer that fails with the device lost is counted, `rt-device-lost`, in the
//!   process's degradation counts (docs/conventions.md). Then each command buffer rt ends as in
//!   flight writes a line of its own, naming the work the guest knows it by, as its caller named
//!   it (`CommandBuffer::names_work`): the guest's command buffer, by its object id, and the
//!   object ids of the first compute and the first render pipeline state its encoders set, or
//!   `none`; one the caller named nothing for, the host's own, says so, with its encoders as its
//!   entry on the list names them (`super::fault::Flights::told`). A command buffer cut in
//!   parts writes one line however many of its parts are lost in flight. The first
//!   [`IN_FLIGHT_NAMED`] write theirs, and the next a line that the rest are counted only: each is
//!   counted, `rt-device-lost-in-flight`. The device is lost from rt's
//!   `Device::loss` on ([`RtDevice::is_lost`]): its swapchains make no Vulkan call on it but their
//!   ends' destroys (`super::swapchain`'s docs, "A lost device").
//!   One its caller failed for a deferred buffer's memory rt refused
//!   (`CommandBuffer::fail_out_of_memory`, `super::buffer`'s "Deferred memory") ends with
//!   `OutOfMemory` (8) where rt gave it no error of its own: its status, once rt's is completed,
//!   is an error, and its error, then, that one. One its caller failed for a blit or compute
//!   command answered as dropped (`super::blit`, [`Stop::answer`]), or for a command it added for
//!   itself that rt refused (`CommandBuffer::fail_internal`), ends so with `Internal` (1), and so
//!   does one with an execution of an indirect command buffer's dispatches rt refused as it
//!   recorded it at the commit
//!   (`super::icb`), where its refusal at the call would have been answered as dropped. The first
//!   set is the one it ends with.
//! - **Encoders**: blit encoders ([`super::blit`]), compute encoders ([`super::compute`]), of
//!   the serial dispatch type or the descriptor's (another value is Metal's refusal, nil), and
//!   render encoders ([`super::render`]) of the pass the descriptor keeps
//!   ([`super::descriptor`]): a pass Metal refuses, or rt does, is nil, counted.
//! - **Copies of host pages** (`super::copied`): its encoders note each copy they set or declare
//!   an object over, as Metal makes resident only those, and its commit adds its process's
//!   escaped copies, which the caller names before any encoder (`reaches_escaped`) and its parts
//!   take from it, when its commands may reach unbound memory (`rt::CommandBuffer::reads_unbound`
//!   or `writes_unbound`), declaring each escaped one to rt (`declare_read_block` when only
//!   `reads_unbound` holds, or `use_heap` in an encoder of rt's of its own with no dispatch when
//!   `writes_unbound` holds; `super::copied`'s docs, "Declared to rt"); before copying in,
//!   `refine_writes` demotes copies whose block `rt.wrote_block` proves no command wrote to
//!   read-only when `!writes_unbound`. Its commit copies the CPU's writes into those before rt is
//!   handed the command buffer, and where a use of one can still write it its first completed
//!   handler merges the GPU's writes back into their pages, before core's completion-seen
//!   handlers.
//! - **Handed on** ([`hand_on`]): the completed handlers of a command buffer whose first merges a
//!   copy back do not run on rt's completion thread, which retires every queue's work and would
//!   wait for the merge, but on the platform's queue of handlers handed on
//!   (`reims-vgpu.rt-handed-on`), one at a time, in the order rt's thread handed them on; and so
//!   do those of every command buffer rt completes while handlers handed on have not yet run, so
//!   each queue's completed handlers run in the order rt completes its command buffers, as
//!   before. So do those of a command buffer that completes while a merge is due that an earlier
//!   one owes, of whichever queue, and the merge runs first (`super::owed_merges`): rt may begin
//!   its handlers before it has begun the other's. `waitUntilCompleted` returns once they ran, as
//!   rt's does for those it runs; on that queue, as on rt's thread, it answers at once for a
//!   command buffer completed and is rt's refusal for one not yet completed (`WaitOnOwnThread`),
//!   which would wait for itself.
//! - **What it keeps**: the pipeline states its encoders set ([`Kept`]), from their set until it
//!   completes, released after its completed handlers ran. It keeps no texture or sampler state:
//!   an index of the platform's own their release gives back waits for every command buffer
//!   committed before the release, by the device's commit order (`super::texture`'s
//!   `OwnIndices`), which its first completed handler advances as it takes it off the device's
//!   command buffers in flight (`super::fault`'s `Flights`).
//! - **Tiled textures the platform takes itself** (`super::tiled`): its encoders note each such
//!   texture they use whose bytes are to take, and its commit takes them first, in a command
//!   buffer committed ahead of it.
//! - **Parts.** A part is an ordinary rt command buffer of the same queue, committed on it: `split`
//!   commits the work so far and answers the next part, `part` makes one uncommitted, and
//!   `commit_part` commits the command buffer as a part, raising where it may not be cut. rt's
//!   submit thread groups the queue's submissions itself. A group held for room may be passed
//!   by another queue. Send through the last part before any commit that may use its
//!   results. For parts confined to bound buffers, a whole render confined to independent
//!   Private images needs no such hint ([`Dispatches`]). Event waits still hold.
//!   A command buffer may be cut but while an
//!   encoder is open, and once committed. rt's indirect command buffers are read by the GPU as an
//!   execution runs, whichever part holds it (`super::icb`), and rt builds no rate map, residency
//!   or command predication, so nothing else keeps one whole. The guest buffer's status, error,
//!   GPU times and handlers are core's, from its parts. Each part's entry in its device's command
//!   buffers in flight says which part it is, by its number among the parts
//!   committed, and how many there are, or have been so far while the last is to come
//!   (`super::fault::CbParts`): a `split` or `commit_part` commits a part that is not the last.
//! - **A pass cut** (`split_pass`): the open render pass ends in the part so far, every attachment
//!   stored, and goes on in the next part, which loads them (rt's
//!   `RenderCommandEncoder::continue_in`, which carries every binding, inline byte, state,
//!   declaration and fence of the encoder). The encoder's mark of itself open, the pipeline state
//!   it keeps, its attachments' uses and its names go on in the next part
//!   (`super::render`'s `RtRenderEncoder::continue_in`). A tiled texture's bytes are taken once, at
//!   the earlier part's commit. The pass stays whole where rt keeps it so, where it
//!   resolves an attachment, where the part uses a copy of host pages, and under the recorder.
//! - **Its tag**: each commit gives rt's command buffer the guest's command buffer's object id
//!   as its tag, by which rt's record of its queue's last command buffers names it
//!   (`super::fault`'s docs, "rt's record of the last command buffers"); one of the host's own
//!   keeps rt's 0.
//! - **The trace** (`core::trace`), where it is on: each command buffer's completion writes the
//!   Vulkan platform's `cbdone`, with its commit's time and rt's submission and GPU times
//!   ([`trace_commit`]), so a traced walk splits a command buffer's wait at its submission's end
//!   and its GPU's start and end; each signal and wait of an event it encodes, as rt takes it,
//!   writes `evsignal` or `evwait`, with the command buffer, as its `cbdone` names it, the event
//!   and the value ([`trace_event_op`]), so a traced walk finds the command buffer that signals the
//!   value another waits for; and commits and completions write rt's metrics, first-use waits and
//!   lowerings among them, at most every 50 ms ([`trace_metrics`]).
//! - **The trip** (`core::trip`), where the host installed its clock: when rt's completed handler
//!   entered, on the thread that runs the decoder's handlers, and each commit's call into rt.
//!
//! Every call rt refuses answers as Metal's answers where it fails (nothing encoded, nil, no
//! wait), counted under the refusal's kind ([`rt_refused`]); never a death. Two kinds say more, as
//! the guest would wait for good, or lose work it is told ran:
//! - **A commit** rt refuses is the platform's raise ([`rt_raise`]), as what waits for the command
//!   buffer or for its signals would wait for good otherwise. It runs none of its handlers, its
//!   status is an error from then on, and a wait for it returns at once. **An event's wait** rt
//!   could not end the commands before is one too, as what follows it would run unordered.
//! - **An encoder or a command** rt refuses for want of the device's or the host's memory is
//!   dropped, and fails its command buffer with `OutOfMemory` (8), the error Metal gives one it
//!   has no memory for ([`Kept::refused`]).

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use metal2vulkan_runtime as rt;

use crate::core::collections::KeyBuild;
use crate::core::platform::command::{
    CommandBuffer, CompletedHandler, CompletedInfo, EscapedCopies, PassMoved, PassWhole,
    ScheduledHandler, SplitAccess, WorkNames, run_completed,
};
use crate::core::platform::event::EventRef;
use crate::core::platform::os::Clock as _;
use crate::core::platform::stage::held_past_breaches;
use crate::core::platform::types::{CommandBufferStatus, NsErrorText};
use crate::core::platform::values::{ComputePassDesc, NilCause, RenderPassDesc};
use crate::core::platform::{Handle, ObjId, Platform};
use crate::core::raise::refusals;
use crate::core::raise::{Raise, RaiseId, RaiseResult};
use crate::core::sync::{Condvar, Mutex};
use crate::core::trace;
use crate::core::work::{SerialQueue, enter_ours};
use crate::recorder::recorded;

use super::blit::{RtBlitEncoder, Stop};
use super::compute::RtComputeEncoder;
use super::device::RtDevice;
use super::diag::{Use, Uses};
use super::icb::ProcessCommands;
use super::owed_merges::OwedMerges;
use super::render::RtRenderEncoder;
use super::texture::{RtTexture, refused_metal};
use super::tiled::Takes;
use super::unbuilt::{RtRefusal, nil_cause, refused_as, rt_raise, rt_refused};
use super::{RtObj, RtPlatform};

/// `MTLCommandBufferErrorDomain`, the domain of a failed command buffer's error.
const ERROR_DOMAIN: &str = "MTLCommandBufferErrorDomain";

/// `MTLCommandBufferErrorInternal`.
const ERROR_INTERNAL: i64 = 1;

/// `MTLCommandBufferErrorTimeout`.
const ERROR_TIMEOUT: i64 = 2;

/// The degradation code of a command buffer that fails with its device lost (the module's docs,
/// "A lost device's line").
const DEVICE_LOST: &str = "rt-device-lost";

/// What [`at_loss`] sets: the line a device's loss adds after its own, of the lost device's DXGI
/// adapter's LUID.
type LossLine = fn(Option<[u8; 8]>) -> String;

/// The line a device's loss adds after its own, given the device's DXGI adapter's LUID
/// ([`at_loss`]); none where the library set none.
static AT_LOSS: OnceLock<LossLine> = OnceLock::new();

/// Sets the line a device's first loss writes after its own (the module's docs, "A lost device's
/// line"): what `line` answers, a whole line with its newline, given the lost device's DXGI
/// adapter's LUID (`HostGpu::luid`). The first set holds for the process. On Windows the
/// library's video sets it, to say why each Direct3D device it holds on that adapter was removed.
pub fn at_loss(line: fn(Option<[u8; 8]>) -> String) {
    let _ = AT_LOSS.set(line);
}

/// The degradation code of a command buffer rt ends as in flight at its device's loss, counted
/// once however many of its parts it ends so (the module's docs, "A lost device's line").
const DEVICE_LOST_IN_FLIGHT: &str = "rt-device-lost-in-flight";

/// How many command buffers lost in flight on a device write a line naming their work (the
/// module's docs, "A lost device's line"): the first few, of a loss that ends every command buffer
/// in flight, and the next writes that the rest are counted only.
const IN_FLIGHT_NAMED: usize = 8;

/// The degradation code of an event signal the platform makes for a command buffer rt never ran,
/// its submission out of memory or its commit refused (the module's docs, "The signals of one
/// ended out of memory" and "Ended at its commit").
const SIGNALS_UNRUN: &str = "rt-signals-of-unrun";

/// The degradation code of an execution of an indirect command buffer's draws that rt refused as it
/// recorded it behind the command buffer's commit, once the GPU had given the draws their pipeline
/// states (`super::icb`): none of them drew, and the command buffer completed without them. The
/// refusal is counted under its kind too, as at a call.
pub(super) const DRAWS_DROPPED: &str = "rt-draw-execution-dropped";

/// `MTLCommandBufferErrorOutOfMemory`.
const ERROR_OUT_OF_MEMORY: i64 = 8;

/// `MTLCommandBufferErrorInvalidResource`.
const ERROR_INVALID_RESOURCE: i64 = 9;

/// A handler as rt runs it.
type Handler = Box<dyn FnOnce(&rt::CommandBuffer) + Send>;

/// The number of the last commit the trace timed ([`trace_commit`]).
static TRACED_COMMITS: AtomicU64 = AtomicU64::new(0);

/// When the trace last wrote rt's metrics ([`trace_metrics`]), on its clock.
static METRICS_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// The least time between two of the trace's `rtmetrics` lines, in nanoseconds: 50 ms.
const METRICS_EVERY: u64 = 50_000_000;

/// Where the trace is on (`core::trace`), a completed handler that writes `cb`'s `cbdone`, which
/// the commit runs before core's: the event and values the trace's readers read for each
/// command buffer; and rt's metrics, where
/// they are due ([`trace_metrics`]). The command buffer is named by its address, and numbered in
/// the order of the commits the trace timed. `cbdone`'s times are rt's (the module's docs, what
/// a completed handler learns), on rt's host clock (`metal2vulkan_runtime::host_time`:
/// `CLOCK_MONOTONIC` on Linux, `CLOCK_MONOTONIC_RAW` on macOS, the performance counter on
/// Windows), which is the trace's own clock wherever the platform installs it
/// (`crate::gpu::timing::trace_clock`): each is moved onto the trace's clock by the two clocks'
/// difference read at the handler, which is then only the time between those two reads; 0 stays
/// 0.
fn trace_commit(cb: &rt::CommandBuffer) -> Option<Handler> {
    if !trace::on() {
        return None;
    }
    let n = TRACED_COMMITS
        .fetch_add(1, Ordering::Relaxed)
        .wrapping_add(1);
    let id = address(cb);
    let at = trace::now();
    trace_metrics(at);
    Some(Box::new(move |made: &rt::CommandBuffer| {
        let host = rt::host_time();
        let now = trace::now();
        let on_trace = |t: u64| -> u64 {
            if t == 0 {
                return 0;
            }
            let moved = i128::from(t) + i128::from(now) - i128::from(host);
            u64::try_from(moved.max(0)).unwrap_or(u64::MAX)
        };
        // cbdone (timed at its handler): command buffer, commit number, then its commit, its
        // submission's start and end, its GPU's start and end, in the trace's nanoseconds
        let times = [
            made.kernel_start_time(),
            made.kernel_end_time(),
            made.gpu_start_time(),
            made.gpu_end_time(),
        ]
        .map(on_trace);
        let [kernel_start, kernel_end, gpu_start, gpu_end] = times;
        trace::event_at(
            now,
            "cbdone",
            &[id, n, at, kernel_start, kernel_end, gpu_start, gpu_end],
        );
        trace_metrics(now);
    }))
}

/// Writes rt's metrics (`rtmetrics`), and more of its counts with its gauges (`rtcounts`), to the
/// trace at `now`, its clock's time, where [`METRICS_EVERY`] has passed since the last write: a
/// commit and a completion call it, so a stall with neither has a line at most that long before
/// it and one at its end.
fn trace_metrics(now: u64) {
    let last = METRICS_WRITTEN.load(Ordering::Relaxed);
    if now.saturating_sub(last) < METRICS_EVERY
        || (METRICS_WRITTEN.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed))
            .is_err()
    {
        return;
    }
    let Some(m) = super::device::metrics() else {
        return;
    };
    // rtmetrics: rt's counts since its device was made: first-use waits, their nanoseconds and
    // the longest; the nanoseconds commits waited for the submission lock and the longest;
    // `VkSubmitInfo2`s and `vkQueueSubmit2` calls; `VkPipeline`s created; lowerings made and
    // lowerings read from the cache directory; submissions made while rt's block-maker thread was
    // inside a `vkFreeMemory`; that thread's `vkAllocateMemory` and `vkFreeMemory` calls, and those
    // of them that waited first for a `vkQueueSubmit2` call inside the driver; the states' main
    // pipelines their finishes made and the finishes' nanoseconds; and the first-use waits for a
    // main pipeline no finish had made, their nanoseconds and the longest. A value added goes at
    // the end, after those a reader of an older trace knows.
    trace::event_at(
        now,
        "rtmetrics",
        &[
            m.first_use_waits,
            m.first_use_wait_nanos,
            m.first_use_wait_max_nanos,
            m.commit_lock_wait_nanos,
            m.commit_lock_wait_max_nanos,
            m.submit_infos,
            m.submissions,
            m.pipelines_created,
            m.translations,
            m.translations_loaded,
            m.submissions_during_frees,
            m.maker_memory_calls,
            m.maker_yields,
            m.finished_pipelines,
            m.finished_pipeline_nanos,
            m.first_use_unfinished_waits,
            m.first_use_unfinished_wait_nanos,
            m.first_use_unfinished_wait_max_nanos,
        ],
    );
    trace::event_at(now, "rtcounts", &counts(&m));
}

/// How many values a trace's `rtcounts` event holds (`counts`).
pub(super) const COUNTS: usize = 24 + super::device::OVER_COPY_METRICS + 7;

/// The values of the `rtcounts` event of `m`, rt's metrics, with rt's gauges as they are now. A
/// value added goes at the end, after those a reader of an older trace knows.
fn counts(m: &rt::Metrics) -> Vec<u64> {
    let wall = crate::os::OsClock::new().now_wall().as_nanos();
    let g = super::device::gauges().unwrap_or_default();
    // rtcounts: the wall clock's nanoseconds since 1970, which line the trace up with a guest's
    // wall clock; then more of rt's counts since its device was made: the takes from its pool,
    // their bytes, their nanoseconds in all and the longest; the host's writes of zeros into
    // blocks, their bytes and nanoseconds, and the bytes zeroed in all; the blocks a GPU fill
    // zeroed and their bytes; new textures' images cleared, their bytes and the barriers after
    // them; textures' allocations of their own, then texture blocks' allocations, each the count
    // and the bytes; the `VkDeviceMemory` allocations made for blocks and their bytes; the waits
    // for the block-maker thread and the longest; the barriers and passes recorded; the
    // over-copies and their bytes, those over an imported block, then each cause's
    // (`device::over_copy_counts`); then rt's gauges now: its live textures, attachment views,
    // held descriptor slots, buffers and `VkDeviceMemory` allocations, then its compiled kernels
    // alive (a state's or only its map's) and the entries of its map of compiled contents,
    // compute and render
    let head = [
        wall,
        m.takes.count,
        m.takes.bytes,
        m.takes.total_nanos,
        m.takes.longest_nanos,
        m.zero_writes.count,
        m.zero_writes.bytes,
        m.zero_writes.total_nanos,
        m.bytes_zeroed,
        m.block_zero_fills,
        m.block_zero_fill_bytes,
        m.texture_clears,
        m.texture_clear_bytes,
        m.texture_clear_barriers,
        m.texture_allocations.count,
        m.texture_allocations.bytes,
        m.texture_block_allocations.count,
        m.texture_block_allocations.bytes,
        m.blocks_made,
        m.block_bytes_made,
        m.maker_waits,
        m.maker_wait_max_nanos,
        m.barriers,
        m.passes,
    ];
    let over = (super::device::over_copy_counts(m).into_iter()).map(|(_, count)| count);
    let gauges = [
        g.textures,
        g.attachment_views,
        g.descriptor_slots,
        g.buffers,
        g.blocks,
        g.kernels,
        g.kernel_entries,
    ];
    let counts: Vec<u64> = head.into_iter().chain(over).chain(gauges).collect();
    debug_assert_eq!(counts.len(), COUNTS);
    counts
}

/// Writes to the trace, where it is on, an event op that `cb` encoded and rt took: `kind`, then
/// the command buffer, named as its `cbdone` names it, the event, by its object's address (one
/// shared event's signals and waits name the same), and the value.
fn trace_event_op(kind: &str, cb: &rt::CommandBuffer, event: &rt::Event, value: u64) {
    // evsignal, evwait: command buffer, event, value
    trace::event(kind, &[address(cb), address(event), value]);
}

/// `of`'s address, which names it in the trace.
fn address<T>(of: &T) -> u64 {
    u64::try_from(std::ptr::from_ref(of).addr()).unwrap_or_default()
}

/// The command buffers whose completed handlers rt's completion thread handed on ([`hand_on`])
/// and that have not yet run.
static HANDED: AtomicUsize = AtomicUsize::new(0);

/// The queue that runs the completed handlers handed on ([`hand_on`]), made at the first.
static HANDED_ON: OnceLock<SerialQueue> = OnceLock::new();

thread_local! {
    /// Whether this thread runs a command buffer's completed handlers handed on ([`hand_on`]).
    static RUNS_HANDED: Cell<bool> = const { Cell::new(false) };
}

/// Whether a command buffer's completed handlers handed on ([`hand_on`]) are yet to run, which its
/// wait waits for after rt's.
#[derive(Default)]
struct Handed {
    /// Whether they were handed on and have not yet run.
    pending: Mutex<bool>,
    /// Woken once they ran.
    ran: Condvar,
    /// What a commit leaves here until rt completes the command buffer, as rt drops what it holds
    /// of one it refuses.
    left: Mutex<Left>,
}

/// What the completion of a command buffer committed is still to do ([`Handed::left`]).
#[derive(Default)]
struct Left {
    /// Its event signals, for where rt never runs it ([`signal_unrun`]).
    signals: Vec<(rt::Event, u64)>,
    /// Core's completion-seen handlers, then its completed ones, of one that ends where rt
    /// refuses it (`commit_or_end`); any other's are rt's alone.
    handlers: Vec<Handler>,
}

impl Handed {
    /// Returns once no handlers handed on are yet to run.
    fn wait(&self) {
        let mut pending = self.pending.lock();
        while *pending {
            self.ran.wait(&mut pending);
        }
    }
}

/// A command buffer's number among its device's command buffers committed and not settled
/// (`super::fault::Flights`), from its commit until the last of its completed handlers has run
/// ([`hand_on`]), or rt refused its commit: 0 until it is listed.
struct SettleMark {
    /// Its device's command buffers committed.
    flights: Arc<super::fault::Flights>,
    /// Its number there, or 0.
    number: AtomicU64,
}

impl SettleMark {
    /// A mark not yet listed, on `flights`.
    fn new(flights: &Arc<super::fault::Flights>) -> Arc<SettleMark> {
        Arc::new(SettleMark {
            flights: Arc::clone(flights),
            number: AtomicU64::new(0),
        })
    }

    /// Settles it, once.
    fn settled(&self) {
        self.flights.settled(self.number.swap(0, Ordering::SeqCst));
    }
}

/// rt's completed handler that runs `handlers`, a command buffer's (the module's docs, "Handed
/// on"): on rt's completion thread, unless `merges` (the first of them merges a copy back),
/// handlers handed on are yet to run or a merge `owed` is due, when it hands them on to
/// [`HANDED_ON`], behind the merges due, `handed` holding them yet to run until they ran. Once they
/// ran, wherever they ran, the command buffer settles (`settle`). Each run there is a step of the
/// exit gate (`crate::exit_gate`), and parks for good once the process's exit closed it. A run on
/// rt's thread is timed (`super::handler_times`). Its `card`'s record is made as it enters
/// (`core::trip`).
fn hand_on(
    handlers: impl FnOnce(&rt::CommandBuffer) + Send + 'static,
    merges: bool,
    handed: Arc<Handed>,
    card: Option<Arc<crate::core::trip::Card>>,
    settle: Arc<SettleMark>,
    owed: Arc<OwedMerges>,
) -> impl FnOnce(&rt::CommandBuffer) + Send + 'static {
    move |made: &rt::CommandBuffer| {
        // rt's completion thread posts the guest's completions and raises its interrupt from the
        // handlers it runs: on the guest's wake path (`crate::os::ask_wake_slice`).
        crate::os::ask_wake_slice();
        // When it entered, and the GPU's idle before it and its end, for the decoder's handlers'
        // trip, and its record on the card (`core::trip`).
        let entered = crate::core::trip::stamp();
        let gpu = if entered != 0 {
            crate::core::trip::gpu_times(
                made.kernel_end_time(),
                made.gpu_start_time(),
                made.gpu_end_time(),
            )
        } else {
            None
        };
        let end = card.map_or(0, |card| {
            card.completed(
                entered,
                rt::host_time(),
                made.gpu_start_time(),
                made.gpu_end_time(),
            )
        });
        #[cfg(test)]
        if let Some(stop) = merges.then(|| owed.stop.lock().take()).flatten() {
            stop();
        }
        let due = owed.due();
        if !merges && due.is_empty() && HANDED.load(Ordering::SeqCst) == 0 {
            crate::core::trip::set_handler(entered, false, gpu, end);
            super::handler_times::time(|| handlers(made));
            crate::core::trip::set_handler(0, false, None, 0);
            settle.settled();
            return;
        }
        HANDED.fetch_add(1, Ordering::SeqCst);
        *handed.pending.lock() = true;
        let made = made.clone();
        let queue = HANDED_ON.get_or_init(|| {
            SerialQueue::new(&crate::os::OsThreads::new(), "reims-vgpu.rt-handed-on")
        });
        queue.exec_async(move || {
            // The handlers handed on post the guest's completions and raise its interrupt: on
            // the guest's wake path (`crate::os::ask_wake_slice`), from whichever worker runs them.
            crate::os::ask_wake_slice();
            let Some(step) = crate::exit_gate::step() else {
                crate::exit_gate::stay()
            };
            let was = RUNS_HANDED.replace(true);
            (due.iter()).for_each(|(commands, merge)| merge.run(commands));
            crate::core::trip::set_handler(entered, true, gpu, end);
            handlers(&made);
            crate::core::trip::set_handler(0, false, None, 0);
            settle.settled();
            RUNS_HANDED.set(was);
            drop((made, step));
            *handed.pending.lock() = false;
            handed.ran.notify_all();
            HANDED.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

/// Raises each of `signals`, the events a command buffer was to signal and their values, where rt
/// ended it as its submission ran out of memory, which withdrew them, or refused its commit
/// (the module's docs, "The signals of one ended out of memory" and "Ended at its commit"): `why`
/// says which. Not called for any other end: the signals of one that ran were made, and a lost or
/// quiesced device ends whatever waits for one.
fn signal_unrun(why: &str, signals: Vec<(rt::Event, u64)>) {
    let count = signals.len();
    for (event, value) in signals {
        // A value the event has passed, one an earlier part signalled among them, changes nothing.
        event.restore_signaled_value(value);
        crate::answer::count_kind(SIGNALS_UNRUN);
    }
    // Once per boot; later ones at debug, counted (`core::logging`).
    log::warn!(
        kind:% = SIGNALS_UNRUN;
        "{why}: its {count} event signals are made here, so what waits for them goes on \
         ({SIGNALS_UNRUN})"
    );
}

/// Whether rt's command buffer `cb` completed or ended.
fn finished(cb: &rt::CommandBuffer) -> bool {
    matches!(
        cb.status(),
        rt::CommandBufferStatus::Completed | rt::CommandBufferStatus::Error
    )
}

/// At most one committed buffer prefix which rt may hold for room on
/// this device. Until something can read or overwrite its bytes, let rt
/// choose another queue's ready group. The next possible consumer sends
/// the whole prefix before its own commit, as does installing a new one.
///
/// No wait on a queue, submission, or completion is made under this
/// lock. Only rt's send hint, which sets a FIFO position and wakes its
/// submit thread. No handler takes this lock. Drop the old handles outside.
#[derive(Default)]
pub(super) struct Dispatches {
    pending: AtomicBool,
    tail: Mutex<Option<(rt::CommandQueue, rt::CommandBuffer)>>,
}

impl Dispatches {
    fn pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    fn before(&self, access: Option<SplitAccess>) {
        if !self.pending() {
            return;
        }
        let mut tail = self.tail.lock();
        if let Some((queue, buffer)) = &*tail {
            if access == Some(SplitAccess::Images) && !finished(buffer) {
                crate::answer::count_measure("renders-with-queued-dispatches");
                return;
            }
            queue.send_now(buffer);
        }
        let old = tail.take();
        self.pending.store(false, Ordering::Release);
        drop(tail);
        drop(old);
    }

    fn remember(&self, queue: &rt::CommandQueue, buffer: &rt::CommandBuffer) {
        let mut tail = self.tail.lock();
        let prior = tail.replace((queue.clone(), buffer.clone()));
        // Another context may have finished a split since our first part.
        if let Some((queue, buffer)) = &prior {
            queue.send_now(buffer);
        }
        self.pending.store(true, Ordering::Release);
        drop(tail);
        drop(prior);
        crate::answer::count_measure("queued-buffer-dispatches");
    }
}

/// `id<MTLCommandBuffer>` on metal2vulkan-runtime.
pub struct RtCommandBuffer {
    /// rt's command buffer.
    rt: rt::CommandBuffer,
    /// rt's queue, which makes its parts.
    queue: rt::CommandQueue,
    /// The device, which `device` answers.
    device: RtObj<RtDevice>,
    /// The handlers until the commit (the module's docs), and whether it was made.
    held: Mutex<Held>,
    /// Its encoders made and not yet ended ([`OpenMark`]).
    open: Arc<AtomicUsize>,
    /// What it keeps until it completes.
    kept: Kept,
    /// Its error as Metal's, made as it completes ([`Failure`]).
    failure: Arc<Failure>,
    /// Its process's escaped copies (`super::copied`), which each of its commits (and its parts')
    /// that may reach unbound memory syncs, where the caller named them (`reaches_escaped`).
    escapes: OnceLock<EscapedCopies>,
    /// Whether its completed handlers, handed on, have run ([`hand_on`]).
    handed: Arc<Handed>,
    /// Its device's resets' begins and ends as it was made, or as the command buffer it was cut
    /// from was (`super::fault::Flights::resets`): its completion merges nothing back into the
    /// guest's pages once another came (`super::copied`'s docs, "Not after a reset").
    resets: u64,
    /// Its command buffer's parts, which each part cut from it shares, for its entry in its
    /// device's command buffers in flight (`super::fault::CbParts`): each commit counts one.
    parts: Arc<super::fault::CbParts>,
    /// Whether its commit is a cut's (`split`, `commit_part`), its part not its command buffer's
    /// last.
    cut: AtomicBool,
    /// The code of Metal's error it ended with where rt refused its commit: it runs no work and no
    /// handler, and rt never completes it.
    refused: OnceLock<i64>,
    /// For the tests: it is one rt ends as its submission ran out of memory. rt is given none of
    /// its event signals, as rt withdraws them, and its first completed handler reads that error
    /// (rt's own stand-in for a failed submission is its tests' alone).
    #[cfg(test)]
    unrun: AtomicBool,
}

/// A command buffer's error as Metal's (the module's docs, "What a completed handler learns"):
/// made at its first read, which a completed handler its commit adds ahead of core's makes, and
/// kept.
struct Failure {
    /// Its error as Metal's, once read.
    error: OnceLock<NsErrorText>,
    /// Its device's loss ([`RtDevice::loss`]).
    loss: Arc<DeviceLoss>,
    /// What rt says of its device's loss ([`LossCause`]), which the loss's lines name.
    cause: Box<dyn Fn() -> LossCause + Send + Sync>,
    /// The guest's names for its work, which its line names where rt ends it as in flight at the
    /// loss, as its caller named them, or the command buffer it was cut from held them
    /// (`names_work`).
    work: OnceLock<Arc<WorkNames>>,
    /// Its number in its device's command buffers committed and not complete
    /// (`super::fault::Flights`), from its commit until its first completed handler runs; 0 for
    /// none.
    flight: AtomicU64,
}

impl Failure {
    /// The answer of rt's `error`, made at the first that is not `None` and kept.
    fn read(&self, error: Option<rt::CommandBufferError>) -> Option<NsErrorText> {
        let error = error?;
        let work = self.work.get().map(Arc::as_ref);
        let flight = self.flight.load(Ordering::SeqCst);
        Some(
            self.error
                .get_or_init(|| ns_error(error, &self.loss, &*self.cause, work, flight))
                .clone(),
        )
    }

    /// Its first completed handler's part: reads its error, then takes it off its device's
    /// command buffers not complete ([`DeviceLoss`]), and their list (`super::fault::Flights`).
    fn completed(&self, error: Option<rt::CommandBufferError>) {
        drop(self.read(error));
        self.loss.open.fetch_sub(1, Ordering::SeqCst);
        let flight = self.flight.swap(0, Ordering::SeqCst);
        self.loss.flights.remove(flight);
    }
}

/// What rt says of a device's loss, which the loss's lines name (the module's docs, "A lost
/// device's line"), each `None` before the loss.
#[derive(Default)]
struct LossCause {
    /// Its cause: the Vulkan call it came at, what that returned, and the fault's report (rt's
    /// `Device::loss`).
    loss: Option<rt::DeviceLoss>,
    /// When it came against the last completion of the device's work rt saw (rt's
    /// `Device::loss_timing`).
    timing: Option<rt::LossTiming>,
}

/// A device's loss as its command buffers see it (the module's docs, "What a completed handler
/// learns" and "A lost device's line"), which each of them keeps.
pub struct DeviceLoss {
    /// The GPU, as the line names it: its name, and its PCI vendor and device IDs.
    gpu: String,
    /// Whether a command buffer in flight at the loss was answered as the hang.
    hung: AtomicBool,
    /// Whether the loss's line was written.
    said: AtomicBool,
    /// How many command buffers rt ended as in flight at the loss came to write their lines
    /// ([`Self::lost_in_flight`]).
    in_flight: AtomicUsize,
    /// Its command buffers committed and not complete: a commit adds one before rt has it (and
    /// takes it off where rt refuses it), and its first completed handler takes it off once its
    /// error is read, so a failing command buffer counts itself.
    open: AtomicI64,
    /// What the loss's fault is placed among (`super::fault`).
    watch: super::fault::FaultWatch,
    /// Its command buffers committed and not complete, which the loss's lines list
    /// (`super::fault`'s docs, "The command buffers in flight"), by their commit order, which the
    /// platform's own indices given back wait on (`super::texture`'s `OwnIndices`).
    flights: Arc<super::fault::Flights>,
    /// Its GPU's DXGI adapter's LUID (`HostGpu::luid`), which [`at_loss`]'s line is given; `None`
    /// where the device names none.
    luid: Option<[u8; 8]>,
    /// The device's driver with its version, as the driver names both; empty where nothing told it.
    driver: String,
}

impl DeviceLoss {
    /// The loss of a device of the GPU `gpu`, before any, its fault placed among nothing.
    pub fn new(gpu: String) -> DeviceLoss {
        DeviceLoss::watching(gpu, super::fault::FaultWatch::default())
    }

    /// The loss of a device of the GPU `gpu`, before any, its fault placed among what `watch`
    /// sees (`super::fault`).
    pub fn watching(gpu: String, watch: super::fault::FaultWatch) -> DeviceLoss {
        DeviceLoss {
            gpu,
            hung: AtomicBool::new(false),
            said: AtomicBool::new(false),
            in_flight: AtomicUsize::new(0),
            open: AtomicI64::new(0),
            watch,
            flights: Arc::default(),
            luid: None,
            driver: String::new(),
        }
    }

    /// The loss of a device whose driver is `driver`, its name and version.
    pub fn driven_by(self, driver: String) -> DeviceLoss {
        DeviceLoss { driver, ..self }
    }

    /// The loss of a device on the DXGI adapter of `luid` (`HostGpu::luid`), which [`at_loss`]'s
    /// line is given.
    pub fn on_adapter(self, luid: Option<[u8; 8]>) -> DeviceLoss {
        DeviceLoss { luid, ..self }
    }

    /// What its fault is placed among (`super::fault`).
    pub(super) fn watch(&self) -> &super::fault::FaultWatch {
        &self.watch
    }

    /// Its command buffers committed and not complete, by their commit order (`super::fault`'s
    /// docs, "The command buffers in flight").
    pub(super) fn flights(&self) -> &Arc<super::fault::Flights> {
        &self.flights
    }

    /// Lists `flight`, a command buffer of rt's that the platform commits on rt itself rather than
    /// through its command buffers (a window swapchain's clear at its retire, `super::swapchain`),
    /// among the device's command buffers committed and not complete, as a commit lists its
    /// command buffer, before rt has it: counted among them, and on their list (`super::fault`'s
    /// docs, "The command buffers in flight"), until the answer goes, once the caller's wait for
    /// it returned or rt refused its commit.
    pub(super) fn listing(&self, flight: super::fault::Flight) -> Listed<'_> {
        let number = self.flights.add(flight);
        self.open.fetch_add(1, Ordering::SeqCst);
        Listed { loss: self, number }
    }

    /// rt ended a command buffer as in flight at the loss, the guest's names for its work `work`
    /// where its caller named them, else its number on the list of those in flight, `flight`:
    /// counted, once however many of its parts it ends so, and, of the first [`IN_FLIGHT_NAMED`],
    /// each writes a line naming them, or, for one of the host's own, its encoders as its entry
    /// on the list names them ([`super::fault::Flights::told`]); the next writes that the rest are
    /// counted only (the module's docs, "A lost device's line").
    fn lost_in_flight(&self, work: Option<&WorkNames>, flight: u64) {
        if work.is_some_and(|work| !work.first_told()) {
            return;
        }
        crate::answer::count_kind(DEVICE_LOST_IN_FLIGHT);
        let n = self.in_flight.fetch_add(1, Ordering::SeqCst);
        let line = match (n.cmp(&IN_FLIGHT_NAMED), work) {
            (std::cmp::Ordering::Greater, _) => return,
            (std::cmp::Ordering::Equal, _) => format!(
                "reims-vgpu: more command buffers were lost in flight on the rt platform's \
                 device on {}: the degradation counts give how many in all \
                 ({DEVICE_LOST_IN_FLIGHT})\n",
                self.gpu
            ),
            (std::cmp::Ordering::Less, Some(work)) => {
                let named = |id: u64| match id {
                    0 => "none".to_owned(),
                    id => format!("{id:#x}"),
                };
                let (compute, render) = work.firsts();
                format!(
                    "reims-vgpu: the guest's command buffer {:#x} was lost in flight on the rt \
                     platform's device on {}, its encoders' first compute pipeline state {} and \
                     first render pipeline state {} ({DEVICE_LOST_IN_FLIGHT})\n",
                    work.cb(),
                    self.gpu,
                    named(compute),
                    named(render)
                )
            }
            (std::cmp::Ordering::Less, None) => {
                let encoders = match self.flights.told(flight) {
                    Some(encoders) => format!(", {encoders}"),
                    None => String::new(),
                };
                format!(
                    "reims-vgpu: a command buffer of the host's own, which the guest does not \
                     number, was lost in flight on the rt platform's device on {}{encoders} \
                     ({DEVICE_LOST_IN_FLIGHT})\n",
                    self.gpu
                )
            }
        };
        say_lost(&line);
    }

    /// A command buffer failed with the device lost: counted, and the first writes the loss's
    /// line, with what rt says of it, which `cause` reads ([`LossCause`]), and the lines that
    /// follow it (the module's docs, "A lost device's line").
    fn lost(&self, cause: &dyn Fn() -> LossCause) {
        crate::answer::count_kind(DEVICE_LOST);
        if self.said.swap(true, Ordering::SeqCst) {
            return;
        }
        // The time of these lines, as the host has it (`super::fault`'s docs) and on rt's clock.
        // They may be written about a second after rt met the loss, 1.08 s in a stand-in loss: a
        // completion is counted back from here. rt's own time of the loss already holds how long
        // the driver took to tell of it, 5 and 11 s after the GPU stopped.
        let (when, now) = (super::fault::wall_now(), rt::host_time());
        let open = self.open.load(Ordering::SeqCst).max(0);
        let LossCause { loss, timing } = cause();
        let at = match &loss {
            Some(rt::DeviceLoss { call, result, .. }) => format!(" at {call} ({result:?})"),
            None => " with no call rt named".to_owned(),
        };
        say_lost(&format!(
            "reims-vgpu: the rt platform's device on {} was lost{at}, with {open} command buffers \
             committed and not complete: every command buffer fails from here on, and nothing \
             makes the device again ({DEVICE_LOST})\n",
            self.gpu
        ));
        // How long ago the last completion rt saw came.
        let idle = (timing.as_ref()).map_or(0, |timing| {
            (timing.last_completion).map_or(0, |last| now.saturating_sub(last))
        });
        let held: Vec<rt::BoundState> = (timing.iter())
            .flat_map(|timing| timing.unfinished.iter().flat_map(|cb| &cb.pipelines))
            .filter_map(|held| held.state)
            .collect();
        let timing = match timing {
            Some(timing) => timing.to_string(),
            None => "rt gave no time of the loss".to_owned(),
        };
        say_lost(&format!(
            "reims-vgpu: the rt platform's device on {} at its loss: {timing}\n",
            self.gpu
        ));
        if !self.driver.is_empty() {
            say_lost(&format!(
                "reims-vgpu: the rt platform's device on {} at its loss: its driver is {}, on {}\n",
                self.gpu,
                self.driver,
                crate::os::host_version()
            ));
        }
        // The driver's report of the fault, its addresses placed (`super::fault`).
        if let Some(loss) = &loss {
            for line in self.watch.lines(&self.gpu, loss.fault.as_deref(), when) {
                say_lost(&line);
            }
        }
        // The command buffers committed and not complete (`super::fault`).
        for line in self.flights.lines(&self.gpu, when) {
            say_lost(&line);
        }
        // What the decoders kept of the guest's pipeline states, those the command buffers in
        // flight held among them (`super::fault`).
        let fault = loss.as_ref().and_then(|loss| loss.fault.as_deref());
        for line in self.watch.pipelines(&self.gpu, fault, &held, (when, idle)) {
            say_lost(&line);
        }
        // The heaps' budgets as the last look before the loss saw them (`super::heaps`).
        if let Some(heaps) = super::heaps::text() {
            say_lost(&format!(
                "reims-vgpu: the rt platform's device on {}, at its loss: {heaps}\n",
                self.gpu
            ));
        }
        // What the GPU's other users answer, read here alone (`at_loss`).
        if let Some(line) = AT_LOSS.get() {
            say_lost(&line(self.luid));
        }
        // The report is in the log before anything else happens here: a driver that lost its device
        // may crash next, and no crash waits for the log's writer.
        crate::core::logging::settle();
    }
}

/// A command buffer the platform committed on rt itself, listed among its device's command
/// buffers committed and not complete ([`DeviceLoss::listing`]) until this goes.
pub(super) struct Listed<'a> {
    /// The device's loss, which lists it.
    loss: &'a DeviceLoss,
    /// Its number on the list.
    number: u64,
}

impl Drop for Listed<'_> {
    /// It is complete, or rt refused its commit: off the count and the list.
    fn drop(&mut self) {
        self.loss.open.fetch_sub(1, Ordering::SeqCst);
        self.loss.flights.remove(self.number);
    }
}

/// The lost devices' lines the process wrote, on whichever thread: rt's completion thread runs
/// the completed handler that writes one (`Failure::completed`).
#[cfg(test)]
static SAID_LOST: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Writes a lost device's `line` on stderr, as the platform's other degradation lines
/// (`super::unbuilt`); a test reads them (`SAID_LOST`).
fn say_lost(line: &str) {
    super::unbuilt::say(line);
    #[cfg(test)]
    SAID_LOST.lock().push(line.to_owned());
}

/// A command buffer's handlers until its commit hands them to rt, each kind in the order added,
/// and whether that commit was made.
#[derive(Default)]
struct Held {
    /// Whether the command buffer was committed: a handler added since is refused.
    committed: bool,
    /// What the complete buffer can reach, where the decoder proved it.
    access: Option<SplitAccess>,
    /// The preceding queued part's private progress point, if any.
    progress: Option<(rt::Event, u64)>,
    /// The event signals rt took for it, each with its value, for where rt never runs it
    /// ([`signal_unrun`]).
    signals: Vec<(rt::Event, u64)>,
    /// Core's submission handlers.
    submission: Vec<Handler>,
    /// Core's scheduled handlers.
    scheduled: Vec<Handler>,
    /// Core's taken handlers.
    taken: Vec<Handler>,
    /// Core's completion-seen handlers.
    seen: Vec<Handler>,
    /// Core's completed handlers.
    completed: Vec<Handler>,
    /// What it owes the command buffers that complete behind it (`CommandBuffer::owes`).
    owes: Vec<Box<dyn FnOnce() + Send>>,
    /// In a process that records, the recorder's hook of its commit, run first of the handlers
    /// that can tell the guest of its completion ([`crate::recorder::RecCommandBuffer`]).
    recorder: Option<Box<dyn FnOnce() + Send>>,
}

impl crate::recorder::RecCommandBuffer for RtObj<RtCommandBuffer> {
    fn rec_raw(&self) -> rt::CommandBuffer {
        self.rt.clone()
    }

    /// Kept for the commit under way, which runs it after the merge of the host pages it copied
    /// and before core's handlers (`commit`).
    fn rec_on_seen(&self, seen: Box<dyn FnOnce() + Send>) {
        self.held.lock().recorder = Some(seen);
    }
}

impl RtCommandBuffer {
    /// The command buffer over rt's `made`, of `queue` and `device`, for the guest process that
    /// holds the indirect command buffers `process` names.
    pub fn new(
        made: rt::CommandBuffer,
        queue: rt::CommandQueue,
        device: RtObj<RtDevice>,
        process: ProcessCommands,
    ) -> RtCommandBuffer {
        let rt_device = queue.device().clone();
        let resets = device.loss().flights().resets();
        let failure = Arc::new(Failure {
            error: OnceLock::new(),
            loss: Arc::clone(device.loss()),
            cause: Box::new(move || LossCause {
                loss: rt_device.loss(),
                timing: rt_device.loss_timing(),
            }),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        });
        RtCommandBuffer {
            rt: made,
            queue,
            device,
            held: Mutex::new(Held::default()),
            open: Arc::default(),
            kept: Kept::of(process),
            failure,
            escapes: OnceLock::new(),
            handed: Arc::default(),
            resets,
            parts: Arc::default(),
            cut: AtomicBool::new(false),
            refused: OnceLock::new(),
            #[cfg(test)]
            unrun: AtomicBool::new(false),
        }
    }

    /// Hands rt the signal of `event` to `value`.
    fn rt_signal(&self, event: &rt::Event, value: u64) -> Result<(), rt::Error> {
        #[cfg(test)]
        if self.unrun.load(Ordering::SeqCst) {
            return Ok(());
        }
        self.rt.encode_signal_event(event, value)
    }

    /// rt's command buffer.
    pub fn rt(&self) -> &rt::CommandBuffer {
        &self.rt
    }

    /// Adds `handler` to the list `list` picks, or refuses it, counted, once the command buffer
    /// was committed. Whether it was added.
    fn hold(
        &self,
        sel: &'static str,
        list: fn(&mut Held) -> &mut Vec<Handler>,
        handler: Handler,
    ) -> bool {
        let mut held = self.held.lock();
        if held.committed {
            drop(held);
            rt_refused(sel, &rt::Error::Refused(rt::Refusal::Committed));
            return false;
        }
        list(&mut held).push(handler);
        true
    }

    /// The mark of an encoder made now, open until it ends ([`OpenMark`]).
    fn opened(&self) -> OpenMark {
        OpenMark::new(&self.open)
    }

    /// Whether its encoders name their operands (`super::fault`'s `Operands`): a command buffer of
    /// the host's own, which its caller named no work for (`names_work`, which names it before
    /// any encoder).
    fn names_operands(&self) -> bool {
        self.failure.work.get().is_none()
    }

    /// A compute encoder of `dispatch_type`, made by `sel`: nil where rt refuses it, counted, and
    /// told the command buffer ([`Kept::refused`]).
    fn compute_encoder_of(
        &self,
        sel: &'static str,
        dispatch_type: rt::DispatchType,
    ) -> Option<RtObj<RtComputeEncoder>> {
        match self.rt.compute_command_encoder(dispatch_type) {
            Ok(encoder) => {
                let concurrent = dispatch_type == rt::DispatchType::Concurrent;
                let (mark, kept) = (self.opened(), self.kept.clone());
                let fills = Arc::clone(self.device.stage_fills());
                Some(RtObj::new(RtComputeEncoder::new(
                    encoder, mark, kept, concurrent, fills,
                )))
            }
            Err(error) => {
                self.kept.refused(&error);
                rt_refused(sel, &error);
                None
            }
        }
    }

    /// Why it may not be cut into parts now, as rt refuses a commit: an encoder is open but
    /// `may_open` of them, 1 for the one whose pass is cut, or it was committed.
    fn uncuttable(&self, may_open: usize) -> Option<rt::Refusal> {
        if self.open.load(Ordering::SeqCst) != may_open {
            return Some(rt::Refusal::EncoderOpen);
        }
        (self.held.lock().committed).then_some(rt::Refusal::Committed)
    }

    /// The next part, made on its queue: waits, as `commandBuffer` does, while the queue's most
    /// command buffers are made and not yet completed. `None` where rt refuses it (a quiesced
    /// device, a wait for room on rt's own handler thread), counted: then it is kept whole.
    fn next_part(&self) -> Option<RtObj<RtCommandBuffer>> {
        match self.queue.command_buffer() {
            Ok(made) => {
                let (queue, device) = (self.queue.clone(), self.device.clone_ref());
                let process = self.kept.process().clone();
                let mut part = RtCommandBuffer::new(made, queue, device, process);
                part.resets = self.resets;
                part.parts = Arc::clone(&self.parts);
                if let Some(escapes) = self.escapes.get() {
                    let _ = part.escapes.set(escapes.clone());
                }
                if let Some(work) = self.failure.work.get() {
                    let _ = part.failure.work.set(Arc::clone(work));
                }
                Some(RtObj::new(part))
            }
            Err(error) => {
                rt_refused("commandBuffer", &error);
                None
            }
        }
    }
}

/// What a command buffer keeps from its encoders' sets until it completes: the objects whose drop
/// gives back what the work recorded with them reads, by their identity, each once. A pipeline
/// state's drop gives back its sampler indices (`super::pipeline`), which rt's recorded work reads
/// while rt keeps its own state. The commit hands them to a completed handler, which drops them
/// after core's; a command buffer never committed drops them with itself.
/// It holds too its uses of textures over an imported block, for the boot diagnostics
/// (`super::diag`), which its commit counts, the tiled textures it used whose bytes its commit
/// takes (`super::tiled`), whether its caller failed it for a deferred buffer's memory
/// ([`Failed`]), the copies of host pages it used, which its commit and completion sync
/// (`super::copied`), its encoders' names, which its commit takes for its device's
/// list of command buffers in flight (`super::fault`'s `Encoded`), and the indirect command
/// buffers of its guest process (`super::icb`).
#[derive(Clone, Default)]
pub struct Kept(Arc<Recording>);

/// The encoders share their command buffer's recording. Cloning the
/// handle takes one reference. The lists still have independent locks,
/// and completed handlers can keep the failure code on its own.
#[derive(Default)]
struct Recording {
    objects: Mutex<KeptObjects>,
    uses: Uses,
    takes: Takes,
    failed: Failed,
    copies: super::copied::Used,
    encoded: super::fault::Encoded,
    process: ProcessCommands,
}

/// The objects a command buffer keeps ([`Kept`]), by their identity, on the fixed hasher.
type KeptObjects = HashMap<ObjId, Box<dyn Send>, KeyBuild>;

/// The code of Metal's error a command buffer was failed with, 0 for none, the first set kept: by
/// its caller for a deferred buffer's memory rt refused (`CommandBuffer::fail_out_of_memory`) or
/// for a command dropped or refused (`CommandBuffer::fail_internal`), or by an encoder or a command
/// of it rt refused for want of memory ([`Kept::refused`]) (the module's docs, "What a completed
/// handler learns").
#[derive(Clone, Default)]
struct Failed(Arc<AtomicI64>);

/// The bit [`Failed`] holds beside the code of a command buffer whose commit rt refused and that
/// ended all the same.
const NEVER_RAN: i64 = 1 << 32;

impl Failed {
    /// The code the command buffer was failed with; `None` where it was not.
    fn code(&self) -> Option<i64> {
        Some(self.0.load(Ordering::Acquire) & !NEVER_RAN).filter(|&code| code != 0)
    }

    /// Whether the command buffer was failed.
    fn holds(&self) -> bool {
        self.code().is_some()
    }

    /// Ends the command buffer, whose commit rt refused, with `code`, whatever rt says of it.
    fn unrun(&self, code: i64) {
        self.0.store(code | NEVER_RAN, Ordering::Release);
    }

    /// Whether rt refused its commit and it ended all the same ([`Self::unrun`]).
    fn never_ran(&self) -> bool {
        self.0.load(Ordering::Acquire) & NEVER_RAN != 0
    }

    /// Fails the command buffer with `code`, unless it was failed already.
    fn fail(&self, code: i64) {
        let _ = self
            .0
            .compare_exchange(0, code, Ordering::AcqRel, Ordering::Acquire);
    }
}

impl Kept {
    /// Of a command buffer that kept nothing yet, for the guest process of `process`.
    fn of(process: ProcessCommands) -> Kept {
        Kept(Arc::new(Recording {
            objects: Mutex::default(),
            uses: Uses::default(),
            takes: Takes::default(),
            failed: Failed::default(),
            copies: super::copied::Used::default(),
            encoded: super::fault::Encoded::default(),
            process,
        }))
    }

    /// The indirect command buffers of its guest process (`super::icb`).
    pub(super) fn process(&self) -> &ProcessCommands {
        &self.0.process
    }

    /// Its uses of textures over an imported block (`super::diag`).
    pub fn uses(&self) -> &Uses {
        &self.0.uses
    }

    /// The tiled textures it used whose bytes are to take (`super::tiled`).
    pub fn takes(&self) -> &Takes {
        &self.0.takes
    }

    /// The copies of host pages it used, to sync at its commit and completion (`super::copied`).
    pub fn copies(&self) -> &super::copied::Used {
        &self.0.copies
    }

    /// Its encoders' names, each joined as its encoder ends (`super::fault`'s `Naming`).
    pub fn encoded(&self) -> &super::fault::Encoded {
        &self.0.encoded
    }

    /// An encoder of it used `texture` as `how` says: a use for the boot diagnostics
    /// ([`Uses::add`]), of a tiled texture whose bytes are to take, a take at its commit
    /// ([`Takes::used`]), of a texture over a copy, the copy's use (`super::copied::Used`), one
    /// that can write it unless the texture is a blit's source or is bound to a shader's slot and
    /// no shader writes it (`RtTexture::shader_writes`).
    pub fn used(&self, texture: &RtObj<RtTexture>, how: Use) {
        self.0.uses.add(texture, how);
        self.0.takes.used(texture);
        let writes = match how {
            Use::Slot => texture.shader_writes(),
            Use::Blitted => false,
            Use::Rendered | Use::BlittedInto => true,
        };
        self.0.copies.texture(texture, writes);
    }

    /// Fails the command buffer with `OutOfMemory` (8), unless it was failed already, where rt
    /// refused an encoder or a command of it with `error` for want of the device's or the host's
    /// memory ([`nil_cause`]): the work is not in it, which Metal's guest learns by that error.
    /// Any other refusal is counted where it is met; one of a guest's blit or compute command that
    /// is not Metal's fails its command buffer by the command's answer (`Encoded::DROPPED`), and
    /// not here, as a command buffer of the host's own may hold the copies of many surfaces, whose
    /// callers each answer their own refusal.
    pub fn refused(&self, error: &rt::Error) {
        if nil_cause(error) == NilCause::Memory {
            self.0.failed.fail(ERROR_OUT_OF_MEMORY);
        }
    }

    /// [`Self::refused`] of a command of it that `stop` stopped, where rt refused it.
    pub(super) fn stopped(&self, stop: &Stop) {
        if let Stop::Rt(error) = stop {
            self.refused(error);
        }
    }

    /// Keeps the object `object` makes, whose identity is `id`, unless an object of that identity
    /// is kept: `object` runs only where none is.
    pub fn keep(&self, id: ObjId, object: impl FnOnce() -> Box<dyn Send>) {
        self.0.objects.lock().entry(id).or_insert_with(object);
    }

    /// What is kept, taken: none is kept since.
    fn take(&self) -> KeptObjects {
        std::mem::take(&mut *self.0.objects.lock())
    }
}

/// One encoder of a command buffer, open from its make until it ends or goes, rt ending an
/// encoder let go of open: the command buffer counts its open encoders, and is not cut into
/// parts while one is (`RtCommandBuffer`'s `uncuttable`).
pub struct OpenMark {
    /// The command buffer's count of open encoders.
    open: Arc<AtomicUsize>,
    /// Whether this one ended.
    ended: AtomicBool,
}

impl OpenMark {
    /// Whether it marks an encoder not yet ended of the command buffer whose count is `open`.
    pub(super) fn is_of(&self, open: &Arc<AtomicUsize>) -> bool {
        Arc::ptr_eq(&self.open, open) && !self.ended.load(Ordering::SeqCst)
    }

    /// One more open encoder of `open`.
    fn new(open: &Arc<AtomicUsize>) -> OpenMark {
        open.fetch_add(1, Ordering::SeqCst);
        OpenMark {
            open: Arc::clone(open),
            ended: AtomicBool::new(false),
        }
    }

    /// The encoder ended: once, however often it is called.
    pub fn end(&self) {
        if !self.ended.swap(true, Ordering::SeqCst) {
            self.open.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl Drop for OpenMark {
    fn drop(&mut self) {
        self.end();
    }
}

/// rt's handler that runs core's scheduled or submission handler `block`.
fn scheduled(block: ScheduledHandler) -> Handler {
    #[cfg(test)]
    let slot = crate::core::testkit::capture::current_slot();
    Box::new(move |_made: &rt::CommandBuffer| {
        // A callout on rt's thread: marked ours, so a panic here aborts.
        let _env = enter_ours();
        #[cfg(test)]
        crate::core::testkit::capture::with_slot(slot, block);
        #[cfg(not(test))]
        block();
    })
}

/// rt's handler that runs core's completed or completion-seen handler `block` with what the
/// command buffer answers then ([`completed_info`]), its error `failure`'s, failed as `failed`
/// says. Added inside a refusal scope (the graphics lane's), the read and `block` run in one on
/// rt's thread too ([`run_completed`]).
fn completed(block: CompletedHandler, failure: Arc<Failure>, failed: Failed) -> Handler {
    #[cfg(test)]
    let slot = crate::core::testkit::capture::current_slot();
    let carried = refusals::carry();
    Box::new(move |made: &rt::CommandBuffer| {
        // A callout on rt's thread: marked ours, so a panic here aborts.
        let _env = enter_ours();
        let run = || run_completed(carried, || completed_info(made, &failure, &failed), block);
        #[cfg(test)]
        crate::core::testkit::capture::with_slot(slot, run);
        #[cfg(not(test))]
        run();
    })
}

/// What a completed handler learns of `made`, its error `failure`'s, failed as `failed` says (the
/// module's docs).
fn completed_info(made: &rt::CommandBuffer, failure: &Failure, failed: &Failed) -> CompletedInfo {
    if failed.never_ran() {
        return CompletedInfo {
            status: CommandBufferStatus::ERROR,
            error: failed.code().map(refused_error),
            gpu_times_ns: None,
            submitted_ns: None,
        };
    }
    let (start, end) = (made.gpu_start_time(), made.gpu_end_time());
    CompletedInfo {
        status: status_of(made, failed),
        error: error_of(made, failure, failed),
        gpu_times_ns: (start != 0 && end >= start).then_some((start, end)),
        submitted_ns: Some(made.kernel_end_time()).filter(|&at| at != 0),
    }
}

/// The error of a command buffer whose commit rt refused, with Metal's `code`.
fn refused_error(code: i64) -> NsErrorText {
    NsErrorText {
        domain: ERROR_DOMAIN.to_owned(),
        code,
        description: "its commit was refused, and none of its work ran".to_owned(),
    }
}

/// Reports `refused`, the executions of indirect command buffers rt refused as it recorded them
/// behind their calls (`super::icb`), each the command types of its buffer and why, and answers each
/// as the same refusal at its call is answered. One of dispatches fails the command buffer with
/// `Internal` (1), by `failed`, where its refusal is answered as dropped ([`Stop::answer`]). One of
/// draws is dropped alone, as any draw rt refuses, and counted ([`DRAWS_DROPPED`]). Run before core's
/// handlers, so the guest learns of the error with the completion.
fn refused_executions(
    refused: impl IntoIterator<Item = (rt::IndirectCommandType, rt::Error)>,
    failed: &Failed,
) {
    for (types, error) in refused {
        let stop = Stop::Rt(error);
        if super::icb::of_dispatches(types) {
            if stop.answer().dropped() {
                failed.fail(ERROR_INTERNAL);
            }
            super::blit::report("executeCommandsInBuffer: at the commit", stop);
        } else {
            crate::counted_warn!(
                DRAWS_DROPPED,
                "an execution of an indirect command buffer's draws was refused once the GPU had \
                 given them their pipeline states: none of them drew, and the rest of the command \
                 buffer ran"
            );
            super::blit::report("executeCommandsInBuffer: behind the commit", stop);
        }
    }
}

/// `made`'s status as Metal's, an error once completed where `failed` holds (the module's docs,
/// "What a completed handler learns").
fn status_of(made: &rt::CommandBuffer, failed: &Failed) -> CommandBufferStatus {
    match made.status() {
        rt::CommandBufferStatus::Completed if failed.holds() => CommandBufferStatus::ERROR,
        other => status(other),
    }
}

/// `made`'s error as Metal's: rt's, as `failure` answers it, else, once completed, the one
/// `failed` holds (the module's docs, "What a completed handler learns").
fn error_of(made: &rt::CommandBuffer, failure: &Failure, failed: &Failed) -> Option<NsErrorText> {
    if let Some(error) = failure.read(made.error()) {
        return Some(error);
    }
    let completed = matches!(made.status(), rt::CommandBufferStatus::Completed);
    let code = failed.code().filter(|_| completed)?;
    let description = match code {
        ERROR_OUT_OF_MEMORY => {
            "a buffer the command buffer used was refused its memory at that use, or work of it \
             was refused for want of memory"
        }
        _ => {
            "a blit or compute command of the command buffer, or a command its caller added for \
             itself, was refused, and its work was not done"
        }
    };
    Some(NsErrorText {
        domain: ERROR_DOMAIN.to_owned(),
        code,
        description: description.to_owned(),
    })
}

/// rt's status as Metal's raw `MTLCommandBufferStatus`.
fn status(status: rt::CommandBufferStatus) -> CommandBufferStatus {
    match status {
        rt::CommandBufferStatus::NotEnqueued => CommandBufferStatus::NOT_ENQUEUED,
        rt::CommandBufferStatus::Enqueued => CommandBufferStatus::ENQUEUED,
        rt::CommandBufferStatus::Committed => CommandBufferStatus::COMMITTED,
        rt::CommandBufferStatus::Scheduled => CommandBufferStatus::SCHEDULED,
        rt::CommandBufferStatus::Completed => CommandBufferStatus::COMPLETED,
        rt::CommandBufferStatus::Error => CommandBufferStatus::ERROR,
    }
}

/// rt's error as Metal's `NSError` (the module's docs): `Timeout` for the first command buffer
/// lost in flight on the device whose loss is `loss`, `InvalidResource` for one a command failed
/// that used a texture of `Memoryless` storage, `OutOfMemory` for one rt ended because its
/// submission ran out of memory, its device kept, `Internal` for any other; a command buffer
/// that fails with its device lost tells `loss`, with what rt says of it, which `cause` reads
/// ([`LossCause`], [`DeviceLoss::lost`]), and one lost in flight the guest's names for its work,
/// `work`, where its caller named them, or its number on the device's list of command buffers in
/// flight, `flight`, 0 for none ([`DeviceLoss::lost_in_flight`]).
fn ns_error(
    error: rt::CommandBufferError,
    loss: &DeviceLoss,
    cause: &dyn Fn() -> LossCause,
    work: Option<&WorkNames>,
    flight: u64,
) -> NsErrorText {
    if let rt::CommandBufferError::DeviceLost { in_flight } = error {
        loss.lost(cause);
        if in_flight {
            loss.lost_in_flight(work, flight);
        }
    }
    let code = match error {
        rt::CommandBufferError::DeviceLost { in_flight: true }
            if !loss.hung.swap(true, Ordering::SeqCst) =>
        {
            ERROR_TIMEOUT
        }
        rt::CommandBufferError::InvalidResource => ERROR_INVALID_RESOURCE,
        rt::CommandBufferError::OutOfMemory => ERROR_OUT_OF_MEMORY,
        _ => ERROR_INTERNAL,
    };
    NsErrorText {
        domain: ERROR_DOMAIN.to_owned(),
        code,
        description: format!("metal2vulkan-runtime's command buffer failed: {error:?}"),
    }
}

/// rt's event of `event`; `None`, counted as Metal's refusal at `sel`, for nil.
fn rt_event<'a>(
    sel: &'static str,
    event: Option<EventRef<'a, RtPlatform>>,
) -> Option<&'a rt::Event> {
    match event {
        Some(EventRef::Event(event)) => Some(event),
        Some(EventRef::Shared(event)) => Some(event.as_event()),
        None => {
            refused_as(sel, RtRefusal::Refused, &"a nil event");
            None
        }
    }
}

impl RtObj<RtCommandBuffer> {
    /// A peer needs this buffer committed, so the decoder cannot wait
    /// between parts. Keep the queued parts from joining one large GPU
    /// submission. In rt an event signal ends the group at a progress
    /// value on the device's existing timeline. No semaphore or GPU wait
    /// is added. When the previous point has passed, let rt group again.
    fn mark_progress(&self, next: &RtCommandBuffer) {
        let previous = self.held.lock().progress.take();
        let (event, value) = match previous {
            Some((event, n)) => {
                if event.signaled_value() >= n {
                    return;
                }
                (event, n + 1)
            }
            None => match self.queue.device().new_event() {
                Ok(event) => (event, 1),
                Err(error) => {
                    rt_refused("newEvent", &error);
                    return;
                }
            },
        };
        if let Err(error) = self.rt.encode_signal_event(&event, value) {
            rt_refused("encodeSignalEvent:value:", &error);
            return;
        }
        // No command ever waits for this private event. A withdrawn
        // signal can only make the next part take another point.
        next.held.lock().progress = Some((event, value));
        crate::answer::count_measure("dispatch-progress-points");
    }

    /// Cut after a closed encoder. A queued part may also need a
    /// separate progress value, once a peer stopped the walk's pacing.
    fn cut_after(
        &self,
        peer: bool,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::CommandBuffer>> {
        recorded!(
            ("m2v.split", self),
            || -> RaiseResult<Option<<RtPlatform as Platform>::CommandBuffer>> {
                if self.uncuttable(0).is_some() {
                    return Ok(None);
                }
                let Some(next) = self.next_part() else {
                    return Ok(None);
                };
                if peer && !crate::recorder::on() {
                    self.mark_progress(&next);
                }
                self.cut.store(true, Ordering::Relaxed);
                self.commit()?;
                Ok(Some(next))
            }
        )
    }

    /// Hands rt the held handlers (the module's docs), then commits, declaring its process's
    /// escaped copies to rt first when its commands may reach unbound memory, refining writes
    /// against `rt.wrote_block`, copying in the copies of host pages it used and any synced
    /// escaped ones, and merging back those a use of which can write them first of the completed
    /// handlers (`super::copied`), which are then handed on ([`hand_on`]), then the bytes of the
    /// tiled textures it used taken (`super::tiled`). A second commit is Metal's refusal, counted;
    /// a commit rt refuses is counted and raised, as is one whose escaped copies' declaration rt
    /// refuses: its work is not carried out, which its status, its waits and its error then say,
    /// and its handlers never run, but where it `ends`, which runs them ([`Self::end_refused`]; the
    /// module's docs). In a process that records, the recorder writes the memory it reaches that
    /// changed before rt has it ([`crate::recorder::before_commit`]), and takes what its GPU work
    /// wrote after the merge of the host pages it copied, before core's handlers can tell the
    /// guest ([`crate::recorder::completion_seen`]).
    fn commit_as(&self, ends: bool) -> RaiseResult<()> {
        let recorded_call = crate::recorder::rec_call!("commit", self);
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<()> {
            let sel = "commit";
            if self.held.lock().committed {
                rt_refused(sel, &rt::Error::Refused(rt::Refusal::Committed));
                return Ok(());
            }
            // Before the handlers are taken: the recorder's hook joins them (`rec_on_seen`).
            crate::recorder::before_commit(&recorded_call, self);
            let (
                mut submission,
                scheduled,
                handed_over,
                mut seen,
                completed,
                owes,
                recorder,
                signals,
                access,
            ) = {
                let mut held = self.held.lock();
                if held.committed {
                    drop(held);
                    rt_refused(sel, &rt::Error::Refused(rt::Refusal::Committed));
                    return Ok(());
                }
                held.committed = true;
                let take = std::mem::take::<Vec<Handler>>;
                (
                    take(&mut held.submission),
                    take(&mut held.scheduled),
                    take(&mut held.taken),
                    take(&mut held.seen),
                    take(&mut held.completed),
                    std::mem::take(&mut held.owes),
                    held.recorder.take(),
                    std::mem::take(&mut held.signals),
                    held.access,
                )
            };
            self.device.dispatches.before(access);
            submission.extend(scheduled);
            // Core's own stay with `handed` where a refusal is to run them.
            let mut handlers = Vec::new();
            if ends {
                handlers.append(&mut seen);
                handlers.extend(completed);
            } else {
                seen.extend(completed);
            }
            *self.handed.left.lock() = Left { signals, handlers };
            // The recorder's hook goes after the merge, the error and the trace's cbdone, before
            // core's handlers.
            if let Some(hook) = recorder {
                seen.insert(0, Box::new(move |_made: &rt::CommandBuffer| hook()));
            }
            // The trace's cbdone goes after its error and its merge, before core's handlers.
            if let Some(done) = trace_commit(&self.rt) {
                seen.insert(0, done);
            }
            // Its error is made before core's handlers run, as rt completes it, so a lost
            // device's hang is the first it ends in flight (the module's docs). Its GPU times join
            // the pacing line's GPU time (`crate::pacing`).
            let failure = Arc::clone(&self.failure);
            let failed = self.kept.0.failed.clone();
            let left = Arc::clone(&self.handed);
            #[cfg(test)]
            let unrun = self.unrun.load(Ordering::SeqCst);
            seen.insert(
                0,
                Box::new(move |made: &rt::CommandBuffer| {
                    crate::pacing::gpu_ran(made.gpu_start_time(), made.gpu_end_time());
                    let error = made.error();
                    #[cfg(test)]
                    let error = error.or(unrun.then_some(rt::CommandBufferError::OutOfMemory));
                    failure.completed(error);
                    let refused = made.take_refused_executions().into_iter();
                    refused_executions(refused.map(|r| (r.command_types, r.error)), &failed);
                    let signals = std::mem::take(&mut left.left.lock().signals);
                    if error == Some(rt::CommandBufferError::OutOfMemory) {
                        signal_unrun(
                            "a command buffer's submission ran out of memory twice and never ran",
                            signals,
                        );
                    }
                }),
            );
            // First of all, as the GPU may have nothing in flight then alone (`super::merge`).
            #[cfg(target_os = "linux")]
            if !self.device.known_blocks().merges().idle() {
                let device = self.device.clone_ref();
                seen.insert(
                    0,
                    Box::new(move |_made: &rt::CommandBuffer| super::merge::completed(&device)),
                );
            }
            let (reads_unbound, writes_unbound) =
                (self.rt.reads_unbound(), self.rt.writes_unbound());
            let escaped = match self.escapes.get() {
                Some(escapes) if reads_unbound || writes_unbound => {
                    self.kept.copies().escaped(escapes, writes_unbound)
                }
                _ => Vec::new(),
            };
            let mut copies = self.kept.copies().take();
            // The ranges named to the device copies of the Managed buffers its uses name, which
            // rt takes at this commit (`super::copied`'s docs, "Named to a device copy").
            let taken = super::copied::take_named(&mut copies);
            super::copied::refine_writes(&mut copies, &self.rt, writes_unbound);
            let merges = super::copied::writes(&copies);
            let flights = Arc::clone(&self.failure.loss.flights);
            // Listed as owed from here where it writes the pages, so what completes behind it on
            // the GPU finds it whichever of their handlers rt begins first (`super::owed_merges`).
            let mut listed = Vec::new();
            if let Some(merge) = super::copied::merging(&copies, flights, self.resets) {
                if merges {
                    let merge = Box::new(move |_made: &rt::CommandBuffer| merge());
                    let owing = self.device.owed_merges().owe(&self.rt, merge);
                    listed.push(Arc::clone(owing.merge()));
                    seen.insert(
                        0,
                        Box::new(move |made: &rt::CommandBuffer| owing.merge().run(made)),
                    );
                } else {
                    seen.insert(0, Box::new(move |_made: &rt::CommandBuffer| merge()));
                }
            }
            // What core has it owe the same way, begun by whichever completes first. One its caller
            // failed runs on the GPU like any other, so what is behind it finds it done, as it does
            // one that ended in error: neither makes good what it owes.
            for work in owes {
                let failed = self.kept.0.failed.clone();
                let work = move |made: &rt::CommandBuffer| {
                    if made.error().is_none() && !failed.holds() {
                        work();
                    }
                };
                let owing = self.device.owed_merges().owe(&self.rt, Box::new(work));
                listed.push(Arc::clone(owing.merge()));
                seen.insert(
                    0,
                    Box::new(move |made: &rt::CommandBuffer| owing.merge().run(made)),
                );
            }
            if ends {
                // Core's handlers, after the platform's own.
                let left = Arc::clone(&self.handed);
                seen.push(Box::new(move |made: &rt::CommandBuffer| {
                    let left = std::mem::take(&mut *left.left.lock());
                    left.handlers.into_iter().for_each(|handler| handler(made));
                }));
            }
            self.kept.uses().submitted();
            let kept = self.kept.take();
            if !kept.is_empty() {
                seen.push(Box::new(move |_made: &rt::CommandBuffer| drop(kept)));
            }
            // Its encoders' names, for its entry in the device's command buffers in flight.
            let encoders = self.kept.encoded().take();
            let run = |handlers: Vec<Handler>| {
                move |made: &rt::CommandBuffer| {
                    handlers.into_iter().for_each(|handler| handler(made))
                }
            };
            let committed = || -> Result<(), rt::Error> {
                if !submission.is_empty() {
                    let handlers = run(submission);
                    // rt's completion thread posts onto the guest's queues and raises its interrupt
                    // from the handlers it runs: on the guest's wake path
                    // (`crate::os::ask_wake_slice`).
                    let asking = move |made: &rt::CommandBuffer| {
                        crate::os::ask_wake_slice();
                        handlers(made);
                    };
                    self.rt.add_scheduled_handler(asking)?;
                }
                if !handed_over.is_empty() {
                    self.rt.add_submitted_handler(run(handed_over))?;
                }
                let handed = Arc::clone(&self.handed);
                let card = crate::core::trip::card();
                let settle = SettleMark::new(&self.failure.loss.flights);
                let settles = Arc::clone(&settle);
                self.rt.add_completed_handler(hand_on(
                    run(seen),
                    merges,
                    handed,
                    card.clone(),
                    settles,
                    Arc::clone(self.device.owed_merges()),
                ))?;
                super::copied::declare(&self.rt, &escaped, writes_unbound)?;
                super::copied::copy_in(&copies).map_err(|no_base| no_base.error())?;
                if let Err(NilCause::Memory) = self.kept.takes().take(&self.device) {
                    self.kept.0.failed.fail(ERROR_OUT_OF_MEMORY);
                }
                // Not complete until its first completed handler runs, which a refusal never runs.
                let loss = &self.failure.loss;
                let work = self.failure.work.get();
                let last = !self.cut.load(Ordering::Relaxed);
                let part = super::fault::PartOf {
                    at: self.parts.committed(last),
                    parts: Arc::clone(&self.parts),
                };
                let split_end = last && part.at > 1;
                let number = loss.flights.add(super::fault::Flight {
                    cb: work.map(|work| work.cb()),
                    part: Some(part),
                    by: super::fault::CommittedBy::Platform,
                    committed: super::fault::wall_now(),
                    encoders,
                });
                self.failure.flight.store(number, Ordering::SeqCst);
                settle.number.store(number, Ordering::SeqCst);
                loss.open.fetch_add(1, Ordering::SeqCst);
                // rt's record of its queue's last command buffers, which rt reads at its commit,
                // names it by the guest's command buffer (`super::fault`'s docs, "rt's record of
                // the last command buffers").
                if let Some(work) = work {
                    self.rt.set_tag(work.cb());
                }
                let called = crate::core::trip::stamp();
                if let Some(card) = &card {
                    card.commits();
                }
                // An execution of dispatches it records now (`super::icb`) may run a kernel no
                // dispatch waited for: the commit waits for its stage's fill, and is made again. rt
                // keeps a breach, and refuses that execution alone for it.
                let commits = || self.rt.commit();
                let committed = held_past_breaches(
                    self.device.stage_fills(),
                    commits,
                    super::stage::unfilled_at_dispatch,
                )
                .map_err(|refused| refused.error);
                if called != 0 {
                    let ns = crate::core::trip::stamp().saturating_sub(called);
                    crate::core::trip::set_commit(called, ns);
                    if let Some(card) = &card {
                        card.returned(called + ns);
                    }
                }
                if committed.is_err() {
                    if let Some(card) = &card {
                        card.refused();
                    }
                    loss.open.fetch_sub(1, Ordering::SeqCst);
                    let flight = self.failure.flight.swap(0, Ordering::SeqCst);
                    loss.flights.remove(flight);
                    settle.settled();
                } else if split_end && access == Some(SplitAccess::Buffers) {
                    self.device.dispatches.remember(&self.queue, &self.rt);
                } else if split_end {
                    // A reader on another queue could otherwise see only the first parts.
                    // One hint covers the whole prefix and waits for no GPU work.
                    self.queue.send_now(&self.rt);
                }
                committed
            };
            match committed() {
                Ok(()) => {}
                Err(error) => {
                    // Its handlers, which rt drops unrun with it, hold the list's entry of it.
                    for listed in &listed {
                        self.device.owed_merges().withdraw(listed);
                    }
                    // rt's ranges are named still, for its next commit that names each buffer.
                    taken.give_back();
                    let raise = rt_raise(sel, &error);
                    let code = match raise.id() {
                        RaiseId::Memory => ERROR_OUT_OF_MEMORY,
                        _ => ERROR_INTERNAL,
                    };
                    let _ = self.refused.set(code);
                    let left = std::mem::take(&mut *self.handed.left.lock());
                    if ends {
                        self.end_refused(code, left);
                    }
                    return Err(raise);
                }
            }
            Ok(())
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// Ends the command buffer, whose commit rt refused, with Metal's error `code` (the module's
    /// docs, "Ended at its commit"): an empty command buffer of its queue makes its signals and
    /// runs core's handlers, `left`, as it completes. Where rt refuses that one too, as each of a
    /// quiesced device, whose work has ended, they are handed on at once ([`hand_on`]).
    fn end_refused(&self, code: i64, left: Left) {
        self.kept.0.failed.unrun(code);
        let left = Arc::new(Mutex::new(Some(left)));
        let ends = |merges| {
            let left = Arc::clone(&left);
            let run = move |made: &rt::CommandBuffer| {
                let Some(left) = left.lock().take() else {
                    return;
                };
                signal_unrun("a command buffer's commit was refused", left.signals);
                left.handlers.into_iter().for_each(|handler| handler(made));
            };
            let settle = SettleMark::new(&self.failure.loss.flights);
            let owed = Arc::clone(self.device.owed_merges());
            hand_on(run, merges, Arc::default(), None, settle, owed)
        };
        let stood_in = || -> Result<(), rt::Error> {
            let cb = self.queue.command_buffer()?;
            cb.add_completed_handler(ends(false))?;
            cb.commit()
        };
        if let Err(error) = stood_in() {
            rt_refused("commit", &error);
            ends(true)(&self.rt);
        }
    }
}

/// Whether rt is told that a pass is in OpenGL's mode, where the guest says so: on a device that
/// has the mode's depths (`takes`, its `Device::supports_open_gl_depth_mode`). rt refuses such a
/// pass on any other, where it is drawn as Metal's others are instead: a VM resumed there still has
/// programs that ask for it, and macOS's OpenGL renderer asks for it under every settings.
fn keeps_opengl_s_depths(says: bool, takes: bool) -> bool {
    says && takes
}

impl CommandBuffer<RtPlatform> for RtObj<RtCommandBuffer> {
    fn check_images(&self) -> bool {
        self.device.dispatches.pending() && !self.rt.reads_unbound() && !self.rt.writes_unbound()
    }

    fn split_access(&self, access: SplitAccess) {
        self.held.lock().access = Some(access);
    }

    /// Held until the commit, behind the completion-seen handlers (the module's docs).
    fn add_completed_handler(&self, block: CompletedHandler) {
        let handler = completed(block, Arc::clone(&self.failure), self.kept.0.failed.clone());
        self.hold("addCompletedHandler:", |h| &mut h.completed, handler);
    }

    /// Held until the commit, behind the submission handlers (the module's docs).
    fn add_scheduled_handler(&self, block: ScheduledHandler) {
        let handler = scheduled(block);
        self.hold("addScheduledHandler:", |h| &mut h.scheduled, handler);
    }

    /// Run first of the scheduled handlers, on rt's completion thread once the command buffer is
    /// scheduled: rt fixes its place in its queue's order at the commit. Not rt's submitted
    /// handler, which runs later where the queue has no room: the guest's records may not wait for
    /// that (reims-vgpu's `graphics::decode::cmdbuf`, "At the platform's scheduling").
    fn add_submission_handler(&self, block: ScheduledHandler) {
        let handler = scheduled(block);
        self.hold("addSubmissionHandler", |h| &mut h.submission, handler);
    }

    /// rt's submitted handler: run on its submit thread, once the command buffer's last segment
    /// has passed `vkQueueSubmit2`. rt submits every queue's work to the device's one `VkQueue`,
    /// each segment ending with a barrier for all that comes after it, so what is committed from
    /// there on runs behind it.
    fn add_taken_handler(&self, block: ScheduledHandler) {
        let handler = scheduled(block);
        self.hold("addTakenHandler", |h| &mut h.taken, handler);
    }

    /// Listed at the commit among the merges the device's command buffers owe
    /// (`super::owed_merges`).
    fn owes(&self, work: Box<dyn FnOnce() + Send>) {
        let mut held = self.held.lock();
        debug_assert!(!held.committed, "owed before the commit");
        held.owes.push(work);
    }

    /// Run first of the completed handlers, on rt's completion thread.
    fn add_completion_seen_handler(&self, block: CompletedHandler) {
        let handler = completed(block, Arc::clone(&self.failure), self.kept.0.failed.clone());
        self.hold("addCompletionSeenHandler", |h| &mut h.seen, handler);
    }

    /// rt's blit encoder; nil where rt refuses it (another encoder open, the command buffer
    /// committed), counted, and told the command buffer ([`Kept::refused`]).
    fn blit_encoder(&self) -> Option<<RtPlatform as Platform>::BlitEncoder> {
        recorded!(
            ("blitCommandEncoder", self),
            || -> Option<<RtPlatform as Platform>::BlitEncoder> {
                match self.rt.blit_command_encoder() {
                    Ok(encoder) => {
                        let (mark, kept) = (self.opened(), self.kept.clone());
                        let operands = self.names_operands();
                        Some(RtObj::new(RtBlitEncoder::new(
                            encoder, mark, kept, operands,
                        )))
                    }
                    Err(error) => {
                        self.kept.refused(&error);
                        rt_refused("blitCommandEncoder", &error);
                        None
                    }
                }
            }
        )
    }

    /// Its commit (`commit_as`), raised where rt refuses it.
    fn commit(&self) -> RaiseResult<()> {
        self.commit_as(false)
    }

    /// Its commit, which ends it where rt refuses it (`end_refused`).
    fn commit_or_end(&self) -> Option<Raise> {
        self.commit_as(true).err()
    }

    /// A serial compute encoder: nil where rt refuses it, counted.
    fn compute_encoder(&self) -> Option<<RtPlatform as Platform>::ComputeEncoder> {
        recorded!(
            ("computeCommandEncoder", self),
            || -> Option<<RtPlatform as Platform>::ComputeEncoder> {
                let serial = rt::DispatchType::Serial;
                self.compute_encoder_of("computeCommandEncoder", serial)
            }
        )
    }

    fn device(&self) -> Option<<RtPlatform as Platform>::Device> {
        Some(self.device.clone_ref())
    }

    /// rt's signal, kept until the commit, which hands it to the first completed handler
    /// ([`signal_unrun`]); nothing, counted, for a nil event or one rt refuses (an encoder open, the
    /// command buffer committed).
    fn encode_signal(&self, event: Option<EventRef<'_, RtPlatform>>, value: u64) {
        recorded!(("encodeSignalEvent:value:", self, event, value), || {
            let sel = "encodeSignalEvent:value:";
            if let Some(event) = rt_event(sel, event) {
                match self.rt_signal(event, value) {
                    Ok(()) => {
                        self.held.lock().signals.push((event.clone(), value));
                        trace_event_op("evsignal", &self.rt, event, value);
                    }
                    Err(error) => {
                        rt_refused(sel, &error);
                    }
                }
            }
        })
    }

    /// rt's wait; nothing, counted, for a nil event or one rt refuses (an encoder open, the
    /// command buffer committed); the platform's raise, counted, where a Vulkan call of its own
    /// failed (the end of the commands before the wait, for want of memory).
    fn encode_wait(&self, event: Option<EventRef<'_, RtPlatform>>, value: u64) -> RaiseResult<()> {
        recorded!(
            ("encodeWaitForEvent:value:", self, event, value),
            || -> RaiseResult<()> {
                let sel = "encodeWaitForEvent:value:";
                if let Some(event) = rt_event(sel, event) {
                    match self.rt.encode_wait_for_event(event, value) {
                        Ok(()) => trace_event_op("evwait", &self.rt, event, value),
                        Err(error @ rt::Error::Refused(_)) => {
                            rt_refused(sel, &error);
                        }
                        Err(error) => return Err(rt_raise(sel, &error)),
                    }
                }
                Ok(())
            }
        )
    }

    /// rt's error as Metal's, the one its completed handlers learn, or the caller's failure of it
    /// (the module's docs); the refusal's where rt refused its commit.
    fn error(&self) -> Option<NsErrorText> {
        if let Some(&code) = self.refused.get() {
            return Some(refused_error(code));
        }
        error_of(&self.rt, &self.failure, &self.kept.0.failed)
    }

    /// rt's render encoder of `pass`: nil where Metal refuses the pass (an action Metal has none
    /// of) or rt refuses it (another encoder open, the command buffer committed, an attachment rt
    /// renders into none of), counted, and told the command buffer ([`Kept::refused`]). A pass rt
    /// refuses for its sample positions alone is rt's without them, counted (`super::descriptor`).
    fn render_encoder(
        &self,
        pass: &RenderPassDesc<'_, RtPlatform>,
    ) -> Option<<RtPlatform as Platform>::RenderEncoder> {
        let named = pass.recorded();
        let named = named.as_ref();
        recorded!(
            ("renderCommandEncoderWithDescriptor:", self, named),
            || -> Option<<RtPlatform as Platform>::RenderEncoder> {
                let sel = "renderCommandEncoderWithDescriptor:";
                let mut rt_pass = match pass.rt_pass() {
                    Ok(rt_pass) => rt_pass,
                    Err(why) => return refused_metal(sel, &why),
                };
                rt_pass.open_gl_mode_enabled = keeps_opengl_s_depths(
                    pass.open_gl_mode_enabled,
                    self.queue.device().supports_open_gl_depth_mode(),
                );
                let mut encoder = self.rt.render_command_encoder(&rt_pass);
                if let Err(error) = &encoder
                    && super::descriptor::refuses_sample_positions(error)
                {
                    pass.count_sample_positions();
                    rt_pass.sample_positions = Vec::new();
                    encoder = self.rt.render_command_encoder(&rt_pass);
                }
                match encoder {
                    Ok(encoder) => {
                        super::precision::noted(sel, rt_pass.precision_notes());
                        let (mark, kept) = (self.opened(), self.kept.clone());
                        let targets = pass.targets();
                        for target in &targets {
                            kept.uses().add_made(&target.made, Use::Rendered);
                        }
                        let blocks = targets.iter().filter_map(|t| t.made.block());
                        super::copied::store_outs(sel, blocks);
                        pass.note_copies(kept.copies());
                        for tiled in pass.tiled() {
                            kept.takes().used_tiled(&tiled);
                        }
                        let operands = self.names_operands();
                        let default_samples = rt_pass.default_raster_sample_count;
                        Some(RtObj::new(RtRenderEncoder::new(
                            encoder,
                            mark,
                            kept,
                            targets,
                            operands,
                            default_samples,
                        )))
                    }
                    Err(error) => {
                        self.kept.refused(&error);
                        let what = pass.detail(&rt_pass);
                        super::unbuilt::refusal_detail(sel, &error, Some(&what));
                        rt_refused(sel, &error);
                        None
                    }
                }
            }
        )
    }

    /// rt's status as Metal's, or the caller's failure of it (the module's docs), or an error
    /// where rt refused its commit. In a process that records, a final status, which rt sets
    /// before it runs the command buffer's handlers, is answered once the recorder took what its
    /// GPU work wrote ([`crate::recorder::completion_seen`]).
    fn status(&self) -> CommandBufferStatus {
        if self.refused.get().is_some() {
            return CommandBufferStatus::ERROR;
        }
        let status = status_of(&self.rt, &self.kept.0.failed);
        if (status == CommandBufferStatus::COMPLETED || status == CommandBufferStatus::ERROR)
            && let Some(id) = crate::recorder::completion_key(self)
        {
            crate::recorder::completion_seen(id);
        }
        status
    }

    /// Ends the command buffer with `OutOfMemory` (the module's docs, "What a completed handler
    /// learns").
    fn fail_out_of_memory(&self) {
        self.kept.0.failed.fail(ERROR_OUT_OF_MEMORY);
    }

    /// Ends the command buffer with `Internal` (the module's docs, "What a completed handler
    /// learns").
    fn fail_internal(&self) {
        self.kept.0.failed.fail(ERROR_INTERNAL);
    }

    /// rt's wait, then the wait for its completed handlers handed on ([`hand_on`]); none,
    /// counted, where rt refuses it (in a handler of its own queue, which it completes behind), and
    /// so for any command buffer not yet completed on the queue of
    /// handlers handed on, as on rt's thread (the module's docs, "Handed on"); and none where rt
    /// refused its commit, as it has ended. In a process that records, it returns once the
    /// recorder took what the command buffer's GPU work wrote
    /// ([`crate::recorder::completion_seen`]).
    fn wait_until_completed(&self) {
        recorded!(("waitUntilCompleted", self), || {
            if self.refused.get().is_some() {
                return;
            }
            let handing = RUNS_HANDED.get();
            if handing && !finished(&self.rt) {
                let own = rt::Error::Refused(rt::Refusal::WaitOnOwnThread);
                rt_refused("waitUntilCompleted", &own);
                return;
            }
            match self.rt.wait_until_completed() {
                Ok(_) => {
                    if !handing {
                        self.handed.wait();
                    }
                    if let Some(id) = crate::recorder::completion_key(self) {
                        crate::recorder::completion_seen(id);
                    }
                }
                Err(error) => {
                    rt_refused("waitUntilCompleted", &error);
                }
            }
        })
    }

    /// A compute encoder of the descriptor's dispatch type, serial where it sets none: nil for a
    /// value no `MTLDispatchType` is, Metal's refusal, and where rt refuses it, counted.
    fn compute_encoder_for_pass(
        &self,
        desc: &ComputePassDesc,
    ) -> Option<<RtPlatform as Platform>::ComputeEncoder> {
        recorded!(
            ("computeCommandEncoderWithDescriptor:", self, desc),
            || -> Option<<RtPlatform as Platform>::ComputeEncoder> {
                let sel = "computeCommandEncoderWithDescriptor:";
                let dispatch_type = match desc.dispatch_type {
                    None | Some(0) => rt::DispatchType::Serial,
                    Some(1) => rt::DispatchType::Concurrent,
                    Some(other) => {
                        return refused_metal(sel, &format!("MTLDispatchType {other}"));
                    }
                };
                self.compute_encoder_of(sel, dispatch_type)
            }
        )
    }

    /// The work so far committed as a part, and the next part, where it may be cut (the
    /// module's docs); `None` otherwise, or where rt refuses the next part, counted, when it is
    /// kept whole.
    fn split(&self) -> RaiseResult<Option<<RtPlatform as Platform>::CommandBuffer>> {
        self.cut_after(false)
    }

    fn split_for_peer(&self) -> RaiseResult<Option<<RtPlatform as Platform>::CommandBuffer>> {
        self.cut_after(true)
    }

    /// Whole under the recorder, whose player knows no cut of a pass; else as the command buffer
    /// and the pass ([`RtRenderEncoder::kept_whole`]) say (the module's docs, "A pass cut").
    fn pass_kept_whole(
        &self,
        encoder: &<RtPlatform as Platform>::RenderEncoder,
    ) -> Option<PassWhole> {
        if crate::recorder::on() {
            return Some(PassWhole::Unbuilt);
        }
        if self.uncuttable(1).is_some() {
            return Some(PassWhole::CommandBuffer);
        }
        encoder.kept_whole(&self.open)
    }

    fn pass_moved(&self, encoder: &<RtPlatform as Platform>::RenderEncoder) -> PassMoved {
        encoder.moved()
    }

    /// The pass so far ended in this one, which is committed as a part, `encoder` going on with
    /// it in the part answered (the module's docs, "A pass cut"); `None` where it is kept whole,
    /// or where rt refuses the next part or the cut, counted.
    fn split_pass(
        &self,
        encoder: &<RtPlatform as Platform>::RenderEncoder,
    ) -> RaiseResult<Option<<RtPlatform as Platform>::CommandBuffer>> {
        if self.pass_kept_whole(encoder).is_some() {
            return Ok(None);
        }
        let Some(next) = self.next_part() else {
            return Ok(None);
        };
        if !encoder.continue_in(&next.rt, next.opened(), next.kept.clone()) {
            return Ok(None);
        }
        self.cut.store(true, Ordering::Relaxed);
        self.commit()?;
        Ok(Some(next))
    }

    /// A part made now and not committed, where it may be cut (the module's docs); `None`
    /// otherwise, or where rt refuses it, counted.
    fn part(&self) -> Option<<RtPlatform as Platform>::CommandBuffer> {
        recorded!(
            ("m2v.part", self),
            || -> Option<<RtPlatform as Platform>::CommandBuffer> {
                if self.uncuttable(0).is_some() {
                    return None;
                }
                self.next_part()
            }
        )
    }

    /// Committed as a part; the platform's raise, counted, where it may not be cut (the module's
    /// docs).
    fn commit_part(&self) -> RaiseResult<()> {
        let sel = "m2v.commitPart";
        let mut recorded_call = crate::recorder::rec_call!(sel, self);
        let recorded_answer = crate::recorder::run(|| -> RaiseResult<()> {
            if let Some(refusal) = self.uncuttable(0) {
                return Err(rt_raise(sel, &rt::Error::Refused(refusal)));
            }
            self.cut.store(true, Ordering::Relaxed);
            self.commit()
        });
        // That it was cut, by which a player commits it.
        if recorded_answer.is_ok() {
            crate::recorder::part_cut(&mut recorded_call);
        }
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// Keeps `escapes`, its process's escaped copies, which each commit of it or of a part cut
    /// from it syncs when its commands may reach unbound memory (`super::copied`, the module's
    /// docs); the first named alone is kept.
    fn reaches_escaped(&self, escapes: &EscapedCopies) {
        let _ = self.escapes.set(escapes.clone());
    }

    /// Keeps `names`, the guest's names for its work, which its line names where rt ends it, or a
    /// part cut from it, as in flight at its device's loss (the module's docs, "A lost device's
    /// line"); the first named alone is kept.
    fn names_work(&self, names: &Arc<WorkNames>) {
        let _ = self.failure.work.set(Arc::clone(names));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::*;
    use crate::answer::counted;
    use crate::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use crate::core::platform::command::CommandQueue as _;
    use crate::core::platform::device::{GpuDevice as _, SettleBounds};
    use crate::core::platform::event::SharedEvent as _;
    use crate::core::platform::resource::Buffer as _;
    use crate::core::platform::types::NsRange;
    use crate::rt_platform::{RtBuffer, RtQueue};

    #[test]
    fn one_handle_per_encoder_keeps_the_objects_until_completion() {
        use super::super::fault::{EncoderKind, EncoderNames, Naming};

        assert_eq!(size_of::<Kept>(), size_of::<usize>());
        let command = Kept::default();
        let first = command.clone();
        let second = command.clone();
        let next = Kept::default();
        let object = Arc::new(());
        let alive = Arc::downgrade(&object);
        first.keep(ObjId(7), || Box::new(object));
        second.keep(ObjId(7), || panic!("already kept by this command buffer"));
        next.keep(ObjId(7), || Box::new(()));
        let mut names = Naming::new(first.encoded(), EncoderNames::new(EncoderKind::Render));
        drop(first);
        names.end();
        drop(names);
        second.0.failed.fail(ERROR_INTERNAL);
        assert_eq!(command.0.failed.code(), Some(ERROR_INTERNAL));
        assert_eq!(next.0.failed.code(), None);
        assert_eq!(
            command.encoded().take(),
            [EncoderNames::new(EncoderKind::Render)]
        );
        assert!(second.encoded().take().is_empty());
        let completed = command.take();
        assert_eq!(completed.len(), 1);
        assert!(second.take().is_empty());
        assert_eq!(next.take().len(), 1);
        let failure = command.0.failed.clone();
        drop(second);
        drop(command);
        assert_eq!(failure.code(), Some(ERROR_INTERNAL));
        assert!(alive.upgrade().is_some());
        drop(completed);
        assert!(alive.upgrade().is_none());
    }

    #[test]
    fn concurrent_encoders_keep_a_pipeline_once_and_take_starts_a_fresh_list() {
        let handles = Kept::default();
        let made = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let kept = handles.clone();
                let made = &made;
                scope.spawn(move || {
                    for id in 1..=16 {
                        kept.keep(ObjId(id), || {
                            made.fetch_add(1, Ordering::Relaxed);
                            Box::new(id)
                        });
                    }
                });
            }
        });
        assert_eq!(made.load(Ordering::Relaxed), 16);
        assert_eq!(handles.take().len(), 16);
        handles.keep(ObjId(1), || Box::new(()));
        assert_eq!(handles.take().len(), 1);
    }

    /// A command buffer and its split parts see the same process,
    /// including a registration made after the encoders opened. Their
    /// references to the process remain weak.
    #[test]
    fn a_recording_and_its_parts_share_the_queues_live_commands() {
        use crate::core::platform::icb::LiveCommands;
        use crate::rt_platform::RtIcb;

        #[derive(Default)]
        struct Process(AtomicUsize);
        impl LiveCommands<RtPlatform> for Process {
            fn live_commands(&self) -> Vec<RtObj<RtIcb>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Vec::new()
            }
        }

        let queue = ProcessCommands::default();
        let command = Kept::of(queue.clone());
        let encoder = command.clone();
        let part = Kept::of(command.process().clone());
        let process = Arc::new(Process::default());
        let commands: Arc<dyn LiveCommands<RtPlatform>> = process.clone();
        queue.set(Arc::downgrade(&commands));
        let ask = |kept: &Kept| {
            let result = kept.process().declared("test", |_, _| Ok(()));
            assert!(matches!(result, Ok(false)));
        };
        ask(&encoder);
        ask(&part);
        ask(&Kept::default());
        assert_eq!(process.0.load(Ordering::Relaxed), 2);
        let weak = Arc::downgrade(&process);
        drop((commands, process));
        assert!(weak.upgrade().is_none());
        ask(&encoder);
    }

    /// rt's errors are Metal's, in Metal's command buffer domain, as Metal answers its GPU's
    /// recovery: of a lost device's work, the first command buffer lost in flight the hang,
    /// `Timeout` (2), once for the device, and every other its victim, `Internal` (1), as is a
    /// command buffer ended unrun; one a command failed that used a memoryless texture
    /// `InvalidResource` (9), and one rt ended because its submission ran out of memory
    /// `OutOfMemory` (8), neither of which takes anything of the device's hang; each command
    /// buffer keeps the answer of its first read. rt's statuses are Metal's values.
    #[test]
    fn rt_s_errors_and_statuses_are_metal_s() {
        use rt::CommandBufferError::{DeviceLost, InvalidResource, NotRun, OutOfMemory};
        let codes = |errors: &[rt::CommandBufferError]| {
            let loss = DeviceLoss::new("a GPU".to_owned());
            (errors.iter())
                .map(|&e| ns_error(e, &loss, &LossCause::default, None, 0))
                .inspect(|e| assert_eq!(e.domain, ERROR_DOMAIN))
                .map(|e| e.code)
                .collect::<Vec<_>>()
        };
        let in_flight = DeviceLost { in_flight: true };
        let held = DeviceLost { in_flight: false };
        assert_eq!(codes(&[in_flight, in_flight, held]), [2, 1, 1]);
        assert_eq!(codes(&[held, NotRun, in_flight, in_flight]), [1, 1, 2, 1]);
        assert_eq!(codes(&[NotRun, held]), [1, 1]);
        let codes_of_invalid = codes(&[InvalidResource, in_flight, InvalidResource, in_flight]);
        assert_eq!(codes_of_invalid, [9, 2, 9, 1]);
        assert_eq!(codes(&[OutOfMemory, in_flight, OutOfMemory]), [8, 2, 8]);
        // A command buffer keeps its answer; the device's next one lost in flight is a victim.
        let loss = Arc::new(DeviceLoss::new("a GPU".to_owned()));
        let failure = |loss: &Arc<DeviceLoss>| Failure {
            error: OnceLock::new(),
            loss: Arc::clone(loss),
            cause: Box::new(LossCause::default),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        };
        let (first, second) = (failure(&loss), failure(&loss));
        assert_eq!(first.read(None), None);
        let reads = [first.read(Some(in_flight)), second.read(Some(in_flight))];
        assert_eq!(reads.map(|e| e.map(|e| e.code)), [Some(2), Some(1)]);
        assert_eq!(first.read(Some(in_flight)).map(|e| e.code), Some(2));
        assert_eq!(second.read(Some(in_flight)).map(|e| e.code), Some(1));
        let statuses = [
            rt::CommandBufferStatus::NotEnqueued,
            rt::CommandBufferStatus::Enqueued,
            rt::CommandBufferStatus::Committed,
            rt::CommandBufferStatus::Scheduled,
            rt::CommandBufferStatus::Completed,
            rt::CommandBufferStatus::Error,
        ];
        assert_eq!(statuses.map(|s| status(s).0), [0, 1, 2, 3, 4, 5]);
    }

    /// An execution rt refused behind its call is answered by what it executes. Dispatches fail the
    /// command buffer with `Internal` (1), but where the refusal is Metal's own. Draws, mesh draws
    /// among them, leave it completing whatever refused them, and are counted as dropped. Each
    /// refusal is counted under its kind.
    #[test]
    fn a_refused_execution_of_draws_fails_no_command_buffer_and_one_of_dispatches_does() {
        use crate::rt_platform::unbuilt::RtRefusal;
        use rt::IndirectCommandType as Of;
        let gap = || {
            let kind = rt::IndirectCommandsKind::DrawInput;
            rt::Error::Unsupported(rt::Gap::IndirectCommandBuffers { kind })
        };
        let metal = || rt::Error::Refused(rt::Refusal::NoPipeline);
        let (gaps, metals) = (RtRefusal::Gap.code(), RtRefusal::Refused.code());
        for (types, error, kind, code, dropped) in [
            (Of::DRAW, gap(), gaps, None, 1),
            (Of::DRAW_INDEXED, metal(), metals, None, 1),
            (Of::DRAW | Of::DRAW_INDEXED, gap(), gaps, None, 1),
            (Of::DRAW_INDEXED_PATCHES, gap(), gaps, None, 1),
            (Of::DRAW_MESH_THREADGROUPS, gap(), gaps, None, 1),
            (Of::DRAW_MESH_THREADS, gap(), gaps, None, 1),
            (Of::CONCURRENT_DISPATCH, gap(), gaps, Some(1), 0),
            (Of::CONCURRENT_DISPATCH_THREADS, gap(), gaps, Some(1), 0),
            (Of::CONCURRENT_DISPATCH, metal(), metals, None, 0),
        ] {
            let what = format!("{types:?}: {error:?}");
            let failed = Failed::default();
            let before = (counted(kind), counted(DRAWS_DROPPED));
            refused_executions([(types, error)], &failed);
            assert_eq!(failed.code(), code, "{what}");
            let after = (counted(kind), counted(DRAWS_DROPPED));
            assert_eq!(after, (before.0 + 1, before.1 + dropped), "{what}");
        }
    }

    /// A lost device writes one line, at the first of its command buffers that fails with it lost,
    /// naming its GPU, the Vulkan call rt names as its loss and what it returned, and how many of
    /// its command buffers were committed and not complete then, the failing one among them; each
    /// command buffer that fails so is counted, once however often its error is read (the
    /// module's docs, "A lost device's line"). The line right after it says when the loss came,
    /// here that rt gave no time of it, and the fault's lines follow, here the one that rt read
    /// no report (`super::fault`). Where rt names no call, the line says so, and no fault's line
    /// follows.
    #[test]
    fn a_lost_device_writes_one_line_and_counts_each_command_buffer() {
        use rt::CommandBufferError::{DeviceLost, NotRun};
        let said = |gpu: &str| said_lost(&format!(" on {gpu} was lost "));
        let before = counted(DEVICE_LOST);
        let loss = Arc::new(DeviceLoss::new("A GPU (1234:5678)".to_owned()));
        let failure = || Failure {
            error: OnceLock::new(),
            loss: Arc::clone(&loss),
            cause: Box::new(|| LossCause {
                loss: Some(rt::DeviceLoss {
                    call: "vkQueueSubmit2",
                    result: ash::vk::Result::ERROR_DEVICE_LOST,
                    fault: None,
                }),
                timing: None,
            }),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        };
        let (first, second, third) = (failure(), failure(), failure());
        // Three committed (`RtCommandBuffer::commit`'s count).
        loss.open.fetch_add(3, Ordering::SeqCst);
        // A command buffer ended unrun is no loss.
        third.completed(Some(NotRun));
        assert_eq!(said("A GPU (1234:5678)"), Vec::<String>::new());
        assert_eq!(counted(DEVICE_LOST), before);
        first.completed(Some(DeviceLost { in_flight: true }));
        second.completed(Some(DeviceLost { in_flight: false }));
        // Read again, each keeps its answer and is not counted again.
        let reads = [first.read(Some(NotRun)), second.read(Some(NotRun))];
        assert_eq!(reads.map(|e| e.map(|e| e.code)), [Some(2), Some(1)]);
        assert_eq!(
            said("A GPU (1234:5678)"),
            [
                "reims-vgpu: the rt platform's device on A GPU (1234:5678) was lost at \
                 vkQueueSubmit2 (ERROR_DEVICE_LOST), with 2 command buffers committed and not \
                 complete: every command buffer fails from here on, and nothing makes the device \
                 again (rt-device-lost)\n"
            ]
        );
        assert_eq!(
            said_lost(" on A GPU (1234:5678) at its loss: "),
            [
                "reims-vgpu: the rt platform's device on A GPU (1234:5678) at its loss: rt gave no \
                 time of the loss\n"
            ]
        );
        assert_eq!(
            said_lost(" on A GPU (1234:5678) faulted: "),
            [
                "reims-vgpu: the rt platform's device on A GPU (1234:5678) faulted: rt read no \
                 report of the fault (the device has no VK_EXT_device_fault, the read failed, or a \
                 window's swapchain reported the loss)\n"
            ]
        );
        assert_eq!(counted(DEVICE_LOST), before + 2);
        assert_eq!(loss.open.load(Ordering::SeqCst), 0);
        // Another device, whose loss rt names no call for.
        let other = Arc::new(DeviceLoss::new("B GPU (1234:9abc)".to_owned()));
        other.open.fetch_add(1, Ordering::SeqCst);
        let unnamed = Failure {
            error: OnceLock::new(),
            loss: Arc::clone(&other),
            cause: Box::new(LossCause::default),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        };
        unnamed.completed(Some(DeviceLost { in_flight: true }));
        assert_eq!(
            said("B GPU (1234:9abc)"),
            [
                "reims-vgpu: the rt platform's device on B GPU (1234:9abc) was lost with no call \
                 rt named, with 1 command buffers committed and not complete: every command \
                 buffer fails from here on, and nothing makes the device again (rt-device-lost)\n"
            ]
        );
        assert_eq!(
            said_lost(" on B GPU (1234:9abc) faulted: "),
            Vec::<String>::new()
        );
    }

    /// Each command buffer rt ends as in flight at its device's loss writes a line after the
    /// device's, naming the guest's command buffer and the first compute and render pipeline
    /// states its encoders set, `none` for a kind it set none of, as its caller named them; one cut
    /// in parts, which share its names, writes one however many of them are lost in flight, and
    /// one its caller named nothing for says it is the host's own, with its encoders as its entry
    /// on the device's list of command buffers in flight names them, where it is on it. One rt
    /// ends held, not in flight, writes none. Of the first [`IN_FLIGHT_NAMED`] each writes its
    /// line, the next that the rest are counted only, and each is counted once (the module's
    /// docs, "A lost device's line").
    #[test]
    fn each_command_buffer_lost_in_flight_names_the_guest_s_work() {
        use super::super::diag::Point;
        use super::super::fault::{CommittedBy, EncoderKind, EncoderNames, Flight, Name, Role};
        use rt::CommandBufferError::DeviceLost;
        let gpu = "C GPU (1234:def0)";
        let before = counted(DEVICE_LOST_IN_FLIGHT);
        let loss = Arc::new(DeviceLoss::new(gpu.to_owned()));
        let failure = |work: Option<&Arc<WorkNames>>| {
            loss.open.fetch_add(1, Ordering::SeqCst);
            let failure = Failure {
                error: OnceLock::new(),
                loss: Arc::clone(&loss),
                cause: Box::new(LossCause::default),
                work: OnceLock::new(),
                flight: AtomicU64::new(0),
            };
            if let Some(work) = work {
                let _ = failure.work.set(Arc::clone(work));
            }
            failure
        };
        let lost = |failure: Failure, in_flight: bool| {
            failure.completed(Some(DeviceLost { in_flight }));
        };
        let in_flight = || {
            (said_lost(&format!(" device on {gpu}")).into_iter())
                .filter(|line| line.contains(" in flight "))
                .collect::<Vec<_>>()
        };
        // Its encoders set compute pipeline states 0xb, then 0xc, and a render one, 0xd, after.
        let both = Arc::new(WorkNames::new(0x2a));
        both.note_firsts(0xb, 0);
        both.note_firsts(0xc, 0xd);
        assert_eq!(both.firsts(), (0xb, 0xd));
        // Its two parts lost in flight, one held, one that set neither, and one of the host's.
        lost(failure(Some(&both)), true);
        lost(failure(Some(&both)), true);
        lost(failure(Some(&Arc::new(WorkNames::new(0x2c)))), false);
        lost(failure(Some(&Arc::new(WorkNames::new(0x2b)))), true);
        lost(failure(None), true);
        // A window's frame of the host's own, on the list: a clear of a swapchain image, then a
        // blit into it from the scanout's import.
        let image = Name::of_role(Role::SwapchainImage);
        let clear = EncoderNames {
            attachments: vec![(Point::Color(0), image)],
            ..EncoderNames::new(EncoderKind::Render).naming_operands(true)
        };
        let mut blit = EncoderNames::new(EncoderKind::Blit).naming_operands(true);
        let operands = blit.operands.as_mut().expect("it names its operands");
        operands.reads.note(Name::of_role(Role::ScanoutImport));
        operands.writes.note(image);
        let frame = failure(None);
        let listed = loss.flights.add(Flight {
            cb: None,
            part: None,
            by: CommittedBy::Platform,
            committed: 0,
            encoders: vec![clear, blit],
        });
        frame.flight.store(listed, Ordering::SeqCst);
        lost(frame, true);
        assert!(loss.flights.is_empty());
        let named = [
            "reims-vgpu: the guest's command buffer 0x2a was lost in flight on the rt platform's \
             device on C GPU (1234:def0), its encoders' first compute pipeline state 0xb and first \
             render pipeline state 0xd (rt-device-lost-in-flight)\n",
            "reims-vgpu: the guest's command buffer 0x2b was lost in flight on the rt platform's \
             device on C GPU (1234:def0), its encoders' first compute pipeline state none and \
             first render pipeline state none (rt-device-lost-in-flight)\n",
            "reims-vgpu: a command buffer of the host's own, which the guest does not number, was \
             lost in flight on the rt platform's device on C GPU (1234:def0) \
             (rt-device-lost-in-flight)\n",
            "reims-vgpu: a command buffer of the host's own, which the guest does not number, was \
             lost in flight on the rt platform's device on C GPU (1234:def0), its encoders (2): \
             render into colour 0 a window's swapchain image, blit from the scanout's import into \
             a window's swapchain image (rt-device-lost-in-flight)\n",
        ];
        assert_eq!(in_flight(), named);
        assert_eq!(counted(DEVICE_LOST_IN_FLIGHT), before + 4);
        // Seven more: the first four write theirs, the fifth that the rest are counted only.
        for cb in 0x30..0x37 {
            lost(failure(Some(&Arc::new(WorkNames::new(cb)))), true);
        }
        let lines = in_flight();
        assert_eq!(lines.len(), IN_FLIGHT_NAMED + 1, "{lines:#?}");
        assert_eq!(lines[..4], named);
        assert!(lines[7].contains("command buffer 0x33 was lost in flight"));
        assert_eq!(
            lines[8],
            "reims-vgpu: more command buffers were lost in flight on the rt platform's device on \
             C GPU (1234:def0): the degradation counts give how many in all \
             (rt-device-lost-in-flight)\n"
        );
        assert_eq!(counted(DEVICE_LOST_IN_FLIGHT), before + 11);
    }

    /// The lost devices' lines the process wrote that hold `part`.
    fn said_lost(part: &str) -> Vec<String> {
        (SAID_LOST.lock().iter())
            .filter(|line| line.contains(part))
            .cloned()
            .collect()
    }

    /// On the GPU the test holds, a loss reported to rt (rt's `Device::report_loss`, as a window's
    /// swapchain reports one its own Vulkan call meets first) is the device's: it is lost, a
    /// command buffer committed after it ends with Metal's `MTLCommandBufferErrorInternal` (1),
    /// its status an error, as its completed handler is told, and the device's line names the
    /// reported call and result, the line right after it rt's timing of the loss (rt's
    /// `Device::loss_timing`; the module's docs, "A lost device's line"), which says that the loss
    /// was reported and not met by a thread of rt's.
    #[test]
    fn a_loss_reported_to_rt_is_the_device_s_and_its_line_names_the_call_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let reported = " was lost at vkQueuePresentKHR (ERROR_DEVICE_LOST), with ";
        assert!(!device.is_lost());
        device.rt().report_loss(rt::DeviceLoss {
            call: "vkQueuePresentKHR",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        assert!(device.is_lost(), "the reported loss is the device's");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let told = Arc::new(Mutex::new(None));
        let tell = Arc::clone(&told);
        let see: CompletedHandler = Box::new(move |info: CompletedInfo| {
            *tell.lock() = Some((info.status, info.error));
        });
        made.add_completed_handler(see);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        let answered = |e: Option<NsErrorText>| e.map(|e| (e.domain, e.code));
        let failed = (
            CommandBufferStatus::ERROR,
            Some((ERROR_DOMAIN.to_owned(), ERROR_INTERNAL)),
        );
        assert_eq!((made.status(), answered(made.error())), failed);
        let told = told.lock().take().expect("the completed handler ran");
        assert_eq!((told.0, answered(told.1)), failed);
        let lines = said_lost(reported);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let timing = device
            .rt()
            .loss_timing()
            .expect("rt's timing of the loss it was told");
        let said = SAID_LOST.lock().clone();
        let at = said.iter().position(|line| line.contains(reported));
        let next = said
            .get(at.expect("the loss's line") + 1)
            .expect("a line after the loss's");
        assert!(
            next.ends_with(&format!(" at its loss: {timing}\n")),
            "{next:?}"
        );
        assert_eq!(timing.met_by, rt::LossMetBy::Consumer);
        assert!(
            next.contains("; the consumer reported the loss; "),
            "{next:?}"
        );
        // Then its driver and the host's system, each with its version.
        let gpu = next.split(" at its loss: ").next().expect("a first part");
        let named = format!("{gpu} at its loss: its driver is ");
        let named: Vec<&String> = (said.iter()).filter(|l| l.starts_with(&named)).collect();
        let on = format!(", on {}\n", crate::os::host_version());
        assert_eq!(named.len(), 1, "{said:?}");
        assert!(named[0].ends_with(&on), "{named:?}");
        assert!(named[0].contains(&device.facts().driver), "{named:?}");
        assert!(on.bytes().any(|b| b.is_ascii_digit()), "a version: {on:?}");
    }

    /// On the GPU the test holds, the decoders are asked for the pipeline states created near the
    /// last completion rt saw by its time on the wall clock, however long after the loss the lines
    /// are written: here 0.3 s after both
    #[test]
    #[allow(clippy::disallowed_methods)] // test scaffolding: the report's delay
    fn a_late_report_asks_by_the_last_completion_s_time_on_vulkan() {
        use crate::rt_platform::fault::{LiveObjects, Walked};
        /// When each ask said the last completion came.
        struct Asked(Mutex<Vec<u64>>);
        impl LiveObjects for Asked {
            fn walk(&self) -> Walked {
                Walked::default()
            }
            fn live(&self) -> bool {
                true
            }
            fn pipelines(&self, _: &[u64], stopped: u64) -> Vec<String> {
                self.0.lock().push(stopped);
                Vec::new()
            }
        }
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let asked = Arc::new(Asked(Mutex::new(Vec::new())));
        device.watch_faults(asked.clone());
        let queue = device.new_command_queue().expect("a command queue");
        let filled = device.new_buffer_of_length(64, 0).expect("a buffer");
        // With work on the GPU: rt counts the end of a command buffer without any as no completion.
        let ran = || {
            let made = queue.command_buffer().expect("a command buffer");
            let blit = made.blit_encoder().expect("a blit encoder");
            let fill = BlitCmd::FillBuffer {
                buffer: &filled,
                range: NsRange::new(0, 64),
                value: 0x5a,
            };
            for command in [fill, BlitCmd::EndEncoding] {
                assert_eq!(
                    blit.encode(command),
                    crate::core::platform::Encoded::RECORDED
                );
            }
            assert_eq!(made.commit(), Ok(()));
            made.wait_until_completed();
        };
        let before = super::super::fault::wall_now();
        ran();
        let after = super::super::fault::wall_now();
        assert_eq!(device.rt().loss_timing(), None, "no loss before the report");
        device.rt().report_loss(rt::DeviceLoss {
            call: "vkQueuePresentKHR",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        let timing = device.rt().loss_timing().expect("rt's timing of the loss");
        assert!(timing.last_completion.is_some(), "{timing}");
        std::thread::sleep(std::time::Duration::from_millis(300));
        ran();
        let asked = asked.0.lock().clone();
        // The two clocks are read one after the other.
        let slack = 1_000_000;
        assert_eq!(asked.len(), 1, "{asked:?}");
        assert!(
            (before.saturating_sub(slack)..=after + slack).contains(&asked[0]),
            "{} is not within {before} to {after}",
            asked[0]
        );
    }

    /// On the GPU the test holds, a command buffer whose blit reads a texture of `Memoryless`
    /// storage, which rt fails as Metal fails it (rt's `CommandBufferError::InvalidResource`),
    /// ends with Metal's `MTLCommandBufferErrorInvalidResource` (9), its status an error, as its
    /// completed handler is told. The blit's encode answers as recorded, as Metal's call takes it,
    /// and no refusal is counted.
    #[test]
    fn a_memoryless_texture_s_blit_fails_its_command_buffer_as_invalid_resource_on_vulkan() {
        use crate::core::platform::types::{MtlOrigin, MtlSize};
        use crate::core::platform::values::TextureDesc;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let desc = TextureDesc {
            pixel_format: 70,
            width: 4,
            height: 4,
            usage: 0x4,
            // MTLResourceStorageModeMemoryless.
            resource_options: Some(0x30),
            ..TextureDesc::default()
        };
        let made = device.new_texture(&platform.texture_descriptor(&desc));
        let memoryless = made.expect("a memoryless texture");
        let out = device.new_buffer_of_length(64, 0);
        let out = out.expect("a buffer");
        let refusals = RtRefusal::ALL.map(|kind| counted(kind.code()));
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let told = Arc::new(Mutex::new(None));
        let tell = Arc::clone(&told);
        let see: CompletedHandler = Box::new(move |info: CompletedInfo| {
            *tell.lock() = Some((info.status, info.error));
        });
        made.add_completed_handler(see);
        let blit = made.blit_encoder();
        let blit = blit.expect("a blit encoder");
        let copy = BlitCmd::CopyTextureToBuffer {
            source_texture: Some(&memoryless),
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::default(),
            source_size: MtlSize::new(4, 4, 1),
            destination_buffer: Some(&out),
            destination_offset: 0,
            destination_bytes_per_row: 16,
            destination_bytes_per_image: 64,
            options: None,
        };
        assert_eq!(blit.encode(copy), crate::core::platform::Encoded::RECORDED);
        assert_eq!(
            blit.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        let answered = |e: Option<NsErrorText>| e.map(|e| (e.domain, e.code));
        let failed = (
            CommandBufferStatus::ERROR,
            Some((ERROR_DOMAIN.to_owned(), ERROR_INVALID_RESOURCE)),
        );
        assert_eq!((made.status(), answered(made.error())), failed);
        let told = told.lock().take().expect("the completed handler ran");
        assert_eq!((told.0, answered(told.1)), failed);
        assert_eq!(RtRefusal::ALL.map(|kind| counted(kind.code())), refusals);
    }

    /// On the GPU the test holds, the device's settle waits for a command buffer committed before
    /// it, held on the GPU by a shared event's wait, until it has completed and its completed
    /// handler, the last, has run; past its bound it answers that one had not, naming it. A
    /// settle over a command buffer of one fill, committed just before it, is timed: its time
    /// goes to the test's output.
    #[test]
    #[allow(clippy::disallowed_methods)] // a measurement, and real-time waits for the GPU's work
    fn a_settle_waits_for_a_command_buffer_and_its_handlers_on_vulkan() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let shared = device.new_shared_event().expect("a shared event");
        // What the device committed of its own as it was made is waited for first.
        // Bounds of a settle that waits at most `bound` in all, saying nothing.
        let within = |bound| SettleBounds {
            quiet: bound,
            ceiling: bound,
            notice: Duration::MAX,
        };
        assert!(
            device
                .settle(within(Duration::from_secs(10)), &mut |_| {})
                .is_ok()
        );
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        made.names_work(&Arc::new(WorkNames::new(0x500_0000_0009)));
        assert_eq!(made.encode_wait(Some(EventRef::Shared(&shared)), 1), Ok(()));
        let (go, gate) = std::sync::mpsc::channel::<()>();
        let ran = Arc::new(AtomicBool::new(false));
        let handled = Arc::clone(&ran);
        let handler: CompletedHandler = Box::new(move |_| {
            let _ = gate.recv();
            handled.store(true, Ordering::SeqCst);
        });
        made.add_completed_handler(handler);
        assert_eq!(made.commit(), Ok(()));
        let left = device.settle(within(Duration::from_millis(50)), &mut |_| {});
        let left = left.expect_err("held on the GPU");
        assert!(
            left.starts_with(
                "1 command buffers committed before it had not completed and run their completed \
                 handlers: the oldest, the guest's command buffer 0x50000000009 of context 5, \
                 committed at "
            ),
            "{left}"
        );
        // The settle says how many are left as soon as it has counted them, before any is let go.
        let (counted, count) = std::sync::mpsc::channel::<usize>();
        let settling = {
            let device = device.clone_ref();
            let bounds = SettleBounds {
                notice: Duration::ZERO,
                ..within(Duration::from_secs(10))
            };
            std::thread::Builder::new()
                .spawn(move || {
                    device.settle(bounds, &mut |left| {
                        let _ = counted.send(left);
                    })
                })
                .expect("a thread")
        };
        assert_eq!(count.recv(), Ok(1));
        shared.set_signaled_value(1);
        // Complete, its handler holding: not settled. (Its wait would wait for the handler.)
        let until = Instant::now() + Duration::from_secs(10);
        while made.status() != CommandBufferStatus::COMPLETED && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        std::thread::sleep(Duration::from_millis(50));
        assert!(!settling.is_finished());
        go.send(()).expect("the handler waits");
        let settled = settling.join().expect("the settle ends");
        assert_eq!(settled.map(|s| s.waited), Ok(1));
        assert!(ran.load(Ordering::SeqCst));

        let buffer = device.new_buffer_of_length(1 << 20, 0);
        let buffer = buffer.expect("a buffer");
        let fill = queue.command_buffer();
        let fill = fill.expect("a command buffer");
        let blit = fill.blit_encoder().expect("a blit encoder");
        let cmd = BlitCmd::FillBuffer {
            buffer: &buffer,
            range: NsRange::new(0, 1 << 20),
            value: 1,
        };
        assert_eq!(blit.encode(cmd), crate::core::platform::Encoded::RECORDED);
        let end = BlitCmd::EndEncoding;
        assert_eq!(blit.encode(end), crate::core::platform::Encoded::RECORDED);
        assert_eq!(fill.commit(), Ok(()));
        let began = Instant::now();
        let settled = device.settle(within(Duration::from_secs(10)), &mut |_| {});
        let took = began.elapsed();
        // The fill may have completed and run its handlers before the settle began.
        let settled = settled.map(|s| s.waited);
        assert!(matches!(settled, Ok(0..=2)), "{settled:?}");
        eprintln!(
            "a settle over a command buffer of one 1 MiB fill committed just before it took \
             {took:?}, waiting for {settled:?} command buffers"
        );
    }

    /// On the GPU the test holds, a command buffer committed and not complete is on its device's
    /// list of those in flight, by the guest's id and its context, with its encoders' kinds in
    /// order and the buffers they bind by guest id; once it completes, it is off the list.
    #[test]
    fn a_command_buffer_in_flight_is_listed_with_its_context_and_encoders_on_vulkan() {
        use crate::core::platform::compute::{ComputeCmd, ComputeEncoder as _};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = device.new_buffer_of_length(64, 0);
        let buffer = buffer.expect("a buffer");
        super::super::fault::name_buffer(&buffer, 0x500_0000_0041);
        let shared = device.new_shared_event().expect("a shared event");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        made.names_work(&Arc::new(WorkNames::new(0x500_0000_0009)));
        assert_eq!(made.encode_wait(Some(EventRef::Shared(&shared)), 1), Ok(()));
        let blit = made.blit_encoder();
        let blit = blit.expect("a blit encoder");
        let fill = BlitCmd::FillBuffer {
            buffer: &buffer,
            range: NsRange::new(0, 16),
            value: 1,
        };
        assert_eq!(blit.encode(fill), crate::core::platform::Encoded::RECORDED);
        assert_eq!(
            blit.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        let compute = made.compute_encoder();
        let compute = compute.expect("a compute encoder");
        let bind = ComputeCmd::SetBuffers {
            buffers: &[Some(&buffer), None],
            offsets: &[0, 0],
            range: NsRange::new(0, 2),
        };
        assert_eq!(
            compute.encode(bind),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(
            compute.encode(ComputeCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(made.commit(), Ok(()));

        let flights = &device.loss().flights;
        let gpu = "GPU (1234:def0)";
        let lines = flights.lines(gpu, super::super::fault::wall_now());
        assert_eq!(lines.len(), 2, "{lines:#?}");
        assert!(
            lines[0].starts_with(
                "reims-vgpu: the rt platform's device on GPU (1234:def0), at its loss, had 1 \
                 command buffers committed and not complete, the oldest committed first: the \
                 guest's command buffer 0x50000000009 of context 5, committed at "
            ),
            "{}",
            lines[0]
        );
        assert!(
            lines[0].ends_with(" s before the loss), its encoders (2): blit, compute\n"),
            "{}",
            lines[0]
        );
        assert_eq!(
            lines[1],
            "reims-vgpu: the oldest command buffer committed and not complete at the loss of the \
             rt platform's device on GPU (1234:def0), the guest's command buffer 0x50000000009 of \
             context 5: no render passes; the heaps its encoders declare (useHeap:): none; the \
             buffers they declare (useResource:): none; the textures they declare \
             (useResource:): none; the buffers they bind: 0x50000000041\n"
        );
        shared.set_signaled_value(1);
        made.wait_until_completed();
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        let mut waited = 0;
        while !flights.is_empty() && waited < 1000 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited += 1;
        }
        assert!(flights.is_empty(), "{:#?}", flights.lines(gpu, 0));
    }

    /// On the GPU the test holds, a command buffer of the host's own (its caller named it no work)
    /// committed and not complete is listed with what its encoders render into and bind and what
    /// its blits read and write, by the host's roles and the guest's ids: here a blit from a
    /// buffer the host named the scanout's import into a texture it named a window's swapchain
    /// image, then a pass that clears that texture and binds a presented surface's texture twice,
    /// named once. The oldest's line names the pass's attachment by its role.
    #[test]
    fn a_host_command_buffer_in_flight_is_listed_with_its_operands_on_vulkan() {
        use super::super::fault::{self, Role};
        use crate::core::platform::render::{RenderCmd, RenderEncoder as _};
        use crate::core::platform::types::{MtlOrigin, MtlSize};
        use crate::core::platform::values::{AttachmentDesc, TextureDesc};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let scanout = device.new_buffer_of_length(64, 0);
        let scanout = scanout.expect("a buffer");
        fault::name_role_buffer(&scanout, Role::ScanoutImport);
        let texture = |usage: u64| {
            let desc = TextureDesc {
                pixel_format: 80,
                width: 4,
                height: 4,
                usage,
                ..TextureDesc::default()
            };
            let made = device.new_texture(&platform.texture_descriptor(&desc));
            made.expect("a texture")
        };
        // Render target and shader read; shader read.
        let image = texture(0x4 | 0x1);
        fault::name_role_texture(&image, Role::SwapchainImage);
        let surface = texture(0x1);
        fault::name_texture(&surface, 0x500_0000_0012);
        fault::name_role_texture(&surface, Role::Presented);
        let shared = device.new_shared_event().expect("a shared event");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        assert_eq!(made.encode_wait(Some(EventRef::Shared(&shared)), 1), Ok(()));
        let blit = made.blit_encoder();
        let blit = blit.expect("a blit encoder");
        let copy = BlitCmd::CopyBufferToTexture {
            source_buffer: Some(&scanout),
            source_offset: 0,
            source_bytes_per_row: 16,
            source_bytes_per_image: 64,
            source_size: MtlSize::new(4, 4, 1),
            destination_texture: Some(&image),
            destination_slice: 0,
            destination_level: 0,
            destination_origin: MtlOrigin::new(0, 0, 0),
            options: None,
        };
        assert_eq!(blit.encode(copy), crate::core::platform::Encoded::RECORDED);
        assert_eq!(
            blit.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        let pass = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,
            ..AttachmentDesc::color(&image)
        });
        let render = made.render_encoder(&pass);
        let render = render.expect("a render encoder");
        for index in [0, 1] {
            let bind = RenderCmd::SetFragmentTexture {
                texture: Some(&surface),
                index,
            };
            assert_eq!(
                render.encode(bind),
                crate::core::platform::Encoded::RECORDED
            );
        }
        assert_eq!(
            render.encode(RenderCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(made.commit(), Ok(()));

        let flights = &device.loss().flights;
        let gpu = "GPU (1234:def0)";
        let lines = flights.lines(gpu, super::super::fault::wall_now());
        assert_eq!(lines.len(), 2, "{lines:#?}");
        assert!(
            lines[0].contains(
                ", the oldest committed first: a command buffer of the host's own, committed at "
            ),
            "{}",
            lines[0]
        );
        assert!(
            lines[0].ends_with(
                " s before the loss), its encoders (2): blit from the scanout's import into a \
                 window's swapchain image, render into colour 0 a window's swapchain image, \
                 binding the textures 0x50000000012 (a presented surface's texture)\n"
            ),
            "{}",
            lines[0]
        );
        assert_eq!(
            lines[1],
            "reims-vgpu: the oldest command buffer committed and not complete at the loss of the \
             rt platform's device on GPU (1234:def0), a command buffer of the host's own: its \
             render passes' attachments: encoder 2: colour 0 a window's swapchain image; the \
             heaps its encoders declare (useHeap:): none; the buffers they declare \
             (useResource:): none; the textures they declare (useResource:): none; the buffers \
             they bind: none\n"
        );
        shared.set_signaled_value(1);
        made.wait_until_completed();
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        let mut waited = 0;
        while !flights.is_empty() && waited < 1000 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited += 1;
        }
        assert!(flights.is_empty(), "{:#?}", flights.lines(gpu, 0));
    }

    /// On the GPU the test holds: a command buffer its caller failed for a deferred buffer's
    /// memory ends with Metal's `MTLCommandBufferErrorOutOfMemory` (8) once rt completes it, its
    /// status an error, as its completed handlers are told; one not failed completes with none
    #[test]
    fn a_command_buffer_failed_out_of_memory_ends_with_metal_s_error_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        for failed in [false, true] {
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            let told = Arc::new(Mutex::new(None));
            let tell = Arc::clone(&told);
            let see: CompletedHandler = Box::new(move |info: CompletedInfo| {
                *tell.lock() = Some((info.status, info.error));
            });
            made.add_completed_handler(see);
            if failed {
                made.fail_out_of_memory();
            }
            assert_eq!(made.commit(), Ok(()));
            made.wait_until_completed();
            let (status, error) = match failed {
                true => (
                    CommandBufferStatus::ERROR,
                    Some((ERROR_DOMAIN.to_owned(), ERROR_OUT_OF_MEMORY)),
                ),
                false => (CommandBufferStatus::COMPLETED, None),
            };
            let answered = |e: Option<NsErrorText>| e.map(|e| (e.domain, e.code));
            assert_eq!(
                (made.status(), answered(made.error())),
                (status, error.clone())
            );
            let told = told.lock().take().expect("the completed handler ran");
            assert_eq!((told.0, answered(told.1)), (status, error));
        }
    }

    /// On the GPU the test holds: rt refusing an encoder or a command for want of memory fails
    /// its command buffer with Metal's `MTLCommandBufferErrorOutOfMemory` (8) once rt completes
    /// it; a refusal for anything else fails nothing.
    #[test]
    fn work_refused_for_want_of_memory_fails_its_command_buffer_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let memory = || rt::Error::Vulkan {
            call: "vkAllocateCommandBuffers",
            result: ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        };
        let ran = (CommandBufferStatus::COMPLETED, None);
        let failed = (CommandBufferStatus::ERROR, Some(ERROR_OUT_OF_MEMORY));
        for (stop, ends) in [
            (Stop::Rt(memory()), failed),
            (Stop::Rt(rt::Error::Refused(rt::Refusal::EmptyBuffer)), ran),
            (Stop::Metal("a nil argument"), ran),
        ] {
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            made.kept.stopped(&stop);
            assert_eq!(made.commit(), Ok(()));
            made.wait_until_completed();
            assert_eq!((made.status(), made.error().map(|e| e.code)), ends);
        }
    }

    /// On the GPU the test holds: a commit rt refuses, before it is handed the command buffer (a
    /// blit encoder is open) or as it takes it (its device is quiesced), is the platform's raise,
    /// so what waits for the command buffer is told: its status is an error with Metal's
    /// `MTLCommandBufferErrorInternal` (1), a wait for it returns, it is not in flight, and none of
    /// its handlers runs: each is let go of by the time the last handle on the command buffer
    /// goes, core's, or its open encoder's where that outlives core's. The queue's next command
    /// buffer runs.
    #[test]
    fn a_commit_rt_refuses_is_raised_and_its_waits_return_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let told = Arc::new(AtomicU64::new(0));
        let command_buffer = || {
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            let see = || -> CompletedHandler {
                let told = Arc::clone(&told);
                Box::new(move |_: CompletedInfo| {
                    told.fetch_add(1, Ordering::SeqCst);
                })
            };
            made.add_completion_seen_handler(see());
            made.add_completed_handler(see());
            made
        };
        let refused = |made: RtObj<RtCommandBuffer>| {
            let ran = told.load(Ordering::SeqCst);
            let raise = made.commit().expect_err("rt refuses the commit");
            assert_eq!(raise.id(), RaiseId::Platform);
            made.wait_until_completed();
            assert_eq!(made.status(), CommandBufferStatus::ERROR);
            let error = made.error().map(|e| (e.domain, e.code));
            assert_eq!(error, Some((ERROR_DOMAIN.to_owned(), ERROR_INTERNAL)));
            assert_eq!(made.failure.flight.load(Ordering::SeqCst), 0, "in flight");
            drop(made);
            assert_eq!(told.load(Ordering::SeqCst), ran, "no handler ran");
        };
        let let_go = |with: &str| {
            assert_eq!(Arc::strong_count(&told), 1, "each handler let go of {with}");
        };
        let made = command_buffer();
        let open = made.blit_encoder();
        refused(made);
        drop(open);
        let_go("with the open encoder");
        assert_eq!(told.load(Ordering::SeqCst), 0, "no handler ran");
        let next = command_buffer();
        assert_eq!(next.commit(), Ok(()));
        next.wait_until_completed();
        assert_eq!(next.status(), CommandBufferStatus::COMPLETED);
        assert_eq!(told.load(Ordering::SeqCst), 2);
        drop(next);
        let made = command_buffer();
        // Whatever it answers, rt takes no commit after it.
        let _ = device.rt().quiesce(std::time::Duration::from_secs(10));
        refused(made);
        let_go("with the command buffer");
    }

    /// On the GPU the test holds: a command buffer committed with `commit_or_end` whose commit rt
    /// refuses ends in error all the same: once its queue's command buffer before it has ended, not
    /// before, its signal is made, so the command buffer of another queue that waits for it runs,
    /// and its completion-seen and completed handlers run in that order with Metal's
    /// `MTLCommandBufferErrorInternal` (1) and no GPU times, its scheduled handler never. What it
    /// owes (`owes`) never runs, and goes with it. On a quiesced device, which takes no command
    /// buffer in its place either, its handlers run too
    #[test]
    fn a_refused_commit_that_ends_runs_its_handlers_on_vulkan() {
        const WITHIN: std::time::Duration = std::time::Duration::from_secs(20);
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let other = device.new_command_queue().expect("another command queue");
        let made = |queue: &RtObj<RtQueue>| (queue.command_buffer()).expect("a command buffer");
        let gate = device.new_shared_event().expect("a shared event");
        let event = device.new_shared_event().expect("a shared event");
        let before = made(&queue);
        assert_eq!(before.encode_wait(Some(EventRef::Shared(&gate)), 1), Ok(()));
        assert_eq!(before.commit(), Ok(()));
        let waits = made(&other);
        assert_eq!(waits.encode_wait(Some(EventRef::Shared(&event)), 5), Ok(()));
        assert_eq!(waits.commit(), Ok(()));

        let (tell, told) = std::sync::mpsc::channel();
        let owed = Arc::new(());
        let ending = || {
            let made = made(&queue);
            let owes = Arc::clone(&owed);
            made.owes(Box::new(move || {
                panic!("owed by a refused commit, {}", Arc::strong_count(&owes))
            }));
            let see = |which: &'static str| -> CompletedHandler {
                let tell = tell.clone();
                Box::new(move |info: CompletedInfo| {
                    let code = info.error.map(|e| (e.domain, e.code));
                    let told = (which, info.status, code, info.gpu_times_ns);
                    tell.send(told).expect("the test waits");
                })
            };
            made.add_completed_handler(see("completed"));
            made.add_completion_seen_handler(see("seen"));
            let scheduled = Box::new(|| panic!("a refused commit is never scheduled"));
            made.add_scheduled_handler(scheduled);
            made
        };
        let ended = || {
            for which in ["seen", "completed"] {
                let error = Some((ERROR_DOMAIN.to_owned(), ERROR_INTERNAL));
                let status = CommandBufferStatus::ERROR;
                assert_eq!(told.recv_timeout(WITHIN), Ok((which, status, error, None)));
            }
        };
        let refused = ending();
        refused.encode_signal(Some(EventRef::Shared(&event)), 5);
        // An encoder open, which rt refuses the commit for.
        let open = refused.blit_encoder();
        let raise = refused.commit_or_end().expect("rt refuses the commit");
        assert_eq!(raise.id(), RaiseId::Platform);
        assert_eq!(refused.status(), CommandBufferStatus::ERROR);
        let early = told.recv_timeout(std::time::Duration::from_millis(100));
        let signalled = event.signaled_value();
        gate.set_signaled_value(1);
        assert!(early.is_err(), "before the queue's earlier work: {early:?}");
        assert_eq!(signalled, 0);
        ended();
        assert_eq!(event.signaled_value(), 5);
        waits.wait_until_completed();
        assert_eq!(waits.status(), CommandBufferStatus::COMPLETED);
        drop(open);
        drop(refused);
        assert_eq!(Arc::strong_count(&owed), 1, "kept past its command buffer");

        let last = ending();
        // Whatever it answers, rt takes no commit after it.
        let _ = device.rt().quiesce(std::time::Duration::from_secs(10));
        assert!(last.commit_or_end().is_some());
        ended();
    }

    /// On the GPU the test holds: rt ends a command buffer whose submission ran out of memory
    /// without its event signals, on a device that lives, so the platform makes them: the command
    /// buffers of another queue that wait for an event and a shared event it was to signal run,
    /// both events at its values as its own handlers run, with no other command buffer
    /// signalling them. An event another command buffer took past its value keeps the higher one.
    /// rt's own failed submission is its tests' alone, so the end is stood in for
    /// ([`RtCommandBuffer::unrun`]).
    #[test]
    fn a_command_buffer_unrun_for_want_of_memory_signals_its_events_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let (queue, other) = (device.new_command_queue(), device.new_command_queue());
        let queue = queue.expect("a command queue");
        let other = other.expect("another command queue");
        let made = |queue: &RtObj<RtQueue>| {
            let made = queue.command_buffer();
            made.expect("a command buffer")
        };
        let event = device.new_event();
        let event = event.expect("an event");
        let shared = device.new_shared_event().expect("a shared event");
        let past = device.new_shared_event().expect("a shared event");
        past.set_signaled_value(9);
        let (ran, waited) = std::sync::mpsc::channel();
        let waits = made(&other);
        assert_eq!(waits.encode_wait(Some(EventRef::Event(&event)), 3), Ok(()));
        assert_eq!(
            waits.encode_wait(Some(EventRef::Shared(&shared)), 5),
            Ok(())
        );
        let see: CompletedHandler = Box::new(move |info: CompletedInfo| {
            ran.send(info.status).expect("the test waits");
        });
        waits.add_completed_handler(see);
        assert_eq!(waits.commit(), Ok(()));
        let before = counted(SIGNALS_UNRUN);
        let unrun = made(&queue);
        unrun.unrun.store(true, Ordering::SeqCst);
        for (event, value) in [
            (EventRef::Event(&event), 3),
            (EventRef::Shared(&shared), 5),
            (EventRef::Shared(&past), 4),
        ] {
            unrun.encode_signal(Some(event), value);
        }
        let (seen, at_handler) = (Arc::new(AtomicU64::new(0)), shared.clone_ref());
        let saw = Arc::clone(&seen);
        let see: CompletedHandler = Box::new(move |_: CompletedInfo| {
            saw.store(at_handler.signaled_value(), Ordering::SeqCst);
        });
        unrun.add_completion_seen_handler(see);
        assert_eq!(unrun.commit(), Ok(()));
        unrun.wait_until_completed();
        assert_eq!(
            seen.load(Ordering::SeqCst),
            5,
            "signalled before its handlers"
        );
        assert_eq!(counted(SIGNALS_UNRUN), before + 3);
        let ended = waited.recv_timeout(std::time::Duration::from_secs(20));
        if ended.is_err() {
            // Let go of, so the failure is this assert's and not a hang at the device's end.
            event.restore_signaled_value(3);
            shared.set_signaled_value(5);
        }
        assert_eq!(
            ended,
            Ok(CommandBufferStatus::COMPLETED),
            "what waited for the unrun command buffer's signals runs"
        );
        assert_eq!(past.signaled_value(), 9);
    }

    /// On the GPU the test holds: a command buffer its caller failed for a dropped command ends
    /// with Metal's `MTLCommandBufferErrorInternal` (1) once rt completes it, its status an error;
    /// the first failure set is the one it ends with, though its caller fails it for a deferred
    /// buffer's memory after
    #[test]
    fn a_command_buffer_a_dropped_command_failed_ends_with_internal_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        made.fail_internal();
        made.fail_out_of_memory();
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        let failed = (
            CommandBufferStatus::ERROR,
            Some((ERROR_DOMAIN.to_owned(), ERROR_INTERNAL)),
        );
        let answered = |e: Option<NsErrorText>| e.map(|e| (e.domain, e.code));
        assert_eq!((made.status(), answered(made.error())), failed);
    }

    /// On the GPU the test holds: what a command buffer owes (`owes`) runs before the handlers of
    /// one of another queue that waited for it by an event, though its own handlers are behind an
    /// earlier one of their queue that stays until then, and it runs once. What one that ends in
    /// error owes is dropped unrun with its handlers.
    #[test]
    fn what_a_command_buffer_owes_runs_before_one_that_waited_for_it_completes_on_vulkan() {
        use crate::core::platform::event::EventRef;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = || device.new_command_queue().expect("a command queue");
        let (queue, other) = (queue(), queue());
        let ran = Arc::new(Mutex::new(Vec::new()));
        let note = |name: &'static str| {
            let ran = Arc::clone(&ran);
            move || ran.lock().push(name)
        };
        let (begin, began) = std::sync::mpsc::channel();
        let (go, stopped) = std::sync::mpsc::channel::<()>();
        let (end, ended) = std::sync::mpsc::channel();
        let stays = queue.command_buffer().expect("a command buffer");
        stays.add_completed_handler(Box::new(move |_: CompletedInfo| {
            let _ = begin.send(());
            let seen = stopped.recv_timeout(std::time::Duration::from_secs(2));
            let _ = end.send(seen.is_ok());
        }));
        assert_eq!(stays.commit(), Ok(()));
        assert_eq!(began.recv(), Ok(()));

        let event = device.new_event().expect("an event");
        let first = queue.command_buffer().expect("a command buffer");
        let (owed, own) = (note("owed"), note("own"));
        first.owes(Box::new(owed));
        first.add_completed_handler(Box::new(move |_: CompletedInfo| own()));
        first.encode_signal(Some(EventRef::Event(&event)), 1);
        assert_eq!(first.commit(), Ok(()));

        let second = other.command_buffer().expect("a command buffer");
        assert_eq!(second.encode_wait(Some(EventRef::Event(&event)), 1), Ok(()));
        let waiter = note("waiter");
        second.add_completed_handler(Box::new(move |_: CompletedInfo| {
            waiter();
            let _ = go.send(());
        }));
        assert_eq!(second.commit(), Ok(()));
        second.wait_until_completed();
        assert_eq!(ended.recv(), Ok(true), "the waiter's ran in the stop");
        first.wait_until_completed();
        assert_eq!(*ran.lock(), ["owed", "waiter", "own"]);

        let failed = queue.command_buffer().expect("a command buffer");
        failed.owes(Box::new(note("owed by one that failed")));
        failed.fail_internal();
        failed.encode_signal(Some(EventRef::Event(&event)), 2);
        assert_eq!(failed.commit(), Ok(()));
        let last = other.command_buffer().expect("a command buffer");
        assert_eq!(last.encode_wait(Some(EventRef::Event(&event)), 2), Ok(()));
        assert_eq!(last.commit(), Ok(()));
        failed.wait_until_completed();
        last.wait_until_completed();
        assert_eq!(failed.status(), CommandBufferStatus::ERROR);
        assert_eq!(*ran.lock(), ["owed", "waiter", "own"]);
    }

    /// On the GPU the test holds: rt's completion side runs a command buffer's scheduled and
    /// completed handlers, which post onto the guest's queues and raise its interrupt, so each
    /// runs with the wake slice (`crate::os::ask_wake_slice`), under a name rt gives a thread of
    /// that side, which the slice's lines know it by. A rename of rt's threads, a handler moved off
    /// them, or one run before the thread asked shows here. Any of them may run either: `m2v-host`
    /// does where `m2v-complete` waits on the GPU.
    #[cfg(target_os = "linux")]
    #[test]
    fn rt_s_completion_threads_run_handlers_with_the_wake_slice_on_vulkan() {
        use crate::rt_platform::device::STANDBY_THREADS;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        type Ran = Arc<Mutex<Vec<(&'static str, Option<String>, u64)>>>;
        let ran: Ran = Arc::new(Mutex::new(Vec::new()));
        let note = |ran: &Ran, handler: &'static str| {
            let name = std::thread::current().name().map(str::to_owned);
            ran.lock().push((handler, name, crate::os::own_slice()));
        };
        let (at_schedule, at_end) = (Arc::clone(&ran), Arc::clone(&ran));
        let scheduled: ScheduledHandler = Box::new(move || note(&at_schedule, "scheduled"));
        let completed: CompletedHandler =
            Box::new(move |_: CompletedInfo| note(&at_end, "completed"));
        made.add_scheduled_handler(scheduled);
        made.add_completed_handler(completed);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        let wake = crate::os::WAKE_SLICE_NS;
        let ran = ran.lock();
        let kinds: Vec<_> = ran.iter().map(|(kind, _, slice)| (*kind, *slice)).collect();
        assert_eq!(kinds, [("scheduled", wake), ("completed", wake)]);
        for (kind, name, _) in ran.iter() {
            let completes = ["m2v-complete", "m2v-host", STANDBY_THREADS];
            let name = name.as_deref().unwrap_or("unnamed");
            assert!(completes.contains(&name), "{kind} on {name}");
        }
    }

    /// Command buffers on the GPU the test holds: handlers in core's order whatever the order
    /// added, a taken handler ahead of the end and not while the buffer waits, each completed
    /// handler told the status, the GPU times and when the buffer went to the GPU, between its
    /// commit and its GPU start; a handler added after the
    /// commit, and a second commit, refused and counted, and no part once committed; signals
    /// and waits on an event and a shared event across queues; nil events refused and counted; a
    /// render encoder Metal refuses nil and counted; a wait in a scheduled handler refused,
    /// counted, and returning.
    #[test]
    fn command_buffers_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = |queue: &RtObj<RtQueue>| {
            let made = queue.command_buffer();
            made.expect("a command buffer")
        };
        let metal = RtRefusal::Refused.code();

        // Handlers.
        let first = made(&queue);
        assert_eq!(first.status(), CommandBufferStatus::NOT_ENQUEUED);
        assert!(first.device().is_some_and(|d| d.id() == device.id()));
        let ran = Arc::new(Mutex::new(Vec::new()));
        let note = |name: &'static str| -> ScheduledHandler {
            let ran = Arc::clone(&ran);
            Box::new(move || ran.lock().push((name, None)))
        };
        let see = |name: &'static str| -> CompletedHandler {
            let ran = Arc::clone(&ran);
            Box::new(move |info: CompletedInfo| ran.lock().push((name, Some(info))))
        };
        first.add_completed_handler(see("completed"));
        first.add_scheduled_handler(note("scheduled"));
        first.add_completion_seen_handler(see("seen"));
        first.add_submission_handler(note("submission"));
        first.add_taken_handler(note("taken"));
        let before = counted(metal);
        let committed = rt::host_time();
        assert_eq!(first.commit(), Ok(()));
        first.add_completed_handler(see("late"));
        assert_eq!(first.commit(), Ok(()));
        assert_eq!(counted(metal), before + 2);
        first.wait_until_completed();
        assert_eq!(first.status(), CommandBufferStatus::COMPLETED);
        assert_eq!(first.error(), None);
        assert!(first.commit_part().is_err());
        let mut order = ran.lock();
        // The taken handler runs beside the scheduled ones, on another thread, ahead of the end.
        let taken = order.iter().position(|(name, _)| *name == "taken");
        let taken = taken.expect("the taken handler ran");
        assert!(order.iter().position(|(name, _)| *name == "seen") > Some(taken));
        order.remove(taken);
        let names: Vec<&str> = order.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["submission", "scheduled", "seen", "completed"]);
        for (_, info) in order.iter().skip(2) {
            let info = info.as_ref().expect("a completed handler's info");
            assert_eq!(info.status, CommandBufferStatus::COMPLETED);
            assert_eq!(info.error, None);
            let (start, end) = info.gpu_times_ns.expect("GPU times");
            assert!(start != 0 && start <= end, "{start} {end}");
            let submitted = info.submitted_ns.expect("when it went to the GPU");
            let lies = committed <= submitted && submitted <= start;
            assert!(lies, "{committed} {submitted} {start}");
        }
        drop(order);

        // Events: the waits, on another queue, committed first.
        let event = device.new_event();
        let event = event.expect("an event");
        let shared = device.new_shared_event().expect("a shared event");
        let other = device.new_command_queue().expect("another command queue");
        let waits = made(&other);
        assert_eq!(waits.encode_wait(Some(EventRef::Event(&event)), 1), Ok(()));
        assert_eq!(
            waits.encode_wait(Some(EventRef::Shared(&shared)), 7),
            Ok(())
        );
        let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let goes = Arc::clone(&gone);
        waits.add_taken_handler(Box::new(move || goes.store(true, Ordering::SeqCst)));
        assert_eq!(waits.commit(), Ok(()));
        let signals = made(&queue);

        signals.encode_signal(Some(EventRef::Event(&event)), 1);

        signals.encode_signal(Some(EventRef::Shared(&shared)), 5);
        assert_eq!(signals.commit(), Ok(()));
        signals.wait_until_completed();
        assert_eq!(signals.status(), CommandBufferStatus::COMPLETED);
        assert_eq!(shared.signaled_value(), 5);
        assert_ne!(waits.status(), CommandBufferStatus::COMPLETED);
        assert!(!gone.load(Ordering::SeqCst), "taken while it waits");
        shared.set_signaled_value(7);
        waits.wait_until_completed();
        assert!(gone.load(Ordering::SeqCst));
        assert_eq!(waits.status(), CommandBufferStatus::COMPLETED);

        // Nil events.
        let before = counted(metal);
        let nil = made(&queue);
        nil.encode_signal(None, 1);
        assert_eq!(nil.encode_wait(None, 1), Ok(()));
        assert_eq!(counted(metal), before + 2);

        // A pass of no attachment at Metal's default sample count of 0, which Metal refuses; the
        // command buffer still runs.
        let refused = counted(metal);
        let pass = RenderPassDesc::default();
        assert!(nil.render_encoder(&pass).is_none());
        assert_eq!(counted(metal), refused + 1);
        assert_eq!(nil.commit(), Ok(()));
        nil.wait_until_completed();
        assert_eq!(nil.status(), CommandBufferStatus::COMPLETED);

        // A wait in a scheduled handler for its own command buffer's end: rt's refusal on a rule of
        // its own.
        let (ours, before) = (RtRefusal::Ours.code(), counted(metal));
        let ours_before = counted(ours);
        let waiter = made(&queue);
        let returned = Arc::new(AtomicBool::new(false));
        let (done, me) = (Arc::clone(&returned), waiter.clone_ref());
        let wait = move || {
            me.wait_until_completed();
            done.store(true, Ordering::Release);
        };
        waiter.add_scheduled_handler(Box::new(wait));
        assert_eq!(waiter.commit(), Ok(()));
        waiter.wait_until_completed();
        assert!(returned.load(Ordering::Acquire));
        assert_eq!(counted(ours), ours_before + 1);
        assert_eq!(counted(metal), before);
    }

    /// Parts on the GPU the test holds: none while an encoder is open; cut once it ended,
    /// each part an rt command buffer of the same queue, run in their order (a fill, a copy of it
    /// in the part made before the fill's commit, and a copy of that in the part `split`
    /// answered); never marked to join the next; an encoder let go of unended no longer open.
    #[test]
    fn parts_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer();
            made.expect("a command buffer")
        };
        let buffer = device.new_buffer_of_length(48, 0);
        let buffer = buffer.expect("a buffer");
        let encode = |made: &RtObj<RtCommandBuffer>, cmd: BlitCmd<'_, RtPlatform>| {
            let encoder = made.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            assert_eq!(
                encoder.encode(cmd),
                crate::core::platform::Encoded::RECORDED
            );
            encoder
        };
        let fill = || BlitCmd::FillBuffer {
            buffer: &buffer,
            range: NsRange::new(0, 16),
            value: 0x5a,
        };
        let copy = |from: u64, to: u64| BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&buffer),
            source_offset: from,
            destination_buffer: Some(&buffer),
            destination_offset: to,
            size: 16,
        };
        let completed = CommandBufferStatus::COMPLETED;

        // Three parts.
        let first = made();
        let encoder = encode(&first, fill());
        assert!(first.part().is_none());
        assert!(matches!(first.split(), Ok(None)));
        assert!(first.commit_part().is_err());
        // The one encoder a cut of its pass may leave open.
        assert!(first.uncuttable(1).is_none());
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        let second = first.part().expect("a part");
        let encoder = encode(&second, copy(0, 16));
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(first.commit_part(), Ok(()));
        assert!(first.commit_part().is_err());
        assert!(first.uncuttable(1).is_some());
        let third = second
            .split()
            .expect("never a raise")
            .expect("the next part");
        assert!(second.commit_part().is_err());
        let encoder = encode(&third, copy(16, 32));
        assert_eq!(
            encoder.encode(BlitCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(third.commit(), Ok(()));
        third.wait_until_completed();
        let statuses = [&first, &second, &third].map(|part| part.status());
        assert_eq!(statuses, [completed; 3]);
        // The parts share their command buffer's count, which names each part in a loss's lines
        // (`super::fault::PartOf`): three committed, the third by `commit`, the last.
        let shared = [&second, &third].map(|part| Arc::ptr_eq(&part.parts, &first.parts));
        assert_eq!(shared, [true; 2]);
        assert_eq!(first.parts.read(), (3, true));
        // SAFETY: a Shared buffer's contents are mapped, 48 bytes long.
        let bytes = unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), 48) };
        assert_eq!(bytes, [0x5a; 48]);

        // An encoder let go of unended: rt ends it.
        let let_go = made();
        drop(encode(&let_go, fill()));
        assert_eq!(let_go.commit_part(), Ok(()));
        let_go.wait_until_completed();
        assert_eq!(let_go.status(), completed);
        // A part cut and none after it: one committed, its last to come.
        assert_eq!(let_go.parts.read(), (1, false));
    }

    /// On the GPU the test holds, with no fault: each commit gives rt's command buffer the
    /// guest's command buffer's object id as its tag (the module's docs, "Its tag"), each part
    /// cut from it too, and rt's record of its queue's last command buffers names both parts by
    /// it; one its caller named no work for keeps rt's 0.
    #[test]
    fn a_commit_tags_rt_s_command_buffer_with_the_guest_s_id_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer();
            made.expect("a command buffer")
        };
        let id = 0x500_0000_0021;
        // The guest's, in two parts: the first committed by `split`, the second by `commit`.
        let first = made();
        first.names_work(&Arc::new(WorkNames::new(id)));
        assert_eq!(first.rt().tag(), 0, "tagged before its commit");
        let second = first.split().expect("never a raise");
        let second = second.expect("the next part");
        assert_eq!(
            second.rt().tag(),
            0,
            "the next part tagged before its commit"
        );
        assert_eq!(second.commit(), Ok(()));
        second.wait_until_completed();
        assert_eq!([&first, &second].map(|part| part.rt().tag()), [id; 2]);
        // The host's own.
        let host = made();
        assert_eq!(host.commit(), Ok(()));
        host.wait_until_completed();
        assert_eq!(host.rt().tag(), 0);
        // rt's record, read from the device as a loss with no fault report reads it.
        let recent = device.rt().recent_command_buffers();
        let tagged = recent.iter().filter(|recent| recent.tag == id).count();
        assert_eq!(tagged, 2, "{recent:?}");
    }

    /// A guest makes one writer, then commits a reader on a second queue.
    /// Give the host enough earlier parts to fill the first queue. The
    /// reader must see the last fill, even before a CPU wait on the writer.
    #[test]
    fn the_last_part_precedes_a_reader_on_another_queue_on_vulkan() {
        split_reader(false);
    }

    /// A reader whose buffers could overlap the earlier split sends
    /// even the parts known to touch only buffers.
    #[test]
    fn a_buffer_reader_sends_the_last_dispatch_part_on_vulkan() {
        split_reader(true);
    }

    fn split_reader(only_buffers: bool) {
        use crate::core::num::ToUsize as _;

        const HALF: u64 = 32 << 20;
        const CHECK: u64 = 4096;
        let platform = RtPlatform::new();
        let device = platform.system_default_device().expect("a GPU device");
        let work = device.new_command_queue().expect("writer");
        let display = device.new_command_queue().expect("reader");
        let scratch = device.new_buffer_of_length(2 * HALF, 0x20).unwrap();
        let source = device.new_buffer_of_length(CHECK, 0).unwrap();
        let observed = device.new_buffer_of_length(CHECK, 0).unwrap();
        let reader = display.command_buffer().unwrap();
        let read = reader.blit_encoder().unwrap();
        let recorded = crate::core::platform::Encoded::RECORDED;
        assert_eq!(
            read.encode(BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&source),
                source_offset: 0,
                destination_buffer: Some(&observed),
                destination_offset: 0,
                size: CHECK,
            }),
            recorded
        );
        assert_eq!(read.encode(BlitCmd::EndEncoding), recorded);
        let mut writer = work.command_buffer().unwrap();
        let mut first = None;
        for part in 1..=5 {
            let blit = writer.blit_encoder().unwrap();
            if part < 5 {
                for i in 0..12_u64 {
                    assert_eq!(
                        blit.encode(BlitCmd::CopyBufferToBuffer {
                            source_buffer: Some(&scratch),
                            source_offset: (i % 2) * HALF,
                            destination_buffer: Some(&scratch),
                            destination_offset: ((i + 1) % 2) * HALF,
                            size: HALF,
                        }),
                        recorded
                    );
                }
            }
            assert_eq!(
                blit.encode(BlitCmd::FillBuffer {
                    buffer: &source,
                    range: NsRange::new(0, CHECK),
                    value: part,
                }),
                recorded
            );
            assert_eq!(blit.encode(BlitCmd::EndEncoding), recorded);
            if part < 5 {
                let next = if only_buffers {
                    writer.split_for_peer()
                } else {
                    writer.split()
                };
                writer = next.expect("cut").expect("another part");
                if part == 1 {
                    first = writer.held.lock().progress.clone();
                    assert_eq!(first.is_some(), only_buffers);
                }
            }
        }
        if only_buffers {
            writer.split_access(SplitAccess::Buffers);
        }
        writer.commit().unwrap();
        assert_eq!(device.dispatches.pending(), only_buffers);
        reader.commit().unwrap();
        assert!(!device.dispatches.pending());
        reader.wait_until_completed();
        writer.wait_until_completed();
        assert_eq!(writer.parts.read(), (5, true));
        if let Some((event, value)) = first {
            assert!(event.signaled_value() >= value);
        }
        for buffer in [&writer, &reader] {
            assert_eq!(buffer.status(), CommandBufferStatus::COMPLETED);
        }
        for buffer in [&source, &observed] {
            // SAFETY: both Shared buffers hold CHECK bytes. All commands
            // accessing them have completed, and no more are recorded.
            let bytes = unsafe {
                std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), CHECK.to_usize())
            };
            assert_eq!(bytes.iter().copied().find(|&byte| byte != 5), None);
        }
    }

    /// On the GPU the test holds, work committed on any command queue once a command buffer was
    /// scheduled runs after that command buffer, which is what reims-vgpu's present path rests on
    /// when a window's draw gives the guest its surfaces back at its scheduling
    /// (`DrawnPresents::after`): rt submits every command queue's work to the device's one
    /// `VkQueue` from one thread in commit order, and ends each segment with a global memory
    /// barrier (rt's README, "Queues, command buffers and events"). A command buffer of one queue,
    /// as the window sink's, copies a Shared buffer out behind 2 GiB of copies within a Private
    /// one. Once its scheduled handler has run, the test's thread commits fills of that Shared
    /// buffer on two others. The copy reads none of them. The command buffer presents nothing, so
    /// it is scheduled as it goes to the driver only while its queue has nothing in flight (that
    /// README section), as here; a window's draw presents a drawable, and is never held.
    #[test]
    fn work_committed_after_a_scheduling_runs_after_it_on_vulkan() {
        use crate::core::num::ToUsize as _;
        const HALF: u64 = 64 << 20;
        const READ: u64 = 4096;
        fn copy<'a>(
            (from, from_at): (&'a RtObj<RtBuffer>, u64),
            (to, to_at): (&'a RtObj<RtBuffer>, u64),
            size: u64,
        ) -> BlitCmd<'a, RtPlatform> {
            BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(from),
                source_offset: from_at,
                destination_buffer: Some(to),
                destination_offset: to_at,
                size,
            }
        }
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let made = |queue: &RtObj<RtQueue>| {
            let made = queue.command_buffer();
            made.expect("a command buffer")
        };
        let buffer = |length: u64, options: u64| {
            let made = device.new_buffer_of_length(length, options);
            made.expect("a buffer")
        };
        let encode = |made: &RtObj<RtCommandBuffer>, cmds: Vec<BlitCmd<'_, RtPlatform>>| {
            let encoder = made.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            for cmd in cmds {
                assert_eq!(
                    encoder.encode(cmd),
                    crate::core::platform::Encoded::RECORDED
                );
            }
            assert_eq!(
                encoder.encode(BlitCmd::EndEncoding),
                crate::core::platform::Encoded::RECORDED
            );
        };
        let (slow, read, out) = (buffer(2 * HALF, 0x20), buffer(READ, 0), buffer(READ, 0));
        // SAFETY: a Shared buffer's contents are mapped, `READ` bytes long.
        let bytes = |buffer: &RtObj<RtBuffer>| unsafe {
            std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), READ.to_usize()).to_vec()
        };
        // SAFETY: as `bytes`'s; no command buffer uses `read` yet.
        unsafe { std::ptr::write_bytes(read.contents().as_ptr::<u8>(), 0x11, READ.to_usize()) };

        let sink = device.new_command_queue().expect("a queue");
        let reader = made(&sink);
        let mut cmds: Vec<_> = (0..32u64)
            .map(|n| copy((&slow, n % 2 * HALF), (&slow, (n + 1) % 2 * HALF), HALF))
            .collect();
        cmds.push(copy((&read, 0), (&out, 0), READ));
        encode(&reader, cmds);
        let (scheduled, signal) = std::sync::mpsc::channel();
        let note = Box::new(move || scheduled.send(()).expect("the test waits"));
        reader.add_scheduled_handler(note);
        assert_eq!(reader.commit(), Ok(()));
        let patience = std::time::Duration::from_secs(10);
        signal.recv_timeout(patience).expect("the reader scheduled");

        let second = device.new_command_queue().expect("a queue");
        let third = device.new_command_queue().expect("a queue");
        let fills = [(&second, 0, 0xee), (&third, READ / 2, 0xdd)].map(|(queue, at, value)| {
            let fill = made(queue);
            let range = NsRange::new(at, READ / 2);
            encode(
                &fill,
                vec![BlitCmd::FillBuffer {
                    buffer: &read,
                    range,
                    value,
                }],
            );
            assert_eq!(fill.commit(), Ok(()));
            fill
        });
        for each in fills.iter().chain([&reader]) {
            each.wait_until_completed();
            assert_eq!(each.status(), CommandBufferStatus::COMPLETED);
        }
        let half = READ.to_usize() / 2;
        let filled = [vec![0xee; half], vec![0xdd; half]].concat();
        assert_eq!(bytes(&read), filled, "the fills ran");
        let unfilled = vec![0x11; READ.to_usize()];
        assert_eq!(bytes(&out), unfilled, "the copy read before the fills");
    }

    /// A pass in OpenGL's mode is one to rt only on a device that takes it, as rt refuses it on any
    /// other: there the guest's OpenGL draws would all be lost.
    #[test]
    fn a_device_without_opengl_s_depths_gets_no_pass_in_its_mode() {
        assert!(keeps_opengl_s_depths(true, true));
        assert!(!keeps_opengl_s_depths(true, false));
        assert!(!keeps_opengl_s_depths(false, true));
        assert!(!keeps_opengl_s_depths(false, false));
    }
}
