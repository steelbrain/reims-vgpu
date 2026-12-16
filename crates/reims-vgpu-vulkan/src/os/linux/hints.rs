//! The scheduling hints a thread that walks the guest's command buffers gives Linux
//! ([`hint_walk_thread`]): the kernel still places it, on any CPU it may run on; and the short CPU
//! slice the threads on the guest's wake path ask for ([`ask_wake_slice`], "The wake slice"
//! below).
//!
//! A walk thread of the graphics device's lanes walks a command buffer's ops one after another, so
//! wherever the GPU keeps up its speed is the frame rate; it gives itself these hints as it starts
//! (`Threads::give_walk_hints`). Linux offers an unprivileged thread hints about itself, none of
//! which binds it to a CPU:
//! - **A utilization floor** (`sched_setattr`'s `SCHED_FLAG_UTIL_CLAMP_MIN`, kernel docs
//!   "Utilization Clamping"): the thread asks to be treated as needing the CPU's full capacity,
//!   1024, while it runs, the most the floor can ask, as macOS's user-interactive QoS is the most
//!   a QoS asks. The kernel reads it in two places (`kernel/sched/fair.c`, read from source):
//!   - **Placement**, where the kernel runs capacity-aware scheduling, on CPUs of unequal
//!     capacity (`intel_pstate` turns it on for a hybrid processor without SMT, in its active
//!     mode too). A CPU fits the thread only where its capacity, less any thermal or frequency
//!     pressure, reaches the floor (`util_fits_cpu`), so a floor of 1024 fits only the
//!     highest-capacity CPUs, unpressured; every other CPU, the lesser performance cores among
//!     them, is a lesser fit. On a wake the kernel takes the first idle CPU the thread fits, else
//!     the idle CPU of the most capacity, else the CPU it would have taken anyway
//!     (`select_idle_capacity`). While the thread runs on a CPU it does not fit, the load
//!     balancer may move it to a CPU of more capacity with spare time (misfit migration), never
//!     to one of less, and never off a CPU of the most capacity it may use.
//!   - **Clocking**, under the `schedutil` governor: the CPU it runs on is clocked up while it
//!     is runnable. Under `intel_pstate`'s or `amd-pstate`'s own P-state selection (active mode)
//!     the CPU picks its own clock, and this one is lost.
//!
//!   On a hybrid processor with SMT, and on CPUs of one type, every CPU has the same capacity and
//!   placement reads nothing. Neither is a bound: where no CPU it fits is free, it runs where the
//!   kernel puts it.
//! - **What is not given.** A lower nice needs `CAP_SYS_NICE` or `RLIMIT_NICE`, and where the host
//!   sets one (CachyOS's `ananicy-cpp` gives QEMU nice 9) a lower one would undo its policy; so
//!   the thread keeps its policy and nice, and its slice (`sched_runtime`), which only the threads
//!   on the guest's wake path set (below). Affinity is never set: the kernel balances the threads
//!   of every process over every CPU.
//!
//! A thread inherits its creator's floor, so every other thread the library starts on Linux, a
//! queue's worker or a display window's thread, drops it as it starts ([`drop_inherited_hints`]):
//! a walk thread may be the one that restarts an idle queue's worker, and so may the runtime's
//! completion threads, which give themselves the same floor. `SCHED_FLAG_RESET_ON_FORK`
//! would not do it: `sched_setattr` takes the flag only with a policy, and the floor's request
//! keeps the thread's (`SCHED_FLAG_KEEP_POLICY`). The thread asks for the kernel's own default
//! floor (`sched_util_min` -1), which leaves a cgroup's `cpu.uclamp.min` as it applies to every
//! thread; a floor the host set on QEMU's own threads is not kept.
//!
//! Measured, as an unprivileged user, at nice 0 and 9: the kernel takes the floor and reads it
//! back on CachyOS's 7.2.9 and 7.2.8 kernels (i9-13900H; Core Ultra 9 275HX) and Ubuntu's 7.0.0
//! (Ryzen 7 7840HS), all built with `CONFIG_UCLAMP_TASK`, with the user's cgroup's
//! `cpu.uclamp.min` at 0 and `max` at `max` and `kernel.sched_util_clamp_min` at 1024. All three
//! run their CPUs' own P-state selection (`intel_pstate` and `amd-pstate-epp` in active mode).
//! Only the 275HX, a hybrid without SMT, runs capacity-aware scheduling (its `cpu_capacity` 1024,
//! 991 and 747, so its performance cores of 991 are a lesser fit); the i9-13900H, a hybrid with
//! SMT, reads 1024 on every CPU, and there a thread that ran WindowServer's commands one after
//! another spent 43-61% of a Finder drag on the efficiency cores with the floor or without it. A kernel
//! without `CONFIG_UCLAMP_TASK` refuses the call, and the thread runs as it would have. The first
//! hint's outcome is logged once; a dropped floor is not logged.
//!
//! # The wake slice
//!
//! A thread on the guest's wake path, where a late wake is a late frame or a late answer, asks
//! the kernel for the shortest CPU slice it grants a fair task ([`WAKE_SLICE_NS`], 100 us) as it
//! starts ([`ask_wake_slice`]): the device's control, ring 0, queue and refresh threads
//! (`reims_vgpu_graphics::threads::on_start`, which `reims-vgpu` sets), and the
//! threads that run a command buffer's handlers, which post onto the guest's queues and raise its
//! interrupt: rt's submit thread, from the first scheduled handler it runs, and rt's completion
//! thread and the platform's `reims-vgpu.rt-handed-on`, from the first completed handler each
//! runs (`rt_platform::command`'s commit and `hand_on`). QEMU's KVM vCPU
//! threads and its main loop ask the same in QEMU. The UI thread keeps the kernel's slice. The
//! lane, compile, into-pages and decode
//! workers' threads do long work and keep the kernel's slice: a short one would make them preempt
//! and be preempted far more often, and no waiter feels their wakes. The ask sets
//! `SCHED_FLAG_RESET_ON_FORK`, so the kernel starts each thread an asking thread makes at its own
//! slice (measured below): a library's or a driver's thread started from one on the wake path,
//! which no code of ours sees start, keeps the kernel's slice, and a thread of ours that wants the
//! wake slice asks for it itself, as each of those above does. A thread made by one that set the
//! slice without the flag inherits it (measured below), so those threads, every thread the
//! platform starts and the device's other threads (its pool's, its video's landing and encoding,
//! its shared events', its helpers' and its diagnostics') also ask for the kernel's own as they
//! start ([`keep_kernel_slice`]).
//! Two threads of `core` keep what they inherit: the EFI console's present timer and the trace's
//! writer, which start once, early, and wake no guest.
//!
//! EEVDF gives each fair task a virtual deadline its slice from its virtual runtime, and runs the
//! eligible task of the earliest deadline; a task asks for a slice through `sched_setattr`'s
//! `sched_runtime` ("tasks can request specific time slices using the new sched_setattr() system
//! call", Documentation/scheduler/sched-eevdf.rst), which `__setparam_fair` clamps to 0.1 to
//! 100 ms (`kernel/sched/fair.c`, read from source at v7.2 and master). A waking task of a
//! shorter slice than the running one's preempts it at once where it is eligible
//! (`PREEMPT_SHORT`), so a wake waits for no other task's slice; its share of the CPU stays what
//! its weight and its cgroup's give it. On v7.2 a group's entity takes the shortest slice of the
//! tasks queued in it (`enqueue_task_fair`), so the slice reaches past a systemd scope, as a VM's
//! scope beside a terminal's build. The request keeps the thread's policy and nice as it reads
//! them (a lower nice would need privilege), and its utilization floor, and adds
//! `SCHED_FLAG_RESET_ON_FORK`, which an unprivileged thread may set and not clear: the kernel's
//! `sched_fork` then starts each thread it makes at the kernel's own slice, with the flag cleared,
//! and a negative nice at 0 (no thread of ours or QEMU's runs at one).
//!
//! Measured (job `m3-max-101628`, a Ryzen 7 7840HS with 16 threads, CachyOS's 7.3.8 kernel, as an
//! unprivileged user): a fair task that asked none reads back a slice of 1.6 ms; asks of 10 us to
//! 100 us read back 100 us and asks of 100 ms to 1 s 100 ms; a thread may ask for itself, for
//! another thread of its process and for another process of its user, not for another user's
//! (`EPERM`); a thread and a fork made after the ask read the slice back, and so does the thread
//! after a `setpriority` or a `sched_setscheduler` to `SCHED_OTHER`. A sleeper waking every 1 ms
//! for 50 us of work, in a systemd user scope of its own at `CPUWeight=100`, beside a busy loop in
//! another on the same CPU, waited 70 to 75 us on average from its timer to its run, 938 and
//! 939 us at the 99th percentile and up to 1.5 ms, with the kernel's slice; at 100 us 4.9 to 5.1 us
//! on average, 13 us at the 99th percentile and at most 23 us. The busy loop held 94.6% of the CPU
//! beside it either way (94.5% at 100 us). A kernel that ignores the slice reads back its own,
//! and one that refuses the request leaves the thread as it was; either is logged once a class,
//! and nothing else changes.
//!
//! Measured (job `m3-max-101926`, a Ryzen 7 8745H with 16 threads, CachyOS's 7.3.8 kernel, as an
//! unprivileged user): the child of a thread that set a 100 us slice with
//! `SCHED_FLAG_RESET_ON_FORK` reads back the kernel's 1.6 ms, and the child of one that set it
//! without the flag reads back 100 us; a plain std thread started from a thread that asked for
//! the wake slice without the flag read back 100 us, as a walk's `pool-0` did (smoke
//! `m3-max-101899`, the same host).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::core::sync::Mutex;

/// `SCHED_FLAG_KEEP_POLICY`: the thread keeps its policy.
const KEEP_POLICY: u64 = 0x08;
/// `SCHED_FLAG_KEEP_PARAMS`: the thread keeps its nice and its slice.
const KEEP_PARAMS: u64 = 0x10;
/// `SCHED_FLAG_UTIL_CLAMP_MIN`: the request sets the utilization floor.
const UTIL_CLAMP_MIN: u64 = 0x20;
/// The floor asked for: the CPU's full capacity (`SCHED_CAPACITY_SCALE`).
const FULL_CAPACITY: u32 = 1024;
/// A clamp of -1: the kernel's own default for the thread's policy, as a thread that asked for
/// none has.
const KERNEL_DEFAULT: u32 = u32::MAX;

/// `struct sched_attr` as `sched_setattr` takes it, with the utilization clamps
/// (`SCHED_ATTR_SIZE_VER1`, 56 bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct SchedAttr {
    size: u32,
    sched_policy: u32,
    sched_flags: u64,
    sched_nice: i32,
    sched_priority: u32,
    sched_runtime: u64,
    sched_deadline: u64,
    sched_period: u64,
    sched_util_min: u32,
    sched_util_max: u32,
}

/// Gives the calling thread, a walk thread, its scheduling hints (the module docs), keeping its
/// policy, nice and CPUs. The first call logs what the kernel took.
pub(crate) fn hint_walk_thread() {
    let line = match set_util_floor(FULL_CAPACITY) {
        Ok(()) => format!(
            "walk threads ask the scheduler for a utilization floor of {FULL_CAPACITY} of 1024"
        ),
        Err(e) => {
            format!("walk threads give the scheduler no hint: sched_setattr refused it ({e})")
        }
    };
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        log::info!("{line}");
    }
}

/// Gives the calling thread, one the library starts, the kernel's
/// default utilization floor and its own CPU slice in place of those it inherited (the module
/// docs), keeping its policy, nice and CPUs. A kernel that refuses either leaves the thread as it
/// started; one without `CONFIG_UCLAMP_TASK` gave it no floor to inherit.
pub(crate) fn drop_inherited_hints() {
    let _ = set_util_floor(KERNEL_DEFAULT);
    keep_kernel_slice();
}

/// The calling thread, one off the guest's wake path, runs with the kernel's own CPU slice in
/// place of the wake slice it inherited from the thread that started it, where that one set it
/// without `SCHED_FLAG_RESET_ON_FORK`, which [`ask_wake_slice`] adds (the module doc, "The wake
/// slice"), keeping its policy and nice: a
/// lane's, a compile's and a decode worker's thread, and every thread the platform starts
/// ([`drop_inherited_hints`]). A slice the host gave the process otherwise stays, and a kernel
/// that refuses the request leaves the thread as it started.
pub fn keep_kernel_slice() {
    ASKED.with(|asked| asked.set(false));
    if read_slice().is_ok_and(|attr| attr.sched_runtime == WAKE_SLICE_NS) {
        let outcome = set_slice(0, 0);
        log::debug!(
            "thread {} {} drops the wake slice it inherited: {outcome:?} ns",
            thread_id(),
            std::thread::current().name().unwrap_or("unnamed")
        );
    }
}

/// The CPU slice a thread on the guest's wake path asks for ([`ask_wake_slice`]), in nanoseconds:
/// the shortest the kernel grants a fair task (`__setparam_fair` clamps `sched_runtime` to
/// `NSEC_PER_MSEC / 10`).
pub const WAKE_SLICE_NS: u64 = 100_000;

/// `SCHED_FLAG_RESET_ON_FORK`, which an unprivileged thread may not clear.
const RESET_ON_FORK: u64 = 0x01;

/// `struct sched_attr` as every kernel with `sched_setattr` takes it, without the utilization
/// clamps (`SCHED_ATTR_SIZE_VER0`, 48 bytes), so the slice's request leaves the floor as it is.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct SliceAttr {
    size: u32,
    sched_policy: u32,
    sched_flags: u64,
    sched_nice: i32,
    sched_priority: u32,
    sched_runtime: u64,
    sched_deadline: u64,
    sched_period: u64,
}

thread_local! {
    /// Whether the calling thread asked for the wake slice.
    static ASKED: Cell<bool> = const { Cell::new(false) };
}

/// The classes of thread whose first ask was logged ([`ask_wake_slice`]).
static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The calling thread, one on the guest's wake path, asks for the shortest CPU slice the kernel
/// grants ([`WAKE_SLICE_NS`]; the module doc, "The wake slice"), keeping its policy, nice and
/// utilization floor, with `SCHED_FLAG_RESET_ON_FORK`, so each thread it starts begins at the
/// kernel's own slice; a second call on the thread does nothing. The first thread of each class
/// (its name without `reims-vgpu.` and a last part that is a number or an ID, [`thread_class`])
/// logs the slice it reads back, or that the kernel refused the request; nothing else follows
/// from either. Each thread's ask is a debug line with its ID and whole name, which Linux cuts to
/// 15 bytes in the thread's `comm`.
pub fn ask_wake_slice() {
    if ASKED.with(|asked| asked.replace(true)) {
        return;
    }
    let outcome = set_slice(WAKE_SLICE_NS, RESET_ON_FORK);
    let thread = std::thread::current();
    let name = thread.name().unwrap_or("unnamed");
    log::debug!(
        "thread {} {name} asks for the wake slice: {outcome:?} ns",
        thread_id()
    );
    let class = thread_class(name).to_owned();
    {
        let mut logged = LOGGED.lock();
        if logged.contains(&class) {
            return;
        }
        logged.push(class.clone());
    }
    let asked = WAKE_SLICE_NS / 1000;
    match outcome {
        Ok(slice) => log::info!(
            "{class} threads ask the scheduler for a {asked} us CPU slice and run with {} us",
            slice / 1000
        ),
        Err(e) => log::warn!(
            "{class} threads keep the scheduler's CPU slice: sched_setattr refused {asked} us ({e})"
        ),
    }
}

/// The calling thread's ID, as `/proc/<pid>/task` lists it.
fn thread_id() -> i32 {
    // SAFETY: gettid takes nothing and cannot fail.
    unsafe { libc::gettid() }
}

/// A thread's class, for the wake slice's line: its name without `reims-vgpu.`, and without a last
/// `-` part that is a number (`-3`) or an ID (`-0x1a`).
fn thread_class(name: &str) -> &str {
    let name = name.strip_prefix("reims-vgpu.").unwrap_or(name);
    let numbered = |part: &str| {
        let digits = part.strip_prefix("0x").map_or((part, 10), |hex| (hex, 16));
        !digits.0.is_empty() && digits.0.chars().all(|c| c.is_digit(digits.1))
    };
    match name.rsplit_once('-') {
        Some((class, last)) if !class.is_empty() && numbered(last) => class,
        _ => name,
    }
}

/// Asks the slice `ns` for the calling thread, its policy, nice and reset-on-fork flag as the
/// kernel reads them now, with `flags` added: the slice it reads back after.
fn set_slice(ns: u64, flags: u64) -> std::io::Result<u64> {
    let mut request = read_slice()?;
    if ![libc::SCHED_OTHER, libc::SCHED_BATCH, libc::SCHED_IDLE]
        .iter()
        .any(|fair| u32::try_from(*fair).is_ok_and(|fair| fair == request.sched_policy))
    {
        return Err(std::io::Error::other(format!(
            "its policy {} is not a fair one",
            request.sched_policy
        )));
    }
    request.size = u32::try_from(size_of::<SliceAttr>()).unwrap_or(u32::MAX);
    request.sched_flags = (request.sched_flags & RESET_ON_FORK) | flags;
    request.sched_runtime = ns;
    request.sched_deadline = 0;
    request.sched_period = 0;
    // SAFETY: the calling thread's attributes, from a live `sched_attr` of the size it names.
    let rc = unsafe { libc::syscall(libc::SYS_sched_setattr, 0, std::ptr::from_ref(&request), 0) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(read_slice()?.sched_runtime)
}

/// The calling thread's policy, nice, flags and slice, as `sched_getattr` reads them.
fn read_slice() -> std::io::Result<SliceAttr> {
    let mut attr = SliceAttr::default();
    // SAFETY: the calling thread's attributes, into a live `sched_attr` of the size given.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_sched_getattr,
            0,
            std::ptr::from_mut(&mut attr),
            size_of::<SliceAttr>(),
            0,
        )
    };
    if rc == 0 {
        Ok(attr)
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// The calling thread's CPU slice, as `sched_getattr` reads it (0 where it refuses), for the tests
/// of the threads that ask for the wake slice.
#[cfg(test)]
pub(crate) fn own_slice() -> u64 {
    read_slice().map_or(0, |attr| attr.sched_runtime)
}

/// The request that sets the calling thread's utilization floor to `floor`, leaving its policy,
/// nice and slice as they are.
fn util_floor_request(floor: u32) -> SchedAttr {
    SchedAttr {
        size: u32::try_from(size_of::<SchedAttr>()).unwrap_or(u32::MAX),
        sched_flags: KEEP_POLICY | KEEP_PARAMS | UTIL_CLAMP_MIN,
        sched_util_min: floor,
        ..SchedAttr::default()
    }
}

/// Sets the calling thread's utilization floor to `floor` ([`util_floor_request`]).
fn set_util_floor(floor: u32) -> std::io::Result<()> {
    let request = util_floor_request(floor);
    // SAFETY: the calling thread's attributes, from a live `sched_attr` of the size it names.
    let rc = unsafe { libc::syscall(libc::SYS_sched_setattr, 0, std::ptr::from_ref(&request), 0) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use crate::core::platform::os::Threads;

    use super::super::LinuxThreads;
    use super::*;

    const WAIT: Duration = Duration::from_secs(10);

    /// The calling thread's attributes, as `sched_getattr` reads them.
    fn read_back() -> SchedAttr {
        let mut attr = SchedAttr::default();
        // SAFETY: the calling thread's attributes, into a live `sched_attr` of the size given.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_sched_getattr,
                0,
                std::ptr::from_mut(&mut attr),
                size_of::<SchedAttr>(),
                0,
            )
        };
        assert_eq!(rc, 0, "{}", std::io::Error::last_os_error());
        attr
    }

    /// The floor a walk thread reads back: the full capacity, or, on a kernel without
    /// `CONFIG_UCLAMP_TASK` (which has no `sched_util_clamp_min` sysctl), which refuses the hint,
    /// none.
    fn walk_floor() -> u32 {
        if std::path::Path::new("/proc/sys/kernel/sched_util_clamp_min").exists() {
            FULL_CAPACITY
        } else {
            0
        }
    }

    /// The request is the 56-byte `sched_attr` that sets the floor alone
    #[test]
    fn the_request_sets_only_the_floor() {
        assert_eq!(size_of::<SchedAttr>(), 56);
        for floor in [FULL_CAPACITY, KERNEL_DEFAULT] {
            let request = util_floor_request(floor);
            assert_eq!(request.size, 56);
            assert_eq!(
                request.sched_flags,
                KEEP_POLICY | KEEP_PARAMS | UTIL_CLAMP_MIN
            );
            assert_eq!(request.sched_util_min, floor);
        }
    }

    /// A walk thread runs with the floor, its policy, nice and CPUs its creator's
    #[test]
    fn a_walk_thread_keeps_its_policy_nice_and_cpus() {
        let creator = read_back();
        // SAFETY: a zeroed set, filled by the kernel for the calling thread.
        let mut creator_cpus: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: the calling thread's mask, into a set of the size given.
        let rc =
            unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut creator_cpus) };
        assert_eq!(rc, 0);
        let (tx, rx) = mpsc::channel();
        LinuxThreads::new().spawn(
            "reims-vgpu.walk",
            512 * 1024,
            Box::new(move || {
                LinuxThreads::new().give_walk_hints();
                // SAFETY: a zeroed set, filled by the kernel for the calling thread.
                let mut cpus: libc::cpu_set_t = unsafe { std::mem::zeroed() };
                // SAFETY: the calling thread's mask, into a set of the size given.
                let rc =
                    unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut cpus) };
                assert_eq!(rc, 0);
                // SAFETY: two live sets.
                let same = unsafe { libc::CPU_EQUAL(&cpus, &creator_cpus) };
                tx.send((read_back(), same)).unwrap();
            }),
        );
        let (attr, same_cpus) = rx.recv_timeout(WAIT).unwrap();
        assert_eq!(attr.sched_util_min, walk_floor());
        assert_eq!(attr.sched_policy, creator.sched_policy);
        assert_eq!(attr.sched_nice, creator.sched_nice);
        assert_eq!(attr.sched_runtime, creator.sched_runtime);
        assert!(same_cpus);
    }

    /// A thread on the guest's wake path runs with the kernel's shortest slice, its policy and
    /// nice its creator's and its utilization floor as it was, and a second ask changes nothing
    #[test]
    fn a_wake_path_thread_runs_with_the_shortest_slice_and_keeps_its_policy_and_nice() {
        let creator = read_back();
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("reims-vgpu.graphics-queue-0x1a".into())
            .spawn(move || {
                let before = read_back();
                ask_wake_slice();
                let after = read_back();
                ask_wake_slice();
                tx.send((before, after, read_back())).unwrap();
            })
            .unwrap();
        let (before, after, again) = rx.recv_timeout(WAIT).unwrap();
        assert_eq!(after.sched_runtime, WAKE_SLICE_NS);
        assert_eq!(after.sched_policy, creator.sched_policy);
        assert_eq!(after.sched_nice, creator.sched_nice);
        assert_eq!(after.sched_util_min, before.sched_util_min);
        assert_eq!(again.sched_runtime, WAKE_SLICE_NS);
    }

    /// A thread the platform starts from one that asked for the wake slice, and a lane's thread
    /// started from one, run with the kernel's own slice
    #[test]
    fn a_thread_started_from_a_wake_path_thread_runs_with_the_kernels_slice() {
        let kernels = (std::thread::Builder::new().spawn(read_back))
            .unwrap()
            .join()
            .unwrap()
            .sched_runtime;
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("reims-vgpu.graphics-queue-0x2b".into())
            .spawn(move || {
                ask_wake_slice();
                let (platform_tx, lane_tx) = (tx.clone(), tx.clone());
                LinuxThreads::new().spawn(
                    "reims-vgpu.ui",
                    512 * 1024,
                    Box::new(move || platform_tx.send(("platform", read_back())).unwrap()),
                );
                std::thread::Builder::new()
                    .name("reims-vgpu.graphics-lane-0x2b".into())
                    .spawn(move || {
                        keep_kernel_slice();
                        lane_tx.send(("lane", read_back())).unwrap();
                    })
                    .unwrap();
                tx.send(("wake", read_back())).unwrap();
            })
            .unwrap();
        let mut seen: Vec<(&str, SchedAttr)> =
            (0..3).map(|_| rx.recv_timeout(WAIT).unwrap()).collect();
        seen.sort_by_key(|(who, _)| *who);
        let [(_, lane), (_, platform), (_, wake)] = seen[..] else {
            unreachable!()
        };
        assert_eq!(wake.sched_runtime, WAKE_SLICE_NS);
        assert_eq!(lane.sched_runtime, kernels);
        assert_eq!(platform.sched_runtime, kernels);
    }

    /// The kernel's base slice: the slice a thread the test's thread starts reads back.
    fn kernels_slice() -> u64 {
        (std::thread::Builder::new().spawn(read_back))
            .unwrap()
            .join()
            .unwrap()
            .sched_runtime
    }

    /// The kernel starts a thread made by one that asked for a slice with
    /// `SCHED_FLAG_RESET_ON_FORK` at the kernel's own slice, and one made by a thread that asked
    /// without the flag at its creator's: the kernel's `sched_fork`, which the wake slice relies
    /// on for the threads a third party starts from a thread on the guest's wake path. Measured
    /// on CachyOS's 7.3.8 (`m3-max-101926`); on the 7.2 floor it is read from `sched_fork`'s
    /// reset-on-fork block, not measured
    #[test]
    fn the_kernel_starts_the_child_of_a_reset_on_fork_thread_at_its_own_slice() {
        let kernels = kernels_slice();
        let child_of = |flags: u64| {
            (std::thread::Builder::new().spawn(move || {
                let mut request = read_slice().unwrap();
                request.size = u32::try_from(size_of::<SliceAttr>()).unwrap();
                request.sched_flags = flags;
                request.sched_runtime = WAKE_SLICE_NS;
                request.sched_deadline = 0;
                request.sched_period = 0;
                // SAFETY: the calling thread's attributes, from a live `sched_attr` of the size it
                // names.
                let rc = unsafe {
                    libc::syscall(libc::SYS_sched_setattr, 0, std::ptr::from_ref(&request), 0)
                };
                assert_eq!(rc, 0, "{}", std::io::Error::last_os_error());
                let child = (std::thread::Builder::new().spawn(read_back)).unwrap();
                (
                    read_back().sched_runtime,
                    child.join().unwrap().sched_runtime,
                )
            }))
            .unwrap()
            .join()
            .unwrap()
        };
        assert_eq!(child_of(RESET_ON_FORK), (WAKE_SLICE_NS, kernels));
        assert_eq!(child_of(0), (WAKE_SLICE_NS, WAKE_SLICE_NS));
    }

    /// A thread a third party starts from one that asked for the wake slice, which neither the
    /// platform's start nor a lane's `keep_kernel_slice` sees, runs with the kernel's own slice
    #[test]
    fn a_third_partys_thread_started_from_a_wake_path_thread_runs_with_the_kernels_slice() {
        let kernels = kernels_slice();
        let (wake, third) = (std::thread::Builder::new())
            .name("reims-vgpu.graphics-queue-0x3c".into())
            .spawn(|| {
                ask_wake_slice();
                let third = (std::thread::Builder::new().name("pool-0".into()))
                    .spawn(read_back)
                    .unwrap();
                (read_back(), third.join().unwrap())
            })
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(wake.sched_runtime, WAKE_SLICE_NS);
        assert_eq!(third.sched_runtime, kernels);
    }

    /// A slice other than the wake slice, as a host's policy may give the process, stays on a
    /// thread off the guest's wake path
    #[test]
    fn a_slice_the_host_gave_stays_on_a_thread_off_the_wake_path() {
        let host = 3 * WAKE_SLICE_NS;
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .spawn(move || {
                let given = set_slice(host, 0).unwrap();
                keep_kernel_slice();
                tx.send((given, read_back())).unwrap();
            })
            .unwrap();
        let (given, kept) = rx.recv_timeout(WAIT).unwrap();
        assert_eq!(given, host);
        assert_eq!(kept.sched_runtime, host);
    }

    /// A thread's class for the wake slice's line is its name without `reims-vgpu.` and without
    /// a last part that is a number or an ID
    #[test]
    fn a_class_is_the_name_without_its_number_or_id() {
        for (name, class) in [
            ("reims-vgpu.graphics-queue-0x1a", "graphics-queue"),
            ("reims-vgpu.graphics-ring0-2", "graphics-ring0"),
            ("reims-vgpu.graphics-refresh", "graphics-refresh"),
            ("reims-vgpu.graphics-refresh-1", "graphics-refresh"),
            ("reims-vgpu.ui", "ui"),
            ("reims-vgpu.rt-handed-on", "rt-handed-on"),
            ("m2v-complete", "m2v-complete"),
        ] {
            assert_eq!(thread_class(name), class, "{name}");
        }
    }

    /// A queue's worker and a named thread, each started from a walk thread, run with the
    /// kernel's default floor and their creator's policy and nice, while the walk thread keeps
    /// its floor
    #[test]
    fn a_thread_started_from_a_walk_thread_drops_its_floor() {
        let (tx, rx) = mpsc::channel();
        LinuxThreads::new().spawn(
            "reims-vgpu.walk",
            512 * 1024,
            Box::new(move || {
                LinuxThreads::new().give_walk_hints();
                let walk = read_back();
                let (worker_tx, plain_tx) = (tx.clone(), tx.clone());
                LinuxThreads::new().spawn_worker(
                    "reims-vgpu.worker",
                    Box::new(move || worker_tx.send(("worker", read_back())).unwrap()),
                );
                LinuxThreads::new().spawn(
                    "reims-vgpu.ui",
                    512 * 1024,
                    Box::new(move || plain_tx.send(("plain", read_back())).unwrap()),
                );
                tx.send(("walk", walk)).unwrap();
            }),
        );
        let mut seen: Vec<(&str, SchedAttr)> =
            (0..3).map(|_| rx.recv_timeout(WAIT).unwrap()).collect();
        seen.sort_by_key(|(who, _)| *who);
        let [(_, plain), (_, walk), (_, worker)] = seen[..] else {
            unreachable!()
        };
        assert_eq!(walk.sched_util_min, walk_floor());
        for attr in [plain, worker] {
            assert_eq!(attr.sched_util_min, 0);
            assert_eq!(attr.sched_policy, walk.sched_policy);
            assert_eq!(attr.sched_nice, walk.sched_nice);
        }
    }
}
