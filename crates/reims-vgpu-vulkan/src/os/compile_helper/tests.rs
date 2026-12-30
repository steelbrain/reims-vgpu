//! A helper's start, caps, seats and end, with this test binary as the helper: each test runs
//! itself again with [`STAND_IN`] naming what the stand-in does ([`stand_in`]). No GPU.

use std::ffi::OsString;
use std::fs::{File, TryLockError};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use super::{
    Awake, Beside, Footprints, GAP_MOST, GUEST_RAM, Helper, HelperEnd, HelperRun, LINES, Limits,
    MEMORY_MOST, POLL, Place, SERVED_NONE, Seats, TIME_MOST, Tried, admits, end_with_parent,
    guess_cap, guesses_most, hold_guest_ram, host, room_of, seat_cap, try_seat,
};
use crate::core::platform::os::{Clock, MonoTime};
use crate::core::platform::stage::{Ask, Asked};
use crate::os::OsClock;

/// The variable that makes this test binary a stand-in helper, and names what it does.
const STAND_IN: &str = "RVG_COMPILE_HELPER_STAND_IN";

/// The caps of the tests whose helper stays well inside them.
const ROOMY: Limits = Limits {
    memory: 1 << 30,
    time: Duration::from_secs(60),
};

/// How long a stand-in sleeps: past every test's wait, so a helper that ends in a test was ended.
const STAND_IN_SLEEP: Duration = Duration::from_secs(60);

/// The test `test`'s full name, as the harness takes it.
fn full_name(test: &str) -> String {
    format!("os::compile_helper::tests::{test}")
}

/// Where this process is a stand-in, does what [`STAND_IN`] names, and never returns; otherwise
/// returns at once. A stand-in arms its end with its parent first, as the helper's main does.
/// - `echo`: writes back what its stdin carries, then exits with 7.
/// - `grow`: dirties 32 MiB more every 10 ms, up to 2 GiB, then sleeps.
/// - `hold`: dirties 256 MiB, then sleeps.
/// - `sleep`: sleeps.
/// - `parent`: starts a `sleep` stand-in of `test`, prints `helper-pid <pid>`, and exits at once,
///   dropping nothing.
/// - `core` (Linux and macOS): raises its soft core-file limit to its hard one, sets the limit to
///   none as the helper's main does, then prints `core-limit <soft> <hard> of <inherited hard>`,
///   the limit read back.
fn stand_in(test: &str) {
    let Some(mode) = std::env::var_os(STAND_IN) else {
        return;
    };
    if mode != "parent" {
        end_with_parent().unwrap();
    }
    let mode = mode.to_string_lossy();
    match &*mode {
        "echo" => {
            let mut request = Vec::new();
            io::stdin().read_to_end(&mut request).unwrap();
            let mut stdout = io::stdout();
            stdout.write_all(&request).unwrap();
            stdout.flush().unwrap();
            std::process::exit(7);
        }
        "grow" => {
            let mut held = Vec::new();
            for _ in 0..64 {
                let mut chunk = vec![0_u8; 32 << 20];
                for page in chunk.chunks_mut(4096) {
                    page[0] = 1;
                }
                held.push(chunk);
                std::thread::sleep(Duration::from_millis(10));
            }
            std::thread::sleep(STAND_IN_SLEEP);
            drop(held);
        }
        "hold" => {
            let mut held = vec![0_u8; 256 << 20];
            for page in held.chunks_mut(4096) {
                page[0] = 1;
            }
            std::thread::sleep(STAND_IN_SLEEP);
            drop(held);
        }
        "fill" => {
            let mut held = vec![0_u8; 1280 << 20];
            for page in held.chunks_mut(4096) {
                page[0] = 1;
            }
            std::thread::sleep(STAND_IN_SLEEP);
            drop(held);
        }
        "sleep" => std::thread::sleep(STAND_IN_SLEEP),
        "parent" => {
            let seats = one_seat("parent");
            let helper = Helper::start(
                run_of(test, "sleep", ROOMY, &seats),
                drain,
                |_| {},
                |_, _, _| {},
            )
            .unwrap();
            let pid = pid_of(&helper);
            let mut stdout = io::stdout();
            writeln!(stdout, "helper-pid {pid}").unwrap();
            stdout.flush().unwrap();
            std::process::exit(0);
        }
        #[cfg(unix)]
        "core" => {
            let core_limit = || {
                let mut limit = libc::rlimit {
                    rlim_cur: 1,
                    rlim_max: 1,
                };
                // SAFETY: getrlimit writes the one rlimit it is given.
                assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_CORE, &mut limit) }, 0);
                limit
            };
            // The soft limit at the hard one, which needs no privilege, so a hard limit past 0
            // leaves the call two limits to lower.
            let inherited = core_limit();
            let raised = libc::rlimit {
                rlim_cur: inherited.rlim_max,
                rlim_max: inherited.rlim_max,
            };
            // SAFETY: setrlimit reads the one rlimit it is given.
            assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_CORE, &raised) }, 0);
            super::no_core_files().unwrap();
            let limit = core_limit();
            let mut stdout = io::stdout();
            let (soft, hard) = (limit.rlim_cur, limit.rlim_max);
            writeln!(stdout, "core-limit {soft} {hard} of {}", inherited.rlim_max).unwrap();
            stdout.flush().unwrap();
        }
        other => panic!("no stand-in mode {other}"),
    }
    std::process::exit(0);
}

/// A run of this test binary as a stand-in of `test` in `mode`, on `seats`.
fn run_of(test: &str, mode: &str, limits: Limits, seats: &Seats) -> HelperRun {
    HelperRun {
        program: std::env::current_exe().unwrap(),
        args: [
            "--exact",
            full_name(test).as_str(),
            "--nocapture",
            "--test-threads=1",
        ]
        .map(OsString::from)
        .to_vec(),
        envs: vec![(OsString::from(STAND_IN), OsString::from(mode))],
        limits,
        seats: seats.clone(),
        label: format!("test {test}"),
        ask: Ask::of_a_call(),
    }
}

/// `count` seats of this test process's own, named `tag`, beside a room that `room` says.
fn seats_of(
    tag: &str,
    count: usize,
    room: impl Fn() -> Option<u64> + Send + Sync + 'static,
) -> Seats {
    Seats {
        guard: guard_of(std::process::id(), tag),
        count,
        room: Arc::new(room),
    }
}

/// One seat of this test process's own, named `tag`, beside no room said.
fn one_seat(tag: &str) -> Seats {
    seats_of(tag, 1, || None)
}

/// The seats' guard named `tag` of the test process `pid`.
fn guard_of(pid: u32, tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("rvg-compile-helper-{pid}-{tag}.lock"))
}

/// A talk that says nothing and reads the stand-in's stdout to its end, which the harness writes
/// its own lines to: a pipe closed early would fail them.
fn drain(stdin: ChildStdin, mut stdout: ChildStdout) -> u64 {
    drop(stdin);
    io::copy(&mut stdout, &mut io::sink()).unwrap_or(0)
}

/// The helper's process's id, once it has started.
fn pid_of(helper: &Helper) -> u32 {
    let clock = OsClock::new();
    let start = clock.now_mono();
    loop {
        if let Some(pid) = helper.pid() {
            return pid;
        }
        let waited = clock.now_mono().saturating_duration_since(start);
        assert!(waited < Duration::from_secs(30), "the helper started");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A process's exit code, where it ran to its end.
fn code(end: &HelperEnd) -> Option<i32> {
    match end {
        HelperEnd::Ended(status) => status.code(),
        _ => None,
    }
}

/// The talk has the helper's stdin and stdout, and the end and the talk's result reach `on_end`
/// once the process has ended with its own code.
#[test]
fn a_helper_talks_over_its_pipes_and_ends_with_its_code() {
    let test = "a_helper_talks_over_its_pipes_and_ends_with_its_code";
    stand_in(test);
    let seats = one_seat("talk");
    // Past a pipe's buffer, so the talk's write waits for the helper's reads.
    let request: Vec<u8> = (0_u32..1 << 20)
        .map(|i| i.to_le_bytes()[0] ^ i.to_le_bytes()[1])
        .collect();
    let sent = request.clone();
    let (ends, ended) = mpsc::channel();
    let helper = Helper::start(
        run_of(test, "echo", ROOMY, &seats),
        move |mut stdin, mut stdout| {
            stdin.write_all(&sent).unwrap();
            drop(stdin);
            let mut back = Vec::new();
            stdout.read_to_end(&mut back).unwrap();
            back
        },
        |_| {},
        move |end, _, said| ends.send((end.clone(), said)).unwrap(),
    )
    .unwrap();
    let end = helper.wait();
    assert_eq!(code(&end), Some(7), "{end:?}");
    let (seen, said) = ended.recv_timeout(Duration::from_secs(30)).unwrap();
    assert_eq!(seen, end);
    // The harness's own lines come first.
    assert!(said.unwrap().ends_with(&request));
    seats.remove_files();
}

/// A helper whose footprint passes its cap at the ceiling, with no room said, is killed over
/// memory, and the end says the footprint read that crossed it, which is the peak of the
/// footprints its reads saw.
#[test]
fn a_helper_past_its_memory_cap_is_killed_over_memory() {
    let test = "a_helper_past_its_memory_cap_is_killed_over_memory";
    stand_in(test);
    let seats = one_seat("memory");
    let limits = Limits {
        memory: 256 << 20,
        time: Duration::from_secs(60),
    };
    let (ends, ended) = mpsc::channel();
    let on_end = move |_: &HelperEnd, seen, _| ends.send(seen).unwrap();
    let helper =
        Helper::start(run_of(test, "grow", limits, &seats), drain, |_| {}, on_end).unwrap();
    let pid = pid_of(&helper);
    let seen: Footprints = ended.recv_timeout(Duration::from_secs(30)).unwrap();
    match helper.wait() {
        HelperEnd::OverMemory { bytes } => {
            assert!(bytes > limits.memory, "{bytes}");
            assert_eq!(seen.cap, limits.memory, "{seen:?}");
            assert_eq!(seen.peak, bytes, "{seen:?}");
            assert!(seen.reads > 1 && seen.most_growth > 0, "{seen:?}");
            eprintln!(
                "killed at {} MiB, the cap {} MiB, the most growth in a poll {} MiB",
                bytes >> 20,
                limits.memory >> 20,
                seen.most_growth >> 20
            );
        }
        end => panic!("{end:?}"),
    }
    assert!(!host::alive(pid));
    seats.remove_files();
}

/// A helper alone is capped by the room read at its seat where that is below the ceiling, and
/// killed past it over the room, not over memory; with the room above the ceiling, the ceiling
/// holds it, and its kill is over memory.
#[test]
fn a_helper_alone_is_capped_by_the_room_at_its_seat() {
    let test = "a_helper_alone_is_capped_by_the_room_at_its_seat";
    stand_in(test);
    // The stand-in grows to 2 GiB, past the room's cap and short of the ceiling.
    let limits = Limits {
        memory: 4 << 30,
        time: Duration::from_secs(60),
    };
    let room = 256 << 20;
    let seats = seats_of("roomcap", 1, move || Some(room));
    let (ends, ended) = mpsc::channel();
    let on_end = move |_: &HelperEnd, seen, _| ends.send(seen).unwrap();
    let helper =
        Helper::start(run_of(test, "grow", limits, &seats), drain, |_| {}, on_end).unwrap();
    let pid = pid_of(&helper);
    let seen: Footprints = ended.recv_timeout(Duration::from_secs(30)).unwrap();
    match helper.wait() {
        HelperEnd::OverRoom { bytes, cap } => {
            assert_eq!(cap, room);
            assert!(bytes > cap && bytes < limits.memory, "{bytes}");
            assert_eq!((seen.cap, seen.peak), (cap, bytes), "{seen:?}");
        }
        end => panic!("{end:?}"),
    }
    assert!(!host::alive(pid));
    seats.remove_files();
    let small = Limits {
        memory: 256 << 20,
        time: Duration::from_secs(60),
    };
    let roomy = seats_of("roomcap-ceiling", 2, || Some(1 << 40));
    let helper = Helper::start(
        run_of(test, "grow", small, &roomy),
        drain,
        |_| {},
        |_, _, _| {},
    )
    .unwrap();
    let end = helper.wait();
    assert!(
        matches!(end, HelperEnd::OverMemory { bytes } if bytes > small.memory),
        "{end:?}"
    );
    roomy.remove_files();
}

/// A helper alone on a host whose room reads nothing runs at a cap of nothing: it passes its cap
/// at its first read, and is killed over the room.
#[test]
fn a_helper_alone_with_no_room_is_killed_over_the_room_at_once() {
    let test = "a_helper_alone_with_no_room_is_killed_over_the_room_at_once";
    stand_in(test);
    let seats = seats_of("noroom", 1, || Some(0));
    let clock = OsClock::new();
    let start = clock.now_mono();
    let helper = Helper::start(
        run_of(test, "sleep", ROOMY, &seats),
        drain,
        |_| {},
        |_, _, _| {},
    )
    .unwrap();
    let end = helper.wait();
    assert!(
        matches!(end, HelperEnd::OverRoom { bytes, cap: 0 } if bytes > 0),
        "{end:?}"
    );
    let took = clock.now_mono().saturating_duration_since(start);
    assert!(took < Duration::from_secs(20), "{took:?}");
    seats.remove_files();
}

/// A helper still running at its time cap is killed there.
#[test]
fn a_helper_past_its_time_cap_is_killed_over_time() {
    let test = "a_helper_past_its_time_cap_is_killed_over_time";
    stand_in(test);
    let seats = one_seat("time");
    let limits = Limits {
        memory: ROOMY.memory,
        time: Duration::from_secs(1),
    };
    let clock = OsClock::new();
    let start = clock.now_mono();
    let helper = Helper::start(
        run_of(test, "sleep", limits, &seats),
        drain,
        |_| {},
        |_, _, _| {},
    )
    .unwrap();
    let pid = pid_of(&helper);
    assert_eq!(helper.wait(), HelperEnd::OverTime);
    let took = clock.now_mono().saturating_duration_since(start);
    assert!(took >= limits.time, "{took:?}");
    assert!(took < Duration::from_secs(20), "{took:?}");
    assert!(!host::alive(pid));
    seats.remove_files();
}

/// A host's sleep between two polls does not run a helper's time out: an hour's gap counts as
/// [`GAP_MOST`], while polls on an awake host, on time or late, count whole and reach the cap.
#[test]
fn a_host_s_sleep_is_not_the_helper_s_time() {
    let mut now = MonoTime::from_nanos(7);
    let mut awake = Awake::since(now);
    let mut after = |gap: Duration| {
        now = now.saturating_add(gap);
        awake.read(now)
    };
    assert_eq!(after(POLL), POLL);
    assert_eq!(after(Duration::from_secs(3600)), POLL + GAP_MOST);
    let late = Duration::from_millis(900);
    assert_eq!(after(late), POLL + GAP_MOST + late);
    let polls = TIME_MOST.as_nanos() / POLL.as_nanos();
    let ran = (0..polls).fold(Duration::ZERO, |_, _| after(POLL));
    assert_eq!(ran, TIME_MOST + POLL + GAP_MOST + late);
}

/// A cancel kills the helper at once, and its process is gone when the end is known.
#[test]
fn a_cancelled_helper_is_killed_at_once() {
    let test = "a_cancelled_helper_is_killed_at_once";
    stand_in(test);
    let seats = one_seat("cancel");
    let helper = Helper::start(
        run_of(test, "sleep", ROOMY, &seats),
        drain,
        |_| {},
        |_, _, _| {},
    )
    .unwrap();
    let pid = pid_of(&helper);
    assert!(host::alive(pid));
    let clock = OsClock::new();
    let start = clock.now_mono();
    helper.cancel();
    assert_eq!(helper.wait(), HelperEnd::Cancelled);
    let took = clock.now_mono().saturating_duration_since(start);
    assert!(took < Duration::from_secs(5), "{took:?}");
    assert!(!host::alive(pid));
    seats.remove_files();
}

/// Where the OS says no room, helpers run one at a time, free seats or not: the second starts only
/// once the first has ended.
#[test]
fn with_no_room_said_helpers_run_one_at_a_time() {
    let test = "with_no_room_said_helpers_run_one_at_a_time";
    stand_in(test);
    let seats = seats_of("turns", 3, || None);
    let first = Helper::start(
        run_of(test, "sleep", ROOMY, &seats),
        drain,
        |_| {},
        |_, _, _| {},
    )
    .unwrap();
    pid_of(&first);
    let second = Helper::start(
        run_of(test, "sleep", ROOMY, &seats),
        drain,
        |_| {},
        |_, _, _| {},
    )
    .unwrap();
    std::thread::sleep(Duration::from_secs(1));
    assert_eq!(second.pid(), None, "the second started beside the first");
    first.cancel();
    assert_eq!(first.wait(), HelperEnd::Cancelled);
    pid_of(&second);
    second.cancel();
    assert_eq!(second.wait(), HelperEnd::Cancelled);
    seats.remove_files();
}

/// A helper cancelled while it waits for a seat never starts.
#[test]
fn a_helper_cancelled_while_it_waits_for_a_seat_never_starts() {
    let test = "a_helper_cancelled_while_it_waits_for_a_seat_never_starts";
    stand_in(test);
    let seats = one_seat("waiting");
    let first = Helper::start(
        run_of(test, "sleep", ROOMY, &seats),
        drain,
        |_| {},
        |_, _, _| {},
    )
    .unwrap();
    pid_of(&first);
    let (ends, ended) = mpsc::channel();
    let second = Helper::start(
        run_of(test, "sleep", ROOMY, &seats),
        drain,
        |_| {},
        move |end, seen, said| ends.send((end.clone(), seen, said)).unwrap(),
    )
    .unwrap();
    std::thread::sleep(Duration::from_millis(300));
    second.cancel();
    assert_eq!(second.wait(), HelperEnd::Cancelled);
    assert_eq!(second.pid(), None);
    let ends = ended.recv_timeout(Duration::from_secs(30)).unwrap();
    assert_eq!(ends, (HelperEnd::Cancelled, Footprints::default(), None));
    first.cancel();
    assert_eq!(first.wait(), HelperEnd::Cancelled);
    seats.remove_files();
}

/// With room for every cap, as many helpers run side by side as there are seats, and the next
/// waits for a seat.
#[test]
fn with_room_for_their_caps_helpers_run_side_by_side_on_every_seat() {
    let test = "with_room_for_their_caps_helpers_run_side_by_side_on_every_seat";
    stand_in(test);
    let seats = seats_of("side", 3, || Some(1 << 40));
    let start = || {
        Helper::start(
            run_of(test, "sleep", ROOMY, &seats),
            drain,
            |_| {},
            |_, _, _| {},
        )
        .unwrap()
    };
    let first = start();
    let others = [start(), start()];
    pid_of(&first);
    others.iter().for_each(|helper| _ = pid_of(helper));
    let fourth = start();
    std::thread::sleep(Duration::from_secs(1));
    assert_eq!(fourth.pid(), None, "a fourth started on three seats");
    first.cancel();
    assert_eq!(first.wait(), HelperEnd::Cancelled);
    pid_of(&fourth);
    for helper in others.iter().chain([&fourth]) {
        helper.cancel();
        assert_eq!(helper.wait(), HelperEnd::Cancelled);
    }
    seats.remove_files();
}

/// Beside running helpers, a helper takes a free seat only where all their caps and its own fit in
/// the room: with room for two caps and a half, two run, and the third waits for one to end.
#[test]
fn helpers_run_side_by_side_only_as_their_caps_fit_the_room() {
    let test = "helpers_run_side_by_side_only_as_their_caps_fit_the_room";
    stand_in(test);
    // The stand-ins hold a few MiB each, far from half a cap.
    let seats = seats_of("room", 3, || Some(ROOMY.memory * 5 / 2));
    let start = || {
        Helper::start(
            run_of(test, "sleep", ROOMY, &seats),
            drain,
            |_| {},
            |_, _, _| {},
        )
        .unwrap()
    };
    let first = start();
    let second = start();
    pid_of(&first);
    pid_of(&second);
    let third = start();
    std::thread::sleep(Duration::from_secs(2));
    assert_eq!(third.pid(), None, "a third started past the room");
    first.cancel();
    assert_eq!(first.wait(), HelperEnd::Cancelled);
    pid_of(&third);
    for helper in [&second, &third] {
        helper.cancel();
        assert_eq!(helper.wait(), HelperEnd::Cancelled);
    }
    seats.remove_files();
}

/// A process's helpers take seats in the order they were started: of two that wait, the one
/// started first runs first.
#[test]
fn helpers_take_seats_in_the_order_they_were_started() {
    let test = "helpers_take_seats_in_the_order_they_were_started";
    stand_in(test);
    let seats = one_seat("order");
    let start = || {
        Helper::start(
            run_of(test, "sleep", ROOMY, &seats),
            drain,
            |_| {},
            |_, _, _| {},
        )
        .unwrap()
    };
    let first = start();
    pid_of(&first);
    let second = start();
    let third = start();
    std::thread::sleep(Duration::from_millis(300));
    first.cancel();
    assert_eq!(first.wait(), HelperEnd::Cancelled);
    pid_of(&second);
    std::thread::sleep(Duration::from_secs(1));
    assert_eq!(
        third.pid(),
        None,
        "the third took the seat before the second"
    );
    second.cancel();
    assert_eq!(second.wait(), HelperEnd::Cancelled);
    pid_of(&third);
    third.cancel();
    assert_eq!(third.wait(), HelperEnd::Cancelled);
    seats.remove_files();
}

/// A helper takes a seat beside others only where the caps of all, its own among them, fit in the
/// room and what this process's running helpers hold now, which the room no longer counts; with
/// no room said, never beside another.
#[test]
fn a_helper_takes_a_seat_beside_others_only_where_all_their_caps_fit() {
    const GIB: u64 = 1 << 30;
    let cap = 8 * GIB;
    assert!(!admits(1, cap, None, 4 * GIB));
    assert!(admits(1, cap, Some(16 * GIB), 0));
    assert!(!admits(1, cap, Some(16 * GIB - 1), 0));
    assert!(admits(1, cap, Some(12 * GIB), 4 * GIB));
    assert!(!admits(2, cap, Some(20 * GIB), 3 * GIB));
    assert!(admits(2, cap, Some(21 * GIB), 3 * GIB));
    assert!(super::room_of_host().is_some(), "the host says no room");
}

/// Alone, a helper always takes a seat, at a cap no larger than the room read at its seat: the
/// smaller of the ceiling and the room, however little the room is; at the ceiling where no room
/// is said, and beside others.
#[test]
fn a_helper_alone_always_runs_at_a_cap_no_larger_than_the_room() {
    const GIB: u64 = 1 << 30;
    let ceiling = 8 * GIB;
    assert!(admits(0, ceiling, None, 0));
    assert!(admits(0, ceiling, Some(0), 0));
    let alone = |room| Beside {
        held: 0,
        room,
        ours: 0,
    };
    assert_eq!(seat_cap(ceiling, alone(Some(16 * GIB))), ceiling);
    assert_eq!(seat_cap(ceiling, alone(Some(ceiling))), ceiling);
    assert_eq!(seat_cap(ceiling, alone(Some(5 * GIB))), 5 * GIB);
    assert_eq!(seat_cap(ceiling, alone(Some(GIB / 2))), GIB / 2);
    assert_eq!(seat_cap(ceiling, alone(Some(1))), 1);
    assert_eq!(seat_cap(ceiling, alone(Some(0))), 0);
    assert_eq!(seat_cap(GIB / 2, alone(Some(GIB))), GIB / 2);
    assert_eq!(seat_cap(ceiling, alone(None)), ceiling);
    let beside = Beside {
        held: 1,
        room: Some(20 * GIB),
        ours: GIB,
    };
    assert_eq!(seat_cap(ceiling, beside), ceiling);
}

/// A file that takes no lock, as one of an NFS home without its lock service.
#[cfg(target_os = "linux")]
fn no_lock() -> File {
    use std::os::unix::fs::OpenOptionsExt as _;
    let mut path_alone = File::options();
    path_alone.read(true).custom_flags(libc::O_PATH);
    path_alone.open(std::env::temp_dir()).unwrap()
}

/// A file that takes no lock: a pipe, which Linux alone locks.
#[cfg(not(target_os = "linux"))]
fn no_lock() -> File {
    #[cfg(unix)]
    use std::os::fd::OwnedFd as Owned;
    #[cfg(windows)]
    use std::os::windows::io::OwnedHandle as Owned;
    let (read, _) = io::pipe().unwrap();
    File::from(Owned::from(read))
}

/// Where the seats' file system takes no lock, on the guard or on a seat, a process's helpers still
/// run, one at a time, each capped as a helper alone.
#[test]
fn seats_that_take_no_lock_run_one_helper_of_a_process_at_a_time() {
    const ROOM: u64 = 2 << 30;
    let seats = seats_of("no-lock", 1, || Some(ROOM));
    let guard = guard_of(std::process::id(), "no-lock-guard");
    let locks = || File::create(&guard).unwrap();
    for (guard, seat) in [(no_lock(), no_lock()), (locks(), no_lock())] {
        assert!(matches!(seat.try_lock(), Err(TryLockError::Error(_))));
        let files = [seat];
        let try_for = |place: &Place| try_seat(&seats, 3 << 30, place, &guard, &files, true);
        let first = Place::join(&seats.guard, Ask::of_a_call());
        let second = Place::join(&seats.guard, Ask::of_a_call());
        match try_for(&first) {
            Tried::Seated(0, beside) => assert_eq!(seat_cap(3 << 30, beside), ROOM),
            tried => panic!("{tried:?}"),
        }
        assert!(second.first());
        assert!(matches!(try_for(&second), Tried::Full));
        drop(first);
        assert!(matches!(try_for(&second), Tried::Seated(0, _)));
    }
    std::fs::remove_file(guard).unwrap();
}

/// The guest's RAM is named to the room while its hold lives, and no longer once it drops.
#[test]
fn the_guests_ram_is_named_to_the_room_while_its_hold_lives() {
    let named = |held: &[(u64, u64)]| GUEST_RAM.lock().iter().any(|(_, ranges)| ranges == held);
    let ranges = vec![(0x1000_0000, 1 << 20), (0x2000_0000, 2 << 20)];
    let hold = hold_guest_ram(ranges.clone());
    assert!(named(&ranges));
    drop(hold);
    assert!(!named(&ranges));
}

/// The guest's pages it has not touched are not resident, so the room leaves them to it; those
/// it has touched are.
#[cfg(unix)]
#[test]
fn the_guests_untouched_pages_are_unresident() {
    const LEN: usize = 64 << 20;
    // SAFETY: a new anonymous private mapping of LEN bytes, unmapped below.
    let at = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            LEN,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    assert_ne!(at, libc::MAP_FAILED);
    let len = u64::try_from(LEN).unwrap();
    let range = [(u64::try_from(at.addr()).unwrap(), len)];
    assert_eq!(host::unresident(&range), len);
    // SAFETY: the first half lies in the mapping, which nothing else holds.
    unsafe { std::ptr::write_bytes(at.cast::<u8>(), 1, LEN / 2) };
    // A transparent huge page can take up to 2 MiB more past the touched half.
    let left = host::unresident(&range);
    assert!((len / 2 - (2 << 20)..=len / 2).contains(&left), "{left}");
    // SAFETY: the mapping made above, which nothing refers to past here.
    assert_eq!(unsafe { libc::munmap(at, LEN) }, 0);
}

/// On Windows too: of a section's view the pages it has not touched are not resident, and those
/// it has touched are.
#[cfg(windows)]
#[test]
fn the_guests_untouched_pages_are_unresident_on_windows() {
    use crate::core::num::ToU64 as _;
    use crate::core::platform::os::vm::{HostVm as _, KernReturn};
    const LEN: u64 = 64 << 20;
    let vm = crate::os::OsVm::new();
    let at = vm.allocate_anywhere(LEN).expect("a section's view");
    let range = [(at.addr().to_u64(), LEN)];
    assert_eq!(host::unresident(&range), LEN);
    // SAFETY: the first half lies in the view, which nothing else holds.
    unsafe { std::ptr::write_bytes(at.as_ptr::<u8>(), 1, usize::try_from(LEN / 2).unwrap()) };
    // Windows may bring in a few pages past the touched half.
    let left = host::unresident(&range);
    assert!((LEN / 2 - (2 << 20)..=LEN / 2).contains(&left), "{left}");
    assert_eq!(vm.deallocate(at, LEN), KernReturn::SUCCESS);
}

/// What is brought in before an import is resident, and holds what it held. Windows may take a page
/// back at once.
#[cfg(windows)]
#[test]
fn pages_brought_in_are_resident() {
    use crate::core::num::ToU64 as _;
    use crate::core::platform::os::vm::{HostVm as _, KernReturn};
    const LEN: u64 = 16 << 20;
    let vm = crate::os::OsVm::new();
    let at = vm.allocate_anywhere(LEN).expect("a section's view");
    let range = [(at.addr().to_u64(), LEN)];
    assert_eq!(host::unresident(&range), LEN);
    let first = std::ptr::NonNull::new(at.as_ptr::<u8>()).expect("a view");
    // SAFETY: the view is this test's, mapped until the deallocation below.
    unsafe {
        first.write(7);
        crate::os::bring_in(first, LEN);
        assert_eq!(first.read(), 7);
    }
    let left = host::unresident(&range);
    assert!(left <= LEN / 16, "{left}");
    assert_eq!(vm.deallocate(at, LEN), KernReturn::SUCCESS);
}

/// The guest is asked to stand still over an import once the import's pages are in memory, and not
/// before: it would stand for the disk.
#[cfg(windows)]
#[test]
fn an_imports_pages_are_in_before_the_guest_is_held() {
    use crate::core::num::ToU64 as _;
    use crate::core::platform::os::vm::{HostVm as _, KernReturn};
    use std::sync::atomic::{AtomicU64, Ordering};
    const LEN: u64 = 16 << 20;
    let vm = crate::os::OsVm::new();
    let at = vm.allocate_anywhere(LEN).expect("a section's view");
    let range = [(at.addr().to_u64(), LEN)];
    assert_eq!(host::unresident(&range), LEN);
    let left = Arc::new(AtomicU64::new(u64::MAX));
    let seen = Arc::clone(&left);
    let guest = crate::guest_hold::guest(Some(Arc::new(move |on| {
        if on {
            seen.store(host::unresident(&range), Ordering::SeqCst);
        }
        true
    })));
    let first = std::ptr::NonNull::new(at.as_ptr::<u8>()).expect("a view");
    // SAFETY: the view is this test's, mapped until the deallocation below.
    let held = unsafe { crate::guest_hold::hold_over_import(first, LEN) };
    assert!(matches!(held, Ok(Some(_))));
    drop((held, guest));
    // Windows may take a page back at once.
    let left = left.load(Ordering::SeqCst);
    assert!(
        left <= LEN / 16,
        "{left} bytes were not in memory as the guest was held"
    );
    assert_eq!(vm.deallocate(at, LEN), KernReturn::SUCCESS);
}

/// The room is what the host has free less what the guest has still to touch, and no more than
/// processes may still commit, out of which the guest's untouched RAM does not come again.
#[test]
fn the_room_leaves_the_guest_its_untouched_ram_and_keeps_to_the_commit_limit() {
    const GIB: u64 = 1 << 30;
    assert_eq!(room_of(6 * GIB, 2 * GIB, u64::MAX), 4 * GIB);
    assert_eq!(room_of(6 * GIB, 2 * GIB, 5 * GIB), 4 * GIB);
    assert_eq!(room_of(6 * GIB, 2 * GIB, 3 * GIB), 3 * GIB);
    assert_eq!(room_of(2 * GIB, 6 * GIB, 3 * GIB), 0);
}

/// Memory a program commits and does not touch takes no physical memory from the host, so it is
/// free still, though it is charged. Other processes' memory moves meanwhile: one try of a few
/// has to see none of it gone.
#[cfg(windows)]
#[test]
fn memory_committed_and_not_touched_is_free_still_on_windows() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const LEN: usize = 2 << 30;
    let took = |_| {
        let (free, committable) = (host::free_memory()?, host::committable()?);
        // SAFETY: a new private allocation, released below, that nothing touches.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!at.is_null(), "{}", std::io::Error::last_os_error());
        let now = (host::free_memory()?, host::committable()?);
        // SAFETY: the allocation made above, whole.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        Some((
            free.saturating_sub(now.0),
            committable.saturating_sub(now.1),
        ))
    };
    let tries: Vec<_> = (0..5).map_while(took).collect();
    let half = u64::try_from(LEN / 2).unwrap();
    assert!(
        (tries.iter()).any(|&(free, charged)| free < half && charged > half),
        "{tries:?}"
    );
}

/// A helper ends with the process that started it, which exits without a word to it: on Linux
/// by `PR_SET_PDEATHSIG`, on macOS by the helper's watch of its parent, on Windows by the Job
/// Object's close.
#[test]
fn a_helper_ends_with_the_process_that_started_it() {
    let test = "a_helper_ends_with_the_process_that_started_it";
    stand_in(test);
    let mut parent = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            full_name(test).as_str(),
            "--nocapture",
            "--test-threads=1",
        ])
        .env(STAND_IN, "parent")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let mut said = Vec::new();
    let pid: Option<u32> = BufReader::new(parent.stdout.take().unwrap())
        .lines()
        .map_while(Result::ok)
        .find_map(|line| {
            // The harness names the test first, on the same line.
            let pid = line
                .split_once("helper-pid ")
                .and_then(|(_, pid)| pid.trim().parse().ok());
            said.push(line);
            pid
        });
    let status = parent.wait().unwrap();
    let Some(pid) = pid else {
        panic!("the parent named no helper, and ended {status}: {said:?}");
    };
    assert!(status.success(), "{status}");
    Seats {
        guard: guard_of(parent.id(), "parent"),
        count: 1,
        room: Arc::new(|| None),
    }
    .remove_files();
    let clock = OsClock::new();
    let start = clock.now_mono();
    while host::alive(pid) {
        let waited = clock.now_mono().saturating_duration_since(start);
        assert!(
            waited < Duration::from_secs(10),
            "the helper outlived its parent"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A helper sets its own core-file limit to none, its soft limit and its hard one, so its crash
/// writes no core file: a stand-in that sets it as the helper's main does reads back 0 and 0,
/// from its soft limit raised to the hard one it inherited (which is already 0 where the test's
/// process runs under `ulimit -c 0`).
#[cfg(unix)]
#[test]
fn a_helper_sets_its_core_file_limit_to_none() {
    let test = "a_helper_sets_its_core_file_limit_to_none";
    stand_in(test);
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            full_name(test).as_str(),
            "--nocapture",
            "--test-threads=1",
        ])
        .env(STAND_IN, "core")
        .stdin(Stdio::null())
        .stderr(Stdio::inherit())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{}: {said}", output.status);
    // The harness names the test first, on the same line.
    let limit = (said.split_once("core-limit "))
        .map(|(_, limit)| limit.split_whitespace().take(2).collect::<Vec<_>>());
    assert_eq!(limit, Some(vec!["0", "0"]), "{said}");
}

/// A helper died only where a fault ended it, or a panic of its main thread (exit code 101):
/// not where it exited with a code of its own, the code of a helper that served no reply among
/// them, nor where another process ended it, a host's policy killed it, or its loader failed.
#[test]
fn a_helper_died_only_of_a_fault_or_a_panic() {
    #[cfg(unix)]
    use std::os::unix::process::ExitStatusExt;
    #[cfg(windows)]
    use std::os::windows::process::ExitStatusExt;
    #[cfg(unix)]
    let (exited, faults, others) = {
        let exited = |code: i32| std::process::ExitStatus::from_raw(code << 8);
        let signal = std::process::ExitStatus::from_raw;
        // A fault's signal, and one whose process dumped core.
        let faults = [
            libc::SIGSEGV,
            libc::SIGBUS,
            libc::SIGILL,
            libc::SIGFPE,
            libc::SIGABRT,
            libc::SIGTRAP,
            0x80 | libc::SIGSEGV,
        ]
        .map(signal);
        let others = [
            libc::SIGKILL,
            libc::SIGTERM,
            libc::SIGINT,
            libc::SIGHUP,
            libc::SIGQUIT,
            libc::SIGPIPE,
            libc::SIGSYS,
        ]
        .map(signal);
        (exited, faults, others)
    };
    #[cfg(windows)]
    let (exited, faults, others) = {
        use windows_sys::Win32::Foundation::{
            NTSTATUS, STATUS_ACCESS_VIOLATION, STATUS_BREAKPOINT, STATUS_CONTROL_C_EXIT,
            STATUS_DLL_NOT_FOUND, STATUS_HEAP_CORRUPTION, STATUS_ILLEGAL_INSTRUCTION,
            STATUS_IN_PAGE_ERROR, STATUS_INTEGER_DIVIDE_BY_ZERO, STATUS_STACK_BUFFER_OVERRUN,
            STATUS_STACK_OVERFLOW,
        };
        let exited = |code: i32| std::process::ExitStatus::from_raw(code.cast_unsigned());
        let status = |code: NTSTATUS| std::process::ExitStatus::from_raw(code.cast_unsigned());
        let faults = [
            STATUS_ACCESS_VIOLATION,
            STATUS_IN_PAGE_ERROR,
            STATUS_ILLEGAL_INSTRUCTION,
            STATUS_INTEGER_DIVIDE_BY_ZERO,
            STATUS_STACK_OVERFLOW,
            STATUS_STACK_BUFFER_OVERRUN,
            STATUS_HEAP_CORRUPTION,
            STATUS_BREAKPOINT,
        ]
        .map(status);
        let others = [STATUS_CONTROL_C_EXIT, STATUS_DLL_NOT_FOUND, 3].map(status);
        (exited, faults, others)
    };
    let died = |status| HelperEnd::Ended(status).died();
    for status in faults {
        assert!(died(status), "{status:?}");
    }
    assert!(died(exited(101)));
    for status in others {
        assert!(!died(status), "{status:?}");
    }
    for code in [0, 1, i32::from(SERVED_NONE), 127] {
        assert!(!died(exited(code)), "exit code {code}");
    }
    for end in [
        HelperEnd::OverMemory { bytes: 1 },
        HelperEnd::OverRoom { bytes: 2, cap: 1 },
        HelperEnd::OverTime,
        HelperEnd::Cancelled,
        HelperEnd::NotStarted("its seats".to_owned()),
        HelperEnd::Unwatched("its status".to_owned()),
    ] {
        assert!(!end.died(), "{end:?}");
    }
}

/// A program that cannot start is said so, and no helper runs.
#[test]
fn a_helper_whose_program_is_missing_never_starts() {
    let seats = one_seat("missing");
    let run = HelperRun {
        program: std::env::temp_dir().join("rvg-no-such-helper"),
        args: Vec::new(),
        envs: Vec::new(),
        limits: ROOMY,
        seats: seats.clone(),
        label: "test missing".to_owned(),
        ask: Ask::of_a_call(),
    };
    let helper = Helper::start(run, drain, |_| {}, |_, _, _| {}).unwrap();
    let end = helper.wait();
    assert!(matches!(end, HelperEnd::NotStarted(_)), "{end:?}");
    assert_eq!(helper.pid(), None);
    seats.remove_files();
}

/// The memory cap is the smaller of 3 GiB and half the host's memory, and 3 GiB where the OS does
/// not say; the time cap is 10 minutes.
#[test]
fn the_caps_are_the_smaller_of_3_gib_and_half_the_hosts_memory_and_10_minutes() {
    const GIB: u64 = 1 << 30;
    let memory = |total| Limits::for_host_memory(total).memory;
    assert_eq!(memory(Some(4 * GIB)), 2 * GIB);
    assert_eq!(memory(Some(6 * GIB)), 3 * GIB);
    assert_eq!(memory(Some(12 * GIB)), 3 * GIB);
    assert_eq!(memory(Some(64 * GIB)), 3 * GIB);
    assert_eq!(memory(None), MEMORY_MOST);
    assert_eq!(MEMORY_MOST, 3 * GIB);
    assert_eq!(Limits::for_host_memory(None).time, Duration::from_secs(600));
    assert_eq!(TIME_MOST, Duration::from_secs(600));
    let host = Limits::of_host();
    assert!((1..=3 * GIB).contains(&host.memory), "{host:?}");
}

/// The footprints' reads keep the largest footprint, and the largest growth from one read to the
/// next, a fall counting as none.
#[test]
fn footprints_keep_the_peak_and_the_most_growth_between_two_reads() {
    let mut seen = Footprints::default();
    for bytes in [100, 130, 125, 170, 40, 60] {
        seen.read(bytes);
    }
    assert_eq!((seen.peak, seen.most_growth, seen.reads), (170, 45, 6));
    let mut one = Footprints::default();
    one.read(500);
    assert_eq!((one.peak, one.most_growth, one.reads), (500, 0, 1));
}

/// A guess's helper is let beside this process's others only where all of them, each counted at
/// what one is expected to hold at the least, fit in the ceiling of one and in the host's room, the
/// other processes' helpers at their ceilings; its cap is what they may hold together.
#[test]
fn a_guess_takes_a_seat_only_within_one_helpers_memory() {
    const MIB: u64 = 1 << 20;
    let (ceiling, expected) = (3 << 30, 512 * MIB);
    let cap = |room, others, running: &[u64]| guess_cap(ceiling, room, others, running, expected);
    let roomy = Some(64 << 30);
    assert_eq!(cap(None, 0, &[]), None);
    assert_eq!(cap(roomy, 0, &[]), Some(ceiling));
    assert_eq!(cap(roomy, 0, &[100 * MIB; 5]), Some(ceiling));
    assert_eq!(cap(roomy, 0, &[100 * MIB; 6]), None);
    assert_eq!(cap(roomy, 0, &[2600 * MIB]), None);
    // What this process's helpers hold is out of the room already.
    assert_eq!(cap(Some(924 * MIB), 0, &[100 * MIB]), Some(1024 * MIB));
    assert_eq!(cap(Some(923 * MIB), 0, &[100 * MIB]), None);
    assert_eq!(cap(Some(4 << 30), 1, &[]), Some(1 << 30));
    assert_eq!(cap(Some(3 << 30), 1, &[]), None);
    // A driver whose helpers held more is expected to again.
    assert_eq!(
        guess_cap(ceiling, roomy, 0, &[0], 1536 * MIB),
        Some(ceiling)
    );
    assert_eq!(guess_cap(ceiling, roomy, 0, &[0], 1537 * MIB), None);
    assert_eq!([1, 4, 8, 16].map(guesses_most), [1, 1, 2, 4]);
}

/// Helpers asked for take their seats ahead of a guess's that waited before them, and a guess a
/// call joined is one of them.
#[test]
fn helpers_asked_for_wait_ahead_of_guesses() {
    let guard = guard_of(std::process::id(), "ahead");
    let guess = || Ask::of_a_guess(Box::new(|| false));
    let (early, late) = (guess(), guess());
    let first = Place::join(&guard, early);
    let second = Place::join(&guard, late.clone());
    let who = |places: [&Place; 2]| places.map(Place::first);
    assert_eq!(who([&first, &second]), [true, false]);
    let call = Place::join(&guard, Ask::of_a_call());
    assert_eq!((who([&first, &second]), call.first()), ([false; 2], true));
    late.joined();
    assert_eq!(
        (who([&first, &second]), call.first()),
        ([false, true], false)
    );
}

/// A guess's helper runs beside one asked for on seats that admit no second one asked for; the
/// next one asked for takes its seat beside the guess's all the same, the guess's memory free to
/// it.
#[test]
fn a_guess_runs_beside_a_helper_and_keeps_none_waiting() {
    let test = "a_guess_runs_beside_a_helper_and_keeps_none_waiting";
    stand_in(test);
    let limits = Limits {
        memory: 3 << 30,
        time: Duration::from_secs(60),
    };
    // Room for one helper at its ceiling, and not for two. Eight seats allow two guesses.
    let seats = seats_of("guess", 8, || Some(4 << 30));
    let start = |ask: Ask| {
        let mut run = run_of(test, "sleep", limits, &seats);
        run.ask = ask;
        Helper::start(run, drain, |_| {}, |_, _, _| {}).unwrap()
    };
    let guess = || Ask::of_a_guess(Box::new(|| false));
    let asked = start(Ask::of_a_call());
    pid_of(&asked);
    let guesses = [start(guess()), start(guess())];
    for guess in &guesses {
        pid_of(guess);
    }
    let third = start(guess());
    std::thread::sleep(POLL * 5);
    assert_eq!(third.pid(), None);
    asked.cancel();
    asked.wait();
    // No helper asked for runs, so the next is one alone.
    let next = start(Ask::of_a_call());
    pid_of(&next);
    for helper in guesses.iter().chain([&third, &next]) {
        helper.cancel();
        helper.wait();
    }
    seats.remove_files();
}

/// Of the guesses' helpers, the one started last is killed once this process's helpers together
/// hold more than they may, and the helper asked for runs on.
#[test]
fn the_last_guess_gives_way_to_a_helper_that_grows() {
    let test = "the_last_guess_gives_way_to_a_helper_that_grows";
    stand_in(test);
    let limits = Limits {
        memory: 3 << 29,
        time: Duration::from_secs(60),
    };
    let seats = seats_of("gives-way", 8, || Some(1 << 40));
    let mut asked = run_of(test, "grow", limits, &seats);
    // The one asked for may grow to all of the 2 GiB its stand-in takes.
    asked.limits.memory = 3 << 30;
    let mut guess = run_of(test, "sleep", limits, &seats);
    guess.ask = Ask::of_a_guess(Box::new(|| false));
    let guess = Helper::start(guess, drain, |_| {}, |_, _, _| {}).unwrap();
    pid_of(&guess);
    let asked = Helper::start(asked, drain, |_| {}, |_, _, _| {}).unwrap();
    match guess.wait() {
        HelperEnd::GaveWay { bytes, cap } => {
            assert_eq!(cap, limits.memory);
            assert!(bytes > cap, "{bytes}");
        }
        end => panic!("{end:?}"),
    }
    assert!(host::alive(pid_of(&asked)));
    asked.cancel();
    assert_eq!(asked.wait(), HelperEnd::Cancelled);
    seats.remove_files();
}

/// A guess's helper ends cancelled once its library is gone: a running one is killed, and one that
/// waits starts none.
#[test]
fn a_guess_ends_with_its_library() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let test = "a_guess_ends_with_its_library";
    stand_in(test);
    let gone = Arc::new(AtomicBool::new(false));
    let guess = || {
        let gone = Arc::clone(&gone);
        Ask::of_a_guess(Box::new(move || gone.load(Ordering::SeqCst)))
    };
    assert_eq!(guess().now(), Asked::Guessed);
    // Four seats allow one guess.
    let seats = seats_of("gone", 4, || Some(1 << 40));
    let start = || {
        let mut run = run_of(test, "sleep", ROOMY, &seats);
        run.ask = guess();
        Helper::start(run, drain, |_| {}, |_, _, _| {}).unwrap()
    };
    let running = start();
    pid_of(&running);
    let waiting = start();
    std::thread::sleep(POLL * 3);
    assert_eq!(waiting.pid(), None);
    gone.store(true, Ordering::SeqCst);
    assert_eq!(running.wait(), HelperEnd::Cancelled);
    assert_eq!(waiting.wait(), HelperEnd::Cancelled);
    assert_eq!(waiting.pid(), None);
    seats.remove_files();
}

/// Eight guesses none of which a call ever joins, on a host of four CPUs, keep no helper asked for
/// waiting: one of them runs at a time, on no seat, so four asked for run on all four seats beside
/// it as they would with no guess; and all eight end once their library is gone.
#[test]
fn wrong_guesses_on_a_small_host_keep_nothing_waiting() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let test = "wrong_guesses_on_a_small_host_keep_nothing_waiting";
    stand_in(test);
    let seats = seats_of("wrong", 4, || Some(1 << 40));
    let gone = Arc::new(AtomicBool::new(false));
    let start = |ask: Ask| {
        let mut run = run_of(test, "sleep", ROOMY, &seats);
        run.ask = ask;
        Helper::start(run, drain, |_| {}, |_, _, _| {}).unwrap()
    };
    let held = start(Ask::of_a_call());
    pid_of(&held);
    let guesses: Vec<Helper> = (0..8)
        .map(|_| {
            let gone = Arc::clone(&gone);
            start(Ask::of_a_guess(Box::new(move || {
                gone.load(Ordering::SeqCst)
            })))
        })
        .collect();
    let guessed = pid_of(&guesses[0]);
    let asked: Vec<Helper> = (0..3).map(|_| start(Ask::of_a_call())).collect();
    for helper in &asked {
        pid_of(helper);
    }
    assert!(host::alive(guessed));
    assert!(guesses[1..].iter().all(|guess| guess.pid().is_none()));
    gone.store(true, Ordering::SeqCst);
    for guess in &guesses {
        assert_eq!(guess.wait(), HelperEnd::Cancelled);
    }
    assert!(!host::alive(guessed));
    for helper in asked.iter().chain([&held]) {
        assert!(host::alive(pid_of(helper)));
        helper.cancel();
        helper.wait();
    }
    seats.remove_files();
}

/// The guesses' helpers all end where one asked for finds no room beside the others' and waits; and
/// one asked for that is given less room than they were given holds them to its own.
#[test]
fn guesses_end_before_a_helper_waits_for_room() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let test = "guesses_end_before_a_helper_waits_for_room";
    stand_in(test);
    let limits = Limits {
        memory: 3 << 30,
        time: Duration::from_secs(60),
    };
    let room = Arc::new(AtomicU64::new(4 << 30));
    let read = Arc::clone(&room);
    let seats = seats_of("before", 8, move || Some(read.load(Ordering::SeqCst)));
    let start = |ask: Ask, mode| {
        let mut run = run_of(test, mode, limits, &seats);
        run.ask = ask;
        Helper::start(run, drain, |_| {}, |_, _, _| {}).unwrap()
    };
    let guesses = || -> [Helper; 2] {
        let guess = || Ask::of_a_guess(Box::new(|| false));
        let guesses = [start(guess(), "hold"), start(guess(), "hold")];
        for guess in &guesses {
            pid_of(guess);
        }
        // Until their footprints are read at what they hold.
        let read = || {
            let lines = LINES.lock();
            let ours = lines.iter().find(|line| line.guard == seats.guard);
            ours.map_or(0, |line| line.guesses().1)
        };
        let clock = OsClock::new();
        let began = clock.now_mono();
        while read() < 512 << 20 {
            let waited = clock.now_mono().saturating_duration_since(began);
            assert!(waited < limits.time, "{}", read());
            std::thread::sleep(POLL);
        }
        guesses
    };
    let gave_way = |end| matches!(end, HelperEnd::GaveWay { .. });
    let held = start(Ask::of_a_call(), "sleep");
    pid_of(&held);
    let ended = guesses();
    // No room for two helpers at their ceilings: this one waits for the one that runs.
    let waits = start(Ask::of_a_call(), "sleep");
    for guess in &ended {
        assert!(gave_way(guess.wait()));
    }
    assert_eq!(waits.pid(), None);
    held.cancel();
    pid_of(&waits);
    waits.cancel();
    waits.wait();
    // The host's memory went since the guesses started. The one asked for holds more than the room
    // and less than its own cap, which has the guesses' memory in it: it stays until one of them
    // gives way, however late their next reads come.
    let [first, last] = guesses();
    room.store(1 << 30, Ordering::SeqCst);
    let fills = start(Ask::of_a_call(), "fill");
    let end = last.wait();
    assert!(
        matches!(end, HelperEnd::GaveWay { bytes, cap } if bytes > cap && cap > 1 << 30 && cap < 2 << 30),
        "{end:?}"
    );
    for helper in [&first, &fills] {
        helper.cancel();
        helper.wait();
    }
    seats.remove_files();
}
