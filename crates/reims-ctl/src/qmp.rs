//! A QMP client: one command at a time over the VM's Unix socket, events skipped, but for the
//! wait for QEMU's SHUTDOWN ([`Qmp::shutdown_reason`]). On Windows the socket is Winsock's AF_UNIX
//! ([`crate::os::UnixStream`]).
//!
//! QEMU answers one client at a time on a `-qmp` socket: while one is connected, its socket
//! chardev accepts no other (`tcp_chr_new_client` in QEMU's `chardev/char-socket.c` takes the
//! listener's handler away until that client leaves), so a second client's connection waits in
//! the socket's queue and hears nothing, not even QEMU's greeting, and its read ends at its
//! timeout. Read from QEMU's code. That queue holds two on Linux, a client that gave up among them,
//! and Linux has the next connect wait for room: a QEMU that stands still accepts none, so a
//! connect ends at its timeout too ([`crate::os::connect_within`]).

use crate::os::{UnixStream, unless_closed};
use anyhow::{Result, bail};
use reims_restore::sys::steps;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub struct Qmp {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
    socket: PathBuf,
    timeout: Duration,
    /// How many commands it sent, the last one's `id`.
    sent: u64,
    /// What it read of a line whose end had not come at the socket's timeout.
    line: String,
    /// The reason of the SHUTDOWN event it read, kept as other events are skipped.
    shutdown: Option<String>,
    /// Whether it read that the guest reset, panicked, paused or went to sleep
    /// ([`Qmp::wait_for_guest_stop`]).
    stop_interrupted: bool,
    /// Whether QEMU answered the last command with an error.
    refused: bool,
    /// Whether it read a RESUME event ([`Qmp::resumed`]).
    resumed: bool,
}

/// The QOM path of a VM's display device, which qemu.rs names `gfx`.
pub(crate) const DISPLAY_PATH: &str = "/machine/peripheral/gfx";

/// How long a command's client waits for each of QEMU's answers, where nothing else says.
pub const ANSWER: Duration = Duration::from_secs(10);

/// Whether `e`, a client's error, says that QEMU took nothing from it: it did not answer
/// ([`Unanswered`]), or its socket takes no connection.
pub fn untaken(e: &anyhow::Error) -> bool {
    let refused = |e: &std::io::Error| e.kind() == ErrorKind::ConnectionRefused;
    e.is::<Unanswered>() || e.chain().any(|c| c.downcast_ref().is_some_and(refused))
}

/// QEMU did not answer on its socket within a client's timeout: another client holds it (the
/// module's doc), or QEMU itself stands still.
#[derive(Debug)]
pub struct Unanswered {
    socket: PathBuf,
    timeout: Duration,
}

impl std::error::Error for Unanswered {}

impl std::fmt::Display for Unanswered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "QEMU did not answer on {} in {} s: QEMU answers one QMP client at a time, and no \
             other while a program stays connected to that socket",
            self.socket.display(),
            self.timeout.as_secs_f64()
        )
    }
}

impl Unanswered {
    /// `e`, an error of a client's on `socket`, where it is that of the client's `timeout`: EAGAIN
    /// on Linux and macOS, WSAETIMEDOUT on Windows.
    fn of(e: &std::io::Error, socket: &Path, timeout: Duration) -> Option<Unanswered> {
        matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut).then(|| Unanswered {
            socket: socket.to_path_buf(),
            timeout,
        })
    }
}

/// Whether `e`, an error reading or writing the socket, says that QEMU closed the connection.
fn closed(e: &std::io::Error) -> bool {
    use ErrorKind::{BrokenPipe, ConnectionAborted, ConnectionReset};
    matches!(e.kind(), BrokenPipe | ConnectionReset | ConnectionAborted)
}

impl Qmp {
    pub fn connect(socket: &Path, timeout: Duration) -> Result<Qmp> {
        let s = crate::os::connect_within(socket, timeout);
        #[cfg(test)]
        trace::note(socket, || trace::connected(&s));
        let s = s.map_err(|e| {
            let at = socket.display();
            let why = match e.kind() {
                ErrorKind::ConnectionRefused => {
                    format!("QEMU takes no connection on {at}: it stands still, or has just ended")
                }
                _ => format!("connect to {at}"),
            };
            Unanswered::of(&e, socket, timeout)
                .map_or_else(|| anyhow::Error::new(e).context(why), anyhow::Error::new)
        })?;
        Qmp::over(s, socket, timeout)
    }

    /// The client over `s`, its connection to the QEMU on `socket`.
    fn over(s: UnixStream, socket: &Path, timeout: Duration) -> Result<Qmp> {
        unless_closed(s.set_read_timeout(Some(timeout)))?;
        unless_closed(s.set_write_timeout(Some(timeout)))?;
        let mut q = Qmp {
            reader: BufReader::new(s.try_clone()?),
            writer: s,
            socket: socket.to_path_buf(),
            timeout,
            sent: 0,
            line: String::new(),
            shutdown: None,
            stop_interrupted: false,
            refused: false,
            resumed: false,
        };
        let greeting = q.read()?;
        if greeting.get("QMP").is_none() {
            bail!("{} is not a QMP socket", socket.display());
        }
        q.execute("qmp_capabilities", None)?;
        Ok(q)
    }

    /// Waits up to `timeout` for each of QEMU's answers from here on.
    pub fn answers_within(&mut self, timeout: Duration) -> Result<()> {
        let s = self.reader.get_ref();
        unless_closed(s.set_read_timeout(Some(timeout)))?;
        unless_closed(s.set_write_timeout(Some(timeout)))?;
        self.timeout = timeout;
        Ok(())
    }

    /// How long it waits for each of QEMU's answers.
    #[cfg(test)]
    pub fn waits(&self) -> Duration {
        self.timeout
    }

    fn read(&mut self) -> Result<Value> {
        match self.next_line() {
            Ok(Some(v)) => Ok(v),
            Ok(None) => bail!("QMP closed the connection"),
            Err(e) if closed(&e) => bail!("QMP closed the connection"),
            Err(e) => Err(self.failed(e)),
        }
    }

    /// QEMU's next line, or `None` where it closed the connection.
    fn next_line(&mut self) -> std::io::Result<Option<Value>> {
        let read = self.reader.read_line(&mut self.line);
        #[cfg(test)]
        trace::note(&self.socket, || trace::read(&read, &self.line));
        if read? == 0 {
            return Ok(None);
        }
        let v: Value = serde_json::from_str(&std::mem::take(&mut self.line))?;
        if v["event"] == "SHUTDOWN" {
            let reason = v["data"]["reason"].as_str().unwrap_or_default();
            self.shutdown = Some(reason.to_string());
        }
        self.stop_interrupted |= matches!(
            v["event"].as_str(),
            Some("RESET" | "GUEST_PANICKED" | "STOP" | "SUSPEND")
        );
        self.resumed |= v["event"] == "RESUME";
        Ok(Some(v))
    }

    /// What `e`, an error reading or writing the socket, says: that QEMU did not answer
    /// ([`Unanswered`]), where the socket's timeout ended it; otherwise `e`, on the socket.
    fn failed(&self, e: std::io::Error) -> anyhow::Error {
        Unanswered::of(&e, &self.socket, self.timeout).map_or_else(
            || anyhow::Error::new(e).context(format!("QMP on {}", self.socket.display())),
            anyhow::Error::new,
        )
    }

    /// Reads QEMU's events, with no timeout, until its SHUTDOWN: that event's reason, QAPI's
    /// ShutdownCause (qapi/run-state.json), such as `guest-reset` where QEMU runs with
    /// `-no-reboot` and the guest resets; `None` where QEMU closes the connection first, as it
    /// does when it is killed or crashes. QEMU sends each event to every client in command mode,
    /// which [`Qmp::connect`] leaves this one in.
    pub fn shutdown_reason(&mut self) -> Result<Option<String>> {
        unless_closed(self.reader.get_ref().set_read_timeout(None))?;
        loop {
            if let Some(reason) = self.shut_down() {
                return Ok(Some(reason));
            }
            match self.next_line() {
                Ok(None) => return Ok(None),
                Ok(Some(_)) => {}
                Err(e) if closed(&e) => return Ok(None),
                Err(e) => return Err(self.failed(e)),
            }
        }
    }

    /// Waits for `time`, and reads QEMU's events meanwhile; it ends sooner at QEMU's SHUTDOWN
    /// ([`Qmp::shut_down`]) or its end. A client that sleeps instead, and then sends a command,
    /// loses that event on Windows where QEMU ended meanwhile: the write to a connection that QEMU
    /// closed throws away what it still held (measured on Windows 11), where Linux and macOS give
    /// that first and then the end.
    pub fn listen(&mut self, time: Duration) -> Result<()> {
        let until = Instant::now() + time;
        while self.shutdown.is_none() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            unless_closed(self.reader.get_ref().set_read_timeout(Some(left)))?;
            // The time is over, or QEMU has ended, which the next command says.
            if !matches!(self.next_line(), Ok(Some(_))) {
                break;
            }
        }
        self.answers_within(self.timeout)
    }

    /// Reads QEMU's events for `time`: whether the guest shut down. An error where it reset,
    /// panicked, paused or went to sleep at any time since this client connected, though it runs
    /// again, and where QEMU ended another way: what follows would reach another boot, or none.
    pub(crate) fn wait_for_guest_stop(&mut self, time: Duration) -> Result<bool> {
        let start = Instant::now();
        loop {
            if self.stop_interrupted {
                bail!("macOS restarted, panicked or paused instead of shutting down");
            }
            if let Some(reason) = self.shutdown.as_deref() {
                if reason == "guest-shutdown" {
                    return Ok(true);
                }
                bail!("QEMU ended, and not by macOS shutting down ({reason})");
            }
            let left = time.saturating_sub(start.elapsed());
            if left.is_zero() {
                self.answers_within(self.timeout)?;
                // The time may have ended within an event's line: it is read to its end before
                // another command goes out.
                if self.line.is_empty() {
                    return Ok(false);
                }
                self.read()?;
                continue;
            }
            unless_closed(self.reader.get_ref().set_read_timeout(Some(left)))?;
            match self.next_line() {
                Ok(Some(_)) => {}
                Ok(None) => bail!("QEMU closed its socket, and macOS may not have shut down"),
                Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {}
                Err(e) => return Err(self.failed(e)),
            }
        }
    }

    /// Whether QEMU refused the last command. After any other error the command may have reached
    /// the guest all the same.
    pub(crate) fn command_refused(&self) -> bool {
        self.refused
    }

    /// The reason of QEMU's SHUTDOWN event, where this client read it while it waited for an
    /// answer or for time to pass.
    pub fn shut_down(&mut self) -> Option<String> {
        self.shutdown.take()
    }

    /// The VM's display device's property `name`.
    pub fn display(&mut self, name: &str) -> Result<Value> {
        let at = json!({ "path": DISPLAY_PATH, "property": name });
        self.execute("qom-get", Some(at))
    }

    /// Sets the VM's display device's property `name`.
    pub fn set_display(&mut self, name: &str, value: Value) -> Result<()> {
        let set = json!({ "path": DISPLAY_PATH, "property": name, "value": value });
        self.execute("qom-set", Some(set)).map(drop)
    }

    /// Lets the guest run. Where `cont` fails, as by an answer that never came, QEMU is asked
    /// whether the guest runs all the same: an error says that it does not, or that QEMU answers
    /// nothing.
    pub fn cont(&mut self) -> Result<()> {
        self.resumed = false;
        let Err(e) = self.execute("cont", None) else {
            return Ok(());
        };
        match self.execute("query-status", None) {
            Ok(status) if status["running"] == true => Ok(()),
            _ => Err(e),
        }
    }

    /// Whether QEMU said, since [`Qmp::cont`] was asked for, that it lets the guest run: its RESUME
    /// event, which it sends before the first of the guest's CPUs runs. Where it then ended without
    /// an answer, the guest may have run and written its disks.
    pub fn resumed(&self) -> bool {
        self.resumed
    }

    /// Runs `command`: its answer, by the `id` QEMU gives back with it. One that comes after its
    /// own command's timeout is the next command's no more, and is left out.
    pub fn execute(&mut self, command: &str, arguments: Option<Value>) -> Result<Value> {
        self.refused = false;
        steps::step("QMP", command)?;
        self.sent += 1;
        let mut msg = json!({ "execute": command, "id": self.sent });
        if let Some(a) = arguments {
            msg["arguments"] = a;
        }
        let mut bytes = serde_json::to_vec(&msg)?;
        bytes.push(b'\n');
        let wrote = self.writer.write_all(&bytes);
        #[cfg(test)]
        trace::note(&self.socket, || trace::wrote(command, &wrote));
        // Where QEMU has closed the connection, what it wrote before is still read, and then the end;
        // but on Windows this write lost it, so a wait for an event is Qmp::listen's.
        if let Err(e) = wrote
            && !closed(&e)
        {
            return Err(self.failed(e));
        }
        loop {
            let v = self.read()?;
            if v.get("id").is_some_and(|id| *id != self.sent) {
                continue;
            }
            if let Some(r) = v.get("return") {
                // QEMU did it, though this client may not hear.
                steps::step("QMP's answer to", command)?;
                return Ok(r.clone());
            }
            if let Some(e) = v.get("error") {
                self.refused = true;
                let desc = e.get("desc").and_then(Value::as_str).unwrap_or("error");
                bail!("QMP {command}: {desc}");
            }
        }
    }
}

/// Tests' record of this client's steps on a socket a test follows: what each connect, write
/// and read returned, and when, so that a test whose fake QMP goes quiet can say at which step
/// and on which side it waited.
#[cfg(test)]
pub(crate) mod trace {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::time::Instant;

    /// The sockets followed: each with the start of its clock and its steps, in ms from that
    /// start.
    type Followed = Vec<(PathBuf, Instant, Vec<(f64, String)>)>;
    static FOLLOWED: Mutex<Followed> = Mutex::new(Vec::new());

    /// Records the client's steps on `socket`, timed from `t0`, until [`take`].
    pub fn follow(socket: &Path, t0: Instant) {
        let mut f = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
        f.retain(|(s, _, _)| s != socket);
        f.push((socket.to_path_buf(), t0, Vec::new()));
    }

    /// Notes `what` as a step on `socket`, where it is followed.
    pub(super) fn note(socket: &Path, what: impl FnOnce() -> String) {
        let mut f = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, t0, steps)) = f.iter_mut().find(|(s, _, _)| s == socket) {
            steps.push((t0.elapsed().as_secs_f64() * 1000.0, what()));
        }
    }

    /// "ok", or the error, of a step that returned `r`.
    pub fn outcome<T>(r: &std::io::Result<T>) -> String {
        match r {
            Ok(_) => "ok".to_string(),
            Err(e) => format!("{e} ({:?})", e.kind()),
        }
    }

    /// The step of a connect that returned `r`.
    pub(super) fn connected<T>(r: &std::io::Result<T>) -> String {
        format!("connect returned {}", outcome(r))
    }

    /// The step of a read of `line` that returned `r`.
    pub(super) fn read(r: &std::io::Result<usize>, line: &str) -> String {
        match r {
            Ok(0) => "read: the connection closed".to_string(),
            Ok(_) => format!("read {}", line.trim_end()),
            Err(_) => format!("read failed: {}", outcome(r)),
        }
    }

    /// The step of a write of `command` that returned `r`.
    pub(super) fn wrote(command: &str, r: &std::io::Result<()>) -> String {
        format!("wrote {command}: {}", outcome(r))
    }

    /// The steps recorded on `socket`, which is followed no more.
    pub fn take(socket: &Path) -> Vec<(f64, String)> {
        let mut f = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
        match f.iter().position(|(s, _, _)| s == socket) {
            Some(i) => f.remove(i).2,
            None => Vec::new(),
        }
    }
}

/// Runs one command on the VM's socket.
pub fn run(socket: &Path, command: &str, arguments: Option<Value>) -> Result<Value> {
    Qmp::connect(socket, ANSWER)?.execute(command, arguments)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// While a client is connected to a QEMU's QMP socket, another hears nothing and says so at
    /// its timeout, naming the socket and why, where the OS says only EAGAIN ("Resource
    /// temporarily unavailable (os error 11)" on Linux); the connected client is answered
    /// throughout, and once it leaves, a new one is.
    #[test]
    fn a_client_qemu_does_not_answer_says_why_at_its_timeout() {
        let dir = crate::testenv::SocketDir::new("qmp-held");
        let sock = dir.0.join("qmp.sock");
        crate::testenv::one_client_qmp(&sock);
        let mut first = Qmp::connect(&sock, Duration::from_secs(5)).unwrap();
        let second = Qmp::connect(&sock, Duration::from_millis(200))
            .err()
            .map(|e| format!("{e:#}"));
        let answered = first.execute("query-status", None).map(|_| ());
        drop(first);
        let after = Qmp::connect(&sock, Duration::from_secs(5)).map(|_| ());
        assert_eq!(
            second,
            Some(format!(
                "QEMU did not answer on {} in 0.2 s: QEMU answers one QMP client at a time, and \
                 no other while a program stays connected to that socket",
                sock.display()
            ))
        );
        answered.unwrap();
        after.unwrap();
    }

    /// An answer that comes after its command's timeout is not the next command's.
    #[test]
    fn a_late_answer_is_not_the_next_commands() {
        let dir = crate::testenv::SocketDir::new("qmp-late");
        let sock = dir.0.join("qmp.sock");
        let listener = crate::os::UnixListener::bind(&sock).unwrap();
        let (given_up, wait) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            let mut conn = listener.incoming().next().unwrap().unwrap();
            conn.write_all(b"{\"QMP\": {}}\n").unwrap();
            let lines = BufReader::new(conn.try_clone().unwrap()).lines();
            for line in lines.map_while(Result::ok) {
                let asked: Value = serde_json::from_str(&line).unwrap();
                if asked["execute"] == "slow" {
                    wait.recv().unwrap();
                }
                let answer = json!({ "return": { "to": asked["execute"] }, "id": asked["id"] });
                conn.write_all(format!("{answer}\n").as_bytes()).unwrap();
            }
        });
        let mut q = Qmp::connect(&sock, Duration::from_secs(600)).unwrap();
        // The wait it is given later is the one that holds.
        q.answers_within(Duration::from_secs(2)).unwrap();
        assert!(q.execute("slow", None).unwrap_err().is::<Unanswered>());
        given_up.send(()).unwrap();
        assert_eq!(q.execute("next", None).unwrap()["to"], "next");
    }

    /// A socket that nothing listens on any more refuses a client, and the error says what that
    /// means of QEMU: it took nothing.
    #[cfg(unix)]
    #[test]
    fn a_refused_connection_says_qemu_takes_none() {
        let dir = crate::testenv::SocketDir::new("qmp-refused");
        let sock = dir.0.join("qmp.sock");
        crate::testenv::unattended_socket(&sock);
        let e = Qmp::connect(&sock, Duration::from_secs(2)).err().unwrap();
        assert!(untaken(&e), "{e:#}");
        let says = format!("QEMU takes no connection on {}: ", sock.display());
        assert!(format!("{e:#}").starts_with(&says), "{e:#}");
    }

    /// A path with no socket there is no refusal of QEMU's, which would have taken nothing: the
    /// error says that the connect failed, and where. Windows itself answers the two alike.
    #[test]
    fn a_socket_that_is_not_there_is_no_refusal() {
        let dir = crate::testenv::SocketDir::new("qmp-none");
        let sock = dir.0.join("none.sock");
        let e = Qmp::connect(&sock, Duration::from_secs(2)).err().unwrap();
        assert!(!untaken(&e), "{e:#}");
        let says = format!("connect to {}: ", sock.display());
        assert!(format!("{e:#}").starts_with(&says), "{e:#}");
    }

    /// Every client of a QEMU that stands still, and so accepts none, ends at its timeout, however
    /// many gave up before it: QEMU's socket has room for two on Linux, where a third's connect
    /// waits for room; macOS refuses one there is no room for at once.
    #[cfg(unix)]
    #[test]
    fn each_client_of_a_qemu_that_stands_still_ends_at_its_timeout() {
        use std::os::fd::AsRawFd;
        let dir = crate::testenv::SocketDir::new("qmp-stands");
        let sock = dir.0.join("qmp.sock");
        let qemu = crate::os::UnixListener::bind(&sock).unwrap();
        // SAFETY: the socket is open; QEMU's own backlog, 1 (chardev/char-socket.c).
        assert_eq!(unsafe { libc::listen(qemu.as_raw_fd(), 1) }, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for _ in 0..4 {
                let _ = tx.send(Qmp::connect(&sock, Duration::from_millis(200)).err());
            }
        });
        for n in 1..=4 {
            let e = rx.recv_timeout(Duration::from_secs(10));
            let e = e.unwrap_or_else(|_| panic!("client {n} still waits after 10 s"));
            let e = e.expect("nothing answers");
            assert!(untaken(&e), "client {n}: {e:#}");
            let why = format!("{e:#}");
            assert!(why.starts_with("QEMU "), "client {n}: {why}");
        }
    }

    /// A program started while a client is connected does not keep that client's connection
    /// open once the client leaves, so the next client is answered while the program still runs:
    /// a program another thread of reims-ctl started (here a test QEMU, as each of the tests
    /// running beside a stop's starts one) never holds up a stop's next QMP client.
    #[test]
    fn a_program_started_while_a_client_is_connected_does_not_hold_its_connection() {
        let dir = crate::testenv::SocketDir::new("qmp-inherit");
        let sock = dir.0.join("qmp.sock");
        crate::testenv::one_client_qmp(&sock);
        let first = Qmp::connect(&sock, Duration::from_secs(5)).unwrap();
        let mut program = crate::runtime::test_qemu(&dir.0.join("qemu.pid"));
        drop(first);
        let after = Qmp::connect(&sock, Duration::from_secs(5))
            .map(|_| ())
            .map_err(|e| format!("{e:#}"));
        let _ = program.kill();
        let _ = program.wait();
        assert_eq!(after, Ok(()));
    }

    /// The wait for QEMU's SHUTDOWN skips other events and gives that event's reason, waiting
    /// past the connection's timeout; where QEMU closes the connection first, it gives none.
    #[test]
    fn the_wait_for_shutdown_gives_its_reason() {
        const TIMEOUT: Duration = Duration::from_secs(2);
        let dir = crate::testenv::SocketDir::new("qmp-shutdown");
        let sock = dir.0.join("fb.sock");
        let listener = crate::os::UnixListener::bind(&sock).unwrap();
        std::thread::spawn(move || {
            let events: [&[u8]; 2] = [
                b"{\"event\": \"RESET\", \"data\": {\"guest\": true}}\n\
                  {\"event\": \"SHUTDOWN\", \"data\": {\"guest\": true, \"reason\": \
                  \"guest-reset\"}}\n",
                b"",
            ];
            // The first past the connection's timeout, which is long enough for a loaded host to
            // answer in.
            let waits = [TIMEOUT * 3 / 2, Duration::ZERO];
            let events = events.into_iter().zip(waits);
            for (mut conn, (last, wait)) in listener.incoming().map_while(Result::ok).zip(events) {
                let _ = conn.write_all(b"{\"QMP\": {}}\n");
                let mut reader = BufReader::new(conn.try_clone().unwrap());
                let mut line = String::new();
                let _ = reader.read_line(&mut line);
                let _ = conn.write_all(b"{\"return\": {}}\n");
                std::thread::sleep(wait);
                let _ = conn.write_all(last);
            }
        });
        let reset = Qmp::connect(&sock, TIMEOUT)
            .and_then(|mut q| q.shutdown_reason())
            .map_err(|e| format!("{e:#}"));
        let closed = Qmp::connect(&sock, TIMEOUT)
            .and_then(|mut q| q.shutdown_reason())
            .map_err(|e| format!("{e:#}"));
        assert_eq!(reset, Ok(Some("guest-reset".to_string())));
        assert_eq!(closed, Ok(None));
    }

    /// A connection to a socket of a test's own, and QEMU's end of it.
    fn connection(dir: &crate::testenv::SocketDir) -> (PathBuf, UnixStream, UnixStream) {
        let sock = dir.0.join("qmp.sock");
        let listener = crate::os::UnixListener::bind(&sock).unwrap();
        let client = UnixStream::connect(&sock).unwrap();
        let qemu = listener.incoming().next().unwrap().unwrap();
        (sock, client, qemu)
    }

    /// Where QEMU ended before the wait for its SHUTDOWN begins, the wait gives the event it left,
    /// or none, and is no error: macOS sets no timeout on such a connection.
    #[test]
    fn a_qemu_that_has_ended_leaves_its_shutdown_or_none() {
        let event = "{\"event\": \"SHUTDOWN\", \"data\": {\"reason\": \"guest-shutdown\"}}\n";
        for (left, reason) in [(event, Some("guest-shutdown")), ("", None)] {
            let dir = crate::testenv::SocketDir::new("qmp-ended");
            let (sock, client, mut qemu) = connection(&dir);
            qemu.write_all(b"{\"QMP\": {}}\n{\"return\": {}, \"id\": 1}\n")
                .unwrap();
            let mut q = Qmp::over(client, &sock, Duration::from_secs(5)).unwrap();
            let mut qemu = BufReader::new(qemu);
            qemu.read_line(&mut String::new()).unwrap();
            qemu.get_mut().write_all(left.as_bytes()).unwrap();
            drop(qemu);
            let said = q.shutdown_reason().map_err(|e| format!("{e:#}"));
            assert_eq!(said, Ok(reason.map(str::to_string)), "{left:?}");
        }
    }

    /// A QEMU that ended right after it took the connection closed it, whether it had said its
    /// greeting or not, and the error says that alone
    #[test]
    fn a_qemu_that_ends_as_it_is_connected_to_closed_the_connection() {
        for greeting in ["", "{\"QMP\": {}}\n"] {
            let dir = crate::testenv::SocketDir::new("qmp-ends");
            let (sock, client, mut qemu) = connection(&dir);
            qemu.write_all(greeting.as_bytes()).unwrap();
            drop(qemu);
            let e = Qmp::over(client, &sock, Duration::from_secs(5)).err();
            let e = e.map(|e| format!("{e:#}"));
            let says = Some("QMP closed the connection".to_string());
            assert_eq!(e, says, "{greeting:?}");
        }
    }

    /// The QEMU that `REIMS_CTL_TEST_QEMU` names answers this client on its `-qmp unix:` socket,
    /// as a start asks it for one (qemu.rs): a check of a host's QEMU, which only that host has.
    /// On Windows its directory holds the DLLs it was linked with, or PATH does.
    #[test]
    #[ignore = "needs a QEMU: REIMS_CTL_TEST_QEMU names its qemu-system-x86_64"]
    fn a_qemu_answers_on_its_unix_socket() {
        let qemu = std::env::var_os("REIMS_CTL_TEST_QEMU").expect("REIMS_CTL_TEST_QEMU");
        let dir = crate::testenv::SocketDir::new("qmp-qemu");
        let sock = dir.0.join("qmp.sock");
        let mut child = std::process::Command::new(qemu)
            .args([
                "-machine",
                "none",
                "-nodefaults",
                "-display",
                "none",
                "-qmp",
            ])
            .arg(format!("unix:{},server=on,wait=off", sock.display()))
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let answer = loop {
            match Qmp::connect(&sock, Duration::from_secs(2)) {
                Ok(mut q) => break q.execute("query-version", None),
                Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => break Err(e),
            }
        };
        let _ = child.kill();
        let _ = child.wait();
        let v = answer.unwrap();
        assert!(v["qemu"]["major"].as_u64().is_some(), "{v}");
    }
}
