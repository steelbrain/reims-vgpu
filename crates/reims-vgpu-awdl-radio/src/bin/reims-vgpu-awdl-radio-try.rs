//! reims-vgpu-awdl-radio-try: two guests at once, for a machine with two made-up cards, each with a
//! service of its own. The tests' alone.
//!
//! `talk SOCKET SOCKET` has a guest on each, which send each other every kind of frame, and then
//! two whole nodes that elect a master and exchange packets. `hold SOCKET [6|44]` joins, says `held`, and
//! says how it ended once it does; with a channel as a guest that was told of it when it started. `ask SOCKET`
//! says which channels the radio may be on, joins and says the answer. Each line begins with
//! `TRY`; one that begins with `TRY RED` says what is not as it should be, and the program fails.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::disallowed_methods,
    reason = "a test program: what fails ends it"
)]

use std::process::ExitCode;

#[cfg(unix)]
fn main() -> ExitCode {
    unix::main()
}

#[cfg(not(unix))]
fn main() -> ExitCode {
    eprintln!("reims-vgpu-awdl-radio-try: runs on Linux hosts alone");
    ExitCode::FAILURE
}

#[cfg(unix)]
mod unix {
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::process::ExitCode;
    use std::time::{Duration, Instant};

    use reims_vgpu_awdl::Address;
    use reims_vgpu_awdl::frame::{begin_body, write_action, write_data};
    use reims_vgpu_awdl::service::{Channels, Inbox, Order, Report};
    use reims_vgpu_awdl::station::Station;

    const ONE: Address = Address([2, 0x52, 0x56, 0x47, 0, 1]);
    const TWO: Address = Address([2, 0x52, 0x56, 0x47, 0, 2]);
    const NOBODY: Address = Address([2, 0x52, 0x56, 0x47, 0, 9]);

    struct Guest {
        stream: UnixStream,
        inbox: Inbox,
    }

    impl Guest {
        fn at(socket: &str) -> Guest {
            let stream = UnixStream::connect(socket).expect("the service's socket");
            Guest {
                stream,
                inbox: Inbox::default(),
            }
        }

        /// False once the service is gone.
        fn say(&mut self, order: &Order) -> bool {
            self.stream.write_all(&order.bytes()).is_ok()
        }

        /// The next report within `wait`, None where none comes, and `Err` once the service is gone.
        fn hear(&mut self, wait: Duration) -> Result<Option<Report>, ()> {
            let end = Instant::now() + wait;
            loop {
                if let Some(m) = self.inbox.message().expect("a message") {
                    return Ok(Some(Report::read(&m).expect("a report")));
                }
                let left = end.saturating_duration_since(Instant::now());
                self.stream
                    .set_read_timeout(Some(left.max(Duration::from_micros(100))))
                    .unwrap();
                let mut b = [0; 4096];
                match self.stream.read(&mut b) {
                    Ok(0) => return Err(()),
                    Ok(n) => self.inbox.take(&b[..n]),
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                        ) =>
                    {
                        if left.is_zero() {
                            return Ok(None);
                        }
                    }
                    Err(_) => return Err(()),
                }
            }
        }

        /// Joins as a guest that was started just now, which was told the channels then.
        fn join(&mut self, address: Address) -> Option<Report> {
            self.say(&Order::Which);
            let Ok(Some(Report::May(told))) = self.hear(Duration::from_secs(5)) else {
                return None;
            };
            self.join_on(address, told.channels)
        }

        fn join_on(&mut self, address: Address, channels: Channels) -> Option<Report> {
            self.say(&Order::Join(address, channels));
            self.hear(Duration::from_secs(15)).ok().flatten()
        }
    }

    struct Said {
        red: u32,
    }

    impl Said {
        fn is(&mut self, good: bool, what: &str) {
            println!("TRY {} {what}", if good { "ok:" } else { "RED:" });
            self.red += u32::from(!good);
        }
    }

    /// Everything a guest hears for a while.
    fn all(guest: &mut Guest, wait: Duration) -> Vec<Report> {
        let end = Instant::now() + wait;
        let mut got = Vec::new();
        while Instant::now() < end
            && let Ok(Some(r)) = guest.hear(end.saturating_duration_since(Instant::now()))
        {
            got.push(r);
        }
        got
    }

    fn outcomes(of: &[Report]) -> (usize, usize) {
        let is = |h: bool| {
            (of.iter())
                .filter(|r| matches!(r, Report::Sent { heard, .. } if *heard == h))
                .count()
        };
        (is(true), is(false))
    }

    fn talk(sockets: &[String]) -> u32 {
        let mut said = Said { red: 0 };
        let [a, b] = sockets else {
            panic!("two sockets")
        };
        let (mut one, mut two) = (Guest::at(a), Guest::at(b));
        let joined = one.join(ONE);
        println!("TRY one: {joined:?}");
        let Some(Report::Joined(served)) = joined else {
            said.is(false, "the first guest has the radio");
            return said.red;
        };
        said.is(
            two.join(TWO) == Some(Report::Joined(served)),
            "both guests have a radio on one channel",
        );
        said.is(
            Guest::at(a).join(NOBODY) == Some(Report::Busy),
            "a second guest on the same card is told that it is busy",
        );
        // Each kind of frame, one after the other.
        let second = Duration::from_millis(1000);
        all(&mut one, Duration::from_millis(300));
        all(&mut two, Duration::from_millis(300));
        let mut body = begin_body(0);
        body.extend([0x15, 2, 0, 0x34, 1]);
        let kinds = [
            (
                "a group's action frame",
                write_action(Address::ALL, ONE, &body),
                false,
                true,
                true,
            ),
            (
                "an action frame for the other",
                write_action(TWO, ONE, &body),
                true,
                true,
                true,
            ),
            (
                "data for the other",
                write_data(TWO, ONE, 1, &[0x60; 1400]),
                true,
                true,
                true,
            ),
            (
                "data for a group",
                write_data(Address([0x33, 0x33, 0, 0, 0, 1]), ONE, 2, &[0x60; 90]),
                false,
                true,
                true,
            ),
            (
                "data for nobody",
                write_data(NOBODY, ONE, 3, &[0x60; 90]),
                true,
                false,
                true,
            ),
            (
                "a frame from another address",
                write_data(TWO, NOBODY, 4, &[0x60; 90]),
                true,
                false,
                false,
            ),
            (
                "a deauthentication",
                [&[0xc0, 0][..], &write_action(TWO, ONE, &body)[2..]].concat(),
                true,
                false,
                false,
            ),
        ];
        for (what, bytes, to_one, heard, on_air) in kinds {
            let start = Instant::now();
            for number in 0..5 {
                one.say(&Order::Send {
                    number,
                    one: to_one,
                    bytes: bytes.clone(),
                });
            }
            let mine = all(&mut one, second);
            let theirs = all(&mut two, Duration::from_millis(100));
            let came: Vec<_> = (theirs.iter())
                .filter_map(|r| match r {
                    Report::Heard {
                        ago,
                        exact,
                        signal,
                        bytes: b,
                    } if b[24..] == bytes[24..] => Some((*ago, *exact, *signal)),
                    _ => None,
                })
                .collect();
            let want = if heard { (5, 0) } else { (0, 5) };
            // The cards here acknowledge for an interface at the address alone, so each comes once.
            let good = outcomes(&mine) == want && (came.len() >= 5) == on_air;
            said.is(
                good,
                &format!(
                    "{what}: 5 sent, (heard, not) {:?}, {} came, the first {:?}, in {:?}",
                    outcomes(&mine),
                    came.len(),
                    came.first(),
                    start.elapsed()
                ),
            );
        }
        // Once a node was heard, a group's data goes to it by its own address.
        for number in 0..5 {
            two.say(&Order::Send {
                number,
                one: false,
                bytes: write_action(Address::ALL, TWO, &body),
            });
        }
        all(&mut one, Duration::from_millis(300));
        all(&mut two, Duration::from_millis(100));
        let group = Address([0x33, 0x33, 0, 0, 0, 0xfb]);
        one.say(&Order::Send {
            number: 0,
            one: false,
            bytes: write_data(group, ONE, 9, &[0x60; 90]),
        });
        let mine = outcomes(&all(&mut one, second));
        let copy = write_data(TWO, ONE, 9, &[0x60; 90]);
        let came = all(&mut two, Duration::from_millis(100));
        let came = came.iter().filter(|r| match r {
            Report::Heard { bytes: b, .. } => b[4..10] == copy[4..10] && b[24..] == copy[24..],
            _ => false,
        });
        let came = came.count();
        said.is(
            mine == (1, 0) && came == 1,
            &format!("a group's data to a node that was heard: (went, not) {mine:?}, {came} came"),
        );
        // More nodes than the card is told of at once, and then the first of them again.
        let mut send = |number: u64, to: Address| {
            one.say(&Order::Send {
                number,
                one: true,
                bytes: write_data(to, ONE, 5, &[0x60; 1400]),
            });
            // One after the other, as frames past the few on their way are left out.
            loop {
                match one.hear(second) {
                    Ok(Some(Report::Sent { number: n, heard })) if n == number => {
                        return Some(heard);
                    }
                    Ok(Some(_)) => {}
                    _ => return None,
                }
            }
        };
        let many = (0..40).map(|n| send(n.into(), Address([2, 0x52, 0x56, 0x47, 1, n])));
        let many = many.filter(|h| *h == Some(false)).count();
        let again = send(40, TWO);
        said.is(
            many == 40 && again == Some(true),
            &format!("40 nodes that aren't there: {many} not heard, and the other: {again:?}"),
        );
        // A guest that sends all it can: each frame has an outcome, and most stay off the air.
        let start = Instant::now();
        all(&mut two, Duration::from_millis(100));
        for number in 100..600 {
            one.say(&Order::Send {
                number,
                one: true,
                bytes: write_data(TWO, ONE, 6, &[0x60; 1400]),
            });
        }
        let mine = outcomes(&all(&mut one, Duration::from_secs(2)));
        let theirs = all(&mut two, Duration::from_millis(100)).len();
        said.is(
            mine.0 + mine.1 == 500 && mine.0 > 0 && mine.1 > 0 && theirs >= mine.0,
            &format!(
                "500 frames at once: (heard, not) {mine:?}, {theirs} came, in {:?}",
                start.elapsed()
            ),
        );
        drop((one, two));
        std::thread::sleep(Duration::from_secs(1));
        nodes(a, b, &mut said);
        said.red
    }

    /// Two whole nodes, each a guest with its end of the link.
    fn nodes(a: &str, b: &str, said: &mut Said) {
        let start = Instant::now();
        let now = || u64::try_from(start.elapsed().as_micros()).unwrap();
        let mut both: Vec<(Guest, Station)> = Vec::new();
        for (socket, address, name, metric) in [(a, ONE, "one", 500), (b, TWO, "two", 600)] {
            let mut guest = Guest::at(socket);
            let Some(Report::Joined(served)) = guest.join(address) else {
                said.is(
                    false,
                    "a node has the radio again, a second after the last guest left it",
                );
                return;
            };
            both.push((guest, Station::new(address, name, metric, served, now())));
        }
        said.is(
            true,
            "both nodes have the radio, a second after the last guests left it",
        );
        let (mut packets, mut given, mut unheard, mut late) = ([0; 2], 0, 0, 0);
        let until = Station::AGREED + 6_000_000;
        let mut next = Station::AGREED + 1_000_000;
        while now() < until {
            for (n, (guest, node)) in both.iter_mut().enumerate() {
                while let Ok(Some(report)) = guest.hear(Duration::ZERO) {
                    match report {
                        Report::Heard {
                            ago,
                            exact,
                            signal,
                            bytes,
                        } => {
                            late = late.max(ago);
                            let at = now().saturating_sub(ago.into());
                            node.end.heard(&bytes, at, exact, signal);
                        }
                        Report::Sent { number, heard } => {
                            unheard += u32::from(!heard);
                            node.end.sent(number, heard);
                        }
                        other => said.is(false, &format!("a node was told {other:?}")),
                    }
                }
                packets[n] += node.turn(now()).len();
                while let Some(send) = node.end.next_frame(now()) {
                    guest.say(&Order::Send {
                        number: send.number,
                        one: send.one.is_some(),
                        bytes: send.bytes,
                    });
                }
            }
            if now() >= next && given < 200 {
                next = now() + 10_000;
                given += 1;
                let at = now();
                both[0].1.end.packet(TWO, &[0x60; 1400], at);
                both[1].1.end.packet(ONE, &[0x60; 1400], at);
            }
            // Reads until something comes, as a guest's process does.
            let wait = Duration::from_micros(500);
            if let Ok(Some(report)) = both[0].0.hear(wait) {
                match report {
                    Report::Heard {
                        ago,
                        exact,
                        signal,
                        bytes,
                    } => {
                        let at = now().saturating_sub(ago.into());
                        both[0].1.end.heard(&bytes, at, exact, signal);
                    }
                    Report::Sent { number, heard } => both[0].1.end.sent(number, heard),
                    _ => {}
                }
            }
        }
        let masters: Vec<_> = both.iter().map(|(_, n)| n.end.time(now()).master).collect();
        let starts: Vec<_> = both.iter().map(|(_, n)| n.end.time(now())).collect();
        let apart = (starts[0].start - starts[1].start).abs() % 65_536;
        let apart = apart.min(65_536 - apart);
        said.is(
            masters == [TWO, TWO],
            &format!("the nodes agree on the master: {masters:?}"),
        );
        said.is(
            apart < 3_000,
            &format!("their slots start {apart} us apart"),
        );
        said.is(
            packets.iter().all(|p| *p >= 195),
            &format!(
                "packets of 1400 bytes that came, of {given} each way: {packets:?}; frames not heard: \
                 {unheard}; the latest reading: {late} us; left out: {:?}",
                both.iter().map(|(_, n)| n.end.counts()).collect::<Vec<_>>()
            ),
        );
    }

    pub fn main() -> ExitCode {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let red = match args.first().map(String::as_str) {
            Some("talk") => talk(&args[1..]),
            Some("hold") => {
                let mut guest = Guest::at(&args[1]);
                let answer = match args.get(2).map(String::as_str) {
                    None => guest.join(ONE),
                    Some("6") => guest.join_on(ONE, Channels::default()),
                    Some(_) => guest.join_on(ONE, Channels::C44),
                };
                println!("TRY held: {answer:?}");
                let held = matches!(answer, Some(Report::Joined(_)));
                if held {
                    let ended = loop {
                        match guest.hear(Duration::from_secs(600)) {
                            Ok(Some(Report::Heard { .. })) => {}
                            other => break other,
                        }
                    };
                    println!("TRY ended: {ended:?}");
                }
                u32::from(!held)
            }
            Some("ask") => {
                let mut guest = Guest::at(&args[1]);
                guest.say(&Order::Which);
                println!("TRY may: {:?}", guest.hear(Duration::from_secs(5)));
                println!("TRY answer: {:?}", guest.join(ONE));
                0
            }
            _ => {
                eprintln!(
                    "usage: reims-vgpu-awdl-radio-try talk SOCKET SOCKET | hold SOCKET [6|44] | \
                     ask SOCKET"
                );
                2
            }
        };
        ExitCode::from(u8::try_from(red).unwrap_or(1))
    }
}
