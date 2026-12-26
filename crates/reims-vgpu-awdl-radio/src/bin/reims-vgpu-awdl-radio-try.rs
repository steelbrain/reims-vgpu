//! reims-vgpu-awdl-radio-try: two guests at once, for a machine with two made-up cards, each with a
//! service of its own. The tests' alone.
//!
//! `talk SOCKET SOCKET` has a guest on each, which send each other every kind of frame, and then
//! two whole nodes that elect a master and exchange packets. `hold SOCKET [6|44|moves]` joins, says `held`, and
//! says how it ended once it does; with a channel as a guest that was told of it when it started, and
//! with `moves` as one whose process takes a move, which ends it too. `ask SOCKET`
//! says which channels the radio may be on, joins and says the answer. `node SOCKET one|two SECONDS` is
//! one of two whole nodes on two computers, started within 20 s of each other: they meet, `one` sends
//! `two` 2 MB, then `two` sends as much back, and each sends a packet to a group twice a second. It
//! ends after SECONDS, and says counts and times, and no address. `flood SOCKET SOCKET` has the first
//! guest send all it can to a node that isn't there, and then to the second, and leave while the card
//! still has some. `as SOCKET ADDRESS` joins at an access point's address, and then sends it data.
//! `reach SOCKET CARD OTHER-CARD
//! HOST-ADDRESS`, as root, has a guest on the first card, and on the second a node that sends the
//! host at that address, and another node, what a client of an access point's would. `moves SOCKET
//! CARD OTHER-CARD [CHANNEL]`, as root, has a guest on the first card and on the second a node that
//! says it is on channel 149 in more slots than on 6, as a Mac may be, or on CHANNEL, that of the
//! host's connection, in all but one: the guest's radio goes there while data flows between the two,
//! waits there for the answer to an offer, and comes back. `looks SOCKET OTHER-CARD [44|149]`, as root,
//! has a guest whose link starts on 149, beside the computer's connection there, and on the other card a
//! node that meets on 6 and 44, or on 149, or none: the radio looks on 6 where it hears nobody, once,
//! and goes by what it hears. `beside SOCKET OTHER-SOCKET HOST-ADDRESS PEER-ADDRESS` has the host use its own
//! connection, on which it has the first address, with a download, an upload and a call: with no
//! guest on the card, with one that sends nothing, and with one that sends all it can to a second on
//! the other card. It ends with 75, and no verdict, where the connection isn't well with no guest:
//! the machine is too busy then. Each line begins with `TRY`; one that begins with `TRY RED` says
//! what is not as it should be, and the program fails.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::disallowed_methods,
    clippy::disallowed_types,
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

/// A node that means harm, on a card of its own.
#[cfg(target_os = "linux")]
mod reach {
    use std::io::ErrorKind;
    use std::net::{Ipv4Addr, UdpSocket};
    use std::process::Command;
    use std::time::{Duration, Instant};

    use reims_vgpu_awdl::Address;
    use reims_vgpu_awdl::frame::{NETWORK, PERIODIC, begin_body, write_action, write_data};
    use reims_vgpu_awdl::service::{Order, Report};
    use reims_vgpu_awdl_radio::kernel::{Wifi, names};
    use reims_vgpu_awdl_radio::packet::{LONGEST, Packets};
    use reims_vgpu_awdl_radio::{radiotap, session};

    use crate::unix::{Guest, NOBODY, ONE, Said, TWO, all};

    /// A data frame that a client at `from` gives the access point at `ap` for `to`: a datagram for
    /// the host's `address` and `port`.
    fn client_s(from: Address, ap: Address, to: Address, address: Ipv4Addr, port: u16) -> Vec<u8> {
        let mut ip = vec![0x45, 0, 0, 36, 0, 0, 0, 0, 64, 17, 0, 0, 198, 51, 100, 77];
        ip.extend(address.octets());
        let sum = ip
            .chunks(2)
            .map(|w| u32::from(u16::from_be_bytes([w[0], w[1]])));
        let sum: u32 = sum.sum();
        let sum = !u16::try_from((sum & 0xffff) + (sum >> 16)).unwrap();
        ip[10..12].copy_from_slice(&sum.to_be_bytes());
        ip.extend(9_u16.to_be_bytes());
        ip.extend(port.to_be_bytes());
        ip.extend([0, 16, 0, 0]);
        ip.extend(*b"reached!");
        let mut frame = vec![0x08, 1, 0, 0];
        for a in [ap, from, to] {
            frame.extend(a.0);
        }
        frame.extend([0, 0, 0xaa, 0xaa, 3, 0, 0, 0, 8, 0]);
        frame.extend(ip);
        frame
    }

    /// Asks the guest for block acknowledgement by a frame with `network` as its third address, and
    /// says how long it took until that was declined.
    fn asks(packets: &Packets, network: Address) -> Option<Duration> {
        let mut frame = vec![session::ACTION, 0, 0, 0];
        for a in [ONE, TWO, network] {
            frame.extend(a.0);
        }
        frame.extend([0, 0, session::CATEGORY, 0, 9, 0x16, 0x10, 0, 0, 0, 0]);
        packets.send(&radiotap::for_one(&frame)).unwrap();
        let start = Instant::now();
        let mut buffer = [0; LONGEST];
        while start.elapsed() < Duration::from_secs(1) {
            while let Some(got) = packets.next(&mut buffer) {
                let frame = radiotap::read(got).unwrap().frame;
                let answer = [session::CATEGORY, 1, 9, 37, 0];
                if frame[4..16] == [TWO.0, ONE.0].concat() && frame[24..].starts_with(&answer) {
                    return Some(start.elapsed());
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        None
    }

    /// The rate, in halves of a Mbit/s, at which the kernel sends a frame for all that names none.
    fn unnamed(packets: &Packets) -> Option<u8> {
        let frame = write_action(Address::ALL, TWO, &begin_body(PERIODIC));
        packets.send(&radiotap::for_one(&frame)).unwrap();
        let start = Instant::now();
        let mut buffer = [0; LONGEST];
        while start.elapsed() < Duration::from_secs(1) {
            while let Some(got) = packets.next(&mut buffer) {
                let got = radiotap::read(got).unwrap();
                if got.sent.is_some() && got.frame[4..16] == [Address::ALL.0, TWO.0].concat() {
                    return got.rate;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        None
    }

    pub fn run(socket: &str, card: u32, other: u32, address: Ipv4Addr) -> u32 {
        let mut said = Said {
            red: 0,
            none: false,
        };
        let mut guest = Guest::at(socket);
        let Some(Report::Joined(served)) = guest.join(ONE) else {
            said.is(false, "the guest has the radio");
            return said.red;
        };
        // It writes to both, so its card knows them.
        for (number, to) in [(0, TWO), (1, NOBODY)] {
            let bytes = write_data(to, ONE, 1, &[0x60; 40]);
            guest.say(&Order::Send {
                number,
                one: true,
                bytes,
            });
        }
        all(&mut guest, Duration::from_millis(500));

        let mut wifi = Wifi::new().unwrap();
        let mhz = if served.channel == 6 {
            2437
        } else {
            5000 + 5 * u32::from(served.channel)
        };
        wifi.group_owner(other, TWO, served.channel, mhz, || false)
            .unwrap();
        let listener = wifi.listener(other, TWO).unwrap();
        let packets = Packets::new().unwrap();
        packets.bind(listener).unwrap();
        let rate = unnamed(&packets);
        said.is(
            rate == Some(radiotap::GROUPS_RATE),
            &format!("the kernel knows the group's basic rates, and sends by the lowest: {rate:?}"),
        );
        for network in [NETWORK, TWO] {
            let declined = asks(&packets, network);
            said.is(
                declined.is_some_and(|after| after < Duration::from_millis(100)),
                &format!("block acknowledgement is declined, after {declined:?}"),
            );
        }
        let host = UdpSocket::bind("0.0.0.0:0").unwrap();
        host.set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let port = host.local_addr().unwrap().port();
        let [owner, _] = names(card);
        // systemd's own setting has the kernel drop what comes from an address of another interface.
        // Not every host has it.
        std::fs::write(format!("/proc/sys/net/ipv4/conf/{owner}/rp_filter"), "0").unwrap();
        let there = wifi.interfaces().unwrap();
        let index = there
            .iter()
            .find(|i| i.name == owner)
            .unwrap()
            .index
            .unwrap();
        let passed = || {
            let of = format!("/sys/class/net/{owner}/statistics/tx_packets");
            std::fs::read_to_string(of)
                .unwrap()
                .trim()
                .parse::<u32>()
                .unwrap()
        };
        // How many datagrams came to the host, and how many frames it passed on.
        let tries = || {
            let before = passed();
            for _ in 0..5 {
                for (to, at) in [
                    (ONE, address),
                    (Address::ALL, Ipv4Addr::BROADCAST),
                    (NOBODY, address),
                ] {
                    let frame = client_s(TWO, ONE, to, at, port);
                    packets.send(&radiotap::for_one(&frame)).unwrap();
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            let (mut came, mut b) = (0, [0; 64]);
            loop {
                match host.recv(&mut b) {
                    Ok(_) => came += 1,
                    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                        break;
                    }
                    Err(e) => panic!("{e}"),
                }
            }
            (came, passed() - before)
        };
        let shut = tries();
        said.is(
            shut == (0, 0),
            &format!("a node reaches neither the host nor another: {shut:?}"),
        );
        // The same without each of the two that see to it, so that it is they that do.
        let open = Command::new("tc")
            .args(["qdisc", "del", "dev", &owner, "clsact"])
            .status();
        assert!(open.unwrap().success());
        let open = tries();
        said.is(
            open.0 >= 5 && open.1 == 0,
            &format!("with the interface open it reaches the host, and no other node: {open:?}"),
        );
        wifi.isolate(index, false).unwrap();
        let together = tries();
        said.is(
            together.1 >= 5,
            &format!("and with the nodes together, the other: {together:?}"),
        );
        said.red
    }
}

/// A node with a Mac's channels, on a card of its own.
#[cfg(target_os = "linux")]
mod moves {
    use std::time::{Duration, Instant};

    use reims_vgpu_awdl::Address;
    use reims_vgpu_awdl::element;
    use reims_vgpu_awdl::frame::{PERIODIC, begin_body, write_action, write_data};
    use reims_vgpu_awdl::sequence::{Sequence, Slots};
    use reims_vgpu_awdl::service::{Order, Report};
    use reims_vgpu_awdl_radio::kernel::{Wifi, names};
    use reims_vgpu_awdl_radio::packet::Packets;
    use reims_vgpu_awdl_radio::radiotap;

    use crate::unix::{Guest, ONE, Said, TWO, all};

    /// The presence frame of a node that is on 6 in 5 slots, on 149 in 7 and on 157 in 4, or, on
    /// its access point's channel `home`, there in all but one.
    fn presence(home: Option<u8>) -> Vec<u8> {
        let mut value = Sequence::one(6, Slots::ALL).bytes();
        let channels = match home {
            None => [[149; 7].as_slice(), &[6; 5], &[157; 4]].concat(),
            Some(home) => [[home; 8].as_slice(), &[6], &[home; 7]].concat(),
        };
        for (slot, channel) in channels.into_iter().enumerate() {
            value[6 + 2 * slot] = channel;
        }
        let mut body = begin_body(PERIODIC);
        element::add(&mut body, element::VERSION, &[0x34, 1]);
        element::add(&mut body, element::SEQUENCE, &value);
        write_action(Address::ALL, TWO, &body)
    }

    /// What came of a while.
    #[derive(Debug, Default)]
    struct Came {
        /// The guest's frames, and those the node acknowledged.
        sent: u64,
        heard: u64,
        /// The node's that the guest heard.
        others: u64,
        moved: Option<u8>,
        after: Duration,
        /// How long the guest heard nothing of the node's at most, to the end too.
        still: Duration,
    }

    /// Both are there for `lasts`, or until the guest's radio moves where `until_moved`, and
    /// exchange data where they `talk`, each frame with the next `number`. `presence` is as the
    /// listener takes it. The node `follows` the guest's radio where that goes.
    fn go(
        guest: &mut Guest,
        packets: &Packets,
        presence: &[u8],
        number: &mut u64,
        talk: bool,
        (lasts, until_moved): (Duration, bool),
        mut follows: impl FnMut(u8),
    ) -> Came {
        let (start, mut came) = (Instant::now(), Came::default());
        let mut last = start;
        for turn in 0.. {
            if start.elapsed() >= lasts {
                break;
            }
            if turn % 10 == 0 {
                let _ = packets.send(presence);
            }
            if talk {
                let count = u16::try_from(*number % 0xffff).unwrap();
                let its = write_data(ONE, TWO, count, &[0x60; 40]);
                let _ = packets.send(&radiotap::for_one(&its));
                guest.say(&Order::Send {
                    number: *number,
                    one: true,
                    bytes: write_data(TWO, ONE, count, &[0x60; 40]),
                });
                (*number, came.sent) = (*number + 1, came.sent + 1);
            }
            for report in all(guest, Duration::from_millis(10)) {
                match report {
                    Report::Sent { heard: true, .. } => came.heard += 1,
                    Report::Heard { bytes, .. } if bytes[4..10] == ONE.0 => {
                        (came.others, came.still) =
                            (came.others + 1, came.still.max(last.elapsed()));
                        last = Instant::now();
                    }
                    // On no slot it is off the card for a moment.
                    Report::Moved(served) if served.slots == Slots::default() => {}
                    Report::Moved(served) => {
                        came.moved = Some(served.channel);
                        follows(served.channel);
                    }
                    _ => {}
                }
            }
            if until_moved && came.moved.is_some() {
                break;
            }
        }
        (came.after, came.still) = (start.elapsed(), came.still.max(last.elapsed()));
        came
    }

    pub fn run(socket: &str, card: u32, other: u32, home: Option<u8>) -> u32 {
        let to = home.unwrap_or(149);
        let mhz = 5000 + 5 * u32::from(to);
        let presence = radiotap::for_all(&presence(home), 0, mhz);
        let mut said = Said {
            red: 0,
            none: false,
        };
        let mut guest = Guest::at(socket);
        let joined = guest.join_and_move(ONE);
        said.is(
            matches!(joined, Some(Report::Joined(served)) if served.channel == 6),
            &format!("it starts on channel 6: {joined:?}"),
        );
        let mut wifi = Wifi::new().unwrap();
        let owner = wifi.group_owner(other, TWO, 6, 2437, || false);
        let owner = owner.unwrap().unwrap();
        let listener = wifi.listener(other, TWO).unwrap();
        let packets = Packets::new().unwrap();
        packets.bind(listener).unwrap();
        let mut number = 0;
        let secs = Duration::from_secs;
        let mut lasts = |talk, lasts, until_moved| {
            go(
                &mut guest,
                &packets,
                &presence,
                &mut number,
                talk,
                (lasts, until_moved),
                |_| (),
            )
        };
        let came = lasts(false, secs(3), false);
        said.is(
            came.moved.is_none(),
            &format!("it stays with no data: {came:?}"),
        );
        let came = lasts(true, secs(10), true);
        said.is(
            came.moved == Some(to) && came.after < Duration::from_secs(3),
            &format!("it goes to channel {to} with data: {came:?}"),
        );
        let on = |wifi: &mut Wifi| {
            let there = wifi.interfaces().unwrap();
            let [name, _] = names(card);
            there.into_iter().find(|i| i.name == name).unwrap().on
        };
        let is = on(&mut wifi);
        said.is(is == [mhz], &format!("the kernel has it there: {is:?}"));
        wifi.stop(owner).unwrap();
        wifi.begin(owner, TWO, to, mhz).unwrap();
        let came = lasts(true, secs(5), false);
        said.is(
            came.heard * 10 >= came.sent * 9 && came.others * 10 >= came.sent * 9,
            &format!("frames go both ways there: {came:?}"),
        );
        let came = lasts(false, secs(20), true);
        said.is(
            came.moved == Some(6) && came.after > Duration::from_secs(3),
            &format!("it comes back once no data flows: {came:?}"),
        );
        let is = on(&mut wifi);
        said.is(is == [2437], &format!("the kernel has it there: {is:?}"));
        wifi.stop(owner).unwrap();
        wifi.begin(owner, TWO, 6, 2437).unwrap();
        // An offer: as many frames as move it, and while the person thinks one now and then, by which
        // the two keep their connection.
        let came = lasts(true, secs(10), true);
        said.is(
            came.moved == Some(to),
            &format!("an offer moves it: {came:?}"),
        );
        wifi.stop(owner).unwrap();
        wifi.begin(owner, TWO, to, mhz).unwrap();
        let mut gone = None;
        for _ in 0..8 {
            gone = gone.or(lasts(false, secs(2), true).moved);
            gone = gone.or(lasts(true, Duration::from_millis(5), false).moved);
        }
        said.is(
            gone.is_none(),
            &format!("it waits there for the answer, 16 s: {gone:?}"),
        );
        let came = lasts(false, secs(20), true);
        said.is(
            came.moved == Some(6) && came.after > Duration::from_secs(3),
            &format!("it comes back once the two say nothing more: {came:?}"),
        );
        wifi.stop(owner).unwrap();
        wifi.begin(owner, TWO, 6, 2437).unwrap();
        // Less than what moves it.
        let came = lasts(true, secs(1), true);
        said.is(
            came.others > 0 && came.heard > 0,
            &format!("and frames go both ways again: {came:?}"),
        );
        said.red
    }

    /// The link starts on 149, beside the computer's connection there, with a node whose channels are
    /// `node`'s ([`presence`]), by its card's channel: on 44 where nodes meet on 6 and 44, a Mac's on
    /// 149, or none at all.
    pub fn looks(socket: &str, other: u32, node: Option<u8>) -> u32 {
        let mut said = Said {
            red: 0,
            none: false,
        };
        let mhz = |channel: u8| match channel {
            6 => 2437,
            c => 5000 + 5 * u32::from(c),
        };
        let mut wifi = Wifi::new().unwrap();
        let packets = Packets::new().unwrap();
        let at = if node == Some(149) { 149 } else { 6 };
        let owner = wifi.group_owner(other, TWO, at, mhz(at), || false);
        let owner = owner.unwrap().unwrap();
        packets.bind(wifi.listener(other, TWO).unwrap()).unwrap();
        let its = if node == Some(149) { None } else { node };
        let presence = radiotap::for_all(&presence(its), 0, 5000);
        // Without a node the card says nothing.
        let presence = if node.is_some() { &presence[..] } else { &[] };
        let mut number = 0;
        let join = || loop {
            // The card may just be tried, or the last guest just gone.
            let mut guest = Guest::at(socket);
            match guest.join_and_move(ONE) {
                Some(Report::Joined(served)) => break (guest, served.channel),
                other => println!("TRY not yet: {other:?}"),
            }
            std::thread::sleep(Duration::from_secs(1));
        };
        let mut lasts = |guest: &mut Guest, talk, seconds, until_moved| {
            let lasts = (Duration::from_secs(seconds), until_moved);
            go(guest, &packets, presence, &mut number, talk, lasts, |to| {
                // A node that listens on several channels in turn is soon on the guest's.
                if node == Some(44) && to == 44 {
                    wifi.stop(owner).unwrap();
                    wifi.begin(owner, TWO, to, mhz(to)).unwrap();
                }
            })
        };
        let (mut guest, starts) = join();
        said.is(starts == 149, &format!("it starts on channel {starts}"));
        if node == Some(149) {
            let came = lasts(&mut guest, false, 10, true);
            // Without a word of the node's it would look on 6 after 3 s.
            said.is(
                came.moved.is_none(),
                &format!("it stays with a node that meets there: {came:?}"),
            );
            return said.red;
        }
        let came = lasts(&mut guest, false, 10, true);
        said.is(
            came.moved == Some(6) && came.after > Duration::from_secs(2),
            &format!("it looks on channel 6 where it heard none: {came:?}"),
        );
        let came = lasts(&mut guest, false, 25, true);
        if node.is_none() {
            said.is(
                came.moved == Some(149) && came.after > Duration::from_secs(15),
                &format!("it goes back where it heard none there either: {came:?}"),
            );
            let came = lasts(&mut guest, false, 10, true);
            said.is(came.moved.is_none(), &format!("and stays: {came:?}"));
            drop(guest);
            let (mut guest, starts) = join();
            let came = lasts(&mut guest, false, 10, true);
            said.is(
                starts == 149 && came.moved.is_none(),
                &format!("the next link starts on channel {starts} and looks no more: {came:?}"),
            );
            return said.red;
        }
        // Without a word of the node's it would go back after 20 s.
        said.is(
            came.moved.is_none(),
            &format!("it stays on 6 with a node that is never on 149: {came:?}"),
        );
        let came = lasts(&mut guest, true, 10, true);
        said.is(
            came.moved == Some(44),
            &format!("data takes it to 44: {came:?}"),
        );
        let came = lasts(&mut guest, true, 5, false);
        said.is(
            came.heard * 10 >= came.sent * 9 && came.others * 10 >= came.sent * 9,
            &format!("frames go both ways there: {came:?}"),
        );
        let came = lasts(&mut guest, false, 20, true);
        said.is(
            came.moved == Some(6),
            &format!("and it goes home to 6 after them: {came:?}"),
        );
        drop(guest);
        let (mut guest, starts) = join();
        let came = lasts(&mut guest, false, 2, true);
        said.is(
            starts == 149 && came.moved == Some(6) && came.after < Duration::from_secs(1),
            &format!("the next link starts on channel {starts} and goes at once: {came:?}"),
        );
        said.red
    }

    /// A file goes on `home` for so many `seconds`, once the radio is there.
    pub fn file(socket: &str, other: u32, home: u8, seconds: u64) -> u32 {
        let mhz = 5000 + 5 * u32::from(home);
        let presence = radiotap::for_all(&presence(Some(home)), 0, mhz);
        let mut said = Said {
            red: 0,
            none: false,
        };
        let mut guest = Guest::at(socket);
        println!("TRY joined: {:?}", guest.join_and_move(ONE));
        let mut wifi = Wifi::new().unwrap();
        let owner = wifi.group_owner(other, TWO, 6, 2437, || false);
        let owner = owner.unwrap().unwrap();
        let listener = wifi.listener(other, TWO).unwrap();
        let packets = Packets::new().unwrap();
        packets.bind(listener).unwrap();
        let mut number = 0;
        let mut at = 6;
        for (lasts, until_moved) in [(10, true), (seconds, false)] {
            let lasts = Duration::from_secs(lasts);
            let came = go(
                &mut guest,
                &packets,
                &presence,
                &mut number,
                true,
                (lasts, until_moved),
                // A node that listens on several channels in turn is soon on the guest's.
                |to| {
                    if to != at {
                        let mhz = if to == 6 {
                            2437
                        } else {
                            5000 + 5 * u32::from(to)
                        };
                        wifi.stop(owner).unwrap();
                        wifi.begin(owner, TWO, to, mhz).unwrap();
                        at = to;
                    }
                },
            );
            said.is(
                came.others > 0 && (!until_moved || came.moved == Some(home)),
                &format!(
                    "a file goes: {came:?}, still: {} ms",
                    came.still.as_millis()
                ),
            );
        }
        said.red
    }
}

/// The host's own connection, in use beside a guest that sends all it can.
#[cfg(target_os = "linux")]
mod beside {
    use std::io::{Read, Write};
    use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, UdpSocket};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use reims_vgpu_awdl::frame::write_data;
    use reims_vgpu_awdl::service::{Order, Report};

    use crate::unix::{Guest, NO_VERDICT, ONE, Said, TWO};

    /// How long the host uses its connection each time.
    const LASTS: Duration = Duration::from_secs(5);
    /// A download's or an upload's bytes in a second: 50 Mbit/s, far less than the card could.
    const RATE: usize = 6_250_000;
    /// The same in Mbit/s.
    const NORMAL: f64 = 50.0;
    /// How often each side of a call sends, and how much.
    const CALL: Duration = Duration::from_millis(20);
    const VOICE: usize = 172;
    /// How long a download or an upload may stand still before the connection counts as gone.
    const STILL: Duration = Duration::from_secs(10);
    /// How much longer than with no guest beside it nothing may come at most.
    const STANDS: Duration = Duration::from_millis(100);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Load {
        Download,
        Upload,
        Call,
    }

    /// What came of one use of the connection.
    #[derive(Clone, Copy, Debug, Default)]
    struct Came {
        /// The Mbit/s that came of a download or an upload.
        mbits: f64,
        /// A call's packets that did not come.
        lost: usize,
        /// How long 99 of 100 of them were under way at most.
        delay: Duration,
        /// How long nothing came at most.
        still: Duration,
    }

    /// Sends at the rate for as long as the load lasts.
    fn writes(mut stream: TcpStream) {
        let (start, mut sent, bytes) = (Instant::now(), 0, [0x60; 1400]);
        while start.elapsed() < LASTS {
            let millis = usize::try_from(start.elapsed().as_millis()).unwrap();
            while sent < millis * RATE / 1000 && start.elapsed() < LASTS {
                // Where the connection stands still for too long, what comes on the other side says so.
                if stream.write_all(&bytes).is_err() {
                    return;
                }
                sent += bytes.len();
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// What comes while the load lasts. The other side may have begun a little later, and is let
    /// write to its end, but not to stand still for longer than a connection may.
    fn reads(mut stream: TcpStream) -> Came {
        let (start, mut came, mut b) = (Instant::now(), 0, vec![0; 65536]);
        let (mut last, mut still) = (start, Duration::ZERO);
        loop {
            let n = stream.read(&mut b).unwrap_or(0);
            still = still.max(last.elapsed());
            last = Instant::now();
            match n {
                0 => break,
                n if start.elapsed() < LASTS => came += u32::try_from(n).unwrap(),
                _ => {}
            }
        }
        Came {
            mbits: f64::from(came) * 8.0 / 1e6 / LASTS.as_secs_f64(),
            still,
            ..Came::default()
        }
    }

    /// One side's packets to the other, each with its number and when it went. How many didn't come,
    /// how long the others took, and how long none came at most.
    fn one_way(from: &UdpSocket, to: &UdpSocket) -> (usize, Vec<Duration>, Duration) {
        let start = Instant::now();
        let all = u32::try_from(LASTS.as_millis() / CALL.as_millis()).unwrap();
        to.set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        std::thread::scope(|s| {
            s.spawn(|| {
                for n in 0..all {
                    std::thread::sleep((CALL * n).saturating_sub(start.elapsed()));
                    let mut packet = [0; VOICE];
                    let at = u64::try_from(start.elapsed().as_micros()).unwrap();
                    packet[..8].copy_from_slice(&at.to_le_bytes());
                    // One that the kernel has no room for is lost, as on the way.
                    let _ = from.send(&packet);
                }
            });
            let (mut took, mut b) = (Vec::new(), [0; VOICE]);
            let (mut last, mut still) = (start, Duration::ZERO);
            while start.elapsed() < LASTS + Duration::from_secs(1)
                && took.len() < usize::try_from(all).unwrap()
            {
                if to.recv(&mut b).is_ok() {
                    let at = u64::from_le_bytes(b[..8].try_into().unwrap());
                    took.push(start.elapsed().saturating_sub(Duration::from_micros(at)));
                    still = still.max(last.elapsed());
                    last = Instant::now();
                }
            }
            (usize::try_from(all).unwrap() - took.len(), took, still)
        })
    }

    /// The host at `own` uses its connection with `peer`.
    fn uses(load: Load, own: IpAddr, peer: IpAddr) -> Came {
        let at = |address| SocketAddr::new(address, 0);
        if load == Load::Call {
            let (a, b) = (
                UdpSocket::bind(at(own)).unwrap(),
                UdpSocket::bind(at(peer)).unwrap(),
            );
            a.connect(b.local_addr().unwrap()).unwrap();
            b.connect(a.local_addr().unwrap()).unwrap();
            let [there, back] = std::thread::scope(|s| {
                [s.spawn(|| one_way(&a, &b)), s.spawn(|| one_way(&b, &a))]
                    .map(|t| t.join().unwrap())
            });
            let mut took = [there.1, back.1].concat();
            took.sort_unstable();
            let delay = took.get(took.len() * 99 / 100).copied();
            return Came {
                lost: there.0 + back.0,
                delay: delay.unwrap_or(Duration::MAX),
                still: there.2.max(back.2),
                ..Came::default()
            };
        }
        let listener = TcpListener::bind(at(peer)).unwrap();
        let its = TcpStream::connect_timeout(&listener.local_addr().unwrap(), STILL).unwrap();
        assert_eq!(its.local_addr().unwrap().ip(), own, "the way it goes");
        let (far, _) = listener.accept().unwrap();
        for side in [&its, &far] {
            side.set_read_timeout(Some(STILL)).unwrap();
            side.set_write_timeout(Some(STILL)).unwrap();
        }
        let (from, to) = if load == Load::Download {
            (far, its)
        } else {
            (its, far)
        };
        std::thread::scope(|s| {
            s.spawn(|| writes(from));
            reads(to)
        })
    }

    /// Two guests, of which the first sends the second all it can while it `floods`.
    struct Guests {
        floods: AtomicBool,
        /// Whether the second is there in five slots of 16 alone, in which the first sends, and since
        /// when the slots are counted.
        seldom: AtomicBool,
        start: Instant,
        ends: AtomicBool,
        /// When the card said of each frame that it was heard.
        heard: Mutex<Vec<Instant>>,
        /// How many of them the second got, and how many no node heard.
        got: Mutex<(usize, usize)>,
    }

    /// Has both guests stop once it goes, also where a check panics: they are waited for before its
    /// words are the program's end.
    struct Ends<'a>(&'a AtomicBool);

    impl Drop for Ends<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    /// A slot, of which an AWDL node says for 16 in turn where it is.
    const SLOT: Duration = Duration::from_micros(65_536);
    const THERE: u32 = 5;

    impl Guests {
        /// Whether the first sends now.
        fn is_there(&self) -> bool {
            let slot = self.start.elapsed().as_micros() / SLOT.as_micros() % 16;
            !self.seldom.load(Ordering::Relaxed) || slot < u128::from(THERE)
        }

        /// The first. It has as many frames with the service at once as a guest's end gives.
        fn sends(&self, mut one: Guest) {
            let (mut number, mut back) = (0, 0);
            while !self.ends.load(Ordering::Relaxed) {
                while self.floods.load(Ordering::Relaxed) && self.is_there() && number < back + 16 {
                    let count = u16::try_from(number % 0xffff).unwrap();
                    let bytes = write_data(TWO, ONE, count, &[0x60; 1400]);
                    one.say(&Order::Send {
                        number,
                        one: true,
                        bytes,
                    });
                    number += 1;
                }
                match one.hear(Duration::from_millis(1)) {
                    Ok(Some(Report::Sent { heard, .. })) => {
                        back += 1;
                        if heard {
                            self.heard.lock().unwrap().push(Instant::now());
                        } else {
                            self.got.lock().unwrap().1 += 1;
                        }
                    }
                    Ok(_) => {}
                    Err(()) => panic!("the first guest lost its radio"),
                }
            }
        }

        fn gets(&self, mut two: Guest) {
            while !self.ends.load(Ordering::Relaxed) {
                match two.hear(Duration::from_millis(50)) {
                    Ok(Some(Report::Heard { bytes, .. })) if bytes[4..10] == TWO.0 => {
                        self.got.lock().unwrap().0 += 1;
                    }
                    Ok(_) => {}
                    Err(()) => panic!("the second guest lost its radio"),
                }
            }
        }

        /// The first's frames in a second that were heard, from `from` for `lasts`.
        fn rate(&self, from: Instant, lasts: Duration) -> f64 {
            let heard = self.heard.lock().unwrap();
            let there = heard
                .iter()
                .filter(|at| **at >= from && **at < from + lasts);
            f64::from(u32::try_from(there.count()).unwrap()) / lasts.as_secs_f64()
        }
    }

    /// The use of the connection beside a guest that sends all it can: from before, or, for a call,
    /// from in the middle of it.
    fn beside(
        guests: &Guests,
        load: Load,
        plain: Came,
        own: IpAddr,
        peer: IpAddr,
        said: &mut Said,
    ) {
        let ms = Duration::from_millis;
        guests.floods.store(true, Ordering::Relaxed);
        std::thread::sleep(ms(5000));
        let began = Instant::now();
        let came = uses(load, own, peer);
        let ended = Instant::now();
        std::thread::sleep(ms(4500));
        guests.floods.store(false, Ordering::Relaxed);
        // The card has time to say of the last.
        std::thread::sleep(ms(1500));
        // A machine that is busy for a moment slows a rate and never raises it, so the higher of the
        // two is what the guest has alone.
        let alone = [began.checked_sub(ms(2000)).unwrap(), ended + ms(2000)];
        let [before, after] = alone.map(|from| guests.rate(from, ms(2000)));
        let alone = before.max(after);
        let of = |from: Instant, lasts| guests.rate(from, lasts) / alone;
        let steps = (0..10).map(|n| (of(began + ms(100) * n, ms(100)) * 100.0).round());
        println!(
            "TRY {load:?}: {before:.0} frames a second alone before it and {after:.0} after it, and in \
             each 100 ms of it, in % of the more: {:?}",
            steps.collect::<Vec<_>>()
        );
        let after = (0..45).map(|n| (of(ended + ms(100) * n, ms(100)) * 100.0).round());
        println!("TRY after its end: {:?}", after.collect::<Vec<_>>());
        // Half of the air is five ninths of nine tenths of it.
        let during = of(began + ms(300), ended.duration_since(began) - ms(300));
        said.is(
            (0.48..0.62).contains(&during),
            &format!("{load:?}: the guest has five ninths of before from 300 ms on: {during:.2}"),
        );
        let most = (3..48).map(|n| of(began + ms(100) * n, ms(500)));
        let most = most.fold(0.0, f64::max);
        said.is(
            most < 0.68,
            &format!("{load:?}: and no more in any half second: {most:.2}"),
        );
        let (still, again) = (of(ended, ms(800)), of(ended + ms(2000), ms(2000)));
        said.is(
            still < 0.64 && again > 0.9,
            &format!("{load:?}: for 1 s more, and then as before: {still:.2}, {again:.2}"),
        );
        as_before(
            load,
            plain,
            came,
            "beside a guest that sends all it can",
            said,
        );
        // The same again, with the guest's start in the middle.
        if load == Load::Call {
            let came = std::thread::scope(|s| {
                let host = s.spawn(|| uses(load, own, peer));
                std::thread::sleep(ms(1500));
                guests.floods.store(true, Ordering::Relaxed);
                let began = Instant::now();
                let came = host.join().unwrap();
                (began, came)
            });
            guests.floods.store(false, Ordering::Relaxed);
            as_before(load, plain, came.1, "as a guest begins to send", said);
            // Its share, and 20 ms of air at once.
            let first = of(came.0, ms(100));
            said.is(
                first < 0.9,
                &format!(
                    "a guest that begins to send in a call has {first:.2} in its first 100 ms"
                ),
            );
            seldom(guests, alone, own, peer, said);
            idle(guests, alone, own, peer, said);
        }
    }

    /// The first's frames to a node that is there in five slots of 16, with the connection quiet and
    /// with a call on it, as a part of what the air has room for in those. The first has `alone`
    /// frames a second in nine tenths of the air.
    fn seldom(guests: &Guests, alone: f64, own: IpAddr, peer: IpAddr, said: &mut Said) {
        let turns = SLOT * 16 * 4;
        let most = alone / 0.9 * f64::from(THERE) / 16.0;
        guests.seldom.store(true, Ordering::Relaxed);
        std::thread::sleep(Duration::from_secs(2));
        guests.floods.store(true, Ordering::Relaxed);
        std::thread::sleep(Duration::from_secs(1));
        let quiet = Instant::now();
        std::thread::sleep(turns);
        let call = Instant::now() + Duration::from_millis(300);
        let _ = uses(Load::Call, own, peer);
        guests.floods.store(false, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(500));
        guests.seldom.store(false, Ordering::Relaxed);
        let [quiet, call] = [quiet, call].map(|from| guests.rate(from, turns));
        let what = format!(
            "a node there in {THERE} slots of 16 gets {quiet:.0} frames a second, {call:.0} beside a \
             call, where the air has room for {most:.0}"
        );
        let good = quiet >= most * 0.97 && (0.45..0.65).contains(&(call / most));
        said.is(good, &what);
    }

    /// What a computer sends that nobody uses costs the guest nothing: a packet every 150 ms, and 12
    /// at once every 1.5 s.
    fn idle(guests: &Guests, alone: f64, own: IpAddr, peer: IpAddr, said: &mut Said) {
        let ms = Duration::from_millis;
        std::thread::sleep(ms(1500));
        guests.floods.store(true, Ordering::Relaxed);
        std::thread::sleep(ms(1000));
        let socket = UdpSocket::bind(SocketAddr::new(own, 0)).unwrap();
        let to = UdpSocket::bind(SocketAddr::new(peer, 0)).unwrap();
        socket.connect(to.local_addr().unwrap()).unwrap();
        let began = Instant::now();
        for n in 0..40 {
            for _ in 0..if n % 10 == 5 { 12 } else { 1 } {
                socket.send(&[0; VOICE]).unwrap();
            }
            std::thread::sleep(ms(150));
        }
        let lasts = began.elapsed();
        guests.floods.store(false, Ordering::Relaxed);
        std::thread::sleep(ms(500));
        let of = guests.rate(began, lasts) / alone;
        said.is(
            of > 0.97,
            &format!("beside a computer that nobody uses the guest has all it had: {of:.2}"),
        );
    }

    fn as_before(load: Load, plain: Came, came: Came, when: &str, said: &mut Said) {
        let good = came.mbits >= plain.mbits * 0.95
            && came.lost <= plain.lost
            && came.delay <= plain.delay + Duration::from_millis(10)
            && came.still <= plain.still + STANDS;
        said.is(good, &format!("{load:?} {when}: {came:?}"));
    }

    /// Whether the connection is well with no guest beside it. A machine that is too busy stops the
    /// made-up air by itself, with none of the service's interfaces on the card, and then nothing
    /// that comes beside a guest says anything of the service.
    fn is_well(load: Load, own: IpAddr, peer: IpAddr) -> bool {
        let came = uses(load, own, peer);
        println!("TRY {load:?} with no guest: {came:?}");
        came.still <= STANDS && (load == Load::Call || came.mbits >= NORMAL / 2.0)
    }

    /// What is red, or [`NO_VERDICT`] where the machine is too busy for one.
    pub fn run(sockets: [&str; 2], own: IpAddr, peer: IpAddr) -> u32 {
        let mut said = Said {
            red: 0,
            none: false,
        };
        let loads = [Load::Download, Load::Upload, Load::Call];
        if !loads.into_iter().all(|load| is_well(load, own, peer)) {
            println!("TRY no verdict: this machine is too busy for the made-up air");
            return NO_VERDICT;
        }
        let [mut one, mut two] = sockets.map(Guest::at);
        let joined = [one.join(ONE), two.join(TWO)];
        let both = joined.iter().all(|j| matches!(j, Some(Report::Joined(_))));
        said.is(both, &format!("both have a radio: {joined:?}"));
        if !both {
            return said.red;
        }
        let guests = Guests {
            floods: AtomicBool::new(false),
            start: Instant::now(),
            seldom: AtomicBool::new(false),
            ends: AtomicBool::new(false),
            heard: Mutex::default(),
            got: Mutex::default(),
        };
        std::thread::scope(|s| {
            let _ends = Ends(&guests.ends);
            s.spawn(|| guests.sends(one));
            s.spawn(|| guests.gets(two));
            let plain = loads.map(|load| uses(load, own, peer));
            for (load, came) in loads.into_iter().zip(plain) {
                println!("TRY {load:?} beside a guest that sends nothing: {came:?}");
            }
            said.is(
                plain[..2].iter().all(|p| p.mbits > 45.0) && plain[2].lost == 0,
                "the connection carries each",
            );
            for (load, plain) in loads.into_iter().zip(plain) {
                beside(&guests, load, plain, own, peer, &mut said);
            }
        });
        let heard = guests.heard.lock().unwrap().len();
        let (got, lost) = *guests.got.lock().unwrap();
        said.is(
            got * 100 >= heard * 99 && lost * 100 <= heard,
            &format!("the guest's frames: {heard} heard, {lost} not, and the other got {got}"),
        );
        said.red
    }
}

#[cfg(unix)]
mod unix {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::process::ExitCode;
    use std::time::{Duration, Instant};
    #[cfg(target_os = "linux")]
    use std::time::{SystemTime, UNIX_EPOCH};

    use reims_vgpu_awdl::Address;
    use reims_vgpu_awdl::frame::{LONGEST_PACKET, begin_body, write_action, write_data};
    use reims_vgpu_awdl::service::{Channels, Inbox, Order, Report};
    use reims_vgpu_awdl::station::Station;

    /// The program's end where it can't tell.
    pub const NO_VERDICT: u32 = 75;
    pub const ONE: Address = Address([2, 0x52, 0x56, 0x47, 0, 1]);
    pub const TWO: Address = Address([2, 0x52, 0x56, 0x47, 0, 2]);
    pub const NOBODY: Address = Address([2, 0x52, 0x56, 0x47, 0, 9]);

    pub struct Guest {
        stream: UnixStream,
        inbox: Inbox,
    }

    impl Guest {
        pub fn at(socket: &str) -> Guest {
            let stream = UnixStream::connect(socket).expect("the service's socket");
            Guest {
                stream,
                inbox: Inbox::default(),
            }
        }

        /// False once the service is gone.
        pub fn say(&mut self, order: &Order) -> bool {
            self.stream.write_all(&order.bytes()).is_ok()
        }

        /// The next report within `wait`, None where none comes, and `Err` once the service is gone.
        pub fn hear(&mut self, wait: Duration) -> Result<Option<Report>, ()> {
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
        pub fn join(&mut self, address: Address) -> Option<Report> {
            self.say(&Order::Which);
            let Ok(Some(Report::May(told))) = self.hear(Duration::from_secs(5)) else {
                return None;
            };
            self.join_on(address, told.channels)
        }

        /// The same for a guest whose process takes a move.
        #[cfg(target_os = "linux")]
        pub fn join_and_move(&mut self, address: Address) -> Option<Report> {
            self.join_on(address, Channels::ALL.and_moves())
        }

        fn join_on(&mut self, address: Address, channels: Channels) -> Option<Report> {
            self.say(&Order::Join(address, channels));
            self.hear(Duration::from_secs(15)).ok().flatten()
        }
    }

    pub struct Said {
        pub red: u32,
        /// Whether something was not measured, as the machine was too busy for it.
        pub none: bool,
    }

    impl Said {
        pub fn is(&mut self, good: bool, what: &str) {
            println!("TRY {} {what}", if good { "ok:" } else { "RED:" });
            self.red += u32::from(!good);
        }
    }

    /// A guest as our macOS driver is one: where it has no link, or no longer, it asks again, five
    /// seconds later and twice as long after each further no (guest/wlan/src/RwlnAwdl.hpp,
    /// `rwlnAwdlAgainMs`). Each word has the time, in milliseconds since 1970.
    #[cfg(target_os = "linux")]
    fn stay(socket: &str, seconds: u64) -> u32 {
        let at = || SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let end = Instant::now() + Duration::from_secs(seconds);
        let left = || end.saturating_duration_since(Instant::now());
        let mut noes = 0;
        while !left().is_zero() {
            let mut guest = Guest::at(socket);
            match guest.join_and_move(ONE) {
                Some(Report::Joined(served)) => {
                    println!("TRY on {} on channel {}", at().as_millis(), served.channel);
                    noes = 0;
                    let mut away = false;
                    while let Ok(Some(report)) = guest.hear(left()) {
                        match report {
                            Report::Heard { .. } | Report::Sent { .. } => {}
                            // On no slot, as the host joins a network.
                            Report::Moved(served) if served.slots.none() => {
                                println!("TRY away {}", at().as_millis());
                                away = true;
                            }
                            Report::Moved(served) => {
                                let what = if away { "back" } else { "moved" };
                                let channel = served.channel;
                                println!("TRY {what} {} on channel {channel}", at().as_millis());
                                away = false;
                            }
                            _ => break,
                        }
                    }
                    println!("TRY off {}", at().as_millis());
                }
                other => println!("TRY no {} {other:?}", at().as_millis()),
            }
            std::thread::sleep(Duration::from_secs(5 << noes.min(4)).min(left()));
            noes += 1;
        }
        0
    }

    /// Everything a guest hears for a while.
    pub fn all(guest: &mut Guest, wait: Duration) -> Vec<Report> {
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

    /// The longest body of an action frame for one node that a listener sends: it takes its MTU,
    /// 2304 bytes at most, and 14 more, of which the radiotap header has 10 and the frame's head 24.
    const LONGEST_ACTION: usize = 2304 + 14 - 10 - 24;

    /// An action frame's body of `len` bytes, most of them in one element.
    fn long_body(len: usize) -> Vec<u8> {
        let mut body = begin_body(0);
        body.extend([0x15, 2, 0, 0x34, 1, 0xdd]);
        let more = len - body.len() - 2;
        body.extend(u16::try_from(more).unwrap().to_le_bytes());
        body.resize(len, 0);
        body
    }

    fn talk(sockets: &[String]) -> u32 {
        let mut said = Said {
            red: 0,
            none: false,
        };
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
                "data for the other, the longest the link carries",
                write_data(TWO, ONE, 1, &[0x60; LONGEST_PACKET]),
                true,
                true,
                true,
            ),
            (
                "data a byte longer",
                write_data(TWO, ONE, 1, &[0x60; LONGEST_PACKET + 1]),
                true,
                false,
                false,
            ),
            (
                "an action frame for the other, the longest a listener sends",
                write_action(TWO, ONE, &long_body(LONGEST_ACTION)),
                true,
                true,
                true,
            ),
            (
                "an action frame a byte longer",
                write_action(TWO, ONE, &long_body(LONGEST_ACTION + 1)),
                true,
                false,
                false,
            ),
            (
                "data for a group, with no node heard yet",
                write_data(Address([0x33, 0x33, 0, 0, 0, 1]), ONE, 2, &[0x60; 90]),
                false,
                false,
                false,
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
            // A node that acknowledges none gets no more after the first few.
            let least = if heard { 5 } else { 1 };
            let good = outcomes(&mine) == want && (came.len() >= least) == on_air;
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
        // One that would keep everyone else silent for 32 ms.
        let mut long = write_data(TWO, ONE, 10, &[0x60; 90]);
        long[2..4].copy_from_slice(&0x7fff_u16.to_le_bytes());
        let end = long[24..].to_vec();
        one.say(&Order::Send {
            number: 0,
            one: true,
            bytes: long,
        });
        all(&mut one, second);
        let came = all(&mut two, Duration::from_millis(100));
        let came = came.iter().find_map(|r| match r {
            Report::Heard { bytes: b, .. } if b[24..] == end => Some([b[2], b[3]]),
            _ => None,
        });
        said.is(
            came.is_some_and(|silent| silent != [0xff, 0x7f]),
            &format!("a frame that asks for silence came with {came:?}"),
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
        // No faster than the card is told of new ones.
        let mut send = |number: u64, to: Address| {
            std::thread::sleep(Duration::from_millis(80));
            send(number, to)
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
        if said.red == 0 && said.none {
            return NO_VERDICT;
        }
        said.red
    }

    /// A guest that takes the place of the access point at `address`, and one that writes to it.
    fn as_another(socket: &str, address: &str) -> u32 {
        let mut said = Said {
            red: 0,
            none: false,
        };
        let bytes = address.split(':').map(|b| u8::from_str_radix(b, 16));
        let bytes: Vec<u8> = bytes.collect::<Result<_, _>>().expect("an address");
        let address = Address(bytes.try_into().expect("an address"));
        let answer = Guest::at(socket).join(address);
        said.is(
            answer == Some(Report::Refused),
            &format!("a guest at an access point's address: {answer:?}"),
        );
        let mut guest = Guest::at(socket);
        let joined = guest.join(ONE);
        said.is(
            matches!(joined, Some(Report::Joined(_))),
            &format!("at its own: {joined:?}"),
        );
        for number in 0..5 {
            guest.say(&Order::Send {
                number,
                one: true,
                bytes: write_data(address, ONE, 1, &[0x60; 90]),
            });
        }
        let mine = outcomes(&all(&mut guest, Duration::from_secs(1)));
        said.is(
            mine == (0, 5),
            &format!("data for the access point: (heard, not) {mine:?}"),
        );
        said.red
    }

    /// A guest that sends all it can.
    fn flood(sockets: &[String]) -> u32 {
        let mut said = Said {
            red: 0,
            none: false,
        };
        let [a, b] = sockets else {
            panic!("two sockets")
        };
        let (mut one, mut two) = (Guest::at(a), Guest::at(b));
        let joined = [one.join(ONE), two.join(TWO)];
        if !joined.iter().all(|j| matches!(j, Some(Report::Joined(_)))) {
            said.is(false, &format!("both have a radio: {joined:?}"));
            return said.red;
        }
        let to = |to: Address| move |r: &Report| matches!(r, Report::Heard { bytes, .. } if bytes[4..10] == to.0);
        let send = |guest: &mut Guest, number: u64, to: Address| {
            guest.say(&Order::Send {
                number,
                one: true,
                bytes: write_data(to, ONE, 1, &[0x60; 1400]),
            })
        };
        all(&mut two, Duration::from_millis(200));
        // As many at once as a guest's end gives, and the next as each comes back.
        let end = Instant::now() + Duration::from_secs(5);
        let (mut number, mut back) = (0, 0);
        let mut came = Vec::new();
        while Instant::now() < end {
            while number < back + 16 {
                send(&mut one, number, NOBODY);
                number += 1;
            }
            if let Ok(Some(Report::Sent { heard, .. })) = one.hear(Duration::from_millis(1)) {
                assert!(!heard);
                back += 1;
            }
            came.extend(two.hear(Duration::from_micros(100)).ok().flatten());
        }
        let out = came.iter().filter(|r| to(NOBODY)(r)).count();
        // The first ones, and then five each second.
        said.is(
            (10..=60).contains(&out) && back > 200,
            &format!("a node that isn't there: {back} frames for it, {out} on the air in 5 s"),
        );
        for number in number..number + 500 {
            send(&mut one, number, TWO);
        }
        // What the second heard while the first still sent, which waits to be read, is not after.
        let read = Instant::now();
        while read.elapsed() < Duration::from_millis(1) {
            let _ = two.hear(Duration::ZERO);
        }
        // At once, with most of them still on their way.
        drop(one);
        let left = Instant::now();
        let (mut after, mut last) = (0, Duration::ZERO);
        while left.elapsed() < Duration::from_secs(3) {
            if let Ok(Some(r)) = two.hear(Duration::from_millis(50))
                && to(TWO)(&r)
            {
                (after, last) = (after + 1, left.elapsed());
            }
        }
        said.is(
            after <= 64 && last < Duration::from_millis(500),
            &format!("a guest that leaves as it sends: {after} frames after, the last at {last:?}"),
        );
        said.red
    }

    /// How long each of a node's action frames took from its writing, by the program's one clock, until
    /// the other node's radio had it. A node sets its clock by that as if it were next to none, as the
    /// frames of both say when they were written alone.
    #[derive(Default)]
    struct Ways {
        written: std::collections::VecDeque<(Vec<u8>, u64)>,
        /// Those of the last frames, the newest last.
        last: std::collections::VecDeque<u64>,
    }

    impl Ways {
        /// A node's clock goes a quarter of the way with each frame: eight take it from 3 ms to 0.3.
        const FRAMES: usize = 8;
        const SHORT: u64 = 1_000;

        fn wrote(&mut self, frame: &[u8], now: u64) {
            self.written.push_back((frame[24..].to_vec(), now));
            if self.written.len() > 400 {
                self.written.pop_front();
            }
        }

        fn heard(&mut self, frame: &[u8], at: u64) {
            let its = |(body, _): &(Vec<u8>, u64)| frame.get(24..) == Some(body);
            if let Some((_, written)) = self.written.iter().find(|w| its(w)) {
                self.last.push_back(at.saturating_sub(*written));
                if self.last.len() > Ways::FRAMES {
                    self.last.pop_front();
                }
            }
        }

        fn longest(&self) -> u64 {
            self.last.iter().copied().max().unwrap_or(0)
        }

        fn short(&self) -> bool {
            self.last.len() == Ways::FRAMES && self.longest() < Ways::SHORT
        }
    }

    /// How far apart the slots of two nodes may be, in microseconds.
    const CLOSE: i64 = 3_000;

    /// How long two nodes' slots were further apart than nodes allow, by the two nodes' own clocks, and
    /// what was lost meanwhile.
    #[derive(Default)]
    struct Off {
        since: Option<u64>,
        all: u64,
        longest: u64,
        most: i64,
        unheard: u32,
    }

    impl Off {
        fn add(&mut self, apart: i64, now: u64, unheard: u32) {
            if apart >= CLOSE {
                let since = *self.since.get_or_insert(now);
                self.longest = self.longest.max(now - since);
                self.most = self.most.max(apart);
                self.unheard += unheard;
            } else if let Some(since) = self.since.take() {
                self.all += now - since;
            }
        }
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
        // The first follows the second, whose metric is higher. On a busy machine that one's frames may
        // be late, and the first's clock with them: it is looked at once they are not.
        let (mut ways, mut then) = (Ways::default(), None);
        let apart = |both: &[(Guest, Station)]| {
            let of = |n: usize| both[n].1.end.time(now()).start;
            let apart = (of(0) - of(1)).abs() % 65_536;
            apart.min(65_536 - apart)
        };
        let (mut off, mut told) = (Off::default(), 0);
        while now() < until || !ways.short() && now() < until + 30_000_000 {
            if now() >= Station::AGREED + 1_000_000 {
                off.add(apart(&both), now(), unheard - told);
            }
            told = unheard;
            if now() >= until && then.is_none() {
                then = Some((apart(&both), ways.longest()));
            }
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
                            if n == 0 {
                                ways.heard(&bytes, at);
                            }
                            node.end.heard(&bytes, at, exact, signal);
                        }
                        Report::Sent { number, heard } => {
                            unheard += u32::from(!heard);
                            node.end.sent(number, heard, now());
                        }
                        other => said.is(false, &format!("a node was told {other:?}")),
                    }
                }
                packets[n] += node.turn(now()).len();
                while let Some(send) = node.end.next_frame(now()) {
                    if n == 1 {
                        ways.wrote(&send.bytes, now());
                    }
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
                for (of, to) in [(0, TWO), (1, ONE)] {
                    let took = both[of].1.end.packet(to, &[0x60; LONGEST_PACKET], at);
                    assert!(took.is_ok(), "the queue has room for them all");
                }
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
                        ways.heard(&bytes, at);
                        both[0].1.end.heard(&bytes, at, exact, signal);
                    }
                    Report::Sent { number, heard } => both[0].1.end.sent(number, heard, now()),
                    _ => {}
                }
            }
        }
        let masters: Vec<_> = both.iter().map(|(_, n)| n.end.time(now()).master).collect();
        let apart = apart(&both);
        said.is(
            masters == [TWO, TWO],
            &format!("the nodes agree on the master: {masters:?}"),
        );
        let mut what = format!(
            "their slots start {apart} us apart, where the last frames were heard {} us after they were \
             written at most",
            ways.longest()
        );
        if let Some((apart, way)) = then {
            let ago = now().saturating_sub(until) / 1000;
            what = format!("{what}; {ago} ms before that, {apart} us apart, where it was {way}");
        }
        off.add(0, now(), 0);
        println!(
            "TRY {CLOSE} us or more apart for {} ms of {}, for {} at once at most, and by {} us; {} frames \
             not heard meanwhile",
            off.all / 1000,
            (now() - Station::AGREED) / 1000 - 1000,
            off.longest / 1000,
            off.most,
            off.unheard
        );
        if ways.short() {
            said.is(apart < CLOSE, &what);
        } else {
            println!("TRY not measured, as this machine is too busy: {what}");
            said.none = true;
        }
        said.is(
            packets.iter().all(|p| *p >= 195),
            &format!(
                "packets of {LONGEST_PACKET} bytes that came, of {given} each way: {packets:?}; frames not heard: \
                 {unheard}; the latest reading: {late} us; left out: {:?}",
                both.iter().map(|(_, n)| n.end.counts()).collect::<Vec<_>>()
            ),
        );
    }

    /// The packets of one way's 2 MB, and the bytes of each.
    const BULK: u16 = 1429;
    const LONG: usize = LONGEST_PACKET;
    /// The kinds of packets, in their second byte.
    const TO_ONE: u8 = 1;
    const TO_ALL: u8 = 2;

    /// One kind of the other node's packets.
    #[derive(Default)]
    struct Came {
        numbers: BTreeSet<u16>,
        twice: u32,
        first: u64,
        last: u64,
    }

    impl Came {
        fn one(&mut self, number: u16, now: u64) {
            if self.numbers.is_empty() {
                self.first = now;
            }
            self.last = now;
            self.twice += u32::from(!self.numbers.insert(number));
        }

        /// Of how many it is, by the numbers of the first and the last.
        fn of(&self) -> usize {
            let ends = self.numbers.first().zip(self.numbers.last());
            ends.map_or(0, |(a, b)| usize::from(b - a) + 1)
        }
    }

    fn numbered(kind: u8, number: u16, len: usize) -> Vec<u8> {
        let mut p = vec![0x60; len];
        p[1] = kind;
        p[2..4].copy_from_slice(&number.to_le_bytes());
        p
    }

    /// One whole node, whose other is on another computer. Nodes of strangers may be near.
    fn node(socket: &str, is_one: bool, seconds: u64) -> u32 {
        let mut said = Said {
            red: 0,
            none: false,
        };
        let start = Instant::now();
        let now = || u64::try_from(start.elapsed().as_micros()).unwrap();
        let (me, other) = if is_one { (ONE, TWO) } else { (TWO, ONE) };
        let mut guest = Guest::at(socket);
        let joined = guest.join(me);
        println!("TRY joined: {joined:?}");
        let Some(Report::Joined(served)) = joined else {
            said.is(false, "a radio");
            return said.red;
        };
        let mut node = Station::new(me, "node", if is_one { 500 } else { 600 }, served, now());
        let group = Address([0x33, 0x33, 0, 0, 0, 0xfb]);
        let (mut bulk, mut groups) = (Came::default(), Came::default());
        let (mut met, mut began, mut done) = (None, None, None);
        let (mut given, mut handed, mut to_group, mut next) = (0_u16, 0_u64, 0_u16, 0);
        let mut way = BTreeMap::new();
        let (mut waits, mut unheard, mut strangers) = (Vec::new(), 0, 0);
        let mut over = None;
        while now() < seconds * 1_000_000 {
            match guest.hear(Duration::from_micros(300)) {
                Ok(Some(Report::Heard {
                    ago,
                    exact,
                    signal,
                    bytes,
                })) => {
                    if bytes[10..16] == other.0 {
                        met.get_or_insert(now());
                    } else {
                        strangers += 1;
                    }
                    let at = now().saturating_sub(ago.into());
                    node.end.heard(&bytes, at, exact, signal);
                }
                Ok(Some(Report::Sent { number, heard })) => {
                    if let Some(at) = way.remove(&number) {
                        waits.push(now() - at);
                        unheard += u32::from(!heard);
                    }
                    node.end.sent(number, heard, now());
                }
                Ok(None) => {}
                ended => {
                    over = Some(format!("{ended:?}"));
                    break;
                }
            }
            for (from, packet) in node.turn(now()) {
                if from != other || packet.len() < 4 {
                    continue;
                }
                let number = u16::from_le_bytes([packet[2], packet[3]]);
                match packet[1] {
                    TO_ONE => bulk.one(number, now()),
                    TO_ALL => groups.one(number, now()),
                    _ => {}
                }
            }
            while let Some(send) = node.end.next_frame(now()) {
                if send.one == Some(other) {
                    way.insert(send.number, now());
                    handed += 1;
                }
                guest.say(&Order::Send {
                    number: send.number,
                    one: send.one.is_some(),
                    bytes: send.bytes,
                });
            }
            let Some(met) = met else { continue };
            // The second begins once the first's came, or didn't for long.
            let quiet = bulk.first > 0 && now() - bulk.last > 3_000_000;
            if now() > met + Station::AGREED && (is_one || quiet || now() > met + 40_000_000) {
                began.get_or_insert(now());
            }
            // What still waits for the radio, but for what waited too long.
            let waiting = u64::from(given) - handed.min(given.into());
            let waiting = waiting.saturating_sub(node.end.counts().late);
            if began.is_some() && given < BULK && waiting < 64 {
                let took = node
                    .end
                    .packet(other, &numbered(TO_ONE, given, LONG), now());
                given += u16::from(took.is_ok());
            }
            if given == BULK && waiting == 0 && way.is_empty() {
                done.get_or_insert(now());
            }
            if now() >= next {
                next = now() + 500_000;
                let took = node
                    .end
                    .packet(group, &numbered(TO_ALL, to_group, 300), now());
                to_group += u16::from(took.is_ok());
            }
        }
        #[allow(clippy::cast_precision_loss, reason = "for a line of text")]
        let s = |us: u64| us as f64 / 1e6;
        said.is(over.is_none(), &format!("the radio stayed: {over:?}"));
        said.is(
            met.is_some(),
            &format!("the other node was heard, after {:?} s", met.map(s)),
        );
        let master = node.end.time(now()).master;
        println!(
            "TRY master: {}; frames of others' nodes: {strangers}",
            [(me, "this node"), (other, "the other")]
                .iter()
                .find(|(a, _)| *a == master)
                .map_or("a stranger's", |(_, n)| n)
        );
        let took = s(bulk.last - bulk.first);
        said.is(
            bulk.numbers.len() * 100 >= usize::from(BULK) * 98,
            &format!(
                "packets for this node alone: {} of {BULK}, {} twice, in {took:.1} s: {:.1} Mbit/s",
                bulk.numbers.len(),
                bulk.twice,
                s(bulk.numbers.len() as u64 * LONG as u64 * 8) / took.max(0.001)
            ),
        );
        said.is(
            !groups.numbers.is_empty() && groups.numbers.len() * 10 >= groups.of() * 9,
            &format!(
                "packets for the group: {} of {}, {} twice",
                groups.numbers.len(),
                groups.of(),
                groups.twice
            ),
        );
        waits.sort_unstable();
        let at = |part: usize| waits.get(waits.len() * part / 100).map(|w| s(*w) * 1e3);
        println!(
            "TRY frames to the other: {} with an outcome, {unheard} not acknowledged, {} with none; \
             the outcome after {:?} ms, 95 in 100 within {:?} ms; sent all in {:?} s; left out: {:?}",
            waits.len(),
            way.len(),
            at(50),
            at(95),
            done.zip(began).map(|(d, b)| s(d - b)),
            node.end.counts()
        );
        said.red
    }

    /// One of the two in [`asks`].
    #[cfg(target_os = "linux")]
    struct Asker {
        guest: Guest,
        node: Station,
        /// The channel its radio is on, and what came to it: each packet's kind and number.
        channel: u8,
        came: Vec<(u8, u16)>,
        unheard: u32,
        gone: bool,
    }

    /// The kinds of packets in [`asks`], in their second byte.
    #[cfg(target_os = "linux")]
    const OFFERS: u8 = 1;
    #[cfg(target_os = "linux")]
    const ASKED: u8 = 2;
    #[cfg(target_os = "linux")]
    const ANSWERED: u8 = 3;

    #[cfg(target_os = "linux")]
    impl Asker {
        fn turn(&mut self, now: &impl Fn() -> u64) {
            while let Ok(report) = self.guest.hear(Duration::from_micros(200)) {
                match report {
                    Some(Report::Heard {
                        ago,
                        exact,
                        signal,
                        bytes,
                    }) => {
                        let at = now().saturating_sub(ago.into());
                        self.node.end.heard(&bytes, at, exact, signal);
                    }
                    Some(Report::Sent { number, heard }) => {
                        self.unheard += u32::from(!heard);
                        self.node.end.sent(number, heard, now());
                    }
                    Some(Report::Moved(served)) => {
                        self.channel = served.channel;
                        self.node.end.serve(served);
                    }
                    Some(_) => self.gone = true,
                    None => break,
                }
            }
            for (_, packet) in self.node.turn(now()) {
                self.came
                    .push((packet[1], u16::from_le_bytes([packet[2], packet[3]])));
            }
            while let Some(send) = self.node.end.next_frame(now()) {
                self.guest.say(&Order::Send {
                    number: send.number,
                    one: send.one.is_some(),
                    bytes: send.bytes,
                });
            }
        }
    }

    /// Two guests whose macOS offers a file, thinks for a while, and answers: an offer of 40 packets each
    /// way in half a second, nothing for each of the waits, and then one packet that is sent again as
    /// QUIC does, after 0.8 s and twice as long each time, until its answer is there. Every other round the
    /// question begins as the offer does, with nothing before it for the wait.
    #[cfg(target_os = "linux")]
    fn asks(sockets: [&str; 2], seconds: u64, waits: &[u64]) -> u32 {
        let start = Instant::now();
        let now = || u64::try_from(start.elapsed().as_micros()).unwrap();
        let wall = || SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let mut both = [(ONE, 500, sockets[0]), (TWO, 600, sockets[1])].map(|(a, metric, at)| {
            let mut guest = Guest::at(at);
            let mut joined = guest.join_and_move(a);
            // The card may just be tried, or the way to it may open a while after the connection is there.
            while !matches!(joined, Some(Report::Joined(_))) && now() < 90_000_000 {
                std::thread::sleep(Duration::from_secs(1));
                guest = Guest::at(at);
                joined = guest.join_and_move(a);
            }
            println!("TRY joined: {joined:?}");
            let Some(Report::Joined(served)) = joined else {
                panic!("no radio")
            };
            Asker {
                guest,
                node: Station::new(a, "node", metric, served, now()),
                channel: served.channel,
                came: Vec::new(),
                unheard: 0,
                gone: false,
            }
        });
        let to = [TWO, ONE];
        let turn = |both: &mut [Asker; 2], until: u64| {
            while now() < until {
                both.iter_mut().for_each(|b| b.turn(&now));
            }
        };
        let until = now() + Station::AGREED + 2_000_000;
        turn(&mut both, until);
        let (mut slow, mut number) = (0, 0_u16);
        for (round, wait) in waits.iter().cycle().enumerate() {
            if now() > seconds * 1_000_000 || both.iter().any(|b| b.gone) {
                break;
            }
            let asks = round / waits.len() % 2;
            let began = wall().as_secs_f64();
            for k in 0..20 {
                for n in 0..2 {
                    let took = both[n]
                        .node
                        .end
                        .packet(to[n], &numbered(OFFERS, k, 300), now());
                    assert!(took.is_ok());
                }
                let until = now() + 25_000;
                turn(&mut both, until);
            }
            let offers = both.each_ref().map(|b| b.came.len());
            both.iter_mut().for_each(|b| b.came.clear());
            let until = now() + wait * 1_000_000;
            turn(&mut both, until);
            let before = both.each_ref().map(|b| (b.channel, b.unheard));
            number += 1;
            let (asked, mut tries, mut next, mut got) = (now(), 0, 0, None);
            let at = wall().as_secs_f64();
            let mut answered = 0;
            while now() < asked + 30_000_000 && got.is_none() {
                if now() >= asked + next {
                    let _ =
                        both[asks]
                            .node
                            .end
                            .packet(to[asks], &numbered(ASKED, number, 600), now());
                    tries += 1;
                    next = next * 2 + 800_000;
                }
                both.iter_mut().for_each(|b| b.turn(&now));
                let questions = both[1 - asks]
                    .came
                    .iter()
                    .filter(|c| **c == (ASKED, number));
                while answered < questions.clone().count() {
                    answered += 1;
                    let _ = both[1 - asks].node.end.packet(
                        to[1 - asks],
                        &numbered(ANSWERED, number, 600),
                        now(),
                    );
                }
                if both[asks].came.contains(&(ANSWERED, number)) {
                    got = Some((now() - asked) / 1000);
                }
            }
            let after = both.each_ref().map(|b| (b.channel, b.unheard));
            slow += u32::from(got.is_none_or(|ms| ms > 1500));
            println!(
                "TRY round {round}: offer at {began:.3}, of 20 came {offers:?}, {wait} s of nothing, {} asks at {at:.3}: answered after \
                 {got:?} ms, {tries} times asked, {answered} came; channels and frames not heard before \
                 {before:?} and after {after:?}; left out {:?}",
                ["one", "two"][asks],
                both.each_ref().map(|b| (
                    b.node.end.counts().late,
                    b.node.end.counts().unheard,
                    b.node.end.counts().strangers,
                    b.node.end.counts().time
                )),
            );
        }
        println!("TRY slower than 1.5 s: {slow}");
        slow
    }

    pub fn main() -> ExitCode {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let red = match args.first().map(String::as_str) {
            Some("talk") => talk(&args[1..]),
            Some("as") if args.len() == 3 => as_another(&args[1], &args[2]),
            Some("flood") => flood(&args[1..]),
            Some("node") if args.len() == 4 => node(
                &args[1],
                args[2] == "one",
                args[3].parse().expect("seconds"),
            ),
            #[cfg(target_os = "linux")]
            Some("reach") if args.len() == 5 => crate::reach::run(
                &args[1],
                args[2].parse().expect("a card"),
                args[3].parse().expect("a card"),
                args[4].parse().expect("an address"),
            ),
            #[cfg(target_os = "linux")]
            Some("moves") if matches!(args.len(), 4 | 5) => crate::moves::run(
                &args[1],
                args[2].parse().expect("a card"),
                args[3].parse().expect("a card"),
                args.get(4).map(|c| c.parse().expect("a channel")),
            ),
            #[cfg(target_os = "linux")]
            Some("looks") if matches!(args.len(), 3 | 4) => crate::moves::looks(
                &args[1],
                args[2].parse().expect("a card"),
                args.get(3).map(|c| c.parse().expect("a channel")),
            ),
            #[cfg(target_os = "linux")]
            Some("file") if args.len() == 5 => crate::moves::file(
                &args[1],
                args[2].parse().expect("a card"),
                args[3].parse().expect("a channel"),
                args[4].parse().expect("seconds"),
            ),
            #[cfg(target_os = "linux")]
            Some("beside") if args.len() == 5 => crate::beside::run(
                [&args[1], &args[2]],
                args[3].parse().expect("an address"),
                args[4].parse().expect("an address"),
            ),
            #[cfg(target_os = "linux")]
            Some("asks") if args.len() >= 5 => {
                let waits: Vec<u64> = args[4..].iter().map(|w| w.parse().unwrap()).collect();
                asks([&args[1], &args[2]], args[3].parse().unwrap(), &waits)
            }
            Some("hold") => {
                let mut guest = Guest::at(&args[1]);
                let mut ask = || match args.get(2).map(String::as_str) {
                    None => guest.join(ONE),
                    Some("6") => guest.join_on(ONE, Channels::default()),
                    Some("moves") => guest.join_on(ONE, Channels::ALL.and_moves()),
                    Some(_) => guest.join_on(ONE, Channels::C44),
                };
                // The card may just be tried, which it is again after a fault.
                let start = Instant::now();
                let mut answer = ask();
                while answer == Some(Report::Busy) && start.elapsed() < Duration::from_secs(12) {
                    std::thread::sleep(Duration::from_millis(200));
                    answer = ask();
                }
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
            #[cfg(target_os = "linux")]
            Some("stay") => stay(&args[1], args[2].parse().unwrap()),
            Some("ask") => {
                let mut guest = Guest::at(&args[1]);
                guest.say(&Order::Which);
                println!("TRY may: {:?}", guest.hear(Duration::from_secs(5)));
                let start = Instant::now();
                let answer = guest.join(ONE);
                println!(
                    "TRY answer: {answer:?}, after {} ms",
                    start.elapsed().as_millis()
                );
                0
            }
            _ => {
                eprintln!(
                    "usage: reims-vgpu-awdl-radio-try talk SOCKET SOCKET | hold SOCKET [6|44|moves] | \
                     stay SOCKET SECONDS | \
                     ask SOCKET | node SOCKET one|two SECONDS | \
                     flood SOCKET SOCKET | as SOCKET ADDRESS | \
                     reach SOCKET CARD OTHER-CARD HOST-ADDRESS | \
                     moves SOCKET CARD OTHER-CARD [CHANNEL] | \
                     looks SOCKET OTHER-CARD [44|149] | \
                     file SOCKET OTHER-CARD CHANNEL SECONDS | \
                     beside SOCKET OTHER-SOCKET HOST-ADDRESS PEER-ADDRESS"
                );
                2
            }
        };
        ExitCode::from(u8::try_from(red).unwrap_or(1))
    }
}
