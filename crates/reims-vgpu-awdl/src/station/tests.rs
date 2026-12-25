use super::*;
use crate::air::Air;
use crate::clock::{SLOT, TU};

fn node(n: u8) -> Address {
    Address([2, 0, 0, 0, 0, n])
}

const SIX: Served = Served {
    channel: 6,
    slots: Slots::ALL,
};

/// Stations on one air, stepped together.
struct Room {
    air: Air,
    stations: Vec<Station>,
    now: u64,
    /// What each got: from whom, and the packet.
    got: Vec<Vec<(Address, Vec<u8>)>>,
}

impl Room {
    /// Stations with these metrics, each on the link this long after the last.
    fn new(metrics: &[u32], served: Served, apart: u64) -> Room {
        let mut room = Room {
            air: Air::new(300, 0),
            stations: Vec::new(),
            now: 5_000,
            got: Vec::new(),
        };
        for metric in metrics {
            let n = room.stations.len() as u8 + 1;
            assert!(room.air.join(n.into(), served.channel, node(n)));
            room.got.push(Vec::new());
            let s = Station::new(node(n), "made up", *metric, served, room.now);
            room.stations.push(s);
            room.run(apart);
        }
        room
    }

    fn run(&mut self, time: u64) {
        let end = self.now + time;
        while self.now < end {
            self.now += 250;
            for (s, n) in self.stations.iter_mut().zip(1..) {
                while let Some((at, bytes)) = self.air.hear(n, self.now) {
                    s.end.heard(&bytes, at, true, Some(-40));
                }
                self.got[n as usize - 1].extend(s.turn(self.now));
                while let Some(frame) = s.end.next_frame(self.now) {
                    let heard = self.air.send(n, &frame, self.now);
                    s.end.sent(frame.number, heard, self.now);
                }
            }
        }
    }
}

#[test]
fn three_nodes_agree_on_one_master_and_one_time() {
    let mut room = Room::new(&[505, 536, 510], SIX, 333_333);
    room.run(Station::AGREED);
    let now = room.now;
    for s in &room.stations {
        assert_eq!(s.word(now).master, node(2));
    }
    let starts: Vec<_> = room.stations.iter().map(|s| s.end.time(now)).collect();
    for t in &starts {
        assert_eq!(t.slot, starts[1].slot);
        // The way through the air, which no frame tells, and the count in whole TU.
        assert!(t.start.abs_diff(starts[1].start) <= 2 * TU, "{starts:?}");
    }
}

#[test]
fn packets_reach_the_node_they_are_for_in_order_and_a_group_s_reach_all() {
    let mut room = Room::new(&[505, 536, 510], SIX, 0);
    room.run(Station::AGREED);
    let packet = |n: u8| {
        let mut p = vec![0x60; 1400];
        p[1] = n;
        p
    };
    let now = room.now;
    for n in 0..100 {
        let took = room.stations[0].end.packet(node(3), &packet(n), now);
        assert_eq!(took, Ok(()));
    }
    let group = Address([0x33, 0x33, 0, 0, 0, 0xfb]);
    let took = room.stations[0].end.packet(group, &packet(200), now);
    assert_eq!(took, Ok(()));
    room.run(2 * ROUND);
    let sent: Vec<_> = (0..100).map(|n| (node(1), packet(n))).collect();
    assert_eq!(room.got[2][..100], sent);
    assert_eq!(room.got[2][100..], [(node(1), packet(200))]);
    assert_eq!(room.got[1], [(node(1), packet(200))]);
}

#[test]
fn the_group_goes_on_when_its_master_leaves() {
    let mut room = Room::new(&[505, 536, 510], SIX, 0);
    room.run(Station::AGREED);
    let before = room.stations[0].end.time(room.now);
    room.air.leave(2);
    room.run(4 * ROUND);
    let now = room.now;
    for n in [0, 2] {
        assert_eq!(room.stations[n].word(now).master, node(3));
        let after = room.stations[n].end.time(now);
        let slots = u64::from(after.slot.wrapping_sub(before.slot)) * SLOT;
        let ran = after.start.abs_diff(before.start);
        assert!(
            ran.abs_diff(slots) <= 3 * TU,
            "the windows go on as they were"
        );
    }
}

#[test]
fn nodes_that_lose_every_fourth_frame_still_agree() {
    let mut room = Room::new(&[505, 536], SIX, 100_000);
    room.air = Air::new(300, 4);
    assert!(room.air.join(1, 6, node(1)) && room.air.join(2, 6, node(2)));
    room.run(Station::AGREED + 2 * ROUND);
    for s in &room.stations {
        assert_eq!(s.word(room.now).master, node(2));
    }
}
