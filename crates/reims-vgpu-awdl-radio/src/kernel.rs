//! What the service asks of the kernel about the host's Wi-Fi (nl80211) and its two interfaces.
//! It asks for lists, which any user may, and names no interface but its own in anything else.

use std::fs;
use std::io::{self, ErrorKind};
use std::path::Path;
use std::time::Duration;

use reims_vgpu_awdl::Address;

use crate::attributes::{Attributes, number, read};
use crate::card::{Card, GROUP_OWNER, Interface, LISTENER, STATION, attribute};
use crate::netlink::{LIST, Socket};

/// The commands sent (NL80211_CMD_*).
mod command {
    pub const GET_WIPHY: u8 = 1;
    pub const GET_INTERFACE: u8 = 5;
    pub const NEW_INTERFACE: u8 = 7;
    pub const DEL_INTERFACE: u8 = 8;
    pub const START_AP: u8 = 15;
    pub const NEW_STATION: u8 = 19;
    pub const DEL_STATION: u8 = 20;
    pub const SET_BSS: u8 = 25;
    pub const GET_SCAN: u8 = 32;
    pub const TRIGGER_SCAN: u8 = 33;
    pub const NEW_SCAN_RESULTS: u8 = 34;
    pub const SCAN_ABORTED: u8 = 35;
}

/// The attributes of those commands (NL80211_ATTR_*), beside [`attribute`]'s.
mod given {
    pub const BEACON_INTERVAL: u16 = 12;
    pub const DTIM_PERIOD: u16 = 13;
    pub const BEACON_HEAD: u16 = 14;
    pub const STA_AID: u16 = 16;
    pub const STA_LISTEN_INTERVAL: u16 = 18;
    pub const STA_SUPPORTED_RATES: u16 = 19;
    pub const SCAN_FREQUENCIES: u16 = 44;
    pub const BSS: u16 = 47;
    pub const SSID: u16 = 52;
    pub const STA_FLAGS2: u16 = 67;
    pub const AP_ISOLATE: u16 = 96;
    pub const HIDDEN_SSID: u16 = 126;
    pub const CHANNEL_WIDTH: u16 = 159;
    pub const SPLIT_WIPHY_DUMP: u16 = 174;
    pub const SOCKET_OWNER: u16 = 204;
}

/// Generic netlink's own family, which says the number of another by its name.
const FAMILIES: u16 = 16;
/// A route message that changes an interface (RTM_NEWLINK).
const CHANGE_LINK: u16 = 16;
/// Route messages that give an interface a queue of traffic control's and that a filter
/// (RTM_NEWQDISC, RTM_NEWTFILTER), and the flags by which nothing there is changed for them
/// (NLM_F_CREATE, NLM_F_EXCL).
const NEW_QUEUE: u16 = 36;
const NEW_FILTER: u16 = 44;
const ALONE: u16 = 0x600;
/// An interface's flags: it is up, and asks for no one's address.
const UP: u32 = 1;
const NO_ARP: u32 = 0x80;
/// The time from one beacon to the next, in TU: about a second. No node of the link's reads them, and
/// an access point has to have some. They are no rarer, as the kernel keeps every frame for all until
/// the next one while a node says that it sleeps, which anyone near can say in a node's name.
const BEACON: u16 = 1_000;
/// The rates each node has, 6 to 54 Mbit/s in halves of one: those of both bands.
const RATES: [u8; 8] = [0x8c, 18, 0x98, 36, 0xb0, 72, 96, 108];
/// The group's name, which its beacon leaves out. Wi-Fi Direct's all begin so.
const NAME: &[u8] = b"DIRECT-";

/// What the names of the service's interfaces begin with.
const OURS: &str = "rvg-awdl";

/// The two interfaces' names on the card numbered `card`: the group owner's and the listener's.
pub fn names(card: u32) -> [String; 2] {
    [format!("{OURS}{card}"), format!("{OURS}mon{card}")]
}

/// The messages after which the interface numbered `index` passes nothing, in or out, whatever the
/// host's firewall says: a queue of the kind clsact, and in each direction a filter that drops all
/// (include/uapi/linux/pkt_sched.h, pkt_cls.h). They belong to the interface, and go with it.
fn shut(index: u32) -> [(u16, Vec<u8>); 3] {
    const QUEUE: u32 = 0xffff_0000;
    const KIND: u16 = 1; // TCA_KIND
    const OPTIONS: u16 = 2; // TCA_OPTIONS
    const ACTIONS: u16 = 2; // TCA_MATCHALL_ACT
    const PARAMETERS: u16 = 2; // TCA_GACT_PARMS
    const DROP: u32 = 2; // TC_ACT_SHOT
    // The first in line, and for every protocol.
    let first = 1 << 16 | u32::from(3_u16.to_be());
    let message = |handle: u32, parent: u32, info: u32, a: &Attributes| {
        let head = [0, index, handle, parent, info].map(u32::to_ne_bytes);
        [head.as_flattened(), a.bytes()].concat()
    };
    let what = [0, 0, DROP, 0, 0].map(u32::to_ne_bytes);
    let drop = Attributes::default().with(KIND, b"gact\0").nest(
        OPTIONS,
        &Attributes::default().with(PARAMETERS, what.as_flattened()),
    );
    let all = Attributes::default().with(KIND, b"matchall\0").nest(
        OPTIONS,
        &Attributes::default().nest(ACTIONS, &Attributes::default().nest(1, &drop)),
    );
    let queue = Attributes::default().with(KIND, b"clsact\0");
    [
        (NEW_QUEUE, message(QUEUE, 0xffff_fff1, 0, &queue)),
        // What comes in, and what goes out.
        (NEW_FILTER, message(0, QUEUE | 0xfff2, first, &all)),
        (NEW_FILTER, message(0, QUEUE | 0xfff3, first, &all)),
    ]
}

/// The Wi-Fi questions' socket. The interfaces made through one are gone once it is closed.
pub struct Wifi {
    socket: Socket,
    family: u16,
}

/// The number of generic netlink's family nl80211, and of its groups by their names.
fn family(socket: &mut Socket) -> io::Result<(u16, Vec<(String, u32)>)> {
    let name = Attributes::default().with(2, b"nl80211\0");
    let body = [&[3, 1, 0, 0][..], name.bytes()]; // CTRL_CMD_GETFAMILY
    let answers = socket.ask(FAMILIES, 0, &body.concat())?;
    let answer = answers.first().and_then(|a| a.get(4..));
    let mut found = None;
    let mut groups = Vec::new();
    for (kind, value) in read(answer.unwrap_or_default()) {
        match kind {
            1 => found = value.first_chunk().copied().map(u16::from_ne_bytes),
            7 => {
                for (_, group) in read(value) {
                    let (mut name, mut id) = (String::new(), None);
                    for (kind, value) in read(group) {
                        match kind {
                            1 => {
                                let name_ = value.strip_suffix(&[0]).unwrap_or(value);
                                name = String::from_utf8_lossy(name_).into_owned();
                            }
                            2 => id = number(value),
                            _ => {}
                        }
                    }
                    groups.extend(id.map(|id| (name, id)));
                }
            }
            _ => {}
        }
    }
    let none = || io::Error::new(ErrorKind::NotFound, "this kernel has no Wi-Fi");
    Ok((found.ok_or_else(none)?, groups))
}

/// The events of the host's Wi-Fi: connections that come, move and end, access points that stop,
/// interfaces made and deleted.
///
/// # Errors
/// The kernel's, or that it has no Wi-Fi.
pub fn events() -> io::Result<Socket> {
    let mut socket = Socket::new(libc::NETLINK_GENERIC)?;
    let (_, groups) = family(&mut socket)?;
    for (name, group) in groups {
        if ["mlme", "config"].contains(&&*name) {
            socket.join(group)?;
        }
    }
    Ok(socket)
}

impl Wifi {
    /// A new socket.
    ///
    /// # Errors
    /// The kernel's, or that it has no Wi-Fi.
    pub fn new() -> io::Result<Wifi> {
        let mut socket = Socket::new(libc::NETLINK_GENERIC)?;
        let (family, _) = family(&mut socket)?;
        Ok(Wifi { socket, family })
    }

    fn ask(&mut self, command: u8, flags: u16, a: &Attributes) -> io::Result<Vec<Vec<u8>>> {
        let body = [&[command, 0, 0, 0][..], a.bytes()].concat();
        let mut answers = self.socket.ask(self.family, flags, &body)?;
        for answer in &mut answers {
            answer.drain(..answer.len().min(4));
        }
        Ok(answers)
    }

    /// The host's cards.
    ///
    /// # Errors
    /// The kernel's.
    pub fn cards(&mut self) -> io::Result<Vec<Card>> {
        let a = Attributes::default().with(given::SPLIT_WIPHY_DUMP, &[]);
        let mut cards = Vec::new();
        for message in self.ask(command::GET_WIPHY, LIST, &a)? {
            Card::take(&mut cards, &message);
        }
        Ok(cards)
    }

    /// Every card's interfaces.
    ///
    /// # Errors
    /// The kernel's.
    pub fn interfaces(&mut self) -> io::Result<Vec<Interface>> {
        let answers = self.ask(command::GET_INTERFACE, LIST, &Attributes::default())?;
        Ok(answers.iter().filter_map(|m| Interface::read(m)).collect())
    }

    /// Makes an interface of `kind` on a card, up, that is gone with this socket. Its number.
    fn make(&mut self, card: u32, kind: u32, name: &str, at: Address) -> io::Result<u32> {
        let a = Attributes::default()
            .number(attribute::WIPHY, card)
            .with(attribute::IFNAME, &[name.as_bytes(), &[0]].concat())
            .number(attribute::IFTYPE, kind)
            .with(attribute::MAC, &at.0)
            .with(given::SOCKET_OWNER, &[]);
        let answers = self.ask(command::NEW_INTERFACE, 0, &a)?;
        let made = answers.first().and_then(|m| Interface::read(m));
        let index = made.and_then(|i| i.index);
        let index = index.ok_or_else(|| io::Error::from(ErrorKind::InvalidData))?;
        // IPv6 would have the kernel greet the network by itself. A kernel without it does not.
        let off = format!("/proc/sys/net/ipv6/conf/{name}/disable_ipv6");
        if Path::new("/proc/sys/net/ipv6").exists() {
            fs::write(off, "1")?;
        }
        let mut route = Socket::new(libc::NETLINK_ROUTE)?;
        // Nothing of the group owner's is the host's: nodes would reach the host through it, and
        // each other. The guest's own frames go through the listener.
        if kind == GROUP_OWNER {
            for (kind, message) in shut(index) {
                route.ask(kind, ALONE, &message).map_err(|e| {
                    let why = "this kernel can't close the link's interface to the host";
                    io::Error::new(ErrorKind::Unsupported, format!("{why}: {e}"))
                })?;
            }
        }
        let mut link = vec![0; 4];
        link.extend(index.to_ne_bytes());
        link.extend((UP | NO_ARP).to_ne_bytes());
        link.extend((UP | NO_ARP).to_ne_bytes());
        route.ask(CHANGE_LINK, 0, &link)?;
        Ok(index)
    }

    /// Makes the hidden group owner at `at` on the card numbered `card`, on the channel numbered
    /// `channel` at `mhz`, and gives its number.
    ///
    /// # Errors
    /// The kernel's, the driver's among them.
    pub fn group_owner(
        &mut self,
        card: u32,
        at: Address,
        channel: u8,
        mhz: u32,
    ) -> io::Result<u32> {
        let [name, _] = names(card);
        let index = self.make(card, GROUP_OWNER, &name, at)?;
        let a = Attributes::default()
            .number(attribute::IFINDEX, index)
            .number(given::BEACON_INTERVAL, BEACON.into())
            .number(given::DTIM_PERIOD, 1)
            .with(given::BEACON_HEAD, &beacon(at, channel))
            .with(given::SSID, NAME)
            .number(given::HIDDEN_SSID, 1)
            .number(attribute::WIPHY_FREQ, mhz)
            .number(given::CHANNEL_WIDTH, 0);
        self.ask(command::START_AP, 0, &a)?;
        self.isolate(index, true)?;
        Ok(index)
    }

    /// Whether the kernel leaves the nodes of the group owner numbered `owner` apart. By itself it
    /// passes on what one sends for another.
    ///
    /// # Errors
    /// The kernel's.
    pub fn isolate(&mut self, owner: u32, apart: bool) -> io::Result<()> {
        let a = Attributes::default()
            .number(attribute::IFINDEX, owner)
            .with(given::AP_ISOLATE, &[apart.into()]);
        self.ask(command::SET_BSS, 0, &a).map(drop)
    }

    /// Makes the listener beside the group owner at `at`, and gives its number.
    ///
    /// # Errors
    /// The kernel's, the driver's among them.
    pub fn listener(&mut self, card: u32, at: Address) -> io::Result<u32> {
        let [_, name] = names(card);
        self.make(card, LISTENER, &name, at)
    }

    /// Makes the node at `peer` known to the card as one of the group owner's, by the number
    /// `place`, which each has its own of.
    ///
    /// # Errors
    /// The kernel's, the driver's among them.
    pub fn know(&mut self, owner: u32, peer: Address, place: u16) -> io::Result<()> {
        // It may be sent data at once: the kernel then takes it as one that joined.
        let authorized = [2_u32.to_ne_bytes(), 2_u32.to_ne_bytes()].concat();
        let a = Attributes::default()
            .number(attribute::IFINDEX, owner)
            .with(attribute::MAC, &peer.0)
            .with(given::STA_AID, &place.to_ne_bytes())
            .with(given::STA_LISTEN_INTERVAL, &1_u16.to_ne_bytes())
            .with(given::STA_SUPPORTED_RATES, &RATES)
            .with(given::STA_FLAGS2, &authorized);
        self.ask(command::NEW_STATION, 0, &a).map(drop)
    }

    /// Has the card forget the node at `peer`.
    ///
    /// # Errors
    /// The kernel's.
    pub fn forget(&mut self, owner: u32, peer: Address) -> io::Result<()> {
        let a = Attributes::default()
            .number(attribute::IFINDEX, owner)
            .with(attribute::MAC, &peer.0);
        self.ask(command::DEL_STATION, 0, &a).map(drop)
    }

    /// Has the host's interface numbered `index` listen on the channel at `mhz` for a moment, and
    /// waits for the end of it.
    ///
    /// # Errors
    /// The kernel's, that the card gave the scan up, or that it didn't end within `wait`.
    pub fn scan(&mut self, index: u32, mhz: u32, wait: Duration) -> io::Result<()> {
        let mut events = Socket::new(libc::NETLINK_GENERIC)?;
        let (_, groups) = family(&mut events)?;
        let group = groups.iter().find(|(name, _)| name == "scan");
        events.join(group.ok_or(ErrorKind::NotFound)?.1)?;
        // With no names to ask for, it sends nothing.
        let a = Attributes::default()
            .number(attribute::IFINDEX, index)
            .nest(
                given::SCAN_FREQUENCIES,
                &Attributes::default().number(1, mhz),
            );
        self.ask(command::TRIGGER_SCAN, 0, &a)?;
        let ended = events.event(wait, |body| {
            let (head, attributes) = body.split_at_checked(4)?;
            let mut of = read(attributes).filter(|(kind, _)| *kind == attribute::IFINDEX);
            (of.next().and_then(|(_, value)| number(value)) == Some(index)).then_some(())?;
            match *head.first()? {
                command::NEW_SCAN_RESULTS => Some(true),
                command::SCAN_ABORTED => Some(false),
                _ => None,
            }
        });
        match ended {
            Some(true) => Ok(()),
            Some(false) => Err(ErrorKind::Interrupted.into()),
            None => Err(ErrorKind::TimedOut.into()),
        }
    }

    /// The addresses of the access points that the host's interfaces heard of late, those they are
    /// connected to among them. It asks for what the kernel knows, and has no card listen for it.
    ///
    /// # Errors
    /// The kernel's.
    pub fn networks(&mut self) -> io::Result<Vec<Address>> {
        let mut found = Vec::new();
        for i in self.interfaces()? {
            let (STATION, Some(index)) = (i.kind, i.index) else {
                continue;
            };
            let a = Attributes::default().number(attribute::IFINDEX, index);
            // One that is down has heard none.
            let answers = self.ask(command::GET_SCAN, LIST, &a).unwrap_or_default();
            found.extend(answers.iter().filter_map(|a| access_point(a)));
        }
        Ok(found)
    }

    /// Deletes one of the service's interfaces, by its number.
    ///
    /// # Errors
    /// The kernel's.
    pub fn delete(&mut self, index: u32) -> io::Result<()> {
        let a = Attributes::default().number(attribute::IFINDEX, index);
        self.ask(command::DEL_INTERFACE, 0, &a).map(drop)
    }
}

/// The access point's address in one of a scan's answers. None for one that is only what this
/// service makes, on another card or computer: a guest is there, which is a node of the link's.
fn access_point(answer: &[u8]) -> Option<Address> {
    const BSSID: u16 = 1; // NL80211_BSS_BSSID
    const BEACON_INTERVAL: u16 = 4; // NL80211_BSS_BEACON_INTERVAL
    const ELEMENTS: u16 = 6; // NL80211_BSS_INFORMATION_ELEMENTS
    let (_, bss) = read(answer).find(|(kind, _)| *kind == given::BSS)?;
    let of = |wanted: u16| read(bss).find(|(kind, _)| *kind == wanted);
    let every = of(BEACON_INTERVAL).is_some_and(|(_, every)| every == BEACON.to_le_bytes());
    if every && of(ELEMENTS).is_some_and(|(_, e)| e.starts_with(&elements())) {
        return None;
    }
    of(BSSID)?.1.try_into().ok().map(Address)
}

/// The beacon's elements, up to the channel's number: no name, and the rates.
fn elements() -> Vec<u8> {
    [&[0, 0, 1, 8][..], &RATES, &[3, 1]].concat()
}

/// The beacon: no name, no way to join (it says that it wants a key, and which it doesn't say),
/// the rates and the channel.
fn beacon(at: Address, channel: u8) -> Vec<u8> {
    let mut b = vec![0x80, 0, 0, 0];
    for address in [Address::ALL, at, at] {
        b.extend(address.0);
    }
    b.extend([0; 10]); // its number and its time, which the card writes
    b.extend(BEACON.to_le_bytes());
    b.extend(0x0411_u16.to_le_bytes());
    b.extend(elements());
    b.push(channel);
    b
}

/// The addresses of the host's own network interfaces, with the service's own among them where
/// `ours`: those are its guests'.
pub fn addresses(ours: bool) -> Vec<Address> {
    let all = fs::read_dir("/sys/class/net")
        .into_iter()
        .flatten()
        .flatten();
    all.filter(|i| ours || !i.file_name().to_string_lossy().starts_with(OURS))
        .filter_map(|i| fs::read_to_string(i.path().join("address")).ok())
        .filter_map(|text| {
            let bytes: Result<Vec<u8>, _> = (text.trim().split(':'))
                .map(|b| u8::from_str_radix(b, 16))
                .collect();
            bytes.ok()?.try_into().ok().map(Address)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scan_s_answer_has_an_access_point() {
        let bss = Attributes::default()
            .number(2, 5180)
            .with(1, &[2, 0, 0, 0, 1, 0]);
        let a = Attributes::default().number(attribute::IFINDEX, 3);
        let answer = a.clone().nest(given::BSS, &bss);
        assert_eq!(
            access_point(answer.bytes()),
            Some(Address([2, 0, 0, 0, 1, 0]))
        );
        assert_eq!(access_point(a.bytes()), None);
        let mine = beacon(Address([2, 0, 0, 0, 1, 0]), 6);
        assert_eq!(mine[32..34], BEACON.to_le_bytes());
        assert_eq!(
            mine[36..],
            [0, 0, 1, 8, 140, 18, 152, 36, 176, 72, 96, 108, 3, 1, 6]
        );
        // The card adds which nodes have frames waiting.
        let heard = [&mine[36..], &[5, 4, 0, 1, 0, 0]].concat();
        let at = |every: u16, elements: &[u8]| {
            let bss = bss.clone().with(4, &every.to_le_bytes()).with(6, elements);
            access_point(a.clone().nest(given::BSS, &bss).bytes())
        };
        assert!(at(100, &heard).is_some());
        assert!(at(BEACON, &[0, 1, b'x', 1, 1, 0x82]).is_some());
        assert_eq!(at(BEACON, &heard), None, "another guest's");
        let short = a.nest(given::BSS, &Attributes::default().with(1, &[2, 0]));
        assert_eq!(access_point(short.bytes()), None);
    }

    #[test]
    fn an_interface_is_shut_by_messages_of_the_kernel_s_layout() {
        let [(kind, queue), (_, came), (_, goes)] = shut(7);
        assert_eq!((kind, queue.len()), (36, 20 + 12));
        assert_eq!(queue[4..8], [7, 0, 0, 0]);
        assert_eq!(queue[20..], *b"\x0b\0\x01\0clsact\0\0");
        assert_eq!(came[12..16], 0xffff_fff2_u32.to_ne_bytes());
        assert_eq!(goes[12..16], 0xffff_fff3_u32.to_ne_bytes());
        assert_eq!(came[20..], goes[20..]);
        let of = |bytes: &[u8], kind: u16| {
            let found = read(bytes).find(|(k, _)| *k == kind);
            found.expect("an attribute").1.to_vec()
        };
        assert_eq!(of(&came[20..], 1), b"matchall\0");
        let action = of(&of(&of(&came[20..], 2), 2), 1);
        assert_eq!(of(&action, 1), b"gact\0");
        let what = of(&of(&action, 2), 2);
        assert_eq!(what, [0, 0, 2, 0, 0].map(u32::to_ne_bytes).as_flattened());
    }
}
