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
    pub const SET_WIPHY: u8 = 2;
    pub const GET_INTERFACE: u8 = 5;
    pub const NEW_INTERFACE: u8 = 7;
    pub const DEL_INTERFACE: u8 = 8;
    pub const START_AP: u8 = 15;
    pub const STOP_AP: u8 = 16;
    pub const GET_STATION: u8 = 17;
    pub const NEW_STATION: u8 = 19;
    pub const DEL_STATION: u8 = 20;
    pub const SET_BSS: u8 = 25;
    pub const GET_SCAN: u8 = 32;
    pub const TRIGGER_SCAN: u8 = 33;
    pub const NEW_SCAN_RESULTS: u8 = 34;
    pub const SCAN_ABORTED: u8 = 35;
    pub const ABORT_SCAN: u8 = 114;
}

/// The attributes of those commands (NL80211_ATTR_*), beside [`attribute`]'s.
mod given {
    pub const BEACON_INTERVAL: u16 = 12;
    pub const DTIM_PERIOD: u16 = 13;
    pub const BEACON_HEAD: u16 = 14;
    pub const STA_AID: u16 = 16;
    pub const STA_LISTEN_INTERVAL: u16 = 18;
    pub const STA_SUPPORTED_RATES: u16 = 19;
    pub const STA_INFO: u16 = 21;
    pub const BASIC_RATES: u16 = 36;
    pub const QUEUES: u16 = 37;
    pub const SCAN_FREQUENCIES: u16 = 44;
    pub const BSS: u16 = 47;
    pub const SSID: u16 = 52;
    pub const STA_FLAGS2: u16 = 67;
    pub const AP_ISOLATE: u16 = 96;
    pub const HIDDEN_SSID: u16 = 126;
    pub const SPLIT_WIPHY_DUMP: u16 = 174;
    pub const SOCKET_OWNER: u16 = 204;
}

/// Generic netlink's own family, which says the number of another by its name.
const FAMILIES: u16 = 16;
/// A route message that changes an interface (RTM_NEWLINK), and its attribute for the longest packet
/// (IFLA_MTU).
const CHANGE_LINK: u16 = 16;
const MTU: u16 = 4;
/// What the listener is given for its MTU: the most that mac80211 lets an interface have
/// (`IEEE80211_MAX_DATA_LEN`), and, for a driver with a lower most, what the link's longest packet
/// needs. A packet socket sends no frame that is longer than that and an Ethernet header, the radiotap
/// header counted in (net/packet/af_packet.c, `packet_snd`), and an interface starts with 1500.
const MTUS: [u32; 2] = [2304, LONGEST - ETHERNET];
const ETHERNET: u32 = 14;
/// The link's longest packet for one node as it is sent, with the radiotap header, the frame's head
/// and the link's own before it.
const LONGEST: u32 = 1500 + BEFORE;
const BEFORE: u32 = 10 + 24 + 16;
/// An action frame up to this length fits both listener MTUs even
/// with the longest radiotap header (two antennas for a group).
pub(crate) const ACTION_LIMIT: usize = LONGEST as usize - 17;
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
/// The highest number that a node gets, and so the most nodes that the card knows at once: one less than a
/// guest's end keeps. It is chosen with care and no limit that was measured. The firmware of an AX200 stopped at
/// 1000, with 16 next to that in its report, and took 1 (measured); what the 16 is, and what becomes of
/// numbers between, isn't known. Linux 7.3's iwlwifi hands the number on as it is (`assoc_id` in
/// iwlwifi/mvm/mld-sta.c), so nothing checks it before the card. Of the other drivers mt7921 refuses more than
/// 20 (read).
pub const MOST_PLACE: u16 = 15;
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

/// The message that gives the interface numbered `index` the MTU `mtu`, and changes nothing else.
fn resized(index: u32, mtu: u32) -> Vec<u8> {
    let head = [0, index, 0, 0].map(u32::to_ne_bytes);
    let mtu = Attributes::default().number(MTU, mtu);
    [head.as_flattened(), mtu.bytes()].concat()
}

/// The Wi-Fi questions' socket. The interfaces made through one are gone once it is closed.
pub struct Wifi {
    socket: Socket,
    family: u16,
    /// For tests: what gives the next questions for the interfaces their answers, before the kernel is
    /// asked.
    #[cfg(test)]
    pub lists: std::collections::VecDeque<Answers>,
    /// For tests: what is told of each command that the kernel is given.
    #[cfg(test)]
    pub given: Option<Box<dyn FnMut(u8) + Send>>,
    /// For tests: whether a card takes all of them, in place of the kernel. An interface has the
    /// number of its kind there.
    #[cfg(test)]
    pub takes: bool,
}

/// For tests: what [`Wifi::given`] is told of an interface that goes down, which is no command of nl80211's.
#[cfg(test)]
pub const LOWERS: u8 = 0;

/// For tests: what is done as the kernel is asked for the interfaces, and its answer.
#[cfg(test)]
pub type Answers = Box<dyn FnOnce() -> io::Result<Vec<Interface>> + Send>;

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
/// interfaces made and deleted, and the searches for networks.
///
/// # Errors
/// The kernel's, or that it has no Wi-Fi.
pub fn events() -> io::Result<Socket> {
    events_of(&["mlme", "config", "scan"])
}

/// The events of the searches for networks, and of the joins.
///
/// # Errors
/// The kernel's, or that it has no Wi-Fi.
pub fn searches() -> io::Result<Socket> {
    events_of(&["scan", "mlme"])
}

fn events_of(names: &[&str]) -> io::Result<Socket> {
    let mut socket = Socket::new(libc::NETLINK_GENERIC)?;
    let (_, groups) = family(&mut socket)?;
    for group in all_of(names, &groups)? {
        socket.join(group)?;
    }
    Ok(socket)
}

/// The numbers of the groups with these names. Events of which some are never told are worse than none.
fn all_of(names: &[&str], groups: &[(String, u32)]) -> io::Result<Vec<u32>> {
    let of = |name: &&str| groups.iter().find(|(its, _)| its == name);
    let numbers = names.iter().map(|name| of(name).map(|(_, number)| *number));
    let all: Option<Vec<_>> = numbers.collect();
    all.ok_or_else(|| io::Error::new(ErrorKind::NotFound, "this kernel doesn't tell of all of it"))
}

/// A network that an interface of the host's is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Joined {
    /// Whether the access point let the interface in, its keys agreed on where it has any. None where the
    /// driver doesn't say.
    pub let_in: Option<bool>,
    /// How far apart the access point's beacons are, in 1024 us, where the driver says so.
    pub every: Option<u16>,
}

impl Joined {
    /// What an answer says of the access point there. None of another computer that the interface talks
    /// to past it.
    fn read(answer: &[u8]) -> Option<Joined> {
        // NL80211_STA_INFO_BSS_PARAM and in it NL80211_STA_BSS_PARAM_BEACON_INTERVAL, and
        // NL80211_STA_INFO_STA_FLAGS: which flags are known, and which of them are set.
        const NETWORK: u16 = 15;
        const EVERY: u16 = 5;
        const FLAGS: u16 = 17;
        const AUTHORIZED: u32 = 1 << 1;
        const PAST_IT: u32 = 1 << 6;
        const ASSOCIATED: u32 = 1 << 7;
        const IN: u32 = AUTHORIZED | ASSOCIATED;
        let find = |of: &[u8], wanted: u16| {
            let (_, value) = read(of).find(|(kind, _)| *kind == wanted)?;
            Some(value.to_vec())
        };
        let info = find(answer, given::STA_INFO)?;
        let flags = find(&info, FLAGS).unwrap_or_default();
        let (known, set) = flags.split_at_checked(4).unwrap_or_default();
        let is = number(known).unwrap_or(0) & number(set).unwrap_or(0);
        if is & PAST_IT != 0 {
            return None;
        }
        let every = find(&info, NETWORK).and_then(|of| find(&of, EVERY));
        let every = every.and_then(|of| Some(u16::from_ne_bytes(*of.first_chunk()?)));
        let says = number(known).is_some_and(|known| known & IN == IN);
        Some(Joined {
            let_in: says.then_some(is & IN == IN),
            every: every.filter(|every| *every > 0),
        })
    }
}

impl Wifi {
    /// A new socket.
    ///
    /// # Errors
    /// The kernel's, or that it has no Wi-Fi.
    pub fn new() -> io::Result<Wifi> {
        let mut socket = Socket::new(libc::NETLINK_GENERIC)?;
        let (family, _) = family(&mut socket)?;
        Ok(Wifi {
            socket,
            family,
            #[cfg(test)]
            lists: std::collections::VecDeque::new(),
            #[cfg(test)]
            given: None,
            #[cfg(test)]
            takes: false,
        })
    }

    /// One whose questions are for a family that the kernel has none of, so it refuses each.
    #[cfg(test)]
    pub fn of_none() -> Wifi {
        Wifi {
            socket: Socket::new(libc::NETLINK_GENERIC).unwrap(),
            family: 0x3ff,
            lists: std::collections::VecDeque::new(),
            given: None,
            takes: false,
        }
    }

    fn ask(&mut self, command: u8, flags: u16, a: &Attributes) -> io::Result<Vec<Vec<u8>>> {
        #[cfg(test)]
        if let Some(given) = &mut self.given {
            given(command);
        }
        #[cfg(test)]
        if self.takes {
            return Ok(Vec::new());
        }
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
    /// The kernel's, or that one of them can't be read: a list that leaves one out says something else.
    pub fn interfaces(&mut self) -> io::Result<Vec<Interface>> {
        #[cfg(test)]
        if let Some(answers) = self.lists.pop_front() {
            return answers();
        }
        let answers = self.ask(command::GET_INTERFACE, LIST, &Attributes::default())?;
        let all: Option<Vec<_>> = answers.iter().map(|m| Interface::read(m)).collect();
        all.ok_or_else(|| ErrorKind::InvalidData.into())
    }

    /// What the kernel has of the network that the host's interface numbered `index` is on, None where
    /// it is on none. Some drivers ask the card for that.
    ///
    /// # Errors
    /// The kernel's, the driver's among them.
    pub fn joined(&mut self, index: u32) -> io::Result<Option<Joined>> {
        let a = Attributes::default().number(attribute::IFINDEX, index);
        let answers = self.ask(command::GET_STATION, LIST, &a)?;
        Ok(answers.iter().find_map(|answer| Joined::read(answer)))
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
        #[cfg(test)]
        if self.takes {
            return Ok(kind);
        }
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
        if kind == LISTENER {
            let mut last = None;
            let mut give = |mtu: u32| {
                let asked = route.ask(CHANGE_LINK, 0, &resized(index, mtu));
                asked.map_err(|e| last = Some(e)).is_ok()
            };
            if !MTUS.into_iter().any(&mut give) {
                log::warn!(
                    "a VM's packets longer than {} bytes stay off its direct link: the kernel \
                     leaves its interface at 1500: {}",
                    1500 + ETHERNET - BEFORE,
                    last.map_or_else(String::new, |e| e.to_string())
                );
            }
        }
        Ok(index)
    }

    /// Makes the hidden group owner at `at` on the card numbered `card`, on the channel numbered
    /// `channel` at `mhz`, and gives its number. None where the host `joins` a network meanwhile: it is
    /// gone again then, and has taken no channel or left it.
    ///
    /// # Errors
    /// The kernel's, the driver's among them.
    pub fn group_owner(
        &mut self,
        card: u32,
        at: Address,
        channel: u8,
        mhz: u32,
        mut joins: impl FnMut() -> bool,
    ) -> io::Result<Option<u32>> {
        let [name, _] = names(card);
        let index = self.make(card, GROUP_OWNER, &name, at)?;
        if !joins() {
            self.begin(index, at, channel, mhz)?;
            if !joins() {
                return Ok(Some(index));
            }
            self.stop(index)?;
        }
        self.delete(index)?;
        Ok(None)
    }

    /// Has the group owner numbered `owner`, at `at`, begin on the channel numbered `channel` at
    /// `mhz`. The kernel refuses one where the rules of the place let the card start nothing.
    ///
    /// # Errors
    /// The kernel's, the driver's among them.
    pub fn begin(&mut self, owner: u32, at: Address, channel: u8, mhz: u32) -> io::Result<()> {
        let a = Attributes::default()
            .number(attribute::IFINDEX, owner)
            .number(given::BEACON_INTERVAL, BEACON.into())
            .number(given::DTIM_PERIOD, 1)
            .with(given::BEACON_HEAD, &beacon(at, channel))
            .with(given::SSID, NAME)
            .number(given::HIDDEN_SSID, 1)
            .number(attribute::WIPHY_FREQ, mhz)
            .number(attribute::CHANNEL_WIDTH, 0);
        self.ask(command::START_AP, 0, &a)?;
        self.isolate(owner, true)?;
        if let Err(e) = self.ask(command::SET_BSS, 0, &basic(owner)) {
            log::warn!("the Wi-Fi card may send at rates that not every card hears: {e}");
        }
        if let Err(e) = self.send_several(owner) {
            log::warn!("the Wi-Fi card waits for its turn before each frame of the link's: {e}");
        }
        Ok(())
    }

    /// Has the group owner numbered `owner` send several frames of data in a row once it is its
    /// turn, for 3 ms at most, as an access point does for video. It waits for its turn as long as
    /// any other device does for data.
    fn send_several(&mut self, owner: u32) -> io::Result<()> {
        let queue = queue();
        let a = Attributes::default().number(attribute::IFINDEX, owner);
        let a = a.nest(given::QUEUES, &Attributes::default().nest(1, &queue));
        self.ask(command::SET_WIPHY, 0, &a).map(drop)
    }

    /// Has the group owner numbered `owner` stop, so that it can begin on another channel. The
    /// kernel forgets its nodes with that.
    ///
    /// # Errors
    /// The kernel's.
    pub fn stop(&mut self, owner: u32) -> io::Result<()> {
        let a = Attributes::default().number(attribute::IFINDEX, owner);
        self.ask(command::STOP_AP, 0, &a).map(drop)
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

    /// Makes the listener beside the group owner at `at`, with room for the link's longest frames,
    /// and gives its number.
    ///
    /// # Errors
    /// The kernel's, the driver's among them.
    pub fn listener(&mut self, card: u32, at: Address) -> io::Result<u32> {
        let [_, name] = names(card);
        self.make(card, LISTENER, &name, at)
    }

    /// Makes the node at `peer` known to the card as one of the group owner's, by the number
    /// `place`, which each has its own of, from 1 to [`MOST_PLACE`].
    ///
    /// # Errors
    /// The kernel's, the driver's among them. Another number is refused here, and nothing asked.
    pub fn know(&mut self, owner: u32, peer: Address, place: u16) -> io::Result<()> {
        if !(1..=MOST_PLACE).contains(&place) {
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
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

    /// Has the card give up the search for networks of the device numbered `device`. One that has
    /// just ended is none any more.
    ///
    /// # Errors
    /// The kernel's.
    pub fn stop_search(&mut self, device: u64) -> io::Result<()> {
        let a = Attributes::default().with(attribute::WDEV, &device.to_ne_bytes());
        match self.ask(command::ABORT_SCAN, 0, &a) {
            Err(e) if e.raw_os_error() != Some(libc::ENOENT) => Err(e),
            _ => Ok(()),
        }
    }

    /// Has the host's interface numbered `index` listen on the channel at `mhz` for a moment, and
    /// waits for the end of it. Whether it did, and not where the host `joins` a network: that is asked
    /// right before the card is, with nothing left to wait for in between.
    ///
    /// # Errors
    /// The kernel's, that the card gave the scan up, or that it didn't end within `wait`.
    pub fn scan(
        &mut self,
        index: u32,
        mhz: u32,
        wait: Duration,
        joins: impl FnOnce() -> bool,
    ) -> io::Result<bool> {
        let mut events = Socket::new(libc::NETLINK_GENERIC)?;
        let (_, groups) = family(&mut events)?;
        let group = groups.iter().find(|(name, _)| name == "scan");
        events.join(group.ok_or(ErrorKind::NotFound)?.1)?;
        self.scan_heard(&events, index, mhz, wait, joins)
    }

    /// [`Wifi::scan`] once `events` tells of its end.
    fn scan_heard(
        &mut self,
        events: &Socket,
        index: u32,
        mhz: u32,
        wait: Duration,
        joins: impl FnOnce() -> bool,
    ) -> io::Result<bool> {
        // With no names to ask for, it sends nothing.
        let a = Attributes::default()
            .number(attribute::IFINDEX, index)
            .nest(
                given::SCAN_FREQUENCIES,
                &Attributes::default().number(1, mhz),
            );
        if joins() {
            return Ok(false);
        }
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
            Some(true) => Ok(true),
            Some(false) => Err(ErrorKind::Interrupted.into()),
            None => Err(ErrorKind::TimedOut.into()),
        }
    }

    /// The addresses of the access points that the host's interfaces heard of late, those they are
    /// connected to among them, where the interfaces are `there`. It asks for what the kernel knows,
    /// and has no card listen for it.
    pub fn networks(&mut self, there: &[Interface]) -> Vec<Address> {
        let mut found = Vec::new();
        for i in there {
            let (STATION, Some(index)) = (i.kind, i.index) else {
                continue;
            };
            let a = Attributes::default().number(attribute::IFINDEX, index);
            // One that is down has heard none.
            let answers = self.ask(command::GET_SCAN, LIST, &a).unwrap_or_default();
            found.extend(answers.iter().filter_map(|a| access_point(a)));
        }
        found
    }

    /// Deletes one of the service's interfaces, by its number.
    ///
    /// # Errors
    /// The kernel's.
    pub fn delete(&mut self, index: u32) -> io::Result<()> {
        let a = Attributes::default().number(attribute::IFINDEX, index);
        self.ask(command::DEL_INTERFACE, 0, &a).map(drop)
    }

    /// Has the interface numbered `index` go down. It stays until it is deleted.
    ///
    /// # Errors
    /// The kernel's.
    pub fn lower(&mut self, index: u32) -> io::Result<()> {
        #[cfg(test)]
        {
            if let Some(given) = &mut self.given {
                given(LOWERS);
            }
            if self.takes {
                return Ok(());
            }
        }
        let mut link = vec![0; 4];
        link.extend(index.to_ne_bytes());
        link.extend(0_u32.to_ne_bytes());
        link.extend(UP.to_ne_bytes());
        let mut route = Socket::new(libc::NETLINK_ROUTE)?;
        route.ask(CHANGE_LINK, 0, &link).map(drop)
    }
}

/// Tells the kernel which of the rates every node has are the basic ones, for the group owner
/// numbered `owner`: 6, 12 and 24 Mbit/s, as its beacon says. A frame for a group goes out at one of
/// them. Some drivers send such a frame at the lowest whatever rate is named for it, and at 1 Mbit/s
/// on 2.4 GHz where the group has none, as it does by itself (`mt76_connac2_mac_tx_rate_val`, read in
/// Linux 7.2). Between two cards on channel 6 frames at 1 Mbit/s were heard not at all in half of the
/// tries, and in the others only after a second (measured).
fn basic(owner: u32) -> Attributes {
    const BASIC: u8 = 0x80;
    let rates = RATES.iter().filter(|r| **r & BASIC != 0);
    let rates: Vec<_> = rates.map(|r| r & !BASIC).collect();
    Attributes::default()
        .number(attribute::IFINDEX, owner)
        .with(given::BASIC_RATES, &rates)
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

/// How the queue for data without a priority goes (NL80211_TXQ_ATTR_*): how long it may send in a
/// row, in 32 us, the bounds of what it waits by chance, and the wait before that, in slots.
fn queue() -> Attributes {
    const DATA: u8 = 2;
    let two = |n: u16| n.to_ne_bytes();
    Attributes::default()
        .with(1, &[DATA])
        .with(2, &two(94))
        .with(3, &two(15))
        .with(4, &two(63))
        .with(5, &[3])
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
    use reims_vgpu_awdl::frame::{LONGEST_PACKET, write_data};

    #[test]
    fn a_node_s_number_is_one_that_every_card_takes() {
        let mut wifi = Wifi::of_none();
        wifi.takes = true;
        let (tells, given) = std::sync::mpsc::channel();
        wifi.given = Some(Box::new(move |command| tells.send(command).unwrap()));
        let node = Address([2, 0, 0, 0, 0, 1]);
        for place in [0, 16, 17, 1000, u16::MAX] {
            let e = wifi.know(1, node, place).unwrap_err();
            assert_eq!(e.raw_os_error(), Some(libc::EINVAL), "{place}");
        }
        assert_eq!(given.try_iter().count(), 0, "the kernel is asked nothing");
        for place in 1..=15 {
            wifi.know(1, node, place).unwrap();
        }
        assert_eq!(given.try_iter().count(), 15);
    }

    /// The answer is shaped as `nl80211_send_station` does: a computer that this one talks to past its
    /// access point is listed next to that.
    #[test]
    fn an_access_point_let_the_computer_in_once_both_flags_are_known_and_set() {
        let answer = |known: u32, set: u32, every: Option<u16>| {
            let flags = [known.to_ne_bytes(), set.to_ne_bytes()].concat();
            let info = Attributes::default().with(1, &[0; 4]).with(17, &flags);
            let info = match every {
                Some(every) => {
                    let of = Attributes::default().with(4, &[1]);
                    info.nest(15, &of.with(5, &every.to_ne_bytes()))
                }
                None => info,
            };
            let of = Attributes::default().number(3, 4).with(6, &[2; 6]);
            Joined::read(of.nest(given::STA_INFO, &info).bytes())
        };
        let (all, is) = (0xfe, 1 << 1 | 1 << 3 | 1 << 5 | 1 << 7);
        let joined = |let_in, every| Some(Joined { let_in, every });
        assert_eq!(answer(all, is, Some(200)), joined(Some(true), Some(200)));
        assert_eq!(answer(all, is, None), joined(Some(true), None));
        assert_eq!(answer(all, is, Some(0)), joined(Some(true), None));
        for set in [is & !2, is & !0x80] {
            assert_eq!(answer(all, set, None), joined(Some(false), None));
        }
        // A driver that doesn't know of a flag says nothing by leaving it out.
        for known in [all & !2, all & !0x80, 0] {
            assert_eq!(answer(known, is & known, None), joined(None, None));
        }
        assert_eq!(answer(all, is | 1 << 6, None), None);
        assert_eq!(Joined::read(&[]), None);
    }

    #[test]
    fn events_are_all_told_of_or_none() {
        let groups = [("config", 1), ("scan", 2), ("mlme", 3)];
        let groups = groups.map(|(name, of)| (name.to_owned(), of));
        let all = all_of(&["mlme", "config", "scan"], &groups).unwrap();
        assert_eq!(all, [3, 1, 2]);
        assert!(all_of(&["mlme", "config", "scan"], &groups[..2]).is_err());
    }

    /// A join may begin while the kernel is asked how to hear of the end.
    #[test]
    fn a_card_that_the_host_joins_a_network_with_is_not_asked_for_a_scan() {
        for joins in [true, false] {
            let (ours, _kernel) = std::os::unix::net::UnixDatagram::pair().unwrap();
            let events = Socket::made_up(ours.into());
            let (tells, given) = std::sync::mpsc::channel();
            let mut wifi = Wifi::of_none();
            wifi.given = Some(Box::new(move |command| tells.send(command).unwrap()));
            let scanned = wifi.scan_heard(&events, 3, 2437, Duration::ZERO, || joins);
            assert_eq!(scanned.ok(), joins.then_some(false));
            let given: Vec<_> = given.try_iter().collect();
            let asked = [command::TRIGGER_SCAN];
            assert_eq!(given, if joins { &[][..] } else { &asked });
        }
    }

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
    fn a_group_s_basic_rates_are_ones_that_both_bands_have() {
        // NL80211_ATTR_IFINDEX, and NL80211_ATTR_BSS_BASIC_RATES in halves of a Mbit/s.
        let index = [8, 0, 3, 0, 7, 0, 0, 0];
        let rates = [7, 0, 36, 0, 12, 24, 48, 0];
        assert_eq!(basic(7).bytes(), [index, rates].concat());
    }

    #[test]
    fn a_listener_has_room_for_the_link_s_longest_packet() {
        let packet = [0x60; LONGEST_PACKET];
        let one = Address([2, 0, 0, 0, 0, 1]);
        let two = Address([2, 0, 0, 0, 0, 2]);
        let sent = crate::radiotap::for_one(&write_data(one, two, 0, &packet));
        assert_eq!(u32::try_from(sent.len()), Ok(LONGEST));
        let group = crate::radiotap::for_all(&[0; ACTION_LIMIT], 3, 5745);
        assert_eq!(u32::try_from(group.len()), Ok(LONGEST));
        assert!(crate::radiotap::for_one(&[0; ACTION_LIMIT]).len() <= group.len());
        assert!(MTUS.into_iter().all(|mtu| mtu + ETHERNET >= LONGEST));
        // What an interface starts with is too little.
        const { assert!(1500 + ETHERNET < LONGEST) };
        let message = resized(7, 2304);
        assert_eq!(
            message[..16],
            [0, 7, 0, 0].map(u32::to_ne_bytes)[..].as_flattened()[..]
        );
        assert_eq!(message[16..], [8, 0, 4, 0, 0, 9, 0, 0]);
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

    /// The kernel keeps every frame for all until the next beacon while a node says that it sleeps,
    /// and a guest's action frame is of no use much later.
    #[test]
    fn the_group_owner_says_that_it_beacons_every_second() {
        let every = u16::from_le_bytes(beacon(Address::ALL, 6)[32..34].try_into().unwrap());
        assert!((900_000..1_100_000).contains(&(u32::from(every) * 1024)));
    }
}
