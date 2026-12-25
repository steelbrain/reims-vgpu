//! The reims-wlan device's wire format: its PCI identity, its registers, the rings in the
//! guest's memory and the records on two of them. cbindgen writes it into
//! `include/reims_wlan_wire.h`, the header the guest's kext and QEMU's device include
//! (`cargo xtask header`).
//!
//! - The guest describes four rings in a [`RwlConfig`], gives its address and starts the device,
//!   which reads the description, and each slot's buffer address, once.
//! - A ring goes one way. Two carry Ethernet frames, one a slot, and two carry records: requests
//!   to the device and events from it. QEMU moves both as bytes; the records are read and
//!   written by the library and by the kext.
//! - The indices count slots since the start and wrap at 2^32; a slot is its index modulo the
//!   ring's slots. Each side checks the other's index before it reads by it.
//! - AWDL, the link between nearby Apple devices that AirDrop uses, has a description, registers
//!   and four rings of its own (`RWL_REG_AWDL_*`), of the same form and rules. It starts and stops
//!   apart from the Wi-Fi, and a refusal there leaves the Wi-Fi running.
//! - A side wakes the other only where it asked: a producer when its index passes the consumer's
//!   `wake_at`, a consumer when its index passes the producer's `space_at` (`rwl_passed`, in the
//!   header). A side that goes idle writes the index it waits past, then looks at the ring again.

/// The PCI vendor ID, the placeholder the reims-graphics device has too.
pub const RWL_PCI_VENDOR_ID: u32 = 0x1234;
/// The PCI device ID.
pub const RWL_PCI_DEVICE_ID: u32 = 0x5248;
/// The PCI class code: a network controller of the "other" kind.
pub const RWL_PCI_CLASS: u32 = 0x02_8000;

/// The size of BAR 0: the registers, then the MSI-X table and its pending bits.
pub const RWL_BAR_SIZE: u32 = 0x2000;
/// Where BAR 0's MSI-X table is, of one vector.
pub const RWL_MSIX_TABLE: u32 = 0x1000;
/// Where BAR 0's MSI-X pending bits are.
pub const RWL_MSIX_PENDING: u32 = 0x1800;

/// Reads [`RWL_MAGIC`]. Each register is 32 bits wide.
pub const RWL_REG_MAGIC: u32 = 0x00;
/// Reads [`RWL_VERSION`].
pub const RWL_REG_VERSION: u32 = 0x04;
/// Reads the station's own address, its first four bytes, the first lowest.
pub const RWL_REG_ADDRESS_LO: u32 = 0x08;
/// Reads the address's last two bytes.
pub const RWL_REG_ADDRESS_HI: u32 = 0x0c;
/// Reads the state, one of `RWL_STATUS_*`.
pub const RWL_REG_STATUS: u32 = 0x10;
/// The low half of the [`RwlConfig`]'s address in the guest's memory.
pub const RWL_REG_CONFIG_LO: u32 = 0x14;
/// The high half of it.
pub const RWL_REG_CONFIG_HI: u32 = 0x18;
/// Written, starts or stops the device (`RWL_CONTROL_*`), before the write completes.
pub const RWL_REG_CONTROL: u32 = 0x1c;
/// Written, wakes the device for each ring whose bit is set (`1 << RWL_RING_*`).
pub const RWL_REG_DOORBELL: u32 = 0x20;
/// Written, says whether macOS has the Wi-Fi link: 1 once macOS itself reports it up, for a join of
/// its own as for the host's connection, and 0 once it reports it down or the kext ended it. The
/// device goes by this alone, and by no [`RWL_EVENT_LINK`], for whether the guest can do without its
/// wired card, as macOS may leave a link that it was told of. 0 from each start, and after a stop,
/// a refusal or a reset; a write to a stopped device counts for nothing.
pub const RWL_REG_LINK: u32 = 0x24;

/// Reads what the device offers beside the Wi-Fi, a bit each (`RWL_FEATURE_*`). It read 0 before
/// there was any.
pub const RWL_REG_FEATURES: u32 = 0x28;
/// The low half of the AWDL side's [`RwlConfig`]'s address in the guest's memory.
pub const RWL_REG_AWDL_CONFIG_LO: u32 = 0x40;
/// The high half of it.
pub const RWL_REG_AWDL_CONFIG_HI: u32 = 0x44;
/// Written, starts or stops the AWDL side (`RWL_CONTROL_*`), before the write completes. It starts
/// only where [`RWL_FEATURE_AWDL`] is set, and whether or not the Wi-Fi side runs.
pub const RWL_REG_AWDL_CONTROL: u32 = 0x48;
/// Reads the AWDL side's state, one of `RWL_STATUS_*`.
pub const RWL_REG_AWDL_STATUS: u32 = 0x4c;
/// Written, wakes the AWDL side for each ring whose bit is set (`1 << RWL_RING_*`). Both sides wake
/// the guest by the one interrupt.
pub const RWL_REG_AWDL_DOORBELL: u32 = 0x50;
/// Reads on which of AWDL's 5 GHz meeting channels the host may put its radio, a bit each
/// (`RWL_AWDL_CHANNEL_*`), the same for as long as the machine is on. The host picks the channel,
/// one for all the windows of a [`RwlAwdlClock`] where its radio can do no more, so with a bit set
/// the guest takes windows that are all on that channel, as it takes windows all on channel 6. At 0
/// the host uses channel 6 alone. [`RWL_AWDL_SOLO`] is among the bits, and none that is not named
/// here means anything.
pub const RWL_REG_AWDL_CHANNELS: u32 = 0x54;
/// The first of seven registers that read the body of an HT Capabilities element: 26 bytes as 802.11
/// lays them out, the first in the lowest byte. It says what the host's AWDL link does, for the
/// guest's AWDL frames to tell other devices. The same for as long as the machine is on. All 0 where
/// the host names none. The last two bytes are 0 always: macOS takes no element that uses them.
pub const RWL_REG_AWDL_HT: u32 = 0x58;
/// The first of three registers that read the 12 bytes of a VHT Capabilities element, as those above.
pub const RWL_REG_AWDL_VHT: u32 = 0x74;
/// Written, says once a boot how the guest's driver stands with its macOS, one of `RWL_DRIVER_*`,
/// for the host to tell its user and for nothing else: a word it does not know is told as such. A
/// driver that does not start writes it too, with the device stopped. Reads what was written, 0
/// until then and after a reset; a second word before one counts for nothing. A device that has no
/// such register drops the word, and a driver that never writes it is one from before there was the
/// register.
pub const RWL_REG_DRIVER: u32 = 0x80;

/// A bit of [`RWL_REG_FEATURES`]: the host's radio can do AWDL, and the `RWL_REG_AWDL_*` are there.
pub const RWL_FEATURE_AWDL: u32 = 1;

/// A bit of [`RWL_REG_AWDL_CHANNELS`]: channel 44.
pub const RWL_AWDL_CHANNEL_44: u32 = 1;
/// A bit of [`RWL_REG_AWDL_CHANNELS`]: channel 149.
pub const RWL_AWDL_CHANNEL_149: u32 = 2;
/// A bit of [`RWL_REG_AWDL_CHANNELS`] that is no channel: the host's radio can stay on channel 149
/// for as long as the guest and its peer are there, as nothing of the host's own takes part of its
/// time. It holds for when the machine started.
pub const RWL_AWDL_SOLO: u32 = 0x40;

/// The driver knows this macOS's build and has started.
pub const RWL_DRIVER_STARTS: u32 = 1;
/// The driver does not know the build, and does not start. Apple's Wi-Fi is built of the types of
/// one it knows.
pub const RWL_DRIVER_SAME_TYPES: u32 = 2;
/// The same, but a type of Apple's Wi-Fi is another, gone or new.
pub const RWL_DRIVER_OTHER_TYPES: u32 = 3;
/// The same, and the types could not be compared.
pub const RWL_DRIVER_NO_TYPES: u32 = 4;

/// What [`RWL_REG_MAGIC`] reads: "RWLN".
pub const RWL_MAGIC: u32 = 0x4e4c_5752;
/// The wire's version. A kext of another version leaves the device alone.
pub const RWL_VERSION: u32 = 1;

/// The device is stopped: it reads and writes nothing in the guest's memory.
pub const RWL_STATUS_STOPPED: u32 = 0;
/// The device runs. The guest starts it only once macOS has taken its network interface, so this
/// is what tells the host that the guest has Wi-Fi: until then, and again once it is gone, the
/// guest needs its wired card plugged in. A kext that Graft or its own check refuses never starts
/// the device.
pub const RWL_STATUS_RUNNING: u32 = 1;
/// The device refused the description, or an index no ring can hold, and stopped.
pub const RWL_STATUS_REFUSED: u32 = 2;

/// Stops the device and forgets the rings.
pub const RWL_CONTROL_STOP: u32 = 0;
/// Starts the device on the description at [`RWL_REG_CONFIG_LO`]. The guest writes it last, once
/// its network interface is macOS's ([`RWL_STATUS_RUNNING`]).
pub const RWL_CONTROL_START: u32 = 1;

/// The ring of frames the guest sends.
pub const RWL_RING_TRANSMIT: u32 = 0;
/// The ring of frames the guest receives.
pub const RWL_RING_RECEIVE: u32 = 1;
/// The ring of the guest's requests (`RWL_REQUEST_*`).
pub const RWL_RING_REQUEST: u32 = 2;
/// The ring of the device's events (`RWL_EVENT_*`).
pub const RWL_RING_EVENT: u32 = 3;
/// How many rings there are.
pub const RWL_RINGS: usize = 4;

/// The fewest slots of a ring; their number is a power of two.
pub const RWL_SLOTS_MIN: u32 = 16;
/// The most slots of a ring.
pub const RWL_SLOTS_MAX: u32 = 4096;
/// What a ring's address is a multiple of.
pub const RWL_RING_ALIGN: u32 = 64;
/// The largest slot. A slot's buffer lies in one run of the guest's memory.
pub const RWL_SLOT_SIZE_MAX: u32 = 65536;
/// The longest frame: 1500 bytes behind an Ethernet header and one VLAN tag. A frame ring's
/// slots are at least this large.
pub const RWL_FRAME_MAX: u32 = 1518;
/// The shortest frame: an Ethernet header.
pub const RWL_FRAME_MIN: u32 = 14;
/// The longest request, which a request ring's slots are at least as large as.
pub const RWL_REQUEST_MAX: u32 = 124;
/// The longest event, which an event ring's slots are at least as large as.
pub const RWL_EVENT_MAX: u32 = 2156;

/// The longest network name.
pub const RWL_SSID_MAX: usize = 32;
/// The most bytes a join's key holds.
pub const RWL_KEY_MAX: usize = 64;
/// The most bytes of information elements behind an event.
pub const RWL_ELEMENTS_MAX: u32 = 2048;

/// A request: scan. `RwlScan`.
pub const RWL_REQUEST_SCAN: u32 = 1;
/// A request: end the scan. The header alone.
pub const RWL_REQUEST_SCAN_STOP: u32 = 2;
/// A request: join a network. `RwlJoin`.
pub const RWL_REQUEST_JOIN: u32 = 3;
/// A request: leave the network. The header alone.
pub const RWL_REQUEST_LEAVE: u32 = 4;
/// A request: the guest turned its Wi-Fi on or off. `RwlPower`.
pub const RWL_REQUEST_POWER: u32 = 5;
/// A request: the station's address from now on. `RwlAddress`.
pub const RWL_REQUEST_ADDRESS: u32 = 6;

/// An event: a network the scan `id` names found. `RwlNetworkEvent`, then its elements.
pub const RWL_EVENT_NETWORK: u32 = 1;
/// An event: the scan `id` names ended. `RwlScanDone`.
pub const RWL_EVENT_SCAN_DONE: u32 = 2;
/// An event: the join `id` names failed. `RwlJoinFailed`.
pub const RWL_EVENT_JOIN_FAILED: u32 = 3;
/// An event: the link came up or went down. `RwlLink`, then the network's elements. Its `id` is
/// the join it answers, or 0 where the host's own connection changed.
pub const RWL_EVENT_LINK: u32 = 4;
/// An event: the link's quality, every few seconds while it is up. `RwlQualityEvent`.
pub const RWL_EVENT_QUALITY: u32 = 5;

/// An event: tell macOS that the adapter is there and its firmware up, as after a power-on. The
/// header alone. Only a harness makes the host send it.
pub const RWL_EVENT_READY: u32 = 6;

/// A bit of [`RwlPower`]'s `on`: the guest's Wi-Fi is on.
pub const RWL_POWER_ON: u32 = 1;
/// A bit of [`RwlPower`]'s `on`, beside [`RWL_POWER_ON`]: the kext tells macOS of networks on
/// 6 GHz. Without it the host tells such a network as one on 5 GHz.
pub const RWL_POWER_SIX: u32 = 2;

/// A network with no key.
pub const RWL_SECURITY_OPEN: u8 = 0;
/// WPA2 with a shared key.
pub const RWL_SECURITY_WPA2: u8 = 1;
/// WPA3 with a password (SAE).
pub const RWL_SECURITY_WPA3: u8 = 2;

/// A join's key: none.
pub const RWL_KEY_NONE: u8 = 0;
/// A join's key: the 32-byte pairwise master key.
pub const RWL_KEY_PMK: u8 = 1;
/// A join's key: the password's own bytes.
pub const RWL_KEY_PASSWORD: u8 = 2;

/// A band: 2.4 GHz.
pub const RWL_BAND_2: u8 = 1;
/// A band: 5 GHz.
pub const RWL_BAND_5: u8 = 2;
/// A band: 6 GHz.
pub const RWL_BAND_6: u8 = 3;

/// A rate of the original standards.
pub const RWL_PHY_LEGACY: u8 = 0;
/// An 802.11n rate.
pub const RWL_PHY_HT: u8 = 1;
/// An 802.11ac rate.
pub const RWL_PHY_VHT: u8 = 2;
/// An 802.11ax rate.
pub const RWL_PHY_HE: u8 = 3;
/// An 802.11be rate.
pub const RWL_PHY_EHT: u8 = 4;

/// A scan ended with the networks it found.
pub const RWL_SCAN_OK: u32 = 0;
/// A scan the host could not run.
pub const RWL_SCAN_FAILED: u32 = 1;

/// A join failed: no reason the others name.
pub const RWL_JOIN_FAILED_OTHER: u32 = 0;
/// A join failed: the network refused the key.
pub const RWL_JOIN_FAILED_KEY: u32 = 1;
/// A join failed: no such network answers.
pub const RWL_JOIN_FAILED_NOT_FOUND: u32 = 2;
/// A join failed: the network did not answer in time.
pub const RWL_JOIN_FAILED_TIMEOUT: u32 = 3;
/// A join failed: the host does not offer this kind of security.
pub const RWL_JOIN_FAILED_SECURITY: u32 = 4;
/// A join failed: a newer join, or a leave, took its place.
pub const RWL_JOIN_FAILED_REPLACED: u32 = 5;

/// The link went down: the guest left.
pub const RWL_DOWN_LEFT: u32 = 0;
/// The link went down: the host's connection ended or moved to another network.
pub const RWL_DOWN_HOST: u32 = 1;
/// The link went down: the guest turned its Wi-Fi off.
pub const RWL_DOWN_POWER: u32 = 2;

/// An AWDL request: turn it on or off. `RwlAwdlPower`. Off forgets all that was asked since it was
/// turned on, and is how the guest changes its address.
pub const RWL_AWDL_REQUEST_POWER: u32 = 1;
/// An AWDL request: the periodic synchronisation frame's records from now on. `RwlAwdlTemplate`,
/// then the records; none ends the frame.
pub const RWL_AWDL_REQUEST_TEMPLATE: u32 = 2;
/// An AWDL request: the master indication frame's records from now on, which the host repeats.
/// `RwlAwdlRepeat`, then the records; none ends the frame.
pub const RWL_AWDL_REQUEST_REPEAT: u32 = 3;
/// An AWDL request: send one action frame. `RwlAwdlSend`, then its records.
/// [`RWL_AWDL_EVENT_SENT`] answers it.
pub const RWL_AWDL_REQUEST_SEND: u32 = 4;
/// An AWDL request: whose clock to follow, and what the frames say of the election. `RwlAwdlRole`.
pub const RWL_AWDL_REQUEST_ROLE: u32 = 5;
/// An AWDL request: where to be in each of the 16 windows. `RwlAwdlSequence`.
pub const RWL_AWDL_REQUEST_SEQUENCE: u32 = 6;

/// An AWDL event: AWDL came on, or could not, or ended. `RwlAwdlState`.
pub const RWL_AWDL_EVENT_STATE: u32 = 1;
/// An AWDL event: an action frame the host heard. `RwlAwdlFrame`, then its body, from the category
/// byte on.
pub const RWL_AWDL_EVENT_FRAME: u32 = 2;
/// An AWDL event: the clock of the windows, whenever it changed and once a second. `RwlAwdlClock`.
pub const RWL_AWDL_EVENT_CLOCK: u32 = 3;
/// An AWDL event: what became of the frame [`RWL_AWDL_REQUEST_SEND`] `id` names, or that the host
/// could not take the records of a template or repeat of that `id`. `RwlAwdlSent`.
pub const RWL_AWDL_EVENT_SENT: u32 = 4;

/// The most bytes of records behind an [`RwlAwdlTemplate`].
pub const RWL_AWDL_TEMPLATE_MAX: u32 = 1828;
/// The most bytes of records behind an [`RwlAwdlRepeat`] or an [`RwlAwdlSend`].
pub const RWL_AWDL_RECORDS_MAX: u32 = 1200;
/// The most bytes of a body behind an [`RwlAwdlFrame`].
pub const RWL_AWDL_BODY_MAX: u32 = 2304;
/// The longest AWDL request, which its request ring's slots are at least as large as.
pub const RWL_AWDL_REQUEST_MAX: u32 = 1848;
/// The longest AWDL event, which its event ring's slots are at least as large as.
pub const RWL_AWDL_EVENT_MAX: u32 = 2344;
/// The windows of one round, each 64 TU long, a TU being 1024 microseconds.
pub const RWL_AWDL_WINDOWS: usize = 16;

/// AWDL is on.
pub const RWL_AWDL_ON: u32 = 0;
/// AWDL is off, as the guest asked.
pub const RWL_AWDL_OFF: u32 = 1;
/// AWDL is off: the host's radio cannot do it now, for its own connection or another VM.
pub const RWL_AWDL_BUSY: u32 = 2;
/// AWDL is off: the host does not let the VM have it, or failed at it.
pub const RWL_AWDL_REFUSED: u32 = 3;

/// The guest's clock is the one others follow.
pub const RWL_AWDL_MASTER: u32 = 1;
/// The guest follows `master`'s clock.
pub const RWL_AWDL_SLAVE: u32 = 2;

/// Send it as soon as the radio can.
pub const RWL_AWDL_SEND_NOW: u8 = 0;
/// Send it in the window [`RwlAwdlSend`] names.
pub const RWL_AWDL_SEND_WINDOW: u8 = 1;
/// Send it when the peer it is for is next where the host is, which waits for a peer not heard yet.
pub const RWL_AWDL_SEND_PEER: u8 = 2;

/// It left, and the peer acknowledged it, if it was for one.
pub const RWL_AWDL_SENT_OK: u32 = 0;
/// It left, and no peer acknowledged it.
pub const RWL_AWDL_SENT_UNHEARD: u32 = 1;
/// It did not leave in the time it had.
pub const RWL_AWDL_SENT_EXPIRED: u32 = 2;
/// The host could not read its records, or the radio did not take it.
pub const RWL_AWDL_SENT_REFUSED: u32 = 3;

/// A bit of [`RwlAwdlFrame`]'s `flags`: `time` is the radio's own, not the host's as it read the
/// frame.
pub const RWL_AWDL_FRAME_EXACT: u32 = 1;
/// A bit of [`RwlAwdlFrame`]'s `flags`: its sender had sent it before.
pub const RWL_AWDL_FRAME_RETRY: u32 = 2;

/// One ring, as the guest describes it.
#[repr(C)]
pub struct RwlRing {
    /// The ring's address in the guest's memory: an [`RwlRingState`], then its slots
    /// ([`RwlSlot`]), in one run.
    pub address: u64,
    /// How many slots it has.
    pub slots: u32,
    /// The size of each slot's buffer.
    pub slot_size: u32,
}

/// What the guest starts the device with.
#[repr(C)]
pub struct RwlConfig {
    /// [`RWL_VERSION`].
    pub version: u32,
    /// [`RWL_RINGS`].
    pub rings: u32,
    /// The rings, by `RWL_RING_*`.
    pub ring: [RwlRing; RWL_RINGS],
}

/// A ring's indices, each side's in a 64-byte line of its own.
#[repr(C)]
pub struct RwlRingState {
    /// The slots the producer filled.
    pub producer: u32,
    /// The producer waits for room, for `consumer` to pass this.
    pub space_at: u32,
    /// Not used.
    pub producer_pad: [u32; 14],
    /// The slots the consumer is done with.
    pub consumer: u32,
    /// The consumer waits for `producer` to pass this.
    pub wake_at: u32,
    /// Not used.
    pub consumer_pad: [u32; 14],
}

/// A slot of a ring.
#[repr(C)]
pub struct RwlSlot {
    /// The buffer's address in the guest's memory, which the guest writes before it starts the
    /// device and the device reads once, at the start.
    pub address: u64,
    /// How many bytes of the buffer the producer filled.
    pub length: u32,
    /// 0.
    pub flags: u32,
}

/// What every record starts with.
#[repr(C)]
pub struct RwlHeader {
    /// `RWL_REQUEST_*` or `RWL_EVENT_*`.
    pub kind: u32,
    /// The record's length in bytes, this header and what follows its struct included.
    pub length: u32,
    /// A scan's or a join's number, which the guest gives it, never 0; else 0.
    pub id: u32,
    /// 0.
    pub reserved: u32,
}

/// A network the host's radio hears.
#[repr(C)]
pub struct RwlNetwork {
    /// The network's name, `ssid_length` bytes of it.
    pub ssid: [u8; RWL_SSID_MAX],
    /// The access point's address.
    pub bssid: [u8; 6],
    /// The name's length.
    pub ssid_length: u8,
    /// `RWL_BAND_*`.
    pub band: u8,
    /// The primary channel.
    pub channel: u8,
    /// The channel number at the middle of the whole width.
    pub center: u8,
    /// The width in MHz: 20, 40, 80, 160 or 320.
    pub width: u16,
    /// The signal in dBm.
    pub signal: i16,
    /// The noise in dBm, 0 where the host does not say.
    pub noise: i16,
    /// The time between beacons, in units of 1024 µs.
    pub beacon_interval: u16,
    /// The beacon's capability field.
    pub capability: u16,
    /// The length of the information elements that follow the event's struct.
    pub elements_length: u32,
    /// 0.
    pub reserved: [u32; 2],
}

/// How the link does.
#[repr(C)]
pub struct RwlQuality {
    /// The rate of the last frames sent, in kbit/s.
    pub transmit_kbps: u32,
    /// The rate of the last frames received, in kbit/s.
    pub receive_kbps: u32,
    /// The signal in dBm.
    pub signal: i16,
    /// The noise in dBm, 0 where the host does not say.
    pub noise: i16,
    /// The width in MHz.
    pub width: u16,
    /// `RWL_PHY_*`.
    pub phy: u8,
    /// The modulation and coding index, of one stream.
    pub mcs: u8,
    /// The spatial streams.
    pub streams: u8,
    /// 1 where the guard interval is the short one.
    pub short_guard: u8,
    /// 0.
    pub reserved: u16,
}

/// [`RWL_REQUEST_SCAN`].
#[repr(C)]
pub struct RwlScan {
    /// The header.
    pub header: RwlHeader,
    /// The one name to look for, `ssid_length` bytes of it.
    pub ssid: [u8; RWL_SSID_MAX],
    /// The name's length, 0 to look for every network.
    pub ssid_length: u32,
}

/// [`RWL_REQUEST_JOIN`]. The guest clears its slot once the device took it.
#[repr(C)]
pub struct RwlJoin {
    /// The header.
    pub header: RwlHeader,
    /// The network's name, `ssid_length` bytes of it.
    pub ssid: [u8; RWL_SSID_MAX],
    /// The access point to join through, or zeros for any.
    pub bssid: [u8; 6],
    /// The name's length, at least 1.
    pub ssid_length: u8,
    /// `RWL_SECURITY_*`.
    pub security: u8,
    /// `RWL_KEY_*`.
    pub key_kind: u8,
    /// The key's length.
    pub key_length: u8,
    /// 0.
    pub reserved: u16,
    /// The key, `key_length` bytes of it.
    pub key: [u8; RWL_KEY_MAX],
}

/// [`RWL_REQUEST_POWER`].
#[repr(C)]
pub struct RwlPower {
    /// The header.
    pub header: RwlHeader,
    /// `RWL_POWER_*`, 0 where it is off.
    pub on: u32,
}

/// [`RWL_REQUEST_ADDRESS`].
#[repr(C)]
pub struct RwlAddress {
    /// The header.
    pub header: RwlHeader,
    /// The address.
    pub address: [u8; 6],
    /// 0.
    pub reserved: u16,
}

/// [`RWL_EVENT_NETWORK`]; the information elements follow.
#[repr(C)]
pub struct RwlNetworkEvent {
    /// The header.
    pub header: RwlHeader,
    /// The network.
    pub network: RwlNetwork,
}

/// [`RWL_EVENT_SCAN_DONE`].
#[repr(C)]
pub struct RwlScanDone {
    /// The header.
    pub header: RwlHeader,
    /// `RWL_SCAN_*`.
    pub status: u32,
    /// How many networks the scan's events named.
    pub count: u32,
}

/// [`RWL_EVENT_JOIN_FAILED`].
#[repr(C)]
pub struct RwlJoinFailed {
    /// The header.
    pub header: RwlHeader,
    /// `RWL_JOIN_FAILED_*`.
    pub reason: u32,
}

/// [`RWL_EVENT_LINK`]; the information elements follow. All but `up` and `reason` is 0 where the
/// link is down.
#[repr(C)]
pub struct RwlLink {
    /// The header.
    pub header: RwlHeader,
    /// 1 up, 0 down.
    pub up: u32,
    /// `RWL_DOWN_*`, 0 where it is up.
    pub reason: u32,
    /// The network.
    pub network: RwlNetwork,
    /// How the link does.
    pub quality: RwlQuality,
}

/// [`RWL_EVENT_QUALITY`].
#[repr(C)]
pub struct RwlQualityEvent {
    /// The header.
    pub header: RwlHeader,
    /// How the link does.
    pub quality: RwlQuality,
}

/// [`RWL_AWDL_REQUEST_POWER`].
#[repr(C)]
pub struct RwlAwdlPower {
    /// The header.
    pub header: RwlHeader,
    /// 1: on, 0: off.
    pub on: u32,
    /// The AWDL interface's address while it is on.
    pub address: [u8; 6],
    /// 0.
    pub reserved: u16,
}

/// [`RWL_AWDL_REQUEST_TEMPLATE`]. As it sends the frame, the host puts the 802.11 and action headers
/// before the guest's records, and a synchronisation record of its own where they have none. In that
/// record it writes the time and the windows it really serves; every other byte stays the guest's.
#[repr(C)]
pub struct RwlAwdlTemplate {
    /// The header.
    pub header: RwlHeader,
    /// How often the frame goes out, in TU.
    pub period: u32,
}

/// [`RWL_AWDL_REQUEST_REPEAT`]. Headers and the synchronisation record as in [`RwlAwdlTemplate`].
#[repr(C)]
pub struct RwlAwdlRepeat {
    /// The header.
    pub header: RwlHeader,
    /// How long after a window's start the frame goes out, in microseconds.
    pub offset: u32,
    /// The windows it goes out in, a bit each.
    pub windows: u32,
}

/// [`RWL_AWDL_REQUEST_SEND`], whose `id` the guest gives. The host adds no record to the guest's.
#[repr(C)]
pub struct RwlAwdlSend {
    /// The header.
    pub header: RwlHeader,
    /// Whom it is for; the broadcast address for all.
    pub to: [u8; 6],
    /// The action frame's subtype.
    pub subtype: u8,
    /// `RWL_AWDL_SEND_*`.
    pub when: u8,
    /// With [`RWL_AWDL_SEND_WINDOW`], the window's number.
    pub window: u32,
    /// With [`RWL_AWDL_SEND_WINDOW`], how long after its start, in microseconds.
    pub offset: u32,
    /// After how many microseconds it is worth nothing any more; 0: the host's own limit.
    pub within: u32,
}

/// [`RWL_AWDL_REQUEST_ROLE`]. The host writes the election's record from this in the frames, whose
/// records the guest gives without one.
#[repr(C)]
pub struct RwlAwdlRole {
    /// The header.
    pub header: RwlHeader,
    /// [`RWL_AWDL_MASTER`] or [`RWL_AWDL_SLAVE`].
    pub role: u32,
    /// Whose clock the guest follows: its own address as a master.
    pub master: [u8; 6],
    /// The master at the top of the tree.
    pub top: [u8; 6],
    /// The top master's metric.
    pub top_metric: u32,
    /// The guest's own.
    pub metric: u32,
    /// The election's number.
    pub election: u16,
    /// How many masters there are up to the top one: 0 where the guest is it.
    pub depth: u8,
    /// The election's flags.
    pub flags: u8,
}

/// Where a node is in a window.
#[repr(C)]
pub struct RwlAwdlChannel {
    /// The primary channel's number, 0 for nowhere.
    pub channel: u8,
    /// `RWL_BAND_*`.
    pub band: u8,
    /// The width in MHz.
    pub width: u16,
}

/// [`RWL_AWDL_REQUEST_SEQUENCE`]. The host may be on one channel, in more or fewer windows than
/// asked: [`RwlAwdlClock`] says where.
#[repr(C)]
pub struct RwlAwdlSequence {
    /// The header.
    pub header: RwlHeader,
    /// The channel the election is held on.
    pub master: RwlAwdlChannel,
    /// Each window's.
    pub windows: [RwlAwdlChannel; RWL_AWDL_WINDOWS],
}

/// [`RWL_AWDL_EVENT_STATE`].
#[repr(C)]
pub struct RwlAwdlState {
    /// The header.
    pub header: RwlHeader,
    /// `RWL_AWDL_ON` to [`RWL_AWDL_REFUSED`].
    pub state: u32,
    /// The address in use, as the guest asked. With [`RWL_AWDL_REFUSED`], the only one the host's
    /// radio could serve, or 0 where the address is not why.
    pub address: [u8; 6],
    /// 0.
    pub reserved: u16,
}

/// [`RWL_AWDL_EVENT_FRAME`].
#[repr(C)]
pub struct RwlAwdlFrame {
    /// The header.
    pub header: RwlHeader,
    /// When it arrived, on the AWDL clock: microseconds since AWDL came on, which never step back.
    pub time: u64,
    /// Where it was heard.
    pub channel: RwlAwdlChannel,
    /// Its signal in dBm, or 0 where the host's radio does not say.
    pub signal: i16,
    /// Who sent it.
    pub from: [u8; 6],
    /// `RWL_AWDL_FRAME_*`, a bit each.
    pub flags: u32,
}

/// [`RWL_AWDL_EVENT_CLOCK`]. Window `n` starts `(n - window) * 65536` microseconds after `start`.
#[repr(C)]
pub struct RwlAwdlClock {
    /// The header.
    pub header: RwlHeader,
    /// The AWDL clock as the host wrote this ([`RwlAwdlFrame`]'s `time`), by which the guest knows
    /// how `start` lies on its own.
    pub now: u64,
    /// When window `window` starts or started, on the same clock.
    pub start: u64,
    /// That window's number, whose low four bits are its place in the round. The number macOS and
    /// the frames count by is four times this one in 16 bits, so it wraps at 16384.
    pub window: u32,
    /// Whose clock this is.
    pub master: [u8; 6],
    /// 0.
    pub reserved: u16,
    /// Where the host is in each window of a round.
    pub windows: [RwlAwdlChannel; RWL_AWDL_WINDOWS],
}

/// [`RWL_AWDL_EVENT_SENT`].
#[repr(C)]
pub struct RwlAwdlSent {
    /// The header.
    pub header: RwlHeader,
    /// `RWL_AWDL_SENT_*`.
    pub result: u32,
}

// The sizes and offsets of wire version 1. The guest's build and QEMU's check the same numbers
// (`include/reims_wlan_wire_sizes.h`); one that moves moves the version.
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(RWL_VERSION == 1);
    assert!(size_of::<RwlRing>() == 16);
    assert!(size_of::<RwlConfig>() == 72);
    assert!(size_of::<RwlRingState>() == 128);
    assert!(offset_of!(RwlRingState, consumer) == 64);
    assert!(size_of::<RwlSlot>() == 16);
    assert!(size_of::<RwlHeader>() == 16);
    assert!(size_of::<RwlNetwork>() == 64);
    assert!(size_of::<RwlQuality>() == 20);
    assert!(size_of::<RwlScan>() == 52);
    assert!(size_of::<RwlJoin>() == RWL_REQUEST_MAX as usize);
    assert!(size_of::<RwlPower>() == 20);
    assert!(size_of::<RwlAddress>() == 24);
    assert!(size_of::<RwlNetworkEvent>() == 80);
    assert!(size_of::<RwlScanDone>() == 24);
    assert!(size_of::<RwlJoinFailed>() == 20);
    assert!(size_of::<RwlLink>() == 108);
    assert!(size_of::<RwlQualityEvent>() == 36);
    assert!(RWL_EVENT_MAX as usize == size_of::<RwlLink>() + RWL_ELEMENTS_MAX as usize);
    assert!(size_of::<RwlAwdlPower>() == 28);
    assert!(size_of::<RwlAwdlTemplate>() == 20);
    assert!(size_of::<RwlAwdlRepeat>() == 24);
    assert!(size_of::<RwlAwdlSend>() == 36);
    assert!(size_of::<RwlAwdlRole>() == 44);
    assert!(size_of::<RwlAwdlChannel>() == 4);
    assert!(size_of::<RwlAwdlSequence>() == 84);
    assert!(size_of::<RwlAwdlState>() == 28);
    assert!(size_of::<RwlAwdlFrame>() == 40);
    assert!(size_of::<RwlAwdlClock>() == 112);
    assert!(size_of::<RwlAwdlSent>() == 20);
    assert!(
        RWL_AWDL_REQUEST_MAX as usize
            == size_of::<RwlAwdlTemplate>() + RWL_AWDL_TEMPLATE_MAX as usize
    );
    assert!(RWL_AWDL_EVENT_MAX as usize == size_of::<RwlAwdlFrame>() + RWL_AWDL_BODY_MAX as usize);
};
