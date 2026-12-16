//! What the arbiter keeps of BR/EDR's link keys from run to run: whose each peer's current key
//! is, a guest's or the host's. It is plain data, which the runner loads from the service's
//! state file and saves there when it changes ([`Records::from_bytes`], [`Records::to_bytes`]);
//! the arbiter reads and writes no file.
//!
//! It keeps no address, and no key but the guests' own and the shared ones below: every guest
//! identity, peer and key is kept as a keyed 64-bit hash (SipHash-2-4, under a key made once
//! from the runner's random bytes and kept with the records), which is enough to find a peer
//! again and to see a key change.
//!
//! - **The guests' claims.** For each guest identity (the address its controller model names,
//!   [`HELLO`](reims_vgpu_wireless::bluetooth::sharing::HELLO)), the peers whose current key is
//!   that guest's, each with the order it was made in, the host's key for the peer at that
//!   time, and the guest's key with its type where the arbiter saw them, which the bridge gives
//!   the host's link to the peer. A guest's pairing with a peer, or its own key's use with it,
//!   makes the claim; the guest's forgetting the peer, another guest's pairing with it or the
//!   host's ends it, and so does the bridge's giving the host the guest's key, which makes the
//!   key shared.
//! - **The host's keys.** For each peer the host was seen to hold a key for, by the probe or by
//!   its own pairing, that key, so that a host pairing made where the arbiter did not see it
//!   shows as a changed key, and the key's type where its pairing showed it.
//! - **The shared keys.** For each guest identity and peer whose one key the guest and the host
//!   both use, the bridge's ([`crate::arbiter`]'s module `bridge`): the key itself, its type,
//!   the stand-in the guest holds for it where the bridge gave it one, the host's key's hash
//!   when the key was last the host's, and the side that last held a link to the peer. These
//!   keys and the guests' own are the parts kept whole, as the bridge gives them to R: the
//!   runner keeps the records' bytes in a file only the service reads.

use crate::arbiter::Stack;
use crate::bounded::Table;

/// The most guest identities kept: one for each VM on the host that used classic Bluetooth
/// (INFERRED: a host keeps a handful of VMs). Past it, the identity whose newest claim is the
/// oldest is dropped.
pub const MAX_IDENTITIES: usize = 32;

/// The most peers kept for each guest identity (INFERRED: a computer's paired classic devices
/// are a handful). Past it, the oldest claim is dropped.
pub const MAX_PEERS: usize = 64;

/// The most peers kept with the host's key (INFERRED: as [`MAX_PEERS`], for every host pairing
/// the toggle saw). Past it, the oldest is dropped.
pub const MAX_HOST_KEYS: usize = 256;

/// The most shared keys kept (INFERRED: as [`MAX_PEERS`]). Past it, the one made or used
/// longest ago is dropped.
pub const MAX_SHARED: usize = 64;

/// The first bytes of the records' bytes, naming them and their layout.
const MAGIC: [u8; 8] = *b"RVBTKEY1";

/// Why bytes are no records.
const NOT_RECORDS: &str = "not BR/EDR key records";
/// Why bytes are no records: they end too soon.
const TRUNCATED: &str = "BR/EDR key records cut short";
/// Why bytes are no records: they hold more than the records keep.
const PAST_BOUNDS: &str = "BR/EDR key records past their bounds";
/// Why bytes are no records: bytes follow their end.
const TRAILING: &str = "BR/EDR key records with bytes past their end";
/// Why bytes are no records: a value is out of its range.
const OUT_OF_RANGE: &str = "BR/EDR key records with a value out of its range";

/// A BR/EDR link key's 16 bytes. Its debug form shows none of them.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LinkKey(pub [u8; 16]);

impl std::fmt::Debug for LinkKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LinkKey(..)")
    }
}

/// A peer's one key that a guest and the host both use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shared {
    /// The stand-in the guest holds for the key, where the bridge gave it one.
    pub stand_in: Option<LinkKey>,
    /// The key, as the peer holds it.
    pub key: LinkKey,
    /// The key's type, as a Link Key Notification gives it.
    pub key_type: u8,
    /// The hash of the host's key for the peer when the key was last the host's: a probe's
    /// other key is the host's new pairing.
    pub host_key: u64,
    /// The side that last held a link to the peer.
    pub last: Stack,
    /// When it was made or its key last changed, in the records' order.
    pub order: u64,
}

/// A guest's claim on a peer's key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Claim {
    /// When it was made, in the records' order: a larger one is newer.
    pub order: u64,
    /// The host's key for the peer when it was made, where the host was known to hold one.
    pub host_key: Option<u64>,
    /// The guest's key for the peer, where the arbiter saw it, for the host's link to the peer
    /// ([`crate::arbiter`]'s module `bridge`).
    pub key: Option<LinkKey>,
    /// That key's type, where its Link Key Notification gave it.
    pub key_type: Option<u8>,
}

/// The host's key for a peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostKey {
    /// The key's hash.
    key: u64,
    /// When it was seen, in the records' order.
    order: u64,
    /// Its type, where the host's pairing showed it.
    key_type: Option<u8>,
}

/// Whose each peer's current link key is: the guests' claims and the host's keys, all by hash.
/// Its debug form shows only how many it keeps, never the hash's key.
#[derive(Clone, PartialEq, Eq)]
pub struct Records {
    /// The hash's key, its first half.
    k0: u64,
    /// The hash's key, its second half.
    k1: u64,
    /// The order the next claim or host key takes.
    next: u64,
    /// Each guest identity's claims, by the identity's hash, each by the peer's hash.
    guests: Table<u64, Table<u64, Claim>>,
    /// The host's keys, by the peer's hash.
    host: Table<u64, HostKey>,
    /// The shared keys, by the guest identity's hash and the peer's.
    shared: Table<(u64, u64), Shared>,
    /// Whether they changed since the runner last took them to save.
    changed: bool,
}

impl std::fmt::Debug for Records {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Records")
            .field("guests", &self.guests.len())
            .field("host", &self.host.len())
            .field("shared", &self.shared.len())
            .field("changed", &self.changed)
            .finish_non_exhaustive()
    }
}

impl Records {
    /// No claims and no host keys, hashing under a key made from `seed`, the runner's random
    /// bytes.
    pub fn new(seed: [u8; 16]) -> Records {
        let first = seed.first_chunk::<8>().copied().unwrap_or_default();
        let last = seed.last_chunk::<8>().copied().unwrap_or_default();
        Records {
            k0: u64::from_le_bytes(first),
            k1: u64::from_le_bytes(last),
            next: 0,
            guests: Table::new(MAX_IDENTITIES),
            host: Table::new(MAX_HOST_KEYS),
            shared: Table::new(MAX_SHARED),
            changed: false,
        }
    }

    /// Whether they changed since the last [`Records::take_changed`].
    pub fn changed(&self) -> bool {
        self.changed
    }

    /// Whether they changed since the last call, which clears it: the runner saves them then.
    pub fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    /// The keyed hash of `bytes`, an address or a key.
    pub(crate) fn hash(&self, bytes: &[u8]) -> u64 {
        siphash(self.k0, self.k1, bytes)
    }

    /// The newest guest claim on `peer`: the claiming identity's hash, and the claim.
    pub(crate) fn claim(&self, peer: [u8; 6]) -> Option<(u64, Claim)> {
        let p = self.hash(&peer);
        let claims = self.guests.iter();
        let mine = claims.filter_map(|(id, peers)| peers.get(&p).map(|c| (*id, *c)));
        mine.max_by_key(|(_, c)| c.order)
    }

    /// The host's key for `peer`, where it was seen to hold one.
    pub(crate) fn host_key(&self, peer: [u8; 6]) -> Option<u64> {
        self.host.get(&self.hash(&peer)).map(|h| h.key)
    }

    /// The type of the host's key for `peer`, where its pairing showed it.
    pub(crate) fn host_key_type(&self, peer: [u8; 6]) -> Option<u8> {
        self.host.get(&self.hash(&peer)).and_then(|h| h.key_type)
    }

    /// The order a new claim or host key takes.
    fn order(&mut self) -> u64 {
        let order = self.next;
        self.next = self.next.saturating_add(1);
        order
    }

    /// The guest named `identity` holds `peer`'s current key, from its pairing with the peer or
    /// its own key's use: its claim is made, with `host_key`, the host's key then, and the
    /// guest's key its claim kept, until [`Records::guest_key`] gives it; every other guest's
    /// claim on the peer ends, and so does every shared key of the peer's.
    pub(crate) fn guest_paired(&mut self, identity: [u8; 6], peer: [u8; 6], host_key: Option<u64>) {
        let id = self.hash(&identity);
        let p = self.hash(&peer);
        let kept = self.guests.get(&id).and_then(|peers| peers.get(&p));
        let (key, key_type) = kept.map_or((None, None), |c| (c.key, c.key_type));
        for (other, peers) in self.guests.iter_mut() {
            if *other != id {
                peers.remove(&p);
            }
        }
        self.guests.retain(|_, peers| !peers.is_empty());
        self.shared.retain(|(_, of), _| *of != p);
        let claim = Claim {
            order: self.order(),
            host_key,
            key,
            key_type,
        };
        if !self.guests.contains_key(&id) && self.guests.len() >= self.guests.capacity() {
            let stalest = self.guests.iter().min_by_key(|(_, peers)| newest(peers));
            if let Some(stalest) = stalest.map(|(k, _)| *k) {
                self.guests.remove(&stalest);
            }
        }
        if !self.guests.contains_key(&id) {
            let _ = self.guests.insert(id, Table::new(MAX_PEERS));
        }
        if let Some(peers) = self.guests.get_mut(&id) {
            if !peers.contains_key(&p) && peers.len() >= peers.capacity() {
                let oldest = peers.iter().min_by_key(|(_, c)| c.order).map(|(k, _)| *k);
                if let Some(oldest) = oldest {
                    peers.remove(&oldest);
                }
            }
            let _ = peers.insert(p, claim);
        }
        self.changed = true;
    }

    /// The guest named `identity` holds `key` for `peer`, of `key_type` where its Link Key
    /// Notification gave it: kept with its claim, with the type the claim kept where the key is
    /// the one it kept and no type is given. Nothing where it has no claim on the peer.
    pub(crate) fn guest_key(
        &mut self,
        identity: [u8; 6],
        peer: [u8; 6],
        key: LinkKey,
        key_type: Option<u8>,
    ) {
        let id = self.hash(&identity);
        let p = self.hash(&peer);
        let claims = self.guests.get_mut(&id);
        let Some(claim) = claims.and_then(|peers| peers.get_mut(&p)) else {
            return;
        };
        let kept = claim.key_type.filter(|_| claim.key == Some(key));
        claim.key = Some(key);
        claim.key_type = key_type.or(kept);
        self.changed = true;
    }

    /// The guest named `identity` has no key for `peer` (its Negative Reply): its claim ends.
    pub(crate) fn guest_forgot(&mut self, identity: [u8; 6], peer: [u8; 6]) {
        let id = self.hash(&identity);
        let p = self.hash(&peer);
        let gone = self.guests.get_mut(&id).and_then(|peers| peers.remove(&p));
        self.guests.retain(|_, peers| !peers.is_empty());
        self.changed |= gone.is_some();
    }

    /// The host holds `key`, the hash of its key for `peer`: kept as the host's key, and where
    /// `paired` (the host's own pairing with the peer), every guest's claim on the peer ends.
    pub(crate) fn host_keyed(&mut self, peer: [u8; 6], key: u64, paired: bool) {
        let p = self.hash(&peer);
        if paired {
            for (_, peers) in self.guests.iter_mut() {
                peers.remove(&p);
            }
            self.guests.retain(|_, peers| !peers.is_empty());
        }
        if self.host.get(&p).is_some_and(|h| h.key == key) && !paired {
            return;
        }
        if !self.host.contains_key(&p) && self.host.len() >= self.host.capacity() {
            let oldest = self
                .host
                .iter()
                .min_by_key(|(_, h)| h.order)
                .map(|(k, _)| *k);
            if let Some(oldest) = oldest {
                self.host.remove(&oldest);
            }
        }
        let held = HostKey {
            key,
            order: self.order(),
            key_type: None,
        };
        let _ = self.host.insert(p, held);
        self.changed = true;
    }

    /// The host paired `peer`, making `key` of `key_type` (its Link Key Notification): kept as
    /// the host's key, as [`Records::host_keyed`] keeps it, with its type; every guest's claim
    /// on the peer ends, and every shared key of the peer's is that key now, which the peer
    /// holds.
    pub(crate) fn host_paired(&mut self, peer: [u8; 6], key: LinkKey, key_type: u8) {
        let hash = self.hash(&key.0);
        self.host_keyed(peer, hash, true);
        let p = self.hash(&peer);
        if let Some(held) = self.host.get_mut(&p) {
            held.key_type = Some(key_type);
        }
        let order = self.order();
        for ((_, of), shared) in self.shared.iter_mut() {
            if *of == p {
                shared.key = key;
                shared.key_type = key_type;
                shared.host_key = hash;
                shared.order = order;
            }
        }
    }

    /// The host's link to `peer` authenticated with `key`, of `key_type`, which the bridge gave
    /// it from a guest's claim or a shared key, the host then hearing its Link Key
    /// Notification: kept as the host's key, as [`Records::host_paired`] keeps it, and, from a
    /// claim, shared with the claiming guest, whose own key stands in for it, the host holding
    /// the link.
    pub(crate) fn host_given(&mut self, peer: [u8; 6], key: LinkKey, key_type: u8) {
        let claim = self.claim(peer);
        self.host_paired(peer, key, key_type);
        let Some((id, claim)) = claim else {
            return;
        };
        let shared = Shared {
            stand_in: claim.key,
            key,
            key_type,
            host_key: self.hash(&key.0),
            last: Stack::Host,
            order: 0,
        };
        let p = self.hash(&peer);
        self.shared_by(id, p, shared);
    }

    /// The host holds no key for `peer` (the probe's Negative Reply).
    pub(crate) fn host_unkeyed(&mut self, peer: [u8; 6]) {
        let p = self.hash(&peer);
        self.changed |= self.host.remove(&p).is_some();
    }

    /// The guest named `identity` went for good (its VM deleted): its claims and shared keys
    /// end, and its peers are no longer kept for it.
    pub fn forget(&mut self, identity: [u8; 6]) {
        let id = self.hash(&identity);
        let shared = self.shared.len();
        self.shared.retain(|(of, _), _| *of != id);
        self.changed |= self.guests.remove(&id).is_some() || self.shared.len() != shared;
    }

    /// The key the guest named `identity` and the host share for `peer`, where they share one.
    pub(crate) fn shared(&self, identity: [u8; 6], peer: [u8; 6]) -> Option<Shared> {
        let key = (self.hash(&identity), self.hash(&peer));
        self.shared.get(&key).copied()
    }

    /// The newest key a guest and the host share for `peer`: the guest identity's hash, and
    /// the shared key.
    pub(crate) fn shared_peer(&self, peer: [u8; 6]) -> Option<(u64, Shared)> {
        let p = self.hash(&peer);
        let all = self.shared.iter().filter(|((_, of), _)| *of == p);
        all.map(|((id, _), s)| (*id, *s))
            .max_by_key(|(_, s)| s.order)
    }

    /// The guest named `identity` and the host share `peer`'s key, as `shared` says, made now:
    /// every guest's claim on the peer ends, and so does another guest's shared key of the
    /// peer's.
    pub(crate) fn share(&mut self, identity: [u8; 6], peer: [u8; 6], shared: Shared) {
        let id = self.hash(&identity);
        let p = self.hash(&peer);
        self.shared_by(id, p, shared);
    }

    /// The guest whose identity hashes to `id` and the host share the key of the peer whose
    /// address hashes to `p`, as [`Records::share`] shares it.
    fn shared_by(&mut self, id: u64, p: u64, shared: Shared) {
        for (_, peers) in self.guests.iter_mut() {
            peers.remove(&p);
        }
        self.guests.retain(|_, peers| !peers.is_empty());
        self.shared.retain(|(_, of), _| *of != p);
        if self.shared.len() >= self.shared.capacity() {
            let all = self.shared.iter();
            let oldest = all.min_by_key(|(_, s)| s.order).map(|(k, _)| *k);
            if let Some(oldest) = oldest {
                self.shared.remove(&oldest);
            }
        }
        let shared = Shared {
            order: self.order(),
            ..shared
        };
        let _ = self.shared.insert((id, p), shared);
        self.changed = true;
    }

    /// The key the guest named `identity` and the host share for `peer` is `key` now: the
    /// peer's own key change, or the host's new pairing, `host_key` then being the hash of the
    /// host's key.
    pub(crate) fn rekey(
        &mut self,
        identity: [u8; 6],
        peer: [u8; 6],
        key: LinkKey,
        host_key: Option<u64>,
    ) {
        let at = (self.hash(&identity), self.hash(&peer));
        let order = self.order();
        let Some(shared) = self.shared.get_mut(&at) else {
            return;
        };
        let host_key = host_key.unwrap_or(shared.host_key);
        if shared.key != key || shared.host_key != host_key {
            shared.key = key;
            shared.host_key = host_key;
            shared.order = order;
            self.changed = true;
        }
    }

    /// `stack` holds a link to `peer`: the side that last held one, for each key shared for
    /// the peer.
    pub(crate) fn held(&mut self, peer: [u8; 6], stack: Stack) {
        let p = self.hash(&peer);
        for ((_, of), shared) in self.shared.iter_mut() {
            if *of == p && shared.last != stack {
                shared.last = stack;
                self.changed = true;
            }
        }
    }

    /// Their bytes, for the runner to save: the layout [`Records::from_bytes`] reads.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        for word in [self.k0, self.k1, self.next] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        put_count(&mut out, self.guests.len());
        for (id, peers) in self.guests.iter() {
            out.extend_from_slice(&id.to_le_bytes());
            put_count(&mut out, peers.len());
            for (p, claim) in peers.iter() {
                out.extend_from_slice(&p.to_le_bytes());
                out.extend_from_slice(&claim.order.to_le_bytes());
                out.push(u8::from(claim.host_key.is_some()));
                out.extend_from_slice(&claim.host_key.unwrap_or(0).to_le_bytes());
                out.push(u8::from(claim.key.is_some()));
                out.extend_from_slice(&claim.key.map_or([0; 16], |k| k.0));
                out.push(u8::from(claim.key_type.is_some()));
                out.push(claim.key_type.unwrap_or(0));
            }
        }
        put_count(&mut out, self.host.len());
        for (p, held) in self.host.iter() {
            out.extend_from_slice(&p.to_le_bytes());
            out.extend_from_slice(&held.key.to_le_bytes());
            out.extend_from_slice(&held.order.to_le_bytes());
            out.push(u8::from(held.key_type.is_some()));
            out.push(held.key_type.unwrap_or(0));
        }
        put_count(&mut out, self.shared.len());
        for ((id, p), shared) in self.shared.iter() {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&p.to_le_bytes());
            out.push(u8::from(shared.stand_in.is_some()));
            out.extend_from_slice(&shared.stand_in.map_or([0; 16], |s| s.0));
            out.extend_from_slice(&shared.key.0);
            out.push(shared.key_type);
            out.extend_from_slice(&shared.host_key.to_le_bytes());
            out.push(u8::from(shared.last == Stack::Guest));
            out.extend_from_slice(&shared.order.to_le_bytes());
        }
        out
    }

    /// The records `bytes` hold, as [`Records::to_bytes`] wrote them: the magic, the hash's key
    /// and the next order, then each identity with its claims, then the host's keys, then the
    /// shared keys, every number little-endian. Bytes that are not records, are cut short, hold
    /// more than the records keep, hold a value out of its range or run past their end are
    /// refused, with why.
    pub fn from_bytes(bytes: &[u8]) -> Result<Records, &'static str> {
        let mut r = Reader { bytes };
        if r.take::<8>()? != MAGIC {
            return Err(NOT_RECORDS);
        }
        let mut records = Records {
            k0: r.u64()?,
            k1: r.u64()?,
            next: r.u64()?,
            guests: Table::new(MAX_IDENTITIES),
            host: Table::new(MAX_HOST_KEYS),
            shared: Table::new(MAX_SHARED),
            changed: false,
        };
        for _ in 0..r.count(MAX_IDENTITIES)? {
            let id = r.u64()?;
            let mut peers = Table::new(MAX_PEERS);
            for _ in 0..r.count(MAX_PEERS)? {
                let p = r.u64()?;
                let order = r.u64()?;
                let has = r.take::<1>()? != [0];
                let key = r.u64()?;
                let [keyed] = r.take::<1>()?;
                let own = LinkKey(r.take::<16>()?);
                let [typed, key_type] = r.take::<2>()?;
                let claim = Claim {
                    order,
                    host_key: has.then_some(key),
                    key: flag(keyed)?.then_some(own),
                    key_type: flag(typed)?.then_some(key_type),
                };
                peers.insert(p, claim).map_err(|_| PAST_BOUNDS)?;
            }
            records.guests.insert(id, peers).map_err(|_| PAST_BOUNDS)?;
        }
        for _ in 0..r.count(MAX_HOST_KEYS)? {
            let p = r.u64()?;
            let key = r.u64()?;
            let order = r.u64()?;
            let [has, key_type] = r.take::<2>()?;
            let held = HostKey {
                key,
                order,
                key_type: flag(has)?.then_some(key_type),
            };
            records.host.insert(p, held).map_err(|_| PAST_BOUNDS)?;
        }
        for _ in 0..r.count(MAX_SHARED)? {
            let at = (r.u64()?, r.u64()?);
            let [has] = r.take::<1>()?;
            let stand_in = LinkKey(r.take::<16>()?);
            let key = LinkKey(r.take::<16>()?);
            let [key_type] = r.take::<1>()?;
            let host_key = r.u64()?;
            let [guest] = r.take::<1>()?;
            let shared = Shared {
                stand_in: flag(has)?.then_some(stand_in),
                key,
                key_type,
                host_key,
                last: side(guest)?,
                order: r.u64()?,
            };
            records.shared.insert(at, shared).map_err(|_| PAST_BOUNDS)?;
        }
        if !r.bytes.is_empty() {
            return Err(TRAILING);
        }
        Ok(records)
    }
}

/// The order of the newest of `peers`' claims, or 0 for none.
fn newest(peers: &Table<u64, Claim>) -> u64 {
    peers.iter().map(|(_, c)| c.order).max().unwrap_or(0)
}

/// Writes `n`, a count the records bound, as 4 bytes.
fn put_count(out: &mut Vec<u8>, n: usize) {
    let n = u32::try_from(n).unwrap_or(u32::MAX);
    out.extend_from_slice(&n.to_le_bytes());
}

/// `byte` as a flag: 0 or 1, else out of its range.
fn flag(byte: u8) -> Result<bool, &'static str> {
    match byte {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(OUT_OF_RANGE),
    }
}

/// `byte` as a side: 0 the host, 1 a guest, else out of its range.
fn side(byte: u8) -> Result<Stack, &'static str> {
    match byte {
        0 => Ok(Stack::Host),
        1 => Ok(Stack::Guest),
        _ => Err(OUT_OF_RANGE),
    }
}

/// The records' bytes, read from the front.
struct Reader<'a> {
    /// What is left to read.
    bytes: &'a [u8],
}

impl Reader<'_> {
    /// The next `N` bytes.
    fn take<const N: usize>(&mut self) -> Result<[u8; N], &'static str> {
        let (head, rest) = self.bytes.split_first_chunk::<N>().ok_or(TRUNCATED)?;
        self.bytes = rest;
        Ok(*head)
    }

    /// The next 8 bytes, as a number.
    fn u64(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }

    /// The next 4 bytes, as a count of at most `bound`.
    fn count(&mut self, bound: usize) -> Result<usize, &'static str> {
        let n = u32::from_le_bytes(self.take::<4>()?);
        usize::try_from(n)
            .ok()
            .filter(|n| *n <= bound)
            .ok_or(PAST_BOUNDS)
    }
}

/// SipHash-2-4 of `data` under the key `k0`, `k1` (Aumasson and Bernstein, "SipHash: a fast
/// short-input PRF", 2012): two rounds a word, four to finish.
fn siphash(k0: u64, k1: u64, data: &[u8]) -> u64 {
    let mut s = Sip {
        v0: k0 ^ 0x736f_6d65_7073_6575,
        v1: k1 ^ 0x646f_7261_6e64_6f6d,
        v2: k0 ^ 0x6c79_6765_6e65_7261,
        v3: k1 ^ 0x7465_6462_7974_6573,
    };
    let (words, rest) = data.as_chunks::<8>();
    for word in words {
        s.compress(u64::from_le_bytes(*word));
    }
    let mut last = [0u8; 8];
    for (slot, byte) in last.iter_mut().zip(rest) {
        *slot = *byte;
    }
    // The last word's top byte is the length's low byte.
    let [len, ..] = data.len().to_le_bytes();
    s.compress(u64::from_le_bytes(last) | u64::from(len).rotate_right(8));
    s.v2 ^= 0xff;
    for _ in 0..4 {
        s.round();
    }
    s.v0 ^ s.v1 ^ s.v2 ^ s.v3
}

/// SipHash's state.
struct Sip {
    /// Its first word.
    v0: u64,
    /// Its second word.
    v1: u64,
    /// Its third word.
    v2: u64,
    /// Its fourth word.
    v3: u64,
}

impl Sip {
    /// One SipRound.
    fn round(&mut self) {
        self.v0 = self.v0.wrapping_add(self.v1);
        self.v1 = self.v1.rotate_left(13);
        self.v1 ^= self.v0;
        self.v0 = self.v0.rotate_left(32);
        self.v2 = self.v2.wrapping_add(self.v3);
        self.v3 = self.v3.rotate_left(16);
        self.v3 ^= self.v2;
        self.v0 = self.v0.wrapping_add(self.v3);
        self.v3 = self.v3.rotate_left(21);
        self.v3 ^= self.v0;
        self.v2 = self.v2.wrapping_add(self.v1);
        self.v1 = self.v1.rotate_left(17);
        self.v1 ^= self.v2;
        self.v2 = self.v2.rotate_left(32);
    }

    /// Takes in the word `m`, with two rounds.
    fn compress(&mut self, m: u64) {
        self.v3 ^= m;
        self.round();
        self.round();
        self.v0 ^= m;
    }
}

#[cfg(test)]
mod tests;
