use super::*;

/// What the fake decoders were handed: the parameter sets, the access unit and the output's ID.
type Handed = Vec<(Vec<u8>, Vec<u8>, u64)>;

/// The session's UUID and kind, as the host names one a save can't write.
const DECODER: [(GuestUuid, SessionKind); 1] = [(GuestUuid([0x5a; 16]), SessionKind::Decoder)];

/// A guest whose host keeps what a save writes, its session of [`SPS`]'s stream started, its
/// decoders decoding `tiles`.
fn keeping(tiles: Option<TileLimits>) -> Guest {
    let guest = unopened(tiles);
    guest.host.keep_for_save();
    guest.open();
    guest.start(&avcc(&SPS, 4));
    guest.next_of(b"Dpba");
    guest.next_of(b"dsta");
    guest
}

fn unopened(tiles: Option<TileLimits>) -> Guest {
    Guest::unopened(
        Codec::H264,
        Ok(Decoded::Landed(LandedBy::Hardware)),
        tiles,
        |fake| Arc::new(fake),
        None,
        None,
        StdRuntime::shared(),
    )
}

/// Whether `ready` answers yes before a hang's guard.
pub(super) fn comes(ready: impl Fn() -> bool) -> bool {
    let began = StdRuntime.now();
    while !ready() {
        if StdRuntime.elapsed_since(began) > NO_HANG {
            return false;
        }
        std::thread::yield_now();
    }
    true
}

impl Guest {
    /// Has the session stand still, as a save does, and waits until it does.
    pub(super) fn stand(&self) {
        self.host.stand();
        assert!(comes(|| self.host.sessions_at_work() == 0));
    }

    /// The guest of a VM's load, in another process with a host and decoders of its own, which goes
    /// on with the sessions of this one, which stand still.
    fn loaded(&self, tiles: Option<TileLimits>) -> Guest {
        let guest = unopened(tiles);
        guest.host.keep_for_save();
        guest.go_on_from(&self.host.saved().expect("a session a save can write"));
        guest
    }

    pub(super) fn go_on_from(&self, saved: &[crate::paravirt::SavedSession]) {
        let lend = |bytes: &[u8]| {
            let id = u64::from_le_bytes(bytes.try_into().ok()?);
            Some(Arc::new(Surface(id)) as Arc<dyn LentSurface>)
        };
        assert!(self.host.restore(saved, &self.link, &lend));
        self.host.go_on();
    }

    /// The host's ask for frame `frame`'s buffer.
    fn asked(&self, frame: i64) -> MessageHeader {
        let (dbuf, request) = self.next_of(b"Dbuf");
        let asked = Message::parse(&request).unwrap().s64(names::FRAME);
        assert_eq!(asked.unwrap(), Some(frame));
        dbuf
    }

    /// Lends frame `frame` the buffer it asks for, on `surface`, and takes it as it comes, landed,
    /// with its reply: what the decoders were handed for it.
    fn lands(&self, frame: i64, surface: u64) -> Handed {
        let dbuf = self.asked(frame);
        self.lands_in(&dbuf, frame, surface)
    }

    /// [`Self::lands`], for the ask `dbuf`.
    fn lands_in(&self, dbuf: &MessageHeader, frame: i64, surface: u64) -> Handed {
        let buffer = GuestUuid([surface as u8; 16]);
        self.answer(dbuf, 0, Some((buffer, surface)));
        let (demt, emitted) = self.next_of(b"Demt");
        assert_eq!(status_of(&emitted), Some(0));
        let emitted = Message::parse(&emitted).unwrap();
        assert_eq!(emitted.s64(names::FRAME).unwrap(), Some(frame));
        let uuid = emitted.uuid(names::PIXEL_BUFFER_UUID).unwrap();
        assert_eq!(uuid, Some(buffer));
        self.answer(&demt, 0, None);
        self.replied(frame, surface);
        std::mem::take(&mut *self.calls.lock())
    }

    /// Takes the release of `surface` and the reply of frame `frame`.
    fn replied(&self, frame: i64, surface: u64) {
        assert_eq!(self.next(), surface_release(&[surface]));
        let (header, reply) = self.next_of(b"dfrm");
        assert_eq!(header.reply_id, 100 + frame as u64);
        assert_eq!(status_of(&reply), Some(0));
    }

    /// Sends frame `frame`, a picture whose NAL unit starts with `nal`, and takes it.
    fn plays(&self, frame: i64, nal: u8) -> Handed {
        self.frame(frame, 0, &sample(nal, frame));
        self.lands(frame, 7)
    }
}

/// An IDR slice's NAL unit header, and another picture's.
const IDR: u8 = 0x65;
const SLICE: u8 = 0x41;

/// Frame `frame`'s sample, one NAL unit that starts with `nal`, no two frames' the same.
fn sample(nal: u8, frame: i64) -> Vec<u8> {
    one_sample(&[0, 0, 0, 2, nal, 0x80 + frame as u8], None, false)
}

/// [`sample`]'s access unit as a decoder is handed it.
fn unit(nal: u8, frame: i64) -> Vec<u8> {
    [&START_CODE[..], &[nal, 0x80 + frame as u8]].concat()
}

/// A session of a VM that is suspended goes on in another process under its UUID: the frame whose
/// buffer the guest had not lent is asked for again, behind it the one it had not taken, and the
/// decoder made again is handed what they predict from first, the samples since the last IDR
/// picture, in the frame's own buffer. The guest is sent no attributes again, and has the buffer it
/// lends for the first ask back unused.
///
/// Named mistake (a macOS 26 guest, 12-27): the load knew no such session, so each later picture
/// was answered that there is none, and the app's video stood still for good.
#[test]
fn a_saved_session_goes_on_where_it_stood() {
    let guest = keeping(None);
    guest.plays(0, IDR);
    guest.plays(1, SLICE);
    guest.plays(2, IDR);
    guest.plays(3, SLICE);
    guest.frame(4, 0, &sample(SLICE, 4));
    let (asked, _) = guest.next_of(b"Dbuf");
    guest.frame(5, 0, &sample(SLICE, 5));
    assert_eq!(guest.host.unsavable_sessions(), []);
    guest.stand();
    assert!(
        guest.quiet(),
        "nothing of a frame that is to be carried out again"
    );

    let loaded = guest.loaded(None);
    let again = loaded.asked(4);
    assert_ne!(again.reply_id, asked.reply_id);
    loaded.answer(&asked, 0, Some((GuestUuid([9; 16]), 9)));
    let (_, freed) = loaded.next_of(b"Dfub");
    let freed = Message::parse(&freed).unwrap();
    let freed = freed.uuid_array(names::PIXEL_BUFFER_UUIDS).unwrap();
    assert_eq!(freed, Some(vec![GuestUuid([9; 16])]));
    assert_eq!(loaded.next(), surface_release(&[9]));
    let played = loaded.lands_in(&again, 4, 7);
    let expected = [
        (annex_b_sets(), unit(IDR, 2), 7),
        (Vec::new(), unit(SLICE, 3), 7),
        (Vec::new(), unit(SLICE, 4), 7),
    ];
    assert_eq!(played, expected);
    assert_eq!(loaded.lands(5, 8), [(Vec::new(), unit(SLICE, 5), 8)]);
    assert_eq!(loaded.plays(6, IDR), [(Vec::new(), unit(IDR, 6), 7)]);
    assert!(loaded.quiet());

    // A save given up leaves the first to go on by itself, with the decoder it has.
    guest.host.go_on();
    assert_eq!(guest.lands(4, 7), [(Vec::new(), unit(SLICE, 4), 7)]);
    assert_eq!(guest.lands(5, 8), [(Vec::new(), unit(SLICE, 5), 8)]);
    assert!(guest.quiet());
}

/// A session that goes on at an IDR picture hands its decoder no picture before it, and the
/// parameter sets that came in the samples let go of.
#[test]
fn a_saved_session_that_goes_on_at_an_idr_picture_decodes_nothing_again() {
    let guest = keeping(None);
    let sets = [&[0, 0, 0, 7][..], &SPS, &[0, 0, 0, 4], &PPS].concat();
    let first = one_sample(&[&sets[..], &[0, 0, 0, 2, IDR, 0x80]].concat(), None, false);
    guest.frame(0, 0, &first);
    guest.lands(0, 7);
    guest.plays(1, SLICE);
    guest.stand();

    let loaded = guest.loaded(None);
    let both = [annex_b_sets(), annex_b_sets()].concat();
    assert_eq!(loaded.plays(2, IDR), [(both, unit(IDR, 2), 7)]);
    assert_eq!(loaded.plays(3, SLICE), [(Vec::new(), unit(SLICE, 3), 7)]);
}

/// A frame out of the decoder that waits for the guest's answer as the VM is saved is done: the
/// session gives its buffer's surface back, replies, and stands, and the answer the guest gives
/// once it goes on changes nothing.
#[test]
fn a_frame_emitted_as_the_vm_is_saved_is_done() {
    let guest = keeping(None);
    guest.plays(0, IDR);
    guest.frame(1, 0, &sample(SLICE, 1));
    let dbuf = guest.asked(1);
    guest.answer(&dbuf, 0, Some((GuestUuid([7; 16]), 7)));
    let (demt, _) = guest.next_of(b"Demt");
    guest.stand();
    guest.replied(1, 7);
    assert!(guest.quiet());

    let loaded = guest.loaded(None);
    loaded.answer(&demt, 0, None);
    let expected = [
        (annex_b_sets(), unit(IDR, 0), 7),
        (Vec::new(), unit(SLICE, 1), 7),
        (Vec::new(), unit(SLICE, 2), 7),
    ];
    assert_eq!(loaded.plays(2, SLICE), expected);
}

/// What a session had of a message in fragments goes on with it, a frame's put back whole and a
/// tile's with the surface its first fragment lent, and so do a tile session, which is told no
/// requirements again, and the properties set.
#[test]
fn a_saved_session_goes_on_with_its_fragments_tiles_and_properties() {
    let guest = keeping(Some(TILES));
    guest.send(
        b"dset",
        MessageFlags::GUEST_EXPECTS_REPLY,
        5,
        Vec::new(),
        |m| {
            m.property_list(names::PROPERTY_KEY, Some(&Value::string(REAL_TIME)));
            m.property_list(names::PROPERTY_VALUE, Some(&Value::Boolean(true)));
        },
    );
    guest.next_of(b"dset");
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    let whole = sample(IDR, 0);
    // A message of `kind`, its sample split past its first 8 bytes: what is left of the sample.
    let begins = |kind, surfaces, fill: &dyn Fn(&mut MessageWriter)| {
        let mut rest: &[u8] = &[];
        guest.send(kind, MessageFlags::MORE_FRAGMENTS, 0, surfaces, |m| {
            fill(m);
            let limit = m.len() + crate::paravirt::message::PARAMETER_HEADER_SIZE + 8;
            rest = m.sample_buffer_with_limit(names::SAMPLE_BUFFER, limit, &whole);
        });
        rest
    };
    let ends = |guest: &Guest, kind, reply_id, rest: &[u8]| {
        let flags = MessageFlags::GUEST_EXPECTS_REPLY;
        guest.send(kind, flags, reply_id, Vec::new(), |m| {
            m.sample_buffer_with_limit(names::SAMPLE_BUFFER, usize::MAX, rest);
        });
    };
    let rest = begins(b"dfrm", Vec::new(), &|m| {
        m.s64(names::FRAME, 0);
    });
    ends(&guest, b"dfrm", 100, rest);
    guest.asked(0);
    guest.stand();

    let loaded = guest.loaded(Some(TILES));
    let expected = [(annex_b_sets(), unit(IDR, 0), 7)];
    assert_eq!(loaded.lands(0, 7), expected);
    loaded.send(
        b"dcop",
        MessageFlags::GUEST_EXPECTS_REPLY,
        6,
        Vec::new(),
        |m| {
            m.property_list(names::PROPERTY_KEY, Some(&Value::string(REAL_TIME)));
        },
    );
    let (_, value) = loaded.next_of(b"dcop");
    let value = plist_of(&value, names::PROPERTY_VALUE);
    assert_eq!(value, Value::Boolean(true));

    guest.host.go_on();
    guest.lands(0, 7);
    let buffer = GuestUuid([0xc5; 16]);
    let rest = begins(b"dtil", vec![Arc::new(Surface(36))], &|m| {
        m.s64(names::TILE, 0);
        m.i32_pair(names::TILE_SOURCE_ORIGIN, ValueType::Point, (0, 0));
        m.i32_pair(names::TILE_SOURCE_SIZE, ValueType::Size, (64, 48));
        m.uuid(names::PIXEL_BUFFER_UUID, buffer);
        m.i32_pair(names::TILE_OUTPUT_POINT, ValueType::Point, (0, 0));
        m.u32(names::DECODE_FLAGS, 1);
    });
    guest.stand();
    let loaded = guest.loaded(Some(TILES));
    ends(&loaded, b"dtil", 200, rest);
    loaded.tile_emitted(0, 0, buffer, 36);
    let expected = [(annex_b_sets(), unit(IDR, 0), 36)];
    assert_eq!(*loaded.calls.lock(), expected);
}

/// A message that lent a surface and waits behind another as the VM is saved is carried out in the
/// process that loads it, into that surface.
#[test]
fn a_tile_still_to_be_carried_out_keeps_its_surface() {
    let guest = keeping(Some(TILES));
    guest.start_tiles(&avcc(&SPS, 4));
    guest.next_of(b"TDsr");
    guest.next_of(b"dsts");
    guest.frame(0, 0, &sample(IDR, 0));
    guest.asked(0);
    let buffer = GuestUuid([0xc6; 16]);
    let place = ((0, 0), (64, 48), (0, 0));
    guest.tile(0, place, buffer, 37, &sample(IDR, 1));
    guest.stand();

    let loaded = guest.loaded(Some(TILES));
    loaded.lands(0, 7);
    loaded.tile_emitted(0, 0, buffer, 37);
}

/// A stream that runs past what is kept of one without an IDR picture can't be saved until its
/// next, nor can a session of a host that keeps nothing.
#[test]
fn a_stream_past_what_is_kept_is_not_saved_until_its_next_idr_picture() {
    let guest = keeping(None);
    guest.plays(0, IDR);
    let long = |frame: i64| {
        let mut data = vec![SLICE; KEPT_MOST / 4];
        let length = u32::try_from(data.len() - 4).unwrap();
        data[..4].copy_from_slice(&length.to_be_bytes());
        guest.frame(frame, 0, &one_sample(&data, None, false));
        guest.lands(frame, 7);
    };
    // The session says it once its message is done, which follows the reply.
    let unsavable = |sessions: &[_]| comes(|| guest.host.unsavable_sessions() == sessions);
    (1..4).for_each(long);
    assert!(unsavable(&[]));
    long(4);
    assert!(unsavable(&DECODER));
    guest.host.stand();
    assert!(guest.host.saved().is_none());
    guest.plays(5, IDR);
    assert!(unsavable(&[]));

    let keeps_nothing = Guest::new(Ok(Decoded::Landed(LandedBy::Hardware)));
    assert_eq!(keeps_nothing.host.unsavable_sessions(), DECODER);
}

/// A decoder that does not open again in the process that loads the VM is answered for as one whose
/// reopen was refused, and one of the guest's next descriptions opens it.
#[test]
fn a_decoder_that_does_not_open_again_fails_its_frames() {
    let guest = keeping(None);
    guest.plays(0, IDR);
    guest.stand();
    let saved = guest.host.saved().unwrap();
    let loaded = unopened(None);
    *loaded.fail_opens.lock() = 1;
    loaded.go_on_from(&saved);
    loaded.frame(1, 0, &sample(SLICE, 1));
    let (_, reply) = loaded.next_of(b"dfrm");
    assert_eq!(status_of(&reply), Some(NO_DECODER));
}

/// What no save wrote makes no session, and leaves the guest's messages answered as one with none.
#[test]
fn bytes_no_save_wrote_make_no_session() {
    let guest = keeping(None);
    guest.plays(0, IDR);
    guest.stand();
    let saved = guest.host.saved().unwrap();
    let loaded = unopened(None);
    let lend = |_: &[u8]| None;
    let link = &loaded.link;
    let whole = saved[0].bytes.len();
    for length in 0..whole {
        let mut cut = saved.clone();
        cut[0].bytes.truncate(length);
        assert!(!loaded.host.restore(&cut, link, &lend), "{length}");
    }
    let mut longer = saved.clone();
    longer[0].bytes.push(0);
    assert!(!loaded.host.restore(&longer, link, &lend));
    let none = Host::default();
    assert!(!none.restore(&saved, link, &lend), "a host of no decoder");
    let answer = loaded.send(
        b"dfin",
        MessageFlags::GUEST_EXPECTS_REPLY,
        1,
        Vec::new(),
        |_| {},
    );
    assert_eq!(answer.status, status::SESSION_NOT_FOUND);
}

/// A reset of a VM whose sessions stand still ends them: the messages they kept give back what
/// they lent, none is carried out, and each thread ends.
#[test]
fn a_reset_ends_a_session_that_stands() {
    let guest = keeping(Some(TILES));
    guest.frame(0, 0, &sample(IDR, 0));
    guest.asked(0);
    let place = ((0, 0), (64, 48), (0, 0));
    guest.tile(0, place, GuestUuid([0xc6; 16]), 37, &sample(IDR, 1));
    guest.stand();
    guest.host.end_sessions();
    assert_eq!(guest.host.sessions_left(NO_HANG), 0);
    assert!(guest.calls.lock().is_empty());
    assert!(guest.quiet());
}
