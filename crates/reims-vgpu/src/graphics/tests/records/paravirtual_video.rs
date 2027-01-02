use reims_vgpu_graphics::wire::RgfxVtHostMessage;
use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_video::core::runtime::StdRuntime;
use reims_vgpu_video::paravirt::message::{
    GuestUuid, Message, MessageFlags, MessageHeader, MessageWriter, read_header,
};
use reims_vgpu_video::paravirt::sample_buffer::SampleBuffer;
use reims_vgpu_video::paravirt::status::OsStatus;
use reims_vgpu_video::paravirt::{
    Backend, BackendDecoder, DecodeError, Decoded, Decoder, DecoderConfig, LandedBy, LentSurface,
    names,
};

use super::*;
use crate::graphics::video_harness::Stream;

/// The samples the decoders were handed, each with the lend it landed in.
type Handed = Arc<Mutex<Vec<(Vec<u8>, u64)>>>;

/// A video arm whose decoders land every picture, noting what they are handed.
struct Noting(Handed);

impl Backend for Noting {
    fn open(&self, _config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus> {
        Ok(Box::new(Noting(Arc::clone(&self.0))))
    }
}

impl BackendDecoder for Noting {
    fn decode(
        &mut self,
        _parameter_sets: &[u8],
        access_unit: &[u8],
        output: &dyn LentSurface,
    ) -> Result<Decoded, DecodeError> {
        let landed = (access_unit.to_vec(), output.id());
        self.0.lock().push(landed);
        Ok(Decoded::Landed(LandedBy::Hardware))
    }

    fn forget_pictures(&mut self) {}
}

/// A host of one decoder, VP9's, whose arm is a [`Noting`] of `handed`.
fn noting(handed: &Handed) -> Videos {
    let handed = Arc::clone(handed);
    Arc::new(move || {
        let decoder = Decoder {
            codec: paravirt::Codec::Vp9,
            profiles: vec![0],
            max_level: 62,
        };
        let backend = Arc::new(Noting(Arc::clone(&handed)));
        paravirt::Host::with_backend(vec![decoder], backend, StdRuntime::shared())
    })
}

/// The surface the guest lends as `lend`, of two runs of its RAM.
fn lent(lend: u64) -> VtSurface {
    let surface = reims_vgpu_graphics::wire::RgfxVtSurface {
        lend,
        length: 0x3000,
        run_count: 2,
        ..Default::default()
    };
    VtSurface {
        surface,
        runs: vec![
            (SURFACE_RAM + 0x1000, 0x1000),
            (SURFACE_RAM + 0x4000, 0x2000),
        ],
        table: false,
        cache: None,
    }
}

impl Machine {
    /// Sends the session a message of `kind`, `lends` its surfaces, in a `VT_MESSAGE` whose bytes
    /// lie in the guest's RAM.
    fn vt_send(
        &mut self,
        kind: &[u8; 4],
        flags: MessageFlags,
        reply_id: u64,
        lends: &[VtSurface],
        fill: impl FnOnce(&mut MessageWriter),
    ) {
        let uuid = GuestUuid([7; 16]);
        let mut message = MessageWriter::new(FourCc::new(*kind), flags, Some(uuid), reply_id);
        fill(&mut message);
        let bytes = message.finish();
        assert!(self.ram.write(SURFACE_RAM, &bytes));
        let mut command = reims_vgpu_graphics::wire::RgfxVtMessage {
            length: bytes.len() as u64,
            run_count: 1,
            surface_count: lends.len() as u32,
            ..Default::default()
        };
        command.header.r#type = RGFX_CMD_VT_MESSAGE;
        for (name, surface) in command.surfaces.iter_mut().zip(lends) {
            *name = surface.surface.lend;
        }
        let run = |address, length| RgfxPageRun { address, length };
        let mut sent = command.as_bytes().to_vec();
        sent.extend_from_slice(run(SURFACE_RAM, bytes.len() as u64).as_bytes());
        for surface in lends {
            sent.extend_from_slice(surface.surface.as_bytes());
            for &(address, length) in &surface.runs {
                sent.extend_from_slice(run(address, length).as_bytes());
            }
        }
        if lends.iter().any(|surface| surface.cache.is_some()) {
            for surface in lends {
                sent.extend_from_slice(surface.cache.unwrap_or(0).as_bytes());
            }
        }
        self.send(sent);
    }

    /// The status of the guest's last `VT_MESSAGE`, past the host's messages before it, and those.
    #[track_caller]
    fn vt_status(&mut self) -> (i32, Vec<Vec<u8>>) {
        let mut before = Vec::new();
        loop {
            let event = self.guest.event().expect("the message's status");
            let (header, _) = RgfxMsgHeader::read_from_prefix(&event).unwrap();
            if header.r#type == RGFX_EVT_VT_STATUS {
                let status = event[size_of::<RgfxMsgHeader>()..][..4].try_into().unwrap();
                return (i32::from_le_bytes(status), before);
            }
            let (message, rest) = RgfxVtHostMessage::read_from_prefix(&event).unwrap();
            before.push(rest[..message.length as usize].to_vec());
        }
    }

    /// The host's next message to the guest's VideoToolbox, each `VT_MESSAGE` of the guest's
    /// before it answered noErr.
    #[track_caller]
    fn vt_next(&mut self) -> Vec<u8> {
        loop {
            let event = self.guest.event().expect("an event");
            let (header, _) = RgfxMsgHeader::read_from_prefix(&event).unwrap();
            if header.r#type == RGFX_EVT_VT_STATUS {
                let status = event[size_of::<RgfxMsgHeader>()..][..4].try_into().unwrap();
                assert_eq!(i32::from_le_bytes(status), 0);
                continue;
            }
            assert_eq!(header.r#type, RGFX_EVT_VT_MESSAGE);
            let (message, rest) = RgfxVtHostMessage::read_from_prefix(&event).unwrap();
            return rest[..message.length as usize].to_vec();
        }
    }

    /// The host's next message, which must be of `kind`, and its header.
    #[track_caller]
    fn vt_next_of(&mut self, kind: &[u8; 4]) -> (MessageHeader, Vec<u8>) {
        let bytes = self.vt_next();
        let header = read_header(&bytes, 0).unwrap();
        assert_eq!(header.message_type, FourCc::new(*kind));
        (header, bytes)
    }

    /// Answers the host's `request`, lending `surface` in a buffer.
    fn vt_answer(&mut self, request: &MessageHeader, surface: Option<VtSurface>) {
        let kind = request.message_type.to_be_bytes();
        let lends: Vec<_> = surface.into_iter().collect();
        let reply = MessageFlags::REPLY_TO_HOST;
        self.vt_send(&kind, reply, request.reply_id, &lends, |m| {
            m.s32(names::ERROR, 0);
            if let [surface] = &lends[..] {
                let uuid = GuestUuid([surface.surface.lend as u8; 16]);
                m.uuid(names::PIXEL_BUFFER_UUID, uuid);
            }
        });
    }

    /// Lends frame `frame` the buffer it asks for, as `lend`, and takes it, landed there.
    #[track_caller]
    fn vt_lands(&mut self, frame: i64, lend: u64) {
        let (asks, asked) = self.vt_next_of(b"Dbuf");
        let asked = Message::parse(&asked).unwrap().s64(names::FRAME);
        assert_eq!(asked.unwrap(), Some(frame));
        self.vt_answer(&asks, Some(lent(lend)));
        let (emits, emitted) = self.vt_next_of(b"Demt");
        let emitted = Message::parse(&emitted).unwrap();
        assert_eq!(emitted.s32(names::ERROR).unwrap(), Some(0));
        let uuid = emitted.uuid(names::PIXEL_BUFFER_UUID).unwrap();
        assert_eq!(uuid, Some(GuestUuid([lend as u8; 16])));
        self.vt_answer(&emits, None);
        assert_eq!(self.vt_next(), paravirt::surface_release(&[lend]));
        self.vt_next_of(b"dfrm");
    }
}

/// A guest that plays a video on VideoToolbox's paravirtual path goes on with it in the process
/// that loads its save: the frame it waited for asks for its buffer again over the new device's
/// own link, before the guest sends anything, and lands behind those it predicts from; what waited
/// behind it is carried out after it, and gives the guest back the surface it lent.
#[test]
fn a_video_of_videotoolboxs_paravirtual_path_plays_on() {
    let handed = Handed::default();
    let mut vm = Machine::made_with(false, true, true, Some(noting(&handed)))
        .up(RGFX_FEATURE_VT_MESSAGES, 0);
    let stream = Stream::vp9_profile_0();
    let asks = MessageFlags::GUEST_EXPECTS_REPLY;
    vm.vt_send(b"+dec", asks, 1, &[], |m| {
        m.s32(names::CODEC, paravirt::Codec::Vp9.fourcc().0.cast_signed());
        m.u32(names::VERSION, 6);
    });
    vm.vt_next_of(b"+dec");
    vm.vt_send(b"dsta", asks, 2, &[], |m| {
        m.image_description(names::FORMAT_DESCRIPTION, &stream.description());
        m.s32(names::GUEST_POOL, 0);
    });
    vm.vt_next_of(b"Dpba");
    vm.vt_next_of(b"dsta");
    let frame = |vm: &mut Machine, n: usize| {
        let sample = SampleBuffer {
            sample_count: 1,
            sizes: vec![stream.samples[n].len() as u32],
            data: Some(stream.samples[n].clone()),
            ..SampleBuffer::default()
        };
        vm.vt_send(b"dfrm", asks, 10 + n as u64, &[], |m| {
            m.s64(names::FRAME, n as i64);
            m.sample_buffer_with_limit(names::SAMPLE_BUFFER, usize::MAX, &sample.serialize());
            m.u32(names::DECODE_FLAGS, 0);
        });
    };
    let landed = |frames: std::ops::RangeInclusive<usize>, lend| {
        let samples = frames.map(|n| (stream.samples[n].clone(), lend));
        samples.collect::<Vec<_>>()
    };
    frame(&mut vm, 0);
    vm.vt_lands(0, 1);
    frame(&mut vm, 1);
    vm.vt_next_of(b"Dbuf");
    // `dfin` takes no surface: one it lends goes back once it is carried out.
    vm.vt_send(b"dfin", asks, 3, &[lent(2)], |_| {});
    let mut status = 0;
    while status != RGFX_EVT_VT_STATUS {
        let event = vm.guest.event().expect("the message taken");
        status = RgfxMsgHeader::read_from_prefix(&event).unwrap().0.r#type;
    }
    assert_eq!(*handed.lock(), landed(0..=0, 1));

    handed.lock().clear();
    // `resumed` would save the new one at once, and the frame would ask once more after that save.
    let (mut vm, _) = vm.loaded_elsewhere();
    vm.vt_lands(1, 3);
    assert_eq!(*handed.lock(), landed(0..=1, 3));
    vm.vt_next_of(b"dfin");
    assert_eq!(vm.vt_next(), paravirt::surface_release(&[2]));
    handed.lock().clear();
    frame(&mut vm, 2);
    vm.vt_lands(2, 4);
    assert_eq!(*handed.lock(), landed(2..=2, 4));
}

/// A message that names a device cache the host can't read a frame in, here of no block, is
/// answered so with nothing of it carried out and no surface let go of. Sent again naming none, it
/// goes on as any other: here to no session, its surface given back.
#[test]
fn a_message_naming_a_cache_the_host_cannot_read_is_sent_again() {
    let mut vm = Machine::made_with(false, true, true, Some(noting(&Handed::default())))
        .up(RGFX_FEATURE_VT_MESSAGES, 0);
    let mut surface = lent(2);
    surface.cache = Some(0x40000);
    let asks = MessageFlags::GUEST_EXPECTS_REPLY;
    vm.vt_send(b"dfin", asks, 3, &[surface], |_| {});
    assert_eq!(vm.vt_status(), (RGFX_VT_STATUS_PAGES_FIRST, vec![]));
    vm.vt_send(b"dfin", asks, 3, &[lent(2)], |_| {});
    let (status, seen) = vm.vt_status();
    assert_eq!(status, paravirt::status::SESSION_NOT_FOUND);
    assert_eq!(seen, [paravirt::surface_release(&[2])]);
}

/// A surface the guest lent is the same after a save and a load: its record and its runs.
#[test]
fn a_lent_surface_is_saved_whole() {
    let surface = GuestSurface::new(lent(5));
    let bytes = surface.saved();
    let again = GuestSurface::lent_again(&bytes).unwrap();
    let again: &GuestSurface = again.as_any().downcast_ref().unwrap();
    assert_eq!(again.0, lent(5));
    assert!(GuestSurface::lent_again(&bytes[..bytes.len() - 1]).is_none());
    assert!(GuestSurface::lent_again(&[]).is_none());
    for surface in [&surface, again] {
        surface.letting_go();
    }
}
