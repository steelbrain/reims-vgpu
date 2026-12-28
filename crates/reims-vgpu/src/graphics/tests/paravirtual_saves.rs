//! A save of a VM whose guest has a session of VideoToolbox's paravirtual path open: made with a
//! decoder's, which a load makes again (`records::paravirtual_video`), refused with an encoder's,
//! which none does, and made once the guest has closed it and its thread is done.

use std::sync::mpsc::{Receiver, Sender, channel};

use reims_vgpu_video::core::fourcc::FourCc;
use reims_vgpu_video::core::runtime::StdRuntime;
use reims_vgpu_video::core::sync::Mutex as VideoMutex;
use reims_vgpu_video::paravirt::message::{GuestUuid, MessageFlags, MessageWriter};
use reims_vgpu_video::paravirt::status::{self, OsStatus};
use reims_vgpu_video::paravirt::{
    Backend, BackendDecoder, BackendEncoder, Codec, Decoder, DecoderConfig, Encoder,
    EncoderBackend, EncoderConfig, Host, Link, names,
};

use super::*;

/// A guard against a hang alone.
const NO_HANG: Duration = Duration::from_secs(60);

/// A backend whose sessions open and never decode or encode.
struct Idle;

impl Backend for Idle {
    fn open(&self, _config: &DecoderConfig) -> Result<Box<dyn BackendDecoder>, OsStatus> {
        Err(status::COULD_NOT_FIND_VIDEO_DECODER)
    }
}

impl EncoderBackend for Idle {
    fn open(&self, _config: &EncoderConfig) -> Result<Box<dyn BackendEncoder>, OsStatus> {
        Err(status::COULD_NOT_FIND_VIDEO_ENCODER)
    }
}

/// A device whose guest's VideoToolbox has an AV1 decoder and an H.264 encoder, and its host, whose
/// sessions keep what a save writes, as those of a device that can be suspended do.
fn device_with_videos() -> (GraphicsDevice<FakePlatform>, Arc<Host>) {
    let decoder = Decoder {
        codec: Codec::Av1,
        profiles: vec![0],
        max_level: 13,
    };
    let encoder = Encoder {
        codec: Codec::H264,
        profiles: Vec::new(),
        max_width: 4096,
        max_height: 4096,
        takes_plans: false,
    };
    let host = Host::with_backend(vec![decoder], Arc::new(Idle), StdRuntime::shared());
    let host = host.with_encoders(vec![encoder], Arc::new(Idle), StdRuntime::shared());
    let host = Arc::new(host);
    host.keep_for_save();
    let config = GraphicsConfig {
        vt: Some(Arc::clone(&host)),
        ..GraphicsConfig::default()
    };
    let platform = Arc::new(FakePlatform::new());
    let device = GraphicsDevice::with_platform(platform, config).unwrap();
    device.mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_DRIVER_READY);
    (device, host)
}

/// The guest's message of `kind` for session `n`, which `host` takes, with `link` for what the
/// session sends.
fn send(host: &Host, kind: &[u8; 4], n: u8, codec: Option<Codec>, link: Option<Arc<dyn Link>>) {
    let flags = MessageFlags::GUEST_EXPECTS_REPLY;
    let mut message = MessageWriter::new(FourCc::new(*kind), flags, Some(GuestUuid([n; 16])), 1);
    if let Some(codec) = codec {
        message.s32(names::CODEC, codec.fourcc().0.cast_signed());
        message.u32(names::VERSION, 6);
    }
    let answer = host.deliver_lending(&message.finish(), Vec::new(), link);
    assert_eq!(answer.status, status::NO_ERROR);
}

/// Closes session `n`, as the guest's app does, and waits for its thread's end.
fn close(host: &Host, n: u8) {
    send(host, b"-uui", n, None, None);
    assert!(eventually(|| host.sessions_closing() == 0));
}

/// Asserts that a check and a save of `device` are refused, naming `held`, as other videos a
/// suspend can't save are, and leave the device running.
fn refused_for(device: &GraphicsDevice<FakePlatform>, held: &str) {
    for refused in [device.snapshot_check(), saved(device).map(drop)] {
        let refused = refused.expect_err("a save lost the guest's video session");
        assert_eq!(refused.error(), Error::HostResources);
        let why = refused.why();
        assert!(
            why.starts_with("an app is recording or playing a video that a suspend can't save"),
            "{why}"
        );
        assert!(why.contains(held), "{why}");
        assert!(!device.device.is_quiesced());
    }
}

/// A save, and the check before it, are refused while the guest has an encoder's session of
/// VideoToolbox's paravirtual path open, whose state no save writes, and pass once it closed it,
/// with a decoder's still open.
///
/// Named mistake (a macOS 26 guest, 12-27): the save said yes, and each later message of the
/// session was answered that there is none, so the app's recording ended.
#[test]
fn a_save_is_refused_while_a_videotoolbox_encoder_is_open() {
    let (device, host) = device_with_videos();
    send(&host, b"+dec", 1, Some(Codec::Av1), None);
    assert_eq!(kind(device.snapshot_check()), Ok(()));
    send(&host, b"+enc", 2, Some(Codec::H264), None);
    refused_for(&device, "1 GPU object(s) (1 VideoToolbox encoder,");
    close(&host, 2);
    assert_eq!(kind(device.snapshot_check()), Ok(()));
    assert_eq!(kind(saved(&device).map(drop)), Ok(()));
}

/// A link whose session's thread stands still in a message it sends until the test lets it go.
struct Standing {
    entered: Sender<()>,
    release: VideoMutex<Receiver<()>>,
}

impl Link for Standing {
    fn send(&self, _message: &[u8]) -> bool {
        self.entered.send(()).unwrap();
        self.release.lock().recv().is_ok()
    }
}

/// A session with a message in hand is waited for, one the guest closed among them, as that message
/// may still write a surface the guest lent, which the save has read by then, and owes the guest's
/// kext its lends: a save is refused where it does not end, for now, which `reims-ctl` asks again
/// for, and is made where it ends meanwhile. The message is one the session's thread answers.
#[test]
fn a_save_waits_for_a_videotoolbox_sessions_message_in_hand() {
    let (device, host) = device_with_videos();
    let (entered, stands) = channel();
    let (go_on, release) = channel();
    let link: Arc<dyn Link> = Arc::new(Standing {
        entered,
        release: VideoMutex::new(release),
    });
    send(&host, b"+dec", 1, Some(Codec::Av1), Some(Arc::clone(&link)));
    let saves_once_done = || {
        std::thread::scope(|scope| {
            let saves = scope.spawn(|| kind(saved(&device).map(drop)));
            assert!(eventually(|| device.device.is_quiesced()));
            assert!(eventually(|| host.sessions_at_work()
                + host.sessions_closing()
                == 1));
            go_on.send(()).unwrap();
            saves.join().unwrap()
        })
    };
    send(&host, b"dfin", 1, None, Some(Arc::clone(&link)));
    stands.recv_timeout(NO_HANG).expect("the message in hand");
    assert_eq!(saves_once_done(), Ok(()));

    send(&host, b"dfin", 1, None, Some(link));
    stands.recv_timeout(NO_HANG).expect("the message in hand");
    send(&host, b"-uui", 1, None, None);
    assert_eq!(host.sessions_closing(), 1);

    let refused = saved(&device).expect_err("a save went on beside the message in hand");
    let why = refused.why();
    assert!(why.contains("again in a moment"), "{why}");
    assert!(why.contains("1 the guest closed"), "{why}");
    assert!(!device.device.is_quiesced());

    assert_eq!(saves_once_done(), Ok(()));
    assert_eq!(host.sessions_closing(), 0);
}
