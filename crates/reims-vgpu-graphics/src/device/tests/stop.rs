//! The host's request that the guest shut down (`STOP_REQUEST`, docs/graphics-kext/design.md,
//! "The stop request"): its offer and take, its one post at display 0's next refresh to a guest
//! that took it, its refusal for one that did not, and its drop at a reset, so no request reaches
//! the next boot.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use zerocopy::FromBytes;

use super::Rig;
use crate::device::Host;
use crate::wire::*;

/// A host that offers `STOP_REQUEST`, as every host of the library's does, where `offers`, and
/// counts the vectors it raises.
struct StopHost {
    offers: bool,
    raised: Arc<AtomicU32>,
}

impl Host for StopHost {
    fn raise_interrupt(&self, _vector: u32) {
        self.raised.fetch_add(1, Ordering::SeqCst);
    }
    fn features_ext(&self) -> u32 {
        if self.offers {
            RGFX_FEATURE_EXT_DISPLAY_RATE | RGFX_FEATURE_EXT_STOP_REQUEST
        } else {
            RGFX_FEATURE_EXT_DISPLAY_RATE
        }
    }
}

/// A rig whose host offers `STOP_REQUEST` where `offers`, and the count of its raised vectors.
fn stop_rig(offers: bool) -> (Rig, Arc<AtomicU32>) {
    let raised = Arc::new(AtomicU32::new(0));
    let host = StopHost {
        offers,
        raised: Arc::clone(&raised),
    };
    (Rig::with_host(Box::new(host)), raised)
}

/// The guest's driver writes `DRIVER_FEATURES_EXT` with `bits` and starts the device.
fn take_and_start(rig: &Rig, bits: u32) {
    rig.device
        .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), bits);
    rig.start();
}

/// Whether `bytes` is a `STOP_REQUEST`: its header alone, 16 bytes, `seqno` 0.
fn is_stop_request(bytes: &[u8]) -> bool {
    let request = RgfxStopRequest::read_from_bytes(bytes).unwrap();
    (
        request.header.r#type,
        request.header.size,
        request.header.seqno,
    ) == (RGFX_EVT_STOP_REQUEST, 16, 0)
}

/// A host that offers `STOP_REQUEST` reads it in `FEATURES_EXT`, and a driver's write takes it
/// until a reset
#[test]
fn a_driver_takes_stop_request_where_the_host_offers_it() {
    let (rig, _) = stop_rig(true);
    let read = |at: u32| rig.device.mmio_read(at.into());
    assert_ne!(
        read(RGFX_REG_FEATURES_EXT) & RGFX_FEATURE_EXT_STOP_REQUEST,
        0
    );
    take_and_start(&rig, RGFX_FEATURE_EXT_STOP_REQUEST);
    assert_eq!(
        read(RGFX_REG_DRIVER_FEATURES_EXT),
        RGFX_FEATURE_EXT_STOP_REQUEST
    );
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert_eq!(read(RGFX_REG_DRIVER_FEATURES_EXT), 0);
}

/// A request to a guest that took `STOP_REQUEST` is posted at display 0's next refresh, once,
/// raising the ring's vector where the guest armed it; a request made before the driver's start
/// waits for it
#[test]
fn a_stop_request_reaches_a_guest_that_took_it_once_at_the_next_refresh() {
    let (mut rig, raised) = stop_rig(true);
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_STOP_REQUEST,
    );
    assert!(rig.device.request_stop(), "taken, not yet started");
    rig.refresh();
    assert!(rig.quiet_for(200), "nothing before the driver's start");
    rig.start();
    rig.arm();
    assert!(rig.quiet_for(200), "nothing before the next refresh");
    rig.refresh();
    let bytes = rig.event().expect("the request");
    assert!(is_stop_request(&bytes));
    assert_eq!(raised.load(Ordering::SeqCst), 1);
    rig.refresh();
    assert!(rig.quiet_for(200), "posted once");
    // Another request is another post.
    assert!(rig.device.request_stop());
    rig.refresh();
    assert!(is_stop_request(&rig.event().expect("the second request")));
}

/// A guest that did not take `STOP_REQUEST` (the option ROM, a kext built before the bit, the
/// arm64e kext), or whose host does not offer it, is never asked: the request is refused and
/// nothing is posted
#[test]
fn a_stop_request_is_refused_where_the_guest_did_not_take_it() {
    for (offers, takes) in [(true, 0), (false, RGFX_FEATURE_EXT_STOP_REQUEST)] {
        let (mut rig, _) = stop_rig(offers);
        take_and_start(&rig, takes);
        assert!(!rig.device.request_stop(), "offers {offers}, takes {takes}");
        rig.refresh();
        assert!(rig.quiet_for(200), "offers {offers}, takes {takes}");
    }
}

/// A reset drops a request not yet posted: the next boot's driver, which takes the bit again, is
/// not asked to shut down by it, and is asked by a request made after its take
#[test]
fn a_reset_drops_a_stop_request_not_yet_posted() {
    let (mut rig, _) = stop_rig(true);
    take_and_start(&rig, RGFX_FEATURE_EXT_STOP_REQUEST);
    assert!(rig.device.request_stop());
    rig.device
        .mmio_write(RGFX_REG_STATUS.into(), RGFX_STATUS_RESET);
    assert!(!rig.device.request_stop(), "no driver since the reset");
    (rig.produced, rig.consumed, rig.seqno) = (0, 0, 0);
    take_and_start(&rig, RGFX_FEATURE_EXT_STOP_REQUEST);
    rig.refresh();
    assert!(rig.quiet_for(200), "the request made before the reset");
    assert!(rig.device.request_stop());
    rig.refresh();
    assert!(is_stop_request(
        &rig.event().expect("the next boot's request")
    ));
}
