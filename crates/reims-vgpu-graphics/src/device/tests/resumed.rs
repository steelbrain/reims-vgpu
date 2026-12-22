//! What a load tells the guest of its suspend (`RESUMED`, docs/graphics-kext/design.md, "A VM that
//! came back"): one post to a guest that took it, and none to one that did not.

use zerocopy::FromBytes;

use super::Rig;
use crate::device::Host;
use crate::wire::*;

/// A host that offers `RESUMED`, as every host of the library's does.
struct Offers;

impl Host for Offers {
    fn raise_interrupt(&self, _vector: u32) {}
    fn features_ext(&self) -> u32 {
        RGFX_FEATURE_EXT_DISPLAY_RATE | RGFX_FEATURE_EXT_RESUMED
    }
}

/// A guest whose driver took `RESUMED` is told once a load, by the header alone; one whose driver
/// did not (a kext built before the bit, the arm64e kext), or has not started, is told nothing
#[test]
fn a_guest_that_took_resumed_is_told_its_vm_came_back() {
    let other = RGFX_FEATURE_EXT_DISPLAY_RATE;
    for takes in [RGFX_FEATURE_EXT_RESUMED, 0, other] {
        let mut rig = Rig::with_host(Box::new(Offers));
        rig.device
            .mmio_write(RGFX_REG_DRIVER_FEATURES_EXT.into(), takes);
        rig.device.resumed();
        assert!(rig.quiet_for(200), "nothing before the driver's start");
        rig.start();
        rig.device.resumed();
        if takes == RGFX_FEATURE_EXT_RESUMED {
            let told = RgfxResumed::read_from_bytes(&rig.event().expect("a RESUMED")).unwrap();
            let header = told.header;
            assert_eq!(
                (header.r#type, header.size, header.seqno),
                (RGFX_EVT_RESUMED, 16, 0)
            );
        }
        assert!(rig.quiet_for(200), "takes {takes:#x}");
    }
}
