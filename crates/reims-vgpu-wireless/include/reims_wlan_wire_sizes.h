/*
 * reims_wlan_wire_sizes.h: the size of each record of the reims-wlan device's wire
 * (reims_wlan_wire.h) at the wire's version RWL_WIRE_SIZES_VERSION, one RWL_WIRE_SIZE(record,
 * bytes) row a record, and where each field QEMU and the kext reach by its offset lies, one
 * RWL_WIRE_FIELD(record, field, offset) row a field. The includer defines both. The wire's own
 * source (crates/reims-vgpu-wireless/src/station/wire.rs), the guest's tests
 * (guest/wlan/tests/wire_test.cpp) and QEMU's device check them as each compiles the header.
 *
 * A size or an offset changes only with the version.
 */

#define RWL_WIRE_SIZES_VERSION 1

#ifdef RWL_WIRE_SIZE
RWL_WIRE_SIZE(RwlRing, 16)
RWL_WIRE_SIZE(RwlConfig, 72)
RWL_WIRE_SIZE(RwlRingState, 128)
RWL_WIRE_SIZE(RwlSlot, 16)
RWL_WIRE_SIZE(RwlHeader, 16)
RWL_WIRE_SIZE(RwlNetwork, 64)
RWL_WIRE_SIZE(RwlQuality, 20)
RWL_WIRE_SIZE(RwlScan, 52)
RWL_WIRE_SIZE(RwlJoin, 124)
RWL_WIRE_SIZE(RwlPower, 20)
RWL_WIRE_SIZE(RwlAddress, 24)
RWL_WIRE_SIZE(RwlNetworkEvent, 80)
RWL_WIRE_SIZE(RwlScanDone, 24)
RWL_WIRE_SIZE(RwlJoinFailed, 20)
RWL_WIRE_SIZE(RwlLink, 108)
RWL_WIRE_SIZE(RwlQualityEvent, 36)
RWL_WIRE_SIZE(RwlAwdlPower, 28)
RWL_WIRE_SIZE(RwlAwdlTemplate, 20)
RWL_WIRE_SIZE(RwlAwdlRepeat, 24)
RWL_WIRE_SIZE(RwlAwdlSend, 36)
RWL_WIRE_SIZE(RwlAwdlRole, 44)
RWL_WIRE_SIZE(RwlAwdlChannel, 4)
RWL_WIRE_SIZE(RwlAwdlSequence, 84)
RWL_WIRE_SIZE(RwlAwdlState, 28)
RWL_WIRE_SIZE(RwlAwdlFrame, 40)
RWL_WIRE_SIZE(RwlAwdlClock, 112)
RWL_WIRE_SIZE(RwlAwdlSent, 20)
#endif

#ifdef RWL_WIRE_FIELD
RWL_WIRE_FIELD(RwlConfig, ring, 8)
RWL_WIRE_FIELD(RwlRingState, producer, 0)
RWL_WIRE_FIELD(RwlRingState, space_at, 4)
RWL_WIRE_FIELD(RwlRingState, consumer, 64)
RWL_WIRE_FIELD(RwlRingState, wake_at, 68)
RWL_WIRE_FIELD(RwlSlot, address, 0)
RWL_WIRE_FIELD(RwlSlot, length, 8)
RWL_WIRE_FIELD(RwlNetwork, elements_length, 52)
RWL_WIRE_FIELD(RwlJoin, key, 60)
RWL_WIRE_FIELD(RwlLink, network, 24)
RWL_WIRE_FIELD(RwlLink, quality, 88)
#endif
