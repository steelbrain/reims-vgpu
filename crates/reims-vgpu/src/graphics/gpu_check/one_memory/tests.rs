//! The check of one memory as a buffer and a texture finds texels that differ between the two.

use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::types::NsRange;

use super::*;

/// 64 bytes changed between a write and its read stand for a driver whose two sides disagree: the
/// read counts them and says where they lie, what they must be and what they are.
#[test]
fn on_rt_texels_that_changed_are_counted_and_placed() {
    let platform = crate::rt_test_end::platform();
    let gpu = Gpu::open(&platform).expect("the test host's device");
    let memories = match Memories::new(&gpu) {
        Ok(memories) => memories,
        Err(why) => {
            println!("skipped: {why}");
            return;
        }
    };
    let (row, column) = (71, 128 + 16);
    for side in [Side::Buffer, Side::Texture] {
        memories.write(&memories.picture, SLOW, side).unwrap();
        let read = |side| {
            let read = memories.read(&memories.picture, SLOW, side, String::new());
            super::super::verdict(&[read.unwrap()])
        };
        assert_eq!(read(side), "right");
        gpu.run(|cb| {
            gpu.blit(
                cb,
                vec![BlitCmd::FillBuffer {
                    buffer: &memories.picture.buffer,
                    range: NsRange::new(u64::from(row * PITCH + column) * 4, 64),
                    value: 0x5a,
                }],
            )
        })
        .unwrap();
        let said = read(side);
        let start = "wrong: 16 of 12192768 texels, in rows 71 to 71, 0 16 0 0 in each 64 bytes of \
                     256, one in row 71 column 1";
        assert!(said.starts_with(start), "{said}");
        // 144 / 64, 71 / 64, (144 + 2 * 71) / 128.
        let texel = ": expected 0xff020102, got 0x5a5a5a5a (memory type ";
        assert!(said.contains(texel), "{said}");
    }
}

/// A small card, or one whose memory other programs hold, is asked for nothing, and the line says
/// why; the check never takes more than half of what the process may hold.
#[test]
fn too_little_card_memory_is_said_and_asked_for_nothing() {
    assert!(fits(ROOM).is_ok());
    assert!(fits(ROOM - 1).is_err());
    let why = fits(TAKEN)
        .expect_err("half of what it asks for")
        .to_string();
    assert_eq!(
        why,
        "not run: too little free card memory: 446 MiB, and the check asks for 893 MiB"
    );
}
