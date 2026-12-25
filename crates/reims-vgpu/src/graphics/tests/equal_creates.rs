//! A render pipeline create whose equal's pipeline lives (`compile`'s `MadeKeys`): nothing is
//! compiled for it, so a command buffer that uses an IOSurface and names it is answered as it is
//! taken, while its walk still waits for the pipeline's store. An app may create a state again for
//! each use of it, as Apple's OpenGL renderer does for each copy between textures. A create of
//! another content, one whose equals all went, whose make failed or is not made yet, and one with
//! no key are waited for as a first create is.

use std::time::Duration;

use reims_vgpu_graphics::ops::render::{
    RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, RgfxOpSetPipelineState,
};
use reims_vgpu_graphics::ops::{
    RGFX_OP_ENCODER_BEGIN_RENDER, RGFX_OP_ENCODER_END, RGFX_OP_SUBMITTED, RGFX_OP_SURFACE_ORDER,
    RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT, RGFX_PASS_FLAG_RT_SIZE, RgfxRenderPassDesc,
};
use reims_vgpu_vulkan::core::platform::types::NsErrorText;
use reims_vgpu_vulkan::core::testkit::Step;
use reims_vgpu_vulkan::core::testkit::impls::resource::FINISH;

use super::prepass::{CONTEXT, command_buffer_of, completed, none_compiles, op, with_states};
use super::*;

/// The library of a content key the tests' pipelines are made of.
const LIBRARY: u64 = 20;

/// A device with one queue and [`LIBRARY`].
struct Machine {
    device: GraphicsDevice<FakePlatform>,
    platform: Arc<FakePlatform>,
    guest: Guest,
    ring: QueueRing,
}

impl Machine {
    fn new() -> Machine {
        let (device, platform, mut guest, ring) = with_states(&[]);
        let (bytes, key) = keyed_metallib();
        let library = keyed_library_create(obj(CONTEXT, LIBRARY), &bytes, Some(key));
        assert_eq!(answered(&device, &mut guest, library), RGFX_STATUS_OK);
        Machine {
            device,
            platform,
            guest,
            ring,
        }
    }

    /// Creates render pipeline `n`, whose colour attachment writes the channels `write_mask`,
    /// asking for its key where `keyed`, and leaves it pending.
    fn create(&mut self, n: u64, write_mask: u32, keyed: bool) {
        self.device.control.pool.hold();
        let library = obj(CONTEXT, LIBRARY);
        let functions = [(library, "vmain"), (library, "fmain")];
        let create = render_pipeline_of(obj(CONTEXT, n), functions, |m| {
            m.colors[0].write_mask = write_mask;
            m.flags |= if keyed {
                RGFX_RENDER_PIPELINE_ANSWER_KEY
            } else {
                0
            };
        });
        self.guest.send(&self.device, create);
    }

    /// Lets the pending create's compile run, to its store: its reply's key, where it has one.
    fn make(&mut self) -> Option<[u8; 32]> {
        self.device.control.pool.release();
        let bytes = next_event(&mut self.guest, RGFX_EVT_PIPELINE_REFLECTION);
        let (reply, _) = RgfxPipelineReflection::read_from_prefix(&bytes).unwrap();
        assert_eq!(reply.status, RGFX_PIPELINE_OK);
        let at = RGFX_PIPELINE_REFLECTION_KEY_OFFSET as usize;
        (reply.flags & RGFX_PIPELINE_REFLECT_KEYED != 0)
            .then(|| bytes[at..at + 32].try_into().unwrap())
    }

    /// Sends command buffer `cb`, which uses an IOSurface and sets pipeline `n`, still pending:
    /// whether it is answered while the pipeline is.
    fn answered_pending(&mut self, cb: u64, n: u64) -> bool {
        none_compiles(&self.device);
        let pass = RgfxRenderPassDesc {
            flags: RGFX_PASS_FLAG_RT_SIZE | RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT,
            render_target_width: 64,
            render_target_height: 64,
            default_raster_sample_count: 1,
            ..RgfxRenderPassDesc::default()
        };
        let set = RgfxOpSetPipelineState {
            pipeline_obj_id: obj(CONTEXT, n),
        };
        let ops = [
            op(RGFX_OP_SURFACE_ORDER, &[]),
            op(RGFX_OP_ENCODER_BEGIN_RENDER, pass.as_bytes()),
            op(RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE, set.as_bytes()),
            op(RGFX_OP_ENCODER_END, &[]),
            op(RGFX_OP_SUBMITTED, &[]),
        ];
        self.ring
            .send_as_guest(&self.device, command_buffer_of(cb, &ops));
        for _ in 0..100 {
            if self.ring.has_event() {
                submitted_then_scheduled(&mut self.ring, cb);
                assert!(self.device.control.pending.is_pending(obj(CONTEXT, n)));
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(self.ring.scheduled.iter().all(|&(_, of)| of != cb));
        false
    }

    /// Creates pipeline `n` as [`Self::create`] does and sends buffer `cb` of it before it is made
    /// ([`Self::answered_pending`]), then has it made and the buffer complete: whether the buffer
    /// was answered at once, and the pipeline's key.
    fn round(&mut self, cb: u64, n: u64, write_mask: u32, keyed: bool) -> (bool, Option<[u8; 32]>) {
        self.create(n, write_mask, keyed);
        let at_once = self.answered_pending(cb, n);
        let key = self.make();
        if !at_once {
            submitted_then_scheduled(&mut self.ring, cb);
        }
        assert_eq!(completed(&self.platform, &mut self.ring, cb), RGFX_CB_OK);
        (at_once, key)
    }
}

#[test]
fn a_surface_s_buffer_naming_an_equal_of_a_living_pipeline_is_answered_as_it_is_taken() {
    let mut vm = Machine::new();
    let (at_once, key) = vm.round(100, 11, 0xf, true);
    assert!(!at_once, "a first create is waited for");
    let key = key.expect("a keyed create");
    assert_eq!(vm.round(101, 12, 0xf, true), (true, Some(key)));

    // Another descriptor over the same functions, and an equal that asks for no key.
    let (at_once, other) = vm.round(102, 13, 0x7, true);
    assert!(!at_once, "another content is waited for");
    assert_ne!(other, Some(key));
    assert_eq!(vm.round(103, 14, 0xf, false), (false, None));

    // The first pipeline goes, and the second's content is still known; then the second does.
    let lives = |vm: &Machine| vm.device.control.pending.made_lives(&key);
    vm.guest.send(&vm.device, object_destroy(obj(CONTEXT, 11)));
    vm.create(15, 0x3, true);
    vm.make();
    assert!(lives(&vm));
    vm.guest.send(&vm.device, object_destroy(obj(CONTEXT, 12)));
    assert!(eventually(|| !lives(&vm)), "its last pipeline never went");
    let (at_once, again) = vm.round(104, 16, 0xf, true);
    assert_eq!((at_once, again), (false, Some(key)), "no equal lives");
}

#[test]
fn a_surface_s_buffer_naming_an_equal_of_a_pipeline_not_made_is_answered_once_it_is() {
    let mut vm = Machine::new();
    // Its equal is still being compiled.
    vm.create(11, 0xf, true);
    vm.create(12, 0xf, true);
    assert!(!vm.answered_pending(100, 12));
    vm.make();
    vm.make();
    submitted_then_scheduled(&mut vm.ring, 100);
    assert_eq!(completed(&vm.platform, &mut vm.ring, 100), RGFX_CB_OK);

    // Its equal's finish failed: the driver may compile it again.
    let failure = NsErrorText {
        domain: "VkResult".to_owned(),
        code: -2,
        description: "VK_ERROR_OUT_OF_DEVICE_MEMORY".to_owned(),
    };
    vm.platform
        .world()
        .script
        .push(FINISH, Step::Error(failure));
    vm.create(13, 0x7, true);
    vm.make();
    let (at_once, _) = vm.round(101, 14, 0x7, true);
    assert!(!at_once, "its equal's make failed");
    let (at_once, _) = vm.round(102, 15, 0x7, true);
    assert!(at_once, "the second was made whole");
}
