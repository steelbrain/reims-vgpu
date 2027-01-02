//! Tests: whose program what the decoder makes is made for
//! ([`Owner`](reims_vgpu_vulkan::core::platform::device::Owner)).
//!
//! What a context's table holds and a shader may find, or chooses a shader's content by, is made
//! for that context's program. [`GraphicsDecoder::misowned`] looks for one that isn't, and the
//! message fuzz asks it after each case, so that a create of a new kind that names another owner
//! fails there.

use reims_vgpu_vulkan::core::platform::{Handle as _, ObjId};
use reims_vgpu_vulkan::core::testkit::FakePlatform;
use reims_vgpu_vulkan::core::testkit::owners::MadeFor;

use super::{GraphicsDecoder, ObjHandle};

impl GraphicsDecoder<FakePlatform> {
    /// The program of `context`, where it has made anything.
    pub(super) fn program_id(&self, context: u32) -> Option<ObjId> {
        let state = self.context_state(context)?;
        state.program.made()
    }

    /// Each object of a context's table whose kind takes an owner and that is not made for its
    /// context's program: its id and who it is for.
    pub(super) fn misowned(&self) -> Vec<(u64, Option<MadeFor>)> {
        let world = self.platform.world();
        let contexts: Vec<_> = self.shared.contexts.lock().values().cloned().collect();
        let mut wrong = Vec::new();
        for context in contexts {
            let program = context.program.made().map(MadeFor::Program);
            context.for_each_live(|id, entry| {
                let made = match &entry.handle {
                    ObjHandle::CommandQueue(queue) => queue.id(),
                    ObjHandle::Texture(texture) => texture.id(),
                    ObjHandle::Sampler(sampler) => sampler.id(),
                    ObjHandle::RenderPipeline(state) => state.id(),
                    ObjHandle::ComputePipeline(state) => state.id(),
                    _ => return,
                };
                let owner = world.made_for(made);
                if owner.is_none() || owner != program {
                    wrong.push((id, owner));
                }
            });
        }
        wrong
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_graphics::region::Region;
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_QUEUE_CREATE, RGFX_CMD_SAMPLER_CREATE, RGFX_CMD_TEXTURE_CREATE,
        RGFX_CMD_TEXTURE_VIEW, RGFX_CONTEXT_OBJ_ID_SHIFT, RgfxMsgHeader, RgfxQueueCreate,
        RgfxSamplerCreate, RgfxTextureCreate, RgfxTextureDescriptor, RgfxTextureView,
    };
    use zerocopy::IntoBytes as _;

    use super::*;

    const fn obj(context: u32, n: u64) -> u64 {
        (context as u64) << RGFX_CONTEXT_OBJ_ID_SHIFT | n
    }

    /// A queue, a texture, a view of it and a sampler of `context`'s, its texture ids from
    /// `first`.
    fn make_some(dec: &mut GraphicsDecoder<FakePlatform>, context: u32, first: u64) {
        let device = dec.platform.device();
        let header = |kind, size: usize| RgfxMsgHeader::of(kind, size, 0);
        let desc = RgfxTextureDescriptor {
            pixel_format: 80,
            texture_type: 2,
            width: 64,
            height: 32,
            depth: 1,
            mipmap_level_count: 1,
            array_length: 1,
            sample_count: 1,
            usage: 1,
            options: 0x20,
            ..RgfxTextureDescriptor::default()
        };
        let queue = RgfxQueueCreate {
            header: header(RGFX_CMD_QUEUE_CREATE, size_of::<RgfxQueueCreate>()),
            obj_id: obj(context, 1),
            ..RgfxQueueCreate::default()
        };
        let texture = RgfxTextureCreate {
            header: header(RGFX_CMD_TEXTURE_CREATE, size_of::<RgfxTextureCreate>()),
            obj_id: obj(context, 2),
            resource_id: first,
            desc,
            ..RgfxTextureCreate::default()
        };
        let view = RgfxTextureView {
            header: header(RGFX_CMD_TEXTURE_VIEW, size_of::<RgfxTextureView>()),
            obj_id: obj(context, 3),
            parent_obj_id: obj(context, 2),
            resource_id: first + 1,
            pixel_format: 81,
            ..RgfxTextureView::default()
        };
        let sampler = RgfxSamplerCreate {
            header: header(RGFX_CMD_SAMPLER_CREATE, size_of::<RgfxSamplerCreate>()),
            obj_id: obj(context, 4),
            ..RgfxSamplerCreate::default()
        };
        dec.set_context(Some(context));
        for message in [
            queue.as_bytes(),
            texture.as_bytes(),
            view.as_bytes(),
            sampler.as_bytes(),
        ] {
            assert_eq!(dec.decode(&device, message).unwrap(), Ok(()));
        }
        dec.set_context(None);
    }

    /// Two contexts' objects are two programs', a context's program goes with its close, and one
    /// opened again under the same number, another process, is another program
    #[test]
    fn each_context_makes_for_a_program_of_its_own() {
        let p = Arc::new(FakePlatform::new());
        let device = p.device();
        let region = Arc::new(Region::new(0x10000).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        dec.hold_resource_ids(1, 0);
        dec.hold_resource_ids(2, 1);
        assert_eq!(dec.program_id(1), None, "nothing made yet");
        make_some(&mut dec, 1, 3);
        make_some(&mut dec, 2, 70);
        let (one, two) = (dec.program_id(1).unwrap(), dec.program_id(2).unwrap());
        assert_ne!(one, two);
        assert_eq!(dec.misowned(), []);

        dec.drop_context(&device, 1);
        drop(dec.drain_context(1, true, Box::new(|| {})));
        assert!(p.world().find(one).is_none(), "its program went with it");
        assert!(p.world().find(two).is_some(), "and no other's");
        dec.hold_resource_ids(1, 0);
        make_some(&mut dec, 1, 3);
        let again = dec.program_id(1).unwrap();
        assert!(again != one && again != two, "another process's");
        assert_eq!(dec.misowned(), []);
    }
}
