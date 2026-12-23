//! `TEXTURE_VIEW`: a view of a texture the guest made, by the selector the guest called.
//!
//! The host makes the view with the platform's selector of the same form, at the guest-picked
//! resource id: `newTextureViewWithPixelFormat:resourceIndex:` for a view in a format alone,
//! `...textureType:levels:slices:resourceIndex:` for one that names its type, levels and slices,
//! and `...slices:swizzle:resourceIndex:` for one that names its swizzle too. The view lies over
//! the region span its texture lies over, if any, so a block's release finds it.
//!
//! What the view may be is the platform's to decide, as Metal decides it: a view Metal refuses
//! (a format of another class, a type of another family, levels or slices outside the texture,
//! a slice count the type does not take) ends the process in the platform, which the refusal
//! scope the decode runs in turns into this op's refusal, and a view Metal answers nil for is
//! refused too. Either way nothing is made, and the guest's later use of the id fails as a use
//! of any refused create does. A view of a pixel format the device describes none for is
//! refused before the platform is asked, as Metal asserts there ([`super::described`]).

use reims_vgpu_graphics::wire::{
    RGFX_TEXTURE_VIEW_SUBRANGE, RGFX_TEXTURE_VIEW_SWIZZLE, RgfxTextureView,
};
use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::resource::Texture;
use reims_vgpu_vulkan::core::platform::types::{NsRange, Swizzle};
use reims_vgpu_vulkan::core::raise::RaiseResult;

use super::{DecodeError, Entry, GraphicsDecoder, ObjHandle, read};

impl<P: Platform> GraphicsDecoder<P> {
    /// `TEXTURE_VIEW`: the platform's view of the named texture (module doc). Malformed for flags
    /// the wire does not define, or a swizzle without its type, levels and slices; a bad reference
    /// for a parent that is no texture the sender holds; a bad resource id as for any texture.
    pub(super) fn texture_view(
        &self,
        device: &P::Device,
        message: &[u8],
    ) -> RaiseResult<Result<(), DecodeError>> {
        let Some(m) = read::<RgfxTextureView>(message) else {
            return Ok(Err(DecodeError::Malformed));
        };
        let subrange = m.flags & RGFX_TEXTURE_VIEW_SUBRANGE != 0;
        let swizzled = m.flags & RGFX_TEXTURE_VIEW_SWIZZLE != 0;
        if m.flags & !(RGFX_TEXTURE_VIEW_SUBRANGE | RGFX_TEXTURE_VIEW_SWIZZLE) != 0
            || (swizzled && !subrange)
        {
            return Ok(Err(DecodeError::Malformed));
        }
        if !self.holds_resource_id(m.obj_id, m.resource_id) {
            return Ok(Err(DecodeError::BadResourceId));
        }
        if !super::described::<P>(device, m.pixel_format.into()) {
            return Ok(Err(DecodeError::Refused));
        }
        let levels = NsRange::new(m.level_start.into(), m.level_count.into());
        let slices = NsRange::new(m.slice_start.into(), m.slice_count.into());
        let (made, own_format) = {
            let Some(ObjHandle::Texture(parent)) = self.named(m.parent_obj_id) else {
                return Ok(Err(DecodeError::BadReference));
            };
            let format = u64::from(m.pixel_format);
            let own_format = parent.pixel_format() == format;
            let texture_type = u64::from(m.texture_type);
            let made = match (subrange, swizzled) {
                (false, _) => parent.new_texture_view_at_index(format, m.resource_id)?,
                (true, false) => parent.new_texture_subview_at_index(
                    format,
                    texture_type,
                    levels,
                    slices,
                    m.resource_id,
                )?,
                (true, true) => parent.new_swizzled_texture_subview_at_index(
                    format,
                    texture_type,
                    levels,
                    slices,
                    swizzle(m.swizzle),
                    m.resource_id,
                )?,
            };
            (made, own_format)
        };
        let span = self.span_of(m.parent_obj_id);
        // A view of a `Managed` texture of two copies has no CPU copy of its own: a synchronize of
        // it is of the levels and slices of the texture it shows.
        let shows = subrange.then_some((levels, slices));
        let managed_part = self.managed_part_of_view(m.parent_obj_id, shows);
        // A view of a texture over a plane of a laid-out device cache, or over its wide home,
        // lies where its parent does, and its uses are noted as the parent's are.
        let laid_use = self.entry(m.parent_obj_id).and_then(|e| e.laid_use);
        // A view of a view of a shape's image is one too, and holds a reference to the shape.
        let shape =
            (self.entry(m.parent_obj_id)).and_then(|e| e.shape.as_ref().map(|s| s.clone_ref()));
        // A view of a texture over a device cache's buffer itself lies over it too, and holds the
        // cache as its parent does.
        let over_cache = self.over_cache_of(m.parent_obj_id);
        let unshaped = self.entry(m.parent_obj_id).and_then(|e| e.unshaped.clone());
        match made {
            Some(view) => {
                // In its texture's own format over an XR10 texture's two planes
                // (`surface_shapes::XR10_BOTH_PLANES_VIEWS`).
                if own_format && unshaped.as_ref().is_some_and(|u| u.alpha.is_some()) {
                    reims_vgpu_vulkan::answer::count_measure(
                        super::surface_shapes::XR10_BOTH_PLANES_VIEWS,
                    );
                }
                let mut entry = Entry::of(ObjHandle::Texture(view)).over(span);
                entry.managed_part = managed_part.map(Box::new);
                entry.laid_use = laid_use;
                entry.shape = shape;
                entry.over_cache = over_cache;
                entry.unshaped = unshaped;
                self.store(m.obj_id, entry);
                Ok(Ok(()))
            }
            None => Ok(Err(DecodeError::Refused)),
        }
    }
}

/// The four `MTLTextureSwizzle` channels packed one byte each, red lowest.
pub(super) fn swizzle(packed: u32) -> Swizzle {
    let [red, green, blue, alpha] = packed.to_le_bytes();
    Swizzle {
        red,
        green,
        blue,
        alpha,
    }
}

/// `MTLTextureSwizzleChannels`' default as the wire packs it: each channel from itself, red 2,
/// green 3, blue 4 and alpha 5.
const DEFAULT_SWIZZLE: u32 = 0x0504_0302;

/// The swizzle a texture's descriptor asks, `packed`: `None` for the default, which a platform's
/// descriptor holds unset. The guest always states it, so 0 is a texture every channel of which
/// reads zero.
pub(super) fn own_swizzle(packed: u32) -> Option<Swizzle> {
    (packed != DEFAULT_SWIZZLE).then(|| swizzle(packed))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use reims_vgpu_graphics::wire::{
        RGFX_CMD_RESOURCE_ID_CHUNK, RGFX_CMD_TEXTURE_CREATE, RGFX_CMD_TEXTURE_VIEW,
        RGFX_CONTEXT_ALLOCATIONS_OFFSET, RGFX_CURSOR_SPAN, RgfxMsgHeader, RgfxResourceIdChunk,
        RgfxTextureCreate, RgfxTextureDescriptor,
    };
    use reims_vgpu_vulkan::core::testkit::{Arg, FakePlatform};
    use zerocopy::IntoBytes;

    use super::*;

    /// A decoder whose context (0) holds the resource ids 65 to 128, with a 2D array texture 1
    /// of four slices and seven levels at resource id 65.
    fn decoder() -> (Arc<FakePlatform>, GraphicsDecoder<FakePlatform>) {
        let p = Arc::new(FakePlatform::new());
        let size = RGFX_CONTEXT_ALLOCATIONS_OFFSET + 0x10_0000 + RGFX_CURSOR_SPAN;
        let region = Arc::new(reims_vgpu_graphics::region::Region::new(size as usize).unwrap());
        let mut dec = GraphicsDecoder::<FakePlatform>::new(Arc::clone(&p), region);
        let device = p.device();
        let chunk = RgfxResourceIdChunk {
            header: RgfxMsgHeader::of(
                RGFX_CMD_RESOURCE_ID_CHUNK,
                size_of::<RgfxResourceIdChunk>(),
                0,
            ),
            context: 0,
            chunk: 1,
        };
        assert_eq!(dec.decode(&device, chunk.as_bytes()).unwrap(), Ok(()));
        let texture = RgfxTextureCreate {
            header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_CREATE, size_of::<RgfxTextureCreate>(), 0),
            obj_id: 1,
            gpu_address: 0x5_0000,
            resource_id: 65,
            desc: RgfxTextureDescriptor {
                pixel_format: 70, // RGBA8Unorm
                texture_type: 3,  // 2DArray
                width: 64,
                height: 32,
                depth: 1,
                mipmap_level_count: 7,
                array_length: 4,
                sample_count: 1,
                usage: 0x11, // ShaderRead | PixelFormatView
                ..RgfxTextureDescriptor::default()
            },
            ..RgfxTextureCreate::default()
        };
        assert_eq!(dec.decode(&device, texture.as_bytes()).unwrap(), Ok(()));
        (p, dec)
    }

    /// A texture is made of the swizzle its descriptor states: four `MTLTextureSwizzleZero`s, which
    /// pack to 0, as four zeros, and the default, which the guest states too, as each channel from
    /// itself.
    #[test]
    fn a_texture_of_a_zero_swizzle_reads_zeros_and_not_its_texels() {
        use reims_vgpu_vulkan::core::testkit::objects::TextureModel;

        let (p, mut dec) = decoder();
        let device = p.device();
        let mut made = |obj_id: u64, swizzle| {
            let texture = RgfxTextureCreate {
                header: RgfxMsgHeader::of(
                    RGFX_CMD_TEXTURE_CREATE,
                    size_of::<RgfxTextureCreate>(),
                    0,
                ),
                obj_id,
                resource_id: 65 + obj_id,
                desc: RgfxTextureDescriptor {
                    pixel_format: 70, // RGBA8Unorm
                    texture_type: 2,  // 2D
                    width: 64,
                    height: 32,
                    depth: 1,
                    mipmap_level_count: 1,
                    array_length: 1,
                    sample_count: 1,
                    usage: 1, // ShaderRead
                    swizzle,
                    ..RgfxTextureDescriptor::default()
                },
                ..RgfxTextureCreate::default()
            };
            assert_eq!(dec.decode(&device, texture.as_bytes()).unwrap(), Ok(()));
            let Some(ObjHandle::Texture(texture)) = dec.object(obj_id) else {
                panic!("no texture {obj_id}");
            };
            texture.with_model(|m: &TextureModel| m.desc.swizzle)
        };
        assert_eq!(made(2, 0), super::swizzle(0));
        assert_eq!(made(3, DEFAULT_SWIZZLE), super::swizzle(DEFAULT_SWIZZLE));
        assert_eq!(made(4, 0x0502_0202), super::swizzle(0x0502_0202));
    }

    fn view(obj_id: u64, parent: u64, resource_id: u64, flags: u32) -> RgfxTextureView {
        RgfxTextureView {
            header: RgfxMsgHeader::of(RGFX_CMD_TEXTURE_VIEW, size_of::<RgfxTextureView>(), 0),
            obj_id,
            parent_obj_id: parent,
            resource_id,
            pixel_format: 71, // RGBA8Unorm_sRGB
            flags,
            ..RgfxTextureView::default()
        }
    }

    /// Each form of view is made by the platform's selector of that form, at the view's resource
    /// id, with the levels, slices and swizzle the message names; a view of a view is made of it
    #[test]
    fn a_view_is_made_by_the_selector_of_its_form() {
        let (p, mut dec) = decoder();
        let device = p.device();
        assert_eq!(
            dec.decode(&device, view(2, 1, 66, 0).as_bytes()).unwrap(),
            Ok(())
        );
        let sub = RgfxTextureView {
            texture_type: 2, // 2D
            level_start: 1,
            level_count: 2,
            slice_start: 3,
            slice_count: 1,
            ..view(3, 1, 67, RGFX_TEXTURE_VIEW_SUBRANGE)
        };
        assert_eq!(dec.decode(&device, sub.as_bytes()).unwrap(), Ok(()));
        let swizzled = RgfxTextureView {
            swizzle: 0x0502_0202, // red, red, red, one
            ..RgfxTextureView {
                obj_id: 4,
                resource_id: 68,
                parent_obj_id: 3,
                flags: RGFX_TEXTURE_VIEW_SUBRANGE | RGFX_TEXTURE_VIEW_SWIZZLE,
                level_start: 0,
                // View 3 has one slice.
                slice_start: 0,
                ..sub
            }
        };
        assert_eq!(dec.decode(&device, swizzled.as_bytes()).unwrap(), Ok(()));
        assert_eq!(dec.object_count(), 4);

        let log = p.call_log();
        let format_only = log.calls_to("newTextureViewWithPixelFormat:resourceIndex:");
        assert_eq!(format_only.len(), 1);
        assert_eq!(format_only[0].args, vec![Arg::U64(71), Arg::U64(66)]);
        let subview =
            log.calls_to("newTextureViewWithPixelFormat:textureType:levels:slices:resourceIndex:");
        assert_eq!(subview.len(), 1);
        assert_eq!(
            subview[0].args,
            vec![
                Arg::U64(71),
                Arg::U64(2),
                Arg::val(&NsRange::new(1, 2)),
                Arg::val(&NsRange::new(3, 1)),
                Arg::U64(67),
            ]
        );
        let swizzled = log.calls_to(
            "newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:resourceIndex:",
        );
        assert_eq!(swizzled.len(), 1);
        assert_eq!(
            swizzled[0].args,
            vec![
                Arg::U64(71),
                Arg::U64(2),
                Arg::val(&NsRange::new(0, 2)),
                Arg::val(&NsRange::new(0, 1)),
                Arg::val(&Swizzle {
                    red: 2,
                    green: 2,
                    blue: 2,
                    alpha: 5,
                }),
                Arg::U64(68),
            ]
        );
    }

    /// A view of no texture the sender holds is a bad reference, one at a resource id its
    /// context holds no chunk of a bad resource id, and flags the wire does not define, or a
    /// swizzle with no levels and slices, malformed: the platform is not called for any of them
    #[test]
    fn a_view_the_message_cannot_name_is_refused_before_the_platform() {
        let (p, mut dec) = decoder();
        let device = p.device();
        let cases = [
            (view(2, 9, 66, 0), DecodeError::BadReference),
            (view(2, 1, 200, 0), DecodeError::BadResourceId),
            (view(2, 1, 66, 4), DecodeError::Malformed),
            (
                view(2, 1, 66, RGFX_TEXTURE_VIEW_SWIZZLE),
                DecodeError::Malformed,
            ),
        ];
        for (m, e) in cases {
            assert_eq!(dec.decode(&device, m.as_bytes()).unwrap(), Err(e), "{m:?}");
        }
        assert_eq!(dec.object_count(), 1);
        let views = p
            .call_log()
            .calls()
            .into_iter()
            .filter(|c| c.sel.starts_with("newTextureView"))
            .count();
        assert_eq!(views, 0);
    }
}
