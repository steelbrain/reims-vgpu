//! Fake: the `platform/descriptor.rs` traits over the fake models (architecture 13.2).
//!
//! The descriptor core keeps as an object, the texture descriptor, holds a typed model of what was
//! set on it, a [`TexDesc`]. The setters whose position Metal observes are logged
//! (`setPixelFormat:`, which Metal checks, and `setResourceOptions:`, which aliases the storage
//! mode); the others write the model, and the getters read it.

use super::super::calllog::Arg;
use super::super::objects::{Fk, TexDesc, kind};
use super::super::platform::FakePlatform;
use crate::core::platform::descriptor::*;
use crate::core::platform::values::TextureDesc;

/// A texture descriptor's model.
#[derive(Debug, Default)]
pub struct TextureDescriptorModel {
    /// What its setters set, and Metal's defaults for the rest.
    pub desc: TexDesc,
    /// Whether `setResourceOptions:` set its resource options, by whose modes a heap takes a
    /// texture of it ([`Fk::options_if_set`]).
    pub options_set: bool,
}

impl TextureDescriptor<FakePlatform> for Fk<kind::TextureDescriptor> {
    fn storage_mode(&self) -> u64 {
        self.desc().storage_mode()
    }

    fn pixel_format(&self) -> u64 {
        self.desc().pixel_format
    }

    fn texture_type(&self) -> u64 {
        self.desc().texture_type
    }
}

impl Fk<kind::TextureDescriptor> {
    /// What the descriptor holds: what was set, and Metal's defaults for the rest.
    pub fn desc(&self) -> TexDesc {
        self.with_model(|m: &TextureDescriptorModel| m.desc)
    }

    /// Its resource options, where `setResourceOptions:` set them; `None` where they are
    /// Metal's default, which a heap takes whatever its modes.
    pub fn options_if_set(&self) -> Option<u64> {
        self.with_model(|m: &TextureDescriptorModel| {
            m.options_set.then_some(m.desc.resource_options)
        })
    }

    /// Changes what the descriptor holds.
    fn with_desc(&self, f: impl FnOnce(&mut TexDesc)) {
        self.with_model_mut(|m: &mut TextureDescriptorModel| f(&mut m.desc));
    }

    /// Sets `desc`: the two setters whose position Metal observes, `setPixelFormat:` then
    /// `setResourceOptions:` when the value has options, are logged in [`TextureDesc`]'s order;
    /// the other fields are written to the model.
    pub(crate) fn apply(&self, desc: &TextureDesc) {
        self.set_logged("setPixelFormat:", vec![Arg::U64(desc.pixel_format)]);
        if let Some(v) = desc.resource_options {
            self.set_logged("setResourceOptions:", vec![Arg::U64(v)]);
            self.with_model_mut(|m: &mut TextureDescriptorModel| m.options_set = true);
        }
        self.with_desc(|d| {
            d.texture_type = desc.texture_type;
            d.width = desc.width;
            d.height = desc.height;
            d.depth = desc.depth;
            d.mipmap_level_count = desc.mipmap_level_count;
            d.sample_count = desc.sample_count;
            d.array_length = desc.array_length;
            d.usage = desc.usage;
            d.pixel_format = desc.pixel_format;
            let set = |to: &mut bool, v: Option<bool>| *to = v.unwrap_or(*to);
            set(&mut d.framebuffer_only, desc.framebuffer_only);
            set(&mut d.is_drawable, desc.is_drawable);
            set(
                &mut d.allow_gpu_optimized_contents,
                desc.allow_gpu_optimized_contents,
            );
            set(&mut d.write_swizzle_enabled, desc.write_swizzle_enabled);
            d.resource_options = desc.resource_options.unwrap_or(d.resource_options);
            d.protection_options = desc.protection_options.unwrap_or(d.protection_options);
            d.swizzle = desc.swizzle.unwrap_or(d.swizzle);
            if let Some((index, force)) = desc.resource_index {
                d.resource_index = Some(index);
                d.force_resource_index = force;
            }
            d.rotation = desc.rotation.unwrap_or(d.rotation);
        });
    }
}
