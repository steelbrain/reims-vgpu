//! Fake: the render passes the fake makes no encoder of ([`refused`]), as the rt platform makes
//! none: a pass of no attachment that gives no render target width, height or default raster
//! sample count, and one with an attachment whose texture gives its usage, no render target.
//!
//! What else the rt platform refuses of a pass (`rt_platform/descriptor.rs`'s `rt_pass` and
//! metal2vulkan-runtime's pass) the fake makes: a test of it runs on rt, and one of what follows a
//! refused pass scripts it.

use super::super::objects::{Fk, Model, kind};
use super::super::platform::FakePlatform;
use crate::core::platform::values::RenderPassDesc;

/// `MTLTextureUsageRenderTarget`.
const RENDER_TARGET: u64 = 4;

/// Whether `texture`'s usage is given and holds no render target. One the fake made with no
/// texture model gives none.
fn no_target(texture: &Fk<kind::Texture>) -> bool {
    match &texture.obj().state().model {
        Model::Texture(t) => t.desc.usage != 0 && t.desc.usage & RENDER_TARGET == 0,
        _ => false,
    }
}

/// Whether `pass` makes no encoder (the module's docs).
pub(super) fn refused(pass: &RenderPassDesc<'_, FakePlatform>) -> bool {
    let colors = pass.colors.iter().flatten().map(|a| a.texture);
    let depth = pass.depth.iter().map(|a| a.texture);
    let stencil = pass.stencil.iter().map(|a| a.texture);
    let mut textures = colors.chain(depth).chain(stencil).peekable();
    match textures.peek() {
        Some(_) => textures.any(no_target),
        None => {
            pass.render_target_width == 0
                || pass.render_target_height == 0
                || pass.default_raster_sample_count == 0
        }
    }
}
