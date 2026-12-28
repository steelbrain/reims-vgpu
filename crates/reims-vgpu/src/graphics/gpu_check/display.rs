//! The check of the display's path: a picture in a presented surface's texture, drawn into a
//! window's image by the display's own draw ([`ScanoutDraw`], the display's shaders), and copied
//! out. A surface of 8 bits a channel, and one of 10, whose codes are those that are whole ones at 8
//! bits too, so each pixel's answer is exact at the frame's own size.

use std::sync::Arc;

use reims_vgpu_graphics::region::Region;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::os::clock::MonoTime;
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlOrigin};
use reims_vgpu_vulkan::core::platform::values::TextureDesc;
use reims_vgpu_window::PixelRect;

use super::super::sink::ScanoutDraw;
use super::super::{DisplayHold, Presented, ShownTexture};
use super::gpu::{Gpu, PRIVATE, copy_in, copy_out};
use super::{Check, NoWords, Read};

/// The frame's width and height.
const SIDE: u32 = 64;
const PITCH: u64 = SIDE as u64 * 4;
const PIXELS: usize = (SIDE * SIDE) as usize;

/// `MTLPixelFormatBGRA8Unorm` and `MTLPixelFormatBGR10A2Unorm`.
const BGRA8: u64 = 80;
const BGR10A2: u64 = 94;
/// `MTLTextureUsageShaderRead`, and it with `RenderTarget`.
const SHADER_READ: u64 = 1;
const TARGET_READ: u64 = 5;

/// The bytes of the region the draw is given, which it reads nothing of.
const REGION: usize = 1 << 16;

pub(super) fn checks() -> Vec<Check> {
    vec![Check::new("display", |gpu| {
        Ok(vec![
            shown(gpu, "8 bits", BGRA8, |levels| {
                pack(levels.map(|level| level * 85), 8, 255)
            }),
            shown(gpu, "10 bits", BGR10A2, |levels| {
                pack(levels.map(|level| level * 341), 10, 3)
            }),
        ])
    })]
}

/// Blue, green and red of `bits` bits each from the lowest, and `alpha` above them.
fn pack([blue, green, red]: [u32; 3], bits: u32, alpha: u32) -> u32 {
    blue | green << bits | red << (2 * bits) | alpha << (3 * bits)
}

/// Each pixel's blue, green and red, a level of 0 to 3 each.
fn levels(x: u32, y: u32) -> [u32; 3] {
    [(x ^ y) & 3, (x / 5 + y) & 3, (x + y / 3) & 3]
}

/// A surface of `format`, whose pixels `texel` packs, through the display's draw.
fn shown(gpu: &Gpu, way: &str, format: u64, texel: impl Fn([u32; 3]) -> u32) -> Read {
    let every = || (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| levels(x, y)));
    let surface: Vec<u32> = every().map(texel).collect();
    let expected = every()
        .map(|levels| pack(levels.map(|level| level * 85), 8, 255))
        .collect();
    match draw(gpu, format, &surface) {
        Ok(got) => Read::new(way, expected, got),
        Err(why) => Read::none(way, why),
    }
}

/// The pixels the display's draw of a surface of `format` that holds `surface` gives a window's
/// 8-bit image of its size.
fn draw(gpu: &Gpu, format: u64, surface: &[u32]) -> Result<Vec<u32>, NoWords> {
    let texture = |format, usage| {
        gpu.texture(&TextureDesc {
            pixel_format: format,
            width: u64::from(SIDE),
            height: u64::from(SIDE),
            usage,
            resource_options: Some(PRIVATE),
            ..TextureDesc::default()
        })
    };
    let (picture, image) = (texture(format, SHADER_READ)?, texture(BGRA8, TARGET_READ)?);
    let source = gpu.words(surface)?;
    let bytes = PITCH * u64::from(SIDE);
    gpu.run(|cb| gpu.blit(cb, vec![copy_in(&source, (PITCH, bytes), &picture)]))?;
    let region = Region::new(REGION).ok_or("the host refused the memory")?;
    let presented = Arc::new(Presented::new(Box::new(MonoTime::default), 0));
    *presented.texture.lock() = Some(ShownTexture {
        texture: picture.clone_ref(),
        view: Arc::default(),
        hold: Arc::new(DisplayHold::of_no_block()),
    });
    let platform = Arc::clone(&gpu.platform);
    let draw = ScanoutDraw::new(platform, &Arc::new(region), &Arc::default(), &presented)
        .ok_or("the display's draw was refused")?;
    let whole = PixelRect {
        x: 0,
        y: 0,
        width: u64::from(SIDE),
        height: u64::from(SIDE),
    };
    let (cb, presents) =
        (draw.encode(&image, whole, None, None)).ok_or("the display's draw was refused")?;
    (cb.commit()).map_err(|raise| format!("the display's draw was refused: {raise:?}"))?;
    cb.wait_until_completed();
    drop(presents);
    if cb.status() != CommandBufferStatus::COMPLETED {
        let error = cb.error().map(|e| e.to_string()).unwrap_or_default();
        return Err(NoWords::Failed(format!(
            "the display's draw failed: {error}"
        )));
    }
    let out = gpu.shared(PIXELS * 4)?;
    let side = u64::from(SIDE);
    let origin = MtlOrigin::new(0, 0, 0);
    let copy = copy_out(&image, (0, origin), (side, side), (&out, 0, PITCH, bytes));
    gpu.run(|cb| gpu.blit(cb, vec![copy]))?;
    Ok(gpu.read(&out, PIXELS))
}
