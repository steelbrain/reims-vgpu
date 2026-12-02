//! [`DisplayRead`]: what a graphics device's display shows, read back for the host
//! ([`super::GraphicsDevice::read_display`]; QEMU's console, and its screendump, read it).
//!
//! **What a read draws.** The window's own draw ([`ScanoutDraw::encode_shown`]): the guest's
//! scanout, or the IOSurface its display pipe presents, through the display's colour, into a
//! texture of the display's mode, the size the guest is told (the window's size in pixels, or
//! the config's headless mode without a window, `GraphicsConfig::headless_mode` or the display's
//! own of `GraphicsConfig::headless_modes`, 1920 × 1080 where it gives none, sized to the
//! display's scanout room on a device of several displays: `reims-vgpu-graphics`'
//! `display::offered_in_room`), placed and clipped as in a
//! drawable of that size: a frame of the guest's smaller mode is drawn scaled over the whole
//! texture (`sink`'s module doc, "Sizes"), as the window shows it. Where the
//! guest has no scanout and presents no surface the display shows black, and so does the read,
//! as it does where the platform refuses the display's view of a presented surface (`sink`'s
//! module doc, "The display's view").
//! While the display's panel is off (the guest's display asleep) the draw clears the texture to
//! black, and the read is black whatever the guest shows. Where the platform refuses a pass or a
//! command of the draw with no death (`Encoded`; on the Vulkan platform, counted where it stopped,
//! and the command buffer still completes), the texture would hold what it held, the last read's
//! pixels, so the read fails as a refused draw does, with nothing committed or written.
//! The texture is BGRA8, a render target, over a Shared buffer of the read's own, its rows
//! the device's linear alignment for BGRA8 apart (`minimumLinearTextureAlignmentForPixelFormat:`),
//! as a texture `newTextureWithDescriptor:offset:bytesPerRow:` makes over a buffer is: once the
//! draw has finished on the GPU its pixels are the buffer's bytes, which the read copies out on
//! the CPU, rows of `width * 4` bytes, B, G, R and A in memory. A read so waits for the GPU once,
//! for its own draw, and asks the platform for nothing after: a read-back of a texture of its own
//! (`getBytes:`) waited a second time, on the Vulkan platform behind every submission of the
//! process's queue (metal2vulkan-runtime's `Texture::get_bytes` of an image, an upload of its
//! own), where the bytes of a texture over a Shared buffer are the buffer's, which no submission
//! moves.
//!
//! **What it touches.** Nothing the guest or the window sees. Its draws go on a queue of their
//! own, which the platform may share with other command queues ([`ScanoutDraw::for_reads`]),
//! made at the first read over the scanout and the presents the window draws, and answer no
//! present; the mode the guest is told is the screen's, which a read only
//! asks. A read holds the presented surface's block while its draw reads it, as a window's draw
//! does, so a release of the block is answered once that GPU copy has finished. Reads run one
//! at a time, and keep their texture and its buffer for the next read of the same size.

use std::sync::{Arc, OnceLock};

use reims_vgpu_graphics::Screen;
use reims_vgpu_graphics::display::offered_in_room;
use reims_vgpu_graphics::region::Region;
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::descriptor::TextureDescriptor as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
use reims_vgpu_vulkan::core::platform::{Encoded, Platform};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::rt_platform::fault::Role;
use reims_vgpu_window::PixelRect;

use super::fault_walk::{HostObject, name_role};
use super::sink::ScanoutDraw;
use super::{Presented, Shown};
use crate::entry::no_catch;
use crate::error::Error;
use crate::platform::ApiPlatform;

/// The largest width or height of a read's texture.
const MAX_READ_SIZE: u32 = 16384;

/// `MTLPixelFormatBGRA8Unorm`.
const BGRA8_UNORM: u64 = 80;
/// `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`, a frame target's.
const READ_USAGE: u64 = 0x1 | 0x4;
/// `MTLResourceStorageModeShared`: the target's buffer, and so its texture, whose pixels the CPU
/// reads.
const READ_RESOURCE_OPTIONS: u64 = 0;
/// The alignment of the target's rows where the device's query for BGRA8 raised: 256 bytes, a
/// multiple of every smaller power of two.
const ROW_ALIGNMENT_FALLBACK: u64 = 256;
/// A pixel the display shows where it shows nothing: opaque black, B, G, R, A.
const BLACK: [u8; 4] = [0, 0, 0, 0xff];

/// A read's target: a texture over a Shared buffer, its rows `pitch` bytes apart, with its size and
/// the device's recoveries when it was made (`GpuDevice::recoveries`): a target made before a
/// recovery is made again, as the draws' kept objects are (`sink`'s module doc, "A recovered
/// device").
struct ReadTarget<P: Platform> {
    /// Its width, height and the device's recoveries when it was made.
    made_for: (u32, u32, u64),
    /// The texture the draw renders into, dropped before its buffer.
    texture: P::Texture,
    /// The buffer under the texture, whose bytes the read copies out.
    buffer: P::Buffer,
    /// The bytes from one row's start to the next's in the buffer.
    pitch: usize,
}

/// Reads of what a graphics device's display shows (the module doc).
pub(crate) struct DisplayRead<P: ApiPlatform> {
    /// The platform: its default device, which the decoder's textures are on, makes the reads'.
    platform: Arc<P>,
    /// The device's region, whose scanout the draw imports.
    region: Arc<Region>,
    /// The scanout the guest set, as the screen keeps it.
    shown: Arc<Shown>,
    /// The surface the display pipe presents, and the display's colour.
    presented: Arc<Presented<P>>,
    /// The screen, whose mode a read has.
    screen: Arc<dyn Screen>,
    /// How many displays the device has, whose rooms the mode is sized to.
    displays: u32,
    /// The reads' draw, made at the first; `None` inside where the platform refused it.
    draw: OnceLock<Option<ScanoutDraw<P>>>,
    /// The last read's target: held through a read, so reads run one at a time.
    target: Mutex<Option<ReadTarget<P>>>,
}

impl<P: ApiPlatform> DisplayRead<P> {
    /// Reads of the display `screen` shows on a device of `displays` displays, over `region`, the
    /// scanout `shown` keeps and the surfaces `presented` shows; nothing is made until the first
    /// read.
    pub(crate) fn new(
        platform: &Arc<P>,
        region: &Arc<Region>,
        shown: &Arc<Shown>,
        presented: &Arc<Presented<P>>,
        screen: Arc<dyn Screen>,
        displays: u32,
    ) -> DisplayRead<P> {
        DisplayRead {
            platform: Arc::clone(platform),
            region: Arc::clone(region),
            shown: Arc::clone(shown),
            presented: Arc::clone(presented),
            screen,
            displays,
            draw: OnceLock::new(),
            target: Mutex::new(None),
        }
    }

    /// Reads of the display `self` reads, at `screen`'s mode: the Vulkan platform's tests' read at
    /// the size of a window, which a device without one does not have.
    #[cfg(test)]
    pub(crate) fn at_screen(&self, screen: Arc<dyn Screen>) -> DisplayRead<P> {
        DisplayRead::new(
            &self.platform,
            &self.region,
            &self.shown,
            &self.presented,
            screen,
            self.displays,
        )
    }

    /// What the display shows now, into the first `width * height * 4` bytes of `dst`, rows of
    /// `width * 4` bytes, BGRA8 (the module doc), with the display's mode, `(width, height)`,
    /// which is returned whatever the result. [`Error::InvalidArgument`], with nothing written,
    /// where `dst` holds fewer bytes; [`Error::Metal`], with nothing written, where the platform
    /// refuses the target or the draw, a pass or a command of it among them (the module doc);
    /// [`Error::Gpu`] where the draw ended with an error. Waits for the draw on the GPU, once.
    pub(crate) fn read(&self, dst: &mut [u8]) -> ((u32, u32), Result<(), Error>) {
        let mode = offered_in_room(self.screen.mode(), self.displays);
        let size = (mode.width, mode.height);
        (size, self.read_at(size, dst))
    }

    /// [`Self::read`] at the mode's size `(width, height)`.
    fn read_at(&self, (width, height): (u32, u32), dst: &mut [u8]) -> Result<(), Error> {
        let row = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(4))
            .ok_or(Error::InvalidArgument)?;
        let length = usize::try_from(height)
            .ok()
            .and_then(|h| h.checked_mul(row))
            .ok_or(Error::InvalidArgument)?;
        let dst = dst.get_mut(..length).ok_or(Error::InvalidArgument)?;
        if !(1..=MAX_READ_SIZE).contains(&width) || !(1..=MAX_READ_SIZE).contains(&height) {
            return Err(Error::Metal);
        }
        let draw = self
            .draw
            .get_or_init(|| {
                ScanoutDraw::for_reads(
                    Arc::clone(&self.platform),
                    &self.region,
                    &self.shown,
                    &self.presented,
                )
            })
            .as_ref()
            .ok_or(Error::Metal)?;
        let mut kept = self.target.lock();
        let made_for = (width, height, draw.device.recoveries());
        if !kept.as_ref().is_some_and(|t| t.made_for == made_for) {
            *kept = None;
            *kept = Some(Self::target_of(&self.platform, draw, made_for)?);
        }
        let Some(target) = kept.as_ref() else {
            return Err(Error::Metal);
        };
        let texture = &target.texture;
        let whole = PixelRect {
            x: 0,
            y: 0,
            width: u64::from(width),
            height: u64::from(height),
        };
        // The draw, in its refusal scope, as the window's is (`sink`'s module doc, "A refused
        // draw"): a refused one answers that the platform refused the draw, and so does one
        // whose pass or command the platform refused with no death (the module doc).
        let drawn = draw
            .scoped(|| {
                let mut recorded = Encoded::RECORDED;
                let shown = draw.encode_shown(texture, whole, &mut recorded);
                if !recorded.recorded() {
                    return None;
                }
                let Some((command_buffer, hold)) = shown else {
                    return Some(None);
                };
                no_catch(command_buffer.commit(OnFault::Die));
                no_catch(command_buffer.wait_until_completed(OnFault::Die));
                // The draw has read the surface's block.
                drop(hold);
                Some(Some(command_buffer.status()))
            })
            .ok_or(Error::Metal)?;
        let Some(status) = drawn else {
            // No scanout, no surface, or a surface the display's view of was refused: black.
            for pixel in dst.as_chunks_mut::<4>().0 {
                pixel.copy_from_slice(&BLACK);
            }
            return Ok(());
        };
        if status == CommandBufferStatus::ERROR {
            return Err(Error::Gpu);
        }
        // The draw has finished: the texture's pixels are its buffer's bytes.
        let contents: *const u8 = target.buffer.contents().as_ptr();
        if contents.is_null() {
            return Err(Error::Metal);
        }
        for (y, out) in dst.chunks_exact_mut(row).enumerate() {
            // SAFETY: the buffer holds `height` rows `pitch` bytes apart, each at least `row`
            // bytes (`target_of`), mapped while it lives, which the target's lock keeps; the
            // draw that wrote them has finished, and nothing else writes them.
            let src = unsafe { std::slice::from_raw_parts(contents.add(y * target.pitch), row) };
            out.copy_from_slice(src);
        }
        Ok(())
    }

    /// A target of `made_for`'s width × height for the reads, on the draw's device: a Shared
    /// buffer, its rows at the device's linear alignment for BGRA8, and a texture over it;
    /// [`Error::Metal`] where the platform refuses either.
    fn target_of(
        platform: &P,
        draw: &ScanoutDraw<P>,
        made_for: (u32, u32, u64),
    ) -> Result<ReadTarget<P>, Error> {
        let (width, height, _) = made_for;
        let align = (draw
            .device
            .caps()
            .min_linear_alignment_bgra8
            .as_ref()
            .ok()
            .copied())
        .unwrap_or(ROW_ALIGNMENT_FALLBACK)
        .max(1);
        let pitch = (u64::from(width) * 4).div_ceil(align) * align;
        let length = pitch * u64::from(height);
        let pitch_bytes = usize::try_from(pitch).map_err(|_| Error::Metal)?;
        let buffer = no_catch(draw.device.new_buffer_of_length(
            OnFault::Die,
            length,
            READ_RESOURCE_OPTIONS,
        ))
        .ok_or(Error::Metal)?;
        // Metal's `+0` descriptor goes at the entry's pool.
        let descriptor = no_catch(platform.texture_2d_descriptor(
            OnFault::Die,
            BGRA8_UNORM,
            u64::from(width),
            u64::from(height),
            false,
        ));
        descriptor.set_usage(READ_USAGE);
        descriptor.set_resource_options(READ_RESOURCE_OPTIONS);
        let texture = no_catch(buffer.new_texture(OnFault::Die, &descriptor, 0, pitch));
        let texture = texture.ok_or(Error::Metal)?;
        // A lost device's lines name it so (`fault_walk::name_role`).
        name_role::<P>(Role::ReadTarget, HostObject::Texture(&texture));
        Ok(ReadTarget {
            made_for,
            texture,
            buffer,
            pitch: pitch_bytes,
        })
    }
}
