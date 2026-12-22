//! [`DisplayRead`]: what a graphics device's display shows, read back for the host: as a
//! [`DisplayFrame`] ([`super::GraphicsDevice::display_frame_at`], which QEMU's console shows and
//! its screendump saves), or into the host's own bytes ([`super::GraphicsDevice::read_display`]).
//!
//! **What a read draws.** The window's own draw ([`ScanoutDraw::encode_shown`]): the guest's
//! scanout, or the IOSurface its display pipe presents, through the display's colour, into a
//! texture of the display's mode, the size the guest is told (the window's size in pixels, or
//! the config's headless mode without a window, `GraphicsConfig::headless_mode` or the display's
//! own of `GraphicsConfig::headless_modes`, 1920 × 1080 where it gives none, sized to the
//! display's scanout room on a device of several displays: `reims-vgpu-graphics`'
//! `display::offered_in`), placed and clipped as in a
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
//! The texture is BGRA8, shared, a render target, and is read
//! once the draw has finished on the GPU: rows of `width * 4` bytes, B, G, R and A in memory.
//!
//! **A frame.** [`DisplayRead::frame`] copies the texture, in the draw's own command buffer, into
//! a Shared buffer, and gives the host the buffer's own memory, which the host shows as it is: one
//! submission and one wait, and the CPU copies nothing. That memory is of a type the host caches
//! (metal2vulkan-runtime's `SHARED_MEMORY`), on a GPU with memory of its own too, so the host reads
//! it at the speed of its own. The texture stays between the two because a draw into the buffer
//! itself costs more on NVIDIA, whose driver renders to no linear image.
//!
//! - *A frame is of one moment, and stays so.* The GPU writes only a buffer no frame holds: a
//!   frame the host holds is never written again, so the host may show it, and copy it, while the
//!   next is drawn. A host that shows one frame until it has the next so holds one buffer while
//!   the reads keep one more ([`DisplayRead`]'s `spare`), which each frame let go of becomes.
//! - *Its life is its own.* A frame holds its buffer, so its memory stays mapped past a resize, a
//!   device's reset, the reads' end and the loss of the GPU device, until the host lets go of it.
//!   The runtime's device lives as long, so the host lets go of its frames before it releases the
//!   process's last device.
//! - *Where the buffer cannot be had* (the platform refuses its memory), the frame is of the
//!   host's memory, and the texture is read into it as [`DisplayRead::read`] reads it, counted
//!   ([`FRAME_COPIED_CODE`]) and logged once. A frame of a display that shows nothing is black, in
//!   the host's memory, with no use of the GPU.
//!
//! **Which frame.** Each frame has a count, from 1, and a host names the one it has: where the
//! display still shows that one, the answer is none, with no use of the GPU. What moves the count
//! on is what changes the display's pixels ([`Seen`]): a present shown, a colour set, a scanout
//! set, the panel going off or on, a reset, a load, another mode, and a recovery of the GPU device.
//! While the display shows the guest's scanout, which the guest writes with no command, every
//! frame is a new one, as it is while the platform refuses the display's view of a presented
//! surface, which each draw asks for again.
//!
//! **What it touches.** Nothing the guest or the window sees. Its draws go on a queue of their
//! own, which the platform may share with other command queues ([`ScanoutDraw::for_reads`]),
//! made at the first read over the scanout and the presents the window draws, and answer no
//! present; the mode the guest is told is the screen's, which a read only
//! asks. A read, a frame's among them, holds the presented surface's block while its draw reads it, as a window's draw
//! does, so a release of the block is answered once that GPU copy has finished. Reads run one
//! at a time, and keep their texture for the next read of the same size.

use std::sync::{Arc, OnceLock, Weak};

use reims_vgpu_graphics::display::offered_in;
use reims_vgpu_graphics::region::Region;
use reims_vgpu_graphics::{ScanoutRoom, Screen};
use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::descriptor::TextureDescriptor as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::platform::{Encoded, Platform};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::rt_platform::fault::Role;
use reims_vgpu_window::PixelRect;

use super::fault_walk::{HostObject, name_role};
use super::sink::{Open, ScanoutDraw, end_blit};
use super::{Presented, Shown};
use crate::entry::{self, no_catch};
use crate::error::Error;
use crate::platform::ApiPlatform;

/// The largest width or height of a read's texture.
const MAX_READ_SIZE: u32 = 16384;

/// `MTLPixelFormatBGRA8Unorm`.
const BGRA8_UNORM: u64 = 80;
/// `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`, a frame target's.
const READ_USAGE: u64 = 0x1 | 0x4;
/// `MTLResourceStorageModeShared`, a frame target's.
const READ_RESOURCE_OPTIONS: u64 = 0;
/// A pixel the display shows where it shows nothing: opaque black, B, G, R, A.
const BLACK: [u8; 4] = [0, 0, 0, 0xff];

/// The code of a frame whose buffer the platform refused, or gave no bytes of, whose pixels the CPU
/// copied out of the read's texture instead (the module doc, "A frame"), counted per frame.
pub(crate) const FRAME_COPIED_CODE: &str = "display-frame-copied";

/// A read's texture, with its size and the device's recoveries when it was made
/// (`GpuDevice::recoveries`): a texture made before a recovery is made again, as the draws' kept
/// objects are (`sink`'s module doc, "A recovered device").
type ReadTexture<P> = ((u32, u32, u64), <P as Platform>::Texture);

/// What a frame showed, of all that changes a display's pixels but the guest's writes of its
/// scanout: two frames of the same are the same pixels (the module doc, "Which frame"). It is
/// taken before the frame's draw looks at the display, and each count moves on after its change is
/// made, so a change that comes during the draw makes the next frame a new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seen {
    /// The surface and the colour ([`Presented::changes`]).
    presented: u64,
    /// The scanout and the panel ([`Shown::changes`]).
    shown: u64,
    /// The mode's size.
    size: (u32, u32),
    /// The device's recoveries (`GpuDevice::recoveries`); 0 before the first draw.
    recoveries: u64,
    /// The device waits for its load, and the display shows black
    /// ([`super::GraphicsConfig::loads_snapshot`]).
    awaits: bool,
}

/// The buffer a frame let go of, kept for the next, with its length and the device's recoveries
/// when it was made.
type Spare<P> = Mutex<Option<((u64, u64), <P as Platform>::Buffer)>>;

/// What the reads keep from one to the next.
struct Kept<P: ApiPlatform> {
    /// The last read's texture and its size.
    texture: Option<ReadTexture<P>>,
    /// What the last frame showed; `None` before the first, and where the guest may write what it
    /// showed with no command (the scanout).
    seen: Option<Seen>,
    /// The last frame's count: 0 before the first.
    count: u64,
}

/// The memory of a frame's pixels.
enum FrameMemory<P: ApiPlatform> {
    /// A Shared buffer of the reads', what it was made for ([`Spare`]), and where it goes back to:
    /// always set until the drop.
    Shared {
        /// The buffer.
        buffer: Option<P::Buffer>,
        /// Its length and the device's recoveries when it was made.
        made_for: (u64, u64),
        /// The reads' spare, gone with them.
        spare: Weak<Spare<P>>,
    },
    /// The host's memory.
    Host(Vec<u8>),
}

/// What a display showed at one moment, BGRA8, in memory that stays as it is until the frame is
/// dropped (the module doc, "A frame").
pub struct DisplayFrame<P: ApiPlatform> {
    /// Its pixels.
    memory: FrameMemory<P>,
    /// Its width and height: the display's mode when it was read.
    size: (u32, u32),
    /// Its count, which the display's next frame's is past.
    count: u64,
}

impl<P: ApiPlatform> std::fmt::Debug for DisplayFrame<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (f.debug_struct("DisplayFrame"))
            .field("size", &self.size)
            .field("count", &self.count)
            .field("copied", &matches!(self.memory, FrameMemory::Host(_)))
            .finish()
    }
}

impl<P: ApiPlatform> DisplayFrame<P> {
    /// Its width and height, in pixels: rows of `width * 4` bytes, `height` of them.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Its count, from 1, which names it to [`super::GraphicsDevice::display_frame_at`].
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Its pixels, B, G, R and A in memory, row after row.
    pub fn pixels(&self) -> &[u8] {
        match &self.memory {
            FrameMemory::Shared {
                buffer: Some(buffer),
                made_for: (length, _),
                ..
            } => {
                let contents: *const u8 = buffer.contents().as_ptr();
                let length = usize::try_from(*length).unwrap_or(0);
                // SAFETY: the buffer is `length` bytes of Shared memory, whose contents are not
                // null (`DisplayRead::buffer_of`) and mapped while it lives, which `self` holds;
                // the copy into them has finished (`DisplayRead::frame`), and nothing writes them
                // again before `self` lets go of the buffer.
                unsafe { std::slice::from_raw_parts(contents, length) }
            }
            FrameMemory::Shared { buffer: None, .. } => &[],
            FrameMemory::Host(pixels) => pixels,
        }
    }

    /// Whether the CPU copied its pixels, or wrote them (the module doc, "A frame").
    #[cfg(test)]
    pub(crate) fn in_host_memory(&self) -> bool {
        matches!(self.memory, FrameMemory::Host(_))
    }
}

impl<P: ApiPlatform> Drop for DisplayFrame<P> {
    /// Its buffer goes back to the reads that made it, in place of the one they kept, or goes
    /// where they have gone. Waits for no work of the GPU's.
    fn drop(&mut self) {
        if let FrameMemory::Shared {
            buffer,
            made_for,
            spare,
        } = &mut self.memory
        {
            entry::run(|_| {
                let given = buffer.take().map(|buffer| (*made_for, buffer));
                let gone = match spare.upgrade() {
                    Some(spare) => std::mem::replace(&mut *spare.lock(), given),
                    None => given,
                };
                drop(gone);
            });
        }
    }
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
    /// The display's scanout room, which the mode is sized to.
    room: ScanoutRoom,
    /// The reads' draw, made at the first; `None` inside where the platform refused it.
    draw: OnceLock<Option<ScanoutDraw<P>>>,
    /// What they keep from one to the next: held through a read, so reads run one at a time.
    kept: Mutex<Kept<P>>,
    /// The buffer kept for the next frame: held for no work of the GPU's, as a frame's drop takes
    /// it on whatever thread the host lets go of the frame.
    spare: Arc<Spare<P>>,
}

impl<P: ApiPlatform> DisplayRead<P> {
    /// Reads of the display `screen` shows, whose scanout room is `room`, over `region`, the
    /// scanout `shown` keeps and the surfaces `presented` shows; nothing is made until the first
    /// read.
    pub(crate) fn new(
        platform: &Arc<P>,
        region: &Arc<Region>,
        shown: &Arc<Shown>,
        presented: &Arc<Presented<P>>,
        screen: Arc<dyn Screen>,
        room: ScanoutRoom,
    ) -> DisplayRead<P> {
        DisplayRead {
            platform: Arc::clone(platform),
            region: Arc::clone(region),
            shown: Arc::clone(shown),
            presented: Arc::clone(presented),
            screen,
            room,
            draw: OnceLock::new(),
            kept: Mutex::new(Kept {
                texture: None,
                seen: None,
                count: 0,
            }),
            spare: Arc::default(),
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
            self.room,
        )
    }

    /// What the display shows now, into the first `width * height * 4` bytes of `dst`, rows of
    /// `width * 4` bytes, BGRA8 (the module doc), with the display's mode, `(width, height)`,
    /// which is returned whatever the result. [`Error::InvalidArgument`], with nothing written,
    /// where `dst` holds fewer bytes; [`Error::Metal`], with nothing written, where the platform
    /// refuses the texture or the draw, a pass or a command of it among them (the module doc);
    /// [`Error::Gpu`] where the draw ended with an error. Waits for the draw on the GPU.
    pub(crate) fn read(&self, dst: &mut [u8]) -> ((u32, u32), Result<(), Error>) {
        let mode = offered_in(self.screen.mode(), self.room);
        let size = (mode.width, mode.height);
        (size, self.read_at(size, dst))
    }

    /// [`Self::read`] of a display that shows nothing: black, with no use of the GPU.
    pub(crate) fn black(&self, dst: &mut [u8]) -> ((u32, u32), Result<(), Error>) {
        let mode = offered_in(self.screen.mode(), self.room);
        let pixels = u64::from(mode.width) * u64::from(mode.height);
        let shown = usize::try_from(pixels.saturating_mul(4))
            .ok()
            .and_then(|length| dst.get_mut(..length))
            .map(paint_black);
        (
            (mode.width, mode.height),
            shown.ok_or(Error::InvalidArgument),
        )
    }

    /// [`Self::read`] at the mode's size `(width, height)`.
    fn read_at(&self, size: (u32, u32), dst: &mut [u8]) -> Result<(), Error> {
        let (row, length) = bytes_of(size)?;
        let dst = dst.get_mut(..length).ok_or(Error::InvalidArgument)?;
        let draw = self.draw_for(size)?;
        self.read_through(&mut self.kept.lock(), draw, size, row, dst)
            .map(|_| ())
    }

    /// [`Self::read_at`]'s draw and its read back, by the CPU, into `dst`, the frame's bytes; false
    /// where the display shows nothing, and `dst` is black.
    fn read_through(
        &self,
        kept: &mut Kept<P>,
        draw: &ScanoutDraw<P>,
        size: (u32, u32),
        row: usize,
        dst: &mut [u8],
    ) -> Result<bool, Error> {
        let texture = self.kept_texture(kept, draw, size)?;
        let drawn = self.drawn(draw, texture, size, None)?;
        if drawn {
            self.platform.read_pixels(texture, dst, row);
        } else {
            paint_black(dst);
        }
        Ok(drawn)
    }

    /// What the display shows now, as a frame (the module doc, "A frame"), and black while the
    /// device `awaits` its load; `None`, with no use of the GPU, where that is the frame of count
    /// `has`, the one the host has (0 for none). [`Error::Metal`] and [`Error::Gpu`] as
    /// [`Self::read`]'s, the host's frame and the count then as they were. Waits for the draw on
    /// the GPU.
    pub(crate) fn frame(&self, has: u64, awaits: bool) -> Result<Option<DisplayFrame<P>>, Error> {
        let mode = offered_in(self.screen.mode(), self.room);
        let size = (mode.width, mode.height);
        let mut kept = self.kept.lock();
        let drawn_before = self.draw.get().and_then(Option::as_ref);
        let seen = Seen {
            presented: self.presented.changes(),
            shown: self.shown.changes(),
            size,
            recoveries: drawn_before.map_or(0, |draw| draw.device.recoveries()),
            awaits,
        };
        if has != 0 && has == kept.count && kept.seen == Some(seen) {
            return Ok(None);
        }
        let (memory, drawn) = if awaits {
            (FrameMemory::Host(black_of(size)?), false)
        } else {
            self.frame_memory(&mut kept, size)?
        };
        let new = kept.seen != Some(seen);
        if new || kept.count == 0 {
            kept.count = kept.count.saturating_add(1);
        }
        kept.seen = (awaits || self.stays(drawn)).then_some(seen);
        Ok(Some(DisplayFrame {
            memory,
            size,
            count: kept.count,
        }))
    }

    /// Whether the display goes on showing a frame just made, `drawn` or black for want of
    /// anything to draw, until an event changes it. Not the guest's scanout, which the guest
    /// writes with no command, nor the black in place of a surface whose view the platform
    /// refused, which the next draw asks for again (`sink`'s module doc, "The display's view").
    fn stays(&self, drawn: bool) -> bool {
        self.shown.asleep()
            || if self.presented.shows_surface() {
                drawn
            } else {
                self.shown.scanout.lock().is_none()
            }
    }

    /// The pixels of what the display shows at `size`: drawn and copied into a buffer by one
    /// command buffer, or read into the host's memory where the platform gives no buffer (the
    /// module doc, "A frame"); black, in the host's memory, where the display shows nothing, and
    /// false.
    fn frame_memory(
        &self,
        kept: &mut Kept<P>,
        size: (u32, u32),
    ) -> Result<(FrameMemory<P>, bool), Error> {
        let (row, length) = bytes_of(size)?;
        let draw = self.draw_for(size)?;
        let made_for = (
            length.try_into().map_err(|_| Error::Metal)?,
            draw.device.recoveries(),
        );
        let Some(buffer) = self.buffer_of(draw, made_for) else {
            reims_vgpu_vulkan::answer::count_kind(FRAME_COPIED_CODE);
            // Once per boot; later ones at debug, counted (`core::logging`).
            log::warn!(
                target: "reims_vgpu::graphics", kind:% = FRAME_COPIED_CODE;
                "the platform refused the {length} bytes a frame of the display is copied into \
                 for the host: the CPU copies it instead ({FRAME_COPIED_CODE})"
            );
            let mut pixels = vec![0; length];
            let drawn = self.read_through(kept, draw, size, row, &mut pixels)?;
            return Ok((FrameMemory::Host(pixels), drawn));
        };
        let texture = self.kept_texture(kept, draw, size)?;
        let copied = self.drawn(draw, texture, size, Some(&buffer));
        if copied == Ok(true) {
            let memory = FrameMemory::Shared {
                buffer: Some(buffer),
                made_for,
                spare: Arc::downgrade(&self.spare),
            };
            return Ok((memory, true));
        }
        // Nothing writes it: no draw was committed, or its command buffer has finished.
        let gone = self.spare.lock().replace((made_for, buffer));
        drop(gone);
        copied?;
        Ok((FrameMemory::Host(black_of(size)?), false))
    }

    /// The kept buffer of `made_for`'s length and recoveries, or a new one; `None` where the
    /// platform refuses it or maps no bytes of it. Its bytes are whatever they were: the frame's
    /// copy writes them all.
    fn buffer_of(&self, draw: &ScanoutDraw<P>, made_for: (u64, u64)) -> Option<P::Buffer> {
        let spare = self.spare.lock().take();
        if let Some((kept_for, buffer)) = spare
            && kept_for == made_for
        {
            return Some(buffer);
        }
        let made = draw.device.new_scratch_buffer_of_length(
            OnFault::Die,
            made_for.0,
            READ_RESOURCE_OPTIONS,
        );
        let contents = |buffer: &P::Buffer| -> *const u8 { buffer.contents().as_ptr() };
        no_catch(made).filter(|buffer| !contents(buffer).is_null())
    }

    /// The reads' draw, made at the first, for a read of `size`; [`Error::Metal`] where the
    /// platform refused it, or makes no texture of that size.
    fn draw_for(&self, (width, height): (u32, u32)) -> Result<&ScanoutDraw<P>, Error> {
        if !(1..=MAX_READ_SIZE).contains(&width) || !(1..=MAX_READ_SIZE).contains(&height) {
            return Err(Error::Metal);
        }
        self.draw
            .get_or_init(|| {
                ScanoutDraw::for_reads(
                    Arc::clone(&self.platform),
                    &self.region,
                    &self.shown,
                    &self.presented,
                )
            })
            .as_ref()
            .ok_or(Error::Metal)
    }

    /// The reads' texture of `size`, the last read's where it is one.
    fn kept_texture<'k>(
        &self,
        kept: &'k mut Kept<P>,
        draw: &ScanoutDraw<P>,
        (width, height): (u32, u32),
    ) -> Result<&'k P::Texture, Error> {
        let made_for = (width, height, draw.device.recoveries());
        if !(kept.texture.as_ref()).is_some_and(|(at, _)| *at == made_for) {
            kept.texture = None;
            kept.texture = Some((made_for, self.texture_of(draw, width, height)?));
        }
        match &kept.texture {
            Some((_, texture)) => Ok(texture),
            None => Err(Error::Metal),
        }
    }

    /// Draws what the display shows into `texture`, of `size`, copies it into `into` in the same
    /// command buffer where one is given, and waits for both on the GPU; false, with nothing drawn,
    /// where the display shows nothing (no scanout, no surface, or one the display's view of was
    /// refused).
    fn drawn(
        &self,
        draw: &ScanoutDraw<P>,
        texture: &P::Texture,
        (width, height): (u32, u32),
        into: Option<&P::Buffer>,
    ) -> Result<bool, Error> {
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
                if let Some(into) = into
                    && !copy_out::<P>(&command_buffer, texture, whole, into)
                {
                    return None;
                }
                no_catch(command_buffer.commit(OnFault::Die));
                no_catch(command_buffer.wait_until_completed(OnFault::Die));
                // The draw has read the surface's block.
                drop(hold);
                Some(Some(command_buffer.status()))
            })
            .ok_or(Error::Metal)?;
        match drawn {
            None => Ok(false),
            Some(status) if status == CommandBufferStatus::ERROR => Err(Error::Gpu),
            Some(_) => Ok(true),
        }
    }

    /// A texture of `width` × `height` for the reads, on the draw's device; [`Error::Metal`]
    /// where the platform refuses it.
    fn texture_of(
        &self,
        draw: &ScanoutDraw<P>,
        width: u32,
        height: u32,
    ) -> Result<P::Texture, Error> {
        // Metal's `+0` descriptor goes at the entry's pool.
        let descriptor = no_catch(self.platform.texture_2d_descriptor(
            OnFault::Die,
            BGRA8_UNORM,
            u64::from(width),
            u64::from(height),
            false,
        ));
        descriptor.set_usage(READ_USAGE);
        descriptor.set_resource_options(READ_RESOURCE_OPTIONS);
        let texture = no_catch(draw.device.new_texture(OnFault::Die, &descriptor));
        let texture = texture.ok_or(Error::Metal)?;
        // A lost device's lines name it so (`fault_walk::name_role`).
        name_role::<P>(Role::ReadTarget, HostObject::Texture(&texture));
        Ok(texture)
    }
}

/// The bytes of a row of a read of `width` × `height` pixels, and of all its rows;
/// [`Error::InvalidArgument`] past what the host addresses.
fn bytes_of((width, height): (u32, u32)) -> Result<(usize, usize), Error> {
    let row = (usize::try_from(width).ok()).and_then(|width| width.checked_mul(4));
    let row = row.ok_or(Error::InvalidArgument)?;
    let length = (usize::try_from(height).ok()).and_then(|height| height.checked_mul(row));
    Ok((row, length.ok_or(Error::InvalidArgument)?))
}

/// Every pixel of `dst` is black ([`BLACK`]).
fn paint_black(dst: &mut [u8]) {
    dst.as_chunks_mut::<4>().0.fill(BLACK);
}

/// The bytes of a black frame of `size`; [`Error::Metal`] for a size no frame has.
fn black_of(size: (u32, u32)) -> Result<Vec<u8>, Error> {
    if size.0 > MAX_READ_SIZE || size.1 > MAX_READ_SIZE {
        return Err(Error::Metal);
    }
    let mut pixels = vec![0; bytes_of(size)?.1];
    paint_black(&mut pixels);
    Ok(pixels)
}

/// Copies `whole`, all of `texture`, into `into`, its rows packed, in `command_buffer`, after its
/// passes: whether the platform recorded it.
fn copy_out<P: ApiPlatform>(
    command_buffer: &P::CommandBuffer,
    texture: &P::Texture,
    whole: PixelRect,
    into: &P::Buffer,
) -> bool {
    let Some(blit) = no_catch(command_buffer.blit_encoder(OnFault::Die)) else {
        return false;
    };
    let blit = Open::new(blit, end_blit::<P>);
    let row = whole.width * 4;
    let copied = no_catch(blit.get().encode(
        OnFault::Die,
        BlitCmd::CopyTextureToBuffer {
            source_texture: texture,
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::new(0, 0, 0),
            source_size: MtlSize::new(whole.width, whole.height, 1),
            destination_buffer: into,
            destination_offset: 0,
            destination_bytes_per_row: row,
            destination_bytes_per_image: row * whole.height,
        },
    ));
    blit.end();
    copied.recorded()
}
