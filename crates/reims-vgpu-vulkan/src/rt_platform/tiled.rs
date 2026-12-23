//! The rt platform's own take of a tiled texture rt's tiled form makes none of ([`Tiled`]):
//! `newTiledTextureWithDescriptor:offset:bytesPerRow:` of a texture of more than one level of a
//! format whose levels rt's blits do not make on the device (`Gap::MipmapFilter`: an integer
//! format whose blits the device does not take, a float one it does not filter, or one the image
//! holds through a conversion) or of a shape rt makes none over a buffer of
//! (`Gap::TextureOverBuffer`), which the x86 Macs make (`super::buffer`'s docs, "Tiled
//! textures"). Every other tiled texture is rt's tiled form, but a block-compressed, depth or
//! stencil one, which is Metal's refusal.
//!
//! Such a texture is rt's texture of the descriptor, an image of every level of the platform's own
//! (`super::texture::make_over`, of the buffer's storage mode), whose level 0 takes the buffer's
//! bytes at its first use, and again at its first use after a `didModifyData`, as an x86 Mac's
//! tiled texture takes them (docs/graphics-kext/dgpu-oracle.md, Q11). Its later levels are not
//! made, where the Macs make each from the one above: they keep what they hold, as rt makes none
//! of the format's. Each such make is counted (`super::buffer`'s `TILED_LEVELS_GAP_CODE`).
//!
//! - **A use** is a command of an encoder that names the texture or a view of it: a texture a
//!   render or compute command binds, a resource `useResources:` names, an attachment of a render
//!   pass, a blit's source or destination, `generateMipmapsForTexture:` and a synchronize. The
//!   command buffer notes the texture where its bytes are to take ([`Takes`]).
//! - **The take.** The commit of a command buffer that used the texture while its bytes were to
//!   take, the first such commit, takes them before it commits: one command buffer, of a queue of
//!   its own that holds nothing, committed ahead of it, copies the bytes from the offset, rows
//!   `bytes_per_row` apart, into level 0 (rt's `copy_from_buffer`). rt submits in the device's
//!   commit order where nothing is held, and each of its copies' barriers reaches every command
//!   submitted after it, so the guest's commands read the level taken. The copy reads the bytes as
//!   they are when it runs: the CPU's writes made before the commit are in it, of a Managed
//!   buffer those its `didModifyRange:` named. A take rt refuses is made at the texture's next
//!   use instead, and one refused for want of memory fails the command buffer that read the level
//!   as it was (`super::command`'s `Kept::refused`).
//! - **Between takes nothing moves**: a CPU write of the bytes reaches no level, and what the GPU
//!   writes into a level stays in the texture, never in the bytes.
//! - **`replaceRegion:`** writes the image, of level 0 too, whose texels the GPU reads until the
//!   next take. The guest's driver writes a `replaceRegion:` of level 0 into the buffer's bytes
//!   itself and tells the host by a `didModifyData`, as the Macs' write reaches the bytes and the
//!   next use takes them.
//! - **Made only of rows Metal takes** ([`bad_layout`]): rows a whole number of the format's
//!   blocks apart and no closer than a row, an offset a whole number of blocks in, and every row
//!   within the buffer. Any other is Metal's validation's stop as the texture is made, here nil,
//!   counted (`rt-refused-metal`).
//!
//! What differs from the Macs, and from rt's tiled form, which takes the bytes as the using command
//! runs: a CPU write after the commit and before the command, and a GPU write of the bytes by an
//! earlier command buffer the device still holds (at an event wait, or in a queue's group), are in
//! no level; and the later levels are not made. Each texture's take is counted ([`TAKES_CODE`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use metal2vulkan_runtime as rt;

use crate::core::platform::Handle as _;
use crate::core::platform::values::{NilCause, TextureDesc};
use crate::core::sync::Mutex;

use super::RtObj;
use super::buffer::RtBuffer;
use super::device::RtDevice;
use super::texture::RtTexture;
use super::unbuilt::{nil_cause, rt_refused, rt_refused_texture};

/// The selector whose texture's take a refusal names.
const SEL: &str = "newTiledTextureWithDescriptor:offset:bytesPerRow:";

/// The code of a tiled texture's take by the platform's own take, counted per texture taken.
pub const TAKES_CODE: &str = "rt-tiled-takes";

/// Metal's flag of a format of blocks (`MTLPixelFormatGetInfoForDevice`'s flags bit 10).
const BLOCKS: u64 = 0x400;

/// What a tiled texture takes its bytes from, and whether they are to take (the module's docs).
pub struct Tiled {
    /// rt's texture, whose level 0 the take fills.
    texture: rt::Texture,
    /// The buffer whose bytes it takes, held as Metal's texture holds its buffer.
    buffer: RtObj<RtBuffer>,
    /// Where level 0's first row lies in the buffer.
    offset: u64,
    /// From one row's first byte to the next's.
    bytes_per_row: u64,
    /// Its next use takes the bytes: from its making, and again from a `didModifyData`.
    stale: AtomicBool,
}

impl Tiled {
    /// rt's `texture`, taking the bytes of `buffer` from `offset`, rows `bytes_per_row` apart,
    /// at its first use.
    pub(super) fn new(
        texture: &rt::Texture,
        buffer: &RtObj<RtBuffer>,
        offset: u64,
        bytes_per_row: u64,
    ) -> Arc<Tiled> {
        Arc::new(Tiled {
            texture: texture.clone(),
            buffer: buffer.clone_ref(),
            offset,
            bytes_per_row,
            stale: AtomicBool::new(true),
        })
    }

    /// `didModifyData`: its next use takes the bytes again.
    pub(super) fn modified(&self) {
        self.stale.store(true, Ordering::Release);
    }

    /// Whether its next use takes level 0 from the buffer.
    pub(super) fn is_stale(&self) -> bool {
        self.stale.load(Ordering::Acquire)
    }

    /// Its level 0 holds what it is to show: a load gave it its contents back.
    pub(super) fn given(&self) {
        self.stale.store(false, Ordering::Release);
    }
}

/// The bytes of one of `raw`'s blocks and its width and height in texels, from Metal's description
/// (rt's `pixel_format_info`): of a format not of blocks, a texel's bytes and one texel; 0 bytes for
/// a value Metal describes no format for.
fn block(device: &rt::Device, raw: u64) -> (u64, [u64; 2]) {
    let info = device.pixel_format_info(raw);
    let [bytes, width, height, _] = info.words;
    match info.flags & BLOCKS != 0 {
        true => (bytes, [width.max(1), height.max(1)]),
        false => (bytes, [1, 1]),
    }
}

/// Why Metal's validation stops a tiled texture of `desc` over a buffer of `length` bytes, from
/// `offset`, rows `bytes_per_row` apart, as it is made (the module's docs): rows not a whole number
/// of the format's blocks apart or closer than a row, an offset not a whole number of blocks in, or
/// rows past the buffer. `None` where it stops none of them, and for a value Metal describes no
/// format for, which the make refuses.
pub(super) fn bad_layout(
    device: &rt::Device,
    desc: &TextureDesc,
    length: u64,
    offset: u64,
    bytes_per_row: u64,
) -> Option<String> {
    let (bytes, [bw, bh]) = block(device, desc.pixel_format);
    if bytes == 0 {
        return None;
    }
    let row = desc.width.div_ceil(bw).saturating_mul(bytes);
    if bytes_per_row < row || !bytes_per_row.is_multiple_of(bytes) {
        return Some(format!(
            "rows {bytes_per_row} bytes apart, for rows of {row} bytes in blocks of {bytes}"
        ));
    }
    if !offset.is_multiple_of(bytes) {
        return Some(format!("an offset of {offset} bytes, in blocks of {bytes}"));
    }
    let rows = desc.height.div_ceil(bh).max(1);
    let end = ((rows - 1).checked_mul(bytes_per_row))
        .and_then(|b| b.checked_add(row))
        .and_then(|b| b.checked_add(offset));
    match end {
        Some(end) if end <= length => None,
        _ => Some(format!(
            "{rows} rows {bytes_per_row} bytes apart from an offset of {offset}, past the \
             buffer's {length} bytes"
        )),
    }
}

/// A command buffer's tiled textures used while their bytes were to take, each once, until its
/// commit takes those whose bytes still are ([`Takes::take`]).
#[derive(Clone, Default)]
pub struct Takes(Arc<Mutex<Vec<Arc<Tiled>>>>);

impl Takes {
    /// The command buffer used `texture`: noted where it is tiled and its bytes are to take.
    pub fn used(&self, texture: &RtTexture) {
        if let Some(tiled) = texture.tiled() {
            self.used_tiled(tiled);
        }
    }

    /// The command buffer used the tiled texture `tiled`: noted where its bytes are to take.
    pub fn used_tiled(&self, tiled: &Arc<Tiled>) {
        if !tiled.stale.load(Ordering::Acquire) {
            return;
        }
        let mut noted = self.0.lock();
        if !noted.iter().any(|t| Arc::ptr_eq(t, tiled)) {
            noted.push(Arc::clone(tiled));
        }
    }

    /// The commit, on `device`: takes the bytes of each texture noted whose bytes are still to
    /// take, ahead of the command buffer (the module's docs). None is noted since. `Err` with
    /// rt's first refusal, each counted: the command buffer reads a level 0 not taken.
    pub fn take(&self, device: &RtDevice) -> Result<(), rt::Error> {
        let noted = std::mem::take(&mut *self.0.lock());
        let stale: Vec<Arc<Tiled>> = (noted.into_iter())
            .filter(|t| t.stale.swap(false, Ordering::AcqRel))
            .collect();
        match stale.is_empty() {
            true => Ok(()),
            false => take(device.rt(), &stale),
        }
    }
}

/// Takes the bytes of each of `tiled` on `device`: one command buffer of a new queue, which holds
/// nothing, its copies into level 0 encoded in order, committed. What rt refuses is counted under
/// its kind, and the first refusal answered. A texture's level is left as it is where its own copy
/// is refused, which its next use takes again where memory was the cause and never otherwise, the
/// same copy being refused each time; and so are all where the command buffer is refused, each
/// taken again at its next use.
fn take(device: &rt::Device, tiled: &[Arc<Tiled>]) -> Result<(), rt::Error> {
    let mut refused = Ok(());
    let mut taken: u64 = 0;
    let mut send = || -> Result<(), rt::Error> {
        let command_buffer = device.new_command_queue(1)?.command_buffer()?;
        let mut encoder = command_buffer.blit_command_encoder()?;
        for t in tiled {
            let d = t.texture.descriptor();
            let layout = rt::BufferLayout {
                offset: t.offset,
                bytes_per_row: t.bytes_per_row,
                bytes_per_image: 0,
            };
            let level_0 = rt::TexturePlace::default();
            let size = [d.width, d.height, 1];
            match encoder.copy_from_buffer(t.buffer.rt(), layout, size, &t.texture, level_0) {
                Ok(()) => taken += 1,
                Err(error) => {
                    rt_refused_texture(SEL, &error);
                    if nil_cause(&error) == NilCause::Memory {
                        t.modified();
                    }
                    if refused.is_ok() {
                        refused = Err(error);
                    }
                }
            }
        }
        encoder.end_encoding();
        // Its GPU times join the pacing line's GPU time (`crate::pacing`).
        command_buffer.add_completed_handler(|made: &rt::CommandBuffer| {
            crate::pacing::gpu_ran(made.gpu_start_time(), made.gpu_end_time());
        })?;
        command_buffer.commit()
    };
    if let Err(error) = send() {
        rt_refused(SEL, &error);
        for t in tiled {
            t.modified();
        }
        return Err(error);
    }
    crate::answer::count_kind_by(TAKES_CODE, taken);
    refused
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::platform::Platform as _;
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::raise::OnFault;
    use crate::rt_platform::RtPlatform;

    /// On the GPU the test holds: a tiled texture's bytes are taken once, at its first use's
    /// commit, and again after a `didModifyData`. A take rt refuses (its device is quiesced)
    /// answers the refusal, counts no take, and leaves the bytes to take at the next use.
    #[test]
    fn a_take_rt_refuses_leaves_the_bytes_to_take_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let taken = || {
            (crate::answer::degradation_counts().into_iter())
                .find(|(code, _)| *code == TAKES_CODE)
                .map_or(0, |(_, n)| n)
        };
        let desc = TextureDesc {
            pixel_format: 70,
            width: 64,
            height: 4,
            usage: 0x1,
            ..TextureDesc::default()
        };
        let texture = device.new_texture(on, &platform.texture_descriptor(&desc));
        let texture = texture.expect("never a raise").expect("a texture");
        let bytes = device.new_buffer_of_length(on, 1024, 0);
        let bytes = bytes.expect("never a raise").expect("a buffer");
        let tiled = Tiled::new(texture.rt(), &bytes, 0, 256);
        let takes = Takes::default();
        let before = taken();
        takes.used_tiled(&tiled);
        assert!(takes.take(&device).is_ok());
        assert!(!tiled.is_stale(), "taken");
        takes.used_tiled(&tiled);
        assert!(takes.take(&device).is_ok());
        assert_eq!(taken(), before + 1, "once");
        tiled.modified();
        takes.used_tiled(&tiled);
        let _ = device.rt().quiesce(std::time::Duration::from_secs(10));
        assert!(takes.take(&device).is_err(), "rt takes no commit now");
        assert!(tiled.is_stale(), "its next use takes the bytes");
        assert_eq!(taken(), before + 1);
    }
}
