//! The rt platform's own take of a tiled texture rt's tiled form makes none of ([`Tiled`]):
//! `newTiledTextureWithDescriptor:offset:bytesPerRow:` of a texture of more than one level of a
//! format whose levels rt's blits do not make on the device (`Gap::MipmapFilter`: an integer
//! format whose blits the device does not take, a float one it does not filter, or one the image
//! holds through a conversion that is not linear) or of a shape rt makes none over a buffer of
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
//! **Over a guest's pages with no buffer over them** ([`over_pages`],
//! `GpuDevice::new_tiled_texture_over_pages`). The guest's compositor makes a small no-copy buffer
//! for each icon and line of a menu it shows, lays one tiled texture over it and uses it for
//! nothing else, 36 to 81 of them a menu (**measured** 2026-12-26, a macOS 26.7.2 guest's Safari),
//! most over one or two pages, those of two apart in the guest's RAM. Each buffer's import is a
//! call of the driver's, and so is its free. So the texture is made with no buffer, and the commit
//! that first uses any such textures maps the pages of all of them side by side, imports that
//! mapping once ([`Batch`]), and names each texture its rows there (rt's `set_tiled_source`). rt
//! fills it from them as the command buffer runs, after its waits for events, as it does one over a
//! buffer: no byte is copied on the way, and no page of another's lies in the import. The import
//! goes as rt says the work that filled them has retired, and the mapping with it. A texture that
//! takes them again, after a `didModifyData`, is one its app writes and shows again and again: from
//! its second take on it keeps an import of its own, as one over a buffer has its buffer's.
//!
//! What differs in the platform's own take from the Macs', and from rt's tiled form, which takes
//! the bytes as the using command runs: a CPU write after the commit and before the command, and a GPU write of the bytes by an
//! earlier command buffer the device still holds (at an event wait, or in a queue's group), are in
//! no level; and the later levels are not made. Each texture's take is counted ([`TAKES_CODE`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use metal2vulkan_runtime as rt;

use crate::core::platform::Handle as _;
use crate::core::platform::device::Owner;
use crate::core::platform::host_range::HostRange;
use crate::core::platform::resource::HostPages;
use crate::core::platform::values::{NilCause, TextureDesc};
use crate::core::sync::Mutex;

use super::buffer::RtBuffer;
use super::device::RtDevice;
use super::texture::RtTexture;
use super::unbuilt::{nil_cause, rt_refused};
use super::{RtObj, RtPlatform};

/// The selector whose texture's take a refusal names.
const SEL: &str = "newTiledTextureWithDescriptor:offset:bytesPerRow:";

/// The code of a tiled texture's take by the platform's own take, counted per texture taken.
pub const TAKES_CODE: &str = "rt-tiled-takes";

/// The code of a tiled texture's take of a guest's pages with no buffer over them ([`over_pages`]),
/// counted per texture taken.
pub const PAGES_TAKES_CODE: &str = "rt-tiled-pages-takes";

/// The imports of the pages such takes read, one a [`Batch`], under the makes' own codes
/// (`crate::answer::making_as`).
pub const PAGES_IMPORTS: crate::answer::MadeCodes = crate::answer::MadeCodes {
    made: "rt-imports-tiled-pages",
    live_most: "rt-imports-tiled-pages-live-most",
    addressed: false,
};

/// The most runs of pages one [`Batch`] maps: as many as one dma-buf holds at udmabuf's stock
/// `list_limit`. A menu's textures lie in about 110 pages (the module's docs).
const BATCH_RUNS: usize = 1024;

/// Metal's flag of a format of blocks (`MTLPixelFormatGetInfoForDevice`'s flags bit 10).
const BLOCKS: u64 = 0x400;

/// What a tiled texture takes its bytes from, and whether they are to take (the module's docs).
pub struct Tiled {
    /// rt's texture, whose level 0 the take fills.
    texture: rt::Texture,
    /// The bytes it takes.
    from: From,
    /// Where level 0's first row lies in them.
    offset: u64,
    /// From one row's first byte to the next's.
    bytes_per_row: u64,
    /// Whether it took them once, those of a guest's pages.
    taken: AtomicBool,
    /// Its next use takes the bytes: from its making, and again from a `didModifyData`.
    stale: AtomicBool,
}

/// What a tiled texture takes its bytes from.
enum From {
    /// A buffer, held as Metal's texture holds its buffer.
    Buffer(RtObj<RtBuffer>),
    /// A guest's pages, with no buffer over them, and the import of them alone that the texture
    /// keeps from its second take on.
    Pages(Arc<HostPages>, OnceLock<RtObj<RtBuffer>>),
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
        Tiled::from(
            texture,
            From::Buffer(buffer.clone_ref()),
            offset,
            bytes_per_row,
        )
    }

    fn from(texture: &rt::Texture, from: From, offset: u64, bytes_per_row: u64) -> Arc<Tiled> {
        Arc::new(Tiled {
            texture: texture.clone(),
            from,
            offset,
            bytes_per_row,
            taken: AtomicBool::new(false),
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
pub(super) fn block(device: &rt::Device, raw: u64) -> (u64, [u64; 2]) {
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
    /// take, ahead of the command buffer, or, of one over a guest's pages, names them to rt, which
    /// takes them as the command buffer runs (the module's docs). None is noted since. `Err` with
    /// why the first refused was, each counted: the command buffer reads a level 0 not taken, or
    /// rt refuses its commit where it was never named any.
    pub fn take(&self, device: &RtObj<RtDevice>) -> Result<(), NilCause> {
        let noted = std::mem::take(&mut *self.0.lock());
        if noted.is_empty() {
            return Ok(());
        }
        // Another commit that names one of them waits, and finds it named.
        let _naming = device.tiled_takes();
        let (mut taken, mut named) = (Vec::new(), Vec::new());
        for tiled in noted {
            if tiled.stale.swap(false, Ordering::AcqRel) {
                match &tiled.from {
                    From::Buffer(..) => taken.push(tiled),
                    From::Pages(..) => named.push(tiled),
                }
            }
        }
        let names = name(device, named);
        match taken.is_empty() {
            true => names,
            false => (take(device.rt_host(), &taken).map_err(|error| nil_cause(&error))).and(names),
        }
    }
}

/// Names to rt the bytes each of `named` takes, those of its guest's pages: of all that take them
/// the first time in one import of all their pages ([`Batch`]), which is rt's alone from then on;
/// of any other in an import of its own, which it keeps. `Err` with why the last refused was, each
/// named again at its next use.
fn name(device: &RtObj<RtDevice>, named: Vec<Arc<Tiled>>) -> Result<(), NilCause> {
    let (mut first, mut again) = (Vec::new(), Vec::new());
    for tiled in named {
        if let From::Pages(pages, _) = &tiled.from {
            let pages = Arc::clone(pages);
            match tiled.taken.swap(true, Ordering::AcqRel) {
                false => first.push((tiled, pages)),
                true => again.push((tiled, pages)),
            }
        }
    }
    let first = Batch::of(first).into_iter().map(|batch| (batch, false));
    let again = (again.into_iter()).flat_map(|one| Batch::of(vec![one]));
    let (mut answer, mut count) = (Ok(()), 0);
    for (batch, keeps) in first.chain(again.map(|batch| (batch, true))) {
        let buffer = match keeps {
            true => batch.kept(device),
            false => batch.imported(device),
        };
        let Some(buffer) = buffer else {
            answer = Err(NilCause::Memory);
            batch.takes.iter().for_each(|(tiled, _)| tiled.modified());
            continue;
        };
        for (tiled, at) in &batch.takes {
            let from = at + tiled.offset;
            match (tiled.texture).set_tiled_source(buffer.rt(), from, tiled.bytes_per_row) {
                Ok(()) => count += 1,
                Err(error) => {
                    rt_refused(SEL, &error);
                    answer = Err(nil_cause(&error));
                    tiled.modified();
                }
            }
        }
    }
    crate::answer::count_measure_by(PAGES_TAKES_CODE, count);
    answer
}

/// Pages one import holds side by side for the takes of the textures over them.
struct Batch {
    /// The runs of the guest's RAM, in order.
    runs: Vec<(u64, u64)>,
    /// Their bytes.
    length: u64,
    /// What maps them.
    map: crate::core::platform::resource::MapPages,
    /// The textures, each with where its pages begin in the import.
    takes: Vec<(Arc<Tiled>, u64)>,
}

impl Batch {
    /// The batches of `takes`, each a texture and its pages: pages several textures take lie in one
    /// once, and each holds [`BATCH_RUNS`] runs at most, or one texture's. Pages that follow each
    /// other in the guest's RAM lie so in a batch, as one run, which one call maps.
    fn of(mut takes: Vec<(Arc<Tiled>, Arc<HostPages>)>) -> Vec<Batch> {
        takes.sort_by_key(|(_, pages)| pages.runs.first().copied());
        let mut batches: Vec<Batch> = Vec::new();
        let mut placed: Vec<(*const HostPages, u64)> = Vec::new();
        for (tiled, pages) in takes {
            if let Some(&(_, at)) = placed.iter().find(|(p, _)| std::ptr::eq(*p, &*pages))
                && let Some(batch) = batches.last_mut()
            {
                batch.takes.push((tiled, at));
                continue;
            }
            let fits = |b: &Batch| b.runs.len() + pages.runs.len() <= BATCH_RUNS;
            if !batches.last().is_some_and(fits) {
                placed.clear();
                batches.push(Batch {
                    runs: Vec::new(),
                    length: 0,
                    map: Arc::clone(&pages.map),
                    takes: Vec::new(),
                });
            }
            let Some(batch) = batches.last_mut() else {
                continue;
            };
            placed.push((Arc::as_ptr(&pages), batch.length));
            batch.takes.push((tiled, batch.length));
            for &(address, length) in &pages.runs {
                match batch.runs.last_mut() {
                    Some((last, bytes)) if last.checked_add(*bytes) == Some(address) => {
                        *bytes += length;
                    }
                    _ => batch.runs.push((address, length)),
                }
            }
            batch.length += pages.length;
        }
        batches
    }

    /// [`Self::imported`]'s buffer of the pages of one texture that took them before, which it
    /// keeps, made here the first time.
    fn kept(&self, device: &RtObj<RtDevice>) -> Option<RtObj<RtBuffer>> {
        let (tiled, _) = self.takes.first()?;
        let From::Pages(_, kept) = &tiled.from else {
            return None;
        };
        if kept.get().is_none() {
            let _ = kept.set(self.imported(device)?);
        }
        kept.get().map(RtObj::clone_ref)
    }

    /// The Shared buffer over the pages mapped side by side, their one import, which holds the
    /// mapping until rt frees it; `None`, counted, where they are not mapped or not imported.
    fn imported(&self, device: &RtObj<RtDevice>) -> Option<RtObj<RtBuffer>> {
        let mapped = (self.map)(&self.runs)?;
        let hold = mapped.hold;
        // SAFETY: `hold` keeps the pages mapped, and the buffer's deallocator holds it until rt
        // freed the import.
        let bytes = unsafe { HostRange::new(mapped.first, mapped.length) };
        crate::answer::making_as(PAGES_IMPORTS, || {
            let gone: crate::core::platform::device::NoCopyDeallocator =
                Box::new(move || drop(hold));
            super::buffer::over_host_memory(
                device,
                SEL,
                bytes,
                self.length,
                0,
                None,
                None,
                Some(gone),
            )
        })
        .ok()
    }
}

/// Whether a tiled texture of `desc`, rows `bytes_per_row` apart from `offset` in `length` bytes,
/// is one [`over_pages`] makes: 2D, of one level, slice and sample, of a format rt makes a tiled
/// texture of, the layout one Metal takes. Any other is made over its buffer, which answers it.
fn takes_pages(
    device: &rt::Device,
    desc: &TextureDesc,
    length: u64,
    (offset, bytes_per_row): (u64, u64),
) -> bool {
    /// `MTLTextureType2D`.
    const TYPE_2D: u64 = 2;
    desc.texture_type == TYPE_2D
        && desc.mipmap_level_count <= 1
        && desc.array_length <= 1
        && desc.sample_count <= 1
        && desc.depth <= 1
        && block(device, desc.pixel_format).0 != 0
        && crate::gpu::runtime_pixel_format(desc.pixel_format)
            .is_some_and(|format| super::buffer::tiled_refused_code(format).is_none())
        && bad_layout(device, desc, length, offset, bytes_per_row).is_none()
}

/// The tiled texture of `descriptor` over the guest's pages `pages`, from `offset` in them, rows
/// `bytes_per_row` apart, with no buffer over them (the module's docs): Shared, as one over a
/// Shared buffer is. `None`, nothing counted, for one [`takes_pages`] says it makes none of, while
/// a recording runs, which names a texture's buffer, and where rt makes none.
pub(super) fn over_pages(
    device: &RtObj<RtDevice>,
    by: Owner<'_, RtPlatform>,
    descriptor: &RtObj<super::descriptor::TextureFields>,
    pages: &Arc<HostPages>,
    offset: u64,
    bytes_per_row: u64,
) -> Option<RtObj<RtTexture>> {
    let desc = descriptor.desc();
    let rows = (offset, bytes_per_row);
    if crate::recorder::on() || !takes_pages(device.rt(), &desc, pages.length, rows) {
        return None;
    }
    let make =
        |d: &rt::TextureDescriptor, at: Option<u32>| device.rt_for(by).new_tiled_texture(d, at);
    let held = (0, super::texture::STORAGE_BITS);
    let diag = |_: &super::diag::Shape| super::diag::Made::new(super::diag::Call::Tiled);
    let texture = super::texture::make_over(device, SEL, &desc, held, make, diag, None)?;
    let from = From::Pages(Arc::clone(pages), OnceLock::new());
    texture.set_tiled(Tiled::from(texture.rt(), from, offset, bytes_per_row));
    Some(texture)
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
            let From::Buffer(buffer) = &t.from else {
                continue;
            };
            let d = t.texture.descriptor();
            let layout = rt::BufferLayout {
                offset: t.offset,
                bytes_per_row: t.bytes_per_row,
                bytes_per_image: 0,
            };
            let level_0 = rt::TexturePlace::default();
            let size = [d.width, d.height, 1];
            match encoder.copy_from_buffer(buffer.rt(), layout, size, &t.texture, level_0) {
                Ok(()) => taken += 1,
                Err(error) => {
                    rt_refused(SEL, &error);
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
    crate::answer::count_measure_by(TAKES_CODE, taken);
    refused
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::platform::Platform as _;
    use crate::core::platform::device::GpuDevice as _;
    use crate::rt_platform::RtPlatform;

    /// On the GPU the test holds: a tiled texture's bytes are taken once, at its first use's
    /// commit, and again after a `didModifyData`. A take rt refuses (its device is quiesced)
    /// answers the refusal, counts no take, and leaves the bytes to take at the next use.
    #[test]
    fn a_take_rt_refuses_leaves_the_bytes_to_take_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let taken = || crate::answer::counted(TAKES_CODE);
        let desc = TextureDesc {
            pixel_format: 70,
            width: 64,
            height: 4,
            usage: 0x1,
            ..TextureDesc::default()
        };
        let texture = device.new_texture(&platform.texture_descriptor(&desc));
        let texture = texture.expect("a texture");
        let bytes = device.new_buffer_of_length(1024, 0);
        let bytes = bytes.expect("a buffer");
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
