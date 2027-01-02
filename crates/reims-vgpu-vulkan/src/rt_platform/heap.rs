//! The rt platform's heaps ([`RtHeap`]): each a range of a block, made by the device's
//! `newHeapWithDescriptor:` ([`of_desc`]) and over the host's memory ([`over_host_memory`]), and
//! the buffers and textures placed in them.
//!
//! **Its block.** A heap pinned at a GPU address (`setPinnedGPUAddress:`) inside the block the
//! device knows ([`KnownBlocks`](super::KnownBlocks)) of its storage mode that its descriptor names
//! (core's `HeapDesc::pin_block`, a block the guest's process that made it holds) is that range of
//! the block, at the pinned address, a Private one's bytes zeroed as it is made
//! (`super::known_range`): the block's last owner left its bytes there, another process's perhaps,
//! and Metal's new heaps read zero (measured on an M3 Max). One over the host's memory is a range of
//! a known block only where the memory is the block's own mapping there, a pin's address alone
//! naming no block (`super::buffer`'s docs, "A pinned address"). Any other heap of the device's
//! takes a block of its own (rt's `take_block`), its bytes zeroed too (a Shared one's counted by
//! the byte, [`buffer::ZEROED_BYTES_CODE`]): rt says nothing of a block's bytes as it is taken. Any
//! other heap over the host's memory is a range of rt's import of its pages
//! (`super::buffer::import_pages`, counted as the no-copy buffers' imports are), its bytes as they
//! are; of option bit 24 (read-only), of a copy of them whose GPU writes are dropped
//! (`super::buffer`'s docs, "Read-only memory"). A pin neither keeps is counted
//! (`rt-gpu-address-unpinned`, `super::buffer`'s docs): the heap lies at rt's address. The heap's
//! size is the descriptor's rounded up to 16 KiB, as Metal's is; the heap holds its block.
//!
//! **Its deallocator.** A heap over the host's memory runs the deallocator its creator gave once
//! nothing reads or writes the bytes: as the heap goes where it lies in a known block, whose
//! mapping they are, and otherwise from rt's release of the import, once rt freed it, which may
//! be well after the heap went (a command buffer or a resource that used it holds the import
//! until it retires or goes). So what the deallocator holds keeps the bytes mapped for as long
//! as rt's import of them lives, as `import_host_memory`'s contract asks.
//!
//! **What is placed in it.** A buffer is the heap's range at its offset (rt's `new_heap_buffer`,
//! its bytes as they are, as Metal's heap buffers are); a texture is rt's image bound there (rt's
//! `new_heap_texture`: in a Private heap, and in a Shared heap where the device's image takes the
//! heap's Shared memory type, as Metal on an M3 Max places it; where the image takes no such type,
//! a Shared heap's texture is rt's refusal, `Gap::HeapTexture`, counted). A texture buffer
//! (`MTLTextureTypeTextureBuffer`), which rt makes only over a buffer, is rt's texture over a
//! buffer of the heap's range at its offset, of the bytes
//! `heapTextureSizeAndAlignWithDescriptor:` answers for it (the device's `texel_row`), in a heap
//! of either mode: its texels are the heap's bytes there, as a texture buffer's are its buffer's.
//! Each takes the heap's storage, CPU cache and hazard tracking modes and answers them.
//! A texture of `Memoryless` storage takes
//! none of its heap: rt makes it an image of its own, in no heap's memory and in the heap's use
//! (rt's `new_heap_texture`), at any offset, past the heap's end too, in a heap of either mode, as
//! Metal on an M3 Max makes one (metal2vulkan's probe `memoryless_load_heap.m`); it answers its
//! own storage mode and the heap's CPU cache and hazard tracking modes.
//!
//! **Hazards.** In rt's compute encoders' hazard sets two of a heap's buffers and textures conflict
//! where the bytes they are placed at meet, taken out to whole 256 bytes, so within a command
//! buffer a write through one orders every later use of another over its bytes. Metal tracks a
//! heap's resources as one ("tracking is done at the granularity of the heap", `MTLHeap.h`): two
//! that share no byte see no difference.
//!
//! **Answers.** A heap's resource options are the asked ones without bits 20 and 24 (bit 24 counted
//! as `rt-no-copy-read-only` where the GPU's writes reach the heap's bytes: in a block of its own,
//! or pinned in a known block that drops no writes), a heap's default hazard tracking resolved to
//! untracked, as Metal's heaps answer it; its GPU address is its first byte's in the block.
//!
//! **Refusals.** What Metal refuses is nil, counted as Metal's refusal (`rt-refused-metal`): a
//! size of 0, an option value Metal has none of, a Managed or Memoryless heap, a heap over the
//! host's memory that is not Shared or that its bytes do not cover, a heap type Metal has none of;
//! a buffer or texture in an automatic heap, of a mode other than its heap's or past the heap's
//! end (a `Memoryless` texture neither: above), and a buffer at an offset off 256 bytes. What rt
//! refuses is nil, counted under rt's kind; a buffer of no bytes, which Metal places, is rt's
//! refusal. A texture Metal places that rt refuses on its place in the heap's block (a heap pinned
//! at an offset of its block off the image's alignment, which rt binds the image at) is counted
//! apart from Metal's refusals (`rt-refused-heap-texture-place`,
//! [`super::unbuilt::HEAP_TEXTURE_PLACE`]). A sparse heap is unbuilt ([`Unbuilt::Heap`]).
//!
//! **Where a heap texture lies.** The guest pins its Private heaps at a multiple of 256 KiB from
//! their block's first byte (`kHeapAddressAlign`, `guest/bundle/src/RgfxSerializer.hpp`), and rt
//! starts its 16 MiB blocks at a multiple of 2 MiB in their allocation, so a texture Metal places
//! there lies at the image's alignment wherever the image asks at most 256 KiB. A heap of its own
//! starts at a multiple of its length rounded up to a power of two (64 KiB at least, 2 MiB at
//! most), and no texture is aligned past the start of a heap of its own that holds it. The largest
//! alignment rt answers for a heap texture (`heapTextureSizeAndAlignWithDescriptor:`), over each
//! of the SDK's pixel formats and four usages, every texture type rt makes, 1, 2, 4 and 8 samples
//! and one level or every level (measured on 2026-11-20 at rt `d83fb05`): 256 KiB on an RX 7900
//! XTX (RADV, Mesa 26.2.6; a 4-sample texture) and on an RX 550 (RADV, Mesa 26.2.6; a 256³ 3D
//! texture); 64 KiB on a Radeon 780M (RADV, Mesa 26.2.6) and on an Iris Xe (ANV, Mesa 26.2.6; a
//! 2-sample texture); 16 KiB on an M3 Max (KosmicKrisp, Mesa 26.3.1); 1 KiB on an RTX 2080 and an
//! RTX 3090 (NVIDIA 620.70.06).
//! `a_heap_pinned_in_a_block_places_textures_at_the_guest_s_alignment_on_vulkan` measures it on
//! the GPU it holds, and fails where the GPU asks more than 256 KiB.

use std::sync::Arc;

use metal2vulkan_runtime as rt;

use crate::core::num::ToUsize as _;
use crate::core::platform::Handle as _;
use crate::core::platform::device::{NoCopyDeallocator, Owner};
use crate::core::platform::host_range::HostRange;
use crate::core::platform::made_again::ImportCapture;
use crate::core::platform::resource::Heap;
use crate::core::platform::values::{HeapDesc, NilCause, PagesAccess};
use crate::core::sync::Mutex;
use crate::recorder::recorded;

use super::buffer::{
    self, BIT_20, BlockHolds, FIELDS, Naming, READ_ONLY, RtBuffer, known_at, take, unpinned,
};
use super::device::RtDevice;
use super::diag::{self, Call, Made};
use super::known_range::Bytes;
use super::texture::{self, RtTexture, refused_metal};
use super::unbuilt::{Unbuilt, refuse, rt_refused, rt_refused_nil};
use super::{RtObj, RtPlatform, TextureFields};

/// Metal's heap page: a heap's size is its descriptor's rounded up to it.
const HEAP_PAGE: u64 = 16 * 1024;

/// The offset a heap's buffer is placed at is a multiple of it, or Metal answers nil; a texture
/// buffer's alignment in a heap is at least it (`super::device`'s `heap_texture_size_and_align`).
pub(super) const PLACEMENT_ALIGNMENT: u64 = 256;

/// `MTLHeapTypeAutomatic`.
const AUTOMATIC: i64 = 0;

/// `MTLHeapTypePlacement`.
const PLACEMENT: i64 = 1;

/// `MTLHeapTypeSparse`.
const SPARSE: i64 = 2;

/// `MTLHazardTrackingModeUntracked`, in the resource options' bits 8 and 9.
const UNTRACKED: u64 = 0x100;

/// The CPU cache and storage modes, which a heap's resources share with it: bits 0 to 7.
const MODES: u64 = 0xff;

/// `MTLStorageModeMemoryless`, in the resource options' storage mode bits
/// ([`texture::STORAGE_BITS`]).
const MEMORYLESS: u64 = 0x30;

/// `id<MTLHeap>` on metal2vulkan-runtime: its range of a block and what the platform answers of it.
pub struct RtHeap {
    /// The block it is a range of, held.
    block: rt::Block,
    /// The GPU address of the block's first byte, which rt states for every block a heap lies in
    /// (a taken or imported one), read once at the make.
    block_address: u64,
    /// Its first byte in the block.
    offset: u64,
    /// Its size: the descriptor's, rounded up to [`HEAP_PAGE`].
    size: u64,
    /// Whether it is a placement heap (an automatic one places nothing at an offset).
    placement: bool,
    /// The resource options it answers (the module's docs).
    options: u64,
    /// The device that made it.
    device: RtObj<RtDevice>,
    /// The copy of host pages it lies over (`super::copied`), which a command buffer that uses it,
    /// or a resource of it, syncs; `None` for any other.
    copied: Option<Arc<super::copied::Copied>>,
    /// The deallocator of a heap over the host's memory that lies in a known block, which runs
    /// as the heap goes; `None` for any other (one over rt's import of the pages runs it from the
    /// import's release: the module's docs, "Its deallocator"). Behind a lock, as the heap is
    /// shared between threads and the deallocator is only `Send`.
    deallocator: Mutex<Option<NoCopyDeallocator>>,
    /// The guest's object id for it, which its release's entry in the device's history names
    /// (`super::fault`).
    named: super::fault::Named,
}

impl Drop for RtHeap {
    /// Counts its release where a completed handler's run is timed (`super::handler_times`),
    /// records its range's release in its device's history where a table named it
    /// (`super::fault`), then runs its deallocator.
    fn drop(&mut self) {
        super::handler_times::released("heap", || self.size);
        let id = self.named.id();
        if id != 0 {
            let kind = self.named.kind(super::fault::ObjectKind::Heap);
            let storage = (self.options >> 4) & 0xf;
            let gpu_address = self.block_address + self.offset;
            let releases = self.device.releases();
            releases.push(kind, id, storage, (gpu_address, self.size));
        }
        if let Some(deallocator) = self.deallocator.get_mut().take() {
            deallocator();
        }
    }
}

impl RtHeap {
    /// The copy of host pages it lies over, where it lies over one (`super::copied`).
    pub(super) fn copied(&self) -> Option<&Arc<super::copied::Copied>> {
        self.copied.as_ref()
    }

    /// The number of the block it is a range of, which `useHeap:` keeps.
    pub fn block_id(&self) -> rt::BlockId {
        self.block.id
    }

    /// Its size in bytes.
    pub(super) fn size(&self) -> u64 {
        self.size
    }

    /// The guest's object id for it (`super::fault`).
    pub(super) fn named(&self) -> &super::fault::Named {
        &self.named
    }
}

/// What a heap's descriptor makes of it: its storage mode's block class, its size, whether it is
/// a placement heap, the options it answers and whether option bit 24 is set.
type Shape = (rt::MemoryClass, u64, bool, u64, bool);

/// The shape of a heap of `desc` and the descriptor's options `held` (the module's docs); `Err`
/// where Metal refuses it, saying what, and `Ok(None)` for a sparse heap, which is unbuilt.
fn shape(desc: &HeapDesc, held: u64) -> Result<Option<Shape>, String> {
    if held & !(FIELDS | BIT_20 | READ_ONLY) != 0 {
        return Err(format!("resource options {held:#x}"));
    }
    let (cache, hazard) = (held & 0xf, (held >> 8) & 0x3);
    if cache > 1 {
        return Err(format!("CPU cache mode {cache}"));
    }
    if hazard > 2 {
        return Err(format!("hazard tracking mode {hazard}"));
    }
    let class = match (held >> 4) & 0xf {
        0 => rt::MemoryClass::Shared,
        2 => rt::MemoryClass::Private,
        mode => return Err(format!("storage mode {mode} of a heap")),
    };
    let placement = match desc.heap_type {
        AUTOMATIC => false,
        PLACEMENT => true,
        SPARSE => return Ok(None),
        other => return Err(format!("heap type {other}")),
    };
    let size = desc.size.checked_next_multiple_of(HEAP_PAGE).unwrap_or(0);
    if size == 0 {
        return Err(format!("a heap of {} bytes", desc.size));
    }
    let answered = match hazard {
        0 => (held & !(BIT_20 | READ_ONLY)) | UNTRACKED,
        _ => held & !(BIT_20 | READ_ONLY),
    };
    Ok(Some((
        class,
        size,
        placement,
        answered,
        held & READ_ONLY != 0,
    )))
}

/// `newHeapWithDescriptor:` of `desc` on `device`, its descriptor's options `held`: at the pin
/// where it lies in the known block of its storage mode the descriptor names (`pin_block`), else
/// in a block of its own, a Private one's bytes zeroed in either (the module's docs). Nil where
/// Metal or rt refuses it, or a sparse heap, counted, with what it was for.
pub fn of_desc(
    device: &RtObj<RtDevice>,
    desc: &HeapDesc,
    held: u64,
) -> Result<RtObj<RtHeap>, NilCause> {
    const SEL: &str = "newHeapWithDescriptor:";
    let (class, size, placement, options, read_only) = match shape(desc, held) {
        Ok(Some(shape)) => shape,
        Ok(None) => {
            refuse(Unbuilt::Heap, SEL);
            return Err(NilCause::Other);
        }
        Err(why) => return refused_metal(SEL, &why).ok_or(NilCause::Other),
    };
    let pin = desc.pinned_gpu_address;
    let at = |pin| known_at(device, pin, size, class, Naming::Block(desc.pin_block?));
    let known = pin.and_then(|pin| at(pin).map(|known| (known, pin)));
    let (block, offset, block_address) = match known {
        Some((range, pin)) => {
            let (block, offset) = match class {
                rt::MemoryClass::Private => range.zeroed(device, SEL)?,
                rt::MemoryClass::Shared => range.kept(Bytes::OfNoGuest),
            };
            (block, offset, pin - offset)
        }
        None => {
            if let Some(pin) = pin {
                unpinned(SEL, pin);
            }
            let block = zeroed(device, SEL, class, size)?;
            let address = address_of(&block, SEL).ok_or(NilCause::Other)?;
            (block, 0, address)
        }
    };
    if read_only && !super::copied::drops(block.id) {
        buffer::read_only(SEL);
    }
    let placed = (block, block_address, offset);
    Ok(heap(device, placed, size, placement, options, None))
}

/// A block of `class` of the `size` bytes of a heap of its own, for `sel`, zeroed: a Shared one
/// through its mapping, counted by the byte, a Private one by rt's GPU fill. What the nil was for
/// where rt refuses it, counted.
fn zeroed(
    device: &RtObj<RtDevice>,
    sel: &'static str,
    class: rt::MemoryClass,
    size: u64,
) -> Result<rt::Block, NilCause> {
    let block = take(device, sel, class, size, BlockHolds::Anything)?;
    match block.contents {
        Some(at) => {
            // SAFETY: the block is this call's alone, mapped for its life, and its `len`, the size
            // rounded up, holds the `size` bytes.
            unsafe { at.as_ptr().write_bytes(0, size.to_usize()) };
            crate::answer::count_measure_by(buffer::ZEROED_BYTES_CODE, size);
        }
        None => {
            if let Err(error) = device.rt().zero_block_range(block.id, 0, size) {
                return Err(rt_refused_nil(sel, &error));
            }
        }
    }
    Ok(block)
}

/// A heap over the host's memory of `desc` on `device` (core's `new_heap_over_host_memory`), its
/// descriptor's options `held`: Shared, over `bytes`, at the pin where they are a known block's
/// mapping there, else over rt's import of their pages (the module's docs), `deallocator` run
/// once nothing reads or writes them ("Its deallocator"). Nil where Metal or rt refuses it,
/// counted, with what it was for (memory where rt refused the import of the pages), `deallocator`
/// then dropped unrun.
pub fn over_host_memory(
    device: &RtObj<RtDevice>,
    bytes: HostRange<'_>,
    desc: &HeapDesc,
    held: u64,
    deallocator: Option<NoCopyDeallocator>,
) -> Result<RtObj<RtHeap>, NilCause> {
    const SEL: &str = "newHeapWithDescriptor:";
    /// Metal's refusal, of no memory.
    fn other(why: &dyn std::fmt::Display) -> Result<RtObj<RtHeap>, NilCause> {
        refused_metal(SEL, why).ok_or(NilCause::Other)
    }
    let (class, size, placement, options, read_only) = match shape(desc, held) {
        Ok(Some(shape)) => shape,
        Ok(None) => return other(&"a sparse heap over the host's memory"),
        Err(why) => return other(&why),
    };
    if class != rt::MemoryClass::Shared {
        return other(&"a Private heap over the host's memory");
    }
    if bytes.len() < size {
        return other(&format!("{} bytes for a heap of {size}", bytes.len()));
    }
    let first = bytes.ptr();
    let pin = desc.pinned_gpu_address;
    let at = |pin| known_at(device, pin, size, class, Naming::Bytes(first));
    let known = pin.and_then(|pin| at(pin).map(|known| (known, pin)));
    let (block, offset, block_address, deallocator) = match known {
        Some((range, pin)) => {
            let (block, offset) = range.kept(Bytes::TheObjects);
            (block, offset, pin - offset, deallocator)
        }
        None => {
            if let Some(pin) = pin {
                unpinned(SEL, pin);
            }
            let access = match read_only {
                true => PagesAccess::ReadOnly,
                false => PagesAccess::Writable,
            };
            // rt's release of the import runs the deallocator, once rt freed it.
            let then = move || {
                if let Some(deallocator) = deallocator {
                    deallocator();
                }
            };
            let imported = buffer::import_pages(device, SEL, first, size, access, then);
            let (block, offset) = imported.ok_or(NilCause::Memory)?;
            let address = address_of(&block, SEL).ok_or(NilCause::Other)?;
            (block, offset, address, None)
        }
    };
    // A copy just made is the heap's to hold from here (`super::copied::Fresh`).
    let _fresh = super::copied::Fresh(block.id);
    if read_only && !super::copied::drops(block.id) {
        buffer::read_only(SEL);
    }
    let placed = (block, block_address, offset);
    Ok(heap(device, placed, size, placement, options, deallocator))
}

/// The GPU address of the first byte of `block`, which rt took or imported for a heap of `sel`
/// (`BlockInfo::gpu_address`); `None` where rt states none, logged ([`buffer::unaddressed`]),
/// the heap then nil. A block that the device knows is known at its address, which a heap pinned
/// in it reads from its pin instead.
fn address_of(block: &rt::Block, sel: &'static str) -> Option<u64> {
    let address = block.gpu_address;
    if address.is_none() {
        buffer::unaddressed(sel, block.id);
    }
    address
}

/// The heap's handle: `size` bytes at `offset` in `block`, whose first byte's GPU address is
/// `block_address`, answering `options`, running `deallocator` as it goes where given.
fn heap(
    device: &RtObj<RtDevice>,
    (block, block_address, offset): (rt::Block, u64, u64),
    size: u64,
    placement: bool,
    options: u64,
    deallocator: Option<NoCopyDeallocator>,
) -> RtObj<RtHeap> {
    RtObj::new(RtHeap {
        named: super::fault::Named::default(),
        block_address,
        offset,
        size,
        placement,
        options,
        device: device.clone_ref(),
        copied: super::copied::of(block.id),
        block,
        deallocator: Mutex::new(deallocator),
    })
}

impl RtObj<RtHeap> {
    /// Its range of its block, which rt's heap resources are placed in and tracked by.
    fn range(&self) -> rt::HeapRange {
        rt::HeapRange {
            block: self.block.id,
            offset: self.offset,
            len: self.size,
        }
    }

    /// Why Metal answers nil for a resource of `length` bytes (`None`: unknown, a texture's) at
    /// `offset` in the heap, whose own options are `asked`; `None` where it places one there. A
    /// texture of `Memoryless` storage, which takes none of the heap, is placed at any offset of a
    /// placement heap of either mode (the module's docs).
    fn misplaced(&self, asked: Option<u64>, offset: u64, length: Option<u64>) -> Option<String> {
        if !self.placement {
            return Some("a resource placed in an automatic heap".to_owned());
        }
        if length.is_none() && asked.is_some_and(memoryless) {
            return None;
        }
        if asked.is_some_and(|asked| (asked ^ self.options) & MODES != 0) {
            return Some("a resource of a mode other than its heap's".to_owned());
        }
        let past = match length {
            Some(length) => (offset.checked_add(length)).is_none_or(|end| end > self.size),
            None => offset >= self.size,
        };
        let bytes = length.map_or("a texture".to_owned(), |length| format!("{length} bytes"));
        past.then(|| format!("{bytes} at {offset:#x} of a heap of {}", self.size))
    }

    /// A texture buffer (`MTLTextureTypeTextureBuffer`) of `descriptor` at `offset` in the heap,
    /// which rt makes only over a buffer: rt's texture over a buffer of the heap's bytes at
    /// `offset` (rt's `new_heap_buffer`), of the texture's bytes, as the device's texture buffer
    /// is composed ([`texture::make_texture_buffer_in`]). Its texels are the heap's bytes there,
    /// tracked as the heap, and it answers the heap's modes. Nil where Metal or rt refuses it (its
    /// bytes past the heap's end, Metal's; rt's refusal of its format, its buffer or the texture,
    /// as an offset off rt's texture-buffer alignment), counted.
    fn new_texture_buffer(
        &self,
        by: Owner<'_, RtPlatform>,
        descriptor: &RtObj<TextureFields>,
        offset: u64,
    ) -> Option<RtObj<RtTexture>> {
        const SEL: &str = "newTextureWithDescriptor:offset:";
        let asked = descriptor.desc().resource_options;
        let place = |length| {
            if let Some(why) = self.misplaced(asked, offset, Some(length)) {
                return refused_metal(SEL, &why);
            }
            match (self.device.rt()).new_heap_buffer(self.range(), offset, length) {
                Ok(made) => {
                    let copied = self.copied.clone();
                    Some(buffer::buffer_of(
                        &self.device,
                        made,
                        self.options,
                        copied,
                        None,
                    ))
                }
                Err(error) => {
                    rt_refused(SEL, &error);
                    None
                }
            }
        };
        let call = (Call::InHeap, FIELDS);
        texture::make_texture_buffer_in(&self.device, by, SEL, descriptor, call, place)
    }
}

/// Whether the resource options `options` are of `Memoryless` storage.
fn memoryless(options: u64) -> bool {
    options & texture::STORAGE_BITS == MEMORYLESS
}

impl Heap<RtPlatform> for RtObj<RtHeap> {
    /// Its first byte's: Vulkan's device address in its block.
    fn gpu_address(&self) -> u64 {
        self.block_address + self.offset
    }

    /// Its import's, or its copy's block's, as a buffer's (`super::buffer`'s docs, "An address
    /// taken again").
    fn import_capture(&self) -> Option<ImportCapture> {
        match &self.copied {
            Some(copied) => copied.block().and_then(super::again::capture_of),
            None => (self.device.known_blocks()).import_again(self.block.id),
        }
    }

    /// rt's buffer of the heap's range at `offset`, its bytes as they are, tracked as the heap and
    /// answering the heap's options (the module's docs). Nil where Metal or rt refuses it, counted.
    fn new_buffer_of_length(
        &self,
        length: u64,
        options: u64,
        offset: u64,
    ) -> Option<RtObj<RtBuffer>> {
        recorded!(
            (
                "newBufferWithLength:options:offset:",
                self,
                length,
                options,
                offset
            ),
            || -> Option<RtObj<RtBuffer>> {
                const SEL: &str = "newBufferWithLength:options:offset:";
                if options & !(FIELDS | BIT_20 | READ_ONLY) != 0 {
                    return refused_metal(SEL, &format!("resource options {options:#x}"));
                }
                let misplaced = match offset.is_multiple_of(PLACEMENT_ALIGNMENT) {
                    true => self.misplaced(Some(options), offset, Some(length)),
                    false => Some(format!("offset {offset:#x}")),
                };
                if let Some(why) = misplaced {
                    return refused_metal(SEL, &why);
                }
                if length > rt::MAX_BUFFER_LENGTH {
                    return refused_metal(SEL, &format!("a buffer of {length} bytes"));
                }
                let made = match (self.device.rt()).new_heap_buffer(self.range(), offset, length) {
                    Ok(made) => made,
                    Err(error) => {
                        rt_refused(SEL, &error);
                        return None;
                    }
                };
                let copied = self.copied.clone();
                let buffer = buffer::buffer_of(&self.device, made, self.options, copied, None);
                Some(buffer)
            }
        )
    }

    /// rt's texture of `descriptor` bound at `offset` in the heap (rt's `new_heap_texture`), at an
    /// index as `newTextureWithDescriptor:`'s, answering the heap's modes (the module's docs); a
    /// `Memoryless` one rt's image of its own, at any offset, answering its own storage mode and
    /// the heap's other modes; a texture buffer rt's over the heap's bytes at `offset`
    /// ([`RtObj::new_texture_buffer`]). Nil where Metal or rt refuses it (a Shared heap's where
    /// the device's image takes no Shared type, an offset off the image's alignment or past the
    /// heap), counted.
    fn new_texture_for(
        &self,
        by: Owner<'_, RtPlatform>,
        descriptor: &RtObj<TextureFields>,
        offset: u64,
    ) -> Option<RtObj<RtTexture>> {
        recorded!(
            ("newTextureWithDescriptor:offset:", self, descriptor, offset),
            || -> Option<RtObj<RtTexture>> {
                const SEL: &str = "newTextureWithDescriptor:offset:";
                let desc = descriptor.desc();
                if let Some(why) = self.misplaced(desc.resource_options, offset, None) {
                    return refused_metal(SEL, &why);
                }
                if desc.texture_type == texture::TYPE_TEXTURE_BUFFER {
                    return self.new_texture_buffer(by, descriptor, offset);
                }
                let range = self.range();
                let over = |d: &rt::TextureDescriptor, index: Option<u32>| {
                    (self.device.rt_for(by)).new_heap_texture(d, index, range, offset)
                };
                // A memoryless texture keeps its own storage mode, and reaches none of the heap's
                // bytes, so no copy of host pages the heap lies over is synced for it.
                let (held, copied) = match desc.resource_options.is_some_and(memoryless) {
                    true => ((self.options, FIELDS & !texture::STORAGE_BITS), None),
                    false => ((self.options, FIELDS), self.copied.as_ref()),
                };
                let made = |_: &diag::Shape| Made::new(Call::InHeap);
                texture::make_over(&self.device, SEL, &desc, held, over, made, copied)
            }
        )
    }

    /// The asked ones without bits 20 and 24, a default hazard tracking resolved to untracked.
    fn resource_options(&self) -> u64 {
        self.options
    }

    /// Bits 4 to 7 of its resource options.
    fn storage_mode(&self) -> u64 {
        (self.options >> 4) & 0xf
    }
}

#[cfg(test)]
mod tests {
    use std::alloc::Layout;
    use std::ops::Range;

    use super::*;
    use crate::answer::counted;
    use crate::core::host::HostPtr;
    use crate::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::resource::{Buffer as _, GpuResource as _, Texture as _};
    use crate::core::platform::types::{MtlOrigin, MtlSize, NsRange};
    use crate::core::platform::values::{BufferDesc, OptionSet, TextureDesc};
    use crate::core::platform::{Encoded, Platform};
    use crate::core::testkit::DeallocatorWatch;
    use crate::rt_platform::RtRefusal;
    use crate::rt_platform::buffer::{IMPORTS_CODE, UNPINNED_CODE};
    use crate::rt_platform::unbuilt::HEAP_TEXTURE_PLACE;

    fn desc(size: u64, heap_type: i64) -> HeapDesc {
        HeapDesc {
            size,
            heap_type,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
        }
    }

    /// A placement heap of `size` bytes and `options`, pinned at `pin` where given.
    fn placement(size: u64, options: u64, pin: Option<u64>) -> HeapDesc {
        HeapDesc {
            options: vec![OptionSet::ResourceOptions(options)],
            pinned_gpu_address: pin,
            pin_block: None,
            ..desc(size, PLACEMENT)
        }
    }

    /// A heap over host memory Metal or rt refuses on the GPU the test holds drops its deallocator
    /// unrun before the make returns, on the caller's thread ([`over_host_memory`]): a Private
    /// one, and one over fewer bytes than its size.
    #[test]
    fn a_refused_heap_over_host_memory_drops_its_deallocator_unrun_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let memory = vec![0_u8; 0x4000];
        let bytes = HostRange::of_slice(&memory);
        for (what, desc) in [
            ("Private", placement(0x4000, 0x20, None)),
            ("fewer bytes", placement(0x8000, 0, None)),
        ] {
            let watch = DeallocatorWatch::new();
            let made = device.new_heap_over_host_memory(bytes, &desc, Some(watch.deallocator()));
            assert!(made.heap.is_none(), "{what}");
            assert!(watch.dropped_unrun_here(), "{what}");
        }
    }

    /// Heaps on the GPU the test holds: a Private one of its own, its buffers at their offsets
    /// answering its options and `NonVolatile`, Metal's refusals of a placement nil and counted, a
    /// texture placed in it; a Shared heap's texture placed, answering the heap's modes, where the
    /// device's image takes the Shared type, and rt's refusal, counted, where it takes none; a heap
    /// pinned in the known block its descriptor names at the pin, and one pinned there naming no
    /// block, or of another class, at rt's address, counted; a heap over the host's memory over
    /// rt's import of it, its buffers' bytes the host's, and one over a known block's mapping at
    /// the pin with no import.
    #[test]
    fn heaps_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        crate::pointer_import::check(&device);
        let heap = |desc: &HeapDesc| device.new_heap(desc).heap;
        let size = 0x40000;

        let private = heap(&placement(size, 0x20, None)).expect("a Private heap");
        assert_eq!(
            (private.resource_options(), private.storage_mode()),
            (0x120, 2)
        );
        assert_ne!(private.gpu_address(), 0);
        let place = |length, options, offset| private.new_buffer_of_length(length, options, offset);
        let buffer = place(1000, 0x220, 0x100).expect("a buffer in the heap");
        assert_eq!(buffer.gpu_address(), private.gpu_address() + 0x100);
        assert_eq!((buffer.resource_options(), buffer.length()), (0x120, 1000));
        let metal = RtRefusal::Refused.code();
        let before = counted(metal);
        assert!(place(64, 0x20, 100).is_none());
        assert!(place(512, 0x20, size - 256).is_none());
        assert!(place(64, 0, 0).is_none());
        assert_eq!(counted(metal), before + 3);
        assert!(place(256, 0x20, size - 256).is_some());
        let texture = TextureDesc {
            width: 64,
            height: 64,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        };
        let texture = platform.texture_descriptor(&texture);
        let placed = private.new_texture(&texture, 0);
        let placed = placed.expect("a texture in the heap");
        assert_eq!((placed.width(), placed.resource_options()), (64, 0x120));

        let shared = heap(&placement(size, 0, None)).expect("a Shared heap");
        assert_eq!(shared.resource_options(), 0x100);
        let gap = RtRefusal::Gap.code();
        let gaps = counted(gap);
        let texture = TextureDesc {
            resource_options: Some(0),
            ..TextureDesc::default()
        };
        let texture = platform.texture_descriptor(&texture);
        match shared.new_texture(&texture, 0) {
            Some(placed) => {
                assert_eq!(placed.resource_options(), 0x100);
                assert_eq!(counted(gap), gaps);
            }
            None => assert_eq!(counted(gap), gaps + 1),
        }

        // Pinned heaps.
        let block = (device.rt()).take_block(rt::MemoryClass::Shared, size);
        let block = block.expect("a Shared block");
        let block_at = device.known_blocks().know(block.clone());
        let block_at = block_at.expect("a taken block's address");
        let unpinned = counted(UNPINNED_CODE);
        let pin = block_at + 0x4000;
        let named = |options, block| HeapDesc {
            pin_block: block,
            ..placement(0x4000, options, Some(pin))
        };
        let id = Some(block.id.get());
        let known = heap(&named(0, id)).expect("a heap in the block");
        assert_eq!(known.gpu_address(), pin);
        let unnamed = heap(&named(0, None)).expect("a heap naming no block");
        assert_ne!(unnamed.gpu_address(), pin);
        let other = heap(&named(0x20, id)).expect("a Private heap");
        assert_ne!(other.gpu_address(), pin);
        assert_eq!(counted(UNPINNED_CODE), unpinned + 2);

        // Over the host's memory: memory of its own, then the known block's mapping.
        let layout = Layout::from_size_align(0x10000, 0x10000).expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let imports = counted(IMPORTS_CODE);
        // SAFETY: the memory is never freed, so it stays allocated for the rest of the process,
        // as a heap over it with no deallocator asks.
        let bytes = unsafe { HostRange::new(HostPtr::from_ptr(memory), 0x10000) };
        let made = device.new_heap_over_host_memory(bytes, &placement(0x10000, 0, None), None);
        let over = made.heap.expect("a heap over the host's memory");
        assert_eq!(counted(IMPORTS_CODE), imports + 1);
        let buffer = over.new_buffer_of_length(64, 0, 0x200);
        let buffer = buffer.expect("a buffer in it");
        assert_eq!(
            buffer.contents(),
            HostPtr::from_ptr(memory.wrapping_add(0x200))
        );
        let mapping = block.contents.expect("a Shared block's mapping").as_ptr();
        let first = HostPtr::from_ptr(mapping.wrapping_add(0x8000));
        // SAFETY: the block's mapping lives while the test holds the block.
        let bytes = unsafe { HostRange::new(first, 0x4000) };
        let pin = block_at + 0x8000;
        let made = device.new_heap_over_host_memory(bytes, &placement(0x4000, 0, Some(pin)), None);
        let over_block = made.heap.expect("a heap over the block");
        assert_eq!(over_block.gpu_address(), pin);
        assert_eq!(counted(IMPORTS_CODE), imports + 1);
        let buffer = over_block.new_buffer_of_length(64, 0, 0x100);
        assert_eq!(
            buffer.map(|b| b.contents()),
            Some(first.wrapping_add(0x100))
        );
        assert!(device.known_blocks().forget(block.id).is_some());
        // The memory is left allocated: rt's import of it goes with the device, at the process's
        // end.
    }

    /// On the GPU the test holds: a texture buffer (`MTLTextureTypeTextureBuffer`) of a heap,
    /// which rt makes only over a buffer, is `heapTextureSizeAndAlignWithDescriptor:`'s row of
    /// texels rounded up to rt's texture-buffer alignment, at a heap buffer's alignment, and is
    /// made at its offset as rt's texture over a buffer of the heap's bytes there
    /// ([`texture::make_texture_buffer_in`]). In a Private heap and a Shared one it answers the
    /// heap's modes and lies over that row whole; in the Shared one the texels a write puts in it
    /// are the bytes a buffer of the heap at its offset reads. None is rt's own refusal
    /// (`rt-refused-ours`), and one placed past the heap's end is Metal's refusal, counted.
    #[test]
    fn a_heap_s_texture_buffer_lies_over_the_heap_s_bytes_on_vulkan() {
        use crate::core::platform::types::{MtlRegion, SizeAndAlign};
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let rgba8 = rt::PixelFormat::RGBA8Unorm;
        let alignment = (device.rt().minimum_texture_buffer_alignment(rgba8))
            .expect("rt makes RGBA8 texture buffers");
        let row = 4004_u64.next_multiple_of(alignment);
        let (ours, metal) = (RtRefusal::Ours.code(), RtRefusal::Refused.code());
        let (ours_before, metal_before) = (counted(ours), counted(metal));
        let (size, offset) = (0x40000, 0x1000);
        for options in [0x20, 0] {
            let descriptor = platform.texture_descriptor(&TextureDesc {
                texture_type: texture::TYPE_TEXTURE_BUFFER,
                pixel_format: 70,
                width: 1001,
                usage: 0x1,
                resource_options: Some(options),
                ..TextureDesc::default()
            });
            let sized = device.heap_texture_size_and_align(&descriptor);
            let answer = SizeAndAlign {
                size: row,
                align: PLACEMENT_ALIGNMENT,
            };
            assert_eq!(sized, Ok(answer), "{options:#x}");
            let heap = device.new_heap(&placement(size, options, None));
            let heap = heap.heap.expect("a heap");
            let texture = heap.new_texture(&descriptor, offset);
            let texture = texture.expect("a texture buffer in the heap");
            let answers = (
                texture.texture_type(),
                texture.width(),
                texture.resource_options(),
            );
            let asked = (texture::TYPE_TEXTURE_BUFFER, 1001, heap.resource_options());
            assert_eq!(answers, asked, "{options:#x}");
            let (over, bytes) = texture.over().expect("the bytes it lies over");
            let over = over.upgrade().expect("the buffer it lies over");
            assert_eq!((over.byte_length(), bytes.clone()), (row, 0..row));
            let past = heap.new_texture(&descriptor, size - PLACEMENT_ALIGNMENT);
            assert!(past.is_none(), "{options:#x}");
            if options != 0 {
                continue;
            }
            let texels: Vec<u8> = (0..4004_u32).map(|i| (i % 251) as u8).collect();
            let region = MtlRegion::new(MtlOrigin::new(0, 0, 0), MtlSize::new(1001, 1, 1));
            let written =
                texture.replace_region(region, 0, 0, HostRange::of_slice(&texels), 4004, 0);
            assert_eq!(written, crate::core::platform::Encoded::RECORDED);
            let buffer = heap.new_buffer_of_length(row, 0, offset);
            let buffer = buffer.expect("a buffer at its offset");
            // SAFETY: the buffer's contents are its `row` bytes of the heap's Shared block, mapped
            // while the buffer lives.
            let read =
                unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), 4004) };
            assert_eq!(read, &texels[..]);
        }
        assert_eq!(counted(ours), ours_before);
        assert_eq!(counted(metal), metal_before + 2);
    }

    /// How far from its Private block's first byte the guest pins a Private heap, a multiple of
    /// it (`kHeapAddressAlign`, `guest/bundle/src/RgfxSerializer.hpp`).
    const GUEST_HEAP_ALIGN: u64 = 0x40000;

    /// The guest's Private block, which its heaps are pinned in (`kPrivateBlockBytes`,
    /// `guest/bundle/src/RgfxObjectModel.hpp`).
    const GUEST_BLOCK: u64 = 16 << 20;

    /// The bytes a texture of the sweep ([`heap_shapes`]) may take at most, counted at 16 bytes a
    /// texel and sample: Vulkan's least `maxResourceSize`, 2 GiB.
    const SHAPE_BYTES: u64 = 1 << 31;

    /// A Private block of `len` bytes that `device` knows, every byte written with 0xab as an
    /// object that is gone left it, and its GPU address.
    fn used_block(device: &RtObj<RtDevice>, len: u64) -> (rt::Block, u64) {
        let block = (device.rt()).take_block(rt::MemoryClass::Private, len);
        let block = block.expect("a Private block");
        let at = device.known_blocks().know(block.clone());
        let at = at.expect("a taken block's address");
        let earlier = device.new_buffer(BufferDesc {
            length: len,
            options: vec![OptionSet::ResourceOptions(0x20)],
            pinned_gpu_address: Some(at),
            pin_block: Some(block.id.get()),
            contents: None,
            no_copy: false,
            deallocator: None,
            zero_from: None,
        });
        let earlier = earlier.expect("the earlier owner's buffer");
        assert_eq!(earlier.gpu_address(), at);
        let queue = device.new_command_queue().expect("a command queue");
        blits(&queue, vec![fill(&earlier, 0..len, 0xab)]).wait_until_completed();
        (block, at)
    }

    /// A fill of `range` of `buffer` with `value`.
    fn fill(buffer: &RtObj<RtBuffer>, range: Range<u64>, value: u8) -> BlitCmd<'_, RtPlatform> {
        BlitCmd::FillBuffer {
            buffer,
            range: NsRange::new(range.start, range.end - range.start),
            value,
        }
    }

    /// A command buffer of `queue`, committed, whose one blit encoder has `cmds`.
    fn blits(
        queue: &<RtPlatform as Platform>::CommandQueue,
        cmds: Vec<BlitCmd<'_, RtPlatform>>,
    ) -> <RtPlatform as Platform>::CommandBuffer {
        let commands = queue.command_buffer().expect("a command buffer");
        let encoder = commands.blit_encoder().expect("a blit encoder");
        for cmd in cmds {
            assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
        }
        assert_eq!(encoder.encode(BlitCmd::EndEncoding), Encoded::RECORDED);
        assert_eq!(commands.commit(), Ok(()));
        commands
    }

    /// The first `length` bytes of the Shared buffer `buffer`.
    fn bytes_of(buffer: &RtObj<RtBuffer>, length: u64) -> Vec<u8> {
        let first = buffer.contents().as_ptr::<u8>();
        // SAFETY: the buffer's contents are its `length` bytes, mapped while it lives, and no
        // command buffer that writes them runs.
        unsafe { std::slice::from_raw_parts(first, length.to_usize()) }.to_vec()
    }

    /// A Private heap pinned in a block another object left its bytes in reads none of them, on the
    /// GPU the test holds: a buffer over all of it reads zero, in a heap of 1 MiB in the middle of
    /// the guest's block and in one that is a whole block of its own, and so does a texture that is
    /// the first use of a heap. The heap's neighbours in the block keep their bytes.
    #[test]
    fn a_private_heap_reads_nothing_of_its_range_s_last_owner_on_vulkan() {
        const LEN: u64 = 1 << 20;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let out = device.new_buffer_of_length(3 * LEN, 0);
        let out = out.expect("a Shared buffer");
        let zero = |bytes: &[u8]| bytes.iter().all(|&byte| byte == 0);

        let (block, block_at) = used_block(&device, GUEST_BLOCK);
        let in_block = |at| HeapDesc {
            pin_block: Some(block.id.get()),
            ..placement(LEN, 0x20, Some(block_at + at))
        };
        let heap = |at| {
            let heap = device.new_heap(&in_block(at)).heap;
            let heap = heap.expect("a heap in the block");
            assert_eq!(heap.gpu_address(), block_at + at);
            heap
        };
        let small = heap(LEN);
        let buffer = small.new_buffer_of_length(LEN, 0x20, 0);
        let buffer = buffer.expect("a buffer in the heap");
        let copy = |source: &RtObj<RtBuffer>| {
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(source),
                source_offset: 0,
                destination_buffer: Some(&out),
                destination_offset: 0,
                size: LEN,
            };
            blits(&queue, vec![copy]).wait_until_completed();
            bytes_of(&out, LEN)
        };
        assert!(zero(&copy(&buffer)), "a buffer of a heap of 1 MiB");
        for (what, at) in [("before", 0), ("after", 2 * LEN)] {
            // rt's heap buffer over the block's bytes as they are.
            let range = rt::HeapRange {
                block: block.id,
                offset: at,
                len: LEN,
            };
            let beside = device.rt().new_heap_buffer(range, 0, LEN);
            let beside = beside.expect("a buffer beside the heap");
            let beside = buffer::buffer_of(&device, beside, 0x120, None, None);
            assert!(
                copy(&beside).iter().all(|&byte| byte == 0xab),
                "{what} the heap"
            );
        }

        let texel = TextureDesc {
            pixel_format: 70,
            width: 256,
            height: 128,
            usage: 0x5,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        };
        let textured = heap(4 * LEN);
        let texture = textured.new_texture(&platform.texture_descriptor(&texel), 0);
        let texture = texture.expect("a texture in the heap");
        let (row, texels) = (256 * 4, 256 * 4 * 128);
        let copy = BlitCmd::CopyTextureToBuffer {
            source_texture: Some(&texture),
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::new(0, 0, 0),
            source_size: MtlSize::new(256, 128, 1),
            destination_buffer: Some(&out),
            destination_offset: 0,
            destination_bytes_per_row: row,
            destination_bytes_per_image: texels,
            options: None,
        };
        blits(&queue, vec![fill(&out, 0..texels, 0x11), copy]).wait_until_completed();
        assert!(
            zero(&bytes_of(&out, texels)),
            "a texture of a heap of 1 MiB"
        );
        assert!(device.known_blocks().forget(block.id).is_some());

        let (block, block_at) = used_block(&device, LEN);
        let own = device.new_heap(&HeapDesc {
            pin_block: Some(block.id.get()),
            ..placement(LEN, 0x20, Some(block_at))
        });
        let own = own.heap.expect("a heap that is a block");
        let buffer = own.new_buffer_of_length(LEN, 0x20, 0);
        let buffer = buffer.expect("a buffer in the heap");
        let whole = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&buffer),
            source_offset: 0,
            destination_buffer: Some(&out),
            destination_offset: 0,
            size: LEN,
        };
        blits(&queue, vec![whole]).wait_until_completed();
        assert!(
            zero(&bytes_of(&out, LEN)),
            "a heap that is a block of its own"
        );
        assert!(device.known_blocks().forget(block.id).is_some());
    }

    /// The zeros of a new Private heap come before the first work of every queue, on the GPU the
    /// test holds: two queues, on a thread each, write the first quarter of their own half of an
    /// untracked heap as soon as it is made, no event between them and nothing waited for. Each
    /// quarter keeps what was written, and the rest reads zero, not the last round's bytes.
    #[test]
    fn a_private_heap_s_zeros_come_before_every_queue_s_first_work_on_vulkan() {
        const LEN: u64 = 4 << 20;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = || device.new_command_queue().expect("a command queue");
        let (queues, reads) = ([queue(), queue()], queue());
        let out = device.new_buffer_of_length(LEN, 0);
        let out = out.expect("a Shared buffer");
        let (block, block_at) = used_block(&device, GUEST_BLOCK);
        let quarter = LEN / 4;
        for round in 1..=16_u8 {
            let desc = HeapDesc {
                pin_block: Some(block.id.get()),
                ..placement(LEN, 0x120, Some(block_at))
            };
            let heap = device.new_heap(&desc).heap.expect("a heap in the block");
            assert_eq!(heap.resource_options(), 0x120, "untracked");
            let halves = [0, LEN / 2].map(|at| {
                let half = heap.new_buffer_of_length(LEN / 2, 0x120, at);
                half.expect("half the heap")
            });
            let start = std::sync::Barrier::new(2);
            std::thread::scope(|threads| {
                for (n, (queue, half)) in (1..).zip(queues.iter().zip(&halves)) {
                    let start = &start;
                    threads.spawn(move || {
                        start.wait();
                        blits(queue, vec![fill(half, 0..quarter, round << 2 | n)])
                            .wait_until_completed();
                    });
                }
            });
            let whole = heap.new_buffer_of_length(LEN, 0x120, 0);
            let whole = whole.expect("the whole heap");
            let copy = BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&whole),
                source_offset: 0,
                destination_buffer: Some(&out),
                destination_offset: 0,
                size: LEN,
            };
            blits(&reads, vec![copy]).wait_until_completed();
            let read = bytes_of(&out, LEN);
            let quarters = read.chunks_exact(quarter.to_usize());
            let holds = [round << 2 | 1, 0, round << 2 | 2, 0];
            for (n, (bytes, value)) in quarters.zip(holds).enumerate() {
                let odd = bytes.iter().find(|&&byte| byte != value);
                assert_eq!(odd, None, "round {round}, quarter {n}, written {value:#x}");
            }
            // The last owner's bytes, for the next round.
            blits(&reads, vec![fill(&whole, 0..LEN, 0xab)]).wait_until_completed();
        }
        assert!(device.known_blocks().forget(block.id).is_some());
    }

    /// The guest pins its heaps at the alignment, and in the blocks, the tests here check the
    /// GPU's answers against.
    #[test]
    fn the_guest_s_heap_alignment_and_block_are_the_tests() {
        let serializer = include_str!("../../../../guest/bundle/src/RgfxSerializer.hpp");
        let line = format!("kHeapAddressAlign = {GUEST_HEAP_ALIGN:#x};");
        assert!(serializer.contains(&line), "the serializer has no `{line}`");
        let object_model = include_str!("../../../../guest/bundle/src/RgfxObjectModel.hpp");
        let line = format!(
            "kPrivateBlockBytes = uint64_t{{{}}} << 20;",
            GUEST_BLOCK >> 20
        );
        assert!(
            object_model.contains(&line),
            "the object model has no `{line}`"
        );
    }

    /// The textures a heap can hold whose alignments the GPU's answers range over: of each of the
    /// SDK's pixel formats, Private, read by shaders, read and written, rendered to or of every
    /// usage (Metal's unknown usage), as 2D textures from 8192 to 16 texels a side, 2D multisample
    /// ones of 2, 4 and 8 samples alike, 2D and 2D multisample arrays, 1D textures and arrays,
    /// cubes and cube arrays and 3D textures, each of one level and, where it takes more, of every
    /// level; each of at most [`SHAPE_BYTES`].
    fn heap_shapes() -> Vec<TextureDesc> {
        let mut shapes = Vec::new();
        for &pixel_format in &crate::core::platform::caps::SDK_PIXEL_FORMATS {
            for usage in [0x1, 0x3, 0x5, 0] {
                let shape = |texture_type, (width, height, depth), sample_count, array_length| {
                    TextureDesc {
                        texture_type,
                        pixel_format,
                        width,
                        height,
                        depth,
                        sample_count,
                        array_length,
                        usage,
                        resource_options: Some(0x20),
                        ..TextureDesc::default()
                    }
                };
                let mut one = |d: TextureDesc| {
                    let levels = u64::from(64 - d.width.max(d.height).max(d.depth).leading_zeros());
                    shapes.push(d);
                    if d.sample_count == 1 && levels > 1 {
                        shapes.push(TextureDesc {
                            mipmap_level_count: levels,
                            ..d
                        });
                    }
                };
                for side in [8192, 4096, 1024, 256, 16] {
                    one(shape(2, (side, side, 1), 1, 1));
                    for sample_count in [2, 4, 8] {
                        one(shape(4, (side, side, 1), sample_count, 1));
                    }
                }
                one(shape(3, (1024, 1024, 1), 1, 64));
                for sample_count in [2, 4, 8] {
                    one(shape(8, (1024, 1024, 1), sample_count, 4));
                }
                for width in [16384, 16] {
                    one(shape(0, (width, 1, 1), 1, 1));
                    one(shape(1, (width, 1, 1), 1, 16));
                }
                for side in [4096, 256] {
                    one(shape(5, (side, side, 1), 1, 1));
                    one(shape(6, (side, side, 1), 1, 2));
                }
                for side in [512, 256, 16] {
                    one(shape(7, (side, side, side), 1, 1));
                }
            }
        }
        let faces = |d: &TextureDesc| {
            if matches!(d.texture_type, 5 | 6) {
                6
            } else {
                1
            }
        };
        shapes.retain(|d| {
            let texels = d.width * d.height * d.depth * d.array_length * faces(d);
            texels * d.sample_count * 16 <= SHAPE_BYTES
        });
        shapes
    }

    /// Each shape of [`heap_shapes`] that rt sizes for a heap on `device`, with rt's answer, as
    /// `heapTextureSizeAndAlignWithDescriptor:` answers the guest; and how many rt sizes none of,
    /// by the kind of its refusal ([`diag::refusal_name`]), with the formats of each.
    fn sized_shapes(device: &RtObj<RtDevice>) -> (Vec<(TextureDesc, rt::SizeAndAlign)>, Unsized) {
        let mut sized = Vec::new();
        let mut not = Unsized::new();
        for desc in heap_shapes() {
            let answer = super::super::descriptor::rt_texture_descriptor(&desc)
                .map_err(|_| "descriptor".to_owned())
                .and_then(|d| {
                    (device.rt().heap_texture_size_and_align(&d))
                        .map_err(|e| diag::refusal_name(&e).unwrap_or_else(|| format!("{e:?}")))
                });
            match answer {
                Ok(answer) => sized.push((desc, answer)),
                Err(kind) => {
                    let (n, formats) = not.entry(kind).or_default();
                    *n += 1;
                    formats.insert(desc.pixel_format);
                }
            }
        }
        (sized, not)
    }

    /// The shapes rt sizes none of, by the kind of its refusal: how many, and their formats.
    type Unsized = std::collections::BTreeMap<String, (usize, std::collections::BTreeSet<u64>)>;

    /// Every alignment the GPU the test holds asks of a heap texture, over the shapes of
    /// [`heap_shapes`], is at most the guest's heap alignment, and the guest's blocks lie in rt's
    /// memory at a multiple of the largest: a texture of each alignment, the smallest shape that
    /// asks it, at offset 0 and at the alignment of a Private heap pinned in a known Private block
    /// at a multiple of the guest's heap alignment from the block's first byte (where the guest
    /// pins its heaps), and of a heap of its own (where a heap the guest pins outside its blocks
    /// lies), is made. In a heap pinned 32 KiB into the block, where the guest pinned its heaps
    /// before, Metal places the texture at offset 0 and rt refuses one aligned to more than 32 KiB,
    /// counted apart from Metal's refusals. The test's output lists each alignment asked and the
    /// smallest shape that asks it.
    #[test]
    fn a_heap_pinned_in_a_block_places_textures_at_the_guest_s_alignment_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let heap = |desc: &HeapDesc| device.new_heap(desc).heap;
        let (sized, not) = sized_shapes(&device);
        let mut asked: std::collections::BTreeMap<u64, (TextureDesc, u64)> = Default::default();
        for &(desc, rt::SizeAndAlign { size, align }) in &sized {
            let smallest = asked.entry(align).or_insert((desc, size));
            if size < smallest.1 {
                *smallest = (desc, size);
            }
        }
        let name = &device.facts().name;
        println!(
            "{name}: {} shapes sized of {}",
            sized.len(),
            heap_shapes().len()
        );
        for (kind, (n, formats)) in &not {
            println!("{name}: {n} not sized, {kind}: formats {formats:?}");
        }
        for (align, (d, size)) in &asked {
            println!(
                "{name}: align {align:#x}: format {} type {} {}x{}x{} levels {} samples {} \
                 layers {} usage {:#x}, {size:#x} bytes",
                d.pixel_format,
                d.texture_type,
                d.width,
                d.height,
                d.depth,
                d.mipmap_level_count,
                d.sample_count,
                d.array_length,
                d.usage
            );
        }
        let worst = *asked.keys().last().expect("rt sizes a shape");
        assert!(
            worst <= GUEST_HEAP_ALIGN,
            "{name} aligns a heap texture to {worst:#x} bytes: the guest's heap alignment is too small"
        );
        // A heap of its own is a block's first byte, which rt places at a multiple of its length
        // rounded up to a power of two (64 KiB at least, 2 MiB at most) in its allocation.
        let past: Vec<_> = (sized.iter())
            .filter(|(_, s)| s.align > s.size.next_power_of_two().max(0x10000))
            .collect();
        assert!(past.is_empty(), "aligned past their size: {past:?}");

        let metal = RtRefusal::Refused.code();
        let (places, metals) = (counted(HEAP_TEXTURE_PLACE), counted(metal));
        let mut refused = 0;
        for (&align, (desc, size)) in &asked {
            let texture = platform.texture_descriptor(desc);
            let size = (align + size).next_multiple_of(HEAP_PAGE);
            let pinned = 11 * GUEST_HEAP_ALIGN;
            let len = GUEST_BLOCK.max(pinned + size);
            let block = (device.rt()).take_block(rt::MemoryClass::Private, len);
            let block = block.expect("a Private block");
            assert!(
                block.offset.is_multiple_of(worst),
                "a block of {len:#x} bytes at {:#x} in its allocation",
                block.offset
            );
            let block_at = device.known_blocks().know(block.clone());
            let block_at = block_at.expect("a taken block's address");
            let what = format!("a {size:#x}-byte heap's texture at {align:#x}");
            let in_block = |at| HeapDesc {
                pin_block: Some(block.id.get()),
                ..placement(size, 0x20, Some(at))
            };

            let off = heap(&in_block(block_at + 0x8000));
            let off = off.expect("a heap in the block");
            let placed = off.new_texture(&texture, 0);
            assert_eq!(placed.is_some(), align <= 0x8000, "{what}, 32 KiB in");
            refused += u64::from(align > 0x8000);

            let at = heap(&in_block(block_at + pinned));
            let at = at.expect("a heap in the block");
            assert_eq!(at.gpu_address(), block_at + pinned);
            let own = heap(&placement(size, 0x20, None)).expect("a heap of its own");
            for (placed_in, offset) in [(&at, 0), (&at, align), (&own, 0), (&own, align)] {
                let placed = placed_in.new_texture(&texture, offset);
                let placed = placed.unwrap_or_else(|| panic!("{what}, placed at {offset:#x}"));
                assert_eq!(placed.resource_options(), 0x120);
            }
            assert!(device.known_blocks().forget(block.id).is_some());
        }
        assert_eq!(counted(HEAP_TEXTURE_PLACE), places + refused);
        assert_eq!(counted(metal), metals);
    }

    /// On the GPU the test holds, a texture of `Memoryless` storage takes none of its heap, as an
    /// M3 Max's does (metal2vulkan's probe `memoryless_load_heap.m`). In each heap the guest's heaps
    /// of either type reach the device as (a placement heap: Private, Shared, and Shared over the
    /// host's memory), it is made at 0, at an offset off every alignment, at the heap's end and
    /// past it, answering `Memoryless` and the heap's CPU cache and hazard tracking modes, with
    /// no refusal counted. A Private texture at the Private heap's end stays Metal's refusal,
    /// counted, as does a memoryless one placed in an automatic heap.
    #[test]
    fn a_memoryless_texture_takes_none_of_its_heap_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        crate::pointer_import::check(&device);
        let heap = |desc: &HeapDesc| device.new_heap(desc).heap;
        let size = 0x40000;
        let of = |resource_options| {
            platform.texture_descriptor(&TextureDesc {
                pixel_format: 70,
                width: 64,
                height: 64,
                usage: 0x4,
                resource_options: Some(resource_options),
                ..TextureDesc::default()
            })
        };
        let memoryless = of(0x30);
        let private = heap(&placement(size, 0x20, None)).expect("a Private heap");
        let shared = heap(&placement(size, 0, None)).expect("a Shared heap");
        let layout = Layout::from_size_align(0x40000, 0x10000).expect("a layout");
        // SAFETY: the layout's size is not 0.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        // SAFETY: the memory is never freed, so it stays allocated for the rest of the process,
        // as a heap over it with no deallocator asks.
        let bytes = unsafe { HostRange::new(HostPtr::from_ptr(memory), 0x40000) };
        let made = device.new_heap_over_host_memory(bytes, &placement(size, 0, None), None);
        let over = made.heap.expect("a heap over the host's memory");
        let codes = [
            RtRefusal::Refused.code(),
            RtRefusal::Ours.code(),
            RtRefusal::Gap.code(),
            HEAP_TEXTURE_PLACE,
        ];
        let before = codes.map(counted);
        for (what, placed_in, options) in [
            ("Private", &private, 0x120),
            ("Shared", &shared, 0x100),
            ("Shared over the host's memory", &over, 0x100),
        ] {
            for offset in [0, 0x104, size, 2 * size + 1] {
                let placed = placed_in.new_texture(&memoryless, offset);
                let placed = placed;
                let placed = placed.unwrap_or_else(|| panic!("{what}: at {offset:#x}"));
                assert_eq!(
                    (placed.storage_mode(), placed.resource_options()),
                    (3, options & !texture::STORAGE_BITS | MEMORYLESS),
                    "{what}: at {offset:#x}"
                );
            }
        }
        assert_eq!(codes.map(counted), before);
        let metal = codes[0];
        let past = private.new_texture(&of(0x20), size);
        assert!(past.is_none(), "a Private texture at the heap's end");
        let automatic = heap(&desc(size, AUTOMATIC)).expect("an automatic heap");
        let placed = automatic.new_texture(&memoryless, 0);
        assert!(
            placed.is_none(),
            "a memoryless texture placed in an automatic heap"
        );
        assert_eq!(counted(metal), before[0] + 2);
        // The memory is left allocated: rt's import of it goes with the device, at the process's
        // end.
    }

    /// A heap's descriptor: its size rounded up to 16 KiB, Shared or Private, a default hazard
    /// tracking answered untracked, bits 20 and 24 answered without; Metal's refusals refused, and
    /// a sparse heap left to the unbuilt piece.
    #[test]
    fn a_heap_s_shape_is_metal_s() {
        let placement = desc(100, PLACEMENT);
        let shared = (rt::MemoryClass::Shared, HEAP_PAGE, true, 0x100, false);
        assert_eq!(shape(&placement, 0), Ok(Some(shared)));
        let private = (rt::MemoryClass::Private, 2 * HEAP_PAGE, false, 0x220, true);
        let automatic = desc(HEAP_PAGE + 1, AUTOMATIC);
        assert_eq!(
            shape(&automatic, 0x220 | BIT_20 | READ_ONLY),
            Ok(Some(private))
        );
        assert_eq!(shape(&desc(HEAP_PAGE, SPARSE), 0x20), Ok(None));
        for (d, held) in [
            (desc(0, PLACEMENT), 0),
            (desc(1, 3), 0),
            (desc(1, PLACEMENT), 0x10),
            (desc(1, PLACEMENT), 0x30),
            (desc(1, PLACEMENT), 0x2),
            (desc(1, PLACEMENT), 0x300),
            (desc(1, PLACEMENT), 1 << 30),
            (desc(u64::MAX, PLACEMENT), 0),
        ] {
            assert!(shape(&d, held).is_err(), "{d:?} {held:#x}");
        }
    }
}
