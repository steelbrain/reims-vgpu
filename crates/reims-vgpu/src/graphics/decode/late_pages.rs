//! Small no-copy buffers over a guest's pages, made at their first use as a buffer.
//!
//! The guest's compositor makes a no-copy buffer of a page or two for each icon and line of a menu
//! it shows, 36 to 81 of them, lays one tiled texture over it and uses the buffer for nothing else
//! (**measured** 2026-12-26, a macOS 26.7.2 guest's Safari). Each buffer's import of its pages is a
//! call of the driver's of its own, and so is its free. So a pages block of [`LATE_BYTES`] or less
//! gets no view after its `SURFACE_PAGES`' answer ([`SurfaceViews::leave_late`]), and a
//! `BUFFER_OVER_PAGES` over it stands for a buffer not made yet ([`Late`]). A tiled texture over it
//! is made over the pages alone (`GpuDevice::new_tiled_texture_over_pages`), whose take of their
//! bytes maps and imports the pages of every such texture a command buffer uses at once. Anything
//! else that names the buffer makes it there and then, as its `BUFFER_OVER_PAGES` would have
//! ([`GraphicsDecoder::entry`]): the guest's ask of its address, a bind, a copy, another texture.
//!
//! Only where the guest took `IMPORT_ADDRESSES_LATER`, so it learns the buffer's address by asking
//! for it, and where an import writes no byte of its pages (`ApiPlatform::imports_write_pages`, as
//! that offer is), so one made later takes no write of the process's back. A block whose pages were
//! left so before, lately, is not left again ([`SurfaceViews::leave_late`]): one an app makes over
//! the same memory again and again keeps its view and import in the views' cache.
//!
//! [`GraphicsDecoder::entry`]: super::GraphicsDecoder::entry
//! [`SurfaceViews::leave_late`]: super::surface_pages::SurfaceViews::leave_late

use std::sync::{Arc, OnceLock};

use reims_vgpu_graphics::wire::{RGFX_CMD_BUFFER_OVER_PAGES, RgfxBufferOverPages};
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::HostPages;
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform};
use reims_vgpu_vulkan::core::sync::Mutex;

use super::tables::Entry;
use super::{GraphicsDecoder, ObjHandle, refused};

/// The most bytes of a pages block whose buffers are made late: the menus' are of a page or two,
/// and the most of 16 (the module's docs).
pub(super) const LATE_BYTES: u64 = 64 << 10;

/// The kind each buffer left unmade is counted as, and each of those made after all.
pub(crate) const LATE_BUFFERS: &str = "pages-buffers-late";
pub(crate) const LATE_BUFFERS_MADE: &str = "pages-buffers-late-made";

/// A buffer over a guest's pages, not made until something names it as a buffer.
pub(crate) struct Late<P: Platform> {
    /// The device it is made on.
    device: P::Device,
    /// The message that asked for it.
    message: RgfxBufferOverPages,
    /// Its block's pages.
    pages: Arc<HostPages>,
    /// What it was made as: the buffer, or the refusal of it.
    made: OnceLock<Box<Entry<P>>>,
    /// The acts its identity escaped by before it was made (`BUFFER_ESCAPED`).
    escaped: Mutex<Vec<usize>>,
}

impl<P: Platform> Late<P> {
    /// The buffer `message` asks for on `device`, over the pages `pages` of its block.
    pub(super) fn new(
        device: &P::Device,
        message: RgfxBufferOverPages,
        pages: Arc<HostPages>,
    ) -> Late<P> {
        reims_vgpu_vulkan::answer::count_measure(LATE_BUFFERS);
        Late {
            device: device.clone_ref(),
            message,
            pages,
            made: OnceLock::new(),
            escaped: Mutex::default(),
        }
    }

    /// What it was made as, where it was made.
    pub(crate) fn made(&self) -> Option<&Entry<P>> {
        self.made.get().map(|made| &**made)
    }

    /// The buffer's identity escaped by `act`: noted here where the buffer is not made, for its
    /// make; false where it is.
    pub(super) fn escaped(&self, act: usize) -> bool {
        let mut escaped = self.escaped.lock();
        if self.made.get().is_some() {
            return false;
        }
        if !escaped.contains(&act) {
            escaped.push(act);
        }
        true
    }
}

impl<P: Platform> GraphicsDecoder<P> {
    /// What the late buffer `late` that `obj_id` names was made as, made now where it was not,
    /// `raw` its own entry.
    pub(super) fn late_made<'a>(
        &self,
        obj_id: u64,
        raw: &Entry<P>,
        late: &'a Late<P>,
    ) -> &'a Entry<P> {
        if let Some(made) = late.made() {
            return made;
        }
        let made = late.made.get_or_init(|| {
            reims_vgpu_vulkan::answer::count_measure(LATE_BUFFERS_MADE);
            let outcome = super::refusing(|| {
                super::told_apart(self.pages_buffer(&late.device, &late.message))
            });
            let mut entry = match outcome {
                Ok(Ok(entry)) => entry,
                outcome => {
                    let cause = match outcome {
                        Ok(Err(super::DecodeError::OutOfMemory)) => refused::Cause::Memory,
                        _ => refused::Cause::Other,
                    };
                    let kind = RGFX_CMD_BUFFER_OVER_PAGES;
                    log::warn!(
                        "the no-copy buffer {obj_id:#x} of {:#x} bytes was not made at its first \
                         use ({cause:?}): what names it is dropped",
                        late.message.length
                    );
                    Entry::of(ObjHandle::Refused(refused::Refused::of(kind, cause)))
                }
            };
            entry.span = raw.span;
            entry.record = raw.record.clone();
            super::tables::name_for_loss(obj_id, &entry);
            Box::new(entry)
        });
        let escaped = std::mem::take(&mut *late.escaped.lock());
        for act in escaped {
            self.note_escaped(act, obj_id, made);
        }
        made
    }

    /// The entry of the tiled texture of `descriptor` over the `bytes` bytes from `offset` in the buffer
    /// `buffer` names, rows `bytes_per_row` apart, over its pages alone:
    /// where the buffer is not made and the platform makes such a texture. `None` where the caller
    /// makes it over the buffer, which that makes.
    pub(super) fn tiled_over_late(
        &self,
        (obj_id, descriptor): (u64, &P::TextureDescriptor),
        buffer: u64,
        (offset, bytes_per_row, bytes): (u64, u64, u64),
    ) -> Option<Entry<P>> {
        let entry = self.entry_unforced(buffer)?;
        let ObjHandle::Late(late) = &entry.handle else {
            return None;
        };
        let end = offset.checked_add(bytes)?;
        if late.made().is_some() || end > late.message.length {
            return None;
        }
        let at = late.message.offset.checked_add(offset)?;
        let program = self.program_of(obj_id);
        let made = (late.device).new_tiled_texture_over_pages_for(
            program.on(&late.device),
            descriptor,
            &late.pages,
            at,
            bytes_per_row,
        )?;
        Some(Entry::of(ObjHandle::Texture(made)).over(entry.span))
    }
}

#[cfg(test)]
mod tests {
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_BUFFER_OVER_PAGES, RGFX_CMD_OBJECT_DESTROY, RGFX_CMD_SURFACE_PAGES,
        RGFX_CMD_TEXTURE_DID_MODIFY_DATA, RGFX_CMD_TEXTURE_FROM_BUFFER, RGFX_STATUS_OK,
        RGFX_SURFACE_PAGES_PRIVATE, RGFX_TEXTURE_CREATOR_TILED, RgfxBufferOverPages,
        RgfxObjectDestroy, RgfxPageRun, RgfxSurfacePages, RgfxTextureDescriptor,
        RgfxTextureDidModifyData, RgfxTextureFromBuffer, RgfxTextureFromBufferCreator,
    };
    use reims_vgpu_vulkan::RtPlatform;
    use reims_vgpu_vulkan::core::num::ToUsize as _;
    use reims_vgpu_vulkan::core::platform::Platform;
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
    use reims_vgpu_vulkan::core::platform::event::EventRef;
    use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
    use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize, NsRange};
    use zerocopy::IntoBytes as _;

    use super::super::surface_pages::guest_ram;
    use super::super::surface_pages::tests::{BLOCK, RtPagesRig, header, rt_pages_rig};
    use super::super::{GraphicsDecoder, ObjHandle, no_raise};

    type Device = <RtPlatform as Platform>::Device;
    type Dec = GraphicsDecoder<RtPlatform>;

    /// Texels a side of each texture, and the bytes from a row to the next.
    const SIDE: u64 = 16;
    const ROW: u64 = 256;
    /// How far apart the blocks lie.
    const APART: u64 = 0x2000;

    /// [`rt_pages_rig`]'s rig of `pages` pages, whose context holds the textures' resource ids.
    fn rig(pages: u64) -> RtPagesRig {
        let mut rig = rt_pages_rig(pages);
        rig.1
            .reserve_resource_indices(0, &(1..=64).collect::<Vec<u64>>());
        rig.4.hold_resource_ids(0, 0);
        rig
    }

    /// How often `code` was counted in this process.
    fn counted(code: &str) -> u64 {
        reims_vgpu_vulkan::answer::counted(code)
    }

    /// The imports the takes of pages with no buffer over them made in this process.
    fn imports() -> u64 {
        counted(reims_vgpu_vulkan::rt_platform::tiled::PAGES_IMPORTS.made)
    }

    /// The `n`th block, over the host pages `pages` in their order, its `SURFACE_PAGES` answered
    /// with no address, left without a view where `late`.
    fn block(dec: &Dec, device: &Device, n: u64, page: u64, pages: &[u64], late: bool) {
        let runs: Vec<RgfxPageRun> = (pages.iter())
            .map(|p| RgfxPageRun {
                address: guest_ram::RAM + p * page,
                length: page,
            })
            .collect();
        let at = BLOCK + n * APART;
        let m = RgfxSurfacePages {
            header: header(RGFX_CMD_SURFACE_PAGES),
            context: 0,
            run_count: u32::try_from(runs.len()).unwrap(),
            block_offset: at,
            block_size: APART,
            runs_offset: at + 0x1000,
            length: runs.iter().map(|r| r.length).sum(),
        };
        let status = dec.surface_pages(device, &m, &runs, RGFX_SURFACE_PAGES_PRIVATE);
        assert_eq!(status, RGFX_STATUS_OK);
        assert_eq!(dec.leave_late(device, at), late, "left without a view");
    }

    /// The object ids of the `n`th block's buffer and texture.
    fn buffer_id(n: u64) -> u64 {
        100 + n
    }
    fn texture_id(n: u64) -> u64 {
        200 + n
    }

    /// The no-copy buffer over the `n`th block's first `length` bytes, at no address of the
    /// guest's.
    fn buffer(dec: &mut Dec, device: &Device, n: u64, length: u64) {
        let m = RgfxBufferOverPages {
            header: header(RGFX_CMD_BUFFER_OVER_PAGES),
            obj_id: buffer_id(n),
            gpu_address: 0,
            block_offset: BLOCK + n * APART,
            block_size: APART,
            offset: 0,
            length,
            options: 0,
            reserved_44: 0,
        };
        assert_eq!(dec.decode(device, m.as_bytes()).unwrap(), Ok(()));
        dec.end_message();
    }

    /// The tiled texture over the `n`th block's buffer, its rows from `offset`, for shaders to
    /// read.
    fn texture(dec: &mut Dec, device: &Device, n: u64, offset: u64) {
        texture_for(dec, device, n, offset, 1);
    }

    /// [`texture`]'s, of `usage`.
    fn texture_for(dec: &mut Dec, device: &Device, n: u64, offset: u64, usage: u32) {
        let size = size_of::<RgfxTextureFromBuffer>() + size_of::<RgfxTextureFromBufferCreator>();
        let m = RgfxTextureFromBuffer {
            header: reims_vgpu_graphics::wire::RgfxMsgHeader::of(
                RGFX_CMD_TEXTURE_FROM_BUFFER,
                size,
                0,
            ),
            obj_id: texture_id(n),
            resource_id: 1 + n,
            buffer_obj_id: buffer_id(n),
            offset,
            bytes_per_row: ROW,
            desc: RgfxTextureDescriptor {
                texture_type: 2,
                pixel_format: 80,
                width: u32::try_from(SIDE).unwrap(),
                height: u32::try_from(SIDE).unwrap(),
                depth: 1,
                mipmap_level_count: 1,
                sample_count: 1,
                array_length: 1,
                usage,
                ..RgfxTextureDescriptor::default()
            },
        };
        let record = RgfxTextureFromBufferCreator {
            creator: RGFX_TEXTURE_CREATOR_TILED,
            descriptor_storage_mode: 1,
            flags: 0,
        };
        let mut message = m.as_bytes().to_vec();
        message.extend_from_slice(record.as_bytes());
        assert_eq!(dec.decode(device, &message).unwrap(), Ok(()));
        dec.end_message();
    }

    /// The object `id`'s destroy.
    fn destroy(dec: &mut Dec, device: &Device, id: u64) {
        let m = RgfxObjectDestroy {
            header: header(RGFX_CMD_OBJECT_DESTROY),
            obj_id: id,
        };
        assert_eq!(dec.decode(device, m.as_bytes()).unwrap(), Ok(()));
        dec.end_message();
    }

    /// Whether the `n`th block has a view.
    fn viewed(dec: &Dec, n: u64) -> bool {
        dec.views_of_surfaces().has_view(BLOCK + n * APART)
    }

    /// The CPU's write of `seed`'s bytes into the test's host pages `pages`, in their order, as
    /// one stretch of bytes.
    fn write(ram: &guest_ram::Ram, page: u64, pages: &[u64], seed: u8) {
        for (i, p) in pages.iter().enumerate() {
            for b in 0..page {
                let at = ram.at.wrapping_add((p * page + b).to_usize());
                // SAFETY: a byte of the test's own RAM, mapped while `ram` lives, which no command
                // uses meanwhile.
                unsafe { at.write(byte(i as u64 * page + b, seed)) };
            }
        }
    }

    /// The byte at `at` of [`write`]'s stretch.
    fn byte(at: u64, seed: u8) -> u8 {
        ((at.wrapping_mul(31) >> 2) as u8) ^ (at as u8) ^ seed
    }

    /// The packed rows a texture from `offset` in [`write`]'s stretch of `seed` holds.
    fn rows(offset: u64, seed: u8) -> Vec<u8> {
        (0..SIDE)
            .flat_map(|y| (0..SIDE * 4).map(move |x| byte(offset + y * ROW + x, seed)))
            .collect()
    }

    /// A command buffer of `queue`'s that copies each texture of `ids` out, into the buffers it
    /// answers, `wait` told of it before its first encoder.
    fn copies(
        dec: &Dec,
        device: &Device,
        queue: &<RtPlatform as Platform>::CommandQueue,
        ids: &[u64],
        wait: impl FnOnce(&<RtPlatform as Platform>::CommandBuffer),
    ) -> (
        <RtPlatform as Platform>::CommandBuffer,
        Vec<<RtPlatform as Platform>::Buffer>,
    ) {
        let cb = queue.command_buffer().unwrap();
        wait(&cb);
        let e = cb.blit_encoder().unwrap();
        let outs = (ids.iter())
            .map(|&id| {
                let Some(ObjHandle::Texture(t)) = dec.object(id) else {
                    panic!("no texture {id}");
                };
                let out = device.new_buffer_of_length(SIDE * SIDE * 4, 0).unwrap();
                e.encode(BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(t),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::new(0, 0, 0),
                    source_size: MtlSize::new(SIDE, SIDE, 1),
                    destination_buffer: Some(&out),
                    destination_offset: 0,
                    destination_bytes_per_row: SIDE * 4,
                    destination_bytes_per_image: SIDE * SIDE * 4,
                    options: None,
                })
                .go_on();
                out
            })
            .collect();
        e.encode(BlitCmd::EndEncoding).go_on();
        (cb, outs)
    }

    /// Commits `cb` and waits for it, with no error.
    fn run(cb: &<RtPlatform as Platform>::CommandBuffer) {
        cb.commit().unwrap();
        done(cb);
    }

    fn done(cb: &<RtPlatform as Platform>::CommandBuffer) {
        cb.wait_until_completed();
        assert!(cb.error().is_none(), "{:?}", cb.error());
    }

    /// The bytes of `out`, of a command buffer that completed.
    fn bytes(out: &<RtPlatform as Platform>::Buffer) -> Vec<u8> {
        let length = out.length().to_usize();
        // SAFETY: a Shared buffer's bytes, which no command uses any more.
        unsafe { std::slice::from_raw_parts(out.contents().as_ptr::<u8>(), length) }.to_vec()
    }

    /// The tiled textures over small no-copy buffers one command buffer first uses, each block's
    /// pages apart from the others' and one's own in two runs out of order, are filled from one
    /// import of all their pages, each with its own rows; none of the buffers is made, and no
    /// block gets a view
    #[test]
    fn on_vulkan_a_burst_of_small_tiled_textures_takes_one_import() {
        let (_p, device, ram, _lease, mut dec, page): RtPagesRig = rig(32);
        const BLOCKS: u64 = 6;
        let pages = |n: u64| match n {
            1 => vec![30, 5],
            _ => vec![3 * n + 1],
        };
        for n in 0..BLOCKS {
            write(&ram, page, &pages(n), n as u8);
            block(&dec, &device, n, page, &pages(n), true);
            buffer(&mut dec, &device, n, page * pages(n).len() as u64);
            texture(&mut dec, &device, n, 0);
        }
        // A second texture over the two-run block, across its page break.
        let across = page - 4 * ROW;
        let queue = device.new_command_queue().unwrap();
        let ids: Vec<u64> = (0..BLOCKS).map(texture_id).collect();
        let (cb, outs) = copies(&dec, &device, &queue, &ids, |_| ());
        run(&cb);
        for (n, out) in outs.iter().enumerate() {
            assert!(bytes(out) == rows(0, n as u8), "texture {n}");
        }
        assert_eq!(imports(), 1, "one import for them all");
        assert_eq!(counted(super::LATE_BUFFERS), BLOCKS);
        assert_eq!(counted(super::LATE_BUFFERS_MADE), 0, "no buffer made");
        assert!((0..BLOCKS).all(|n| !viewed(&dec, n)), "no view made");
        destroy(&mut dec, &device, texture_id(1));
        texture(&mut dec, &device, 1, across);
        let (cb, outs) = copies(&dec, &device, &queue, &[texture_id(1)], |_| ());
        run(&cb);
        assert!(bytes(&outs[0]) == rows(across, 1), "across the page break");
    }

    /// A texture's bytes are the guest's though its app let go of the texture, its buffer and the
    /// block after the commit and before the GPU ran it, as a command buffer retains what it uses
    #[test]
    fn on_vulkan_a_late_texture_let_go_of_before_the_gpu_ran_reads_its_bytes() {
        use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;
        let (_p, device, ram, _lease, mut dec, page): RtPagesRig = rig(8);
        write(&ram, page, &[2], 7);
        block(&dec, &device, 0, page, &[2], true);
        buffer(&mut dec, &device, 0, page);
        texture(&mut dec, &device, 0, 0);
        let queue = device.new_command_queue().unwrap();
        let event = device.new_shared_event().unwrap();
        let (cb, outs) = copies(&dec, &device, &queue, &[texture_id(0)], |cb| {
            cb.encode_wait(Some(EventRef::Shared(&event)), 1).unwrap();
        });
        cb.commit().unwrap();
        destroy(&mut dec, &device, texture_id(0));
        destroy(&mut dec, &device, buffer_id(0));
        dec.block_released(&device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        dec.flush_surfaces();
        event.set_signaled_value(1);
        done(&cb);
        assert!(bytes(&outs[0]) == rows(0, 7));
    }

    /// A small no-copy buffer used as a buffer after all is made then, over the block's own pages:
    /// its contents are the guest's bytes, a GPU write through it is in them, and a tiled texture
    /// made before it and one made after take the bytes too. Asked its address before anything
    /// used it, it has one, the same from then on
    #[test]
    fn on_vulkan_a_late_buffer_used_as_one_is_made_over_the_same_pages() {
        let (_p, device, ram, _lease, mut dec, page): RtPagesRig = rig(8);
        write(&ram, page, &[4, 1], 9);
        block(&dec, &device, 0, page, &[4, 1], true);
        buffer(&mut dec, &device, 0, 2 * page);
        texture(&mut dec, &device, 0, 0);
        assert!(!viewed(&dec, 0), "nothing used it");
        let at = dec.gpu_address_of(buffer_id(0)).expect("a buffer");
        assert_ne!(at, 0, "its address");
        assert!(viewed(&dec, 0), "made");
        assert_eq!(counted(super::LATE_BUFFERS_MADE), 1);
        assert_eq!(dec.gpu_address_of(buffer_id(0)), Some(at), "made once");
        let queue = device.new_command_queue().unwrap();
        let made = {
            let Some(ObjHandle::Buffer(b)) = dec.object(buffer_id(0)) else {
                panic!("no buffer");
            };
            reims_vgpu_vulkan::core::platform::Handle::clone_ref(b)
        };
        assert!(bytes(&made) == (0..2 * page).map(|b| byte(b, 9)).collect::<Vec<u8>>());
        // The GPU fills the block's second page through the buffer.
        let cb = queue.command_buffer().unwrap();
        let e = cb.blit_encoder().unwrap();
        e.encode(BlitCmd::FillBuffer {
            buffer: &made,
            range: NsRange::new(page, page),
            value: 0x3c,
        })
        .go_on();
        e.encode(BlitCmd::EndEncoding).go_on();
        run(&cb);
        let second = ram.at.wrapping_add(page.to_usize());
        // SAFETY: a page of the test's RAM, which no command uses any more.
        let second = unsafe { std::slice::from_raw_parts(second, page.to_usize()) };
        assert!(second.iter().all(|&b| b == 0x3c), "the guest's page");
        let (cb, outs) = copies(&dec, &device, &queue, &[texture_id(0)], |_| ());
        run(&cb);
        assert!(bytes(&outs[0]) == rows(0, 9), "the texture made before it");
        destroy(&mut dec, &device, texture_id(0));
        texture(&mut dec, &device, 0, page);
        let (cb, outs) = copies(&dec, &device, &queue, &[texture_id(0)], |_| ());
        run(&cb);
        assert!(bytes(&outs[0]).iter().all(|&b| b == 0x3c), "one made after");
    }

    /// A texture used by the commands of an indirect command buffer alone, through its
    /// `gpuResourceID` in an argument buffer, and declared to the encoder that executes them, as
    /// Metal asks, holds its bytes
    #[test]
    fn on_vulkan_a_late_texture_an_indirect_command_buffer_reads_holds_its_bytes() {
        use reims_vgpu_vulkan::core::platform::blit::ResourceRef;
        use reims_vgpu_vulkan::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
        use reims_vgpu_vulkan::core::platform::icb::{
            IcbComputeCmd, IndirectCommandBuffer as _, IndirectComputeCommand as _,
        };
        use reims_vgpu_vulkan::core::platform::resource::{Library as _, Texture as _};
        use reims_vgpu_vulkan::core::platform::values::{FullComputePipelineDesc, IcbDesc};

        const LIBRARY: &[u8] =
            include_bytes!("../../../../../tests/shaders/texture_argument.metallib");
        let (_p, device, ram, _lease, mut dec, page): RtPagesRig = rig(8);
        write(&ram, page, &[6], 5);
        block(&dec, &device, 0, page, &[6], true);
        buffer(&mut dec, &device, 0, page);
        texture(&mut dec, &device, 0, 0);
        let library = device.new_library(LIBRARY).unwrap().unwrap();
        let kernel = library.new_function("texel_args").unwrap();
        let mut desc = FullComputePipelineDesc::<RtPlatform>::new(&kernel);
        desc.fields.support_indirect_command_buffers = true;
        let state = device.new_compute_pipeline_state_full(&desc);
        let state = state.unwrap().unwrap();
        let desc = IcbDesc {
            command_types: 1 << 6, // concurrentDispatchThreads
            max_kernel_buffer_bind_count: 2,
            ..IcbDesc::default()
        };
        let icb = (device.new_indirect_command_buffer(&desc, 1, 0)).expect("a command buffer");
        let Some(ObjHandle::Texture(late)) = dec.object(texture_id(0)) else {
            panic!("no texture");
        };
        let arguments = device.new_buffer_of_length(8, 0).unwrap();
        // SAFETY: a Shared buffer's first 8 bytes, which no command uses yet.
        unsafe { (arguments.contents().as_ptr::<u64>()).write(late.gpu_resource_id()) };
        // Three texels of four floats a thread.
        let out = device.new_buffer_of_length(SIDE * SIDE * 48, 0).unwrap();
        let command = icb.compute_command(0).unwrap();
        command.encode(IcbComputeCmd::SetComputePipelineState {
            pipeline_state: Some(&state),
        });
        for (index, buffer) in [&arguments, &out].into_iter().enumerate() {
            command.encode(IcbComputeCmd::SetKernelBuffer {
                buffer: Some(buffer),
                offset: 0,
                index: index as u64,
            });
        }
        command.encode(IcbComputeCmd::ConcurrentDispatchThreads {
            threads_per_grid: MtlSize::new(SIDE, SIDE, 1),
            threads_per_threadgroup: MtlSize::new(8, 8, 1),
        });
        let queue = device.new_command_queue().unwrap();
        let cb = queue.command_buffer().unwrap();
        let e = cb.compute_encoder().unwrap();
        for (resource, usage) in [
            (ResourceRef::Texture(late), 1),
            (ResourceRef::Buffer(&arguments), 1),
            (ResourceRef::Buffer(&out), 2),
        ] {
            e.encode(ComputeCmd::UseResources {
                resources: &[Some(resource)],
                usage,
            })
            .go_on();
        }
        e.encode(ComputeCmd::ExecuteCommandsInBuffer {
            indirect_command_buffer: &icb,
            execution_range: NsRange::new(0, 1),
        })
        .go_on();
        e.encode(ComputeCmd::EndEncoding).go_on();
        run(&cb);
        let read: Vec<u8> = (bytes(&out).as_chunks::<48>().0.iter())
            .flat_map(|texel| {
                let at = |i: usize| f32::from_le_bytes(texel[4 * i..4 * i + 4].try_into().unwrap());
                // The kernel's RGBA of a BGRA texel.
                [at(2), at(1), at(0), at(3)].map(|v| (v * 255.0).round() as u8)
            })
            .collect();
        assert!(read == rows(0, 5));
    }

    /// A texture a command buffer names only by a view of it holds its bytes there, and one a pass
    /// only resolves into holds what the pass drew
    #[test]
    fn on_vulkan_a_late_texture_named_by_a_view_or_a_resolve_alone_is_filled() {
        use reims_vgpu_vulkan::core::platform::resource::Texture as _;
        use reims_vgpu_vulkan::core::platform::types::ClearColor;
        use reims_vgpu_vulkan::core::platform::values::{
            AttachmentDesc, RenderPassDesc, ResolveDesc, TextureDesc,
        };
        let (platform, device, ram, _lease, mut dec, page): RtPagesRig = rig(8);
        for n in 0..2 {
            write(&ram, page, &[2 + n], 20 + n as u8);
            block(&dec, &device, n, page, &[2 + n], true);
            buffer(&mut dec, &device, n, page);
            texture_for(&mut dec, &device, n, 0, 5); // shader read, render target
        }
        let queue = device.new_command_queue().unwrap();
        let view = {
            let Some(ObjHandle::Texture(late)) = dec.object(texture_id(0)) else {
                panic!("no texture");
            };
            late.new_texture_view(80).expect("a view")
        };
        dec.insert(300, ObjHandle::Texture(view)).unwrap();
        let (cb, outs) = copies(&dec, &device, &queue, &[300], |_| ());
        run(&cb);
        assert!(bytes(&outs[0]) == rows(0, 20), "through its view");

        let samples = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            texture_type: 4, // 2D multisample
            pixel_format: 80,
            width: SIDE,
            height: SIDE,
            sample_count: 4,
            usage: 4,
            resource_options: Some(2 << 4), // Private
            ..TextureDesc::default()
        }));
        let samples = samples.expect("a multisample texture");
        let Some(ObjHandle::Texture(late)) = dec.object(texture_id(1)) else {
            panic!("no texture");
        };
        let cb = queue.command_buffer().unwrap();
        let pass = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,  // Clear
            store_action: 2, // MultisampleResolve
            clear: ClearColor {
                red: 1.0,
                alpha: 1.0,
                ..ClearColor::default()
            },
            resolve: Some(ResolveDesc {
                texture: late,
                level: 0,
                slice: 0,
                depth_plane: 0,
            }),
            ..AttachmentDesc::color(&samples)
        });
        use reims_vgpu_vulkan::core::platform::render::{RenderCmd, RenderEncoder as _};
        let e = cb.render_encoder(&pass).expect("a pass");
        e.encode(RenderCmd::EndEncoding).go_on();
        run(&cb);
        let (cb, outs) = copies(&dec, &device, &queue, &[texture_id(1)], |_| ());
        run(&cb);
        let red = [0, 0, 255, 255];
        assert!(bytes(&outs[0]).as_chunks::<4>().0.iter().all(|t| *t == red));
    }

    /// What a save writes of a texture over a small no-copy buffer goes into the one a load makes
    /// in its place, over the buffer itself, which takes no bytes of the buffer's then; one whose
    /// bytes are still to take has nothing of its own to write
    #[test]
    fn on_vulkan_a_late_texture_s_contents_go_into_one_made_over_its_buffer() {
        use reims_vgpu_vulkan::core::platform::resource::Texture as _;
        use reims_vgpu_vulkan::core::platform::texture_contents::Contents;
        let (_p, device, ram, _lease, mut dec, page): RtPagesRig = rig(8);
        write(&ram, page, &[2], 3);
        block(&dec, &device, 0, page, &[2], true);
        buffer(&mut dec, &device, 0, page);
        texture(&mut dec, &device, 0, 0);
        let texture_of = |dec: &Dec| match dec.object(texture_id(0)) {
            Some(ObjHandle::Texture(t)) => reims_vgpu_vulkan::core::platform::Handle::clone_ref(t),
            _ => panic!("no texture"),
        };
        let late = texture_of(&dec);
        assert!(matches!(late.contents(), Ok(Contents::Nothing)), "to take");
        let queue = device.new_command_queue().unwrap();
        run(&copies(&dec, &device, &queue, &[texture_id(0)], |_| ()).0);
        let Ok(Contents::Own(info)) = late.contents() else {
            panic!("no contents of its own");
        };
        let mut pieces = vec![vec![0; info.largest_piece.to_usize()]; info.pieces as usize];
        for (piece, into) in pieces.iter_mut().enumerate() {
            let length = late.export_contents(piece as u32, into).unwrap();
            into.truncate(length.to_usize());
        }
        write(&ram, page, &[2], 4);
        destroy(&mut dec, &device, texture_id(0));
        assert!(
            dec.gpu_address_of(buffer_id(0)).is_some(),
            "the buffer made"
        );
        texture(&mut dec, &device, 0, 0);
        let again = texture_of(&dec);
        for (piece, from) in pieces.iter().enumerate() {
            again.import_contents(&info, piece as u32, from).unwrap();
        }
        let (cb, outs) = copies(&dec, &device, &queue, &[texture_id(0)], |_| ());
        run(&cb);
        assert!(bytes(&outs[0]) == rows(0, 3), "the saved bytes");
    }

    /// The bytes a texture takes are those the buffer holds once its command buffer's waits for
    /// events are over: another command buffer, committed after it, writes them through the
    /// buffer, made only then over the same pages, and signals
    #[test]
    fn on_vulkan_a_late_texture_s_take_follows_its_command_buffer_s_event_waits() {
        let (_p, device, ram, _lease, mut dec, page): RtPagesRig = rig(8);
        write(&ram, page, &[5], 1);
        block(&dec, &device, 0, page, &[5], true);
        buffer(&mut dec, &device, 0, page);
        texture(&mut dec, &device, 0, 0);
        let event = device.new_shared_event().unwrap();
        let shows = device.new_command_queue().unwrap();
        let (waits, outs) = copies(&dec, &device, &shows, &[texture_id(0)], |cb| {
            cb.encode_wait(Some(EventRef::Shared(&event)), 1).unwrap();
        });
        waits.commit().unwrap();
        let writes = device.new_command_queue().unwrap();
        let cb = writes.command_buffer().unwrap();
        let e = cb.blit_encoder().unwrap();
        let Some(ObjHandle::Buffer(made)) = dec.object(buffer_id(0)) else {
            panic!("no buffer");
        };
        e.encode(BlitCmd::FillBuffer {
            buffer: made,
            range: NsRange::new(0, page),
            value: 0x77,
        })
        .go_on();
        e.encode(BlitCmd::EndEncoding).go_on();
        cb.encode_signal(Some(EventRef::Shared(&event)), 1);
        run(&cb);
        done(&waits);
        assert!(
            bytes(&outs[0]).iter().all(|&b| b == 0x77),
            "taken before the wait ended"
        );
    }

    /// A texture over a small no-copy buffer takes its bytes again after a `didModifyData`, and
    /// not before; from its second take on it keeps one import
    #[test]
    fn on_vulkan_a_late_texture_takes_its_bytes_again_after_did_modify_data() {
        let (_p, device, ram, _lease, mut dec, page): RtPagesRig = rig(8);
        write(&ram, page, &[3, 5], 1);
        block(&dec, &device, 0, page, &[3, 5], true);
        buffer(&mut dec, &device, 0, 2 * page);
        texture(&mut dec, &device, 0, ROW);
        let queue = device.new_command_queue().unwrap();
        let read = |dec: &Dec| {
            let (cb, outs) = copies(dec, &device, &queue, &[texture_id(0)], |_| ());
            run(&cb);
            bytes(&outs[0])
        };
        assert!(read(&dec) == rows(ROW, 1), "at the first use");
        write(&ram, page, &[3, 5], 2);
        assert!(read(&dec) == rows(ROW, 1), "after a write with no call");
        for (seed, made) in [(2, 2), (3, 2), (4, 2)] {
            write(&ram, page, &[3, 5], seed);
            let m = RgfxTextureDidModifyData {
                header: header(RGFX_CMD_TEXTURE_DID_MODIFY_DATA),
                obj_id: texture_id(0),
            };
            assert_eq!(dec.decode(&device, m.as_bytes()).unwrap(), Ok(()));
            dec.end_message();
            assert!(read(&dec) == rows(ROW, seed), "after the message");
            assert_eq!(imports(), made, "imports so far");
        }
    }

    /// A block is left without a view once: made again over the same pages, or larger than the
    /// menus' small ones, it has its view as before
    #[test]
    fn on_vulkan_only_a_small_block_s_first_make_over_its_pages_is_left_without_a_view() {
        let (_p, device, _ram, _lease, mut dec, page): RtPagesRig = rig(64);
        block(&dec, &device, 0, page, &[2], true);
        dec.block_released(&device, BLOCK, 0, || (), Box::new(|| ()), no_raise());
        block(&dec, &device, 0, page, &[2], false);
        let large: Vec<u64> = (8..=8 + super::LATE_BYTES / page).collect();
        block(&dec, &device, 1, page, &large, false);
        buffer(&mut dec, &device, 1, page);
        assert!(viewed(&dec, 1), "made with its buffer");
        assert_eq!(counted(super::LATE_BUFFERS), 0);
    }
}
