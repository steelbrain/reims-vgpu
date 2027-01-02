//! The check of one memory as a buffer and as a linear texture over it, at a photo's size: what a
//! kernel writes one way, another kernel reads the other. A driver that stores its memory
//! compressed can have the two disagree in a picture whose colours change slowly or not at all,
//! and answer noise right.
//!
//! What the GPU's last cache still holds reads right either way, and a large GPU's holds the whole
//! of [`super::textures`]' pictures and most of a photo. So between a write and its read a kernel
//! writes [`ELSEWHERE`] bytes of noise to another buffer, more than any GPU's cache holds, which
//! sends the picture to the memory.
//!
//! The kernels compare the texels themselves and answer how many are wrong and where
//! (`OneMemoryWrong` in `gpu_check.metal`), so the CPU reads a few words. The buffers are the
//! GPU's own memory, as a guest's Private buffers and the GPU's copies of its Managed ones are.
//! Two passes one after the other write different pictures, so that a write that was lost shows.

use reims_vgpu_vulkan::core::platform::Platform as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::MtlSize;
use reims_vgpu_vulkan::core::platform::values::TextureDesc;

use super::gpu::{Bound, Buffer, Gpu, PRIVATE, Texture};
use super::{Answer, Check, NoWords, Read};

/// The pictures' width and height in texels of RGBA8.
const WIDTH: u32 = 4032;
const HEIGHT: u32 = 3024;
/// The heights of the two pictures in fresh memory: metal2vulkan-runtime gives a buffer of this
/// size memory that another had only where their lengths, in its 64 KiB, are the same, and no
/// other buffer of the check has these.
const FRESH: [u32; 2] = [3040, 3056];
/// The texels from a row's first to the next's, whose bytes are a multiple of 256, which every
/// GPU's rows fit.
const PITCH: u32 = WIDTH.next_multiple_of(64);
/// The bytes of a picture of `height` rows; 46.5 MiB of [`HEIGHT`].
const fn picture_bytes(height: u32) -> u64 {
    PITCH as u64 * height as u64 * 4
}
/// The bytes written elsewhere between a write and its read, 256 MiB, in rows of [`PITCH`].
const ELSEWHERE_ROWS: u32 = (256 << 20) / (PITCH * 4);
const ELSEWHERE: u64 = PITCH as u64 * ELSEWHERE_ROWS as u64 * 4;
/// The most the check takes at once, 447 MiB: metal2vulkan-runtime keeps the memory of the pictures
/// of [`FRESH`] a while after they went.
const TAKEN: u64 = picture_bytes(FRESH[0])
    + picture_bytes(FRESH[1])
    + 2 * picture_bytes(HEIGHT)
    + ELSEWHERE
    + SMALL;
/// The bytes of the GPU's own memory without which the check doesn't run: twice what it takes.
const ROOM: u64 = 2 * TAKEN;
/// Why the check does not run on a small card, or on one whose memory other programs hold.
const LITTLE: &str = "too little free card memory";

/// `MTLPixelFormatRGBA8Unorm`.
const RGBA8_UNORM: u64 = 70;
/// `MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite`.
const READ_WRITE: u64 = 3;

/// The pictures, by the numbers `one_memory_texel` knows them by: colours that change slowly, one
/// colour, and the first one blurred along its rows.
const SLOW: u32 = 0;
const ONE_COLOR: u32 = 1;
const BLURRED: u32 = 2;

/// How many of the wrong texels the kernels list.
const LISTED: usize = 8;
/// The length of [`Memories::small`], which metal2vulkan-runtime carves from an allocation of
/// many buffers, where a picture's has one of its own: 4 MiB.
const SMALL: u64 = 4 << 20;

pub(super) fn checks() -> Vec<Check> {
    vec![
        Check::new("texture-over-large-buffer", |gpu| {
            Memories::new(gpu)?.check()
        }),
        Check::new("texture-over-imported-buffer", |gpu| {
            // Work that fails in such memory is no fault of the GPU's a guest meets either.
            (Memories::new(gpu)?.imported()).map_err(|why| NoWords::NotRun(why.to_string()))
        }),
    ]
}

/// The side a kernel takes a memory by.
#[derive(Clone, Copy)]
enum Side {
    Buffer,
    Texture,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Side::Buffer => "buffer",
            Side::Texture => "texture",
        }
    }
}

/// A picture's memory: the buffer, and the texture over it once it is made.
struct Memory {
    height: u32,
    buffer: Buffer,
    texture: Option<Texture>,
    /// Whether the texture reads and writes the buffer's bytes as they lie, and is no image of its
    /// own that they are copied into and back; `None` where the platform can't tell.
    in_place: Option<bool>,
}

impl Memory {
    /// The buffer alone, of a picture of `height` rows.
    fn buffer(gpu: &Gpu, height: u32) -> Result<Memory, NoWords> {
        Ok(Memory {
            height,
            buffer: private(gpu, picture_bytes(height))?,
            texture: None,
            in_place: None,
        })
    }

    /// The buffer with its texture made before anything is written.
    fn new(gpu: &Gpu, height: u32) -> Result<Memory, NoWords> {
        let mut memory = Memory::buffer(gpu, height)?;
        memory.lay_texture(gpu)?;
        Ok(memory)
    }

    /// Makes the texture over the buffer.
    fn lay_texture(&mut self, gpu: &Gpu) -> Result<(), NoWords> {
        let desc = gpu.platform.texture_descriptor(&TextureDesc {
            pixel_format: RGBA8_UNORM,
            width: u64::from(WIDTH),
            height: u64::from(self.height),
            usage: READ_WRITE,
            resource_options: Some(PRIVATE),
            ..TextureDesc::default()
        });
        let texture = (self
            .buffer
            .new_texture_for(gpu.by(), &desc, 0, u64::from(PITCH) * 4))
        .ok_or("the GPU makes no texture over a buffer of a picture's size")?;
        self.texture = Some(texture);
        self.in_place = (self.buffer).texture_lies_in_place(&desc, 0, u64::from(PITCH) * 4);
        Ok(())
    }

    /// What a kernel of its `side` binds of it: the buffer, or the texture.
    fn bound(&self, side: Side) -> (Option<&Buffer>, Option<&Texture>) {
        match side {
            Side::Buffer => (Some(&self.buffer), None),
            Side::Texture => (None, self.texture.as_ref()),
        }
    }
}

/// A buffer of `length` bytes of the GPU's own memory.
fn private(gpu: &Gpu, length: u64) -> Result<Buffer, NoWords> {
    (gpu.device.new_buffer_of_length(length, PRIVATE))
        .ok_or_else(|| format!("{LITTLE}: the GPU refused {} MiB of it", length >> 20).into())
}

/// Whether the check may run where the process may hold `room` bytes of the GPU's own memory.
fn fits(room: u64) -> Result<(), NoWords> {
    if room >= ROOM {
        return Ok(());
    }
    Err(format!(
        "{LITTLE}: {} MiB, and the check asks for {} MiB",
        room >> 20,
        ROOM >> 20
    )
    .into())
}

/// What the check works in.
struct Memories<'a> {
    gpu: &'a Gpu,
    picture: Memory,
    elsewhere: Buffer,
    /// A buffer nothing uses, for its address.
    small: Buffer,
}

impl Memories<'_> {
    fn new(gpu: &Gpu) -> Result<Memories<'_>, NoWords> {
        fits(gpu.device.own_memory_budget())?;
        Ok(Memories {
            gpu,
            picture: Memory::new(gpu, HEIGHT)?,
            elsewhere: private(gpu, ELSEWHERE)?,
            small: private(gpu, SMALL)?,
        })
    }

    /// The passes' answers. Where the GPU refuses memory on the way, what was read before stands.
    fn check(&self) -> Answer {
        let mut reads = Vec::new();
        if let Err(why) = self.passes(&mut reads) {
            reads.push(Read::none("", why));
        }
        Ok(reads)
    }

    /// A slow picture written and read once in fresh memory, each way with a buffer of its own,
    /// whose address the line says, right or wrong.
    ///
    /// Then three orders of making and writing, as a driver may lay memory out anew once a texture
    /// is made over it: a slow picture and one colour, each written the one way and read the other,
    /// both ways, the texture made first; one written before its texture is made; and one in the
    /// memory a buffer before it had. Then what a photo's blur does: the picture written as a
    /// buffer, blurred from its texture into another's, and read as that one's buffer.
    fn passes(&self, reads: &mut Vec<Read>) -> Result<(), NoWords> {
        for (height, (from, to)) in FRESH
            .into_iter()
            .zip([(Side::Buffer, Side::Texture), (Side::Texture, Side::Buffer)])
        {
            let memory = Memory::new(self.gpu, height)?;
            self.write(&memory, SLOW, from)?;
            let way = format!("fresh memory, {} to {}", from.name(), to.name());
            reads.push(self.read(&memory, SLOW, to, way.clone())?);
            let at = self.addresses(&memory);
            reads.push(Read::note(way, at));
        }
        for (picture, name, from, to) in [
            (SLOW, "slow colours", Side::Buffer, Side::Texture),
            (ONE_COLOR, "one colour", Side::Texture, Side::Buffer),
            (SLOW, "slow colours", Side::Texture, Side::Buffer),
            (ONE_COLOR, "one colour", Side::Buffer, Side::Texture),
        ] {
            self.write(&self.picture, picture, from)?;
            let way = format!("{name}, {} to {}", from.name(), to.name());
            reads.push(self.read(&self.picture, picture, to, way)?);
        }
        let mut late = Memory::buffer(self.gpu, HEIGHT)?;
        self.write(&late, SLOW, Side::Buffer)?;
        self.leave_the_cache()?;
        late.lay_texture(self.gpu)?;
        for to in [Side::Texture, Side::Buffer] {
            let way = format!(
                "buffer written before its texture was made, to {}",
                to.name()
            );
            reads.push(self.read(&late, SLOW, to, way)?);
        }
        let was = late.buffer.gpu_address();
        drop(late);
        let next = Memory::new(self.gpu, HEIGHT)?;
        let place = if next.buffer.gpu_address() == was {
            "a freed buffer's memory"
        } else {
            "a new buffer"
        };
        self.write(&next, ONE_COLOR, Side::Buffer)?;
        let way = format!("one colour in {place}, buffer to texture");
        reads.push(self.read(&next, ONE_COLOR, Side::Texture, way)?);
        self.write(&self.picture, SLOW, Side::Buffer)?;
        self.leave_the_cache()?;
        self.blur(&next)?;
        reads.push(self.read(&next, BLURRED, Side::Buffer, "blurred".to_owned())?);
        Ok(())
    }

    /// The first two passes in memory the GPU exports as a dma-buf and takes back, which its driver
    /// may keep as it is where it compresses its own. No picture of a guest's needs the answer, so
    /// the line says it as notes, which never turn it wrong.
    #[cfg(target_os = "linux")]
    fn imported(&self) -> Answer {
        let length = picture_bytes(HEIGHT);
        let mut memory = Memory {
            height: HEIGHT,
            buffer: reims_vgpu_vulkan::rt_platform::imported_back(
                &self.gpu.device,
                length,
                PRIVATE,
            )?,
            texture: None,
            in_place: None,
        };
        memory.lay_texture(self.gpu)?;
        let mut notes = Vec::new();
        for (picture, from, to) in [
            (SLOW, Side::Buffer, Side::Texture),
            (ONE_COLOR, Side::Texture, Side::Buffer),
        ] {
            self.write(&memory, picture, from)?;
            let read = self.read(&memory, picture, to, String::new())?;
            let way = format!("{} to {}", from.name(), to.name());
            notes.push(Read::note(way, super::verdict(&[read])));
        }
        notes.push(Read::note("", self.addresses(&memory)));
        Ok(notes)
    }

    /// Only Linux's drivers export a dma-buf.
    #[cfg(not(target_os = "linux"))]
    fn imported(&self) -> Answer {
        Err("this system has no dma-buf".into())
    }

    /// `picture`'s facts, as the kernels take them.
    fn facts(&self, picture: u32) -> Result<Buffer, NoWords> {
        self.gpu.words(&[PITCH, picture, WIDTH])
    }

    /// Runs `kernel` over `rows` rows of `width` texels, in a command buffer of its own.
    fn run(
        &self,
        kernel: &str,
        bound: &Bound<'_>,
        (width, rows): (u32, u32),
    ) -> Result<(), NoWords> {
        let grid = MtlSize::new(u64::from(width), u64::from(rows), 1);
        (self.gpu).run_kernel(kernel, bound, (grid, MtlSize::new(16, 16, 1)))
    }

    /// Runs the kernel of `name` that takes a memory by its `side`, over `memory`, which holds
    /// `picture` or is to; it writes what it finds into `answer`, where there is one.
    fn take(
        &self,
        name: &str,
        (memory, side): (&Memory, Side),
        picture: u32,
        answer: Option<&Buffer>,
    ) -> Result<(), NoWords> {
        let facts = self.facts(picture)?;
        let (buffer, texture) = memory.bound(side);
        let mut buffers = vec![(1, &facts)];
        buffers.extend(buffer.map(|buffer| (0, buffer)));
        buffers.extend(answer.map(|answer| (2, answer)));
        let textures: Vec<(u64, &Texture)> =
            texture.map(|texture| (0, texture)).into_iter().collect();
        let bound = Bound {
            buffers: &buffers,
            textures: &textures,
            ..Bound::default()
        };
        let kernel = format!("one_memory_{name}_{}", side.name());
        self.run(&kernel, &bound, (WIDTH, memory.height))
    }

    /// Writes `picture` into `memory` as its `side`.
    fn write(&self, memory: &Memory, picture: u32, side: Side) -> Result<(), NoWords> {
        self.take("write", (memory, side), picture, None)
    }

    /// Writes noise elsewhere, so that the GPU's cache holds nothing of what was written before.
    fn leave_the_cache(&self) -> Result<(), NoWords> {
        let facts = self.facts(SLOW)?;
        let bound = Bound {
            buffers: &[(0, &self.elsewhere), (1, &facts)],
            ..Bound::default()
        };
        self.run(
            "one_memory_write_elsewhere",
            &bound,
            (PITCH, ELSEWHERE_ROWS),
        )
    }

    /// Blurs the picture's texture into `to`'s.
    fn blur(&self, to: &Memory) -> Result<(), NoWords> {
        let facts = self.facts(SLOW)?;
        let textures: Vec<(u64, &Texture)> = (0..)
            .zip([&self.picture.texture, &to.texture].into_iter().flatten())
            .collect();
        let bound = Bound {
            buffers: &[(1, &facts)],
            textures: &textures,
            ..Bound::default()
        };
        self.run("one_memory_blur", &bound, (WIDTH, HEIGHT))
    }

    /// What the check says, by `way`, of `memory` read as its `side`, which must hold `picture`,
    /// once it left the cache.
    fn read(
        &self,
        memory: &Memory,
        picture: u32,
        side: Side,
        way: String,
    ) -> Result<Read, NoWords> {
        self.leave_the_cache()?;
        let mut words = vec![0, u32::MAX];
        words.resize(7 + 3 * LISTED, 0);
        let answer = self.gpu.words(&words)?;
        self.take("read", (memory, side), picture, Some(&answer))?;
        let found = self.gpu.read(&answer, words.len());
        Ok(match self.said(memory, &found) {
            None => Read::new(way, vec![0], found.into_iter().take(1).collect()),
            Some(said) => Read::none(way, NoWords::Wrong(said)),
        })
    }

    /// What `found`, a kernel's `OneMemoryWrong`, says of `memory`'s wrong texels; `None` where it
    /// counts none.
    fn said(&self, memory: &Memory, found: &[u32]) -> Option<String> {
        let &[count, first, last, a, b, c, d, ref some @ ..] = found else {
            return None;
        };
        if count == 0 {
            return None;
        }
        let listed = usize::try_from(count).unwrap_or(LISTED).min(LISTED);
        let example = match some.chunks(3).take(listed).min() {
            Some(&[place, expected, got]) => format!(
                "row {} column {}: expected {expected:#010x}, got {got:#010x}",
                place / PITCH,
                place % PITCH
            ),
            _ => String::new(),
        };
        Some(format!(
            "{count} of {} texels, in rows {} to {}, {a} {b} {c} {d} in each 64 bytes of 256, one \
             in {example} ({})",
            WIDTH * memory.height,
            first / PITCH,
            last / PITCH,
            self.addresses(memory),
        ))
    }

    /// Whether `memory`'s texture lies in place, and the memory's type and its GPU address beside a
    /// small buffer's, which tell which of a driver's mappings of its memory each lies in.
    fn addresses(&self, memory: &Memory) -> String {
        format!(
            "{}, memory type {}, at {:#x}, a small buffer at {:#x}",
            match memory.in_place {
                Some(true) => "in place",
                Some(false) => "copied",
                None => "in place or copied",
            },
            self.gpu.device.rt().memory_types().private,
            memory.buffer.gpu_address(),
            self.small.gpu_address(),
        )
    }
}

#[cfg(test)]
mod tests;
