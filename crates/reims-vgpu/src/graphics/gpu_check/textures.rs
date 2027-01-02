//! The checks of textures: texels the CPU wrote, copied into a texture of each kind a guest's
//! pictures come in, and read back by a kernel that samples it, by a draw that samples it, and by
//! a copy out; and, for the formats whose rows a buffer holds, the same of a linear texture over
//! the buffer. Each of two pictures: noise, and flat squares, which a GPU's memory compression
//! takes, so a fault of it shows in one of them alone.

use reims_vgpu_vulkan::core::platform::render::RenderCmd;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::core::platform::types::{ClearColor, MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::platform::values::{
    AttachmentDesc, ColorAttachmentDesc, RenderFields, RenderPassDesc, TextureDesc,
};

use super::gpu::{Bound, Buffer, Gpu, PRIVATE, Texture, copy_in, copy_out, words_of};
use super::{Answer, Check, Read};

/// The textures' width and height.
const SIDE: u32 = 128;
/// The side of a flat square of the compressible picture.
const SQUARE: u32 = 16;

/// `MTLTextureUsageShaderRead` and `MTLTextureUsageRenderTarget`.
const SHADER_READ: u64 = 1;
const RENDER_TARGET: u64 = 4;
/// `MTLPixelFormatRG32Uint`, a draw's answer: two words a texel.
const RG32_UINT: u64 = 103;
/// `MTLPrimitiveTypeTriangle`.
const TRIANGLE: u64 = 3;
/// A linear texture's rows' alignment, which every GPU's fits.
const ROW_ALIGNMENT: u64 = 256;

/// A texel's channels, as the shaders answer them: red, green, blue, alpha.
type Codes = [u32; 4];

/// How a format holds texels.
#[derive(Clone, Copy)]
enum Packing {
    /// A texel's bytes, from its colour's 32 bits of noise, and its codes.
    Texel(fn(u32) -> (Vec<u8>, Codes)),
    /// A 4 by 4 block's bytes, from 32 bits of noise, and its texels' codes.
    Block(fn(u32) -> (Vec<u8>, [Codes; 16])),
}

/// A pixel format checked.
struct Format {
    name: &'static str,
    /// Its `MTLPixelFormat`.
    metal: u64,
    /// What a channel's value times gives its code; 0 where the code is the value's half bits.
    scale: [f32; 4],
    packing: Packing,
}

static FORMATS: [Format; 11] = [
    Format {
        name: "r8",
        metal: 10,
        scale: [255.0; 4],
        packing: Packing::Texel(|n| (vec![byte(n, 0)], [code(n, 0), 0, 0, 255])),
    },
    Format {
        name: "rg8",
        metal: 30,
        scale: [255.0; 4],
        packing: Packing::Texel(|n| {
            (
                vec![byte(n, 0), byte(n, 1)],
                [code(n, 0), code(n, 1), 0, 255],
            )
        }),
    },
    Format {
        name: "r16",
        metal: 20,
        scale: [65535.0; 4],
        packing: Packing::Texel(|n| {
            let bytes = vec![byte(n, 0), byte(n, 1)];
            (bytes, [n & 0xffff, 0, 0, 0xffff])
        }),
    },
    Format {
        name: "rgba8",
        metal: 70,
        scale: [255.0; 4],
        packing: Packing::Texel(|n| {
            let codes = [code(n, 0), code(n, 1), code(n, 2), code(n, 3)];
            (n.to_le_bytes().to_vec(), codes)
        }),
    },
    Format {
        name: "bgra8",
        metal: 80,
        scale: [255.0; 4],
        packing: Packing::Texel(|n| {
            let codes = [code(n, 2), code(n, 1), code(n, 0), code(n, 3)];
            (n.to_le_bytes().to_vec(), codes)
        }),
    },
    Format {
        name: "bgr10a2",
        metal: 94,
        scale: [1023.0, 1023.0, 1023.0, 3.0],
        packing: Packing::Texel(|n| {
            let codes = [n >> 20 & 0x3ff, n >> 10 & 0x3ff, n & 0x3ff, n >> 30];
            (n.to_le_bytes().to_vec(), codes)
        }),
    },
    Format {
        name: "rgba16float",
        metal: 115,
        scale: [0.0; 4],
        packing: Packing::Texel(|n| {
            // Halves from 0.5 to below 8, of any mantissa.
            let half = |of: u32| 0x3800 | (of & 0xfff);
            let codes = [half(n), half(n >> 6), half(n >> 13), half(n >> 20)];
            let bytes = (codes.iter())
                .flat_map(|code| [byte(*code, 0), byte(*code, 1)])
                .collect();
            (bytes, codes)
        }),
    },
    Format {
        name: "bc1",
        metal: 130,
        scale: [255.0; 4],
        packing: Packing::Block(|n| {
            let ([r0, g0, b0], [r1, g1, b1], block) = bc1_color(n);
            let texel = |i: u32| {
                if n >> (i + 8) & 1 == 0 {
                    [r0, g0, b0, 255]
                } else {
                    [r1, g1, b1, 255]
                }
            };
            (block.to_vec(), block_of(texel))
        }),
    },
    Format {
        name: "bc3",
        metal: 134,
        scale: [255.0; 4],
        packing: Packing::Block(|n| {
            let ([r0, g0, b0], [r1, g1, b1], color) = bc1_color(n);
            // The alpha block: two ends, and three bits a texel, 0 or 1, which are the ends.
            let ends = [code(n, 3) | 1, code(n, 1) & 0xfe];
            let bits = (0..16u32).fold(0u64, |bits, i| {
                bits | u64::from(n >> (i + 8) & 1) << (3 * i)
            });
            let mut block = vec![byte(ends[0], 0), byte(ends[1], 0)];
            block.extend(bits.to_le_bytes().iter().take(6));
            block.extend(color);
            let texel = |i: u32| {
                if n >> (i + 8) & 1 == 0 {
                    [r0, g0, b0, ends[0]]
                } else {
                    [r1, g1, b1, ends[1]]
                }
            };
            (block, block_of(texel))
        }),
    },
    Format {
        name: "bc7",
        metal: 152,
        scale: [255.0; 4],
        packing: Packing::Block(bc7),
    },
    Format {
        name: "astc4x4",
        metal: 204,
        scale: [255.0; 4],
        packing: Packing::Block(|n| {
            // A void-extent block: one colour, 16 bits a channel, 257 times its 8-bit code.
            let codes = [code(n, 0), code(n, 1), code(n, 2), code(n, 3)];
            let mut block = vec![0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
            for of in codes {
                block.extend([byte(of, 0), byte(of, 0)]);
            }
            (block, block_of(|_| codes))
        }),
    },
];

/// Byte `at` of `n`.
fn byte(n: u32, at: usize) -> u8 {
    let [a, b, c, d] = n.to_le_bytes();
    match at {
        0 => a,
        1 => b,
        2 => c,
        _ => d,
    }
}

/// Byte `at` of `n`, as a code.
fn code(n: u32, at: usize) -> u32 {
    u32::from(byte(n, at))
}

/// Each texel's codes of a block, in its rows' order.
fn block_of(texel: impl Fn(u32) -> Codes) -> [Codes; 16] {
    let mut codes = [[0; 4]; 16];
    for (i, of) in (0u32..).zip(&mut codes) {
        *of = texel(i);
    }
    codes
}

/// A BC1 block whose texels are its two ends alone, which every decoder answers exactly: each
/// channel of an end 0 or full, the first the larger, and bit `i + 8` of `n` picking texel `i`'s.
fn bc1_color(n: u32) -> ([u32; 3], [u32; 3], [u8; 8]) {
    // The larger end has red, the other none.
    let ends = [n & 3 | 4, n >> 2 & 3];
    let full = |end: u32, bit: u32| if end >> bit & 1 == 1 { 255 } else { 0 };
    let of = |end: u32| [full(end, 2), full(end, 1), full(end, 0)];
    let packed = |end: u32| {
        let channel = |bit: u32, most: u32| if end >> bit & 1 == 1 { most } else { 0 };
        channel(2, 31) << 11 | channel(1, 63) << 5 | channel(0, 31)
    };
    let [first, second] = ends;
    let bits = (0..16u32).fold(0u32, |bits, i| bits | (n >> (i + 8) & 1) << (2 * i));
    let mut block = [0; 8];
    let colors = packed(first) | packed(second) << 16;
    for (to, from) in block
        .iter_mut()
        .zip([colors, bits].iter().flat_map(|w| w.to_le_bytes()))
    {
        *to = from;
    }
    (of(first), of(second), block)
}

/// A BC7 block of mode 6 whose texels are its two ends alone: seven bits a channel and one below
/// them for each end, and four bits a texel, 0 or 15, the first texel's three, as its top bit is
/// always 0.
fn bc7(n: u32) -> (Vec<u8>, [Codes; 16]) {
    let end = |seed: u32| -> Codes {
        let low = seed & 1;
        [seed, seed >> 5, seed >> 11, seed >> 17].map(|of| (of & 0x7f) << 1 | low)
    };
    let ends = [end(n), end(n.rotate_left(13) ^ 0x5a5a)];
    let mut bits = 1u128 << 6;
    let mut at = 7;
    let mut put = |value: u32, count: u32| {
        bits |= u128::from(value) << at;
        at += count;
    };
    let [first, second] = ends;
    for (a, b) in first.iter().zip(&second) {
        put(a >> 1, 7);
        put(b >> 1, 7);
    }
    let [low, ..] = first;
    put(low & 1, 1);
    let [low, ..] = second;
    put(low & 1, 1);
    let picks = |i: u32| i != 0 && n >> (i + 8) & 1 == 1;
    for i in 0..16 {
        let index = if picks(i) { 15 } else { 0 };
        put(index, if i == 0 { 3 } else { 4 });
    }
    let texel = |i: u32| if picks(i) { second } else { first };
    (bits.to_le_bytes().to_vec(), block_of(texel))
}

/// A picture's 32 bits of noise at column `x` and row `y`, of texels or blocks.
#[derive(Clone, Copy)]
enum Picture {
    Noise,
    Squares,
}

impl Picture {
    fn name(self) -> &'static str {
        match self {
            Picture::Noise => "noise",
            Picture::Squares => "squares",
        }
    }

    /// The noise at `(x, y)`, `square` of them in a flat square's side.
    fn at(self, (x, y): (u32, u32), square: u32) -> u32 {
        let (x, y) = match self {
            Picture::Noise => (x, y),
            Picture::Squares => (x / square, y / square),
        };
        let mut n = x.wrapping_mul(0x9e37_79b1) ^ y.wrapping_mul(0x85eb_ca77) ^ 0x27d4_eb2f;
        n = (n ^ n >> 15).wrapping_mul(0x2c1b_3c6d);
        n = (n ^ n >> 12).wrapping_mul(0x297a_2d39);
        n ^ n >> 15
    }
}

/// `format`'s texture of `picture`: its rows' bytes, `pitch` apart, the pitch and the rows, and
/// the words a shader answers of its texels.
struct Texels {
    bytes: Vec<u8>,
    pitch: u64,
    codes: Vec<u32>,
}

impl Texels {
    fn new(format: &Format, picture: Picture) -> Texels {
        let mut rows: Vec<Vec<u8>> = Vec::new();
        let side = usize::try_from(SIDE).unwrap_or(0);
        let mut codes = vec![[0u32; 4]; side * side];
        let mut put = |x: u32, y: u32, of: Codes| {
            if let Some(to) = codes.get_mut(usize::try_from(y * SIDE + x).unwrap_or(usize::MAX)) {
                *to = of;
            }
        };
        match format.packing {
            Packing::Texel(texel) => {
                for y in 0..SIDE {
                    let mut row = Vec::new();
                    for x in 0..SIDE {
                        let (bytes, of) = texel(picture.at((x, y), SQUARE));
                        row.extend(bytes);
                        put(x, y, of);
                    }
                    rows.push(row);
                }
            }
            Packing::Block(block) => {
                for y in 0..SIDE / 4 {
                    let mut row = Vec::new();
                    for x in 0..SIDE / 4 {
                        let (bytes, of) = block(picture.at((x, y), SQUARE / 4));
                        row.extend(bytes);
                        for (i, of) in (0..).zip(of) {
                            put(x * 4 + i % 4, y * 4 + i / 4, of);
                        }
                    }
                    rows.push(row);
                }
            }
        }
        let row = u64::try_from(rows.first().map_or(0, Vec::len)).unwrap_or(0);
        let pitch = row.next_multiple_of(ROW_ALIGNMENT);
        let padded = usize::try_from(pitch).unwrap_or(0);
        for row in &mut rows {
            row.resize(padded, 0);
        }
        Texels {
            bytes: rows.concat(),
            pitch,
            codes: (codes.iter())
                .flat_map(|&[r, g, b, a]| [r | g << 16, b | a << 16])
                .collect(),
        }
    }

    /// `bytes`, a copy out of the texture, without what its rows' ends hold past their texels.
    fn texels_of(&self, row: usize, bytes: &[u8]) -> Vec<u32> {
        let pitch = usize::try_from(self.pitch).unwrap_or(usize::MAX);
        let rows = bytes.chunks(pitch.max(1));
        let texels: Vec<u8> = rows.flat_map(|of| of.iter().take(row).copied()).collect();
        words_of(&texels)
    }
}

pub(super) fn checks() -> Vec<Check> {
    (FORMATS.iter())
        .map(|format| Check::new(format!("texture-{}", format.name), |gpu| check(gpu, format)))
        .collect()
}

/// Reads `format`'s texture of each picture in every way (the module doc).
fn check(gpu: &Gpu, format: &'static Format) -> Answer {
    let desc = TextureDesc {
        pixel_format: format.metal,
        width: u64::from(SIDE),
        height: u64::from(SIDE),
        usage: SHADER_READ,
        resource_options: Some(PRIVATE),
        ..TextureDesc::default()
    };
    let mut reads = Vec::new();
    for picture in [Picture::Noise, Picture::Squares] {
        let texels = Texels::new(format, picture);
        let source = gpu.bytes(&texels.bytes)?;
        let tiled = gpu.texture(&desc)?;
        let name = picture.name();
        reads.extend(read(gpu, format, &texels, (&source, &tiled, true), name)?);
        if matches!(format.packing, Packing::Texel(_)) {
            let desc = TextureDesc {
                resource_options: Some(0),
                ..desc
            };
            let desc = reims_vgpu_vulkan::core::platform::Platform::texture_descriptor(
                &*gpu.platform,
                &desc,
            );
            let name = format!("{name} linear");
            match source.new_texture_for(gpu.by(), &desc, 0, texels.pitch) {
                Some(linear) => {
                    reads.extend(read(
                        gpu,
                        format,
                        &texels,
                        (&source, &linear, false),
                        &name,
                    )?);
                }
                None => reads.push(Read::none(name, "the GPU makes no such texture")),
            }
        }
    }
    Ok(reads)
}

/// Reads `texture`, which holds `texels`, or takes them from `source` first where `copied`, by a
/// kernel, by a draw and by a copy out.
fn read(
    gpu: &Gpu,
    format: &Format,
    texels: &Texels,
    (source, texture, copied): (&Buffer, &Texture, bool),
    name: &str,
) -> Answer {
    let side = u64::from(SIDE);
    let size = texels.bytes.len();
    let image = u64::try_from(size).unwrap_or(0);
    let answer = texels.codes.len() * 4;
    let (sampled, drawn, out) = (gpu.shared(answer)?, gpu.shared(answer)?, gpu.shared(size)?);
    let mut codes: Vec<u32> = format.scale.iter().map(|scale| scale.to_bits()).collect();
    // The struct's size is a multiple of its float4's 16 bytes.
    codes.extend([SIDE, 0, 0, 0]);
    let codes = gpu.words(&codes)?;
    let target = gpu.texture(&TextureDesc {
        pixel_format: RG32_UINT,
        width: side,
        height: side,
        usage: RENDER_TARGET,
        resource_options: Some(PRIVATE),
        ..TextureDesc::default()
    })?;
    let pipeline = gpu.render_pipeline(
        "whole_vertex",
        "texture_codes_drawn",
        RenderFields {
            colors: vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: RG32_UINT,
                    ..ColorAttachmentDesc::default()
                },
            )],
            ..RenderFields::default()
        },
    )?;
    gpu.run(|cb| {
        if copied {
            gpu.blit(cb, vec![copy_in(source, (texels.pitch, image), texture)])?;
        }
        gpu.compute(cb, false, |encoder| {
            let bound = Bound {
                buffers: &[(0, &sampled), (1, &codes)],
                textures: &[(0, texture)],
                ..Bound::default()
            };
            let grid = (MtlSize::new(side, side, 1), MtlSize::new(8, 8, 1));
            gpu.dispatch(encoder, "texture_codes", &bound, grid)
        })?;
        let color = AttachmentDesc {
            clear: ClearColor::default(),
            ..AttachmentDesc::color(&target)
        };
        let draw = [
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&pipeline),
            },
            RenderCmd::SetFragmentTexture {
                texture: Some(texture),
                index: 0,
            },
            RenderCmd::SetFragmentBuffer {
                buffer: Some(&codes),
                offset: 0,
                index: 1,
            },
            RenderCmd::primitives(TRIANGLE, 0, 3),
        ];
        gpu.render(cb, &RenderPassDesc::of_color(color), &draw)?;
        let origin = MtlOrigin::new(0, 0, 0);
        let whole = |texture, buffer, pitch, image| {
            copy_out(
                texture,
                (0, origin),
                (side, side),
                (buffer, 0, pitch, image),
            )
        };
        gpu.blit(
            cb,
            vec![
                whole(&target, &drawn, side * 8, side * side * 8),
                whole(texture, &out, texels.pitch, image),
            ],
        )
    })?;
    let words = texels.codes.len();
    let row = row_bytes(format);
    Ok(vec![
        Read::new(
            format!("{name} in a kernel"),
            texels.codes.clone(),
            gpu.read(&sampled, words),
        ),
        Read::new(
            format!("{name} in a draw"),
            texels.codes.clone(),
            gpu.read(&drawn, words),
        ),
        Read::new(
            format!("{name} copied out"),
            texels.texels_of(row, &texels.bytes),
            texels.texels_of(row, &gpu.read_bytes(&out, size)),
        ),
    ])
}

/// The bytes of a row of `format`'s texels, or of its blocks.
fn row_bytes(format: &Format) -> usize {
    let side = usize::try_from(SIDE).unwrap_or(0);
    match format.packing {
        Packing::Texel(texel) => texel(0).0.len() * side,
        Packing::Block(block) => block(0).0.len() * (side / 4),
    }
}
