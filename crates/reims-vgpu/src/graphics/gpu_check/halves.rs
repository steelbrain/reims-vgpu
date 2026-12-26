//! The checks of half precision, on the operations an app icon's drawing in a macOS guest is made
//! of, which draws its lights, edges and gradients in halves: multiply-adds, divides and roots of
//! values down to 2^-10, clamps, mixes and dots of values over 1; the same by a kernel into a
//! buffer and by a draw into an RGBA16Float texture; and lights over 1 blended over each other in
//! such a texture.
//!
//! The answers are worked out here in doubles. A GPU rounds, contracts a multiply and an add, and
//! may take a half under 2^-14 as 0, each in its own way, so a half is right within a few units in
//! the last place ([`Near`]): what the checks find is a GPU whose halves are wrong, a NaN, an
//! infinity or another number, not one that rounds.

use reims_vgpu_vulkan::core::platform::render::RenderCmd;
use reims_vgpu_vulkan::core::platform::types::{ClearColor, MtlOrigin, MtlSize};
use reims_vgpu_vulkan::core::platform::values::{
    AttachmentDesc, ColorAttachmentDesc, RenderFields, RenderPassDesc, TextureDesc,
};

use super::super::decode::half_to_f32;
use super::gpu::{Bound, Buffer, Gpu, PRIVATE, RenderPipeline, Texture, copy_out};
use super::{Answer, Check, Near, NoWords, Read};

/// `MTLPixelFormatRGBA16Float`, and a texel's bytes.
const RGBA16_FLOAT: u64 = 115;
const TEXEL: u64 = 8;
/// `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`.
const TARGET_READ: u64 = 5;
/// `MTLLoadActionClear` and `MTLStoreActionStore`.
const CLEAR: u32 = 2;
const STORE: u32 = 1;
/// `MTLPrimitiveTypeTriangle`.
const TRIANGLE: u64 = 3;
/// `MTLBlendFactorOne` and `MTLBlendFactorOneMinusSourceAlpha`.
const ONE: u64 = 1;
const ONE_MINUS_SOURCE_ALPHA: u64 = 5;

/// The least divisor and root, 2^-10: `HALF_FLOOR` in the shaders.
const FLOOR: f64 = 1.0 / 1024.0;

/// How many units in the last place an operation's half may be off. Metal and Vulkan round an add
/// and a multiply right and leave a divide or a root three at most; one more is for the product
/// that is rounded before it is added.
const OPERATION: f64 = 4.0;
/// And a blended pixel's, which some thirty operations made.
const BLENDED: f64 = 16.0;

/// The inputs an operation is checked with, four of each in a half4.
const INPUTS: u32 = 1024;
/// The blended picture's width and height.
const SIDE: u32 = 128;

/// The four halves of a half4 as doubles.
type Lanes = [f64; 4];

pub(super) fn checks() -> Vec<Check> {
    vec![
        Check::new("half-arithmetic", arithmetic),
        Check::new("half-blending", blending),
    ]
}

/// A half4's lanes, each `lane` of its place.
fn lanes(lane: impl Fn(usize) -> Near) -> [Near; 4] {
    std::array::from_fn(lane)
}

/// `value` within [`OPERATION`] units of the size `of` what it was worked out from.
fn near(value: f64, of: f64) -> Near {
    Near::new(value, OPERATION, of)
}

/// `a.x * b.x + a.y * b.y`, and the size of it.
fn dot(a: [f64; 2], b: [f64; 2]) -> Near {
    let [x, y] = [a[0] * b[0], a[1] * b[1]];
    near(x + y, x.abs() + y.abs())
}

/// What an operation of the shaders' `half_operation` answers of its `a`, `b` and `c`.
type Operation = fn(Lanes, Lanes, Lanes) -> [Near; 4];

/// The operations, in the order of `half_operation`'s cases.
static OPERATIONS: [(&str, Operation); 14] = [
    ("add", |a, b, _| {
        lanes(|i| near(a[i] + b[i], a[i].abs() + b[i].abs()))
    }),
    ("multiply", |a, b, _| {
        lanes(|i| near(a[i] * b[i], a[i] * b[i]))
    }),
    ("multiply-add", |a, b, c| {
        lanes(|i| near(a[i] * b[i] + c[i], (a[i] * b[i]).abs() + c[i].abs()))
    }),
    ("fma", |a, b, c| {
        lanes(|i| near(a[i] * b[i] + c[i], (a[i] * b[i]).abs() + c[i].abs()))
    }),
    ("divide", |a, b, _| {
        lanes(|i| {
            let quotient = a[i] / b[i].abs().max(FLOOR);
            near(quotient, quotient)
        })
    }),
    ("square root", |a, _, _| {
        lanes(|i| near(a[i].abs().sqrt(), a[i].abs().sqrt()))
    }),
    ("reciprocal root", |a, _, _| {
        lanes(|i| {
            let root = 1.0 / a[i].abs().max(FLOOR).sqrt();
            near(root, root)
        })
    }),
    ("saturate", |a, b, _| {
        lanes(|i| {
            let saturated = (a[i] * b[i]).clamp(0.0, 1.0);
            near(saturated, saturated)
        })
    }),
    ("clamp", |a, b, c| {
        lanes(|i| {
            let clamped = a[i].max(b[i].min(c[i])).min(b[i].max(c[i]));
            near(clamped, clamped)
        })
    }),
    ("mix", |a, b, c| {
        lanes(|i| {
            let mixed = a[i] + (b[i] - a[i]) * c[i].clamp(0.0, 1.0);
            near(mixed, a[i].abs() + b[i].abs())
        })
    }),
    ("smooth step", |a, _, c| {
        lanes(|i| {
            let t = c[i].clamp(0.0, 1.0);
            near(a[i] * (t * t * (3.0 - 2.0 * t)), a[i])
        })
    }),
    ("dot", |a, b, c| {
        [
            dot([a[0], a[1]], [b[2], b[3]]),
            dot([a[2], a[3]], [b[0], b[1]]),
            dot([a[1], a[0]], [c[0], c[1]]),
            dot([b[3], b[2]], [c[2], c[3]]),
        ]
    }),
    ("from float", |a, b, _| {
        lanes(|i| near(a[i] * b[i], a[i] * b[i]))
    }),
    ("un-premultiply", |a, b, _| {
        let alpha = b[3].abs().clamp(FLOOR, 1.0);
        lanes(|i| {
            let of = if i == 3 { alpha } else { a[i] / alpha };
            near(of, of)
        })
    }),
];

/// Column `column`'s inputs as the shaders' `HalfInputs` holds them, `a`, `b` and `c`: halves of
/// either sign from 2^-10 to below 16, one in eight a 0 or a 1.
fn inputs(column: u32) -> [[u16; 4]; 3] {
    let half = |lane: usize| {
        let lane = u32::try_from(lane).unwrap_or(0);
        let mut n = (column * 12 + lane + 1).wrapping_mul(0x9e37_79b9);
        n = (n ^ n >> 15).wrapping_mul(0x85eb_ca77);
        n ^= n >> 13;
        let of = match n >> 28 {
            0 => 0,
            1 => 0x3c00,
            _ => (5 + (n >> 11 & 0x3fff) % 14) << 10 | n & 0x3ff | (n >> 27 & 1) << 15,
        };
        u16::try_from(of).unwrap_or(0)
    };
    std::array::from_fn(|of| std::array::from_fn(|lane| half(of * 4 + lane)))
}

/// Every operation of every input: by a kernel, which writes a buffer, and by a draw into an
/// RGBA16Float texture, which holds an input a column and an operation a row.
fn arithmetic(gpu: &Gpu) -> Answer {
    let rows = u32::try_from(OPERATIONS.len()).unwrap_or(0);
    let columns: Vec<_> = (0..INPUTS).map(inputs).collect();
    let bytes: Vec<u8> = (columns.iter().flatten().flatten())
        .flat_map(|half| half.to_le_bytes())
        .collect();
    let inputs = gpu.bytes(&bytes)?;
    let size = (u64::from(INPUTS), u64::from(rows));
    let words = usize::try_from(INPUTS * rows).unwrap_or(0) * 2;

    let computed = gpu.shared(words * 4)?;
    let width = gpu.words(&[INPUTS])?;
    let bound = Bound {
        buffers: &[(0, &inputs), (1, &computed), (2, &width)],
        ..Bound::default()
    };
    let grid = (MtlSize::new(size.0, size.1, 1), MtlSize::new(64, 1, 1));
    gpu.run_kernel("half_operations", &bound, grid)?;

    let target = target(gpu, size)?;
    let drawn = gpu.shared(words * 4)?;
    let pipeline = pipeline(gpu, "half_operations_drawn", ColorAttachmentDesc::default())?;
    draw(gpu, (&target, size), &pipeline, &[&inputs], &drawn)?;

    let doubles = |of: &[u16; 4]| of.map(|half| f64::from(half_to_f32(half)));
    let mut reads = Vec::new();
    for (way, out) in [("in a kernel", &computed), ("in a draw", &drawn)] {
        let got = halves_of(&gpu.read(out, words));
        let mut rows = got.chunks(columns.len() * 4);
        for (name, operation) in &OPERATIONS {
            let expected = (columns.iter())
                .flat_map(|[a, b, c]| operation(doubles(a), doubles(b), doubles(c)))
                .collect();
            let got = rows.next().unwrap_or_default().to_vec();
            reads.push(Read::halves(format!("{name} {way}"), expected, got));
        }
    }
    Ok(reads)
}

/// A light over 1 with a soft edge, as the shaders' `HalfLight` holds it.
struct Light {
    /// The column its edge is at, a whole number of eighths, and how fast it grows to the right,
    /// a quarter of a pixel or as much less than 0: each far of the edge is a half as it is.
    edge: f32,
    slope: f32,
    /// How bright it is at the picture's corners.
    gain: f32,
    /// Its colour, not premultiplied.
    color: [f32; 4],
}

static LIGHTS: [Light; 6] = [
    Light {
        edge: 9.25,
        slope: 0.25,
        gain: 1.5,
        color: [0.125, 0.5, 1.0, 1.0],
    },
    Light {
        edge: 101.5,
        slope: -0.25,
        gain: 4.0,
        color: [1.5, 1.25, 0.75, 0.5],
    },
    Light {
        edge: 40.125,
        slope: 0.25,
        gain: 0.5,
        color: [2.0, 0.25, 0.125, 0.75],
    },
    Light {
        edge: 77.0,
        slope: -0.25,
        gain: 2.0,
        color: [1.0, 1.0, 1.0, 0.25],
    },
    Light {
        edge: 55.625,
        slope: 0.25,
        gain: 8.0,
        color: [0.0, 1.0, 0.5, 0.125],
    },
    Light {
        edge: 120.0,
        slope: -0.25,
        gain: 1.0,
        color: [1.125, 1.125, 1.125, 0.375],
    },
];

impl Light {
    /// Its bytes, as `HalfLight` lays them out.
    fn words(&self) -> Vec<u32> {
        let mut words = vec![self.edge, self.slope, self.gain, 0.0];
        words.extend(self.color);
        words.into_iter().map(f32::to_bits).collect()
    }

    /// What it draws into the pixel at `x` and `y`: the shaders' `half_light`, in doubles.
    fn at(&self, x: u32, y: u32) -> Lanes {
        let middle = |of: u32| f64::from(of) + 0.5;
        let far = (middle(x) - f64::from(self.edge)) * f64::from(self.slope);
        let cover = (far / f64::from(self.slope).abs() + 0.5).clamp(0.0, 1.0);
        let across = [x, y].map(|of| middle(of) / 64.0 - 1.0);
        let light = (across.iter().map(|of| of * of).sum::<f64>() * 0.5).max(FLOOR);
        let shade = light * light * (3.0 - 2.0 * light);
        let gain = 0.25 + (f64::from(self.gain) - 0.25) * shade;
        let bright = gain / light.sqrt();
        let [red, green, blue, alpha] = self.color.map(f64::from);
        let alpha = alpha * cover;
        [red, green, blue]
            .map(|of| of * bright * alpha)
            .into_iter()
            .chain([alpha])
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_default()
    }
}

/// Six lights over each other in an RGBA16Float texture, read back by a kernel that reads halves
/// and copied out.
fn blending(gpu: &Gpu) -> Answer {
    let size = (u64::from(SIDE), u64::from(SIDE));
    let words = usize::try_from(SIDE * SIDE).unwrap_or(0) * 2;
    let target = target(gpu, size)?;
    let over = ColorAttachmentDesc {
        blending_enabled: true,
        source_rgb_blend_factor: ONE,
        source_alpha_blend_factor: ONE,
        destination_rgb_blend_factor: ONE_MINUS_SOURCE_ALPHA,
        destination_alpha_blend_factor: ONE_MINUS_SOURCE_ALPHA,
        ..ColorAttachmentDesc::default()
    };
    let pipeline = pipeline(gpu, "half_light", over)?;
    let lights = (LIGHTS.iter())
        .map(|light| gpu.words(&light.words()))
        .collect::<Result<Vec<_>, _>>()?;
    let copied = gpu.shared(words * 4)?;
    let lights: Vec<&Buffer> = lights.iter().collect();
    draw(gpu, (&target, size), &pipeline, &lights, &copied)?;

    let read = gpu.shared(words * 4)?;
    let width = gpu.words(&[SIDE])?;
    let bound = Bound {
        buffers: &[(0, &read), (1, &width)],
        textures: &[(0, &target)],
        ..Bound::default()
    };
    let grid = (MtlSize::new(size.0, size.1, 1), MtlSize::new(8, 8, 1));
    gpu.run_kernel("half_texels", &bound, grid)?;

    let mut expected = Vec::new();
    for (x, y) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y))) {
        let mut pixel = Lanes::default();
        for light in &LIGHTS {
            let over = light.at(x, y);
            let through = 1.0 - over[3];
            for (under, over) in pixel.iter_mut().zip(over) {
                *under = *under * through + over;
            }
        }
        expected.extend(pixel.map(|of| Near::new(of, BLENDED, of)));
    }
    let reads = [("in a kernel", &read), ("copied out", &copied)];
    Ok((reads.iter())
        .map(|(way, out)| Read::halves(*way, expected.clone(), halves_of(&gpu.read(out, words))))
        .collect())
}

/// Each word's two halves' bits, the lower first.
fn halves_of(words: &[u32]) -> Vec<u16> {
    (words.iter())
        .flat_map(|word| {
            let [a, b, c, d] = word.to_le_bytes();
            [u16::from_le_bytes([a, b]), u16::from_le_bytes([c, d])]
        })
        .collect()
}

/// An RGBA16Float texture drawn into and read, of a width and height.
fn target(gpu: &Gpu, (width, height): (u64, u64)) -> Result<Texture, NoWords> {
    gpu.texture(&TextureDesc {
        pixel_format: RGBA16_FLOAT,
        width,
        height,
        resource_options: Some(PRIVATE),
        usage: TARGET_READ,
        ..TextureDesc::default()
    })
}

/// The pipeline of `fragment` over the whole of an RGBA16Float target, blended as `color` says.
fn pipeline(
    gpu: &Gpu,
    fragment: &str,
    color: ColorAttachmentDesc,
) -> Result<RenderPipeline, NoWords> {
    let color = ColorAttachmentDesc {
        pixel_format: RGBA16_FLOAT,
        ..color
    };
    let fields = RenderFields {
        colors: vec![(0, color)],
        ..RenderFields::default()
    };
    gpu.render_pipeline("whole_vertex", fragment, fields)
}

/// A draw over the whole of `target` for each of `buffers`, which its fragment shader reads, in
/// one pass that clears it, then the copy of `target` to `out`.
fn draw(
    gpu: &Gpu,
    (target, size): (&Texture, (u64, u64)),
    pipeline: &RenderPipeline,
    buffers: &[&Buffer],
    out: &Buffer,
) -> Result<(), NoWords> {
    gpu.run(|cb| {
        let color = AttachmentDesc {
            load_action: CLEAR,
            store_action: STORE,
            clear: ClearColor::default(),
            ..AttachmentDesc::color(target)
        };
        let mut commands = vec![RenderCmd::SetRenderPipelineState {
            pipeline_state: Some(pipeline),
        }];
        for &buffer in buffers {
            commands.extend([
                RenderCmd::SetFragmentBuffer {
                    buffer: Some(buffer),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::primitives(TRIANGLE, 0, 3),
            ]);
        }
        gpu.render(cb, &RenderPassDesc::of_color(color), &commands)?;
        let pitch = size.0 * TEXEL;
        let origin = MtlOrigin::new(0, 0, 0);
        gpu.blit(
            cb,
            vec![copy_out(
                target,
                (0, origin),
                size,
                (out, 0, pitch, pitch * size.1),
            )],
        )
    })
}
