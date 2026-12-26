//! The checks of draws: depth, blending and a resolve in one pass, a resolve into each slice of
//! an array, a draw that reads the colour under it, and the mipmaps of a drawn line. Every quad's
//! edges lie on the pixels' own and every colour is a whole code, so each answer is exact.

use reims_vgpu_vulkan::core::platform::blit::BlitCmd;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::render::RenderCmd;
use reims_vgpu_vulkan::core::platform::types::{ClearColor, MtlOrigin};
use reims_vgpu_vulkan::core::platform::values::{
    AttachmentDesc, ColorAttachmentDesc, DepthStencilDesc, RenderFields, RenderPassDesc,
    ResolveDesc, TextureDesc,
};

use super::gpu::{Buffer, Gpu, PRIVATE, RenderPipeline, Texture, copy_out};
use super::{Answer, Check, NoWords, Read};

/// The targets' width and height.
const SIDE: u32 = 64;
/// The samples of a pass that resolves.
const SAMPLES: u64 = 4;

/// `MTLPixelFormatRGBA8Unorm` and `MTLPixelFormatDepth32Float`.
const RGBA8: u64 = 70;
const DEPTH32: u64 = 252;
/// `MTLTextureType2DArray` and `MTLTextureType2DMultisample`.
const ARRAY: u64 = 3;
const MULTISAMPLE: u64 = 4;
/// `MTLTextureUsageRenderTarget`, and it with `ShaderRead`.
const TARGET: u64 = 4;
const TARGET_READ: u64 = 5;
/// `MTLLoadActionClear`, `MTLStoreActionStore` and `MTLStoreActionMultisampleResolve`.
const CLEAR: u32 = 2;
const STORE: u32 = 1;
const RESOLVE: u32 = 2;
/// `MTLPrimitiveTypeLine` and `MTLPrimitiveTypeTriangleStrip`.
const LINE: u64 = 1;
const STRIP: u64 = 4;
/// `MTLCompareFunctionLess`.
const LESS: u64 = 1;
/// `MTLBlendFactorOne`.
const ONE: u64 = 1;

/// The whole target's edges in clip space: left, bottom, right and top.
const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

/// A colour whose channels are 8-bit codes.
type Color = [u8; 4];

pub(super) fn checks() -> Vec<Check> {
    vec![
        Check::new("draw-depth-blend-resolve", depth_blend_resolve),
        Check::new("draw-resolve-into-slices", resolve_into_slices),
        Check::new("draw-reads-its-target", reads_its_target),
        Check::new("draw-line-mipmaps", line_mipmaps),
    ]
}

/// `color` as a word of an RGBA8 texture's bytes.
fn word(color: Color) -> u32 {
    u32::from_le_bytes(color)
}

/// A quad's bytes, as the shader's `Quad` lays them out.
fn quad(gpu: &Gpu, edges: [f32; 4], color: Color, depth: f32) -> Result<Buffer, NoWords> {
    let mut words: Vec<u32> = edges.iter().map(|of| of.to_bits()).collect();
    words.extend(color.map(|code| (f32::from(code) / 255.0).to_bits()));
    words.extend([depth.to_bits(), 0, 0, 0]);
    gpu.words(&words)
}

/// An RGBA8 texture of `SIDE` by `SIDE`, with `desc`'s kind, depth, levels, samples and usage.
fn target(gpu: &Gpu, desc: TextureDesc) -> Result<Texture, NoWords> {
    gpu.texture(&TextureDesc {
        pixel_format: RGBA8,
        width: u64::from(SIDE),
        height: u64::from(SIDE),
        resource_options: Some(PRIVATE),
        ..desc
    })
}

/// The pipeline of the quads' vertices and `fragment`, into an RGBA8 target.
fn pipeline(
    gpu: &Gpu,
    fragment: &str,
    samples: u64,
    color: ColorAttachmentDesc,
    depth: u64,
) -> Result<RenderPipeline, NoWords> {
    let fields = RenderFields {
        colors: vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: RGBA8,
                ..color
            },
        )],
        depth_pixel_format: depth,
        raster_sample_count: samples,
        ..RenderFields::default()
    };
    gpu.render_pipeline("quad_vertex", fragment, fields)
}

/// The draw of `count` vertices of `quad`.
fn drawn<'a>(
    quad: &'a Buffer,
    kind: u64,
    count: u64,
) -> [RenderCmd<'a, reims_vgpu_vulkan::RtPlatform>; 2] {
    [
        RenderCmd::SetVertexBuffer {
            buffer: Some(quad),
            offset: 0,
            index: 0,
        },
        RenderCmd::primitives(kind, 0, count),
    ]
}

/// The bytes of a target's row, and of the whole target.
const PITCH: u64 = SIDE as u64 * 4;
const IMAGE: u64 = PITCH * SIDE as u64;
const PIXELS: usize = (SIDE * SIDE) as usize;

/// Three quads into a target of 4 samples a pixel with a depth buffer, each blended by adding: one
/// over it all, one nearer over the left half, and one farther than both over it all, which the
/// depth test keeps out; resolved into a texture of one sample.
fn depth_blend_resolve(gpu: &Gpu) -> Answer {
    let multisample = TextureDesc {
        texture_type: MULTISAMPLE,
        sample_count: SAMPLES,
        usage: TARGET,
        ..TextureDesc::default()
    };
    let samples = target(gpu, multisample)?;
    let depth = gpu.texture(&TextureDesc {
        pixel_format: DEPTH32,
        width: u64::from(SIDE),
        height: u64::from(SIDE),
        resource_options: Some(PRIVATE),
        ..multisample
    })?;
    let resolved = target(
        gpu,
        TextureDesc {
            usage: TARGET_READ,
            ..TextureDesc::default()
        },
    )?;
    let adds = ColorAttachmentDesc {
        blending_enabled: true,
        destination_rgb_blend_factor: ONE,
        destination_alpha_blend_factor: ONE,
        ..ColorAttachmentDesc::default()
    };
    let pipeline = pipeline(gpu, "quad_fragment", SAMPLES, adds, DEPTH32)?;
    let nearer = (gpu.device)
        .new_depth_stencil_state(&DepthStencilDesc {
            depth_compare_function: Some(LESS),
            depth_write_enabled: Some(true),
            ..DepthStencilDesc::default()
        })
        .ok_or("the depth state was refused")?;
    let quads = [
        quad(gpu, WHOLE, [64, 10, 0, 100], 0.5)?,
        quad(gpu, [-1.0, -1.0, 0.0, 1.0], [32, 128, 0, 100], 0.25)?,
        quad(gpu, WHOLE, [0, 0, 200, 55], 0.75)?,
    ];
    let out = gpu.shared(PIXELS * 4)?;
    gpu.run(|cb| {
        let color = AttachmentDesc {
            load_action: CLEAR,
            store_action: RESOLVE,
            clear: ClearColor::default(),
            resolve: Some(ResolveDesc {
                texture: &resolved,
                level: 0,
                slice: 0,
                depth_plane: 0,
            }),
            ..AttachmentDesc::color(&samples)
        };
        let pass = RenderPassDesc {
            depth: Some(AttachmentDesc::depth(&depth)),
            ..RenderPassDesc::of_color(color)
        };
        let mut commands = vec![
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&pipeline),
            },
            RenderCmd::SetDepthStencilState {
                depth_stencil_state: Some(&nearer),
            },
        ];
        for quad in &quads {
            commands.extend(drawn(quad, STRIP, 4));
        }
        gpu.render(cb, &pass, &commands)?;
        gpu.blit(cb, vec![whole_out(&resolved, 0, &out, 0)])
    })?;
    let expected = pixels(|x, _| {
        if x < SIDE / 2 {
            [96, 138, 0, 200]
        } else {
            [64, 10, 0, 100]
        }
    });
    Ok(vec![Read::new("", expected, gpu.read(&out, PIXELS))])
}

/// Each pixel's word, by its column and row.
fn pixels(color: impl Fn(u32, u32) -> Color) -> Vec<u32> {
    (0..SIDE)
        .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
        .map(|(x, y)| word(color(x, y)))
        .collect()
}

/// The copy of slice `slice` of `texture` to `offset` in `out`.
fn whole_out<'a>(
    texture: &'a Texture,
    slice: u64,
    out: &'a Buffer,
    offset: u64,
) -> BlitCmd<'a, reims_vgpu_vulkan::RtPlatform> {
    let side = u64::from(SIDE);
    let mut copy = copy_out(
        texture,
        (0, MtlOrigin::new(0, 0, 0)),
        (side, side),
        (out, offset, PITCH, IMAGE),
    );
    if let BlitCmd::CopyTextureToBuffer { source_slice, .. } = &mut copy {
        *source_slice = slice;
    }
    copy
}

/// Two passes of 4 samples a pixel, each cleared to a colour of its own and drawn over at the
/// left, resolved into slices 0 and 1 of an array.
fn resolve_into_slices(gpu: &Gpu) -> Answer {
    let samples = target(
        gpu,
        TextureDesc {
            texture_type: MULTISAMPLE,
            sample_count: SAMPLES,
            usage: TARGET,
            ..TextureDesc::default()
        },
    )?;
    let slices = target(
        gpu,
        TextureDesc {
            texture_type: ARRAY,
            array_length: 2,
            usage: TARGET_READ,
            ..TextureDesc::default()
        },
    )?;
    let plain = ColorAttachmentDesc::default();
    let pipeline = pipeline(gpu, "quad_fragment", SAMPLES, plain, 0)?;
    let colors: [Color; 2] = [[200, 20, 30, 255], [10, 220, 40, 255]];
    let quads = [
        quad(gpu, [-1.0, -1.0, 0.0, 1.0], [200, 20, 30, 255], 0.0)?,
        quad(gpu, [-1.0, -1.0, 0.0, 1.0], [10, 220, 40, 255], 0.0)?,
    ];
    let outs = [gpu.shared(PIXELS * 4)?, gpu.shared(PIXELS * 4)?];
    gpu.run(|cb| {
        for (slice, quad) in (0u32..).zip(&quads) {
            let color = AttachmentDesc {
                load_action: CLEAR,
                store_action: RESOLVE,
                clear: ClearColor::default(),
                resolve: Some(ResolveDesc {
                    texture: &slices,
                    level: 0,
                    slice,
                    depth_plane: 0,
                }),
                ..AttachmentDesc::color(&samples)
            };
            let mut commands = vec![RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&pipeline),
            }];
            commands.extend(drawn(quad, STRIP, 4));
            gpu.render(cb, &RenderPassDesc::of_color(color), &commands)?;
        }
        let copies = (0u64..).zip(&outs);
        gpu.blit(
            cb,
            copies
                .map(|(slice, out)| whole_out(&slices, slice, out, 0))
                .collect(),
        )
    })?;
    let reads = (colors.iter().zip(&outs).enumerate()).map(|(slice, (&color, out))| {
        let expected = pixels(|x, _| if x < SIDE / 2 { color } else { [0; 4] });
        Read::new(format!("slice {slice}"), expected, gpu.read(out, PIXELS))
    });
    Ok(reads.collect())
}

/// Eight quads over each other, each adding its colour to the one under it by reading the target in its
/// fragment shader.
fn reads_its_target(gpu: &Gpu) -> Answer {
    let picture = target(
        gpu,
        TextureDesc {
            usage: TARGET_READ,
            ..TextureDesc::default()
        },
    )?;
    let plain = ColorAttachmentDesc::default();
    let pipeline = pipeline(gpu, "quad_on_own_color", 1, plain, 0)?;
    let quads = [
        quad(gpu, WHOLE, [16, 3, 0, 8], 0.0)?,
        quad(gpu, [-1.0, -1.0, 0.0, 1.0], [1, 20, 9, 5], 0.0)?,
    ];
    let out = gpu.shared(PIXELS * 4)?;
    gpu.run(|cb| {
        let color = AttachmentDesc {
            load_action: CLEAR,
            store_action: STORE,
            clear: ClearColor::default(),
            ..AttachmentDesc::color(&picture)
        };
        let mut commands = vec![RenderCmd::SetRenderPipelineState {
            pipeline_state: Some(&pipeline),
        }];
        for _ in 0..4 {
            for quad in &quads {
                commands.extend(drawn(quad, STRIP, 4));
            }
        }
        gpu.render(cb, &RenderPassDesc::of_color(color), &commands)?;
        gpu.blit(cb, vec![whole_out(&picture, 0, &out, 0)])
    })?;
    let expected = pixels(|x, _| {
        if x < SIDE / 2 {
            [68, 92, 36, 52]
        } else {
            [64, 12, 0, 32]
        }
    });
    Ok(vec![Read::new("", expected, gpu.read(&out, PIXELS))])
}

/// A line along one row of pixels of code 128, and the mipmaps made of it, each level's row of
/// half the code of the one above: several times over, as a driver was wrong in some of them
/// alone.
fn line_mipmaps(gpu: &Gpu) -> Answer {
    const PLAYS: usize = 12;
    const ROW: u32 = 21;
    let levels = SIDE.ilog2() + 1;
    let plain = ColorAttachmentDesc::default();
    let pipeline = pipeline(gpu, "quad_fragment", 1, plain, 0)?;
    // The row's middle, from past the left edge to past the right.
    let row = u16::try_from(ROW).map_or(0.0, f32::from);
    let y = 1.0 - (row + 0.5) / 32.0;
    let line = quad(gpu, [-2.0, y, 2.0, y], [128; 4], 0.0)?;
    let mut expected = Vec::new();
    let mut places = Vec::new();
    for level in 0..levels {
        let side = SIDE >> level;
        places.push((expected.len(), side));
        for y in 0..side {
            let code = u8::try_from(if y == ROW >> level { 128 >> level } else { 0 });
            let code = code.unwrap_or(0);
            expected.extend((0..side).map(|_| word([code; 4])));
        }
    }
    let mut got = Vec::new();
    for _ in 0..PLAYS {
        let picture = target(
            gpu,
            TextureDesc {
                mipmap_level_count: u64::from(levels),
                usage: TARGET_READ,
                ..TextureDesc::default()
            },
        )?;
        let out = gpu.shared(expected.len() * 4)?;
        gpu.run(|cb| {
            let color = AttachmentDesc {
                load_action: CLEAR,
                store_action: STORE,
                clear: ClearColor::default(),
                ..AttachmentDesc::color(&picture)
            };
            let mut commands = vec![RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&pipeline),
            }];
            commands.extend(drawn(&line, LINE, 2));
            gpu.render(cb, &RenderPassDesc::of_color(color), &commands)?;
            let mut copies = vec![BlitCmd::GenerateMipmaps {
                texture: Some(&picture),
            }];
            for (level, &(at, side)) in (0u64..).zip(&places) {
                let (at, side) = (u64::try_from(at).unwrap_or(0) * 4, u64::from(side));
                let to = (&out, at, side * 4, side * side * 4);
                let origin = MtlOrigin::new(0, 0, 0);
                copies.push(copy_out(&picture, (level, origin), (side, side), to));
            }
            gpu.blit(cb, copies)
        })?;
        got.push(gpu.read(&out, expected.len()));
    }
    let reads = (got.into_iter().enumerate())
        .map(|(play, got)| Read::new(format!("play {}", play + 1), expected.clone(), got));
    Ok(reads.collect())
}
