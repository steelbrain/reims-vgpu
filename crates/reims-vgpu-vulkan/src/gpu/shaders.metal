// The display's present shaders, compiled into the Vulkan platform's shaders.metallib (build.rs),
// which gpu/shaders.rs loads once per device. reims-vgpu's graphics/sink.rs makes their pipelines
// and binds their arguments; its graphics/vaapi/fill.rs makes the video encoder's input fill's.

#include <metal_stdlib>
using namespace metal;

// ---- The display ----

// A vertex of the full-screen strip: its clip-space position and the frame's texture coordinate.
struct PresentVertex {
    float4 position [[position]];
    float2 tex;
};

// Vertex `vid` of the strip: the display's position buffer (float4 each) at 0 and its
// texture-coordinate buffer (float2 each) at 1.
vertex PresentVertex displayPresentVertex(constant float4 *positions [[buffer(0)]],
                                          constant float2 *tex_coords [[buffer(1)]],
                                          uint vid [[vertex_id]]) {
    PresentVertex out;
    out.position = positions[vid];
    out.tex = tex_coords[vid];
    return out;
}

// The frame, filtered where the host's region scales it.
constexpr sampler frame_sampler(coord::normalized, address::clamp_to_edge, filter::linear);

// The frame as it is, alpha included. The colour is neither
// premultiplied nor blended, and the render target's format converts it.
fragment float4 displayPresentFragment(PresentVertex in [[stage_in]],
                                       texture2d<float> frame [[texture(0)]]) {
    return frame.sample(frame_sampler, in.tex);
}

// ---- A frame larger than its place ----
//
// One filtered sample reads the texels beside a pixel's centre alone, so of a frame drawn at half
// its size and under it skips texels, and before that weighs a texel by where the pixels' centres
// fall: a line of one texel comes out dark in one place and faint in the next. These functions
// average the frame over the whole pixel instead.

// The most filtered samples of a pixel along one axis. A frame of more than twice that, less one,
// texels a pixel (kFrameSampleWhole) is averaged over as many samples spread evenly over the pixel.
constant uint kFrameSamples = 4;
constant float kFrameSampleWhole = float(2 * kFrameSamples - 1);

// Along one axis, the texels a pixel covers: from `from` to `to`, `samples` filtered samples of them.
struct FrameSpan {
    float from;
    float to;
    uint samples;
    bool whole;
};

// The texels of an axis of `size` texels that a pixel at the coordinate `at` covers, the next
// pixel's coordinate `step` on. Where the frame is no larger than its place along the axis it is
// one texel's width about the pixel's centre, over which the average is the filtered sample's.
static FrameSpan frame_span(float at, float step, float size) {
    float width = max(abs(step) * size, 1.0f);
    FrameSpan span;
    span.from = at * size - width * 0.5f;
    span.to = span.from + width;
    span.whole = width <= kFrameSampleWhole;
    float texels = ceil(span.to) - floor(span.from);
    span.samples = span.whole ? clamp(uint(ceil(texels * 0.5f)), 1u, kFrameSamples) : kFrameSamples;
    return span;
}

// Sample `i` of `span`: where it lies, in texels, and its weight. Each takes two texels beside
// each other by the part of the pixel each covers, as the filter weighs them between their centres.
static float2 frame_span_sample(FrameSpan span, uint i) {
    if (!span.whole) {
        float part = 1.0f / float(span.samples);
        return float2(mix(span.from, span.to, (float(i) + 0.5f) * part), part);
    }
    float texel = floor(span.from) + float(2 * i);
    float first = saturate(min(texel + 1.0f, span.to) - max(texel, span.from));
    float second = saturate(min(texel + 2.0f, span.to) - max(texel + 1.0f, span.from));
    float both = first + second;
    float between = both > 0.0f ? second / both : 0.0f;
    return float2(texel + 0.5f + between, both / (span.to - span.from));
}

// The frame's average over the pixel at `tex`, of the values one filtered sample answers. Up to 3
// texels a pixel each way it takes at most 2 x 2 samples.
static float4 frame_average(texture2d<float> frame, float2 tex) {
    float2 size = float2(frame.get_width(), frame.get_height());
    FrameSpan across = frame_span(tex.x, dfdx(tex.x), size.x);
    FrameSpan down = frame_span(tex.y, dfdy(tex.y), size.y);
    float4 sum = float4(0.0f);
    for (uint y = 0; y < down.samples; y++) {
        float2 row = frame_span_sample(down, y);
        for (uint x = 0; x < across.samples; x++) {
            float2 column = frame_span_sample(across, x);
            float2 at = float2(column.x, row.x) / size;
            sum += frame.sample(frame_sampler, at, level(0.0f)) * (column.y * row.y);
        }
    }
    return sum;
}

// displayPresentFragment of a frame larger than its place.
fragment float4 displayPresentAverageFragment(PresentVertex in [[stage_in]],
                                              texture2d<float> frame [[texture(0)]]) {
    return frame_average(frame, in.tex);
}

// ---- The graphics device's display pipe colour ----

// The display pipe's colour (reims-vgpu's graphics/color.rs, written by graphics/sink.rs): the
// matrix stage's three rows as the guest's transaction carries them, then each stage's entry
// count, 0 where the stage is off.
struct DisplayPipeColor {
    float4 matrix[3];
    uint plane_count;
    uint pre_count;
    uint matrix_count;
    uint post_count;
};

static_assert(sizeof(DisplayPipeColor) == 64, "the colour buffer's length");

// `v` through a gamma stage of `n` entries, each channel by its own: entry k is the output at
// input k / (n - 1), linear between entries, the input clamped to [0, 1]. A stage of no entries
// passes `v` through; one of one entry is that entry everywhere.
static float3 display_pipe_gamma(device const float4 *table, uint n, float3 v) {
    if (n == 0) {
        return v;
    }
    if (n == 1) {
        return table[0].rgb;
    }
    float3 x = clamp(v, 0.0f, 1.0f) * float(n - 1);
    float3 out;
    for (uint c = 0; c < 3; c++) {
        uint i = min(uint(x[c]), n - 2);
        out[c] = mix(table[i][c], table[i + 1][c], x[c] - float(i));
    }
    return out;
}

// `v` through the display pipe's stages, in order: plane 0's gamma, the pre-gamma, the colour
// matrix (output c = row c's first three . the colour, plus its fourth), the post-gamma.
static float3 display_pipe_color(float3 v, constant DisplayPipeColor &color,
                                 device const float4 *plane_gamma, device const float4 *pre_gamma,
                                 device const float4 *post_gamma) {
    v = display_pipe_gamma(plane_gamma, color.plane_count, v);
    v = display_pipe_gamma(pre_gamma, color.pre_count, v);
    if (color.matrix_count == 3) {
        v = float3(dot(color.matrix[0].xyz, v) + color.matrix[0].w,
                   dot(color.matrix[1].xyz, v) + color.matrix[1].w,
                   dot(color.matrix[2].xyz, v) + color.matrix[2].w);
    }
    return display_pipe_gamma(post_gamma, color.post_count, v);
}

// A presented frame through the display pipe's colour. Alpha is 1, whatever the frame holds.
fragment float4 displayPipeColorFragment(PresentVertex in [[stage_in]],
                                         texture2d<float> frame [[texture(0)]],
                                         constant DisplayPipeColor &color [[buffer(0)]],
                                         device const float4 *plane_gamma [[buffer(1)]],
                                         device const float4 *pre_gamma [[buffer(2)]],
                                         device const float4 *post_gamma [[buffer(3)]]) {
    float3 v = frame.sample(frame_sampler, in.tex).rgb;
    return float4(display_pipe_color(v, color, plane_gamma, pre_gamma, post_gamma), 1.0f);
}

// displayPipeColorFragment of a frame larger than its place: the colour of the average.
fragment float4 displayPipeColorAverageFragment(PresentVertex in [[stage_in]],
                                                texture2d<float> frame [[texture(0)]],
                                                constant DisplayPipeColor &color [[buffer(0)]],
                                                device const float4 *plane_gamma [[buffer(1)]],
                                                device const float4 *pre_gamma [[buffer(2)]],
                                                device const float4 *post_gamma [[buffer(3)]]) {
    float3 v = frame_average(frame, in.tex).rgb;
    return float4(display_pipe_color(v, color, plane_gamma, pre_gamma, post_gamma), 1.0f);
}

// The display pipe's colour as a table of every input value (graphics/sink.rs): for a colour with
// no matrix, each output channel depends only on the same channel's input, and a frame whose
// channels take `n` values (an 8-bit or 10-bit unorm surface, the scanout among them) has `n`
// inputs per channel. Entry k of `lut` (n × 1, in the drawable's format) is what the colour's
// function above drew for a pixel of value k in every channel, so each channel is looked up at
// its own value, and a pixel comes out as the colour's function would draw it. Alpha is 1, as
// there.

// A presented frame, sampled as `displayPipeColorFragment` samples it: its value in each
// channel is the nearest of the table's n.
fragment float4 displayPipeLutFragment(PresentVertex in [[stage_in]],
                                       texture2d<float> frame [[texture(0)]],
                                       texture2d<float, access::read> lut [[texture(1)]]) {
    float3 v = frame.sample(frame_sampler, in.tex).rgb;
    uint3 k = uint3(rint(clamp(v, 0.0f, 1.0f) * float(lut.get_width() - 1)));
    return float4(lut.read(uint2(k.r, 0)).r, lut.read(uint2(k.g, 0)).g, lut.read(uint2(k.b, 0)).b,
                  1.0f);
}

// ---- The host's video encoder's input ----

// One plane of a frame that videoEncodeFill writes into a video encoder's input (reims-vgpu's
// graphics/vaapi/fill.rs, `FillPlane`, 40 bytes): where the frame's plane lies in the source
// buffer as bound, its first byte and the bytes from one row to the next; the bytes of a row of the
// frame's samples, its rows, and the bytes a row's margin repeats (a sample, or a Cb/Cr pair), or
// 0 for a row with no margin, whose last word keeps the input's bytes past the row (a decode's
// copy into its output's planes, graphics/vaapi/gpu_copy.rs); the input's words a row, its rows
// and its words from one row to the next; how the input lays its words out: 0 linear, 1 in
// Intel's Y tiles, 2 in its Tile4; and the bytes of a sample. videoEncodeFillTexture takes the same of a plane it
// reads from its image, whose texels are of `unit` bytes, and reads neither place in a buffer.
struct VideoFillPlane {
    uint first;
    uint source_pitch;
    uint row_bytes;
    uint rows;
    uint unit;
    uint coded_words;
    uint coded_rows;
    uint pitch_words;
    uint tiling;
    uint sample;
};

// Byte `x` of a row of the input is the byte this answers of the frame's row: past the row's
// bytes, its last `unit` bytes repeated.
static uint video_fill_from(constant VideoFillPlane &plane, uint x) {
    uint last = plane.row_bytes - plane.unit;
    return x < plane.row_bytes ? x : last + (x - plane.row_bytes) % plane.unit;
}

// Where word `x` of row `y` of a plane of the input lies, in words from the plane's first: rows
// `pitch_words` apart where linear; in Intel's Y tiles, 4 KiB tiles of 128 bytes by 32 rows,
// `pitch_words / 32` of them to a row of tiles, each 8 columns of 16 bytes by 32 rows one after
// another, a column's rows 16 bytes apart; in Intel's Tile4, the same tiles of blocks of 64 bytes
// by 8 rows, 2 to a row, each of pieces of 16 bytes by 4 rows, 4 to a row (the VA crate's
// `TargetTiling::byte_at`).
static uint video_fill_word_at(uint x, uint y, uint pitch_words, uint tiling) {
    if (tiling == 0) {
        return y * pitch_words + x;
    }
    uint tile = (y >> 5) * (pitch_words >> 5) + (x >> 5);
    if (tiling == 2) {
        uint block = ((y & 31) >> 3) * 2 + ((x & 31) >> 4);
        uint piece = ((y & 7) >> 2) * 4 + ((x & 15) >> 2);
        return tile * 1024 + block * 128 + piece * 16 + (y & 3) * 4 + (x & 3);
    }
    return tile * 1024 + ((x & 31) >> 2) * 128 + (y & 31) * 4 + (x & 3);
}

// The source's byte `at`, of the words the buffer holds from its bound offset (little-endian).
static uint video_fill_byte(device const uint *source, uint at) {
    return (source[at >> 2] >> ((at & 3) * 8)) & 0xffu;
}

// Word `at.x` of row `at.y` of a plane of the encoder's input: the frame's row there (its last
// for a row past them), and past the row's bytes its last `unit` bytes repeated, as the VA crate's
// upload fills the margin to the coded size. 32-bit loads and stores alone; a word within the
// row's bytes is one load where it starts on a word, two where it does not. With no margin
// (`unit` 0), a row's last word that holds 1 to 3 of its bytes takes those from the source and
// keeps the input's others, by a 32-bit atomic AND that clears the row's bytes and an atomic OR
// that sets them: no thread writes a byte past the row, as the CPU's copy of a row writes its
// bytes alone, with no 8-bit store, which not every device makes.
kernel void videoEncodeFill(device const uint *source [[buffer(0)]],
                            device uint *input [[buffer(1)]],
                            constant VideoFillPlane &plane [[buffer(2)]],
                            uint2 at [[thread_position_in_grid]]) {
    if (at.x >= plane.coded_words || at.y >= plane.coded_rows) {
        return;
    }
    uint row = plane.first + min(at.y, plane.rows - 1) * plane.source_pitch;
    uint x = at.x * 4;
    uint word;
    if (x + 4 <= plane.row_bytes) {
        uint from = row + x;
        uint shift = (from & 3) * 8;
        word = source[from >> 2];
        if (shift != 0) {
            word = (word >> shift) | (source[(from >> 2) + 1] << (32 - shift));
        }
    } else if (plane.unit == 0) {
        uint bytes = plane.row_bytes - x;
        word = 0;
        for (uint i = 0; i < bytes; i++) {
            word |= video_fill_byte(source, row + x + i) << (i * 8);
        }
        uint kept = 0xffffffffu << (bytes * 8);
        device atomic_uint *to = reinterpret_cast<device atomic_uint *>(
            input + video_fill_word_at(at.x, at.y, plane.pitch_words, plane.tiling));
        atomic_fetch_and_explicit(to, kept, memory_order_relaxed);
        atomic_fetch_or_explicit(to, word, memory_order_relaxed);
        return;
    } else {
        word = 0;
        for (uint i = 0; i < 4; i++) {
            word |= video_fill_byte(source, row + video_fill_from(plane, x + i)) << (i * 8);
        }
    }
    input[video_fill_word_at(at.x, at.y, plane.pitch_words, plane.tiling)] = word;
}

// One 4:2:2 or 4:4:4 frame that videoEncodeFillPacked repacks into a video encoder's input of a
// 32-bit word a pixel (reims-vgpu's graphics/vaapi/fill.rs, `RepackFrame`, 44 bytes): the first
// byte of the frame's luma plane in its source as bound and the bytes from one of its rows to the
// next, the same of its interleaved Cb/Cr plane, as many rows; the frame's pixels a row (even) and
// its rows; the input's pixels a row and its rows; its words from one row to the next, and how it
// lays them out: 0 linear, 1 in Intel's Y tiles, 2 in its Tile4; and what a word holds: 0 Y210, of
// a 4:2:2 frame of 16-bit samples, 1 XYUV, of a 4:4:4 frame of bytes, or 2 Y410, of a 4:4:4 frame
// of 16-bit samples.
struct VideoRepack {
    uint luma_first;
    uint luma_pitch;
    uint chroma_first;
    uint chroma_pitch;
    uint width;
    uint rows;
    uint coded_width;
    uint coded_rows;
    uint pitch_words;
    uint tiling;
    uint format;
};

// The source's 16-bit sample at byte `at`, which is even, of the words the buffer holds from its
// bound offset (little-endian).
static uint video_fill_half(device const uint *source, uint at) {
    return (source[at >> 2] >> ((at & 2) * 8)) & 0xffffu;
}

// Pixel `at.x` of row `at.y` of a packed input, one 32-bit word. Of Y210, its luma sample's 16
// bits, then the 16 bits of its pair's Cb at an even pixel or Cr at an odd one, sample `x` of the
// chroma plane's row either way; of XYUV, its Cr, Cb and luma, a byte each from the lowest; of
// Y410, the top 10 bits of its Cb, its luma and its Cr, from the lowest. Past the frame's pixels a
// row repeats its last pixel, or Y210's its last pixel's luma and its last pair, each pixel its own
// Cb or Cr, and past its rows the last row, as the VA crate's upload fills a 4:2:0 input's margin.
// 32-bit loads and stores alone.
kernel void videoEncodeFillPacked(device const uint *luma [[buffer(0)]],
                                  device const uint *chroma [[buffer(1)]],
                                  device uint *input [[buffer(2)]],
                                  constant VideoRepack &frame [[buffer(3)]],
                                  uint2 at [[thread_position_in_grid]]) {
    if (at.x >= frame.coded_width || at.y >= frame.coded_rows) {
        return;
    }
    uint y = min(at.y, frame.rows - 1);
    uint x = min(at.x, frame.width - 1);
    uint luma_row = frame.luma_first + y * frame.luma_pitch;
    uint chroma_row = frame.chroma_first + y * frame.chroma_pitch;
    uint word;
    if (frame.format == 0) {
        uint c = at.x < frame.width ? at.x : frame.width - 2 + (at.x & 1);
        word = video_fill_half(luma, luma_row + x * 2) |
               (video_fill_half(chroma, chroma_row + c * 2) << 16);
    } else if (frame.format == 1) {
        uint pair = video_fill_half(chroma, chroma_row + x * 2);
        word = (pair >> 8) | ((pair & 0xffu) << 8) | (video_fill_byte(luma, luma_row + x) << 16);
    } else {
        uint pair = chroma_row + x * 4;
        word = (video_fill_half(chroma, pair) >> 6) |
               ((video_fill_half(luma, luma_row + x * 2) >> 6) << 10) |
               ((video_fill_half(chroma, pair + 2) >> 6) << 20);
    }
    input[video_fill_word_at(at.x, at.y, frame.pitch_words, frame.tiling)] = word;
}

// Byte `x` of row `y` of a plane's image, read through its unsigned view: of texel `x / unit`,
// its sample `(x % unit) / sample` (one or two to a texel), little-endian.
static uint video_fill_texel_byte(texture2d<uint, access::read> image, uint x, uint y, uint unit,
                                  uint sample) {
    uint within = x % unit;
    uint4 texel = image.read(uint2(x / unit, y));
    uint value = within < sample ? texel.x : texel.y;
    return (value >> ((within % sample) * 8)) & 0xffu;
}

// Word `at.x` of row `at.y` of a plane of the encoder's input, as videoEncodeFill writes it but
// read from the plane's image, an encode's source in its cache's surface: the frame's row there
// (its last for a row past them), and past the row's bytes its last texel's repeated. 32-bit stores
// alone.
kernel void videoEncodeFillTexture(texture2d<uint, access::read> image [[texture(0)]],
                                   device uint *input [[buffer(0)]],
                                   constant VideoFillPlane &plane [[buffer(1)]],
                                   uint2 at [[thread_position_in_grid]]) {
    if (at.x >= plane.coded_words || at.y >= plane.coded_rows) {
        return;
    }
    uint y = min(at.y, plane.rows - 1);
    uint word = 0;
    for (uint i = 0; i < 4; i++) {
        uint from = video_fill_from(plane, at.x * 4 + i);
        word |= video_fill_texel_byte(image, from, y, plane.unit, plane.sample) << (i * 8);
    }
    input[video_fill_word_at(at.x, at.y, plane.pitch_words, plane.tiling)] = word;
}

// Pixel `at.x` of row `at.y` of a Y210 input, as videoEncodeFillPacked writes it but read from the
// frame's two plane images, an encode's source in its cache's surface, through their unsigned
// views: its luma texel's 16 bits, then its pair's Cb or Cr, sample `x` of the chroma image's
// row, the margin as there. Of `frame`, the planes' places in their buffers are not read.
kernel void videoEncodeFillTextureY210(texture2d<uint, access::read> luma [[texture(0)]],
                                       texture2d<uint, access::read> chroma [[texture(1)]],
                                       device uint *input [[buffer(0)]],
                                       constant VideoRepack &frame [[buffer(1)]],
                                       uint2 at [[thread_position_in_grid]]) {
    if (at.x >= frame.coded_width || at.y >= frame.coded_rows) {
        return;
    }
    uint y = min(at.y, frame.rows - 1);
    uint x = min(at.x, frame.width - 1);
    uint c = at.x < frame.width ? at.x : frame.width - 2 + (at.x & 1);
    uint sample = luma.read(uint2(x, y)).x & 0xffffu;
    uint4 pair = chroma.read(uint2(c >> 1, y));
    uint half_sample = ((c & 1) == 0 ? pair.x : pair.y) & 0xffffu;
    input[video_fill_word_at(at.x, at.y, frame.pitch_words, frame.tiling)] =
        sample | (half_sample << 16);
}

// A 4:4:4 frame that videoEncodeSplit444 writes into the three planes of NVENC's input (reims-vgpu's
// graphics/nvidia/encode/fill.rs, `SplitFrame`, 32 bytes): the first word of the frame's luma plane
// in its source as bound and the words from one of its rows to the next, the same of its
// interleaved Cb/Cr plane; the words of a row of each of the input's planes and its rows, and the
// input's words from one row to the next; and the bytes of a sample, 1 or 2.
struct VideoSplit {
    uint luma_first;
    uint luma_pitch;
    uint chroma_first;
    uint chroma_pitch;
    uint row_words;
    uint rows;
    uint pitch_words;
    uint sample;
};

// Word `at.x` of row `at.y` of each of the input's planes, luma, Cb and Cr, one after another: the
// luma's word as it lies, and the Cb samples and the Cr samples of the two words of pairs beside
// it, so that each word of the frame is read once, by a 32-bit load.
kernel void videoEncodeSplit444(device const uint *luma [[buffer(0)]],
                                device const uint *chroma [[buffer(1)]],
                                device uint *input [[buffer(2)]],
                                constant VideoSplit &frame [[buffer(3)]],
                                uint2 at [[thread_position_in_grid]]) {
    if (at.x >= frame.row_words || at.y >= frame.rows) {
        return;
    }
    uint from = frame.chroma_first + at.y * frame.chroma_pitch + at.x * 2;
    uint2 pairs = uint2(chroma[from], chroma[from + 1]);
    uint2 cb = pairs & 0xffffu;
    uint2 cr = pairs >> 16;
    if (frame.sample == 1) {
        cb = (pairs & 0xffu) | ((pairs >> 8) & 0xff00u);
        cr = ((pairs >> 8) & 0xffu) | ((pairs >> 16) & 0xff00u);
    }
    uint to = at.y * frame.pitch_words + at.x;
    uint plane = frame.rows * frame.pitch_words;
    input[to] = luma[frame.luma_first + at.y * frame.luma_pitch + at.x];
    input[to + plane] = cb.x | (cb.y << 16);
    input[to + 2 * plane] = cr.x | (cr.y << 16);
}

// ---- A 4:4:4 picture into a surface's two planes ----

// One plane of a surface that videoGather444 writes from a 4:4:4 picture (reims-vgpu's
// graphics/gather.rs, `GatherPlane`, 40 bytes): in the source as bound, the byte of the first
// sample of each component the plane takes in the picture's first row, `first` and `second`
// (luma's twice, or Cb's and Cr's), the bytes from one of the picture's rows to the next, and
// from one sample of a component to the next (1 in a plane of its own, 4 in XYUV), and the
// components a pixel of the plane holds (1 for luma, 2 for a Cb/Cr pair); then the plane's bytes
// written a row, its rows written, its words a row written, its first word in the destination as
// bound, and its words from one row to the next.
struct VideoGatherPlane {
    uint first;
    uint second;
    uint source_pitch;
    uint step;
    uint components;
    uint row_bytes;
    uint rows;
    uint row_words;
    uint out_first;
    uint pitch_words;
};

// Word `at.x` of row `at.y` of a surface's plane: each of its bytes within the row the sample of
// its pixel and component, read from the picture's row by 32-bit loads, as videoEncodeFill reads.
// A row's last word that holds 1 to 3 of its bytes keeps the plane's other bytes, read and written
// back by the one thread that writes the word: the plane's rows are whole words apart, so no other
// thread of the pass writes it.
kernel void videoGather444(device const uint *source [[buffer(0)]],
                           device uint *plane_out [[buffer(1)]],
                           constant VideoGatherPlane &plane [[buffer(2)]],
                           uint2 at [[thread_position_in_grid]]) {
    if (at.x >= plane.row_words || at.y >= plane.rows) {
        return;
    }
    uint row = at.y * plane.source_pitch;
    uint x = at.x * 4;
    uint bytes = min(4u, plane.row_bytes - x);
    uint word = 0;
    for (uint i = 0; i < bytes; i++) {
        uint byte_x = x + i;
        uint first = byte_x % plane.components == 0 ? plane.first : plane.second;
        uint from = first + row + (byte_x / plane.components) * plane.step;
        word |= video_fill_byte(source, from) << (i * 8);
    }
    uint to = plane.out_first + at.y * plane.pitch_words + at.x;
    if (bytes < 4) {
        word |= plane_out[to] & (0xffffffffu << (bytes * 8));
    }
    plane_out[to] = word;
}
