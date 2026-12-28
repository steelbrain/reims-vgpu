// The GPU check's shaders (reims-vgpu's `gpu_check`), whose every answer is known: each check there
// says what it dispatches or draws of these, and what the words it reads back must be.

#include <metal_stdlib>
using namespace metal;

// MARK: Compute

// Four shapes of a load that must see the word the shader stored, beside a buffer it only reads
// (`r`, whose word n is n): `f` holds another value before the dispatch, and `zero` is 0, which the
// compiler does not know, so the load's place is another expression than the store's.

// Its own word.
static void reload_own(device uint *f, const device uint *r, device uint *o, uint zero, uint i) {
    f[i] = r[i] + 7;
    o[i] = f[i + zero];
}

// The word of the thread beside it, behind a barrier.
static void reload_next(device uint *f, const device uint *r, device uint *o, uint zero, uint i) {
    f[i] = r[i] + 7;
    threadgroup_barrier(mem_flags::mem_device);
    o[i] = f[(i ^ 1) + zero];
}

// A table of eight words filled at places read from `r`, then summed.
static void reload_table(device uint *f, const device uint *r, device uint *o, uint zero, uint i) {
    for (uint k = 0; k < 8; k++) {
        f[i * 8 + (r[i * 8 + k] & 7)] = i + k;
    }
    uint sum = 0;
    for (uint k = 0; k < 8; k++) {
        sum = 3 * sum + f[i * 8 + k + zero];
    }
    o[i] = sum;
}

// A loop that ends once it loads the 5 it stored, at its fifth turn, and at 40 at the latest.
static void reload_loop(device uint *f, const device uint *r, device uint *o, uint zero, uint i) {
    uint n = 0;
    for (; n < 40; n++) {
        f[i] = r[n] + 1;
        if (f[i + zero] == 5) {
            break;
        }
    }
    o[i] = n;
}

struct ReloadBuffers {
    device uint *f;
    const device uint *r;
    device uint *o;
};

#define RELOAD(shape)                                                                             \
    kernel void shape##_read_only_first(const device uint *r [[buffer(0)]],                        \
                                        device uint *f [[buffer(1)]], device uint *o [[buffer(2)]], \
                                        constant uint &zero [[buffer(3)]],                         \
                                        uint i [[thread_position_in_grid]]) {                      \
        shape(f, r, o, zero, i);                                                                   \
    }                                                                                              \
    kernel void shape##_read_only_last(device uint *f [[buffer(0)]], device uint *o [[buffer(1)]], \
                                       const device uint *r [[buffer(2)]],                         \
                                       constant uint &zero [[buffer(3)]],                          \
                                       uint i [[thread_position_in_grid]]) {                       \
        shape(f, r, o, zero, i);                                                                   \
    }                                                                                              \
    kernel void shape##_by_address(constant ReloadBuffers &b [[buffer(0)]],                        \
                                   constant uint &zero [[buffer(3)]],                              \
                                   uint i [[thread_position_in_grid]]) {                           \
        shape(b.f, b.r, b.o, zero, i);                                                             \
    }

RELOAD(reload_own)
RELOAD(reload_next)
RELOAD(reload_table)
RELOAD(reload_loop)

// Each thread writes its word into threadgroup memory, and answers its neighbour's from there.
kernel void threadgroup_memory(const device uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                               threadgroup uint *shared [[threadgroup(0)]],
                               uint i [[thread_position_in_grid]],
                               uint t [[thread_position_in_threadgroup]],
                               uint n [[threads_per_threadgroup]]) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    shared[t] = in[i] * 3 + 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = shared[(t + 1) % n];
}

// Words 0 to 3: the threads counted, the sum of their numbers, the largest and their exclusive or.
// Words 4 on: how many threads took each ticket of the count.
kernel void atomics(device atomic_uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint ticket = atomic_fetch_add_explicit(&out[0], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&out[1], i, memory_order_relaxed);
    atomic_fetch_max_explicit(&out[2], i, memory_order_relaxed);
    atomic_fetch_xor_explicit(&out[3], i * 0x9e3779b9u, memory_order_relaxed);
    if (ticket < 1024) {
        atomic_fetch_add_explicit(&out[4 + ticket], 1, memory_order_relaxed);
    }
}

// One step of a chain of dispatches, each of which reads what the one before it wrote.
kernel void chain_step(const device uint *in [[buffer(0)]], device uint *out [[buffer(1)]],
                       constant uint &count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = in[(i * 17 + 1) % count] * 3 + i;
}

struct Pattern {
    uint pitch;
    uint kind;
};

static uint3 pattern_color(uint kind, uint2 at) {
    if (kind == 0) {
        return uint3(at.x * 3, at.y * 5, at.x ^ at.y) & 255;
    }
    return uint3(10, 20, 30);
}

static uint pattern_texel(uint kind, uint2 at) {
    if (kind == 3) {
        return (at.x * 0x9e3779b1u ^ at.y) * 0x85ebca77u;
    }
    uint3 c = pattern_color(kind, at);
    return c.r | c.g << 8 | c.b << 16 | 0xff000000u;
}

// One store of a word that one of three branches works out: mixed bits of the place for kind 3, a
// colour for the others. The returns inside the branches are what a compiler can lose the store
// over, so they stay as they are.
kernel void store_after_branches(device uint *texels [[buffer(0)]],
                                 constant Pattern &of [[buffer(1)]],
                                 uint2 at [[thread_position_in_grid]]) {
    texels[at.y * of.pitch + at.x] = pattern_texel(of.kind, at);
}

// The same in a loop of four trips, each with a store of its own at a place that the trip before
// left: a trip that takes one branch leaves the others' values of that trip empty.
kernel void store_after_branches_in_a_loop(device uint *texels [[buffer(0)]],
                                           constant Pattern &of [[buffer(1)]],
                                           uint2 at [[thread_position_in_grid]]) {
    uint2 p = at & 31;
    for (uint r = 0; r < 4; r++) {
        texels[((31 - p.y) * 32 + 31 - p.x) * 4 + r] = pattern_texel(of.kind, p);
        p = (p.yx + r) & 31;
    }
}

// a * b + c by SIMD-group matrices, and the same with a scaled identity for b.
kernel void simdgroup_matrices(const device float *fa [[buffer(0)]],
                               const device float *fb [[buffer(1)]],
                               const device float *fc [[buffer(2)]], device float *out [[buffer(3)]],
                               uint group [[simdgroup_index_in_threadgroup]]) {
    simdgroup_float8x8 a, b, c, product, scaled;
    simdgroup_load(a, fa, 8);
    simdgroup_load(b, fb, 8);
    simdgroup_load(c, fc, 8);
    simdgroup_float8x8 two = simdgroup_float8x8(2.0f);
    simdgroup_multiply_accumulate(product, a, b, c);
    simdgroup_multiply_accumulate(scaled, a, two, c);
    if (group == 0) {
        simdgroup_store(product, out, 8);
        simdgroup_store(scaled, out + 64, 8);
    }
}

// MARK: Textures

// How a texel's channels become codes: each times its scale, rounded; where the scale of red is 0,
// each channel's bits as a half.
struct Codes {
    float4 scale;
    uint width;
};

static uint2 codes_of(float4 texel, float4 scale) {
    uint4 code = scale.x == 0 ? uint4(as_type<ushort4>(half4(texel))) : uint4(rint(texel * scale));
    return uint2(code.r | code.g << 16, code.b | code.a << 16);
}

constexpr sampler nearest_texel(coord::pixel, filter::nearest, address::clamp_to_edge);

kernel void texture_codes(texture2d<float> image [[texture(0)]], device uint2 *out [[buffer(0)]],
                          constant Codes &codes [[buffer(1)]],
                          uint2 at [[thread_position_in_grid]]) {
    float4 texel = image.sample(nearest_texel, float2(at) + 0.5f, level(0));
    out[at.y * codes.width + at.x] = codes_of(texel, codes.scale);
}

struct Whole {
    float4 position [[position]];
};

// A triangle over the whole target.
vertex Whole whole_vertex(uint v [[vertex_id]]) {
    return {float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1)};
}

fragment uint2 texture_codes_drawn(Whole in [[stage_in]], texture2d<float> image [[texture(0)]],
                                   constant Codes &codes [[buffer(1)]]) {
    return codes_of(image.sample(nearest_texel, in.position.xy, level(0)), codes.scale);
}

// MARK: One memory as a buffer and as a texture

// A picture of RGBA8 texels in a buffer (gpu_check's one_memory.rs).
struct OneMemory {
    // The texels from one row's first to the next's.
    uint pitch;
    // 0: colours that change slowly, as a photo's sky; 1: one colour; 2: the first, blurred.
    uint picture;
    // Its width in texels.
    uint width;
};

static uint3 slow_colors(uint2 at) {
    return uint3(at.x >> 6, at.y >> 6, (at.x + 2 * at.y) >> 7) & 255;
}

// The column `by` to the right of `x`, less 2, as far as the row goes.
static uint blurred_column(uint x, uint by, uint width) {
    return min(max(x + by, 2u) - 2, width - 1);
}

// The texel at `at`, red in the lowest byte.
static uint one_memory_texel(constant OneMemory &of, uint2 at) {
    uint3 color = uint3(0xcc, 0x66, 0x33);
    if (of.picture == 0) {
        color = slow_colors(at);
    } else if (of.picture == 2) {
        color = 0;
        for (uint by = 0; by < 5; by++) {
            color += slow_colors(uint2(blurred_column(at.x, by, of.width), at.y));
        }
        // The nearest code; a fifth is never half way between two.
        color = (color + 2) / 5;
    }
    return color.r | color.g << 8 | color.b << 16 | 0xff000000u;
}

kernel void one_memory_write_buffer(device uint *bytes [[buffer(0)]],
                                    constant OneMemory &of [[buffer(1)]],
                                    uint2 at [[thread_position_in_grid]]) {
    bytes[at.y * of.pitch + at.x] = one_memory_texel(of, at);
}

kernel void one_memory_write_texture(texture2d<float, access::write> image [[texture(0)]],
                                     constant OneMemory &of [[buffer(1)]],
                                     uint2 at [[thread_position_in_grid]]) {
    image.write(unpack_unorm4x8_to_float(one_memory_texel(of, at)), at);
}

// Noise, which no driver compresses and nothing reads.
kernel void one_memory_write_elsewhere(device uint *bytes [[buffer(0)]],
                                       constant OneMemory &of [[buffer(1)]],
                                       uint2 at [[thread_position_in_grid]]) {
    uint word = at.y * of.pitch + at.x;
    uint noise = (word ^ word >> 15) * 0x2c1b3c6du;
    bytes[word] = noise ^ noise >> 12;
}

// Each texel the mean of the five around it in its row.
kernel void one_memory_blur(texture2d<float> from [[texture(0)]],
                            texture2d<float, access::write> to [[texture(1)]],
                            constant OneMemory &of [[buffer(1)]],
                            uint2 at [[thread_position_in_grid]]) {
    float4 sum = 0;
    for (uint by = 0; by < 5; by++) {
        sum += rint(from.read(uint2(blurred_column(at.x, by, of.width), at.y)) * 255.0f);
    }
    to.write(rint(sum / 5.0f) / 255.0f, at);
}

// A wrong texel: its place in the buffer in texels, what it must be, and what was read.
struct WrongTexel {
    uint place;
    uint expected;
    uint got;
};

// The wrong texels of a picture.
struct OneMemoryWrong {
    atomic_uint count;
    // The first one's place in the buffer, in texels, and the last one's.
    atomic_uint first;
    atomic_uint last;
    // How many lie in each 64 bytes of 256.
    atomic_uint pieces[4];
    // Eight of them, in no order.
    WrongTexel some[8];
};

static void one_memory_look(uint got, constant OneMemory &of, device OneMemoryWrong &wrong,
                            uint2 at) {
    uint expected = one_memory_texel(of, at);
    if (got == expected) {
        return;
    }
    uint place = at.y * of.pitch + at.x;
    uint ticket = atomic_fetch_add_explicit(&wrong.count, 1, memory_order_relaxed);
    atomic_fetch_min_explicit(&wrong.first, place, memory_order_relaxed);
    atomic_fetch_max_explicit(&wrong.last, place, memory_order_relaxed);
    atomic_fetch_add_explicit(&wrong.pieces[(place >> 4) & 3], 1, memory_order_relaxed);
    if (ticket < 8) {
        wrong.some[ticket] = {place, expected, got};
    }
}

kernel void one_memory_read_buffer(const device uint *bytes [[buffer(0)]],
                                   constant OneMemory &of [[buffer(1)]],
                                   device OneMemoryWrong &wrong [[buffer(2)]],
                                   uint2 at [[thread_position_in_grid]]) {
    one_memory_look(bytes[at.y * of.pitch + at.x], of, wrong, at);
}

kernel void one_memory_read_texture(texture2d<float> image [[texture(0)]],
                                    constant OneMemory &of [[buffer(1)]],
                                    device OneMemoryWrong &wrong [[buffer(2)]],
                                    uint2 at [[thread_position_in_grid]]) {
    one_memory_look(pack_float_to_unorm4x8(image.read(at)), of, wrong, at);
}

// MARK: Draws

struct Quad {
    // Left, bottom, right and top in clip space.
    float4 edges;
    float4 color;
    float depth;
};

struct QuadVertex {
    float4 position [[position]];
    float4 color [[flat]];
};

vertex QuadVertex quad_vertex(uint v [[vertex_id]], constant Quad &quad [[buffer(0)]]) {
    float2 at = float2(v & 1 ? quad.edges.z : quad.edges.x, v & 2 ? quad.edges.w : quad.edges.y);
    return {float4(at, quad.depth, 1), quad.color};
}

fragment float4 quad_fragment(QuadVertex in [[stage_in]]) {
    return in.color;
}

// The colour the target holds, plus the quad's.
fragment float4 quad_on_own_color(QuadVertex in [[stage_in]], float4 old [[color(0)]]) {
    return old + in.color;
}

// MARK: Half precision

// The least divisor and root, 2^-10.
constant half HALF_FLOOR = 0.0009765625h;

struct HalfInputs {
    half4 a;
    half4 b;
    half4 c;
};

// The operation `which`: gpu_check's halves.rs names them in this order and says what each answers.
static half4 half_operation(uint which, half4 a, half4 b, half4 c) {
    switch (which) {
    case 0:
        return a + b;
    case 1:
        return a * b;
    case 2:
        return a * b + c;
    case 3:
        return fma(a, b, c);
    case 4:
        return a / max(abs(b), HALF_FLOOR);
    case 5:
        return sqrt(abs(a));
    case 6:
        return rsqrt(max(abs(a), HALF_FLOOR));
    case 7:
        return saturate(a * b);
    case 8:
        return clamp(a, min(b, c), max(b, c));
    case 9:
        return mix(a, b, saturate(c));
    case 10: {
        half4 t = saturate(c);
        return a * (t * t * (3.0h - 2.0h * t));
    }
    case 11:
        return half4(dot(a.xy, b.zw), dot(a.zw, b.xy), dot(a.yx, c.xy), dot(b.wz, c.zw));
    case 12:
        return half4(float4(a) * float4(b));
    default: {
        half alpha = clamp(abs(b.w), HALF_FLOOR, 1.0h);
        return half4(a.xyz / alpha, alpha);
    }
    }
}

// A row of `out` an operation, a column an input.
kernel void half_operations(const device HalfInputs *inputs [[buffer(0)]],
                            device half4 *out [[buffer(1)]], constant uint &width [[buffer(2)]],
                            uint2 at [[thread_position_in_grid]]) {
    HalfInputs in = inputs[at.x];
    out[at.y * width + at.x] = half_operation(at.y, in.a, in.b, in.c);
}

fragment half4 half_operations_drawn(Whole whole [[stage_in]],
                                     const device HalfInputs *inputs [[buffer(0)]]) {
    uint2 at = uint2(whole.position.xy);
    HalfInputs in = inputs[at.x];
    return half_operation(at.y, in.a, in.b, in.c);
}

struct HalfLight {
    float edge;
    float slope;
    float gain;
    float4 color;
};

// A light that grows from the middle of a picture of 128 by 128 pixels to its corners, over 1
// there, on one side of an edge as soft as a pixel, premultiplied: as an app icon's are drawn.
fragment half4 half_light(Whole whole [[stage_in]], constant HalfLight &of [[buffer(0)]]) {
    half far = half((whole.position.x - of.edge) * of.slope);
    half cover = saturate(far / clamp(fwidth(far), HALF_FLOOR, 2.0h) + 0.5h);
    half2 across = half2(whole.position.xy / 64.0f) - 1.0h;
    half light = max(dot(across, across) * 0.5h, HALF_FLOOR);
    half shade = light * light * (3.0h - 2.0h * light);
    half bright = mix(0.25h, half(of.gain), shade) / sqrt(light);
    half4 color = half4(of.color);
    return half4(color.rgb * bright * color.a, color.a) * cover;
}

kernel void half_texels(texture2d<half> image [[texture(0)]], device half4 *out [[buffer(0)]],
                        constant uint &width [[buffer(1)]],
                        uint2 at [[thread_position_in_grid]]) {
    out[at.y * width + at.x] = image.read(at);
}
