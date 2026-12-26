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
