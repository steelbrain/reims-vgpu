// The tests' kernels that read a texture of a YCbCr format, or through a sampler: each writes what
// one thread reads as four floats, the texture's values at full precision.
#include <metal_stdlib>
using namespace metal;

// Where a probe samples: `columns` by `rows` positions from `origin`, `step` apart, in texels
// (divided by the texture's size where the sampler's coordinates are normalized), and what it
// reads there.
struct Probe {
    float2 origin;
    float2 step;
    uint columns;
    uint rows;
    // 1 where the sampler's coordinates are normalized.
    uint normalized;
    // 0 sample, 1 gather of red, 2 gather of blue.
    uint read;
};

// read() of every texel, in rows, as floats: the texture's values at full precision.
kernel void read_texels_float(texture2d<float, access::read> t [[texture(0)]],
                              device float4 *out [[buffer(0)]],
                              uint2 g [[thread_position_in_grid]]) {
    uint width = t.get_width();
    if (g.x >= width || g.y >= t.get_height()) {
        return;
    }
    out[g.y * width + g.x] = t.read(g);
}

// sample() or gather() at each of the probe's positions, in rows, as floats.
kernel void sample_texels_float(texture2d<float> t [[texture(0)]],
                                sampler s [[sampler(0)]],
                                device float4 *out [[buffer(0)]],
                                constant Probe &p [[buffer(1)]],
                                uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.columns || g.y >= p.rows) {
        return;
    }
    float2 at = p.origin + float2(g) * p.step;
    if (p.normalized != 0) {
        at /= float2(t.get_width(), t.get_height());
    }
    float4 v;
    if (p.read == 1) {
        v = t.gather(s, at, int2(0), component::x);
    } else if (p.read == 2) {
        v = t.gather(s, at, int2(0), component::z);
    } else {
        v = t.sample(s, at);
    }
    out[g.y * p.columns + g.x] = v;
}
