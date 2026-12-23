// The tests' functions that write a sweep of values through a texture: value `i` of 65536, at texel
// `(i % 256, i / 256)`, in every component, from a sweep `kind` (buffer 0) chooses. `sweep_vertex`
// covers a 256 by 256 target, and `write_fragment` writes the sweep into texture 0 with
// `access::write` from the fragment stage.
#include <metal_stdlib>
using namespace metal;

static float value(uint i, uint kind) {
    float f = float(i);
    switch (kind) {
    case 0: return -0.25 + f / 65536.0 * 1.5;
    case 1: return 1.0 + f * exp2(-23.0);
    case 2: return -1.0 - f * exp2(-23.0);
    case 3: return 65504.0 + f * 0.5;
    default: return f / 65536.0 * 4.0 - 2.0;
    }
}

struct Sweep {
    float4 position [[position]];
};

vertex Sweep sweep_vertex(uint vid [[vertex_id]]) {
    const float2 p[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
    return Sweep{float4(p[vid], 0, 1)};
}

fragment void write_fragment(Sweep in [[stage_in]], constant uint &kind [[buffer(0)]],
                             texture2d<float, access::write> t [[texture(0)]]) {
    uint2 g = uint2(in.position.xy);
    t.write(float4(value(g.y * 256 + g.x, kind)), g);
}
