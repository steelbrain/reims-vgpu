#include <metal_stdlib>
using namespace metal;
// texel_args: a texture an argument buffer holds, read at each thread's position, the threads past
// the texture's edges included: by read(), whose texel outside it is the format's own, by a nearest
// sample clamped to the edge, and by one whose border is opaque white.
struct Held {
    texture2d<float> tex [[id(0)]];
};
kernel void texel_args(constant Held &held [[buffer(0)]], device float4 *out [[buffer(1)]],
                       uint2 at [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    constexpr sampler edge(coord::pixel, address::clamp_to_edge);
    constexpr sampler white(coord::pixel, address::clamp_to_border, border_color::opaque_white);
    const float2 centre = float2(at) + 0.5;
    const uint i = (at.y * grid.x + at.x) * 3;
    out[i] = held.tex.read(at);
    out[i + 1] = held.tex.sample(edge, centre);
    out[i + 2] = held.tex.sample(white, centre);
}
