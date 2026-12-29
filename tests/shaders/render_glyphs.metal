// Render suite: text drawn from a strip of coverage. Each instance is one
// glyph: its quad, colour, size and first texel come from buffer 0 by
// instance_id, with no vertex descriptor, through a device pointer
// (render_glyphs) or a reference to a constant array, of no length
// (render_glyphs_unsized) or of one (render_glyphs_sized). The glyphs'
// coverages lie one after another, row by row, in an R8Unorm texture whose
// rows continue each other, and the fragment function samples texel by texel
// through a sampler of pixel coordinates at whole numbers, some of them
// outside the texture, mixing four by hand.
#include <metal_stdlib>
using namespace metal;
constexpr sampler texel_of(coord::pixel, filter::nearest, address::clamp_to_zero);
struct Glyph { int4 quad; float4 color; int2 size; int first; uint flags; };
struct Place { float4x4 to_clip; int mask; int shift; };
struct GOut {
    float4 pos [[position]];
    float4 color [[flat]];
    float2 at [[center_no_perspective]];
    int first [[flat]];
    uint flags [[flat]];
    int2 size [[flat]];
};
static GOut placed(Glyph g, uint vid, constant Place &place) {
    float2 corner = float2(float(int(vid) % 2), float(int(vid) / 2));
    float4 quad = float4(g.quad);
    GOut o;
    o.pos = place.to_clip * float4(mix(float2(int2(quad.xy)), float2(int2(quad.zw)), corner), 0.0, 1.0);
    o.color = g.color;
    o.at = corner * float2(g.size) + 0.5;
    o.first = g.first;
    o.flags = g.flags;
    o.size = g.size;
    return o;
}
vertex GOut render_glyphs(uint vid [[vertex_id]], uint iid [[instance_id]],
                          const device Glyph *glyphs [[buffer(0)]], constant Place &place [[buffer(1)]]) {
    return placed(glyphs[iid], vid, place);
}
vertex GOut render_glyphs_unsized(uint vid [[vertex_id]], uint iid [[instance_id]],
                                  constant Glyph (&glyphs [[buffer(0)]])[], constant Place &place [[buffer(1)]]) {
    return placed(glyphs[iid], vid, place);
}
vertex GOut render_glyphs_sized(uint vid [[vertex_id]], uint iid [[instance_id]],
                                constant Glyph (&glyphs [[buffer(0)]])[2], constant Place &place [[buffer(1)]]) {
    return placed(glyphs[iid], vid, place);
}
static float coverage(texture2d<float> strip, constant Place &place, GOut in, int2 at) {
    int i = in.first + at.y * in.size.x + at.x;
    int2 texel = int2(i & place.mask, i >> place.shift);
    float c = strip.sample(texel_of, float2(texel), level(0), int2(0)).r;
    return all(at >= 0) && all(at < in.size) ? c : 0.0;
}
fragment float4 render_glyphs_ink(GOut in [[stage_in]], constant Place &place [[buffer(1)]],
                                  texture2d<float> strip [[texture(0)]]) {
    int2 at = int2(floor(in.at)) - 1;
    float2 f = fract(in.at);
    float4 c = float4(coverage(strip, place, in, at), coverage(strip, place, in, at + int2(1, 0)),
                      coverage(strip, place, in, at + int2(0, 1)), coverage(strip, place, in, at + int2(1, 1)));
    float a = mix(mix(c.x, c.y, f.x), mix(c.z, c.w, f.x), f.y);
    return float4(in.color.rgb, a * in.color.a);
}
