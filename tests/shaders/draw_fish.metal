// The draw-cost measurement of many small indexed draws
// (crates/reims-vgpu/src/graphics/decode/draw_cost/fish.rs): a mesh of five
// vertex attributes, each in a buffer of its own, placed by a 208-byte block
// that setVertexBytes hands in before each draw, at the slot a GL layer
// over Metal keeps for a program's uniforms, and shaded with one texture.
#include <metal_stdlib>
using namespace metal;

struct Placed {
    float4x4 view_projection;
    float4x4 view;
    float4 light;
    float4 position;
    float4 heading;
    float4 bend;
    float4 scale_time;
};

struct Vertex {
    float3 position [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float2 uv [[attribute(2)]];
    float3 tangent [[attribute(3)]];
    float3 binormal [[attribute(4)]];
};

struct Shaded {
    float4 position [[position]];
    float2 uv;
    float3 normal;
    float3 tangent;
    float3 binormal;
    float3 to_light;
    float3 to_eye;
};

vertex Shaded draw_fish(Vertex in [[stage_in]], constant Placed &placed [[buffer(19)]]) {
    float3 forward = normalize(placed.heading.xyz);
    float3 right = normalize(cross(float3(0.0, 1.0, 0.0), forward));
    float3x3 turned = float3x3(right, cross(forward, right), forward);
    float swing = sin(placed.scale_time.y + in.position.z * placed.bend.x) * placed.bend.y;
    float3 local = in.position * placed.scale_time.x + float3(swing, 0.0, 0.0);
    float3 world = turned * local + placed.position.xyz;
    Shaded out;
    out.position = placed.view_projection * float4(world, 1.0);
    out.uv = in.uv;
    out.normal = turned * in.normal;
    out.tangent = turned * in.tangent;
    out.binormal = turned * in.binormal;
    out.to_light = placed.light.xyz - world;
    out.to_eye = placed.view[3].xyz - world;
    return out;
}

fragment float4 draw_fish_shaded(Shaded in [[stage_in]], texture2d<float> skin [[texture(0)]],
                                 sampler s [[sampler(0)]], constant float4 &ambient [[buffer(0)]]) {
    float3 n = normalize(in.normal);
    float3 l = normalize(in.to_light);
    float lit = max(dot(n, l), 0.0);
    float shine = pow(max(dot(n, normalize(l + normalize(in.to_eye))), 0.0), 16.0);
    float bump = 0.01 * (in.tangent.x + in.binormal.y);
    return float4(skin.sample(s, in.uv).rgb * (ambient.rgb + lit + bump) + shine, 1.0);
}
