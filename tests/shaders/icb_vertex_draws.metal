// The rt platform's test of draws a vertex function encodes
// (crates/reims-vgpu-vulkan/src/rt_platform/render.rs). Vertex `vid` of `icb_vertex_draws` gives
// command `vid` a draw of a triangle strip of three vertices, and leaves it the state and the
// buffers the CPU set. All its vertices lie at one point, so its own triangle covers nothing.
#include <metal_stdlib>
using namespace metal;

struct Held {
    command_buffer commands;
};

struct Placed {
    float4 position [[position]];
};

vertex Placed icb_vertex_draws(uint vid [[vertex_id]], device const Held &held [[buffer(0)]]) {
    render_command command(held.commands, vid);
    command.draw_primitives(primitive_type::triangle_strip, 0, 3, 1, 0);
    Placed out;
    out.position = float4(0, 0, 0, 1);
    return out;
}
