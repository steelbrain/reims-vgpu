// The graphics device's test of draws whose pipeline states a kernel sets, in a VM that is suspended
// and resumed (crates/reims-vgpu/src/graphics/tests/resumed_rt.rs). `icb_set_draw_states` gives
// commands 0 and 1 the state at `states[0]` and command 2 the one at `states[1]`, and leaves each
// the draw and the buffers the CPU encoded.
#include <metal_stdlib>
using namespace metal;

struct Held {
    command_buffer commands;
    render_pipeline_state states[2];
};

kernel void icb_set_draw_states(device const Held &held [[buffer(0)]],
                                uint tid [[thread_position_in_grid]]) {
    render_command command(held.commands, tid);
    command.set_render_pipeline_state(held.states[tid / 2]);
}
