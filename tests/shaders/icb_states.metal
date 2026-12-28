// The rt platform's test of dispatches whose pipeline states a kernel sets
// (crates/reims-vgpu-vulkan/src/rt_platform/compute.rs). `icb_set_states` encodes command `tid`:
// the state at `states[tid % 2]`, kernel buffer 0 the input, kernel buffer 1 the output's four
// words from `4 * tid` on, and a dispatch of four threads. `icb_add` adds 5 to each word of the
// input, and `icb_mul` multiplies it by 3.
#include <metal_stdlib>
using namespace metal;

struct Held {
    command_buffer commands;
    compute_pipeline_state states[2];
};

kernel void icb_set_states(device const Held &held [[buffer(0)]],
                           device const uint *in [[buffer(1)]],
                           device uint *out [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
    compute_command command(held.commands, tid);
    command.set_compute_pipeline_state(held.states[tid % 2]);
    command.set_kernel_buffer(in, 0);
    command.set_kernel_buffer(out + 4 * tid, 1);
    command.concurrent_dispatch_threads(uint3(4, 1, 1), uint3(4, 1, 1));
}

kernel void icb_add(device const uint *in [[buffer(0)]],
                    device uint *out [[buffer(1)]],
                    uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid] + 5;
}

kernel void icb_mul(device const uint *in [[buffer(0)]],
                    device uint *out [[buffer(1)]],
                    uint tid [[thread_position_in_grid]]) {
    out[tid] = in[tid] * 3;
}
