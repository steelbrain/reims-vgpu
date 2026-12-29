// The resume test of dispatches whose sizes a kernel finds as it runs
// (crates/reims-vgpu/src/graphics/tests/resumed_rt.rs). `icb_set_sizes` encodes command `tid`: the
// state at `state`, threadgroups of `threads[tid]` threads over a grid of four, 16 bytes of
// threadgroup memory for each of them, and kernel buffer 0 the output's four words from `4 * tid`
// on.
#include <metal_stdlib>
using namespace metal;

struct Held {
    command_buffer commands;
    compute_pipeline_state state;
};

kernel void icb_set_sizes(device const Held &held [[buffer(0)]],
                          device const uint *threads [[buffer(1)]],
                          device uint *out [[buffer(2)]],
                          uint tid [[thread_position_in_grid]]) {
    uint size = threads[tid];
    compute_command command(held.commands, tid);
    command.set_compute_pipeline_state(held.state);
    command.set_kernel_buffer(out + 4 * tid, 0);
    command.set_threadgroup_memory_length(16 * size, 0);
    command.concurrent_dispatch_threadgroups(uint3(4 / size, 1, 1), uint3(size, 1, 1));
}
