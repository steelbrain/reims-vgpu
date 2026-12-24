// A kernel, a vertex and a fragment function that each store the address of
// their buffer 2 into their buffer 1, and only read through their buffer 0.
#include <metal_stdlib>
using namespace metal;
struct Kept {
    device float4 *address;
};
kernel void kept_kernel(device const uint *read [[buffer(0)]],
                        device Kept *kept [[buffer(1)]],
                        device float4 *held [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    kept[read[i]].address = held + i;
}
vertex float4 kept_vertex(device const float4 *read [[buffer(0)]],
                          device Kept *kept [[buffer(1)]],
                          device float4 *held [[buffer(2)]],
                          uint i [[vertex_id]]) {
    kept[i].address = held + i;
    return read[i];
}
fragment float4 kept_fragment(device const float4 *read [[buffer(0)]],
                              device Kept *kept [[buffer(1)]],
                              device float4 *held [[buffer(2)]]) {
    kept->address = held;
    return *read;
}
