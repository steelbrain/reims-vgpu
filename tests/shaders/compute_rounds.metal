#include <metal_stdlib>
using namespace metal;
// A kernel as long as its caller asks: `count` rounds a thread, each of the one before. Thread `i`
// writes its word alone.
kernel void rounds(device uint *out [[buffer(0)]], constant uint &count [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    uint x = i + 1;
    for (uint n = 0; n < count; n++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
    }
    out[i] = x;
}
