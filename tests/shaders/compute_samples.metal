#include <metal_stdlib>
using namespace metal;
// Reads every sample of a multisampled integer texture into a word of its own: texel (x, y)'s
// sample s into word (y * width + x) * samples + s.
kernel void read_samples(texture2d_ms<uint, access::read> t [[texture(0)]],
                         device uint *out [[buffer(0)]], uint3 gid [[thread_position_in_grid]]) {
    out[(gid.y * t.get_width() + gid.x) * t.get_num_samples() + gid.z] = t.read(gid.xy, gid.z).r;
}
