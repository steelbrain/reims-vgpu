// Render suite: a vertex function that reads its vertex's word of buffer 1
// only after a loop whose length buffer 0 gives, and one that writes every
// word of buffer 1 at once. With no order between a draw of the first and a
// draw of the second behind it, the write has the time to go first. Vertex n
// of the first is a point over pixel n of an 8 by 8 target, and its fragment
// function's colour is the word.
#include <metal_stdlib>
using namespace metal;
constant uint SIDE = 8;
struct Seen { float4 pos [[position]]; float psize [[point_size]]; uint word [[flat]]; };
vertex Seen late_read(uint vid [[vertex_id]], constant uint &rounds [[buffer(0)]],
                      const device uint *words [[buffer(1)]]) {
    // Steps of xorshift, which never make a 0 of another number.
    uint state = vid + 1;
    for (uint i = 0; i < rounds; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
    }
    Seen o;
    float2 centre = (float2(vid % SIDE, vid / SIDE) + 0.5) / float(SIDE);
    o.pos = float4(centre.x * 2.0 - 1.0, 1.0 - centre.y * 2.0, 0.0, 1.0);
    o.psize = 1.0;
    o.word = state != 0 ? words[vid] : 0;
    return o;
}
fragment uint seen_word(Seen in [[stage_in]]) { return in.word; }
vertex void write_words(uint vid [[vertex_id]], constant uint &first [[buffer(0)]],
                        device uint *words [[buffer(1)]]) {
    words[vid] = first + vid;
}
