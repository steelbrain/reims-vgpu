// Render suite: a buffer argument that is a reference to an array of structs, of
// no length or of one, in each address space and in kernels, vertex and fragment
// functions, and inside an argument buffer. Each function reads buffer 0's
// four cells, and answers the second word of its thread's, vertex's or pixel's:
// a kernel into buffer 1, a stage as the red of one of four pixels in a row.
// The *_pointer functions declare the same buffer as a pointer.
#include <metal_stdlib>
using namespace metal;
struct Cell { uint first; uint second; };
kernel void cell_pointer(constant Cell *cells [[buffer(0)]], device uint *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) { out[i] = cells[i].second; }
kernel void cell_unsized(constant Cell (&cells [[buffer(0)]])[], device uint *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) { out[i] = cells[i].second; }
kernel void cell_sized(constant Cell (&cells [[buffer(0)]])[4], device uint *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) { out[i] = cells[i].second; }
kernel void cell_unsized_device(const device Cell (&cells [[buffer(0)]])[], device uint *out [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) { out[i] = cells[i].second; }
kernel void cell_unsized_written(device Cell (&cells [[buffer(0)]])[], device uint *out [[buffer(1)]],
                                 uint i [[thread_position_in_grid]]) { out[i] = cells[i].second; cells[i].first = 9; }
struct Each { constant Cell *cell; };
// Buffer 0 holds four addresses, each of a cell.
kernel void cell_each_unsized(constant Each (&each [[buffer(0)]])[], device uint *out [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) { out[i] = each[i].cell[0].second; }

struct Spot { float4 pos [[position]]; float red [[flat]]; float size [[point_size]]; };
static Spot spot(uint i, uint n) {
    Spot o;
    o.pos = float4((float(i) + 0.5) / 2.0 - 1.0, 0.0, 0.0, 1.0);
    o.red = float(n) / 255.0;
    o.size = 1.0;
    return o;
}
vertex Spot spot_pointer(constant Cell *cells [[buffer(0)]], uint i [[vertex_id]]) { return spot(i, cells[i].second); }
vertex Spot spot_unsized(constant Cell (&cells [[buffer(0)]])[], uint i [[vertex_id]]) { return spot(i, cells[i].second); }
vertex Spot spot_sized(constant Cell (&cells [[buffer(0)]])[4], uint i [[vertex_id]]) { return spot(i, cells[i].second); }
fragment float4 red_given(Spot in [[stage_in]]) { return float4(in.red, 0.0, 0.0, 1.0); }
fragment float4 red_unsized(Spot in [[stage_in]], constant Cell (&cells [[buffer(0)]])[]) {
    return float4(float(cells[uint(in.pos.x)].second) / 255.0, 0.0, 0.0, 1.0);
}
fragment float4 red_sized(Spot in [[stage_in]], constant Cell (&cells [[buffer(0)]])[4]) {
    return float4(float(cells[uint(in.pos.x)].second) / 255.0, 0.0, 0.0, 1.0);
}
