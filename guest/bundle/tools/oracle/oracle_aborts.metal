// oracle_aborts's kernels: two of a function constant each, required and optional, and two that
// call a visible function of oracle_aborts_callee.metal, which a pipeline links.
#include <metal_stdlib>
using namespace metal;

constant uint required_value [[function_constant(0)]];
constant uint optional_value [[function_constant(1)]];
constant bool has_optional = is_function_constant_defined(optional_value);

kernel void kernel_required(device uint *out [[buffer(0)]]) {
    out[0] = required_value;
}

kernel void kernel_optional(device uint *out [[buffer(0)]]) {
    out[0] = has_optional ? optional_value : 7;
}

[[visible]] uint linked_required(uint x);
[[visible]] uint linked_optional(uint x);

kernel void caller_required(device uint *out [[buffer(0)]]) {
    out[0] = linked_required(out[0]);
}

kernel void caller_optional(device uint *out [[buffer(0)]]) {
    out[0] = linked_optional(out[0]);
}

// The render and mesh stages' functions, of the required constant and of none.
vertex float4 vertex_required(uint vid [[vertex_id]]) {
    return float4(float(required_value + vid), 0.0, 0.0, 1.0);
}

vertex float4 vertex_plain(uint vid [[vertex_id]]) {
    return float4(float(vid), 0.0, 0.0, 1.0);
}

fragment float4 fragment_required() {
    return float4(float(required_value));
}

fragment float4 fragment_plain() {
    return float4(1.0);
}

struct MeshVertex {
    float4 position [[position]];
};

using TriangleMesh = metal::mesh<MeshVertex, void, 3, 1, metal::topology::triangle>;

[[mesh]] void mesh_required(TriangleMesh output) {
    output.set_primitive_count(required_value);
}
