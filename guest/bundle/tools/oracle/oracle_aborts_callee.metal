// oracle_aborts's visible functions, each of a function constant, required and optional, which
// oracle_aborts.metal's callers call.
#include <metal_stdlib>
using namespace metal;

constant uint required_value [[function_constant(0)]];
constant uint optional_value [[function_constant(1)]];
constant bool has_optional = is_function_constant_defined(optional_value);

[[visible]] uint linked_required(uint x) {
    return x + required_value;
}

[[visible]] uint linked_optional(uint x) {
    return x + (has_optional ? optional_value : 7);
}
