#include <metal_stdlib>
using namespace metal;
// A visible function of a function constant it reads only where the constant
// is defined, which reims-vgpu's decoder tests link into the Vulkan crate's
// linked_caller.metal kernel, under the name that kernel calls: made with
// constant values that set none, it adds 7; with its constant set, the
// constant's value.
constant int linked_addend [[function_constant(0)]];
constant bool has_linked_addend = is_function_constant_defined(linked_addend);
[[visible]] int linked_add_one(int x) {
    return x + (has_linked_addend ? linked_addend : 7);
}
