// Functions that read and write bindings their program names at its own scope (Metal 3.2), with no
// argument of their own for them: a texture written, itself, through a function it calls and where a
// function constant says; a buffer written, by a kernel and by a vertex function; an argument
// buffer whose member is written; bindings only read; and none. Built into a .metallib by Apple's
// Metal compiler at test time (tests/air_arguments_test.cpp, tests/shell_tests.mm); never committed.
#include <metal_stdlib>
using namespace metal;
constant texture2d<float, access::write> into [[texture(3)]];
constant texture2d<float> from [[texture(1)]];
device uint *constant words [[buffer(2)]];
constant uint &constant scale [[buffer(4)]];

struct Held {
	texture2d<float, access::write> into [[id(0)]];
};
constant Held &constant held [[buffer(5)]];
constant bool gate [[function_constant(0)]];

kernel void writes_texture(uint2 at [[thread_position_in_grid]])
{
	into.write(float4(1.0f), at);
}

[[gnu::noinline]] static void through(uint2 at)
{
	into.write(float4(0.5f), at);
}

kernel void writes_through_a_call(uint2 at [[thread_position_in_grid]])
{
	through(at);
}

kernel void writes_behind_a_constant(device uint *out [[buffer(0)]], uint2 at [[thread_position_in_grid]])
{
	out[at.x] = 1;
	if (gate)
		into.write(float4(1.0f), at);
}

kernel void writes_words(uint i [[thread_position_in_grid]])
{
	words[i] = scale + i;
}

vertex float4 writes_in_vertex(uint id [[vertex_id]])
{
	words[id] = id;
	return float4(0.0f);
}

kernel void writes_held(uint2 at [[thread_position_in_grid]])
{
	held.into.write(float4(2.0f), at);
}

kernel void reads_only(device float4 *out [[buffer(0)]], uint2 at [[thread_position_in_grid]])
{
	out[at.x] = from.read(at) * float(scale);
}

kernel void none_of_them(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
	out[i] = i;
}
