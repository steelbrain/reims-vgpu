// Functions that read and write bindings their program names at its own scope (Metal 3.2), with no
// argument of their own for them: a texture written, itself, through a function it calls and where a
// function constant says; a buffer written, by a kernel and by a vertex function; an argument
// buffer whose member is written; bindings only read; and none. Behind them, for what reflection
// lists: bindings of every kind, read in another order than they are declared in and named by;
// one at an argument's own index; and a function's of each of the other stages. Built into a .metallib by Apple's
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
constant sampler taken [[sampler(6)]];
constant array<texture2d<float>, 2> pair [[texture(4)]];
threadgroup uint *constant slab [[threadgroup(1)]];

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

vertex void writes_in_vertex(uint id [[vertex_id]])
{
	words[id] = id;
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

kernel void reads_every_kind(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]])
{
	slab[t] = words[i];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	out[i] = pair[i & 1].sample(taken, float2(0.5f), level(0.0f)) + from.read(uint2(i)) + float(slab[0] + scale);
}

kernel void reads_beside_its_own(device float4 *out [[buffer(0)]], texture2d<float> own [[texture(1)]],
                                 constant uint &scale4 [[buffer(4)]], uint i [[thread_position_in_grid]])
{
	out[i] = own.read(uint2(i)) + from.read(uint2(i)) + float(scale4 + scale);
}

kernel void calls_behind_a_constant(device uint *out [[buffer(0)]], constant uint &own [[buffer(1)]],
                                    uint2 at [[thread_position_in_grid]])
{
	out[at.x] = scale;
	if (gate) {
		out[at.x] += own;
		through(at);
	}
}

vertex float4 corners(uint id [[vertex_id]])
{
	return float4(id == 1 ? 3.0f : -1.0f, id == 2 ? 3.0f : -1.0f, float(scale), 1.0f);
}

fragment float4 shown_alone(float4 at [[position]])
{
	return from.sample(taken, at.xy);
}

fragment float4 shown_beside(float4 at [[position]], constant float4 &own [[buffer(0)]])
{
	return own + from.read(uint2(at.xy));
}

struct Payload {
	float scale;
};

[[object]] void hands_on(object_data Payload &payload [[payload]], mesh_grid_properties grid)
{
	payload.scale = float(scale);
	grid.set_threadgroups_per_grid(uint3(1));
}

struct MeshVertex {
	float4 position [[position]];
};

using OneTriangle = metal::mesh<MeshVertex, void, 3, 1, metal::topology::triangle>;

[[mesh]] void meshes(OneTriangle output, const object_data Payload &payload [[payload]],
                     uint i [[thread_index_in_threadgroup]])
{
	output.set_primitive_count(1);
	if (i < 3) {
		output.set_index(i, i);
		output.set_vertex(i, {float4(float(words[i]) * payload.scale)});
	}
}
