// Functions of [[user_annotation("...")]], of every stage a reflection of its own answers, for what
// Metal reflects of them (tests/shell_tests.mm). Built into a .metallib by Apple's Metal compiler at
// test time; never committed.
#include <metal_stdlib>
using namespace metal;

[[user_annotation("a kernel's")]] kernel void noted(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
	out[i] = i;
}

[[user_annotation("a vertex function's")]] vertex float4 noted_vertex(uint id [[vertex_id]])
{
	return float4(float(id));
}

[[user_annotation("a fragment function's")]] fragment float4 noted_fragment()
{
	return float4(1.0f);
}

kernel void plain(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]])
{
	out[i] = i;
}

vertex float4 plain_vertex(uint id [[vertex_id]])
{
	return float4(float(id));
}

fragment float4 plain_fragment()
{
	return float4(1.0f);
}
