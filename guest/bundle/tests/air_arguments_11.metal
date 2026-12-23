// Shaders of air_arguments_test.cpp and shell_tests.mm built for macOS 11 (-std=macos-metal2.3
// -mmacosx-version-min=11.0), whose AIR names no air.address_space on a buffer argument, as the
// compiler of macOS 11 and 12 writes it: a kernel of a device buffer, a constant struct, threadgroup
// memory, a texture and a sampler; a vertex function of stage input and a constant matrix; a
// fragment function of a texture, a sampler and a constant colour; and a kernel, a vertex function
// and a fragment function of argument buffers, whose members' nodes name none either; and a kernel
// of [[thread_execution_width]], which this language's AIR gives a kind of its own. Built into a
// .metallib by Apple's Metal compiler at test time; never committed.
#include <metal_stdlib>
using namespace metal;

struct Params11 {
	float4 scale;
	int counts[3];
};

kernel void k_11(device float *out [[buffer(0)]], constant Params11 &params [[buffer(1)]],
                 threadgroup float *tg [[threadgroup(0)]], texture2d<float> tex [[texture(0)]],
                 sampler smp [[sampler(0)]], uint2 gid [[thread_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]])
{
	tg[tid] = tex.sample(smp, float2(gid)).x;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	out[gid.x] = params.scale.x * tg[0] + float(params.counts[1]);
}

// The width is air.thread_execution_width up to language 2.4, and air.threads_per_simdgroup later.
kernel void k_width_11(device uint *out [[buffer(0)]], constant uint &scale [[buffer(1)]],
                       uint width [[thread_execution_width]], uint gid [[thread_position_in_grid]])
{
	out[gid] = width * scale;
}

struct In11 {
	float4 pos [[attribute(0)]];
	float2 uv [[attribute(1)]];
};

struct Out11 {
	float4 pos [[position]];
	float2 uv;
};

vertex Out11 v_11(In11 in [[stage_in]], constant float4x4 &mvp [[buffer(2)]])
{
	Out11 o;
	o.pos = mvp * in.pos;
	o.uv = in.uv;
	return o;
}

fragment float4 f_11(Out11 in [[stage_in]], texture2d<float> color [[texture(0)]], sampler smp [[sampler(0)]],
                     constant float4 &tint [[buffer(0)]])
{
	return color.sample(smp, in.uv) * tint;
}

// An argument buffer of buffers of each address space among a texture, a sampler, an array of
// textures and constants; a C array of buffers; a struct of members, and an array of them; and
// argument buffers of its own, one holding another, and an array of them.
struct Leaf11 {
	device float *leafOut;
	constant float *leafIn;
};

struct Inner11 {
	constant float *innerIn;
	texture2d<float> innerTex;
	constant Leaf11 *leaf;
};

struct Sub11 {
	texture2d<float> subTex;
	device uint *subOut;
	float subScale;
	constant float4 *subIn;
};

// Two argument buffers whose nodes read alike, their buffers of different address spaces.
struct ReadsDevice11 {
	const device float *same;
};

struct ReadsConstant11 {
	constant float *same;
};

struct Args11 {
	device uint *out;
	texture2d<float> tex;
	sampler smp;
	constant float4 *in;
	const device float *read;
	array<texture2d<float>, 3> texs;
	device float *outs[4];
	float4 color;
	Sub11 one;
	Sub11 subs[2];
	constant Inner11 *inner;
	constant Leaf11 *leaves[2];
	device ReadsDevice11 *readsDevice;
	constant ReadsConstant11 *readsConstant;
	packed_float3 packed;
	device uchar *last;
};

kernel void args_11(constant Args11 &a [[buffer(0)]], device float *plain [[buffer(1)]],
                    uint i [[thread_position_in_grid]])
{
	const float4 t = a.tex.sample(a.smp, float2(0)) + a.texs[2].sample(a.smp, float2(0)) +
	                 a.one.subTex.read(uint2(0)) + a.subs[1].subTex.read(uint2(0)) + a.inner->innerTex.read(uint2(0));
	a.out[i] = uint(t.x);
	a.outs[3][i] = a.in[i].x * a.color.x + a.read[i] + a.packed[1];
	a.one.subOut[i] = uint(a.one.subIn[i].x * a.one.subScale);
	a.subs[1].subOut[i] = uint(a.subs[1].subIn[i].x * a.subs[1].subScale);
	a.inner->leaf->leafOut[i] = a.inner->innerIn[i] + a.inner->leaf->leafIn[i];
	a.leaves[1]->leafOut[i] = a.leaves[1]->leafIn[i];
	a.last[i] = uchar(a.readsDevice->same[i] + a.readsConstant->same[i]);
	plain[i] = t.y;
}

vertex Out11 args_v_11(uint id [[vertex_id]], constant Inner11 &a [[buffer(3)]])
{
	Out11 o;
	o.pos = float4(a.innerIn[id], a.leaf->leafIn[id], 0, 1);
	o.uv = a.innerTex.read(uint2(0)).xy;
	return o;
}

fragment float4 args_f_11(Out11 in [[stage_in]], const device Sub11 &a [[buffer(1)]])
{
	return a.subTex.read(uint2(in.uv)) * a.subIn[0] * a.subScale;
}
