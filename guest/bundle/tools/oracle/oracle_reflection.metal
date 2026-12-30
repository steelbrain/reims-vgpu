// The shaders of oracle_reflection.m: render and compute entry points whose pipelines' reflection
// the probe prints, with bindings of every kind the guests' pipelines bind (buffers of scalars,
// vectors, matrices, structs, atomics and argument buffers; textures of each type and access,
// arrays of them; samplers; threadgroup memory), arguments the function never references,
// arguments under function constants, a vertex function's and a kernel's stage input, and an
// object and a mesh function that share a payload; and the kinds tools/pipeline_reflection_check.mm
// adds (nested argument buffers and their arrays, function and intersection tables, acceleration
// structures, imageblocks, framebuffer fetch, functions function constants specialise, and
// post-tessellation vertex functions: their control points' and patch's attributes, in a struct of
// both or as the control points alone, beside built-ins and bindings of their own).
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct Inner {
	float a;
	int2 b;
};

struct Params {
	float scale;
	float2 offset;
	float3 color;
	packed_float3 packed;
	half h;
	uchar4 bytes;
	int counts[3];
	Inner inner;
	float4x4 m;
	bool flag;
	uint2 extent;
	Inner inners[2];
};

kernel void k_basic(device float *out [[buffer(0)]],
                    constant Params &params [[buffer(1)]],
                    device const float4 *in [[buffer(2)]],
                    texture2d<float, access::read> r [[texture(0)]],
                    texture2d<float> s [[texture(1)]],
                    texture2d<float, access::write> w [[texture(2)]],
                    texture2d<half, access::read_write> rw [[texture(3)]],
                    sampler smp [[sampler(0)]],
                    threadgroup float *tg [[threadgroup(0)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]])
{
	float4 v = r.read(gid) + s.sample(smp, float2(params.offset)) + in[gid.x] + float4(rw.read(gid));
	tg[tid] = v.x * params.scale + params.color.y + params.packed.z + float(params.h) +
	          float(params.bytes.w) + float(params.counts[2]) + params.inner.a + params.m[1][2] +
	          (params.flag ? 1.0f : 0.0f) + float(params.extent.y) + float(params.inners[1].b.y);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	w.write(v, gid);
	rw.write(half4(v), gid);
	out[gid.x] = tg[tid ^ 1];
}

kernel void k_unused(device float *used [[buffer(0)]],
                     device float *unused [[buffer(1)]],
                     constant float4 &unusedConstant [[buffer(2)]],
                     texture2d<float> unusedTexture [[texture(0)]],
                     sampler unusedSampler [[sampler(0)]],
                     threadgroup float *unusedMemory [[threadgroup(0)]],
                     uint gid [[thread_position_in_grid]])
{
	used[gid] = 1;
}

kernel void k_types(device atomic_uint *counter [[buffer(0)]],
                    device float4x4 *matrices [[buffer(1)]],
                    device half3 *halves [[buffer(2)]],
                    device char *chars [[buffer(3)]],
                    device Inner *inners [[buffer(4)]],
                    device ulong *longs [[buffer(5)]],
                    device bool *bools [[buffer(6)]],
                    device packed_float3 *packed [[buffer(7)]],
                    device float2x3 *narrow [[buffer(8)]],
                    constant ushort4 &shorts [[buffer(9)]],
                    array<texture2d<float>, 3> textures [[texture(0)]],
                    texture2d_array<float> layered [[texture(3)]],
                    depth2d<float> depth [[texture(4)]],
                    texturecube<half> cube [[texture(5)]],
                    texture3d<uint, access::read> volume [[texture(6)]],
                    texture1d<int, access::write> line [[texture(7)]],
                    texture_buffer<float, access::read> texels [[texture(8)]],
                    texture2d_ms<float, access::read> multisampled [[texture(9)]],
                    depth2d_array<float> depths [[texture(10)]],
                    texturecube_array<float> cubes [[texture(11)]],
                    texture1d_array<float> lines [[texture(12)]],
                    array<sampler, 2> samplers [[sampler(0)]],
                    uint gid [[thread_position_in_grid]])
{
	float v = textures[2].sample(samplers[1], float2(0)).x + layered.sample(samplers[0], float2(0), 1).x +
	          depth.sample(samplers[0], float2(0)) + float(cube.sample(samplers[0], float3(1)).x) +
	          float(volume.read(uint3(gid)).x) + texels.read(gid).x + multisampled.read(uint2(gid), 0).x +
	          depths.sample(samplers[0], float2(0), 0) + cubes.sample(samplers[0], float3(1), 0).x +
	          lines.sample(samplers[0], 0.5f, 0).x;
	atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);
	matrices[gid][0][0] = v;
	halves[gid] = half3(v);
	chars[gid] = char(v);
	inners[gid].a = v;
	longs[gid] = ulong(v);
	bools[gid] = v > 0;
	packed[gid] = packed_float3(v);
	narrow[gid][1][2] = v;
	line.write(int4(int(v) + int(shorts.y)), gid);
}

struct Shared {
	float4 v;
	uint n;
};

kernel void k_more(threadgroup Shared *shared [[threadgroup(0)]],
                   threadgroup float4 *vectors [[threadgroup(1)]],
                   depthcube<float> depthCube [[texture(0)]],
                   depth2d_ms<float> depthMultisampled [[texture(1)]],
                   texture2d_ms_array<float, access::read> multisampledLayers [[texture(2)]],
                   depthcube_array<float> depthCubes [[texture(3)]],
                   constant char &oneChar [[buffer(1)]],
                   constant half &oneHalf [[buffer(2)]],
                   constant half3 &threeHalves [[buffer(3)]],
                   device atomic_int *signedCounter [[buffer(4)]],
                   constant Inner *inners [[buffer(5)]],
                   sampler smp [[sampler(3)]],
                   uint3 group [[threadgroup_position_in_grid]],
                   uint3 perGroup [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint simdgroup [[simdgroup_index_in_threadgroup]],
                   uint3 grid [[threads_per_grid]],
                   uint t [[thread_index_in_threadgroup]])
{
	shared[t].v = vectors[t] + float4(depthCube.sample(smp, float3(1))) + depthMultisampled.read(uint2(0), 0) +
	              multisampledLayers.read(uint2(0), 0, 0) + depthCubes.sample(smp, float3(1), 0);
	shared[t].n = uint(oneChar) + uint(oneHalf) + uint(threeHalves.y) + group.x + perGroup.y + lane + simdgroup +
	              grid.x + uint(inners[1].b.x);
	atomic_fetch_add_explicit(signedCounter, 1, memory_order_relaxed);
}

kernel void k_builtins_only(uint g [[thread_position_in_grid]])
{
}

kernel void k_nothing()
{
}

struct Members {
	texture2d<float> texture [[id(0)]];
	device float *data [[id(1)]];
	sampler smp [[id(2)]];
	float value [[id(3)]];
	array<texture2d<float>, 2> textures [[id(4)]];
	constant Inner *inner [[id(6)]];
	texture2d<float, access::write> written [[id(7)]];
};

kernel void k_argument_buffer(device Members &members [[buffer(0)]],
                              constant Members *more [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              uint gid [[thread_position_in_grid]])
{
	float4 c = members.texture.sample(members.smp, float2(0)) + members.textures[1].sample(members.smp, float2(0));
	members.written.write(c, uint2(gid));
	out[gid] = c.x + members.data[gid] + members.value + members.inner->a + more[1].value;
}

constant bool kOn [[function_constant(0)]];
constant bool kOff [[function_constant(1)]];
constant int kIndex [[function_constant(2)]];

kernel void k_constants(device float *out [[buffer(0)]],
                        device float *on [[buffer(1), function_constant(kOn)]],
                        device float *off [[buffer(2), function_constant(kOff)]],
                        texture2d<float> offTexture [[texture(0), function_constant(kOff)]],
                        texture2d<float> onTexture [[texture(1), function_constant(kOn)]],
                        device float *placed [[buffer(kIndex)]],
                        device float *readWhereOff [[buffer(3)]],
                        uint gid [[thread_position_in_grid]])
{
	float v = placed[gid];
	if (kOn)
		v += on[gid] + onTexture.read(uint2(gid)).x;
	if (kOff)
		v += off[gid] + offTexture.read(uint2(gid)).x + readWhereOff[gid];
	out[gid] = v;
}

struct StageIn {
	float4 position [[attribute(0)]];
	float2 uv [[attribute(1)]];
	float4 unread [[attribute(2)]];
};

kernel void k_stage_in(StageIn in [[stage_in]], device float4 *out [[buffer(0)]],
                       uint gid [[thread_position_in_grid]])
{
	out[gid] = in.position + float4(in.uv, 0, 0);
}

struct VertexOut {
	float4 position [[position]];
	float2 uv;
};

struct Uniforms {
	float4x4 mvp;
	float4 tint;
};

vertex VertexOut v_buffers(uint vid [[vertex_id]], uint iid [[instance_id]],
                           constant Uniforms &uniforms [[buffer(0)]],
                           device const float4 *positions [[buffer(1)]],
                           device const float2 *unusedUV [[buffer(2)]],
                           texture2d<float> heights [[texture(0)]])
{
	VertexOut o;
	o.position = uniforms.mvp * positions[vid + iid] + heights.read(uint2(vid, 0));
	o.uv = uniforms.tint.xy;
	return o;
}

fragment float4 f_textures(VertexOut in [[stage_in]],
                           texture2d<float> color [[texture(0)]],
                           texture2d<float> unusedTexture [[texture(1)]],
                           depth2d<float> shadow [[texture(2)]],
                           sampler smp [[sampler(0)]],
                           sampler unusedSampler [[sampler(1)]],
                           constant float4 &tint [[buffer(0)]],
                           device float *unusedBuffer [[buffer(1)]])
{
	return color.sample(smp, in.uv) * tint + shadow.sample(smp, in.uv);
}

struct VertexIn {
	float4 position [[attribute(0)]];
	float2 uv [[attribute(1)]];
	float4 unread [[attribute(2)]];
};

vertex VertexOut v_stage_in(VertexIn in [[stage_in]], constant float4x4 &mvp [[buffer(3)]])
{
	VertexOut o;
	o.position = mvp * in.position;
	o.uv = in.uv;
	return o;
}

fragment float4 f_plain(VertexOut in [[stage_in]])
{
	return float4(in.uv, 0, 1);
}

vertex void v_only(device float *out [[buffer(0)]], uint vid [[vertex_id]])
{
	out[vid] = 1;
}

struct Targets {
	float4 color [[color(0)]];
	half4 extra [[color(1)]];
};

fragment Targets f_targets(VertexOut in [[stage_in]], constant Params &params [[buffer(0)]])
{
	Targets t;
	t.color = float4(params.scale);
	t.extra = half4(params.h);
	return t;
}

struct Payload {
	float scale;
	uint count;
};

[[object]] void o_payload(object_data Payload &payload [[payload]], mesh_grid_properties grid,
                          constant float &scale [[buffer(0)]], device float *unused [[buffer(1)]],
                          uint tid [[thread_index_in_threadgroup]])
{
	if (tid == 0) {
		payload.scale = scale;
		payload.count = 1;
		grid.set_threadgroups_per_grid(uint3(1, 1, 1));
	}
}

struct MeshVertex {
	float4 position [[position]];
	float2 uv;
};

using TriangleMesh = metal::mesh<MeshVertex, void, 3, 1, metal::topology::triangle>;

[[mesh]] void m_payload(TriangleMesh output, const object_data Payload &payload [[payload]],
                        device const float4 *positions [[buffer(1)]], texture2d<float> unused [[texture(0)]],
                        uint tid [[thread_index_in_threadgroup]])
{
	if (tid == 0) {
		output.set_primitive_count(payload.count);
		output.set_index(0, 0);
		output.set_index(1, 1);
		output.set_index(2, 2);
	}
	if (tid < 3) {
		MeshVertex v;
		v.position = positions[tid] * payload.scale;
		v.uv = float2(0);
		output.set_vertex(tid, v);
	}
}

fragment float4 f_mesh(MeshVertex in [[stage_in]], texture2d<float> color [[texture(0)]], sampler smp [[sampler(0)]])
{
	return color.sample(smp, in.uv);
}

// The cases tools/pipeline_reflection_check.mm adds to the probe's.
struct Arrays {
	float floats[2];
	float4 vectors[2];
	float4x4 matrices[2];
	uint2 pairs[3];
	Inner inners[2];
	short s;
	packed_half3 ph;
};

kernel void k_arrays(constant Arrays &arrays [[buffer(0)]], device float *out [[buffer(1)]],
                     uint gid [[thread_position_in_grid]])
{
	out[gid] = arrays.floats[1] + arrays.vectors[1].x + arrays.matrices[1][2][3] + float(arrays.pairs[2].y) +
	           arrays.inners[1].a + float(arrays.s) + float(arrays.ph.y);
}

kernel void k_predicates(device float *out [[buffer(0)]], device float *on [[buffer(1), function_constant(kOn)]],
                         device float *off [[buffer(2), function_constant(kOff)]],
                         texture2d<float> offTexture [[texture(0), function_constant(kOff)]],
                         uint gid [[thread_position_in_grid]])
{
	float v = 0;
	if (kOn)
		v += on[gid];
	if (kOff)
		v += off[gid] + offTexture.read(uint2(gid)).x;
	out[gid] = v;
}

kernel void k_builtins(device uint *out [[buffer(0)]], uint3 inGroup [[thread_position_in_threadgroup]],
                       uint3 groups [[threadgroups_per_grid]], uint width [[threads_per_simdgroup]],
                       uint simdgroups [[simdgroups_per_threadgroup]], uint quad [[quadgroup_index_in_threadgroup]],
                       uint inQuad [[thread_index_in_quadgroup]], uint quads [[quadgroups_per_threadgroup]],
                       uint3 dispatch [[dispatch_threads_per_threadgroup]], uint3 gid [[thread_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]])
{
	out[tid] = inGroup.x + groups.y + width + simdgroups + quad + inQuad + quads + dispatch.z + gid.y;
}

struct MoreOut {
	float4 position [[position]];
	float3 normal;
	half2 h;
	int i [[flat]];
	uint4 u [[flat]];
	float size [[point_size]];
};

vertex MoreOut v_more(VertexIn in [[stage_in]], uint vid [[vertex_id]], uint base [[base_vertex]],
                      uint baseInstance [[base_instance]], constant float4x4 &mvp [[buffer(3)]])
{
	MoreOut o;
	o.position = mvp * in.position + float4(float(vid + base + baseInstance));
	o.normal = float3(in.uv, 0);
	o.h = half2(in.uv);
	o.i = int(vid);
	o.u = uint4(base);
	o.size = 1;
	return o;
}

fragment float4 f_more(MoreOut in [[stage_in]], bool front [[front_facing]], uint sid [[sample_id]])
{
	return float4(in.normal, float(in.h.x)) + float4(float(in.i + int(in.u.x) + int(front) + int(sid)));
}

// An argument buffer of members of every other kind: a struct of members, an array of them, arrays
// of samplers, buffers, constants and textures, and a pointer to an argument buffer of its own.
struct Leaf {
	texture2d<float> t [[id(0)]];
	sampler s [[id(1)]];
};

struct Child {
	device float *data [[id(0)]];
	float v [[id(1)]];
};

struct Nested {
	Leaf leaf [[id(0)]];
	device float *data [[id(2)]];
	Leaf leaves [[id(3)]] [2];
	array<sampler, 2> samplers [[id(7)]];
	device float *buffers [[id(9)]] [2];
	float4 values [[id(11)]] [2];
	device Child *child [[id(13)]];
	constant Inner *inners [[id(14)]] [2];
	texture2d<float> textures [[id(16)]] [2];
};

kernel void k_nested(device Nested &n [[buffer(0)]], device float *out [[buffer(1)]],
                     uint gid [[thread_position_in_grid]])
{
	float4 c = n.leaf.t.sample(n.leaf.s, float2(0)) + n.leaves[1].t.sample(n.samplers[1], float2(0)) +
	           n.textures[1].sample(n.leaves[0].s, float2(0));
	out[gid] = c.x + n.data[gid] + n.buffers[1][gid] + n.values[1].y + n.child->data[gid] + n.child->v +
	           n.inners[1]->a;
}

// More of them: C arrays of samplers and of pointers to argument buffers, a struct of members that
// holds a struct of members and a C array, and a C array of such structs.
struct Deep {
	Leaf leaf [[id(0)]];
	device float *data [[id(2)]] [2];
};

struct More {
	sampler samplers [[id(0)]] [2];
	device Child *children [[id(2)]] [2];
	Deep deep [[id(4)]];
	Deep deeps [[id(8)]] [2];
};

kernel void k_nested_more(device More &m [[buffer(0)]], device float *out [[buffer(1)]],
                          uint gid [[thread_position_in_grid]])
{
	float4 c = m.deep.leaf.t.sample(m.samplers[1], float2(0)) + m.deeps[1].leaf.t.sample(m.deeps[0].leaf.s, float2(0));
	out[gid] = c.x + m.children[1]->data[gid] + m.deep.data[1][gid] + m.deeps[1].data[0][gid];
}

// A chain of seven argument buffers, each a pointer to the next: past 12 levels of the bundle's
// AIR reader (a layout and a member's node each), the most macOS 27's frameworks take.
struct Deep6 {
	device float *data [[id(0)]];
	float v [[id(1)]];
};

struct Deep5 {
	device Deep6 *next [[id(0)]];
};

struct Deep4 {
	device Deep5 *next [[id(0)]];
};

struct Deep3 {
	device Deep4 *next [[id(0)]];
};

struct Deep2 {
	device Deep3 *next [[id(0)]];
};

struct Deep1 {
	device Deep2 *next [[id(0)]];
	texture2d<float> t [[id(1)]];
};

struct Deep0 {
	device Deep1 *next [[id(0)]];
	Leaf leaf [[id(1)]];
};

kernel void k_deep_ab(device Deep0 &d [[buffer(0)]], device float *out [[buffer(1)]],
                      uint gid [[thread_position_in_grid]])
{
	device Deep6 *last = d.next->next->next->next->next->next;
	out[gid] = last->data[gid] + last->v + d.next->t.read(uint2(0)).x + d.leaf.t.sample(d.leaf.s, float2(0)).x;
}

[[visible]] float twice(float x)
{
	return 2 * x;
}

kernel void k_tables(visible_function_table<float(float)> table [[buffer(0)]],
                     intersection_function_table<triangle_data> intersections [[buffer(1)]],
                     primitive_acceleration_structure primitives [[buffer(2)]],
                     instance_acceleration_structure instances [[buffer(3)]],
                     device float *out [[buffer(4)]], uint gid [[thread_position_in_grid]])
{
	ray r(float3(0), float3(0, 0, 1));
	intersector<triangle_data> i;
	auto hit = i.intersect(r, primitives, intersections);
	intersector<instancing, triangle_data> j;
	auto hit2 = j.intersect(r, instances, 1);
	out[gid] = table[0](float(gid)) + hit.distance + hit2.distance;
}

// An argument buffer of a function table, an intersection function table and acceleration
// structures.
struct Tables {
	visible_function_table<float(float)> table [[id(0)]];
	intersection_function_table<triangle_data> intersections [[id(1)]];
	primitive_acceleration_structure primitives [[id(2)]];
	instance_acceleration_structure instances [[id(3)]];
};

kernel void k_ab_tables(device Tables &t [[buffer(0)]], device float *out [[buffer(1)]],
                        uint gid [[thread_position_in_grid]])
{
	ray r(float3(0), float3(0, 0, 1));
	intersector<triangle_data> i;
	auto hit = i.intersect(r, t.primitives, t.intersections);
	intersector<instancing, triangle_data> j;
	auto hit2 = j.intersect(r, t.instances, 1);
	out[gid] = t.table[0](float(gid)) + hit.distance + hit2.distance;
}

// Vertex amplification's built-ins, in a vertex function and in a fragment function
// (pipeline_reflection_check's r_amplification).
struct AmplifiedOut {
	float4 position [[position]];
	uint view [[flat]];
};

vertex AmplifiedOut v_amplification(uint vid [[vertex_id]], uint view [[amplification_id]],
                                    uint views [[amplification_count]])
{
	AmplifiedOut o;
	o.position = float4(float(vid), float(view), float(views), 1);
	o.view = view;
	return o;
}

fragment float4 f_amplification(AmplifiedOut in [[stage_in]], uint view [[amplification_id]],
                                uint views [[amplification_count]])
{
	return float4(float(in.view), float(view), float(views), 1);
}

// A kernel's built-ins of the dispatch's simdgroups and quadgroups, and its execution width
// (pipeline_reflection_check's c_dispatch_groups).
kernel void k_dispatch_groups(device uint *out [[buffer(0)]], uint width [[thread_execution_width]],
                              uint simdgroups [[dispatch_simdgroups_per_threadgroup]],
                              uint quads [[dispatch_quadgroups_per_threadgroup]],
                              uint tid [[thread_index_in_threadgroup]])
{
	out[tid] = width + simdgroups + quads;
}

kernel void k_more_textures(texture2d<ushort> shorts [[texture(0)]],
                            depth2d_ms_array<float> depths [[texture(1)]],
                            texture_buffer<int, access::read_write> texels [[texture(2)]],
                            texture1d_array<uint, access::read> lines [[texture(3)]],
                            device float *out [[buffer(0)]], uint gid [[thread_position_in_grid]])
{
	out[gid] = float(shorts.read(uint2(gid)).x) + depths.read(uint2(0), 0, 0) + float(texels.read(gid).x) +
	           float(lines.read(gid, 0).x);
}

struct Block {
	float4 c [[color(0)]];
};

kernel void k_imageblock(imageblock<Block, imageblock_layout_implicit> block, device float *out [[buffer(0)]],
                         ushort2 lid [[thread_position_in_threadgroup]])
{
	out[0] = block.read(lid).c.x;
}

// An imageblock of an explicit layout, as Apple GPUs' compute kernels take one, alone and under a
// function constant; and a fragment function's input of its tile's imageblock data.
struct Pixel {
	half4 v;
};

kernel void k_imageblock_explicit(imageblock<Pixel, imageblock_layout_explicit> block,
                                  texture2d<half, access::write> out [[texture(0)]],
                                  ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]])
{
	block.data(lid)->v = half4(gid.x, gid.y, 0, 1);
	threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
	out.write(block.data(lid ^ ushort2(1))->v, gid);
}

// The same imageblock as the kernel's second argument, the texture its first.
kernel void k_imageblock_late(texture2d<half, access::write> out [[texture(1)]],
                              imageblock<Pixel, imageblock_layout_explicit> block,
                              ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]])
{
	block.data(lid)->v = half4(0, gid.y, 0, 1);
	threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
	out.write(block.data(lid ^ ushort2(1, 0))->v, gid);
}

constant bool kBlocks [[function_constant(6)]];

kernel void k_imageblock_if(imageblock<Pixel, imageblock_layout_explicit> block [[function_constant(kBlocks)]],
                            texture2d<half, access::write> out [[texture(0)]],
                            ushort2 lid [[thread_position_in_threadgroup]], uint2 gid [[thread_position_in_grid]])
{
	half4 v = half4(1);
	if (kBlocks) {
		block.data(lid)->v = half4(gid.x, 0, 0, 1);
		threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
		v = block.data(lid)->v;
	}
	out.write(v, gid);
}

struct Stack {
	half4 lo [[raster_order_group(0)]];
	half4 hi [[raster_order_group(0)]];
};

fragment half4 f_imageblock_data(VertexOut in [[stage_in]], Stack s [[imageblock_data]])
{
	return s.lo + s.hi + half4(in.uv.x);
}

// Imageblock data that views a master struct of the tile's imageblock, its members named by their
// user names; and a texture in a raster order group.
struct Master {
	half d [[user(depth), raster_order_group(0)]];
	half4 c [[user(colour), raster_order_group(1)]];
};

struct DepthView {
	half d [[user(depth)]];
};

fragment half4 f_imageblock_master(VertexOut in [[stage_in]], DepthView v [[imageblock_data(Master)]])
{
	return half4(v.d) + half4(in.uv.x);
}

fragment half4 f_rog_texture(VertexOut in [[stage_in]],
                             texture2d<half, access::write> tex [[texture(3), raster_order_group(0)]])
{
	tex.write(half4(in.uv.x), uint2(in.position.xy));
	return half4(in.uv.y);
}

struct Fetched {
	float4 color [[color(0)]];
	half4 extra [[color(1)]];
};

fragment Fetched f_fetch(VertexOut in [[stage_in]], float4 last [[color(0)]], half4 other [[color(1)]])
{
	Fetched f;
	f.color = last * 0.5 + float4(other);
	f.extra = other;
	return f;
}

// A colour attachment's read in a raster order group, and one at an index a function constant gives.
fragment float4 f_fetch_group(VertexOut in [[stage_in]], float4 last [[color(0), raster_order_group(0)]])
{
	return last * 0.5 + float4(in.uv, 0, 0);
}

constant uint kFetchAt [[function_constant(5)]];

fragment float4 f_fetch_at(VertexOut in [[stage_in]], float4 last [[color(kFetchAt)]])
{
	return last * 0.25 + float4(in.uv, 0, 0);
}

fragment float4 f_tables(VertexOut in [[stage_in]], primitive_acceleration_structure primitives [[buffer(0)]],
                         visible_function_table<float(float)> table [[buffer(1)]])
{
	ray r(float3(in.uv, 0), float3(0, 0, 1));
	intersector<triangle_data> i;
	auto hit = i.intersect(r, primitives);
	return float4(hit.distance + table[0](in.uv.x));
}

// Functions function constants specialise: a binding index and a predicate that are expressions of
// constants, a switch and a select on one, and an optional constant.
constant int kPlus = kIndex + 1;
constant bool kEither = kOn || kOff;
constant int kMode [[function_constant(3)]];
constant bool kOpt [[function_constant(4)]];
constant bool kOptDefined = is_function_constant_defined(kOpt);

kernel void k_specialised(device float *out [[buffer(0)]], device float *plus [[buffer(kPlus)]],
                          device float *either [[buffer(9), function_constant(kEither)]],
                          device float *modeOne [[buffer(10)]], device float *optional [[buffer(11)]],
                          texture2d<float> modeTwo [[texture(0)]], sampler smp [[sampler(0)]],
                          uint gid [[thread_position_in_grid]])
{
	float v = plus[gid];
	if (kEither)
		v += either[gid];
	switch (kMode) {
	case 1:
		v += modeOne[gid];
		break;
	default:
		break;
	}
	if (kOptDefined && kOpt)
		v += optional[gid];
	float4 x = modeTwo.sample(smp, float2(0));
	v = kMode == 2 ? v + x.x : v;
	out[gid] = v;
}

struct SpecialisedOut {
	float4 position [[position]];
	float2 uv;
};

vertex SpecialisedOut v_specialised(VertexIn in [[stage_in]], constant float4x4 &mvp [[buffer(3)]],
                                    device const float2 *uvs [[buffer(4)]], uint vid [[vertex_id]])
{
	SpecialisedOut o;
	o.position = mvp * in.position;
	o.uv = kMode == 1 ? in.uv : (kMode == 2 ? uvs[vid] : float2(0));
	return o;
}

// Post-tessellation vertex functions. A patch's control points are the attributes of a buffer whose
// layout steps per control point (0 and 1, one unread), and a patch's own attributes those of a
// buffer whose layout steps per patch (3): pipeline_reflection_check's r_patch_* cases.
struct PatchPoint {
	float4 position [[attribute(0)]];
	float2 uv [[attribute(1)]];
	float4 unread [[attribute(2)]];
};

struct PatchIn {
	patch_control_point<PatchPoint> points;
	float4 tint [[attribute(3)]];
};

[[patch(quad, 4)]] vertex VertexOut v_patch(PatchIn in [[stage_in]], float2 uv [[position_in_patch]],
                                            uint patch [[patch_id]], constant float4x4 &mvp [[buffer(4)]],
                                            texture2d<float> heights [[texture(1)]],
                                            device const float *unusedBuffer [[buffer(5)]])
{
	VertexOut o;
	float4 p = mix(mix(in.points[0].position, in.points[1].position, uv.x),
	               mix(in.points[3].position, in.points[2].position, uv.x), uv.y);
	o.position = mvp * (p + in.tint + heights.read(uint2(patch, 0)));
	o.uv = in.points[0].uv;
	return o;
}

[[patch(triangle, 3)]] vertex VertexOut v_patch_points(patch_control_point<PatchPoint> points [[stage_in]],
                                                       float3 bc [[position_in_patch]],
                                                       uint iid [[instance_id]])
{
	VertexOut o;
	o.position = points[0].position * bc.x + points[1].position * bc.y + points[2].position * bc.z +
	             float4(float(iid));
	o.uv = points[1].uv;
	return o;
}

[[patch(quad)]] vertex VertexOut v_patch_buffers(float2 uv [[position_in_patch]], uint patch [[patch_id]],
                                                 device const float4 *points [[buffer(0)]])
{
	VertexOut o;
	o.position = points[patch * 4] + float4(uv, 0, 0);
	o.uv = uv;
	return o;
}

[[patch(triangle, 3)]] vertex VertexOut v_patch_plain(patch_control_point<PatchPoint> points [[stage_in]])
{
	VertexOut o;
	o.position = points[0].position + points[2].position;
	o.uv = points[1].uv;
	return o;
}

[[patch(quad, 4)]] vertex VertexOut v_patch_unused(patch_control_point<PatchPoint> points [[stage_in]],
                                                   float2 uv [[position_in_patch]])
{
	VertexOut o;
	o.position = points[0].position;
	o.uv = points[3].uv;
	return o;
}

// Buffers of no pointee type, used and unused (pipeline_reflection_check's c_void).
kernel void k_void(device void *raw [[buffer(0)]], constant void *fixed [[buffer(1)]],
                   const device void *unread [[buffer(2)]], device float *out [[buffer(3)]],
                   uint gid [[thread_position_in_grid]])
{
	device float4 *points = (device float4 *)raw;
	out[gid] = points[gid].x + ((constant float *)fixed)[1];
	points[gid] = 0;
}

// An argument buffer's pointers of no pointee type (c_ab_void).
struct VoidMembers {
	device void *raw [[id(0)]];
	constant void *fixed [[id(1)]];
	device float *out [[id(2)]];
};

kernel void k_ab_void(device VoidMembers &m [[buffer(0)]], uint gid [[thread_position_in_grid]])
{
	m.out[gid] = ((device float *)m.raw)[gid] + ((constant float *)m.fixed)[1];
}

// Buffers of types of no size: a struct the program only declares, and a rate map's data
// (pipeline_reflection_check's c_opaque).
struct OnlyDeclared;

kernel void k_opaque(device OnlyDeclared *raw [[buffer(0)]], constant OnlyDeclared *fixed [[buffer(1)]],
                     constant rasterization_rate_map_data &map [[buffer(2)]], device float *out [[buffer(3)]],
                     uint gid [[thread_position_in_grid]])
{
	rasterization_rate_map_decoder decoder(map);
	out[gid] = ((device float *)raw)[gid] + ((constant float *)fixed)[1] +
	           decoder.map_physical_to_screen_coordinates(float2(gid, 0)).x;
}

// The same as an argument buffer's members, and an array of them (c_ab_opaque).
struct OpaqueMembers {
	device OnlyDeclared *raw [[id(0)]];
	constant OnlyDeclared *fixed [[id(1)]];
	constant rasterization_rate_map_data *map [[id(2)]];
	constant OnlyDeclared *each [[id(3)]][2];
	device float *out [[id(5)]];
};

kernel void k_ab_opaque(device OpaqueMembers &m [[buffer(0)]], uint gid [[thread_position_in_grid]])
{
	rasterization_rate_map_decoder decoder(*m.map);
	m.out[gid] = ((device float *)m.raw)[gid] + ((constant float *)m.fixed)[1] + ((constant float *)m.each[1])[0] +
	             decoder.map_physical_to_screen_coordinates(float2(gid, 0)).x;
}

// An argument buffer's command buffer and pipeline states, as a kernel that encodes an indirect
// command buffer's commands takes them (c_ab_render_commands, c_ab_compute_commands).
struct RenderCommands {
	command_buffer commands [[id(0)]];
	render_pipeline_state state [[id(1)]];
	device float *out [[id(2)]];
};

kernel void k_ab_render_commands(device RenderCommands &m [[buffer(0)]], uint gid [[thread_position_in_grid]])
{
	render_command c(m.commands, gid);
	c.set_render_pipeline_state(m.state);
	c.draw_primitives(primitive_type::triangle, 0, 3, 1, 0);
	m.out[gid] = 1;
}

struct ComputeCommands {
	command_buffer commands [[id(0)]];
	compute_pipeline_state state [[id(1)]];
	device float *out [[id(2)]];
};

kernel void k_ab_compute_commands(device ComputeCommands &m [[buffer(0)]], uint gid [[thread_position_in_grid]])
{
	compute_command c(m.commands, gid);
	c.set_compute_pipeline_state(m.state);
	c.concurrent_dispatch_threadgroups(uint3(1), uint3(1));
	m.out[gid] = 1;
}
