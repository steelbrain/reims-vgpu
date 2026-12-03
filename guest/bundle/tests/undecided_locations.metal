// Functions whose arguments' binding indices function constants give, for
// test_undecided_locations_refused_as_metal: what making them answers where the values lack those
// constants, set them, or put two arguments at one location. The oracle probe that measured
// Metal's answers compiled this source (functions and constants in this order, which numbers the
// globals `__metal_implicit_attr_int_expr_N` its refusals name) on the AMD Radeon Pro 5300M under
// macOS 26.7.1 and the M3 Max under macOS 27.0.1, with the same answers.
#include <metal_stdlib>
using namespace metal;

constant bool kB [[function_constant(1)]];
constant int kIdx [[function_constant(2)]];
constant int kT [[function_constant(3)]];
constant int kS [[function_constant(4)]];
constant int kOpt [[function_constant(5)]];
constant int kJ [[function_constant(6)]];
constant int kOptD = is_function_constant_defined(kOpt) ? kOpt : 3;

kernel void k_tex(device float *out [[buffer(0)]], texture2d<float> t [[texture(kT)]],
                  uint2 gid [[thread_position_in_grid]])
{
	out[gid.x] = t.read(gid).x;
}

kernel void k_smp(device float *out [[buffer(0)]], texture2d<float> t [[texture(0)]], sampler s [[sampler(kS)]],
                  uint2 gid [[thread_position_in_grid]])
{
	out[gid.x] = t.sample(s, float2(gid)).x;
}

kernel void k_texarr(device float *out [[buffer(0)]], array<texture2d<float>, 2> ts [[texture(kT)]],
                     uint2 gid [[thread_position_in_grid]])
{
	out[gid.x] = ts[0].read(gid).x + ts[1].read(gid).x;
}

kernel void k_tg(device float *out [[buffer(0)]], threadgroup float *tg [[threadgroup(kIdx)]],
                 uint gid [[thread_position_in_grid]], uint lid [[thread_position_in_threadgroup]])
{
	tg[lid] = float(gid);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	out[gid] = tg[0];
}

kernel void k_two(device float *out [[buffer(0)]], device const float *a [[buffer(kIdx)]],
                  device const float *b [[buffer(kIdx)]], uint gid [[thread_position_in_grid]])
{
	out[gid] = a[gid] + b[gid];
}

kernel void k_mixed(device float *out [[buffer(0)]], device const float *a [[buffer(kIdx)]],
                    device const float *b [[buffer(kJ)]], device const float *c [[buffer(1)]],
                    uint gid [[thread_position_in_grid]])
{
	out[gid] = a[gid] + b[gid] + c[gid];
}

kernel void k_unused(device float *out [[buffer(0)]], device const float *a [[buffer(kIdx)]],
                     uint gid [[thread_position_in_grid]])
{
	out[gid] = 1;
}

kernel void k_opt(device float *out [[buffer(0)]], device const float *a [[buffer(kOptD)]],
                  uint gid [[thread_position_in_grid]])
{
	out[gid] = a[gid];
}

kernel void k_predidx(device float *out [[buffer(0)]], device const float *a [[buffer(kIdx), function_constant(kB)]],
                      uint gid [[thread_position_in_grid]])
{
	float v = 1;
	if (kB)
		v += a[gid];
	out[gid] = v;
}

struct VO {
	float4 p [[position]];
};

vertex VO v_idx(uint vid [[vertex_id]], device const float4 *p [[buffer(kIdx)]])
{
	VO o;
	o.p = p[vid];
	return o;
}

fragment float4 f_tex(VO in [[stage_in]], texture2d<float> t [[texture(kT)]])
{
	return t.read(uint2(in.p.xy));
}
