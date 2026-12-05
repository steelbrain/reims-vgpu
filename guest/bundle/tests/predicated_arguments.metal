// The functions of tests/shell_tests.mm's test_function_reflection_of_predicated_arguments:
// arguments under function constants (`[[buffer(n), function_constant(k)]]`), under expressions of
// them, under a constant's default where it has no value, and at indices constants compute, in a
// vertex, a fragment and a kernel function. They are the functions the oracle probe predref
// measured (a 2019 MacBook Pro, macOS 26.7.1, the AMD Radeon Pro 5300M), made by name and with
// values that lack some constants. Our own source; the Makefile builds it, and nothing of it is
// committed but this.
#include <metal_stdlib>
using namespace metal;

constant bool kA [[function_constant(0)]];
constant bool kB [[function_constant(1)]];
// A predicate with a default: kA where it has a value, else true.
constant bool kAd = is_function_constant_defined(kA) ? kA : true;

struct VOut {
	float4 position [[position]];
	float4 color;
};

vertex VOut v_pred(uint vid [[vertex_id]], device const float4 *positions [[buffer(0)]],
                   device const float4 *extra [[buffer(1), function_constant(kA)]],
                   texture2d<float> tex [[texture(0), function_constant(kA)]],
                   constant float4 &tint [[buffer(2), function_constant(kB)]])
{
	VOut o;
	o.position = positions[vid];
	o.color = float4(1);
	if (kA) {
		o.position += extra[vid];
		o.color = tex.read(uint2(vid, 0));
	}
	if (kB)
		o.color *= tint;
	return o;
}

fragment float4 f_pred(VOut in [[stage_in]], constant float4 &base [[buffer(0)]],
                       texture2d<float> detail [[texture(0), function_constant(kA)]],
                       sampler smp [[sampler(0), function_constant(kA)]],
                       constant float4 &tint [[buffer(1), function_constant(kB)]])
{
	float4 c = in.color * base;
	if (kA)
		c *= detail.sample(smp, in.position.xy);
	if (kB)
		c *= tint;
	return c;
}

kernel void k_pred(device float *out [[buffer(0)]], device const float *in [[buffer(1), function_constant(kA)]],
                   device const float *more [[buffer(2), function_constant(kB)]],
                   uint gid [[thread_position_in_grid]])
{
	float v = float(gid);
	if (kA)
		v += in[gid];
	if (kB)
		v += more[gid];
	out[gid] = v;
}

vertex VOut v_dflt(uint vid [[vertex_id]], device const float4 *positions [[buffer(0)]],
                   device const float4 *extra [[buffer(1), function_constant(kAd)]])
{
	VOut o;
	o.position = positions[vid];
	if (kAd)
		o.position += extra[vid];
	o.color = float4(1);
	return o;
}

// Predicates that are expressions of constants.
constant bool kAorB = kA || kB;
constant bool kAandB = kA && kB;
constant bool kNotA = !kA;

kernel void k_expr(device float *out [[buffer(0)]], device const float *either [[buffer(1), function_constant(kAorB)]],
                   device const float *both [[buffer(2), function_constant(kAandB)]],
                   device const float *notA [[buffer(3), function_constant(kNotA)]],
                   uint gid [[thread_position_in_grid]])
{
	float v = 1;
	if (kAorB)
		v += either[gid];
	if (kAandB)
		v += both[gid];
	if (kNotA)
		v += notA[gid];
	out[gid] = v;
}

// A binding index a function constant gives, and one computed from it.
constant int kIdx [[function_constant(2)]];
constant int kIdxPlus = kIdx + 1;

kernel void k_index(device float *out [[buffer(0)]], device const float *at [[buffer(kIdx)]],
                    device const float *after [[buffer(kIdxPlus)]], uint gid [[thread_position_in_grid]])
{
	out[gid] = at[gid] + after[gid];
}
