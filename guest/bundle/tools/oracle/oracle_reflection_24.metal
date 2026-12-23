// The shader of pipeline_reflection_check's c_width case, built for Metal 2.4: up to that language
// the compiler gives [[thread_execution_width]] a kind of its own, air.thread_execution_width,
// where from 3.0 on it is [[threads_per_simdgroup]]'s, which this kernel takes beside it.
#include <metal_stdlib>
using namespace metal;

kernel void k_width(device uint *out [[buffer(0)]], uint width [[thread_execution_width]],
                    uint perSimdgroup [[threads_per_simdgroup]], uint unread [[thread_index_in_threadgroup]],
                    uint gid [[thread_position_in_grid]])
{
	out[gid] = width * 256 + perSimdgroup;
}
