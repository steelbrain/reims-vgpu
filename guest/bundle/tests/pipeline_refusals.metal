// The stages of a mesh render pipeline, for the creates the device refuses
// (tests/metal_tools_tests.mm, the case `refusals`).
#include <metal_stdlib>
using namespace metal;

struct RefusedVertex {
	float4 position [[position]];
};

using RefusedMesh = metal::mesh<RefusedVertex, void, 3, 1, metal::topology::triangle>;

[[object]] void refused_object(mesh_grid_properties grid)
{
	grid.set_threadgroups_per_grid(uint3(1, 1, 1));
}

[[mesh]] void refused_mesh(RefusedMesh output, uint thread_index [[thread_index_in_threadgroup]])
{
	if (thread_index == 0)
		output.set_primitive_count(1);
	if (thread_index < 3) {
		RefusedVertex corner;
		corner.position = float4(float(thread_index), 0.0f, 0.0f, 1.0f);
		output.set_vertex(thread_index, corner);
		output.set_index(thread_index, uchar(thread_index));
	}
}

fragment half4 refused_fragment()
{
	return half4(1.0h);
}
