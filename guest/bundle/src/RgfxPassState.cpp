/*
 * RgfxPassState: the state and bindings an encoder's ops leave, and with them the cut of a stream in
 * two (RgfxEncoder::cut). An encoder starts from Metal's defaults, so the second part sets again
 * what the first one set last.
 */

#include <algorithm>
#include <cstring>
#include <tuple>
#include <vector>

#include "RgfxEncoder.hpp"

namespace {

// Metal's values (MTLRenderPass.h, MTLRenderCommandEncoder.h).
constexpr uint32_t kLoadActionLoad = 1;
constexpr uint32_t kStoreActionDontCare = 0;
constexpr uint32_t kStoreActionStore = 1;
constexpr uint32_t kStoreActionUnknown = 4;
constexpr uint64_t kVisibilityDisabled = 0;

template <typename T> T read(const uint8_t *at)
{
	T value;
	std::memcpy(&value, at, sizeof(value));
	return value;
}

} // namespace

/// The latest of each kind of state and of each binding among the ops it takes, those of a blit
/// encoder and of the vertex, fragment and compute stages.
class RgfxPassState {
public:
	/// Takes the op at `at`: whether its encoder may be cut after it.
	bool take(const uint8_t *at);
	/// Makes on `to` what the ops taken left.
	void put(RgfxEncoder &to);

private:
	static constexpr size_t kStages = 3; // vertex, fragment, compute
	// The stages of a compute encoder's use, whose op names none.
	static constexpr uint64_t kUsedByKernels = UINT64_MAX;
	// Metal's argument tables (Metal Feature Set Tables): 31 buffers, 128 textures, 16 samplers.
	static constexpr uint64_t kBuffers = 32;
	static constexpr uint64_t kTextures = 128;
	static constexpr uint64_t kSamplers = 32;
	enum One : uint64_t {
		kPipeline,
		kDepthStencil,
		kViewport,
		kScissor,
		kCull,
		kFront,
		kFill,
		kDepthClip,
		kProvoking,
		kDepthBias,
		kBlend,
		kStencilReference,
		kRestart,
		kLineWidth,
		kVisibility,
		kKernel,
		kStageInRegion,
		kThreadgroupMemory, // kBuffers of them, by index
		kOnes = kThreadgroupMemory + kBuffers
	};
	struct Use {
		uint64_t stages; // 0 where a render encoder's use names none
		uint64_t usage;
		RgfxResourceBinding resource;

		auto key() const { return std::tie(stages, usage, resource.obj_id, resource.kind); }
	};
	template <typename Binding, uint64_t kCount> struct Table {
		Binding at[kCount];
		bool set[kCount] = {};

		/// Sets the bindings a range op's body holds; false past the table.
		bool take(const uint8_t *body)
		{
			const auto range = read<RgfxOpBindRange>(body);
			if (range.location > kCount || range.length > kCount - range.location)
				return false;
			for (uint64_t i = 0; i < range.length; i++) {
				at[range.location + i] =
				    read<Binding>(body + sizeof(range) + static_cast<size_t>(i) * sizeof(Binding));
				set[range.location + i] = true;
			}
			return true;
		}
		bool put(uint64_t index, const Binding &binding)
		{
			if (index >= kCount)
				return false;
			at[index] = binding;
			set[index] = true;
			return true;
		}
		/// The op `tag` of each run of set bindings.
		void put(RgfxEncoder &to, uint16_t tag) const
		{
			for (uint64_t i = 0; i < kCount; i++) {
				const uint64_t from = i;
				while (i < kCount && set[i])
					i++;
				if (i != from)
					to.setBindings(tag, from, &at[from], static_cast<uint32_t>(i - from));
			}
		}
	};
	struct Stage {
		Table<RgfxBufferBinding, kBuffers> buffers;
		Table<RgfxTextureBinding, kTextures> textures;
		Table<RgfxSamplerBinding, kSamplers> samplers;
		Table<RgfxSamplerLodBinding, kSamplers> clamped; // those with an LOD clamp of their own

		bool offset(const uint8_t *body)
		{
			const auto op = read<RgfxOpSetBufferOffset>(body);
			if (op.index >= kBuffers || !buffers.set[op.index])
				return false;
			buffers.at[op.index].offset = op.offset;
			return true;
		}
		// An index holds one sampler, set with a clamp or without.
		bool sampler(const uint8_t *body, bool clamps)
		{
			if (!(clamps ? clamped.take(body) : samplers.take(body)))
				return false;
			const auto range = read<RgfxOpBindRange>(body);
			for (uint64_t i = range.location; i < range.location + range.length; i++)
				(clamps ? samplers.set : clamped.set)[i] = false;
			return true;
		}
	};

	bool one(uint64_t kind, const uint8_t *at)
	{
		m_ones[kind] = at;
		return true;
	}

	const uint8_t *m_ones[kOnes] = {};
	Stage m_stages[kStages];
	std::vector<Use> m_uses;
};

bool RgfxPassState::take(const uint8_t *at)
{
	const auto op = read<RgfxOpHeader>(at);
	const uint8_t *body = at + RGFX_OP_BODY_OFFSET;
	Stage &vertex = m_stages[0];
	Stage &fragment = m_stages[1];
	Stage &kernel = m_stages[2];
	const auto buffer = [body](Stage &stage) {
		const auto set = read<RgfxOpSetBuffer>(body);
		return stage.buffers.put(set.index, RgfxBufferBinding{set.buffer_obj_id, set.offset});
	};
	switch (op.tag) {
	case RGFX_OP_RENDER_DRAW_PRIMITIVES:
	case RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES:
	case RGFX_OP_RENDER_DRAW_PRIMITIVES_INSTANCES:
	case RGFX_OP_RENDER_DRAW_PRIMITIVES_BASE:
	case RGFX_OP_RENDER_DRAW_PRIMITIVES_INDIRECT:
	case RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INSTANCES:
	case RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_BASE:
	case RGFX_OP_RENDER_DRAW_INDEXED_PRIMITIVES_INDIRECT:
		return true;
	case RGFX_OP_RENDER_SET_RENDER_PIPELINE_STATE:
		return one(kPipeline, at);
	case RGFX_OP_RENDER_SET_DEPTH_STENCIL_STATE:
		return one(kDepthStencil, at);
	case RGFX_OP_RENDER_SET_VIEWPORT:
	case RGFX_OP_RENDER_SET_VIEWPORTS:
		return one(kViewport, at);
	case RGFX_OP_RENDER_SET_SCISSOR_RECT:
	case RGFX_OP_RENDER_SET_SCISSOR_RECTS:
		return one(kScissor, at);
	case RGFX_OP_RENDER_SET_CULL_MODE:
		return one(kCull, at);
	case RGFX_OP_RENDER_SET_FRONT_FACING_WINDING:
		return one(kFront, at);
	case RGFX_OP_RENDER_SET_TRIANGLE_FILL_MODE:
		return one(kFill, at);
	case RGFX_OP_RENDER_SET_DEPTH_CLIP_MODE_SPI:
		return one(kDepthClip, at);
	case RGFX_OP_RENDER_SET_PROVOKING_VERTEX_MODE:
		return one(kProvoking, at);
	case RGFX_OP_RENDER_SET_DEPTH_BIAS:
		return one(kDepthBias, at);
	case RGFX_OP_RENDER_SET_BLEND_COLOR_RED:
		return one(kBlend, at);
	case RGFX_OP_RENDER_SET_STENCIL_FRONT_REFERENCE_VALUE:
		return one(kStencilReference, at);
	case RGFX_OP_RENDER_SET_PRIMITIVE_RESTART_ENABLED:
		return one(kRestart, at);
	case RGFX_OP_RENDER_SET_LINE_WIDTH:
		return one(kLineWidth, at);
	case RGFX_OP_RENDER_SET_VISIBILITY_RESULT_MODE:
		// A query's count is of one pass: a later one sets its word anew.
		return read<RgfxOpSetVisibilityResultMode>(body).mode == kVisibilityDisabled &&
		       one(kVisibility, at);
	case RGFX_OP_RENDER_SET_VERTEX_BUFFER:
		return buffer(vertex);
	case RGFX_OP_RENDER_SET_FRAGMENT_BUFFER:
		return buffer(fragment);
	case RGFX_OP_RENDER_SET_VERTEX_BUFFER_OFFSET:
		return vertex.offset(body);
	case RGFX_OP_RENDER_SET_FRAGMENT_BUFFER_OFFSET:
		return fragment.offset(body);
	case RGFX_OP_RENDER_SET_VERTEX_BUFFERS:
		return vertex.buffers.take(body);
	case RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS:
		return fragment.buffers.take(body);
	case RGFX_OP_RENDER_SET_FRAGMENT_TEXTURE: {
		const auto set = read<RgfxOpSetTexture>(body);
		return fragment.textures.put(set.index, RgfxTextureBinding{set.texture_obj_id});
	}
	case RGFX_OP_RENDER_SET_VERTEX_TEXTURES:
		return vertex.textures.take(body);
	case RGFX_OP_RENDER_SET_FRAGMENT_TEXTURES:
		return fragment.textures.take(body);
	case RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES:
		return vertex.sampler(body, false);
	case RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES:
		return fragment.sampler(body, false);
	case RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES_LOD_CLAMPS:
		return vertex.sampler(body, true);
	case RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES_LOD_CLAMPS:
		return fragment.sampler(body, true);
	case RGFX_OP_RENDER_USE_RESOURCES: {
		const auto head = read<RgfxOpUseResources>(body);
		for (uint64_t i = 0; i < head.count; i++)
			m_uses.push_back({0, head.usage,
			                  read<RgfxResourceBinding>(body + sizeof(head) +
			                                            i * sizeof(RgfxResourceBinding))});
		return true;
	}
	case RGFX_OP_RENDER_USE_RESOURCES_STAGES: {
		const auto head = read<RgfxOpUseResourcesStages>(body);
		if (head.stages == 0)
			return false;
		for (uint64_t i = 0; i < head.count; i++)
			m_uses.push_back({head.stages, head.usage,
			                  read<RgfxResourceBinding>(body + sizeof(head) +
			                                            i * sizeof(RgfxResourceBinding))});
		return true;
	}
	case RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS:
	case RGFX_OP_COMPUTE_DISPATCH_THREADGROUPS_INDIRECT:
	case RGFX_OP_COMPUTE_DISPATCH_THREADS:
		return true;
	case RGFX_OP_COMPUTE_SET_COMPUTE_PIPELINE_STATE:
		return one(kKernel, at);
	case RGFX_OP_COMPUTE_SET_STAGE_IN_REGION:
	case RGFX_OP_COMPUTE_SET_STAGE_IN_REGION_INDIRECT:
		return one(kStageInRegion, at);
	case RGFX_OP_COMPUTE_SET_THREADGROUP_MEMORY_LENGTH: {
		const uint64_t index = read<RgfxOpSetThreadgroupLength>(body).index;
		return index < kBuffers && one(kThreadgroupMemory + index, at);
	}
	case RGFX_OP_COMPUTE_SET_BUFFER_OFFSET:
		return kernel.offset(body);
	case RGFX_OP_COMPUTE_SET_BUFFERS:
		return kernel.buffers.take(body);
	case RGFX_OP_COMPUTE_SET_TEXTURE: {
		const auto set = read<RgfxOpSetTexture>(body);
		return kernel.textures.put(set.index, RgfxTextureBinding{set.texture_obj_id});
	}
	case RGFX_OP_COMPUTE_SET_TEXTURES:
		return kernel.textures.take(body);
	case RGFX_OP_COMPUTE_SET_SAMPLER_STATES:
		return kernel.sampler(body, false);
	case RGFX_OP_COMPUTE_SET_SAMPLER_STATES_LOD_CLAMPS:
		return kernel.sampler(body, true);
	case RGFX_OP_COMPUTE_USE_RESOURCES: {
		const auto head = read<RgfxComputeOpUseResources>(body);
		for (uint64_t i = 0; i < head.count; i++) {
			const auto used = read<RgfxComputeResourceRef>(body + sizeof(head) +
			                                               i * sizeof(RgfxComputeResourceRef));
			m_uses.push_back({kUsedByKernels, head.usage, {used.obj_id, used.kind, 0}});
		}
		return true;
	}
	case RGFX_OP_BLIT_COPY_BUFFER_TO_BUFFER:
	case RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE:
	case RGFX_OP_BLIT_COPY_BUFFER_TO_TEXTURE_OPTIONS:
	case RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER:
	case RGFX_OP_BLIT_COPY_TEXTURE_TO_BUFFER_OPTIONS:
	case RGFX_OP_BLIT_COPY_TEXTURE_REGION:
	case RGFX_OP_BLIT_COPY_TEXTURE_SLICES:
	case RGFX_OP_BLIT_FILL_BUFFER:
	case RGFX_OP_BLIT_GENERATE_MIPMAPS:
	case RGFX_OP_BLIT_OPTIMIZE_FOR_CPU:
	case RGFX_OP_BLIT_OPTIMIZE_FOR_CPU_SLICE:
	case RGFX_OP_BLIT_OPTIMIZE_FOR_GPU:
	case RGFX_OP_BLIT_OPTIMIZE_FOR_GPU_SLICE:
	case RGFX_OP_BLIT_SYNCHRONIZE_RESOURCE:
	case RGFX_OP_BLIT_SYNCHRONIZE_TEXTURE:
		return true;
	default:
		return false;
	}
}

void RgfxPassState::put(RgfxEncoder &to)
{
	for (const uint8_t *at : m_ones) {
		if (at == nullptr)
			continue;
		const uint32_t len = read<RgfxOpHeader>(at).len;
		std::memcpy(to.reserve(len), at, len);
	}
	static constexpr uint16_t kTags[kStages][4] = {
	    {RGFX_OP_RENDER_SET_VERTEX_BUFFERS, RGFX_OP_RENDER_SET_VERTEX_TEXTURES,
	     RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES,
	     RGFX_OP_RENDER_SET_VERTEX_SAMPLER_STATES_LOD_CLAMPS},
	    {RGFX_OP_RENDER_SET_FRAGMENT_BUFFERS, RGFX_OP_RENDER_SET_FRAGMENT_TEXTURES,
	     RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES,
	     RGFX_OP_RENDER_SET_FRAGMENT_SAMPLER_STATES_LOD_CLAMPS},
	    {RGFX_OP_COMPUTE_SET_BUFFERS, RGFX_OP_COMPUTE_SET_TEXTURES,
	     RGFX_OP_COMPUTE_SET_SAMPLER_STATES, RGFX_OP_COMPUTE_SET_SAMPLER_STATES_LOD_CLAMPS}};
	for (size_t i = 0; i < kStages; i++) {
		m_stages[i].buffers.put(to, kTags[i][0]);
		m_stages[i].textures.put(to, kTags[i][1]);
		m_stages[i].samplers.put(to, kTags[i][2]);
		m_stages[i].clamped.put(to, kTags[i][3]);
	}
	// Each use once, those of the same stages and usage in one op.
	std::sort(m_uses.begin(), m_uses.end(),
	          [](const Use &a, const Use &b) { return a.key() < b.key(); });
	m_uses.erase(std::unique(m_uses.begin(), m_uses.end(),
	                         [](const Use &a, const Use &b) { return a.key() == b.key(); }),
	             m_uses.end());
	std::vector<RgfxResourceBinding> run;
	std::vector<RgfxComputeResourceRef> used;
	for (size_t i = 0; i < m_uses.size();) {
		const Use &first = m_uses[i];
		run.clear();
		for (; i < m_uses.size() && m_uses[i].stages == first.stages && m_uses[i].usage == first.usage;
		     i++)
			run.push_back(m_uses[i].resource);
		if (first.stages == kUsedByKernels) {
			used.clear();
			for (const RgfxResourceBinding &one : run)
				used.push_back({one.kind, 0, one.obj_id});
			to.computeUseResources(used.data(), static_cast<uint32_t>(used.size()), first.usage);
		} else if (first.stages == 0)
			to.renderUseResources(run.data(), static_cast<uint32_t>(run.size()), first.usage);
		else
			to.renderUseResourcesStages(run.data(), static_cast<uint32_t>(run.size()), first.usage,
			                            first.stages);
	}
}

const char *RgfxEncoder::cut(RgfxEncoder &rest)
{
	// A message in a block or in pieces is past being cut, and one with a naming a commit may change
	// (noteDrawn) or a copy it syncs (noteShadowUse) is one the parts would each do that for.
	if (m_inBlock || m_pieced != 0 || m_prefix != 0)
		return "its ops are partly with the host";
	if (!m_drawn.empty() || !m_shadowUses.empty())
		return "a buffer it draws from is copied at the commit";
	uint8_t *const encoder = m_encoderOpen ? m_ops + m_encoderAt : m_cur;
	// The encoders before the open one go in the first part whole: but not a signal, whose waiter
	// runs once the buffer is committed, nor what is behind a wait.
	for (const uint8_t *at = m_ops; at != encoder;) {
		const auto op = read<RgfxOpHeader>(at);
		if (op.tag == RGFX_OP_SIGNAL_EVENT || op.tag == RGFX_OP_WAIT_EVENT ||
		    op.tag == RGFX_OP_SUBMITTED || op.tag == RGFX_OP_SCHEDULED_WANTED ||
		    op.tag == RGFX_OP_ENCODER_BEGIN_VIDEO)
			return "an event or video work comes before";
		at += op.len;
	}
	if (m_encoderOpen) {
		const auto begin = read<RgfxOpHeader>(encoder);
		RgfxPassState state;
		for (const uint8_t *at = encoder + begin.len; at != m_cur; at += read<RgfxOpHeader>(at).len) {
			if (!state.take(at))
				return "a query counts, or an op of the encoder is none to cut after";
		}
		if (begin.tag == RGFX_OP_ENCODER_BEGIN_RENDER) {
			if (const char *why = cutRenderPass(encoder, rest))
				return why;
		} else if (begin.tag == RGFX_OP_ENCODER_BEGIN_COMPUTE ||
		           begin.tag == RGFX_OP_ENCODER_BEGIN_BLIT) {
			rest.opened(begin.tag);
			std::memcpy(rest.reserve(begin.len), encoder, begin.len);
		} else {
			return "its encoder is of another kind";
		}
		state.put(rest);
		endEncoder();
	}

	rest.m_startBytes = rest.streamBytes();
	rest.m_renders = m_renders;
	rest.m_keepStamp = m_keepStamp;
	rest.m_lastKept = m_lastKept;
	std::copy(std::begin(m_named), std::end(m_named), std::begin(rest.m_named));
	rest.m_renderStateSet = m_renderStateSet;
	rest.m_surfaceWrites = m_surfaceWrites;
	rest.m_surfaceUses = m_surfaceUses;
	rest.m_surfaceSyncs = m_surfaceSyncs;
	rest.m_compiles = m_compiles;
	rest.m_heapHomes = m_heapHomes;
	rest.m_indirectTextureWrites = m_indirectTextureWrites;
	return nullptr;
}

const char *RgfxEncoder::cutRenderPass(uint8_t *pass, RgfxEncoder &rest)
{
	uint8_t *const body = pass + RGFX_OP_BODY_OFFSET;
	auto first = read<RgfxRenderPassDesc>(body);
	if ((first.flags & (RGFX_PASS_FLAG_SAMPLE_POSITIONS | RGFX_PASS_FLAG_RATE_MAP)) != 0)
		return "the pass has sample positions or a rate map";
	std::vector<RgfxRenderPassColorAttachment> colors(first.color_count);
	if (!colors.empty())
		std::memcpy(colors.data(), body + RGFX_RENDER_PASS_COLOR_OFFSET,
		            colors.size() * sizeof(colors[0]));
	const auto whole = [](const auto &a) {
		return a.texture_obj_id == 0 ||
		       (a.resolve_texture_obj_id == 0 &&
		        (a.store_action == kStoreActionDontCare || a.store_action == kStoreActionStore ||
		         a.store_action == kStoreActionUnknown));
	};
	if (!whole(first.depth) || !whole(first.stencil) ||
	    !std::all_of(colors.begin(), colors.end(), whole))
		return "an attachment resolves";

	// The pass again, on what this part stores.
	auto second = first;
	std::vector<RgfxRenderPassColorAttachment> loaded = colors;
	const auto load = [](auto &a) {
		if (a.texture_obj_id != 0)
			a.load_action = kLoadActionLoad;
	};
	load(second.depth);
	load(second.stencil);
	std::for_each(loaded.begin(), loaded.end(), load);
	RgfxRenderPassVisibility visibility;
	const bool visible = (first.flags & RGFX_PASS_FLAG_VISIBILITY_RESULT) != 0;
	if (visible)
		visibility = read<RgfxRenderPassVisibility>(body + RGFX_RENDER_PASS_COLOR_OFFSET +
		                                            colors.size() * sizeof(colors[0]));
	rest.beginRenderPass(second, loaded.data(), first.color_count, nullptr,
	                     visible ? &visibility : nullptr);

	const auto store = [](auto &a) {
		if (a.texture_obj_id != 0)
			a.store_action = kStoreActionStore;
	};
	store(first.depth);
	store(first.stencil);
	std::for_each(colors.begin(), colors.end(), store);
	std::memcpy(body, &first, sizeof(first));
	if (!colors.empty())
		std::memcpy(body + RGFX_RENDER_PASS_COLOR_OFFSET, colors.data(),
		            colors.size() * sizeof(colors[0]));
	return nullptr;
}
