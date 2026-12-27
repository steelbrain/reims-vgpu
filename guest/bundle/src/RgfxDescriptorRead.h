/*
 * RgfxDescriptorRead: reads of an app's Metal descriptor that leave it as it was.
 *
 * Some of a descriptor's getters make what they answer where the app set nothing: a subscript of a
 * pipeline's or a pass's colorAttachments makes the entry, and a compute descriptor's
 * stageInputDescriptor its descriptor. A pipeline descriptor so read equals no fresh one any more
 * (-isEqual:), and a compute pipeline's or a pass's has another -hash, where Metal's own creates and
 * encoders make no entry, and its creates leave a pipeline's descriptor equal (measured: M3 Max,
 * macOS 27.0.1). On macOS 11 a render pipeline descriptor's vertexDescriptor makes its descriptor
 * too (measured: 11.7.11; not on 26.7.2). A vertex or stage input descriptor stays equal however its
 * layouts and attributes are read.
 *
 * Programs key caches by their descriptors. Apple's OpenGL renderer looks its blit's pipeline up by
 * the descriptor, asks the device for one where it finds none, and keeps the answer under the same
 * descriptor: a create that changed it had the renderer make a pipeline at every
 * glCopyTexSubImage2D, five a frame in Xonotic. So the bundle reads these of
 * an app's descriptors through this file alone, and a copy where that has no way.
 *
 * Our own ObjC++. Of Apple's private SPI it sends the arrays' _descriptorAtIndex:, which answers nil
 * for an entry not made.
 */

#ifndef RGFX_DESCRIPTOR_READ_H_
#define RGFX_DESCRIPTOR_READ_H_

#import <Metal/Metal.h>

#include <objc/message.h>
#include <objc/runtime.h>

/// The entries of a pipeline's or a pass's colorAttachments, read without making any: an entry the
/// app never made is nil, whose members answer 0. An array that lacks _descriptorAtIndex: is read
/// by its subscript.
template <typename Array> class RgfxEntries {
public:
	explicit RgfxEntries(Array *array) : m_array(array)
	{
		if ([array respondsToSelector:peekName()])
			m_peek = reinterpret_cast<Peek>(
			    class_getMethodImplementation(object_getClass(array), peekName()));
	}

	auto operator[](NSUInteger index) const
	{
		using Entry = decltype(m_array[index]);
		if (m_peek == nullptr)
			return m_array[index];
		return static_cast<Entry>(m_peek(m_array, peekName(), index));
	}

private:
	typedef id (*Peek)(id, SEL, NSUInteger);
	// Looked up once: a pass reads its descriptor's entries several times.
	static SEL peekName()
	{
		static const SEL name = sel_registerName("_descriptorAtIndex:");
		return name;
	}
	Array *m_array;
	Peek m_peek = nullptr;
};

template <typename Array> RgfxEntries<Array> RgfxEntriesOf(Array *array)
{
	return RgfxEntries<Array>(array);
}

/// The vertex descriptor of `descriptor`, nil or an empty one where the app set none, as the getter
/// answers it: read of a copy on a release whose getter makes the empty one, which is asked once.
inline MTLVertexDescriptor *RgfxVertexInputOf(MTLRenderPipelineDescriptor *descriptor)
{
	static const bool makes = [] {
		MTLRenderPipelineDescriptor *read = [[MTLRenderPipelineDescriptor alloc] init];
		(void)read.vertexDescriptor;
		return ![read isEqual:[[MTLRenderPipelineDescriptor alloc] init]];
	}();
	return (makes ? (MTLRenderPipelineDescriptor *)[descriptor copy] : descriptor).vertexDescriptor;
}

/// The stage input descriptor of `descriptor`, an empty one where the app set none, as the getter
/// answers it: read of a copy, as the getter makes the empty one in the descriptor it is asked of.
inline MTLStageInputOutputDescriptor *RgfxStageInputOf(MTLComputePipelineDescriptor *descriptor)
{
	return ((MTLComputePipelineDescriptor *)[descriptor copy]).stageInputDescriptor;
}

#endif // RGFX_DESCRIPTOR_READ_H_
