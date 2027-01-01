//! The rt platform's render encoders ([`RtRenderEncoder`]): rt's, one rendering of the pass its
//! descriptor keeps (`super::descriptor`), begun as the encoder is made, into which each draw
//! records at once: a dynamic rendering, or, on a device without the attachment feedback loop, a
//! render pass object's.
//!
//! - **Each command is rt's call.** A list (`set*Buffers:offsets:withRange:`,
//!   `set*Textures:withRange:`, `set*SamplerStates:withRange:` and its form with LOD clamps) is one
//!   call per entry, in its order; the shorter draw forms are the longest one with one instance and
//!   bases of 0.
//! - **A run of commands** (`RenderEncoder::encode_run`: the binds, state and draws a frame is
//!   mostly made of) is rt's calls in their order under one hold of the encoder, as the commands
//!   one at a time would make them, each buffer's copy noted as it binds and each index buffer's
//!   as its draw reads it, as those commands alone note them (`super::copied`); where the recorder
//!   records or the encoder ended, the commands go one at a time.
//! - **A pipeline state the encoder sets is kept by its command buffer** until the command buffer
//!   completes ([`Kept`]), as the compute encoder's are (`super::compute`).
//! - **Indirect draws** of primitives, indexed primitives and patches are rt's: the GPU reads the
//!   draw's arguments (`MTLDrawPrimitivesIndirectArguments`,
//!   `MTLDrawIndexedPrimitivesIndirectArguments`, `MTLDrawPatchIndirectArguments`) from the
//!   buffer at the offset as the draw runs, so arguments of no vertices, indices or patches draw
//!   nothing, and rt's command buffer keeps the buffer until it retires. An offset not a multiple
//!   of 4 is Metal's refusal (`Refusal::IndirectOffset`, whose basis is Metal's documented rule),
//!   counted as Metal's; one without the arguments' 16 or 20 bytes after it in the buffer is rt's
//!   refusal on a rule of its own (`Refusal::IndirectArgumentsPastEnd`), counted
//!   (`rt-refused-ours`).
//! - **Patch draws** (`drawPatches:...`) and **indexed patch draws** (`drawIndexedPatches:...`),
//!   each direct and indirect, are rt's, through a state whose vertex function is
//!   post-tessellation, with the encoder's tessellation factor buffer: each patch reads its
//!   factors at its position, and, through a patch index buffer, takes its `[[patch_id]]` from the
//!   `uint` at its position there (the position itself without one). An indexed patch draw's
//!   control point `j` of that patch is the vertex the index at `patch_id * N + j` of its
//!   control-point index buffer names, `N` the function's control points per patch, each index
//!   of the state's control-point index type. A function that states no count (`[[patch(quad)]]`)
//!   has the draw's `numberOfPatchControlPoints`, which changes nothing for any other. Metal's
//!   refusals, each drawing nothing, counted (`rt-refused-metal`): a patch index buffer offset
//!   that is not a multiple of 4 (`Refusal::PatchIndexBufferOffset`), a control-point index buffer
//!   offset that is not a multiple of the index size (`Refusal::ControlPointIndexBufferOffset`), a
//!   patch draw through a state whose control-point index type is not `None`
//!   (`Refusal::PatchDrawWithIndexType`), and an indexed patch draw through one whose type is
//!   `None` (`Refusal::IndexedPatchDrawWithoutIndexType`).
//! - **Attribute strides** (`setVertexBufferOffset:attributeStride:atIndex:`,
//!   `setVertexBuffers:offsets:attributeStrides:withRange:`) are rt's stride-taking binds, which
//!   keep the stride with the binding: a layout of `MTLBufferLayoutStrideDynamic` at the slot
//!   draws at it, and a layout of a stride of its own at its own, as Metal draws. A plain bind of
//!   the slot binds a stride of 0 for such a layout, as an M3 Max reads it (metal2vulkan's case
//!   `vertex-stride-plain-binds`). At a stride Vulkan's vertex input does not fetch at (past the
//!   device's `maxVertexInputBindingStride`, not a multiple of an attribute's component size, or
//!   other than 0 below where an attribute ends), rt draws through a twin of the state that fetches
//!   its attributes in the vertex function, made at the first such draw.
//! - **Executions of an indirect command buffer** (`executeCommandsInBuffer:withRange:`, and
//!   `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:` of a range the GPU reads from
//!   the buffer as the execution runs) are rt's (`super::icb`): each command draws with the
//!   encoder's pipeline state, or its own where the buffer was made without
//!   `inheritPipelineState`, with the encoder's render states and the buffers the command's
//!   encoding bound, and the command buffer keeps the buffer's records, and a range buffer, until
//!   it retires. Without a pipeline state set, an execution of commands that inherit it is Metal's
//!   refusal, as a draw is; rt refuses a range past the
//!   buffer's commands and a range buffer's offset that is not a multiple of 4 or without 8
//!   bytes after it (`Refusal::CommandRange`), counted (`rt-refused-metal`), and a state made
//!   without `supportIndirectCommandBuffers` or one whose commands carry more buffer slots than
//!   rt's push range holds or the device's tokens take (`Gap::IndirectCommandBuffers`, the
//!   module `super::icb`'s "The commands' slots"), counted (`rt-refused-gap`), each drawing
//!   nothing. The first line of each kind of rt's refusals of an execution names the buffer's
//!   bind counts and the device's tokens (`super::icb::ExecutionDetail`).
//! - **Mesh draws** (`drawMeshThreadgroups:...`, `drawMeshThreads:...` and
//!   `drawMeshThreadgroupsWithIndirectBuffer:...`) are rt's, through a mesh state
//!   (`super::render_pipeline`), and the object and mesh functions' buffers, textures and samplers
//!   are rt's object and mesh tables, bound as the vertex function's are. A draw of primitives or
//!   patches with a mesh state and a mesh draw with a vertex function's (`Refusal::MeshDraw`), a
//!   threadgroup of no threads or of more than Metal's 1024 (`Refusal::ThreadgroupSize`), and an
//!   indirect draw's offset as the other indirect draws', are refused. rt refuses a threadgroup
//!   within Metal's maximum and past the device's of its Vulkan stage
//!   (`Limit::MeshThreadgroupThreads`, `rt-refused-limit`), which the state's
//!   `maxTotalThreadsPerObjectThreadgroup` and `maxTotalThreadsPerMeshThreadgroup` answer; a draw
//!   whose mesh function chooses its layer, in a pass of more layers than the device takes from one
//!   (`Limit::MeshOutputLayers`, `rt-refused-limit`); and a draw whose object function's
//!   threadgroup memory, of the lengths the encoder set (`setObjectThreadgroupMemoryLength:`),
//!   passes the device's (`Limit::ThreadgroupMemory`, `rt-refused-limit`). Each draws nothing.
//!   The buffers bound to the
//!   two functions that lie over a copy (`super::copied`) are each written back after a mesh draw,
//!   read or written, as rt does not say which it may write
//!   (`RtRenderPipeline::writable_buffers`).
//! - **`useResources:`** in each form is rt's `use_resource` of each resource it names but nil, as
//!   the compute encoder's is (`super::compute`): the command buffer keeps the resource until it
//!   retires, and rt records nothing. A tiled texture the platform takes itself that it names is
//!   a use of it (`super::tiled`).
//!   Of usage 0 it declares nothing, and is no refusal, as the compute encoder's (its docs, "No
//!   usage").
//!   After a usage that writes a texture made for shader writes with no storage element, each
//!   draw of the encoder whose vertex or fragment function may reach a texture beyond its slots
//!   (an argument buffer's `access::write` or `access::read_write` texture, a resource ID) is rt's
//!   refusal (`Gap::StorageElement`), encoding nothing, counted (`rt-refused-gap`), as the
//!   compute encoder's dispatch is: Metal writes such a texture there, and Vulkan would drop the
//!   writes.
//! - **`useHeaps:`** in each form is rt's `use_heap` of each heap it names but nil, as the compute
//!   encoder's is (`super::compute`): the command buffer keeps the heap's block until it retires,
//!   and rt records nothing and reads no stages (rt's pass orders every earlier command before it
//!   and itself before every later one, and every resource is resident). On a device whose Shared
//!   memory type is not host-coherent, rt flushes the Shared memory of every heap a command buffer
//!   uses before its submission, and flushes then invalidates it before the host can see the
//!   command buffer's progress (rt's README, "Shared memory's coherence"), so the host's writes to
//!   the heap's resources reach a draw that reaches them only through an argument buffer or a
//!   resource ID, and the draw's writes reach the host: rt flushes only what the consumer
//!   declares. On a device whose Shared type is host-coherent rt makes neither call.
//! - **Nothing to record**: the store action options (the one option is custom sample positions,
//!   which rt's pass keeps none of: `super::descriptor`); the tile function's buffers, textures and
//!   samplers, and the tile threadgroup memory lengths (rt makes no state with a tile function);
//!   and, at Metal's default, one vertex amplification view.
//! - **The line width** (`setLineWidth:`) is rt's, which takes every width. Where the device has
//!   Vulkan's `wideLines` (the `rt capabilities:` line at its open names it, `wide_lines`), rt draws
//!   the encoder's later lines at the width Metal does, to a whole number of pixels by Vulkan's rule
//!   and no wider than the device draws, and at 1 pixel below that; on any other device, a Mac's
//!   among them, every line is 1 pixel wide (docs/accuracy-ledger.md).
//! - **The visibility result mode** is rt's: `Boolean` and `Counting` count the encoder's later
//!   draws, to the next mode set, and rt's pass writes the count at the mode's offset of its
//!   visibility result buffer as it ends; `Disabled`, at any offset, ends the count. Metal's
//!   refusals, each encoding nothing, counted (`rt-refused-metal`): such a mode in a pass without
//!   a visibility result buffer, at an offset that is not a multiple of 8 or whose 8 bytes run
//!   past the buffer, or at an offset the encoder took before. A command that ends the pass's
//!   rendering while a count runs (rt's docs list them) splits the count, which rt sums into the
//!   mode's word (rt's `Metrics::visibility_queries_split` and `visibility_results_summed`). A
//!   pass whose `visibilityResultType` is `Accumulate` adds each `Counting` result into the
//!   word's low 32 bits, its high 32 bits kept, and ORs each `Boolean` one into the word, as
//!   Metal on an Apple M3 Max does; Metal on a Radeon Pro 5300M and a UHD Graphics 630 writes it
//!   in place of the word, as a `Reset` pass does (rt's docs, measured there;
//!   docs/accuracy-ledger.md).
//! - **Unbuilt** ([`Unbuilt::RenderCommand`]), each encoding nothing, counted: tile
//!   dispatches, and the private settings of other than Metal's default rt has none of (a
//!   provoking vertex mode past 1 and vertex amplification).
//! - **OpenGL's modes**, which macOS's OpenGL renderer sends a device it gives AMD's settings, are
//!   rt's. `setProvokingVertexMode:` 0 and 1: a primitive's flat inputs are read from its first or
//!   its last vertex. `setTriangleFillMode:` 2: a triangle is drawn as its vertices' points, of one
//!   pixel. `setPrimitiveRestartEnabled:index:`: the encoder's indexed line and triangle strips
//!   restart at that index alone, at none, or at the all-ones index as Metal's do
//!   ([`primitive_restart`]). Lists do where the command says so, as a pass in OpenGL's mode has
//!   it, on a device whose lists can (`Device::supports_primitive_restart_in_lists`); on another
//!   the strips alone restart, and the index is a vertex in a list. An indirect command buffer's
//!   strips restart at the all-ones index under each. The descriptor's `openGLModeEnabled` is the
//!   pass's: its draws keep z from -w to w, at the depths the viewport gives them, where the device
//!   can (`Device::supports_open_gl_depth_mode`), but for a viewport whose depth at -w would lie
//!   outside 0 to 1, where rt clips a draw whose depth shows at 0 as any other: such a one is a
//!   renderer's that maps z itself. The guest's renderer is given those settings only where rt
//!   draws all four on the host's device (`Flags`' `supports_gl_raster_modes`), once a process. So
//!   a process goes on sending them on a device that lacks one only where its VM was resumed there:
//!   rt then refuses the last vertex, or an index that is not the all-ones one, counted, the first
//!   with its line on stderr, and draws as before the call, it fills the triangles of points, and
//!   it clips at 0.
//! - **Metal's refusals**, each encoding nothing, counted (`rt-refused-metal`): a draw with no
//!   pipeline state set, or with nil set since; a value no Metal enumeration has (a primitive,
//!   index or fill type, a cull mode, a winding, a depth clip mode, a store action, a visibility
//!   result mode, a resource usage with a bit past sample); an index, a count or a base past rt's
//!   32 bits, and a range of commands past them; a list of another length than its range; and a
//!   command after `endEncoding`.
//!
//! A command rt refuses encodes nothing, counted under the refusal's kind; in a list, the entries
//! before the refused one are bound. The first line of each kind of rt's refusals of a draw of
//! primitives, patches or a mesh, and of an unbuilt one, names the functions of the
//! pipeline state set (`super::unbuilt::naming_functions`). The first line of each of rt's draw
//! gaps names the draw's primitive type and the state's rasterization fields; a state of other
//! formats than its pass's (`Draw-AttachmentFormats`), the state's colour, depth and stencil
//! formats and raster sample count beside the pass's attachments' formats and sample counts; and a
//! viewport rt refused where it is set (`Draw-Viewport`), its six values ([`DrawDetail`]). A draw
//! rt refuses under a viewport depth range past `[0, 1]` (`Draw-Viewport` too, refused at the
//! draw: of a mesh state; and, under the `Clamp` depth clip mode, of a range all past `[0, 1]`
//! whose fragment function may read `[[position]]`'s z or w) is named as a draw.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use metal2vulkan::metal::{
    BarrierScope, CullMode, DepthClipMode, IndexType, PrimitiveType, TriangleFillMode, Winding,
};
use metal2vulkan_runtime as rt;

use crate::core::num::{ToUsize as _, bit32};
use crate::core::platform::command::{PassMoved, PassWhole};
use crate::core::platform::render::{
    Draw, Instances, RenderCmd, RenderEncoder, RenderStage, RunCmd, VertexDraw, Vertices,
    encode_each,
};
use crate::core::platform::types::{MtlScissorRect, MtlViewport};
use crate::core::platform::{Encoded, Handle};
use crate::core::sync::ReentrantMutex;
use crate::recorder::recorded;

use super::blit::{Stop, report};
use super::command::{Kept, OpenMark};
use super::compute::{declared, resource, resource_usage, size, slots, small};
use super::copied::Used;
use super::diag::{Point, Target, Use};
use super::fault::{EncoderKind, EncoderNames, Naming};
use super::render_pipeline::{Formats, Raster, RtRenderPipeline, StageMasks};
use super::texture::RtTexture;
use super::unbuilt::{Named, Unbuilt, naming_functions};
use super::{RtBuffer, RtObj, RtPlatform};

/// A count, a base or an index past rt's 32 bits.
const WIDE: Stop = Stop::Metal("a count, a base or an index past 32 bits");

/// `id<MTLRenderCommandEncoder>` on metal2vulkan-runtime.
pub struct RtRenderEncoder {
    /// rt's encoder and what the encoder set. Each command takes the lock; a run of commands one
    /// thread sends ([`RenderEncoder::encoding`]) takes it once for the run, and its commands take
    /// it again on the thread that holds it, with no atomic operation. A command another thread
    /// sends meanwhile waits for the run to end.
    open: ReentrantMutex<RefCell<Open>>,
    /// Its pass's targets, for the first line of rt's refusals of a draw of a state of other
    /// formats ([`FormatsDetail`]).
    targets: Vec<Target>,
    /// Its pass's `defaultRasterSampleCount`, the samples of a pass with no attachment, for that
    /// line.
    default_samples: u32,
}

/// An encoder's rt encoder, until `endEncoding` ends it, its pipeline state, and what of the
/// command buffer that holds its pass it notes: another's from a cut on
/// ([`RtRenderEncoder::continue_in`]).
struct Open {
    /// rt's encoder.
    rt: Option<rt::RenderCommandEncoder>,
    /// Its command buffer's mark of it open, until it ends.
    mark: OpenMark,
    /// What its command buffer keeps until it completes.
    kept: Kept,
    /// The pipeline state set last, which the command buffer keeps: none before one is set, or
    /// once nil is.
    pipeline: Option<RtObj<RtRenderPipeline>>,
    /// What its pass and commands name, for a lost device's lines (`super::fault`'s docs, "The
    /// command buffers in flight"), which join its command buffer's as it ends or goes.
    naming: Naming,
    /// The buffers over copies, by stage, that a later draw can write.
    copied_buffers: CopiedBuffers,
}

#[derive(Default)]
struct CopiedBuffers {
    vertex: CopiedSlots,
    fragment: CopiedSlots,
    object: CopiedSlots,
    mesh: CopiedSlots,
    /// The last pipeline's writable slots, including when it preceded the first bind.
    writable: StageMasks,
}

impl CopiedBuffers {
    fn draw(&mut self, used: &Used) {
        self.vertex.write(self.writable.vertex, used);
        self.fragment.write(self.writable.fragment, used);
        self.object.write(self.writable.object, used);
        self.mesh.write(self.writable.mesh, used);
    }
}

/// One stage's buffers over copies. Only a stage that binds one needs the table.
#[derive(Default)]
struct CopiedSlots {
    bound: Option<Box<[Option<RtObj<RtBuffer>>; 31]>>,
    /// Slots whose current binding has yet to be noted for writing.
    pending: u32,
}

impl CopiedSlots {
    /// After each bind rt accepts, including those before a refusal in a run of binds.
    /// A refused bind leaves the old buffer in its slot.
    fn bind(&mut self, index: u32, buffer: Option<&RtObj<RtBuffer>>, used: &Used) {
        let Some(buffer) = buffer.filter(|b| b.copied().is_some()) else {
            if let Some(bound) = &mut self.bound {
                bound[index.to_usize()] = None;
                self.pending &= !bit32(index);
            }
            return;
        };
        // An accepted index is in 0..31. A later offset can name even the bytes below
        // this bind's offset, so note the whole buffer once across changes of offset.
        let slot = &mut self.bound.get_or_insert_with(Box::default)[index.to_usize()];
        if slot.as_ref().is_none_or(|old| old.id() != buffer.id()) {
            used.buffer_read(buffer);
            *slot = Some(buffer.clone_ref());
            self.pending |= bit32(index);
        }
    }

    /// Once a draw can write a binding, the command buffer keeps that range. A new
    /// pipeline can add writes to the same bindings without another bind.
    fn write(&mut self, writable: u32, used: &Used) {
        let Some(bound) = &self.bound else { return };
        let mut slots = self.pending & writable;
        self.pending &= !slots;
        while slots != 0 {
            let i = slots.trailing_zeros().to_usize();
            slots &= slots - 1;
            if let Some(buffer) = &bound[i] {
                used.buffer(buffer);
            }
        }
    }
}

/// The names of an encoder of a pass of `targets`, its operands among them where `operands`.
fn pass_names(targets: &[Target], operands: bool) -> EncoderNames {
    EncoderNames {
        attachments: targets.iter().map(|t| (t.point, t.name)).collect(),
        ..EncoderNames::new(EncoderKind::Render).naming_operands(operands)
    }
}

impl RtRenderEncoder {
    /// The encoder over rt's `encoder`, open as `mark` marks it, its pipeline states kept in
    /// `kept`, of a pass of `targets` and of `default_samples`, its `defaultRasterSampleCount`,
    /// naming its operands where `operands` (`super::fault`'s `Operands`).
    pub fn new(
        encoder: rt::RenderCommandEncoder,
        mark: OpenMark,
        kept: Kept,
        targets: Vec<Target>,
        operands: bool,
        default_samples: u32,
    ) -> RtRenderEncoder {
        let names = pass_names(&targets, operands);
        RtRenderEncoder {
            open: ReentrantMutex::new(RefCell::new(Open {
                rt: Some(encoder),
                pipeline: None,
                naming: Naming::new(kept.encoded(), names),
                copied_buffers: CopiedBuffers::default(),
                mark,
                kept,
            })),
            targets,
            default_samples,
        }
    }

    /// Why [`Self::continue_in`] would keep the pass whole now, the pass open in the command
    /// buffer whose open encoders `open` counts; `None` where it would cut it.
    pub(super) fn kept_whole(&self, open: &Arc<AtomicUsize>) -> Option<PassWhole> {
        let held = self.open.lock();
        let of = held.borrow();
        let Some(rt) = &of.rt else {
            return Some(PassWhole::CommandBuffer);
        };
        if !of.mark.is_of(open) {
            return Some(PassWhole::CommandBuffer);
        }
        let resolves = self.targets.iter().any(|t| t.resolves);
        #[cfg(any(test, feature = "testkit"))]
        let resolves = resolves && !crate::core::testkit::CUT_RESOLVES.get();
        if resolves {
            return Some(PassWhole::Resolves);
        }
        // The later piece would note none of the copies the slots bound and the pass's
        // attachments lie over, which its commit and its completion sync.
        if !of.kept.copies().is_empty() {
            return Some(PassWhole::Copies);
        }
        Some(match rt.pass_kept_whole()? {
            rt::KeptWhole::Memoryless => PassWhole::Memoryless,
            rt::KeptWhole::Visibility => PassWhole::Visibility,
            rt::KeptWhole::AttachmentRead => PassWhole::AttachmentRead,
            rt::KeptWhole::Planes => PassWhole::Planes,
            _ => PassWhole::CommandBuffer,
        })
    }

    /// What a cut of its pass has the GPU move.
    pub(super) fn moved(&self) -> PassMoved {
        super::descriptor::moved(&self.targets)
    }

    /// Ends the pass so far in the command buffer that holds it, and goes on with it in the one
    /// of `next`, rt's, with `mark` its mark of the encoder open and `kept` what it keeps
    /// (`rt::RenderCommandEncoder::continue_in`): every binding, state and declaration stays, and
    /// the encoder notes what it uses from here on in the other's. Whether it did: nothing
    /// changed where rt refused it, counted, or keeps the pass whole.
    pub(super) fn continue_in(&self, next: &rt::CommandBuffer, mark: OpenMark, kept: Kept) -> bool {
        let held = self.open.lock();
        let mut of = held.borrow_mut();
        let Some(encoder) = &mut of.rt else {
            return false;
        };
        match encoder.continue_in(next) {
            Ok(rt::PassCut::Cut) => {}
            Ok(_) => return false,
            Err(error) => {
                super::unbuilt::rt_refused("m2v.splitPass", &error);
                return false;
            }
        }
        // The state set last is the later command buffer's to keep too.
        if let Some(state) = &of.pipeline {
            kept.keep(state.id(), || Box::new(state.clone_ref()));
        }
        for target in &self.targets {
            kept.uses().add_made(&target.made, Use::Rendered);
        }
        let operands = (of.naming.names()).is_some_and(|names| names.operands.is_some());
        // The earlier one's names join its list, and its mark ends, as they go.
        of.naming = Naming::new(kept.encoded(), pass_names(&self.targets, operands));
        of.mark = mark;
        of.kept = kept;
        true
    }

    /// What a draw of the state `pipeline` asked of the pass's attachments, for the first line of
    /// rt's refusal of it as a state of other formats ([`FormatsDetail`]).
    fn formats(&self, pipeline: Option<&RtObj<RtRenderPipeline>>) -> FormatsDetail {
        FormatsDetail {
            state: pipeline.map(|state| state.formats()),
            pass: (self.targets.iter())
                .map(|t| (t.point, t.format, t.samples))
                .collect(),
            default_samples: self.default_samples,
        }
    }

    /// `setRenderPipelineState:` of `state` into rt's `encoder`: its command buffer keeps it, once
    /// ([`Kept`]), where it is not the `pipeline` set.
    #[inline]
    fn set_pipeline(
        encoder: &mut rt::RenderCommandEncoder,
        pipeline: &mut Option<RtObj<RtRenderPipeline>>,
        copied_buffers: &mut CopiedBuffers,
        kept: &Kept,
        state: &RtObj<RtRenderPipeline>,
    ) -> Result<(), Stop> {
        encoder.set_render_pipeline_state(state.rt())?;
        let id = state.id();
        if pipeline.as_ref().is_none_or(|set| set.id() != id) {
            copied_buffers.writable = state.writable_buffers();
            kept.keep(id, || Box::new(state.clone_ref()));
            *pipeline = Some(state.clone_ref());
        }
        Ok(())
    }

    /// Notes `texture`, bound to a slot of a stage, as a use of it ([`Kept::used`]), a tiled
    /// texture's take among them (`super::tiled`).
    fn bound(kept: &Kept, texture: Option<&RtObj<RtTexture>>) {
        if let Some(t) = texture {
            kept.used(t, Use::Slot);
        }
    }

    /// Records a draw gap's details and returns the functions to name when reporting the refusal.
    #[cold]
    fn refusal_functions(
        &self,
        pipeline: Option<&RtObj<RtRenderPipeline>>,
        sel: &'static str,
        stopped: &Stop,
        draw: bool,
        primitive: Option<u64>,
        viewports: Option<Viewports<'_>>,
    ) -> Named {
        let functions = match (stopped, pipeline) {
            (Stop::Rt(_) | Stop::Unbuilt(_), Some(state)) if draw => state.functions(),
            _ => Vec::new(),
        };
        if let Stop::Rt(error @ rt::Error::Unsupported(rt::Gap::Draw { kind })) = stopped {
            let what = DrawDetail {
                primitive,
                raster: pipeline.map(|state| state.raster()),
                formats: (*kind == rt::DrawKind::AttachmentFormats).then(|| self.formats(pipeline)),
                viewports,
            };
            naming_functions(functions.clone(), || {
                super::unbuilt::refusal_detail(sel, error, Some(&what));
            });
        }
        functions
    }

    /// What the count of a refusal of `cmd`, which `stopped` stopped, names, read under the
    /// encoder's hold with the state it set, `pipeline`: the command's selector and the functions
    /// ([`Self::refusal_functions`]), the first line of each kind of rt's refusals of a draw or of
    /// an execution of an indirect command buffer written. Read only where a command is refused:
    /// a command rt records pays for none of it.
    #[cold]
    fn refusal(
        &self,
        pipeline: Option<&RtObj<RtRenderPipeline>>,
        cmd: &RenderCmd<'_, RtPlatform>,
        stopped: &Stop,
    ) -> (&'static str, Named) {
        let sel = cmd.selector();
        let (draw, primitive) = (draws(cmd), drawn_primitive(cmd));
        let viewports = set_viewports(cmd);
        let functions = self.refusal_functions(pipeline, sel, stopped, draw, primitive, viewports);
        if let (Stop::Rt(error), Some(what)) = (stopped, execution(cmd))
            && matches!(
                error,
                rt::Error::Unsupported(rt::Gap::IndirectCommandBuffers { .. })
            )
        {
            super::unbuilt::refusal_detail(sel, error, Some(&what));
        }
        (sel, functions)
    }

    /// Encodes `cmd` again, which `stop` stopped as the encoder declares no buffer its functions
    /// encode commands into, once it declared those of its guest's process (`super::icb`'s docs, "A
    /// buffer nothing declares"): what stops it then, `stop` where the process holds none.
    #[cold]
    fn declared(
        &self,
        open: &mut Open,
        cmd: &RenderCmd<'_, RtPlatform>,
        stop: Stop,
    ) -> Option<Stop> {
        let Some(e) = open.rt.as_mut() else {
            return Some(stop);
        };
        let process = open.kept.process();
        match process.declared(cmd.selector(), |icb, usage| e.use_resource(icb, usage)) {
            Ok(true) => self.command(open, cmd).err(),
            Ok(false) => Some(stop),
            Err(stop) => Some(stop),
        }
    }

    /// Encodes `cmd` but `endEncoding`, which the caller ends.
    fn command(&self, open: &mut Open, cmd: &RenderCmd<'_, RtPlatform>) -> Result<(), Stop> {
        let Open {
            rt: encoder,
            pipeline,
            copied_buffers,
            kept,
            ..
        } = open;
        let kept = &*kept;
        let Some(e) = encoder.as_mut() else {
            return Err(Stop::Metal("a command after endEncoding"));
        };
        match *cmd {
            // rt's `barrier_after_queue_stages`, on every encoder, which takes no stages and
            // records nothing: rt runs each encoder's commands after the queue's work encoded
            // before it, all stages after all stages, so a later command never waits for less
            // than Metal's barrier asks. A pass's first barrier runs it after every earlier
            // command; each blit command that reads or writes memory begins with a global barrier
            // after every earlier command; a compute encoder that wrote owes one at its end,
            // which the next command records; and each Vulkan command buffer ends with one, every
            // queue's going to the device's one `VkQueue` (metal2vulkan-runtime's encoder docs).
            // One pass holds a parallel pass's sub-encoders, so their barriers come after its
            // first.
            RenderCmd::BarrierAfterQueueStages { .. } => e.barrier_after_queue_stages(),
            RenderCmd::Draw(Draw {
                primitive_type,
                ref vertices,
                ref instances,
            }) => {
                set(pipeline)?;
                draw(e, primitive_type, vertices, instances)?;
            }
            RenderCmd::DrawPatches {
                number_of_patch_control_points,
                patch_start,
                patch_count,
                patch_index_buffer,
                patch_index_buffer_offset,
                instance_count,
                base_instance,
            } => {
                set(pipeline)?;
                let points = small(number_of_patch_control_points)?;
                let (start, count) = (small(patch_start)?, small(patch_count)?);
                let patch_indices = patch_index_buffer.map(|b| (b.rt(), patch_index_buffer_offset));
                let (instances, base) = (small(instance_count)?, small(base_instance)?);
                e.draw_patches(points, start, count, patch_indices, instances, base)?;
            }
            RenderCmd::DrawPrimitivesIndirect {
                primitive_type,
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                set(pipeline)?;
                let kind = primitive(primitive_type)?;
                e.draw_primitives_indirect(kind, indirect_buffer.rt(), indirect_buffer_offset)?;
            }
            RenderCmd::DrawIndexedPrimitivesIndirect {
                primitive_type,
                index_type,
                index_buffer,
                index_buffer_offset,
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                set(pipeline)?;
                let indices = indices(index_buffer, index_buffer_offset, index_type)?;
                let kind = primitive(primitive_type)?;
                let (arguments, offset) = (indirect_buffer.rt(), indirect_buffer_offset);
                e.draw_indexed_primitives_indirect(kind, indices, arguments, offset)?;
            }
            RenderCmd::DrawPatchesIndirect {
                number_of_patch_control_points,
                patch_index_buffer,
                patch_index_buffer_offset,
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                set(pipeline)?;
                let points = small(number_of_patch_control_points)?;
                let patch_indices = patch_index_buffer.map(|b| (b.rt(), patch_index_buffer_offset));
                let (arguments, offset) = (indirect_buffer.rt(), indirect_buffer_offset);
                e.draw_patches_indirect(points, patch_indices, arguments, offset)?;
            }
            RenderCmd::DrawIndexedPatches {
                number_of_patch_control_points,
                patch_start,
                patch_count,
                patch_index_buffer,
                patch_index_buffer_offset,
                control_point_index_buffer,
                control_point_index_buffer_offset,
                instance_count,
                base_instance,
            } => {
                set(pipeline)?;
                let points = small(number_of_patch_control_points)?;
                let (start, count) = (small(patch_start)?, small(patch_count)?);
                let indices = rt::PatchIndexBuffers {
                    patches: patch_index_buffer.map(|b| (b.rt(), patch_index_buffer_offset)),
                    control_points: (
                        control_point_index_buffer.rt(),
                        control_point_index_buffer_offset,
                    ),
                };
                let (instances, base) = (small(instance_count)?, small(base_instance)?);
                e.draw_indexed_patches(points, start, count, indices, instances, base)?;
            }
            RenderCmd::DrawIndexedPatchesIndirect {
                number_of_patch_control_points,
                patch_index_buffer,
                patch_index_buffer_offset,
                control_point_index_buffer,
                control_point_index_buffer_offset,
                indirect_buffer,
                indirect_buffer_offset,
            } => {
                set(pipeline)?;
                let points = small(number_of_patch_control_points)?;
                let indices = rt::PatchIndexBuffers {
                    patches: patch_index_buffer.map(|b| (b.rt(), patch_index_buffer_offset)),
                    control_points: (
                        control_point_index_buffer.rt(),
                        control_point_index_buffer_offset,
                    ),
                };
                let (arguments, offset) = (indirect_buffer.rt(), indirect_buffer_offset);
                e.draw_indexed_patches_indirect(points, indices, arguments, offset)?;
            }
            RenderCmd::DrawMeshThreadgroups {
                threadgroups_per_grid,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            } => {
                set(pipeline)?;
                let object = size(threads_per_object_threadgroup)?;
                let mesh = size(threads_per_mesh_threadgroup)?;
                e.draw_mesh_threadgroups(size(threadgroups_per_grid)?, object, mesh)?;
            }
            RenderCmd::DrawMeshThreads {
                threads_per_grid,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            } => {
                set(pipeline)?;
                let object = size(threads_per_object_threadgroup)?;
                let mesh = size(threads_per_mesh_threadgroup)?;
                e.draw_mesh_threads(size(threads_per_grid)?, object, mesh)?;
            }
            RenderCmd::DrawMeshThreadgroupsIndirect {
                indirect_buffer,
                indirect_buffer_offset,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            } => {
                set(pipeline)?;
                let object = size(threads_per_object_threadgroup)?;
                let mesh = size(threads_per_mesh_threadgroup)?;
                let (arguments, offset) = (indirect_buffer.rt(), indirect_buffer_offset);
                e.draw_mesh_threadgroups_indirect(arguments, offset, object, mesh)?;
            }
            RenderCmd::DispatchThreadsPerTile { .. } => {
                return Err(Stop::Unbuilt(Unbuilt::RenderCommand));
            }
            RenderCmd::SetProvokingVertexMode { mode } => {
                e.set_provoking_vertex_mode(match mode {
                    0 => rt::ProvokingVertexMode::FirstVertex,
                    1 => rt::ProvokingVertexMode::LastVertex,
                    _ => return Err(Stop::Unbuilt(Unbuilt::RenderCommand)),
                })?;
            }
            RenderCmd::SetVisibilityResultMode { mode, offset } => {
                e.set_visibility_result_mode(visibility_mode(mode)?, offset)?;
            }
            RenderCmd::SetLineWidth { line_width } => e.set_line_width(line_width),
            RenderCmd::SetTessellationFactorScale { scale } => {
                e.set_tessellation_factor_scale(scale);
            }
            RenderCmd::SetPrimitiveRestartEnabled {
                enabled,
                index,
                lists,
            } => match e.set_primitive_restart(primitive_restart(enabled, index, lists)) {
                // A device whose lists can't restart: its strips do.
                Err(rt::Error::Unsupported(rt::Gap::Draw {
                    kind: rt::DrawKind::PrimitiveRestartInLists,
                })) => e.set_primitive_restart(primitive_restart(enabled, index, false))?,
                set => set?,
            },
            RenderCmd::SetVertexAmplificationCount { view_mappings } => {
                unbuilt_unless(view_mappings.len() <= 1)?;
            }
            RenderCmd::UseResources { resources, usage }
            | RenderCmd::UseResourcesStages {
                resources, usage, ..
            } => {
                if let Some(usage) = resource_usage(usage)? {
                    for resource in resources.iter().flatten() {
                        e.use_resource(declared(kept, resource), usage)?;
                    }
                }
            }
            RenderCmd::UseHeaps { heaps } | RenderCmd::UseHeapsStages { heaps, .. } => {
                for heap in heaps.iter().flatten() {
                    e.use_heap(heap.block_id())?;
                }
            }
            RenderCmd::SetObjectThreadgroupMemoryLength { length, index } => {
                e.set_object_threadgroup_memory_length(small(length)?, small(index)?)?;
            }
            RenderCmd::EndEncoding | RenderCmd::SetThreadgroupMemoryLength { .. } => {}
            // The tile stage's binds are taken and do nothing.
            RenderCmd::SetBufferOffset { stage, .. }
            | RenderCmd::SetBuffers { stage, .. }
            | RenderCmd::SetSamplerStatesLodClamps { stage, .. }
            | RenderCmd::SetSamplerStates { stage, .. }
            | RenderCmd::SetTextures { stage, .. }
                if stage == RenderStage::Tile => {}
            RenderCmd::ExecuteCommandsIndirect {
                indirect_commandbuffer,
                indirect_range_buffer,
                indirect_buffer_offset,
            } => {
                if indirect_commandbuffer.inherits_state() {
                    set(pipeline)?;
                }
                let (commands, ranges) = (indirect_commandbuffer.rt(), indirect_range_buffer.rt());
                e.execute_commands_in_buffer_with_range(commands, ranges, indirect_buffer_offset)?;
            }
            RenderCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer,
                execution_range,
            } => {
                if indirect_command_buffer.inherits_state() {
                    set(pipeline)?;
                }
                let range = super::icb::commands(execution_range)?;
                e.execute_commands_in_buffer(indirect_command_buffer.rt(), range)?;
            }
            // rt takes no stages: each barrier orders every stage.
            RenderCmd::MemoryBarrierWithScope { scope, .. } => {
                match u32::try_from(scope).map(BarrierScope::try_from) {
                    Ok(Ok(scope)) => e.memory_barrier_with_scope(scope)?,
                    // A scope Metal has no name for: a barrier over everything.
                    _ => e.memory_barrier()?,
                }
            }
            RenderCmd::MemoryBarrierWithResources { resources, .. } => {
                let resources: Vec<_> = resources.iter().flatten().map(resource).collect();
                e.memory_barrier_with_resources(&resources)?;
            }
            RenderCmd::SetBlendColorRed {
                red,
                green,
                blue,
                alpha,
            } => e.set_blend_color(red, green, blue, alpha),
            RenderCmd::SetColorStoreAction {
                store_action,
                color_attachment_index,
            } => {
                let index = usize::try_from(color_attachment_index).map_err(|_| WIDE)?;
                e.set_color_store_action(store(store_action)?, index)?;
            }
            RenderCmd::SetDepthStoreAction { store_action } => {
                e.set_depth_store_action(store(store_action)?)?;
            }
            RenderCmd::SetStencilStoreAction { store_action } => {
                e.set_stencil_store_action(store(store_action)?)?;
            }
            RenderCmd::SetCullMode { cull_mode } => {
                e.set_cull_mode(named::<CullMode>(cull_mode, "a cull mode")?);
            }
            RenderCmd::SetFrontFacingWinding {
                front_facing_winding,
            } => {
                let winding = named::<Winding>(front_facing_winding, "a winding")?;
                e.set_front_facing_winding(winding);
            }
            RenderCmd::SetTriangleFillMode { fill_mode } => {
                e.set_triangle_fill_mode(named::<TriangleFillMode>(fill_mode, "a fill mode")?)?;
            }
            RenderCmd::SetDepthClipModeSpi { mode } => {
                e.set_depth_clip_mode(named::<DepthClipMode>(mode, "a depth clip mode")?)?;
            }
            RenderCmd::SetDepthBias {
                depth_bias,
                slope_scale,
                clamp,
            } => e.set_depth_bias(depth_bias, slope_scale, clamp),
            RenderCmd::SetDepthStencilState {
                depth_stencil_state,
            } => {
                e.set_depth_stencil_state(depth_stencil_state.map(|s| &**s))?;
            }
            RenderCmd::SetStencilFrontReferenceValue {
                front_reference_value,
                back_reference_value,
            } => e.set_stencil_front_back_reference_value(
                front_reference_value,
                back_reference_value,
            ),
            RenderCmd::SetRenderPipelineState { pipeline_state } => {
                let Some(state) = pipeline_state else {
                    *pipeline = None;
                    copied_buffers.writable = StageMasks::default();
                    return Ok(());
                };
                Self::set_pipeline(e, pipeline, copied_buffers, kept, state)?;
            }
            RenderCmd::SetScissorRect { rect } => e.set_scissor_rect(scissor(rect)),
            RenderCmd::SetScissorRects { scissor_rects } => {
                let rects: Vec<rt::ScissorRect> =
                    (scissor_rects.iter().copied()).map(scissor).collect();
                e.set_scissor_rects(&rects)?;
            }
            RenderCmd::SetViewport { viewport: v } => e.set_viewport(viewport(v))?,
            RenderCmd::SetViewports { viewports } => {
                let all: Vec<rt::Viewport> = viewports.iter().copied().map(viewport).collect();
                e.set_viewports(&all)?;
            }
            RenderCmd::SetTessellationFactorBuffer {
                buffer,
                offset,
                instance_stride,
            } => {
                let buffer = buffer.map(|b| b.rt());
                e.set_tessellation_factor_buffer(buffer, offset, instance_stride)?;
            }
            RenderCmd::UpdateFence { fence, .. } => e.update_fence(fence)?,
            RenderCmd::WaitForFence { fence, .. } => e.wait_for_fence(fence)?,
            RenderCmd::SetVertexBuffer {
                buffer,
                offset,
                index,
            } => {
                let index = small(index)?;
                e.set_vertex_buffer(buffer.map(|b| b.rt()), offset, index)?;
                copied_buffers.vertex.bind(index, buffer, kept.copies());
            }
            RenderCmd::SetFragmentBuffer {
                buffer,
                offset,
                index,
            } => {
                let index = small(index)?;
                e.set_fragment_buffer(buffer.map(|b| b.rt()), offset, index)?;
                copied_buffers.fragment.bind(index, buffer, kept.copies());
            }
            RenderCmd::SetBufferOffset {
                stage,
                offset,
                index,
            } => {
                let index = small(index)?;
                match stage {
                    RenderStage::Vertex => e.set_vertex_buffer_offset(offset, index)?,
                    RenderStage::Fragment => e.set_fragment_buffer_offset(offset, index)?,
                    RenderStage::Object => e.set_object_buffer_offset(offset, index)?,
                    RenderStage::Mesh => e.set_mesh_buffer_offset(offset, index)?,
                    RenderStage::Tile => {}
                }
            }
            RenderCmd::SetVertexBufferOffsetAttributeStride {
                offset,
                stride,
                index,
            } => e.set_vertex_buffer_offset_with_attribute_stride(offset, stride, small(index)?)?,
            RenderCmd::SetBuffers {
                stage,
                buffers,
                offsets,
                range,
            } => {
                let at = slots(range, &[buffers.len(), offsets.len()])?;
                for ((buffer, &offset), index) in buffers.iter().zip(offsets).zip(at) {
                    let bound = buffer.map(|b| b.rt());
                    let copied = match stage {
                        RenderStage::Vertex => {
                            e.set_vertex_buffer(bound, offset, index)?;
                            &mut copied_buffers.vertex
                        }
                        RenderStage::Fragment => {
                            e.set_fragment_buffer(bound, offset, index)?;
                            &mut copied_buffers.fragment
                        }
                        RenderStage::Object => {
                            e.set_object_buffer(bound, offset, index)?;
                            &mut copied_buffers.object
                        }
                        RenderStage::Mesh => {
                            e.set_mesh_buffer(bound, offset, index)?;
                            &mut copied_buffers.mesh
                        }
                        RenderStage::Tile => break,
                    };
                    copied.bind(index, *buffer, kept.copies());
                }
            }
            RenderCmd::SetVertexBuffersAttributeStrides {
                buffers,
                offsets,
                strides,
                range,
            } => {
                let at = slots(range, &[buffers.len(), offsets.len(), strides.len()])?;
                let binds = buffers.iter().zip(offsets).zip(strides).zip(at);
                for (((buffer, &offset), &stride), index) in binds {
                    e.set_vertex_buffer_with_attribute_stride(
                        buffer.map(|b| b.rt()),
                        offset,
                        stride,
                        index,
                    )?;
                    copied_buffers.vertex.bind(index, *buffer, kept.copies());
                }
            }
            RenderCmd::SetFragmentTexture { texture, index } => {
                let index = small(index)?;
                e.set_fragment_texture(texture.map(|t| t.rt()), index)?;
                Self::bound(kept, texture);
            }
            RenderCmd::SetTextures {
                stage,
                textures,
                range,
            } => {
                let at = slots(range, &[textures.len()])?;
                for (texture, index) in textures.iter().zip(at) {
                    let bound = texture.map(|t| t.rt());
                    match stage {
                        RenderStage::Vertex => e.set_vertex_texture(bound, index)?,
                        RenderStage::Fragment => e.set_fragment_texture(bound, index)?,
                        RenderStage::Object => e.set_object_texture(bound, index)?,
                        RenderStage::Mesh => e.set_mesh_texture(bound, index)?,
                        RenderStage::Tile => break,
                    }
                    Self::bound(kept, *texture);
                }
            }
            RenderCmd::SetSamplerStates {
                stage,
                samplers,
                range,
            } => {
                let at = slots(range, &[samplers.len()])?;
                for (sampler, index) in samplers.iter().zip(at) {
                    let sampler = sampler.map(|s| s.rt());
                    match stage {
                        RenderStage::Vertex => e.set_vertex_sampler_state(sampler, index)?,
                        RenderStage::Fragment => e.set_fragment_sampler_state(sampler, index)?,
                        RenderStage::Object => e.set_object_sampler_state(sampler, index)?,
                        RenderStage::Mesh => e.set_mesh_sampler_state(sampler, index)?,
                        RenderStage::Tile => {}
                    }
                }
            }
            RenderCmd::SetSamplerStatesLodClamps {
                stage,
                samplers,
                lod_min_clamps,
                lod_max_clamps,
                range,
            } => {
                let lengths = [samplers.len(), lod_min_clamps.len(), lod_max_clamps.len()];
                let at = slots(range, &lengths)?;
                let clamps = lod_min_clamps.iter().zip(lod_max_clamps);
                for ((sampler, (&min, &max)), index) in samplers.iter().zip(clamps).zip(at) {
                    let s = sampler.map(|s| s.rt());
                    match stage {
                        RenderStage::Vertex => {
                            e.set_vertex_sampler_state_with_lod_clamps(s, min, max, index)?;
                        }
                        RenderStage::Fragment => {
                            e.set_fragment_sampler_state_with_lod_clamps(s, min, max, index)?;
                        }
                        RenderStage::Object => {
                            e.set_object_sampler_state_with_lod_clamps(s, min, max, index)?;
                        }
                        RenderStage::Mesh => {
                            e.set_mesh_sampler_state_with_lod_clamps(s, min, max, index)?;
                        }
                        RenderStage::Tile => {}
                    }
                }
            }
        }
        Ok(())
    }
}

/// `Ok` where a pipeline state is set ([`Open::pipeline`]); a draw without one is Metal's refusal.
fn set(pipeline: &Option<RtObj<RtRenderPipeline>>) -> Result<(), Stop> {
    match pipeline {
        Some(_) => Ok(()),
        None => Err(Stop::Metal("a draw with no pipeline state set")),
    }
}

/// rt's restart of indexed draws for the device's op of `setPrimitiveRestartEnabled:index:`
/// ([`RenderCmd::SetPrimitiveRestartEnabled`]).
fn primitive_restart(enabled: bool, index: u64, lists: bool) -> rt::PrimitiveRestart {
    // rt takes the index type's all-ones index where it is less, as an index past 32 bits is.
    let at = u32::try_from(index).unwrap_or(u32::MAX);
    match (enabled, index) {
        (true, _) if lists && at == u32::MAX => rt::PrimitiveRestart::AllOnesInLists,
        (true, _) if lists => rt::PrimitiveRestart::IndexInLists(at),
        (true, _) => rt::PrimitiveRestart::Index(at),
        (false, 0) => rt::PrimitiveRestart::Never,
        (false, _) => rt::PrimitiveRestart::AllOnes,
    }
}

/// `Ok` where a setting rt has none of is at Metal's default (`at_default`); unbuilt otherwise.
fn unbuilt_unless(at_default: bool) -> Result<(), Stop> {
    match at_default {
        true => Ok(()),
        false => Err(Stop::Unbuilt(Unbuilt::RenderCommand)),
    }
}

/// The Metal enumeration `T`'s value of `raw`; one it has none of, which `what` names, is Metal's
/// refusal.
fn named<T: TryFrom<u32>>(raw: u64, what: &'static str) -> Result<T, Stop> {
    let value = u32::try_from(raw)
        .ok()
        .and_then(|raw| T::try_from(raw).ok());
    value.ok_or(Stop::Metal(what))
}

/// The primitive type of the draw `cmd`; `None` for a command other than a draw of one.
fn drawn_primitive(cmd: &RenderCmd<'_, RtPlatform>) -> Option<u64> {
    match *cmd {
        RenderCmd::Draw(Draw { primitive_type, .. })
        | RenderCmd::DrawPrimitivesIndirect { primitive_type, .. }
        | RenderCmd::DrawIndexedPrimitivesIndirect { primitive_type, .. } => Some(primitive_type),
        _ => None,
    }
}

/// Whether `cmd` is a draw of primitives, patches or a mesh, which runs the functions of the
/// pipeline state set.
fn draws(cmd: &RenderCmd<'_, RtPlatform>) -> bool {
    drawn_primitive(cmd).is_some()
        || matches!(
            cmd,
            RenderCmd::DrawPatches { .. }
                | RenderCmd::DrawPatchesIndirect { .. }
                | RenderCmd::DrawIndexedPatches { .. }
                | RenderCmd::DrawIndexedPatchesIndirect { .. }
                | RenderCmd::DrawMeshThreadgroups { .. }
                | RenderCmd::DrawMeshThreads { .. }
                | RenderCmd::DrawMeshThreadgroupsIndirect { .. }
        )
}

/// What an execution `cmd` asks of rt ([`super::icb::ExecutionDetail`]), for the process's first
/// line of each kind of rt's refusals of one; none for a command other than an execution.
fn execution(cmd: &RenderCmd<'_, RtPlatform>) -> Option<super::icb::ExecutionDetail> {
    match cmd {
        RenderCmd::ExecuteCommandsInBuffer {
            indirect_command_buffer: icb,
            ..
        }
        | RenderCmd::ExecuteCommandsIndirect {
            indirect_commandbuffer: icb,
            ..
        } => Some(*icb.detail()),
        _ => None,
    }
}

/// What a draw asked of rt, for the process's first line of each kind of rt's refusals of it
/// (`super::unbuilt::refusal_detail`), as structure alone: its primitive type (Metal's number;
/// none for a command other than a draw of one) and the rasterization fields of the pipeline
/// state set (none before one is set); for a refusal of the state's formats
/// (`Draw-AttachmentFormats`), the state's attachment formats and raster sample count beside the
/// pass's attachments' ([`FormatsDetail`]); and for a command that sets viewports (`Draw-Viewport`,
/// `Draw-Viewports`), each viewport's six values ([`Viewports`]). Whether the state's vertex
/// function writes `[[point_size]]` is rt's to know (its translator's), which no call of rt's
/// answers here, so the line says it is not known.
struct DrawDetail<'a> {
    /// The draw's primitive type.
    primitive: Option<u64>,
    /// The rasterization fields of the pipeline state set.
    raster: Option<Raster>,
    /// The formats of the state set and of the pass, where rt refused the state's formats.
    formats: Option<FormatsDetail>,
    /// The viewports the command set, where it sets any.
    viewports: Option<Viewports<'a>>,
}

impl std::fmt::Display for DrawDetail<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.primitive {
            Some(primitive) => write!(f, "a draw of primitive type {primitive}")?,
            None => f.write_str("a command other than a draw of a primitive type")?,
        }
        match self.raster {
            Some(raster) => write!(
                f,
                ", the pipeline state's {raster}, its vertex function's point size write not known \
                 here"
            )?,
            None => f.write_str(", no pipeline state set")?,
        }
        if let Some(formats) = &self.formats {
            write!(f, "; {formats}")?;
        }
        if let Some(viewports) = &self.viewports {
            write!(f, "; {viewports}")?;
        }
        Ok(())
    }
}

/// The formats a draw rt refused as a state of other formats than its pass's asked of it
/// (`Draw-AttachmentFormats`, [`DrawDetail`]): the pipeline state's colour, depth and stencil
/// formats and raster sample count, and the pass's attachments' formats and sample counts, or,
/// for a pass with none, its `defaultRasterSampleCount`. rt compares the Vulkan formats it renders
/// them in, and the sample counts.
struct FormatsDetail {
    /// The state's, none before a state is set.
    state: Option<Formats>,
    /// Each attachment of the pass: which it is, its texture's pixel format and sample count.
    pass: Vec<(Point, rt::PixelFormat, u32)>,
    /// The pass's `defaultRasterSampleCount`.
    default_samples: u32,
}

impl std::fmt::Display for FormatsDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(state) = &self.state {
            write!(f, "the pipeline state's attachments: {state}; ")?;
        }
        f.write_str("the pass's:")?;
        if self.pass.is_empty() {
            let samples = self.default_samples;
            return write!(f, " no attachment, default raster sample count {samples}");
        }
        for (at, &(point, format, samples)) in self.pass.iter().enumerate() {
            let comma = if at == 0 { "" } else { "," };
            match point {
                Point::Color(index) => write!(f, "{comma} colour {index}")?,
                Point::Depth => write!(f, "{comma} depth")?,
                Point::Stencil => write!(f, "{comma} stencil")?,
            }
            write!(f, " {format:?} of {samples} samples")?;
        }
        Ok(())
    }
}

/// The viewports a command sets, for the first line of rt's refusals of one (`Draw-Viewport`,
/// `Draw-Viewports`, [`DrawDetail`]).
#[derive(Clone, Copy)]
enum Viewports<'a> {
    /// `setViewport:`'s.
    One(MtlViewport),
    /// `setViewports:count:`'s.
    Many(&'a [MtlViewport]),
}

/// The most viewports a line names: Metal's 16. A command of more names those and how many more.
const NAMED_VIEWPORTS: usize = 16;

/// The viewports the command `cmd` sets; none for a command that sets none.
fn set_viewports<'a>(cmd: &RenderCmd<'a, RtPlatform>) -> Option<Viewports<'a>> {
    match *cmd {
        RenderCmd::SetViewport { viewport } => Some(Viewports::One(viewport)),
        RenderCmd::SetViewports { viewports } => Some(Viewports::Many(viewports)),
        _ => None,
    }
}

impl std::fmt::Display for Viewports<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let all = match self {
            Viewports::One(viewport) => {
                f.write_str("the viewport set:")?;
                std::slice::from_ref(viewport)
            }
            Viewports::Many(viewports) => {
                write!(f, "the {} viewports set:", viewports.len())?;
                viewports
            }
        };
        for (at, v) in all.iter().take(NAMED_VIEWPORTS).enumerate() {
            let comma = if at == 0 { "" } else { "," };
            write!(
                f,
                "{comma} [originX {:?}, originY {:?}, width {:?}, height {:?}, znear {:?}, zfar \
                 {:?}]",
                v.origin_x, v.origin_y, v.width, v.height, v.znear, v.zfar
            )?;
        }
        match all.len().saturating_sub(NAMED_VIEWPORTS) {
            0 => Ok(()),
            more => write!(f, ", and {more} more"),
        }
    }
}

/// `MTLPrimitiveType` of `raw`.
pub(super) fn primitive(raw: u64) -> Result<PrimitiveType, Stop> {
    named(raw, "a primitive type Metal has none of")
}

/// rt's visibility result mode of `MTLVisibilityResultMode` `raw`.
fn visibility_mode(raw: u64) -> Result<rt::VisibilityResultMode, Stop> {
    match raw {
        0 => Ok(rt::VisibilityResultMode::Disabled),
        1 => Ok(rt::VisibilityResultMode::Boolean),
        2 => Ok(rt::VisibilityResultMode::Counting),
        _ => Err(Stop::Metal("a visibility result mode Metal has none of")),
    }
}

/// rt's store action of `MTLStoreAction` `raw`.
fn store(raw: u64) -> Result<rt::StoreAction, Stop> {
    match raw {
        0 => Ok(rt::StoreAction::DontCare),
        1 => Ok(rt::StoreAction::Store),
        2 => Ok(rt::StoreAction::MultisampleResolve),
        3 => Ok(rt::StoreAction::StoreAndMultisampleResolve),
        4 => Ok(rt::StoreAction::Unknown),
        5 => Ok(rt::StoreAction::CustomSampleDepthStore),
        _ => Err(Stop::Metal("a store action Metal has none of")),
    }
}

/// The index buffer of an indexed draw: `buffer` at `offset`, of `MTLIndexType` `index_type`.
pub(super) fn indices(
    buffer: &RtObj<RtBuffer>,
    offset: u64,
    index_type: u64,
) -> Result<rt::IndexBuffer<'_>, Stop> {
    Ok(rt::IndexBuffer {
        buffer: buffer.rt(),
        offset,
        index_type: named::<IndexType>(index_type, "an index type Metal has none of")?,
    })
}

/// rt's viewport of Metal's.
fn viewport(v: MtlViewport) -> rt::Viewport {
    rt::Viewport {
        origin_x: v.origin_x,
        origin_y: v.origin_y,
        width: v.width,
        height: v.height,
        znear: v.znear,
        zfar: v.zfar,
    }
}

/// rt's scissor rectangle of Metal's.
fn scissor(r: MtlScissorRect) -> rt::ScissorRect {
    rt::ScissorRect {
        x: r.x,
        y: r.y,
        width: r.width,
        height: r.height,
    }
}

/// The copies used by a command, apart from the buffers noted on a successful bind
/// ([`CopiedSlots::bind`]), textures ([`Kept::used`]) and its pass's attachments
/// (`RenderPassDesc::note_copies`). A draw can write the slots its pipeline
/// names. Keep every bound slot writable for an execution of indirect commands.
fn note_copies(buffers: &mut CopiedBuffers, used: &Used, cmd: &RenderCmd<'_, RtPlatform>) {
    if !super::copied::any() {
        return;
    }
    if draws(cmd) {
        buffers.draw(used);
    } else if matches!(
        cmd,
        RenderCmd::ExecuteCommandsInBuffer { .. } | RenderCmd::ExecuteCommandsIndirect { .. }
    ) {
        buffers.vertex.write(u32::MAX, used);
        buffers.fragment.write(u32::MAX, used);
    }
    match cmd {
        RenderCmd::DrawIndexedPatchesIndirect {
            patch_index_buffer,
            control_point_index_buffer,
            indirect_buffer,
            ..
        } => {
            patch_index_buffer.iter().for_each(|b| used.buffer_read(b));
            used.buffer_read(control_point_index_buffer);
            used.buffer_read(indirect_buffer);
        }
        RenderCmd::DrawIndexedPatches {
            patch_index_buffer,
            control_point_index_buffer,
            ..
        } => {
            patch_index_buffer.iter().for_each(|b| used.buffer_read(b));
            used.buffer_read(control_point_index_buffer);
        }
        RenderCmd::DrawIndexedPrimitivesIndirect {
            index_buffer,
            indirect_buffer,
            ..
        } => {
            used.buffer_read(index_buffer);
            used.buffer_read(indirect_buffer);
        }
        RenderCmd::DrawPatchesIndirect {
            patch_index_buffer,
            indirect_buffer,
            ..
        } => {
            patch_index_buffer.iter().for_each(|b| used.buffer_read(b));
            used.buffer_read(indirect_buffer);
        }
        RenderCmd::DrawPatches {
            patch_index_buffer: buffer,
            ..
        }
        | RenderCmd::SetTessellationFactorBuffer { buffer, .. } => {
            buffer.iter().for_each(|b| used.buffer_read(b));
        }
        RenderCmd::Draw(draw) => index_read(&draw.vertices, used),
        RenderCmd::DrawPrimitivesIndirect {
            indirect_buffer: buffer,
            ..
        }
        | RenderCmd::DrawMeshThreadgroupsIndirect {
            indirect_buffer: buffer,
            ..
        }
        | RenderCmd::ExecuteCommandsIndirect {
            indirect_range_buffer: buffer,
            ..
        } => used.buffer_read(buffer),
        RenderCmd::UseHeaps { heaps } | RenderCmd::UseHeapsStages { heaps, .. } => {
            heaps.iter().flatten().for_each(|h| used.heap(h));
        }
        RenderCmd::UseResources { resources, usage }
        | RenderCmd::UseResourcesStages {
            resources, usage, ..
        } => {
            resources
                .iter()
                .flatten()
                .for_each(|r| used.resource(r, *usage));
        }
        _ => {}
    }
}

/// Notes in `names` what `cmd` names (`super::fault`'s docs, "The command buffers in flight"): the
/// buffers it binds to a vertex, fragment, object or mesh slot or as the tessellation factor
/// buffer, and the heaps and resources it declares, by their names (rt keeps no tile buffers);
/// and, where the encoder names its operands, in a command buffer of the host's own, the textures
/// it binds to a slot of those stages.
fn note_names(names: &mut EncoderNames, cmd: &RenderCmd<'_, RtPlatform>) {
    match cmd {
        RenderCmd::SetFragmentBuffer { buffer, .. }
        | RenderCmd::SetVertexBuffer { buffer, .. }
        | RenderCmd::SetTessellationFactorBuffer { buffer, .. } => {
            if let Some(buffer) = buffer {
                names.bound_buffers.add_named(buffer.named());
            }
        }
        RenderCmd::SetBuffers { stage, .. } | RenderCmd::SetTextures { stage, .. }
            if *stage == RenderStage::Tile => {}
        RenderCmd::SetBuffers { buffers, .. }
        | RenderCmd::SetVertexBuffersAttributeStrides { buffers, .. } => {
            for buffer in buffers.iter().flatten() {
                names.bound_buffers.add_named(buffer.named());
            }
        }
        RenderCmd::SetFragmentTexture { texture, .. } => {
            if let (Some(operands), Some(texture)) = (&mut names.operands, texture) {
                operands.reads.add_named(texture.named());
            }
        }
        RenderCmd::SetTextures { textures, .. } => {
            if let Some(operands) = &mut names.operands {
                for texture in textures.iter().flatten() {
                    operands.reads.add_named(texture.named());
                }
            }
        }
        RenderCmd::UseHeaps { heaps } | RenderCmd::UseHeapsStages { heaps, .. } => {
            for heap in heaps.iter().flatten() {
                names.heaps.add_named(heap.named());
            }
        }
        RenderCmd::UseResources { resources, .. }
        | RenderCmd::UseResourcesStages { resources, .. } => {
            super::compute::note_declared(names, resources);
        }
        _ => {}
    }
}

impl RtObj<RtRenderEncoder> {
    /// `run` under one hold of the encoder, each command rt's call in order, as the commands one at
    /// a time would make them ([`RenderEncoder::encode_run`]): each bound buffer named for the
    /// command buffers in flight (`super::fault`), and the copy each lies over read as it binds and
    /// marked for writeback as its pipeline requires on each draw ([`note_copies`]). A refused
    /// command is reported once, as alone, and the commands after it go one at a time. Answers
    /// recorded where rt recorded every command, and refused where it refused any, as the commands
    /// one at a time answer. `None`, taking none of them, where the recorder records (its tool
    /// path, off by default, records each call as sent alone), or the encoder ended or its names
    /// joined the list: the caller then sends them one at a time ([`encode_each`]).
    fn at_once(&self, run: &[RunCmd<'_, RtPlatform>]) -> Option<Encoded> {
        if run.is_empty() {
            return Some(Encoded::RECORDED);
        }
        if crate::recorder::on() {
            return None;
        }
        let held = self.open.lock();
        let mut open = held.borrow_mut();
        let Open {
            rt,
            pipeline,
            naming,
            copied_buffers,
            kept,
            ..
        } = &mut *open;
        let kept = &*kept;
        let (Some(encoder), Some(names)) = (rt, naming.names()) else {
            return None;
        };
        let used = kept.copies();
        let has_copies = super::copied::any();
        // The vertex buffer a draw of the run bound last, and rt's of it.
        let (mut last, mut last_rt) = (None, None);
        for (i, entry) in run.iter().enumerate() {
            // Whether what stopped is the bind before the entry's draw.
            let mut binding = false;
            let done = match *entry {
                RunCmd::VertexDraw(VertexDraw {
                    buffer,
                    offset,
                    index,
                    primitive_type,
                    ref vertices,
                }) => {
                    if let Some(bound) = buffer {
                        names.bound_buffers.add_named(bound.named());
                    }
                    let key = buffer.map(std::ptr::from_ref);
                    if key != last {
                        last = key;
                        last_rt = buffer.map(|b| b.rt());
                    }
                    let bound = small(index).and_then(|index| {
                        encoder
                            .set_vertex_buffer(last_rt, offset, index)
                            .map_err(Stop::from)?;
                        if has_copies {
                            copied_buffers.vertex.bind(index, buffer, used);
                        }
                        Ok(())
                    });
                    binding = bound.is_err();
                    bound.and_then(|()| {
                        if has_copies {
                            copied_buffers.draw(used);
                            index_read(vertices, used);
                        }
                        set(pipeline)?;
                        draw(encoder, primitive_type, vertices, &Instances::One)
                    })
                }
                RunCmd::Draw(Draw {
                    primitive_type,
                    ref vertices,
                    ref instances,
                }) => {
                    if has_copies {
                        copied_buffers.draw(used);
                        index_read(vertices, used);
                    }
                    set(pipeline).and_then(|()| draw(encoder, primitive_type, vertices, instances))
                }
                RunCmd::Pipeline(state) => {
                    RtRenderEncoder::set_pipeline(encoder, pipeline, copied_buffers, kept, state)
                }
                RunCmd::VertexBuffer {
                    buffer,
                    offset,
                    index,
                } => {
                    if let Some(bound) = buffer {
                        names.bound_buffers.add_named(bound.named());
                    }
                    small(index).and_then(|index| {
                        encoder.set_vertex_buffer(buffer.map(|b| b.rt()), offset, index)?;
                        if has_copies {
                            copied_buffers.vertex.bind(index, buffer, used);
                        }
                        Ok(())
                    })
                }
                RunCmd::VertexBufferOffset { offset, index } => small(index).and_then(|index| {
                    encoder.set_vertex_buffer_offset(offset, index)?;
                    Ok(())
                }),
                RunCmd::FragmentBuffer {
                    buffer,
                    offset,
                    index,
                } => {
                    if let Some(bound) = buffer {
                        names.bound_buffers.add_named(bound.named());
                    }
                    small(index).and_then(|index| {
                        encoder.set_fragment_buffer(buffer.map(|b| b.rt()), offset, index)?;
                        if has_copies {
                            copied_buffers.fragment.bind(index, buffer, used);
                        }
                        Ok(())
                    })
                }
                RunCmd::FragmentBufferOffset { offset, index } => small(index).and_then(|index| {
                    encoder.set_fragment_buffer_offset(offset, index)?;
                    Ok(())
                }),
                RunCmd::FragmentTexture { texture, index } => {
                    if let (Some(operands), Some(texture)) = (&mut names.operands, texture) {
                        operands.reads.add_named(texture.named());
                    }
                    small(index).and_then(|index| {
                        encoder.set_fragment_texture(texture.map(|t| t.rt()), index)?;
                        RtRenderEncoder::bound(kept, texture);
                        Ok(())
                    })
                }
                RunCmd::FragmentSampler { sampler, index } => small(index).and_then(|index| {
                    encoder.set_fragment_sampler_state(sampler.map(|s| s.rt()), index)?;
                    Ok(())
                }),
                RunCmd::Viewport(v) => encoder.set_viewport(viewport(v)).map_err(Stop::from),
                RunCmd::ScissorRect(rect) => {
                    encoder.set_scissor_rect(scissor(rect));
                    Ok(())
                }
            };
            // A refusal is reported once. After a refused bind, its draw still sees the encoder's
            // existing binding, and only commands that have yet to run go to encode.
            if let Err(stop) = done {
                // The encoder declares what its functions encode into, and the draw goes again.
                if super::icb::undeclared(&stop) {
                    drop(open);
                    drop(held);
                    return Some(encode_each(self, &run[i..]));
                }
                let cmd = (entry.first())
                    .filter(|_| binding)
                    .unwrap_or_else(|| entry.command());
                let (sel, functions) = self.refusal(pipeline.as_ref(), &cmd, &stop);
                kept.stopped(&stop);
                drop(open);
                drop(held);
                naming_functions(functions, || report(sel, stop));
                // The command was refused: so is the run, whatever the rest answer.
                if binding {
                    self.encode(entry.command()).go_on();
                }
                encode_each(self, &run[i + 1..]).go_on();
                return Some(Encoded::REFUSED);
            }
        }
        Some(Encoded::RECORDED)
    }
}

/// The index buffer a draw of `vertices` reads, noted among the copies its command buffer `used`.
fn index_read(vertices: &Vertices<'_, RtPlatform>, used: &Used) {
    if let Vertices::Indexed { buffer, .. } = *vertices {
        used.buffer_read(buffer);
    }
}

/// The draw of `vertices` and `instances` into rt's open `encoder`: rt's longest draw form, with
/// one instance and bases of 0 where they name none. Both are taken by reference, as a copy of them
/// is a cost each draw pays. What stops it is a count, a start or a base past rt's 32 bits, or a
/// primitive or index type Metal has none of; whether a pipeline state is set is the caller's to
/// check ([`set`]).
#[inline]
fn draw(
    encoder: &mut rt::RenderCommandEncoder,
    primitive_type: u64,
    vertices: &Vertices<'_, RtPlatform>,
    instances: &Instances,
) -> Result<(), Stop> {
    let (instances, base_vertex, base_instance) = match *instances {
        Instances::One => (1, 0, 0),
        Instances::Count(count) => (small(count)?, 0, 0),
        Instances::Based {
            count,
            base_vertex,
            base_instance,
        } => (
            small(count)?,
            i32::try_from(base_vertex).map_err(|_| WIDE)?,
            small(base_instance)?,
        ),
    };
    match *vertices {
        Vertices::Run { start, count } => {
            let (start, count) = (small(start)?, small(count)?);
            let kind = primitive(primitive_type)?;
            encoder.draw_primitives(kind, start, count, instances, base_instance)?;
        }
        Vertices::Indexed {
            count,
            index_type,
            buffer,
            offset,
        } => {
            let indices = indices(buffer, offset, index_type)?;
            let (kind, count) = (primitive(primitive_type)?, small(count)?);
            encoder.draw_indexed_primitives(
                kind,
                count,
                indices,
                instances,
                base_vertex,
                base_instance,
            )?;
        }
    }
    Ok(())
}

impl RenderEncoder<RtPlatform> for RtObj<RtRenderEncoder> {
    /// rt's command (the module's docs); `endEncoding` ends rt's encoder. A command after it is
    /// Metal's refusal, counted. Answers whether rt recorded it: refused where it stopped, at
    /// Metal's refusal, an unbuilt piece or rt's own, each counted ([`report`]).
    fn encode(&self, cmd: RenderCmd<'_, RtPlatform>) -> Encoded {
        recorded!(crate::recorder::rec_call!(@cmd self, cmd), || -> Encoded {
            let ending = matches!(cmd, RenderCmd::EndEncoding);
            let held = self.open.lock();
            let mut open = held.borrow_mut();
            let of = &mut *open;
            note_copies(&mut of.copied_buffers, of.kept.copies(), &cmd);
            if let Some(names) = open.naming.names() {
                note_names(names, &cmd);
            }
            let stopped =
                (self.command(&mut open, &cmd).err()).and_then(
                    |stop| match super::icb::undeclared(&stop) {
                        true => self.declared(&mut open, &cmd, stop),
                        false => Some(stop),
                    },
                );
            let refused =
                stopped.map(|stop| (self.refusal(open.pipeline.as_ref(), &cmd, &stop), stop));
            if ending && let Some(e) = open.rt.take() {
                e.end_encoding();
                open.mark.end();
                open.copied_buffers = CopiedBuffers::default();
                open.naming.end();
            }
            if let Some((_, stop)) = &refused {
                open.kept.stopped(stop);
            }
            drop(open);
            drop(held);
            let Some(((sel, functions), stop)) = refused else {
                return Encoded::RECORDED;
            };
            naming_functions(functions, || report(sel, stop));
            Encoded::REFUSED
        })
    }

    /// `at_once`'s, under one hold of the encoder, where it takes them; else one at a time
    /// ([`encode_each`]). Answers recorded where rt recorded every command, refused where it
    /// refused any.
    fn encode_run(&self, run: &[RunCmd<'_, RtPlatform>]) -> Encoded {
        match self.at_once(run) {
            Some(answer) => answer,
            None => encode_each(self, run),
        }
    }

    /// Holds the encoder for `run` ([`RtRenderEncoder`]'s `open`): the commands `run` sends take
    /// its lock again on this thread, and another thread's wait for it to end.
    fn encoding<T>(&self, run: impl FnOnce() -> T) -> T {
        let _held = self.open.lock();
        run()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;
    use crate::core::num::ToU64 as _;
    use crate::core::platform::Platform as _;
    use crate::core::platform::blit::ResourceRef;
    use crate::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use crate::core::platform::compute::{ComputeCmd, ComputeEncoder as _};
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::icb::{
        IcbRenderCmd, IndirectCommandBuffer as _, IndirectRenderCommand as _, KeptCommands,
        LiveStates,
    };
    use crate::core::platform::resource::{
        Buffer as _, Heap as _, Library as _, RenderPipeline as _, Texture as _,
    };
    use crate::core::platform::types::{
        ClearColor, CommandBufferStatus, MtlOrigin, MtlSamplePosition, MtlSize, NsRange,
        VertexAmplificationViewMapping,
    };
    use crate::core::platform::values::IcbDesc;
    use crate::core::platform::values::{
        AttachmentDesc, AttributeDesc, BufferLayoutDesc, ColorAttachmentDesc, DepthStencilDesc,
        FullMeshRenderPipelineDesc, FullRenderPipelineDesc, HeapDesc, MeshFields, OptionSet,
        PrivateRenderDesc, RenderFields, RenderPassDesc, ResolveDesc, SamplerDesc,
        TessellationDesc, TextureDesc, VertexDesc,
    };
    use crate::rt_platform::blit::REPORTED;
    use crate::rt_platform::icb::NO_STATES;
    use crate::rt_platform::unbuilt::RtRefusal;
    use crate::rt_platform::{
        RtCommandBuffer, RtComputePipeline, RtDevice, RtFunction, RtIcb, RtTexture,
    };

    /// A vertex function fed through a vertex descriptor: attribute 0 a `float2` position, 1 a
    /// normalized `uchar4` colour.
    const VDESC: &[u8] = include_bytes!("../../../../tests/shaders/render_vdesc.metallib");

    /// A vertex function whose positions, whole ones, come from buffer 0 and whose colour from
    /// buffer 1.
    const VBUF: &[u8] = include_bytes!("../../../../tests/shaders/render_vbuf.metallib");

    /// A fragment function that returns the interpolated colour.
    const COLOR: &[u8] = include_bytes!("../../../../tests/shaders/render_color.metallib");

    /// A post-tessellation vertex function of triangle patches, `render_tess`, that reads each
    /// patch's three `float2` control points from buffer 0 at `3 * patch_id` and colours it
    /// opaque blue.
    const TESS: &[u8] = include_bytes!("../../../../tests/shaders/render_tess.metallib");

    /// Post-tessellation vertex functions of triangle patches that bend the edge from control
    /// point 0 to 1 by a bump, none at a tessellation factor of 1, among them
    /// `render_tess_bump_cp`, which reads the patch's three `float2` control points through
    /// `[[stage_in]]` (attribute 0); and a fragment function, `render_tess_facing`, that colours a
    /// triangle facing front opaque blue and one facing back opaque red.
    const BUMP: &[u8] = include_bytes!("../../../../tests/shaders/render_tess_bump.metallib");

    /// A fragment function that reaches a texture beyond its slots: it writes `(1, 0, 1, 1)` to
    /// texel `(0, 0)` of the texture whose resource ID the argument buffer at fragment buffer 0
    /// holds, and returns opaque green.
    const ARGWRITE: &[u8] = include_bytes!("../../../../tests/shaders/render_argwrite.metallib");

    /// A kernel that writes each texel of texture 0 its grid reaches (`tex_write`).
    const TEXWRITE: &[u8] = include_bytes!("../../../../tests/shaders/compute_texwrite.metallib");

    /// Kernels that encode indexed triangles into the indirect command buffer whose
    /// `gpuResourceID` buffer 0 holds, command `tid` drawing the three 16-bit indices of buffer 3
    /// from `3 * tid` with the `float4` positions of buffer 1 at vertex buffer 0 and its own
    /// `float4` colour of buffer 2 at fragment buffer 0 (`icb_encode`), and at vertex buffers 0 to
    /// 28 (`icb_encode_wide`); vertex functions that place each vertex at its position read from
    /// vertex buffer 0 (`icb_vertex`) or as the sum of buffers 0 to 27 (`icb_vertex_28`) or 0 to
    /// 28 (`icb_vertex_29`); and a fragment function that returns the colour at fragment buffer 0
    /// (`icb_fragment`).
    const ICB: &[u8] = include_bytes!("../../../../tests/shaders/icb_indexed.metallib");

    /// `mesh.metal`'s functions, compiled by build.rs.
    const MESH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh.metallib"));

    /// `MTLPrimitiveTypeTriangle`.
    const TRIANGLE: u64 = 3;
    /// `MTLPrimitiveTypeTriangleStrip`.
    const TRIANGLE_STRIP: u64 = 4;

    /// Every refusal rt counted so far, under any `rt-refused-` or `rt-unbuilt-` code: what a
    /// command rt stopped counts (`blit::report`).
    fn refusals() -> u64 {
        (crate::answer::counts().into_iter())
            .filter(|(c, _)| c.starts_with("rt-refused-") || c.starts_with("rt-unbuilt-"))
            .map(|(_, n)| n)
            .sum()
    }

    /// A refused draw's detail names its primitive type and the rasterization fields of the
    /// pipeline state set, and no name, or that the command draws no primitive type, or that no
    /// state is set.
    #[test]
    fn a_refused_draw_s_detail_names_its_primitive_and_rasterization_fields() {
        let draw = drawn_primitive(&RenderCmd::<RtPlatform>::primitives(0, 0, 3));
        assert_eq!(draw, Some(0));
        let what = DrawDetail {
            primitive: draw,
            raster: Some(raster()),
            formats: None,
            viewports: None,
        };
        assert_eq!(
            what.to_string(),
            "a draw of primitive type 0, the pipeline state's rasterization enabled true, input \
             primitive topology Unspecified, raster sample count 1, alpha to coverage false, alpha \
             to one false, OpenGL mode true, its vertex function's point size write not known here"
        );
        let what = DrawDetail {
            primitive: drawn_primitive(&RenderCmd::<RtPlatform>::EndEncoding),
            raster: None,
            formats: None,
            viewports: set_viewports(&RenderCmd::<RtPlatform>::EndEncoding),
        };
        assert_eq!(
            what.to_string(),
            "a command other than a draw of a primitive type, no pipeline state set"
        );
    }

    /// The rasterization fields of a state of one sample, as a test's descriptor sets them.
    fn raster() -> Raster {
        Raster {
            enabled: true,
            topology: metal2vulkan::metal::PrimitiveTopologyClass::Unspecified,
            samples: 1,
            alpha_to_coverage: false,
            alpha_to_one: false,
            open_gl_mode: true,
        }
    }

    /// A draw rt refused as a state of other formats than its pass's (`Draw-AttachmentFormats`)
    /// names the state's colour, depth and stencil formats and raster sample count beside the
    /// pass's attachments' formats and sample counts, or a pass of no attachment's default raster
    /// sample count
    #[test]
    fn a_refused_draw_of_other_formats_names_the_state_s_formats_beside_the_pass_s() {
        use rt::PixelFormat;
        let mut colors = [None; 8];
        colors[0] = Some(PixelFormat::BGRA8Unorm);
        colors[2] = Some(PixelFormat::RGBA16Float);
        let state = Formats {
            colors,
            depth: Some(PixelFormat::Depth32Float),
            stencil: None,
            samples: 4,
        };
        let what = DrawDetail {
            primitive: Some(TRIANGLE),
            raster: Some(raster()),
            formats: Some(FormatsDetail {
                state: Some(state),
                pass: vec![
                    (Point::Color(0), PixelFormat::BGRA8UnormSRGB, 1),
                    (Point::Depth, PixelFormat::Depth32FloatStencil8, 1),
                    (Point::Stencil, PixelFormat::Depth32FloatStencil8, 1),
                ],
                default_samples: 0,
            }),
            viewports: None,
        };
        assert_eq!(
            what.to_string(),
            "a draw of primitive type 3, the pipeline state's rasterization enabled true, input \
             primitive topology Unspecified, raster sample count 1, alpha to coverage false, alpha \
             to one false, OpenGL mode true, its vertex function's point size write not known \
             here; the pipeline state's attachments: colour 0 BGRA8Unorm, colour 2 RGBA16Float, \
             depth Depth32Float, stencil none, raster sample count 4; the pass's: colour 0 \
             BGRA8UnormSRGB of 1 samples, depth Depth32FloatStencil8 of 1 samples, stencil \
             Depth32FloatStencil8 of 1 samples"
        );
        let none = FormatsDetail {
            state: Some(Formats {
                colors: [None; 8],
                depth: None,
                stencil: None,
                samples: 1,
            }),
            pass: Vec::new(),
            default_samples: 4,
        };
        assert_eq!(
            none.to_string(),
            "the pipeline state's attachments: no colour, depth none, stencil none, raster sample \
             count 1; the pass's: no attachment, default raster sample count 4"
        );
    }

    /// A viewport rt refused (`Draw-Viewport`) is named by its six values, as the guest set them;
    /// `setViewports:count:` names each, up to Metal's 16, and how many more
    #[test]
    fn a_refused_viewport_names_its_six_values() {
        let mirrored = MtlViewport {
            origin_x: 64.0,
            origin_y: 0.5,
            width: -64.0,
            height: 32.0,
            znear: 0.0,
            zfar: 1.25,
        };
        let cmd = RenderCmd::<RtPlatform>::SetViewport { viewport: mirrored };
        let what = DrawDetail {
            primitive: drawn_primitive(&cmd),
            raster: Some(raster()),
            formats: None,
            viewports: set_viewports(&cmd),
        };
        assert_eq!(
            what.to_string(),
            "a command other than a draw of a primitive type, the pipeline state's rasterization \
             enabled true, input primitive topology Unspecified, raster sample count 1, alpha to \
             coverage false, alpha to one false, OpenGL mode true, its vertex function's point \
             size write not known here; the viewport set: [originX 64.0, originY 0.5, width \
             -64.0, height 32.0, znear 0.0, zfar 1.25]"
        );
        let two = [MtlViewport::default(), mirrored];
        let cmd = RenderCmd::<RtPlatform>::SetViewports { viewports: &two };
        let named = set_viewports(&cmd).map(|v| v.to_string());
        assert_eq!(
            named.as_deref(),
            Some(
                "the 2 viewports set: [originX 0.0, originY 0.0, width 0.0, height 0.0, znear 0.0, \
                 zfar 0.0], [originX 64.0, originY 0.5, width -64.0, height 32.0, znear 0.0, zfar \
                 1.25]"
            )
        );
        let many = [MtlViewport::default(); 18];
        let named = Viewports::Many(&many).to_string();
        assert!(
            named.starts_with("the 18 viewports set: [originX 0.0"),
            "{named}"
        );
        assert!(named.ends_with("zfar 0.0], and 2 more"), "{named}");
        assert_eq!(named.matches("originX").count(), 16, "{named}");
    }

    /// A pass of `texture` as colour attachment 0, of `load_action` (cleared to opaque red) and a
    /// `Store` store.
    fn pass(texture: &RtObj<RtTexture>, load_action: u32) -> RenderPassDesc<'_, RtPlatform> {
        let red = ClearColor {
            red: 1.0,
            alpha: 1.0,
            ..ClearColor::default()
        };
        pass_cleared(texture, load_action, red)
    }

    /// A pass of `texture` as colour attachment 0, of `load_action` (cleared to `clear`) and a
    /// `Store` store.
    fn pass_cleared(
        texture: &RtObj<RtTexture>,
        load_action: u32,
        clear: ClearColor,
    ) -> RenderPassDesc<'_, RtPlatform> {
        RenderPassDesc::of_color(AttachmentDesc {
            load_action,
            clear,
            ..AttachmentDesc::color(texture)
        })
    }

    /// Encodes `cmds` into one render encoder of `pass`, in a command buffer `made`, ends it,
    /// commits the command buffer and waits for it: its status then.
    fn run(
        made: &RtObj<RtCommandBuffer>,
        pass: &RenderPassDesc<'_, RtPlatform>,
        cmds: Vec<RenderCmd<'_, RtPlatform>>,
    ) -> CommandBufferStatus {
        let encoder = made.render_encoder(pass);
        let encoder = encoder.expect("a render encoder");
        for cmd in cmds {
            encoder.encode(cmd).go_on();
        }
        assert_eq!(encoder.encode(RenderCmd::EndEncoding), Encoded::RECORDED);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        made.status()
    }

    /// `barrierAfterQueueStages:beforeStages:` on a compute, a render and a blit encoder is rt's
    /// `barrier_after_queue_stages`, and each encoder after one sees what the encoders before it
    /// in the command buffer wrote: a blit fill, a compute step of the filled words, a render
    /// pass's clear, and a blit copy of the compute step's words, each encoder after the first
    /// beginning with the call. rt's call records nothing, as rt runs every encoder after the
    /// queue's work encoded before it, so the encoders run alike without it: no test of the
    /// platform's tells the call from no call (rt's own test counts the same submissions,
    /// passes, copies and barriers both ways). This one holds that each encoder takes it and
    /// that the order stands.
    #[test]
    fn a_queue_barrier_on_each_encoder_keeps_the_encoders_in_order_on_vulkan() {
        const ADD: &[u8] = include_bytes!("../../../../tests/shaders/compute_add.metallib");
        // `MTLStageFragment`, `MTLStageDispatch` and `MTLStageBlit`.
        const FRAGMENT: u64 = 1 << 1;
        const DISPATCH: u64 = 1 << 27;
        const BLIT: u64 = 1 << 28;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = || {
            let made = device.new_buffer_of_length(16, 0);
            made.expect("a buffer")
        };
        let (filled, added, copied) = (buffer(), buffer(), buffer());
        let add = {
            let function = function(&device, ADD, "add_one");
            let made = device.new_compute_pipeline_state_for_function(Some(&function));
            made.expect("a compute state").expect("a compute state")
        };
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a texture");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let blit = |cmds: Vec<BlitCmd<'_, RtPlatform>>| {
            let encoder = made.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            for cmd in cmds {
                encoder.encode(cmd).go_on();
            }
            let end = encoder.encode(BlitCmd::EndEncoding);
            assert_eq!(end, Encoded::RECORDED);
        };
        blit(vec![BlitCmd::FillBuffer {
            buffer: &filled,
            range: NsRange::new(0, 16),
            value: 0x21,
        }]);
        let encoder = made.compute_encoder();
        let encoder = encoder.expect("a compute encoder");
        let buffers = [Some(&added), Some(&filled)];
        let cmds = [
            ComputeCmd::BarrierAfterQueueStages {
                after_queue_stages: BLIT,
                before_stages: DISPATCH,
            },
            ComputeCmd::SetComputePipelineState { state: Some(&add) },
            ComputeCmd::SetBuffers {
                buffers: &buffers,
                offsets: &[0, 0],
                range: NsRange::new(0, 2),
            },
            ComputeCmd::DispatchThreads {
                threads_per_grid: MtlSize::new(4, 1, 1),
                threads_per_threadgroup: MtlSize::new(4, 1, 1),
            },
            ComputeCmd::EndEncoding,
        ];
        for cmd in cmds {
            encoder.encode(cmd).go_on();
        }
        let encoder = made.render_encoder(&pass(&target, 2));
        let encoder = encoder.expect("a render encoder");
        let barrier = RenderCmd::BarrierAfterQueueStages {
            after_queue_stages: DISPATCH,
            before_stages: FRAGMENT,
        };
        encoder.encode(barrier).go_on();
        let end = encoder.encode(RenderCmd::EndEncoding);
        assert_eq!(end, Encoded::RECORDED);
        blit(vec![
            BlitCmd::BarrierAfterQueueStages {
                after_queue_stages: DISPATCH | FRAGMENT,
                before_stages: BLIT,
            },
            BlitCmd::CopyBufferToBuffer {
                source_buffer: Some(&added),
                source_offset: 0,
                destination_buffer: Some(&copied),
                destination_offset: 0,
                size: 16,
            },
        ]);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        // SAFETY: a Shared buffer of 16 bytes, read after the command buffer completed.
        let words = unsafe { std::slice::from_raw_parts(copied.contents().as_ptr::<u32>(), 4) };
        assert_eq!(
            words, [0x2121_2122; 4],
            "the copy read the compute step's words"
        );
        let mut texels = [0u8; 64];
        target.read_pixels(&mut texels, 16);
        let red: [u8; 64] = std::array::from_fn(|i| [255, 0, 0, 255][i % 4]);
        assert_eq!(texels, red, "the pass cleared its target");
    }

    /// The function `name` of the metallib `bytes`, made on `device`.
    fn function(device: &RtObj<RtDevice>, bytes: &[u8], name: &str) -> RtObj<RtFunction> {
        let library = device.new_library(bytes);
        let library = library.expect("a metallib").expect("a library");
        let made = library.new_function(name);
        made.expect("a function of the table")
    }

    /// The vertex descriptor of `render_vdesc`'s states, buffer 0's layout of the stride `stride`: a
    /// `float2` position at byte 0 and a normalized `uchar4` colour at byte 8.
    fn positions_and_colours(stride: u64) -> VertexDesc {
        VertexDesc {
            layouts: vec![BufferLayoutDesc {
                buffer_index: 0,
                stride,
                step_function: 1,
                step_rate: 1,
            }],
            attributes: vec![
                AttributeDesc {
                    attribute_index: 0,
                    format: 29,
                    offset: 0,
                    buffer_index: 0,
                },
                AttributeDesc {
                    attribute_index: 1,
                    format: 9,
                    offset: 8,
                    buffer_index: 0,
                },
            ],
        }
    }

    /// The state of `render_vdesc` and `fragment` on `device`, into one `RGBA8Unorm` colour
    /// attachment: its vertex descriptor reads a `float2` position at byte 0 and a normalized
    /// `uchar4` colour at byte 8 of each 12 bytes of buffer 0.
    fn vdesc_state(
        device: &RtObj<RtDevice>,
        fragment: &RtObj<RtFunction>,
    ) -> RtObj<RtRenderPipeline> {
        vdesc_state_strided(device, fragment, 12)
    }

    /// [`vdesc_state`] with buffer 0's layout of the stride `stride`, Metal's raw value:
    /// `u64::MAX` is `MTLBufferLayoutStrideDynamic`, the stride its bind sets.
    fn vdesc_state_strided(
        device: &RtObj<RtDevice>,
        fragment: &RtObj<RtFunction>,
        stride: u64,
    ) -> RtObj<RtRenderPipeline> {
        vdesc_state_with(device, fragment, stride, |_| {})
    }

    /// [`vdesc_state_strided`] of the descriptor as `change` leaves it.
    fn vdesc_state_with(
        device: &RtObj<RtDevice>,
        fragment: &RtObj<RtFunction>,
        stride: u64,
        change: impl FnOnce(&mut RenderFields),
    ) -> RtObj<RtRenderPipeline> {
        let vdesc = function(device, VDESC, "render_vdesc");
        let mut desc = FullRenderPipelineDesc::new(&vdesc, Some(fragment));
        desc.fields.vertex_descriptor = Some(positions_and_colours(stride));
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        change(&mut desc.fields);
        let state = device.new_render_pipeline_state_full(&desc);
        state.expect("a render state").expect("a render state")
    }

    /// One opaque green triangle over the whole of a target, (-1, -1), (3, -1), (-1, 3), in a
    /// Shared buffer of `device` that [`vdesc_state`]'s vertex descriptor reads.
    fn triangle(device: &RtObj<RtDevice>) -> RtObj<RtBuffer> {
        shared(device, &vertices(&[[0, 255, 0, 255]]))
    }

    /// For each of `colours`, a triangle over the whole of a target, (-1, -1), (3, -1), (-1, 3),
    /// in that colour, as [`vdesc_state`]'s vertex descriptor reads them: three vertices each.
    fn vertices(colours: &[[u8; 4]]) -> Vec<u8> {
        let mut vertices = Vec::new();
        for colour in colours {
            for (x, y) in [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
                vertices.extend_from_slice(&x.to_le_bytes());
                vertices.extend_from_slice(&y.to_le_bytes());
                vertices.extend_from_slice(colour);
            }
        }
        vertices
    }

    /// A Shared buffer of `device` that holds `bytes`.
    fn shared(device: &RtObj<RtDevice>, bytes: &[u8]) -> RtObj<RtBuffer> {
        let buffer = device.new_buffer_of_length(bytes.len().to_u64(), 0);
        let buffer = buffer.expect("a buffer");
        // SAFETY: the Shared buffer's contents are mapped, `bytes` long.
        unsafe {
            let at = buffer.contents().as_ptr::<u8>();
            at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        buffer
    }

    /// `words`' little-endian bytes.
    fn words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// On the GPU the test holds: a pass that clears a new depth texture to 1 and draws over a part
    /// of the target, then a pass that loads that depth and draws behind it over the whole. The
    /// second draw covers every pixel the first left, in the tiles the first one's edges cross too,
    /// at one sample a pixel and at four. A driver that codes the first pass's depths one way and
    /// reads them another in the second loses whole tiles of it (RADV on Polaris).
    #[test]
    fn a_pass_that_loads_a_new_textures_depth_draws_every_tile_on_vulkan() {
        const SIDE: u64 = 256;
        // The first draw's rectangle, whose edges lie inside tiles of 8 x 8 pixels.
        const FRONT: MtlScissorRect = MtlScissorRect {
            x: 13,
            y: 21,
            width: 150,
            height: 130,
        };
        let (green, blue) = ([0, 255, 0, 255], [0, 0, 255, 255]);
        let platform = RtPlatform::new();
        let device = platform.system_default_device().expect("a Vulkan device");
        let queue = device.new_command_queue().expect("a command queue");
        let color = function(&device, COLOR, "render_color");
        let depth_state = device.new_depth_stencil_state(&DepthStencilDesc {
            // `MTLCompareFunctionLess`.
            depth_compare_function: Some(1),
            depth_write_enabled: Some(true),
            ..DepthStencilDesc::default()
        });
        let depth_state = depth_state.expect("a depth state");
        let vertices = shared(&device, &vertices(&[green, blue]));
        for samples in [1, 4] {
            let state = vdesc_state_with(&device, &color, 12, |desc| {
                // `MTLPixelFormatDepth32Float`.
                desc.depth_pixel_format = 252;
                desc.raster_sample_count = samples;
            });
            let texture = |pixel_format, samples| {
                let desc = platform.texture_descriptor(&TextureDesc {
                    pixel_format,
                    width: SIDE,
                    height: SIDE,
                    // `ShaderRead` and `RenderTarget`.
                    usage: 5,
                    // `MTLTextureType2DMultisample`, or `2D`.
                    texture_type: if samples > 1 { 4 } else { 2 },
                    sample_count: samples,
                    resource_options: (pixel_format == 252 || samples > 1).then_some(2 << 4),
                    ..TextureDesc::default()
                });
                device.new_texture(&desc).expect("a target")
            };
            let (target, depth) = (texture(70, samples), texture(252, samples));
            let resolved = (samples > 1).then(|| texture(70, 1));
            // A pass of `load`, whose one draw is colour `n` at `at`, `z` deep.
            let draw = |load: u32, n: u64, at: MtlScissorRect, z: f64| {
                let color = AttachmentDesc {
                    load_action: load,
                    // Stored, and the second pass's samples resolved too.
                    store_action: if load == 1 && samples > 1 { 3 } else { 1 },
                    resolve: (resolved.as_ref().filter(|_| load == 1)).map(|texture| ResolveDesc {
                        texture,
                        level: 0,
                        slice: 0,
                        depth_plane: 0,
                    }),
                    ..AttachmentDesc::color(&target)
                };
                let pass = RenderPassDesc {
                    depth: Some(AttachmentDesc {
                        load_action: load,
                        store_action: 1,
                        ..AttachmentDesc::depth(&depth)
                    }),
                    ..RenderPassDesc::of_color(color)
                };
                let made = queue.command_buffer().expect("a command buffer");
                let done = run(
                    &made,
                    &pass,
                    vec![
                        RenderCmd::SetRenderPipelineState {
                            pipeline_state: Some(&state),
                        },
                        RenderCmd::SetDepthStencilState {
                            depth_stencil_state: Some(&depth_state),
                        },
                        RenderCmd::SetVertexBuffer {
                            buffer: Some(&vertices),
                            offset: n * 36,
                            index: 0,
                        },
                        RenderCmd::SetViewport {
                            viewport: MtlViewport {
                                origin_x: at.x as f64,
                                origin_y: at.y as f64,
                                width: at.width as f64,
                                height: at.height as f64,
                                znear: z,
                                zfar: 1.0,
                            },
                        },
                        RenderCmd::Draw(Draw {
                            primitive_type: TRIANGLE,
                            vertices: Vertices::Run { start: 0, count: 3 },
                            instances: Instances::One,
                        }),
                    ],
                );
                assert_eq!(done, CommandBufferStatus::COMPLETED);
            };
            let whole = MtlScissorRect {
                x: 0,
                y: 0,
                width: SIDE,
                height: SIDE,
            };
            // `MTLLoadActionClear`, then `Load`.
            draw(2, 0, FRONT, 0.5);
            draw(1, 1, whole, 0.75);
            let mut pixels = vec![0; (SIDE * SIDE * 4) as usize];
            let from = resolved.as_ref().unwrap_or(&target);
            from.read_pixels(&mut pixels, (SIDE * 4) as usize);
            let front = |x: u64, y: u64| {
                (FRONT.x..FRONT.x + FRONT.width).contains(&x)
                    && (FRONT.y..FRONT.y + FRONT.height).contains(&y)
            };
            let wrong = (pixels.as_chunks::<4>().0.iter().zip(0u64..))
                .filter(|&(pixel, at)| {
                    let shown = if front(at % SIDE, at / SIDE) {
                        green
                    } else {
                        blue
                    };
                    *pixel != shown
                })
                .count();
            assert_eq!(wrong, 0, "pixels of {samples} samples each");
        }
    }

    /// On the GPU the test holds: new stencil textures that a pass clears to 0 read 0, where white
    /// colour textures lay before them and other stencil textures before those, all released. An
    /// NVIDIA card (Turing, driver 620.85.02) reads such a stencil as 128, 130 and 132 where a
    /// stencil texture's memory held an opaque white texture after an earlier stencil texture, so
    /// macOS 26's icons, drawn through stencils, lost blocks of their pictures. rt keeps the
    /// memory of depth and stencil textures apart from that of the others.
    #[test]
    fn new_stencils_where_white_textures_lay_read_their_clear_on_vulkan() {
        const SIDE: u64 = 256;
        const BYTES: u64 = SIDE * SIDE;
        const TEXTURES: usize = 8;
        let platform = RtPlatform::new();
        let device = platform.system_default_device().expect("a Vulkan device");
        let queue = device.new_command_queue().expect("a command queue");
        let color = function(&device, COLOR, "render_color");
        let white = vdesc_state_with(&device, &color, 12, |desc| {
            // `MTLPixelFormatR8Unorm`.
            desc.colors[0].1.pixel_format = 10;
        });
        let triangle = shared(&device, &vertices(&[[255; 4]]));
        // `TEXTURES` new Private ones, of `ShaderRead` and `RenderTarget`, and for a colour format
        // `ShaderWrite` too.
        let textures = |pixel_format, usage| -> Vec<RtObj<RtTexture>> {
            let desc = platform.texture_descriptor(&TextureDesc {
                pixel_format,
                width: SIDE,
                height: SIDE,
                usage,
                resource_options: Some(2 << 4),
                ..TextureDesc::default()
            });
            let new = || device.new_texture(&desc).expect("a target");
            (0..TEXTURES).map(|_| new()).collect()
        };
        let cleared = |stencils: &[RtObj<RtTexture>]| {
            for stencil in stencils {
                let made = queue.command_buffer().expect("a command buffer");
                let pass = RenderPassDesc {
                    // A `Clear` load to 0.
                    stencil: Some(AttachmentDesc {
                        store_action: 1,
                        ..AttachmentDesc::stencil(stencil)
                    }),
                    ..RenderPassDesc::default()
                };
                assert_eq!(run(&made, &pass, vec![]), CommandBufferStatus::COMPLETED);
            }
        };
        // `MTLPixelFormatStencil8` is 253.
        for round in 0..4 {
            cleared(&textures(253, 5));
            for target in &textures(10, 7) {
                let made = queue.command_buffer().expect("a command buffer");
                let pass = RenderPassDesc::of_color(AttachmentDesc {
                    load_action: 2,
                    store_action: 1,
                    ..AttachmentDesc::color(target)
                });
                let draw = vec![
                    RenderCmd::SetRenderPipelineState {
                        pipeline_state: Some(&white),
                    },
                    RenderCmd::SetVertexBuffer {
                        buffer: Some(&triangle),
                        offset: 0,
                        index: 0,
                    },
                    RenderCmd::Draw(Draw {
                        primitive_type: TRIANGLE,
                        vertices: Vertices::Run { start: 0, count: 3 },
                        instances: Instances::One,
                    }),
                ];
                assert_eq!(run(&made, &pass, draw), CommandBufferStatus::COMPLETED);
            }
            let stencils = textures(253, 5);
            cleared(&stencils);
            for (nth, stencil) in stencils.iter().enumerate() {
                let read = device.new_buffer_of_length(BYTES, 0).expect("a buffer");
                let made = queue.command_buffer().expect("a command buffer");
                let blit = made.blit_encoder().expect("a blit encoder");
                let copy = BlitCmd::CopyTextureToBuffer {
                    source_texture: Some(stencil),
                    source_slice: 0,
                    source_level: 0,
                    source_origin: MtlOrigin::new(0, 0, 0),
                    source_size: MtlSize::new(SIDE, SIDE, 1),
                    destination_buffer: Some(&read),
                    destination_offset: 0,
                    destination_bytes_per_row: SIDE,
                    destination_bytes_per_image: BYTES,
                    options: None,
                };
                assert_eq!(blit.encode(copy), Encoded::RECORDED);
                assert_eq!(blit.encode(BlitCmd::EndEncoding), Encoded::RECORDED);
                assert_eq!(made.commit(), Ok(()));
                made.wait_until_completed();
                assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
                // SAFETY: a Shared buffer of `BYTES` bytes, read after the command buffer completed.
                let bytes = unsafe {
                    std::slice::from_raw_parts(read.contents().as_ptr::<u8>(), BYTES as usize)
                };
                let wrong = bytes.iter().filter(|&&byte| byte != 0).count();
                assert_eq!(wrong, 0, "bytes of stencil {nth} of round {round}");
            }
        }
    }

    /// On the GPU the test holds: a render pass cut in two and in three draws what it draws whole,
    /// byte for byte, over a colour and a depth attachment, both cleared and both loaded, each
    /// draw blended over those before it and tested against their depths, and the depth
    /// attachment's `DontCare` store kept across each cut. What was set before a cut (the pipeline
    /// state, the depth state, the scissor, the viewport and the vertex buffer at its offset)
    /// holds for the draw right after it, and the visibility result of a mode ended before a cut is
    /// the whole's. The earlier part completes with the later one uncommitted; the later one has
    /// the encoder open, keeps the pipeline state set last, and is cut and committed as any part
    /// once it ends.
    #[test]
    fn a_pass_cut_draws_as_the_whole_on_vulkan() {
        for depth_store in [0, 1] {
            check_pass_cut(1, 1, depth_store);
        }
    }

    /// As [`a_pass_cut_draws_as_the_whole_on_vulkan`], of a pass of four samples a pixel that
    /// stores them: a cut keeps each sample's colour and depth, as a resolve and a pass after it
    /// tell.
    #[test]
    fn a_pass_cut_keeps_every_sample_on_vulkan() {
        for depth_store in [0, 1] {
            check_pass_cut(4, 1, depth_store);
        }
    }

    /// A pass that resolves its colour attachment as it ends, its samples stored or not, is kept
    /// whole; cut all the same, as a measurement cuts it, it leaves the texels the pass whole
    /// leaves.
    #[test]
    fn a_pass_that_resolves_is_kept_whole_on_vulkan() {
        crate::core::testkit::CUT_RESOLVES.set(true);
        for store in [2, 3] {
            check_pass_cut(4, store, 0);
        }
        crate::core::testkit::CUT_RESOLVES.set(false);
    }

    /// On the GPU the test holds: the pass [`a_pass_cut_draws_as_the_whole_on_vulkan`] describes,
    /// of `samples` a pixel, of the colour store action `store` (into a resolve texture where it
    /// resolves) and the depth attachment's `depth_store`; where that stores, a pass after it
    /// draws against the depths it left. A texture of more than one sample is read through a pass
    /// that resolves it.
    fn check_pass_cut(samples: u64, store: u32, depth_store: u32) {
        const SIDE: u64 = 64;
        const DRAWS: usize = 60;
        let platform = RtPlatform::new();
        let device = platform.system_default_device().expect("a Vulkan device");
        let queue = device.new_command_queue().expect("a command queue");
        let color = function(&device, COLOR, "render_color");
        // Source over with the source's alpha, in 8 bits: each blend rounds, so their order shows.
        let state = vdesc_state_with(&device, &color, 12, |desc| {
            desc.colors[0].1 = ColorAttachmentDesc {
                blending_enabled: true,
                source_rgb_blend_factor: 4,
                destination_rgb_blend_factor: 5,
                destination_alpha_blend_factor: 5,
                ..desc.colors[0].1
            };
            desc.depth_pixel_format = 252;
            desc.raster_sample_count = samples;
        });
        let depth_state = device.new_depth_stencil_state(&DepthStencilDesc {
            depth_compare_function: Some(1),
            depth_write_enabled: Some(true),
            ..DepthStencilDesc::default()
        });
        let depth_state = depth_state.expect("a depth state");
        let texture = |pixel_format, samples| {
            let desc = platform.texture_descriptor(&TextureDesc {
                pixel_format,
                width: SIDE,
                height: SIDE,
                usage: 5,
                // `MTLTextureType2DMultisample`, or `2D`.
                texture_type: if samples > 1 { 4 } else { 2 },
                sample_count: samples,
                // The depth attachment `Private`, as every device makes one, and as every one of
                // more than one sample is.
                resource_options: (pixel_format == 252 || samples > 1).then_some(2 << 4),
                ..TextureDesc::default()
            });
            let made = device.new_texture(&desc);
            made.expect("a target")
        };
        let colours: Vec<[u8; 4]> = (0..DRAWS)
            .map(|n| {
                [
                    (n * 41) as u8,
                    (n * 97) as u8,
                    (n * 13) as u8,
                    (60 + n * 2) as u8,
                ]
            })
            .collect();
        let vertices = shared(&device, &vertices(&colours));
        let zero = [0; 8];
        // The pixels and the visibility result of a pass of `load`, cut before each draw of
        // `cuts`, over the attachments a first pass drew into.
        let draw = |load: u32, cuts: &[usize]| {
            let (target, depth) = (texture(70, samples), texture(252, samples));
            let resolved = texture(70, 1);
            let results = shared(&device, &zero);
            let render = |load: u32,
                          (store, depth_store): (u32, u32),
                          cuts: &[usize],
                          draws: std::ops::Range<usize>| {
                let whole = pass(&target, load);
                let color = whole
                    .colors
                    .into_iter()
                    .next()
                    .flatten()
                    .map(|a| AttachmentDesc {
                        store_action: store,
                        resolve: (store != 1).then_some(ResolveDesc {
                            texture: &resolved,
                            level: 0,
                            slice: 0,
                            depth_plane: 0,
                        }),
                        ..a
                    });
                let pass = RenderPassDesc {
                    depth: Some(AttachmentDesc {
                        load_action: load,
                        store_action: depth_store,
                        ..AttachmentDesc::depth(&depth)
                    }),
                    visibility_result_buffer: Some(&results),
                    ..RenderPassDesc::of_color(color.expect("the pass's one colour"))
                };
                let mut cb = queue.command_buffer().expect("a command buffer");
                let encoder = cb.render_encoder(&pass).expect("an encoder");
                let encode = |cmd| assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
                encode(RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&state),
                });
                encode(RenderCmd::SetDepthStencilState {
                    depth_stencil_state: Some(&depth_state),
                });
                encode(RenderCmd::SetVertexBuffer {
                    buffer: Some(&vertices),
                    offset: 0,
                    index: 0,
                });
                encode(RenderCmd::SetScissorRect {
                    rect: MtlScissorRect {
                        x: 3,
                        y: 5,
                        width: SIDE - 9,
                        height: SIDE - 7,
                    },
                });
                encode(RenderCmd::SetVisibilityResultMode { mode: 2, offset: 0 });
                for n in draws.clone() {
                    if n == draws.start + 5 {
                        assert_eq!(cb.pass_kept_whole(&encoder), Some(PassWhole::Visibility));
                        encode(RenderCmd::SetVisibilityResultMode { mode: 0, offset: 0 });
                    }
                    // Each draw a small rectangle of its own, over some of those before it, in
                    // front of some and behind others: so a pixel shows draws of many places of
                    // the pass, and what a cut lost would show.
                    let depth = 0.05 + (n * 41 % 60) as f64 * 0.015;
                    encode(RenderCmd::SetViewport {
                        viewport: MtlViewport {
                            origin_x: (n * 13 % 41) as f64,
                            origin_y: (n * 23 % 43) as f64,
                            width: 22.0 - (n % 5) as f64,
                            height: 20.0 - (n % 3) as f64,
                            znear: depth,
                            zfar: 1.0,
                        },
                    });
                    encode(RenderCmd::SetBufferOffset {
                        stage: RenderStage::Vertex,
                        offset: n as u64 * 36,
                        index: 0,
                    });
                    if cuts.contains(&n) {
                        if store != 1 {
                            crate::core::testkit::CUT_RESOLVES.set(false);
                            let whole = Some(PassWhole::Resolves);
                            assert_eq!(cb.pass_kept_whole(&encoder), whole);
                            crate::core::testkit::CUT_RESOLVES.set(true);
                        }
                        assert_eq!(cb.pass_kept_whole(&encoder), None);
                        let next = cb.split_pass(&encoder).unwrap().expect("a cut");
                        cb.wait_until_completed();
                        assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
                        // The encoder is the later one's alone.
                        assert_eq!(cb.pass_kept_whole(&encoder), Some(PassWhole::CommandBuffer));
                        // Nor is the later one committed as a part with the pass open.
                        assert!(next.commit_part().is_err());
                        let of = encoder.open.lock();
                        of.borrow().kept.keep(state.id(), || {
                            panic!("the later part does not keep the pipeline state set")
                        });
                        drop(of);
                        cb = next;
                    }
                    encode(RenderCmd::Draw(Draw {
                        primitive_type: TRIANGLE,
                        vertices: Vertices::Run { start: 0, count: 3 },
                        instances: Instances::One,
                    }));
                }
                encode(RenderCmd::EndEncoding);
                assert_eq!(cb.commit(), Ok(()));
                cb.wait_until_completed();
                assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
            };
            let read = |from: &RtObj<RtTexture>| {
                let mut pixels = vec![0; (SIDE * SIDE * 4) as usize];
                from.read_pixels(&mut pixels, (SIDE * 4) as usize);
                pixels
            };
            // Cleared and stored, then the pass under test.
            render(2, (1, 1), &[], 0..10);
            render(load, (store, depth_store), cuts, 10..DRAWS);
            // SAFETY: the Shared buffer is mapped for eight bytes and the GPU has finished.
            let counted = unsafe { results.contents().as_ptr::<[u8; 8]>().read() };
            let mut pixels = Vec::new();
            if store != 1 {
                pixels.extend(read(&resolved));
            }
            if depth_store == 1 {
                render(1, (1, 0), &[], 0..10);
            }
            if samples > 1 && store != 2 {
                render(1, (2, 0), &[], 0..0);
                pixels.extend(read(&resolved));
            }
            if samples == 1 {
                pixels = read(&target);
            }
            (pixels, u64::from_le_bytes(counted))
        };
        for load in [1, 2] {
            let whole = draw(load, &[]);
            assert_ne!(whole.1, 0, "the counted draws draw");
            for cuts in [&[30][..], &[15, 31, 47], &[16, 17, 18]] {
                let cut = draw(load, cuts);
                let of = format!(
                    "{samples} samples, store {store} and {depth_store}, load {load}, {cuts:?}"
                );
                assert_eq!(cut.1, whole.1, "{of}");
                assert_eq!(cut.0.len(), whole.0.len());
                let differ = (cut.0.iter().zip(&whole.0)).filter(|(a, b)| a != b).count();
                assert_eq!(differ, 0, "bytes, {of}");
            }
        }
    }

    /// Each draw, including the draw after a refused bind, uses the binding it would see
    /// alone. The visibility result counts the draws even when a later one covers their pixels.
    #[test]
    fn draw_batches_match_individual_commands_on_vulkan() -> Result<(), &'static str> {
        check_draw_batch(DrawBatchCase::Existing)
    }

    /// A bind of no buffer between two binds of one: the draw after it is refused, counted once
    /// as rt's own refusal, and the next bind and draw go on, as the commands one at a time do.
    #[test]
    fn draw_batches_clear_and_rebind_a_vertex_buffer_on_vulkan() -> Result<(), &'static str> {
        check_draw_batch(DrawBatchCase::Unbind)
    }

    /// Lines draw at the width the encoder's `setLineWidth:` set, from the next draw on: 3 rows of
    /// pixels for a horizontal line of width 3 where the device has `wideLines`, and 1 where it has
    /// not; 1 at the widths 1, 0.5 and 0, and in the next encoder, which starts at 1. Filled
    /// triangles among them draw as at any width. No width is refused, and a batch's draws are the
    /// draws one at a time.
    #[test]
    fn lines_draw_at_the_encoder_s_width_on_vulkan() -> Result<(), &'static str> {
        const SIDE: usize = 16;
        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let green = [0, 255, 0, 255];
        // A triangle left of the target, which draws nothing, and a line across it along the
        // middle of its row 7.
        let mut bytes = Vec::new();
        for (x, y) in [
            (-9.0f32, 0.0f32),
            (-8.0, 0.0),
            (-9.0, 1.0),
            (-1.0, 0.0625),
            (1.0, 0.0625),
        ] {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
            bytes.extend_from_slice(&green);
        }
        let buffer = shared(&device, &bytes);
        let draw = |primitive_type, start, count| VertexDraw {
            buffer: Some(&buffer),
            offset: 0,
            index: 0,
            primitive_type,
            vertices: Vertices::Run { start, count },
        };
        // `MTLPrimitiveTypeLine`, between two of triangles.
        let draws = [draw(TRIANGLE, 0, 3), draw(1, 3, 2), draw(TRIANGLE, 0, 3)];
        let codes = [
            RtRefusal::Refused.code(),
            RtRefusal::Ours.code(),
            RtRefusal::Gap.code(),
            Unbuilt::RenderCommand.code(),
        ];
        let before = codes.map(counted);
        // The rows whose middle pixel the line covers, after `widths` set in their order, drawn in
        // the encoder they were set in or, where `next`, in the one after it.
        let rows = |widths: &[f32], next: bool, batch: bool| {
            let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                width: SIDE.to_u64(),
                height: SIDE.to_u64(),
                usage: 5,
                ..TextureDesc::default()
            }));
            let target = target.ok_or("no render target")?;
            let cb = queue.command_buffer().ok_or("no command buffer")?;
            for (load, last) in [(2, !next), (1, true)] {
                let encoder = cb.render_encoder(&pass(&target, load));
                let encoder = encoder.ok_or("no render encoder")?;
                let encode = |cmd| assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
                encode(RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&state),
                });
                if load == 2 {
                    for &line_width in widths {
                        encode(RenderCmd::SetLineWidth { line_width });
                    }
                }
                if last {
                    let run = draws.map(RunCmd::VertexDraw);
                    let answer = match batch {
                        true => encoder.encode_run(&run),
                        false => encode_each(&encoder, &run),
                    };
                    assert_eq!(answer, Encoded::RECORDED);
                }
                encode(RenderCmd::EndEncoding);
                if last {
                    break;
                }
            }
            assert_eq!(cb.commit(), Ok(()));
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
            let mut pixels = vec![0; SIDE * SIDE * 4];
            target.read_pixels(&mut pixels, SIDE * 4);
            let covered = |row: &usize| pixels[(row * SIDE + SIDE / 2) * 4..][..4] == green;
            Ok::<_, &'static str>((0..SIDE).filter(covered).collect::<Vec<_>>())
        };
        let raw = device.rt().raw();
        // SAFETY: the handle is the instance's, which outlives the device.
        let features = unsafe { (raw.instance).get_physical_device_features(raw.physical_device) };
        let wide = match features.wide_lines == ash::vk::TRUE {
            true => vec![6, 7, 8],
            false => vec![7],
        };
        for (widths, next, covered) in [
            (&[][..], false, vec![7]),
            (&[3.0], false, wide.clone()),
            (&[3.0, 1.0], false, vec![7]),
            (&[1.0, 3.0], false, wide),
            (&[0.5], false, vec![7]),
            (&[0.0], false, vec![7]),
            (&[3.0], true, vec![7]),
        ] {
            for batch in [false, true] {
                let drawn = rows(widths, next, batch)?;
                assert_eq!(
                    drawn, covered,
                    "{widths:?}, the next encoder {next}, batch {batch}"
                );
            }
        }
        assert_eq!(codes.map(counted), before);
        Ok(())
    }

    /// Each draw's bound buffer is named for the command buffers in flight, once a bind, as the
    /// commands one at a time name them.
    #[test]
    fn draw_batches_record_bound_buffer_names_on_vulkan() -> Result<(), &'static str> {
        check_draw_batch(DrawBatchCase::Names)
    }

    /// Indexed draws among draws of primitives, one of an index type Metal has none of among them:
    /// each reads the indices it names, the refused one is counted once as Metal's refusal, and the
    /// draws after it go on, as the commands one at a time do.
    #[test]
    fn draw_batches_draw_indexed_primitives_on_vulkan() -> Result<(), &'static str> {
        check_draw_batch(DrawBatchCase::Indexed)
    }

    /// What [`check_draw_batch`] checks of a batch against the same draws one at a time.
    #[derive(PartialEq, Eq)]
    enum DrawBatchCase {
        /// Draws over the buffers bound before, refused binds and draws among them, with and
        /// without a pipeline state, in an encoder open and ended.
        Existing,
        /// A bind of no buffer between two of one.
        Unbind,
        /// The names of the buffers the draws bind.
        Names,
        /// Indexed draws and a draw of primitives, one of a bad index type among them.
        Indexed,
    }

    /// On the GPU the test holds: `case`'s draws into a 4x4 target, encoded as a batch and one
    /// at a time, leave the same pixels, visibility result, refusal counts and bound buffers'
    /// names, which are the ones `case` expects.
    fn check_draw_batch(case: DrawBatchCase) -> Result<(), &'static str> {
        use crate::core::platform::command::WorkNames;
        use crate::rt_platform::fault::{Ids, Operands, name_buffer};
        use std::sync::Arc;

        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let (red, green, cyan, blue) = (
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 255, 255, 255],
            [0, 0, 255, 255],
        );
        let a = shared(&device, &vertices(&[green, cyan]));
        let b = shared(&device, &vertices(&[blue]));
        name_buffer(&a, 7);
        let results = shared(&device, &[0; 8]);
        let Some(target) = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        })) else {
            return Err("no render target");
        };
        let pass = RenderPassDesc {
            visibility_result_buffer: Some(&results),
            ..pass(&target, 2)
        };
        let draw_a = VertexDraw {
            buffer: Some(&a),
            offset: 0,
            index: 0,
            primitive_type: TRIANGLE,
            vertices: Vertices::Run { start: 0, count: 3 },
        };
        let next_a = VertexDraw {
            offset: 36,
            ..draw_a
        };
        let draw_b = VertexDraw {
            buffer: Some(&b),
            ..draw_a
        };
        // Indices 0 to 5: the first three name `a`'s first triangle, the rest its second.
        let indices: Vec<u8> = (0u16..6).flat_map(u16::to_le_bytes).collect();
        let indices = shared(&device, &indices);
        let indexed = |index_type, offset| VertexDraw {
            vertices: Vertices::Indexed {
                count: 3,
                index_type,
                buffer: &indices,
                offset,
            },
            ..draw_a
        };
        let bad_bind = VertexDraw {
            index: 31,
            ..draw_b
        };
        let bad_draw = VertexDraw {
            primitive_type: u64::MAX,
            ..draw_b
        };
        let codes = [RtRefusal::Refused, RtRefusal::Ours, RtRefusal::Gap].map(RtRefusal::code);
        let render = |draws: &[VertexDraw<'_, RtPlatform>],
                      batch,
                      operands: bool,
                      no_pipeline: bool,
                      ended| {
            let Some(cb) = queue.command_buffer() else {
                return Err("no command buffer");
            };
            if !operands {
                cb.names_work(&Arc::new(WorkNames::new(1)));
            }
            let Some(encoder) = cb.render_encoder(&pass) else {
                return Err("no render encoder");
            };
            if !no_pipeline {
                assert_eq!(
                    encoder.encode(RenderCmd::SetRenderPipelineState {
                        pipeline_state: Some(&state),
                    },),
                    Encoded::RECORDED
                );
            }
            assert_eq!(
                encoder.encode(RenderCmd::SetVisibilityResultMode { mode: 2, offset: 0 }),
                Encoded::RECORDED
            );
            if ended {
                assert_eq!(encoder.encode(RenderCmd::EndEncoding), Encoded::RECORDED);
            }
            let before = codes.map(counted);
            let run: Vec<_> = draws.iter().copied().map(RunCmd::VertexDraw).collect();
            let answer = if batch {
                encoder.encode_run(&run)
            } else {
                encode_each(&encoder, &run)
            };
            let refused = std::array::from_fn(|i| counted(codes[i]) - before[i]);
            let names = encoder.open.lock().borrow_mut().naming.names().cloned();
            if let Some(names) = &names {
                assert_eq!(names.operands, operands.then(Operands::default));
            }
            if !ended {
                assert_eq!(encoder.encode(RenderCmd::EndEncoding), Encoded::RECORDED);
            }
            assert_eq!(cb.commit(), Ok(()));
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
            let mut pixels = [0; 64];
            target.read_pixels(&mut pixels, 16);
            // SAFETY: the Shared result buffer is mapped for eight bytes and the GPU has finished.
            let samples =
                u64::from_le_bytes(unsafe { results.contents().as_ptr::<[u8; 8]>().read() });
            Ok((
                pixels,
                samples,
                refused,
                names.map(|names| names.bound_buffers),
                answer,
            ))
        };

        if case != DrawBatchCase::Existing {
            let (draws, colour, samples, refused) = match case {
                DrawBatchCase::Unbind => (
                    vec![
                        draw_a,
                        VertexDraw {
                            buffer: None,
                            ..draw_a
                        },
                        next_a,
                    ],
                    cyan,
                    32,
                    [0, 1, 0],
                ),
                DrawBatchCase::Names => (vec![draw_a, next_a, draw_b, draw_b], blue, 64, [0, 0, 0]),
                DrawBatchCase::Indexed => (
                    vec![draw_a, indexed(0, 0), indexed(9, 0), indexed(0, 6)],
                    cyan,
                    48,
                    [1, 0, 0],
                ),
                DrawBatchCase::Existing => unreachable!("handled by the cases below"),
            };
            let batch = render(&draws, true, true, false, false)?;
            assert_eq!(batch, render(&draws, false, true, false, false)?);
            let mut bound = Ids::default();
            bound.add(7);
            if case == DrawBatchCase::Names {
                bound.add(0);
                bound.add(0);
            }
            // The run answers refused where rt refused a bind or a draw of it.
            let answer = match refused {
                [0, 0, 0] => Encoded::RECORDED,
                _ => Encoded::REFUSED,
            };
            assert_eq!(
                batch,
                (
                    std::array::from_fn(|i| colour[i % 4]),
                    samples,
                    refused,
                    Some(bound),
                    answer
                )
            );
            return Ok(());
        }

        for (draws, operands, no_pipeline, ended, colour, samples, refusals) in [
            (&[][..], false, false, false, red, 0, 0),
            (&[draw_a, next_a][..], false, false, false, cyan, 32, 0),
            (
                &[draw_a, next_a, draw_b][..],
                false,
                false,
                false,
                blue,
                48,
                0,
            ),
            (
                &[draw_a, next_a, draw_b][..],
                true,
                false,
                false,
                blue,
                48,
                0,
            ),
            (&[draw_a, bad_bind][..], false, false, false, green, 32, 1),
            (
                &[draw_a, bad_bind, next_a][..],
                false,
                false,
                false,
                cyan,
                48,
                1,
            ),
            (
                &[draw_a, bad_draw, bad_bind][..],
                false,
                false,
                false,
                blue,
                32,
                2,
            ),
            (&[draw_a, draw_b][..], false, true, false, red, 0, 2),
            (&[draw_a, draw_b][..], false, false, true, red, 0, 4),
            (&[][..], false, false, true, red, 0, 0),
        ] {
            let batch = render(draws, true, operands, no_pipeline, ended)?;
            assert_eq!(batch, render(draws, false, operands, no_pipeline, ended)?);
            // The run answers refused where rt refused a bind or a draw of it.
            let answer = match refusals {
                0 => Encoded::RECORDED,
                _ => Encoded::REFUSED,
            };
            assert_eq!(
                (batch.0, batch.1, batch.2[0], batch.4),
                (
                    std::array::from_fn(|i| colour[i % 4]),
                    samples,
                    refusals,
                    answer
                )
            );
        }
        Ok(())
    }

    /// On the GPU the test holds: a run of every command it takes ([`RunCmd`]) leaves the
    /// pixels, the refusals, each with its command and its reason, in their order, the names and
    /// the answer its commands leave one at a time: green left of the middle of the target, where
    /// an indexed draw goes, and cyan right of it, where one from a base vertex does. So it does
    /// with a command the platform refuses in its middle, each kind of bind past its last slot and
    /// a draw of no primitive type, alone and with one after each of its commands.
    #[test]
    fn a_run_of_every_command_matches_the_commands_alone_on_vulkan() -> Result<(), &'static str> {
        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let (green, cyan) = ([0, 255, 0, 255], [0, 255, 255, 255]);
        let buffer = shared(&device, &vertices(&[green, cyan]));
        let indices: Vec<u8> = (0u16..3).flat_map(u16::to_le_bytes).collect();
        let indices = shared(&device, &indices);
        let sampler = device.new_sampler_state(&SamplerDesc::default());
        let sampler = sampler.ok_or("no sampler")?;
        let texture = |usage| {
            let desc = platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage,
                ..TextureDesc::default()
            });
            device.new_texture(&desc).ok_or("no texture")
        };
        let (target, sampled) = (texture(5)?, texture(1)?);
        let pass = pass(&target, 2);
        let rect = |x| {
            RunCmd::ScissorRect(MtlScissorRect {
                x,
                y: 0,
                width: 2,
                height: 4,
            })
        };
        let indexed = Vertices::Indexed {
            count: 3,
            index_type: 0,
            buffer: &indices,
            offset: 0,
        };
        let run = [
            RunCmd::Pipeline(&state),
            RunCmd::Viewport(MtlViewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: 4.0,
                height: 4.0,
                znear: 0.0,
                zfar: 1.0,
            }),
            rect(0),
            RunCmd::FragmentBuffer {
                buffer: Some(&buffer),
                offset: 0,
                index: 0,
            },
            RunCmd::FragmentBufferOffset {
                offset: 16,
                index: 0,
            },
            RunCmd::FragmentTexture {
                texture: Some(&sampled),
                index: 0,
            },
            RunCmd::FragmentSampler {
                sampler: Some(&sampler),
                index: 0,
            },
            RunCmd::VertexBuffer {
                buffer: Some(&buffer),
                offset: 36,
                index: 0,
            },
            RunCmd::VertexBufferOffset {
                offset: 0,
                index: 0,
            },
            RunCmd::Draw(Draw {
                primitive_type: TRIANGLE,
                vertices: indexed,
                instances: Instances::Count(2),
            }),
            rect(2),
            RunCmd::Draw(Draw {
                primitive_type: TRIANGLE,
                vertices: Vertices::Run { start: 0, count: 3 },
                instances: Instances::One,
            }),
            RunCmd::Draw(Draw {
                primitive_type: TRIANGLE,
                vertices: indexed,
                instances: Instances::Based {
                    count: 1,
                    base_vertex: 3,
                    base_instance: 0,
                },
            }),
        ];
        // What `run` leaves, taken at once or a command at a time.
        let whole = |run: &[RunCmd<'_, RtPlatform>], at_once| {
            let cb = queue.command_buffer();
            let cb = cb.ok_or("no command buffer")?;
            let encoder = cb.render_encoder(&pass);
            let encoder = encoder.ok_or("no render encoder")?;
            let before = refusals();
            REPORTED.take();
            let answer = match at_once {
                true => encoder.at_once(run).ok_or("not taken at once")?,
                false => encode_each(&encoder, run),
            };
            let (refused, reported) = (refusals() - before, REPORTED.take());
            let names = encoder.open.lock().borrow_mut().naming.names().cloned();
            let names = names.map(|n| (n.bound_buffers, n.operands));
            assert_eq!(encoder.encode(RenderCmd::EndEncoding), Encoded::RECORDED);
            assert_eq!(cb.commit(), Ok(()));
            cb.wait_until_completed();
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
            let mut pixels = [0; 64];
            target.read_pixels(&mut pixels, 16);
            Ok::<_, &'static str>((answer, refused, names, pixels, reported))
        };
        let three = Vertices::Run { start: 0, count: 3 };
        let bad = [
            RunCmd::VertexBuffer {
                buffer: Some(&buffer),
                offset: 0,
                index: 99,
            },
            RunCmd::VertexBuffer {
                buffer: Some(&buffer),
                offset: 0,
                index: u64::MAX,
            },
            RunCmd::VertexBufferOffset {
                offset: 0,
                index: 99,
            },
            RunCmd::FragmentBuffer {
                buffer: Some(&buffer),
                offset: 0,
                index: 99,
            },
            RunCmd::FragmentBufferOffset {
                offset: 0,
                index: 99,
            },
            RunCmd::FragmentTexture {
                texture: Some(&sampled),
                index: 999,
            },
            RunCmd::FragmentSampler {
                sampler: Some(&sampler),
                index: 99,
            },
            RunCmd::VertexDraw(VertexDraw {
                buffer: Some(&buffer),
                offset: 0,
                index: 99,
                primitive_type: u64::MAX,
                vertices: three,
            }),
            RunCmd::Draw(Draw {
                primitive_type: u64::MAX,
                vertices: three,
                instances: Instances::One,
            }),
        ];
        // `run` alone; with each of `bad` in its middle, after its state is set; and with one of
        // them after each of its commands.
        let mut runs = vec![(run.to_vec(), Vec::new())];
        for one in bad {
            let mut with = run.to_vec();
            with.insert(run.len() / 2, one);
            runs.push((with, vec![one]));
        }
        let among: Vec<_> = bad.iter().copied().cycle().take(run.len()).collect();
        let each = run.iter().zip(&among).flat_map(|(&good, &bad)| [good, bad]);
        runs.push((each.collect(), among));
        for (run, bad) in runs {
            let together = whole(&run, true)?;
            assert_eq!(together, whole(&run, false)?);
            let stopped: Vec<_> = (bad.iter())
                .flat_map(|one| one.first().into_iter().chain([one.command()]))
                .map(|cmd| cmd.selector())
                .collect();
            let reported: Vec<_> = together.4.iter().map(|(sel, _)| *sel).collect();
            assert_eq!(reported, stopped);
            let answer = match bad.is_empty() {
                true => Encoded::RECORDED,
                false => Encoded::REFUSED,
            };
            assert_eq!((together.0, together.1), (answer, stopped.len() as u64));
            let expected = std::array::from_fn(|i| match i / 4 % 4 {
                0 | 1 => green[i % 4],
                _ => cyan[i % 4],
            });
            assert_eq!(together.3, expected);
        }
        Ok(())
    }

    /// On the GPU the test holds: a batch whose vertex buffer lies over a copy of host pages
    /// (`super::super::copied`) is taken as a batch, not one at a time, and its draw reads the
    /// bytes the CPU wrote into the pages before the commit, which the commit copied in.
    #[test]
    fn draw_batches_sync_a_copied_vertex_buffer_on_vulkan() -> Result<(), &'static str> {
        use crate::core::host::HostPtr;
        use crate::core::num::ToUsize as _;
        use crate::core::platform::HostRange;
        use std::alloc::{Layout, alloc_zeroed, dealloc};

        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let page = device.facts().page_size;
        let layout =
            Layout::from_size_align(page.to_usize(), page.to_usize()).map_err(|_| "page layout")?;
        // SAFETY: the page layout has nonzero size.
        let memory = HostPtr::from_ptr(unsafe { alloc_zeroed(layout) });
        if memory == HostPtr::from_ptr(std::ptr::null_mut::<u8>()) {
            return Err("page allocation");
        }
        // SAFETY: the page lives until the buffer's deallocator runs.
        let bytes = unsafe { HostRange::new(memory, page) };
        let buffer = device
            .new_buffer_over_host_memory(
                bytes,
                super::super::buffer::READ_ONLY,
                // SAFETY: this frees the page once the copy and its users let it go.
                Some(Box::new(move || unsafe {
                    dealloc(memory.as_ptr(), layout)
                })),
            )
            .ok_or("no copied buffer")?;
        assert!(buffer.copied().is_some());
        assert!(super::super::copied::any());
        let green = [0, 255, 0, 255];
        let data = vertices(&[green]);
        // SAFETY: the vertices fit in the mapped page, and the copy was already initialized.
        unsafe {
            memory
                .as_ptr::<u8>()
                .copy_from_nonoverlapping(data.as_ptr(), data.len())
        };
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let target = device
            .new_texture(&platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }))
            .ok_or("no render target")?;
        let pass = pass(&target, 2);
        let commands = queue.command_buffer().ok_or("no command buffer")?;
        let encoder = commands.render_encoder(&pass).ok_or("no render encoder")?;
        assert_eq!(
            encoder.encode(RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&state)
            }),
            Encoded::RECORDED
        );
        let run = [RunCmd::VertexDraw(VertexDraw {
            buffer: Some(&buffer),
            offset: 0,
            index: 0,
            primitive_type: TRIANGLE,
            vertices: Vertices::Run { start: 0, count: 3 },
        })];
        assert_eq!(
            encoder.at_once(&run),
            Some(Encoded::RECORDED),
            "taken as a batch"
        );
        // Its pass is not cut: the later part's commit would sync no copy bound before the cut.
        assert_eq!(commands.pass_kept_whole(&encoder), Some(PassWhole::Copies));
        assert!(matches!(commands.split_pass(&encoder), Ok(None)));
        assert_eq!(encoder.encode(RenderCmd::EndEncoding), Encoded::RECORDED);
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), CommandBufferStatus::COMPLETED);
        let mut pixels = [0; 64];
        target.read_pixels(&mut pixels, 16);
        assert_eq!(pixels, std::array::from_fn(|i| green[i % 4]));
        Ok(())
    }

    /// One copied block holds vertex data and a fragment result. Rebind the fragment slot
    /// from the first buffer to the second, then change pipelines without rebinding. Only
    /// the second buffer is scanned on completion, and the write reaches the host.
    #[test]
    fn only_a_draw_s_writable_slots_merge_back_on_vulkan() -> Result<(), &'static str> {
        use super::super::copied::{self, BYTES_CODES, CHUNK};
        use std::ptr::NonNull;

        const WRITE: &[u8] = include_bytes!("../../../../tests/shaders/mutdec_fwrite.metallib");
        const RESULT: usize = 16 * CHUNK;
        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let mut pages = vec![0u8; RESULT + CHUNK];
        let len = pages.len().to_u64();
        let home = NonNull::new(pages.as_mut_ptr()).expect("nonempty pages");
        // SAFETY: the vector keeps its allocation, mapped and writable until the copy goes.
        let block = unsafe {
            copied::import(
                device.rt(),
                (home, len),
                (copied::Kind::Merges, None),
                Box::new(move || drop(pages)),
            )
        }
        .map_err(|_| "copy")?;
        let _fresh = copied::Fresh(block.id);
        let make = |offset: usize, length: usize| {
            let rt = device
                .rt()
                .new_buffer(block.id, offset.to_u64(), length.to_u64(), None)
                .expect("buffer in the copy");
            let copy = copied::of(block.id).expect("a copy");
            super::super::buffer::buffer_of(&device, rt, 0, Some(copy), None)
        };
        let vertex = make(0, 2 * CHUNK);
        let result = make(RESULT, CHUNK);
        let green = [0, 255, 0, 255];
        let data = vertices(&[green]);
        let sentinel = 0x1122_3344u32.to_le_bytes();
        // SAFETY: the two chunks are writable, and neither the copy nor the pages are in use.
        unsafe {
            home.as_ptr().copy_from_nonoverlapping(sentinel.as_ptr(), 4);
            home.as_ptr()
                .add(CHUNK)
                .copy_from_nonoverlapping(data.as_ptr(), data.len());
        }
        let plain = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let store = vdesc_state(&device, &function(&device, WRITE, "mutdec_fwrite"));
        assert_eq!(plain.rt().writable_buffer_masks(), (0, 0));
        assert_eq!(store.rt().writable_buffer_masks(), (0, 1));
        let target = device
            .new_texture(&platform.texture_descriptor(&TextureDesc {
                width: 1,
                height: 1,
                usage: 5,
                ..TextureDesc::default()
            }))
            .ok_or("render target")?;
        let pass = pass(&target, 2);
        let draw = || RenderCmd::primitives(TRIANGLE, 0, 3);
        let cb = queue.command_buffer().ok_or("a command buffer")?;
        let before = counted(BYTES_CODES[0]);
        let status = run(
            &cb,
            &pass,
            vec![
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&plain),
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&vertex),
                    offset: CHUNK.to_u64(),
                    index: 0,
                },
                RenderCmd::SetFragmentBuffer {
                    buffer: Some(&vertex),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::SetBuffers {
                    stage: RenderStage::Fragment,
                    buffers: &[Some(&result)],
                    offsets: &[0],
                    range: NsRange::new(0, 1),
                },
                draw(),
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&store),
                },
                draw(),
            ],
        );
        assert_eq!(status, CommandBufferStatus::COMPLETED);
        let compared = counted(BYTES_CODES[0]) - before;
        // SAFETY: the command buffer finished. Both four-byte reads lie in live buffers.
        let (preceding, flag) = unsafe {
            (
                vertex.contents().as_ptr::<[u8; 4]>().read(),
                home.as_ptr().add(RESULT).cast::<[u8; 4]>().read(),
            )
        };
        assert_eq!(
            preceding, sentinel,
            "the read includes bytes before the offset"
        );
        assert_eq!(
            flag,
            1u32.to_le_bytes(),
            "the later pipeline wrote fragment buffer 0"
        );
        assert_eq!(
            compared,
            (4 * CHUNK).to_u64(),
            "three chunks in and one back"
        );
        Ok(())
    }

    /// A run of `encoding` holds the encoder: the run's own commands go through and draw, and a
    /// command another thread sends meanwhile waits for the run to end, then goes through.
    #[test]
    fn an_encoding_run_holds_the_encoder_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let buffer = triangle(&device);
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let encoder = made.render_encoder(&pass(&target, 2));
        let encoder = encoder.expect("a render encoder");
        let sent = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let other = encoder.encoding(|| {
                let other = scope.spawn(|| {
                    let rect = MtlScissorRect {
                        x: 0,
                        y: 0,
                        width: 4,
                        height: 4,
                    };
                    let answer = encoder.encode(RenderCmd::SetScissorRect { rect });
                    sent.store(true, std::sync::atomic::Ordering::SeqCst);
                    answer
                });
                let draw = [
                    RenderCmd::SetRenderPipelineState {
                        pipeline_state: Some(&state),
                    },
                    RenderCmd::SetVertexBuffer {
                        buffer: Some(&buffer),
                        offset: 0,
                        index: 0,
                    },
                    RenderCmd::primitives(TRIANGLE, 0, 3),
                ];
                for cmd in draw {
                    assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
                assert!(!sent.load(std::sync::atomic::Ordering::SeqCst));
                other
            });
            assert_eq!(
                other.join().expect("the other thread's command"),
                Encoded::RECORDED
            );
        });
        assert!(sent.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(encoder.encode(RenderCmd::EndEncoding), Encoded::RECORDED);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        let mut texels = [0u8; 64];
        target.read_pixels(&mut texels, 16);
        assert_eq!(texels, std::array::from_fn(|i| [0, 255, 0, 255][i % 4]));
    }

    /// A state whose vertex layout's stride is set per bind (`MTLBufferLayoutStrideDynamic`)
    /// draws at the stride the bind sets, through each stride-taking bind
    /// (`setVertexBuffers:offsets:attributeStrides:withRange:`,
    /// `setVertexBufferOffset:attributeStride:atIndex:`), as a state of that stride of its own
    /// draws; after a plain bind of the slot it reads a stride of 0, as an M3 Max reads it
    /// (metal2vulkan's case `vertex-stride-plain-binds`), so each vertex is the first and the
    /// triangle covers no pixel. A state of a stride of its own draws at its own whatever the
    /// bind's, as Metal draws.
    #[test]
    fn a_stride_set_per_bind_draws_at_the_bind_s_stride_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let color = function(&device, COLOR, "render_color");
        let dynamic = vdesc_state_strided(&device, &color, u64::MAX);
        let fixed = vdesc_state(&device, &color);
        let buffer = triangle(&device);
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let bound = [Some(&buffer)];
        // Each draw in a pass cleared to red: the target's texels after it.
        let drawn = |state, binds| {
            let mut cmds: Vec<RenderCmd<'_, RtPlatform>> =
                vec![RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(state),
                }];
            cmds.extend::<Vec<_>>(binds);
            cmds.push(RenderCmd::primitives(TRIANGLE, 0, 3));
            let done = CommandBufferStatus::COMPLETED;
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);
        let strided =
            |strides: &'static [u64]| RenderCmd::<RtPlatform>::SetVertexBuffersAttributeStrides {
                buffers: &bound,
                offsets: &[0],
                strides,
                range: NsRange::new(0, 1),
            };
        let plain = || RenderCmd::<RtPlatform>::SetVertexBuffer {
            buffer: Some(&buffer),
            offset: 0,
            index: 0,
        };

        // The fixed state of a stride of 12 draws the triangle.
        assert_eq!(drawn(&fixed, vec![plain()]), every(green));
        // The dynamic state at a bind's stride of 12 draws it the same.
        assert_eq!(drawn(&dynamic, vec![strided(&[12])]), every(green));
        let offset = RenderCmd::SetVertexBufferOffsetAttributeStride {
            offset: 0,
            stride: 12,
            index: 0,
        };
        assert_eq!(drawn(&dynamic, vec![plain(), offset]), every(green));
        // A plain bind gives it a stride of 0: three equal vertices, no pixel covered.
        assert_eq!(drawn(&dynamic, vec![plain()]), every(red));
        // The fixed state fetches at its own stride whatever the bind's.
        assert_eq!(drawn(&fixed, vec![strided(&[24])]), every(green));
    }

    /// A draw in a pass in OpenGL's mode keeps z from -w to w, clipped before and after, and in any
    /// other pass z from 0 to w, whatever the pipeline's own property of the name says; on a device
    /// without the mode's depths every pass is the other kind. The viewport is the one macOS's
    /// OpenGL renderer sets under the settings that leave the mapping to the driver.
    #[test]
    fn a_pass_in_opengl_s_mode_keeps_opengl_s_depths_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let green = shared(&device, &floats(&[0.0, 1.0, 0.0, 1.0]));
        let drawn = |state: &RtObj<RtRenderPipeline>, open_gl_mode_enabled: bool, z: f32| {
            let corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
            let corners: Vec<f32> = (corners.iter())
                .flat_map(|&[x, y]| [x, y, z, 1.0])
                .collect();
            let corners = shared(&device, &floats(&corners));
            let buffer = |buffer, index| RenderCmd::SetVertexBuffer {
                buffer: Some(buffer),
                offset: 0,
                index,
            };
            let made = queue.command_buffer().expect("a command buffer");
            let pass = RenderPassDesc {
                open_gl_mode_enabled,
                ..pass(&target, 2)
            };
            let draw = vec![
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(state),
                },
                RenderCmd::SetViewport {
                    viewport: MtlViewport {
                        origin_x: 0.0,
                        origin_y: 0.0,
                        width: 4.0,
                        height: 4.0,
                        znear: 0.5,
                        zfar: 1.0,
                    },
                },
                buffer(&corners, 0),
                buffer(&green, 1),
                RenderCmd::primitives(TRIANGLE, 0, 3),
            ];
            assert_eq!(run(&made, &pass, draw), CommandBufferStatus::COMPLETED);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            assert!(texels.chunks(4).all(|t| *t == texels[..4]), "z {z}");
            texels[1] == 255
        };
        let has = device.rt().supports_open_gl_depth_mode();
        for own in [false, true] {
            let vertex = function(&device, VBUF, "render_vbuf");
            let fragment = function(&device, COLOR, "render_color");
            let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
            desc.fields.private_state = Some(PrivateRenderDesc {
                open_gl_mode_enabled: own,
                ..PrivateRenderDesc::default()
            });
            let color = ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            };
            desc.fields.colors = vec![(0, color)];
            let state = device.new_render_pipeline_state_full(&desc);
            let state = state.expect("a render state").expect("a render state");
            for (z, in_gl, in_metal) in [
                (-1.5, false, false),
                (-1.0, true, false),
                (-0.5, true, false),
                (0.0, true, true),
                (1.0, true, true),
                (1.5, false, false),
            ] {
                let want = if has { in_gl } else { in_metal };
                assert_eq!(drawn(&state, true, z), want, "OpenGL's pass, z {z}");
                assert_eq!(drawn(&state, false, z), in_metal, "Metal's pass, z {z}");
            }
        }
    }

    /// A pass in OpenGL's mode with a depth attachment draws at OpenGL's depths to its end where a
    /// walk would cut it, its viewport set once at its start, as macOS's OpenGL renderer sets it.
    /// Lost at the cut, every later draw in the nearer half of the depths was clipped away: a
    /// game's 2D layer from some draw on, in about one frame of fifty.
    #[test]
    fn a_pass_in_opengl_s_mode_keeps_its_depths_over_a_cut_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        if !device.rt().supports_open_gl_depth_mode() {
            eprintln!("skipped: the device lacks VK_EXT_depth_clip_control: no OpenGL's depths");
            return;
        }
        let queue = device.new_command_queue().expect("a command queue");
        let texture = |pixel_format, resource_options| {
            let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                pixel_format,
                width: 4,
                height: 4,
                usage: 5,
                resource_options,
                ..TextureDesc::default()
            }));
            made.expect("a target")
        };
        let (target, depth) = (texture(70, None), texture(252, Some(2 << 4)));
        let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        // The left half of the target, then the right one, both at z = -0.5.
        let half = |x: f32| {
            let corners = [[x, -1.0], [x + 1.0, -1.0], [x, 1.0]];
            let others = [[x + 1.0, -1.0], [x + 1.0, 1.0], [x, 1.0]];
            (corners.into_iter().chain(others)).flat_map(|[x, y]| [x, y, -0.5, 1.0])
        };
        let halves: Vec<f32> = half(-1.0).chain(half(0.0)).collect();
        let corners = shared(&device, &floats(&halves));
        let green = shared(&device, &floats(&[0.0, 1.0, 0.0, 1.0]));
        let vertex = function(&device, VBUF, "render_vbuf");
        let fragment = function(&device, COLOR, "render_color");
        let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
        let color = ColorAttachmentDesc {
            pixel_format: 70,
            ..ColorAttachmentDesc::default()
        };
        desc.fields.colors = vec![(0, color)];
        desc.fields.depth_pixel_format = 252;
        let state = device.new_render_pipeline_state_full(&desc);
        let state = state.expect("a render state").expect("a render state");

        let pass = RenderPassDesc {
            open_gl_mode_enabled: true,
            depth: Some(AttachmentDesc {
                load_action: 2,
                store_action: 1,
                ..AttachmentDesc::depth(&depth)
            }),
            ..pass(&target, 2)
        };
        let mut cb = queue.command_buffer().expect("a command buffer");
        let encoder = cb.render_encoder(&pass).expect("an encoder");
        let encode = |cmd| assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
        encode(RenderCmd::SetRenderPipelineState {
            pipeline_state: Some(&state),
        });
        encode(RenderCmd::SetViewport {
            viewport: MtlViewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: 4.0,
                height: 4.0,
                znear: 0.5,
                zfar: 1.0,
            },
        });
        for (index, buffer) in (0..).zip([&corners, &green]) {
            encode(RenderCmd::SetVertexBuffer {
                buffer: Some(buffer),
                offset: 0,
                index,
            });
        }
        encode(RenderCmd::primitives(TRIANGLE, 0, 6));
        cb = cb.split_pass(&encoder).unwrap().expect("a cut");
        encode(RenderCmd::primitives(TRIANGLE, 6, 6));
        encode(RenderCmd::EndEncoding);
        assert_eq!(cb.commit(), Ok(()));
        cb.wait_until_completed();
        assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
        let mut texels = [0u8; 64];
        target.read_pixels(&mut texels, 16);
        for (at, texel) in texels.chunks(4).enumerate() {
            assert_eq!(texel[1], 255, "column {}, row {}", at % 4, at / 4);
        }
    }

    /// Render encoders clear, load and store their pass's attachment, draw through a pipeline
    /// state and a vertex buffer bound to them, and write their draws' visibility results; what
    /// rt has no form of is counted as its piece, what Metal's validation stops as Metal's
    /// refusal, each such command answering that it was refused and every other that it was
    /// recorded, and the command buffer still completes.
    #[test]
    fn render_encoders_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let buffer = triangle(&device);
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let texels = || {
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);

        // A cleared pass with no draw stores its clear colour.
        assert_eq!(run(&made(), &pass(&target, 2), Vec::new()), done);
        assert_eq!(texels(), every(red));

        // A draw over the loaded target.
        let draw = vec![
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&state),
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(&buffer),
                offset: 0,
                index: 0,
            },
            RenderCmd::primitives(TRIANGLE, 0, 3),
        ];
        assert_eq!(run(&made(), &pass(&target, 1), draw), done);
        assert_eq!(texels(), every(green));

        // A loaded pass with no draw keeps what was stored.
        assert_eq!(run(&made(), &pass(&target, 1), Vec::new()), done);
        assert_eq!(texels(), every(green));

        // A pass with a visibility result buffer, its set counted nowhere, draws over its cleared
        // target with no mode enabled, and the buffer's bytes stay as they were.
        let results = device.new_buffer_of_length(16, 0);
        let results = results.expect("a buffer");
        // SAFETY: the Shared buffer's contents are mapped, 16 bytes long.
        unsafe { results.contents().as_ptr::<u8>().write_bytes(0xa5, 16) };
        let passes = counted(Unbuilt::RenderPass.code());
        let kept = RenderPassDesc {
            visibility_result_buffer: Some(&results),
            ..pass(&target, 2)
        };
        let d = kept.rt_pass().expect("rt's descriptor");
        assert!(d.visibility_result_buffer.is_some());
        let draw = vec![
            RenderCmd::SetVisibilityResultMode { mode: 0, offset: 8 },
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&state),
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(&buffer),
                offset: 0,
                index: 0,
            },
            RenderCmd::primitives(TRIANGLE, 0, 3),
        ];
        assert_eq!(run(&made(), &kept, draw), done);
        assert_eq!(counted(Unbuilt::RenderPass.code()), passes);
        assert_eq!(texels(), every(green));
        // SAFETY: as above; the command buffer has completed.
        let bytes = unsafe { std::slice::from_raw_parts(results.contents().as_ptr::<u8>(), 16) };
        assert_eq!(bytes, [0xa5; 16]);

        // `Counting` at offset 0 and `Boolean` at offset 8, each over a draw of the whole target,
        // 16 samples: the pass writes 16 at 0 and a value other than 0 at 8.
        let result = |at: usize| {
            // SAFETY: as above; the command buffer has completed.
            let bytes =
                unsafe { std::slice::from_raw_parts(results.contents().as_ptr::<u8>(), 16) };
            u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
        };
        let triangle_draw = || RenderCmd::primitives(TRIANGLE, 0, 3);
        let draws = || {
            vec![
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&state),
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&buffer),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::SetVisibilityResultMode { mode: 2, offset: 0 },
                triangle_draw(),
                RenderCmd::SetVisibilityResultMode { mode: 1, offset: 8 },
                triangle_draw(),
            ]
        };
        assert_eq!(run(&made(), &kept, draws()), done);
        assert_eq!(texels(), every(green));
        assert_eq!(result(0), 16);
        assert_ne!(result(8), 0);

        // A pass of `Accumulate` adds the `Counting` result into the low 32 bits of the word at
        // its offset, its high 32 bits kept, and ORs the `Boolean` one into its word, with no gap
        // counted; the draws draw.
        let held = [0x7_0000_0005_u64, 1 << 63];
        // SAFETY: as above; no command buffer is in flight, and the buffer holds 16 bytes.
        unsafe { (results.contents().as_ptr::<u64>()).copy_from_nonoverlapping(held.as_ptr(), 2) };
        let accumulated = RenderPassDesc {
            visibility_result_buffer: Some(&results),
            visibility_result_type: 1,
            ..pass(&target, 2)
        };
        let gaps = counted(RtRefusal::Gap.code());
        assert_eq!(run(&made(), &accumulated, draws()), done);
        assert_eq!(counted(RtRefusal::Gap.code()), gaps);
        assert_eq!(texels(), every(green));
        assert_eq!(result(0), 0x7_0000_0005 + 16);
        assert_eq!(result(8) >> 63, 1, "the Boolean word's bit 63 kept");
        assert_ne!(result(8), 1 << 63, "the Boolean result ORed in");

        // A visibility result type Metal has none of: Metal's refusal at the encoder's creation,
        // nil, counted.
        let unknown = RenderPassDesc {
            visibility_result_type: 2,
            ..pass(&target, 2)
        };
        let before = counted(metal);
        assert!(made().render_encoder(&unknown).is_none());
        assert_eq!(counted(metal), before + 1);

        // Passes Metal refuses: an unknown load action, and a pass of no attachment at its
        // default size and sample count of 0. Nil, counted.
        let before = counted(metal);
        assert!(made().render_encoder(&pass(&target, 7)).is_none());
        let empty = RenderPassDesc::default();
        assert!(made().render_encoder(&empty).is_none());
        assert_eq!(counted(metal), before + 2);

        // A pass of no attachment with a size and a sample count runs, and leaves the target as
        // it was.
        let sized = RenderPassDesc {
            render_target_width: 4,
            render_target_height: 4,
            default_raster_sample_count: 1,
            ..RenderPassDesc::default()
        };
        assert_eq!(run(&made(), &sized, Vec::new()), done);
        assert_eq!(counted(metal), before + 2);
        assert_eq!(texels(), every(green));

        // What rt has no form of, what Metal's validation stops, and what records nothing; the
        // draws stopped draw nothing over the cleared target.
        let unbuilt = Unbuilt::RenderCommand.code();
        let (before, unbuilt_before) = (counted(metal), counted(unbuilt));
        let gap = RtRefusal::Gap.code();
        let gap_before = counted(gap);
        let commands = made();
        let encoder = commands.render_encoder(&pass(&target, 2));
        let encoder = encoder.expect("a render encoder");
        let indexed = |index_type, base_vertex| {
            RenderCmd::Draw(Draw {
                primitive_type: TRIANGLE,
                vertices: Vertices::Indexed {
                    count: 3,
                    index_type,
                    buffer: &buffer,
                    offset: 0,
                },
                instances: Instances::Based {
                    count: 1,
                    base_vertex,
                    base_instance: 0,
                },
            })
        };
        let cmds = [
            RenderCmd::primitives(TRIANGLE, 0, 3),
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&state),
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(&buffer),
                offset: 0,
                index: 0,
            },
            RenderCmd::primitives(9, 0, 3),
            RenderCmd::Draw(Draw {
                primitive_type: TRIANGLE,
                vertices: Vertices::Run { start: 0, count: 3 },
                instances: Instances::Count(1 << 32),
            }),
            // An index type Metal has none of, and a base vertex past 32 bits.
            indexed(2, 0),
            indexed(0, 1 << 31),
            RenderCmd::SetCullMode { cull_mode: 7 },
            RenderCmd::SetBuffers {
                stage: RenderStage::Vertex,
                buffers: &[Some(&buffer)],
                offsets: &[],
                range: NsRange::new(0, 1),
            },
            // In a pass without a visibility result buffer: Metal's refusal.
            RenderCmd::SetVisibilityResultMode { mode: 1, offset: 0 },
            RenderCmd::SetLineWidth { line_width: 2.0 },
            RenderCmd::SetVisibilityResultMode { mode: 0, offset: 0 },
            RenderCmd::SetLineWidth { line_width: 1.0 },
            RenderCmd::SetPrimitiveRestartEnabled {
                enabled: false,
                index: 0,
                lists: false,
            },
            RenderCmd::SetPrimitiveRestartEnabled {
                enabled: true,
                index: 0xffff_ffff,
                lists: false,
            },
            // Two views amplified: not built.
            RenderCmd::SetVertexAmplificationCount {
                view_mappings: &[VertexAmplificationViewMapping::default(); 2],
            },
            RenderCmd::UseResources {
                resources: &[None],
                usage: 1,
            },
            RenderCmd::UseResourcesStages {
                resources: &[Some(ResourceRef::Buffer(&buffer))],
                usage: 8,
                stages: 2,
            },
            RenderCmd::SetTessellationFactorScale { scale: 2.0 },
            RenderCmd::SetRenderPipelineState {
                pipeline_state: None,
            },
            RenderCmd::primitives(TRIANGLE, 0, 3),
            RenderCmd::EndEncoding,
            RenderCmd::SetBlendColorRed {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 0.0,
            },
        ];
        let answers: Vec<Encoded> = (cmds.into_iter()).map(|cmd| encoder.encode(cmd)).collect();
        assert_eq!(counted(metal), before + 11);
        assert_eq!(counted(unbuilt), unbuilt_before + 1);
        assert_eq!(counted(gap), gap_before);
        // Each command answers whether rt recorded it: refused where it stopped, each stop
        // counted above, recorded otherwise.
        let refused = answers.iter().filter(|a| !a.recorded()).count();
        assert_eq!(refused, 11 + 1, "{answers:?}");
        let last = answers.len() - 1;
        assert_eq!(
            (answers[0], answers[1], answers[last - 1], answers[last]),
            (
                Encoded::REFUSED,
                Encoded::RECORDED,
                Encoded::RECORDED,
                Encoded::REFUSED
            ),
            "a draw with no pipeline state, the state, endEncoding, a command after it"
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), done);
        assert_eq!(texels(), every(red));
    }

    /// The restart op as rt takes it: an index alone where it is enabled, one past 32 bits as the
    /// all-ones index, and of lists too where the command says so; not enabled, none for index 0
    /// and the all-ones index, Metal's, for the index every guest set sends.
    #[test]
    fn a_restart_op_is_an_index_none_or_metal_s() {
        use rt::PrimitiveRestart::{AllOnes, AllOnesInLists, Index, IndexInLists, Never};
        assert!(matches!(primitive_restart(true, 0, false), Index(0)));
        assert!(matches!(primitive_restart(true, 3, false), Index(3)));
        let past = primitive_restart(true, u64::MAX, false);
        assert!(matches!(past, Index(u32::MAX)));
        assert!(matches!(primitive_restart(true, 3, true), IndexInLists(3)));
        let past = primitive_restart(true, u64::from(u32::MAX), true);
        assert!(matches!(past, AllOnesInLists));
        assert!(matches!(primitive_restart(false, 0, false), Never));
        let all_ones = primitive_restart(false, 0xffff_ffff, false);
        assert!(matches!(all_ones, AllOnes));
    }

    /// What an encoder takes none of is refused, each by its own rule: a value no Metal
    /// enumeration has, a bind past the 31 buffer, 128 texture and 16 sampler slots, a buffer
    /// offset at a slot no buffer is bound at, and a setting rt keeps none of away from Metal's
    /// default. A list that runs past the slots binds its entries before them, and at Metal's
    /// defaults the settings are taken.
    #[test]
    fn what_an_encoder_takes_none_of_is_refused_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let buffer = triangle(&device);
        let sized = RenderPassDesc {
            render_target_width: 4,
            render_target_height: 4,
            default_raster_sample_count: 1,
            ..RenderPassDesc::default()
        };
        // Why each command stopped since the last call was stopped, in order.
        let stopped = || {
            let reported = REPORTED.with_borrow_mut(std::mem::take);
            reported.into_iter().map(|(_, why)| why).collect::<Vec<_>>()
        };
        let encoder = made.render_encoder(&sized);
        let encoder = encoder.expect("a render encoder");
        let send = |cmd| encoder.encode(cmd);
        let vertex = |index| RenderCmd::<RtPlatform>::SetVertexBuffer {
            buffer: Some(&buffer),
            offset: 0,
            index,
        };
        let vertex_offset = |index| RenderCmd::<RtPlatform>::SetBufferOffset {
            stage: RenderStage::Vertex,
            offset: 0,
            index,
        };
        let sampler = |location| RenderCmd::<RtPlatform>::SetSamplerStates {
            stage: RenderStage::Fragment,
            samplers: &[None],
            range: NsRange::new(location, 1),
        };
        let texture = |index| RenderCmd::<RtPlatform>::SetFragmentTexture {
            texture: None,
            index,
        };
        let restart = |enabled, index| RenderCmd::<RtPlatform>::SetPrimitiveRestartEnabled {
            enabled,
            index,
            lists: false,
        };
        let refused = [
            (
                RenderCmd::SetFrontFacingWinding {
                    front_facing_winding: 99,
                },
                "a winding",
            ),
            (
                RenderCmd::SetTriangleFillMode { fill_mode: 99 },
                "a fill mode",
            ),
            (
                RenderCmd::SetDepthClipModeSpi { mode: 99 },
                "a depth clip mode",
            ),
            (
                RenderCmd::SetDepthStoreAction { store_action: 6 },
                "a store action Metal has none of",
            ),
            (
                RenderCmd::SetVisibilityResultMode { mode: 3, offset: 0 },
                "a visibility result mode Metal has none of",
            ),
            (vertex(31), "Refused(BufferIndex { index: 31 })"),
            (vertex_offset(5), "Refused(NoBufferAtIndex { index: 5 })"),
            (texture(128), "Refused(TextureArgumentIndex { index: 128 })"),
            (sampler(16), "Refused(SamplerArgumentIndex { index: 16 })"),
            (
                RenderCmd::DispatchThreadsPerTile {
                    threads_per_tile: MtlSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                },
                "unbuilt",
            ),
            (RenderCmd::SetProvokingVertexMode { mode: 2 }, "unbuilt"),
            (
                RenderCmd::SetVertexAmplificationCount {
                    view_mappings: &[VertexAmplificationViewMapping::default(); 2],
                },
                "unbuilt",
            ),
        ];
        stopped();
        for (cmd, why) in refused {
            let sel = cmd.selector();
            assert_eq!(send(cmd), Encoded::REFUSED, "{sel}");
            assert_eq!(stopped(), [why], "{sel}");
        }
        let past = RenderCmd::<RtPlatform>::SetBuffers {
            stage: RenderStage::Vertex,
            buffers: &[Some(&buffer), Some(&buffer)],
            offsets: &[0, 0],
            range: NsRange::new(30, 2),
        };
        assert_eq!(send(past), Encoded::REFUSED, "a list past the slots");
        let taken = [
            vertex_offset(30),
            texture(127),
            sampler(15),
            // The restart at the all-ones index, which every device draws, at none, and back.
            restart(true, 0xffff_ffff),
            restart(false, 0),
            restart(false, 0xffff_ffff),
            // Of lists too, as a pass in OpenGL's mode starts, on a device whose lists can't as well.
            RenderCmd::SetPrimitiveRestartEnabled {
                enabled: true,
                index: 0xffff_ffff,
                lists: true,
            },
            RenderCmd::SetProvokingVertexMode { mode: 0 },
            RenderCmd::SetTriangleFillMode { fill_mode: 2 },
        ];
        for cmd in taken {
            let sel = cmd.selector();
            assert_eq!(send(cmd), Encoded::RECORDED, "{sel}");
        }
        // OpenGL's last vertex, and a restart at an index of its own: taken where rt says its device
        // draws them, which the guest's OpenGL renderer is told, and refused elsewhere.
        let rt = device.rt();
        for (cmd, drawn) in [
            (
                RenderCmd::SetProvokingVertexMode { mode: 1 },
                rt.supports_provoking_vertex_mode(),
            ),
            (restart(true, 3), rt.supports_primitive_restart_index()),
        ] {
            let sel = cmd.selector();
            assert_eq!(send(cmd).recorded(), drawn, "{sel}");
        }
        assert_eq!(send(RenderCmd::EndEncoding), Encoded::RECORDED);
        stopped();

        let encoder = made.compute_encoder();
        let encoder = encoder.expect("a compute encoder");
        let refused = [
            (
                ComputeCmd::<RtPlatform>::SetTexture {
                    texture: None,
                    index: 128,
                },
                "Refused(TextureArgumentIndex { index: 128 })",
            ),
            (
                ComputeCmd::SetSamplerStates {
                    samplers: &[None],
                    range: NsRange::new(16, 1),
                },
                "Refused(SamplerArgumentIndex { index: 16 })",
            ),
            (
                ComputeCmd::SetThreadgroupMemoryLength {
                    length: 16,
                    index: 31,
                },
                "Refused(BufferIndex { index: 31 })",
            ),
        ];
        for (cmd, why) in refused {
            let sel = cmd.selector();
            assert_eq!(encoder.encode(cmd), Encoded::REFUSED, "{sel}");
            assert_eq!(stopped(), [why], "{sel}");
        }
        let end = encoder.encode(ComputeCmd::EndEncoding);
        assert_eq!(end, Encoded::RECORDED);
        assert_eq!(made.commit(), Ok(()));
        made.wait_until_completed();
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
    }

    /// A declaration of no usage (`useResources:` of 0, in each form) declares nothing and is no
    /// refusal, as the compute encoder's (`super::compute`'s docs, "No usage"), where a usage
    /// with a bit past sample is Metal's refusal, counted; the draw after either draws, as does
    /// one after `useHeaps:` in each form, and the command buffer keeps a heap it uses until it
    /// retires.
    #[test]
    fn a_declaration_of_no_usage_is_no_refusal_on_vulkan() {
        // `MTLRenderStageFragment`.
        const FRAGMENT: u64 = 2;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let vertices = triangle(&device);
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let texels = || {
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let green: [u8; 64] = std::array::from_fn(|i| [0, 255, 0, 255][i % 4]);
        for (usage, refused) in [(0, 0), (8, 1)] {
            let declared = [Some(ResourceRef::Buffer(&vertices))];
            let before = counted(metal);
            let mut cmds = vec![
                RenderCmd::UseResources {
                    resources: &declared,
                    usage,
                },
                RenderCmd::UseResourcesStages {
                    resources: &declared,
                    usage,
                    stages: FRAGMENT,
                },
            ];
            cmds.extend(bound(
                &state,
                &vertices,
                RenderCmd::primitives(TRIANGLE, 0, 3),
            ));
            // Cleared to red, then drawn green.
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done, "{usage}");
            assert_eq!(counted(metal), before + 2 * refused, "{usage}");
            assert_eq!(texels(), green, "{usage}");
        }
        // `useHeaps:` in each form is rt's `use_heap` of each heap but nil, which records nothing:
        // the draw after it draws, and nothing is refused.
        let placed = || device.rt().counters().gauges().shared_placed_bytes;
        let unheaped = placed();
        let heap = device.new_heap(&HeapDesc {
            size: 0x10000,
            heap_type: 0,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
        });
        let heap = heap.heap.expect("a heap");
        // The Shared block the heap holds.
        let len = placed() - unheaped;
        assert!(len >= 0x10000, "the heap's block is {len} bytes");
        let heaps = [Some(&heap), None];
        let before = counted(metal);
        let mut cmds = vec![
            RenderCmd::UseHeaps { heaps: &heaps },
            RenderCmd::UseHeapsStages {
                heaps: &heaps,
                stages: FRAGMENT,
            },
        ];
        cmds.extend(bound(
            &state,
            &vertices,
            RenderCmd::primitives(TRIANGLE, 0, 3),
        ));
        assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
        assert_eq!(counted(metal), before);
        assert_eq!(texels(), green);
        // A command buffer that uses the heap keeps its block until it retires, whatever reaches
        // the heap: held in flight behind a wait, it keeps the block once the heap is gone, and
        // gives it back as it completes.
        use crate::core::platform::event::{EventRef, SharedEvent as _};
        use crate::core::platform::os::clock::Clock as _;
        let shared = device.new_shared_event().expect("a shared event");
        let held = made();
        assert_eq!(held.encode_wait(Some(EventRef::Shared(&shared)), 1), Ok(()));
        let encoder = held.render_encoder(&pass(&target, 2));
        let encoder = encoder.expect("a render encoder");
        for cmd in [
            RenderCmd::UseHeaps { heaps: &heaps },
            RenderCmd::EndEncoding,
        ] {
            encoder.encode(cmd).go_on();
        }
        drop(encoder);
        assert_eq!(held.commit(), Ok(()));
        let with_heap = placed();
        drop(heap);
        assert_eq!(
            placed(),
            with_heap,
            "the heap's block, kept by the command buffer in flight"
        );
        shared.set_signaled_value(1);
        held.wait_until_completed();
        let clock = crate::os::OsClock::new();
        let start = clock.now_mono();
        while placed() + len > with_heap {
            let waited = clock.now_mono().saturating_duration_since(start);
            assert!(
                waited.as_secs() < 10,
                "the heap's block given back at the end"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// The commands that set `state`, `points` at vertex buffer 0 and `factors` as the
    /// tessellation factor buffer, then `draw`.
    fn patched<'a>(
        state: &'a RtObj<RtRenderPipeline>,
        points: &'a RtObj<RtBuffer>,
        factors: &'a RtObj<RtBuffer>,
        draw: RenderCmd<'a, RtPlatform>,
    ) -> Vec<RenderCmd<'a, RtPlatform>> {
        let mut cmds = bound(state, points, draw);
        let factors = RenderCmd::SetTessellationFactorBuffer {
            buffer: Some(factors),
            offset: 0,
            instance_stride: 0,
        };
        cmds.insert(2, factors);
        cmds
    }

    /// The commands that set `state` and `vertices` at vertex buffer 0, then `draw`.
    fn bound<'a>(
        state: &'a RtObj<RtRenderPipeline>,
        vertices: &'a RtObj<RtBuffer>,
        draw: RenderCmd<'a, RtPlatform>,
    ) -> Vec<RenderCmd<'a, RtPlatform>> {
        vec![
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(state),
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(vertices),
                offset: 0,
                index: 0,
            },
            draw,
        ]
    }

    /// Indirect draws of primitives, indexed primitives and patches each draw what the arguments
    /// written into their buffer say, read at the draw's offset as the draw runs: a vertex start,
    /// an index start and a base vertex, a patch start. Arguments of no vertices or patches draw
    /// nothing. Through a patch index buffer, the patch at the draw's position is the one the
    /// `uint` there names, read past the buffer's offset. An offset off a multiple of 4 is Metal's
    /// refusal (`Refusal::IndirectOffset`), and so is a patch index buffer's
    /// (`Refusal::PatchIndexBufferOffset`); one without the arguments' bytes after it is rt's
    /// refusal on a rule of its own (`Refusal::IndirectArgumentsPastEnd`); each is counted and
    /// draws nothing. None is counted unbuilt or as a gap.
    #[test]
    fn indirect_draws_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let done = CommandBufferStatus::COMPLETED;
        let (metal, gap) = (RtRefusal::Refused.code(), RtRefusal::Gap.code());
        let (unbuilt, ours) = (Unbuilt::RenderCommand.code(), RtRefusal::Ours.code());
        let before = (
            counted(metal),
            counted(gap),
            counted(unbuilt),
            counted(ours),
        );
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        // Each draw's texels, in a pass of its own that clears the target to opaque red.
        let drawn = |cmds| {
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);

        // Vertices 0 to 2 a green triangle over the target, 3 to 5 a blue one; indices 5, 5, 5
        // (one vertex thrice, which draws no pixel), then 0, 1, 2.
        let color = function(&device, COLOR, "render_color");
        let state = &vdesc_state(&device, &color);
        let triangles = &shared(&device, &vertices(&[green, blue]));
        let index_bytes: Vec<u8> = [5u16, 5, 5, 0, 1, 2]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let indices = &shared(&device, &index_bytes);
        // A word no draw reads; at byte 4 `MTLDrawPrimitivesIndirectArguments` of 3 vertices from
        // vertex 3 (vertex count, instance count, vertex start, base instance); at byte 20 the
        // same of no vertices; at byte 36 `MTLDrawIndexedPrimitivesIndirectArguments` of 3
        // indices from index 3 with a base vertex of 3 (index count, instance count, index start,
        // base vertex, base instance). 56 bytes.
        let arguments = &shared(
            &device,
            &words(&[0xeeee_eeee, 3, 1, 3, 0, 0, 1, 0, 0, 3, 1, 3, 3, 0]),
        );
        let draw = move |offset: u64| {
            let draw = RenderCmd::DrawPrimitivesIndirect {
                primitive_type: TRIANGLE,
                indirect_buffer: arguments,
                indirect_buffer_offset: offset,
            };
            bound(state, triangles, draw)
        };
        assert_eq!(drawn(draw(4)), every(blue));
        assert_eq!(drawn(draw(20)), every(red));
        let indexed = RenderCmd::DrawIndexedPrimitivesIndirect {
            primitive_type: TRIANGLE,
            index_type: 0,
            index_buffer: indices,
            index_buffer_offset: 0,
            indirect_buffer: arguments,
            indirect_buffer_offset: 36,
        };
        assert_eq!(drawn(bound(state, triangles, indexed)), every(blue));
        assert_eq!(counted(metal), before.0);

        // An offset 2 bytes past a multiple of 4 (Metal's refusal), and one 12 bytes before the
        // buffer's end (rt's own).
        assert_eq!(counted(ours), before.3);
        assert_eq!(drawn(draw(2)), every(red));
        assert_eq!(drawn(draw(44)), every(red));
        assert_eq!(counted(ours), before.3 + 1);
        assert_eq!(counted(metal), before.0 + 1);

        // Patch 0's control points all (0, 0), which draws no pixel; patch 1's a triangle over
        // the target. Factors of 1 (`half`, edges and inside) for every patch, Metal's default
        // step function reading the first patch's for each.
        let tess = function(&device, TESS, "render_tess");
        let mut desc = FullRenderPipelineDesc::new(&tess, Some(&color));
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        let patches = device.new_render_pipeline_state_full(&desc);
        let patches = &patches.expect("a render state").expect("a render state");
        let mut point_bytes = vec![0u8; 24];
        for (x, y) in [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
            point_bytes.extend_from_slice(&x.to_le_bytes());
            point_bytes.extend_from_slice(&y.to_le_bytes());
        }
        let points = &shared(&device, &point_bytes);
        let factors = &shared(&device, &words(&[0x3c00_3c00, 0x3c00_3c00]));
        // A word no draw reads; at byte 4 `MTLDrawPatchIndirectArguments` of 1 patch from patch 1
        // (patch count, instance count, patch start, base instance); at byte 20 of no patches.
        let patch_arguments = &shared(&device, &words(&[0xeeee_eeee, 1, 1, 1, 0, 0, 1, 1, 0]));
        // Patch indices: a word no draw reads, then patch 0 and patch 1.
        let patch_indices = &shared(&device, &words(&[0xeeee_eeee, 0, 1]));
        // The draw of the arguments at `offset`, through the patch indices from byte `indexed`.
        let patch_draw = move |offset: u64, indexed: Option<u64>| {
            let draw = RenderCmd::DrawPatchesIndirect {
                number_of_patch_control_points: 3,
                patch_index_buffer: indexed.map(|_| patch_indices),
                patch_index_buffer_offset: indexed.unwrap_or(0),
                indirect_buffer: patch_arguments,
                indirect_buffer_offset: offset,
            };
            let mut cmds = bound(patches, points, draw);
            cmds.insert(
                2,
                RenderCmd::SetTessellationFactorBuffer {
                    buffer: Some(factors),
                    offset: 0,
                    instance_stride: 0,
                },
            );
            cmds
        };
        assert_eq!(drawn(patch_draw(4, None)), every(blue));
        assert_eq!(drawn(patch_draw(20, None)), every(red));
        // The patch at position 1 through the patch indices: the word at byte 4 names patch 0,
        // the one at byte 8 patch 1.
        assert_eq!(drawn(patch_draw(4, Some(0))), every(red));
        assert_eq!(drawn(patch_draw(4, Some(4))), every(blue));
        assert_eq!(counted(metal), before.0 + 1);
        // Patch indices at an offset off a multiple of 4.
        assert_eq!(drawn(patch_draw(4, Some(2))), every(red));
        assert_eq!(counted(metal), before.0 + 2);
        assert_eq!(counted(gap), before.1);
        assert_eq!(counted(ours), before.3 + 1);
        assert_eq!(counted(unbuilt), before.2);
    }

    /// Indexed patch draws (`drawIndexedPatches:...`), direct and indirect, through a state of a
    /// control-point index type: control point `j` of a patch is the vertex the index at
    /// `patch_id * 3 + j` of the control-point index buffer names, read past the buffer's offset
    /// as the state's index type, and `patch_id` is the `uint` at the patch's position in the
    /// patch index buffer where the draw has one, its position where not. Each draws what a patch
    /// draw of the vertices so named draws. Metal's refusals, each counted and drawing nothing: an
    /// indexed patch draw through a state of no control-point index type, a patch draw through a
    /// state of one, and an index buffer at an offset off a multiple of its index's size, 4 for
    /// patch indices. None is counted unbuilt, as a gap or as rt's own refusal.
    #[test]
    fn indexed_patch_draws_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let done = CommandBufferStatus::COMPLETED;
        let (metal, gap) = (RtRefusal::Refused.code(), RtRefusal::Gap.code());
        let (unbuilt, ours) = (Unbuilt::RenderCommand.code(), RtRefusal::Ours.code());
        let before = [metal, gap, unbuilt, ours].map(counted);
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        // Each draw's texels, in a pass of its own that clears the target to opaque black: blue
        // where a triangle facing front covers it, red where one facing back does.
        let opaque = ClearColor {
            alpha: 1.0,
            ..ClearColor::default()
        };
        let drawn = |cmds| {
            assert_eq!(run(&made(), &pass_cleared(&target, 2, opaque), cmds), done);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (black, red, blue) = ([0, 0, 0, 255], [255, 0, 0, 255], [0, 0, 255, 255]);

        // States of `render_tess_bump_cp` and `render_tess_facing` whose vertex descriptor reads
        // each control point's `float2` from vertex buffer 0, stepping per patch control point:
        // of the control-point index types `None`, `UInt16` and `UInt32`.
        let vertex = function(&device, BUMP, "render_tess_bump_cp");
        let facing = function(&device, BUMP, "render_tess_facing");
        let state = |control_point_index_type: u64| {
            let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&facing));
            desc.fields.vertex_descriptor = Some(VertexDesc {
                layouts: vec![BufferLayoutDesc {
                    buffer_index: 0,
                    stride: 8,
                    step_function: 4,
                    step_rate: 1,
                }],
                attributes: vec![AttributeDesc {
                    attribute_index: 0,
                    format: 29,
                    offset: 0,
                    buffer_index: 0,
                }],
            });
            desc.fields.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: 70,
                    ..ColorAttachmentDesc::default()
                },
            )];
            desc.fields.tessellation = TessellationDesc {
                control_point_index_type,
                ..TessellationDesc::default()
            };
            let state = device.new_render_pipeline_state_full(&desc);
            state.expect("a render state").expect("a render state")
        };
        let (plain, short, long) = (&state(0), &state(1), &state(2));
        // Vertices 0 to 2 at (0, 0), which draw no pixel; 3 to 5 a triangle over the target.
        // Factors of 1 (`half`, edges and inside) for every patch, Metal's default step function
        // reading the first patch's for each.
        let mut point_bytes = vec![0u8; 24];
        for (x, y) in [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
            point_bytes.extend_from_slice(&x.to_le_bytes());
            point_bytes.extend_from_slice(&y.to_le_bytes());
        }
        let points = &shared(&device, &point_bytes);
        let factors = &shared(&device, &words(&[0x3c00_3c00, 0x3c00_3c00]));
        // Control-point indices, an index no draw reads, then for patches 0, 1 and 2 vertices
        // 3, 4, 5; 0, 0, 0; and 3, 4, 5 again: 16-bit ones from byte 2, 32-bit ones from byte 4.
        let listed = [0u16, 3, 4, 5, 0, 0, 0, 3, 4, 5];
        let halves: Vec<u8> = listed.iter().flat_map(|i| i.to_le_bytes()).collect();
        let short_indices = &shared(&device, &halves);
        let long_indices = &shared(&device, &words(&listed.map(u32::from)));
        // Patch indices: patch 1, then patch 2.
        let patch_indices = &shared(&device, &words(&[1, 2]));

        // A patch draw of patch 1 through the state of no index type draws vertices 3 to 5, the
        // draw every other one is held to; one of patch 0 draws vertices 0 to 2, no pixel; and
        // one of the patch at position 0 through the patch indices draws patch 1.
        let patches = |patch_start: u64, through: bool| RenderCmd::DrawPatches {
            number_of_patch_control_points: 3,
            patch_start,
            patch_count: 1,
            patch_index_buffer: through.then_some(patch_indices),
            patch_index_buffer_offset: 0,
            instance_count: 1,
            base_instance: 0,
        };
        let triangle = drawn(patched(plain, points, factors, patches(1, false)));
        assert!(
            triangle == every(blue) || triangle == every(red),
            "the triangle over the target, facing one way: {triangle:?}"
        );
        assert_eq!(
            drawn(patched(plain, points, factors, patches(0, false))),
            every(black)
        );
        let through = patches(0, true);
        assert_eq!(drawn(patched(plain, points, factors, through)), triangle);

        // Indexed patch draws of one patch from `patch_start`, through the 32-bit indices where
        // `long` (else the 16-bit ones) from byte `offset`, and the patch indices from byte
        // `patch_offset` where given.
        let indexed = |patch_start: u64, (long, offset): (bool, u64), patch_offset: Option<u64>| {
            RenderCmd::DrawIndexedPatches {
                number_of_patch_control_points: 3,
                patch_start,
                patch_count: 1,
                patch_index_buffer: patch_offset.map(|_| patch_indices),
                patch_index_buffer_offset: patch_offset.unwrap_or(0),
                control_point_index_buffer: if long { long_indices } else { short_indices },
                control_point_index_buffer_offset: offset,
                instance_count: 1,
                base_instance: 0,
            }
        };
        let (shorts, longs) = ((false, 2), (true, 4));
        // Patch 0 through the indices is vertices 3 to 5, and patch 1 vertices 0 to 2.
        let draw = indexed(0, shorts, None);
        assert_eq!(drawn(patched(short, points, factors, draw)), triangle);
        let draw = indexed(1, shorts, None);
        assert_eq!(drawn(patched(short, points, factors, draw)), every(black));
        let draw = indexed(0, longs, None);
        assert_eq!(drawn(patched(long, points, factors, draw)), triangle);
        // Through the patch indices: the patch at position 0 is patch 1 (from byte 0) or patch 2
        // (from byte 4), and the one at position 1 patch 2 (from byte 0).
        let draw = indexed(0, shorts, Some(0));
        assert_eq!(drawn(patched(short, points, factors, draw)), every(black));
        let draw = indexed(0, shorts, Some(4));
        assert_eq!(drawn(patched(short, points, factors, draw)), triangle);
        let draw = indexed(1, longs, Some(0));
        assert_eq!(drawn(patched(long, points, factors, draw)), triangle);
        assert_eq!([metal, gap, unbuilt, ours].map(counted), before);

        // A word no draw reads; at byte 4 `MTLDrawPatchIndirectArguments` of 1 patch from patch 0
        // (patch count, instance count, patch start, base instance); at byte 20 of no patches.
        let arguments = &shared(&device, &words(&[0xeeee_eeee, 1, 1, 0, 0, 0, 1, 1, 0]));
        let indirect = |(long, offset): (bool, u64), patch_offset: Option<u64>, at: u64| {
            RenderCmd::DrawIndexedPatchesIndirect {
                number_of_patch_control_points: 3,
                patch_index_buffer: patch_offset.map(|_| patch_indices),
                patch_index_buffer_offset: patch_offset.unwrap_or(0),
                control_point_index_buffer: if long { long_indices } else { short_indices },
                control_point_index_buffer_offset: offset,
                indirect_buffer: arguments,
                indirect_buffer_offset: at,
            }
        };
        let draw = indirect(shorts, None, 4);
        assert_eq!(drawn(patched(short, points, factors, draw)), triangle);
        let draw = indirect(shorts, None, 20);
        assert_eq!(drawn(patched(short, points, factors, draw)), every(black));
        let draw = indirect(longs, Some(0), 4);
        assert_eq!(drawn(patched(long, points, factors, draw)), every(black));
        let draw = indirect(longs, Some(4), 4);
        assert_eq!(drawn(patched(long, points, factors, draw)), triangle);
        assert_eq!([metal, gap, unbuilt, ours].map(counted), before);

        // Metal's refusals: indexed patch draws through the state of no index type, a patch draw
        // through a state of one, 16-bit indices from an odd byte, 32-bit ones from byte 2, and
        // patch indices from byte 2.
        let refused = [
            patched(plain, points, factors, indexed(0, shorts, None)),
            patched(plain, points, factors, indirect(shorts, None, 4)),
            patched(short, points, factors, patches(1, false)),
            patched(short, points, factors, indexed(0, (false, 1), None)),
            patched(long, points, factors, indexed(0, (true, 2), None)),
            patched(long, points, factors, indirect(longs, Some(2), 4)),
        ];
        let n = refused.len().to_u64();
        for cmds in refused {
            assert_eq!(drawn(cmds), every(black));
        }
        let [m, g, u, o] = before;
        assert_eq!([metal, gap, unbuilt, ours].map(counted), [m + n, g, u, o]);
    }

    /// A tessellation factor scale (`setTessellationFactorScale:`) multiplies the factors that the
    /// encoder's later patch draws read through a state with `tessellationFactorScaleEnabled`:
    /// factors of 1 under a scale of 4 draw what factors of 4 draw through a state without it. A
    /// state without it reads no scale. A state with it draws nothing under a scale of 0, a
    /// negative one or a NaN, nor before the encoder sets one, as Metal does (metal2vulkan's
    /// measurement on an M3 Max). No call is counted as refused or unbuilt.
    #[test]
    fn a_tessellation_factor_scale_multiplies_the_factors_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let before = refusals();
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 16,
            height: 16,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        // States of `render_tess_bump`, whose patch's edge from control point 0 to 1 sinks at the
        // vertices a factor of 4 puts at its quarters, and has none there under a factor of 1.
        let vertex = function(&device, BUMP, "render_tess_bump");
        let facing = function(&device, BUMP, "render_tess_facing");
        let state = |factor_scale_enabled: bool| {
            let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&facing));
            desc.fields.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: 70,
                    ..ColorAttachmentDesc::default()
                },
            )];
            desc.fields.tessellation = TessellationDesc {
                factor_scale_enabled,
                ..TessellationDesc::default()
            };
            let state = device.new_render_pipeline_state_full(&desc);
            state.expect("a render state").expect("a render state")
        };
        let (scaled, plain) = (&state(true), &state(false));
        // The edge along the target's middle, the third vertex at its top.
        let points: Vec<u8> = [-1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let points = &shared(&device, &points);
        // Edge and inside factors as `half`s: 1 each, and 4 each.
        let ones = &shared(&device, &words(&[0x3c00_3c00, 0x3c00_3c00]));
        let fours = &shared(&device, &words(&[0x4400_4400, 0x4400_4400]));
        let drawn = |state, factors, scale: Option<f32>| {
            let draw = RenderCmd::DrawPatches {
                number_of_patch_control_points: 3,
                patch_start: 0,
                patch_count: 1,
                patch_index_buffer: None,
                patch_index_buffer_offset: 0,
                instance_count: 1,
                base_instance: 0,
            };
            let mut cmds = patched(state, points, factors, draw);
            if let Some(scale) = scale {
                cmds.insert(0, RenderCmd::SetTessellationFactorScale { scale });
            }
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            let cleared = pass_cleared(&target, 2, ClearColor::default());
            assert_eq!(run(&made, &cleared, cmds), CommandBufferStatus::COMPLETED);
            let mut texels = [0u8; 16 * 16 * 4];
            target.read_pixels(&mut texels, 64);
            texels
        };
        let nothing = [0u8; 16 * 16 * 4];
        let (one, four) = (drawn(plain, ones, None), drawn(plain, fours, None));
        assert!(one != nothing && four != nothing && one != four);
        assert!(drawn(scaled, ones, Some(1.0)) == one, "a scale of 1");
        assert!(drawn(scaled, ones, Some(4.0)) == four, "a scale of 4");
        assert!(
            drawn(plain, ones, Some(4.0)) == one,
            "a state without the scale"
        );
        for scale in [None, Some(0.0), Some(-1.0), Some(f32::NAN)] {
            assert!(
                drawn(scaled, ones, scale) == nothing,
                "a scale of {scale:?}"
            );
        }
        assert_eq!(refusals(), before);
    }

    /// A pass of a render target array length of 2 from slice 0 of a 2D array texture of 2
    /// slices clears and stores both slices, and a draw whose vertex function writes no
    /// `[[render_target_array_index]]` renders into slice 0 alone. The length is counted nowhere.
    /// A length of 2 from the texture's last slice, which leaves the pass no second slice, is
    /// Metal's refusal (`Refusal::AttachmentPlace`, which Metal's validation layer refuses on an
    /// M3 Max, as metal2vulkan measured): nil, counted as Metal's, not as rt's own.
    #[test]
    fn a_layered_pass_renders_each_slice_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let done = CommandBufferStatus::COMPLETED;
        let (metal, ours, unbuilt) = (
            RtRefusal::Refused.code(),
            RtRefusal::Ours.code(),
            Unbuilt::RenderPass.code(),
        );
        let before = (counted(ours), counted(unbuilt), counted(metal));
        // `MTLTextureType2DArray` of 2 slices, `RGBA8Unorm`, shader read and render target usage.
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            texture_type: 3,
            array_length: 2,
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let texels = |slice: u32| {
            let mut texels = [0u8; 64];
            let region = rt::Region {
                origin: [0; 3],
                size: [4, 4, 1],
            };
            let read = target.rt().get_bytes(&mut texels, 16, 64, region, 0, slice);
            read.expect("the slice's texels");
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);
        // A pass of `slice` of the target as colour attachment 0, cleared to `clear` and stored,
        // of render target array length `layers`.
        let layered = |slice, clear, layers| RenderPassDesc {
            render_target_array_length: layers,
            ..RenderPassDesc::of_color(AttachmentDesc {
                slice,
                load_action: 2,
                clear,
                ..AttachmentDesc::color(&target)
            })
        };
        let opaque = |red, green, blue| ClearColor {
            red,
            green,
            blue,
            alpha: 1.0,
        };

        // Slice 1 alone, cleared blue.
        assert_eq!(
            run(&made(), &layered(1, opaque(0.0, 0.0, 1.0), 0), Vec::new()),
            done
        );
        assert_eq!(texels(1), every(blue));

        // Both slices from slice 0, cleared red, and a green triangle into slice 0.
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let buffer = triangle(&device);
        let draw = vec![
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&state),
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(&buffer),
                offset: 0,
                index: 0,
            },
            RenderCmd::primitives(TRIANGLE, 0, 3),
        ];
        assert_eq!(
            run(&made(), &layered(0, opaque(1.0, 0.0, 0.0), 2), draw),
            done
        );
        assert_eq!(texels(0), every(green));
        assert_eq!(texels(1), every(red));
        assert_eq!(counted(unbuilt), before.1);

        // Two slices from slice 1, the last.
        assert_eq!(counted(metal), before.2);
        let refused = made().render_encoder(&layered(1, opaque(1.0, 0.0, 0.0), 2));
        assert!(refused.is_none());
        assert_eq!((counted(metal), counted(ours)), (before.2 + 1, before.0));
    }

    /// A draw that reads its colour attachment in the fragment function stores Metal's codes where
    /// no Vulkan blend would: into `ARGB8Unorm`, whose image holds the alpha first, a blend by the
    /// destination's alpha and a function's own `[[color(0)]]`, and into `R10Unorm_X6` and
    /// `RG10Unorm_X12`, whose images hold raw words, a premultiplied source-over. The device rounds
    /// the blend, so each channel may be a code off. A device with neither the attachment feedback
    /// loop nor ordered attachment reads may refuse such a state, and a device with the loop none.
    #[test]
    fn a_function_blends_over_what_no_vulkan_blend_reads_on_vulkan() {
        use crate::gpu::shaders::GPU_CHECK;
        // `MTLPixelFormatARGB8Unorm` (private), `R10Unorm_X6` and `RG10Unorm_X12`.
        const ARGB8: u64 = 84;
        const R10: u64 = 576;
        const RG10: u64 = 578;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let looped = (device.rt().extensions().iter())
            .any(|name| format!("{name:?}").contains("attachment_feedback_loop_layout"));
        let color = function(&device, COLOR, "render_color");
        // Factors of the colour and of the alpha: the source's and the destination's.
        let blended = |format, [(s, d), (sa, da)]: [(u64, u64); 2]| {
            let vdesc = function(&device, VDESC, "render_vdesc");
            let mut desc = FullRenderPipelineDesc::new(&vdesc, Some(&color));
            desc.fields.vertex_descriptor = Some(positions_and_colours(12));
            desc.fields.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: format,
                    blending_enabled: true,
                    source_rgb_blend_factor: s,
                    destination_rgb_blend_factor: d,
                    source_alpha_blend_factor: sa,
                    destination_alpha_blend_factor: da,
                    ..ColorAttachmentDesc::default()
                },
            )];
            device.new_render_pipeline_state_full(&desc)
        };
        let fetched = || {
            let quad = function(&device, GPU_CHECK, "quad_vertex");
            let adds = function(&device, GPU_CHECK, "quad_on_own_color");
            let mut desc = FullRenderPipelineDesc::new(&quad, Some(&adds));
            desc.fields.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: ARGB8,
                    ..ColorAttachmentDesc::default()
                },
            )];
            device.new_render_pipeline_state_full(&desc)
        };
        let clear = |red, green, blue, alpha| ClearColor {
            red,
            green,
            blue,
            alpha,
        };
        // The quad's edges, its colour, and its depth, padded to the struct's 48 bytes.
        let quad: Vec<u8> = [
            -1.0f32, -1.0, 1.0, 1.0, 0.2, 0.2, 0.2, -0.6, 0.0, 0.0, 0.0, 0.0,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        let corners = |colour| (TRIANGLE, 3, vertices(&[colour]));
        // `MTLBlendFactor`: zero 0, one 1, one minus the source's alpha 5, the destination's alpha
        // 8 and one minus it 9.
        let premultiplied = [(1, 5), (1, 5)];
        // Each channel's code in the texel's order, of `bits` bits a channel.
        let cases = [
            (
                "by the destination's alpha",
                ARGB8,
                blended(ARGB8, [(8, 9), (0, 1)]),
                clear(0.0, 1.0, 0.0, 0.4),
                corners([150, 0, 100, 255]),
                vec![102, 60, 153, 40],
            ),
            (
                "over its own colour",
                ARGB8,
                fetched(),
                clear(0.2, 0.4, 0.6, 0.8),
                (TRIANGLE_STRIP, 4, quad),
                vec![51, 102, 153, 204],
            ),
            (
                "over ten bits",
                R10,
                blended(R10, premultiplied),
                clear(0.25, 0.0, 0.0, 0.0),
                corners([51, 0, 0, 51]),
                vec![409],
            ),
            (
                "over two of ten bits",
                RG10,
                blended(RG10, premultiplied),
                clear(0.25, 0.75, 0.0, 0.0),
                corners([51, 0, 0, 51]),
                vec![409, 614],
            ),
        ];
        for (name, format, state, under, (primitive, count, bytes), want) in cases {
            let state = match state {
                Ok(state) => state.expect("a render state"),
                Err(e) => {
                    assert!(!looped, "{name}: {}", e.description);
                    println!("{name}: refused on a device without the loop");
                    continue;
                }
            };
            let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                pixel_format: format,
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }));
            let target = target.expect("a render target");
            let buffer = shared(&device, &bytes);
            let draw = vec![
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&state),
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&buffer),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::primitives(primitive, 0, count),
            ];
            let made = queue.command_buffer().expect("a command buffer");
            let status = run(&made, &pass_cleared(&target, 2, under), draw);
            assert_eq!(status, CommandBufferStatus::COMPLETED, "{name}");
            let wide = if format == R10 { 2 } else { 4 };
            let mut texels = vec![0u8; 4 * 4 * wide];
            target.read_pixels(&mut texels, 4 * wide);
            let codes: Vec<u16> = match format {
                ARGB8 => texels.iter().map(|&code| code.into()).collect(),
                _ => (texels.as_chunks::<2>().0.iter())
                    .map(|&word| u16::from_le_bytes(word) >> 6)
                    .collect(),
            };
            for (at, texel) in codes.chunks_exact(want.len()).enumerate() {
                let off = (texel.iter().zip(&want)).any(|(t, w)| t.abs_diff(*w) > 1);
                assert!(!off, "{name}: texel {at} is {texel:?}, not {want:?}");
            }
        }
    }

    /// A vertex buffer bound 1, 2 or 3 bytes past the vertices draws as one bound at them, with a
    /// state made for indirect command buffers, whose vertex function fetches the attributes
    /// itself, as with a plain one: a Mac rounds the offset down to the attribute's component,
    /// of 4 bytes here for the position, and the runtime to the largest of a buffer's.
    #[test]
    fn a_vertex_buffer_s_offset_is_rounded_down_to_a_component_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let color = function(&device, COLOR, "render_color");
        // The vertices lie 12 bytes in, before other bytes that are no vertices.
        let mut bytes = vec![0xa5; 12];
        bytes.extend(vertices(&[[10, 200, 30, 255]]));
        bytes.extend([0xa5; 12]);
        let buffer = shared(&device, &bytes);
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        for flagged in [false, true] {
            let state = vdesc_state_with(&device, &color, 12, |fields| {
                fields.support_indirect_command_buffers = flagged;
            });
            for past in 0..4 {
                let made = queue.command_buffer().expect("a command buffer");
                let draw = vec![
                    RenderCmd::SetRenderPipelineState {
                        pipeline_state: Some(&state),
                    },
                    RenderCmd::SetVertexBuffer {
                        buffer: Some(&buffer),
                        offset: 12 + past,
                        index: 0,
                    },
                    RenderCmd::primitives(TRIANGLE, 0, 3),
                ];
                let status = run(&made, &pass(&target, 2), draw);
                assert_eq!(status, CommandBufferStatus::COMPLETED);
                let mut texels = [0u8; 4 * 4 * 4];
                target.read_pixels(&mut texels, 16);
                for texel in texels.as_chunks::<4>().0 {
                    assert_eq!(*texel, [10, 200, 30, 255], "{past} past, flagged {flagged}");
                }
            }
        }
    }

    /// A pass whose colour attachment, a 4-sample texture, resolves into its resolve texture
    /// leaves the cleared colour there, as Metal's resolve does; one that resolves with no
    /// resolve texture is Metal's refusal, nil and counted, and one into a texture of another size
    /// is nil.
    #[test]
    fn a_pass_resolves_into_its_resolve_texture_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let texture = |desc: TextureDesc| {
            let made = device.new_texture(&platform.texture_descriptor(&desc));
            made.expect("a texture")
        };
        // `MTLTextureType2DMultisample` of 4 samples, render target usage and Private storage.
        let samples = texture(TextureDesc {
            texture_type: 4,
            sample_count: 4,
            width: 4,
            height: 4,
            usage: 4,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        });
        let resolved = texture(TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        });
        // A cleared pass of `samples` with store action `store` (opaque red), resolving into
        // `into`.
        let pass = |store_action, into: Option<_>| {
            RenderPassDesc::of_color(AttachmentDesc {
                load_action: 2,
                store_action,
                clear: ClearColor {
                    red: 1.0,
                    alpha: 1.0,
                    ..ClearColor::default()
                },
                resolve: into.map(|texture| ResolveDesc {
                    texture,
                    level: 0,
                    slice: 0,
                    depth_plane: 0,
                }),
                ..AttachmentDesc::color(&samples)
            })
        };
        let resolve = 2;
        let done = CommandBufferStatus::COMPLETED;
        assert_eq!(
            run(&made(), &pass(resolve, Some(&resolved)), Vec::new()),
            done
        );
        let mut texels = [0u8; 64];
        resolved.read_pixels(&mut texels, 16);
        let red: [u8; 64] = std::array::from_fn(|i| [255, 0, 0, 255][i % 4]);
        assert_eq!(texels, red);

        let metal = RtRefusal::Refused.code();
        let before = counted(metal);
        let refused = made().render_encoder(&pass(resolve, None));
        assert!(refused.is_none());
        assert_eq!(counted(metal), before + 1);
        let larger = texture(TextureDesc {
            width: 8,
            height: 8,
            usage: 5,
            ..TextureDesc::default()
        });
        let refused = made().render_encoder(&pass(resolve, Some(&larger)));
        assert!(refused.is_none(), "another size");
    }

    /// A draw that reads the two-plane texture its own pass renders, behind each barrier an app puts
    /// between it and the draw before it: what the pass renders reaches the planes only as it ends,
    /// so the draw reads what they held before the pass, but where the barrier orders it after what
    /// the pass rendered. Then it is refused, and counted as rt's gap: behind a barrier of a scope
    /// with render targets, or over resources with the texture among them. A barrier of buffers, of
    /// textures, or over another texture lets it draw. The first draw fills the target's top half,
    /// and the second, over the other half, writes the colour it reads there.
    #[test]
    fn a_barrier_of_nothing_a_pass_renders_leaves_its_planes_readable_on_vulkan() {
        use crate::core::platform::types::MtlScissorRect;
        use crate::core::platform::values::{SurfaceFacts, SurfacePlane};
        const VERTEX: &[u8] = include_bytes!("../../../../tests/shaders/vert.metallib");
        const FILL: &[u8] = include_bytes!("../../../../tests/shaders/frag.metallib");
        const READ: &[u8] = include_bytes!("../../../../tests/shaders/render_ftex.metallib");
        /// `MTLPixelFormatRGB8_444_2P`, red its Cr code, green its Y and blue its Cb.
        const FORMAT: u64 = 542;
        const SIDE: u64 = 8;
        const ROW: u64 = 256;
        const CHROMA_AT: u64 = SIDE * ROW;
        const GAP: &str = "Draw-AttachmentRead-StoredPlane";
        // `MTLBarrierScopeBuffers`, `Textures` and `RenderTargets`.
        const BUFFERS: u64 = 1;
        const TEXTURES: u64 = 2;
        const TARGETS: u64 = 4;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let surface = shared(&device, &[0; 4096]);
        let planar = platform.texture_descriptor(&TextureDesc {
            pixel_format: FORMAT,
            width: SIDE,
            height: SIDE,
            usage: 5,
            ..TextureDesc::default()
        });
        let at = SurfacePlane {
            plane: 0,
            offset: 0,
            bytes_per_row: ROW,
            planar: true,
            facts: Some(SurfaceFacts {
                pixel_format: u32::from_be_bytes(*b"444v"),
                plane_count: 2,
                width: SIDE,
                height: SIDE,
                chroma_offset: CHROMA_AT,
                chroma_bytes_per_row: ROW,
                ycbcr_matrix: None,
            }),
        };
        let Some(target) = surface.new_texture_over_surface_plane(&planar, at) else {
            eprintln!("SKIPPED: the device holds no second-plane array");
            return;
        };
        let other = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: SIDE,
            height: SIDE,
            usage: 1,
            ..TextureDesc::default()
        }));
        let other = other.expect("a texture");
        let vertex = function(&device, VERTEX, "tri_vert");
        let state = |bytes, name| {
            let fragment = function(&device, bytes, name);
            let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
            let color = ColorAttachmentDesc {
                pixel_format: FORMAT,
                ..ColorAttachmentDesc::default()
            };
            desc.fields.colors = vec![(0, color)];
            let state = device.new_render_pipeline_state_full(&desc);
            state.expect("a render state").expect("a render state")
        };
        let (fill, read) = (state(FILL, "tri_frag"), state(READ, "render_ftex"));
        let sampler = device.new_sampler_state(&SamplerDesc::default());
        let sampler = sampler.expect("a sampler state");

        let (stage_fragment, stage_vertex) = (2, 1);
        let scope = |scope| RenderCmd::MemoryBarrierWithScope {
            scope,
            after: stage_fragment,
            before: stage_fragment,
        };
        let buffers = [Some(ResourceRef::Buffer(&surface))];
        let others = [Some(ResourceRef::Texture(&other)), None];
        let targets = [
            Some(ResourceRef::Texture(&other)),
            Some(ResourceRef::Texture(&target)),
        ];
        let over = |resources| RenderCmd::MemoryBarrierWithResources {
            resources,
            after: stage_fragment,
            before: stage_vertex,
        };
        let cases = [
            ("buffers", scope(BUFFERS), false),
            ("buffers and textures", scope(BUFFERS | TEXTURES), false),
            ("render targets", scope(BUFFERS | TARGETS), true),
            ("a scope with no name", scope(BUFFERS | 8), true),
            ("a buffer", over(&buffers), false),
            ("another texture", over(&others), false),
            ("the target", over(&targets), true),
        ];
        // Red 0.2, green 0.4, blue 0.8: the codes 51, 102 and 204.
        let held = ClearColor {
            red: 0.2,
            green: 0.4,
            blue: 0.8,
            alpha: 1.0,
        };
        for (name, barrier, refused) in cases {
            let made = || queue.command_buffer().expect("a command buffer");
            let done = CommandBufferStatus::COMPLETED;
            assert_eq!(run(&made(), &pass_cleared(&target, 2, held), vec![]), done);
            let half = |y| RenderCmd::SetScissorRect {
                rect: MtlScissorRect {
                    x: 0,
                    y,
                    width: SIDE,
                    height: SIDE / 2,
                },
            };
            let draws = |state, y| {
                let state = RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(state),
                };
                [state, half(y), RenderCmd::primitives(TRIANGLE, 0, 3)]
            };
            let binds = [
                RenderCmd::SetFragmentTexture {
                    texture: Some(&target),
                    index: 0,
                },
                RenderCmd::SetSamplerStates {
                    stage: RenderStage::Fragment,
                    samplers: &[Some(&sampler)],
                    range: NsRange::new(0, 1),
                },
            ];
            let cmds = (draws(&fill, 0).into_iter())
                .chain([barrier])
                .chain(binds)
                .chain(draws(&read, SIDE / 2))
                .collect();
            let before = crate::rt_platform::diag::gaps_named(GAP);
            assert_eq!(run(&made(), &pass(&target, 1), cmds), done, "{name}");
            let counted = crate::rt_platform::diag::gaps_named(GAP) - before;
            assert_eq!(counted, u64::from(refused), "behind a barrier over {name}");
            // SAFETY: a Shared buffer of 4096 bytes, which no command buffer uses now.
            let bytes = unsafe {
                std::slice::from_raw_parts(surface.contents().as_ptr::<u8>(), 4096).to_vec()
            };
            let codes = |y: u64| {
                let row = (y * ROW).to_usize();
                let chroma = row + CHROMA_AT.to_usize();
                [bytes[chroma + 1], bytes[row], bytes[chroma]]
            };
            // `tri_frag`'s 1, 0.5 and 0.25.
            let near = codes(0)
                .iter()
                .zip([255u8, 128, 64])
                .all(|(c, w)| c.abs_diff(w) <= 1);
            assert!(near, "{name}: the first draw's half {:?}", codes(0));
            assert_eq!(codes(SIDE - 1), [51, 102, 204], "{name}: the other half");
        }
    }

    /// A pass renders at the sample positions its descriptor sets: of four samples, a triangle whose
    /// left edge runs down the middle of the target's column 1 covers in that column no sample of
    /// four in the pixel's left half, each of four in its right half, and some of the default
    /// ones, which the pixel's resolved colour tells. Counted nowhere. On a device that has no
    /// programmable positions, as one without unified image layouts, the pass renders at the
    /// default ones, counted. A pass with a depth attachment does the same.
    #[test]
    fn a_pass_renders_at_its_sample_positions_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let texture = |desc: TextureDesc| {
            let made = device.new_texture(&platform.texture_descriptor(&desc));
            made.expect("a texture")
        };
        // `MTLTextureType2DMultisample` of 4 samples, render target usage and Private storage.
        let samples = |pixel_format| {
            texture(TextureDesc {
                pixel_format,
                texture_type: 4,
                sample_count: 4,
                width: 4,
                height: 4,
                usage: 4,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            })
        };
        // `MTLPixelFormatDepth32Float`.
        const DEPTH: u64 = 252;
        let (color, depth) = (samples(70), samples(DEPTH));
        let resolved = texture(TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        });
        let fragment = function(&device, COLOR, "render_color");
        let state = |depth_pixel_format| {
            vdesc_state_with(&device, &fragment, 12, |desc| {
                desc.raster_sample_count = 4;
                desc.depth_pixel_format = depth_pixel_format;
            })
        };
        let (plain, with_depth) = (state(0), state(DEPTH));
        // Opaque green right of x = -0.25, a pixel and a half of the target's four.
        let mut edge = Vec::new();
        for (x, y) in [(-0.25f32, -9.0f32), (20.0, 0.0), (-0.25, 9.0)] {
            edge.extend_from_slice(&x.to_le_bytes());
            edge.extend_from_slice(&y.to_le_bytes());
            edge.extend_from_slice(&[0, 255, 0, 255]);
        }
        let edge = shared(&device, &edge);
        // The resolved row of a pass cleared to opaque red, every row alike.
        let drawn = |positions: &[MtlSamplePosition], depth: Option<&RtObj<RtTexture>>| {
            let pass = RenderPassDesc {
                sample_positions: positions.to_vec(),
                depth: depth.map(AttachmentDesc::depth),
                ..RenderPassDesc::of_color(AttachmentDesc {
                    load_action: 2,
                    store_action: 2,
                    clear: ClearColor {
                        red: 1.0,
                        alpha: 1.0,
                        ..ClearColor::default()
                    },
                    resolve: Some(ResolveDesc {
                        texture: &resolved,
                        level: 0,
                        slice: 0,
                        depth_plane: 0,
                    }),
                    ..AttachmentDesc::color(&color)
                })
            };
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            let cmds = vec![
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(depth.map_or(&plain, |_| &with_depth)),
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&edge),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::primitives(TRIANGLE, 0, 3),
            ];
            assert_eq!(run(&made, &pass, cmds), CommandBufferStatus::COMPLETED);
            let mut texels = [0u8; 64];
            resolved.read_pixels(&mut texels, 16);
            let row: [u8; 16] = std::array::from_fn(|i| texels[i]);
            assert!(texels.chunks(16).all(|r| r == row), "{texels:?}");
            let texels: [[u8; 4]; 4] =
                std::array::from_fn(|x| std::array::from_fn(|c| row[x * 4 + c]));
            texels
        };
        let four = |x: f32| [0.0625, 0.3125, 0.5625, 0.8125].map(|y| MtlSamplePosition { x, y });
        let (left, right) = (four(0.1875), four(0.8125));
        let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);
        let row = |edge| [red, edge, green, green];

        let default = drawn(&[], None);
        let some = default[1];
        assert_eq!(default, row(some));
        assert!(some != red && some != green, "{some:?}");
        let before = refusals();
        if device.facts().programmable_sample_positions {
            assert_eq!(drawn(&left, None), row(red));
            assert_eq!(drawn(&right, None), row(green));
            assert_eq!(drawn(&[], None), default);
            assert_eq!(refusals(), before, "nothing refused");
        } else {
            assert_eq!(drawn(&left, None), default);
            assert_eq!(refusals(), before + 1);
        }
        let (before, passes) = (refusals(), counted(Unbuilt::RenderPass.code()));
        let beside_depth = drawn(&right, Some(&depth));
        let unbuilt = counted(Unbuilt::RenderPass.code()) - passes;
        assert_eq!(refusals(), before + unbuilt);
        match unbuilt {
            // rt names no unified layouts of the device's: its count of the pass tells them.
            0 => {
                assert!(device.facts().programmable_sample_positions);
                assert_eq!(beside_depth, row(green));
                assert_eq!(drawn(&left, Some(&depth)), row(red));
                assert_eq!(drawn(&[], Some(&depth)), default);
                assert_eq!(refusals(), before);
            }
            1 => assert_eq!(beside_depth, default),
            more => panic!("one pass counted {more} times"),
        }
    }

    /// A cut stores and loads each sample of a pass's attachments, and the texels of a packed depth
    /// and stencil texture once; an attachment that resolves reads its samples and writes a texel
    /// for them once more.
    #[test]
    fn a_pass_s_bytes_are_its_samples_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let texture = |pixel_format, samples| {
            let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                pixel_format,
                texture_type: if samples > 1 { 4 } else { 2 },
                sample_count: samples,
                width: 8,
                height: 4,
                usage: 4,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }));
            made.expect("a texture")
        };
        // `MTLPixelFormatBGRA8Unorm` and `MTLPixelFormatDepth32Float_Stencil8`.
        for samples in [1, 4] {
            let (color, depth) = (texture(80, samples), texture(260, samples));
            let pass = RenderPassDesc {
                depth: Some(AttachmentDesc::depth(&depth)),
                stencil: Some(AttachmentDesc::stencil(&depth)),
                ..RenderPassDesc::of_color(AttachmentDesc::color(&color))
            };
            let moved = |pass: &RenderPassDesc<'_, RtPlatform>| {
                let PassMoved {
                    attachments,
                    resolves,
                } = super::super::descriptor::moved(&pass.targets());
                (attachments, resolves)
            };
            let (colors, depths) = (8 * 4 * 4 * samples, 8 * 4 * 8 * samples);
            assert_eq!(moved(&pass), (colors + depths, 0));
            let one = texture(80, 1);
            let resolving = RenderPassDesc {
                colors: RenderPassDesc::of_color(AttachmentDesc {
                    // `MTLStoreActionMultisampleResolve`.
                    store_action: 2,
                    resolve: Some(ResolveDesc {
                        texture: &one,
                        level: 0,
                        slice: 0,
                        depth_plane: 0,
                    }),
                    ..AttachmentDesc::color(&color)
                })
                .colors,
                ..pass
            };
            let resolves = colors + 8 * 4 * 4;
            assert_eq!(moved(&resolving), (colors + depths, resolves));
        }
    }

    /// The counts of rt's precision notes in the process's degradation counts, by code
    /// (`super::super::precision`).
    fn note_counts() -> Vec<(String, u64)> {
        (crate::answer::counts().into_iter())
            .filter(|(code, _)| code.starts_with("metal2vulkan-degrade-"))
            .collect()
    }

    /// What `after` counts more than `before` ([`note_counts`]), by code.
    fn rise(before: &[(String, u64)], after: &[(String, u64)]) -> Vec<(String, u64)> {
        (after.iter())
            .map(|(code, n)| {
                let was = (before.iter())
                    .find(|(c, _)| c == code)
                    .map_or(0, |&(_, n)| n);
                (code.clone(), n - was)
            })
            .filter(|&(_, n)| n > 0)
            .collect()
    }

    /// `make`'s object, whose make raised the note counts by its own notes (`notes` of it), one
    /// each, and by nothing else.
    fn made_with<T>(
        make: impl FnOnce() -> T,
        notes: impl FnOnce(&T) -> Vec<rt::PrecisionNote>,
    ) -> T {
        let before = note_counts();
        let made = make();
        let mut own: Vec<(String, u64)> = (notes(&made).into_iter())
            .map(|note| (note.code().to_owned(), 1))
            .collect();
        own.sort();
        own.dedup();
        assert_eq!(rise(&before, &note_counts()), own);
        made
    }

    /// rt's precision notes of what the device makes are counted at each make, each under rt's
    /// code of it, the first of each code with its line (`super::super::precision`), and none at
    /// a draw or a dispatch: a sampler state that reads an opaque-black border, a depth-stencil
    /// state that tests and writes depth, a render pipeline state, a compute pipeline state whose
    /// kernel writes a texture it does not read, and a block-compressed texture (where the device
    /// makes one) each count their own notes once, at their make; three draws under those states
    /// and three dispatches of that kernel count none, and the pass of the draws, which clears its
    /// RGBA8Unorm target, counts its note once, at its encoder's make; and a pass that clears and
    /// resolves counts both its notes at each encoder made of it.
    #[test]
    fn precision_notes_are_counted_at_each_make_and_never_at_a_draw_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let done = CommandBufferStatus::COMPLETED;
        let texture = |desc: TextureDesc| device.new_texture(&platform.texture_descriptor(&desc));
        let texture_notes = |t: &Option<RtObj<RtTexture>>| -> Vec<rt::PrecisionNote> {
            t.iter().filter_map(|t| t.rt().precision_note()).collect()
        };

        // `MTLSamplerAddressModeClampToBorderColor` and `MTLSamplerBorderColorOpaqueBlack`.
        let border = SamplerDesc {
            s_address_mode: Some(5),
            border_color: Some(1),
            ..SamplerDesc::default()
        };
        let sampler = made_with(
            || {
                let made = device.new_sampler_state(&border);
                made.expect("a sampler state")
            },
            |s| s.rt().precision_note().into_iter().collect(),
        );
        let border = rt::PrecisionNote::SwizzledOpaqueBlackBorder;
        assert_eq!(sampler.rt().precision_note(), Some(border));
        // `MTLCompareFunctionLess`, writing depth.
        let tested = DepthStencilDesc {
            depth_compare_function: Some(1),
            depth_write_enabled: Some(true),
            ..DepthStencilDesc::default()
        };
        let depth = made_with(
            || {
                let made = device.new_depth_stencil_state(&tested);
                made.expect("a depth-stencil state")
            },
            |d| d.precision_note().into_iter().collect(),
        );
        let denormals = rt::PrecisionNote::DepthDenormals;
        assert_eq!(depth.precision_note(), Some(denormals));
        let fragment = function(&device, COLOR, "render_color");
        let state = made_with(
            || vdesc_state(&device, &fragment),
            |s| s.rt().precision_notes(),
        );
        let kernel = function(&device, TEXWRITE, "tex_write");
        let tex_write = made_with(
            || {
                let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
                made.expect("a compute state").expect("a compute state")
            },
            |s| s.rt().precision_notes(),
        );
        let packs = rt::PrecisionNote::DevicePackConversion;
        assert!(tex_write.rt().precision_notes().contains(&packs));
        // `MTLPixelFormatBC1_RGBA`, which a device without BC formats refuses.
        let compressed = TextureDesc {
            pixel_format: 130,
            width: 4,
            height: 4,
            ..TextureDesc::default()
        };
        made_with(|| texture(compressed), texture_notes);
        let target = TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        };
        let target = made_with(|| texture(target), texture_notes).expect("a render target");
        let written = TextureDesc {
            usage: 3,
            ..TextureDesc::default()
        };
        let written = made_with(|| texture(written), texture_notes).expect("a written texture");
        for code in [border.code(), denormals.code(), packs.code()] {
            assert!(crate::rt_platform::precision::said(code), "{code}");
        }

        // Three draws under the states, bound, and three dispatches of the kernel, none refused.
        let vertices = triangle(&device);
        let (before, refused) = (note_counts(), refusals());
        let draw = || RenderCmd::primitives(TRIANGLE, 0, 3);
        let samplers = [Some(&sampler)];
        let cmds = vec![
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&state),
            },
            RenderCmd::SetDepthStencilState {
                depth_stencil_state: Some(&depth),
            },
            RenderCmd::SetSamplerStates {
                stage: RenderStage::Fragment,
                samplers: &samplers,
                range: NsRange {
                    location: 0,
                    length: 1,
                },
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(&vertices),
                offset: 0,
                index: 0,
            },
            draw(),
            draw(),
            draw(),
        ];
        assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
        let commands = made();
        let encoder = commands.compute_encoder();
        let encoder = encoder.expect("a compute encoder");
        let dispatch = || ComputeCmd::DispatchThreads {
            threads_per_grid: MtlSize::new(1, 1, 1),
            threads_per_threadgroup: MtlSize::new(1, 1, 1),
        };
        let cmds = [
            ComputeCmd::SetComputePipelineState {
                state: Some(&tex_write),
            },
            ComputeCmd::SetTexture {
                texture: Some(&written),
                index: 0,
            },
            dispatch(),
            dispatch(),
            dispatch(),
            ComputeCmd::EndEncoding,
        ];
        for cmd in cmds {
            let encoded = encoder.encode(cmd);
            encoded.go_on();
        }
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), done);
        // The pass's `MTLLoadActionClear` of a unorm target: the device's conversion of the clear
        // colour, the pass's note, counted at its encoder's make alone.
        let clear = rt::PrecisionNote::DeviceColorConversion.code();
        assert_eq!(rise(&before, &note_counts()), [(clear.to_owned(), 1)]);
        assert_eq!(refusals(), refused);
        assert!(crate::rt_platform::precision::said(clear));

        // A pass that clears and resolves, its encoder made twice.
        // `MTLTextureType2DMultisample` of 4 samples, render target usage and Private storage.
        let samples = TextureDesc {
            texture_type: 4,
            sample_count: 4,
            width: 4,
            height: 4,
            usage: 4,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        };
        let samples = made_with(|| texture(samples), texture_notes).expect("a 4-sample texture");
        let resolving = RenderPassDesc::of_color(AttachmentDesc {
            load_action: 2,
            store_action: 2,
            resolve: Some(ResolveDesc {
                texture: &target,
                level: 0,
                slice: 0,
                depth_plane: 0,
            }),
            ..AttachmentDesc::color(&samples)
        });
        let resolve = rt::PrecisionNote::DeviceRoundedResolve.code();
        let before = note_counts();
        assert_eq!(run(&made(), &resolving, Vec::new()), done);
        assert_eq!(run(&made(), &resolving, Vec::new()), done);
        let both = [(clear.to_owned(), 2), (resolve.to_owned(), 2)];
        assert_eq!(rise(&before, &note_counts()), both);
        assert!(crate::rt_platform::precision::said(resolve));
    }

    /// The draw commands of `state` over the triangle at vertex buffer 0, with `argument` at
    /// fragment buffer 0.
    fn drawn<'a>(
        state: &'a RtObj<RtRenderPipeline>,
        vertices: &'a RtObj<RtBuffer>,
        argument: &'a RtObj<RtBuffer>,
    ) -> [RenderCmd<'a, RtPlatform>; 4] {
        [
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(state),
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(vertices),
                offset: 0,
                index: 0,
            },
            RenderCmd::SetFragmentBuffer {
                buffer: Some(argument),
                offset: 0,
                index: 0,
            },
            RenderCmd::primitives(TRIANGLE, 0, 3),
        ]
    }

    /// Whether the device stores a kernel's write at a slot of the test's 8-bit sRGB texture of
    /// pixel format `format` through its UNORM twin, by its own Vulkan answers (`None` for a
    /// format of no twin): where the twin's optimal tiling holds the storage image and its writes
    /// without a format, the texture "takes the storage usage for those views
    /// (`VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`), where the device's image format query makes that
    /// image with every usage, flag and sample count it makes the plain one with" (rt's README,
    /// Textures). Its plain usage: the transfers, sampling, and the colour attachment rt gives a
    /// one-sample colour texture for resolves.
    fn twin_stores(device: &RtObj<RtDevice>, format: u64) -> Option<bool> {
        use ash::vk::{
            self, FormatFeatureFlags2 as F, ImageCreateFlags as C, ImageUsageFlags as U,
        };
        let (srgb, unorm) = match format {
            71 => (vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM),
            81 => (vk::Format::B8G8R8A8_SRGB, vk::Format::B8G8R8A8_UNORM),
            _ => return None,
        };
        let raw = device.rt().raw();
        let (instance, physical) = (raw.instance, raw.physical_device);
        let mut features = vk::FormatProperties3::default();
        let mut asked = vk::FormatProperties2::default().push_next(&mut features);
        // SAFETY: the instance and physical device are rt's, read only, while `device` lives;
        // rt's instance is at Vulkan 1.3, where both structures are core.
        unsafe { instance.get_physical_device_format_properties2(physical, unorm, &mut asked) };
        let stored = (features.optimal_tiling_features)
            .contains(F::STORAGE_IMAGE | F::STORAGE_WRITE_WITHOUT_FORMAT);
        let formats = [srgb, unorm];
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let usage =
            U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED | U::COLOR_ATTACHMENT | U::STORAGE;
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(srgb)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .flags(C::MUTABLE_FORMAT | C::EXTENDED_USAGE)
            .push_next(&mut list);
        let mut properties = vk::ImageFormatProperties2::default();
        // SAFETY: as above.
        let made = unsafe {
            instance.get_physical_device_image_format_properties2(physical, &info, &mut properties)
        };
        Some(stored && made.is_ok())
    }

    /// A render encoder's `useResources:` reaches rt: once it declares a write of a texture with no
    /// storage element, a draw whose fragment function writes a texture beyond its slots (through
    /// an argument buffer) is rt's refusal, which draws nothing and is counted under
    /// `rt-refused-gap`, as the compute encoder's dispatch of a kernel that writes the same texture
    /// at a slot is, wherever that dispatch is and nowhere else. A kernel's write of an 8-bit sRGB
    /// texture at a slot is stored through its UNORM twin exactly where the device's own
    /// answers say so ([`twin_stores`]), and is rt's refusal, counted, elsewhere: a driver that
    /// makes no such extended image for an 8-bit sRGB texture made for shader writes leaves it no
    /// storage element (rt's known gaps of textures; Intel's Windows driver on the UHD 630 answers
    /// no). The same draw before the declaration, after a declaration for reading alone, and after
    /// a declared write of a texture with a storage element draws, and so does a draw of a function
    /// that reaches no texture beyond its slots after the declared write. Where a slot's write of
    /// the format is stored, so is the draw's write through the argument buffer of a texture of
    /// that format, declared written: an 8-bit sRGB one's and an `A8Unorm` one's too, which rt
    /// stores through another format's view, as Metal stores both.
    #[test]
    fn a_draw_after_a_declared_write_of_a_texture_with_no_storage_element_is_refused_on_vulkan() {
        // `MTLResourceUsageRead`, `MTLResourceUsageWrite` and `MTLRenderStageFragment`.
        const READ: u64 = 1;
        const WRITE: u64 = 2;
        const FRAGMENT: u64 = 2;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let done = CommandBufferStatus::COMPLETED;
        let gap = RtRefusal::Gap.code();
        let texture = |desc: TextureDesc| {
            let made = device.new_texture(&platform.texture_descriptor(&desc));
            made.expect("a texture")
        };
        let writing = vdesc_state(&device, &function(&device, ARGWRITE, "render_argwrite"));
        let plain = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let tex_write = {
            let kernel = function(&device, TEXWRITE, "tex_write");
            let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
            made.expect("a compute state").expect("a compute state")
        };
        let vertices = triangle(&device);
        let target = texture(TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        });
        let drawn_into = || {
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green) = (every([255, 0, 0, 255]), every([0, 255, 0, 255]));
        // A new 1 x 1 Shared texture of `pixel_format` and of shader-read and shader-write usage,
        // which reads zero, and a Shared argument buffer of its resource ID.
        let fresh_of = |pixel_format: u64| {
            let written = texture(TextureDesc {
                pixel_format,
                usage: 3,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            let argument = device.new_buffer_of_length(8, 0);
            let argument = argument.expect("a buffer");
            let id = written.gpu_resource_id().to_le_bytes();
            // SAFETY: the Shared buffer's contents are mapped, 8 bytes long.
            unsafe {
                let at = argument.contents().as_ptr::<u8>();
                at.copy_from_nonoverlapping(id.as_ptr(), id.len());
            }
            (written, argument)
        };
        // One of `RGBA8Unorm`.
        let fresh = || fresh_of(70);
        let texel = |written: &RtObj<RtTexture>| {
            let mut texel = [0u8; 4];
            written.read_pixels(&mut texel, 4);
            texel
        };
        let magenta = [255, 0, 255, 255];
        // Whether the compute encoder's dispatch of `tex_write` with `t` at texture 0 is rt's
        // gap: a texture with no storage element.
        let stores_none = |t: &RtObj<RtTexture>| {
            let before = counted(gap);
            let commands = made();
            let encoder = commands.compute_encoder();
            let encoder = encoder.expect("a compute encoder");
            let cmds = [
                ComputeCmd::SetComputePipelineState {
                    state: Some(&tex_write),
                },
                ComputeCmd::SetTexture {
                    texture: Some(t),
                    index: 0,
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(4, 1, 1),
                    threads_per_threadgroup: MtlSize::new(4, 1, 1),
                },
                ComputeCmd::EndEncoding,
            ];
            for cmd in cmds {
                encoder.encode(cmd).go_on();
            }
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
            assert_eq!(commands.status(), done);
            match counted(gap) - before {
                0 => false,
                1 => true,
                n => panic!("{n} gaps counted for one dispatch"),
            }
        };

        // `RGBA8Unorm`, `RGBA8Unorm_sRGB`, `BGRA8Unorm_sRGB` and `A8Unorm`, 4 x 1, Private, of
        // shader-read and shader-write usage.
        let mut refused = Vec::new();
        for format in [70, 71, 81, 1] {
            let candidate = texture(TextureDesc {
                pixel_format: format,
                width: 4,
                usage: 3,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            });
            let unstored = stores_none(&candidate);
            // `RGBA8Unorm_sRGB` and `BGRA8Unorm_sRGB`: stored at a slot through the UNORM twin
            // exactly where the device's answers say so.
            if let Some(stored) = twin_stores(&device, format) {
                eprintln!("{format}: the device stores a slot's write through its twin: {stored}");
                assert_eq!(
                    !unstored, stored,
                    "{format}: whether a slot's write is stored"
                );
            }
            // A texture has beyond the slots the storage element it has at one.
            let declared_refused = unstored;
            let declared = [Some(ResourceRef::Texture(&candidate))];

            // A declared write, then the draw: rt's gap where the texture has no storage
            // element, drawing nothing and writing nothing; drawn elsewhere.
            let (written, argument) = fresh();
            let declared_written = [Some(ResourceRef::Texture(&written))];
            let before = counted(gap);
            let mut cmds = vec![
                RenderCmd::UseResources {
                    resources: &declared_written,
                    usage: WRITE,
                },
                RenderCmd::UseResourcesStages {
                    resources: &declared,
                    usage: WRITE,
                    stages: FRAGMENT,
                },
            ];
            cmds.extend(drawn(&writing, &vertices, &argument));
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
            assert_eq!(
                counted(gap),
                before + u64::from(declared_refused),
                "{format}"
            );
            let (drawn_texels, written_texel) = match declared_refused {
                true => (red, [0; 4]),
                false => (green, magenta),
            };
            assert_eq!(drawn_into(), drawn_texels, "{format}");
            assert_eq!(texel(&written), written_texel, "{format}");

            // Declared for reading alone, beside a buffer: the draw draws.
            let (written, argument) = fresh();
            let declared_written = [Some(ResourceRef::Texture(&written))];
            let read = [
                Some(ResourceRef::Buffer(&argument)),
                Some(ResourceRef::Texture(&candidate)),
            ];
            let before = counted(gap);
            let mut cmds = vec![
                RenderCmd::UseResources {
                    resources: &declared_written,
                    usage: WRITE,
                },
                RenderCmd::UseResources {
                    resources: &read,
                    usage: READ,
                },
            ];
            cmds.extend(drawn(&writing, &vertices, &argument));
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
            assert_eq!(counted(gap), before, "{format}");
            assert_eq!(drawn_into(), green, "{format}");
            assert_eq!(texel(&written), magenta, "{format}");

            // The draw before a declared write draws; the same draw after it is rt's gap where
            // the texture has no storage element.
            let (written, argument) = fresh();
            let declared_written = [Some(ResourceRef::Texture(&written))];
            let before = counted(gap);
            let mut cmds = vec![RenderCmd::UseResources {
                resources: &declared_written,
                usage: WRITE,
            }];
            cmds.extend(drawn(&writing, &vertices, &argument));
            cmds.push(RenderCmd::UseResources {
                resources: &declared,
                usage: WRITE,
            });
            cmds.push(RenderCmd::primitives(TRIANGLE, 0, 3));
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
            assert_eq!(
                counted(gap),
                before + u64::from(declared_refused),
                "{format}"
            );
            assert_eq!(drawn_into(), green, "{format}");
            assert_eq!(texel(&written), magenta, "{format}");

            // After a declared write, a draw of a function that reaches no texture beyond its
            // slots draws.
            let before = counted(gap);
            let mut cmds = vec![RenderCmd::UseResources {
                resources: &declared,
                usage: WRITE,
            }];
            cmds.extend(drawn(&plain, &vertices, &argument));
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
            assert_eq!(counted(gap), before, "{format}");
            assert_eq!(drawn_into(), green, "{format}");
            if declared_refused {
                refused.push(format);
            }

            // A draw that writes a texture of the format itself through the argument buffer, the
            // write declared: stored where a slot's write of such a texture is, magenta's codes
            // the same in UNORM and sRGB, and its alpha alone in `A8Unorm`'s one byte.
            let own_refused = stores_none(&fresh_of(format).0);
            let (written, argument) = fresh_of(format);
            let declared_written = [Some(ResourceRef::Texture(&written))];
            let before = counted(gap);
            let mut cmds = vec![RenderCmd::UseResources {
                resources: &declared_written,
                usage: WRITE,
            }];
            cmds.extend(drawn(&writing, &vertices, &argument));
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
            assert_eq!(counted(gap), before + u64::from(own_refused), "{format}");
            let written_texel = match (own_refused, format) {
                (true, _) => [0; 4],
                (false, 1) => [255, 0, 0, 0],
                (false, _) => magenta,
            };
            assert_eq!(texel(&written), written_texel, "{format}: its own write");
        }
        eprintln!("the pixel formats a declared write refused draws after: {refused:?}");

        // `R8Unorm_sRGB`, `RG8Unorm_sRGB`, `RGBA8Unorm_sRGB` and `BGRA8Unorm_sRGB`: the device
        // says it stores them, by the driver's answers, exactly where a slot's write of each of
        // which it makes a texture is stored.
        let stored = [11, 31, 71, 81].map(|pixel_format| {
            let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                pixel_format,
                width: 4,
                usage: 3,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            }));
            made.map(|made| !stores_none(&made))
        });
        let says = device.caps().flags.stores_srgb;
        eprintln!("a slot's write of 11, 31, 71 and 81 is stored: {stored:?}; says {says}");
        assert_eq!(says, stored.iter().flatten().all(|&stored| stored));
    }

    /// `MTLIndirectCommandTypeDrawIndexed`.
    const DRAW_INDEXED: u64 = 2;

    /// `MTLIndirectCommandTypeConcurrentDispatch`.
    const CONCURRENT_DISPATCH: u64 = 1 << 5;

    /// A descriptor of indexed draws that inherit the pipeline state and bind `vertex` vertex
    /// buffers and one fragment buffer each.
    fn icb_desc(vertex: u64) -> IcbDesc {
        IcbDesc {
            command_types: DRAW_INDEXED,
            inherit_pipeline_state: true,
            max_vertex_buffer_bind_count: vertex,
            max_fragment_buffer_bind_count: 1,
            ..IcbDesc::default()
        }
    }

    /// The tokens a command of an indirect command buffer may take on `device`, by rt's floor;
    /// `None` on a device that runs no indirect command buffer.
    fn tokens(device: &RtObj<RtDevice>) -> Option<u32> {
        device.facts().indirect_tokens
    }

    /// Whether rt makes an indirect command buffer on `device`; a line printed where it does not,
    /// for a test that then stops.
    fn makes_commands(device: &RtObj<RtDevice>) -> bool {
        let made = device.new_indirect_command_buffer(&icb_desc(1), 1, 0);
        let made = made.is_some();
        if !made {
            println!("rt makes no indirect command buffer on this device: nil, its gap");
        }
        made
    }

    /// The state of `vertex` and `icb_fragment` on `device` into one `RGBA8Unorm` colour
    /// attachment, made for indirect command buffers where `flagged`.
    fn icb_state(device: &RtObj<RtDevice>, vertex: &str, flagged: bool) -> RtObj<RtRenderPipeline> {
        icb_state_writing(device, vertex, flagged, 0xf)
    }

    /// [`icb_state`], its attachment's colour write mask `write_mask`.
    fn icb_state_writing(
        device: &RtObj<RtDevice>,
        vertex: &str,
        flagged: bool,
        write_mask: u64,
    ) -> RtObj<RtRenderPipeline> {
        let vertex = function(device, ICB, vertex);
        let fragment = function(device, ICB, "icb_fragment");
        let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                write_mask,
                ..ColorAttachmentDesc::default()
            },
        )];
        desc.fields.support_indirect_command_buffers = flagged;
        let state = device.new_render_pipeline_state_full(&desc);
        state.expect("a render state").expect("a render state")
    }

    /// The buffers a kernel of [`ICB`] encodes commands of: for each of `colours`, a triangle over
    /// the whole of a target, (-1, -1), (3, -1), (-1, 3), as three `float4` positions, its three
    /// 16-bit indices and its colour as a `float4`.
    struct IcbScene {
        positions: RtObj<RtBuffer>,
        colours: RtObj<RtBuffer>,
        indices: RtObj<RtBuffer>,
    }

    impl IcbScene {
        fn new(device: &RtObj<RtDevice>, colours: &[[f32; 4]]) -> IcbScene {
            let floats = |values: &[f32]| -> Vec<u8> {
                values.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            let corner = [
                [-1.0f32, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0],
            ];
            let positions: Vec<f32> = (colours.iter())
                .flat_map(|_| corner.iter().flatten().copied())
                .collect();
            let indices: Vec<u8> = (0..3 * colours.len())
                .flat_map(|i| u16::try_from(i).expect("a 16-bit index").to_le_bytes())
                .collect();
            let colours: Vec<f32> = colours.iter().flatten().copied().collect();
            IcbScene {
                positions: shared(device, &floats(&positions)),
                colours: shared(device, &floats(&colours)),
                indices: shared(device, &indices),
            }
        }

        /// `count` threads of `kernel` encode commands 0 to `count` of `icb`, declared written,
        /// in a command buffer `made` that completes.
        fn encode(
            &self,
            (device, made): (&RtObj<RtDevice>, &RtObj<RtCommandBuffer>),
            kernel: &RtObj<RtComputePipeline>,
            icb: &RtObj<RtIcb>,
            count: u64,
        ) {
            let arguments = shared(device, &icb.gpu_resource_id().to_le_bytes());
            let encoder = made.compute_encoder();
            let encoder = encoder.expect("a compute encoder");
            let buffers = [
                Some(&arguments),
                Some(&self.positions),
                Some(&self.colours),
                Some(&self.indices),
            ];
            let declared = [Some(ResourceRef::Icb(icb))];
            let cmds = [
                ComputeCmd::SetComputePipelineState {
                    state: Some(kernel),
                },
                ComputeCmd::SetBuffers {
                    buffers: &buffers,
                    offsets: &[0; 4],
                    range: NsRange::new(0, 4),
                },
                ComputeCmd::UseResources {
                    resources: &declared,
                    usage: 2,
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(count, 1, 1),
                    threads_per_threadgroup: MtlSize::new(count, 1, 1),
                },
                ComputeCmd::EndEncoding,
            ];
            for cmd in cmds {
                encoder.encode(cmd).go_on();
            }
            assert_eq!(made.commit(), Ok(()));
            made.wait_until_completed();
            assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        }
    }

    /// The commands that set `state` and execute commands `location` to `location + length` of
    /// `icb`.
    fn executed<'a>(
        state: &'a RtObj<RtRenderPipeline>,
        icb: &'a RtObj<RtIcb>,
        (location, length): (u64, u64),
    ) -> Vec<RenderCmd<'a, RtPlatform>> {
        vec![
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(state),
            },
            RenderCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer: icb,
                execution_range: NsRange::new(location, length),
            },
        ]
    }

    /// Indirect command buffers are rt's (`super::super::icb`): a buffer of indexed draws alone, of
    /// plain draws alone, or of both, that inherit the pipeline state is made with Metal's answers,
    /// a kernel encodes its commands through its `gpuResourceID`, and an execution of a range the
    /// CPU gives or a buffer holds draws those commands with the encoder's pipeline state, the last
    /// drawn on top; an empty range draws nothing. A blit's reset of a command leaves it drawing
    /// nothing until a kernel encodes it again, and an optimize and a synchronize record nothing. A
    /// range past the commands, a range buffer's offset off a multiple of 4 or without 8 bytes
    /// after it, and an execution with no pipeline state set or in a compute encoder are Metal's
    /// refusals; a state made without `supportIndirectCommandBuffers` and a buffer of draws and
    /// dispatches together or of 32 vertex buffers are rt's gaps; a buffer of a resource index is
    /// unbuilt; each is counted and draws or makes nothing. Where rt runs no commands on the device
    /// the make answers nil, rt's gap, which the test prints and stops at.
    #[test]
    fn indirect_command_buffers_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let done = CommandBufferStatus::COMPLETED;
        let (metal, gap) = (RtRefusal::Refused.code(), RtRefusal::Gap.code());
        let unbuilt = Unbuilt::Icb.code();
        let before = (counted(metal), counted(gap), counted(unbuilt));
        let make = |desc: &IcbDesc, count: u64| device.new_indirect_command_buffer(desc, count, 0);
        let Some(icb) = make(&icb_desc(1), 2) else {
            assert_eq!(
                tokens(&device),
                None,
                "a device of the extension made no buffer"
            );
            assert_eq!(counted(gap), before.1 + 1);
            println!("rt makes no indirect command buffer on this device: nil, its gap");
            return;
        };
        assert_eq!(icb.size(), 2);
        assert_ne!(icb.gpu_resource_id(), 0);
        assert_eq!(icb.resource_index(), 0);
        let other = make(&icb_desc(1), 1).expect("a second buffer");
        assert!(other.unique_identifier() > icb.unique_identifier());

        // Plain draws alone are made, and so are plain and indexed draws together, and commands
        // that set their own pipeline state. Dispatches beside plain draws and 32 vertex buffers:
        // rt's gaps, nil. A resource index: unbuilt.
        let plain = IcbDesc {
            command_types: 1,
            ..icb_desc(1)
        };
        assert_eq!(make(&plain, 2).expect("a buffer of plain draws").size(), 2);
        let both = IcbDesc {
            command_types: 1 | DRAW_INDEXED,
            ..icb_desc(1)
        };
        let both = make(&both, 2).expect("a buffer of plain and indexed draws");
        assert_eq!(both.size(), 2);
        let dispatching = |command_types| IcbDesc {
            command_types,
            max_kernel_buffer_bind_count: 1,
            ..icb_desc(1)
        };
        let own_states = IcbDesc {
            inherit_pipeline_state: false,
            ..icb_desc(1)
        };
        let indexed = IcbDesc {
            resource_index: Some(0),
            ..icb_desc(1)
        };
        assert_eq!(make(&own_states, 2).expect("their own states").size(), 2);
        let dispatches = make(&dispatching(CONCURRENT_DISPATCH), 2);
        let dispatches = dispatches.expect("a buffer of dispatches");
        for desc in [dispatching(1 | CONCURRENT_DISPATCH), icb_desc(32)] {
            assert!(make(&desc, 2).is_none(), "{desc:?}");
            assert_eq!(
                super::super::icb::length(&device, &desc, 2),
                None,
                "{desc:?}"
            );
        }
        assert!(make(&indexed, 2).is_none());
        assert_eq!(counted(gap), before.1 + 2);
        assert_eq!(counted(unbuilt), before.2 + 1);

        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        // The texels of a pass of its own that clears the target to opaque red, then `cmds`.
        let drawn = |cmds| {
            assert_eq!(run(&made(), &pass(&target, 2), cmds), done);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);

        // Command 0 a green triangle over the target, command 1 a blue one.
        let scene = IcbScene::new(&device, &[[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]);
        let kernel = function(&device, ICB, "icb_encode");
        let kernel = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let kernel = kernel.expect("a compute state").expect("a compute state");
        scene.encode((&device, &made()), &kernel, &icb, 2);
        let state = &icb_state(&device, "icb_vertex", true);
        assert_eq!(drawn(executed(state, &icb, (0, 2))), every(blue));
        assert_eq!(drawn(executed(state, &icb, (0, 1))), every(green));
        assert_eq!(drawn(executed(state, &icb, (1, 1))), every(blue));
        assert_eq!(drawn(executed(state, &icb, (0, 0))), every(red));
        // A word no execution reads, then the ranges (0, 1) at byte 4 and (1, 1) at byte 12.
        let ranges = &shared(&device, &words(&[0xeeee_eeee, 0, 1, 1, 1]));
        let ranged = |offset: u64| {
            vec![
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(state),
                },
                RenderCmd::ExecuteCommandsIndirect {
                    indirect_commandbuffer: &icb,
                    indirect_range_buffer: ranges,
                    indirect_buffer_offset: offset,
                },
            ]
        };
        assert_eq!(drawn(ranged(4)), every(green));
        assert_eq!(drawn(ranged(12)), every(blue));
        assert_eq!(counted(metal), before.0);
        assert_eq!(counted(gap), before.1 + 2);

        // Metal's refusals: a range past the commands and one past 32 bits, a range buffer's
        // offset off a multiple of 4 and one 4 bytes before its end, no pipeline state set.
        assert_eq!(drawn(executed(state, &icb, (1, 2))), every(red));
        assert_eq!(drawn(executed(state, &icb, (u64::MAX, 2))), every(red));
        assert_eq!(drawn(ranged(2)), every(red));
        assert_eq!(drawn(ranged(16)), every(red));
        let unset = executed(state, &icb, (0, 2)).split_off(1);
        assert_eq!(drawn(unset), every(red));
        assert_eq!(counted(metal), before.0 + 5);
        // rt's gap: a state made without `supportIndirectCommandBuffers`.
        let unflagged = &icb_state(&device, "icb_vertex", false);
        assert_eq!(drawn(executed(unflagged, &icb, (0, 2))), every(red));
        assert_eq!(counted(gap), before.1 + 3);

        // A blit's reset of command 1, an optimize and a synchronize: command 0 draws alone.
        let blit = |cmds: Vec<BlitCmd<'_, RtPlatform>>| {
            let commands = made();
            let encoder = commands.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            // Each command answers refused exactly where rt counted its refusal.
            for cmd in cmds {
                let before = refusals();
                let answer = encoder.encode(cmd);
                let refused = refusals() - before;
                assert_eq!(answer.recorded(), refused == 0, "{answer:?}, {refused}");
            }
            assert_eq!(
                encoder.encode(BlitCmd::EndEncoding),
                crate::core::platform::Encoded::RECORDED
            );
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
            assert_eq!(commands.status(), done);
        };
        blit(vec![
            BlitCmd::ResetCommandsInBuffer {
                buffer: &icb,
                range: NsRange::new(1, 1),
            },
            BlitCmd::OptimizeIndirectCommandBuffer {
                indirect_command_buffer: &icb,
                range: NsRange::new(0, 2),
            },
            BlitCmd::SynchronizeResource {
                resource: Some(ResourceRef::Icb(&icb)),
            },
        ]);
        assert_eq!(drawn(executed(state, &icb, (0, 2))), every(green));
        assert_eq!(drawn(executed(state, &icb, (1, 1))), every(red));
        // A reset past the commands: Metal's refusal. A copy of command 0 over command 1.
        blit(vec![
            BlitCmd::ResetCommandsInBuffer {
                buffer: &icb,
                range: NsRange::new(1, 2),
            },
            BlitCmd::CopyIndirectCommandBuffer {
                source: &icb,
                source_range: NsRange::new(0, 1),
                destination: &icb,
                destination_index: 1,
            },
        ]);
        assert_eq!(counted(metal), before.0 + 6);
        assert_eq!(drawn(executed(state, &icb, (1, 1))), every(green));
        // The kernel encodes command 1 again.
        scene.encode((&device, &made()), &kernel, &icb, 2);
        assert_eq!(drawn(executed(state, &icb, (0, 2))), every(blue));

        // An execution of draws in a compute encoder, and of dispatches in this one: Metal's
        // refusals.
        assert_eq!(drawn(executed(state, &dispatches, (0, 1))), every(red));
        assert_eq!(counted(metal), before.0 + 7);
        let commands = made();
        let encoder = commands.compute_encoder();
        let encoder = encoder.expect("a compute encoder");
        let execution = ComputeCmd::ExecuteCommandsInBuffer {
            indirect_command_buffer: &icb,
            execution_range: NsRange::new(0, 2),
        };
        assert_eq!(
            encoder.encode(execution),
            crate::core::platform::Encoded::REFUSED
        );
        assert_eq!(
            encoder.encode(ComputeCmd::EndEncoding),
            crate::core::platform::Encoded::RECORDED
        );
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), done);
        assert_eq!(counted(metal), before.0 + 8);
        assert_eq!(counted(gap), before.1 + 3);
    }

    /// A blit's copy of commands from one indirect command buffer to another is rt's
    /// (`copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:`): each command of
    /// the range draws from its new place as it did from its own, with the executing encoder's
    /// pipeline state, and the destination's other commands stay as they were. The copies, resets
    /// and executions of a command buffer run in its order: a command reset before its copy
    /// arrives drawing nothing, one reset or encoded again after its copy leaves the copy as it
    /// was. A whole buffer of 300 commands is copied to its last. An empty range copies nothing. A
    /// range or a place past either buffer's commands, or past 32 bits, and a destination of other
    /// vertex bind counts are Metal's refusals, each counted, with nothing copied. Where rt
    /// makes no indirect command buffer on the device, the test prints so and stops.
    #[test]
    fn a_blit_copies_indirect_commands_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let make = |vertex: u64, count: u64| {
            let made = device.new_indirect_command_buffer(&icb_desc(vertex), count, 0);
            made.expect("a buffer")
        };
        if !makes_commands(&device) {
            return;
        }
        let done = CommandBufferStatus::COMPLETED;
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let state = &icb_state(&device, "icb_vertex", true);
        let texel = || {
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            assert!(texels.chunks(4).all(|t| t == &texels[..4]), "{texels:?}");
            [texels[0], texels[1], texels[2], texels[3]]
        };
        // The colour command `at` of `icb` draws over opaque red, which one that draws nothing
        // leaves.
        let draws = |icb: &RtObj<RtIcb>, at: u64| {
            assert_eq!(
                run(&made(), &pass(&target, 2), executed(state, icb, (at, 1))),
                done
            );
            texel()
        };
        let all = |icb: &RtObj<RtIcb>| -> Vec<[u8; 4]> {
            (0..icb.size()).map(|at| draws(icb, at)).collect()
        };
        // Encodes `cmds` into one blit encoder of `commands`; whether each was recorded.
        let blit = |commands: &RtObj<RtCommandBuffer>, cmds: Vec<BlitCmd<'_, RtPlatform>>| {
            let encoder = commands.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            let recorded: Vec<bool> = (cmds.into_iter())
                .map(|cmd| encoder.encode(cmd).recorded())
                .collect();
            let end = encoder.encode(BlitCmd::EndEncoding);
            assert_eq!(end, Encoded::RECORDED);
            recorded
        };
        let finish = |commands: &RtObj<RtCommandBuffer>| {
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
            assert_eq!(commands.status(), done);
        };
        fn copied<'a>(
            source: &'a RtObj<RtIcb>,
            (location, length): (u64, u64),
            destination: &'a RtObj<RtIcb>,
            destination_index: u64,
        ) -> BlitCmd<'a, RtPlatform> {
            BlitCmd::CopyIndirectCommandBuffer {
                source,
                source_range: NsRange::new(location, length),
                destination,
                destination_index,
            }
        }
        fn reset(icb: &RtObj<RtIcb>, location: u64, length: u64) -> BlitCmd<'_, RtPlatform> {
            BlitCmd::ResetCommandsInBuffer {
                buffer: icb,
                range: NsRange::new(location, length),
            }
        }
        let kernel = function(&device, ICB, "icb_encode");
        let kernel = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let kernel = kernel.expect("a compute state").expect("a compute state");
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);
        let (yellow, white) = ([255, 255, 0, 255], [255, 255, 255, 255]);
        let scene = IcbScene::new(
            &device,
            &[
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
        );
        let source = make(1, 4);
        scene.encode((&device, &made()), &kernel, &source, 4);
        assert_eq!(all(&source), [green, blue, yellow, white]);

        // Two commands of the source into the middle of a buffer of commands that draw nothing.
        let other = make(1, 6);
        let commands = made();
        let recorded = blit(
            &commands,
            vec![reset(&other, 0, 6), copied(&source, (1, 2), &other, 2)],
        );
        assert_eq!(recorded, [true, true]);
        finish(&commands);
        assert_eq!(all(&other), [red, red, blue, yellow, red, red]);

        // In one command buffer's order: a copy, a reset of its source, a copy of the command
        // reset over one that drew, and, in a later encoder, a copy that the pass after it draws.
        let commands = made();
        let recorded = blit(
            &commands,
            vec![
                copied(&source, (0, 1), &other, 5),
                reset(&source, 0, 1),
                copied(&source, (0, 1), &other, 3),
            ],
        );
        assert_eq!(recorded, [true; 3]);
        assert_eq!(
            blit(&commands, vec![copied(&source, (3, 1), &other, 0)]),
            [true]
        );
        let cmds = executed(state, &other, (0, 1));
        assert_eq!(run(&commands, &pass(&target, 2), cmds), done);
        assert_eq!(texel(), white);
        let held = [white, red, blue, red, red, green];
        assert_eq!(all(&other), held);
        assert_eq!(all(&source), [red, blue, yellow, white]);

        // The source encoded again: the copies stay.
        scene.encode((&device, &made()), &kernel, &source, 4);
        assert_eq!(all(&other), held);

        // Nothing copied: an empty range, recorded; each of the others Metal's refusal, counted.
        let commands = made();
        let nothing = vec![
            copied(&source, (0, 0), &other, 1),
            copied(&source, (4, 0), &other, 6),
        ];
        assert_eq!(blit(&commands, nothing), [true, true]);
        // Buffers of other bind counts than the source's: two vertex buffers a command, and two
        // fragment buffers.
        let wide = make(2, 6);
        let made_deep = device.new_indirect_command_buffer(
            &IcbDesc {
                max_fragment_buffer_bind_count: 2,
                ..icb_desc(1)
            },
            6,
            0,
        );
        let deep = made_deep.expect("a buffer");
        let metal = RtRefusal::Refused.code();
        let before = (counted(metal), refusals());
        let refused = vec![
            copied(&source, (3, 2), &other, 0),
            copied(&source, (0, 2), &other, 5),
            copied(&source, (0, 1), &other, 6),
            copied(&source, (1 << 32, 1), &other, 1),
            copied(&source, (0, 1), &other, (1 << 32) + 1),
            copied(&source, (u64::MAX, 2), &other, 1),
            copied(&source, (0, 1), &wide, 0),
            copied(&wide, (0, 1), &other, 1),
            copied(&source, (0, 1), &deep, 0),
            copied(&deep, (0, 1), &other, 1),
        ];
        assert_eq!(blit(&commands, refused), [false; 10]);
        assert_eq!((counted(metal), refusals()), (before.0 + 10, before.1 + 10));
        finish(&commands);
        assert_eq!(all(&other), held);

        // Within one buffer, over commands the copy also reads: each is written as it stood
        // before the copy, as Metal writes them (measured: an M3 Max under macOS 27), whether the
        // commands move up by one or down by two.
        let (cyan, magenta) = ([0, 255, 255, 255], [255, 0, 255, 255]);
        let scene = IcbScene::new(
            &device,
            &[
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0, 1.0],
                [1.0, 0.0, 1.0, 1.0],
            ],
        );
        for (range, to, moved) in [
            ((0, 5), 1, [green, green, blue, yellow, white, cyan]),
            ((2, 4), 0, [yellow, white, cyan, magenta, cyan, magenta]),
        ] {
            let one = make(1, 6);
            scene.encode((&device, &made()), &kernel, &one, 6);
            assert_eq!(all(&one), [green, blue, yellow, white, cyan, magenta]);
            let commands = made();
            assert_eq!(blit(&commands, vec![copied(&one, range, &one, to)]), [true]);
            finish(&commands);
            assert_eq!(all(&one), moved, "{range:?} to {to}");
        }

        // Every command of a larger buffer, its last drawn on top.
        let mut colours = vec![[0.0, 1.0, 0.0, 1.0]; 300];
        colours[299] = [0.0, 0.0, 1.0, 1.0];
        let (many, into) = (make(1, 300), make(1, 300));
        let scene = IcbScene::new(&device, &colours);
        scene.encode((&device, &made()), &kernel, &many, 300);
        let commands = made();
        assert_eq!(
            blit(&commands, vec![copied(&many, (0, 300), &into, 0)]),
            [true]
        );
        finish(&commands);
        assert_eq!(
            run(&made(), &pass(&target, 2), executed(state, &into, (0, 300))),
            done
        );
        assert_eq!(texel(), blue);
        assert_eq!([0, 149, 298].map(|at| draws(&into, at)), [green; 3]);
    }

    /// The most slot words of a vertex function of many slots that rt's push range holds: it reads
    /// the slots past them from its command's record.
    const PUSHED_VERTEX_SLOTS: u32 = 24;

    /// Commands of 24 to 30 buffer slots (`icb_vertex_23` to `icb_vertex_29`, and the fragment
    /// function's one), each executed on its own, draw, those of more slots than rt's push range
    /// holds ([`PUSHED_VERTEX_SLOTS`]) too. A slot word the range holds takes a token of the
    /// device's, and an execution three more: where they pass the device's
    /// `maxIndirectCommandsTokenCount` it is rt's gap (`IndirectCommandBuffers` of `Tokens`),
    /// which draws nothing and is counted. A device that runs the commands as indirect draws over
    /// their records takes no tokens, and all of them draw.
    #[test]
    fn an_execution_of_every_slot_draws_where_the_device_has_the_tokens_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let Some(tokens) = tokens(&device) else {
            println!("no indirect command tokens on this device: no bound to measure");
            return;
        };
        let gap = RtRefusal::Gap.code();
        let made_icb = device.new_indirect_command_buffer(&icb_desc(29), 1, 0);
        let icb = made_icb.expect("a buffer of 29 vertex buffers");
        let scene = IcbScene::new(&device, &[[0.0, 1.0, 0.0, 1.0]]);
        let kernel = function(&device, ICB, "icb_encode_wide");
        let kernel = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let kernel = kernel.expect("a compute state").expect("a compute state");
        scene.encode((&device, &made()), &kernel, &icb, 1);
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let kinds = ["DrawInput", "Tokens"].map(|kind| format!("IndirectCommandBuffers-{kind}"));
        let named = || (kinds.each_ref()).map(|name| crate::rt_platform::diag::gaps_named(name));
        let (mut seen, mut wanted) = (Vec::new(), Vec::new());
        for vertex in 23..=29u32 {
            let slots = vertex + 1;
            let state = icb_state(&device, &format!("icb_vertex_{vertex}"), true);
            let before = (counted(gap), named());
            let cmds = executed(&state, &icb, (0, 1));
            assert_eq!(
                run(&made(), &pass(&target, 2), cmds),
                CommandBufferStatus::COMPLETED
            );
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            let after = named();
            let drawn = texels.chunks(4).all(|texel| texel == [0, 255, 0, 255]);
            let red = texels.chunks(4).all(|texel| texel == [255, 0, 0, 255]);
            let kinds = [after[0] - before.1[0], after[1] - before.1[1]];
            seen.push((slots, drawn, red, counted(gap) - before.0, kinds));
            let words = vertex.min(PUSHED_VERTEX_SLOTS) + 1;
            let fits = words + 3 <= tokens;
            wanted.push((slots, fits, !fits, u64::from(!fits), [0, u64::from(!fits)]));
        }
        // Each: slots, drawn, nothing drawn, gaps, and gaps of DrawInput and of Tokens.
        println!("{tokens} tokens: {seen:?}");
        assert_eq!(seen, wanted, "{tokens} tokens");
    }

    /// Encodes `cmds`, in order, into command `index` of `icb` from the CPU.
    fn encoded_by_cpu<const N: usize>(
        icb: &RtObj<RtIcb>,
        index: u64,
        cmds: [IcbRenderCmd<'_, RtPlatform>; N],
    ) {
        let command = icb.render_command(index);
        let command = command.expect("a command of the buffer's");
        for cmd in cmds {
            command.encode(cmd);
        }
    }

    /// The CPU's encodes of an indirect command buffer's commands (`indirectRenderCommandAtIndex:`)
    /// draw what they set for the command buffers committed after them: a plain draw from its
    /// vertex start, an indexed draw of either index type from its index buffer's offset at its
    /// base vertex, each with the buffers bound at their offsets. An encode of one field leaves
    /// what a kernel encoded of the rest. A command's `reset` and the buffer's `resetWithRange:`
    /// leave the commands they name drawing nothing, their buffers unbound, and no other; a
    /// command reset draws again once it is encoded again. A draw draws the primitive type its
    /// call names: a triangle strip, plain and indexed. Refused, each counted: a draw of a
    /// primitive type Metal has none of, one of no index buffer, of indices at an odd byte or of a
    /// value past 32 bits, after which the command draws nothing; a pipeline state and a buffer
    /// past the descriptor's bind count, after which it draws as before; a
    /// command or a range past the buffer's; an attribute stride other than the static one, of a
    /// buffer made without `supportDynamicAttributeStride`, the slot as it was. A command's barrier
    /// begins an execution of its own on the device, and a cleared one none. Where rt makes no
    /// indirect command buffer on the device, the test prints so and stops.
    #[test]
    fn the_cpu_encodes_indirect_draws_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        if !makes_commands(&device) {
            return;
        }
        let desc = IcbDesc {
            command_types: 1 | DRAW_INDEXED,
            ..icb_desc(1)
        };
        let icb = device.new_indirect_command_buffer(&desc, 4, 0);
        let icb = &icb.expect("a buffer of the draws");
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let state = &icb_state(&device, "icb_vertex", true);
        // The colour that commands `at` to `at + count` leave on the whole target, in a pass that
        // clears it to opaque red, which commands that draw nothing leave.
        let drawn = |at: u64, count: u64| {
            let cmds = executed(state, icb, (at, count));
            assert_eq!(
                run(&made(), &pass(&target, 2), cmds),
                CommandBufferStatus::COMPLETED
            );
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            let first = [texels[0], texels[1], texels[2], texels[3]];
            assert!(texels.chunks(4).all(|texel| texel == first), "{texels:?}");
            first
        };
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);
        let codes = [
            RtRefusal::Refused.code(),
            RtRefusal::Gap.code(),
            Unbuilt::Icb.code(),
        ];
        let start = codes.map(counted);
        // How many of Metal's refusals, rt's gaps and the unbuilt were counted since `start`.
        let since = || -> [u64; 3] { std::array::from_fn(|i| counted(codes[i]) - start[i]) };

        // Vertices 0 to 2 at (0, 0), which draw no pixel, then 3 to 5 a triangle over the target.
        let floats =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut corners = vec![0.0f32; 12];
        for (x, y) in [(-1.0, -1.0), (3.0, -1.0), (-1.0, 3.0)] {
            corners.extend([x, y, 0.0, 1.0]);
        }
        let positions = &shared(&device, &floats(&corners));
        let colours = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0];
        let colours = &shared(&device, &floats(&colours));
        // Indices 0, 0, 0, then 0, 1, 2: 16-bit ones, and 32-bit ones.
        let listed = [0u16, 0, 0, 0, 1, 2];
        let shorts: Vec<u8> = listed.iter().flat_map(|i| i.to_le_bytes()).collect();
        let shorts = &shared(&device, &shorts);
        let longs = &shared(&device, &words(&listed.map(u32::from)));

        let vertices = |offset: u64| IcbRenderCmd::SetVertexBuffer {
            buffer: Some(positions),
            offset,
            index: 0,
        };
        // Green at byte 0, blue at byte 16.
        let colour = |offset: u64| IcbRenderCmd::SetFragmentBuffer {
            buffer: Some(colours),
            offset,
            index: 0,
        };
        let plain = |primitive_type: u64, vertex_start: u64| IcbRenderCmd::DrawPrimitives {
            primitive_type,
            vertex_start,
            vertex_count: 3,
            instance_count: 1,
            base_instance: 0,
        };
        let indexed = |(index_type, index_buffer), index_buffer_offset: u64, base_vertex: i64| {
            IcbRenderCmd::DrawIndexedPrimitives {
                primitive_type: TRIANGLE,
                index_count: 3,
                index_type,
                index_buffer,
                index_buffer_offset,
                instance_count: 1,
                base_vertex,
                base_instance: 0,
            }
        };
        let (short, long) = ((0, Some(shorts)), (1, Some(longs)));

        // Commands no one encoded draw nothing. A plain draw from vertex 3 and one from vertex 0
        // of the positions 3 vertices on; then the draw from vertex 0 of all of them: no pixel.
        assert_eq!(drawn(0, 4), red);
        encoded_by_cpu(icb, 0, [vertices(0), colour(0), plain(TRIANGLE, 3)]);
        assert_eq!(drawn(0, 1), green);
        encoded_by_cpu(icb, 0, [vertices(48), plain(TRIANGLE, 0)]);
        assert_eq!(drawn(0, 1), green);
        encoded_by_cpu(icb, 0, [vertices(0)]);
        assert_eq!(drawn(0, 1), red);
        encoded_by_cpu(icb, 0, [plain(TRIANGLE, 3)]);
        // Indexed draws of the indices 0, 1, 2 at base vertex 3; at base vertex 0, and of the
        // indices 0, 0, 0: no pixel. A command's plain draw is replaced by its indexed one, and
        // back.
        encoded_by_cpu(icb, 1, [vertices(0), colour(16), indexed(short, 6, 3)]);
        assert_eq!(drawn(1, 1), blue);
        encoded_by_cpu(icb, 1, [indexed(short, 6, 0)]);
        assert_eq!(drawn(1, 1), red);
        encoded_by_cpu(icb, 1, [indexed(short, 0, 3)]);
        assert_eq!(drawn(1, 1), red);
        encoded_by_cpu(icb, 1, [plain(TRIANGLE, 3)]);
        assert_eq!(drawn(1, 1), blue);
        encoded_by_cpu(icb, 1, [indexed(long, 12, 3)]);
        assert_eq!(drawn(1, 1), blue);
        // Both, in their order.
        assert_eq!(drawn(0, 2), blue);
        assert_eq!(drawn(0, 4), blue);

        // A kernel encodes commands 2 and 3 with green and blue; the CPU binds command 3 the
        // green alone, which draws the kernel's draw with it.
        let scene = IcbScene::new(
            &device,
            &[
                [1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
        );
        let kernel = function(&device, ICB, "icb_encode");
        let kernel = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let kernel = kernel.expect("a compute state").expect("a compute state");
        scene.encode((&device, &made()), &kernel, icb, 4);
        assert_eq!((drawn(2, 1), drawn(3, 1)), (green, blue));
        encoded_by_cpu(icb, 3, [colour(0)]);
        assert_eq!(drawn(3, 1), green);

        // The CPU encodes all four again: green, blue, green, blue.
        let encode_all = || {
            for (index, at) in [(0, 0), (1, 16), (2, 0), (3, 16)] {
                encoded_by_cpu(icb, index, [vertices(0), colour(at), plain(TRIANGLE, 3)]);
            }
        };
        let each = || [0, 1, 2, 3].map(|index| drawn(index, 1));
        encode_all();
        assert_eq!(each(), [green, blue, green, blue]);
        // Command 1 reset; its draw alone, its buffers unbound, draws no pixel; encoded whole, it
        // draws again.
        encoded_by_cpu(icb, 1, [IcbRenderCmd::Reset]);
        assert_eq!(each(), [green, red, green, blue]);
        encoded_by_cpu(icb, 1, [plain(TRIANGLE, 3)]);
        assert_eq!(drawn(1, 1), red);
        encoded_by_cpu(icb, 1, [vertices(0), colour(16)]);
        assert_eq!(drawn(1, 1), blue);
        // Commands 1 and 2 reset as a range, then command 2 encoded again; an empty range resets
        // nothing.
        icb.reset_with_range(1, 2);
        assert_eq!(each(), [green, red, red, blue]);
        encoded_by_cpu(icb, 2, [vertices(0), colour(16), indexed(short, 6, 3)]);
        assert_eq!(each(), [green, red, blue, blue]);
        icb.reset_with_range(0, 0);
        assert_eq!(drawn(0, 1), green);
        // Reset and encoded again with no execution between, and the other way round.
        encoded_by_cpu(icb, 0, [IcbRenderCmd::Reset, vertices(0), colour(16)]);
        encoded_by_cpu(icb, 0, [plain(TRIANGLE, 3)]);
        encoded_by_cpu(icb, 3, [vertices(0), IcbRenderCmd::Reset]);
        assert_eq!(each(), [blue, red, blue, red]);
        assert_eq!(since(), [0, 0, 0], "nothing refused");

        // A strip of four corners covers the target, which a triangle of the first three does not,
        // and so does an indexed one.
        let quad = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]];
        let quad = quad.map(|[x, y]| [x, y, 0.0, 1.0]);
        let quad = &shared(&device, &floats(quad.as_flattened()));
        let order = [0u16, 1, 2, 3].map(u16::to_le_bytes);
        let order = &shared(&device, order.as_flattened());
        let corners = || IcbRenderCmd::SetVertexBuffer {
            buffer: Some(quad),
            offset: 0,
            index: 0,
        };
        let strip = IcbRenderCmd::DrawPrimitives {
            primitive_type: TRIANGLE_STRIP,
            vertex_start: 0,
            vertex_count: 4,
            instance_count: 1,
            base_instance: 0,
        };
        encoded_by_cpu(icb, 0, [corners(), colour(0), strip]);
        assert_eq!(drawn(0, 1), green);
        assert_eq!(since(), [0, 0, 0], "nothing refused");
        let strip = IcbRenderCmd::DrawIndexedPrimitives {
            primitive_type: TRIANGLE_STRIP,
            index_count: 4,
            index_type: 0,
            index_buffer: Some(order),
            index_buffer_offset: 0,
            instance_count: 1,
            base_vertex: 0,
            base_instance: 0,
        };
        encoded_by_cpu(icb, 0, [corners(), colour(16), strip]);
        assert_eq!(drawn(0, 1), blue);
        assert_eq!(since(), [0, 0, 0], "nothing refused");
        // Metal's refusals, each over a draw of the command's that drew: the command then draws
        // nothing.
        let refused = [
            ("primitive type 9", plain(9, 3)),
            ("vertex 2^32", plain(TRIANGLE, 1 << 32)),
            ("no index buffer", indexed((0, None), 0, 3)),
            ("indices at an odd byte", indexed(short, 7, 3)),
            ("base vertex 2^31", indexed(short, 6, 1 << 31)),
        ];
        let mut metal = refused.len().to_u64();
        for (what, draw) in refused {
            encode_all();
            encoded_by_cpu(icb, 0, [draw]);
            assert_eq!(drawn(0, 1), red, "{what}");
        }
        assert_eq!(since(), [metal, 0, 0]);
        // A pipeline state, and buffers past the one vertex and the one fragment slot: Metal's,
        // and the command draws as before.
        encode_all();
        let refused = [
            IcbRenderCmd::SetRenderPipelineState {
                pipeline_state: Some(state),
            },
            IcbRenderCmd::SetVertexBuffer {
                buffer: Some(positions),
                offset: 0,
                index: 1,
            },
            IcbRenderCmd::SetFragmentBuffer {
                buffer: Some(colours),
                offset: 0,
                index: 1,
            },
        ];
        metal += refused.len().to_u64();
        encoded_by_cpu(icb, 0, refused);
        assert_eq!(drawn(0, 1), green);
        assert_eq!(since(), [metal, 0, 0]);
        // Commands and a range past the buffer's four, whose commands stay as they were; and a
        // compute command, which no buffer of draws has.
        for index in [4, 1 << 32, u64::MAX] {
            assert!(icb.render_command(index).is_none(), "{index}");
        }
        for (location, length) in [(3, 2), (0, u64::MAX)] {
            icb.reset_with_range(location, length);
        }
        assert!(icb.compute_command(0).is_none());
        metal += 6;
        assert_eq!(each(), [green, blue, green, blue]);
        assert_eq!(since(), [metal, 0, 0]);

        // The static attribute stride binds as no stride does. Another stride is Metal's refusal,
        // the buffer made to take none.
        let strided = |stride: u64| IcbRenderCmd::SetVertexBufferAttributeStride {
            buffer: Some(positions),
            offset: 0,
            stride,
            index: 0,
        };
        encoded_by_cpu(icb, 1, [strided(u64::MAX)]);
        assert_eq!(drawn(1, 1), blue);
        assert_eq!(since(), [metal, 0, 0]);
        encoded_by_cpu(icb, 2, [strided(16)]);
        assert_eq!(drawn(2, 1), green);
        assert_eq!(since(), [metal + 1, 0, 0]);

        // The four commands are one execution on the device, and two with a barrier on command 1.
        let runs = |what: &str| {
            let runs = || device.rt().counters().metrics().indirect_state_runs;
            let before = runs();
            assert_eq!(drawn(0, 4), blue, "{what}");
            runs() - before
        };
        assert_eq!(runs("no barrier"), 0);
        encoded_by_cpu(icb, 1, [IcbRenderCmd::SetBarrier]);
        assert_eq!(runs("a barrier"), 2);
        encoded_by_cpu(icb, 1, [IcbRenderCmd::ClearBarrier]);
        assert_eq!(runs("the barrier cleared"), 0);
        assert_eq!(each(), [green, blue, green, blue]);
        assert_eq!(since(), [metal + 1, 0, 0]);
    }

    /// A command of a buffer made with `supportDynamicAttributeStride` draws a state whose vertex
    /// layout's stride is set per bind (`MTLBufferLayoutStrideDynamic`) at the stride the CPU binds
    /// its vertex buffer with, and at a stride of 0 after a plain bind, where the triangle covers
    /// no pixel. A save reads the stride of the command, and a load sets it again on a buffer
    /// made again. Where rt makes no indirect command buffer on the device, the test prints
    /// so and stops.
    #[test]
    fn an_indirect_draw_fetches_at_the_stride_of_its_bind_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        if !makes_commands(&device) {
            return;
        }
        let fixed = IcbDesc {
            command_types: 1,
            ..icb_desc(1)
        };
        let desc = IcbDesc {
            support_dynamic_attribute_stride: true,
            ..fixed
        };
        assert!(device.indirect_command_buffer_length(&fixed, 1).is_some());
        assert!(device.indirect_command_buffer_length(&desc, 1).is_some());
        let icb = device.new_indirect_command_buffer(&desc, 1, 0);
        let icb = &icb.expect("a buffer of strides");
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let color = function(&device, COLOR, "render_color");
        let state = &vdesc_state_with(&device, &color, u64::MAX, |desc| {
            desc.support_indirect_command_buffers = true;
        });
        let buffer = &triangle(&device);
        // The colour the command leaves on the whole target, cleared to opaque red, once `bind`
        // and a draw of the triangle are encoded.
        let drawn = |bind| {
            let draw = IcbRenderCmd::DrawPrimitives {
                primitive_type: TRIANGLE,
                vertex_start: 0,
                vertex_count: 3,
                instance_count: 1,
                base_instance: 0,
            };
            encoded_by_cpu(icb, 0, [bind, draw]);
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            assert_eq!(
                run(&made, &pass(&target, 2), executed(state, icb, (0, 1))),
                CommandBufferStatus::COMPLETED
            );
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            let first = [texels[0], texels[1], texels[2], texels[3]];
            assert!(texels.chunks(4).all(|texel| texel == first), "{texels:?}");
            first
        };
        let strided = |stride: u64| IcbRenderCmd::SetVertexBufferAttributeStride {
            buffer: Some(buffer),
            offset: 0,
            stride,
            index: 0,
        };
        let plain = || IcbRenderCmd::SetVertexBuffer {
            buffer: Some(buffer),
            offset: 0,
            index: 0,
        };
        let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);
        let before = refusals();
        assert_eq!(drawn(strided(12)), green);
        assert_eq!(drawn(plain()), red);
        assert_eq!(drawn(strided(12)), green);
        let kept = [KeptCommands {
            first: 0,
            count: 1,
            pipeline: 0,
            draw: None,
            strides: vec![12],
            barrier: false,
            compute: None,
        }];
        let read = |icb| device.kept_commands(icb, &NO_STATES).expect("read");
        assert_eq!(read(icb), kept);
        let again = device.new_indirect_command_buffer(&desc, 1, 0);
        let again = &again.expect("a buffer of strides");
        assert!(read(again).is_empty());
        let set = device.keep_commands_again(again, &kept, &NO_STATES);
        assert_eq!(set, Ok(()));
        assert_eq!(read(again), kept);
        assert_eq!(refusals(), before, "nothing refused");
    }

    /// An indirect command buffer of no commands is made, as Metal makes one: its size is 0, its
    /// executions over no commands and over a range a buffer holds, which names commands it has
    /// not, draw nothing, and the save of a VM reads that nothing was set of its commands, which a
    /// load sets again. Nothing is refused. Where rt makes no indirect command buffer on the
    /// device, the test prints so and stops.
    #[test]
    fn an_indirect_command_buffer_of_no_commands_draws_nothing_and_is_kept_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        if !makes_commands(&device) {
            return;
        }
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let state = &icb_state(&device, "icb_vertex", true);
        let range = &shared(&device, &words(&[0, 2]));
        let before = refusals();
        for inherit_pipeline_state in [true, false] {
            let desc = IcbDesc {
                inherit_pipeline_state,
                ..icb_desc(1)
            };
            assert!(device.indirect_command_buffer_length(&desc, 0).is_some());
            let icb = device.new_indirect_command_buffer(&desc, 0, 0);
            let icb = icb.expect("a buffer of no commands");
            assert_eq!(icb.size(), 0);
            assert_ne!(icb.gpu_resource_id(), 0);
            let mut cmds = executed(state, &icb, (0, 0));
            cmds.push(RenderCmd::ExecuteCommandsIndirect {
                indirect_commandbuffer: &icb,
                indirect_range_buffer: range,
                indirect_buffer_offset: 0,
            });
            let made = queue.command_buffer().expect("a command buffer");
            assert_eq!(
                run(&made, &pass(&target, 2), cmds),
                CommandBufferStatus::COMPLETED
            );
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            assert!(texels.chunks(4).all(|texel| texel == [255, 0, 0, 255]));
            let kept = device.kept_commands(&icb, &NO_STATES).expect("read");
            assert!(kept.is_empty());
            assert_eq!(device.keep_commands_again(&icb, &kept, &NO_STATES), Ok(()));
        }
        assert_eq!(refusals(), before, "nothing refused");
    }

    /// A command of an indirect command buffer is its buffers' addresses, and nothing keeps the
    /// buffers for it. A draw whose vertex and fragment buffers were released before the execution
    /// completes with no error and reads their last bytes, as an Intel UHD Graphics 630 and an M3
    /// Max do (docs/graphics-kext/dgpu-oracle.md, Q15). The buffers lie in a heap that stays, so
    /// their memory does too: a read at an address whose memory is gone can fault, which this does
    /// not ask of the GPU. Where rt makes no indirect command buffer on the device, the test
    /// prints so and stops.
    #[test]
    fn an_indirect_draw_reads_its_released_buffers_last_bytes_on_vulkan() {
        const CORNERS: u64 = 0;
        const COLOUR: u64 = 0x1000;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        if !makes_commands(&device) {
            return;
        }
        let desc = IcbDesc {
            command_types: 1,
            ..icb_desc(1)
        };
        let icb = device.new_indirect_command_buffer(&desc, 1, 0);
        let icb = icb.expect("a buffer of plain draws");
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let state = icb_state(&device, "icb_vertex", true);
        // The colour the command leaves on the whole target, cleared to opaque red.
        let drawn = || {
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            assert_eq!(
                run(&made, &pass(&target, 2), executed(&state, &icb, (0, 1))),
                CommandBufferStatus::COMPLETED
            );
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            let first = [texels[0], texels[1], texels[2], texels[3]];
            assert!(texels.chunks(4).all(|texel| texel == first), "{texels:?}");
            first
        };
        let heap = device.new_heap(&HeapDesc {
            size: 0x4000,
            // MTLHeapTypePlacement.
            heap_type: 1,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
        });
        let heap = heap.heap.expect("a Shared heap");
        let placed = |offset: u64, values: &[f32]| -> RtObj<RtBuffer> {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buffer = heap.new_buffer_of_length(bytes.len().to_u64(), 0, offset);
            let buffer = buffer.expect("a buffer in the heap");
            // SAFETY: the Shared buffer's contents are mapped, as long as `bytes`, and no command
            // buffer in flight reads them.
            unsafe {
                let at = buffer.contents().as_ptr::<u8>();
                at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            buffer
        };
        let corners = [
            [-1.0f32, -1.0, 0.0, 1.0],
            [3.0, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ];
        let positions = placed(CORNERS, corners.as_flattened());
        let green = placed(COLOUR, &[0.0, 1.0, 0.0, 1.0]);
        encoded_by_cpu(
            &icb,
            0,
            [
                IcbRenderCmd::SetVertexBuffer {
                    buffer: Some(&positions),
                    offset: 0,
                    index: 0,
                },
                IcbRenderCmd::SetFragmentBuffer {
                    buffer: Some(&green),
                    offset: 0,
                    index: 0,
                },
                IcbRenderCmd::DrawPrimitives {
                    primitive_type: TRIANGLE,
                    vertex_start: 0,
                    vertex_count: 3,
                    instance_count: 1,
                    base_instance: 0,
                },
            ],
        );
        assert_eq!(drawn(), [0, 255, 0, 255], "both buffers alive");
        drop((positions, green));
        assert_eq!(drawn(), [0, 255, 0, 255], "both released");
    }

    /// A vertex function encodes triangle strips in an encoder that declares no indirect command
    /// buffer, as where a residency set holds theirs: the encoder declares those its queue's process
    /// holds, asked once, and the draw goes again, sent alone or in a run, with no refusal counted.
    /// The commands then draw as strips, with the states the CPU gave them. Where the process holds
    /// none, or the queue is of none, the draw is rt's gap, counted once, and encodes nothing. Where
    /// rt makes no indirect command buffer on the device, the test prints so and stops.
    #[test]
    fn a_draw_encodes_into_a_buffer_its_encoder_does_not_declare_on_vulkan() {
        use crate::core::platform::icb::LiveCommands;
        use crate::rt_platform::icb::DECLARED_CODE;
        use std::sync::atomic::Ordering;
        const DRAWS: &[u8] = include_bytes!("../../../../tests/shaders/icb_vertex_draws.metallib");

        /// A process that holds `held`, and how often it was asked.
        struct Process {
            held: Vec<RtObj<RtIcb>>,
            asked: AtomicUsize,
        }
        impl LiveCommands<RtPlatform> for Process {
            fn live_commands(&self) -> Vec<RtObj<RtIcb>> {
                self.asked.fetch_add(1, Ordering::SeqCst);
                self.held.iter().map(Handle::clone_ref).collect()
            }
        }

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        if !makes_commands(&device) {
            return;
        }
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        // Every channel written, and blue alone (`MTLColorWriteMaskBlue`).
        let every = icb_state(&device, "icb_vertex", true);
        let blues = icb_state_writing(&device, "icb_vertex", true, 2);
        let giving = {
            let vertex = function(&device, DRAWS, "icb_vertex_draws");
            let fragment = function(&device, ICB, "icb_fragment");
            let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
            desc.fields.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: 70,
                    ..ColorAttachmentDesc::default()
                },
            )];
            let state = device.new_render_pipeline_state_full(&desc);
            state.expect("a render state").expect("a render state")
        };
        let floats =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let corners = [
            -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
        ];
        let positions = shared(&device, &floats(&corners));
        let colours = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0];
        let colours = shared(&device, &floats(&colours));
        let gap = RtRefusal::Gap.code();
        let (red, green, magenta) = ([255, 0, 0, 255], [0, 255, 0, 255], [255, 0, 255, 255]);

        for (batch, holds) in [
            (false, Some(true)),
            (true, Some(true)),
            (false, Some(false)),
            (true, Some(false)),
            (false, None),
        ] {
            let what = format!("batch {batch}, the process holds the buffer: {holds:?}");
            // Three commands with no draw yet, which would cover the target with one triangle.
            let own = IcbDesc {
                command_types: 1,
                inherit_pipeline_state: false,
                ..icb_desc(1)
            };
            let icb = device.new_indirect_command_buffer(&own, 3, 0);
            let icb = icb.expect("a buffer of the draws");
            for (index, state, offset) in [(0, &every, 0), (1, &blues, 16), (2, &every, 0)] {
                let cmds = [
                    IcbRenderCmd::SetRenderPipelineState {
                        pipeline_state: Some(state),
                    },
                    IcbRenderCmd::SetVertexBuffer {
                        buffer: Some(&positions),
                        offset: 0,
                        index: 0,
                    },
                    IcbRenderCmd::SetFragmentBuffer {
                        buffer: Some(&colours),
                        offset,
                        index: 0,
                    },
                ];
                encoded_by_cpu(&icb, index, cmds);
            }
            let argument = shared(&device, &icb.gpu_resource_id().to_le_bytes());
            let process = Arc::new(Process {
                held: Vec::from_iter((holds == Some(true)).then(|| icb.clone_ref())),
                asked: AtomicUsize::new(0),
            });
            let queue = device.new_command_queue().expect("a command queue");
            if holds.is_some() {
                let process: Arc<dyn LiveCommands<RtPlatform>> = Arc::clone(&process) as _;
                queue.runs_for(Arc::downgrade(&process));
            }
            let made = || queue.command_buffer().expect("a command buffer");

            let (gaps, declared) = (counted(gap), counted(DECLARED_CODE));
            let commands = made();
            let encoder = commands.render_encoder(&pass(&target, 2));
            let encoder = encoder.expect("a render encoder");
            let set = [
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&giving),
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&argument),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::SetFragmentBuffer {
                    buffer: Some(&colours),
                    offset: 0,
                    index: 0,
                },
            ];
            for cmd in set {
                assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
            }
            let draw = Draw {
                primitive_type: TRIANGLE,
                vertices: Vertices::Run { start: 0, count: 3 },
                instances: Instances::One,
            };
            let answer = match batch {
                true => encoder.encode_run(&[RunCmd::Draw(draw)]),
                false => encoder.encode(RenderCmd::Draw(draw)),
            };
            assert_eq!(encoder.encode(RenderCmd::EndEncoding), Encoded::RECORDED);
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
            assert_eq!(commands.status(), CommandBufferStatus::COMPLETED, "{what}");

            let drew = holds == Some(true);
            let wanted = match drew {
                true => Encoded::RECORDED,
                false => Encoded::REFUSED,
            };
            assert_eq!(answer, wanted, "{what}");
            let counts = (counted(gap) - gaps, counted(DECLARED_CODE) - declared);
            assert_eq!(counts, (u64::from(!drew), u64::from(drew)), "{what}");
            let asked = process.asked.load(Ordering::SeqCst);
            assert_eq!(asked, usize::from(holds.is_some()), "{what}");

            let drawn = |at| {
                let execute = RenderCmd::ExecuteCommandsInBuffer {
                    indirect_command_buffer: &icb,
                    execution_range: NsRange::new(at, 1),
                };
                let status = run(&made(), &pass(&target, 2), vec![execute]);
                assert_eq!(status, CommandBufferStatus::COMPLETED, "{what}");
                let mut texels = [0u8; 64];
                target.read_pixels(&mut texels, 16);
                let first = [texels[0], texels[1], texels[2], texels[3]];
                assert!(texels.chunks(4).all(|texel| texel == first), "{texels:?}");
                first
            };
            let wanted = match drew {
                true => [green, magenta, green],
                false => [red; 3],
            };
            assert_eq!([0, 1, 2].map(drawn), wanted, "{what}");
        }
    }

    /// The commands of an indirect command buffer made without `inheritPipelineState` draw each
    /// with the pipeline state the CPU set on it, in an encoder that has none set or another,
    /// which later draws keep: a command given another state draws with it in the next command
    /// buffer, a reset one draws nothing until it is encoded again, and a blit's copy carries the
    /// state to a buffer of the same kind. Refused, each counted, the command left as it was: a nil
    /// state (Metal's) and one made without `supportIndirectCommandBuffers` (rt's gap); and a copy
    /// into a buffer whose commands inherit theirs, which copies nothing (Metal's). No record holds
    /// a state: a save reads each by the id the guest holds it under, and is refused for one it
    /// holds no more, another state under the same id among them. Where rt makes no indirect
    /// command buffer on the device, the test prints so and stops.
    #[test]
    fn indirect_commands_draw_with_their_own_states_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        if !makes_commands(&device) {
            return;
        }
        let inheriting = IcbDesc {
            command_types: 1,
            ..icb_desc(1)
        };
        let own = IcbDesc {
            inherit_pipeline_state: false,
            ..inheriting
        };
        assert!(device.indirect_command_buffer_length(&own, 3).is_some());
        assert!(
            device
                .indirect_command_buffer_length(&inheriting, 3)
                .is_some()
        );
        let make = |desc: &IcbDesc| {
            let made = device.new_indirect_command_buffer(desc, 3, 0);
            made.expect("a buffer of the draws")
        };
        let (icb, copied, inherits) = (&make(&own), &make(&own), &make(&inheriting));
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        // The colour `cmds` leave on the whole target, in a pass that clears it to opaque red.
        let drawn = |cmds: Vec<RenderCmd<'_, RtPlatform>>| {
            assert_eq!(
                run(&made(), &pass(&target, 2), cmds),
                CommandBufferStatus::COMPLETED
            );
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            let first = [texels[0], texels[1], texels[2], texels[3]];
            assert!(texels.chunks(4).all(|texel| texel == first), "{texels:?}");
            first
        };
        // An execution alone, in an encoder with no state set.
        fn alone(icb: &RtObj<RtIcb>, at: u64, count: u64) -> Vec<RenderCmd<'_, RtPlatform>> {
            vec![RenderCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer: icb,
                execution_range: NsRange::new(at, count),
            }]
        }
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);
        let (magenta, cyan) = ([255, 0, 255, 255], [0, 255, 255, 255]);
        let codes = [RtRefusal::Refused.code(), RtRefusal::Gap.code()];
        let start = codes.map(counted);
        // How many of Metal's refusals and rt's gaps were counted since `start`.
        let since = || -> [u64; 2] { std::array::from_fn(|i| counted(codes[i]) - start[i]) };

        // Every channel written, and blue alone (`MTLColorWriteMaskBlue`).
        let every = &icb_state(&device, "icb_vertex", true);
        let blues = &icb_state_writing(&device, "icb_vertex", true, 2);
        let unflagged = &icb_state(&device, "icb_vertex", false);
        let floats =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let corners = [
            -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
        ];
        let positions = &shared(&device, &floats(&corners));
        let colours = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0];
        let colours = &shared(&device, &floats(&colours));
        let of = |state| IcbRenderCmd::SetRenderPipelineState {
            pipeline_state: Some(state),
        };
        // A triangle over the target, green at byte 0 and blue at byte 16.
        let encode = |index: u64, state, offset: u64| {
            let cmds = [
                of(state),
                IcbRenderCmd::SetVertexBuffer {
                    buffer: Some(positions),
                    offset: 0,
                    index: 0,
                },
                IcbRenderCmd::SetFragmentBuffer {
                    buffer: Some(colours),
                    offset,
                    index: 0,
                },
                IcbRenderCmd::DrawPrimitives {
                    primitive_type: TRIANGLE,
                    vertex_start: 0,
                    vertex_count: 3,
                    instance_count: 1,
                    base_instance: 0,
                },
            ];
            encoded_by_cpu(icb, index, cmds);
        };

        // Green over every channel, then blue over the blue one, each alone and both in order.
        encode(0, every, 0);
        encode(1, blues, 16);
        assert_eq!(drawn(alone(icb, 0, 1)), green);
        assert_eq!(drawn(alone(icb, 1, 1)), magenta);
        assert_eq!(drawn(alone(icb, 0, 3)), cyan);
        // The encoder's own state is not the commands', and draws after them as before: the
        // inheriting buffer's blue over the blue channel.
        let command = [
            IcbRenderCmd::SetVertexBuffer {
                buffer: Some(positions),
                offset: 0,
                index: 0,
            },
            IcbRenderCmd::SetFragmentBuffer {
                buffer: Some(colours),
                offset: 16,
                index: 0,
            },
            IcbRenderCmd::DrawPrimitives {
                primitive_type: TRIANGLE,
                vertex_start: 0,
                vertex_count: 3,
                instance_count: 1,
                base_instance: 0,
            },
        ];
        encoded_by_cpu(inherits, 0, command);
        assert_eq!(drawn(executed(blues, icb, (0, 1))), green);
        let mut both = executed(blues, icb, (0, 1));
        both.extend(alone(inherits, 0, 1));
        assert_eq!(drawn(both), cyan);
        // Another state for command 1; then command 0 reset, and encoded again.
        encoded_by_cpu(icb, 1, [of(every)]);
        assert_eq!(drawn(alone(icb, 1, 1)), blue);
        encoded_by_cpu(icb, 0, [IcbRenderCmd::Reset]);
        assert_eq!(drawn(alone(icb, 0, 1)), red);
        encode(0, blues, 16);
        assert_eq!(drawn(alone(icb, 0, 1)), magenta);
        assert_eq!(since(), [0, 0], "nothing refused");

        // A nil state, and one that executes no commands: command 0 draws as before.
        let nil = IcbRenderCmd::SetRenderPipelineState {
            pipeline_state: None,
        };
        encoded_by_cpu(icb, 0, [nil]);
        assert_eq!(since(), [1, 0]);
        encoded_by_cpu(icb, 0, [of(unflagged)]);
        assert_eq!(since(), [1, 1]);
        assert_eq!(drawn(alone(icb, 0, 1)), magenta);

        // Command 0 draws with `blues`, command 1 with `every`, and command 2 was given none.
        let live = |states: &[(u64, &RtObj<RtRenderPipeline>)]| {
            for &(id, state) in states {
                crate::rt_platform::fault::name_render_pipeline(state, id);
            }
            let render = |id| {
                let state = states.iter().find(|&&(live, _)| live == id);
                state.map(|(_, state)| state.clone_ref())
            };
            let live = LiveStates {
                render: &render,
                ..NO_STATES
            };
            device.kept_commands(icb, &live)
        };
        let of_state = |first, pipeline| KeptCommands {
            first,
            count: 1,
            pipeline,
            draw: None,
            strides: Vec::new(),
            barrier: false,
            compute: None,
        };
        let both = live(&[(7, every), (8, blues)]);
        assert_eq!(both, Ok(vec![of_state(0, 8), of_state(1, 7)]));
        assert!(live(&[(7, every)]).is_err(), "the guest let go of `blues`");
        assert!(
            live(&[(7, every), (7, blues)]).is_err(),
            "one id, two states"
        );

        // An id the guest gave to one state and, once it let go of it, to another: both are tagged
        // with it alike, and a command that draws with one is saved while the guest holds that one
        // and refused while it holds the other.
        for (drawn_with, other) in [(every, blues), (blues, every)] {
            let one = &make(&own);
            encoded_by_cpu(one, 0, [of(drawn_with)]);
            for state in [every, blues] {
                crate::rt_platform::fault::name_render_pipeline(state, 9);
            }
            let holding = |held: &RtObj<RtRenderPipeline>| {
                let live = LiveStates {
                    render: &|id| (id == 9).then(|| held.clone_ref()),
                    ..NO_STATES
                };
                device.kept_commands(one, &live)
            };
            assert_eq!(holding(drawn_with), Ok(vec![of_state(0, 9)]));
            assert!(holding(other).is_err(), "the other state of the id");
        }

        // A copy of commands 0 and 1 over 1 and 2 of the other buffer; one into the inheriting
        // buffer, whose command draws as before.
        let copy = |destination| {
            let commands = made();
            let encoder = commands.blit_encoder();
            let encoder = encoder.expect("a blit encoder");
            let cmd = BlitCmd::CopyIndirectCommandBuffer {
                source: icb,
                source_range: NsRange::new(0, 2),
                destination,
                destination_index: 1,
            };
            let recorded = encoder.encode(cmd).recorded();
            let end = encoder.encode(BlitCmd::EndEncoding);
            assert_eq!(end, Encoded::RECORDED);
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
            recorded
        };
        assert!(copy(copied));
        let each = [0, 1, 2].map(|at| drawn(alone(copied, at, 1)));
        assert_eq!(each, [red, magenta, blue]);
        assert!(!copy(inherits));
        assert_eq!(since(), [2, 1]);
        assert_eq!(drawn(executed(every, inherits, (0, 3))), blue);
    }

    /// A kernel gives draws their pipeline states, and an execution of them draws once the GPU has.
    /// Where one of the states is of another attachment format than the pass, which Metal leaves
    /// undefined for that command alone, none of the execution draws. The draw behind it in the pass
    /// does, and the command buffer completes with no error, the execution counted. Where rt makes
    /// no indirect command buffer on the device, the test prints so and stops.
    #[test]
    fn a_refused_execution_of_draws_whose_states_a_kernel_gave_is_dropped_alone_on_vulkan() {
        use crate::core::sync::Mutex;
        use crate::rt_platform::command::DRAWS_DROPPED;
        const STATES: &[u8] = include_bytes!("../../../../tests/shaders/icb_draw_states.metallib");
        /// `MTLPixelFormatRGBA16Float`.
        const RGBA16_FLOAT: u64 = 115;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        if !makes_commands(&device) {
            return;
        }
        let queue = device.new_command_queue().expect("a command queue");
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let every = icb_state(&device, "icb_vertex", true);
        let blues = icb_state_writing(&device, "icb_vertex", true, 2);
        let of_floats = {
            let vertex = function(&device, ICB, "icb_vertex");
            let fragment = function(&device, ICB, "icb_fragment");
            let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
            desc.fields.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: RGBA16_FLOAT,
                    ..ColorAttachmentDesc::default()
                },
            )];
            desc.fields.support_indirect_command_buffers = true;
            let state = device.new_render_pipeline_state_full(&desc);
            state.expect("a render state").expect("a render state")
        };
        let gives = {
            let kernel = function(&device, STATES, "icb_set_draw_states");
            let state = device.new_compute_pipeline_state_for_function(Some(&kernel));
            state.expect("a compute state").expect("a compute state")
        };
        let scene = IcbScene::new(&device, &[[0.0, 1.0, 0.0, 1.0]]);
        let blue = shared(&device, &words(&[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()]));
        let gap = RtRefusal::Gap.code();

        for (second, drawn, texel) in [
            (&every, true, [0, 255, 255, 255]),
            (&of_floats, false, [255, 0, 255, 255]),
        ] {
            let desc = IcbDesc {
                command_types: 1, // MTLIndirectCommandTypeDraw
                inherit_pipeline_state: false,
                ..icb_desc(1)
            };
            let icb = device.new_indirect_command_buffer(&desc, 3, 0);
            let icb = icb.expect("a buffer of the draws");
            for index in 0..3 {
                let cmds = [
                    IcbRenderCmd::SetVertexBuffer {
                        buffer: Some(&scene.positions),
                        offset: 0,
                        index: 0,
                    },
                    IcbRenderCmd::SetFragmentBuffer {
                        buffer: Some(&scene.colours),
                        offset: 0,
                        index: 0,
                    },
                    IcbRenderCmd::DrawPrimitives {
                        primitive_type: TRIANGLE,
                        vertex_start: 0,
                        vertex_count: 3,
                        instance_count: 1,
                        base_instance: 0,
                    },
                ];
                encoded_by_cpu(&icb, index, cmds);
            }
            let held = [&every, second].map(|state| state.gpu_resource_id());
            let held = [icb.gpu_resource_id(), held[0], held[1]].map(u64::to_le_bytes);
            let held = shared(&device, held.as_flattened());
            let commands = queue.command_buffer().expect("a command buffer");
            let encoder = commands.compute_encoder().expect("a compute encoder");
            for cmd in [
                ComputeCmd::SetComputePipelineState {
                    state: Some(&gives),
                },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&held)],
                    offsets: &[0],
                    range: NsRange::new(0, 1),
                },
                ComputeCmd::UseResources {
                    resources: &[Some(ResourceRef::Icb(&icb))],
                    usage: 2,
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(3, 1, 1),
                    threads_per_threadgroup: MtlSize::new(3, 1, 1),
                },
                ComputeCmd::EndEncoding,
            ] {
                assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
            }
            assert_eq!(commands.commit(), Ok(()));

            let commands = queue.command_buffer().expect("a command buffer");
            let learnt = Arc::new(Mutex::new(None));
            commands.add_completed_handler(Box::new({
                let learnt = Arc::clone(&learnt);
                move |info| *learnt.lock() = Some((info.status, info.error.map(|e| e.code)))
            }));
            let before = (counted(gap), counted(DRAWS_DROPPED));
            let cmds = vec![
                RenderCmd::ExecuteCommandsInBuffer {
                    indirect_command_buffer: &icb,
                    execution_range: NsRange::new(0, 3),
                },
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&blues),
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&scene.positions),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::SetFragmentBuffer {
                    buffer: Some(&blue),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::primitives(TRIANGLE, 0, 3),
            ];
            let done = CommandBufferStatus::COMPLETED;
            assert_eq!(run(&commands, &pass(&target, 2), cmds), done);
            assert_eq!(*learnt.lock(), Some((done, None)));
            let dropped = u64::from(!drawn);
            let after = (counted(gap), counted(DRAWS_DROPPED));
            assert_eq!(after, (before.0 + dropped, before.1 + dropped));
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            assert!(texels.chunks(4).all(|at| at == texel), "{texels:?}");
        }
    }

    /// The CPU's encodes of patch and indexed patch draws draw what the same draws in an encoder
    /// draw: the patches from their start, or through a patch index buffer from its offset, and
    /// an indexed one its control points through their index buffer from its offset. A draw of no
    /// tessellation factor buffer, of factors at an odd byte, of patch indices off a multiple of
    /// 4, or of no control-point index buffer is Metal's refusal, counted, and leaves the command
    /// drawing nothing. A reset command draws nothing, and draws again once encoded again. Where
    /// rt makes no buffer of either draw on the device (one whose executions run no tessellation
    /// stages among them), the test prints so and leaves that draw out.
    #[test]
    fn the_cpu_encodes_indirect_patch_draws_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let made = || queue.command_buffer().expect("a command buffer");
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        // Each pass clears the target to opaque black.
        let opaque = ClearColor {
            alpha: 1.0,
            ..ClearColor::default()
        };
        let drawn = |cmds: Vec<RenderCmd<'_, RtPlatform>>| {
            let status = run(&made(), &pass_cleared(&target, 2, opaque), cmds);
            assert_eq!(status, CommandBufferStatus::COMPLETED);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let black: [u8; 64] = std::array::from_fn(|i| if i % 4 == 3 { 255 } else { 0 });

        // Vertices 0 to 2 at (0, 0), which draw no pixel, then 3 to 5 a triangle over the target:
        // patches 0 and 1. Factors of 1 (`half`, edges and inside) after a word no draw reads.
        let mut point_bytes = vec![0u8; 24];
        for (x, y) in [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
            point_bytes.extend_from_slice(&x.to_le_bytes());
            point_bytes.extend_from_slice(&y.to_le_bytes());
        }
        let points = &shared(&device, &point_bytes);
        let factors = &shared(&device, &words(&[0, 0x3c00_3c00, 0x3c00_3c00]));
        // Patch indices: a word no draw reads, then patches 0 and 1.
        let patch_indices = &shared(&device, &words(&[0xeeee_eeee, 0, 1]));
        // 16-bit control-point indices: one no draw reads, then patch 0 vertices 3, 4, 5 and
        // patch 1 vertices 0, 0, 0.
        let listed = [0u16, 3, 4, 5, 0, 0, 0];
        let listed: Vec<u8> = listed.iter().flat_map(|i| i.to_le_bytes()).collect();
        let points_indices = &shared(&device, &listed);

        let facing = function(&device, BUMP, "render_tess_facing");
        let metal = RtRefusal::Refused.code();
        for indexed in [false, true] {
            let desc = IcbDesc {
                command_types: if indexed { 8 } else { 4 },
                max_fragment_buffer_bind_count: 0,
                ..icb_desc(1)
            };
            let icb = device.new_indirect_command_buffer(&desc, 2, 0);
            let icb = icb;
            let Some(icb) = &icb else {
                let draws = if indexed { "indexed patch" } else { "patch" };
                println!("rt makes no indirect command buffer of {draws} draws here: nil");
                continue;
            };
            let vertex = if indexed {
                "render_tess_bump_cp"
            } else {
                "render_tess_bump"
            };
            let vertex = function(&device, BUMP, vertex);
            let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&facing));
            desc.fields.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: 70,
                    ..ColorAttachmentDesc::default()
                },
            )];
            desc.fields.support_indirect_command_buffers = true;
            if indexed {
                // Each control point's `float2` from vertex buffer 0, stepping per patch control
                // point, through 16-bit control-point indices.
                desc.fields.vertex_descriptor = Some(VertexDesc {
                    layouts: vec![BufferLayoutDesc {
                        buffer_index: 0,
                        stride: 8,
                        step_function: 4,
                        step_rate: 1,
                    }],
                    attributes: vec![AttributeDesc {
                        attribute_index: 0,
                        format: 29,
                        offset: 0,
                        buffer_index: 0,
                    }],
                });
                desc.fields.tessellation = TessellationDesc {
                    control_point_index_type: 1,
                    ..TessellationDesc::default()
                };
            }
            let state = device.new_render_pipeline_state_full(&desc);
            let state = &state.expect("a render state").expect("a render state");

            // The draw of one patch from `start`, through the patch indices from byte `through`
            // where given, in an encoder and in a command.
            let in_encoder = |start: u64, through: Option<u64>| {
                let patch_index_buffer = through.map(|_| patch_indices);
                let patch_index_buffer_offset = through.unwrap_or(0);
                let draw = if indexed {
                    RenderCmd::DrawIndexedPatches {
                        number_of_patch_control_points: 3,
                        patch_start: start,
                        patch_count: 1,
                        patch_index_buffer,
                        patch_index_buffer_offset,
                        control_point_index_buffer: points_indices,
                        control_point_index_buffer_offset: 2,
                        instance_count: 1,
                        base_instance: 0,
                    }
                } else {
                    RenderCmd::DrawPatches {
                        number_of_patch_control_points: 3,
                        patch_start: start,
                        patch_count: 1,
                        patch_index_buffer,
                        patch_index_buffer_offset,
                        instance_count: 1,
                        base_instance: 0,
                    }
                };
                let mut cmds = patched(state, points, factors, draw);
                cmds[2] = RenderCmd::SetTessellationFactorBuffer {
                    buffer: Some(factors),
                    offset: 4,
                    instance_stride: 0,
                };
                drawn(cmds)
            };
            let command = |start: u64, through: Option<u64>, factors: Option<(_, u64)>, points| {
                let patch_index_buffer = through.map(|_| patch_indices);
                let patch_index_buffer_offset = through.unwrap_or(0);
                let (buffer, offset) = factors.unzip();
                let offset = offset.unwrap_or(0);
                if indexed {
                    IcbRenderCmd::DrawIndexedPatches {
                        number_of_patch_control_points: 3,
                        patch_start: start,
                        patch_count: 1,
                        patch_index_buffer,
                        patch_index_buffer_offset,
                        control_point_index_buffer: points,
                        control_point_index_buffer_offset: 2,
                        instance_count: 1,
                        base_instance: 0,
                        buffer,
                        offset,
                        instance_stride: 0,
                    }
                } else {
                    IcbRenderCmd::DrawPatches {
                        number_of_patch_control_points: 3,
                        patch_start: start,
                        patch_count: 1,
                        patch_index_buffer,
                        patch_index_buffer_offset,
                        instance_count: 1,
                        base_instance: 0,
                        buffer,
                        offset,
                        instance_stride: 0,
                    }
                }
            };
            let bound = || IcbRenderCmd::SetVertexBuffer {
                buffer: Some(points),
                offset: 0,
                index: 0,
            };
            let (given, control_points) = (Some((factors, 4)), Some(points_indices));
            let before = refusals();
            encoded_by_cpu(icb, 1, [bound()]);
            let commanded = || drawn(executed(state, icb, (0, 2)));
            assert_eq!(commanded(), black, "no draw encoded");
            // The patch that draws the triangle is patch 1, or patch 0 through the control-point
            // indices; the other draws no pixel.
            let mut covered = 0;
            for (start, through) in [
                (0, None),
                (1, None),
                (0, Some(4)),
                (0, Some(8)),
                (1, Some(4)),
            ] {
                let named = format!("indexed {indexed}, patch {start} through {through:?}");
                encoded_by_cpu(icb, 1, [command(start, through, given, control_points)]);
                let wanted = in_encoder(start, through);
                assert_eq!(commanded(), wanted, "{named}");
                covered += u64::from(wanted != black);
            }
            assert!((1..5).contains(&covered), "{covered} of 5 drew a pixel");
            assert_eq!(refusals(), before, "nothing refused");

            // The patch of the triangle, whose command each refused draw replaces.
            let place = u64::from(!indexed);
            let triangle = in_encoder(place, None);
            assert_ne!(triangle, black);
            let whole = || command(place, None, given, control_points);
            let mut refused = vec![
                ("no factors", command(place, None, None, control_points)),
                (
                    "factors at an odd byte",
                    command(place, None, Some((factors, 5)), control_points),
                ),
                (
                    "patch indices at byte 2",
                    command(place, Some(2), given, control_points),
                ),
            ];
            if indexed {
                refused.push((
                    "no control-point indices",
                    command(place, None, given, None),
                ));
            }
            let (before, n) = (counted(metal), refused.len().to_u64());
            for (what, draw) in refused {
                encoded_by_cpu(icb, 1, [whole()]);
                assert_eq!(commanded(), triangle, "before {what}");
                encoded_by_cpu(icb, 1, [draw]);
                assert_eq!(commanded(), black, "{what}");
            }
            assert_eq!(counted(metal), before + n);

            // Reset, then encoded again.
            encoded_by_cpu(icb, 1, [whole()]);
            assert_eq!(commanded(), triangle);
            encoded_by_cpu(icb, 1, [IcbRenderCmd::Reset]);
            assert_eq!(commanded(), black, "reset");
            encoded_by_cpu(icb, 1, [bound(), whole()]);
            assert_eq!(commanded(), triangle, "encoded again");
        }
    }

    /// The mesh state of `mesh.metal`'s functions `object`, `mesh` and `f_col` on `device`, into
    /// one `RGBA8Unorm` colour attachment.
    fn mesh_state(
        device: &RtObj<RtDevice>,
        object: Option<&str>,
        mesh: &str,
    ) -> RtObj<RtRenderPipeline> {
        let object = object.map(|name| function(device, MESH, name));
        let (mesh, color) = (
            function(device, MESH, mesh),
            function(device, MESH, "f_col"),
        );
        let desc = FullMeshRenderPipelineDesc {
            object: object.as_ref(),
            fragment: Some(&color),
            fields: MeshFields {
                colors: vec![(
                    0,
                    ColorAttachmentDesc {
                        pixel_format: 70,
                        ..ColorAttachmentDesc::default()
                    },
                )],
                ..MeshFields::default()
            },
            ..FullMeshRenderPipelineDesc::new(&mesh)
        };
        let state = device.new_mesh_render_pipeline_state_full(&desc);
        state.expect("a mesh state").expect("a mesh state")
    }

    /// Whether rt makes mesh states on `device`, said in the test's output, so a run names the
    /// GPUs that drew and those that did not.
    fn draws_meshes(device: &RtObj<RtDevice>) -> bool {
        let makes = super::super::render_pipeline::makes_mesh_states(device.rt());
        println!("mesh draws: the device makes mesh states: {makes}");
        makes
    }

    /// `colours` as `float4`s, little-endian.
    fn floats(colours: &[[f32; 4]]) -> Vec<u8> {
        (colours.iter().flatten())
            .flat_map(|c| c.to_le_bytes())
            .collect()
    }

    /// `x` threads or threadgroups in a row.
    const fn row(x: u64) -> MtlSize {
        MtlSize::new(x, 1, 1)
    }

    /// Mesh draws draw the pixels their functions' builtins name, on a device that makes mesh
    /// states: by threadgroups, by threads and by an indirect buffer's counts, each mesh
    /// threadgroup a column of the target, with the mesh function's buffer (at the offset set
    /// last), texture and sampler, set with and without LOD clamps; and with an object function,
    /// whose payload carries what its own buffer, texture and sampler hold to the two mesh
    /// threadgroups each object threadgroup launches, by threadgroups and by threads. The pixels
    /// are the oracle's (docs/graphics-kext/dgpu-oracle.md, Q22): a mesh threadgroup covers its
    /// column.
    #[test]
    fn mesh_draws_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        if !draws_meshes(&device) {
            return;
        }
        let queue = device.new_command_queue().expect("a command queue");
        let texture = |side: u64| {
            let made = device.new_texture(&platform.texture_descriptor(&TextureDesc {
                width: side,
                height: side,
                usage: 5,
                ..TextureDesc::default()
            }));
            made.expect("a render target")
        };
        let target = texture(4);
        let commands = |pass: &RenderPassDesc<'_, RtPlatform>,
                        cmds: Vec<RenderCmd<'_, RtPlatform>>| {
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            assert_eq!(run(&made, pass, cmds), CommandBufferStatus::COMPLETED);
        };
        // The target's columns after `cmds` in a pass cleared to red, every row the same.
        let drawn = |cmds: Vec<RenderCmd<'_, RtPlatform>>| -> [[u8; 4]; 4] {
            commands(&pass(&target, 2), cmds);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            let rows = texels.as_chunks::<16>().0;
            assert!(rows.iter().all(|row| row == &rows[0]), "{texels:?}");
            std::array::from_fn(|x| std::array::from_fn(|c| rows[0][4 * x + c]))
        };
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);
        let before = refusals();

        // Blue at byte 0 and green at byte 256, past every device's constant offset alignment.
        let mut bytes = floats(&[[0.0, 0.0, 1.0, 1.0]]);
        bytes.resize(256, 0);
        bytes.extend(floats(&[[0.0, 1.0, 0.0, 1.0]]));
        let colours = shared(&device, &bytes);
        let state = |state| RenderCmd::SetRenderPipelineState {
            pipeline_state: Some(state),
        };
        let bound = [Some(&colours)];
        let buffer = RenderCmd::SetBuffers {
            stage: RenderStage::Mesh,
            buffers: &bound,
            offsets: &[0],
            range: NsRange::new(0, 1),
        };
        let plain = mesh_state(&device, None, "m_plain");
        let columns = |n| RenderCmd::DrawMeshThreadgroups {
            threadgroups_per_grid: row(n),
            threads_per_object_threadgroup: row(1),
            threads_per_mesh_threadgroup: row(4),
        };
        assert_eq!(drawn(vec![state(&plain), buffer, columns(4)]), [blue; 4]);
        let at = RenderCmd::SetBufferOffset {
            stage: RenderStage::Mesh,
            offset: 256,
            index: 0,
        };
        assert_eq!(
            drawn(vec![buffer, state(&plain), at, columns(2)]),
            [green; 4]
        );
        assert_eq!(drawn(vec![state(&plain), buffer, columns(0)]), [red; 4]);

        // Sixteen threads in groups of four: four threadgroups, and `threads_per_grid` in alpha.
        let grid = mesh_state(&device, None, "m_grid");
        let slot_1 = RenderCmd::SetBuffers {
            stage: RenderStage::Mesh,
            buffers: &bound,
            offsets: &[256],
            range: NsRange::new(1, 1),
        };
        let threads = |n, object, mesh| RenderCmd::DrawMeshThreads {
            threads_per_grid: row(n),
            threads_per_object_threadgroup: row(object),
            threads_per_mesh_threadgroup: row(mesh),
        };
        assert_eq!(
            drawn(vec![state(&grid), slot_1, threads(16, 1, 4)]),
            [[0, 255, 0, 16]; 4]
        );

        // The counts at byte 4 of the indirect buffer; counts of nothing draw nothing.
        let counts = shared(&device, &words(&[0, 2, 1, 1, 0, 1, 1]));
        let indirect = |offset| RenderCmd::DrawMeshThreadgroupsIndirect {
            indirect_buffer: &counts,
            indirect_buffer_offset: offset,
            threads_per_object_threadgroup: row(1),
            threads_per_mesh_threadgroup: row(4),
        };
        for (offset, wanted) in [(4, [blue; 4]), (16, [red; 4])] {
            assert_eq!(
                drawn(vec![state(&plain), buffer, indirect(offset)]),
                wanted,
                "at {offset}"
            );
        }

        // A texel of blue, sampled by the mesh function and by the object function.
        let texel = texture(1);
        let clear = ClearColor {
            blue: 1.0,
            alpha: 1.0,
            ..ClearColor::default()
        };
        commands(&pass_cleared(&texel, 2, clear), Vec::new());
        let sampler = device.new_sampler_state(&SamplerDesc::default());
        let sampler = sampler.expect("a sampler state");
        let (textures, samplers) = ([Some(&texel)], [Some(&sampler)]);
        let range = NsRange::new(0, 1);
        let samples = mesh_state(&device, None, "m_tex");
        for set in [
            RenderCmd::SetSamplerStates {
                stage: RenderStage::Mesh,
                samplers: &samplers,
                range,
            },
            RenderCmd::SetSamplerStatesLodClamps {
                stage: RenderStage::Mesh,
                samplers: &samplers,
                lod_min_clamps: &[0.0],
                lod_max_clamps: &[1.0],
                range,
            },
        ] {
            let textures = RenderCmd::SetTextures {
                stage: RenderStage::Mesh,
                textures: &textures,
                range,
            };
            assert_eq!(
                drawn(vec![state(&samples), textures, set, columns(4)]),
                [blue; 4]
            );
        }

        // Each object threadgroup's colour, the sampled blue and each mesh threadgroup's colour,
        // added: red of object threadgroup 0, green of mesh threadgroup 0 of each pair.
        let cells = mesh_state(&device, Some("o_cells"), "m_cells");
        let object = shared(
            &device,
            &floats(&[[0.0; 4], [1.0, 0.0, 0.0, 0.0], [0.0; 4]]),
        );
        let mesh = shared(&device, &floats(&[[0.0, 1.0, 0.0, 0.0], [0.0; 4]]));
        let (object, mesh) = ([Some(&object)], [Some(&mesh)]);
        let wanted = [
            [255, 255, 255, 255],
            [255, 0, 255, 255],
            [0, 255, 255, 255],
            [0, 0, 255, 255],
        ];
        for draw in [
            RenderCmd::DrawMeshThreadgroups {
                threadgroups_per_grid: row(2),
                threads_per_object_threadgroup: row(1),
                threads_per_mesh_threadgroup: row(4),
            },
            threads(8, 4, 4),
            indirect(4),
        ] {
            for set in [
                RenderCmd::SetSamplerStates {
                    stage: RenderStage::Object,
                    samplers: &samplers,
                    range,
                },
                RenderCmd::SetSamplerStatesLodClamps {
                    stage: RenderStage::Object,
                    samplers: &samplers,
                    lod_min_clamps: &[0.0],
                    lod_max_clamps: &[1.0],
                    range,
                },
            ] {
                let cmds = vec![
                    state(&cells),
                    RenderCmd::SetBuffers {
                        stage: RenderStage::Object,
                        buffers: &object,
                        offsets: &[0],
                        range,
                    },
                    RenderCmd::SetBufferOffset {
                        stage: RenderStage::Object,
                        offset: 16,
                        index: 0,
                    },
                    RenderCmd::SetTextures {
                        stage: RenderStage::Object,
                        textures: &textures,
                        range,
                    },
                    set,
                    RenderCmd::SetBuffers {
                        stage: RenderStage::Mesh,
                        buffers: &mesh,
                        offsets: &[0],
                        range,
                    },
                    draw,
                ];
                assert_eq!(drawn(cmds), wanted);
            }
        }

        // An object function's colour through its threadgroup memory, of the length the encoder
        // sets, before the state and after it: green, and its threadgroup's four threads in alpha.
        let through = mesh_state(&device, Some("o_fn"), "m_payload");
        let length = RenderCmd::SetObjectThreadgroupMemoryLength {
            length: 16,
            index: 0,
        };
        let object = RenderCmd::SetBuffers {
            stage: RenderStage::Object,
            buffers: &bound,
            offsets: &[256],
            range,
        };
        for cmds in [
            vec![length, state(&through), object, threads(4, 4, 4)],
            vec![state(&through), length, object, threads(4, 4, 4)],
        ] {
            assert_eq!(drawn(cmds), [[0, 255, 0, 4]; 4]);
        }
        // A pass cut after the length was set holds it still, before its first draw and after one,
        // which another in blue covers.
        for draws_first in [false, true] {
            let mut made = queue.command_buffer().expect("a command buffer");
            let encoder = made.render_encoder(&pass(&target, 2));
            let encoder = encoder.expect("a render encoder");
            let encode = |cmd| assert_eq!(encoder.encode(cmd), Encoded::RECORDED);
            [state(&through), length, object]
                .into_iter()
                .for_each(encode);
            if draws_first {
                encode(threads(4, 4, 4));
            }
            made = made.split_pass(&encoder).unwrap().expect("a cut");
            let colour = RenderCmd::SetBufferOffset {
                stage: RenderStage::Object,
                offset: 0,
                index: 0,
            };
            [colour, threads(4, 4, 4), RenderCmd::EndEncoding]
                .into_iter()
                .for_each(encode);
            assert_eq!(made.commit(), Ok(()));
            made.wait_until_completed();
            assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            let texels = texels.as_chunks::<4>().0;
            assert_eq!(texels, [[0, 0, 255, 4]; 16], "drawn first: {draws_first}");
        }
        assert_eq!(refusals(), before, "nothing refused");
    }

    /// Mesh draws refused, each drawing nothing and counted under its kind, on a device that
    /// makes mesh states: a mesh draw with no state, a threadgroup of no threads and an indirect
    /// buffer's offset off a multiple of 4 are Metal's; a mesh draw with a vertex function's state
    /// and a draw of primitives with a mesh state are rt's; a mesh threadgroup within Metal's
    /// 1024 threads and past the state's maximum is the device's limit, and draws where the
    /// maximum is Metal's.
    #[test]
    fn refused_mesh_draws_are_counted_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        if !draws_meshes(&device) {
            return;
        }
        let queue = device.new_command_queue().expect("a command queue");
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 1,
            height: 1,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let (red, blue) = ([255, 0, 0, 255], [0, 0, 255, 255]);
        let colour = shared(&device, &floats(&[[0.0, 0.0, 1.0, 1.0]]));
        let colour = [Some(&colour)];
        let vertices = triangle(&device);
        let counts = shared(&device, &words(&[1, 1, 1, 1]));
        let plain = mesh_state(&device, None, "m_plain");
        let vertex = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        // The texel of a pass cleared to red after `draw` with `state`, and how much `code`'s
        // count rose.
        let drawn = |state: Option<&RtObj<RtRenderPipeline>>, draw, code: &str| {
            let made = queue.command_buffer();
            let made = made.expect("a command buffer");
            let mut cmds = vec![
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&vertices),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::SetBuffers {
                    stage: RenderStage::Mesh,
                    buffers: &colour,
                    offsets: &[0],
                    range: NsRange::new(0, 1),
                },
            ];
            cmds.extend(state.map(|state| RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(state),
            }));
            cmds.push(draw);
            let before = counted(code);
            let status = run(&made, &pass(&target, 2), cmds);
            assert_eq!(status, CommandBufferStatus::COMPLETED);
            let mut texel = [0u8; 4];
            target.read_pixels(&mut texel, 4);
            (texel, counted(code) - before)
        };
        let groups = |mesh| RenderCmd::DrawMeshThreadgroups {
            threadgroups_per_grid: row(1),
            threads_per_object_threadgroup: row(1),
            threads_per_mesh_threadgroup: row(mesh),
        };
        let indirect = |offset| RenderCmd::DrawMeshThreadgroupsIndirect {
            indirect_buffer: &counts,
            indirect_buffer_offset: offset,
            threads_per_object_threadgroup: row(1),
            threads_per_mesh_threadgroup: row(4),
        };
        let primitives = RenderCmd::primitives(TRIANGLE, 0, 3);
        let (metal, ours) = (RtRefusal::Refused.code(), RtRefusal::Ours.code());
        let limit = RtRefusal::Limit.code();
        assert_eq!(drawn(None, groups(4), metal), (red, 1));
        assert_eq!(drawn(Some(&plain), groups(0), metal), (red, 1));
        assert_eq!(drawn(Some(&plain), groups(1025), metal), (red, 1));
        assert_eq!(drawn(Some(&plain), indirect(2), metal), (red, 1));
        assert_eq!(drawn(Some(&vertex), groups(4), ours), (red, 1));
        assert_eq!(drawn(Some(&plain), primitives, ours), (red, 1));
        let most = plain.max_total_threads_per_mesh_threadgroup();
        println!("mesh draws: the device's most threads of a mesh threadgroup: {most}");
        assert_eq!(drawn(Some(&plain), groups(most), limit), (blue, 0));
        if most < 1024 {
            assert_eq!(drawn(Some(&plain), groups(most + 1), limit), (red, 1));
        }
    }

    /// What a mesh function writes into a buffer over a copy of the guest's pages
    /// (`super::copied`) reaches the pages as the command buffer completes, on a device that makes
    /// mesh states: rt says of no object or mesh slot whether a draw may write it, so each is
    /// taken as written.
    #[test]
    fn a_mesh_function_s_writes_reach_a_copy_s_pages_on_vulkan() {
        use super::super::copied::{self, CHUNK};
        use std::ptr::NonNull;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        if !draws_meshes(&device) {
            return;
        }
        let queue = device.new_command_queue().expect("a command queue");
        let mut pages = vec![0u8; 16 * CHUNK];
        let len = pages.len().to_u64();
        let home = NonNull::new(pages.as_mut_ptr()).expect("nonempty pages");
        // SAFETY: the vector keeps its allocation, mapped and writable until the copy goes.
        let block = unsafe {
            copied::import(
                device.rt(),
                (home, len),
                (copied::Kind::Merges, None),
                Box::new(move || drop(pages)),
            )
        };
        let block = block.map_err(|_| "a copy").expect("a copy of the pages");
        let _fresh = copied::Fresh(block.id);
        let rt = (device.rt().new_buffer(block.id, 0, len, None)).expect("a buffer in the copy");
        let copy = copied::of(block.id).expect("a copy");
        let out = super::super::buffer::buffer_of(&device, rt, 0, Some(copy), None);
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            height: 1,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a render target");
        let colour = shared(&device, &floats(&[[0.0, 1.0, 0.0, 1.0]]));
        let state = mesh_state(&device, None, "m_writes");
        let buffers = [Some(&colour), None, Some(&out)];
        let made = queue.command_buffer();
        let made = made.expect("a command buffer");
        let cmds = vec![
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&state),
            },
            RenderCmd::SetBuffers {
                stage: RenderStage::Mesh,
                buffers: &buffers,
                offsets: &[0, 0, 0],
                range: NsRange::new(0, 3),
            },
            RenderCmd::DrawMeshThreadgroups {
                threadgroups_per_grid: row(4),
                threads_per_object_threadgroup: row(1),
                threads_per_mesh_threadgroup: row(4),
            },
        ];
        let status = run(&made, &pass(&target, 2), cmds);
        assert_eq!(status, CommandBufferStatus::COMPLETED);
        // SAFETY: the command buffer finished, and the pages live as long as the copy.
        let written = unsafe { home.as_ptr().cast::<[u8; 16]>().read() };
        assert_eq!(written.to_vec(), words(&[1, 2, 3, 4]));
    }

    /// Text drawn as Blender draws it: an instance of a strip a glyph, read from a buffer by
    /// `instance_id` with no vertex descriptor, its coverage in an `R8Unorm` texture 16384 texels
    /// wide that blit copies of one row fill between two passes of one command buffer, sampled at
    /// whole pixel coordinates, some outside the texture. Each glyph's pixels are its coverage,
    /// one that goes on in the texture's next row too, whether the vertex function takes the buffer
    /// as a device pointer, as a reference to a constant array of no length, as Blender does from
    /// 5.1 on, or of a length.
    #[test]
    fn glyphs_of_a_buffer_draw_their_coverage_on_vulkan() {
        glyphs_draw("render_glyphs");
        glyphs_draw("render_glyphs_unsized");
        glyphs_draw("render_glyphs_sized");
    }

    /// Draws the test's glyphs through the vertex function `vertex` and compares their pixels.
    fn glyphs_draw(vertex: &str) {
        const GLYPHS: &[u8] = include_bytes!("../../../../tests/shaders/render_glyphs.metallib");
        const WIDE: u64 = 16384;
        // Glyphs of 5 x 7 texels, the first at the strip's start, the second over the end of its
        // first row, and their places in a target of 16 x 8.
        const FIRST: [u32; 2] = [0, 16384 - 12];
        const AT: [usize; 2] = [1, 9];
        const TALL: usize = 7;
        const ACROSS: usize = 5;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let texture = |desc: TextureDesc| {
            let made = device.new_texture(&platform.texture_descriptor(&desc));
            made.expect("a texture")
        };
        let ink = function(&device, GLYPHS, "render_glyphs_ink");
        let vertex_function = function(&device, GLYPHS, vertex);
        let mut desc = FullRenderPipelineDesc::new(&vertex_function, Some(&ink));
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                blending_enabled: true,
                source_rgb_blend_factor: 4,
                destination_rgb_blend_factor: 5,
                source_alpha_blend_factor: 1,
                destination_alpha_blend_factor: 5,
                ..ColorAttachmentDesc::default()
            },
        )];
        let state = device.new_render_pipeline_state_full(&desc);
        let state = state.expect("a render state").expect("a render state");
        let strip = texture(TextureDesc {
            pixel_format: 10,
            width: WIDE,
            height: 2,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        });
        let target = texture(TextureDesc {
            width: 16,
            height: 8,
            usage: 5,
            ..TextureDesc::default()
        });
        let coverage = |glyph: usize, texel: usize| -> u8 {
            u8::try_from(40 + glyph * 100 + texel * 3).expect("a texel's code")
        };
        let staged = |glyph: usize| -> RtObj<RtBuffer> {
            let bytes: Vec<u8> = (0..TALL * ACROSS).map(|i| coverage(glyph, i)).collect();
            shared(&device, &bytes)
        };
        let glyphs = {
            let one = 1.0f32.to_bits();
            let of = |glyph: usize| -> [u32; 12] {
                let at = u32::try_from(AT[glyph]).expect("a column");
                [at, 0, at + 5, 7, one, one, one, one, 5, 7, FIRST[glyph], 0]
            };
            shared(&device, &words(&[of(0), of(1)].concat()))
        };
        let place = {
            // Columns that place pixel (x, y) of the target, y down.
            let clip = [
                [2.0f32 / 16.0, 0.0, 0.0, 0.0],
                [0.0, -2.0 / 8.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0, 1.0],
            ];
            let mut all: Vec<u32> = clip.iter().flatten().map(|v| v.to_bits()).collect();
            all.extend([16383, 14, 0, 0]);
            shared(&device, &words(&all))
        };
        let commands = queue.command_buffer().expect("a command buffer");
        // The copies' source, row and size: each glyph's texels, cut at a row's end.
        let cuts: [&[(u64, u64, u64, u64)]; 2] =
            [&[(0, 0, 0, 35)], &[(0, 16372, 0, 12), (12, 0, 1, 23)]];
        let mut kept = Vec::new();
        for (i, cuts) in cuts.iter().enumerate() {
            let source = staged(i);
            let encoder = commands.blit_encoder().expect("a blit encoder");
            for &(offset, x, y, width) in *cuts {
                encoder
                    .encode(BlitCmd::CopyBufferToTexture {
                        source_buffer: Some(&source),
                        source_offset: offset,
                        source_bytes_per_row: width,
                        source_bytes_per_image: width,
                        source_size: MtlSize::new(width, 1, 1),
                        destination_texture: Some(&strip),
                        destination_slice: 0,
                        destination_level: 0,
                        destination_origin: MtlOrigin { x, y, z: 0 },
                        options: None,
                    })
                    .go_on();
            }
            assert_eq!(encoder.encode(BlitCmd::EndEncoding), Encoded::RECORDED);
            let load = if i == 0 { 2 } else { 1 };
            let pass = pass_cleared(&target, load, ClearColor::default());
            let encoder = commands.render_encoder(&pass).expect("a render encoder");
            let cmds = [
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&state),
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&glyphs),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&place),
                    offset: 0,
                    index: 1,
                },
                RenderCmd::SetFragmentBuffer {
                    buffer: Some(&place),
                    offset: 0,
                    index: 1,
                },
                RenderCmd::SetFragmentTexture {
                    texture: Some(&strip),
                    index: 0,
                },
                RenderCmd::Draw(Draw {
                    primitive_type: TRIANGLE_STRIP,
                    vertices: Vertices::Run { start: 0, count: 4 },
                    instances: Instances::Based {
                        count: 1,
                        base_vertex: 0,
                        base_instance: i.to_u64(),
                    },
                }),
                RenderCmd::EndEncoding,
            ];
            for cmd in cmds {
                encoder.encode(cmd).go_on();
            }
            kept.push(source);
        }
        assert_eq!(commands.commit(), Ok(()));
        commands.wait_until_completed();
        assert_eq!(commands.status(), CommandBufferStatus::COMPLETED);
        drop(kept);
        let mut texels = [0u8; 16 * 8 * 4];
        target.read_pixels(&mut texels, 64);
        let alpha: Vec<u8> = texels.iter().skip(3).step_by(4).copied().collect();
        let mut want = [0u8; 16 * 8];
        for (i, &at) in AT.iter().enumerate() {
            for y in 0..TALL {
                for x in 0..ACROSS {
                    want[y * 16 + at + x] = coverage(i, y * ACROSS + x);
                }
            }
        }
        for (y, (got, want)) in alpha.chunks(16).zip(want.chunks(16)).enumerate() {
            for (x, (got, want)) in got.iter().zip(want).enumerate() {
                let off = got.abs_diff(*want);
                assert!(
                    off <= 1,
                    "{vertex} ({x}, {y}): {got}, not {want}; all {alpha:?}"
                );
            }
        }
    }

    /// A buffer declared as a reference to an array of structs reads as a pointer to it does, of a
    /// length or of none, in a kernel, a vertex and a fragment function: Blender 5.1 and later
    /// declare every storage buffer so.
    #[test]
    fn arrays_by_reference_read_as_pointers_on_vulkan() {
        const LIBRARY: &[u8] =
            include_bytes!("../../../../tests/shaders/array_references.metallib");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let four = words(&[1, 10, 2, 20, 3, 30, 4, 40]);
        let cells = shared(&device, &four);
        let mut wrong = Vec::new();
        for name in [
            "cell_pointer",
            "cell_unsized",
            "cell_sized",
            "cell_unsized_device",
            "cell_unsized_written",
            "cell_each_unsized",
        ] {
            let kernel = function(&device, LIBRARY, name);
            let state = match device.new_compute_pipeline_state_for_function(Some(&kernel)) {
                Ok(Some(state)) => state,
                Ok(None) => {
                    wrong.push(format!("{name}: no state"));
                    continue;
                }
                Err(e) => {
                    wrong.push(format!("{name}: {e:?}"));
                    continue;
                }
            };
            let argument = if name == "cell_each_unsized" {
                let each = (0..4u64).flat_map(|i| (cells.gpu_address() + 8 * i).to_le_bytes());
                shared(&device, &each.collect::<Vec<u8>>())
            } else {
                shared(&device, &four)
            };
            let out = shared(&device, &words(&[0; 4]));
            let commands = queue.command_buffer().expect("a command buffer");
            let encoder = commands.compute_encoder().expect("a compute encoder");
            for cmd in [
                ComputeCmd::SetComputePipelineState {
                    state: Some(&state),
                },
                ComputeCmd::UseResources {
                    resources: &[Some(ResourceRef::Buffer(&cells))],
                    usage: 1,
                },
                ComputeCmd::SetBuffers {
                    buffers: &[Some(&argument), Some(&out)],
                    offsets: &[0, 0],
                    range: NsRange {
                        location: 0,
                        length: 2,
                    },
                },
                ComputeCmd::DispatchThreads {
                    threads_per_grid: MtlSize::new(4, 1, 1),
                    threads_per_threadgroup: MtlSize::new(4, 1, 1),
                },
                ComputeCmd::EndEncoding,
            ] {
                encoder.encode(cmd).go_on();
            }
            assert_eq!(commands.commit(), Ok(()));
            commands.wait_until_completed();
            // SAFETY: the Shared buffer's contents are mapped, 16 bytes long.
            let got = unsafe { out.contents().as_ptr::<[u32; 4]>().read_unaligned() };
            if got != [10, 20, 30, 40] {
                wrong.push(format!("{name}: {got:?}"));
            }
        }
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a texture");
        for (vertex, fragment) in [
            ("spot_pointer", "red_given"),
            ("spot_unsized", "red_given"),
            ("spot_sized", "red_given"),
            ("spot_pointer", "red_unsized"),
            ("spot_pointer", "red_sized"),
        ] {
            let (v, f) = (
                function(&device, LIBRARY, vertex),
                function(&device, LIBRARY, fragment),
            );
            let mut desc = FullRenderPipelineDesc::new(&v, Some(&f));
            desc.fields.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: 70,
                    ..ColorAttachmentDesc::default()
                },
            )];
            let state = match device.new_render_pipeline_state_full(&desc) {
                Ok(Some(state)) => state,
                Ok(None) => {
                    wrong.push(format!("{vertex}, {fragment}: no state"));
                    continue;
                }
                Err(e) => {
                    wrong.push(format!("{vertex}, {fragment}: {e:?}"));
                    continue;
                }
            };
            let commands = queue.command_buffer().expect("a command buffer");
            let cmds = vec![
                RenderCmd::SetRenderPipelineState {
                    pipeline_state: Some(&state),
                },
                RenderCmd::SetVertexBuffer {
                    buffer: Some(&cells),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::SetFragmentBuffer {
                    buffer: Some(&cells),
                    offset: 0,
                    index: 0,
                },
                RenderCmd::primitives(0, 0, 4),
            ];
            run(&commands, &pass(&target, 2), cmds);
            let mut texels = [0u8; 16];
            target.read_pixels(&mut texels, 16);
            let got: Vec<u8> = texels.iter().step_by(4).copied().collect();
            if got != [10, 20, 30, 40] {
                wrong.push(format!("{vertex}, {fragment}: {got:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A vertex function without a stage input draws under a vertex descriptor whose layout no
    /// attribute names: the descriptor says nothing of what the function reads. Blender's lines
    /// (`gpu_shader_polyline_smooth_color`) are made so, with the stride of the vertices the
    /// function reads as a buffer. Metal makes such a state and draws with it, measured on macOS
    /// 26.7.1 on an AMD Radeon Pro 5300M and an Intel UHD 630, with and without API validation.
    #[test]
    fn a_layout_no_attribute_names_is_no_refusal_on_vulkan() {
        const LIBRARY: &[u8] =
            include_bytes!("../../../../tests/shaders/array_references.metallib");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let queue = device.new_command_queue().expect("a command queue");
        let cells = shared(&device, &words(&[1, 10, 2, 20, 3, 30, 4, 40]));
        let (v, f) = (
            function(&device, LIBRARY, "spot_pointer"),
            function(&device, LIBRARY, "red_given"),
        );
        let mut desc = FullRenderPipelineDesc::new(&v, Some(&f));
        desc.fields.vertex_descriptor = Some(VertexDesc {
            layouts: vec![BufferLayoutDesc {
                buffer_index: 0,
                stride: 28,
                step_function: 1,
                step_rate: 1,
            }],
            attributes: vec![],
        });
        desc.fields.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        let state = (device.new_render_pipeline_state_full(&desc))
            .expect("a render state")
            .expect("a render state");
        let target = device.new_texture(&platform.texture_descriptor(&TextureDesc {
            width: 4,
            usage: 5,
            ..TextureDesc::default()
        }));
        let target = target.expect("a texture");
        let commands = queue.command_buffer().expect("a command buffer");
        let cmds = vec![
            RenderCmd::SetRenderPipelineState {
                pipeline_state: Some(&state),
            },
            RenderCmd::SetVertexBuffer {
                buffer: Some(&cells),
                offset: 0,
                index: 0,
            },
            RenderCmd::primitives(0, 0, 4),
        ];
        run(&commands, &pass(&target, 2), cmds);
        let mut texels = [0u8; 16];
        target.read_pixels(&mut texels, 16);
        let got: Vec<u8> = texels.iter().step_by(4).copied().collect();
        assert_eq!(got, [10, 20, 30, 40]);
    }
}
