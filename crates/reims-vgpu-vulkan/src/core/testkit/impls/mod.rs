//! Fake: the platform trait impls for every `Fk<kind::…>`, one file per `platform/` file, and
//! the helpers they share (architecture 13.2).
//!
//! A method whose position the guest or host observes logs one
//! [`Call`](super::calllog::Call) with its selector and arguments, asks the script for a step,
//! and otherwise runs the object's model. A free method (a getter, a query, a setter no other
//! property aliases) reads or writes the model and nothing else; a test changes what it answers
//! through the model's setters. The helpers below give each ordered return shape its outcome
//! channels (4.2), each method passing its send's [`Policy`], the label its Metal implementation
//! gives the send, which decides a scripted raise there:
//! - [`Fk::act`] for `RaiseResult<()>` actions and [`Fk::thr`] for `RaiseResult<T>` queries;
//! - [`Fk::get_logged`] for a getter and [`Fk::set_logged`] for a setter that never raise (a
//!   scripted raise there dies at the send, as `send_get` does);
//! - [`Fk::make`] and [`Fk::make_or_error`] for creators (nil, `NSError`, raise, crash), and
//!   [`Fk::make_unless_refused`] for one the Vulkan platform refuses unless the script answers a
//!   value.

pub mod blit;
pub mod command;
pub mod compute;
pub mod descriptor;
pub mod device;
pub mod encoders;
pub mod event;
pub mod function_table;
pub mod icb;
pub mod pass;
pub mod rate_map;
pub mod render;
pub mod resource;

use std::sync::Arc;

use super::calllog::Arg;
use super::guest_ram::RawRegion;
use super::objects::{
    AnyHandle, BufferModel, FAKE_MAX_BYTES, Fk, Kind, Model, ResourceCommon, Space, TexDesc,
    TextureModel, World, kind,
};
use super::script::{Policy, Step};
use crate::core::host::HostPtr;
use crate::core::platform::blit::ResourceRef;
use crate::core::platform::types::NsErrorText;
use crate::core::platform::values::NilCause;
use crate::core::platform::{Handle, made_again};
use crate::core::raise::RaiseResult;

/// The identity of a resource argument.
pub fn res_id(r: &ResourceRef<'_, super::platform::FakePlatform>) -> crate::core::platform::ObjId {
    match r {
        ResourceRef::Buffer(b) => b.id(),
        ResourceRef::Texture(t) => t.id(),
        ResourceRef::Icb(i) => i.id(),
    }
}

/// A resource-array argument, by identity.
pub fn res_ids(rs: &[Option<ResourceRef<'_, super::platform::FakePlatform>>]) -> Arg {
    Arg::Objs(rs.iter().map(|r| r.as_ref().map(res_id)).collect())
}

/// The answer of a send labelled [`Policy::Fatal`]: its raise died at the send, so it is never
/// `Err`.
fn fatal<T>(r: RaiseResult<T>) -> T {
    r.unwrap_or_else(|r| r.fatal())
}

impl<K: Kind> Fk<K> {
    /// An action that may raise (`RaiseResult<()>`).
    pub fn act(&self, policy: Policy, sel: &'static str, args: Vec<Arg>) -> RaiseResult<()> {
        self.call(sel, args).throws(policy, sel)
    }

    /// A query that may raise (`RaiseResult<T>`): the scripted value, else `model()`.
    pub fn thr<T: Clone + 'static>(
        &self,
        policy: Policy,
        sel: &'static str,
        args: Vec<Arg>,
        model: impl FnOnce() -> T,
    ) -> RaiseResult<T> {
        self.call(sel, args).throws_value(policy, sel, model)
    }

    /// A getter whose position is observable (a Metal C function core sends with a guest
    /// value): logged, then the scripted value, else `model()`.
    pub fn get_logged<T: Clone + 'static>(
        &self,
        sel: &'static str,
        args: Vec<Arg>,
        model: impl FnOnce() -> T,
    ) -> T {
        self.call(sel, args).getter_value(sel, model)
    }

    /// A setter whose position is observable (it aliases another property, or Metal checks its
    /// guest value): logged, with the script's death and raise outcomes. The caller then
    /// writes the model.
    pub fn set_logged(&self, sel: &'static str, args: Vec<Arg>) {
        self.call(sel, args).getter(sel);
    }

    /// The device this object belongs to: itself for a device.
    pub fn owning_device(&self) -> Option<AnyHandle> {
        if K::CLASS == <kind::Device as Kind>::CLASS {
            Some(self.erase())
        } else {
            self.state().device.as_ref().map(AnyHandle::clone_ref)
        }
    }

    fn adopt<C: Kind>(&self, c: Fk<C>) -> Fk<C> {
        let d = self.owning_device();
        c.state().device = d;
        c
    }

    /// A creator: nil, a raise or a crash when scripted, else `init(world)` (which may itself
    /// return nil). The new object belongs to this object's device.
    pub fn make<C: Kind>(
        &self,
        policy: Policy,
        sel: &'static str,
        args: Vec<Arg>,
        init: impl FnOnce(&Arc<World>) -> Option<Fk<C>>,
    ) -> RaiseResult<Option<Fk<C>>> {
        let step = self.call(sel, args);
        let w = self.world().clone();
        step.create(policy, sel, || init(&w).map(|c| self.adopt(c)))
    }

    /// [`Fk::make`], with what a nil was for: memory's where the script answers
    /// [`Step::OutOfMemory`], any other's otherwise.
    pub fn make_or_cause<C: Kind>(
        &self,
        policy: Policy,
        sel: &'static str,
        args: Vec<Arg>,
        init: impl FnOnce(&Arc<World>) -> Option<Fk<C>>,
    ) -> RaiseResult<Result<Fk<C>, NilCause>> {
        let step = self.call(sel, args);
        let nil = match step {
            Step::OutOfMemory => NilCause::Memory,
            _ => NilCause::Other,
        };
        let w = self.world().clone();
        let made = step.create(policy, sel, || init(&w).map(|c| self.adopt(c)))?;
        Ok(made.ok_or(nil))
    }

    /// A creator the Vulkan platform refuses where `refused`: nil once its call is logged and its
    /// script's raise or death taken, unless the script answers a value for it, which a test of
    /// what follows a make the platform refuses scripts to make one anyway; else as [`Fk::make`].
    pub fn make_unless_refused<C: Kind>(
        &self,
        policy: Policy,
        sel: &'static str,
        args: Vec<Arg>,
        refused: bool,
        init: impl FnOnce(&Arc<World>) -> Option<Fk<C>>,
    ) -> RaiseResult<Option<Fk<C>>> {
        let step = self.call(sel, args);
        let made = !refused || matches!(step, Step::Value(_));
        let w = self.world().clone();
        step.create(policy, sel, || {
            if made {
                init(&w).map(|c| self.adopt(c))
            } else {
                None
            }
        })
    }

    /// A creator with an `NSError **`.
    pub fn make_or_error<C: Kind>(
        &self,
        policy: Policy,
        sel: &'static str,
        args: Vec<Arg>,
        init: impl FnOnce(&Arc<World>) -> Option<Fk<C>>,
    ) -> RaiseResult<Result<Option<Fk<C>>, NsErrorText>> {
        let step = self.call(sel, args);
        let w = self.world().clone();
        step.create_or_error(policy, sel, || init(&w).map(|c| self.adopt(c)))
    }

    /// Runs `f` on the common resource state, if the kind has one.
    pub fn with_common<T>(&self, f: impl FnOnce(&mut ResourceCommon) -> T) -> Option<T> {
        self.state().common().map(f)
    }

    /// `resourceIndex`, 0 when none was assigned.
    pub fn resource_index_value(&self) -> u64 {
        self.state()
            .common_ref()
            .and_then(|c| c.index.as_ref().map(super::objects::IndexGuard::index))
            .unwrap_or(0)
    }

    /// `uniqueIdentifier`.
    pub fn unique_id_value(&self) -> u64 {
        self.state().common_ref().map_or(0, |c| c.unique_id)
    }

    /// `gpuResourceID`.
    pub fn gpu_resource_id_value(&self) -> u64 {
        self.state().common_ref().map_or(0, |c| c.gpu_resource_id)
    }

    /// Makes `gpuResourceID` answer `id` (a kind with no common state keeps answering 0).
    pub fn set_gpu_resource_id(&self, id: u64) {
        let _ = self.with_common(|c| c.gpu_resource_id = id);
    }

    /// `setPurgeableState:`: the previous state; `KeepCurrent` changes nothing.
    pub fn purgeable_swap(&self, new: u64) -> u64 {
        self.with_common(|c| {
            let prev = c.purgeable;
            if new != super::objects::PURGEABLE_KEEP_CURRENT {
                c.purgeable = new;
            }
            prev
        })
        .unwrap_or(0)
    }
}

/// A fresh common state: non-volatile, fresh identifiers, and an index in `space` when given. A
/// texture given its index answers it as its `gpuResourceID`, so one made again at it answers the
/// same.
pub fn common(w: &Arc<World>, index: Option<(Space, Option<u64>)>) -> ResourceCommon {
    ResourceCommon {
        purgeable: super::objects::PURGEABLE_NON_VOLATILE,
        index: index.map(|(s, forced)| w.alloc_index(s, forced)),
        unique_id: made_again::take_unique_identifier().unwrap_or_else(|| w.next_unique()),
        gpu_resource_id: {
            let fresh = w.next_unique();
            let given = index.and_then(|(s, given)| given.filter(|_| s == Space::TEXTURE));
            given.unwrap_or(fresh)
        },
        label: None,
    }
}

/// Where a new buffer's bytes come from.
pub enum Backing {
    /// Fresh memory the fake owns (none for private storage).
    Fresh,
    /// The caller's memory (no-copy buffers, descriptor contents, IOSurfaces, heap placement).
    At(HostPtr),
    /// Memory the fake made for a buffer whatever its storage: a dma-buf buffer's, which another
    /// API writes through its export, and whose `contents` stay NULL where its storage is
    /// private, as the Vulkan platform's do.
    #[cfg(target_os = "linux")]
    Region(Arc<RawRegion>),
}

/// A new buffer of `length` bytes with `options`. `None` when the fake cannot back it
/// ([`FAKE_MAX_BYTES`]).
pub fn new_buffer(
    w: &Arc<World>,
    length: u64,
    options: u64,
    backing: Backing,
    gpu_address: Option<u64>,
) -> Option<Fk<kind::Buffer>> {
    let storage = options.wrapping_shr(4) & 0xf;
    let (mem, contents) = match backing {
        Backing::At(p) => (None, p),
        #[cfg(target_os = "linux")]
        Backing::Region(r) => {
            let a = if storage >= 2 {
                HostPtr::NULL
            } else {
                r.addr()
            };
            (Some(r), a)
        }
        Backing::Fresh if storage >= 2 => (None, HostPtr::NULL),
        Backing::Fresh => {
            if length > FAKE_MAX_BYTES {
                return None;
            }
            let r = RawRegion::new(length)?;
            let a = r.addr();
            (Some(r), a)
        }
    };
    Some(w.new_obj(Model::Buffer(BufferModel {
        mem,
        contents,
        length,
        options,
        gpu_address: gpu_address.unwrap_or_else(|| w.alloc_gpu_va(length)),
        common: common(w, None),
        ..BufferModel::default()
    })))
}

/// A new texture over `desc` (its forced resource index honoured), a view of `parent` where
/// given: of the texture a retarget moved `parent`'s views to, where one did, followed to the
/// last ([`TextureModel::onto`]), as the Vulkan platform makes it.
pub fn new_texture(
    w: &Arc<World>,
    desc: TexDesc,
    parent: Option<AnyHandle>,
    shareable: bool,
) -> Fk<kind::Texture> {
    let forced = if desc.force_resource_index {
        desc.resource_index
    } else {
        None
    };
    w.new_obj(Model::Texture(TextureModel {
        desc,
        parent: parent.map(|parent| retargeted(w, parent)),
        onto: None,
        shareable,
        lies: None,
        texels: None,
        contents_refused: false,
        common: common(w, Some((Space::TEXTURE, forced))),
    }))
}

/// `parent`, or, where a retarget moved its views to another texture that lives
/// ([`TextureModel::onto`]), that one, followed to the last.
fn retargeted(w: &World, parent: AnyHandle) -> AnyHandle {
    let mut at = parent;
    loop {
        let texture = at.cast::<kind::Texture>();
        let onto = texture.and_then(|t| t.with_model(|m: &TextureModel| m.onto));
        match onto.and_then(|id| w.find(id)) {
            Some(next) => at = next,
            None => return at,
        }
    }
}

/// A new sampler or depth-stencil state with an index in `space` (forced when given).
pub fn new_state<C: Kind>(w: &Arc<World>, index: Option<(Space, Option<u64>)>) -> Fk<C> {
    w.new_obj(Model::State(common(w, index)))
}

#[cfg(test)]
mod tests {
    use super::super::objects::{CompleteOn, DeallocatorWatch, GPU_VA_BASE};
    use super::super::platform::FakePlatform;
    use super::super::script::Step;
    use super::*;
    use crate::core::platform::HostRange;
    use crate::core::platform::Platform;
    use crate::core::platform::command::{CommandBuffer, CommandQueue};
    use crate::core::platform::device::GpuDevice;
    use crate::core::platform::event::SharedEvent;
    use crate::core::platform::resource::{Buffer, GpuResource, Texture};
    use crate::core::platform::types::{CommandBufferStatus, MtlSize};
    use crate::core::platform::values::{
        BufferDesc, HeapDesc, IcbDesc, OptionSet, RateMapDesc, TextureDesc,
    };
    use crate::core::raise::OnFault;

    /// Buffers get a GPU VA, contents unless private, and refuse past the fake's limit
    #[test]
    fn buffers() {
        let p = FakePlatform::new();
        let d = p.device();
        let b = d
            .new_buffer_of_length(OnFault::Die, 64, 0)
            .unwrap()
            .unwrap();
        assert_eq!(b.length(), 64);
        assert!(!b.contents().is_null());
        assert!(b.gpu_address() >= GPU_VA_BASE);
        let private = d
            .new_buffer_of_length(OnFault::Die, 64, 2 << 4)
            .unwrap()
            .unwrap();
        assert!(private.contents().is_null());
        assert_eq!(GpuResource::storage_mode(&private), 2);
        assert!(
            d.new_buffer_of_length(OnFault::Die, FAKE_MAX_BYTES + 1, 0)
                .unwrap()
                .is_none()
        );
        p.script().push("newBufferWithLength:options:", Step::Nil);
        assert!(
            d.new_buffer_of_length(OnFault::Die, 64, 0)
                .unwrap()
                .is_none()
        );
        assert_eq!(p.call_log().count("newBufferWithLength:options:"), 4);
    }

    /// Textures follow their descriptor; a forced index is honoured
    #[test]
    fn textures() {
        let p = FakePlatform::new();
        let d = p.device();
        let td = p.texture_descriptor(&TextureDesc {
            width: 8,
            height: 4,
            pixel_format: 80,
            resource_index: Some((7, true)),
            ..TextureDesc::default()
        });
        let t = d.new_texture(OnFault::Die, &td).unwrap().unwrap();
        assert_eq!((Texture::width(&t), Texture::height(&t)), (8, 4));
        assert_eq!(Texture::pixel_format(&t), 80);
        assert_eq!(t.resource_index(), 7);
        let v = t.new_texture_view(81).unwrap().unwrap();
        assert_eq!(Texture::pixel_format(&v), 81);
        assert_ne!(t.unique_identifier(), v.unique_identifier());
    }

    /// Commit, completed handlers and auto-complete
    #[test]
    fn command_buffers() {
        let p = FakePlatform::new();
        let q = p.device().new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let seen = Arc::new(crate::core::sync::Mutex::new(Vec::new()));
        let s = seen.clone();
        cb.add_completed_handler(OnFault::Die, Box::new(move |i| s.lock().push(i.status)))
            .unwrap();
        cb.commit(OnFault::Die).unwrap();
        assert_eq!(cb.status(), CommandBufferStatus::SCHEDULED);
        assert_eq!(p.world().complete_all(CompleteOn::Caller), 1);
        assert_eq!(*seen.lock(), vec![CommandBufferStatus::COMPLETED]);
        p.world().set_auto_complete(Some(CompleteOn::Caller));
        let cb2 = q.command_buffer(OnFault::Die).unwrap().unwrap();
        cb2.commit(OnFault::Die).unwrap();
        assert_eq!(cb2.status(), CommandBufferStatus::COMPLETED);
    }

    /// A render command is refused, recording nothing, where the script answers nil for it, and
    /// recorded otherwise; so is a run of draws, refused where any of its commands is
    #[test]
    fn a_render_command_the_script_answers_nil_is_refused() {
        use crate::core::platform::Encoded;
        use crate::core::platform::render::{RenderCmd, RenderEncoder, VertexDraw, Vertices};
        const DRAW: &str = "drawPrimitives:vertexStart:vertexCount:";
        let p = FakePlatform::new();
        let q = p.device().new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let pass = p.new_sized_pass();
        let e = cb.render_encoder(OnFault::Die, &pass).unwrap().unwrap();
        // A draw with no pipeline state set is the platform's refusal (`impls::encoders`).
        let state = p.world().new_obj::<kind::RenderPipeline>(Model::None);
        let set = RenderCmd::SetRenderPipelineState {
            pipeline_state: Some(&state),
        };
        assert_eq!(e.encode(OnFault::Die, set), Ok(Encoded::RECORDED));
        let draw = VertexDraw {
            buffer: None,
            offset: 0,
            index: 0,
            primitive_type: 3,
            vertices: Vertices::Run { start: 0, count: 3 },
        };
        p.script().push(DRAW, Step::Nil);
        assert_eq!(
            e.encode(OnFault::Die, draw.primitives()),
            Ok(Encoded::REFUSED)
        );
        assert_eq!(
            e.encode(OnFault::Die, draw.primitives()),
            Ok(Encoded::RECORDED)
        );
        p.script().push(DRAW, Step::Default);
        p.script().push(DRAW, Step::Nil);
        assert_eq!(
            e.encode_draws(OnFault::Die, &[draw, draw, draw]),
            Ok(Encoded::REFUSED)
        );
        assert_eq!(p.call_log().count(DRAW), 5, "every draw sent");
        assert_eq!(
            e.encode_draws(OnFault::Die, &[draw, draw]),
            Ok(Encoded::RECORDED)
        );
        assert_eq!(
            e.encode(OnFault::Die, RenderCmd::EndEncoding),
            Ok(Encoded::RECORDED)
        );
    }

    /// A device answers the fake's default caps until a test sets its own
    #[test]
    fn device_caps() {
        use crate::core::platform::caps::DeviceCaps;
        let p = FakePlatform::new();
        let d = p.device();
        let read = d.caps();
        assert_eq!(*read, device::fake_caps());
        assert_eq!(read.limits.max_viewport_count, 16);
        assert_eq!(read.registry_id, super::super::platform::FAKE_REGISTRY_ID);
        let mut caps = DeviceCaps::clone(&read);
        caps.limits.max_viewport_count = 3;
        caps.flags.supports_tile_shaders = false;
        caps.families[0] = Err(crate::core::raise::Raise::foreign("supportsFamily:"));
        caps.gpu_core_count = None;
        d.set_caps(caps.clone());
        assert_eq!(*d.caps(), caps);
    }

    /// The model setters change what the free getters answer, and log nothing
    #[test]
    fn model_setters() {
        use crate::core::platform::descriptor::TextureDescriptor;
        use crate::core::platform::icb::{IndirectCommandBuffer, IndirectRenderCommand};
        use crate::core::platform::rate_map::{RateMap, RateMapDescriptor, RateMapLayerDescriptor};
        use crate::core::platform::resource::ComputePipeline;
        use crate::core::platform::types::SizeAndAlign;
        let p = FakePlatform::new();
        let d = p.device();
        let td = p.texture_descriptor(&TextureDesc {
            rotation: Some(1),
            ..TextureDesc::default()
        });
        td.set_reported_rotation(3);
        assert_eq!(td.rotation(), 3);
        let t = d.new_texture(OnFault::Die, &td).unwrap().unwrap();
        let quiet = p.call_log().mark();
        t.set_gpu_resource_id(0x77);
        t.set_protection_options(2);
        t.set_storage_mode(3);
        assert!(p.call_log().since(quiet).is_empty());
        assert_eq!(t.gpu_resource_id(), 0x77);
        assert_eq!(Texture::protection_options(&t), 2);
        assert_eq!(GpuResource::storage_mode(&t), 3);
        let rd = p.rate_map_descriptor(&RateMapDesc {
            screen_size: MtlSize::new(4, 4, 0),
            ..RateMapDesc::default()
        });
        rd.set_layer_count(3);
        assert_eq!(RateMapDescriptor::layer_count(&rd), 3);
        let layer = p
            .new_rate_map_layer(OnFault::Die, MtlSize::new(2, 2, 0))
            .unwrap()
            .unwrap();
        let quiet = p.call_log().mark();
        layer.set_sample_count(MtlSize::new(1, 1, 0));
        layer.set_horizontal_sample_storage(crate::core::host::HostPtr::NULL);
        layer.set_vertical_sample_storage(crate::core::host::HostPtr::from_addr(0x40));
        assert!(p.call_log().since(quiet).is_empty());
        assert_eq!(layer.sample_count(), MtlSize::new(1, 1, 0));
        assert!(layer.horizontal_sample_storage().is_null());
        assert_eq!(layer.vertical_sample_storage().addr(), 0x40);
        let map = d.new_rate_map(&rd).unwrap().unwrap();
        let quiet = p.call_log().mark();
        map.set_layer_count(2);
        map.set_mutability(1);
        let buffer = SizeAndAlign { size: 8, align: 4 };
        map.set_parameter_buffer_size_and_align(buffer);
        assert!(p.call_log().since(quiet).is_empty());
        assert_eq!(RateMap::layer_count(&map), 2);
        assert_eq!(map.mutability(), 1);
        assert_eq!(map.parameter_buffer_size_and_align(), buffer);
        let pipeline = d
            .new_compute_pipeline_state_for_function(None)
            .unwrap()
            .unwrap();
        pipeline.set_static_threadgroup_memory_length(0x20);
        assert_eq!(pipeline.static_threadgroup_memory_length(), 0x20);
        let icb = d
            .new_indirect_command_buffer(&super::icb::made_desc(1, 1), 4, 0)
            .unwrap()
            .unwrap();
        icb.set_size(9);
        assert_eq!(icb.size(), 9);
        // A compute command, which the Vulkan platform answers nil: made as the script answers.
        p.script()
            .always("indirectComputeCommandAtIndex:", Step::value(()));
        let cmd = icb.render_command(0).unwrap().unwrap();
        cmd.set_command_type(0x10);
        assert_eq!(cmd.command_type(), 0x10);
        assert_eq!(cmd.draw_args(), None);
        cmd.encode(crate::core::platform::icb::IcbRenderCmd::DrawPrimitives {
            primitive_type: 3,
            vertex_start: 1,
            vertex_count: 6,
            instance_count: 2,
            base_instance: 0,
        })
        .unwrap();
        assert_eq!(
            cmd.draw_args(),
            Some(crate::core::platform::icb::DrawArgs {
                primitive_type: 3,
                vertex_start: 1,
                vertex_count: 6,
                instance_count: 2,
                base_instance: 0,
            })
        );
        // A reset forgets the draw and its type.
        cmd.encode(crate::core::platform::icb::IcbRenderCmd::Reset)
            .unwrap();
        assert_eq!((cmd.draw_args(), cmd.command_type()), (None, 0));
        let compute = icb.compute_command(1).unwrap().unwrap();
        compute.set_command_type(0x20);
        assert_eq!(
            crate::core::platform::icb::IndirectComputeCommand::command_type(&compute),
            0x20
        );
    }

    /// Shared events signal and wait
    #[test]
    fn shared_events() {
        let p = FakePlatform::new();
        let e = p.device().new_shared_event().unwrap();
        e.set_signaled_value(5).unwrap();
        assert!(e.wait_until_signaled_value(5, 0));
    }

    /// A compute command is refused, recording nothing, where the script answers nil for it, and
    /// recorded otherwise: a dispatch and any other command alike.
    #[test]
    fn a_compute_command_the_script_answers_nil_is_refused() {
        use crate::core::platform::Encoded;
        use crate::core::platform::compute::{ComputeCmd, ComputeEncoder};
        const DISPATCH: &str = "dispatchThreadgroups:threadsPerThreadgroup:";
        const BARRIER: &str = "memoryBarrierWithScope:";
        let p = FakePlatform::new();
        let q = p.device().new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let e = cb.compute_encoder(OnFault::Die).unwrap().unwrap();
        // A dispatch with no pipeline state set is the platform's refusal (`impls::encoders`).
        let state = p.world().new_obj::<kind::ComputePipeline>(Model::None);
        let set = ComputeCmd::SetComputePipelineState {
            state: Some(&state),
        };
        assert_eq!(e.encode(OnFault::Die, set), Ok(Encoded::RECORDED));
        let dispatch = || ComputeCmd::DispatchThreadgroups {
            threadgroups_per_grid: MtlSize::new(1, 1, 1),
            threads_per_threadgroup: MtlSize::new(1, 1, 1),
        };
        p.script().push(DISPATCH, Step::Nil);
        assert_eq!(e.encode(OnFault::Die, dispatch()), Ok(Encoded::REFUSED));
        assert_eq!(e.encode(OnFault::Die, dispatch()), Ok(Encoded::RECORDED));
        p.script().push(BARRIER, Step::Nil);
        let barrier = ComputeCmd::MemoryBarrierWithScope { scope: 1 };
        assert_eq!(e.encode(OnFault::Die, barrier), Ok(Encoded::REFUSED));
        assert_eq!(p.call_log().count(DISPATCH), 2, "every dispatch sent");
        assert_eq!(
            e.encode(OnFault::Die, ComputeCmd::EndEncoding),
            Ok(Encoded::RECORDED)
        );
    }

    /// A no-copy buffer the device refuses, by either maker, nil or raised, drops its deallocator
    /// unrun before the make returns, on the caller's thread, as the Vulkan platform does (core's
    /// `NoCopyDeallocator`).
    #[test]
    fn a_refused_no_copy_buffer_drops_its_deallocator_unrun() {
        let p = FakePlatform::new();
        let d = p.device();
        let memory = vec![0_u8; 64];
        let bytes = HostRange::of_slice(&memory);
        let raise = Step::Raise {
            name: "NSInvalidArgumentException".to_owned(),
            reason: "a scripted raise".to_owned(),
        };
        for step in [Step::Nil, raise] {
            let watch = DeallocatorWatch::new();
            let sel = "newBufferWithBytesNoCopy:length:options:deallocator:";
            p.script().push(sel, step.clone());
            let made =
                d.new_buffer_over_host_memory(OnFault::Return, bytes, 0, Some(watch.deallocator()));
            let refused = made.is_ok_and(|b| b.is_none());
            assert_eq!(refused, matches!(step, Step::Nil), "{step:?}");
            assert!(watch.dropped_unrun_here(), "{step:?}");

            let watch = DeallocatorWatch::new();
            p.script().push("newBufferWithDescriptor:", step.clone());
            let made = d.new_buffer(BufferDesc {
                length: 64,
                options: vec![OptionSet::ResourceOptions(0)],
                pinned_gpu_address: None,
                pin_block: None,
                contents: Some(bytes),
                no_copy: true,
                deallocator: Some(watch.buffer_deallocator()),
                zero_from: None,
            });
            let refused = made.is_ok_and(|b| b.is_none());
            assert_eq!(refused, matches!(step, Step::Nil), "{step:?}");
            assert!(watch.dropped_unrun_here(), "{step:?}");
        }
    }

    /// A heap over host memory the device refuses drops its deallocator unrun before the make
    /// returns, on the caller's thread, as the Vulkan platform does.
    #[test]
    fn a_refused_heap_over_host_memory_drops_its_deallocator_unrun() {
        let p = FakePlatform::new();
        let d = p.device();
        let memory = vec![0_u8; 0x4000];
        let desc = HeapDesc {
            size: 0x4000,
            heap_type: 1,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
        };
        let watch = DeallocatorWatch::new();
        p.script().push("newHeapWithDescriptor:", Step::Nil);
        let bytes = HostRange::of_slice(&memory);
        let made = d.new_heap_over_host_memory(bytes, &desc, Some(watch.deallocator()));
        assert!(made.unwrap().heap.is_none());
        assert!(watch.dropped_unrun_here());
    }

    /// A visible function table rt would refuse is nil, as the Vulkan platform answers it, and
    /// the call is still sent: rt's length rule, the table's header and four bytes an entry past
    /// `MAX_BUFFER_LENGTH`, refuses any count whose words overflow (a guest's count of
    /// 0x40a3_ca00_0000_0000 among them) and one entry past the longest table it makes. A table
    /// within the rule is made with its entries.
    #[test]
    fn a_function_table_rt_refuses_is_nil() {
        use super::resource::rt_refuses_function_table;
        use crate::core::platform::function_table::VisibleFunctionTable;
        use crate::core::platform::resource::ComputePipeline;
        const SEL: &str = "newVisibleFunctionTableWithDescriptor:";
        let header = metal2vulkan::bind::function_table_entry_offset(0);
        let most = (metal2vulkan_runtime::MAX_BUFFER_LENGTH - header) / 4;
        assert!(
            !rt_refuses_function_table(most),
            "rt makes {most:#x} entries"
        );
        assert!(
            rt_refuses_function_table(most + 1),
            "rt refuses {:#x}",
            most + 1
        );
        let p = FakePlatform::new();
        let pipeline = p
            .device()
            .new_compute_pipeline_state_for_function(None)
            .unwrap()
            .unwrap();
        let refused = [u64::MAX, 0x40a3_ca00_0000_0000, most + 1];
        for count in refused {
            let made = pipeline.new_visible_function_table(count).unwrap();
            assert!(made.is_none(), "{count:#x} entries");
        }
        assert_eq!(p.call_log().count(SEL), refused.len(), "every make sent");
        let table = pipeline.new_visible_function_table(3).unwrap().unwrap();
        assert_eq!(table.entries(), vec![None; 3]);
        assert_eq!(table.allocated_size(), 256 + 8 * 3);
    }

    /// An indirect command buffer the Vulkan platform refuses is nil, its call still sent: one of a
    /// resource index, of command types other than one draw kind alone (every draw kind, plain and
    /// indexed draws together, a compute one), of commands that set their own pipeline state or
    /// draw with the encoder's buffers, of 32 vertex or fragment buffers, or of no commands. One
    /// in the platform's form, of 31 of each, is made, of each draw kind alone, and so is a
    /// refused one where the script answers a value for it
    #[test]
    fn an_icb_the_platform_refuses_is_nil_unless_scripted() {
        use super::icb::{DRAW_INDEXED, made_desc};
        use crate::core::platform::icb::IndirectCommandBuffer;
        const SEL: &str = "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:";
        let p = FakePlatform::new();
        let d = p.device();
        let form = made_desc(31, 31);
        assert_eq!(form.command_types, DRAW_INDEXED);
        let with = |change: fn(&mut IcbDesc)| {
            let mut desc = form;
            change(&mut desc);
            desc
        };
        let refused = [
            (with(|d| d.resource_index = Some(3)), 4),
            (with(|d| d.command_types = 0xf), 4),
            (with(|d| d.command_types = 3), 4),
            (with(|d| d.command_types = 0x20), 4),
            (with(|d| d.inherit_buffers = true), 4),
            (with(|d| d.max_vertex_buffer_bind_count = 32), 4),
            (with(|d| d.max_fragment_buffer_bind_count = 32), 4),
            (form, 0),
        ];
        for (desc, count) in refused {
            let made = d.new_indirect_command_buffer(&desc, count, 0).unwrap();
            assert!(made.is_none(), "{desc:?} of {count}");
        }
        assert_eq!(p.call_log().count(SEL), refused.len(), "every make sent");
        let made = d.new_indirect_command_buffer(&form, 4, 0).unwrap().unwrap();
        assert_eq!(made.size(), 4);
        let own_states = with(|d| d.inherit_pipeline_state = false);
        let made = d.new_indirect_command_buffer(&own_states, 4, 0).unwrap();
        assert!(made.is_some(), "commands of their own states");
        for command_types in [1, 4, 8] {
            let desc = IcbDesc {
                command_types,
                ..form
            };
            let made = d.new_indirect_command_buffer(&desc, 4, 0).unwrap();
            assert!(made.is_some(), "{command_types}");
        }
        p.script().push(SEL, Step::value(()));
        let (compute, count) = refused[3];
        let made = d
            .new_indirect_command_buffer(&compute, count, 0)
            .unwrap()
            .unwrap();
        assert_eq!(made.size(), 4);
        assert!(
            d.new_indirect_command_buffer(&compute, count, 0)
                .unwrap()
                .is_none()
        );
    }

    /// The CPU's take of an indirect command buffer's render command answers the same command for
    /// its index, and nil past the buffer's commands; its take of a compute command answers nil,
    /// as the Vulkan platform answers one of its buffers of draws, unless the script answers a
    /// value for it. A reset of a range resets the commands inside it alone
    #[test]
    fn an_icbs_render_commands_are_answered_and_its_compute_commands_nil_unless_scripted() {
        use crate::core::platform::icb::{
            IcbRenderCmd, IndirectCommandBuffer, IndirectRenderCommand,
        };
        const RENDER: &str = "indirectRenderCommandAtIndex:";
        const COMPUTE: &str = "indirectComputeCommandAtIndex:";
        const RESET: &str = "resetWithRange:";
        let p = FakePlatform::new();
        let icb = p
            .device()
            .new_indirect_command_buffer(&super::icb::made_desc(1, 1), 4, 0)
            .unwrap()
            .unwrap();
        assert!(icb.render_command(4).unwrap().is_none(), "past the size");
        assert!(icb.compute_command(1).unwrap().is_none());
        assert_eq!(
            (p.call_log().count(RENDER), p.call_log().count(COMPUTE)),
            (1, 1),
            "both sent"
        );
        let [first, second] = [0, 1].map(|i| icb.render_command(i).unwrap().unwrap());
        for command in [&first, &second] {
            command.encode(IcbRenderCmd::SetBarrier).unwrap();
        }
        icb.reset_with_range(0, 1).unwrap();
        assert_eq!(p.call_log().count(RESET), 1, "one call");
        assert!(!first.has_barrier(), "reset");
        assert!(second.has_barrier(), "outside the range");
        let again = icb.render_command(0).unwrap().unwrap();
        assert_eq!(again.id(), first.id(), "the same command");
        p.script().push(RENDER, Step::Nil);
        assert!(icb.render_command(0).unwrap().is_none(), "as scripted");
        p.script().push(COMPUTE, Step::value(()));
        assert!(icb.compute_command(1).unwrap().is_some(), "as scripted");
    }

    /// The Vulkan platform makes no encoder of a command buffer, and records no signal or wait
    /// of it, while an encoder of it is open or once it is committed: each such make answers nil
    /// and the signal signals nothing, their calls still sent. An encoder ended, or dropped
    /// unended, is closed, and the next is made
    #[test]
    fn an_encoder_or_signal_with_an_encoder_open_or_after_commit_is_refused() {
        use crate::core::platform::EventRef;
        use crate::core::platform::blit::{BlitCmd, BlitEncoder};
        use crate::core::platform::compute::{ComputeCmd, ComputeEncoder};
        use crate::core::platform::descriptor::RenderPassDescriptor;
        use crate::core::platform::values::{ComputePassDesc, PassSet};
        const SIGNAL: &str = "encodeSignalEvent:value:";
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let (refused, signalled) = (d.new_shared_event().unwrap(), d.new_shared_event().unwrap());
        let pass = p.new_render_pass_descriptor();
        pass.set_pass(&PassSet {
            render_target_width: Some(8),
            render_target_height: Some(8),
            default_raster_sample_count: Some(1),
            ..PassSet::default()
        });
        let compute_pass = ComputePassDesc::default();
        let blit = cb.blit_encoder(OnFault::Die).unwrap().unwrap();
        assert!(cb.blit_encoder(OnFault::Die).unwrap().is_none());
        assert!(cb.compute_encoder(OnFault::Die).unwrap().is_none());
        assert!(cb.render_encoder(OnFault::Die, &pass).unwrap().is_none());
        assert!(
            cb.compute_encoder_for_pass(&compute_pass)
                .unwrap()
                .is_none()
        );
        cb.encode_signal(Some(EventRef::Shared(&refused)), 1)
            .unwrap();
        cb.encode_wait(Some(EventRef::Shared(&refused)), 1).unwrap();
        blit.encode(OnFault::Die, BlitCmd::EndEncoding)
            .unwrap()
            .go_on();
        let compute = cb.compute_encoder(OnFault::Die).unwrap().unwrap();
        assert!(cb.render_encoder(OnFault::Die, &pass).unwrap().is_none());
        drop(compute);
        let render = cb.render_encoder(OnFault::Die, &pass).unwrap().unwrap();
        assert!(cb.compute_encoder(OnFault::Die).unwrap().is_none());
        drop(render);
        let compute = cb.compute_encoder_for_pass(&compute_pass).unwrap().unwrap();
        compute
            .encode(OnFault::Die, ComputeCmd::EndEncoding)
            .unwrap()
            .go_on();
        cb.encode_signal(Some(EventRef::Shared(&signalled)), 1)
            .unwrap();
        cb.commit(OnFault::Die).unwrap();
        assert!(
            cb.blit_encoder(OnFault::Die).unwrap().is_none(),
            "committed"
        );
        cb.encode_signal(Some(EventRef::Shared(&refused)), 2)
            .unwrap();
        let log = p.call_log();
        assert_eq!(log.count(SIGNAL), 3, "every signal sent");
        assert_eq!(log.count("encodeWaitForEvent:value:"), 1, "the wait sent");
        assert_eq!(
            log.count("blitCommandEncoder"),
            3,
            "every blit encoder's make sent"
        );
        p.world().complete_all(CompleteOn::Caller);
        assert_eq!(
            (refused.signaled_value(), signalled.signaled_value()),
            (0, 1)
        );
    }

    /// The Vulkan platform makes no render encoder of a pass it refuses (`impls::pass`), the call
    /// still sent: of no attachment with no render target width, height or default raster sample
    /// count; of a colour attachment whose texture is no render target, or of a depth format; one
    /// that resolves into no resolve texture, or stores `CustomSampleDepthStore`; of a load action
    /// Metal has none of; and of attachments of two sample counts. A sized pass, and an attachment
    /// of a render target, are made
    #[test]
    fn a_pass_the_platform_refuses_makes_no_encoder() {
        use crate::core::platform::descriptor::RenderPassDescriptor;
        use crate::core::platform::values::{ColorAttachmentSet, PassSet};
        const RENDER_TARGET: u64 = 0x5;
        /// A colour attachment of `texture`.
        fn of(texture: &Fk<kind::Texture>) -> ColorAttachmentSet<'_, FakePlatform> {
            ColorAttachmentSet {
                texture: Some(Some(texture)),
                ..ColorAttachmentSet::default()
            }
        }
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let made = |pass: &Fk<kind::RenderPassDescriptor>| {
            let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
            cb.render_encoder(OnFault::Die, pass).unwrap().is_some()
        };
        let sized = |width, height, samples| {
            let pass = p.new_render_pass_descriptor();
            pass.set_pass(&PassSet {
                render_target_width: width,
                render_target_height: height,
                default_raster_sample_count: samples,
                ..PassSet::default()
            });
            pass
        };
        assert!(!made(&p.new_render_pass_descriptor()), "no size");
        assert!(!made(&sized(None, Some(8), Some(1))), "no width");
        assert!(!made(&sized(Some(8), None, Some(1))), "no height");
        assert!(!made(&sized(Some(8), Some(8), None)), "no sample count");
        assert!(made(&sized(Some(8), Some(8), Some(1))));
        let texture = |pixel_format, usage, sample_count| {
            let desc = p.texture_descriptor(&TextureDesc {
                texture_type: if sample_count > 1 { 4 } else { 2 },
                pixel_format,
                width: 8,
                height: 8,
                sample_count,
                usage,
                ..TextureDesc::default()
            });
            d.new_texture(OnFault::Die, &desc).unwrap().unwrap()
        };
        let colours = |sets: &[ColorAttachmentSet<'_, FakePlatform>]| {
            let pass = p.new_render_pass_descriptor();
            for (index, set) in (0..).zip(sets) {
                pass.set_color_attachment(OnFault::Die, index, set).unwrap();
            }
            pass
        };
        let read = texture(80, 0x1, 1);
        let target = texture(80, RENDER_TARGET, 1);
        let depth = texture(252, RENDER_TARGET, 1);
        let four = texture(80, RENDER_TARGET, 4);
        assert!(!made(&colours(&[of(&read)])), "no render target");
        assert!(made(&colours(&[of(&target)])));
        assert!(!made(&colours(&[of(&depth)])), "a depth format");
        let stored = |store_action| ColorAttachmentSet {
            store_action: Some(store_action),
            ..of(&four)
        };
        assert!(!made(&colours(&[stored(2)])), "a resolve into nothing");
        assert!(!made(&colours(&[stored(5)])), "CustomSampleDepthStore");
        assert!(made(&colours(&[stored(1)])));
        let loaded = ColorAttachmentSet {
            load_action: Some(3),
            ..of(&target)
        };
        assert!(!made(&colours(&[loaded])), "no Metal load action");
        assert!(
            !made(&colours(&[of(&target), of(&four)])),
            "two sample counts"
        );
        let sent = p.call_log().count("renderCommandEncoderWithDescriptor:");
        assert_eq!(sent, 13, "every make sent");
    }

    /// A texture placed in a heap is made where the Vulkan platform places one: at a multiple of
    /// the fake's alignment, 16 KiB, with all its bytes inside the heap. One off the alignment,
    /// past the heap's end, at an offset past it or whose end overflows is nil, as the platform
    /// answers it, and its call is still sent
    #[test]
    fn a_heap_texture_off_its_alignment_or_past_its_heap_is_nil() {
        use crate::core::platform::resource::Heap;
        const SEL: &str = "newTextureWithDescriptor:offset:";
        let p = FakePlatform::new();
        let desc = HeapDesc {
            size: 0x1_0000,
            heap_type: 1,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
        };
        let heap = p.device().new_heap(&desc).unwrap().heap.unwrap();
        // 64 x 64 texels of 4 bytes: 16 KiB, one block of the fake's.
        let td = p.texture_descriptor(&TextureDesc {
            width: 64,
            height: 64,
            pixel_format: 80,
            ..TextureDesc::default()
        });
        for offset in [0, 0x4000, 0xc000] {
            assert!(
                heap.new_texture(&td, offset).unwrap().is_some(),
                "{offset:#x}"
            );
        }
        let refused = [0x1000, 0x4004, 0x1_0000, 0x1_4000, u64::MAX - 0x3fff];
        for offset in refused {
            assert!(
                heap.new_texture(&td, offset).unwrap().is_none(),
                "{offset:#x}"
            );
        }
        assert_eq!(
            p.call_log().count(SEL),
            3 + refused.len(),
            "every make sent"
        );
    }

    /// A placement heap places a resource of its modes: a texture whose descriptor sets other
    /// modes, a buffer of other modes or off 256 bytes, and any resource of an automatic heap,
    /// are nil, as the Vulkan platform answers them; a descriptor that sets no options takes the
    /// heap's
    #[test]
    fn a_heap_places_only_resources_of_its_modes_and_type() {
        use crate::core::platform::resource::Heap;
        let p = FakePlatform::new();
        let heap = |heap_type: i64| {
            let desc = HeapDesc {
                size: 0x1_0000,
                heap_type,
                options: vec![OptionSet::ResourceOptions(2 << 4)],
                pinned_gpu_address: None,
                pin_block: None,
            };
            p.device().new_heap(&desc).unwrap().heap.unwrap()
        };
        let (placement, automatic) = (heap(1), heap(0));
        let texture = |options: Option<u64>| {
            p.texture_descriptor(&TextureDesc {
                width: 64,
                height: 64,
                resource_options: options,
                ..TextureDesc::default()
            })
        };
        let private = Some(2 << 4);
        for (options, made) in [(None, true), (private, true), (Some(0), false)] {
            let t = placement.new_texture(&texture(options), 0).unwrap();
            assert_eq!(t.is_some(), made, "{options:?}");
        }
        assert!(
            automatic
                .new_texture(&texture(private), 0)
                .unwrap()
                .is_none()
        );
        for (options, offset, made) in [(2 << 4, 0x100, true), (0, 0, false), (2 << 4, 0x80, false)]
        {
            let b = placement
                .new_buffer_of_length(0x100, options, offset)
                .unwrap();
            assert_eq!(b.is_some(), made, "{options:#x} at {offset:#x}");
        }
        assert!(
            automatic
                .new_buffer_of_length(0x100, 2 << 4, 0)
                .unwrap()
                .is_none()
        );
    }

    /// A view of a texture's levels and slices is made where the Vulkan platform makes one, each
    /// range inside the texture's (a cube's six faces each a slice); one of an empty range, or
    /// past the texture's levels or slices, is nil, and its call is still sent
    #[test]
    fn a_view_past_its_textures_levels_or_slices_is_nil() {
        use crate::core::platform::types::NsRange;
        const SEL: &str = "newTextureViewWithPixelFormat:textureType:levels:slices:";
        let p = FakePlatform::new();
        let d = p.device();
        let array = p.texture_descriptor(&TextureDesc {
            texture_type: 3,
            width: 16,
            height: 16,
            mipmap_level_count: 4,
            array_length: 3,
            ..TextureDesc::default()
        });
        let t = d.new_texture(OnFault::Die, &array).unwrap().unwrap();
        type Tex = <FakePlatform as Platform>::Texture;
        let view = |t: &Tex, levels: (u64, u64), slices: (u64, u64)| {
            let levels = NsRange::new(levels.0, levels.1);
            let slices = NsRange::new(slices.0, slices.1);
            t.new_texture_subview(70, 3, levels, slices)
                .unwrap()
                .is_some()
        };
        assert!(view(&t, (0, 4), (0, 3)));
        assert!(view(&t, (3, 1), (2, 1)));
        let refused = [
            ((0, 0), (0, 1)),
            ((3, 2), (0, 1)),
            ((0, 1), (0, 0)),
            ((0, 1), (2, 2)),
            ((u64::MAX, 2), (0, 1)),
        ];
        for (levels, slices) in refused {
            assert!(!view(&t, levels, slices), "{levels:?} {slices:?}");
        }
        let cube = p.texture_descriptor(&TextureDesc {
            texture_type: 5,
            width: 16,
            height: 16,
            ..TextureDesc::default()
        });
        let c = d.new_texture(OnFault::Die, &cube).unwrap().unwrap();
        assert!(view(&c, (0, 1), (5, 1)), "a cube's sixth face");
        assert!(!view(&c, (0, 1), (6, 1)), "past a cube's faces");
        assert_eq!(
            p.call_log().count(SEL),
            4 + refused.len(),
            "every make sent"
        );
    }

    /// A copy or fill is refused, recording nothing, where the Vulkan platform refuses it for
    /// where it reaches: a range past a buffer or meeting its own source, a fill of no bytes or
    /// past its buffer, a region outside a texture, rows closer than the region's or bytes past
    /// the buffer (each texel of RGBA8Unorm 4 bytes), and slices past a texture's; the same
    /// commands inside are recorded
    #[test]
    fn a_blit_past_what_it_names_is_refused() {
        use crate::core::platform::Encoded;
        use crate::core::platform::blit::{BlitCmd, BlitEncoder};
        use crate::core::platform::types::{MtlOrigin, NsRange};
        const FILL: &str = "fillBuffer:range:value:";
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let e = cb.blit_encoder(OnFault::Die).unwrap().unwrap();
        let a = d
            .new_buffer_of_length(OnFault::Die, 0x1000, 0)
            .unwrap()
            .unwrap();
        let b = d
            .new_buffer_of_length(OnFault::Die, 0x1000, 0)
            .unwrap()
            .unwrap();
        let td = p.texture_descriptor(&TextureDesc {
            width: 16,
            height: 16,
            ..TextureDesc::default()
        });
        let t = d.new_texture(OnFault::Die, &td).unwrap().unwrap();
        let u = d.new_texture(OnFault::Die, &td).unwrap().unwrap();
        let copy = |from: u64, to: u64, size: u64| BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&a),
            source_offset: from,
            destination_buffer: Some(&b),
            destination_offset: to,
            size,
        };
        let fill = |location: u64, length: u64| BlitCmd::FillBuffer {
            buffer: &a,
            range: NsRange::new(location, length),
            value: 0,
        };
        let upload = |offset: u64, bytes_per_row: u64, size: MtlSize, origin: MtlOrigin| {
            BlitCmd::CopyBufferToTexture {
                source_buffer: &a,
                source_offset: offset,
                source_bytes_per_row: bytes_per_row,
                source_bytes_per_image: 0x400,
                source_size: size,
                destination_texture: &t,
                destination_slice: 0,
                destination_level: 0,
                destination_origin: origin,
            }
        };
        let slices = |level: u64, levels: u64| BlitCmd::CopyTextureSlices {
            source_texture: &t,
            source_slice: 0,
            source_level: level,
            destination_texture: &u,
            destination_slice: 0,
            destination_level: level,
            slice_count: 1,
            level_count: levels,
        };
        let (at, whole) = (MtlOrigin::new(0, 0, 0), MtlSize::new(16, 16, 1));
        let recorded = [
            copy(0, 0x800, 0x800),
            fill(0, 0x1000),
            upload(0, 64, whole, at),
            upload(0x400, 64, MtlSize::new(8, 8, 1), MtlOrigin::new(8, 8, 0)),
            slices(0, 1),
        ];
        for cmd in recorded {
            assert_eq!(e.encode(OnFault::Die, cmd), Ok(Encoded::RECORDED));
        }
        let same = BlitCmd::CopyBufferToBuffer {
            source_buffer: Some(&a),
            source_offset: 0,
            destination_buffer: Some(&a),
            destination_offset: 0x10,
            size: 0x20,
        };
        let refused = [
            copy(0x800, 0, 0x801),
            copy(0, u64::MAX, 2),
            same,
            fill(0, 0),
            fill(0xf00, 0x101),
            upload(0, 60, whole, at),
            upload(2, 64, whole, at),
            upload(0xc04, 64, whole, at),
            upload(0, 64, whole, MtlOrigin::new(1, 0, 0)),
            slices(0, 2),
            slices(1, 1),
        ];
        for cmd in refused {
            assert_eq!(e.encode(OnFault::Die, cmd), Ok(Encoded::REFUSED));
        }
        assert_eq!(p.call_log().count(FILL), 3, "every fill sent");
    }

    /// A copy between a texture placed in a heap and memory of the heap it aliases is refused,
    /// recording nothing, as the Vulkan platform refuses it: a region of another texture placed
    /// over it, or of a texture in place over a buffer placed over it, and a buffer's bytes placed
    /// over it, either way, which Metal's validation stops (`Refusal::AliasingCopy`, counted as
    /// `rt-refused-metal`); and a whole level into a whole level between two textures placed over
    /// each other, which the platform builds no order for (`Gap::OverlappingCopy`, counted as
    /// `rt-refused-gap`). The same copies of memory apart, or of another heap's, and a copy
    /// between two textures in place over one buffer, are recorded
    #[test]
    fn a_copy_between_a_heap_texture_and_memory_it_aliases_is_refused() {
        use crate::core::platform::Encoded;
        use crate::core::platform::blit::{BlitCmd, BlitEncoder};
        use crate::core::platform::resource::Heap;
        use crate::core::platform::types::MtlOrigin;
        type Tex = Fk<kind::Texture>;
        type Buf = Fk<kind::Buffer>;
        type Cmd<'a> = BlitCmd<'a, FakePlatform>;
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let e = cb.blit_encoder(OnFault::Die).unwrap().unwrap();
        let heap = || {
            let desc = HeapDesc {
                size: 0x1_0000,
                heap_type: 1,
                options: vec![OptionSet::ResourceOptions(0)],
                pinned_gpu_address: None,
                pin_block: None,
            };
            d.new_heap(&desc).unwrap().heap.unwrap()
        };
        let (h, other) = (heap(), heap());
        // 64 x 64 texels of 4 bytes: 16 KiB, one block of the fake's, rows of 256 bytes.
        let td = p.texture_descriptor(&TextureDesc {
            width: 64,
            height: 64,
            pixel_format: 70,
            ..TextureDesc::default()
        });
        let placed =
            |heap: &Fk<kind::Heap>, offset| heap.new_texture(&td, offset).unwrap().unwrap();
        let (a, b, apart) = (placed(&h, 0), placed(&h, 0), placed(&h, 0x4000));
        let elsewhere = placed(&other, 0);
        let buffer = |offset| h.new_buffer_of_length(0x4000, 0, offset).unwrap().unwrap();
        let (under, beside) = (buffer(0x8000), buffer(0xc000));
        let c = placed(&h, 0x8000);
        let over = |buffer: &Buf| {
            (buffer.new_texture(OnFault::Die, &td, 0, 256))
                .unwrap()
                .unwrap()
        };
        let (first, second) = (over(&under), over(&under));
        const AT: MtlOrigin = MtlOrigin { x: 0, y: 0, z: 0 };
        fn region<'a>(source: &'a Tex, destination: &'a Tex, side: u64) -> Cmd<'a> {
            BlitCmd::CopyTextureRegion {
                source_texture: source,
                source_slice: 0,
                source_level: 0,
                source_origin: AT,
                source_size: MtlSize::new(side, side, 1),
                destination_texture: destination,
                destination_slice: 0,
                destination_level: 0,
                destination_origin: AT,
            }
        }
        fn slices<'a>(source: &'a Tex, destination: &'a Tex) -> Cmd<'a> {
            BlitCmd::CopyTextureSlices {
                source_texture: source,
                source_slice: 0,
                source_level: 0,
                destination_texture: destination,
                destination_slice: 0,
                destination_level: 0,
                slice_count: 1,
                level_count: 1,
            }
        }
        fn upload<'a>(source: &'a Buf, destination: &'a Tex) -> Cmd<'a> {
            BlitCmd::CopyBufferToTexture {
                source_buffer: source,
                source_offset: 0,
                source_bytes_per_row: 256,
                source_bytes_per_image: 0x4000,
                source_size: MtlSize::new(64, 64, 1),
                destination_texture: destination,
                destination_slice: 0,
                destination_level: 0,
                destination_origin: AT,
            }
        }
        fn download<'a>(source: &'a Tex, destination: &'a Buf) -> Cmd<'a> {
            BlitCmd::CopyTextureToBuffer {
                source_texture: source,
                source_slice: 0,
                source_level: 0,
                source_origin: AT,
                source_size: MtlSize::new(64, 64, 1),
                destination_buffer: destination,
                destination_offset: 0,
                destination_bytes_per_row: 256,
                destination_bytes_per_image: 0x4000,
            }
        }
        let recorded = [
            region(&a, &apart, 8),
            region(&a, &elsewhere, 64),
            slices(&a, &apart),
            region(&first, &second, 8),
            upload(&beside, &c),
            download(&c, &beside),
        ];
        for cmd in recorded {
            assert_eq!(e.encode(OnFault::Die, cmd), Ok(Encoded::RECORDED));
        }
        let refused = [
            region(&a, &b, 8),
            region(&a, &b, 64),
            slices(&a, &b),
            region(&first, &c, 8),
            upload(&under, &c),
            download(&c, &under),
        ];
        for cmd in refused {
            assert_eq!(e.encode(OnFault::Die, cmd), Ok(Encoded::REFUSED));
        }
    }

    /// A texture over a buffer is made where the Vulkan platform makes one: 2D of one level,
    /// rows a whole number of texels apart and at least a row, from an offset of whole texels,
    /// every texel inside the buffer (RGBA8Unorm's of 4 bytes); one of another shape, off the
    /// texels or past the buffer is nil, and its call is still sent. The tiled form takes more
    /// than one level by the same rows, but of a block-compressed, depth or stencil format
    /// (`BC1_RGBA`, `Depth32Float`, `Stencil8`) is nil at any level count, as the runtime refuses
    /// it (`Refusal::BufferTextureFormat`).
    #[test]
    fn a_texture_over_a_buffer_off_its_texels_or_past_the_buffer_is_nil() {
        const SEL: &str = "newTextureWithDescriptor:offset:bytesPerRow:";
        let p = FakePlatform::new();
        let d = p.device();
        let b = d
            .new_buffer_of_length(OnFault::Die, 0x1000, 0)
            .unwrap()
            .unwrap();
        let over = |desc: TextureDesc, offset: u64, bytes_per_row: u64| {
            let td = p.texture_descriptor(&desc);
            (b.new_texture(OnFault::Die, &td, offset, bytes_per_row)
                .unwrap())
            .is_some()
        };
        let plain = TextureDesc {
            width: 16,
            height: 16,
            ..TextureDesc::default()
        };
        // 16 rows of 64 bytes, 256 apart: 15 * 256 + 64 bytes from the offset.
        assert!(over(plain, 0, 256));
        assert!(over(plain, 0x1000 - 15 * 256 - 64, 256));
        let array = TextureDesc {
            texture_type: 3,
            array_length: 2,
            ..plain
        };
        let levels = TextureDesc {
            mipmap_level_count: 2,
            ..plain
        };
        let refused = [
            (plain, 0, 60),
            (plain, 2, 256),
            (plain, 0, 258),
            (plain, 0x1000 - 15 * 256 - 60, 256),
            (array, 0, 256),
            (levels, 0, 256),
        ];
        for (desc, offset, bytes_per_row) in refused {
            assert!(
                !over(desc, offset, bytes_per_row),
                "{desc:?} {offset:#x} {bytes_per_row}"
            );
        }
        assert_eq!(
            p.call_log().count(SEL),
            2 + refused.len(),
            "every make sent"
        );
        let tiled = |desc: &TextureDesc, offset: u64| {
            let td = p.texture_descriptor(desc);
            (b.new_tiled_texture(&td, offset, 256).unwrap()).is_some()
        };
        assert!(tiled(&levels, 0));
        assert!(!tiled(&levels, 0x100));
        for pixel_format in [130, 252, 253] {
            for mipmap_level_count in [1, 2] {
                let desc = TextureDesc {
                    pixel_format,
                    mipmap_level_count,
                    ..plain
                };
                assert!(!tiled(&desc, 0), "{desc:?}");
            }
        }
    }

    /// A compute command after `endEncoding`, a dispatch with no pipeline state set or with nil
    /// set since, and a buffer offset set at a slot no buffer is bound at are refused, recording
    /// nothing, as the Vulkan platform refuses them; a visible function table binds its slot as a
    /// buffer does, and nil unbinds it ([`encoders`]).
    #[test]
    fn a_compute_command_its_encoder_keeps_nothing_for_is_refused() {
        use crate::core::platform::Encoded;
        const RECORDED: Encoded = Encoded::RECORDED;
        const REFUSED: Encoded = Encoded::REFUSED;
        use crate::core::platform::compute::{ComputeCmd, ComputeEncoder};
        use crate::core::platform::types::NsRange;
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let e = cb.compute_encoder(OnFault::Die).unwrap().unwrap();
        let state = p.world().new_obj::<kind::ComputePipeline>(Model::None);
        let table = p.world().new_obj::<kind::VisibleFunctionTable>(Model::None);
        let buffer = d
            .new_buffer_of_length(OnFault::Die, 64, 0)
            .unwrap()
            .unwrap();
        let buffers = [Some(&buffer)];
        let send = |cmd| e.encode(OnFault::Die, cmd).unwrap();
        let dispatch = || ComputeCmd::DispatchThreadgroups {
            threadgroups_per_grid: MtlSize::new(1, 1, 1),
            threads_per_threadgroup: MtlSize::new(1, 1, 1),
        };
        let offset = |index| ComputeCmd::SetBufferOffset { offset: 4, index };
        let set = |state| ComputeCmd::SetComputePipelineState { state };
        let table_at = |function_table| ComputeCmd::SetVisibleFunctionTable {
            function_table,
            buffer_index: 2,
        };
        let bind = ComputeCmd::SetBuffers {
            buffers: &buffers,
            offsets: &[0],
            range: NsRange::new(0, 1),
        };
        assert_eq!(send(dispatch()), REFUSED, "no pipeline state set");
        assert_eq!(send(set(Some(&state))), RECORDED);
        assert_eq!(send(dispatch()), RECORDED);
        assert_eq!(send(set(None)), RECORDED);
        assert_eq!(send(dispatch()), REFUSED, "nil set since");
        assert_eq!(send(offset(0)), REFUSED, "no buffer at 0");
        assert_eq!(send(bind), RECORDED);
        assert_eq!(send(offset(0)), RECORDED);
        assert_eq!(send(offset(2)), REFUSED, "no buffer at 2");
        assert_eq!(send(table_at(Some(&table))), RECORDED);
        assert_eq!(send(offset(2)), RECORDED, "a table's slot");
        assert_eq!(send(table_at(None)), RECORDED);
        assert_eq!(send(offset(2)), REFUSED, "a table's slot unbound");
        assert_eq!(send(ComputeCmd::EndEncoding), RECORDED);
        assert_eq!(
            send(ComputeCmd::MemoryBarrierWithScope { scope: 1 }),
            REFUSED
        );
        assert_eq!(send(ComputeCmd::EndEncoding), REFUSED, "ended");
        let sent = p
            .call_log()
            .count("dispatchThreadgroups:threadsPerThreadgroup:");
        assert_eq!(sent, 3, "every dispatch sent");
    }

    /// A render command after `endEncoding`, a draw or an execution with no pipeline state set or
    /// with nil set since, and a vertex or fragment buffer offset set at a slot no buffer of its
    /// table is bound at are refused, recording nothing, as the Vulkan platform refuses them
    /// ([`encoders`]).
    #[test]
    fn a_render_command_its_encoder_keeps_nothing_for_is_refused() {
        use crate::core::platform::Encoded;
        const RECORDED: Encoded = Encoded::RECORDED;
        const REFUSED: Encoded = Encoded::REFUSED;
        use crate::core::platform::render::{RenderCmd, RenderEncoder};
        use crate::core::platform::types::NsRange;
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let pass = p.new_sized_pass();
        let e = cb.render_encoder(OnFault::Die, &pass).unwrap().unwrap();
        let state = p.world().new_obj::<kind::RenderPipeline>(Model::None);
        let icb = p.world().new_obj::<kind::Icb>(Model::None);
        icb.set_size(4);
        let buffer = d
            .new_buffer_of_length(OnFault::Die, 64, 0)
            .unwrap()
            .unwrap();
        let buffers = [Some(&buffer)];
        let send = |cmd| e.encode(OnFault::Die, cmd).unwrap();
        let draw = || RenderCmd::DrawPrimitives {
            primitive_type: 3,
            vertex_start: 0,
            vertex_count: 3,
        };
        let execute = || RenderCmd::ExecuteCommandsInBuffer {
            indirect_command_buffer: &icb,
            execution_range: NsRange::new(0, 1),
        };
        let set = |pipeline_state| RenderCmd::SetRenderPipelineState { pipeline_state };
        let vertex_offset = |index| RenderCmd::SetVertexBufferOffset { offset: 4, index };
        let fragment_offset = |index| RenderCmd::SetFragmentBufferOffset { offset: 4, index };
        assert_eq!(send(draw()), REFUSED, "no pipeline state set");
        assert_eq!(send(execute()), REFUSED, "no pipeline state set");
        assert_eq!(send(set(Some(&state))), RECORDED);
        assert_eq!(send(draw()), RECORDED);
        assert_eq!(send(execute()), RECORDED);
        assert_eq!(send(set(None)), RECORDED);
        assert_eq!(send(draw()), REFUSED, "nil set since");
        assert_eq!(send(vertex_offset(1)), REFUSED, "no vertex buffer at 1");
        let vertex = RenderCmd::SetVertexBuffer {
            buffer: Some(&buffer),
            offset: 0,
            index: 1,
        };
        assert_eq!(send(vertex), RECORDED);
        assert_eq!(send(vertex_offset(1)), RECORDED);
        assert_eq!(
            send(fragment_offset(1)),
            REFUSED,
            "the fragment table's slot"
        );
        let fragments = RenderCmd::SetFragmentBuffers {
            buffers: &buffers,
            offsets: &[0],
            range: NsRange::new(1, 1),
        };
        assert_eq!(send(fragments), RECORDED);
        assert_eq!(send(fragment_offset(1)), RECORDED);
        let unbind = RenderCmd::SetVertexBuffer {
            buffer: None,
            offset: 0,
            index: 1,
        };
        assert_eq!(send(unbind), RECORDED);
        assert_eq!(send(vertex_offset(1)), REFUSED, "unbound");
        assert_eq!(send(RenderCmd::EndEncoding), RECORDED);
        assert_eq!(send(RenderCmd::SetCullMode { cull_mode: 0 }), REFUSED);
        assert_eq!(send(RenderCmd::EndEncoding), REFUSED, "ended");
        let sent = p
            .call_log()
            .count("drawPrimitives:vertexStart:vertexCount:");
        assert_eq!(sent, 3, "every draw sent");
    }

    /// A compute command past what the Vulkan platform takes is refused, recording nothing: a
    /// size past 32 bits, a nil indirect buffer, what rt has not built, an execution of an
    /// indirect command buffer, a list of another length than its range or past the slots (whose
    /// entries before them bind), a bind past the slots, an imageblock off its rule, a usage past
    /// sample, and a nil resource in a concurrent encoder; a compute pass of a dispatch type no
    /// `MTLDispatchType` is makes no encoder ([`encoders`]).
    #[test]
    fn a_compute_command_past_what_the_platform_takes_is_refused() {
        use crate::core::platform::Encoded;
        const RECORDED: Encoded = Encoded::RECORDED;
        const REFUSED: Encoded = Encoded::REFUSED;
        use crate::core::platform::compute::{ComputeCmd, ComputeEncoder};
        use crate::core::platform::types::NsRange;
        use crate::core::platform::values::ComputePassDesc;
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let e = cb.compute_encoder(OnFault::Die).unwrap().unwrap();
        let state = p.world().new_obj::<kind::ComputePipeline>(Model::None);
        let icb = p.world().new_obj::<kind::Icb>(Model::None);
        let buffer = d
            .new_buffer_of_length(OnFault::Die, 64, 0)
            .unwrap()
            .unwrap();
        let send = |cmd| e.encode(OnFault::Die, cmd).unwrap();
        let one = MtlSize::new(1, 1, 1);
        let wide = MtlSize::new(1 << 32, 1, 1);
        let set = ComputeCmd::SetComputePipelineState {
            state: Some(&state),
        };
        assert_eq!(send(set), RECORDED);
        let dispatch = |threadgroups_per_grid| ComputeCmd::DispatchThreadgroups {
            threadgroups_per_grid,
            threads_per_threadgroup: one,
        };
        assert_eq!(send(dispatch(one)), RECORDED);
        assert_eq!(send(dispatch(wide)), REFUSED, "a grid past 32 bits");
        let indirect = ComputeCmd::DispatchThreadgroupsIndirect {
            indirect_buffer: None,
            indirect_buffer_offset: 0,
            threads_per_threadgroup: one,
        };
        assert_eq!(send(indirect), REFUSED, "a nil indirect buffer");
        let unbuilt = [
            ComputeCmd::DispatchThreadsIndirect {
                indirect_buffer: Some(&buffer),
                indirect_buffer_offset: 0,
            },
            ComputeCmd::EncodeStartElse,
            ComputeCmd::SetStageInRegionIndirect {
                indirect_buffer: &buffer,
                indirect_buffer_offset: 0,
            },
            ComputeCmd::ExecuteCommandsInBuffer {
                indirect_command_buffer: &icb,
                execution_range: NsRange::new(0, 1),
            },
        ];
        for cmd in unbuilt {
            assert_eq!(send(cmd), REFUSED, "rt builds none");
        }
        let buffers = [Some(&buffer), Some(&buffer)];
        let bind = |range, offsets| ComputeCmd::SetBuffers {
            buffers: &buffers,
            offsets,
            range,
        };
        let offset = |index| ComputeCmd::SetBufferOffset { offset: 4, index };
        assert_eq!(
            send(bind(NsRange::new(0, 2), &[0])),
            REFUSED,
            "another length"
        );
        assert_eq!(send(offset(0)), REFUSED, "nothing bound");
        assert_eq!(
            send(bind(NsRange::new(30, 2), &[0, 0])),
            REFUSED,
            "past 31 slots"
        );
        assert_eq!(
            send(offset(30)),
            RECORDED,
            "the entry before the slots bound"
        );
        assert_eq!(send(offset(31)), REFUSED);
        let texture = |index| ComputeCmd::SetTexture {
            texture: None,
            index,
        };
        assert_eq!(send(texture(127)), RECORDED);
        assert_eq!(send(texture(128)), REFUSED, "past 128 slots");
        let samplers = |location| ComputeCmd::SetSamplerStates {
            samplers: &[None],
            range: NsRange::new(location, 1),
        };
        assert_eq!(send(samplers(15)), RECORDED);
        assert_eq!(send(samplers(16)), REFUSED, "past 16 slots");
        let block = |width, height| ComputeCmd::SetImageblockWidth { width, height };
        assert_eq!(send(block(32, 32)), RECORDED);
        assert_eq!(send(block(3, 4)), REFUSED, "a side not a power of two");
        assert_eq!(send(block(64, 32)), REFUSED, "past 1024 cells");
        let memory = |length, index| ComputeCmd::SetThreadgroupMemoryLength { length, index };
        assert_eq!(send(memory(16, 30)), RECORDED);
        assert_eq!(send(memory(1 << 32, 0)), REFUSED, "a length past 32 bits");
        assert_eq!(send(memory(16, 31)), REFUSED, "past 31 slots");
        let uses = |usage| ComputeCmd::UseResources {
            resources: &[None],
            usage,
        };
        assert_eq!(send(uses(8)), REFUSED, "a usage past sample");
        assert_eq!(send(uses(1)), RECORDED, "a serial encoder skips nil");
        assert_eq!(send(ComputeCmd::EndEncoding), RECORDED);
        let pass = |dispatch_type| ComputePassDesc { dispatch_type };
        let concurrent = cb
            .compute_encoder_for_pass(&pass(Some(1)))
            .unwrap()
            .unwrap();
        let nil = ComputeCmd::UseResources {
            resources: &[None],
            usage: 1,
        };
        assert_eq!(
            concurrent.encode(OnFault::Die, nil),
            Ok(REFUSED),
            "concurrent"
        );
        let end = concurrent.encode(OnFault::Die, ComputeCmd::EndEncoding);
        assert_eq!(end, Ok(RECORDED));
        assert!(
            cb.compute_encoder_for_pass(&pass(Some(2)))
                .unwrap()
                .is_none()
        );
    }

    /// A render command past what the Vulkan platform takes is refused, recording nothing: a count
    /// or a base past 32 bits, a value no Metal enumeration has, a usage past sample, what rt has
    /// not built or keeps none of away from Metal's default, a viewport rt takes no form of, and a
    /// list or a bind past the slots ([`encoders`]).
    #[test]
    fn a_render_command_past_what_the_platform_takes_is_refused() {
        use crate::core::platform::Encoded;
        const RECORDED: Encoded = Encoded::RECORDED;
        const REFUSED: Encoded = Encoded::REFUSED;
        use crate::core::platform::render::{RenderCmd, RenderEncoder};
        use crate::core::platform::types::{MtlScissorRect, MtlViewport, NsRange};
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let pass = p.new_sized_pass();
        let e = cb.render_encoder(OnFault::Die, &pass).unwrap().unwrap();
        let state = p.world().new_obj::<kind::RenderPipeline>(Model::None);
        let icb = p.world().new_obj::<kind::Icb>(Model::None);
        let texture = p.world().new_obj::<kind::Texture>(Model::None);
        let buffer = d
            .new_buffer_of_length(OnFault::Die, 64, 0)
            .unwrap()
            .unwrap();
        let send = |cmd| e.encode(OnFault::Die, cmd).unwrap();
        let set = RenderCmd::SetRenderPipelineState {
            pipeline_state: Some(&state),
        };
        assert_eq!(send(set), RECORDED);
        let draw = |primitive_type, vertex_count| RenderCmd::DrawPrimitives {
            primitive_type,
            vertex_start: 0,
            vertex_count,
        };
        assert_eq!(send(draw(4, 3)), RECORDED);
        assert_eq!(send(draw(5, 3)), REFUSED, "no primitive type 5");
        assert_eq!(send(draw(3, 1 << 32)), REFUSED, "a count past 32 bits");
        let indexed = |index_type, base_vertex| RenderCmd::DrawIndexedPrimitivesBase {
            primitive_type: 3,
            index_count: 3,
            index_type,
            index_buffer: &buffer,
            index_buffer_offset: 0,
            instance_count: 1,
            base_vertex,
            base_instance: 0,
        };
        assert_eq!(send(indexed(1, -1)), RECORDED);
        assert_eq!(send(indexed(2, 0)), REFUSED, "no index type 2");
        let past = i64::from(i32::MAX) + 1;
        assert_eq!(
            send(indexed(0, past)),
            REFUSED,
            "a base vertex past 32 bits"
        );
        let execute = RenderCmd::ExecuteCommandsInBuffer {
            indirect_command_buffer: &icb,
            execution_range: NsRange::new(u64::MAX, 1),
        };
        assert_eq!(send(execute), REFUSED, "a range past 32 bits");
        let values = [
            RenderCmd::SetCullMode { cull_mode: 99 },
            RenderCmd::SetFrontFacingWinding {
                front_facing_winding: 99,
            },
            RenderCmd::SetTriangleFillMode { fill_mode: 99 },
            RenderCmd::SetDepthClipModeSpi { mode: 99 },
            RenderCmd::SetDepthStoreAction { store_action: 6 },
            RenderCmd::SetVisibilityResultMode { mode: 3, offset: 0 },
            RenderCmd::UseResources {
                resources: &[None],
                usage: 8,
            },
        ];
        for cmd in values {
            assert_eq!(send(cmd), REFUSED, "no Metal value");
        }
        let unbuilt = [
            RenderCmd::DrawMeshThreads {
                threads_per_grid: MtlSize::new(1, 1, 1),
                threads_per_object_threadgroup: MtlSize::new(1, 1, 1),
                threads_per_mesh_threadgroup: MtlSize::new(1, 1, 1),
            },
            RenderCmd::SetPointSize { point_size: 2.0 },
            RenderCmd::SetDepthCleared,
            RenderCmd::SetColorResolveTexture {
                texture: Some(&texture),
                slice: 0,
                depth_plane: 0,
                level: 0,
                y_invert: false,
                index: 0,
            },
            RenderCmd::SetLineWidth { line_width: 2.0 },
            RenderCmd::SetPrimitiveRestartEnabled {
                enabled: false,
                index: 0,
            },
            RenderCmd::SetViewportTransformEnabled { enabled: false },
            RenderCmd::SetScissorRects { scissor_rects: &[] },
            RenderCmd::SetViewports {
                viewports: &[MtlViewport::default(); 17],
            },
        ];
        for cmd in unbuilt {
            assert_eq!(send(cmd), REFUSED, "rt keeps none");
        }
        let defaults = [
            RenderCmd::SetColorResolveTexture {
                texture: None,
                slice: 0,
                depth_plane: 0,
                level: 0,
                y_invert: false,
                index: 0,
            },
            RenderCmd::SetLineWidth { line_width: 1.0 },
            RenderCmd::SetPrimitiveRestartEnabled {
                enabled: true,
                index: 0,
            },
            RenderCmd::SetScissorRects {
                scissor_rects: &[MtlScissorRect::default(); 16],
            },
        ];
        for cmd in defaults {
            assert_eq!(send(cmd), RECORDED, "Metal's default");
        }
        let scale = RenderCmd::SetTessellationFactorScale { scale: 2.0 };
        assert_eq!(send(scale), RECORDED, "rt scales the factors");
        let viewport = |origin_x, height| RenderCmd::SetViewport {
            viewport: MtlViewport {
                origin_x,
                height,
                ..MtlViewport::default()
            },
        };
        assert_eq!(
            send(viewport(f64::NAN, 1.0)),
            RECORDED,
            "a NaN x origin reads as 0"
        );
        assert_eq!(send(viewport(0.0, f64::NAN)), REFUSED, "a NaN height");
        assert_eq!(
            send(viewport(0.0, f64::INFINITY)),
            REFUSED,
            "an infinite height"
        );
        let vertex = |index| RenderCmd::SetVertexBuffer {
            buffer: Some(&buffer),
            offset: 0,
            index,
        };
        assert_eq!(send(vertex(30)), RECORDED);
        assert_eq!(send(vertex(31)), REFUSED, "past 31 slots");
        let fragment_texture = |index| RenderCmd::SetFragmentTexture {
            texture: None,
            index,
        };
        assert_eq!(send(fragment_texture(128)), REFUSED, "past 128 slots");
        let samplers = RenderCmd::SetFragmentSamplerStates {
            samplers: &[None],
            range: NsRange::new(16, 1),
        };
        assert_eq!(send(samplers), REFUSED, "past 16 slots");
        let buffers = RenderCmd::SetVertexBuffers {
            buffers: &[None],
            offsets: &[],
            range: NsRange::new(0, 1),
        };
        assert_eq!(send(buffers), REFUSED, "another length");
        assert_eq!(send(RenderCmd::EndEncoding), RECORDED);
    }

    /// An indirect dispatch whose arguments are at an offset not a multiple of 4, or without
    /// their 12 bytes after it in the buffer, is refused, recording nothing, as the Vulkan
    /// platform refuses it ([`encoders`]).
    #[test]
    fn a_dispatch_off_its_indirect_arguments_is_refused() {
        use crate::core::platform::Encoded;
        use crate::core::platform::compute::{ComputeCmd, ComputeEncoder};
        const RECORDED: Encoded = Encoded::RECORDED;
        const REFUSED: Encoded = Encoded::REFUSED;
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let e = cb.compute_encoder(OnFault::Die).unwrap().unwrap();
        let state = p.world().new_obj::<kind::ComputePipeline>(Model::None);
        let buffer = d
            .new_buffer_of_length(OnFault::Die, 64, 0)
            .unwrap()
            .unwrap();
        let send = |cmd| e.encode(OnFault::Die, cmd).unwrap();
        let set = ComputeCmd::SetComputePipelineState {
            state: Some(&state),
        };
        assert_eq!(send(set), RECORDED);
        let at = |indirect_buffer_offset| ComputeCmd::DispatchThreadgroupsIndirect {
            indirect_buffer: Some(&buffer),
            indirect_buffer_offset,
            threads_per_threadgroup: MtlSize::new(1, 1, 1),
        };
        assert_eq!(send(at(0)), RECORDED);
        assert_eq!(send(at(52)), RECORDED, "its 12 bytes the buffer's last");
        assert_eq!(send(at(2)), REFUSED, "not a multiple of 4");
        assert_eq!(send(at(56)), REFUSED, "8 bytes left");
        assert_eq!(send(at(u64::MAX - 3)), REFUSED, "past 64 bits");
    }

    /// A render command off its buffers or its pass is refused, recording nothing, as the Vulkan
    /// platform refuses it ([`encoders`]): indirect arguments off 4 bytes or past their buffer,
    /// indices off their size or past their buffer, a patch index buffer off 4 bytes, factors at
    /// an odd address, an execution past its buffer's commands or off its range buffer, a
    /// visibility result mode its pass has no buffer for, off 8 bytes, past the buffer or at an
    /// offset taken before, and a store action the pass's rendering could not have begun with.
    #[test]
    fn a_render_command_off_its_buffers_or_its_pass_is_refused() {
        use crate::core::platform::Encoded;
        use crate::core::platform::descriptor::RenderPassDescriptor;
        use crate::core::platform::render::{RenderCmd, RenderEncoder};
        use crate::core::platform::types::NsRange;
        use crate::core::platform::values::{ColorAttachmentSet, PassSet};
        const RECORDED: Encoded = Encoded::RECORDED;
        const REFUSED: Encoded = Encoded::REFUSED;
        let p = FakePlatform::new();
        let d = p.device();
        let q = d.new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let buffer = d
            .new_buffer_of_length(OnFault::Die, 64, 0)
            .unwrap()
            .unwrap();
        let results = d
            .new_buffer_of_length(OnFault::Die, 16, 0)
            .unwrap()
            .unwrap();
        let texture = p.world().new_obj::<kind::Texture>(Model::None);
        let pass = p.new_sized_pass();
        let counts: PassSet<'_, FakePlatform> = PassSet {
            visibility_result_buffer: Some(Some(&results)),
            ..PassSet::default()
        };
        pass.set_pass(&counts);
        let plain: ColorAttachmentSet<'_, FakePlatform> = ColorAttachmentSet {
            texture: Some(Some(&texture)),
            ..ColorAttachmentSet::default()
        };
        let resolved: ColorAttachmentSet<'_, FakePlatform> = ColorAttachmentSet {
            texture: Some(Some(&texture)),
            resolve_texture: Some(Some(&texture)),
            ..ColorAttachmentSet::default()
        };
        pass.set_color_attachment(OnFault::Die, 0, &plain).unwrap();
        pass.set_color_attachment(OnFault::Die, 1, &resolved)
            .unwrap();
        let e = cb.render_encoder(OnFault::Die, &pass).unwrap().unwrap();
        let state = p.world().new_obj::<kind::RenderPipeline>(Model::None);
        let icb = p.world().new_obj::<kind::Icb>(Model::None);
        icb.set_size(4);
        let send = |cmd| e.encode(OnFault::Die, cmd).unwrap();
        let set = RenderCmd::SetRenderPipelineState {
            pipeline_state: Some(&state),
        };
        assert_eq!(send(set), RECORDED);
        let indirect = |indirect_buffer_offset| RenderCmd::DrawPrimitivesIndirect {
            primitive_type: 3,
            indirect_buffer: &buffer,
            indirect_buffer_offset,
        };
        assert_eq!(
            send(indirect(48)),
            RECORDED,
            "its 16 bytes the buffer's last"
        );
        assert_eq!(send(indirect(2)), REFUSED, "not a multiple of 4");
        assert_eq!(send(indirect(52)), REFUSED, "12 bytes left");
        let indexed_indirect = |indirect_buffer_offset| RenderCmd::DrawIndexedPrimitivesIndirect {
            primitive_type: 3,
            index_type: 1,
            index_buffer: &buffer,
            index_buffer_offset: 0,
            indirect_buffer: &buffer,
            indirect_buffer_offset,
        };
        assert_eq!(
            send(indexed_indirect(44)),
            RECORDED,
            "its 20 bytes the buffer's last"
        );
        assert_eq!(send(indexed_indirect(48)), REFUSED, "16 bytes left");
        let indexed =
            |index_type, index_count, index_buffer_offset| RenderCmd::DrawIndexedPrimitives {
                primitive_type: 3,
                index_count,
                index_type,
                index_buffer: &buffer,
                index_buffer_offset,
            };
        assert_eq!(
            send(indexed(0, 32, 0)),
            RECORDED,
            "32 shorts fill the buffer"
        );
        assert_eq!(send(indexed(0, 33, 0)), REFUSED, "past the buffer");
        assert_eq!(send(indexed(1, 1, 2)), REFUSED, "an int off its size");
        assert_eq!(send(indexed(0, 1, 2)), RECORDED, "a short at its size");
        let patches = |patch_index_buffer_offset| RenderCmd::DrawPatches {
            number_of_patch_control_points: 3,
            patch_start: 0,
            patch_count: 1,
            patch_index_buffer: Some(&buffer),
            patch_index_buffer_offset,
            instance_count: 1,
            base_instance: 0,
        };
        assert_eq!(send(patches(4)), RECORDED);
        assert_eq!(
            send(patches(2)),
            REFUSED,
            "a patch index buffer off 4 bytes"
        );
        let factors = |offset| RenderCmd::SetTessellationFactorBuffer {
            buffer: Some(&buffer),
            offset,
            instance_stride: 0,
        };
        assert_eq!(send(factors(2)), RECORDED);
        assert_eq!(send(factors(1)), REFUSED, "factors at an odd address");
        let execute = |location, length| RenderCmd::ExecuteCommandsInBuffer {
            indirect_command_buffer: &icb,
            execution_range: NsRange::new(location, length),
        };
        assert_eq!(send(execute(1, 3)), RECORDED);
        assert_eq!(send(execute(1, 4)), REFUSED, "past its 4 commands");
        let ranged = |indirect_buffer_offset| RenderCmd::ExecuteCommandsIndirect {
            indirect_commandbuffer: &icb,
            indirect_range_buffer: &buffer,
            indirect_buffer_offset,
        };
        assert_eq!(send(ranged(56)), RECORDED, "its 8 bytes the buffer's last");
        assert_eq!(send(ranged(58)), REFUSED, "not a multiple of 4");
        assert_eq!(send(ranged(60)), REFUSED, "4 bytes left");
        let mode = |mode, offset| RenderCmd::SetVisibilityResultMode { mode, offset };
        assert_eq!(send(mode(1, 0)), RECORDED);
        assert_eq!(send(mode(2, 0)), REFUSED, "an offset taken before");
        assert_eq!(send(mode(2, 4)), REFUSED, "not a multiple of 8");
        assert_eq!(send(mode(2, 16)), REFUSED, "past the buffer");
        assert_eq!(send(mode(2, 8)), RECORDED);
        assert_eq!(send(mode(0, 3)), RECORDED, "Disabled at any offset");
        let store = |store_action, color_attachment_index| RenderCmd::SetColorStoreAction {
            store_action,
            color_attachment_index,
        };
        assert_eq!(send(store(1, 0)), RECORDED);
        assert_eq!(
            send(store(2, 0)),
            REFUSED,
            "a resolve with no resolve texture"
        );
        assert_eq!(send(store(2, 1)), RECORDED);
        assert_eq!(
            send(store(1, 1)),
            REFUSED,
            "no resolve of a resolved attachment"
        );
        assert_eq!(send(store(4, 1)), RECORDED, "Unknown resolves");
        assert_eq!(send(store(5, 0)), REFUSED, "CustomSampleDepthStore");
        assert_eq!(send(store(2, 7)), RECORDED, "no attachment takes any");
        let depth = RenderCmd::SetDepthStoreAction { store_action: 2 };
        assert_eq!(send(depth), RECORDED, "the pass names no depth attachment");
        assert_eq!(send(RenderCmd::EndEncoding), RECORDED);
        let none = p.new_sized_pass();
        let bare = cb.render_encoder(OnFault::Die, &none).unwrap().unwrap();
        let counted = bare.encode(OnFault::Die, mode(1, 0)).unwrap();
        assert_eq!(counted, REFUSED, "a pass with no visibility result buffer");
        let end = bare.encode(OnFault::Die, RenderCmd::EndEncoding).unwrap();
        assert_eq!(end, RECORDED);
    }

    /// The tile size answers 0 and an `encodeEnd*` answers NO, as the Vulkan platform's: its
    /// pass has no tiles, and it builds no command predication, so none is open.
    #[test]
    fn tiles_and_predication_answer_as_the_platform_does() {
        use crate::core::platform::compute::{ComputeCmd, ComputeEncoder};
        use crate::core::platform::render::{RenderCmd, RenderEncoder};
        let p = FakePlatform::new();
        let q = p.device().new_command_queue().unwrap();
        let cb = q.command_buffer(OnFault::Die).unwrap().unwrap();
        let pass = p.new_sized_pass();
        let r = cb.render_encoder(OnFault::Die, &pass).unwrap().unwrap();
        assert_eq!((r.tile_width(), r.tile_height()), (0, 0));
        r.encode(OnFault::Die, RenderCmd::EndEncoding)
            .unwrap()
            .go_on();
        let c = cb.compute_encoder(OnFault::Die).unwrap().unwrap();
        assert_eq!(c.encode_end_if(), Ok(false));
        assert_eq!(c.encode_end_while(), Ok(false));
        assert_eq!(c.encode_end_do_while(None, 0, 0, 0), Ok(false));
        c.encode(OnFault::Die, ComputeCmd::EndEncoding)
            .unwrap()
            .go_on();
    }
}
