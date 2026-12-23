//! A display's render pipelines, by the target's pixel format. The table is looked up and set under
//! its mutex, never iterated.

use crate::core::collections::LookupMap;
use crate::core::display::DeathKind;
use crate::core::platform::device::GpuDevice;
use crate::core::platform::resource::{Library, RenderPipeline as _};
use crate::core::platform::values::RenderPipelineDesc;
use crate::core::platform::{Handle, Platform};
use crate::core::raise::OnFault;

/// The name of the vertex function in the platform's shader library.
pub const VERTEX_FUNCTION: &str = "displayPresentVertex";
/// The name of the fragment function.
pub const FRAGMENT_FUNCTION: &str = "displayPresentFragment";
/// The pipeline label.
pub const PIPELINE_LABEL: &str = "reims-vgpu.display-present";

/// A display's render pipelines.
pub struct DisplayPipelineCache<P: Platform> {
    /// The host's `MTLDevice` (retained).
    pub mtl_device: P::Device,
    /// The vertex function.
    pub vertex_function: P::Function,
    /// The fragment function.
    pub fragment_function: P::Function,
    /// The pipelines made so far, by the render target's `MTLPixelFormat`.
    pub table: parking_lot::Mutex<LookupMap<u64, P::RenderPipeline>>,
}

impl<P: Platform> DisplayPipelineCache<P> {
    /// Loads the platform's shader library and its two display functions; Metal giving none of one
    /// dies. Always `Some`. Only a display's creation, an API entry with no handler,
    /// makes one, so a Metal raise dies at its send.
    pub fn new(device: P::Device) -> Option<Self> {
        // The error is never read.
        let library = device.new_shader_library().ok().flatten();
        let Some(library) = library else {
            crate::fatal!(DeathKind::NoLibrary)
        };
        // Each made with `OnFault::Die`: its raise has died at the send, so `Err` never comes.
        let function = |name| match library.new_function(OnFault::Die, name) {
            Ok(function) => function,
            Err(raised) => raised.fatal(),
        };
        // The two functions, then the two checks.
        let vertex = function(VERTEX_FUNCTION);
        let fragment = function(FRAGMENT_FUNCTION);
        let Some(vertex_function) = vertex else {
            crate::fatal!(DeathKind::NoVertexFunction)
        };
        let Some(fragment_function) = fragment else {
            crate::fatal!(DeathKind::NoFragmentFunction)
        };
        let made = DisplayPipelineCache {
            mtl_device: device,
            vertex_function,
            fragment_function,
            table: parking_lot::Mutex::new(LookupMap::new()),
        };
        drop(library);
        Some(made)
    }

    /// The pipeline for a render target of `format`, its `MTLPixelFormat` (a new reference), made
    /// and kept on a miss. A miss makes it in both of its steps, its creation and then its finish
    /// ([`RenderPipeline::finish`]), here on the calling thread under the table's lock, so the
    /// display's first draw with it makes nothing.
    /// A failed creation or finish answers nil and keeps nothing, so it is tried again next time.
    /// No path reaches it under a handler: a raise making the pipeline dies at its send.
    ///
    /// [`RenderPipeline::finish`]: crate::core::platform::resource::RenderPipeline::finish
    pub fn pipeline_for(&self, format: u64) -> Option<P::RenderPipeline> {
        let mut table = self.table.lock();
        if let Some(pipeline) = table.get(&format) {
            return Some(pipeline.clone_ref());
        }
        let pipeline = self
            .mtl_device
            .new_render_pipeline_state(&RenderPipelineDesc {
                label: Some(PIPELINE_LABEL),
                vertex: &self.vertex_function,
                fragment: &self.fragment_function,
                color0_pixel_format: format,
                resource_index: None,
            })
            .ok()
            .flatten()
            // The finish's error is never read either.
            .filter(|p| p.finish().is_ok());
        if let Some(p) = &pipeline {
            table.insert(format, p.clone_ref());
        }
        // The table's lock is let go first.
        drop(table);
        pipeline
    }
}

impl<P: Platform> Drop for DisplayPipelineCache<P> {
    /// The pipelines first, then the fields in their order.
    fn drop(&mut self) {
        self.table.get_mut().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::testkit::calllog::Arg;
    use crate::core::testkit::capture::catch_death;
    use crate::core::testkit::impls::resource::FINISH;
    use crate::core::testkit::{FakePlatform, Step};

    fn cache(p: &FakePlatform) -> DisplayPipelineCache<FakePlatform> {
        DisplayPipelineCache::new(p.device()).unwrap()
    }

    mod cache_init {
        use super::*;

        /// The shader library, then the two functions by name, in order.
        #[test]
        fn loads_library_and_two_functions() {
            let p = FakePlatform::new();
            let _c = cache(&p);
            let log = p.call_log();
            assert!(log.contains_in_order(&[
                "newLibraryWithSource:options:error:",
                "newFunctionWithName:",
                "newFunctionWithName:",
            ]));
            let names: Vec<_> = log
                .calls_to("newFunctionWithName:")
                .into_iter()
                .map(|c| c.args[0].clone())
                .collect();
            assert_eq!(
                names,
                vec![
                    Arg::Str("displayPresentVertex".into()),
                    Arg::Str("displayPresentFragment".into()),
                ]
            );
        }

        /// No library (nil or an error): the assert.
        #[test]
        fn no_library_asserts() {
            for step in [Step::Nil, Step::Error(Default::default())] {
                let p = FakePlatform::new();
                p.script().push("newLibraryWithSource:options:error:", step);
                let r = catch_death(|| {
                    DisplayPipelineCache::<FakePlatform>::new(p.device()).map(|_| ())
                });
                assert_eq!(r.err(), Some(DeathKind::NoLibrary.site()));
            }
        }

        /// A missing function asserts at its line, after both were asked for.
        #[test]
        fn missing_function_asserts_at_its_line() {
            for (skip, kind) in [
                (0u64, DeathKind::NoVertexFunction),
                (1, DeathKind::NoFragmentFunction),
            ] {
                let p = FakePlatform::new();
                p.script().after("newFunctionWithName:", skip, Step::Nil);
                let r = catch_death(|| {
                    DisplayPipelineCache::<FakePlatform>::new(p.device()).map(|_| ())
                });
                assert_eq!(r.err(), Some(kind.site()));
                assert_eq!(p.call_log().count("newFunctionWithName:"), 2);
            }
        }

        /// A Metal raise at the library load dies at the send: no handler is live on any path
        /// into the cache's creation.
        #[test]
        fn a_raise_at_the_library_load_dies_at_the_send() {
            let p = FakePlatform::new();
            p.script().push(
                "newLibraryWithSource:options:error:",
                Step::raise("NSGenericException", "x"),
            );
            let r =
                catch_death(|| DisplayPipelineCache::<FakePlatform>::new(p.device()).map(|_| ()));
            assert_eq!(
                r.err().map(|s| (s.kind, s.file, s.line)),
                Some((
                    crate::core::raise::DeathKind::UncaughtObjc,
                    "newLibraryWithSource:options:error:",
                    0
                ))
            );
        }
    }

    mod pipeline_for_descriptor {
        use super::*;

        /// The descriptor a miss makes the pipeline from: the label, the two functions, the pixel
        /// format and no resource index.
        fn desc(
            c: &DisplayPipelineCache<FakePlatform>,
            format: u64,
        ) -> RenderPipelineDesc<'_, FakePlatform> {
            RenderPipelineDesc {
                label: Some("reims-vgpu.display-present"),
                vertex: &c.vertex_function,
                fragment: &c.fragment_function,
                color0_pixel_format: format,
                resource_index: None,
            }
        }

        /// A miss makes the pipeline from its descriptor: label, functions, the pixel format; then
        /// a hit returns the same pipeline without Metal.
        #[test]
        fn miss_builds_then_hit_reuses() {
            let p = FakePlatform::new();
            let c = cache(&p);
            let m = p.call_log().mark();
            let a = c.pipeline_for(80).unwrap();
            let calls = p.call_log().since(m);
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].sel, "newRenderPipelineStateWithDescriptor:error:");
            assert_eq!(calls[0].args, vec![Arg::val(&desc(&c, 80))]);
            let m = p.call_log().mark();
            let b = c.pipeline_for(80).unwrap();
            assert!(p.call_log().since(m).is_empty());
            assert_eq!(a.id(), b.id());
        }

        /// A miss finishes the pipeline it made, once, on the calling thread, before it answers
        /// it; a hit finishes nothing.
        #[test]
        fn miss_finishes_the_pipeline_it_made() {
            let p = FakePlatform::new();
            let c = cache(&p);
            let a = c.pipeline_for(80).unwrap();
            let finished = p.world().finished();
            assert_eq!(finished.len(), 1, "{finished:?}");
            assert_eq!(finished[0].state, a.id());
            let thread = std::thread::current().name().map(str::to_owned);
            assert_eq!(finished[0].thread, thread);
            c.pipeline_for(80).unwrap();
            assert_eq!(p.world().finished().len(), 1);
        }

        /// Each format its own pipeline.
        #[test]
        fn each_format_has_its_own_pipeline() {
            let p = FakePlatform::new();
            let c = cache(&p);
            let a = c.pipeline_for(80).unwrap();
            let m = p.call_log().mark();
            let b = c.pipeline_for(124).unwrap();
            let made = p.call_log().since(m);
            assert_eq!(made[0].args, vec![Arg::val(&desc(&c, 124))]);
            assert_ne!(a.id(), b.id());
        }

        /// A failed creation returns nil, caches nothing, and is tried again.
        #[test]
        fn failure_is_not_cached() {
            let p = FakePlatform::new();
            let c = cache(&p);
            p.script().push(
                "newRenderPipelineStateWithDescriptor:error:",
                Step::Error(Default::default()),
            );
            assert!(c.pipeline_for(124).is_none());
            assert!(c.table.lock().is_empty());
            assert!(c.pipeline_for(124).is_some());
            assert_eq!(
                p.call_log()
                    .count("newRenderPipelineStateWithDescriptor:error:"),
                2
            );
        }

        /// A failed finish answers nil and keeps nothing, as a failed creation does, and a miss
        /// then makes and finishes the pipeline again.
        #[test]
        fn a_failed_finish_is_not_cached() {
            let p = FakePlatform::new();
            let c = cache(&p);
            p.script().push(FINISH, Step::Error(Default::default()));
            assert!(c.pipeline_for(80).is_none());
            assert!(c.table.lock().is_empty());
            let made = c.pipeline_for(80).unwrap();
            let finished = p.world().finished();
            assert_eq!(finished.len(), 2, "{finished:?}");
            assert_eq!(finished[1].state, made.id());
            assert_ne!(finished[0].state, made.id());
            assert_eq!(
                p.call_log()
                    .count("newRenderPipelineStateWithDescriptor:error:"),
                2
            );
        }
    }

    /// The table's pipelines are released
    #[test]
    fn drop_releases_pipelines() {
        let p = FakePlatform::new();
        let c = cache(&p);
        let a = c.pipeline_for(80).unwrap();
        let held = a.retain_count();
        drop(c);
        assert_eq!(a.retain_count(), held - 1);
    }
}
