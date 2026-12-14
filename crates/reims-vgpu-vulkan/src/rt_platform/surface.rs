//! The rt platform's exported surfaces (`GpuDevice::new_exported_surface`): a picture's planes as
//! rt's textures over memory another API imports, rt's `Device::new_exported_surface`. The
//! IOSurface device caches keep a two-plane surface's planes in them, so that the host's video
//! writes its pictures into the images the guest's textures are views of (reims-vgpu's
//! `surface_cache::exported`).
//!
//! **The planes.** Each plane is a 2D texture of the plane's format and size at no resource
//! index: rt's plane texture, which the guest's textures over the plane are views of at their
//! own indices. Its usage is the caller's (`PixelFormatView` among it for the views of another
//! format of the texel's size, which rt's planes in place list where their tiling samples them).
//!
//! **The forms.** rt decides at the make: in place, each plane a linear image in the shared
//! memory, or the copy form, each plane rt's texture over a buffer of an exported block, which
//! rt's submissions copy into and back: in once a change of the block's bytes (its acquire
//! among them), for the next submission that uses the texture, and not for one that only reads
//! it again. Each make is counted by its form
//! ([`SURFACES_IN_PLACE_CODE`], [`SURFACES_COPIED_CODE`]); the first copy form of each reason
//! writes a line naming it and the spec (docs/conventions.md).
//!
//! **Each export a new fd.** rt gives one fd of the memory as it makes the surface, which the
//! surface keeps; each export answers a duplicate of it (`dup`), the caller's own, as an import
//! takes it, of the whole allocation from its first byte. An opaque fd's allocation in place
//! holds every plane, so it is not a dedicated one; the copy form's block's is.
//!
//! **The acquire.** `SurfaceMemory::external_writes_done` is rt's `Surface::external_writes_done`:
//! the planes' acquire from the other API's queue family, recorded ahead of every command buffer
//! committed after it, with the contract of an exported block's (`super::export`, "The acquire").
//!
//! **Its records.** A recording ([`crate::recorder`]) holds the surface as metal2vulkan's replay
//! format's exported surface: its make on the device
//! ([`NEW_EXPORTED_SURFACE`](crate::recorder::NEW_EXPORTED_SURFACE)), the surface the object
//! its result names, then each plane's texture on it
//! ([`SURFACE_PLANE`](crate::recorder::SURFACE_PLANE)), each export
//! ([`EXPORT_SURFACE`](crate::recorder::EXPORT_SURFACE)), each acquire of what the other API
//! wrote ([`SURFACE_WRITES_DONE`](crate::recorder::SURFACE_WRITES_DONE)), and the surface's
//! `release` as its memory's last reference goes.
//!
//! **Refusals.** Where rt makes no surface the call answers `None`, counted
//! ([`SURFACE_REFUSED_CODE`]), the first of each kind of rt's error with a line naming it and the
//! spec (docs/conventions.md), and the caller keeps the planes in images of its own.

#[cfg(unix)]
use std::os::fd::OwnedFd as NativeHandle;
#[cfg(windows)]
use std::os::windows::io::OwnedHandle as NativeHandle;
use std::sync::Arc;

use metal2vulkan_runtime as rt;

use crate::core::num::ToU64 as _;
use crate::core::platform::resource::{
    ExportedMemory, ExportedSurface, SurfaceDesc, SurfaceHandle, SurfaceMemory, SurfacePlaneLayout,
};
use crate::core::platform::values::TextureDesc;

use super::descriptor::rt_texture_descriptor;
use super::device::RtDevice;
use super::unbuilt::classed;
use super::{RtObj, RtPlatform, texture};

/// The log target of the surfaces' lines.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// The code of a surface rt made in place, counted per make.
pub const SURFACES_IN_PLACE_CODE: &str = "rt-surfaces-in-place";

/// The code of a surface rt made in the copy form, counted per make.
pub const SURFACES_COPIED_CODE: &str = "rt-surfaces-copied";

/// The code of a surface rt made none of (the module's docs, "Refusals"), counted per refusal.
pub const SURFACE_REFUSED_CODE: &str = "rt-refused-surface";

/// `MTLTextureType2D`.
const TEXTURE_TYPE_2D: u64 = 2;

/// `MTLResourceStorageModePrivate`, in `MTLResourceOptions`: the planes' storage.
const STORAGE_PRIVATE: u64 = 2 << 4;

/// What an exported surface keeps of its export (the module's docs).
struct RtSurfaceMemory {
    /// rt's surface, which holds the planes' memory.
    surface: rt::Surface,
    /// rt's handle of the memory, which each export duplicates.
    native: NativeHandle,
    /// The kind of `native`.
    handle: SurfaceHandle,
    /// The allocation's bytes, which an import names.
    size: u64,
    /// Whether rt made the planes in place.
    in_place: bool,
    /// Each plane's place in the memory.
    layout: Vec<SurfacePlaneLayout>,
}

/// rt's handle of `handle`'s kind.
fn rt_handle(handle: SurfaceHandle) -> rt::ExportHandle {
    match handle {
        SurfaceHandle::Opaque => super::export::opaque_handle(),
        SurfaceHandle::DmaBuf => rt::ExportHandle::DmaBuf,
    }
}

/// The texture of plane `plane` of `desc`: 2D, Private, of the plane's format, size and usage.
fn plane_texture(desc: &SurfaceDesc<'_>, plane: usize) -> Option<TextureDesc> {
    let p = desc.planes.get(plane)?;
    Some(TextureDesc {
        texture_type: TEXTURE_TYPE_2D,
        pixel_format: p.pixel_format,
        width: p.width,
        height: p.height,
        usage: p.usage,
        resource_options: Some(STORAGE_PRIVATE),
        ..TextureDesc::default()
    })
}

/// Counts rt's refusal `why` of the surface `desc` ([`SURFACE_REFUSED_CODE`]); the first of each
/// kind of `why` writes its line, the rest at debug (docs/conventions.md).
fn refused(desc: &SurfaceDesc<'_>, why: &dyn std::fmt::Display) {
    crate::answer::count_kind(SURFACE_REFUSED_CODE);
    log::warn!(
        target: TARGET,
        kind:% = why;
        "an exported surface of {desc:?}: metal2vulkan-runtime makes none ({why}); its planes \
         stay in images of their own, and the host's video lands its pictures another way \
         ({SURFACE_REFUSED_CODE}), counted from here"
    );
}

/// Counts rt's refusal `error` of the surface `desc` as [`refused`] does, the error said with its
/// class first, which is then its line's kind ([`classed`]): two errors of one class that differ
/// by a value are one kind.
fn refused_by_rt(desc: &SurfaceDesc<'_>, error: &rt::Error) {
    refused(desc, &classed(error));
}

/// Counts the surface `desc` rt made in the copy form for `reason` ([`SURFACES_COPIED_CODE`]);
/// the first of each reason writes its line, the rest at debug (docs/conventions.md).
fn copied(desc: &SurfaceDesc<'_>, reason: rt::SurfaceCopy) {
    crate::answer::count_kind(SURFACES_COPIED_CODE);
    log::warn!(
        target: TARGET,
        kind:? = reason;
        "an exported surface of {desc:?}: metal2vulkan-runtime made it in the copy form \
         ({reason:?}), its planes copied into and back ({SURFACES_COPIED_CODE}), counted from here"
    );
}

/// The exported surface `desc` names on `device` (the module's docs); `None` where rt makes none,
/// counted, or a plane's texture is not one rt takes. Recorded as the module's docs say ("Its
/// records"): the make, then each plane's texture.
pub(super) fn exported_surface(
    device: &RtObj<RtDevice>,
    desc: &SurfaceDesc<'_>,
) -> Option<ExportedSurface<RtPlatform>> {
    let recorded_call = crate::recorder::rec_call!(
        crate::recorder::NEW_EXPORTED_SURFACE,
        device,
        desc.handle,
        desc.pitch_multiple,
        desc.start_multiple,
        desc.planes
    );
    let recorded_answer = crate::recorder::run(|| surface_memory(device, desc));
    crate::recorder::rec_done!(recorded_call, recorded_answer);
    let memory = recorded_answer?;
    let sel = "newExportedSurface (a plane)";
    let planes = (memory.surface.planes().iter().enumerate())
        .map(|(at, plane)| {
            let texture = plane_texture(desc, at)?;
            texture::exported_plane(device, &memory, at.to_u64(), sel, &texture, plane.clone())
        })
        .collect::<Option<Vec<_>>>()?;
    Some(ExportedSurface {
        planes,
        memory: Arc::new(memory),
    })
}

/// rt's surface of `desc` on `device`, as its memory: `None` where rt makes none, counted.
fn surface_memory(
    device: &RtObj<RtDevice>,
    desc: &SurfaceDesc<'_>,
) -> Option<RtObj<RtSurfaceMemory>> {
    let mut specs = Vec::with_capacity(desc.planes.len());
    for (at, plane) in desc.planes.iter().enumerate() {
        let Some(texture) = plane_texture(desc, at) else {
            refused(desc, &format!("no plane {at}"));
            return None;
        };
        let descriptor = match rt_texture_descriptor(&texture) {
            Ok(d) => d,
            Err(why) => {
                refused(desc, &why);
                return None;
            }
        };
        specs.push(rt::PlaneSpec {
            descriptor,
            index: None,
            rows_below: plane.rows_below,
        });
    }
    // The spec names no DRM format modifiers (rt's `SurfaceSpec::modifiers`), so a plane in place
    // is a linear image, as the module's docs say.
    let mut spec = rt::SurfaceSpec::new(rt_handle(desc.handle), &specs);
    spec.pitch_multiple = desc.pitch_multiple;
    spec.start_multiple = desc.start_multiple;
    let (surface, export) = match device.rt().new_exported_surface(&spec) {
        Ok(made) => made,
        Err(error) => {
            refused_by_rt(desc, &error);
            return None;
        }
    };
    let in_place = match export.form {
        rt::SurfaceForm::InPlace => {
            crate::answer::count_kind(SURFACES_IN_PLACE_CODE);
            true
        }
        rt::SurfaceForm::Copy(reason) => {
            copied(desc, reason);
            false
        }
    };
    let layout = (export.planes.iter())
        .map(|p| SurfacePlaneLayout {
            offset: p.offset,
            row_pitch: p.row_pitch,
        })
        .collect();
    Some(RtObj::new(RtSurfaceMemory {
        surface,
        native: export.export.handle,
        handle: desc.handle,
        size: export.export.size,
        in_place,
        layout,
    }))
}

impl SurfaceMemory for RtObj<RtSurfaceMemory> {
    /// The memory, once its planes are the other API's to write: rt's surface make leaves the
    /// planes' move out of the undefined layout to its next submission, which may discard what
    /// the memory holds, so the other API takes the memory only after that move
    /// (`Surface::wait_until_ready`, at once for the copy form). Recorded as the surface's
    /// [`EXPORT_SURFACE`](crate::recorder::EXPORT_SURFACE).
    fn export(&self) -> Result<ExportedMemory, String> {
        let recorded_call = crate::recorder::rec_call!(crate::recorder::EXPORT_SURFACE, self);
        let recorded_answer = crate::recorder::run(|| -> Result<ExportedMemory, String> {
            (self.surface.wait_until_ready())
                .map_err(|error| format!("the surface's ready wait: {}", classed(&error)))?;
            let native = (self.native.try_clone())
                .map_err(|error| format!("a new handle of the surface: {error}"))?;
            Ok(ExportedMemory {
                #[cfg(unix)]
                fd: native,
                #[cfg(windows)]
                handle: native,
                allocation_size: self.size,
                offset: 0,
                length: self.size,
                dedicated: !(self.in_place && self.handle == SurfaceHandle::Opaque),
            })
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    /// rt's acquire of the planes (the module's docs, "The acquire"). Recorded as the surface's
    /// [`SURFACE_WRITES_DONE`](crate::recorder::SURFACE_WRITES_DONE), with no bytes of the
    /// picture.
    fn external_writes_done(&self) -> Result<(), String> {
        let no_bytes: Option<&[u8]> = None;
        let recorded_call =
            crate::recorder::rec_call!(crate::recorder::SURFACE_WRITES_DONE, self, no_bytes);
        let recorded_answer = crate::recorder::run(|| -> Result<(), String> {
            (self.surface.external_writes_done()).map_err(|error| error.to_string())
        });
        crate::recorder::rec_done!(recorded_call, recorded_answer);
        recorded_answer
    }

    fn handle(&self) -> SurfaceHandle {
        self.handle
    }

    fn in_place(&self) -> bool {
        self.in_place
    }

    fn layout(&self) -> &[SurfacePlaneLayout] {
        &self.layout
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::resource::{Buffer as _, SurfacePlaneDesc, Texture as _};
    use crate::core::raise::OnFault;
    use crate::rt_platform::RtPlatform;

    fn counted(code: &str) -> u64 {
        (crate::answer::degradation_counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    }

    /// Each refused surface and each made in the copy form is counted by its code, and the first
    /// of each kind of rt's why, or of each reason, is logged at WARN, the rest at debug
    /// (docs/conventions.md): two whys of two kinds twice each, and two reasons twice each, make
    /// two lines of each.
    #[test]
    fn each_refusal_and_copy_form_is_counted_and_logged_once_a_kind() {
        use crate::core::logging;
        use crate::core::sync::Mutex;

        let lines = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&lines);
        assert!(logging::set_hook(
            log::LevelFilter::Warn,
            Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
        ));
        let before = [SURFACE_REFUSED_CODE, SURFACES_COPIED_CODE].map(counted);
        let desc = SurfaceDesc {
            handle: SurfaceHandle::DmaBuf,
            pitch_multiple: 1,
            start_multiple: 1,
            planes: &[],
        };
        for _ in 0..2 {
            refused(&desc, &"no memory type holds the planes");
            refused(&desc, &"the device answers no dma-buf export");
            copied(&desc, rt::SurfaceCopy::NoModifier);
            copied(&desc, rt::SurfaceCopy::MemoryType);
        }
        logging::clear_hook();
        let after = [SURFACE_REFUSED_CODE, SURFACES_COPIED_CODE].map(counted);
        assert_eq!([after[0] - before[0], after[1] - before[1]], [4, 4]);
        let lines = lines.lock().clone();
        let said = |what: &str| (lines.iter()).filter(|line| line.contains(what)).count();
        let refusals = said("metal2vulkan-runtime makes none (");
        let copies = said("metal2vulkan-runtime made it in the copy form (");
        assert_eq!((refusals, copies), (2, 2), "{lines:?}");
    }

    /// rt's refusals of one class that differ by a value, a pixel format, are one kind: the
    /// first logged at WARN, the next at debug, both counted
    #[test]
    fn rt_s_refusals_of_one_class_are_one_kind() {
        use crate::core::logging;
        use crate::core::sync::Mutex;

        let lines = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&lines);
        assert!(logging::set_hook(
            log::LevelFilter::Warn,
            Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
        ));
        let before = counted(SURFACE_REFUSED_CODE);
        let desc = SurfaceDesc {
            handle: SurfaceHandle::DmaBuf,
            pitch_multiple: 1,
            start_multiple: 1,
            planes: &[],
        };
        let format = |pixel_format| {
            rt::Error::Unsupported(rt::Gap::TextureFormat {
                pixel_format,
                cause: rt::TextureFormatCause::FormatQuery,
            })
        };
        refused_by_rt(&desc, &format(rt::PixelFormat::BGRA8Unorm));
        refused_by_rt(&desc, &format(rt::PixelFormat::Depth32Float));
        logging::clear_hook();
        assert_eq!(counted(SURFACE_REFUSED_CODE) - before, 2);
        let lines = lines.lock().clone();
        let said: Vec<_> = (lines.iter())
            .filter(|line| line.contains("metal2vulkan-runtime makes none ("))
            .collect();
        assert_eq!(said.len(), 1, "{lines:?}");
        assert!(
            said[0].contains("(TextureFormat; no texture of BGRA8Unorm "),
            "{said:?}"
        );
    }

    /// A 4:2:0 picture's two planes of `formats` (luma's, then chroma's at half its size each
    /// way), sampled, rendered and viewed in another format, each with the room below its rows
    /// the IOSurface device caches ask (a multiple of 64 luma rows, 32 chroma).
    fn planes(formats: [u64; 2], width: u64, height: u64) -> [SurfacePlaneDesc; 2] {
        let usage = 0x1 | 0x4 | 0x10;
        let plane = |format: u64, width: u64, height: u64, coded: u64| SurfacePlaneDesc {
            pixel_format: format,
            width,
            height,
            usage,
            rows_below: u32::try_from(height.next_multiple_of(coded) - height).expect("rows"),
        };
        [
            plane(formats[0], width, height, 64),
            plane(formats[1], width.div_ceil(2), height.div_ceil(2), 32),
        ]
    }

    /// A buffer whose memory the device the test holds exports as `handle`, in an exported block
    /// of its own (`super::export`, `Device::new_exported_block`), as a video cache's buffer is,
    /// where the device exports one: rt's copy form of a surface is such an export, so a device
    /// that exports one makes every surface.
    fn exported_buffer(
        device: &RtObj<RtDevice>,
        handle: SurfaceHandle,
    ) -> Option<RtObj<crate::rt_platform::RtBuffer>> {
        let on = OnFault::Return;
        let made = match handle {
            SurfaceHandle::Opaque => device.new_exportable_buffer_of_length(on, 4096, 0x20, None),
            SurfaceHandle::DmaBuf => {
                device.new_dma_buf_buffer_of_length_padding_unobserved(on, 4096, 0x20, None)
            }
        };
        made.expect("never a raise")
    }

    /// Exported surfaces of a 1080p NV12 picture's planes and a 2160p P010 picture's on the GPU
    /// the test holds, of each handle its device exports a buffer's memory as, at a pitch multiple
    /// of 256 and an opaque fd's also at 1 (its texels alone, as the host's video caches ask), which
    /// rt makes in place or in the copy form, never refusing: two plane textures of the planes' formats and
    /// sizes, sampled at no index of their own; the layout plane 0 at 0 and plane 1 past its rows
    /// and the room below them, at one pitch, on the multiples; each export a new fd of the whole
    /// allocation, dedicated but for an opaque fd in place; the acquire taken; each make counted
    /// by its form. Views of the planes in the unsigned format of the texel's size (R8Uint and
    /// RG8Uint, R16Uint and RG16Uint) are made where the surface is in place. No address of the
    /// surface's memory goes out, in either form: rt's count of the exported blocks whose address
    /// a call handed out (`Metrics::exported_blocks_addressed`) does not rise from the make
    /// through the views, the exports and the acquire to the drop. Nor does a buffer of the
    /// handle's in an exported block of its own (the buffer form, as a video cache's buffer is)
    /// count its block at its make: the count rises by 1 once the buffer's address is taken. A
    /// handle the device exports no buffer as is refused, counted, and answers `None`.
    #[cfg(unix)]
    fn raw_handle(exported: &ExportedMemory) -> std::os::fd::RawFd {
        use std::os::fd::AsRawFd as _;
        exported.fd.as_raw_fd()
    }

    #[cfg(windows)]
    fn raw_handle(exported: &ExportedMemory) -> std::os::windows::io::RawHandle {
        use std::os::windows::io::AsRawHandle as _;
        exported.handle.as_raw_handle()
    }

    #[test]
    fn exported_surfaces_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        // NV12 (R8Unorm, RG8Unorm; views R8Uint, RG8Uint) and P010 (R16Unorm, RG16Unorm; views
        // R16Uint, RG16Uint), each with its luma texel's bytes.
        let shapes = [
            ([10, 30], [13, 33], 1920, 1080, 1),
            ([20, 60], [23, 63], 3840, 2160, 2),
        ];
        let asks = [
            (SurfaceHandle::Opaque, 256),
            (SurfaceHandle::Opaque, 1),
            (SurfaceHandle::DmaBuf, 256),
        ];
        let addressed = || device.rt().counters().metrics().exported_blocks_addressed;
        for (handle, pitch_multiple) in asks {
            let before = addressed();
            let buffer = exported_buffer(&device, handle);
            let exported = buffer.is_some();
            assert_eq!(
                addressed() - before,
                0,
                "{handle:?}: the buffer form's block counted at its make"
            );
            if let Some(buffer) = buffer {
                assert_ne!(buffer.gpu_address(), 0);
                assert_eq!(
                    addressed() - before,
                    1,
                    "{handle:?}: the buffer form's block once its buffer's address is taken"
                );
            }
            for (formats, views, width, height, texel) in shapes {
                let before = addressed();
                let planes = planes(formats, width, height);
                let desc = SurfaceDesc {
                    handle,
                    pitch_multiple,
                    start_multiple: 256,
                    planes: &planes,
                };
                let counts = [
                    SURFACES_IN_PLACE_CODE,
                    SURFACES_COPIED_CODE,
                    SURFACE_REFUSED_CODE,
                ]
                .map(counted);
                let made =
                    (device.new_exported_surface(OnFault::Return, &desc)).expect("never a raise");
                let Some(surface) = made else {
                    assert!(
                        !exported,
                        "{handle:?}, {width}x{height}: refused where the device exports the handle"
                    );
                    assert_eq!(counted(SURFACE_REFUSED_CODE), counts[2] + 1);
                    println!("{handle:?}: the device exports none: refused, counted");
                    continue;
                };
                let memory = &surface.memory;
                let form = if memory.in_place() { 0 } else { 1 };
                assert_eq!(
                    counted([SURFACES_IN_PLACE_CODE, SURFACES_COPIED_CODE][form]),
                    counts[form] + 1
                );
                assert_eq!(counted(SURFACE_REFUSED_CODE), counts[2]);
                assert_eq!(memory.handle(), handle);
                let [luma, chroma] = surface.planes.as_slice() else {
                    panic!("two planes");
                };
                assert_eq!(
                    (luma.pixel_format(), luma.width(), luma.height()),
                    (formats[0], width, height)
                );
                assert_eq!(
                    (chroma.pixel_format(), chroma.width(), chroma.height()),
                    (formats[1], width / 2, height / 2)
                );
                let layout = memory.layout();
                assert_eq!(layout.len(), 2);
                let pitch = layout[0].row_pitch;
                let rows = planes.map(|p| p.height + u64::from(p.rows_below));
                assert_eq!(layout[0].offset, 0);
                assert_eq!(layout[1].row_pitch, pitch);
                assert!(pitch >= width * texel, "pitch {pitch}");
                // a multiple of the ask's and of the chroma's texel, twice the luma's
                assert!(
                    pitch.is_multiple_of(pitch_multiple) && pitch.is_multiple_of(2 * texel),
                    "pitch {pitch}"
                );
                assert!(layout[1].offset >= rows[0] * pitch && layout[1].offset % 256 == 0);
                let first = memory.export().expect("an export");
                let second = memory.export().expect("another");
                assert_ne!(raw_handle(&first), raw_handle(&second));
                assert_eq!((first.offset, first.length), (0, first.allocation_size));
                assert!(first.allocation_size >= layout[1].offset + rows[1] * pitch);
                let opaque_in_place = memory.in_place() && handle == SurfaceHandle::Opaque;
                assert_eq!(first.dedicated, !opaque_in_place);
                assert_eq!(memory.external_writes_done(), Ok(()));
                if memory.in_place() {
                    let luma_view = luma.new_texture_view_at_index(views[0], 0);
                    let chroma_view = chroma.new_texture_view_at_index(views[1], 0);
                    assert!(
                        luma_view.expect("never a raise").is_some(),
                        "a luma view in {}",
                        views[0]
                    );
                    assert!(
                        chroma_view.expect("never a raise").is_some(),
                        "a chroma view in {}",
                        views[1]
                    );
                }
                let in_place = memory.in_place();
                drop(surface);
                assert_eq!(
                    addressed() - before,
                    0,
                    "{handle:?}, {width}x{height}, in place {in_place}: no address of the \
                     surface's memory out"
                );
                println!(
                    "{handle:?} at a pitch multiple of {pitch_multiple}, {width}x{height}: in place \
                     {in_place}, pitch {pitch}, exported blocks addressed {}",
                    addressed()
                );
            }
        }
    }
}
