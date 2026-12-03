//! The rt platform's surfaces over Direct3D 11 textures (`GpuDevice::import_d3d11_surface`), on
//! Windows. Each plane of a picture is rt's texture over a shared texture that the host's video
//! draws the picture into (reims-vgpu-video's `vaapi::PlaneDraw`). The IOSurface device caches
//! keep a two-plane surface's planes in such textures, so a picture lands in the images that the
//! guest's textures are views of (reims-vgpu's `surface_cache::exported`).
//!
//! **The call** is rt's `Device::import_d3d11_surface`, one `rt::D3d11Plane` a plane. Where rt
//! refuses it (a device that imports no Direct3D 11 texture, a plane whose formats or usage its
//! import does not take), the surface is refused and counted, and the caller keeps the planes in
//! images of its own, where the host's video lands its pictures by the CPU's copy.
//!
//! **The planes.** Each plane is a 2D texture of the plane's format and size, at no resource
//! index, over the Direct3D texture its handle names. rt imports each one as a dedicated
//! `D3D11_TEXTURE` image of the texture's element format (`image_format`). A chroma plane's
//! element is one packed pair (`R16Uint`, `R32Uint`), and its texture is viewed in the plane's
//! two-channel format.
//!
//! **The acquire.** `ImportedSurfaceMemory::external_writes_done` is rt's
//! `Surface::external_writes_done`, which records nothing for a Direct3D 11 surface: each
//! submission whose command buffers or uploads use a plane acquires it from
//! `VK_QUEUE_FAMILY_EXTERNAL` at its start and releases it to that family at its end, so Direct3D
//! 11 owns the planes' memory between rt's submissions (`super::device`, "Its Direct3D 11 planes'
//! hand-overs"). rt takes no keyed mutex, and the writer's textures have none. The writer waits
//! for its write to be done on the GPU, and only then calls it.
//!
//! **Refusals.** Where rt makes no surface, the call answers `None`, counted
//! ([`D3D11_SURFACE_REFUSED_CODE`]). The first of each kind of rt's error also writes a line
//! naming it and the planes (docs/conventions.md).
//!
//! **Shared Usage counts every import.** Each import adds its textures' size to the process's
//! `GPU Process Memory\Shared Usage` counter, which Task Manager shows as shared GPU memory, and
//! nothing takes it off: not the import's free, and not the textures' release. No memory is
//! behind that growth, so nothing here keeps imports alive to hold the counter down.
//! **Measured** (2026-11-20, Intel UHD 630, Windows 11). In a test of three rounds of 32 pairs
//! of 4K targets (64 textures, 385 MiB a round), the round that imported none ended with
//! Shared Usage back at its start (149 MiB). In the two that imported theirs, Shared Usage less
//! the counter `Total Committed` grew by each round's 64 imports and never fell:
//! - 384 MiB after the first;
//! - 768 MiB after the second;
//! - still 768 MiB once the first round's imports were freed.
//!
//! Over the run, `\Memory\Available MBytes` fell only 165 MiB and `\Memory\Committed Bytes`
//! rose only 123 MiB. In a macOS guest's boot of 3940 imports (fps passes, then 8 rounds of a
//! held and a released 4K H.264 check):
//! - Shared Usage rose from 1.7 to 52.6 GiB, passing the process's DXGI budget of 48230 MiB in
//!   the sixth round.
//! - The process's DXGI usage (`QueryVideoMemoryInfo`, local; the non-local group answers 0 and
//!   a budget of 0 on this GPU), read every 40th pair of targets made, rose to 9.6-19.2 GiB in
//!   each held pass, and its lowest read in each pass after the first was 1.6-3.0 GiB.
//! - The budget read 48230 MiB in all 130 reads.
//! - Available MBytes went from 46443 to 48237, Committed Bytes from 19.5 to 17.9 GiB, and the
//!   process's handles from 1117 to 971.
//! - No import was refused, and every check matched all 240 of its pictures.
//!
//! Measured on another open, `ID3D12Device::OpenSharedHandle` of a texture's NT handle on its
//! own device, the counter's charge stays past the device's last release, and DXGI's
//! `QueryVideoMemoryInfo` does not count it (Intel UHD 630 and WARP, 2026-11-26, potluck job
//! m3-max-75692; reims-vgpu-video's `vaapi::va::d3d12`).

use std::sync::Arc;

use metal2vulkan_runtime as rt;

use crate::core::platform::resource::{D3d11PlaneDesc, ImportedSurface, ImportedSurfaceMemory};
use crate::core::platform::values::TextureDesc;

use super::descriptor::rt_texture_descriptor;
use super::device::RtDevice;
use super::unbuilt::classed;
use super::{RtObj, RtPlatform, texture};

/// The log target of the surfaces' lines.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// The code of a surface over Direct3D 11 textures that rt made, counted per make.
pub const D3D11_SURFACES_CODE: &str = "rt-d3d11-surfaces";

/// The code of a surface over Direct3D 11 textures that rt refused (the module doc's
/// "Refusals"), counted per refusal.
pub const D3D11_SURFACE_REFUSED_CODE: &str = "rt-refused-d3d11-surface";

/// `MTLTextureType2D`.
const TEXTURE_TYPE_2D: u64 = 2;

/// `MTLResourceStorageModePrivate`, in `MTLResourceOptions`: the planes' storage.
const STORAGE_PRIVATE: u64 = 2 << 4;

/// What a surface over Direct3D 11 textures keeps: rt's surface, which holds the planes'
/// images.
struct RtImportedMemory {
    /// rt's surface.
    surface: rt::Surface,
}

impl ImportedSurfaceMemory for RtImportedMemory {
    fn external_writes_done(&self) -> Result<(), String> {
        (self.surface.external_writes_done()).map_err(|error| error.to_string())
    }
}

/// The texture of `plane`: 2D and Private, of the plane's format, size and usage.
fn plane_texture(plane: &D3d11PlaneDesc<'_>) -> TextureDesc {
    TextureDesc {
        texture_type: TEXTURE_TYPE_2D,
        pixel_format: plane.pixel_format,
        width: plane.width,
        height: plane.height,
        usage: plane.usage,
        resource_options: Some(STORAGE_PRIVATE),
        ..TextureDesc::default()
    }
}

/// rt's pixel format of the `MTLPixelFormat` `format`, as `what`.
fn rt_format(what: &str, format: u64) -> Result<rt::PixelFormat, String> {
    let word = u32::try_from(format).map_err(|_| format!("{what} {format}"))?;
    rt::PixelFormat::try_from(word).map_err(|_| format!("{what} {format}"))
}

/// rt's plane of `plane`, whose texture is `texture`; `Err` says why rt takes none.
fn plane_spec<'a>(
    plane: &D3d11PlaneDesc<'a>,
    texture: &TextureDesc,
) -> Result<rt::D3d11Plane<'a>, String> {
    Ok(rt::D3d11Plane {
        handle: plane.handle,
        image_format: rt_format("element format", plane.image_format)?,
        bind_flags: plane.bind_flags,
        descriptor: rt_texture_descriptor(texture)?,
        index: None,
    })
}

/// Counts rt's refusal `why` of a surface of `planes` ([`D3D11_SURFACE_REFUSED_CODE`]). The
/// first of each kind of `why` also writes its line, the rest at debug (docs/conventions.md).
fn refused(planes: &[D3d11PlaneDesc<'_>], why: &dyn std::fmt::Display) {
    crate::answer::count_kind(D3D11_SURFACE_REFUSED_CODE);
    log::warn!(
        target: TARGET,
        kind:% = why;
        "a surface over Direct3D 11 textures of {planes:?}: metal2vulkan-runtime makes none \
         ({why}); its planes stay in images of their own, and the host's video lands its \
         pictures another way ({D3D11_SURFACE_REFUSED_CODE}), counted from here"
    );
}

/// Counts rt's refusal `error` of a surface of `planes` as [`refused`] does, the error said with
/// its class first, which is then its line's kind ([`classed`]): two errors of one class that
/// differ by a value are one kind.
fn refused_by_rt(planes: &[D3d11PlaneDesc<'_>], error: &rt::Error) {
    refused(planes, &classed(error));
}

/// The surface over the Direct3D 11 textures `planes` name, on `device` (the module doc).
/// `None` where rt makes none, counted, or where a plane's texture is not one rt takes.
pub(super) fn imported_surface(
    device: &RtObj<RtDevice>,
    planes: &[D3d11PlaneDesc<'_>],
) -> Option<ImportedSurface<RtPlatform>> {
    let sel = "importD3D11Surface (a plane)";
    let mut textures = Vec::with_capacity(planes.len());
    let mut specs = Vec::with_capacity(planes.len());
    for plane in planes {
        let texture = plane_texture(plane);
        match plane_spec(plane, &texture) {
            Ok(spec) => specs.push(spec),
            Err(why) => {
                refused(planes, &why);
                return None;
            }
        }
        textures.push(texture);
    }
    let surface = match device.rt().import_d3d11_surface(&specs) {
        Ok(surface) => surface,
        Err(error) => {
            refused_by_rt(planes, &error);
            return None;
        }
    };
    crate::answer::count_kind(D3D11_SURFACES_CODE);
    let made = (surface.planes().iter().zip(&textures))
        .map(|(plane, texture)| texture::surface_plane(device, sel, texture, plane.clone()))
        .collect::<Option<Vec<_>>>()?;
    Some(ImportedSurface {
        planes: made,
        memory: Arc::new(RtImportedMemory { surface }),
    })
}

#[cfg(test)]
mod tests {
    use std::os::windows::io::BorrowedHandle;

    use super::*;
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::raise::OnFault;

    fn counted(code: &str) -> u64 {
        (crate::answer::degradation_counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    }

    /// Each refused surface is counted ([`D3D11_SURFACE_REFUSED_CODE`]), and the first of each
    /// kind of rt's why is logged at WARN, the rest at debug (docs/conventions.md): two whys of
    /// two kinds twice each make two lines.
    #[test]
    fn each_refused_surface_is_counted_and_logged_once_a_kind() {
        use crate::core::logging;
        use crate::core::sync::Mutex;

        let lines = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&lines);
        assert!(logging::set_hook(
            log::LevelFilter::Warn,
            Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
        ));
        let before = counted(D3D11_SURFACE_REFUSED_CODE);
        for _ in 0..2 {
            refused(&[], &"the device imports no Direct3D 11 texture");
            refused(&[], &"the plane's usage is not one its import takes");
        }
        logging::clear_hook();
        assert_eq!(counted(D3D11_SURFACE_REFUSED_CODE) - before, 4);
        let lines = lines.lock().clone();
        let said = (lines.iter())
            .filter(|line| line.contains("metal2vulkan-runtime makes none ("))
            .count();
        assert_eq!(said, 2, "{lines:?}");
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
        let before = counted(D3D11_SURFACE_REFUSED_CODE);
        let format = |pixel_format| rt::Error::Unsupported(rt::Gap::TextureFormat { pixel_format });
        refused_by_rt(&[], &format(rt::PixelFormat::BGRA8Unorm));
        refused_by_rt(&[], &format(rt::PixelFormat::Depth32Float));
        logging::clear_hook();
        assert_eq!(counted(D3D11_SURFACE_REFUSED_CODE) - before, 2);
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

    /// A surface rt refuses is counted, for the host's video to land its pictures another way
    /// (the module doc): here a luma plane of 2-byte elements viewed as `R8Unorm`, whose texel
    /// is 1 byte, which rt refuses before it reads the plane's handle.
    #[test]
    fn a_surface_rt_refuses_is_counted_for_another_landing_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        // SAFETY: -1 is the current process's pseudo-handle, which is never closed; rt refuses
        // the luma plane's formats, or a device that imports no Direct3D 11 texture, before it
        // reads a handle.
        let handle =
            unsafe { BorrowedHandle::borrow_raw(std::ptr::without_provenance_mut(usize::MAX)) };
        let plane = |image_format, pixel_format, width, height| D3d11PlaneDesc {
            handle,
            image_format,
            pixel_format,
            width,
            height,
            usage: 0x1 | 0x4 | 0x10,
            // `D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE`, as the host's video makes
            // its targets.
            bind_flags: 0x20 | 0x8,
        };
        let planes = [plane(20, 10, 64, 64), plane(23, 30, 32, 32)];
        let before = counted(D3D11_SURFACE_REFUSED_CODE);
        let made = device.import_d3d11_surface(OnFault::Return, &planes);
        assert!(matches!(made, Ok(None)));
        assert_eq!(counted(D3D11_SURFACE_REFUSED_CODE), before + 1);
    }
}
