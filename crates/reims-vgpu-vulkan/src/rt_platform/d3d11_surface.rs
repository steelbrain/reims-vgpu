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
//!
//! **The import's answers.** rt makes each plane's image as the driver's import query answers
//! it (`vkGetPhysicalDeviceImageFormatProperties2` with `VkPhysicalDeviceExternalImageFormatInfo`),
//! and a driver the tests never ran on may answer otherwise. So at each device's make
//! (`super::device::open`) the platform asks the driver the same queries for each plane's
//! formats ([`PLANES`]) and keeps the answers, and the rt platform's diagnostic lines carry them
//! (`super::diag::write`, at each write of the counts, a report's ask among them): one line a
//! plane, `reims-vgpu: rt-diag plane-import <image format> as <view format> (loop usage asked:
//! <bool>): d3d11-texture: ... | d3d12-resource: ...`. For each handle type, `D3D11_TEXTURE`,
//! which rt imports, and `D3D12_RESOURCE`, which it does not, the line gives each usage and format
//! list rt asks of a plane ([`import_lines`]): the usage the planes' bind flags give, with the
//! attachment feedback loop's beside it where rt asks that (its floor's `attachment_reads` and
//! `feedback_loop`), and over the list with the view's sRGB sibling where the view has one. Each
//! answer is the external memory features, the compatible handle types and the handle types the
//! import exports, in hex, and the image's largest extent; or the query's error. A diagnostic:
//! the queries change nothing rt makes.

use std::fmt::Write as _;
use std::sync::Arc;

use ash::vk;
use metal2vulkan_runtime as rt;

use crate::core::platform::resource::{D3d11PlaneDesc, ImportedSurface, ImportedSurfaceMemory};
use crate::core::platform::values::TextureDesc;
use crate::core::sync::Mutex;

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

/// Each plane's Vulkan formats, as rt makes its image and its views (reims-vgpu's
/// `DRAWN_FORMATS`, rt's `d3d11_plane_form`): the Direct3D 11 texture's element format, the
/// view's, and the view's sRGB sibling where it has one. An 8-bit luma, an 8-bit chroma pair, a
/// 16-bit luma and a 16-bit chroma pair.
const PLANES: [(vk::Format, vk::Format, Option<vk::Format>); 4] = [
    (
        vk::Format::R8_UNORM,
        vk::Format::R8_UNORM,
        Some(vk::Format::R8_SRGB),
    ),
    (
        vk::Format::R16_UINT,
        vk::Format::R8G8_UNORM,
        Some(vk::Format::R8G8_SRGB),
    ),
    (vk::Format::R16_UNORM, vk::Format::R16_UNORM, None),
    (vk::Format::R32_UINT, vk::Format::R16G16_UNORM, None),
];

/// The handle types the lines ask of, by the name a line gives each: the one rt imports a plane
/// as, and Direct3D 12's resource.
const HANDLES: [(&str, vk::ExternalMemoryHandleTypeFlags); 2] = [
    (
        "d3d11-texture",
        vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE,
    ),
    (
        "d3d12-resource",
        vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE,
    ),
];

/// The lines of the driver's answers ([`import_lines`]) of the latest device made; `None` before
/// one.
static IMPORT_ANSWERS: Mutex<Option<String>> = Mutex::new(None);

/// One ask of the import query: an optimal 2D image of `format` and `usage`, mutable and listing
/// `list` where it is not empty, imported from a handle of type `handle`.
#[derive(Clone, Copy)]
struct Ask<'a> {
    handle: vk::ExternalMemoryHandleTypeFlags,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    list: &'a [vk::Format],
}

/// What the import query answers of an ask: its external memory properties and the image's
/// largest extent, or the query's error.
type Answer = Result<(vk::ExternalMemoryProperties, vk::Extent3D), vk::Result>;

/// The usage rt gives a plane whose Direct3D 11 texture is bound `RENDER_TARGET |
/// SHADER_RESOURCE`, as the host's video makes its targets (rt's `bound_usage`): copied from and
/// into, sampled and rendered.
fn bound_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::COLOR_ATTACHMENT
}

/// What the driver of `physical` answers of `ask` (`vkGetPhysicalDeviceImageFormatProperties2`),
/// asked as rt asks it (rt's `import_query`).
///
/// # Safety
///
/// `physical` is `instance`'s, and `ask` names the feedback loop's usage only where the device
/// takes `VK_EXT_attachment_feedback_loop_layout`.
unsafe fn query(instance: &ash::Instance, physical: vk::PhysicalDevice, ask: &Ask<'_>) -> Answer {
    let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(ask.handle);
    let mut listed = vk::ImageFormatListCreateInfo::default().view_formats(ask.list);
    let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(ask.format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(ask.usage)
        .push_next(&mut external);
    if !ask.list.is_empty() {
        info = info
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .push_next(&mut listed);
    }
    let mut external_out = vk::ExternalImageFormatProperties::default();
    let mut out = vk::ImageFormatProperties2::default().push_next(&mut external_out);
    // SAFETY: the caller's contract; the structures chained are core at rt's instance's version.
    unsafe { instance.get_physical_device_image_format_properties2(physical, &info, &mut out) }?;
    let largest = out.image_format_properties.max_extent;
    Ok((external_out.external_memory_properties, largest))
}

/// `format` as a line names it: Vulkan's name of each format [`PLANES`] holds, the number of any
/// other. The workspace's ash has no names of its formats (its `debug` feature is off).
fn format_name(format: vk::Format) -> String {
    let name = match format {
        vk::Format::R8_UNORM => "R8_UNORM",
        vk::Format::R8_SRGB => "R8_SRGB",
        vk::Format::R16_UINT => "R16_UINT",
        vk::Format::R16_UNORM => "R16_UNORM",
        vk::Format::R32_UINT => "R32_UINT",
        vk::Format::R8G8_UNORM => "R8G8_UNORM",
        vk::Format::R8G8_SRGB => "R8G8_SRGB",
        vk::Format::R16G16_UNORM => "R16G16_UNORM",
        other => return other.as_raw().to_string(),
    };
    name.to_owned()
}

/// `list` as a line names it: each format's name ([`format_name`]) in brackets, comma-separated.
fn list_names(list: &[vk::Format]) -> String {
    let names: Vec<String> = list.iter().map(|&format| format_name(format)).collect();
    format!("[{}]", names.join(", "))
}

/// `answer` as a line says it: the external memory features, the compatible handle types and
/// the handle types the import exports, in hex, and the largest extent; or the query's error.
fn said(answer: &Answer) -> String {
    match answer {
        Ok((properties, largest)) => format!(
            "features {:#x} compatible {:#x} exports {:#x} max {}x{}",
            properties.external_memory_features.as_raw(),
            properties.compatible_handle_types.as_raw(),
            properties.export_from_imported_handle_types.as_raw(),
            largest.width,
            largest.height
        ),
        Err(result) => format!("{result:?}"),
    }
}

/// The plane-import lines (the module doc, "The import's answers") of a driver that answers each
/// ask as `answer` does, on a device where rt asks a plane the attachment feedback loop's usage
/// where `looped`: one a plane of [`PLANES`], each handle type of [`HANDLES`] with the asks rt
/// makes of a plane: the bound usage over the list of the image's and the view's formats (none
/// where they are one), with the feedback loop's usage where `looped`, and that usage over the
/// list with the view's sRGB sibling, where it has one.
fn import_lines(looped: bool, mut answer: impl FnMut(&Ask<'_>) -> Answer) -> String {
    let bound = bound_usage();
    let usage = match looped {
        true => bound | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT,
        false => bound,
    };
    let mut lines = String::new();
    for (image, view, sibling) in PLANES {
        let pair = match image == view {
            true => Vec::new(),
            false => vec![image, view],
        };
        let mut asks = vec![(bound, pair.clone())];
        if looped {
            asks.push((usage, pair));
        }
        if let Some(sibling) = sibling {
            let mut list = vec![image];
            for listed in [view, sibling] {
                if !list.contains(&listed) {
                    list.push(listed);
                }
            }
            asks.push((usage, list));
        }
        let handles: Vec<String> = (HANDLES.iter())
            .map(|&(name, handle)| {
                let each: Vec<String> = (asks.iter())
                    .map(|(usage, list)| {
                        let ask = Ask {
                            handle,
                            format: image,
                            usage: *usage,
                            list: list.as_slice(),
                        };
                        format!(
                            "usage {:#x} list {}: {}",
                            usage.as_raw(),
                            list_names(list),
                            said(&answer(&ask))
                        )
                    })
                    .collect();
                format!("{name}: {}", each.join("; "))
            })
            .collect();
        let _ = writeln!(
            lines,
            "reims-vgpu: rt-diag plane-import {} as {} (loop usage asked: {looped}): {}",
            format_name(image),
            format_name(view),
            handles.join(" | ")
        );
    }
    lines
}

/// Asks the driver of `physical`, `instance`'s, the import queries of every plane (the module
/// doc, "The import's answers") and keeps its answers for the rt platform's diagnostic lines, in
/// place of an earlier device's. `floor` is rt's floor answers of the device, by which rt asks a
/// plane the attachment feedback loop's usage.
pub(super) fn note_import_answers(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    floor: &rt::floor::Capabilities,
) {
    let looped = floor.attachment_reads && floor.feedback_loop;
    // SAFETY: `physical` is `instance`'s, and the asks name the feedback loop's usage only where
    // rt's floor found the device takes the loop.
    let lines = import_lines(looped, |ask| unsafe { query(instance, physical, ask) });
    *IMPORT_ANSWERS.lock() = Some(lines);
}

/// Adds the kept answers' lines ([`note_import_answers`]) to `out`, the rt platform's diagnostic
/// lines (`super::diag::write`); nothing before a device's make.
pub(super) fn write_import_answers(out: &mut String) {
    if let Some(lines) = IMPORT_ANSWERS.lock().as_ref() {
        out.push_str(lines);
    }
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
        let format = |pixel_format| {
            rt::Error::Unsupported(rt::Gap::TextureFormat {
                pixel_format,
                cause: rt::TextureFormatCause::FormatQuery,
            })
        };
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

    /// The plane-import lines (the module doc, "The import's answers") give, for each plane and
    /// handle type, each ask rt makes of a plane with the driver's answer: the feedback loop's
    /// usage only where rt asks it, and the list with the view's sRGB sibling only for a view
    /// that has one. Here a driver that imports every ask from a Direct3D 11 texture, dedicated,
    /// and none from a Direct3D 12 resource.
    #[test]
    fn the_import_lines_give_each_ask_with_its_answer() {
        let answer =
            |ask: &Ask<'_>| match ask.handle == vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE {
                true => Ok((
                    vk::ExternalMemoryProperties::default()
                        .external_memory_features(
                            vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY
                                | vk::ExternalMemoryFeatureFlags::IMPORTABLE,
                        )
                        .compatible_handle_types(ask.handle),
                    vk::Extent3D {
                        width: 16384,
                        height: 16384,
                        depth: 1,
                    },
                )),
                false => Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
            };
        let ok = "features 0x5 compatible 0x8 exports 0x0 max 16384x16384";
        let no = "ERROR_FORMAT_NOT_SUPPORTED";
        let looped = import_lines(true, answer);
        let lines: Vec<&str> = looped.lines().collect();
        assert_eq!(lines.len(), PLANES.len(), "{looped}");
        assert_eq!(
            lines[1],
            format!(
                "reims-vgpu: rt-diag plane-import R16_UINT as R8G8_UNORM (loop usage asked: \
                 true): d3d11-texture: usage 0x17 list [R16_UINT, R8G8_UNORM]: {ok}; usage \
                 0x80017 list [R16_UINT, R8G8_UNORM]: {ok}; usage 0x80017 list [R16_UINT, \
                 R8G8_UNORM, R8G8_SRGB]: {ok} | d3d12-resource: usage 0x17 list [R16_UINT, \
                 R8G8_UNORM]: {no}; usage 0x80017 list [R16_UINT, R8G8_UNORM]: {no}; usage \
                 0x80017 list [R16_UINT, R8G8_UNORM, R8G8_SRGB]: {no}"
            )
        );
        let plain = import_lines(false, answer);
        let lines: Vec<&str> = plain.lines().collect();
        assert_eq!(
            lines[2],
            format!(
                "reims-vgpu: rt-diag plane-import R16_UNORM as R16_UNORM (loop usage asked: \
                 false): d3d11-texture: usage 0x17 list []: {ok} | d3d12-resource: usage 0x17 \
                 list []: {no}"
            )
        );
        assert!(
            lines[0].contains("d3d11-texture: usage 0x17 list []: "),
            "{plain}"
        );
        assert!(
            lines[0].contains("; usage 0x17 list [R8_UNORM, R8_SRGB]: "),
            "{plain}"
        );
        assert!(!plain.contains("0x80017"), "{plain}");
    }
}
