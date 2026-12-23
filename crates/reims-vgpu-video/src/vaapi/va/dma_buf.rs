//! A surface made over a dma-buf ([`Import`]), and where a surface's planes lie in the driver's own
//! memory, by its export as dma-bufs ([`exported_planes`]): the layout the
//! driver gives an encoder's input surface, which an import of a frame another device writes is
//! laid out as (`super::encoder`). It is `vaExportSurfaceHandle`, each plane a layer of its own.
//!
//! What the drivers export (**measured** with a libva and Vulkan program written from scratch,
//! surfaces made as the pools make theirs, 2026-11-08):
//! - radeonsi (Mesa 26.2.6) on a Radeon 780M: one object, modifier `0x200000010401b04` (a
//!   64 KiB swizzle, no compression); 3840x2160 NV12 with luma rows of 3840 bytes and chroma rows
//!   of 4096 at 8,847,360, P010 with rows of 7680; 1920x1080 NV12 rows of 2048, P010 4096;
//! - iHD 26.3.5 on an Iris Xe: one object, modifier `0x100000000000002` (Y tiling), rows of the
//!   frame's bytes.

use std::os::fd::{FromRawFd, OwnedFd, RawFd};

use super::display::{Display, Error, check};
use super::ffi;

/// A surface over one dma-buf, linear or tiled as its modifier says: one layer, its planes at their offsets
/// and pitches.
pub(super) struct Import<'a> {
    pub(super) fourcc: u32,
    pub(super) rt_format: core::ffi::c_uint,
    pub(super) drm_format: u32,
    pub(super) size: (u32, u32),
    pub(super) fd: RawFd,
    /// The dma-buf's size in bytes.
    pub(super) bytes: u32,
    /// The dma-buf's DRM format modifier.
    pub(super) modifier: u64,
    /// Each plane's first byte and pitch, 4 at most.
    pub(super) planes: &'a [(u32, u32)],
}

impl Import<'_> {
    /// Asks the driver for the surface on `display`: the call's status, for the caller to check,
    /// and the surface; `Err` where the call was not made. The driver holds the memory it imports
    /// until it destroys the surface.
    pub(super) fn create(
        &self,
        display: &Display,
    ) -> Result<(ffi::VAStatus, ffi::VASurfaceID), Error> {
        let (width, height) = self.size;
        let mut layer = ffi::VADRMPRIMESurfaceLayer {
            drm_format: self.drm_format,
            num_planes: u32::try_from(self.planes.len()).unwrap_or(u32::MAX),
            ..Default::default()
        };
        for (n, &(offset, pitch)) in self.planes.iter().enumerate() {
            (layer.offset[n], layer.pitch[n]) = (offset, pitch);
        }
        let mut descriptor = ffi::VADRMPRIMESurfaceDescriptor {
            fourcc: self.fourcc,
            width,
            height,
            num_objects: 1,
            num_layers: 1,
            ..Default::default()
        };
        descriptor.objects[0] = ffi::VADRMPRIMESurfaceObject {
            fd: self.fd,
            size: self.bytes,
            drm_format_modifier: self.modifier,
        };
        descriptor.layers[0] = layer;
        let mut attributes = [ffi::VASurfaceAttrib::zeroed(); 2];
        attributes[0].type_ = ffi::VASurfaceAttribMemoryType;
        attributes[0].flags = ffi::VA_SURFACE_ATTRIB_SETTABLE;
        attributes[0].value.type_ = ffi::VAGenericValueTypeInteger;
        attributes[0].value.value.i =
            i32::from_ne_bytes(ffi::VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2.to_ne_bytes());
        attributes[1].type_ = ffi::VASurfaceAttribExternalBufferDescriptor;
        attributes[1].flags = ffi::VA_SURFACE_ATTRIB_SETTABLE;
        attributes[1].value.type_ = ffi::VAGenericValueTypePointer;
        attributes[1].value.value.p = (&raw mut descriptor).cast();
        let mut surface = ffi::VA_INVALID_SURFACE;
        // SAFETY: one surface out; the attributes and the descriptor they point at live for the
        // call, and the driver holds the dma-buf it imports for the surface's life.
        let status = display.call(|raw| unsafe {
            ffi::vaCreateSurfaces(
                raw,
                self.rt_format,
                width,
                height,
                &raw mut surface,
                1,
                attributes.as_mut_ptr(),
                2,
            )
        })?;
        Ok((status, surface))
    }
}

/// One plane of an exported surface: where it lies in its dma-buf, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExportedPlane {
    /// The dma-buf it lies in: an index of the export's objects.
    pub(super) object: usize,
    /// That dma-buf's size in bytes.
    pub(super) object_size: u64,
    /// The dma-buf's DRM format modifier: how the plane's texels are laid out in it.
    pub(super) modifier: u64,
    /// The plane's first byte in the dma-buf.
    pub(super) offset: u64,
    /// Bytes from one of its rows to the next, as the modifier counts them.
    pub(super) pitch: u64,
}

/// The planes of `surface`, of `planes` planes (1, given twice, or 2), on `display`, as the driver
/// exports it for writing; `Err` where it exports none, or not as one plane a layer. The export's
/// dma-bufs are closed.
pub(super) fn exported_planes(
    display: &Display,
    surface: ffi::VASurfaceID,
    planes: usize,
) -> Result<[ExportedPlane; 2], Error> {
    let mut descriptor = ffi::VADRMPRIMESurfaceDescriptor::default();
    check(
        "vaExportSurfaceHandle",
        // SAFETY: a surface of this display, and a descriptor to fill.
        display.call(|raw| unsafe {
            ffi::vaExportSurfaceHandle(
                raw,
                surface,
                ffi::VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
                ffi::VA_EXPORT_SURFACE_WRITE_ONLY | ffi::VA_EXPORT_SURFACE_SEPARATE_LAYERS,
                (&raw mut descriptor).cast(),
            )
        })?,
    )?;
    let count = usize::try_from(descriptor.num_objects).unwrap_or(0).min(4);
    for object in &descriptor.objects[..count] {
        // SAFETY: a descriptor of the export's, owned from here and closed once, as this drops.
        drop(unsafe { OwnedFd::from_raw_fd(object.fd) });
    }
    planes_of(&descriptor, planes)
}

/// The `planes` planes (1 or 2) of an export of separate layers: each layer one plane in an object
/// the export holds, a surface of one plane's twice; `Err` with the export's shape otherwise.
fn planes_of(
    descriptor: &ffi::VADRMPRIMESurfaceDescriptor,
    planes: usize,
) -> Result<[ExportedPlane; 2], Error> {
    let shape = || {
        let layers =
            &descriptor.layers[..usize::try_from(descriptor.num_layers).unwrap_or(0).min(4)];
        Error::Unsupported(format!(
            "the surface exported as {} objects and {} layers of {:?} planes: not a layer \
             of one plane for each of its {planes} planes",
            descriptor.num_objects,
            descriptor.num_layers,
            layers.iter().map(|l| l.num_planes).collect::<Vec<_>>(),
        ))
    };
    if usize::try_from(descriptor.num_layers).ok() != Some(planes) || !(1..=2).contains(&planes) {
        return Err(shape());
    }
    let plane = |layer: &ffi::VADRMPRIMESurfaceLayer| -> Result<ExportedPlane, Error> {
        if layer.num_planes != 1 || layer.object_index[0] >= descriptor.num_objects.min(4) {
            return Err(shape());
        }
        let object = usize::try_from(layer.object_index[0]).map_err(|_| shape())?;
        let found = descriptor.objects[object];
        Ok(ExportedPlane {
            object,
            object_size: u64::from(found.size),
            modifier: found.drm_format_modifier,
            offset: u64::from(layer.offset[0]),
            pitch: u64::from(layer.pitch[0]),
        })
    };
    let first = plane(&descriptor.layers[0])?;
    let second = if planes == 2 {
        plane(&descriptor.layers[1])?
    } else {
        first
    };
    Ok([first, second])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(object: u32, offset: u32, pitch: u32) -> ffi::VADRMPRIMESurfaceLayer {
        ffi::VADRMPRIMESurfaceLayer {
            num_planes: 1,
            object_index: [object, 0, 0, 0],
            offset: [offset, 0, 0, 0],
            pitch: [pitch, 0, 0, 0],
            ..Default::default()
        }
    }

    /// An export of separate layers gives each plane its object, the object's size and modifier,
    /// and the layer's offset and pitch: radeonsi's 4K NV12 export as the 780M answered it
    #[test]
    fn each_layer_is_a_plane_in_its_object() {
        let mut d = ffi::VADRMPRIMESurfaceDescriptor {
            num_objects: 1,
            num_layers: 2,
            ..Default::default()
        };
        d.objects[0].size = 13_565_952;
        d.objects[0].drm_format_modifier = 0x0200_0000_1040_1b04;
        d.layers[0] = layer(0, 0, 3840);
        d.layers[1] = layer(0, 8_847_360, 4096);
        let planes = planes_of(&d, 2).expect("two planes");
        assert_eq!(
            planes[1],
            ExportedPlane {
                object: 0,
                object_size: 13_565_952,
                modifier: 0x0200_0000_1040_1b04,
                offset: 8_847_360,
                pitch: 4096,
            }
        );
        assert_eq!(planes[0].pitch, 3840);
    }

    /// A composed export (one layer of two planes), a layer of two planes, or a layer naming an
    /// object the export does not hold, is refused
    #[test]
    fn an_export_not_of_a_layer_a_plane_is_refused() {
        let mut d = ffi::VADRMPRIMESurfaceDescriptor {
            num_objects: 1,
            num_layers: 1,
            ..Default::default()
        };
        d.layers[0] = layer(0, 0, 3840);
        d.layers[0].num_planes = 2;
        assert!(planes_of(&d, 2).is_err(), "one layer");
        assert!(planes_of(&d, 1).is_err(), "one layer of two planes");
        d.num_layers = 2;
        d.layers[1] = layer(0, 8_847_360, 4096);
        assert!(planes_of(&d, 2).is_err(), "a layer of two planes");
        d.layers[0].num_planes = 1;
        d.layers[1].object_index[0] = 1;
        assert!(planes_of(&d, 2).is_err(), "an object past the export's");
        d.layers[1].object_index[0] = 0;
        assert!(planes_of(&d, 2).is_ok());
        assert!(
            planes_of(&d, 1).is_err(),
            "two layers of a surface of one plane"
        );
        d.num_layers = 1;
        assert_eq!(
            planes_of(&d, 1).map(|p| p[1].pitch).ok(),
            Some(3840),
            "a surface of one plane, its one layer"
        );
    }
}
