//! The timelines of the window's plane (`super::plane`): DRM timeline syncobjs on a render node of
//! the compositor's GPU, which the plane hands the compositor (linux-drm-syncobj-v1's
//! `import_timeline`) for each show's acquire and release points.
//!
//! **What the host does with them.** A show's acquire point is signalled by the host on the CPU
//! as the show is made: a present is shown only once every command buffer that writes its surface
//! has finished (`reims-vgpu`'s `graphics/present.rs`), so the buffer holds its frame by then. A
//! release point is the compositor's to signal, once it no longer reads the buffer; the host reads
//! whether it has ([`Timeline::reached`]), and signals it itself only as the plane's last resort
//! (`reims-vgpu`'s `graphics/direct.rs`, "A release that never comes").
//!
//! **A plain ioctl.** Each call is one of the kernel's syncobj ioctls (`include/uapi/drm/drm.h`),
//! made on a render node, never a primary one: a primary node no compositor holds makes its opener
//! its DRM master. The render node is the one of the device whose number the compositor's
//! feedback names, found through sysfs ([`render_node_of`]).

use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;

/// `DRM_IOCTL_SYNCOBJ_CREATE`: `_IOWR('d', 0xBF, struct drm_syncobj_create)`.
const CREATE: u32 = iowr(0xBF, size_of::<Create>());
/// `DRM_IOCTL_SYNCOBJ_DESTROY`: `_IOWR('d', 0xC0, struct drm_syncobj_destroy)`.
const DESTROY: u32 = iowr(0xC0, size_of::<Destroy>());
/// `DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD`: `_IOWR('d', 0xC1, struct drm_syncobj_handle)`.
const HANDLE_TO_FD: u32 = iowr(0xC1, size_of::<Handle>());
/// `DRM_IOCTL_SYNCOBJ_QUERY`: `_IOWR('d', 0xCB, struct drm_syncobj_timeline_array)`.
const QUERY: u32 = iowr(0xCB, size_of::<TimelineArray>());
/// `DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL`: `_IOWR('d', 0xCD, struct drm_syncobj_timeline_array)`.
const TIMELINE_SIGNAL: u32 = iowr(0xCD, size_of::<TimelineArray>());

// The kernel's sizes of the records (`include/uapi/drm/drm.h`).
const _: () = assert!(
    size_of::<Create>() == 8
        && size_of::<Destroy>() == 8
        && size_of::<Handle>() == 24
        && size_of::<TimelineArray>() == 24
);

/// `_IOWR('d', nr, size)`.
const fn iowr(nr: u32, size: usize) -> u32 {
    // An ioctl argument's size, below 2^14.
    (3 << 30) | ((size as u32) << 16) | ((b'd' as u32) << 8) | nr
}

/// `struct drm_syncobj_create`.
#[repr(C)]
#[derive(Default)]
struct Create {
    handle: u32,
    flags: u32,
}

/// `struct drm_syncobj_destroy`.
#[repr(C)]
#[derive(Default)]
struct Destroy {
    handle: u32,
    pad: u32,
}

/// `struct drm_syncobj_handle`.
#[repr(C)]
#[derive(Default)]
struct Handle {
    handle: u32,
    flags: u32,
    fd: i32,
    pad: u32,
    point: u64,
}

/// `struct drm_syncobj_timeline_array`.
#[repr(C)]
#[derive(Default)]
struct TimelineArray {
    handles: u64,
    points: u64,
    count_handles: u32,
    flags: u32,
}

/// `ioctl(fd, request, arg)`, again where a signal or the driver interrupted it, as libdrm's
/// `drmIoctl` does; `None` where it failed.
fn ioctl<T>(fd: std::ffi::c_int, request: u32, arg: &mut T) -> Option<()> {
    loop {
        // SAFETY: `arg` is the record `request` names, of the kernel's size (above), live for the
        // call.
        let r = unsafe { libc::ioctl(fd, libc::Ioctl::from(request), std::ptr::from_mut(arg)) };
        if r == 0 {
            return Some(());
        }
        let errno = std::io::Error::last_os_error().raw_os_error();
        if errno != Some(libc::EINTR) && errno != Some(libc::EAGAIN) {
            return None;
        }
    }
}

/// A render node of the GPU whose DRM node is `device` (major, minor), as the compositor's
/// feedback names it (often its primary node): the `renderD*` beside it in sysfs, opened read and
/// write, and checked to be the node sysfs names; `None` where there is none.
pub(super) fn render_node_of(device: (u32, u32)) -> Option<Arc<File>> {
    let (major, minor) = device;
    let drm = std::fs::read_dir(format!("/sys/dev/char/{major}:{minor}/device/drm")).ok()?;
    for entry in drm.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.starts_with("renderD") {
            continue;
        }
        let Ok(number) = std::fs::read_to_string(entry.path().join("dev")) else {
            continue;
        };
        let opened = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(format!("/dev/dri/{name}"));
        let Ok(file) = opened else { continue };
        let Ok(rdev) = file.metadata().map(|m| m.rdev()) else {
            continue;
        };
        let (node_major, node_minor) = super::feedback::major_minor(rdev);
        if number.trim() == format!("{node_major}:{node_minor}") {
            return Some(Arc::new(file));
        }
    }
    None
}

/// A timeline syncobj on a render node, destroyed as it drops.
pub(super) struct Timeline {
    /// The render node it is on.
    node: Arc<File>,
    /// Its handle there.
    handle: u32,
}

impl Timeline {
    /// A new timeline on `node`, at point 0; `None` where the kernel refuses it.
    pub(super) fn new(node: &Arc<File>) -> Option<Timeline> {
        let mut create = Create::default();
        ioctl(node.as_raw_fd(), CREATE, &mut create)?;
        Some(Timeline {
            node: Arc::clone(node),
            handle: create.handle,
        })
    }

    /// A file of the syncobj itself (not a sync file), for the compositor's `import_timeline`.
    pub(super) fn file(&self) -> Option<OwnedFd> {
        let mut handle = Handle {
            handle: self.handle,
            fd: -1,
            ..Handle::default()
        };
        ioctl(self.node.as_raw_fd(), HANDLE_TO_FD, &mut handle)?;
        // SAFETY: a descriptor the kernel just made for the caller.
        (handle.fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(handle.fd) })
    }

    /// Signals `point` on the host.
    pub(super) fn signal(&self, point: u64) -> Option<()> {
        let handles = [self.handle];
        let points = [point];
        let mut array = TimelineArray {
            handles: handles.as_ptr() as u64,
            points: points.as_ptr() as u64,
            count_handles: 1,
            flags: 0,
        };
        ioctl(self.node.as_raw_fd(), TIMELINE_SIGNAL, &mut array)
    }

    /// Whether `point` is signalled: the timeline's last signalled point is `point` or later.
    pub(super) fn reached(&self, point: u64) -> bool {
        let handles = [self.handle];
        let mut points = [0_u64];
        let mut array = TimelineArray {
            handles: handles.as_ptr() as u64,
            points: points.as_mut_ptr() as u64,
            count_handles: 1,
            flags: 0,
        };
        ioctl(self.node.as_raw_fd(), QUERY, &mut array).is_some() && points[0] >= point
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        let mut destroy = Destroy {
            handle: self.handle,
            pad: 0,
        };
        let _ = ioctl(self.node.as_raw_fd(), DESTROY, &mut destroy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ioctls' numbers are those `drm.h` defines: `DRM_IOWR` of their numbers and their
    /// records' sizes.
    #[test]
    fn the_ioctls_are_drm_h_s() {
        assert_eq!(CREATE, 0xC008_64BF);
        assert_eq!(DESTROY, 0xC008_64C0);
        assert_eq!(HANDLE_TO_FD, 0xC018_64C1);
        assert_eq!(QUERY, 0xC018_64CB);
        assert_eq!(TIMELINE_SIGNAL, 0xC018_64CD);
    }
}
