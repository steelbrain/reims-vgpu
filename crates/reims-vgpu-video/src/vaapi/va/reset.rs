//! A reset of the display's GPU, after which nothing more is submitted on the display.
//!
//! amdgpu resets a ring, or the whole GPU, whose job does not end within 2 s. From then on it
//! refuses each job the lost job's kernel context submits on that ring (`-ETIME`,
//! `drm_sched_entity_error` in `amdgpu_ctx_get_entity`), and Mesa up to 26.3 ends the process at
//! the first one refused: its VA-API front end makes no context robust, and
//! `amdgpu_ctx_set_sw_reset_status` calls `abort` for one that is not (**read** in Mesa 26.3.2 and
//! Linux 7.3.8). A display's decoders, encoders and video processing share one such context, and
//! the end of a decoder's or an encoder's context submits too (`radeon_enc_destroy`'s close of its
//! session). **Seen** once: a VM ended so, as an encoder whose first picture hung was let go
//! (docs/video/bugs.md, U27).
//!
//! VA-API tells none of it in time, so the kernel is asked ([`Resets::is_cut`]): a kernel context
//! of ours, made as the display opens and used for nothing else, is marked once any ring of the
//! card was reset since (`AMDGPU_CTX_QUERY2_FLAGS_RESET`: `amdgpu_ctx_query2` compares the card's
//! count of resets). Every call of the display's but the questions whether work is done, which
//! submit nothing, asks first (`Display::call`'s kin). From the first yes the display is cut off:
//! - a call fails as [`Error::Lost`](super::display::Error::Lost), and a guest's new session is
//!   refused as on a host without the codec, so its frameworks take their own software;
//! - a destroy is not made. What it would have ended stays until the process ends: the sessions
//!   that lived at the reset, once.
//!
//! A reset another process's work caused cuts the display off too, and so does a shader the kernel
//! stopped without one (`amdgpu_ring_soft_recovery`, which counts as a reset), as the kernel's
//! answer does not say whose it was. A display opened afterwards has a kernel context of its own,
//! which is not refused (**read**, `si_create_context`), but no session moves to one.
//!
//! No other kernel driver is asked. Mesa from 27 on makes its context robust and says itself what
//! it lost (`super::losses`), so it is not cut off.

use std::fs::File;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the card was reset since the display opened: the kernel's answer, or a test's.
type Asked = Box<dyn Fn() -> bool + Send + Sync>;

/// The resets of a display's GPU (module docs).
pub(super) struct Resets {
    /// None where nothing is to be asked.
    asked: Option<Asked>,
    cut: AtomicBool,
    path: String,
    /// Set by a test, the kernel's answer is yes.
    #[cfg(test)]
    pretended: AtomicBool,
}

impl Resets {
    /// Those of the GPU of `node`, a render node at `path` whose VA driver calls itself `vendor`.
    pub(super) fn of(node: Option<&File>, path: &str, vendor: &str) -> Self {
        let asked = node
            .filter(|_| ends_the_process(vendor))
            .and_then(amdgpu::asked);
        Self::asking(asked, path)
    }

    /// Those `asked` answers for.
    pub(super) fn asking(asked: Option<Asked>, path: &str) -> Self {
        Self {
            asked,
            cut: AtomicBool::new(false),
            #[cfg(test)]
            pretended: AtomicBool::new(false),
            path: path.to_owned(),
        }
    }

    /// Whether nothing is submitted on the display any more (module docs).
    pub(super) fn is_cut(&self) -> bool {
        if self.cut.load(Ordering::Acquire) {
            return true;
        }
        if !self.was_reset() {
            return false;
        }
        if !self.cut.swap(true, Ordering::AcqRel) {
            log::warn!(
                kind:% = "va-display-cut-off";
                "hardware video: the kernel reset the GPU of {}, after which its video driver \
                 would end the VM at its next work: hardware video is off until the VM starts \
                 again, and the guest's own software takes over where it can",
                self.path
            );
        }
        true
    }
}

impl Resets {
    /// The kernel's answer now.
    fn was_reset(&self) -> bool {
        #[cfg(test)]
        if self.pretended.load(Ordering::SeqCst) {
            return true;
        }
        self.asked.as_ref().is_some_and(|asked| asked())
    }

    /// Has the answer be yes from now on.
    #[cfg(all(test, unix))]
    pub(super) fn pretend(&self) {
        self.pretended.store(true, Ordering::SeqCst);
    }
}

/// Whether the VA driver `vendor` ends the process at work the kernel refuses after a reset: Mesa
/// before 27 (module docs).
fn ends_the_process(vendor: &str) -> bool {
    let major = vendor
        .strip_prefix("Mesa Gallium driver ")
        .and_then(|rest| rest.split('.').next())
        .and_then(|major| major.parse::<u32>().ok());
    major.is_some_and(|major| major < 27)
}

/// The question put to amdgpu (`include/uapi/drm/amdgpu_drm.h`).
#[cfg(target_os = "linux")]
mod amdgpu {
    use std::ffi::{c_int, c_ulong};
    use std::fs::File;
    use std::os::fd::{AsRawFd as _, OwnedFd};

    use super::Asked;

    unsafe extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }

    /// `DRM_IOCTL_AMDGPU_CTX`: `DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDGPU_CTX, union drm_amdgpu_ctx)`.
    const CTX: c_ulong = 0xc010_6442;
    /// `AMDGPU_CTX_OP_ALLOC_CTX` and `AMDGPU_CTX_OP_QUERY_STATE2`.
    const ALLOC: u32 = 1;
    const QUERY_STATE2: u32 = 4;
    /// `AMDGPU_CTX_QUERY2_FLAGS_RESET`, in the low half of the answer's flags.
    const RESET: u32 = 1;

    /// `union drm_amdgpu_ctx`, as its `in`: `op`, `flags`, `ctx_id`, `priority`. As its `out`, the
    /// first word is a new context's ID, or the low half of a state's flags.
    #[repr(C, align(8))]
    struct Ctx([u32; 4]);

    /// `ctx` put to the kernel on `node`: whether it took it.
    fn put(node: &OwnedFd, ctx: &mut Ctx) -> bool {
        // SAFETY: the request's own union, 16 bytes read and written during the call, on an open
        // render node of amdgpu's.
        unsafe { ioctl(node.as_raw_fd(), CTX, std::ptr::from_mut(ctx)) == 0 }
    }

    /// The question on `node`, with a context of its own; none where the node is not amdgpu's, or
    /// it makes none.
    pub(super) fn asked(node: &File) -> Option<Asked> {
        if super::super::display::kernel_driver(node)? != "amdgpu" {
            return None;
        }
        let node = OwnedFd::from(node.try_clone().ok()?);
        let mut made = Ctx([ALLOC, 0, 0, 0]);
        // Never freed by hand: the kernel ends it with the node's last descriptor.
        let id = put(&node, &mut made).then_some(made.0[0])?;
        Some(Box::new(move || {
            let mut state = Ctx([QUERY_STATE2, 0, id, 0]);
            put(&node, &mut state) && state.0[0] & RESET != 0
        }))
    }
}

/// As above: no other system has the driver.
#[cfg(not(target_os = "linux"))]
mod amdgpu {
    pub(super) fn asked(_node: &std::fs::File) -> Option<super::Asked> {
        None
    }
}

#[cfg(test)]
pub(super) mod tests;
