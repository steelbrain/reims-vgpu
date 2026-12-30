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
//! submit nothing, asks first (`Display::call`'s kin), once nothing is left between it and the
//! driver: a call may have waited for its turn behind the very one that met the reset. The kernel
//! ends a lost job just before it counts the reset, so a wait for the GPU that lasted as long as
//! one a reset ends gives it the time to ([`Resets::settle`]).
//!
//! **What stays**: a call of Mesa's own that waits for the GPU and then submits. A decoder's first
//! `vaEndPicture` is one (**read** in Mesa 26.3.2, `si_video_dec.c`): it submits the job that
//! begins the decoder (`si_dec_init_decoder`), waits for it with no bound as it maps the same
//! buffer again (`decode_cmd_build`), and submits the picture. Where the first of the two is lost,
//! to its own hang or to that of a job of the display's before it on the ring, the second ends the
//! process, and no code of ours runs between. So does, a few microseconds wide, any call the reset
//! falls into. An encoder's first picture submits twice too, but waits for nothing between.
//!
//! From the first yes the display is cut off:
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
use std::time::Duration;

use crate::core::runtime::{MonoTime, Runtime};

/// Ours: how long after a lost job's end the kernel has counted the reset, a few of its statements
/// on (`amdgpu_job_timedout`, **read** in Linux 7.3.8).
pub(super) const COUNTED: Duration = Duration::from_millis(5);

/// Ours: the shortest wait taken for one that a reset may have ended, which the kernel begins 2 s
/// after the lost job. The rest is for a wait begun late; one of the GPU's own work seldom lasts
/// as long, and then takes 2 % more.
const MAY_BE_HUNG: Duration = Duration::from_millis(250);

/// Whether the card was reset since the question was made: the kernel's answer, or a test's.
pub(super) type Asked = Box<dyn Fn() -> bool + Send + Sync>;

/// The question of the GPU of `node`, a render node: none where nothing is to be asked. Made
/// before the VA driver makes its contexts, it tells of every reset they live through.
pub(super) fn asked(node: Option<&File>) -> Option<Asked> {
    node.and_then(amdgpu::asked)
}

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
    /// Those `asked` ([`asked`]) answers for, of the GPU of the render node at `path`, whose VA
    /// driver calls itself `vendor`.
    pub(super) fn of(asked: Option<Asked>, path: &str, vendor: &str) -> Self {
        Self::asking(asked.filter(|_| ends_the_process(vendor)), path)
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

    /// Returns once a reset that ended a wait for the GPU begun at `from` is counted: at once,
    /// but for a wait of [`MAY_BE_HUNG`] or more.
    pub(super) fn settle(&self, runtime: &dyn Runtime, from: MonoTime) {
        if self.asked.is_some() && runtime.elapsed_since(from) >= MAY_BE_HUNG {
            runtime.sleep_until(runtime.deadline_in(COUNTED));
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
