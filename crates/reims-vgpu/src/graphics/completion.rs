//! The stage-3 command-buffer completion: when a command buffer finishes, the
//! host sends the guest an [`RgfxCbComplete`] carrying the GPU times and the
//! outcome. [`cb_complete`] builds it, mapping the host's
//! `MTLCommandBufferError` to our `RGFX_CB_*` status one for one (the IOGPU
//! error boundary the metal2vulkan lane measured): page fault, timeout (a GPU
//! hang), internal (an innocent recovery victim), access revoked (a queue's
//! submissions ignored after its second fault) and invalid resource. Every
//! other code of Metal's `MTLCommandBufferError` (not permitted, out of memory,
//! memoryless, device removed, stack overflow) is reported as a generic
//! internal status with its own code, which the guest's error carries. An error
//! Metal never gives a failed buffer (another domain's, `None`'s code 0, or a
//! code `MTLCommandBufferError` does not name) is Metal's internal error, "an
//! internal error that doesn't fit into the other categories" (Metal's
//! `MTLCommandBuffer.h`), with `MTLCommandBufferErrorInternal`'s code.
//!
//! The host emits [`cb_complete`] from the decoder's completion sink once a
//! submitted command buffer's work lands, [`cb_unlanded`] once a buffer whose
//! video decode's picture did not land completes, [`cb_refused_named`] once a
//! buffer that named an object whose create the host refused completes, and
//! [`cb_failed`] when the host could not carry a command buffer out at all
//! ([`cb_out_of_memory`] where that was for want of memory), so a guest blocked on
//! it unblocks.
//!
//! Each record with an error status is counted as it is made, under a code of its status and
//! code ([`FAILED_CODES`]); every record made is posted to the guest. The count is a diagnostic
//! of what the guest is told, no degradation; each code's first record is logged once a boot, the
//! rest counted (docs/conventions.md).

use reims_vgpu_graphics::wire::{
    RGFX_CB_ACCESS_REVOKED, RGFX_CB_INTERNAL, RGFX_CB_INVALID_RESOURCE, RGFX_CB_OK,
    RGFX_CB_PAGE_FAULT, RGFX_CB_TIMEOUT, RGFX_EVT_CB_COMPLETE, RgfxCbComplete, RgfxMsgHeader,
};
use reims_vgpu_vulkan::core::platform::types::NsErrorText;

/// `MTLCommandBufferErrorInternal`.
const MTL_CB_ERROR_INTERNAL: i64 = 1;
/// `MTLCommandBufferErrorTimeout`.
const MTL_CB_ERROR_TIMEOUT: i64 = 2;
/// `MTLCommandBufferErrorPageFault`.
const MTL_CB_ERROR_PAGE_FAULT: i64 = 3;
/// `MTLCommandBufferErrorAccessRevoked`.
const MTL_CB_ERROR_ACCESS_REVOKED: i64 = 4;
/// `MTLCommandBufferErrorNotPermitted`.
const MTL_CB_ERROR_NOT_PERMITTED: i64 = 7;
/// `MTLCommandBufferErrorOutOfMemory`.
const MTL_CB_ERROR_OUT_OF_MEMORY: i64 = 8;
/// `MTLCommandBufferErrorInvalidResource`.
const MTL_CB_ERROR_INVALID_RESOURCE: i64 = 9;
/// `MTLCommandBufferErrorMemoryless`.
const MTL_CB_ERROR_MEMORYLESS: i64 = 10;
/// `MTLCommandBufferErrorDeviceRemoved`.
const MTL_CB_ERROR_DEVICE_REMOVED: i64 = 11;
/// `MTLCommandBufferErrorStackOverflow`.
const MTL_CB_ERROR_STACK_OVERFLOW: i64 = 12;
/// `MTLCommandBufferErrorDomain`, the domain of every error Metal gives a failed command buffer.
const MTL_CB_ERROR_DOMAIN: &str = "MTLCommandBufferErrorDomain";

/// The counts code of a completion record posted with each error status and code the host gives
/// a failed command buffer, `(status, code, counts code)`; a record of any other pair counts as
/// [`FAILED_OTHER`] ([`failed_code`]). A diagnostic of what the guest is told, no degradation.
pub(crate) const FAILED_CODES: [(u32, i64, &str); 6] = [
    (
        RGFX_CB_INTERNAL,
        MTL_CB_ERROR_INTERNAL,
        "command-buffers-failed-internal",
    ),
    (
        RGFX_CB_TIMEOUT,
        MTL_CB_ERROR_TIMEOUT,
        "command-buffers-failed-timeout",
    ),
    (
        RGFX_CB_PAGE_FAULT,
        MTL_CB_ERROR_PAGE_FAULT,
        "command-buffers-failed-page-fault",
    ),
    (
        RGFX_CB_ACCESS_REVOKED,
        MTL_CB_ERROR_ACCESS_REVOKED,
        "command-buffers-failed-access-revoked",
    ),
    (
        RGFX_CB_INTERNAL,
        MTL_CB_ERROR_OUT_OF_MEMORY,
        "command-buffers-failed-out-of-memory",
    ),
    (
        RGFX_CB_INVALID_RESOURCE,
        MTL_CB_ERROR_INVALID_RESOURCE,
        "command-buffers-failed-invalid-resource",
    ),
];

/// The counts code of a completion record posted with an error status and code that
/// [`FAILED_CODES`] does not name: Metal's not permitted, memoryless, device removed and stack
/// overflow, which the Vulkan platform never gives. A diagnostic of what the guest is told, no
/// degradation.
pub(crate) const FAILED_OTHER: &str = "command-buffers-failed-other";

/// The counts code of a completion record posted with the error `status` and `code`.
fn failed_code(status: u32, code: u32) -> &'static str {
    FAILED_CODES
        .iter()
        .find(|&&(s, c, _)| s == status && c == i64::from(code))
        .map_or(FAILED_OTHER, |&(_, _, name)| name)
}

/// `record`, made to be posted to the guest: one with an error status counted under the code of
/// its status and code ([`failed_code`]), and logged once a boot for each such code, the rest
/// counted (docs/conventions.md).
fn posted(record: RgfxCbComplete) -> RgfxCbComplete {
    if record.status != RGFX_CB_OK {
        let code = failed_code(record.status, record.error_code);
        reims_vgpu_vulkan::answer::count_kind(code);
        log::warn!(
            target: "reims_vgpu::graphics::completion", kind:% = code;
            "a command buffer's completion tells the guest it failed, status {} and code {} \
             ({code}; the rest are counted)",
            record.status,
            record.error_code
        );
    }
    record
}

/// The `RGFX_CB_*` status and the `MTLCommandBufferError` code for a finished command buffer:
/// `None` is success, `Some` the host's command-buffer error. An error of Metal's domain and
/// one of its codes keeps the code, its status that of its boundary case or a generic internal
/// one; any other error is `MTLCommandBufferErrorInternal`, as Metal reports a failure that
/// fits none of its codes.
fn cb_status(error: Option<&NsErrorText>) -> (u32, u32) {
    let Some(e) = error else {
        return (RGFX_CB_OK, 0);
    };
    let status = match e.code {
        _ if e.domain != MTL_CB_ERROR_DOMAIN => None,
        MTL_CB_ERROR_PAGE_FAULT => Some(RGFX_CB_PAGE_FAULT),
        MTL_CB_ERROR_TIMEOUT => Some(RGFX_CB_TIMEOUT),
        MTL_CB_ERROR_INTERNAL => Some(RGFX_CB_INTERNAL),
        MTL_CB_ERROR_ACCESS_REVOKED => Some(RGFX_CB_ACCESS_REVOKED),
        MTL_CB_ERROR_INVALID_RESOURCE => Some(RGFX_CB_INVALID_RESOURCE),
        MTL_CB_ERROR_NOT_PERMITTED
        | MTL_CB_ERROR_OUT_OF_MEMORY
        | MTL_CB_ERROR_MEMORYLESS
        | MTL_CB_ERROR_DEVICE_REMOVED
        | MTL_CB_ERROR_STACK_OVERFLOW => Some(RGFX_CB_INTERNAL),
        _ => None,
    };
    match status {
        // Each of Metal's codes fits in a u32.
        Some(status) => (status, e.code as u32),
        None => {
            log::debug!(
                target: "reims_vgpu::graphics",
                "a command buffer failed with {} code {}, which Metal never gives one: it fails \
                 as Metal's internal error",
                e.domain,
                e.code
            );
            (RGFX_CB_INTERNAL, MTL_CB_ERROR_INTERNAL as u32)
        }
    }
}

/// The completion message for the command buffer `cb_obj_id` finished at
/// submission `seqno`, with the GPU start and end times (the caller passes a 0
/// start for a recovery victim, which has none) and the outcome `error` (`None`
/// is success).
pub fn cb_complete(
    cb_obj_id: u64,
    seqno: u64,
    gpu_start_ns: u64,
    gpu_end_ns: u64,
    error: Option<&NsErrorText>,
) -> RgfxCbComplete {
    let (status, error_code) = cb_status(error);
    posted(RgfxCbComplete {
        header: RgfxMsgHeader {
            r#type: RGFX_EVT_CB_COMPLETE,
            size: size_of::<RgfxCbComplete>() as u32,
            seqno,
        },
        cb_obj_id,
        gpu_start_ns,
        gpu_end_ns,
        status,
        error_code,
    })
}

/// The completion record for the command buffer `cb_obj_id`, finished at submission `seqno` with
/// the GPU times `gpu_start_ns` and `gpu_end_ns`, one of whose video decodes' pictures did not land
/// (its planes refused, or a decode the hardware failed once it ran): Metal's internal error,
/// with its code, as Metal reports a failure that fits none of its codes. The guest's video
/// driver reads the failed buffer as a decode that failed on the host, and fails the schedule of
/// an HEVC picture, which waits for it (docs/graphics-kext/design.md, "A decode the driver cannot
/// complete is a decode error").
pub fn cb_unlanded(
    cb_obj_id: u64,
    seqno: u64,
    gpu_start_ns: u64,
    gpu_end_ns: u64,
) -> RgfxCbComplete {
    RgfxCbComplete {
        gpu_start_ns,
        gpu_end_ns,
        ..cb_failed(cb_obj_id, seqno)
    }
}

/// The completion record for the command buffer `cb_obj_id`, finished at submission `seqno` with
/// the GPU times `gpu_start_ns` and `gpu_end_ns`, that named an object whose posted create the
/// host refused (`decode::refused`): its work was carried out, what named the object dropped, and
/// it fails as Metal fails a buffer whose resources it could not make resident, with
/// `MTLCommandBufferErrorOutOfMemory` where `memory` was the cause of an object's refusal, else
/// with `MTLCommandBufferErrorInvalidResource`, each mapped as [`cb_complete`] maps it.
pub fn cb_refused_named(
    cb_obj_id: u64,
    seqno: u64,
    gpu_start_ns: u64,
    gpu_end_ns: u64,
    memory: bool,
) -> RgfxCbComplete {
    let error = NsErrorText {
        domain: String::from(MTL_CB_ERROR_DOMAIN),
        code: match memory {
            true => MTL_CB_ERROR_OUT_OF_MEMORY,
            false => MTL_CB_ERROR_INVALID_RESOURCE,
        },
        description: String::new(),
    };
    cb_complete(cb_obj_id, seqno, gpu_start_ns, gpu_end_ns, Some(&error))
}

/// The completion record for a command buffer the host could not carry out: a malformed op
/// stream, a reference the host does not hold, or an exec fault before the buffer was committed.
/// No GPU ran it and no completion handler will fire for it, so the host posts this itself — an
/// internal error with no GPU times — and the guest blocked on the buffer unblocks. Its code is
/// `MTLCommandBufferErrorInternal`'s, as [`cb_complete`]'s is for that status: the guest's buffer
/// carries the code as its error's, and a failed buffer whose error is
/// `MTLCommandBufferErrorNone` (0) is one Metal never gives.
pub fn cb_failed(cb_obj_id: u64, seqno: u64) -> RgfxCbComplete {
    posted(RgfxCbComplete {
        header: RgfxMsgHeader {
            r#type: RGFX_EVT_CB_COMPLETE,
            size: size_of::<RgfxCbComplete>() as u32,
            seqno,
        },
        cb_obj_id,
        gpu_start_ns: 0,
        gpu_end_ns: 0,
        status: RGFX_CB_INTERNAL,
        error_code: MTL_CB_ERROR_INTERNAL as u32,
    })
}

/// [`cb_failed`]'s record where the platform had no memory to carry the command buffer out, as at a
/// commit it refuses for that: Metal ends a buffer it has no memory for with
/// `MTLCommandBufferErrorOutOfMemory`, mapped as [`cb_complete`] maps it.
pub fn cb_out_of_memory(cb_obj_id: u64, seqno: u64) -> RgfxCbComplete {
    cb_refused_named(cb_obj_id, seqno, 0, 0, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cb_error(code: i64) -> NsErrorText {
        NsErrorText {
            domain: String::from("MTLCommandBufferErrorDomain"),
            code,
            description: String::new(),
        }
    }

    /// A clean finish is OK with no error code; the header carries the type, the
    /// size and the submission seqno, and the GPU times pass through.
    #[test]
    fn a_clean_finish_is_ok() {
        let m = cb_complete(7, 42, 1_000, 2_000, None);
        assert_eq!(m.header.r#type, RGFX_EVT_CB_COMPLETE);
        assert_eq!(m.header.size as usize, size_of::<RgfxCbComplete>());
        assert_eq!(m.header.seqno, 42);
        assert_eq!(m.cb_obj_id, 7);
        assert_eq!((m.gpu_start_ns, m.gpu_end_ns), (1_000, 2_000));
        assert_eq!(m.status, RGFX_CB_OK);
        assert_eq!(m.error_code, 0);
    }

    /// A command buffer that ends with an error keeps the GPU times its caller hands in, as a
    /// clean finish does: every error, Metal's codes and those Metal never gives a failed buffer
    /// alike. Metal answers a buffer its GPU ran and then failed with real times that span the run
    /// (potluck jobs m3-max-97117 and m3-max-97118, docs/graphics-kext/dgpu-oracle.md, Q54); the
    /// platform gives none where the GPU ran nothing, and the record then carries 0 for each.
    #[test]
    fn a_failed_buffer_keeps_the_gpu_times_its_caller_hands_in() {
        let other = NsErrorText {
            domain: String::from("NSPOSIXErrorDomain"),
            code: 3,
            description: String::new(),
        };
        let errors = (0..=13).map(cb_error).chain([cb_error(-1), other]);
        for e in errors {
            let m = cb_complete(7, 42, 1_000, 2_000, Some(&e));
            assert_ne!(m.status, RGFX_CB_OK, "{e:?}");
            assert_eq!((m.gpu_start_ns, m.gpu_end_ns), (1_000, 2_000), "{e:?}");
        }
    }

    /// Each measured boundary error maps to its own status, keeping the raw code.
    #[test]
    fn the_boundary_errors_map_one_for_one() {
        for (code, status) in [
            (MTL_CB_ERROR_PAGE_FAULT, RGFX_CB_PAGE_FAULT),
            (MTL_CB_ERROR_TIMEOUT, RGFX_CB_TIMEOUT),
            (MTL_CB_ERROR_INTERNAL, RGFX_CB_INTERNAL),
            (MTL_CB_ERROR_ACCESS_REVOKED, RGFX_CB_ACCESS_REVOKED),
            (MTL_CB_ERROR_INVALID_RESOURCE, RGFX_CB_INVALID_RESOURCE),
        ] {
            let m = cb_complete(1, 1, 0, 0, Some(&cb_error(code)));
            assert_eq!(m.status, status);
            assert_eq!(m.error_code, code as u32);
        }
    }

    /// A command buffer that named an object whose create the host refused fails with Metal's
    /// out-of-memory error, under the internal status, where memory was the cause, else with
    /// its invalid-resource error, under its own status, its GPU times kept.
    #[test]
    fn a_buffer_that_named_a_refused_object_fails_with_its_cause() {
        let memory = cb_refused_named(7, 42, 1_000, 2_000, true);
        assert_eq!((memory.status, memory.error_code), (RGFX_CB_INTERNAL, 8));
        let other = cb_refused_named(7, 42, 1_000, 2_000, false);
        assert_eq!(
            (other.status, other.error_code),
            (RGFX_CB_INVALID_RESOURCE, 9)
        );
        for m in [memory, other] {
            assert_eq!((m.cb_obj_id, m.header.seqno), (7, 42));
            assert_eq!((m.gpu_start_ns, m.gpu_end_ns), (1_000, 2_000));
        }
    }

    /// A command buffer the host could not carry out fails as an internal error, with
    /// `MTLCommandBufferErrorInternal`'s code and no GPU times, never with code 0.
    #[test]
    fn a_buffer_the_host_could_not_carry_out_is_an_internal_error() {
        let m = cb_failed(7, 42);
        assert_eq!(m.header.r#type, RGFX_EVT_CB_COMPLETE);
        assert_eq!(m.header.size as usize, size_of::<RgfxCbComplete>());
        assert_eq!(m.header.seqno, 42);
        assert_eq!(m.cb_obj_id, 7);
        assert_eq!((m.gpu_start_ns, m.gpu_end_ns), (0, 0));
        assert_eq!(m.status, RGFX_CB_INTERNAL);
        assert_eq!(m.error_code, MTL_CB_ERROR_INTERNAL as u32);
        let internal = cb_complete(7, 42, 0, 0, Some(&cb_error(MTL_CB_ERROR_INTERNAL)));
        assert_eq!(
            (m.status, m.error_code),
            (internal.status, internal.error_code)
        );
    }

    /// Metal's codes outside the boundary cases (not permitted, out of memory, memoryless, device
    /// removed, stack overflow) are a generic internal status, and keep their own code, which the
    /// guest's error carries.
    #[test]
    fn metal_s_other_codes_are_internal_with_their_own_code() {
        for code in [
            MTL_CB_ERROR_NOT_PERMITTED,
            MTL_CB_ERROR_OUT_OF_MEMORY,
            MTL_CB_ERROR_MEMORYLESS,
            MTL_CB_ERROR_DEVICE_REMOVED,
            MTL_CB_ERROR_STACK_OVERFLOW,
        ] {
            let m = cb_complete(1, 1, 0, 0, Some(&cb_error(code)));
            assert_eq!((m.status, m.error_code), (RGFX_CB_INTERNAL, code as u32));
        }
    }

    /// An error Metal never gives a failed command buffer is Metal's internal error, with
    /// `MTLCommandBufferErrorInternal`'s code: another domain's (whatever its code, one of
    /// Metal's among them), `MTLCommandBufferErrorNone`'s 0, and codes `MTLCommandBufferError`
    /// does not name, negative or past `u32` among them.
    #[test]
    fn an_error_metal_never_gives_is_metal_s_internal_error() {
        let other = |domain: &str, code| NsErrorText {
            domain: domain.to_owned(),
            code,
            description: String::new(),
        };
        let internal = (RGFX_CB_INTERNAL, MTL_CB_ERROR_INTERNAL as u32);
        for e in [
            other("NSPOSIXErrorDomain", 3),
            other("IOGPUCommandQueueErrorDomain", 9),
            other("", 2),
            cb_error(0),
            cb_error(5),
            cb_error(6),
            cb_error(13),
            cb_error(-1),
            cb_error(1 << 40),
        ] {
            let m = cb_complete(1, 1, 0, 0, Some(&e));
            assert_eq!((m.status, m.error_code), internal, "{e:?}");
        }
    }

    /// The codes a failed record is counted under: [`FAILED_CODES`]', then [`FAILED_OTHER`].
    fn failed_names() -> Vec<&'static str> {
        FAILED_CODES
            .iter()
            .map(|&(_, _, name)| name)
            .chain([FAILED_OTHER])
            .collect()
    }

    /// The record `made` made, and what making it counted under each of [`failed_names`].
    fn counting(made: impl FnOnce() -> RgfxCbComplete) -> (RgfxCbComplete, Vec<u64>) {
        let counts = || {
            failed_names()
                .into_iter()
                .map(crate::platform::counted)
                .collect::<Vec<_>>()
        };
        let before = counts();
        let record = made();
        let after = counts();
        let counted = after.iter().zip(&before).map(|(a, b)| a - b).collect();
        (record, counted)
    }

    /// One count under `name` and none under the rest, as [`counting`] reads them.
    fn one_of(name: &str) -> Vec<u64> {
        assert!(failed_names().contains(&name), "{name}");
        failed_names()
            .into_iter()
            .map(|n| u64::from(n == name))
            .collect()
    }

    /// A record with an error status is counted once as it is made, under the code of its status
    /// and code: each pair the host gives a failed buffer its own, any other pair
    /// `command-buffers-failed-other`; a record of a buffer that completed is counted under none
    /// (docs/conventions.md). Each builder counts its record once, the unlanded decode's made
    /// from the host's own failure's and the refused object's from a platform error's.
    #[test]
    fn a_failed_record_is_counted_once_by_its_status_and_code() {
        let (m, counted) = counting(|| cb_complete(1, 1, 10, 20, None));
        assert_eq!((m.status, counted), (RGFX_CB_OK, vec![0; 7]));
        for (code, status, kind) in [
            (1, RGFX_CB_INTERNAL, "internal"),
            (2, RGFX_CB_TIMEOUT, "timeout"),
            (3, RGFX_CB_PAGE_FAULT, "page-fault"),
            (4, RGFX_CB_ACCESS_REVOKED, "access-revoked"),
            (7, RGFX_CB_INTERNAL, "other"),
            (8, RGFX_CB_INTERNAL, "out-of-memory"),
            (9, RGFX_CB_INVALID_RESOURCE, "invalid-resource"),
            (10, RGFX_CB_INTERNAL, "other"),
            (11, RGFX_CB_INTERNAL, "other"),
            (12, RGFX_CB_INTERNAL, "other"),
            // An error Metal never gives a failed buffer is its internal error.
            (5, RGFX_CB_INTERNAL, "internal"),
        ] {
            let (m, counted) = counting(|| cb_complete(1, 1, 10, 20, Some(&cb_error(code))));
            let name = format!("command-buffers-failed-{kind}");
            assert_eq!(m.status, status, "{code}");
            assert_eq!(counted, one_of(&name), "{code}");
        }
        // The host's own failure, and a decode whose picture did not land.
        let internal = one_of("command-buffers-failed-internal");
        assert_eq!(counting(|| cb_failed(1, 1)).1, internal);
        assert_eq!(counting(|| cb_unlanded(1, 1, 10, 20)).1, internal);
        assert_eq!(
            counting(|| cb_refused_named(1, 1, 10, 20, true)).1,
            one_of("command-buffers-failed-out-of-memory"),
            "a refused object named, refused for memory"
        );
        assert_eq!(
            counting(|| cb_refused_named(1, 1, 10, 20, false)).1,
            one_of("command-buffers-failed-invalid-resource"),
            "a refused object named, refused for another cause"
        );
    }

    /// Each code's first failed record is logged at WARN once a boot, naming its code, and the
    /// rest at debug: two records of one code and one of another make two lines; a record of a
    /// buffer that completed makes none.
    #[test]
    fn a_failed_record_is_logged_once_for_each_code() {
        use reims_vgpu_vulkan::core::logging;
        use reims_vgpu_vulkan::core::sync::Mutex;
        use std::sync::Arc;

        let lines = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&lines);
        assert!(logging::set_hook(
            log::LevelFilter::Warn,
            Box::new(move |_, _, message| seen.lock().push(message.to_owned())),
        ));
        cb_failed(1, 1);
        cb_complete(2, 2, 0, 0, Some(&cb_error(MTL_CB_ERROR_INTERNAL)));
        cb_complete(3, 3, 0, 0, Some(&cb_error(MTL_CB_ERROR_TIMEOUT)));
        cb_complete(4, 4, 0, 0, None);
        logging::clear_hook();
        let lines = lines.lock().clone();
        let said: Vec<_> = (lines.iter())
            .filter(|line| line.contains("tells the guest it failed"))
            .collect();
        assert_eq!(said.len(), 2, "{lines:?}");
        let internal = "(command-buffers-failed-internal;";
        let timeout = "(command-buffers-failed-timeout;";
        assert!(said[0].contains(internal), "{said:?}");
        assert!(said[1].contains(timeout), "{said:?}");
    }
}
