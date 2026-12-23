//! The records that answer ring 0's creates and queries on the control completion ring
//! ([`Answer`]): each of a type of its own, with a status after its header.

use reims_vgpu_graphics::wire::{
    RGFX_EVT_COMPLETE, RGFX_EVT_FUNCTION_POINTER_STATE, RGFX_EVT_ICB_STATE,
    RGFX_EVT_RATE_MAP_ANSWER, RGFX_EVT_RATE_MAP_STATE, RGFX_EVT_SAMPLER_STATE,
    RGFX_EVT_SHARED_TEXTURE, RGFX_STATUS_INVALID_ARGUMENT, RGFX_STATUS_OK, RGFX_STATUS_REFUSED,
    RgfxComplete, RgfxFunctionPointerState, RgfxIcbState, RgfxMsgHeader, RgfxRateMapAnswer,
    RgfxRateMapState, RgfxSamplerState, RgfxSharedTexture,
};
use reims_vgpu_vulkan::core::raise::RaiseResult;
use zerocopy::{FromZeros, Immutable, IntoBytes};

use super::{DecodeError, Stop, read, told_apart};

/// A record that answers a message.
pub(crate) trait Answer: FromZeros + IntoBytes + Immutable {
    /// The answer to the message at `seqno`, of `status`, its other fields 0.
    fn of(seqno: u64, status: u32) -> Self;

    fn status(&self) -> u32;
}

macro_rules! answers {
    ($($record:ident: $event:ident,)*) => {$(
        impl Answer for $record {
            fn of(seqno: u64, status: u32) -> Self {
                $record {
                    header: RgfxMsgHeader::of($event, size_of::<$record>(), seqno),
                    status,
                    ..FromZeros::new_zeroed()
                }
            }

            fn status(&self) -> u32 {
                self.status
            }
        }
    )*};
}

answers! {
    RgfxComplete: RGFX_EVT_COMPLETE,
    RgfxFunctionPointerState: RGFX_EVT_FUNCTION_POINTER_STATE,
    RgfxIcbState: RGFX_EVT_ICB_STATE,
    RgfxRateMapAnswer: RGFX_EVT_RATE_MAP_ANSWER,
    RgfxRateMapState: RGFX_EVT_RATE_MAP_STATE,
    RgfxSamplerState: RGFX_EVT_SAMPLER_STATE,
    RgfxSharedTexture: RGFX_EVT_SHARED_TEXTURE,
}

/// The answer to `message` that `ask` makes of one of [`RGFX_STATUS_OK`], or one of the status it
/// refuses with; `None` for a message too short to carry its seqno, which no one can be answered
/// by.
pub(super) fn answered<A: Answer>(
    message: &[u8],
    ask: impl FnOnce(A) -> Result<A, Stop<u32>>,
) -> RaiseResult<Option<A>> {
    let Some(header) = read::<RgfxMsgHeader>(message) else {
        return Ok(None);
    };
    let of = |status| A::of(header.seqno, status);
    let answer = told_apart(ask(of(RGFX_STATUS_OK)))?;
    Ok(Some(answer.unwrap_or_else(of)))
}

/// The status that answers a create not carried out for `error`.
pub(super) fn create_refused(error: DecodeError) -> u32 {
    match error {
        DecodeError::Malformed => RGFX_STATUS_INVALID_ARGUMENT,
        _ => RGFX_STATUS_REFUSED,
    }
}
