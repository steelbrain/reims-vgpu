//! Which of the guest's creators made a texture over a buffer, where the guest took
//! `TEXTURE_CREATOR` (`FEATURES_EXT` bit 7, docs/graphics-kext/design.md, "Negotiated
//! features"). A `TEXTURE_FROM_BUFFER` then carries an [`RgfxTextureFromBufferCreator`], and a
//! `TEXTURE_DID_MODIFY_DATA` an [`RgfxTextureDidModifyDataCause`], each read by the message's size
//! ([`tiled`], [`check_cause`]). The record's creator picks the platform's form a texture is made
//! by: a tiled texture, of any level count, the tiled form, a copy of the buffer's rows taken at
//! its first use and again after each `TEXTURE_DID_MODIFY_DATA`, as the x86 Macs make it; any
//! other the public form. With no record, a texture of more than one level is tiled, which the
//! tiled creator alone makes, and one of one level public. The rest of each record, the storage
//! mode the descriptor asked, a heap's buffer and the cause, changes nothing of how a message is
//! carried out: it is checked, so a value the host does not know is refused.

use reims_vgpu_graphics::wire::{
    RGFX_TEXTURE_CREATOR_IN_HEAP, RGFX_TEXTURE_CREATOR_PUBLIC, RGFX_TEXTURE_CREATOR_SURFACE,
    RGFX_TEXTURE_CREATOR_TILED, RGFX_TEXTURE_DID_MODIFY_DATA_CAUSE_OFFSET,
    RGFX_TEXTURE_FROM_BUFFER_CREATOR_OFFSET, RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA,
    RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION, RgfxMsgHeader, RgfxTextureDidModifyDataCause,
    RgfxTextureFromBufferCreator,
};
use zerocopy::FromBytes;

use super::DecodeError;

/// The greatest storage mode a descriptor asks: `MTLStorageModeMemoryless`.
const MOST_STORAGE_MODE: u16 = 3;

/// Whether `creator` is one the wire names: the buffer's public
/// `newTextureWithDescriptor:offset:bytesPerRow:`; a tiled texture, the buffer's
/// `newTiledTextureWithDescriptor:offset:bytesPerRow:` (SPI) or the device's
/// `newTiledTextureWithBytesNoCopy:` forms (SPI); or the texture of a display's scanout over its
/// framebuffer (`newTextureWithSurface:buffer:`, SPI).
fn is_creator(creator: u32) -> bool {
    matches!(
        creator,
        RGFX_TEXTURE_CREATOR_PUBLIC | RGFX_TEXTURE_CREATOR_TILED | RGFX_TEXTURE_CREATOR_SURFACE
    )
}

/// Whether the platform's tiled form makes the texture of a `TEXTURE_FROM_BUFFER` of `levels`
/// levels whose own struct is `header`'s, by the record the message's size gives it: one of the
/// tiled creator, and, of a message of the struct alone (a guest that did not take
/// `TEXTURE_CREATOR`), one of more than one level. A size past the struct by less than the
/// record, a creator, storage mode or flag the host does not know, and a public or surface texture
/// of more than one level, which neither creator makes, are malformed.
pub(super) fn tiled(
    header: &RgfxMsgHeader,
    message: &[u8],
    levels: u32,
) -> Result<bool, DecodeError> {
    let Some(record) = tail::<RgfxTextureFromBufferCreator>(
        header,
        message,
        RGFX_TEXTURE_FROM_BUFFER_CREATOR_OFFSET,
    )?
    else {
        return Ok(levels > 1);
    };
    let tiled = record.creator == RGFX_TEXTURE_CREATOR_TILED;
    if !is_creator(record.creator)
        || record.descriptor_storage_mode > MOST_STORAGE_MODE
        || record.flags & !RGFX_TEXTURE_CREATOR_IN_HEAP != 0
        || (levels > 1 && !tiled)
    {
        return Err(DecodeError::Malformed);
    }
    Ok(tiled)
}

/// Checks the record of a `TEXTURE_DID_MODIFY_DATA` whose own struct is `header`'s, by the
/// message's size: a message of the struct alone (a guest that did not take `TEXTURE_CREATOR`)
/// carries none; a size past the struct by less than the record, and a cause or creator the host
/// does not know, are malformed.
pub(super) fn check_cause(header: &RgfxMsgHeader, message: &[u8]) -> Result<(), DecodeError> {
    let Some(record) = tail::<RgfxTextureDidModifyDataCause>(
        header,
        message,
        RGFX_TEXTURE_DID_MODIFY_DATA_CAUSE_OFFSET,
    )?
    else {
        return Ok(());
    };
    let cause = matches!(
        record.cause,
        RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA | RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION
    );
    if !cause || !is_creator(record.creator) {
        return Err(DecodeError::Malformed);
    }
    Ok(())
}

/// The `T` that follows a message's own struct at byte `start` of `message`, by the size its
/// `header` gives: none where the size ends at `start` or before; a size past it by less than a
/// `T`, or a message shorter than its size says, is malformed.
fn tail<T: FromBytes>(
    header: &RgfxMsgHeader,
    message: &[u8],
    start: u32,
) -> Result<Option<T>, DecodeError> {
    let (start, size) = (start as usize, header.size as usize);
    let end = start + size_of::<T>();
    if size <= start {
        return Ok(None);
    }
    if size < end {
        return Err(DecodeError::Malformed);
    }
    message
        .get(start..end)
        .and_then(|bytes| T::read_from_bytes(bytes).ok())
        .map(Some)
        .ok_or(DecodeError::Malformed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use reims_vgpu_graphics::wire::{
        RGFX_CMD_TEXTURE_DID_MODIFY_DATA, RGFX_CMD_TEXTURE_FROM_BUFFER, RgfxTextureDidModifyData,
        RgfxTextureFromBuffer,
    };
    use zerocopy::IntoBytes;

    /// A `TEXTURE_FROM_BUFFER` of `size` bytes, its struct's then `record`'s bytes as far as the
    /// size reaches.
    fn from_buffer(size: usize, record: RgfxTextureFromBufferCreator) -> (RgfxMsgHeader, Vec<u8>) {
        let header = RgfxMsgHeader {
            r#type: RGFX_CMD_TEXTURE_FROM_BUFFER,
            size: size as u32,
            seqno: 0,
        };
        let mut message = RgfxTextureFromBuffer {
            header,
            ..RgfxTextureFromBuffer::default()
        }
        .as_bytes()
        .to_vec();
        message.extend_from_slice(record.as_bytes());
        message.truncate(size);
        (header, message)
    }

    /// A record of `creator`, `asked` and `flags`.
    fn record(creator: u32, asked: u16, flags: u16) -> RgfxTextureFromBufferCreator {
        RgfxTextureFromBufferCreator {
            creator,
            descriptor_storage_mode: asked,
            flags,
        }
    }

    /// A `TEXTURE_FROM_BUFFER` of its struct alone is tiled where it has more than one level; one
    /// of the struct and the record where the record names the tiled creator; one past the struct
    /// by less than the record (105 to 111 bytes) is malformed.
    #[test]
    fn a_texture_s_creator_is_read_by_the_message_s_size() {
        let named = record(RGFX_TEXTURE_CREATOR_TILED, 1, RGFX_TEXTURE_CREATOR_IN_HEAP);
        let (header, message) = from_buffer(104, named);
        assert_eq!(tiled(&header, &message, 1), Ok(false));
        assert_eq!(tiled(&header, &message, 2), Ok(true));
        let (header, message) = from_buffer(112, named);
        assert_eq!(tiled(&header, &message, 1), Ok(true));
        assert_eq!(tiled(&header, &message, 7), Ok(true));
        for size in 105..112 {
            let (header, message) = from_buffer(size, named);
            assert_eq!(
                tiled(&header, &message, 1),
                Err(DecodeError::Malformed),
                "{size} bytes"
            );
        }
        // A size the message's bytes do not reach.
        let (mut header, message) = from_buffer(104, named);
        header.size = 112;
        assert_eq!(tiled(&header, &message, 1), Err(DecodeError::Malformed));
    }

    /// Each creator the wire names is read, with each storage mode; any other creator, storage
    /// mode or flag, and a public or surface texture of more than one level, which neither
    /// creator makes, are malformed.
    #[test]
    fn a_creator_record_the_host_does_not_know_is_malformed() {
        let read = |r: RgfxTextureFromBufferCreator, levels: u32| {
            let (header, message) = from_buffer(112, r);
            tiled(&header, &message, levels)
        };
        for (creator, want) in [
            (RGFX_TEXTURE_CREATOR_PUBLIC, false),
            (RGFX_TEXTURE_CREATOR_TILED, true),
            (RGFX_TEXTURE_CREATOR_SURFACE, false),
        ] {
            for mode in 0..=3 {
                assert_eq!(read(record(creator, mode, 0), 1), Ok(want));
            }
        }
        for bad in [
            record(0, 0, 0),
            record(4, 0, 0),
            record(RGFX_TEXTURE_CREATOR_TILED, 4, 0),
            record(RGFX_TEXTURE_CREATOR_TILED, 0, 2),
        ] {
            assert_eq!(read(bad, 1), Err(DecodeError::Malformed), "{bad:?}");
        }
        assert_eq!(read(record(RGFX_TEXTURE_CREATOR_TILED, 1, 0), 2), Ok(true));
        for creator in [RGFX_TEXTURE_CREATOR_PUBLIC, RGFX_TEXTURE_CREATOR_SURFACE] {
            assert_eq!(
                read(record(creator, 0, 0), 2),
                Err(DecodeError::Malformed),
                "creator {creator}"
            );
        }
    }

    /// A `TEXTURE_DID_MODIFY_DATA` of its struct alone carries no cause, and one of the struct and
    /// the record carries one the wire names; one past the struct by less than the record (25 to
    /// 31 bytes), and a cause or creator the wire names not, are malformed.
    #[test]
    fn a_modified_texture_s_cause_is_read_by_the_message_s_size() {
        let read = |size: usize, cause: u32, creator: u32| {
            let header = RgfxMsgHeader {
                r#type: RGFX_CMD_TEXTURE_DID_MODIFY_DATA,
                size: size as u32,
                seqno: 0,
            };
            let mut bytes = RgfxTextureDidModifyData { header, obj_id: 1 }
                .as_bytes()
                .to_vec();
            bytes.extend_from_slice(RgfxTextureDidModifyDataCause { cause, creator }.as_bytes());
            bytes.truncate(size);
            check_cause(&header, &bytes)
        };
        let (did, replaced) = (
            RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA,
            RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION,
        );
        assert_eq!(read(24, did, RGFX_TEXTURE_CREATOR_TILED), Ok(()));
        assert_eq!(read(32, did, RGFX_TEXTURE_CREATOR_TILED), Ok(()));
        assert_eq!(read(32, replaced, RGFX_TEXTURE_CREATOR_PUBLIC), Ok(()));
        for size in 25..32 {
            assert_eq!(
                read(size, did, RGFX_TEXTURE_CREATOR_TILED),
                Err(DecodeError::Malformed),
                "{size} bytes"
            );
        }
        for (cause, creator) in [(0, 2), (3, 2), (did, 0), (did, 4)] {
            assert_eq!(
                read(32, cause, creator),
                Err(DecodeError::Malformed),
                "cause {cause}, creator {creator}"
            );
        }
    }
}
