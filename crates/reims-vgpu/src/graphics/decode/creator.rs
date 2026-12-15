//! Which of the guest's creators made each texture over a buffer, and the counts of them by
//! creator, where the guest took `TEXTURE_CREATOR` (`FEATURES_EXT` bit 7,
//! docs/graphics-kext/design.md, "Negotiated features"). A `TEXTURE_FROM_BUFFER` then carries an
//! [`RgfxTextureFromBufferCreator`], and a `TEXTURE_DID_MODIFY_DATA` an
//! [`RgfxTextureDidModifyDataCause`], each read by the message's size ([`creator_record`],
//! [`modified_cause`]). The record's creator picks the platform's form a texture is made by
//! ([`Form::tiled`]): a tiled texture, of any level count, the tiled form, a copy of the buffer's
//! rows taken at its first use and again after each `TEXTURE_DID_MODIFY_DATA`, as the x86 Macs
//! make it; any other the public form. With no record, a texture of more than one level is
//! tiled, which the tiled creator alone makes, and one of one level public. The cause changes
//! nothing of how a message is carried out: the records name what the guest did, and the counts
//! line counts it.
//!
//! **What is counted.** At each texture the platform makes over a buffer, by its [`Form`]:
//! the make ([`FormCodes::made`]), whether it is of more than one level
//! ([`FormCodes::mipmapped`]), and, of one level, whether the platform lays it in place over the
//! buffer's bytes, with those bytes ([`FormCodes::in_place`], [`FormCodes::in_place_bytes`]);
//! and whether its bytes are ones a display of the host's may show ([`FormCodes::over_display`],
//! [`Under`]), whose readers, the display's draw and the host's read of it, read the bytes
//! where a render into the texture may not be. By its [`Creator`], where the record names one:
//! the storage mode its descriptor asked ([`CreatorCodes::asked_shared`] and the others),
//! whether the buffer is a heap's
//! ([`CreatorCodes::in_heap`]), and each `TEXTURE_DID_MODIFY_DATA` of it by cause
//! ([`CreatorCodes::did_modify_data`], [`CreatorCodes::replace_region`]); one that carries no
//! cause is [`MODIFIED_UNNAMED`]. They are diagnostics, no degradation: they say what the guest's
//! textures over buffers are, so the work on the tiled textures can be sized by what guests make.

use reims_vgpu_graphics::wire::{
    RGFX_ALLOCATIONS_OFFSET, RGFX_SCANOUT_SPAN, RGFX_SCANOUTS_OFFSET, RGFX_SCANOUTS_SPAN,
    RGFX_TEXTURE_CREATOR_IN_HEAP, RGFX_TEXTURE_CREATOR_PUBLIC, RGFX_TEXTURE_CREATOR_SURFACE,
    RGFX_TEXTURE_CREATOR_TILED, RGFX_TEXTURE_DID_MODIFY_DATA_CAUSE_OFFSET,
    RGFX_TEXTURE_FROM_BUFFER_CREATOR_OFFSET, RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA,
    RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION, RgfxMsgHeader, RgfxTextureDidModifyDataCause,
    RgfxTextureFromBufferCreator,
};
use reims_vgpu_vulkan::answer::{count_kind, count_kind_by};
use zerocopy::FromBytes;

use super::DecodeError;

// The codes' structs come first: `cargo xtask codes` gives each code that `form_codes!` and
// `creator_codes!` make the doc of the first public field of its name in the file.

/// A [`Form`]'s codes, counted at each texture the platform makes over a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FormCodes {
    /// The form's textures over a buffer the platform made, `texture-over-buffer-made-<form>`.
    pub(super) made: &'static str,
    /// Those of more than one level, `texture-over-buffer-mipmapped-<form>`: the platform makes
    /// each an image of its own, which takes the buffer's bytes at its first use.
    pub(super) mipmapped: &'static str,
    /// Those of one level the platform laid in place over the buffer's bytes, which read and
    /// write the bytes as they lie, `texture-over-buffer-in-place-<form>`; the others of its
    /// public form it copies the bytes into and back at each command buffer that uses them
    /// (metal2vulkan-runtime's `rt-over-copies`). A tiled texture is never in place: its image
    /// takes the bytes at its first use and after each `TEXTURE_DID_MODIFY_DATA`.
    pub(super) in_place: &'static str,
    /// The bytes of the buffer those in place lie over, an amount,
    /// `texture-over-buffer-in-place-bytes-<form>`.
    pub(super) in_place_bytes: &'static str,
    /// The form's textures over a buffer whose bytes a display of the host's may show (a
    /// display's scanout, an IOSurface's pages or a surface's device cache, [`Under::displayed`]),
    /// `texture-over-buffer-over-display-<form>`: the display's draw reads those bytes, where a
    /// render into a texture the platform keeps apart from them is not.
    pub(super) over_display: &'static str,
}

/// A [`Creator`]'s codes, counted at each texture the platform makes over a buffer whose record
/// names it, and at each `TEXTURE_DID_MODIFY_DATA` of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CreatorCodes {
    /// Those whose descriptor asked Shared storage, `texture-over-buffer-asked-shared-<creator>`.
    pub(super) asked_shared: &'static str,
    /// Those whose descriptor asked Managed storage,
    /// `texture-over-buffer-asked-managed-<creator>`.
    pub(super) asked_managed: &'static str,
    /// Those whose descriptor asked Private storage,
    /// `texture-over-buffer-asked-private-<creator>`.
    pub(super) asked_private: &'static str,
    /// Those whose descriptor asked Memoryless storage,
    /// `texture-over-buffer-asked-memoryless-<creator>`.
    pub(super) asked_memoryless: &'static str,
    /// Those over a heap's buffer, `texture-over-buffer-in-heap-<creator>`.
    pub(super) in_heap: &'static str,
    /// Its textures' `TEXTURE_DID_MODIFY_DATA`s for a `didModifyData`,
    /// `texture-modified-did-modify-data-<creator>`: one each, but where an equal one already
    /// waited in the guest for room on ring 0, which then sends one.
    pub(super) did_modify_data: &'static str,
    /// Its textures' `TEXTURE_DID_MODIFY_DATA`s for a `replaceRegion:` of level 0,
    /// `texture-modified-replace-region-<creator>`, counted as
    /// [`CreatorCodes::did_modify_data`]'s are.
    pub(super) replace_region: &'static str,
}

/// The guest's creator of a texture over a buffer, as its [`RgfxTextureFromBufferCreator`] names
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Creator {
    /// The buffer's public `newTextureWithDescriptor:offset:bytesPerRow:`.
    Public,
    /// A tiled texture: the buffer's `newTiledTextureWithDescriptor:offset:bytesPerRow:` (SPI),
    /// or the device's `newTiledTextureWithBytesNoCopy:` forms (SPI).
    Tiled,
    /// The texture of a display's scanout over its framebuffer (`newTextureWithSurface:buffer:`,
    /// SPI).
    Surface,
}

impl TryFrom<u32> for Creator {
    type Error = DecodeError;

    fn try_from(creator: u32) -> Result<Self, DecodeError> {
        Ok(match creator {
            RGFX_TEXTURE_CREATOR_PUBLIC => Creator::Public,
            RGFX_TEXTURE_CREATOR_TILED => Creator::Tiled,
            RGFX_TEXTURE_CREATOR_SURFACE => Creator::Surface,
            _ => return Err(DecodeError::Malformed),
        })
    }
}

/// The storage mode a texture's descriptor asked, as its [`RgfxTextureFromBufferCreator`] names it
/// (`MTLStorageMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum AskedStorage {
    /// `MTLStorageModeShared`.
    Shared,
    /// `MTLStorageModeManaged`.
    Managed,
    /// `MTLStorageModePrivate`.
    Private,
    /// `MTLStorageModeMemoryless`.
    Memoryless,
}

impl TryFrom<u16> for AskedStorage {
    type Error = DecodeError;

    fn try_from(mode: u16) -> Result<Self, DecodeError> {
        Ok(match mode {
            0 => AskedStorage::Shared,
            1 => AskedStorage::Managed,
            2 => AskedStorage::Private,
            3 => AskedStorage::Memoryless,
            _ => return Err(DecodeError::Malformed),
        })
    }
}

impl AskedStorage {
    /// Its name, as the line of what a texture over a buffer asked says it.
    pub(super) fn name(self) -> &'static str {
        match self {
            AskedStorage::Shared => "Shared",
            AskedStorage::Managed => "Managed",
            AskedStorage::Private => "Private",
            AskedStorage::Memoryless => "Memoryless",
        }
    }
}

/// What a `TEXTURE_FROM_BUFFER`'s record says, checked: the creator, the storage mode the
/// guest's descriptor asked, and whether the buffer is a heap's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Named {
    /// The creator.
    pub(super) creator: Creator,
    /// The storage mode its descriptor asked.
    pub(super) asked: AskedStorage,
    /// Whether the buffer is a heap's.
    pub(super) in_heap: bool,
}

/// The creator of a `TEXTURE_FROM_BUFFER` of `levels` levels whose own struct is `header`'s, by
/// the message's size: none for a message of the struct alone (a guest that did not take
/// `TEXTURE_CREATOR`); a size past the struct by less than the record, a creator, storage mode
/// or flag the host does not know, and a public or surface texture of more than one level, which
/// neither creator makes, are malformed.
pub(super) fn creator_record(
    header: &RgfxMsgHeader,
    message: &[u8],
    levels: u32,
) -> Result<Option<Named>, DecodeError> {
    let Some(record) = tail::<RgfxTextureFromBufferCreator>(
        header,
        message,
        RGFX_TEXTURE_FROM_BUFFER_CREATOR_OFFSET,
    )?
    else {
        return Ok(None);
    };
    let creator = Creator::try_from(record.creator)?;
    let asked = AskedStorage::try_from(record.descriptor_storage_mode)?;
    if record.flags & !RGFX_TEXTURE_CREATOR_IN_HEAP != 0 {
        return Err(DecodeError::Malformed);
    }
    if levels > 1 && creator != Creator::Tiled {
        return Err(DecodeError::Malformed);
    }
    Ok(Some(Named {
        creator,
        asked,
        in_heap: record.flags & RGFX_TEXTURE_CREATOR_IN_HEAP != 0,
    }))
}

/// What made the guest send a `TEXTURE_DID_MODIFY_DATA`, as its [`RgfxTextureDidModifyDataCause`]
/// names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cause {
    /// The texture's `didModifyData`.
    DidModifyData,
    /// A `replaceRegion:` of its level 0.
    ReplaceRegion,
}

impl TryFrom<u32> for Cause {
    type Error = DecodeError;

    fn try_from(cause: u32) -> Result<Self, DecodeError> {
        Ok(match cause {
            RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA => Cause::DidModifyData,
            RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION => Cause::ReplaceRegion,
            _ => return Err(DecodeError::Malformed),
        })
    }
}

/// The cause and the texture's creator of a `TEXTURE_DID_MODIFY_DATA` whose own struct is
/// `header`'s, by the message's size: none for a message of the struct alone (a guest that did
/// not take `TEXTURE_CREATOR`); a size past the struct by less than the record, and a cause or
/// creator the host does not know, are malformed.
pub(super) fn modified_cause(
    header: &RgfxMsgHeader,
    message: &[u8],
) -> Result<Option<(Cause, Creator)>, DecodeError> {
    let Some(record) = tail::<RgfxTextureDidModifyDataCause>(
        header,
        message,
        RGFX_TEXTURE_DID_MODIFY_DATA_CAUSE_OFFSET,
    )?
    else {
        return Ok(None);
    };
    Ok(Some((
        Cause::try_from(record.cause)?,
        Creator::try_from(record.creator)?,
    )))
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

/// What the bytes a texture over a buffer lies over are, as the host holds the buffer: which of the
/// host's readers other than the texture may read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Under {
    /// A display's scanout room: display 0's, [`RGFX_SCANOUT_SPAN`] bytes at
    /// [`RGFX_ALLOCATIONS_OFFSET`], or BAR 5's, the other displays'. The display's draw reads them
    /// while it shows the scanout (`sink`), and so does the host's read of the display (`read`).
    Scanout,
    /// An IOSurface's own pages (`BUFFER_OVER_SURFACE_PAGES`), which a present may show.
    SurfacePages,
    /// A surface's device cache, which a present may show.
    SurfaceCache,
    /// The process's own pages (`BUFFER_OVER_PAGES`, or a heap over a pages block).
    Pages,
    /// A block of the region past the scanouts (`BUFFER_OVER_HOST_MEMORY`, or a buffer placed in
    /// one).
    Region,
    /// The host's own memory: a buffer the device made.
    Host,
}

impl Under {
    /// The bytes of a buffer over a surface's device cache where `over_cache`, over an IOSurface's
    /// pages where `over_view`, over the process's own pages where `pages`, else over the region's
    /// bytes `region` names (their offset and length) where it names some, else the host's.
    pub(super) fn of(
        region: Option<(u64, u64)>,
        pages: bool,
        over_view: bool,
        over_cache: bool,
    ) -> Under {
        let rooms = [
            (RGFX_ALLOCATIONS_OFFSET, RGFX_SCANOUT_SPAN),
            (RGFX_SCANOUTS_OFFSET, RGFX_SCANOUTS_SPAN),
        ];
        let in_scanout = |(at, length): (u64, u64)| {
            let end = at.saturating_add(length.max(1));
            (rooms.iter()).any(|&(start, span)| at < start + span && start < end)
        };
        match region {
            _ if over_cache => Under::SurfaceCache,
            _ if over_view => Under::SurfacePages,
            _ if pages => Under::Pages,
            Some(bytes) if in_scanout(bytes) => Under::Scanout,
            Some(_) => Under::Region,
            None => Under::Host,
        }
    }

    /// Whether a display of the host's may show the bytes: a scanout's, an IOSurface's pages or a
    /// surface's device cache.
    pub(super) fn displayed(self) -> bool {
        matches!(
            self,
            Under::Scanout | Under::SurfacePages | Under::SurfaceCache
        )
    }

    /// Where the bytes lie, as the line of what a texture over a buffer asked says it.
    pub(super) fn name(self) -> &'static str {
        match self {
            Under::Scanout => "in a display's scanout",
            Under::SurfacePages => "in an IOSurface's pages",
            Under::SurfaceCache => "in a surface's device cache",
            Under::Pages => "in the process's own pages",
            Under::Region => "in a block of the region",
            Under::Host => "in the host's memory",
        }
    }
}

/// The codes of the form named `$form`.
macro_rules! form_codes {
    ($form:literal) => {
        FormCodes {
            made: concat!("texture-over-buffer-made-", $form),
            mipmapped: concat!("texture-over-buffer-mipmapped-", $form),
            in_place: concat!("texture-over-buffer-in-place-", $form),
            in_place_bytes: concat!("texture-over-buffer-in-place-bytes-", $form),
            over_display: concat!("texture-over-buffer-over-display-", $form),
        }
    };
}

/// The codes of the creator named `$creator`.
macro_rules! creator_codes {
    ($creator:literal) => {
        CreatorCodes {
            asked_shared: concat!("texture-over-buffer-asked-shared-", $creator),
            asked_managed: concat!("texture-over-buffer-asked-managed-", $creator),
            asked_private: concat!("texture-over-buffer-asked-private-", $creator),
            asked_memoryless: concat!("texture-over-buffer-asked-memoryless-", $creator),
            in_heap: concat!("texture-over-buffer-in-heap-", $creator),
            did_modify_data: concat!("texture-modified-did-modify-data-", $creator),
            replace_region: concat!("texture-modified-replace-region-", $creator),
        }
    };
}

/// How a texture over a buffer came: from a creator a record names, or from a guest that names
/// none (one that did not take `TEXTURE_CREATOR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Form {
    /// The buffer's public `newTextureWithDescriptor:offset:bytesPerRow:`, as the texture's
    /// record names it ([`Creator::Public`]).
    Public,
    /// A tiled texture, as its record names it ([`Creator::Tiled`]).
    Tiled,
    /// The texture of a display's scanout over its framebuffer, as its record names it
    /// ([`Creator::Surface`]).
    Surface,
    /// A `TEXTURE_FROM_BUFFER` with no record: a public, tiled or surface texture of a guest that
    /// did not take `TEXTURE_CREATOR`.
    Unnamed,
}

impl Form {
    /// The form of a texture whose record names `creator`, or none.
    pub(super) fn of(creator: Option<Creator>) -> Form {
        match creator {
            Some(Creator::Public) => Form::Public,
            Some(Creator::Tiled) => Form::Tiled,
            Some(Creator::Surface) => Form::Surface,
            None => Form::Unnamed,
        }
    }

    /// Whether a texture of this form and `levels` levels is made by the platform's tiled form:
    /// a tiled one of any level count, and one with no record of more than one level, which the
    /// tiled creator alone makes (`creator_record` refuses a public or surface one of more).
    pub(super) fn tiled(self, levels: u32) -> bool {
        match self {
            Form::Tiled => true,
            Form::Unnamed => levels > 1,
            Form::Public | Form::Surface => false,
        }
    }

    /// Its name, as the line of what a texture over a buffer asked says it.
    pub(super) fn name(self) -> &'static str {
        match self {
            Form::Public => "public",
            Form::Tiled => "tiled",
            Form::Surface => "surface",
            Form::Unnamed => "unnamed",
        }
    }

    /// Its codes.
    pub(super) const fn codes(self) -> FormCodes {
        match self {
            Form::Public => form_codes!("public"),
            Form::Tiled => form_codes!("tiled"),
            Form::Surface => form_codes!("surface"),
            Form::Unnamed => form_codes!("unnamed"),
        }
    }
}

impl Creator {
    /// Its codes.
    pub(super) const fn codes(self) -> CreatorCodes {
        match self {
            Creator::Public => creator_codes!("public"),
            Creator::Tiled => creator_codes!("tiled"),
            Creator::Surface => creator_codes!("surface"),
        }
    }
}

/// The code of the `TEXTURE_DID_MODIFY_DATA`s that carry no cause: a guest's that did not take
/// `TEXTURE_CREATOR`, which sends one for a `didModifyData` or a level-0 `replaceRegion:` of a
/// texture of more than one level alone.
pub(super) const MODIFIED_UNNAMED: &str = "texture-modified-unnamed";

/// Counts a texture the platform made over a buffer, of `levels` levels, whose record named
/// `named` (none for a guest that names none): the bytes it lies over in place where
/// `in_place_bytes` gives them, for one the platform laid there, and what they are, `under`.
pub(super) fn count_made(
    named: Option<Named>,
    levels: u32,
    in_place_bytes: Option<u64>,
    under: Under,
) {
    count_form(
        Form::of(named.map(|n| n.creator)),
        levels,
        in_place_bytes,
        under,
    );
    if let Some(named) = named {
        count_named(named.creator, named.asked, named.in_heap);
    }
}

/// [`count_made`]'s counts of the texture's `form`.
fn count_form(form: Form, levels: u32, in_place_bytes: Option<u64>, under: Under) {
    let codes = form.codes();
    count_kind(codes.made);
    if levels > 1 {
        count_kind(codes.mipmapped);
    }
    if let Some(bytes) = in_place_bytes {
        count_kind(codes.in_place);
        count_kind_by(codes.in_place_bytes, bytes);
    }
    if under.displayed() {
        count_kind(codes.over_display);
    }
}

/// [`count_made`]'s counts of the texture's `creator`, which a record named: its descriptor's
/// `asked` storage, and whether its buffer is a heap's.
fn count_named(creator: Creator, asked: AskedStorage, in_heap: bool) {
    let codes = creator.codes();
    let code = match asked {
        AskedStorage::Shared => codes.asked_shared,
        AskedStorage::Managed => codes.asked_managed,
        AskedStorage::Private => codes.asked_private,
        AskedStorage::Memoryless => codes.asked_memoryless,
    };
    count_kind(code);
    if in_heap {
        count_kind(codes.in_heap);
    }
}

/// Counts a `TEXTURE_DID_MODIFY_DATA` of the cause and the creator it names (none for a guest
/// that names none).
pub(super) fn count_modified(cause: Option<(Cause, Creator)>) {
    match cause {
        Some((cause, creator)) => count_cause(cause, creator),
        None => count_kind(MODIFIED_UNNAMED),
    }
}

/// [`count_modified`]'s count of a message of `cause`, of a texture of `creator`.
fn count_cause(cause: Cause, creator: Creator) {
    let codes = creator.codes();
    let code = match cause {
        Cause::DidModifyData => codes.did_modify_data,
        Cause::ReplaceRegion => codes.replace_region,
    };
    count_kind(code);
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

    /// A `TEXTURE_FROM_BUFFER` of its struct alone names no creator; one of the struct and the
    /// record names the record's, its asked storage and whether its buffer is a heap's; one past
    /// the struct by less than the record (105 to 111 bytes) is malformed.
    #[test]
    fn a_texture_s_creator_is_read_by_the_message_s_size() {
        let tiled = record(RGFX_TEXTURE_CREATOR_TILED, 1, RGFX_TEXTURE_CREATOR_IN_HEAP);
        let (header, message) = from_buffer(104, tiled);
        assert_eq!(creator_record(&header, &message, 1), Ok(None));
        let (header, message) = from_buffer(112, tiled);
        assert_eq!(
            creator_record(&header, &message, 7),
            Ok(Some(Named {
                creator: Creator::Tiled,
                asked: AskedStorage::Managed,
                in_heap: true,
            }))
        );
        for size in 105..112 {
            let (header, message) = from_buffer(size, tiled);
            assert_eq!(
                creator_record(&header, &message, 1),
                Err(DecodeError::Malformed),
                "{size} bytes"
            );
        }
        // A size the message's bytes do not reach.
        let (mut header, message) = from_buffer(104, tiled);
        header.size = 112;
        assert_eq!(
            creator_record(&header, &message, 1),
            Err(DecodeError::Malformed)
        );
    }

    /// Each creator, storage mode and flag the wire names is read as itself; any other creator,
    /// storage mode or flag, and a public or surface texture of more than one level, which
    /// neither creator makes, are malformed.
    #[test]
    fn a_creator_record_the_host_does_not_know_is_malformed() {
        let read = |r: RgfxTextureFromBufferCreator, levels: u32| {
            let (header, message) = from_buffer(112, r);
            creator_record(&header, &message, levels)
        };
        for (value, creator) in [
            (RGFX_TEXTURE_CREATOR_PUBLIC, Creator::Public),
            (RGFX_TEXTURE_CREATOR_TILED, Creator::Tiled),
            (RGFX_TEXTURE_CREATOR_SURFACE, Creator::Surface),
        ] {
            for (mode, asked) in [
                (0, AskedStorage::Shared),
                (1, AskedStorage::Managed),
                (2, AskedStorage::Private),
                (3, AskedStorage::Memoryless),
            ] {
                let named = read(record(value, mode, 0), 1).unwrap().unwrap();
                assert_eq!(
                    (named.creator, named.asked, named.in_heap),
                    (creator, asked, false)
                );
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
        assert!(read(record(RGFX_TEXTURE_CREATOR_TILED, 1, 0), 2).is_ok());
        for creator in [RGFX_TEXTURE_CREATOR_PUBLIC, RGFX_TEXTURE_CREATOR_SURFACE] {
            assert_eq!(
                read(record(creator, 0, 0), 2),
                Err(DecodeError::Malformed),
                "creator {creator}"
            );
        }
    }

    /// A `TEXTURE_DID_MODIFY_DATA` of its struct alone carries no cause; one of the struct and the
    /// record carries its cause and creator; one past the struct by less than the record (25 to 31
    /// bytes), and a cause or creator the wire names not, are malformed.
    #[test]
    fn a_modified_texture_s_cause_is_read_by_the_message_s_size() {
        let message = |size: usize, cause: u32, creator: u32| {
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
            (header, bytes)
        };
        let read = |(header, bytes): (RgfxMsgHeader, Vec<u8>)| modified_cause(&header, &bytes);
        let (did, replaced) = (
            RGFX_TEXTURE_MODIFIED_BY_DID_MODIFY_DATA,
            RGFX_TEXTURE_MODIFIED_BY_REPLACE_REGION,
        );
        assert_eq!(read(message(24, did, RGFX_TEXTURE_CREATOR_TILED)), Ok(None));
        assert_eq!(
            read(message(32, did, RGFX_TEXTURE_CREATOR_TILED)),
            Ok(Some((Cause::DidModifyData, Creator::Tiled)))
        );
        assert_eq!(
            read(message(32, replaced, RGFX_TEXTURE_CREATOR_PUBLIC)),
            Ok(Some((Cause::ReplaceRegion, Creator::Public)))
        );
        for size in 25..32 {
            assert_eq!(
                read(message(size, did, RGFX_TEXTURE_CREATOR_TILED)),
                Err(DecodeError::Malformed),
                "{size} bytes"
            );
        }
        for (cause, creator) in [(0, 2), (3, 2), (did, 0), (did, 4)] {
            assert_eq!(
                read(message(32, cause, creator)),
                Err(DecodeError::Malformed),
                "cause {cause}, creator {creator}"
            );
        }
    }

    /// A buffer's bytes are named by what holds them: a surface's device cache, an IOSurface's
    /// pages and the process's pages by the buffer's kind, whatever region span it names; else a
    /// span that meets display 0's scanout room or BAR 5 is a scanout's, any other a region
    /// block's, and none the host's. Only a scanout's, an IOSurface's pages and a device cache
    /// are bytes a display may show.
    #[test]
    fn a_buffer_s_bytes_are_named_by_what_a_display_may_show_of_them() {
        let scanout = RGFX_ALLOCATIONS_OFFSET;
        let past = RGFX_ALLOCATIONS_OFFSET + RGFX_SCANOUT_SPAN;
        let cases = [
            (
                (Some((past, 0x1000)), false, false, true),
                Under::SurfaceCache,
            ),
            (
                (Some((past, 0x1000)), false, true, false),
                Under::SurfacePages,
            ),
            ((Some((scanout, 0x1000)), true, false, false), Under::Pages),
            (
                (Some((scanout, 0x1000)), false, false, false),
                Under::Scanout,
            ),
            (
                (Some((scanout - 0x1000, 0x1001)), false, false, false),
                Under::Scanout,
            ),
            (
                (Some((past - 1, 0x1000)), false, false, false),
                Under::Scanout,
            ),
            (
                (Some((scanout - 0x1000, 0x1000)), false, false, false),
                Under::Region,
            ),
            ((Some((past, 0x1000)), false, false, false), Under::Region),
            (
                (Some((RGFX_SCANOUTS_OFFSET, 0x1000)), false, false, false),
                Under::Scanout,
            ),
            (
                (
                    Some((RGFX_SCANOUTS_OFFSET + RGFX_SCANOUTS_SPAN, 0x1000)),
                    false,
                    false,
                    false,
                ),
                Under::Region,
            ),
            ((None, true, false, false), Under::Pages),
            ((None, false, false, false), Under::Host),
        ];
        for ((region, pages, over_view, over_cache), want) in cases {
            assert_eq!(
                Under::of(region, pages, over_view, over_cache),
                want,
                "{region:x?} pages {pages} view {over_view} cache {over_cache}"
            );
        }
        let displayed = [
            Under::Scanout,
            Under::SurfacePages,
            Under::SurfaceCache,
            Under::Pages,
            Under::Region,
            Under::Host,
        ]
        .map(Under::displayed);
        assert_eq!(displayed, [true, true, true, false, false, false]);
    }

    /// Each form's and creator's codes name it, and no two codes are one.
    #[test]
    fn each_form_and_creator_counts_under_codes_of_its_own() {
        let forms = [Form::Public, Form::Tiled, Form::Surface, Form::Unnamed];
        let creators = [Creator::Public, Creator::Tiled, Creator::Surface];
        let mut codes: Vec<&str> = vec![MODIFIED_UNNAMED];
        for form in forms {
            let c = form.codes();
            for code in [
                c.made,
                c.mipmapped,
                c.in_place,
                c.in_place_bytes,
                c.over_display,
            ] {
                assert!(code.ends_with(&format!("-{}", form.name())), "{code}");
                codes.push(code);
            }
        }
        for creator in creators {
            let c = creator.codes();
            let name = Form::of(Some(creator)).name();
            for code in [
                c.asked_shared,
                c.asked_managed,
                c.asked_private,
                c.asked_memoryless,
                c.in_heap,
                c.did_modify_data,
                c.replace_region,
            ] {
                assert!(code.ends_with(&format!("-{name}")), "{code}");
                codes.push(code);
            }
        }
        let all = codes.len();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), all);
    }
}
