//! A texture's contents as a suspended VM's save takes them and its resume gives them back
//! ([`Texture::contents`](super::resource::Texture::contents)): every texel's bits, in pieces, in
//! the platform's own form, which only a texture made as the first one was takes.

/// What a texture's contents are of, and what they take to save: metal2vulkan-runtime's
/// `TextureContentsInfo`, field for field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentsInfo {
    /// The platform's own words of the texture, which an import checks against its texture's.
    pub form: [u8; 64],
    /// The bytes of every piece together.
    pub len: u64,
    /// How many pieces they are.
    pub pieces: u32,
    /// The longest piece's bytes.
    pub largest_piece: u64,
}

/// Where a texture's contents are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contents {
    /// They are its own, for a save to take.
    Own(ContentsInfo),
    /// It holds nothing a save would lose: nothing wrote it, or its bytes are another's since.
    Nothing,
    /// They are another object's, the texture it is a view of or the buffer it lies over.
    Anothers,
}
