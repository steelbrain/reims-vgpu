//! The platform trait for the Metal descriptor core keeps as an object (D5), the texture
//! descriptor. The descriptors core only fills in and hands to a creator are values
//! (`platform::values`), which the platform applies inside the creator.
//!
//! A texture descriptor is an object because Metal checks what it is given when it is set: a pixel
//! format Metal refuses aborts at `setPixelFormat:`. It is made where core builds it
//! (`Platform::texture_descriptor`).
//!
//! Conventions (architecture 4.2): a getter that cannot raise returns its value (a platform dies
//! at the send on a raise).

use super::{Handle, Platform};

/// `MTLTextureDescriptor` (with its private selectors), made from a `TextureDesc` value
/// (`Platform::texture_descriptor`), and read alone from then on. `P` is architecture 4.1's bound
/// (`TextureDescriptor<Self>`); no method names another handle.
pub trait TextureDescriptor<P: Platform>: Handle {
    /// sel: storageMode
    fn storage_mode(&self) -> u64;
    /// sel: pixelFormat
    fn pixel_format(&self) -> u64;
    /// sel: textureType
    fn texture_type(&self) -> u64;
}
