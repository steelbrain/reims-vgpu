//! VideoToolbox's paravirtual protocol, the host's side (docs/graphics-kext/design.md, "Decided",
//! 17): the `vtpv` messages an arm64 guest's VideoToolbox sends its host, which the arm64e kext
//! carries to the device as `VT_MESSAGE`s, and the host's answers.
//!
//! - [`atom`] and [`message`] read and write the messages, [`plist`] the property lists they
//!   carry, and [`image_description`] and [`sample_buffer`] the format descriptions and samples a
//!   decoder session's carry.
//! - [`Host`] answers them: the decoder list (`decs`) and a decoder's capabilities (`dcap`) from
//!   the decoders the host's video arm runs ([`Decoder`]), the encoder list (`encs`) from its
//!   encoders ([`Encoder`]), none without an [`EncoderBackend`], and no motion-estimation
//!   processor (`meps`). A decoder create (`+dec`) of a codec the list holds opens a session
//!   ([`decoder`]) where the host has a [`Backend`] to decode on, and an encoder create (`+enc`)
//!   of a listed encoder one ([`encoder`]) on its encoder backend; any other create is refused,
//!   as for a codec the host lacks. A close ends its session. What the two kinds of session
//!   share is the `session` module's.
//! - [`status`] is the statuses the guest sees.

// The library's lint set, as `core`'s: no unsafe code, no indexing that can panic, and no silent
// `as` conversion outside tests.
#![deny(
    unsafe_code,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::disallowed_types,
    clippy::disallowed_methods,
    clippy::mod_module_files
)]

pub(crate) mod atom;
mod counts;
pub mod decoder;
pub mod encoder;
#[cfg(test)]
mod fuzz;
mod host;
pub(crate) mod image_description;
mod known_keys;
mod lists;
pub mod message;
/// The keys and message types the protocol names: public to tests and the `testkit` feature, for
/// the host-only harness's guest.
#[cfg(any(test, feature = "testkit"))]
pub mod names;
#[cfg(not(any(test, feature = "testkit")))]
mod names;
pub(crate) mod plist;
pub mod sample_buffer;
mod saved;
mod session;
pub mod status;

pub use decoder::{
    Backend, BackendDecoder, DecodeError, Decoded, DecoderConfig, LandedBy, OutputAlignment,
    Stream, TileLimits, TileRegion,
};
pub use encoder::{BackendEncoder, Encoder, EncoderBackend, EncoderConfig, SourceFrame};
pub use host::{Answer, Codec, Decoder, Host, SavedSession};
pub use session::{Lend, LentSurface, Link, Ready, SessionKind, surface_release};

/// Why guest bytes could not be read.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WireError {
    /// The bytes do not follow the format: an atom's size, a parameter's length or type, a
    /// missing header.
    #[error("malformed: {0}")]
    Malformed(&'static str),
}

impl WireError {
    /// The status the guest sees for this failure.
    pub fn status(&self) -> status::OsStatus {
        match self {
            Self::Malformed(_) => status::MALFORMED_MESSAGE,
        }
    }
}

/// The code a session counts each message of the guest's it cannot read under
/// ([`Link::count_degradation`]), its line logged once a boot for each kind of [`WireError`]: the
/// message is carried out no further.
pub const MESSAGE_UNREAD: &str = "vt-message-unread";

/// The code an encoder session counts each property set under that its running encoder cannot
/// take ([`Link::count_degradation`]), its line logged once a boot for each property: the set is
/// answered the encoder's status, and the property keeps its earlier value.
pub const ENCODER_PROPERTY_REFUSED: &str = "vt-encoder-property-refused";
