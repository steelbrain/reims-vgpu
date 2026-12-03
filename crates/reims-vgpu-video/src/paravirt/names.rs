//! The message types and parameter keys the host reads and writes, as the wire spells them. Each
//! is Apple's, as the appender or getter that uses it spells it; the Rust names are ours.

use crate::core::fourcc::FourCc;

/// A message the host answers itself, before any session's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostMessage {
    /// `decs`: list the host's decoders.
    DecoderList,
    /// `dcap`: a decoder's capabilities.
    DecoderCapabilities,
    /// `encs`: list the host's encoders.
    EncoderList,
    /// `meps`: list the host's motion-estimation processors.
    MotionEstimationList,
    /// `+dec`: open a decoder session.
    CreateDecoder,
    /// `+enc`: open an encoder session.
    CreateEncoder,
    /// `+mep`: open a motion-estimation session.
    CreateMotionEstimation,
    /// `-all`, `-dec`, `-enc`, `-mep`, `-uui`: close sessions.
    Destroy,
    /// `jcap`, `jdec`, `jenc`: the JPEG engine's.
    Jpeg,
}

impl HostMessage {
    const ALL: [(Self, [u8; 4]); 15] = [
        (Self::DecoderList, *b"decs"),
        (Self::DecoderCapabilities, *b"dcap"),
        (Self::EncoderList, *b"encs"),
        (Self::MotionEstimationList, *b"meps"),
        (Self::CreateDecoder, *b"+dec"),
        (Self::CreateEncoder, *b"+enc"),
        (Self::CreateMotionEstimation, *b"+mep"),
        (Self::Destroy, *b"-all"),
        (Self::Destroy, *b"-dec"),
        (Self::Destroy, *b"-enc"),
        (Self::Destroy, *b"-mep"),
        (Self::Destroy, *b"-uui"),
        (Self::Jpeg, *b"jcap"),
        (Self::Jpeg, *b"jdec"),
        (Self::Jpeg, *b"jenc"),
    ];

    /// The message `message_type` names, if the host answers it itself.
    pub(crate) fn from_fourcc(message_type: FourCc) -> Option<Self> {
        Self::ALL
            .iter()
            .find(|(_, code)| FourCc::new(*code) == message_type)
            .map(|(message, _)| *message)
    }
}

/// `,ver`: a protocol version, `=u32`.
pub const VERSION: FourCc = FourCc::new(*b",ver");
/// `,err`: a status, `=s32`.
pub const ERROR: FourCc = FourCc::new(*b",err");
/// `,cod`: a codec type, `=s32`.
pub const CODEC: FourCc = FourCc::new(*b",cod");
/// `,dec`: the decoder list, `=pls`.
pub const DECODERS: FourCc = FourCc::new(*b",dec");
/// `,enc`: the encoder list, `=pls`.
pub const ENCODERS: FourCc = FourCc::new(*b",enc");
/// `,mep`: the motion-estimation processor list, `=pls`.
pub const MOTION_ESTIMATORS: FourCc = FourCc::new(*b",mep");
/// `,dca`: a decoder's capabilities, `=pls`.
pub const DECODER_CAPABILITIES: FourCc = FourCc::new(*b",dca");
/// `,hin`: the host's info, `=pls`.
pub const HOST_INFO: FourCc = FourCc::new(*b",hin");

/// `Dpba`: the attributes the guest's output buffers are to have.
pub const SET_PIXEL_BUFFER_ATTRIBUTES: FourCc = FourCc::new(*b"Dpba");
/// `Dbuf`: ask the guest for an output buffer.
pub const CREATE_PIXEL_BUFFER: FourCc = FourCc::new(*b"Dbuf");
/// `Demt`: emit a decoded frame.
pub const EMIT_DECODED_FRAME: FourCc = FourCc::new(*b"Demt");
/// `Dfub`: output buffers let go of unemitted.
pub const FREE_UNUSED_PIXEL_BUFFERS: FourCc = FourCc::new(*b"Dfub");
/// `TDrs`: what a tile session's output buffers are to have, and the tiles it decodes.
pub const SET_TILE_DECODE_REQUIREMENTS: FourCc = FourCc::new(*b"TDrs");
/// `TDem`: emit a decoded tile.
pub const EMIT_DECODED_TILE: FourCc = FourCc::new(*b"TDem");

/// `,til`: a tile's identifier, `=s64`.
pub const TILE: FourCc = FourCc::new(*b",til");
/// `,tco`: the first column and row of the tile's picture that land, `=32p`.
pub const TILE_SOURCE_ORIGIN: FourCc = FourCc::new(*b",tco");
/// `,tcd`: the columns and rows of the tile's picture that land, `=32s`.
pub const TILE_SOURCE_SIZE: FourCc = FourCc::new(*b",tcd");
/// `,obp`: where in the output buffer they land, `=32p`.
pub const TILE_OUTPUT_POINT: FourCc = FourCc::new(*b",obp");
/// `,uiu`: a tile's output buffer's UUID, `=uui`.
pub const TILE_BUFFER_UUID: FourCc = FourCc::new(*b",uiu");
/// `,cba`: a tile session's output buffer attributes, `=pls`.
pub const TILE_BUFFER_ATTRIBUTES: FourCc = FourCc::new(*b",cba");
/// `,trd`: a tile session's tile requirements, `=pls`.
pub const TILE_REQUIREMENTS: FourCc = FourCc::new(*b",trd");

/// `,fds`: a format description, `=fds`.
pub const FORMAT_DESCRIPTION: FourCc = FourCc::new(*b",fds");
/// `,blu`: the guest's buffer pool, `=s32`.
pub const GUEST_POOL: FourCc = FourCc::new(*b",blu");
/// `,frm`: a frame's identifier, `=s64`.
pub const FRAME: FourCc = FourCc::new(*b",frm");
/// `,sbf`: a sample buffer, `=sbf`.
pub const SAMPLE_BUFFER: FourCc = FourCc::new(*b",sbf");
/// `,dfl`: the decode flags, `=u32`.
pub const DECODE_FLAGS: FourCc = FourCc::new(*b",dfl");
/// `,inf`: the decode info flags, `=u32`.
pub const INFO_FLAGS: FourCc = FourCc::new(*b",inf");
/// `,uui`: a pixel buffer's UUID, `=uui`.
pub const PIXEL_BUFFER_UUID: FourCc = FourCc::new(*b",uui");
/// `,ui+`: pixel buffers' UUIDs, `=ui+`.
pub const PIXEL_BUFFER_UUIDS: FourCc = FourCc::new(*b",ui+");
/// `,pba`: pixel buffer attributes, `=pls`.
pub const PIXEL_BUFFER_ATTRIBUTES: FourCc = FourCc::new(*b",pba");
/// `,key`: a property's key, `=pls`.
pub const PROPERTY_KEY: FourCc = FourCc::new(*b",key");
/// `,val`: a property's value, `=pls`.
pub const PROPERTY_VALUE: FourCc = FourCc::new(*b",val");
/// `,sup`: the supported properties, `=pls`.
pub const SUPPORTED_PROPERTIES: FourCc = FourCc::new(*b",sup");
/// `,pro`: properties, `=pls`.
pub const PROPERTIES: FourCc = FourCc::new(*b",pro");
/// `,can`: whether the decoder goes on with a format description, `=s32`.
pub const CAN_ACCEPT: FourCc = FourCc::new(*b",can");

/// `,cid`: the encoder the guest asks for, its `CMClassImplementationID`, `=pls`.
pub const CODEC_ID: FourCc = FourCc::new(*b",cid");
/// `,gin`: the guest's info, `=pls`.
pub const GUEST_INFO: FourCc = FourCc::new(*b",gin");
/// `Epba`: the attributes the guest's source buffers are to have.
pub const SET_SOURCE_PIXEL_BUFFER_ATTRIBUTES: FourCc = FourCc::new(*b"Epba");
/// `Efds`: ask the guest to make the stream's format description.
pub const CREATE_VIDEO_FORMAT_DESCRIPTION: FourCc = FourCc::new(*b"Efds");
/// `Eemt`: emit an encoded frame.
pub const EMIT_ENCODED_FRAME: FourCc = FourCc::new(*b"Eemt");
/// `,vdi`: the source frames' dimensions, `=wxh`.
pub const DIMENSIONS: FourCc = FourCc::new(*b",vdi");
/// `,pts`: a presentation time stamp, `=tim`.
pub const PRESENTATION_TIME: FourCc = FourCc::new(*b",pts");
/// `,dur`: a duration, `=tim`.
pub const DURATION: FourCc = FourCc::new(*b",dur");
/// `,fpr`: a frame's properties, `=pls`.
pub const FRAME_PROPERTIES: FourCc = FourCc::new(*b",fpr");
/// `,pat`: a source pixel buffer's attachments, `=pls`.
pub const PIXEL_BUFFER_ATTACHMENTS: FourCc = FourCc::new(*b",pat");
/// `,efl`: the encode info flags, `=u32`.
pub const ENCODE_INFO_FLAGS: FourCc = FourCc::new(*b",efl");
/// `,wdt`: a width, `=s32`.
pub const WIDTH: FourCc = FourCc::new(*b",wdt");
/// `,hgt`: a height, `=s32`.
pub const HEIGHT: FourCc = FourCc::new(*b",hgt");
/// `,ext`: a format description's extensions, `=pls`.
pub const EXTENSIONS: FourCc = FourCc::new(*b",ext");
/// `=fds`: the format description the guest made, as an ImageDescription.
pub const CREATED_FORMAT_DESCRIPTION: FourCc = FourCc::new(*b"=fds");
