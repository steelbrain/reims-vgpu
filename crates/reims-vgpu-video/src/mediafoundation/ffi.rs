//! Media Foundation's binding, as much of it as an encoder takes: `mfplat.dll`'s functions, found
//! at run time as the crate's other libraries are ([`Api`]), and its interfaces' methods, called
//! through their vtables ([`crate::com`]) at the indices the Windows SDK's headers give them
//! (MSYS2 CLANG64's `mfobjects.h`, `mftransform.h`, `mfidl.h` and `icodecapi.h`).

use std::ffi::c_void;
use std::ptr::{NonNull, null_mut};
use std::sync::OnceLock;

use crate::com::{Com, Guid, Hresult, check, guid, system_function};

/// `MF_VERSION`: Windows 7's and later's.
const MF_VERSION: u32 = 0x0002_0070;
/// `MFSTARTUP_FULL`.
const MFSTARTUP_FULL: u32 = 0;

/// `MF_E_NO_EVENTS_AVAILABLE`.
pub(super) const NO_EVENTS_AVAILABLE: Hresult = 0xc00d_3e80_u32.cast_signed();
/// `MF_E_TRANSFORM_STREAM_CHANGE`.
pub(super) const TRANSFORM_STREAM_CHANGE: Hresult = 0xc00d_6d61_u32.cast_signed();

const IID_IMF_TRANSFORM: Guid = guid(
    0xbf94_c121,
    0x5b05,
    0x4e6f,
    [0x80, 0x00, 0xba, 0x59, 0x89, 0x61, 0x41, 0x4d],
);
pub(super) const IID_IMF_MEDIA_EVENT_GENERATOR: Guid = guid(
    0x2cd0_bd52,
    0xbcd5,
    0x4b89,
    [0xb6, 0x2c, 0xea, 0xdc, 0x0c, 0x03, 0x1e, 0x7d],
);
pub(super) const IID_IMF_SHUTDOWN: Guid = guid(
    0x97ec_2ea4,
    0x0e42,
    0x4937,
    [0x97, 0xac, 0x9d, 0x6d, 0x32, 0x88, 0x24, 0xe1],
);
pub(super) const IID_ICODEC_API: Guid = guid(
    0x901d_b4c7,
    0x31ce,
    0x41a2,
    [0x85, 0xdc, 0x8f, 0xa0, 0xbf, 0x41, 0xb8, 0xda],
);

const MFT_CATEGORY_VIDEO_ENCODER: Guid = guid(
    0xf79e_ac7d,
    0xe545,
    0x4387,
    [0xbd, 0xee, 0xd6, 0x47, 0xd7, 0xbd, 0xe4, 0x2a],
);
const MFT_ENUM_ADAPTER_LUID: Guid = guid(
    0x1d39_518c,
    0xe220,
    0x4da8,
    [0xa0, 0x7f, 0xba, 0x17, 0x25, 0x52, 0xd6, 0xb1],
);
const MFT_FRIENDLY_NAME: Guid = guid(
    0x314f_fbae,
    0x5b41,
    0x4c95,
    [0x9c, 0x19, 0x4e, 0x7d, 0x58, 0x6f, 0xac, 0xe3],
);
/// `MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER`.
const HARDWARE_SORTED: u32 = 0x04 | 0x40;

// An encoder's own attributes.
pub(super) const TRANSFORM_ASYNC: Guid = guid(
    0xf81a_699a,
    0x649a,
    0x497d,
    [0x8c, 0x73, 0x29, 0xf8, 0xfe, 0xd6, 0xad, 0x7a],
);
pub(super) const TRANSFORM_ASYNC_UNLOCK: Guid = guid(
    0xe566_6d6b,
    0x3422,
    0x4eb6,
    [0xa4, 0x21, 0xda, 0x7d, 0xb1, 0xf8, 0xe2, 0x07],
);

// A media type's attributes, and their values.
pub(super) const MT_MAJOR_TYPE: Guid = guid(
    0x48eb_a18e,
    0xf8c9,
    0x4687,
    [0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f],
);
pub(super) const MT_SUBTYPE: Guid = guid(
    0xf7e3_4c9a,
    0x42e8,
    0x4714,
    [0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5],
);
pub(super) const MT_AVG_BITRATE: Guid = guid(
    0x2033_2624,
    0xfb0d,
    0x4d9e,
    [0xbd, 0x0d, 0xcb, 0xf6, 0x78, 0x6c, 0x10, 0x2e],
);
pub(super) const MT_INTERLACE_MODE: Guid = guid(
    0xe272_4bb8,
    0xe676,
    0x4806,
    [0xb4, 0xb2, 0xa8, 0xd6, 0xef, 0xb4, 0x4c, 0xcd],
);
pub(super) const MT_FRAME_SIZE: Guid = guid(
    0x1652_c33d,
    0xd6b2,
    0x4012,
    [0xb8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xa3, 0x7d],
);
pub(super) const MT_FRAME_RATE: Guid = guid(
    0xc459_a2e8,
    0x3d2c,
    0x4e44,
    [0xb1, 0x32, 0xfe, 0xe5, 0x15, 0x6c, 0x7b, 0xb0],
);
pub(super) const MT_PIXEL_ASPECT_RATIO: Guid = guid(
    0xc637_6a1e,
    0x8d0a,
    0x4027,
    [0xbe, 0x45, 0x6d, 0x9a, 0x0a, 0xd3, 0x9b, 0xb6],
);
pub(super) const MT_MPEG2_PROFILE: Guid = guid(
    0xad76_a80b,
    0x2d5c,
    0x4e0b,
    [0xb3, 0x75, 0x64, 0xe5, 0x20, 0x13, 0x70, 0x36],
);
pub(super) const MT_MPEG2_LEVEL: Guid = guid(
    0x96f6_6574,
    0x11c5,
    0x4015,
    [0x86, 0x66, 0xbf, 0xf5, 0x16, 0x43, 0x6d, 0xa7],
);
/// `MFMediaType_Video`.
pub(super) const VIDEO: Guid = fourcc(b"vids");
/// `MFVideoFormat_NV12`.
pub(super) const NV12: Guid = fourcc(b"NV12");
/// `MFVideoFormat_H264`.
pub(super) const H264: Guid = fourcc(b"H264");
/// `MFVideoInterlace_Progressive`.
pub(super) const PROGRESSIVE: u32 = 2;

/// The media type GUID of a FourCC (`DEFINE_MEDIATYPE_GUID`).
const fn fourcc(code: &[u8; 4]) -> Guid {
    guid(
        u32::from_le_bytes(*code),
        0,
        0x10,
        [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
    )
}

// `ICodecAPI`'s settings.
pub(super) const RATE_CONTROL_MODE: Guid = guid(
    0x1c06_08e9,
    0x370c,
    0x4710,
    [0x8a, 0x58, 0xcb, 0x61, 0x81, 0xc4, 0x24, 0x23],
);
/// `eAVEncCommonRateControlMode_Quality`.
pub(super) const RATE_QUALITY: u32 = 3;
pub(super) const ENCODE_QP: Guid = guid(
    0x2cb5_696b,
    0x23fb,
    0x4ce1,
    [0xa0, 0xf9, 0xef, 0x5b, 0x90, 0xfd, 0x55, 0xca],
);
pub(super) const FORCE_KEY_FRAME: Guid = guid(
    0x398c_1b98,
    0x8353,
    0x475a,
    [0x9e, 0xf2, 0x8f, 0x26, 0x5d, 0x26, 0x03, 0x45],
);
pub(super) const LOW_LATENCY: Guid = guid(
    0x9c27_891a,
    0xed7a,
    0x40e1,
    [0x88, 0xe8, 0xb2, 0x27, 0x27, 0xa0, 0x24, 0xee],
);
pub(super) const B_PICTURES: Guid = guid(
    0x8d39_0aac,
    0xdc5c,
    0x4200,
    [0xb5, 0x7f, 0x81, 0x4d, 0x04, 0xba, 0xba, 0xb2],
);
pub(super) const GOP_SIZE: Guid = guid(
    0x95f3_1b26,
    0x95a4,
    0x41aa,
    [0x93, 0x03, 0x24, 0x6a, 0x7f, 0xc6, 0xee, 0xf1],
);
pub(super) const CABAC: Guid = guid(
    0xee6c_ad62,
    0xd305,
    0x4248,
    [0xa5, 0x0e, 0xe1, 0xb2, 0x55, 0xf7, 0xca, 0xf8],
);
/// 0 the fastest, 100 the best.
pub(super) const QUALITY_VS_SPEED: Guid = guid(
    0x9833_2df8,
    0x03cd,
    0x476b,
    [0x89, 0xfa, 0x3f, 0x9e, 0x44, 0x2d, 0xec, 0x9f],
);
/// The temporal layers of the stream.
pub(super) const TEMPORAL_LAYERS: Guid = guid(
    0x19ca_ebff,
    0xb74d,
    0x4cfd,
    [0x8c, 0x27, 0xc2, 0xf9, 0xd9, 0x7d, 0x5f, 0x52],
);
/// The temporal layer the QPs set after it are for.
pub(super) const SELECT_LAYER: Guid = guid(
    0xeb10_84f5,
    0x6aaa,
    0x4914,
    [0xbb, 0x2f, 0x61, 0x47, 0x22, 0x7f, 0x12, 0xe7],
);

// The vtable indices of the methods called (the SDK's `<interface>Vtbl` structures).
const ATTRIBUTES_GET_UINT32: usize = 7;
const ATTRIBUTES_GET_ALLOCATED_STRING: usize = 13;
const ATTRIBUTES_SET_UINT32: usize = 21;
const ATTRIBUTES_SET_UINT64: usize = 22;
const ATTRIBUTES_SET_GUID: usize = 24;
const ATTRIBUTES_SET_BLOB: usize = 26;
const ACTIVATE_ACTIVATE_OBJECT: usize = 33;
const EVENT_GET_TYPE: usize = 33;
const EVENT_GET_STATUS: usize = 35;
const GENERATOR_GET_EVENT: usize = 3;
const SAMPLE_SET_SAMPLE_TIME: usize = 36;
const SAMPLE_SET_SAMPLE_DURATION: usize = 38;
const SAMPLE_CONVERT_TO_CONTIGUOUS_BUFFER: usize = 41;
const SAMPLE_ADD_BUFFER: usize = 42;
const BUFFER_LOCK: usize = 3;
const BUFFER_UNLOCK: usize = 4;
const BUFFER_SET_CURRENT_LENGTH: usize = 6;
const SHUTDOWN_SHUTDOWN: usize = 3;
const TRANSFORM_GET_STREAM_IDS: usize = 5;
const TRANSFORM_GET_OUTPUT_STREAM_INFO: usize = 7;
const TRANSFORM_GET_ATTRIBUTES: usize = 8;
const TRANSFORM_GET_OUTPUT_AVAILABLE_TYPE: usize = 14;
const TRANSFORM_SET_INPUT_TYPE: usize = 15;
const TRANSFORM_SET_OUTPUT_TYPE: usize = 16;
const TRANSFORM_PROCESS_MESSAGE: usize = 23;
const TRANSFORM_PROCESS_INPUT: usize = 24;
const TRANSFORM_PROCESS_OUTPUT: usize = 25;
/// `MFT_SET_TYPE_TEST_ONLY`: whether a type would be taken, which is not set.
const SET_TYPE_TEST_ONLY: u32 = 1;
const CODEC_API_SET_VALUE: usize = 9;

/// `MFT_REGISTER_TYPE_INFO`.
#[repr(C)]
struct RegisterTypeInfo {
    major: Guid,
    subtype: Guid,
}

/// `MFT_OUTPUT_STREAM_INFO`.
#[repr(C)]
#[derive(Default)]
struct OutputStreamInfo {
    flags: u32,
    size: u32,
    alignment: u32,
}

/// `MFT_OUTPUT_STREAM_PROVIDES_SAMPLES | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES`.
const PROVIDES_SAMPLES: u32 = 0x100 | 0x200;

/// `MFT_OUTPUT_DATA_BUFFER`.
#[repr(C)]
struct OutputDataBuffer {
    stream: u32,
    sample: *mut c_void,
    status: u32,
    events: *mut c_void,
}

/// `VARIANT`, 24 bytes, its value one of the scalars [`Value`] names, at 8.
#[repr(C)]
struct Variant {
    vt: u16,
    reserved: [u16; 3],
    value: u64,
    rest: u64,
}

/// What a codec setting is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Value {
    /// `VT_UI4`.
    U32(u32),
    /// `VT_UI8`.
    U64(u64),
    /// `VT_BOOL`: `VARIANT_TRUE` is -1 of 16 bits.
    Bool(bool),
}

impl Value {
    fn variant(self) -> Variant {
        let (vt, value) = match self {
            Self::U32(v) => (19, u64::from(v)),
            Self::U64(v) => (21, v),
            Self::Bool(v) => (11, if v { 0xffff } else { 0 }),
        };
        Variant {
            vt,
            reserved: [0; 3],
            value,
            rest: 0,
        }
    }
}

/// `MFT_MESSAGE_TYPE`'s messages the encoder is sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Message {
    CommandFlush = 0,
    NotifyBeginStreaming = 0x1000_0000,
    NotifyEndStreaming = 0x1000_0001,
    NotifyEndOfStream = 0x1000_0002,
    NotifyStartOfStream = 0x1000_0003,
}

/// An asynchronous transform's event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Event {
    /// `METransformNeedInput`: it takes one more input.
    NeedInput,
    /// `METransformHaveOutput`: one output is there to take.
    HaveOutput,
    /// Any other.
    Other,
}

type Startup = unsafe extern "system" fn(u32, u32) -> Hresult;
type Make = unsafe extern "system" fn(*mut *mut c_void) -> Hresult;
type MakeOfSize = unsafe extern "system" fn(*mut *mut c_void, u32) -> Hresult;
type MakeMemoryBuffer = unsafe extern "system" fn(u32, *mut *mut c_void) -> Hresult;
type Enum2 = unsafe extern "system" fn(
    Guid,
    u32,
    *const RegisterTypeInfo,
    *const RegisterTypeInfo,
    *mut c_void,
    *mut *mut *mut c_void,
    *mut u32,
) -> Hresult;
type IncrementMtaUsage = unsafe extern "system" fn(*mut *mut c_void) -> Hresult;
type TaskMemFree = unsafe extern "system" fn(*mut c_void);

/// Media Foundation, started once a process and never shut down, on any thread: the process's
/// multithreaded apartment is held for good (`CoIncrementMTAUsage`), and a thread that joined no
/// apartment of its own, as the library's do not, is in it.
pub(super) struct Api {
    make_media_type: Make,
    make_sample: Make,
    make_attributes: MakeOfSize,
    make_memory_buffer: MakeMemoryBuffer,
    enum2: Enum2,
    free: TaskMemFree,
}

impl Api {
    /// The process's; why it has none where Windows has no Media Foundation, as its N editions
    /// have none.
    pub(super) fn get() -> Result<&'static Api, String> {
        static API: OnceLock<Result<Api, String>> = OnceLock::new();
        API.get_or_init(Api::load).as_ref().map_err(Clone::clone)
    }

    fn load() -> Result<Api, String> {
        let mf = |name| system_function("mfplat.dll", name);
        let ole = |name| system_function("ole32.dll", name);
        // SAFETY: each is the function its name exports, of its signature in the SDK's headers.
        let (startup, mta, api) = unsafe {
            use std::mem::transmute;
            (
                transmute::<NonNull<c_void>, Startup>(mf(c"MFStartup")?),
                transmute::<NonNull<c_void>, IncrementMtaUsage>(ole(c"CoIncrementMTAUsage")?),
                Api {
                    make_media_type: transmute::<NonNull<c_void>, Make>(mf(c"MFCreateMediaType")?),
                    make_sample: transmute::<NonNull<c_void>, Make>(mf(c"MFCreateSample")?),
                    make_attributes: transmute::<NonNull<c_void>, MakeOfSize>(mf(
                        c"MFCreateAttributes",
                    )?),
                    make_memory_buffer: transmute::<NonNull<c_void>, MakeMemoryBuffer>(mf(
                        c"MFCreateMemoryBuffer",
                    )?),
                    enum2: transmute::<NonNull<c_void>, Enum2>(mf(c"MFTEnum2")?),
                    free: transmute::<NonNull<c_void>, TaskMemFree>(ole(c"CoTaskMemFree")?),
                },
            )
        };
        let mut cookie = null_mut();
        // SAFETY: the cookie is written; it is not given back, so the apartment stays.
        check("CoIncrementMTAUsage", unsafe { mta(&mut cookie) })?;
        // SAFETY: a call of two numbers.
        check("MFStartup", unsafe { startup(MF_VERSION, MFSTARTUP_FULL) })?;
        Ok(api)
    }

    /// The H.264 encoders a GPU's driver gives Windows for the DXGI adapter of `luid`, from NV12,
    /// the first the one Windows would take.
    pub(super) fn h264_encoders(&self, luid: [u8; 8]) -> Result<Vec<Activate>, String> {
        let attributes = {
            let mut out = null_mut();
            // SAFETY: writes the attributes it makes.
            let result = unsafe { (self.make_attributes)(&mut out, 1) };
            Attributes(Com::made("MFCreateAttributes", result, out)?)
        };
        attributes.set_blob(&MFT_ENUM_ADAPTER_LUID, &luid)?;
        let (from, to) = (
            RegisterTypeInfo {
                major: VIDEO,
                subtype: NV12,
            },
            RegisterTypeInfo {
                major: VIDEO,
                subtype: H264,
            },
        );
        let (mut found, mut count) = (null_mut(), 0);
        // SAFETY: the types and attributes are read, and an array of `count` activation objects
        // is written, allocated for the caller to free, each with a reference of the caller's.
        let result = unsafe {
            (self.enum2)(
                MFT_CATEGORY_VIDEO_ENCODER,
                HARDWARE_SORTED,
                &from,
                &to,
                attributes.0.raw(),
                &mut found,
                &mut count,
            )
        };
        check("MFTEnum2", result)?;
        let mut encoders = Vec::new();
        if !found.is_null() {
            for i in 0..usize::try_from(count).unwrap_or(0) {
                // SAFETY: `found` holds `count` objects (above), each taken once.
                let one = unsafe { *found.add(i) };
                encoders.extend(Com::made("MFTEnum2", 0, one).ok().map(Activate));
            }
            // SAFETY: the array is the caller's to free, and its objects were taken.
            unsafe { (self.free)(found.cast()) };
        }
        Ok(encoders)
    }

    /// A media type of video of `subtype`.
    pub(super) fn media_type(&self, subtype: &Guid) -> Result<Attributes, String> {
        let mut out = null_mut();
        // SAFETY: writes the media type it makes.
        let result = unsafe { (self.make_media_type)(&mut out) };
        let made = Attributes(Com::made("MFCreateMediaType", result, out)?);
        made.set_guid(&MT_MAJOR_TYPE, &VIDEO)?;
        made.set_guid(&MT_SUBTYPE, subtype)?;
        Ok(made)
    }

    /// A sample of one buffer of `length` bytes in the CPU's memory.
    pub(super) fn sample(&self, length: u32) -> Result<Filled, String> {
        let buffer = {
            let mut out = null_mut();
            // SAFETY: writes the buffer it makes.
            let result = unsafe { (self.make_memory_buffer)(length, &mut out) };
            Buffer(Com::made("MFCreateMemoryBuffer", result, out)?)
        };
        let mut out = null_mut();
        // SAFETY: writes the sample it makes.
        let result = unsafe { (self.make_sample)(&mut out) };
        let sample = Sample(Com::made("MFCreateSample", result, out)?);
        // SAFETY: `IMFSample::AddBuffer` takes a buffer, which it holds.
        check("AddBuffer", unsafe {
            let add: unsafe extern "system" fn(*mut c_void, *mut c_void) -> Hresult =
                sample.0.method(SAMPLE_ADD_BUFFER);
            add(sample.0.raw(), buffer.0.raw())
        })?;
        Ok(Filled { sample, buffer })
    }

    /// The name an encoder's activation object gives it, for the log; empty where it gives none.
    pub(super) fn name(&self, encoder: &Activate) -> String {
        let (mut text, mut length) = (null_mut::<u16>(), 0u32);
        // SAFETY: `IMFAttributes::GetAllocatedString` writes a string of `length` units, allocated
        // for the caller to free, where it succeeds.
        let result = unsafe {
            let get: unsafe extern "system" fn(
                *mut c_void,
                *const Guid,
                *mut *mut u16,
                *mut u32,
            ) -> Hresult = encoder.0.method(ATTRIBUTES_GET_ALLOCATED_STRING);
            get(encoder.0.raw(), &MFT_FRIENDLY_NAME, &mut text, &mut length)
        };
        if result < 0 || text.is_null() {
            return String::new();
        }
        let length = usize::try_from(length).unwrap_or(0);
        // SAFETY: as above.
        unsafe {
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, length));
            (self.free)(text.cast());
            name
        }
    }
}

/// An `IMFActivate`: what makes an encoder.
pub(super) struct Activate(Com);

impl Activate {
    pub(super) fn activate(&self) -> Result<Transform, String> {
        let mut out = null_mut();
        // SAFETY: `IMFActivate::ActivateObject` writes the interface of the IID.
        let result = unsafe {
            let activate: unsafe extern "system" fn(
                *mut c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult = self.0.method(ACTIVATE_ACTIVATE_OBJECT);
            activate(self.0.raw(), &IID_IMF_TRANSFORM, &mut out)
        };
        Com::made("ActivateObject", result, out).map(Transform)
    }
}

/// An `IMFAttributes`: an encoder's own, or a media type, which is one.
pub(super) struct Attributes(Com);

impl Attributes {
    pub(super) fn get_u32(&self, key: &Guid) -> Option<u32> {
        let mut value = 0;
        // SAFETY: `IMFAttributes::GetUINT32` writes the value where it is there.
        let result = unsafe {
            let get: unsafe extern "system" fn(*mut c_void, *const Guid, *mut u32) -> Hresult =
                self.0.method(ATTRIBUTES_GET_UINT32);
            get(self.0.raw(), key, &mut value)
        };
        (result >= 0).then_some(value)
    }

    pub(super) fn set_u32(&self, key: &Guid, value: u32) -> Result<(), String> {
        // SAFETY: `IMFAttributes::SetUINT32` takes the key and a value.
        check("SetUINT32", unsafe {
            let set: unsafe extern "system" fn(*mut c_void, *const Guid, u32) -> Hresult =
                self.0.method(ATTRIBUTES_SET_UINT32);
            set(self.0.raw(), key, value)
        })
    }

    /// A pair of numbers, as a size's width and height or a ratio are kept: the first in the
    /// upper half of 64 bits.
    pub(super) fn set_pair(&self, key: &Guid, first: u32, second: u32) -> Result<(), String> {
        let value = u64::from(first) << 32 | u64::from(second);
        // SAFETY: `IMFAttributes::SetUINT64` takes the key and a value.
        check("SetUINT64", unsafe {
            let set: unsafe extern "system" fn(*mut c_void, *const Guid, u64) -> Hresult =
                self.0.method(ATTRIBUTES_SET_UINT64);
            set(self.0.raw(), key, value)
        })
    }

    fn set_guid(&self, key: &Guid, value: &Guid) -> Result<(), String> {
        // SAFETY: `IMFAttributes::SetGUID` reads both.
        check("SetGUID", unsafe {
            let set: unsafe extern "system" fn(*mut c_void, *const Guid, *const Guid) -> Hresult =
                self.0.method(ATTRIBUTES_SET_GUID);
            set(self.0.raw(), key, value)
        })
    }

    fn set_blob(&self, key: &Guid, value: &[u8]) -> Result<(), String> {
        let length = u32::try_from(value.len()).map_err(|_| "a blob past 4 GiB")?;
        // SAFETY: `IMFAttributes::SetBlob` copies `length` bytes of `value`.
        check("SetBlob", unsafe {
            let set: unsafe extern "system" fn(
                *mut c_void,
                *const Guid,
                *const u8,
                u32,
            ) -> Hresult = self.0.method(ATTRIBUTES_SET_BLOB);
            set(self.0.raw(), key, value.as_ptr(), length)
        })
    }
}

/// An `IMFMediaBuffer`.
struct Buffer(Com);

impl Buffer {
    /// Its bytes given to `then` under its lock: `of` bytes of them, which its length is then set
    /// to, or as many as its length says.
    fn with<R>(&self, then: impl FnOnce(&mut [u8]) -> R, of: Option<u32>) -> Result<R, String> {
        let (mut at, mut most, mut length) = (null_mut::<u8>(), 0u32, 0u32);
        // SAFETY: `IMFMediaBuffer::Lock` writes where its bytes lie, how many it holds and its
        // length.
        check("a buffer's Lock", unsafe {
            let lock: unsafe extern "system" fn(
                *mut c_void,
                *mut *mut u8,
                *mut u32,
                *mut u32,
            ) -> Hresult = self.0.method(BUFFER_LOCK);
            lock(self.0.raw(), &mut at, &mut most, &mut length)
        })?;
        let length = of.unwrap_or(length).min(most);
        let answer = if at.is_null() {
            then(&mut [])
        } else {
            // SAFETY: the lock gives the buffer's `most` bytes to this call until the unlock.
            then(unsafe {
                std::slice::from_raw_parts_mut(at, usize::try_from(length).unwrap_or(0))
            })
        };
        // SAFETY: `IMFMediaBuffer::Unlock` takes nothing, and `SetCurrentLength` a length within
        // the buffer.
        unsafe {
            let unlock: unsafe extern "system" fn(*mut c_void) -> Hresult =
                self.0.method(BUFFER_UNLOCK);
            check("a buffer's Unlock", unlock(self.0.raw()))?;
            if of.is_some() {
                let set: unsafe extern "system" fn(*mut c_void, u32) -> Hresult =
                    self.0.method(BUFFER_SET_CURRENT_LENGTH);
                check("SetCurrentLength", set(self.0.raw(), length))?;
            }
        }
        Ok(answer)
    }
}

/// An `IMFSample`.
pub(super) struct Sample(Com);

impl Sample {
    /// Its place and its duration, in 100 ns.
    pub(super) fn set_time(&self, at: i64, duration: i64) -> Result<(), String> {
        for (method, value) in [
            (SAMPLE_SET_SAMPLE_TIME, at),
            (SAMPLE_SET_SAMPLE_DURATION, duration),
        ] {
            // SAFETY: both take one 64-bit number.
            check("a sample's time", unsafe {
                let set: unsafe extern "system" fn(*mut c_void, i64) -> Hresult =
                    self.0.method(method);
                set(self.0.raw(), value)
            })?;
        }
        Ok(())
    }

    /// Its bytes, given to `then`.
    pub(super) fn read<R>(&self, then: impl FnOnce(&[u8]) -> R) -> Result<R, String> {
        let mut out = null_mut();
        // SAFETY: `IMFSample::ConvertToContiguousBuffer` writes a buffer of all its bytes.
        let result = unsafe {
            let convert: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> Hresult =
                self.0.method(SAMPLE_CONVERT_TO_CONTIGUOUS_BUFFER);
            convert(self.0.raw(), &mut out)
        };
        Buffer(Com::made("ConvertToContiguousBuffer", result, out)?).with(|bytes| then(bytes), None)
    }
}

/// A sample with its one buffer, which we write ([`Api::sample`]).
pub(super) struct Filled {
    pub(super) sample: Sample,
    buffer: Buffer,
}

impl Filled {
    /// Its first `length` bytes, which its length is then set to, given to `then`.
    pub(super) fn write<R>(
        &self,
        length: u32,
        then: impl FnOnce(&mut [u8]) -> R,
    ) -> Result<R, String> {
        self.buffer.with(then, Some(length))
    }

    /// Whether no one but us holds it: an encoder given it holds the sample or its buffer until it
    /// has read the picture.
    pub(super) fn is_ours(&self) -> bool {
        self.sample.0.references_beside_ours() == 0 && self.buffer.0.references_beside_ours() == 1
    }
}

/// What an encoder answered an ask for its output.
pub(super) enum Output {
    /// An access unit.
    Sample(Sample),
    /// `MF_E_TRANSFORM_STREAM_CHANGE`: its output type changed, and is to be set again.
    StreamChange,
}

/// An `IMFTransform`: an encoder.
pub(super) struct Transform(pub(super) Com);

impl Transform {
    pub(super) fn attributes(&self) -> Result<Attributes, String> {
        let mut out = null_mut();
        // SAFETY: `IMFTransform::GetAttributes` writes its attributes.
        let result = unsafe {
            let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> Hresult =
                self.0.method(TRANSFORM_GET_ATTRIBUTES);
            get(self.0.raw(), &mut out)
        };
        Com::made("a transform's GetAttributes", result, out).map(Attributes)
    }

    /// Its input's and its output's stream ids, 0 where it names none.
    pub(super) fn stream_ids(&self) -> (u32, u32) {
        let (mut input, mut output) = (0, 0);
        // SAFETY: `IMFTransform::GetStreamIDs` writes one id each, or fails where the ids are 0
        // and up.
        let result = unsafe {
            let get: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *mut u32,
                u32,
                *mut u32,
            ) -> Hresult = self.0.method(TRANSFORM_GET_STREAM_IDS);
            get(self.0.raw(), 1, &mut input, 1, &mut output)
        };
        if result < 0 { (0, 0) } else { (input, output) }
    }

    pub(super) fn set_output_type(&self, stream: u32, to: &Attributes) -> Result<(), String> {
        self.set_type(TRANSFORM_SET_OUTPUT_TYPE, "SetOutputType", stream, to, 0)
    }

    /// Whether it would take `to` for its output, which it is not set to.
    pub(super) fn takes_output_type(&self, stream: u32, to: &Attributes) -> bool {
        self.set_type(
            TRANSFORM_SET_OUTPUT_TYPE,
            "SetOutputType",
            stream,
            to,
            SET_TYPE_TEST_ONLY,
        )
        .is_ok()
    }

    pub(super) fn set_input_type(&self, stream: u32, to: &Attributes) -> Result<(), String> {
        self.set_type(TRANSFORM_SET_INPUT_TYPE, "SetInputType", stream, to, 0)
    }

    fn set_type(
        &self,
        method: usize,
        what: &str,
        stream: u32,
        to: &Attributes,
        flags: u32,
    ) -> Result<(), String> {
        // SAFETY: both methods take a stream, a media type and flags, 0 for a set.
        check(what, unsafe {
            let set: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> Hresult =
                self.0.method(method);
            set(self.0.raw(), stream, to.0.raw(), flags)
        })
    }

    /// The output type it offers first, set again after [`Output::StreamChange`].
    pub(super) fn take_new_output_type(&self, stream: u32) -> Result<(), String> {
        let mut out = null_mut();
        // SAFETY: `IMFTransform::GetOutputAvailableType` writes the type at index 0.
        let result = unsafe {
            let get: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> Hresult =
                self.0.method(TRANSFORM_GET_OUTPUT_AVAILABLE_TYPE);
            get(self.0.raw(), stream, 0, &mut out)
        };
        let offered = Attributes(Com::made("GetOutputAvailableType", result, out)?);
        self.set_output_type(stream, &offered)
    }

    pub(super) fn message(&self, message: Message) -> Result<(), String> {
        // SAFETY: `IMFTransform::ProcessMessage` takes a message and its parameter, none for
        // these.
        check("ProcessMessage", unsafe {
            let process: unsafe extern "system" fn(*mut c_void, Message, usize) -> Hresult =
                self.0.method(TRANSFORM_PROCESS_MESSAGE);
            process(self.0.raw(), message, 0)
        })
    }

    pub(super) fn input(&self, stream: u32, sample: &Sample) -> Result<(), String> {
        // SAFETY: `IMFTransform::ProcessInput` takes a stream, a sample, which it holds while it
        // needs it, and no flags.
        check("ProcessInput", unsafe {
            let process: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> Hresult =
                self.0.method(TRANSFORM_PROCESS_INPUT);
            process(self.0.raw(), stream, sample.0.raw(), 0)
        })
    }

    /// The output it said is there (`Event::HaveOutput`).
    pub(super) fn output(&self, api: &Api, stream: u32) -> Result<Output, String> {
        let mut info = OutputStreamInfo::default();
        // SAFETY: `IMFTransform::GetOutputStreamInfo` writes the stream's.
        check("GetOutputStreamInfo", unsafe {
            let get: unsafe extern "system" fn(*mut c_void, u32, *mut OutputStreamInfo) -> Hresult =
                self.0.method(TRANSFORM_GET_OUTPUT_STREAM_INFO);
            get(self.0.raw(), stream, &mut info)
        })?;
        // A sample of ours where the encoder gives none of its own.
        let ours = if info.flags & PROVIDES_SAMPLES == 0 {
            Some(api.sample(info.size.max(1))?.sample)
        } else {
            None
        };
        let mut data = OutputDataBuffer {
            stream,
            sample: ours.as_ref().map_or(null_mut(), |sample| sample.0.raw()),
            status: 0,
            events: null_mut(),
        };
        let mut status = 0u32;
        // SAFETY: `IMFTransform::ProcessOutput` takes one buffer, whose sample it writes, ours or
        // one it gives, with a reference of the caller's, and writes a status.
        let result = unsafe {
            let process: unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                *mut OutputDataBuffer,
                *mut u32,
            ) -> Hresult = self.0.method(TRANSFORM_PROCESS_OUTPUT);
            process(self.0.raw(), 0, 1, &mut data, &mut status)
        };
        // Events it gives with the output are the caller's to let go of.
        drop(Com::made("events", 0, data.events));
        let given = match ours {
            Some(ours) => Ok(ours),
            None => Com::made("ProcessOutput", 0, data.sample).map(Sample),
        };
        if result == TRANSFORM_STREAM_CHANGE {
            return Ok(Output::StreamChange);
        }
        check("ProcessOutput", result)?;
        given.map(Output::Sample)
    }
}

/// The next event of `generator`, an `IMFMediaEventGenerator`; `None` where there is none yet, and
/// `Err` where the event says the transform failed.
pub(super) fn next_event(generator: &Com) -> Result<Option<Event>, String> {
    /// `MF_EVENT_FLAG_NO_WAIT`.
    const NO_WAIT: u32 = 1;
    let mut out = null_mut();
    // SAFETY: `IMFMediaEventGenerator::GetEvent` writes the event where there is one.
    let result = unsafe {
        let get: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult =
            generator.method(GENERATOR_GET_EVENT);
        get(generator.raw(), NO_WAIT, &mut out)
    };
    if result == NO_EVENTS_AVAILABLE {
        return Ok(None);
    }
    let event = Com::made("GetEvent", result, out)?;
    let (mut kind, mut status) = (0u32, 0);
    // SAFETY: `IMFMediaEvent::GetType` and `GetStatus` each write one number.
    unsafe {
        let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) -> Hresult =
            event.method(EVENT_GET_TYPE);
        let get_status: unsafe extern "system" fn(*mut c_void, *mut Hresult) -> Hresult =
            event.method(EVENT_GET_STATUS);
        check("an event's GetType", get_type(event.raw(), &mut kind))?;
        check("an event's GetStatus", get_status(event.raw(), &mut status))?;
    }
    check("the encoder", status)?;
    Ok(Some(match kind {
        601 => Event::NeedInput,
        602 => Event::HaveOutput,
        _ => Event::Other,
    }))
}

/// Sets `setting` of `codec_api`, an `ICodecAPI`, to `value`.
pub(super) fn set_codec(codec_api: &Com, setting: &Guid, value: Value) -> Result<(), String> {
    let value = value.variant();
    // SAFETY: `ICodecAPI::SetValue` reads the setting's name and its value.
    check("a codec setting", unsafe {
        let set: unsafe extern "system" fn(*mut c_void, *const Guid, *const Variant) -> Hresult =
            codec_api.method(CODEC_API_SET_VALUE);
        set(codec_api.raw(), setting, &value)
    })
}

/// Shuts `transform`'s own work down where it has any to shut down (`IMFShutdown`), as an
/// asynchronous transform is to be before its last reference goes.
pub(super) fn shut_down(transform: &Transform) {
    if let Ok(shutdown) = transform.0.query(&IID_IMF_SHUTDOWN, "IMFShutdown") {
        // SAFETY: `IMFShutdown::Shutdown` takes nothing.
        let _ = unsafe {
            let shut: unsafe extern "system" fn(*mut c_void) -> Hresult =
                shutdown.method(SHUTDOWN_SHUTDOWN);
            shut(shutdown.raw())
        };
    }
}

const _: () = {
    assert!(size_of::<Variant>() == 24 && size_of::<OutputDataBuffer>() == 32);
    assert!(size_of::<Guid>() == 16 && size_of::<RegisterTypeInfo>() == 32);
};
