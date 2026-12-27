//! Direct3D 11 on Windows: a picture's planes drawn from the pool texture it decoded into
//! (`Frame::texture`) into two textures of one plane each, which another device imports as
//! images of one plane ([`PlaneDraw`], [`PlaneTargets`]).
//!
//! A pool's texture is one NV12 or P010 resource of two planes, which Vulkan on the UHD 630
//! imports only as a whole (its plane views refused), while it imports a Direct3D 11 texture of
//! one plane exactly (measured 2026-11-19, Intel UHD 630, Vulkan driver 101.2145). So each
//! picture is drawn, once its decode is done, by the GPU into two textures of the native
//! Direct3D 11 device on the decode's adapter, shared by NT handle with no keyed mutex
//! (`D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE`): the luma as `R8_UNORM` (`R16_UNORM` for 10-bit samples) and the chroma's Cb and Cr samples packed into
//! one texel, `Cb | Cr << 8` as `R16_UINT` (`<< 16`, `R32_UINT`), which reads as `RG8Unorm`
//! (`RG16Unorm`) in a view of the same bits. The draws run on a Direct3D 11 device over a
//! Direct3D 12 device of ours (D3D11On12), the pools' own device (one a process and adapter,
//! `super::d3d12`), which wraps each pool texture's resource (`CreateWrappedResource`) rather
//! than open an NT handle of it, an open that would stay charged for good (`super::d3d12`), and
//! reads its luma through a view of `R8_UINT` (`R16_UINT`) and its chroma through one of
//! `R8G8_UNORM` (`R16G16_UNORM`), the plane's normalised view, which its pixel shader turns back
//! into the samples' codes exactly (`CHROMA_SHADER`): one triangle a plane over the crop's extent,
//! each pixel its texel from the crop's origin, so the targets hold what the CPU's copy writes, at
//! their first texel, and nothing past it. The DXGI_FORMAT page lists both the normalised and the
//! integer two-channel formats as an NV12 or P010 resource's chroma views. The chroma is read
//! through the normalised one: a driver whose read of a decoded pool texture's chroma through the
//! integer view (`R8G8_UINT`, `R16G16_UINT`) answered each 16 bytes of the plane as the same 16
//! bytes reordered, its Cb bytes first and then its Cr bytes (eight and eight at 8 bits; at 10,
//! four Cb samples and then four Cr), wrote striped chroma, while its luma through the integer
//! view (`R8_UINT`, `R16_UINT`) read right, at both depths and at every picture size logged, from
//! 480x270 up (read from two of a Windows host's diagnostic logs, an Intel Arc 140T on driver
//! 101.9150; not reproduced in the lab). Through the normalised view the same card's chroma read
//! right: its user saw no stripes on a build from abc5591f05, which reads the chroma so (reported
//! 2026-12-08).
//!
//! A picture's targets are made without the [`PlaneDraw`]'s lock, as both devices' methods are
//! free-threaded (neither is made single-threaded); the draws' device opens each by its NT handle
//! (`OpenSharedResource1`) at its make. A draw records its writes, then the immediate context's
//! signal of a fence after them, and submits both (`Flush`), under the lock; it then waits on
//! its caller's thread for the fence without the lock, so that another picture's draw is
//! recorded while the GPU writes. Once the wait returns the importer may read the targets: the
//! caller says so to it (`external_writes_done`). Nothing else orders the writes before the
//! reads: the context's signal, the fence's wait and then the importer's acquire do, and no
//! device takes a keyed mutex. Every submission of the draws' device is ordered so, a target's
//! clear to zeros alone too ([`PlaneDraw::zero_owed`]).
//!
//! The fence is the Direct3D 12 device's, made shared, which the Direct3D 11 device opens from
//! an NT handle of it (`ID3D12Device::CreateSharedHandle`, then `ID3D11Device5::OpenSharedFence`)
//! for the context to signal (`ID3D11DeviceContext4::Signal`). That method's page says it
//! "Updates a fence to a specified value after all previous work has completed": the context's
//! work recorded before it, the draws. `ID3D12CommandQueue::Signal`'s page says only that it
//! "Updates a fence to a specified value", "from the GPU side", and nothing of what a D3D11On12
//! context's flush has yet to submit to the queue. **Measured** (2026-11-26, Intel UHD 630, a
//! macOS guest's adaptive stream played 16 times): a signal on the queue the device records
//! onto, after the context's flush, passed while the context's own signal after the same draws
//! had not at 2676 of 17663 drawn pictures (12.0 to 19.7% a pass), and the guest's GPU read of a
//! picture then came back, at times, as the surface's earlier picture while its CPU read was
//! right.
//!
//! A driver may refuse the draws' device's open of a target shared so. [`PlaneDraw::targets`]
//! then answers the call that refused and its HRESULT (`OpenSharedResource1 failed:
//! 0x80070057`, as `super::d3d12`'s calls write theirs), and makes no targets of another kind in
//! their place: the caller lands those pictures by the CPU's copy.
//!
//! What a picture's draw would otherwise pay the first time is made with the [`PlaneDraw`], at a
//! decoder's open: the devices, the shaders, compiled by `D3DCompile` at run time, and the
//! pipelines of the four target formats, by a draw into a texture of each. A pool texture's open
//! (the wrap of its resource) and views are made at its first picture, and kept while it lives:
//! the texture tells the draws as it goes (`SharedTexture::on_let_go`), and they let go of its
//! open then, on the thread that let go of the texture, and flush as a pair of targets let go does
//! (below). An open keeps the texture's memory, so a pool's goes as the pool does, not at the
//! draws' next picture of another pool, which may never come.
//!
//! Direct3D 11 destroys an object whose last reference goes only at a later flush of its
//! device's immediate context ("deferred destruction", `ID3D11DeviceContext::Flush`'s
//! remarks). The native device's context records nothing in a draw, so its targets' textures
//! would never be destroyed, and the draws' device would destroy their opens only at its next
//! draw, all of a held session's at once. So a pair of targets let go flushes both contexts,
//! under the lock, once its objects are released ([`PlaneTargets`]' last field): its textures
//! and their memory go as it does. A pool texture's open let go flushes them the same way.
//!
//! Pairs let go of together, as a session's are at its end on several threads, share their
//! flushes ([`Flushes`]), and so do pool textures' opens: a pair let go of while another's flush
//! runs waits for the next flush, which the first of the waiting pairs makes, once, for every
//! pair released before it began, and each pair's drop returns once a flush begun after its
//! release is done. So a burst takes the lock and flushes once for the pairs let go of
//! meanwhile, not once a pair, and a flush destroys no more than the pairs whose drops wait for
//! it, one a thread: a picture's draw waiting for the lock waits for no more than that.
//!
//! A target's bytes are undefined at its make. Its owner may say they are to read zeros wherever
//! no draw writes them ([`PlaneTargets::owe_zeros`]): the next draw whose extent leaves part of
//! them unwritten then clears both to zeros first, in the same submission and the same wait,
//! and a draw that writes them whole clears nothing; where no draw is to come,
//! [`PlaneDraw::zero_owed`] clears them alone. Either way they owe no zeros after, nor once their
//! owner says another device wrote them whole ([`PlaneTargets::written`]). The zeros are a
//! clear of each target's render target view to 0, which every target format stores as zero
//! bits.
//!
//! The form is made only where both Direct3D 11 devices answer `ExtendedResourceSharing`
//! (`D3D11_FEATURE_D3D11_OPTIONS`), which sharing the targets' formats needs, and where the
//! draws' device opens the shared fence and its context signals it (`ID3D11Device5`,
//! `ID3D11DeviceContext4`), and makes the event query a draw whose signal is refused waits on
//! (below); elsewhere [`PlaneDraw::new`] says why not, and the caller copies by the CPU.
//!
//! **When a wait fails.** A draw's work, once submitted, runs on the GPU for as long as it takes,
//! and nothing may write or read its targets until it is done: where a draw fails
//! ([`DrawError::Failed`]), its caller clears the targets to the zeros they owe and lands the
//! picture there by the CPU's copy (reims-vgpu's `graphics::drawn`). So a draw fails only where
//! nothing it submitted may still write them. Its wait is bounded by the due its caller gives:
//! for a draw of a decode's frame, and a clear after it, the frame's deadline
//! ([`super::Frame::deadline`]), `DEVICE_WAIT` (5 s), the crate's bound of a frame's work on its
//! device, from the frame's first wait, which the frame's decode and its sync waited by too, so
//! that the frame's work, its draw's included, has one deadline; for one that lands no frame,
//! `DEVICE_WAIT` from its start ([`PlaneDraw::due_from_now`]). The due is on the clock of the
//! runtime the draws were made with, the frame's display's. Then the wait is bounded by the hold
//! the caller made the draws with ([`PlaneDraw::new`]; reims-vgpu's `STALL_HOLD`, 10 s): work
//! the GPU has not finished by the due, its fence or query still answering, stalled, and is
//! waited for up to the hold more, the first stall of each way of waiting logged, and a wait
//! answered in the hold says so ([`Waited::held`]), which the caller counts. Past the hold the draw is
//! [`DrawError::Unwaited`], on which the caller ends the process: the GPU may still write the
//! targets, from a pool texture that may by then hold another picture, and nothing would tell
//! when it is done. Such a wait leaves its event open, since the fence may set it yet. The wait
//! on the fence's event times out at each bound (`WaitForSingleObject`'s timeout, whole
//! milliseconds rounded up, asked again until the runtime's clock passed the bound). It is three
//! calls made after the submission, each of which may fail where the host runs short
//! (`CreateEventW`, `ID3D12Fence::SetEventOnCompletion` and `WaitForSingleObject`). Where one
//! fails, or the fence answers less than its value once its event is set, the wait polls the
//! fence's value instead (`GetCompletedValue`), as the crate's waits poll their devices'
//! (`crate::core::device_wait`), until it reaches the value or answers `UINT64_MAX`, its device
//! removed, a failure as the wait on the event answers it, or the same bounds pass. A clear of
//! the zeros targets owe ([`PlaneDraw::zero_owed`]) waits the same way. Each wait that polled
//! answers [`WaitedOn::Polled`], which the caller counts, and the first failure of each call is
//! logged (docs/conventions.md, "Each degradation is logged once per boot, then counted").
//!
//! A refused signal of the fence (`ID3D11DeviceContext4::Signal`) leaves the draws recorded and
//! not submitted, where a later flush would submit them with no wait for them, writing targets
//! whose picture the CPU's copy had landed meanwhile, from a pool texture that may by then hold
//! another picture. So the draw flushes them all the same, with an end of an event query after
//! them (`D3D11_QUERY_EVENT`, made with the draws, so that nothing is made of a device short of
//! memory), and polls the query (`ID3D11DeviceContext::GetData`, under the lock, as each call of
//! the context is) until the GPU passed its end, under the same bounds: [`WaitedOn::Queried`],
//! which the caller counts. A query refused too is [`DrawError::Unwaited`] at once, no wait left
//! to answer, unless the fence answers `UINT64_MAX`, its device removed. One query serves every
//! draw: an end of it after a later draw's work moves it on, so a wait on it may return after its
//! own draws, never before them.
//!
//! **Measured** (2026-11-19, Intel UHD 630, Mesa 26.2.7's `vaon12`): drawn so and read back by
//! Vulkan, 600 pictures of 1080p and 4K NV12 and 4K P010 matched `vaGetImage`'s exactly; a draw,
//! its flush and the wait took 1.48 ms at the mean for a 1080p picture, 3.74 ms for a 4K NV12
//! one and 3.87 ms for a 4K P010 one, and the first picture of a device with no pipelines made
//! 24.8 ms. With targets shared with no keyed mutex (2026-11-23, the same GPU and driver, job
//! 70852), 360 pictures of 1080p NV12 and 4K P010 read back by the native device matched
//! `vaGetImage`'s exactly, and a draw, its flush and the wait took 1.511 ms at the mean for a
//! 1080p picture and 3.970 ms for a 4K P010 one.
//!
//! The binding is written by hand, as `super::d3d12`'s, whose COM objects it shares: the
//! functions are loaded from `d3d11.dll` and `d3dcompiler_47.dll`, and each method is called
//! through its object's vtable at the index the Windows SDK's headers give it (MinGW-w64's
//! `d3d11.h`, `d3d11_1.h`, `d3d11on12.h`, `dxgi.h` and `d3dcommon.h`, read 2026-11-19).

use std::ffi::{CStr, c_void};
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::ptr::{NonNull, null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use crate::core::device_wait::{DEVICE_WAIT, poll_until};
use crate::core::runtime::{MonoTime, Runtime, park_for_good};
use crate::core::sync::{Condvar, Mutex};
use crate::driver_order::{Owner, PROCESS};

use super::d3d12::{
    Com, CommandQueueDesc, CreateEventW, DEVICE_CREATE_COMMAND_QUEUE, DEVICE_CREATE_FENCE,
    DEVICE_CREATE_SHARED_HANDLE, Device, FENCE_GET_COMPLETED_VALUE, FENCE_SET_EVENT_ON_COMPLETION,
    Guid, Handle, Hresult, IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_FENCE, LetGo, QUEUE_SIGNAL,
    SharedTexture, WAIT_OBJECT_0, WaitForSingleObject, adapter_of, check, guid, system_function,
};
use super::removed::{Kind, Listed};

const IID_ID3D11_ON12_DEVICE: Guid = guid(
    0x8561_1e73,
    0x70a9,
    0x490e,
    [0x96, 0x14, 0xa9, 0xe3, 0x02, 0x77, 0x79, 0x04],
);
const IID_ID3D11_DEVICE1: Guid = guid(
    0xa04b_fb29,
    0x08ef,
    0x43d6,
    [0xa4, 0x9c, 0xa9, 0xbd, 0xbd, 0xcb, 0xe6, 0x86],
);
const IID_ID3D11_TEXTURE2D: Guid = guid(
    0x6f15_aaf2,
    0xd208,
    0x4e89,
    [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c],
);
const IID_IDXGI_RESOURCE1: Guid = guid(
    0x3096_1379,
    0x4609,
    0x4a41,
    [0x99, 0x8e, 0x54, 0xfe, 0x56, 0x7e, 0xe0, 0xc1],
);
const IID_ID3D11_DEVICE5: Guid = guid(
    0x8ffd_e202,
    0xa0e7,
    0x45df,
    [0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0],
);
const IID_ID3D11_DEVICE_CONTEXT4: Guid = guid(
    0x9176_00da,
    0xf58c,
    0x4c33,
    [0x98, 0xd8, 0x3e, 0x15, 0xb3, 0x90, 0xfa, 0x24],
);
const IID_ID3D11_FENCE: Guid = guid(
    0xaffd_e9d1,
    0x1df7,
    0x4bb7,
    [0x8a, 0x34, 0x0f, 0x46, 0x25, 0x1d, 0xab, 0x80],
);

// The vtable indices of the methods called (the SDK's `<interface>Vtbl` structures).
const DEVICE_CREATE_BUFFER: usize = 3;
const DEVICE_CREATE_TEXTURE_2D: usize = 5;
const DEVICE_CREATE_SHADER_RESOURCE_VIEW: usize = 7;
const DEVICE_CREATE_RENDER_TARGET_VIEW: usize = 9;
const DEVICE_CREATE_VERTEX_SHADER: usize = 12;
const DEVICE_CREATE_PIXEL_SHADER: usize = 15;
const DEVICE_CREATE_QUERY: usize = 24;
const DEVICE_CHECK_FEATURE_SUPPORT: usize = 33;
const DEVICE1_OPEN_SHARED_RESOURCE_1: usize = 48;
const DEVICE5_OPEN_SHARED_FENCE: usize = 67;
const CONTEXT_PS_SET_SHADER_RESOURCES: usize = 8;
const CONTEXT_PS_SET_SHADER: usize = 9;
const CONTEXT_VS_SET_SHADER: usize = 11;
const CONTEXT_DRAW: usize = 13;
const CONTEXT_MAP: usize = 14;
const CONTEXT_UNMAP: usize = 15;
const CONTEXT_PS_SET_CONSTANT_BUFFERS: usize = 16;
const CONTEXT_IA_SET_INPUT_LAYOUT: usize = 17;
const CONTEXT_IA_SET_PRIMITIVE_TOPOLOGY: usize = 24;
const CONTEXT_END: usize = 28;
const CONTEXT_GET_DATA: usize = 29;
const CONTEXT_OM_SET_RENDER_TARGETS: usize = 33;
const CONTEXT_RS_SET_VIEWPORTS: usize = 44;
const CONTEXT_COPY_RESOURCE: usize = 47;
const CONTEXT_UPDATE_SUBRESOURCE: usize = 48;
const CONTEXT_CLEAR_RENDER_TARGET_VIEW: usize = 50;
const CONTEXT_FLUSH: usize = 111;
const CONTEXT4_SIGNAL: usize = 147;
const ON12_CREATE_WRAPPED_RESOURCE: usize = 3;
const ON12_RELEASE_WRAPPED_RESOURCES: usize = 4;
const ON12_ACQUIRE_WRAPPED_RESOURCES: usize = 5;
const RESOURCE1_CREATE_SHARED_HANDLE: usize = 13;
const BLOB_GET_BUFFER_POINTER: usize = 3;
const BLOB_GET_BUFFER_SIZE: usize = 4;

const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
const DXGI_FORMAT_R16_UNORM: u32 = 56;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_R8_UNORM: u32 = 61;
const DXGI_FORMAT_R8_UINT: u32 = 62;
const DXGI_SHARED_RESOURCE_READ_WRITE: u32 = 0x8000_0001;
const D3D_DRIVER_TYPE_UNKNOWN: u32 = 0;
const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
const D3D11_SDK_VERSION: u32 = 7;
const D3D11_FEATURE_D3D11_OPTIONS: u32 = 5;
const D3D11_QUERY_EVENT: u32 = 0;
const D3D11_BIND_CONSTANT_BUFFER: u32 = 0x4;
const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
/// The `BindFlags` a [`Target`] is made with: drawn into and read.
const TARGET_BIND: u32 = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
const D3D11_RESOURCE_MISC_SHARED: u32 = 0x2;
const D3D11_RESOURCE_MISC_SHARED_NTHANDLE: u32 = 0x800;
const D3D11_SRV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
const D3D12_COMMAND_LIST_TYPE_DIRECT: u32 = 0;
const D3D12_FENCE_FLAG_SHARED: u32 = 0x1;
const GENERIC_ALL: u32 = 0x1000_0000;
/// `WaitForSingleObject`'s answer where its timeout passed with the object unset (winerror.h's
/// `WAIT_TIMEOUT`, 258).
const WAIT_TIMEOUT: u32 = 0x102;

/// The vertex shader: one triangle over the viewport, from the vertex's index alone.
const VERTEX_SHADER: &str = "float4 main(uint id : SV_VertexID) : SV_Position {
    float2 t = float2((id << 1) & 2, id & 2);
    return float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
}";

/// The luma's pixel shader: the texel at the pixel from the crop's origin (`o.xy`), as a
/// normalised value of `MAX`, which the target's `UNORM` format stores back as the same bits.
const LUMA_SHADER: &str = "Texture2D<uint> t : register(t0);
cbuffer origin : register(b0) { uint4 o; };
float main(float4 p : SV_Position) : SV_Target {
    return t.Load(int3(int2(p.xy) + int2(o.xy), 0)) / MAX;
}";

/// The chroma's pixel shader: the Cb and Cr texel at the pixel from half the crop's origin
/// (`o.zw`), read through the plane's normalised view as values of `MAX`, turned back into their
/// codes and packed into one value, Cb in the low `SHIFT` bits.
///
/// The codes come back exactly: the view reads a code c as c / `MAX` in an f32, whose unit in the
/// last place is at most 2^-24 below 1 (1 itself is exact), so a quotient even four such units
/// off, times `MAX` (under 2^16) and rounded once more, is within 4.5 x 2^-8, under 0.02, of c at
/// 16 bits, and closer at 8: far less than half a code. Adding 0.5 before the conversion to
/// `uint`, which truncates, gives c, the bits the integer view would read.
const CHROMA_SHADER: &str = "Texture2D<float2> t : register(t0);
cbuffer origin : register(b0) { uint4 o; };
uint main(float4 p : SV_Position) : SV_Target {
    uint2 c = uint2(t.Load(int3(int2(p.xy) + int2(o.zw), 0)) * MAX + 0.5);
    return c.x | (c.y << SHIFT);
}";

type D3d11CreateDevice = unsafe extern "system" fn(
    *mut c_void,
    u32,
    *mut c_void,
    u32,
    *const u32,
    u32,
    u32,
    *mut *mut c_void,
    *mut u32,
    *mut *mut c_void,
) -> Hresult;
type D3d11On12CreateDevice = unsafe extern "system" fn(
    *mut c_void,
    u32,
    *const u32,
    u32,
    *const *mut c_void,
    u32,
    u32,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut u32,
) -> Hresult;
type D3dCompile = unsafe extern "system" fn(
    *const c_void,
    usize,
    *const std::ffi::c_char,
    *const c_void,
    *mut c_void,
    *const std::ffi::c_char,
    *const std::ffi::c_char,
    u32,
    u32,
    *mut *mut c_void,
    *mut *mut c_void,
) -> Hresult;

/// `D3D11_TEXTURE2D_DESC`.
#[repr(C)]
struct Texture2dDesc {
    width: u32,
    height: u32,
    mip_levels: u32,
    array_size: u32,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access_flags: u32,
    misc_flags: u32,
}

/// `D3D11_SHADER_RESOURCE_VIEW_DESC` of a `TEXTURE2D` view: its format, dimension, first mip
/// and mips, and the rest of the union, 16 bytes in all.
#[repr(C)]
struct ShaderResourceViewDesc {
    format: u32,
    dimension: u32,
    most_detailed_mip: u32,
    mip_levels: u32,
    rest: [u32; 2],
}

/// `D3D11_BUFFER_DESC`.
#[repr(C)]
struct BufferDesc {
    byte_width: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access_flags: u32,
    misc_flags: u32,
    structure_byte_stride: u32,
}

/// `D3D11_VIEWPORT`.
#[repr(C)]
struct Viewport {
    top_left_x: f32,
    top_left_y: f32,
    width: f32,
    height: f32,
    min_depth: f32,
    max_depth: f32,
}

/// `D3D11_QUERY_DESC`.
#[repr(C)]
struct QueryDesc {
    query: u32,
    misc_flags: u32,
}

/// `D3D11_RESOURCE_FLAGS`, of a wrapped Direct3D 12 resource.
#[repr(C)]
struct ResourceFlags {
    bind_flags: u32,
    misc_flags: u32,
    cpu_access_flags: u32,
    structure_byte_stride: u32,
}

/// The formats of a target pair and of the views a pool texture's planes are read through, by
/// the samples' depth: luma's and chroma's.
#[derive(Clone, Copy)]
struct Formats {
    targets: [u32; 2],
    views: [u32; 2],
}

/// [`Formats`] of 8-bit samples (NV12) and of 10-bit ones in 16 (P010).
const FORMATS: [Formats; 2] = [
    Formats {
        targets: [DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R16_UINT],
        views: [DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8G8_UNORM],
    },
    Formats {
        targets: [DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R32_UINT],
        views: [DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16G16_UNORM],
    },
];

/// The [`FORMATS`] of samples 10-bit in 16, else 8-bit.
fn formats(ten_bit: bool) -> Formats {
    FORMATS[usize::from(ten_bit)]
}

/// The draws of pictures' planes on one adapter (module doc): its devices, shaders and fence,
/// made at a decoder's open, and the pool textures opened so far, under one lock, so that one
/// picture's draw is recorded at a time; and, outside it, the devices again, which make a
/// picture's targets, and the fence, which a draw waits for.
pub struct PlaneDraw {
    // Before the state, whose last holder has the devices released (`Objects`).
    makers: Makers,
    fence: Com,
    /// Shared with each pair of targets made, whose release flushes its contexts (module doc).
    state: Arc<Mutex<Objects>>,
    /// The flushes the pairs let go of share (module doc), shared with each pair made.
    flushes: Arc<Flushes>,
    /// What each wait is bounded by (module doc, "When a wait fails").
    bound: Bound,
}

/// What a [`PlaneDraw`]'s wait for the GPU is bounded by (module doc, "When a wait fails").
struct Bound {
    /// The clock of the runtime the draws were made with.
    runtime: Arc<dyn Runtime>,
    /// How long past [`DEVICE_WAIT`] a wait holds for work that stalled, its fence or query
    /// still answering: the caller's.
    hold: Duration,
}

/// Why a [`PlaneDraw`]'s draw or clear did not write its targets ([`PlaneDraw::draw`],
/// [`PlaneDraw::zero_owed`]).
#[derive(Debug)]
pub enum DrawError {
    /// Nothing of it may still write them: a call failed before it was submitted, or the device
    /// was removed. The caller may write them.
    Failed(String),
    /// It was submitted, and no wait answers when the GPU is done with it (module doc, "When a
    /// wait fails"): the GPU may still write the targets, so nothing may write or read them. The
    /// caller ends the process.
    Unwaited(String),
}

impl std::fmt::Display for DrawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Failed(why) | Self::Unwaited(why) => f.write_str(why),
        }
    }
}

impl From<String> for DrawError {
    /// A call that failed before anything was submitted.
    fn from(why: String) -> Self {
        Self::Failed(why)
    }
}

/// How a [`PlaneDraw`]'s draw or clear waited for the GPU's writes (module doc, "When a wait
/// fails").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waited {
    /// What answered that the GPU was done.
    pub on: WaitedOn,
    /// Whether it answered only past [`DEVICE_WAIT`], in the draws' hold: the GPU's work
    /// stalled.
    pub held: bool,
}

impl Waited {
    /// Answered by `on` before [`DEVICE_WAIT`] passed.
    const fn in_time(on: WaitedOn) -> Waited {
        Waited { on, held: false }
    }
}

/// What answered a [`PlaneDraw`]'s wait that the GPU was done with its draw or clear
/// ([`Waited`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitedOn {
    /// On the fence's event, or at once, the fence had passed; or not at all, nothing submitted.
    Fence,
    /// By polling the fence's value: a call of the wait on its event failed.
    Polled,
    /// By polling the event query ended after the work: the context's signal of the fence was
    /// refused.
    Queried,
}

/// What a flush submitted for its wait to wait on ([`State::flush_and_signal`]).
enum Submitted {
    /// The fence's value, which the context signals after the work.
    Fence(u64),
    /// The end of the event query after the work, the context's signal of the fence refused:
    /// why (module doc, "When a wait fails").
    Query(String),
}

/// The thread a [`PlaneDraw`]'s objects are released on ([`Objects`]).
const END_THREAD: &str = "reims-vgpu.graphics-video-draws-end";

/// A [`PlaneDraw`]'s objects, released on a thread of their own once the draws and every pair of
/// targets are let go of, in the process's turn at the driver (`crate::driver_order`) and as a
/// step of the host's exit gate. Whoever drops the draws last holds more than them: a graphics
/// device's end drops them among its GPU's objects, and what waits for those would wait for
/// Direct3D 11's too. **Measured** on a loaded Windows host (UHD Graphics 630, 2026-12-27): the
/// end of the native device took seconds in its driver, and the release of the graphics device,
/// which gives up after 5 s, waited for it.
struct Objects {
    state: ManuallyDrop<State>,
    runtime: Arc<dyn Runtime>,
}

impl Deref for Objects {
    type Target = State;

    fn deref(&self) -> &State {
        &self.state
    }
}

impl DerefMut for Objects {
    fn deref_mut(&mut self) -> &mut State {
        &mut self.state
    }
}

impl Drop for Objects {
    fn drop(&mut self) {
        // SAFETY: taken once, here, and not read after.
        let state = unsafe { ManuallyDrop::take(&mut self.state) };
        let runtime = Arc::clone(&self.runtime);
        // Where no thread starts, they are released here, as the body drops.
        let _ = self.runtime.spawn(
            END_THREAD,
            Box::new(move || {
                let Some(_step) = runtime.exit_step() else {
                    park_for_good()
                };
                let _turn = PROCESS.turn(&*runtime, Owner::thread(), "the plane draws' end");
                drop(state);
            }),
        );
    }
}

/// What a [`PlaneDraw`] draws with.
struct State {
    /// The places of its Direct3D 11 devices, the one over Direct3D 12 and the native one,
    /// among the devices a Vulkan device's loss asks why they were removed (`super::removed`):
    /// first, so that they leave before the devices' references go.
    _listed: [Listed; 2],
    /// The Direct3D 12 device the draws run on, which opens the pool textures.
    d3d12: Device,
    /// Its direct queue, which the Direct3D 11 device records onto, and which signals nothing
    /// but a test's control's fence ([`Self::flush_and_signal`]).
    queue: Com,
    /// The Direct3D 11 device over it, its immediate context, and its `ID3D11On12Device`.
    device: Com,
    context: Com,
    on12: Com,
    /// The immediate context as `ID3D11DeviceContext4`, which signals the fence in the context's
    /// own stream, and the fence as the Direct3D 11 device opened it
    /// (`ID3D11Device5::OpenSharedFence`), which it signals ([`Self::flush_and_signal`]).
    signals: Com,
    signalled: Com,
    /// The native Direct3D 11 device on the adapter, which makes the targets, and its context.
    native: Com,
    native_context: Com,
    vertex: Com,
    /// The pixel shaders of 8-bit and 10-bit samples: luma's and chroma's.
    pixel: [[Com; 2]; 2],
    /// The constant buffer of the crop's origin: its column and row, and half of each.
    origin: Com,
    /// The fence, as the Direct3D 12 device made it, shared, which a draw waits for.
    fence: Com,
    /// The fence's last value signalled.
    value: u64,
    /// The event query a draw whose signal of the fence was refused waits on (module doc, "When
    /// a wait fails").
    query: Com,
    /// The pool textures opened, each kept while it lives, and let go as it goes (module doc).
    opened: Vec<Opened>,
    /// A test's control: the fence signalled on the Direct3D 12 queue ahead of the context's
    /// flush, in place of the context's own signal, so that it may pass before the GPU runs what
    /// the flush submits ([`Self::flush_and_signal`]).
    #[cfg(test)]
    signal_ahead: bool,
    /// A test's probe of the context's stream ([`Probe`]), once [`PlaneDraw::probe_the_stream`]
    /// made it.
    #[cfg(test)]
    probe: Option<Probe>,
}

/// A test's probe of the draws' device's stream: a fence of the Direct3D 12 device's, shared,
/// which the immediate context signals after what it recorded (`ID3D11DeviceContext4::Signal`,
/// on the fence as the Direct3D 11 device opened it), ahead of the draws' own fence's signal
/// ([`State::flush_and_signal`]). Direct3D 11 orders a context's signal after the work recorded
/// before it, so the probe has not passed where the GPU has not yet run that work: a draws'
/// fence that passed while the probe had not passed ahead of the draws.
#[cfg(test)]
struct Probe {
    /// The fence as Direct3D 12 made it, which the test reads, and as the Direct3D 11 device
    /// opened it, which the context signals.
    fence: Com,
    opened: Com,
    /// The value last signalled.
    value: u64,
}

/// The devices a picture's targets are made on, without the [`PlaneDraw`]'s lock (module doc).
struct Makers {
    /// The native Direct3D 11 device, which makes the targets.
    native: Com,
    /// The draws' Direct3D 11 device, which opens them.
    device: Com,
}

/// A pool texture opened on the draws' device (module doc).
struct Opened {
    /// The texture's life, which the texture's drop names the entry by (module doc).
    texture: Weak<()>,
    /// The texture's Direct3D 12 resource, a reference of the draws' own.
    _resource: Com,
    /// The resource wrapped for the Direct3D 11 device, and its luma and chroma views.
    wrapped: Com,
    views: [Com; 2],
}

/// The two textures a picture's planes are drawn into (module doc): the luma and the chroma.
pub struct PlaneTargets {
    planes: [Target; 2],
    ten_bit: bool,
    size: (u32, u32),
    /// They are to read zeros wherever no draw writes them, and no draw or clear has since
    /// (module doc).
    zeros_owed: AtomicBool,
    /// The flushes that destroy their objects once released (module doc). Last: a struct's
    /// fields drop in their order, so this drops after the planes.
    _destroyed: Destroyed,
}

/// The flushes of a [`PlaneDraw`]'s two immediate contexts, under its lock, as a pair of targets
/// goes, once the pair's objects are released (module doc).
struct Destroyed {
    state: Arc<Mutex<Objects>>,
    flushes: Arc<Flushes>,
}

impl Drop for Destroyed {
    /// The pair's objects are released by now (its last field): it flushes them
    /// ([`flush_released`]).
    fn drop(&mut self) {
        flush_released(&self.state, &self.flushes);
    }
}

/// Destroys what the caller released of `state`'s objects (module doc): asks for a flush and
/// returns once one begun after its ask is done. One that runs already began before it, so it
/// waits for the next, which it makes where no other caller waiting began it first.
fn flush_released(state: &Mutex<Objects>, flushes: &Flushes) {
    let mut owed = flushes.owed.lock();
    owed.asked += 1;
    let mine = owed.asked;
    while owed.covered < mine {
        if owed.flushing {
            flushes.done.wait(&mut owed);
            continue;
        }
        owed.flushing = true;
        drop(owed);
        let locked = state.lock();
        // Every caller that asked by now released its objects before it asked: this flush,
        // begun after, destroys them.
        let covers = flushes.owed.lock().asked;
        locked.flush_destroyed();
        drop(locked);
        owed = flushes.owed.lock();
        owed.covered = owed.covered.max(covers);
        owed.flushing = false;
        #[cfg(test)]
        {
            owed.made += 1;
        }
        flushes.done.notify_all();
    }
}

/// What the draws do as a pool texture they opened goes (`SharedTexture::on_let_go`, module
/// doc): let go of its open, under the lock, and flush it as a pair of targets let go is
/// ([`flush_released`]); nothing once the draws' objects are gone.
fn let_go_open(state: Weak<Mutex<Objects>>, flushes: Weak<Flushes>) -> LetGo {
    Box::new(move |life: &Weak<()>| {
        let (Some(state), Some(flushes)) = (state.upgrade(), flushes.upgrade()) else {
            return;
        };
        let mut locked = state.lock();
        let had = locked.opened.len();
        locked
            .opened
            .retain(|opened| !Weak::ptr_eq(&opened.texture, life));
        let released = locked.opened.len() < had;
        drop(locked);
        if released {
            flush_released(&state, &flushes);
        }
    })
}

/// The flushes the pairs of a [`PlaneDraw`]'s let go of share, and its opens of pool textures
/// let go (module doc).
#[derive(Default)]
struct Flushes {
    owed: Mutex<Owed>,
    /// Told as a flush is done.
    done: Condvar,
}

/// The pairs and opens let go of, and the flushes of them.
#[derive(Default)]
struct Owed {
    /// The pairs and opens that asked for a flush so far, each once its objects were released.
    asked: u64,
    /// The asks the last flush done covered: every one made as it began.
    covered: u64,
    /// A pair's drop, or an open's let go, is making a flush.
    flushing: bool,
    /// The flushes made (tests only).
    #[cfg(test)]
    made: u64,
}

/// One of [`PlaneTargets`]: a texture of the native device, shared by NT handle with no keyed
/// mutex, and opened on the draws' device with a render target view.
struct Target {
    /// The native device's texture, which [`PlaneDraw::read_back`] reads.
    native: Com,
    handle: Handle,
    _opened: Com,
    view: Com,
    size: (u32, u32),
    /// The `BindFlags` the native device made the texture with.
    bind_flags: u32,
}

impl PlaneTargets {
    /// The NT handle of the luma's texture, which stays the targets'.
    pub fn luma_handle(&self) -> std::os::windows::io::BorrowedHandle<'_> {
        self.planes[0].handle()
    }

    /// The NT handle of the chroma's texture, which stays the targets'.
    pub fn chroma_handle(&self) -> std::os::windows::io::BorrowedHandle<'_> {
        self.planes[1].handle()
    }

    /// Whether they hold 10-bit samples in 16 (`R16_UNORM` and `R32_UINT`), else 8-bit
    /// (`R8_UNORM` and `R16_UINT`).
    pub fn is_10_bit(&self) -> bool {
        self.ten_bit
    }

    /// The luma's width and height in samples; the chroma's are half of each, rounded up.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// The `BindFlags` (`D3D11_TEXTURE2D_DESC`) the luma's texture and the chroma's were made
    /// with, which an import of them as images of another API's takes.
    pub fn bind_flags(&self) -> [u32; 2] {
        self.planes.each_ref().map(|plane| plane.bind_flags)
    }

    /// Says that they are to read zeros wherever no draw writes them, until a draw or
    /// [`PlaneDraw::zero_owed`] writes them, or [`Self::written`] (module doc).
    pub fn owe_zeros(&self) {
        self.zeros_owed.store(true, Ordering::Release);
    }

    /// Says that another device wrote them whole: they owe no zeros (module doc).
    pub fn written(&self) {
        self.zeros_owed.store(false, Ordering::Release);
    }

    /// Whether they owe zeros ([`Self::owe_zeros`]).
    pub fn owes_zeros(&self) -> bool {
        self.zeros_owed.load(Ordering::Acquire)
    }
}

/// Whether a picture's draw of `extent` luma samples, from their first texel, writes targets of
/// `size` luma samples whole: the extent is at least the size each way, and so the chroma's
/// half of it, rounded up, at least theirs.
fn covers(size: (u32, u32), extent: (u32, u32)) -> bool {
    extent.0 >= size.0 && extent.1 >= size.1
}

impl Target {
    fn handle(&self) -> std::os::windows::io::BorrowedHandle<'_> {
        // SAFETY: the handle is open while the target lives, and the borrow ends with it.
        unsafe { std::os::windows::io::BorrowedHandle::borrow_raw(self.handle.0.as_ptr()) }
    }
}

impl PlaneDraw {
    /// The draws on the DXGI adapter of `luid`, or on the default adapter for `None`, as
    /// `super::d3d12::Device::new` takes it, with their pipelines made (module doc), whose waits
    /// are bounded by [`DEVICE_WAIT`] on `runtime`'s clock and then `hold` more where the GPU's
    /// work stalled (module doc, "When a wait fails"); `Err` with why where a device answers no
    /// `ExtendedResourceSharing` or a call fails.
    pub fn new(
        luid: Option<[u8; 8]>,
        runtime: Arc<dyn Runtime>,
        hold: Duration,
    ) -> Result<PlaneDraw, String> {
        let d3d12 = Device::new(luid)?;
        let queue = direct_queue(&d3d12.device)?;
        let (device, context, on12) = on12_device(&d3d12.device, &queue)?;
        let (native, native_context) = native_device(luid)?;
        let listed = [
            Listed::new(Kind::D3d11On12, luid, &device),
            Listed::new(Kind::D3d11, luid, &native),
        ];
        for (name, device) in [
            ("the D3D11On12 device", &device),
            ("the native one", &native),
        ] {
            if !extended_resource_sharing(device)? {
                return Err(format!("{name} answers no ExtendedResourceSharing"));
            }
        }
        let vertex = shader(
            &device,
            DEVICE_CREATE_VERTEX_SHADER,
            &compile(VERTEX_SHADER, c"vs_5_0")?,
        )?;
        let pixel = |source: String| {
            shader(
                &device,
                DEVICE_CREATE_PIXEL_SHADER,
                &compile(&source, c"ps_5_0")?,
            )
        };
        let pair = |max: &str, shift: &str| -> Result<[Com; 2], String> {
            Ok([
                pixel(LUMA_SHADER.replace("MAX", max))?,
                pixel(CHROMA_SHADER.replace("MAX", max).replace("SHIFT", shift))?,
            ])
        };
        let pixel = [pair("255.0", "8")?, pair("65535.0", "16")?];
        let origin = constant_buffer(&device)?;
        let fence = new_fence(&d3d12.device, D3D12_FENCE_FLAG_SHARED)?;
        let waits = fence.query(&IID_ID3D12_FENCE, "ID3D12Fence")?;
        let signals = context.query(&IID_ID3D11_DEVICE_CONTEXT4, "ID3D11DeviceContext4")?;
        let signalled = open_fence(&d3d12.device, &fence, &device)?;
        let query = event_query(&device)?;
        let makers = Makers {
            native: native.query(&IID_ID3D11_DEVICE1, "ID3D11Device1")?,
            device: device.query(&IID_ID3D11_DEVICE1, "ID3D11Device1")?,
        };
        let mut state = State {
            _listed: listed,
            d3d12,
            queue,
            device,
            context,
            on12,
            signals,
            signalled,
            native,
            native_context,
            vertex,
            pixel,
            origin,
            fence,
            value: 0,
            query,
            opened: Vec::new(),
            #[cfg(test)]
            signal_ahead: false,
            #[cfg(test)]
            probe: None,
        };
        let bound = Bound { runtime, hold };
        state.make_pipelines(&bound)?;
        let objects = Objects {
            state: ManuallyDrop::new(state),
            runtime: Arc::clone(&bound.runtime),
        };
        Ok(PlaneDraw {
            makers,
            fence: waits,
            state: Arc::new(Mutex::new(objects)),
            flushes: Arc::default(),
            bound,
        })
    }

    /// Targets of a picture `size` big in luma samples, of 10-bit samples in 16 or 8-bit ones
    /// (module doc).
    pub fn targets(&self, size: (u32, u32), ten_bit: bool) -> Result<PlaneTargets, String> {
        let (width, height) = size;
        let chroma = (width.div_ceil(2), height.div_ceil(2));
        let formats = formats(ten_bit);
        // Made first, so that a luma target made before the chroma's make fails is destroyed too.
        let destroyed = Destroyed {
            state: Arc::clone(&self.state),
            flushes: Arc::clone(&self.flushes),
        };
        let planes = [
            self.makers.target(formats.targets[0], size)?,
            self.makers.target(formats.targets[1], chroma)?,
        ];
        Ok(PlaneTargets {
            planes,
            ten_bit,
            size,
            zeros_owed: AtomicBool::new(false),
            _destroyed: destroyed,
        })
    }

    /// Draws the picture in `texture`, a pool's, once its decode is done, into `to`: the
    /// `extent.0` by `extent.1` luma samples from `origin` (the crop's first column and row,
    /// even), at the targets' first texel, and half as many chroma samples of each, rounded up,
    /// from half the origin (module doc), cleared to zeros first where they owe zeros and the
    /// extent leaves part of them unwritten ([`PlaneTargets::owe_zeros`]). Returns once the GPU
    /// wrote them, owing no zeros, with how it waited (module doc, "When a wait fails"); `Err`
    /// with why where a call failed, or the device was removed, owing what they owed, or where no
    /// wait answered that the GPU is done by `due`, the picture's frame's deadline
    /// ([`super::Frame::deadline`]), and the hold past it ([`DrawError`]).
    pub fn draw(
        &self,
        texture: &Arc<SharedTexture>,
        origin: (u32, u32),
        to: &PlaneTargets,
        extent: (u32, u32),
        due: MonoTime,
    ) -> Result<Waited, DrawError> {
        if texture.is_10_bit() != to.ten_bit {
            return Err("a picture of other samples than its targets'"
                .to_owned()
                .into());
        }
        let chroma = (extent.0.div_ceil(2), extent.1.div_ceil(2));
        let [luma_target, chroma_target] = &to.planes;
        if extent.0 > luma_target.size.0
            || extent.1 > luma_target.size.1
            || chroma.0 > chroma_target.size.0
            || chroma.1 > chroma_target.size.1
        {
            return Err(DrawError::Failed(format!(
                "a picture's {}x{} past its targets' {}x{}",
                extent.0, extent.1, to.size.0, to.size.1
            )));
        }
        let mut state = self.state.lock();
        let (at, made) = state.opened(texture, to.ten_bit)?;
        if made {
            // Asked once, as the open is made: the caller holds the texture for the call, so
            // it goes only after.
            texture.on_let_go(let_go_open(
                Arc::downgrade(&self.state),
                Arc::downgrade(&self.flushes),
            ));
        }
        let (x, y) = origin;
        state.set_origin([x, y, x / 2, y / 2]);
        // The owed zeros are taken as the draw is recorded, under the state's lock, as
        // `zero_owed` takes them: no clear of theirs is recorded after a draw that wrote them.
        let owed = to.zeros_owed.swap(false, Ordering::AcqRel);
        if owed && !covers(to.size, extent) {
            state.clear(&to.planes, [0.0; 4]);
        }
        let opened = &state.opened[at];
        let shaders = &state.pixel[usize::from(to.ten_bit)];
        let draws = [
            (luma_target, &opened.views[0], &shaders[0], extent),
            (chroma_target, &opened.views[1], &shaders[1], chroma),
        ];
        state.encode(&opened.wrapped, &draws);
        // The context signals the fence after the draws, and the flush submits both.
        let signalled = state.flush_and_signal();
        drop(state);
        // The wait for the GPU's writes holds no lock (module doc).
        let drawn = match signalled {
            Ok(submitted) => self.wait(submitted, due),
            Err(why) => Err(DrawError::Failed(why)),
        };
        if drawn.is_err() && owed {
            to.owe_zeros();
        }
        drawn
    }

    /// Clears `to` to zeros where it owes them ([`PlaneTargets::owe_zeros`]), and returns once
    /// the GPU did, by `due` and the hold past it, with how it waited, as a draw does
    /// ([`Self::draw`]); nothing where it owes none. It owes none after, `Err` included.
    pub fn zero_owed(&self, to: &PlaneTargets, due: MonoTime) -> Result<Waited, DrawError> {
        let mut state = self.state.lock();
        if !to.zeros_owed.swap(false, Ordering::AcqRel) {
            return Ok(Waited::in_time(WaitedOn::Fence));
        }
        state.clear(&to.planes, [0.0; 4]);
        let signalled = state.flush_and_signal();
        drop(state);
        self.wait(signalled?, due)
    }

    /// The due of a draw or a clear that lands no frame of a decode's: [`DEVICE_WAIT`] from now,
    /// on the clock of the runtime the draws were made with (module doc, "When a wait fails").
    pub fn due_from_now(&self) -> MonoTime {
        self.bound.runtime.deadline_in(DEVICE_WAIT)
    }

    /// Waits on this thread until the GPU did what `submitted` names, by `due` and the hold past
    /// it, holding the lock only for each look at the event query (module doc, "When a wait
    /// fails").
    fn wait(&self, submitted: Submitted, due: MonoTime) -> Result<Waited, DrawError> {
        match submitted {
            Submitted::Fence(value) => wait_for(&self.bound, due, &self.fence, value),
            Submitted::Query(refused) => {
                wait_for_query(&self.bound, due, &self.fence, &refused, || {
                    self.state.lock().query_done()
                })
            }
        }
    }

    /// Clears `to` to `colour`, as a target's format converts it, and returns once the GPU did:
    /// bytes a test's draw is to keep or replace.
    #[cfg(test)]
    fn clear_to(&self, to: &PlaneTargets, colour: [f32; 4]) -> Result<(), String> {
        let mut state = self.state.lock();
        state.clear(&to.planes, colour);
        let signalled = state.flush_and_signal();
        drop(state);
        (self.wait(signalled?, self.due_from_now()))
            .map(drop)
            .map_err(|why| why.to_string())
    }

    /// Has the draws' fence signalled ahead of the context's flush from now (`State`'s
    /// `signal_ahead`): a test's control, under which it may pass before the GPU ran the draws.
    #[cfg(test)]
    fn signal_ahead_of_the_flush(&self) {
        self.state.lock().signal_ahead = true;
    }

    /// Makes the probe of the context's stream ([`Probe`]), which every flush signals from now.
    #[cfg(test)]
    fn probe_the_stream(&self) -> Result<(), String> {
        let mut state = self.state.lock();
        let fence = new_fence(&state.d3d12.device, D3D12_FENCE_FLAG_SHARED)?;
        let opened = open_fence(&state.d3d12.device, &fence, &state.device)?;
        state.probe = Some(Probe {
            fence,
            opened,
            value: 0,
        });
        Ok(())
    }

    /// Signals the draws' fence from the CPU to the value of the last draw or clear
    /// (`ID3D12Fence::Signal`): a test's stand-in for the GPU finishing work whose signal the
    /// test held back ([`Call::HeldSignal`]).
    #[cfg(test)]
    fn pass_the_fence(&self) -> Result<(), String> {
        /// `ID3D12Fence::Signal`'s index in its vtable (MinGW-w64's `d3d12.h`, read 2026-12-03).
        const FENCE_SIGNAL: usize = 10;
        let value = self.state.lock().value;
        // SAFETY: the method is ID3D12Fence's `Signal`, of the draws' fence as Direct3D 12 made
        // it.
        unsafe {
            let signal: unsafe extern "system" fn(*mut c_void, u64) -> Hresult =
                self.fence.method(FENCE_SIGNAL);
            check("ID3D12Fence::Signal", signal(self.fence.raw(), value))
        }
    }

    /// Has the probe of the context's stream passed its last signal ([`Probe`]): the GPU ran
    /// what the context recorded before its last flush. `None` where no probe was made.
    #[cfg(test)]
    fn probe_passed(&self) -> Option<bool> {
        let state = self.state.lock();
        let probe = state.probe.as_ref()?;
        Some(completed(&probe.fence) >= probe.value)
    }

    /// The reasons the draws' devices answer for a removal (`GetDeviceRemovedReason`): the
    /// Direct3D 12 device's, the D3D11On12 device's and the native one's, `S_OK` (0) where it
    /// was not removed, for a test's failure to name.
    #[cfg(test)]
    fn removed_reasons(&self) -> String {
        let state = self.state.lock();
        let d3d11 = |kind, device: &Com| {
            // SAFETY: the device is the draws', alive while their state is held, an
            // `ID3D11Device` of `kind`.
            let reason = unsafe { super::removed::removed_reason(kind, device.raw()) };
            reason.cast_unsigned()
        };
        format!(
            "removed reasons: Direct3D 12 {:#010x}, D3D11On12 {:#010x}, native {:#010x}",
            state.d3d12.removed_reason().cast_unsigned(),
            d3d11(Kind::D3d11On12, &state.device),
            d3d11(Kind::D3d11, &state.native)
        )
    }

    /// What `targets` hold, for checks: the luma's bytes and the chroma's, row after row with
    /// nothing between them, as the native device reads them back once their last draw is done.
    pub fn read_back(&self, targets: &PlaneTargets) -> Result<[Vec<u8>; 2], String> {
        let state = self.state.lock();
        let sample = if targets.ten_bit { 2 } else { 1 };
        let [luma, chroma] = &targets.planes;
        Ok([
            state.read_back(luma, sample)?,
            state.read_back(chroma, 2 * sample)?,
        ])
    }
}

impl Makers {
    /// A target of `format`, `size` big (`PlaneTargets`).
    fn target(&self, format: u32, size: (u32, u32)) -> Result<Target, String> {
        let native = new_texture(
            &self.native,
            format,
            size,
            TARGET_BIND,
            D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
        )?;
        let handle = share(&native)?;
        let device1 = &self.device;
        let mut out = null_mut();
        // SAFETY: the method is ID3D11Device1's `OpenSharedResource1`, of an NT handle of ours,
        // with ID3D11Texture2D's IID.
        let result = unsafe {
            let open: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult = device1.method(DEVICE1_OPEN_SHARED_RESOURCE_1);
            open(
                device1.raw(),
                handle.0.as_ptr(),
                &IID_ID3D11_TEXTURE2D,
                &mut out,
            )
        };
        let opened = Com::made("OpenSharedResource1", result, out)?;
        let mut out = null_mut();
        // SAFETY: the method is ID3D11Device's `CreateRenderTargetView`, of a texture of the
        // device's, in its own format.
        let result = unsafe {
            let create: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                *mut *mut c_void,
            ) -> Hresult = self.device.method(DEVICE_CREATE_RENDER_TARGET_VIEW);
            create(self.device.raw(), opened.raw(), null(), &mut out)
        };
        let view = Com::made("CreateRenderTargetView", result, out)?;
        Ok(Target {
            native,
            handle,
            _opened: opened,
            view,
            size,
            bind_flags: TARGET_BIND,
        })
    }
}

impl State {
    /// The index in `opened` of `texture`'s open, and whether it is made now, where there was
    /// none.
    fn opened(
        &mut self,
        texture: &Arc<SharedTexture>,
        ten_bit: bool,
    ) -> Result<(usize, bool), String> {
        let life = texture.alive();
        if let Some(at) = (self.opened.iter()).position(|o| Weak::ptr_eq(&o.texture, &life)) {
            return Ok((at, false));
        }
        let resource = texture.resource(&self.d3d12.device)?;
        let flags = ResourceFlags {
            bind_flags: D3D11_BIND_SHADER_RESOURCE,
            misc_flags: 0,
            cpu_access_flags: 0,
            structure_byte_stride: 0,
        };
        let mut out = null_mut();
        // SAFETY: the method is ID3D11On12Device's `CreateWrappedResource`, of a resource of
        // the device's Direct3D 12 device, kept in the common state before and after each use,
        // with ID3D11Texture2D's IID.
        let result = unsafe {
            let wrap: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const ResourceFlags,
                u32,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult = self.on12.method(ON12_CREATE_WRAPPED_RESOURCE);
            wrap(
                self.on12.raw(),
                resource.raw(),
                &flags,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COMMON,
                &IID_ID3D11_TEXTURE2D,
                &mut out,
            )
        };
        let wrapped = Com::made("CreateWrappedResource", result, out)?;
        let formats = formats(ten_bit);
        let views = [
            self.view(&wrapped, formats.views[0])?,
            self.view(&wrapped, formats.views[1])?,
        ];
        self.opened.push(Opened {
            texture: life,
            _resource: resource,
            wrapped,
            views,
        });
        Ok((self.opened.len() - 1, true))
    }

    /// A view of `resource`'s plane of `format`, as the plane's format names it.
    fn view(&self, resource: &Com, format: u32) -> Result<Com, String> {
        let desc = ShaderResourceViewDesc {
            format,
            dimension: D3D11_SRV_DIMENSION_TEXTURE2D,
            most_detailed_mip: 0,
            mip_levels: 1,
            rest: [0; 2],
        };
        let mut out = null_mut();
        // SAFETY: the method is ID3D11Device's `CreateShaderResourceView`, of a resource of the
        // device's, with a valid description.
        let result = unsafe {
            let create: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const ShaderResourceViewDesc,
                *mut *mut c_void,
            ) -> Hresult = self.device.method(DEVICE_CREATE_SHADER_RESOURCE_VIEW);
            create(self.device.raw(), resource.raw(), &desc, &mut out)
        };
        Com::made("CreateShaderResourceView", result, out)
    }

    /// Writes `origin` into the constant buffer the pixel shaders read.
    fn set_origin(&self, origin: [u32; 4]) {
        // SAFETY: the method is ID3D11DeviceContext's `UpdateSubresource`, of the whole of a
        // 16-byte constant buffer of the device's from 16 bytes; the context is called under the
        // state's lock.
        unsafe {
            let update: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                u32,
                *const c_void,
                *const c_void,
                u32,
                u32,
            ) = self.context.method(CONTEXT_UPDATE_SUBRESOURCE);
            update(
                self.context.raw(),
                self.origin.raw(),
                0,
                null(),
                origin.as_ptr().cast(),
                0,
                0,
            );
        }
    }

    /// Records a clear of each of `targets` to `colour`, as its format converts it: 0 is zero bits
    /// in each.
    fn clear(&self, targets: &[Target], colour: [f32; 4]) {
        // SAFETY: the method is ID3D11DeviceContext's `ClearRenderTargetView`, of render target
        // views of the device's, from four floats; the context is called under the state's lock.
        unsafe {
            let clear: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
                self.context.method(CONTEXT_CLEAR_RENDER_TARGET_VIEW);
            for target in targets {
                clear(self.context.raw(), target.view.raw(), colour.as_ptr());
            }
        }
    }

    /// Records the `draws`, each into its target from its view with its pixel shader over its
    /// extent, from `wrapped`, acquired for them and released after them.
    fn encode(&self, wrapped: &Com, draws: &[(&Target, &Com, &Com, (u32, u32))]) {
        let resources = [wrapped.raw()];
        // SAFETY: the methods are ID3D11On12Device's and ID3D11DeviceContext's named, with
        // objects of the device's; the context is called under the state's lock.
        unsafe {
            let acquire: unsafe extern "system" fn(*mut c_void, *const *mut c_void, u32) =
                self.on12.method(ON12_ACQUIRE_WRAPPED_RESOURCES);
            acquire(self.on12.raw(), resources.as_ptr(), 1);
            self.encode_draws(
                draws.iter().map(|&(target, view, shader, extent)| {
                    (&target.view, Some(view), shader, extent)
                }),
            );
            let release: unsafe extern "system" fn(*mut c_void, *const *mut c_void, u32) =
                self.on12.method(ON12_RELEASE_WRAPPED_RESOURCES);
            release(self.on12.raw(), resources.as_ptr(), 1);
        }
    }

    /// Records one triangle a draw: into its render target view, from its shader resource view
    /// where it names one (none bound otherwise), with its pixel shader, over its extent; then
    /// unbinds the views.
    ///
    /// # Safety
    ///
    /// The views and shaders are the device's, and the caller holds the state's lock.
    unsafe fn encode_draws<'a>(
        &self,
        draws: impl Iterator<Item = (&'a Com, Option<&'a Com>, &'a Com, (u32, u32))>,
    ) {
        let context = self.context.raw();
        // SAFETY: each method is ID3D11DeviceContext's named, with objects of the device's.
        unsafe {
            let set_layout: unsafe extern "system" fn(*mut c_void, *mut c_void) =
                self.context.method(CONTEXT_IA_SET_INPUT_LAYOUT);
            let set_topology: unsafe extern "system" fn(*mut c_void, u32) =
                self.context.method(CONTEXT_IA_SET_PRIMITIVE_TOPOLOGY);
            let set_vertex: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const *mut c_void,
                u32,
            ) = self.context.method(CONTEXT_VS_SET_SHADER);
            let set_constants: unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                *const *mut c_void,
            ) = self.context.method(CONTEXT_PS_SET_CONSTANT_BUFFERS);
            let set_targets: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const *mut c_void,
                *mut c_void,
            ) = self.context.method(CONTEXT_OM_SET_RENDER_TARGETS);
            let set_viewports: unsafe extern "system" fn(*mut c_void, u32, *const Viewport) =
                self.context.method(CONTEXT_RS_SET_VIEWPORTS);
            let set_views: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
                self.context.method(CONTEXT_PS_SET_SHADER_RESOURCES);
            let set_pixel: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const *mut c_void,
                u32,
            ) = self.context.method(CONTEXT_PS_SET_SHADER);
            let draw: unsafe extern "system" fn(*mut c_void, u32, u32) =
                self.context.method(CONTEXT_DRAW);
            set_layout(context, null_mut());
            set_topology(context, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            set_vertex(context, self.vertex.raw(), null(), 0);
            let constants = [self.origin.raw()];
            set_constants(context, 0, 1, constants.as_ptr());
            for (target, view, shader, (width, height)) in draws {
                let targets = [target.raw()];
                set_targets(context, 1, targets.as_ptr(), null_mut());
                // The viewport bounds the triangle's pixels: the extent, from the first texel. A
                // texture's sides are at most 16384, which an f32 holds exactly.
                let viewport = Viewport {
                    top_left_x: 0.0,
                    top_left_y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                set_viewports(context, 1, &viewport);
                let views = [view.map_or(null_mut(), Com::raw)];
                set_views(context, 0, 1, views.as_ptr());
                set_pixel(context, shader.raw(), null(), 0);
                draw(context, 3, 0);
            }
            let none = [null_mut::<c_void>()];
            set_views(context, 0, 1, none.as_ptr());
            set_targets(context, 0, null(), null_mut());
        }
    }

    /// Flushes what the context recorded, and waits on this thread until the GPU did it, as a
    /// draw does, its wait bounded by `bound` (module doc, "When a wait fails"): the draws'
    /// make's, with no lock around the state yet.
    fn flush_and_wait(&mut self, bound: &Bound) -> Result<Waited, DrawError> {
        let due = bound.runtime.deadline_in(DEVICE_WAIT);
        match self.flush_and_signal()? {
            Submitted::Fence(value) => wait_for(bound, due, &self.fence, value),
            Submitted::Query(refused) => {
                wait_for_query(bound, due, &self.fence, &refused, || self.query_done())
            }
        }
    }

    /// Signals the fence after what the context recorded, in the context's own stream
    /// (`ID3D11DeviceContext4::Signal`, of the fence as its device opened it), and flushes the
    /// context, which submits both: the value the fence reaches once the GPU did what was
    /// recorded. Where the signal is refused, the flush submits what was recorded all the same,
    /// with an end of the event query after it, which the wait polls instead (module doc, "When a
    /// wait fails"). `Err`, with nothing flushed, only where a test's own signal failed: its
    /// probe's, or its control's.
    ///
    /// The context's signal is the one that orders the fence after the context's work
    /// (module doc). A signal on the Direct3D 12 queue after the flush does not: on the UHD 630
    /// it passed, at times, before the GPU ran what the flush submitted.
    fn flush_and_signal(&mut self) -> Result<Submitted, String> {
        let value = self.value + 1;
        #[cfg(test)]
        let ahead = self.signal_ahead;
        #[cfg(not(test))]
        let ahead = false;
        #[cfg(test)]
        self.signal_probe()?;
        type Signal = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> Hresult;
        // SAFETY: each method is the named one of its object's interface, under the state's
        // lock: the immediate context's signal of the fence its device opened, or, as a test's
        // control, the queue's signal of the state's fence; where the context's is refused, its
        // end of the event query its device made; then the context's flush.
        unsafe {
            let submitted = if ahead {
                let signal: Signal = self.queue.method(QUEUE_SIGNAL);
                check(
                    "ID3D12CommandQueue::Signal",
                    signal(self.queue.raw(), self.fence.raw(), value),
                )?;
                Submitted::Fence(value)
            } else {
                let signal: Signal = self.signals.method(CONTEXT4_SIGNAL);
                let result = if refused(Call::Signal) {
                    E_OUTOFMEMORY
                } else if refused(Call::HeldSignal) {
                    0
                } else {
                    signal(self.signals.raw(), self.signalled.raw(), value)
                };
                match check("ID3D11DeviceContext4::Signal", result) {
                    Ok(()) => Submitted::Fence(value),
                    Err(why) => {
                        let end: unsafe extern "system" fn(*mut c_void, *mut c_void) =
                            self.context.method(CONTEXT_END);
                        end(self.context.raw(), self.query.raw());
                        Submitted::Query(why)
                    }
                }
            };
            if let Submitted::Fence(value) = submitted {
                self.value = value;
            }
            let flush: unsafe extern "system" fn(*mut c_void) = self.context.method(CONTEXT_FLUSH);
            flush(self.context.raw());
            Ok(submitted)
        }
    }

    /// Whether the GPU passed the event query's last end (`ID3D11DeviceContext::GetData`);
    /// `Err` where the call failed.
    fn query_done(&self) -> Result<bool, String> {
        let mut done: i32 = 0;
        let result = if refused(Call::GetData) {
            E_OUTOFMEMORY
        } else {
            // SAFETY: the method is ID3D11DeviceContext's `GetData`, of the event query its
            // device made, whose data is a `BOOL`, 4 bytes; the context is called under the
            // state's lock.
            unsafe {
                let get: unsafe extern "system" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    u32,
                    u32,
                ) -> Hresult = self.context.method(CONTEXT_GET_DATA);
                get(
                    self.context.raw(),
                    self.query.raw(),
                    (&raw mut done).cast(),
                    4,
                    0,
                )
            }
        };
        check("ID3D11DeviceContext::GetData", result)?;
        // `S_FALSE`, 1, while the GPU has not passed it.
        Ok(result == 0 && done != 0)
    }

    /// Signals the probe of the context's stream after what the context recorded ([`Probe`]),
    /// where a test made one.
    #[cfg(test)]
    fn signal_probe(&mut self) -> Result<(), String> {
        let Some(probe) = &mut self.probe else {
            return Ok(());
        };
        probe.value += 1;
        // SAFETY: the method is ID3D11DeviceContext4's `Signal`, of the immediate context under
        // the state's lock, of the fence its device opened.
        unsafe {
            let signal: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> Hresult =
                self.signals.method(CONTEXT4_SIGNAL);
            check(
                "ID3D11DeviceContext4::Signal",
                signal(self.signals.raw(), probe.opened.raw(), probe.value),
            )
        }
    }

    /// Flushes the draws' device's immediate context and the native device's, so that the
    /// objects released since are destroyed (module doc).
    fn flush_destroyed(&self) {
        for context in [&self.context, &self.native_context] {
            // SAFETY: the method is ID3D11DeviceContext's `Flush`, of one of the state's
            // immediate contexts, under the state's lock.
            unsafe {
                let flush: unsafe extern "system" fn(*mut c_void) = context.method(CONTEXT_FLUSH);
                flush(context.raw());
            }
        }
    }

    /// Makes the pipelines of the draws (module doc): a draw of each pixel shader into a
    /// texture of its target's format, with no view bound, and the wait for them, bounded by
    /// `bound`.
    fn make_pipelines(&mut self, bound: &Bound) -> Result<(), String> {
        let mut kept = Vec::new();
        for (depth, formats) in FORMATS.iter().enumerate() {
            for (plane, &format) in formats.targets.iter().enumerate() {
                let texture =
                    new_texture(&self.device, format, (2, 2), D3D11_BIND_RENDER_TARGET, 0)?;
                let mut out = null_mut();
                // SAFETY: the method is ID3D11Device's `CreateRenderTargetView`, of a texture of
                // the device's, in its own format.
                let result = unsafe {
                    let create: unsafe extern "system" fn(
                        *mut c_void,
                        *mut c_void,
                        *const c_void,
                        *mut *mut c_void,
                    ) -> Hresult = self.device.method(DEVICE_CREATE_RENDER_TARGET_VIEW);
                    create(self.device.raw(), texture.raw(), null(), &mut out)
                };
                let view = Com::made("CreateRenderTargetView", result, out)?;
                kept.push((texture, view, depth, plane));
            }
        }
        self.set_origin([0; 4]);
        let draws = kept
            .iter()
            .map(|(_, view, depth, plane)| (view, None, &self.pixel[*depth][*plane], (2, 2)));
        // SAFETY: the views and shaders are the device's, under the state's lock (`&mut self`).
        unsafe { self.encode_draws(draws) };
        (self.flush_and_wait(bound))
            .map(drop)
            .map_err(|why| why.to_string())
    }

    /// The bytes of `target`'s texels, of `texel` bytes each, read back by the native device once
    /// its last draw's wait has returned, row after row with nothing between them.
    fn read_back(&self, target: &Target, texel: u32) -> Result<Vec<u8>, String> {
        let (width, height) = target.size;
        let staging = {
            let desc = Texture2dDesc {
                width,
                height,
                mip_levels: 1,
                array_size: 1,
                format: target_format(&target.native),
                sample_count: 1,
                sample_quality: 0,
                usage: 3,
                bind_flags: 0,
                cpu_access_flags: 0x2_0000,
                misc_flags: 0,
            };
            texture_of(&self.native, &desc)?
        };
        // SAFETY: the method is ID3D11DeviceContext's `CopyResource`, between textures of the
        // native device of one format and size.
        unsafe {
            let copy: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
                self.native_context.method(CONTEXT_COPY_RESOURCE);
            copy(
                self.native_context.raw(),
                staging.raw(),
                target.native.raw(),
            );
        }
        #[repr(C)]
        struct Mapped {
            data: *const u8,
            row_pitch: u32,
            depth_pitch: u32,
        }
        let mut mapped = Mapped {
            data: null(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        // SAFETY: the methods are ID3D11DeviceContext's `Map` and `Unmap`, of a staging texture
        // of the device's for reading, whose rows are `row_pitch` apart while it is mapped.
        unsafe {
            let map: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                u32,
                *mut Mapped,
            ) -> Hresult = self.native_context.method(CONTEXT_MAP);
            check(
                "ID3D11DeviceContext::Map",
                map(
                    self.native_context.raw(),
                    staging.raw(),
                    0,
                    1,
                    0,
                    &mut mapped,
                ),
            )?;
            let row = (width * texel) as usize;
            let mut bytes = Vec::with_capacity(row * height as usize);
            for y in 0..height as usize {
                let at = mapped.data.add(y * mapped.row_pitch as usize);
                bytes.extend_from_slice(std::slice::from_raw_parts(at, row));
            }
            let unmap: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
                self.native_context.method(CONTEXT_UNMAP);
            unmap(self.native_context.raw(), staging.raw(), 0);
            Ok(bytes)
        }
    }
}

/// A direct queue on `device`, which the Direct3D 11 device records onto.
fn direct_queue(device: &Com) -> Result<Com, String> {
    let desc = CommandQueueDesc {
        type_: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut out = null_mut();
    // SAFETY: the method is ID3D12Device's `CreateCommandQueue`, with a valid description and
    // ID3D12CommandQueue's IID.
    let result = unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *const CommandQueueDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult = device.method(DEVICE_CREATE_COMMAND_QUEUE);
        create(device.raw(), &desc, &IID_ID3D12_COMMAND_QUEUE, &mut out)
    };
    Com::made("CreateCommandQueue", result, out)
}

/// A fence of `device`'s, at 0, of `D3D12_FENCE_FLAGS` `flags`.
fn new_fence(device: &Com, flags: u32) -> Result<Com, String> {
    let mut out = null_mut();
    // SAFETY: the method is ID3D12Device's `CreateFence`, with ID3D12Fence's IID.
    let result = unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            u64,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult = device.method(DEVICE_CREATE_FENCE);
        create(device.raw(), 0, flags, &IID_ID3D12_FENCE, &mut out)
    };
    Com::made("CreateFence", result, out)
}

/// `fence`, a fence of `d3d12`'s made shared (`D3D12_FENCE_FLAG_SHARED`), as `device`, the
/// Direct3D 11 device over it, opens it (`ID3D11Device5::OpenSharedFence`) from an NT handle of
/// it (`ID3D12Device::CreateSharedHandle`), which is closed once it is open: an `ID3D11Fence`
/// for the device's context to signal.
fn open_fence(d3d12: &Com, fence: &Com, device: &Com) -> Result<Com, String> {
    let mut handle = null_mut();
    // SAFETY: the method is ID3D12Device's `CreateSharedHandle`, of a fence of the device's made
    // shared, with no security attributes and no name, and `GENERIC_ALL`, the one access it
    // takes.
    let result = unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            u32,
            *const u16,
            *mut *mut c_void,
        ) -> Hresult = d3d12.method(DEVICE_CREATE_SHARED_HANDLE);
        create(
            d3d12.raw(),
            fence.raw(),
            null(),
            GENERIC_ALL,
            null(),
            &mut handle,
        )
    };
    check("ID3D12Device::CreateSharedHandle", result)?;
    let handle = NonNull::new(handle)
        .map(Handle)
        .ok_or_else(|| "ID3D12Device::CreateSharedHandle made no handle".to_owned())?;
    let device5 = device.query(&IID_ID3D11_DEVICE5, "ID3D11Device5")?;
    let mut out = null_mut();
    // SAFETY: the method is ID3D11Device5's `OpenSharedFence`, of an NT handle of ours, open
    // for the call, with ID3D11Fence's IID.
    let result = unsafe {
        let open: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> Hresult = device5.method(DEVICE5_OPEN_SHARED_FENCE);
        open(
            device5.raw(),
            handle.0.as_ptr(),
            &IID_ID3D11_FENCE,
            &mut out,
        )
    };
    Com::made("OpenSharedFence", result, out)
}

/// An event query of `device`'s (`D3D11_QUERY_EVENT`), which a draw whose signal of the fence
/// was refused waits on (module doc, "When a wait fails").
fn event_query(device: &Com) -> Result<Com, String> {
    let desc = QueryDesc {
        query: D3D11_QUERY_EVENT,
        misc_flags: 0,
    };
    let mut out = null_mut();
    // SAFETY: the method is ID3D11Device's `CreateQuery`, with a valid description.
    let result = unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *const QueryDesc,
            *mut *mut c_void,
        ) -> Hresult = device.method(DEVICE_CREATE_QUERY);
        create(device.raw(), &desc, &mut out)
    };
    Com::made("CreateQuery (D3D11_QUERY_EVENT)", result, out)
}

/// The Direct3D 11 device over `device` that records onto `queue`, its immediate context, and
/// its `ID3D11On12Device`.
fn on12_device(device: &Com, queue: &Com) -> Result<(Com, Com, Com), String> {
    let create = system_function("d3d11.dll", c"D3D11On12CreateDevice")?;
    // SAFETY: the function is `D3D11On12CreateDevice` (d3d11on12.h).
    let create = unsafe { std::mem::transmute::<NonNull<c_void>, D3d11On12CreateDevice>(create) };
    let queues = [queue.raw()];
    let (mut made, mut context, mut level) = (null_mut(), null_mut(), 0);
    // SAFETY: the device and queue are Direct3D 12's; the device's feature levels are its
    // defaults; the outputs are written once each.
    let result = unsafe {
        create(
            device.raw(),
            0,
            null(),
            0,
            queues.as_ptr(),
            1,
            0,
            &mut made,
            &mut context,
            &mut level,
        )
    };
    let made = Com::made("D3D11On12CreateDevice", result, made)?;
    let context = Com::made("D3D11On12CreateDevice's context", result, context)?;
    let on12 = made.query(&IID_ID3D11_ON12_DEVICE, "ID3D11On12Device")?;
    Ok((made, context, on12))
}

/// The native Direct3D 11 device on the DXGI adapter of `luid`, or on the default adapter for
/// `None`, and its immediate context.
fn native_device(luid: Option<[u8; 8]>) -> Result<(Com, Com), String> {
    let create = system_function("d3d11.dll", c"D3D11CreateDevice")?;
    // SAFETY: the function is `D3D11CreateDevice` (d3d11.h).
    let create = unsafe { std::mem::transmute::<NonNull<c_void>, D3d11CreateDevice>(create) };
    let adapter = luid.map(adapter_of).transpose()?;
    let driver = match adapter {
        Some(_) => D3D_DRIVER_TYPE_UNKNOWN,
        None => D3D_DRIVER_TYPE_HARDWARE,
    };
    let (mut made, mut context, mut level) = (null_mut(), null_mut(), 0);
    // SAFETY: the adapter is null or DXGI's; no software module, no flags, the default feature
    // levels; the outputs are written once each.
    let result = unsafe {
        create(
            adapter.as_ref().map_or(null_mut(), Com::raw),
            driver,
            null_mut(),
            0,
            null(),
            0,
            D3D11_SDK_VERSION,
            &mut made,
            &mut level,
            &mut context,
        )
    };
    let made = Com::made("D3D11CreateDevice", result, made)?;
    let context = Com::made("D3D11CreateDevice's context", result, context)?;
    Ok((made, context))
}

/// Whether `device` answers `ExtendedResourceSharing` (`D3D11_FEATURE_DATA_D3D11_OPTIONS`'s
/// last of 14 `BOOL`s).
fn extended_resource_sharing(device: &Com) -> Result<bool, String> {
    let mut options = [0i32; 14];
    // SAFETY: the method is ID3D11Device's `CheckFeatureSupport`, of the options' 56 bytes.
    let result = unsafe {
        let check_support: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *mut c_void,
            u32,
        ) -> Hresult = device.method(DEVICE_CHECK_FEATURE_SUPPORT);
        check_support(
            device.raw(),
            D3D11_FEATURE_D3D11_OPTIONS,
            options.as_mut_ptr().cast(),
            56,
        )
    };
    check("CheckFeatureSupport (D3D11_OPTIONS)", result)?;
    Ok(options[13] != 0)
}

/// `source`'s `main`, compiled for `target` by `D3DCompile`.
fn compile(source: &str, target: &CStr) -> Result<Vec<u8>, String> {
    let compile = system_function("d3dcompiler_47.dll", c"D3DCompile")?;
    // SAFETY: the function is `D3DCompile` (d3dcompiler.h).
    let compile = unsafe { std::mem::transmute::<NonNull<c_void>, D3dCompile>(compile) };
    let (mut code, mut errors) = (null_mut(), null_mut());
    // SAFETY: the source is `source.len()` bytes; no name, defines or includes; the entry point
    // and target are NUL-terminated; the outputs are written once each.
    let result = unsafe {
        compile(
            source.as_ptr().cast(),
            source.len(),
            null(),
            null(),
            null_mut(),
            c"main".as_ptr(),
            target.as_ptr(),
            0,
            0,
            &mut code,
            &mut errors,
        )
    };
    let errors = Com::made("D3DCompile's errors", 0, errors).ok();
    if let Err(why) = check("D3DCompile", result) {
        let said = errors.as_ref().map(blob_bytes).unwrap_or_default();
        return Err(format!(
            "{why} for {}: {}",
            target.to_string_lossy(),
            String::from_utf8_lossy(&said)
        ));
    }
    Ok(blob_bytes(&Com::made("D3DCompile", result, code)?))
}

/// A blob's bytes (`ID3DBlob`).
fn blob_bytes(blob: &Com) -> Vec<u8> {
    // SAFETY: the methods are ID3DBlob's `GetBufferPointer` and `GetBufferSize`, whose bytes
    // live as long as the blob.
    unsafe {
        let pointer: unsafe extern "system" fn(*mut c_void) -> *const u8 =
            blob.method(BLOB_GET_BUFFER_POINTER);
        let size: unsafe extern "system" fn(*mut c_void) -> usize =
            blob.method(BLOB_GET_BUFFER_SIZE);
        let (pointer, size) = (pointer(blob.raw()), size(blob.raw()));
        if pointer.is_null() {
            return Vec::new();
        }
        std::slice::from_raw_parts(pointer, size).to_vec()
    }
}

/// A shader of `device`'s from `code`, by its method `index` (`CreateVertexShader` or
/// `CreatePixelShader`, which take the same arguments).
fn shader(device: &Com, index: usize, code: &[u8]) -> Result<Com, String> {
    let mut out = null_mut();
    // SAFETY: the method is ID3D11Device's `CreateVertexShader` or `CreatePixelShader`, of
    // compiled code, with no class linkage.
    let result = unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            usize,
            *mut c_void,
            *mut *mut c_void,
        ) -> Hresult = device.method(index);
        create(
            device.raw(),
            code.as_ptr().cast(),
            code.len(),
            null_mut(),
            &mut out,
        )
    };
    Com::made("CreateVertexShader or CreatePixelShader", result, out)
}

/// A constant buffer of `device`'s of 16 bytes, in the GPU's memory.
fn constant_buffer(device: &Com) -> Result<Com, String> {
    let desc = BufferDesc {
        byte_width: 16,
        usage: 0,
        bind_flags: D3D11_BIND_CONSTANT_BUFFER,
        cpu_access_flags: 0,
        misc_flags: 0,
        structure_byte_stride: 0,
    };
    let mut out = null_mut();
    // SAFETY: the method is ID3D11Device's `CreateBuffer`, with a valid description and no
    // first bytes.
    let result = unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *const BufferDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> Hresult = device.method(DEVICE_CREATE_BUFFER);
        create(device.raw(), &desc, null(), &mut out)
    };
    Com::made("CreateBuffer", result, out)
}

/// A texture of `device`'s of `format`, `size` big, in the GPU's memory, bound as `bind` with
/// `misc`.
fn new_texture(
    device: &Com,
    format: u32,
    size: (u32, u32),
    bind: u32,
    misc: u32,
) -> Result<Com, String> {
    let desc = Texture2dDesc {
        width: size.0,
        height: size.1,
        mip_levels: 1,
        array_size: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        usage: 0,
        bind_flags: bind,
        cpu_access_flags: 0,
        misc_flags: misc,
    };
    texture_of(device, &desc)
}

/// A texture of `device`'s as `desc` describes it, with no first texels.
fn texture_of(device: &Com, desc: &Texture2dDesc) -> Result<Com, String> {
    let mut out = null_mut();
    // SAFETY: the method is ID3D11Device's `CreateTexture2D`, with a valid description and no
    // first texels.
    let result = unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *const Texture2dDesc,
            *const c_void,
            *mut *mut c_void,
        ) -> Hresult = device.method(DEVICE_CREATE_TEXTURE_2D);
        create(device.raw(), desc, null(), &mut out)
    };
    Com::made("CreateTexture2D", result, out)
}

/// The format of `texture`, an `ID3D11Texture2D` (`GetDesc`).
fn target_format(texture: &Com) -> u32 {
    let mut desc = Texture2dDesc {
        width: 0,
        height: 0,
        mip_levels: 0,
        array_size: 0,
        format: 0,
        sample_count: 0,
        sample_quality: 0,
        usage: 0,
        bind_flags: 0,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    // SAFETY: the method is ID3D11Texture2D's `GetDesc` (method 10), which writes the
    // description.
    unsafe {
        let get: unsafe extern "system" fn(*mut c_void, *mut Texture2dDesc) = texture.method(10);
        get(texture.raw(), &mut desc);
    }
    desc.format
}

/// An NT handle of `texture`, a shared texture, for reading and writing.
fn share(texture: &Com) -> Result<Handle, String> {
    let resource = texture.query(&IID_IDXGI_RESOURCE1, "IDXGIResource1")?;
    let mut handle = null_mut();
    // SAFETY: the method is IDXGIResource1's `CreateSharedHandle`, with no security attributes
    // and no name.
    let result = unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            u32,
            *const u16,
            *mut *mut c_void,
        ) -> Hresult = resource.method(RESOURCE1_CREATE_SHARED_HANDLE);
        create(
            resource.raw(),
            null(),
            DXGI_SHARED_RESOURCE_READ_WRITE,
            null(),
            &mut handle,
        )
    };
    check("IDXGIResource1::CreateSharedHandle", result)?;
    NonNull::new(handle)
        .map(Handle)
        .ok_or_else(|| "IDXGIResource1::CreateSharedHandle made no handle".to_owned())
}

/// Waits on this thread until `fence`, an `ID3D12Fence`, reaches `value`, by `due` and then
/// `bound`'s hold past it ([`within`]): on an event of the wait's own, so that waits on several threads need no lock;
/// where a call of that wait fails, by polling the fence's value within the same bounds (module
/// doc, "When a wait fails"). Answers how it waited; [`DrawError::Failed`] where the device was
/// removed, and [`DrawError::Unwaited`] where the hold passed with the fence short of `value`.
fn wait_for(bound: &Bound, due: MonoTime, fence: &Com, value: u64) -> Result<Waited, DrawError> {
    if let Some(reached) = reached(fence, value) {
        return reached.map(|()| Waited::in_time(WaitedOn::Fence));
    }
    // Open until the wait ends, so that the fence never sets a handle closed meanwhile.
    let mut event = None;
    let failed = match on_event(fence, value, &mut event) {
        Ok(made) => {
            let set = within(bound, due, "the fence's event", |until| {
                set_by(&*bound.runtime, until, made)
            });
            match set {
                Some((Ok(()), held)) => match reached(fence, value) {
                    Some(reached) => {
                        return reached.map(|()| Waited {
                            on: WaitedOn::Fence,
                            held,
                        });
                    }
                    None => Ok(format!(
                        "the fence answers {} once its event is set for {value}",
                        completed(fence)
                    )),
                },
                Some((Err(why), _)) => Ok(why),
                None => Err(unanswered("the fence's event", bound)),
            }
        }
        Err(why) => Ok(why),
    };
    let waited = failed.and_then(|failed| {
        log::warn!(
            kind:% = failed;
            "the Direct3D 11 draws into a video cache's planes: their wait on their fence's \
             event failed ({failed}), so the fence's value is polled"
        );
        poll(bound, due, "the fence's value", || reached(fence, value)).map(|((), held)| Waited {
            on: WaitedOn::Polled,
            held,
        })
    });
    if matches!(waited, Err(DrawError::Unwaited(_))) {
        // The fence may set it yet, as late as the process's end its caller makes.
        std::mem::forget(event);
    }
    waited
}

/// Waits on this thread until the GPU passed the event query's last end, as `look` answers it
/// (`State::query_done`), where the context's signal of the fence was refused, `refused` why
/// (module doc, "When a wait fails"): polled by `due` and then `bound`'s hold past it. [`DrawError::Failed`] where the
/// query's call fails with `fence`, the draws' `ID3D12Fence`, answering `UINT64_MAX`, as a
/// removed device's fence does; [`DrawError::Unwaited`] at once where it fails otherwise, no wait
/// left to answer, or where the hold passed.
fn wait_for_query(
    bound: &Bound,
    due: MonoTime,
    fence: &Com,
    refused: &str,
    mut look: impl FnMut() -> Result<bool, String>,
) -> Result<Waited, DrawError> {
    log::warn!(
        kind:% = refused;
        "the Direct3D 11 draws into a video cache's planes: the context's signal of their fence \
         was refused ({refused}), so they are flushed and waited for on an event query"
    );
    let failed = |why: String| match completed(fence) {
        u64::MAX => DrawError::Failed("the device was removed".to_owned()),
        _ => DrawError::Unwaited(format!("{refused}, and the event query after them: {why}")),
    };
    poll(bound, due, "the event query", || match look() {
        Ok(true) => Some(Ok(())),
        Ok(false) => None,
        Err(why) => Some(Err(failed(why))),
    })
    .map(|((), held)| Waited {
        on: WaitedOn::Queried,
        held,
    })
}

/// Sets an event of the wait's own, kept in `event`, on `fence`'s reaching `value`: the event's
/// handle; `Err` naming the call that failed.
fn on_event(fence: &Com, value: u64, event: &mut Option<Handle>) -> Result<*mut c_void, String> {
    let made = if refused(Call::CreateEvent) {
        null_mut()
    } else {
        // SAFETY: an auto-reset event, unnamed, with no security attributes; closed as the
        // handle drops.
        unsafe { CreateEventW(null(), 0, 0, null()) }
    };
    let made = NonNull::new(made)
        .ok_or_else(|| format!("CreateEventW: {}", std::io::Error::last_os_error()))?;
    let made = event.insert(Handle(made)).0.as_ptr();
    // SAFETY: the method is ID3D12Fence's `SetEventOnCompletion`, with the wait's event, which
    // is open until the wait ends ([`wait_for`]).
    unsafe {
        let on_completion: unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> Hresult =
            fence.method(FENCE_SET_EVENT_ON_COMPLETION);
        let result = if refused(Call::SetEventOnCompletion) {
            E_OUTOFMEMORY
        } else {
            on_completion(fence.raw(), value, made)
        };
        check("ID3D12Fence::SetEventOnCompletion", result)?;
    }
    Ok(made)
}

/// Waits on this thread until `event`, a wait's own ([`on_event`]), is set, or `until` has
/// passed on `runtime`'s clock: `None` past it, and `Err` where the wait failed.
fn set_by(
    runtime: &dyn Runtime,
    until: MonoTime,
    event: *mut c_void,
) -> Option<Result<(), String>> {
    loop {
        let left = until.saturating_duration_since(runtime.now());
        if left.is_zero() {
            return None;
        }
        // Whole milliseconds, rounded up, short of `INFINITE` (`u32::MAX`): a timeout passed on
        // the host's clock, which the runtime's is asked again after.
        let millis = u32::try_from(left.as_nanos().div_ceil(1_000_000))
            .map_or(u32::MAX - 1, |millis| millis.min(u32::MAX - 1));
        let waited = if refused(Call::WaitForSingleObject) {
            WAIT_FAILED
        } else {
            // SAFETY: the wait's event, open until the wait ends ([`wait_for`]).
            unsafe { WaitForSingleObject(event, millis) }
        };
        match waited {
            WAIT_OBJECT_0 => return Some(Ok(())),
            WAIT_TIMEOUT => {}
            _ => {
                return Some(Err(format!(
                    "WaitForSingleObject answered {waited:#x}: {}",
                    std::io::Error::last_os_error()
                )));
            }
        }
    }
}

/// Whether `fence`, an `ID3D12Fence`, has reached `value`: `None` while it has not, and
/// [`DrawError::Failed`] where it answers `UINT64_MAX`, as a removed device's fence does.
fn reached(fence: &Com, value: u64) -> Option<Result<(), DrawError>> {
    match completed(fence) {
        u64::MAX => Some(Err(DrawError::Failed("the device was removed".to_owned()))),
        reached if reached >= value => Some(Ok(())),
        _ => None,
    }
}

/// `look`'s answer, asked now and after each of the crate's pauses between a poll's questions
/// (`crate::core::device_wait::poll_until`) until it has one, by `due` and then `bound`'s hold
/// past it ([`within`]), with whether it came only in the hold; past the hold, [`unanswered`],
/// naming `what` it polled.
fn poll<T>(
    bound: &Bound,
    due: MonoTime,
    what: &str,
    mut look: impl FnMut() -> Option<Result<T, DrawError>>,
) -> Result<(T, bool), DrawError> {
    let polled = within(bound, due, what, |until| {
        poll_until(&*bound.runtime, until, &mut look)
    });
    match polled {
        Some((answer, held)) => answer.map(|answer| (answer, held)),
        None => Err(unanswered(what, bound)),
    }
}

/// `wait`'s answer by `due`, the wait's deadline (module doc, "When a wait fails"), or, where it
/// gave none by then, the GPU's work stalled, by `bound`'s hold past it,
/// the first stall of each `what` waited on logged: with whether it came only in the hold, and
/// `None` where it gave none by either. `wait` answers by the instant it is given, or `None` past
/// it; asked with a deadline passed, once more.
fn within<T>(
    bound: &Bound,
    due: MonoTime,
    what: &str,
    mut wait: impl FnMut(MonoTime) -> Option<T>,
) -> Option<(T, bool)> {
    if let Some(answer) = wait(due) {
        return Some((answer, false));
    }
    log::warn!(
        kind:% = format!("a stall on {what}");
        "the Direct3D 11 draws into a video cache's planes: {what} did not answer the GPU done \
         with them in {:.1} s, so their wait holds up to {:.1} s more",
        DEVICE_WAIT.as_secs_f64(),
        bound.hold.as_secs_f64()
    );
    wait(due.saturating_add(bound.hold)).map(|answer| (answer, true))
}

/// A wait that `what` it asked did not answer within `bound`, [`DEVICE_WAIT`] and its hold after
/// it: [`DrawError::Unwaited`].
fn unanswered(what: &str, bound: &Bound) -> DrawError {
    DrawError::Unwaited(format!(
        "{what} did not answer the GPU done with the draws in {:.1} s",
        (DEVICE_WAIT + bound.hold).as_secs_f64()
    ))
}

/// `fence`'s value, an `ID3D12Fence`'s.
fn completed(fence: &Com) -> u64 {
    // SAFETY: the method is ID3D12Fence's `GetCompletedValue`.
    unsafe {
        let completed: unsafe extern "system" fn(*mut c_void) -> u64 =
            fence.method(FENCE_GET_COMPLETED_VALUE);
        completed(fence.raw())
    }
}

/// A call of a draw's submission or of its wait that a test refuses on its thread
/// ([`refused`]), so that the paths past its failure run on a device that does not fail it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    /// `CreateEventW`, of a wait's event: it makes none.
    CreateEvent,
    /// `ID3D12Fence::SetEventOnCompletion`: it answers `E_OUTOFMEMORY`.
    SetEventOnCompletion,
    /// `WaitForSingleObject` on the event: it answers `WAIT_FAILED`.
    WaitForSingleObject,
    /// `ID3D11DeviceContext4::Signal` of the draws' fence: it answers `E_OUTOFMEMORY`.
    Signal,
    /// `ID3D11DeviceContext4::Signal` of the draws' fence: it is not made, and answers `S_OK`,
    /// so that the fence stays short of the draws' value, as where the GPU never finishes them.
    HeldSignal,
    /// `ID3D11DeviceContext::GetData` of the event query: it answers `E_OUTOFMEMORY`.
    GetData,
}

/// `E_OUTOFMEMORY`, a refused call's answer ([`refused`]).
const E_OUTOFMEMORY: Hresult = 0x8007_000e_u32.cast_signed();

/// `WAIT_FAILED`, a refused wait's answer ([`refused`]).
const WAIT_FAILED: u32 = u32::MAX;

#[cfg(test)]
thread_local! {
    /// The calls a test refuses on this thread ([`refused`]).
    static REFUSING: std::cell::Cell<&'static [Call]> = const { std::cell::Cell::new(&[]) };
    /// How many times one of them was met since the test began refusing them.
    static REFUSALS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whether a test refuses `call` on this thread, counted where it does (`tests`' `refusing`):
/// never outside the tests, where the call is made.
fn refused(call: Call) -> bool {
    #[cfg(test)]
    if REFUSING.get().contains(&call) {
        REFUSALS.set(REFUSALS.get() + 1);
        return true;
    }
    #[cfg(not(test))]
    let _ = call;
    false
}

#[cfg(test)]
mod tests;
