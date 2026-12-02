//! The C calls of CoreFoundation, CoreMedia, CoreVideo, IOSurface and VideoToolbox the module
//! makes, declared here as their public API documents them: the types are their C types, each
//! object a pointer the module retains and releases itself ([`super::Cf`]).

#![allow(non_upper_case_globals, non_snake_case)]

use std::ffi::c_void;

/// `CFTypeRef`: any CoreFoundation object.
pub(super) type CFTypeRef = *const c_void;
/// `CFAllocatorRef`; null is the default allocator.
pub(super) type CFAllocatorRef = *const c_void;
/// `CFDictionaryRef`.
pub(super) type CFDictionaryRef = *const c_void;
/// `CFStringRef`.
pub(super) type CFStringRef = *const c_void;
/// `CFNumberRef`.
pub(super) type CFNumberRef = *const c_void;
/// `CFBooleanRef`.
pub(super) type CFBooleanRef = *const c_void;
/// `CFIndex`.
pub(super) type CFIndex = isize;
/// `OSStatus`: 0 is `noErr`.
pub(super) type OSStatus = i32;
/// `CMFormatDescriptionRef`, a `CMVideoFormatDescriptionRef` here.
pub(super) type CMFormatDescriptionRef = *const c_void;
/// `CMBlockBufferRef`.
pub(super) type CMBlockBufferRef = *const c_void;
/// `CMSampleBufferRef`.
pub(super) type CMSampleBufferRef = *const c_void;
/// `CVImageBufferRef`, which is a `CVPixelBufferRef` here.
pub(super) type CVPixelBufferRef = *const c_void;
/// `IOSurfaceRef`.
pub(super) type IOSurfaceRef = *const c_void;
/// `VTDecompressionSessionRef`.
pub(super) type VTDecompressionSessionRef = *const c_void;

/// `kCFNumberSInt32Type`.
pub(super) const kCFNumberSInt32Type: CFIndex = 3;
/// `kCVPixelBufferLock_ReadOnly`.
pub(super) const kCVPixelBufferLock_ReadOnly: u64 = 1;
/// `kCMBlockBufferAssureMemoryNowFlag`.
pub(super) const kCMBlockBufferAssureMemoryNowFlag: u32 = 1;
/// `kIOSurfaceLockReadOnly`.
pub(super) const kIOSurfaceLockReadOnly: u32 = 1;
/// `kCMVideoCodecType_H264`, `avc1`.
pub(super) const kCMVideoCodecType_H264: u32 = u32::from_be_bytes(*b"avc1");
/// `kCMVideoCodecType_HEVC`, `hvc1`.
pub(super) const kCMVideoCodecType_HEVC: u32 = u32::from_be_bytes(*b"hvc1");

/// `CMTime`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CMTime {
    pub(super) value: i64,
    pub(super) timescale: i32,
    pub(super) flags: u32,
    pub(super) epoch: i64,
}

/// `VTDecompressionOutputCallback`.
pub(super) type VTDecompressionOutputCallback = unsafe extern "C" fn(
    decompression_output_ref_con: *mut c_void,
    source_frame_ref_con: *mut c_void,
    status: OSStatus,
    info_flags: u32,
    image_buffer: CVPixelBufferRef,
    presentation_time_stamp: CMTime,
    presentation_duration: CMTime,
);

/// `VTDecompressionOutputCallbackRecord`.
#[repr(C)]
pub(super) struct VTDecompressionOutputCallbackRecord {
    pub(super) decompression_output_callback: Option<VTDecompressionOutputCallback>,
    pub(super) decompression_output_ref_con: *mut c_void,
}

/// `CFDictionaryKeyCallBacks`, whose address alone is taken.
#[repr(C)]
pub(super) struct CFDictionaryKeyCallBacks {
    _opaque: [u8; 0],
}

/// `CFDictionaryValueCallBacks`, whose address alone is taken.
#[repr(C)]
pub(super) struct CFDictionaryValueCallBacks {
    _opaque: [u8; 0],
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    pub(super) static kCFTypeDictionaryKeyCallBacks: CFDictionaryKeyCallBacks;
    pub(super) static kCFTypeDictionaryValueCallBacks: CFDictionaryValueCallBacks;
    pub(super) static kCFBooleanTrue: CFBooleanRef;
    pub(super) static kCFAllocatorNull: CFAllocatorRef;

    pub(super) fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    pub(super) fn CFRelease(cf: CFTypeRef);
    pub(super) fn CFDictionaryCreate(
        allocator: CFAllocatorRef,
        keys: *const *const c_void,
        values: *const *const c_void,
        num_values: CFIndex,
        key_call_backs: *const CFDictionaryKeyCallBacks,
        value_call_backs: *const CFDictionaryValueCallBacks,
    ) -> CFDictionaryRef;
    pub(super) fn CFNumberCreate(
        allocator: CFAllocatorRef,
        the_type: CFIndex,
        value_ptr: *const c_void,
    ) -> CFNumberRef;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    pub(super) fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        allocator: CFAllocatorRef,
        parameter_set_count: usize,
        parameter_set_pointers: *const *const u8,
        parameter_set_sizes: *const usize,
        nal_unit_header_length: i32,
        format_description_out: *mut CMFormatDescriptionRef,
    ) -> OSStatus;
    pub(super) fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        allocator: CFAllocatorRef,
        parameter_set_count: usize,
        parameter_set_pointers: *const *const u8,
        parameter_set_sizes: *const usize,
        nal_unit_header_length: i32,
        extensions: CFDictionaryRef,
        format_description_out: *mut CMFormatDescriptionRef,
    ) -> OSStatus;
    pub(super) fn CMBlockBufferCreateWithMemoryBlock(
        structure_allocator: CFAllocatorRef,
        memory_block: *mut c_void,
        block_length: usize,
        block_allocator: CFAllocatorRef,
        custom_block_source: *const c_void,
        offset_to_data: usize,
        data_length: usize,
        flags: u32,
        block_buffer_out: *mut CMBlockBufferRef,
    ) -> OSStatus;
    pub(super) fn CMBlockBufferReplaceDataBytes(
        source_bytes: *const c_void,
        destination_buffer: CMBlockBufferRef,
        offset_into_destination: usize,
        data_length: usize,
    ) -> OSStatus;
    pub(super) fn CMSampleBufferCreateReady(
        allocator: CFAllocatorRef,
        data_buffer: CMBlockBufferRef,
        format_description: CMFormatDescriptionRef,
        num_samples: CFIndex,
        num_sample_timing_entries: CFIndex,
        sample_timing_array: *const c_void,
        num_sample_size_entries: CFIndex,
        sample_size_array: *const usize,
        sample_buffer_out: *mut CMSampleBufferRef,
    ) -> OSStatus;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    pub(super) static kCVPixelBufferPixelFormatTypeKey: CFStringRef;
    pub(super) static kCVPixelBufferWidthKey: CFStringRef;
    pub(super) static kCVPixelBufferHeightKey: CFStringRef;
    pub(super) static kCVPixelBufferIOSurfacePropertiesKey: CFStringRef;
    pub(super) static kCVPixelBufferBytesPerRowAlignmentKey: CFStringRef;
    pub(super) static kCVPixelBufferPlaneAlignmentKey: CFStringRef;

    pub(super) fn CVPixelBufferGetIOSurface(pixel_buffer: CVPixelBufferRef) -> IOSurfaceRef;
    pub(super) fn CVPixelBufferGetPixelFormatType(pixel_buffer: CVPixelBufferRef) -> u32;
    pub(super) fn CVPixelBufferGetWidth(pixel_buffer: CVPixelBufferRef) -> usize;
    pub(super) fn CVPixelBufferGetHeight(pixel_buffer: CVPixelBufferRef) -> usize;
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    pub(super) fn IOSurfaceGetID(buffer: IOSurfaceRef) -> u32;
    pub(super) fn IOSurfaceGetBaseAddress(buffer: IOSurfaceRef) -> *mut c_void;
    pub(super) fn IOSurfaceGetAllocSize(buffer: IOSurfaceRef) -> usize;
    pub(super) fn IOSurfaceGetPlaneCount(buffer: IOSurfaceRef) -> usize;
    pub(super) fn IOSurfaceGetBaseAddressOfPlane(
        buffer: IOSurfaceRef,
        plane_index: usize,
    ) -> *mut c_void;
    pub(super) fn IOSurfaceGetBytesPerRowOfPlane(buffer: IOSurfaceRef, plane_index: usize) -> usize;
    pub(super) fn IOSurfaceGetHeightOfPlane(buffer: IOSurfaceRef, plane_index: usize) -> usize;
    pub(super) fn IOSurfaceGetWidthOfPlane(buffer: IOSurfaceRef, plane_index: usize) -> usize;
    pub(super) fn IOSurfaceGetBytesPerElementOfPlane(
        buffer: IOSurfaceRef,
        plane_index: usize,
    ) -> usize;
    pub(super) fn IOSurfaceLock(buffer: IOSurfaceRef, options: u32, seed: *mut u32) -> i32;
    pub(super) fn IOSurfaceUnlock(buffer: IOSurfaceRef, options: u32, seed: *mut u32) -> i32;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    pub(super) static kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder:
        CFStringRef;

    pub(super) fn VTIsHardwareDecodeSupported(codec_type: u32) -> u8;
    pub(super) fn VTDecompressionSessionCreate(
        allocator: CFAllocatorRef,
        video_format_description: CMFormatDescriptionRef,
        video_decoder_specification: CFDictionaryRef,
        destination_image_buffer_attributes: CFDictionaryRef,
        output_callback: *const VTDecompressionOutputCallbackRecord,
        decompression_session_out: *mut VTDecompressionSessionRef,
    ) -> OSStatus;
    pub(super) fn VTDecompressionSessionDecodeFrame(
        session: VTDecompressionSessionRef,
        sample_buffer: CMSampleBufferRef,
        decode_flags: u32,
        source_frame_ref_con: *mut c_void,
        info_flags_out: *mut u32,
    ) -> OSStatus;
    pub(super) fn VTDecompressionSessionWaitForAsynchronousFrames(
        session: VTDecompressionSessionRef,
    ) -> OSStatus;
    pub(super) fn VTDecompressionSessionInvalidate(session: VTDecompressionSessionRef);
}
