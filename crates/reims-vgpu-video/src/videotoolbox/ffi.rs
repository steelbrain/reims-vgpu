//! The C calls of CoreFoundation, CoreMedia, CoreVideo, IOSurface and VideoToolbox the module
//! makes, declared here as their public API documents them: the types are their C types, each
//! object a pointer the module retains and releases itself ([`super::Cf`]).

#![allow(non_upper_case_globals, non_snake_case)]

use std::ffi::c_void;

/// `CFTypeRef`: any CoreFoundation object.
pub(super) type CFTypeRef = *const c_void;
/// `CFAllocatorRef`; null is the default allocator.
pub(super) type CFAllocatorRef = *const c_void;
pub(super) type CFDictionaryRef = *const c_void;
pub(super) type CFStringRef = *const c_void;
pub(super) type CFNumberRef = *const c_void;
pub(super) type CFBooleanRef = *const c_void;
pub(super) type CFIndex = isize;
/// `OSStatus`: 0 is `noErr`.
pub(super) type OSStatus = i32;
/// `CMFormatDescriptionRef`, a `CMVideoFormatDescriptionRef` here.
pub(super) type CMFormatDescriptionRef = *const c_void;
pub(super) type CMBlockBufferRef = *const c_void;
pub(super) type CMSampleBufferRef = *const c_void;
/// `CVImageBufferRef`, which is a `CVPixelBufferRef` here.
pub(super) type CVPixelBufferRef = *const c_void;
pub(super) type IOSurfaceRef = *const c_void;
pub(super) type VTDecompressionSessionRef = *const c_void;
/// `VTCompressionSessionRef`, a `VTSessionRef`.
pub(super) type VTCompressionSessionRef = *const c_void;
pub(super) type CVPixelBufferPoolRef = *const c_void;
pub(super) type CFArrayRef = *const c_void;
pub(super) type CFDataRef = *const c_void;
pub(super) type CFTypeID = usize;

pub(super) const kCFNumberSInt32Type: CFIndex = 3;
pub(super) const kCFNumberSInt64Type: CFIndex = 4;
pub(super) const kCFNumberFloat64Type: CFIndex = 6;
pub(super) const kCFStringEncodingUTF8: u32 = 0x0800_0100;
pub(super) const kCMTimeFlags_Valid: u32 = 1;
pub(super) const kVTEncodeInfo_FrameDropped: u32 = 1 << 1;
pub(super) const kCMBlockBufferAssureMemoryNowFlag: u32 = 1;
pub(super) const kIOSurfaceLockReadOnly: u32 = 1;
/// `kCMVideoCodecType_H264`, `avc1`.
pub(super) const kCMVideoCodecType_H264: u32 = u32::from_be_bytes(*b"avc1");
/// `kCMVideoCodecType_HEVC`, `hvc1`.
pub(super) const kCMVideoCodecType_HEVC: u32 = u32::from_be_bytes(*b"hvc1");
/// `kCMVideoCodecType_VP9`, `vp09`.
pub(super) const kCMVideoCodecType_VP9: u32 = u32::from_be_bytes(*b"vp09");
/// `kCMVideoCodecType_AV1`, `av01`.
pub(super) const kCMVideoCodecType_AV1: u32 = u32::from_be_bytes(*b"av01");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CMTime {
    pub(super) value: i64,
    pub(super) timescale: i32,
    pub(super) flags: u32,
    pub(super) epoch: i64,
}

pub(super) type VTDecompressionOutputCallback = unsafe extern "C" fn(
    decompression_output_ref_con: *mut c_void,
    source_frame_ref_con: *mut c_void,
    status: OSStatus,
    info_flags: u32,
    image_buffer: CVPixelBufferRef,
    presentation_time_stamp: CMTime,
    presentation_duration: CMTime,
);

#[repr(C)]
pub(super) struct VTDecompressionOutputCallbackRecord {
    pub(super) decompression_output_callback: Option<VTDecompressionOutputCallback>,
    pub(super) decompression_output_ref_con: *mut c_void,
}

pub(super) type VTCompressionOutputCallback = unsafe extern "C" fn(
    output_callback_ref_con: *mut c_void,
    source_frame_ref_con: *mut c_void,
    status: OSStatus,
    info_flags: u32,
    sample_buffer: CMSampleBufferRef,
);

/// `CFArrayCallBacks`, whose address alone is taken.
#[repr(C)]
pub(super) struct CFArrayCallBacks {
    _opaque: [u8; 0],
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
    pub(super) static kCFBooleanFalse: CFBooleanRef;
    pub(super) static kCFTypeArrayCallBacks: CFArrayCallBacks;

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
    pub(super) fn CFBooleanGetValue(boolean: CFBooleanRef) -> u8;
    pub(super) fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
    pub(super) fn CFArrayGetTypeID() -> CFTypeID;
    pub(super) fn CFDictionaryGetTypeID() -> CFTypeID;
    pub(super) fn CFStringGetTypeID() -> CFTypeID;
    pub(super) fn CFDataGetTypeID() -> CFTypeID;
    pub(super) fn CFBooleanGetTypeID() -> CFTypeID;
    pub(super) fn CFArrayCreate(
        allocator: CFAllocatorRef,
        values: *const *const c_void,
        num_values: CFIndex,
        call_backs: *const CFArrayCallBacks,
    ) -> CFArrayRef;
    pub(super) fn CFArrayGetCount(the_array: CFArrayRef) -> CFIndex;
    pub(super) fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: CFIndex) -> *const c_void;
    pub(super) fn CFDictionaryGetValue(
        the_dict: CFDictionaryRef,
        key: *const c_void,
    ) -> *const c_void;
    pub(super) fn CFDataCreate(
        allocator: CFAllocatorRef,
        bytes: *const u8,
        length: CFIndex,
    ) -> CFDataRef;
    pub(super) fn CFDataGetLength(the_data: CFDataRef) -> CFIndex;
    pub(super) fn CFDataGetBytePtr(the_data: CFDataRef) -> *const u8;
    pub(super) fn CFStringCreateWithBytes(
        alloc: CFAllocatorRef,
        bytes: *const u8,
        num_bytes: CFIndex,
        encoding: u32,
        is_external_representation: u8,
    ) -> CFStringRef;
    pub(super) fn CFStringGetLength(the_string: CFStringRef) -> CFIndex;
    pub(super) fn CFStringGetCString(
        the_string: CFStringRef,
        buffer: *mut u8,
        buffer_size: CFIndex,
        encoding: u32,
    ) -> u8;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    pub(super) fn CMVideoFormatDescriptionCreate(
        allocator: CFAllocatorRef,
        codec_type: u32,
        width: i32,
        height: i32,
        extensions: CFDictionaryRef,
        format_description_out: *mut CMFormatDescriptionRef,
    ) -> OSStatus;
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
    pub(super) static kCMSampleAttachmentKey_NotSync: CFStringRef;
    pub(super) static kCMSampleAttachmentKey_DependsOnOthers: CFStringRef;
    pub(super) static kCMSampleAttachmentKey_IsDependedOnByOthers: CFStringRef;
    pub(super) static kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: CFStringRef;

    pub(super) fn CMSampleBufferGetDataBuffer(sbuf: CMSampleBufferRef) -> CMBlockBufferRef;
    pub(super) fn CMSampleBufferGetFormatDescription(
        sbuf: CMSampleBufferRef,
    ) -> CMFormatDescriptionRef;
    pub(super) fn CMSampleBufferGetPresentationTimeStamp(sbuf: CMSampleBufferRef) -> CMTime;
    pub(super) fn CMSampleBufferGetDecodeTimeStamp(sbuf: CMSampleBufferRef) -> CMTime;
    pub(super) fn CMSampleBufferGetSampleAttachmentsArray(
        sbuf: CMSampleBufferRef,
        create_if_necessary: u8,
    ) -> CFArrayRef;
    pub(super) fn CMBlockBufferGetDataLength(the_buffer: CMBlockBufferRef) -> usize;
    pub(super) fn CMBlockBufferCopyDataBytes(
        the_source_buffer: CMBlockBufferRef,
        offset_to_data: usize,
        data_length: usize,
        destination: *mut c_void,
    ) -> OSStatus;
    pub(super) fn CMFormatDescriptionGetExtension(
        desc: CMFormatDescriptionRef,
        extension_key: CFStringRef,
    ) -> CFTypeRef;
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
    pub(super) fn CVPixelBufferPoolCreatePixelBuffer(
        allocator: CFAllocatorRef,
        pixel_buffer_pool: CVPixelBufferPoolRef,
        pixel_buffer_out: *mut CVPixelBufferRef,
    ) -> i32;
    pub(super) fn CVPixelBufferGetPixelFormatType(pixel_buffer: CVPixelBufferRef) -> u32;
    pub(super) fn CVPixelBufferGetWidth(pixel_buffer: CVPixelBufferRef) -> usize;
    pub(super) fn CVPixelBufferGetHeight(pixel_buffer: CVPixelBufferRef) -> usize;
    #[cfg(test)]
    pub(super) fn CVPixelBufferCreateWithPlanarBytes(
        allocator: CFAllocatorRef,
        width: usize,
        height: usize,
        pixel_format_type: u32,
        data_ptr: *mut c_void,
        data_size: usize,
        number_of_planes: usize,
        plane_base_address: *mut *mut c_void,
        plane_width: *mut usize,
        plane_height: *mut usize,
        plane_bytes_per_row: *mut usize,
        release_callback: *const c_void,
        release_ref_con: *mut c_void,
        pixel_buffer_attributes: CFDictionaryRef,
        pixel_buffer_out: *mut CVPixelBufferRef,
    ) -> i32;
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
    pub(super) fn IOSurfaceGetBytesPerRowOfPlane(buffer: IOSurfaceRef, plane_index: usize)
    -> usize;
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
    pub(super) static kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder:
        CFStringRef;
    pub(super) static kVTPropertySupportedValueListKey: CFStringRef;
    pub(super) static kVTEncodeFrameOptionKey_ForceKeyFrame: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_ProfileLevel: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_AverageBitRate: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_DataRateLimits: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_ConstantBitRate: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_Quality: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_MaxKeyFrameInterval: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_AllowFrameReordering: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_ExpectedFrameRate: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_H264EntropyMode: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_ColorPrimaries: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_TransferFunction: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_YCbCrMatrix: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_PixelAspectRatio: CFStringRef;
    pub(super) static kVTCompressionPropertyKey_MaxFrameDelayCount: CFStringRef;

    pub(super) fn VTIsHardwareDecodeSupported(codec_type: u32) -> u8;
    pub(super) fn VTRegisterSupplementalVideoDecoderIfAvailable(codec_type: u32);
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
    pub(super) fn VTCompressionSessionCreate(
        allocator: CFAllocatorRef,
        width: i32,
        height: i32,
        codec_type: u32,
        encoder_specification: CFDictionaryRef,
        source_image_buffer_attributes: CFDictionaryRef,
        compressed_data_allocator: CFAllocatorRef,
        output_callback: Option<VTCompressionOutputCallback>,
        output_callback_ref_con: *mut c_void,
        compression_session_out: *mut VTCompressionSessionRef,
    ) -> OSStatus;
    pub(super) fn VTCompressionSessionPrepareToEncodeFrames(
        session: VTCompressionSessionRef,
    ) -> OSStatus;
    pub(super) fn VTCompressionSessionGetPixelBufferPool(
        session: VTCompressionSessionRef,
    ) -> CVPixelBufferPoolRef;
    pub(super) fn VTCompressionSessionEncodeFrame(
        session: VTCompressionSessionRef,
        image_buffer: CVPixelBufferRef,
        presentation_time_stamp: CMTime,
        duration: CMTime,
        frame_properties: CFDictionaryRef,
        source_frame_ref_con: *mut c_void,
        info_flags_out: *mut u32,
    ) -> OSStatus;
    pub(super) fn VTCompressionSessionCompleteFrames(
        session: VTCompressionSessionRef,
        complete_until_presentation_time_stamp: CMTime,
    ) -> OSStatus;
    pub(super) fn VTCompressionSessionInvalidate(session: VTCompressionSessionRef);
    pub(super) fn VTSessionSetProperty(
        session: *const c_void,
        property_key: CFStringRef,
        property_value: CFTypeRef,
    ) -> OSStatus;
    #[cfg(test)]
    pub(super) fn VTSessionCopySupportedPropertyDictionary(
        session: *const c_void,
        supported_property_dictionary_out: *mut CFDictionaryRef,
    ) -> OSStatus;
    pub(super) fn VTCopySupportedPropertyDictionaryForEncoder(
        width: i32,
        height: i32,
        codec_type: u32,
        encoder_specification: CFDictionaryRef,
        encoder_id_out: *mut CFStringRef,
        supported_properties_out: *mut CFDictionaryRef,
    ) -> OSStatus;
}
