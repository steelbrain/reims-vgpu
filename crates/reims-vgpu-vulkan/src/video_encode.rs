//! A GPU's H.264 and HEVC encoders on Vulkan Video ([`Encoder`]): `VK_KHR_video_queue`,
//! `VK_KHR_video_encode_queue`, `VK_KHR_video_encode_h264`, `VK_KHR_video_encode_h265` and
//! `VK_KHR_video_maintenance1` on a device of our own, over the physical device the platform's
//! device was opened on. A codec is offered where the driver answers its capabilities
//! ([`probe`]): HEVC is Main 8-bit 4:2:0, H.264 High 8-bit 4:2:0.
//!
//! **Why a device of our own.** The runtime's device is opened by `device_choice` with its floor's
//! extensions and features, and a device takes no extension after its creation. The encoder
//! therefore makes a second `VkDevice` on the same `VkPhysicalDevice` (the platform's own device
//! keeps its queues, its memory and its images untouched), with the video extensions and the two
//! features an encode needs: `VkPhysicalDeviceVideoMaintenance1FeaturesKHR{videoMaintenance1}` and
//! `VkPhysicalDeviceSynchronization2Features{synchronization2}`.
//!
//! **The calling sequence is the C reference's** (`vkenc.c`, measured on the 780M: CQP 43 KB, CBR
//! 403 KB, both decode whole with ffprobe and ffmpeg). Its constraints, each measured and each
//! kept here:
//!
//! 1. Every image and buffer with a `VIDEO_ENCODE_*` usage is made with a
//!    `VkVideoProfileListInfoKHR{profileCount = 1, pProfiles = &profile}` in its `pNext`. Without
//!    it `vkCmdEncodeVideoKHR` faults inside the driver.
//! 2. The encode-feedback query pool's `pNext` carries the `VkVideoProfileInfoKHR` itself, never a
//!    `VkVideoProfileListInfoKHR`: the list makes the driver `__fastfail` the process.
//! 3. The feedback query is recorded with `vkCmdBeginQuery`/`vkCmdEndQuery`.
//!    `VkVideoInlineQueryInfoKHR` hangs the encode queue and is never built here.
//! 4. With `rateControlMode` `DISABLED`, `layerCount` is 0 and `pLayers` is NULL.
//! 5. The reference slot `vkCmdBeginVideoCodingKHR` takes has `slotIndex` -1, unbound; the
//!    picture is activated by `pSetupReferenceSlot` (`slotIndex` 0) at the encode.
//! 6. `RefPicList0`/`RefPicList1` hold `0xFF` (`STD_VIDEO_H264_NO_REFERENCE_PICTURE`) in every
//!    entry.
//! 7. `videoMaintenance1` is chained at device creation (see above): a feedback pool made without
//!    it takes the process down with `__fastfail` and no `VkResult`.
//!
//! Beyond the C reference: the bitstream's offset is a multiple of
//! `minBitstreamBufferOffsetAlignment` (256 here), the coded extent is rounded up to
//! `encodeInputPictureGranularity` (16 by 16: 1080 becomes 1088) with the asked extent as the
//! SPS's crop, and the SPS/PPS are written here — `vkGetEncodedVideoSessionParametersKHR` is never
//! called, its SPS being unparseable with HRD/CPB syntax on the measured driver.
//!
//! **The source is a host-visible linear image.** The encode queue family lists no transfer bit
//! (`VK_QUEUE_VIDEO_ENCODE_BIT_KHR` alone, flags `0x40`), so no buffer-to-image copy is recorded on
//! it: the frame's planes are written into a `VK_IMAGE_TILING_LINEAR` `G8_B8R8` image from the CPU,
//! as `vkenc.c`'s `VKLINEAR` path does, and a barrier takes it to `VIDEO_ENCODE_SRC_KHR`.
//!
//! **What it encodes.** One IDR picture a call, CABAC, no B pictures, no reference lists. CBR
//! where the caller asks for it and the driver lists the mode, CQP (the caller's QP) otherwise.
//! Pictures the guest streams as P pictures are coded as IDRs for now: legal, and larger than they
//! need to be (the module's open work).
//!
//! H.264's pictures are one slice each; HEVC's are `maxSliceSegmentCount` slices, each starting at
//! a coding tree block of a 64 by 64 grid, because the driver codes a picture in slices and reads
//! one NALU entry per slice ([`hevc_slice_addresses`]). HEVC's parameter sets are written here as
//! H.264's are, and are measured off the working C reference (`experiments/vkenc_h265.c`): the SPS
//! sets `sample_adaptive_offset_enabled_flag` (the driver writes the two slice-header SAO flags
//! the flag makes room for) and `max_transform_hierarchy_depth_inter`/`_intra` of 1 (it codes a
//! residual quadtree); either at 0 and a decoder reads a flat grey picture without an error. HEVC
//! is coded at a fixed QP alone: its SPS writes no HRD the CBR mode would be read against.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::Handle as _;
use ash::vk::native as vstd;

/// The picture format the session encodes and its reference pictures are kept in: NV12, two
/// planes, 8 bits, 4:2:0.
const PICTURE_FORMAT: vk::Format = vk::Format::G8_B8R8_2PLANE_420_UNORM;

/// The most bytes one access unit may take in the bitstream buffer the encoder reads back.
const BITSTREAM_BYTES: u64 = 4 * 1024 * 1024;

/// How many of the session's DPB slots the arm turns over: one. The two-slot form the C reference
/// uses (`vkenc_gop.c`'s `NSLOTS`) faults this device's encoder a few pictures in — a null read in
/// `amdenc64.dll+0x30bce` through `amdvlk64.dll+0x2f61a9d`, with the slot's reference info and
/// `idr_pic_id` set as the reference sets them — so the arm codes one slot, every picture an IDR,
/// which both it and the reference run for hundreds of pictures. P pictures come back with the
/// device's answer to why its second slot faults.
const SLOTS_USED: u64 = 1;

/// The codec a session is asked of, in the wire's numbering (`RGFX_VIDEO_CODEC_H264` and
/// `RGFX_VIDEO_CODEC_HEVC`): the caller passes the codec it read off its guest's caps, and a
/// probe answers the same numbers.
pub const CODEC_H264: u32 = 1;
/// HEVC, the second codec this arm codes: H.265 Main, 8 bits, 4:2:0 (`hevc_*` below).
pub const CODEC_HEVC: u32 = 2;

/// `STD_VIDEO_H264_NO_REFERENCE_PICTURE`: an empty entry of a reference list.
const NO_REFERENCE_PICTURE: u8 = 0xFF;

/// `VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR`, which ash 0.38's bitflags do not name.
const CODING_CONTROL_ENCODE_RATE_CONTROL: u32 = 0b10;

/// `VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR`.
const CODING_CONTROL_RESET: u32 = 0b1;

/// What the probe read of a codec's encoder, in the caller's terms.
#[derive(Clone, Copy, Debug, Default)]
pub struct CodecCaps {
    /// The codec, in the caller's numbering.
    pub codec: u32,
    /// The profiles encoded, the caller's bits.
    pub profiles: u32,
    /// The highest level, the codec's numbering (`level_idc`, 40 is 4.0).
    pub max_level: u32,
    /// The smallest coded picture.
    pub min_size: [u32; 2],
    /// The largest coded picture.
    pub max_size: [u32; 2],
    /// `maxDpbSlots`.
    pub max_dpb_slots: u32,
    /// `maxActiveReferencePictures`.
    pub max_active_references: u32,
    /// The formats taken, the caller's bits.
    pub formats: u32,
    /// Whether the driver lists CBR.
    pub cbr: bool,
    /// The most consecutive B pictures taken: 0, this arm coding none.
    pub max_b_frames: u32,
    /// The caller's `RGFX_VIDEO_ENCODE_CAP_*` bits answered: none.
    pub flags: u32,
    /// The most slice segments one picture may be coded in (`maxSliceSegmentCount`): 1 for H.264,
    /// whose pictures this arm writes as one slice, and the driver's bound for HEVC, whose encoder
    /// codes a picture in slices this arm must count for it (`coding_hevc`).
    pub max_slices: u32,
}

/// What [`probe`] read of a physical device.
#[derive(Clone)]
pub struct Probed {
    /// The encoders found, H.264 first.
    pub codecs: Vec<CodecCaps>,
    /// The input picture granularity, width by height, the coded extent rounds up to.
    pub input_granularity: [u32; 2],
    /// The queue family the device is opened on: one that encodes H.264.
    pub queue_family: u32,
    /// `minBitstreamBufferOffsetAlignment`.
    pub bitstream_offset_alignment: u64,
    /// `minBitstreamBufferSizeAlignment`.
    pub bitstream_size_alignment: u64,
    /// The session's largest coded extent.
    pub max_coded_extent: [u32; 2],
    /// `maxDpbSlots`.
    pub max_dpb_slots: u32,
    /// `maxActiveReferencePictures`.
    pub max_active_references: u32,
    /// The encode feedback the driver answers, as the query pool may ask it.
    pub feedback_flags: vk::VideoEncodeFeedbackFlagsKHR,
    /// The session create's `pStdHeaderVersion`.
    pub std_header_version: vk::ExtensionProperties,
    /// HEVC's own, where the device encodes HEVC: a session of a codec is made with that codec's
    /// header version, and the two may differ.
    pub hevc_std_header_version: Option<vk::ExtensionProperties>,
}

/// Why the physical device has no H.264 encoder, or what it answered.
///
/// Reads the device's extensions, finds a queue family whose `videoCodecOperations` hold
/// `ENCODE_H264`, and asks `vkGetPhysicalDeviceVideoCapabilitiesKHR` for High profile 8-bit 4:2:0.
/// `VK_KHR_video_maintenance1` is required: without its feature an encode-feedback query pool
/// takes the process down at its make (constraint 7).
pub fn probe(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Probed, String> {
    // SAFETY: the loader is the platform's standard one, which the runtime loaded already.
    let entry = unsafe { ash::Entry::load() }
        .map_err(|error| format!("the Vulkan entry points could not be loaded: {error}"))?;
    // SAFETY: `physical` is one of `instance`'s, and the answers are read only.
    let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
        .map_err(|error| format!("the device's extensions could not be read: {error}"))?;
    let names: Vec<String> = (extensions.iter())
        .map(|property| {
            // SAFETY: the driver's answer is a NUL-terminated name.
            let name = unsafe { CStr::from_ptr(property.extension_name.as_ptr()) };
            name.to_string_lossy().into_owned()
        })
        .collect();
    let has = |name: &CStr| {
        let name = name.to_string_lossy();
        names.iter().any(|listed| listed == &name)
    };
    for required in [
        vk::KHR_VIDEO_QUEUE_NAME,
        vk::KHR_VIDEO_ENCODE_QUEUE_NAME,
        vk::KHR_VIDEO_ENCODE_H264_NAME,
        vk::KHR_VIDEO_MAINTENANCE1_NAME,
    ] {
        if !has(required) {
            return Err(format!(
                "the device does not list {}",
                required.to_string_lossy()
            ));
        }
    }

    // SAFETY: as above.
    let families = unsafe { instance.get_physical_device_queue_family_properties2_len(physical) };
    let mut family_properties = vec![vk::QueueFamilyProperties2::default(); families];
    let mut video_properties = vec![vk::QueueFamilyVideoPropertiesKHR::default(); families];
    for (properties, video) in family_properties
        .iter_mut()
        .zip(video_properties.iter_mut())
    {
        properties.p_next = (video as *mut vk::QueueFamilyVideoPropertiesKHR).cast();
    }
    // SAFETY: each `p_next` points at one of `video_properties`, which outlives the call.
    unsafe {
        instance.get_physical_device_queue_family_properties2(physical, &mut family_properties);
    }
    let queue_family = (video_properties.iter())
        .position(|video| {
            video
                .video_codec_operations
                .contains(vk::VideoCodecOperationFlagsKHR::ENCODE_H264)
        })
        .ok_or_else(|| "no queue family encodes H.264".to_owned())?;
    let queue_family = u32::try_from(queue_family)
        .map_err(|_| "the queue family's index is past 32 bits".to_owned())?;

    let video_queue = ash::khr::video_queue::Instance::new(&entry, instance);
    let profile = Profile::new(CODEC_H264);

    let mut h264_caps = vk::VideoEncodeH264CapabilitiesKHR::default();
    let mut encode_caps = vk::VideoEncodeCapabilitiesKHR::default();
    encode_caps.p_next = (&mut h264_caps as *mut vk::VideoEncodeH264CapabilitiesKHR).cast();
    let mut capabilities = vk::VideoCapabilitiesKHR::default();
    capabilities.p_next = (&mut encode_caps as *mut vk::VideoEncodeCapabilitiesKHR).cast();
    // SAFETY: `profile` chains its H.264 profile, and both output structures live here.
    unsafe {
        (video_queue.fp().get_physical_device_video_capabilities_khr)(
            physical,
            &profile.main,
            &mut capabilities,
        )
    }
    .result()
    .map_err(|error| format!("vkGetPhysicalDeviceVideoCapabilitiesKHR answered {error}"))?;

    let feedback = vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BUFFER_OFFSET
        | vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BYTES_WRITTEN;
    let supported = encode_caps.supported_encode_feedback_flags;
    if (supported & feedback).is_empty() {
        // The access unit's size would have to be guessed from the buffer's content: decline
        // instead, as a driver that answers neither flag is one this arm has not been measured on.
        return Err(format!(
            "the driver answers no bitstream offset/bytes-written feedback ({:#x})",
            supported.as_raw()
        ));
    }
    let codec = CodecCaps {
        codec: CODEC_H264,
        profiles: 0,
        max_level: h264_level_idc(h264_caps.max_level_idc),
        min_size: [
            capabilities.min_coded_extent.width,
            capabilities.min_coded_extent.height,
        ],
        max_size: [
            capabilities.max_coded_extent.width,
            capabilities.max_coded_extent.height,
        ],
        max_dpb_slots: capabilities.max_dpb_slots,
        max_active_references: capabilities.max_active_reference_pictures,
        formats: 0,
        cbr: (encode_caps.rate_control_modes).contains(vk::VideoEncodeRateControlModeFlagsKHR::CBR),
        max_b_frames: 0,
        flags: 0,
        max_slices: 1,
    };
    let mut codecs = vec![codec];
    let mut std_header_version = None;
    // HEVC, where the same queue family lists its encode: the driver's own capabilities decide
    // whether the arm offers it (`hevc_parameter_sets` writes the pictures the caps describe).
    if has(vk::KHR_VIDEO_ENCODE_H265_NAME)
        && (video_properties[queue_family as usize].video_codec_operations)
            .contains(vk::VideoCodecOperationFlagsKHR::ENCODE_H265)
    {
        let hevc_profile = Profile::new(CODEC_HEVC);
        let mut h265_caps = vk::VideoEncodeH265CapabilitiesKHR::default();
        let mut encode_caps = vk::VideoEncodeCapabilitiesKHR::default();
        encode_caps.p_next = (&mut h265_caps as *mut vk::VideoEncodeH265CapabilitiesKHR).cast();
        let mut capabilities = vk::VideoCapabilitiesKHR::default();
        capabilities.p_next = (&mut encode_caps as *mut vk::VideoEncodeCapabilitiesKHR).cast();
        // SAFETY: `hevc_profile` chains the H.265 profile, and both outputs live here.
        let answered = unsafe {
            (video_queue.fp().get_physical_device_video_capabilities_khr)(
                physical,
                &hevc_profile.main,
                &mut capabilities,
            )
        };
        // A driver that refuses the profile has no HEVC encoder for this arm: H.264 alone is
        // offered rather than a codec whose pictures it would not code.
        if answered == vk::Result::SUCCESS {
            codecs.push(CodecCaps {
                codec: CODEC_HEVC,
                profiles: 0,
                max_level: hevc_level_number(h265_caps.max_level_idc),
                min_size: [
                    capabilities.min_coded_extent.width,
                    capabilities.min_coded_extent.height,
                ],
                max_size: [
                    capabilities.max_coded_extent.width,
                    capabilities.max_coded_extent.height,
                ],
                max_dpb_slots: capabilities.max_dpb_slots,
                max_active_references: capabilities.max_active_reference_pictures,
                formats: 0,
                // The arm's HEVC pictures are coded at a fixed QP alone: their SPS carries no HRD
                // the CBR mode would be read against (`hevc_sps_nal`).
                cbr: false,
                max_b_frames: 0,
                flags: 0,
                max_slices: h265_caps.max_slice_segment_count.max(1),
            });
            std_header_version = Some(capabilities.std_header_version);
        }
    }
    Ok(Probed {
        codecs,
        input_granularity: [
            encode_caps.encode_input_picture_granularity.width.max(1),
            encode_caps.encode_input_picture_granularity.height.max(1),
        ],
        queue_family,
        bitstream_offset_alignment: capabilities.min_bitstream_buffer_offset_alignment.max(1),
        bitstream_size_alignment: capabilities.min_bitstream_buffer_size_alignment.max(1),
        max_coded_extent: [
            capabilities.max_coded_extent.width,
            capabilities.max_coded_extent.height,
        ],
        max_dpb_slots: capabilities.max_dpb_slots.max(1),
        max_active_references: capabilities.max_active_reference_pictures,
        feedback_flags: encode_caps.supported_encode_feedback_flags & feedback,
        std_header_version: capabilities.std_header_version,
        hevc_std_header_version: std_header_version,
    })
}

/// The `level_idc` of a `StdVideoH264LevelIdc` (Table A-1).
fn h264_level_idc(level: vstd::StdVideoH264LevelIdc) -> u32 {
    match level {
        0 => 10,
        1 => 11,
        2 => 12,
        3 => 13,
        4 => 20,
        5 => 21,
        6 => 22,
        7 => 30,
        8 => 31,
        9 => 32,
        10 => 40,
        11 => 41,
        12 => 42,
        13 => 50,
        14 => 51,
        15 => 52,
        16 => 60,
        17 => 61,
        18 => 62,
        _ => 51,
    }
}

/// The `StdVideoH264LevelIdc` of a `level_idc`; the lowest that fits where none names it.
fn std_h264_level(level_idc: u32) -> vstd::StdVideoH264LevelIdc {
    match level_idc {
        0..=10 => 0,
        11 => 1,
        12 => 2,
        13..=19 => 3,
        20 => 4,
        21 => 5,
        22..=29 => 6,
        30 => 7,
        31 => 8,
        32..=39 => 9,
        40 => 10,
        41 => 11,
        42..=49 => 12,
        50 => 13,
        51 => 14,
        52..=59 => 15,
        60 => 16,
        61 => 17,
        _ => 18,
    }
}

/// One plane of the source frame, as the caller's buffer holds it.
#[derive(Clone, Copy, Debug)]
pub struct PlaneSource<'a> {
    /// The plane's rows, `bytes_per_row` apart.
    pub bytes: &'a [u8],
    /// Bytes from one row to the next.
    pub bytes_per_row: usize,
    /// The bytes of one row.
    pub row_bytes: usize,
    /// The rows of the picture the plane holds.
    pub rows: usize,
}

/// One frame to encode.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    /// The luma plane.
    pub luma: PlaneSource<'a>,
    /// The chroma plane, interleaved CbCr.
    pub chroma: PlaneSource<'a>,
    /// The picture's width, the crop: even, and at most the session's coded extent.
    pub width: u32,
    /// The picture's height, the crop: even.
    pub height: u32,
    /// Whether the picture is an IDR and carries the parameter sets, whatever the interval below
    /// says (a guest that asked for a keyframe).
    pub keyframe: bool,
    /// How many pictures go between IDRs, the first of the run an IDR: 1 codes every picture as an
    /// IDR (the arm's first form), and 0 is taken as 1. A picture's `frame_num` counts from 0 at
    /// each IDR and every later one predicts from the picture before it.
    pub gop: u32,
    /// CBR's bitrate, in bits a second; 0 for CQP.
    pub bitrate: u64,
    /// The frame rate CBR's rate control is told.
    pub frame_rate: (u32, u32),
    /// CQP's QP of the picture.
    pub qp: i32,
    /// `level_idc` the SPS carries.
    pub level_idc: u32,
}

/// One frame's access unit.
#[derive(Clone, Debug, Default)]
pub struct Encoded {
    /// The access unit's bytes, Annex-B form, the parameter sets first where it is a keyframe.
    pub bytes: Vec<u8>,
    /// Whether the picture is an IDR.
    pub keyframe: bool,
}

/// What the encoder's sessions share: the device, its queue and the commands loaded on it.
struct Shared {
    /// The platform's instance, whose physical device this device was made on.
    _instance: ash::Instance,
    /// Our device.
    device: ash::Device,
    /// Its encode queue.
    queue: vk::Queue,
    /// The queue family `queue` is of.
    family: u32,
    /// Its memory types.
    memory: vk::PhysicalDeviceMemoryProperties,
    /// The video queue's device commands.
    video_queue: ash::khr::video_queue::Device,
    /// The encode queue's.
    encode_queue: ash::khr::video_encode_queue::Device,
    /// What the probe read.
    probed: Probed,
}

impl Shared {
    /// The memory type index of a type in `bits` whose properties hold `wanted`.
    fn memory_type(&self, bits: u32, wanted: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|&index| {
            bits & (1 << index) != 0
                && (self.memory.memory_types[index as usize].property_flags).contains(wanted)
        })
    }
}

/// The device the encoder records on and the sessions it keeps.
pub struct Encoder {
    /// The device and its commands.
    shared: Arc<Shared>,
    /// The sessions, by codec and coded extent.
    sessions: Mutex<HashMap<(u32, u32, u32), Arc<Session>>>,
}

impl Encoder {
    /// A device on `physical`, one of `instance`'s, for `probed`'s queue family and extensions.
    ///
    /// The features chained are `synchronization2` and `videoMaintenance1`; a device that does
    /// not offer the latter is refused here, before any query pool is made (constraint 7).
    pub fn open(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        probed: &Probed,
    ) -> Result<Arc<Self>, String> {
        // SAFETY: `physical` is one of `instance`'s.
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(|error| format!("the device's extensions could not be read: {error}"))?;
        let synchronized = (extensions.iter()).any(|property| {
            // SAFETY: the driver's answer is a NUL-terminated name.
            let name = unsafe { CStr::from_ptr(property.extension_name.as_ptr()) };
            name == vk::KHR_SYNCHRONIZATION2_NAME
        });

        let mut maintenance = vk::PhysicalDeviceVideoMaintenance1FeaturesKHR::default();
        maintenance.video_maintenance1 = vk::TRUE;
        let mut offered = vk::PhysicalDeviceFeatures2::default();
        offered.p_next =
            (&mut maintenance as *mut vk::PhysicalDeviceVideoMaintenance1FeaturesKHR).cast();
        // SAFETY: the physical device is one of the instance's, read only, and `offered` chains
        // the maintenance structure.
        unsafe { instance.get_physical_device_features2(physical, &mut offered) };
        if maintenance.video_maintenance1 != vk::TRUE {
            return Err("the device does not offer videoMaintenance1".to_owned());
        }

        let mut synchronization = vk::PhysicalDeviceSynchronization2Features::default();
        synchronization.synchronization2 = vk::TRUE;
        synchronization.p_next =
            (&mut maintenance as *mut vk::PhysicalDeviceVideoMaintenance1FeaturesKHR).cast();

        let mut requested = vec![
            vk::KHR_VIDEO_QUEUE_NAME,
            vk::KHR_VIDEO_ENCODE_QUEUE_NAME,
            vk::KHR_VIDEO_ENCODE_H264_NAME,
            vk::KHR_VIDEO_MAINTENANCE1_NAME,
        ];
        if synchronized {
            requested.push(vk::KHR_SYNCHRONIZATION2_NAME);
        }
        let names: Vec<*const std::ffi::c_char> =
            (requested.iter()).map(|name| name.as_ptr()).collect();

        let priority = 1.0_f32;
        let mut queue = vk::DeviceQueueCreateInfo::default();
        queue.queue_family_index = probed.queue_family;
        queue.queue_count = 1;
        queue.p_queue_priorities = &priority;

        let mut create = vk::DeviceCreateInfo::default();
        create.p_next =
            (&synchronization as *const vk::PhysicalDeviceSynchronization2Features).cast();
        create.queue_create_info_count = 1;
        create.p_queue_create_infos = &queue;
        create.enabled_extension_count = names.len() as u32;
        create.pp_enabled_extension_names = names.as_ptr();

        // SAFETY: the structures `create` names live until the call returns, and the device is
        // made on a physical device of `instance`.
        let device = unsafe { instance.create_device(physical, &create, None) }
            .map_err(|error| format!("vkCreateDevice answered {error}"))?;
        // SAFETY: the device was made with the encode family's one queue.
        let queue = unsafe { device.get_device_queue(probed.queue_family, 0) };

        let video_queue = ash::khr::video_queue::Device::new(instance, &device);
        let encode_queue = ash::khr::video_encode_queue::Device::new(instance, &device);
        // SAFETY: the physical device is the one the device was made on, read only.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };

        Ok(Arc::new(Self {
            shared: Arc::new(Shared {
                _instance: instance.clone(),
                device,
                queue,
                family: probed.queue_family,
                memory,
                video_queue,
                encode_queue,
                probed: probed.clone(),
            }),
            sessions: Mutex::new(HashMap::new()),
        }))
    }

    /// What the probe read.
    pub fn probed(&self) -> &Probed {
        &self.shared.probed
    }

    /// The session of `codec` at a `width` by `height` picture, made at the first ask and kept.
    ///
    /// The extent is rounded up to the input picture granularity, and the session is keyed by the
    /// rounded extent: two pictures of the same size share it, as the arm keeps one session per
    /// (codec, profile, coded extent).
    pub fn session(&self, codec: u32, width: u32, height: u32) -> Result<Arc<Session>, String> {
        let [granularity_x, granularity_y] = self.shared.probed.input_granularity;
        let coded_width =
            round_up(width, granularity_x).min(self.shared.probed.max_coded_extent[0]);
        let coded_height =
            round_up(height, granularity_y).min(self.shared.probed.max_coded_extent[1]);
        if coded_width == 0 || coded_height == 0 {
            return Err(format!("a picture of {width}x{height} codes no extent"));
        }
        let key = (codec, coded_width, coded_height);
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(session) = sessions.get(&key) {
            return Ok(Arc::clone(session));
        }
        let session = Arc::new(Session::new(
            Arc::clone(&self.shared),
            codec,
            coded_width,
            coded_height,
            width,
            height,
        )?);
        sessions.insert(key, Arc::clone(&session));
        Ok(session)
    }

    /// Encodes `source` on `session`, after the session's earlier pictures, and answers its
    /// access unit.
    pub fn encode(&self, session: &Session, source: &Source<'_>) -> Result<Encoded, String> {
        session.encode(source)
    }
}

/// `value` rounded up to a multiple of `align`, or `value` where `align` is 0.
fn round_up(value: u32, align: u32) -> u32 {
    if align <= 1 {
        return value;
    }
    value.div_ceil(align).saturating_mul(align)
}

/// `value` rounded up to a multiple of `align`, or `value` where `align` is 0.
fn round_up_u64(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    value.div_ceil(align).saturating_mul(align)
}

/// Every write of one burst is made where the source's rows are: `count` bytes a row, `rows`
/// rows, `from` a row to the next, `to` the image's row pitch.
fn copy_plane(
    from: &[u8],
    bytes_per_row: usize,
    rows: usize,
    count: usize,
    to: *mut u8,
    pitch: usize,
) {
    for row in 0..rows {
        let start = row.saturating_mul(bytes_per_row);
        if start >= from.len() {
            break;
        }
        let count = count.min(from.len() - start);
        // SAFETY: `to` is the image's mapping, whose pitch holds `count` bytes at each row, and
        // `from` holds `count` bytes at `start`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                from.as_ptr().add(start),
                to.add(row.saturating_mul(pitch)),
                count,
            );
        }
    }
}

/// The profile chain: `VkVideoProfileInfoKHR` chaining the H.264 profile it encodes.
///
/// The structure lives on the heap so that `main.p_next`, which points at `h264`, stays valid
/// where the value is moved: the allocation does not.
struct Profile {
    h264: vk::VideoEncodeH264ProfileInfoKHR<'static>,
    h265: vk::VideoEncodeH265ProfileInfoKHR<'static>,
    main: vk::VideoProfileInfoKHR<'static>,
}

impl Profile {
    /// The profile of `codec`'s encoder, 8-bit 4:2:0: High for H.264, Main for HEVC. Both are the
    /// profiles every stream of their codec decodes at the arm's settings (`CODEC_H264`,
    /// `CODEC_HEVC`).
    fn new(codec: u32) -> Box<Self> {
        let mut profile = Box::new(Self {
            h264: vk::VideoEncodeH264ProfileInfoKHR::default(),
            h265: vk::VideoEncodeH265ProfileInfoKHR::default(),
            main: vk::VideoProfileInfoKHR::default(),
        });
        profile.main.chroma_subsampling = vk::VideoChromaSubsamplingFlagsKHR::TYPE_420;
        profile.main.luma_bit_depth = vk::VideoComponentBitDepthFlagsKHR::TYPE_8;
        profile.main.chroma_bit_depth = vk::VideoComponentBitDepthFlagsKHR::TYPE_8;
        if codec == CODEC_HEVC {
            profile.h265.std_profile_idc =
                vstd::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN;
            profile.main.video_codec_operation = vk::VideoCodecOperationFlagsKHR::ENCODE_H265;
            profile.main.p_next =
                (&profile.h265 as *const vk::VideoEncodeH265ProfileInfoKHR).cast();
        } else {
            profile.h264.std_profile_idc =
                vstd::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH;
            profile.main.video_codec_operation = vk::VideoCodecOperationFlagsKHR::ENCODE_H264;
            profile.main.p_next =
                (&profile.h264 as *const vk::VideoEncodeH264ProfileInfoKHR).cast();
        }
        profile
    }
}

/// The state one session's encodes change.
#[derive(Debug, Default)]
struct Mutable {
    /// Whether a picture was encoded: the images' layouts are the encode's from then on.
    started: bool,
    /// The pictures encoded.
    pictures: u64,
    /// The pictures since the last IDR, the IDR itself 0: `frame_num` is this, and the interval
    /// asks for a new IDR when it reaches the source's `gop`. A guest's keyframe resets it.
    since_idr: u32,
    /// The IDRs encoded, so each carries the other `idr_pic_id` (`vkenc_gop.c` counts `f / gop`):
    /// two IDRs of one `frame_num` must not share it, and an all-keyframe stream's every picture
    /// has `frame_num` 0.
    idrs: u64,
    /// The bitrate and frame rate the session's rate control was configured with, once configured:
    /// the scope that sets it resets the DPB, so it runs before the first picture and after that
    /// only where a keyframe carries a new rate.
    configured: Option<(u64, u32, u32)>,
}

/// One codec's session at one coded extent: the `VkVideoSessionKHR`, its memory, its parameters,
/// the images and buffers one picture's encode reads and writes, and the queue's objects.
pub struct Session {
    /// The device and its commands.
    shared: Arc<Shared>,
    /// The codec, in the caller's numbering.
    codec: u32,
    /// The coded extent, granularity-aligned.
    width: u32,
    /// The coded height, granularity-aligned.
    height: u32,
    /// The picture's asked width: the coded extent's crop.
    crop_width: u32,
    /// The picture's asked height.
    crop_height: u32,
    /// The video session.
    video_session: vk::VideoSessionKHR,
    /// The device memory bound to it.
    memory: Vec<vk::DeviceMemory>,
    /// Its parameters: the one SPS and PPS this arm writes.
    parameters: vk::VideoSessionParametersKHR,
    /// The VPS NAL unit: HEVC's, empty for H.264.
    vps: Vec<u8>,
    /// The SPS NAL unit.
    sps: Vec<u8>,
    /// The PPS NAL unit.
    pps: Vec<u8>,
    /// The source image, `VK_IMAGE_TILING_LINEAR`.
    source_image: vk::Image,
    /// Its one view.
    source_view: vk::ImageView,
    /// Its memory.
    source_memory: vk::DeviceMemory,
    /// Its mapping, held for the session's life.
    source_bytes: *mut u8,
    /// The mapping's size, as the image's memory requirements read it.
    source_size: u64,
    /// Plane 0's first byte and row pitch.
    luma_layout: (u64, u64),
    /// Plane 1's.
    chroma_layout: (u64, u64),
    /// The reference pictures' image, one layer a slot.
    dpb_image: vk::Image,
    /// Its view, a 2D array.
    dpb_view: vk::ImageView,
    /// Its memory.
    dpb_memory: vk::DeviceMemory,
    /// The bitstream buffer the encoder writes.
    output_buffer: vk::Buffer,
    /// Its memory.
    output_memory: vk::DeviceMemory,
    /// Its mapping.
    output_bytes: *mut u8,
    /// The mapping's size, as the buffer's memory requirements read it: the bytes the picture's
    /// clear and its read-back must stay inside.
    output_size: u64,
    /// The encode feedback's query pool.
    query: vk::QueryPool,
    /// The pool the command buffers come from.
    pool: vk::CommandPool,
    /// The fence the submission is waited on.
    fence: vk::Fence,
    /// The slice segments one HEVC picture is coded in: the driver's bound, at most the picture's
    /// coding tree blocks (`coding_hevc`).
    slices: u32,
    /// What its encodes change.
    state: Mutex<Mutable>,
}

// SAFETY: the mappings are the session's own, written and read under `state`'s lock by the thread
// that encodes, and the handles are the device's, whose external synchronization the graphics arm
// keeps by recording one encode at a time.
unsafe impl Send for Session {}
// SAFETY: as above.
unsafe impl Sync for Session {}

impl Session {
    /// A session of `codec` at a `width` by `height` coded extent for a `crop_width` by
    /// `crop_height` picture.
    fn new(
        shared: Arc<Shared>,
        codec: u32,
        width: u32,
        height: u32,
        crop_width: u32,
        crop_height: u32,
    ) -> Result<Self, String> {
        let profile = Profile::new(codec);
        let shared_slices = (shared.probed.codecs.iter())
            .find(|entry| entry.codec == codec)
            .map(|entry| entry.max_slices.max(1))
            .unwrap_or(1);
        let mut h264_create = vk::VideoEncodeH264SessionCreateInfoKHR::default();
        h264_create.use_max_level_idc = vk::FALSE;
        let mut h265_create = vk::VideoEncodeH265SessionCreateInfoKHR::default();
        h265_create.use_max_level_idc = vk::FALSE;
        let mut create = vk::VideoSessionCreateInfoKHR::default();
        create.p_next = if codec == CODEC_HEVC {
            (&h265_create as *const vk::VideoEncodeH265SessionCreateInfoKHR).cast()
        } else {
            (&h264_create as *const vk::VideoEncodeH264SessionCreateInfoKHR).cast()
        };
        create.queue_family_index = shared.family;
        create.p_video_profile = &profile.main;
        create.picture_format = PICTURE_FORMAT;
        create.max_coded_extent = vk::Extent2D { width, height };
        create.reference_picture_format = PICTURE_FORMAT;
        create.max_dpb_slots = shared.probed.max_dpb_slots;
        // The C reference refuses a device that answers 0 (`vkenc_gop.c`): a session with no
        // active reference picture cannot take the setup slot every picture passes, and a driver
        // that indexes the empty array reads outside it.
        create.max_active_reference_pictures = shared.probed.max_active_references.max(1);
        // A session is made with its own codec's header version: the two may differ.
        let std_header_version = if codec == CODEC_HEVC {
            shared
                .probed
                .hevc_std_header_version
                .unwrap_or(shared.probed.std_header_version)
        } else {
            shared.probed.std_header_version
        };
        create.p_std_header_version = &std_header_version;
        let mut video_session = vk::VideoSessionKHR::null();
        // SAFETY: the structures live until the call returns, and the command is loaded.
        unsafe {
            (shared.video_queue.fp().create_video_session_khr)(
                shared.device.handle(),
                &create,
                std::ptr::null(),
                &mut video_session,
            )
        }
        .result()
        .map_err(|error| format!("vkCreateVideoSessionKHR answered {error}"))?;

        let mut session = Self {
            shared,
            codec,
            width,
            height,
            crop_width: crop_width.min(width),
            crop_height: crop_height.min(height),
            video_session,
            memory: Vec::new(),
            parameters: vk::VideoSessionParametersKHR::null(),
            vps: Vec::new(),
            sps: Vec::new(),
            pps: Vec::new(),
            source_image: vk::Image::null(),
            source_view: vk::ImageView::null(),
            source_memory: vk::DeviceMemory::null(),
            source_bytes: std::ptr::null_mut(),
            source_size: 0,
            luma_layout: (0, 0),
            chroma_layout: (0, 0),
            dpb_image: vk::Image::null(),
            dpb_view: vk::ImageView::null(),
            dpb_memory: vk::DeviceMemory::null(),
            output_buffer: vk::Buffer::null(),
            output_memory: vk::DeviceMemory::null(),
            output_bytes: std::ptr::null_mut(),
            output_size: 0,
            query: vk::QueryPool::null(),
            pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            slices: shared_slices,
            state: Mutex::new(Mutable::default()),
        };
        let made = session
            .bind_memory()
            .and_then(|()| session.make_parameters())
            .and_then(|()| session.make_images())
            .and_then(|()| session.make_output())
            .and_then(|()| session.make_query())
            .and_then(|()| session.make_commands());
        if let Err(why) = made {
            session.free();
            return Err(why);
        }
        Ok(session)
    }

    /// The codec, in the caller's numbering.
    pub fn codec(&self) -> u32 {
        self.codec
    }

    /// The coded extent.
    pub fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Binds the session's own memory: one allocation for each memory bind the driver asks.
    fn bind_memory(&mut self) -> Result<(), String> {
        let mut count = 0_u32;
        // SAFETY: the session is the device's and the count's answer is the driver's.
        unsafe {
            (self
                .shared
                .video_queue
                .fp()
                .get_video_session_memory_requirements_khr)(
                self.shared.device.handle(),
                self.video_session,
                &mut count,
                std::ptr::null_mut(),
            )
        }
        .result()
        .map_err(|error| format!("vkGetVideoSessionMemoryRequirementsKHR answered {error}"))?;
        let mut requirements =
            vec![vk::VideoSessionMemoryRequirementsKHR::default(); count as usize];
        // SAFETY: the vector holds `count` structures.
        unsafe {
            (self
                .shared
                .video_queue
                .fp()
                .get_video_session_memory_requirements_khr)(
                self.shared.device.handle(),
                self.video_session,
                &mut count,
                requirements.as_mut_ptr(),
            )
        }
        .result()
        .map_err(|error| format!("vkGetVideoSessionMemoryRequirementsKHR answered {error}"))?;

        let mut binds = Vec::with_capacity(requirements.len());
        for requirement in &requirements {
            let bits = requirement.memory_requirements.memory_type_bits;
            let index = self
                .shared
                .memory_type(bits, vk::MemoryPropertyFlags::empty())
                .ok_or_else(|| format!("no memory type for the session's {bits:#x} bits"))?;
            let mut allocate = vk::MemoryAllocateInfo::default();
            allocate.allocation_size = requirement.memory_requirements.size;
            allocate.memory_type_index = index;
            // SAFETY: the structure is one allocation's, and the device owns the answer.
            let memory = unsafe { self.shared.device.allocate_memory(&allocate, None) }
                .map_err(|error| format!("the session's memory could not be allocated: {error}"))?;
            self.memory.push(memory);
            let mut bind = vk::BindVideoSessionMemoryInfoKHR::default();
            bind.memory_bind_index = requirement.memory_bind_index;
            bind.memory = memory;
            bind.memory_offset = 0;
            bind.memory_size = requirement.memory_requirements.size;
            binds.push(bind);
        }
        // SAFETY: every bind names a memory this session holds, and the vector outlives the call.
        unsafe {
            (self.shared.video_queue.fp().bind_video_session_memory_khr)(
                self.shared.device.handle(),
                self.video_session,
                binds.len() as u32,
                binds.as_ptr(),
            )
        }
        .result()
        .map_err(|error| format!("vkBindVideoSessionMemoryKHR answered {error}"))
    }

    /// Makes the session's parameters from the parameter sets this arm writes: the SPS and PPS
    /// for H.264, the VPS, SPS and PPS for HEVC.
    fn make_parameters(&mut self) -> Result<(), String> {
        if self.codec == CODEC_HEVC {
            return self.make_hevc_parameters();
        }
        let level = std_h264_level(40);
        self.sps = sps_nal(
            self.width,
            self.height,
            self.width - self.crop_width,
            self.height - self.crop_height,
            40,
        );
        self.pps = pps_nal();

        let sps = StdSps::new(
            self.width,
            self.height,
            self.width - self.crop_width,
            self.height - self.crop_height,
            level,
        );
        let pps = std_pps();
        let mut add = vk::VideoEncodeH264SessionParametersAddInfoKHR::default();
        add.std_sps_count = 1;
        add.p_std_sp_ss = &sps.0;
        add.std_pps_count = 1;
        add.p_std_pp_ss = &pps;
        let mut h264_create = vk::VideoEncodeH264SessionParametersCreateInfoKHR::default();
        h264_create.max_std_sps_count = 1;
        h264_create.max_std_pps_count = 1;
        h264_create.p_parameters_add_info = &add;
        let mut create = vk::VideoSessionParametersCreateInfoKHR::default();
        create.p_next =
            (&h264_create as *const vk::VideoEncodeH264SessionParametersCreateInfoKHR).cast();
        create.video_session = self.video_session;
        let mut parameters = vk::VideoSessionParametersKHR::null();
        // SAFETY: the structures live until the call returns.
        unsafe {
            (self
                .shared
                .video_queue
                .fp()
                .create_video_session_parameters_khr)(
                self.shared.device.handle(),
                &create,
                std::ptr::null(),
                &mut parameters,
            )
        }
        .result()
        .map_err(|error| format!("vkCreateVideoSessionParametersKHR answered {error}"))?;
        self.parameters = parameters;
        Ok(())
    }

    /// Makes the session's parameters from the VPS, SPS and PPS this arm writes: the structures the
    /// driver codes against, and the NAL units a keyframe carries (`hevc_parameter_sets`).
    fn make_hevc_parameters(&mut self) -> Result<(), String> {
        let level = hevc_level_for(self.width, self.height);
        let sets = hevc_parameter_sets(
            self.width,
            self.height,
            self.width - self.crop_width,
            self.height - self.crop_height,
            level,
        );
        self.vps = sets.vps_nal.clone();
        self.sps = sets.sps_nal.clone();
        self.pps = sets.pps_nal.clone();

        let mut add = vk::VideoEncodeH265SessionParametersAddInfoKHR::default();
        add.std_vps_count = 1;
        add.p_std_vp_ss = &sets.vps;
        add.std_sps_count = 1;
        add.p_std_sp_ss = &sets.sps;
        add.std_pps_count = 1;
        add.p_std_pp_ss = &sets.pps;
        let mut h265_create = vk::VideoEncodeH265SessionParametersCreateInfoKHR::default();
        h265_create.max_std_vps_count = 1;
        h265_create.max_std_sps_count = 1;
        h265_create.max_std_pps_count = 1;
        h265_create.p_parameters_add_info = &add;
        let mut create = vk::VideoSessionParametersCreateInfoKHR::default();
        create.p_next =
            (&h265_create as *const vk::VideoEncodeH265SessionParametersCreateInfoKHR).cast();
        create.video_session = self.video_session;
        let mut parameters = vk::VideoSessionParametersKHR::null();
        // SAFETY: the structures live until the call returns.
        unsafe {
            (self
                .shared
                .video_queue
                .fp()
                .create_video_session_parameters_khr)(
                self.shared.device.handle(),
                &create,
                std::ptr::null(),
                &mut parameters,
            )
        }
        .result()
        .map_err(|error| format!("vkCreateVideoSessionParametersKHR answered {error}"))?;
        self.parameters = parameters;
        Ok(())
    }

    /// Makes the source image (linear, host visible) and the reference pictures' image.
    fn make_images(&mut self) -> Result<(), String> {
        let profile = Profile::new(self.codec);
        let mut list = vk::VideoProfileListInfoKHR::default();
        list.profile_count = 1;
        list.p_profiles = &profile.main;

        let mut create = vk::ImageCreateInfo::default();
        create.p_next = (&list as *const vk::VideoProfileListInfoKHR).cast();
        create.image_type = vk::ImageType::TYPE_2D;
        create.format = PICTURE_FORMAT;
        create.extent = vk::Extent3D {
            width: self.width,
            height: self.height,
            depth: 1,
        };
        create.mip_levels = 1;
        create.array_layers = 1;
        create.samples = vk::SampleCountFlags::TYPE_1;
        create.tiling = vk::ImageTiling::LINEAR;
        create.usage = vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR;
        create.sharing_mode = vk::SharingMode::EXCLUSIVE;
        create.initial_layout = vk::ImageLayout::UNDEFINED;
        // SAFETY: the structure lives until the call returns.
        let image = unsafe { self.shared.device.create_image(&create, None) }
            .map_err(|error| format!("the source image could not be made: {error}"))?;
        self.source_image = image;
        // SAFETY: the image is the device's.
        let requirements = unsafe { self.shared.device.get_image_memory_requirements(image) };
        let index = self
            .shared
            .memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .ok_or_else(|| "no host-visible memory for the source image".to_owned())?;
        let mut allocate = vk::MemoryAllocateInfo::default();
        allocate.allocation_size = requirements.size;
        allocate.memory_type_index = index;
        // SAFETY: the structure is one allocation's.
        let memory =
            unsafe { self.shared.device.allocate_memory(&allocate, None) }.map_err(|error| {
                format!("the source image's memory could not be allocated: {error}")
            })?;
        self.source_size = requirements.size;
        self.source_memory = memory;
        // SAFETY: the memory is the image's size, and the image is unused.
        unsafe { self.shared.device.bind_image_memory(image, memory, 0) }
            .map_err(|error| format!("the source image's memory could not be bound: {error}"))?;
        // SAFETY: the memory is host visible, and the session writes it through the mapping.
        let mapping = unsafe {
            self.shared
                .device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|error| format!("the source image's memory could not be mapped: {error}"))?;
        self.source_bytes = mapping.cast();

        for (aspect, layout) in [
            (vk::ImageAspectFlags::PLANE_0, &mut self.luma_layout),
            (vk::ImageAspectFlags::PLANE_1, &mut self.chroma_layout),
        ] {
            let subresource = vk::ImageSubresource {
                aspect_mask: aspect,
                mip_level: 0,
                array_layer: 0,
            };
            // SAFETY: the image is the device's, and the subresource exists.
            let answer = unsafe {
                self.shared
                    .device
                    .get_image_subresource_layout(image, subresource)
            };
            *layout = (answer.offset, answer.row_pitch);
        }

        let mut view = vk::ImageViewCreateInfo::default();
        view.image = image;
        view.view_type = vk::ImageViewType::TYPE_2D;
        view.format = PICTURE_FORMAT;
        view.subresource_range.aspect_mask = vk::ImageAspectFlags::COLOR;
        view.subresource_range.level_count = 1;
        view.subresource_range.layer_count = 1;
        // SAFETY: the structure lives until the call returns.
        self.source_view = unsafe { self.shared.device.create_image_view(&view, None) }
            .map_err(|error| format!("the source's view could not be made: {error}"))?;

        let mut dpb_create = create;
        dpb_create.tiling = vk::ImageTiling::OPTIMAL;
        dpb_create.usage = vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR;
        dpb_create.array_layers = self.shared.probed.max_dpb_slots;
        // SAFETY: as the source image's.
        let dpb = unsafe { self.shared.device.create_image(&dpb_create, None) }
            .map_err(|error| format!("the DPB image could not be made: {error}"))?;
        self.dpb_image = dpb;
        // SAFETY: the image is the device's.
        let requirements = unsafe { self.shared.device.get_image_memory_requirements(dpb) };
        let index = self
            .shared
            .memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| {
                self.shared.memory_type(
                    requirements.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )
            })
            .ok_or_else(|| "no memory type for the DPB image".to_owned())?;
        let mut allocate = vk::MemoryAllocateInfo::default();
        allocate.allocation_size = requirements.size;
        allocate.memory_type_index = index;
        // SAFETY: the structure is one allocation's.
        let memory = unsafe { self.shared.device.allocate_memory(&allocate, None) }
            .map_err(|error| format!("the DPB's memory could not be allocated: {error}"))?;
        self.dpb_memory = memory;
        // SAFETY: the memory is the image's size, and the image is unused.
        unsafe { self.shared.device.bind_image_memory(dpb, memory, 0) }
            .map_err(|error| format!("the DPB's memory could not be bound: {error}"))?;

        let mut dpb_view = view;
        dpb_view.image = dpb;
        dpb_view.view_type = vk::ImageViewType::TYPE_2D_ARRAY;
        dpb_view.subresource_range.layer_count = self.shared.probed.max_dpb_slots;
        // SAFETY: the structure lives until the call returns.
        self.dpb_view = unsafe { self.shared.device.create_image_view(&dpb_view, None) }
            .map_err(|error| format!("the DPB's view could not be made: {error}"))?;
        Ok(())
    }

    /// Makes the bitstream buffer, host visible so the access unit is read back from it.
    fn make_output(&mut self) -> Result<(), String> {
        let profile = Profile::new(self.codec);
        let mut list = vk::VideoProfileListInfoKHR::default();
        list.profile_count = 1;
        list.p_profiles = &profile.main;
        let mut create = vk::BufferCreateInfo::default();
        create.p_next = (&list as *const vk::VideoProfileListInfoKHR).cast();
        create.size = round_up_u64(BITSTREAM_BYTES, self.shared.probed.bitstream_size_alignment);
        create.usage = vk::BufferUsageFlags::VIDEO_ENCODE_DST_KHR;
        create.sharing_mode = vk::SharingMode::EXCLUSIVE;
        // SAFETY: the structure lives until the call returns.
        let buffer = unsafe { self.shared.device.create_buffer(&create, None) }
            .map_err(|error| format!("the bitstream buffer could not be made: {error}"))?;
        self.output_buffer = buffer;
        // SAFETY: the buffer is the device's.
        let requirements = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };
        let index = self
            .shared
            .memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .ok_or_else(|| "no host-visible memory for the bitstream buffer".to_owned())?;
        let mut allocate = vk::MemoryAllocateInfo::default();
        allocate.allocation_size = requirements.size;
        allocate.memory_type_index = index;
        // SAFETY: the structure is one allocation's.
        let memory = unsafe { self.shared.device.allocate_memory(&allocate, None) }
            .map_err(|error| format!("the bitstream's memory could not be allocated: {error}"))?;
        self.output_memory = memory;
        // SAFETY: the memory is the buffer's size, and the buffer is unused.
        unsafe { self.shared.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|error| format!("the bitstream's memory could not be bound: {error}"))?;
        // SAFETY: the memory is host visible.
        let mapping = unsafe {
            self.shared
                .device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|error| format!("the bitstream's memory could not be mapped: {error}"))?;
        self.output_bytes = mapping.cast();
        self.output_size = requirements.size;
        Ok(())
    }

    /// Makes the feedback query pool: the profile itself is chained, never the profile list
    /// (constraint 2).
    fn make_query(&mut self) -> Result<(), String> {
        let profile = Profile::new(self.codec);
        let mut feedback = vk::QueryPoolVideoEncodeFeedbackCreateInfoKHR::default();
        feedback.encode_feedback_flags = self.shared.probed.feedback_flags;
        feedback.p_next = (&profile.main as *const vk::VideoProfileInfoKHR).cast();
        let mut create = vk::QueryPoolCreateInfo::default();
        create.p_next = (&feedback as *const vk::QueryPoolVideoEncodeFeedbackCreateInfoKHR).cast();
        create.query_type = vk::QueryType::VIDEO_ENCODE_FEEDBACK_KHR;
        create.query_count = 1;
        // SAFETY: the structures live until the call returns.
        self.query = unsafe { self.shared.device.create_query_pool(&create, None) }
            .map_err(|error| format!("the feedback query pool could not be made: {error}"))?;
        Ok(())
    }

    /// Makes the command pool and the fence.
    fn make_commands(&mut self) -> Result<(), String> {
        let mut create = vk::CommandPoolCreateInfo::default();
        create.queue_family_index = self.shared.family;
        create.flags = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
        // SAFETY: the structure lives until the call returns.
        self.pool = unsafe { self.shared.device.create_command_pool(&create, None) }
            .map_err(|error| format!("the command pool could not be made: {error}"))?;
        // SAFETY: as above.
        self.fence = unsafe {
            self.shared
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|error| format!("the fence could not be made: {error}"))?;
        Ok(())
    }

    /// Encodes one picture and answers its access unit.
    pub fn encode(&self, source: &Source<'_>) -> Result<Encoded, String> {
        if source.width == 0
            || source.height == 0
            || source.width > self.width
            || source.height > self.height
        {
            return Err(format!(
                "a picture of {}x{} does not fit the session's {}x{}",
                source.width, source.height, self.width, self.height
            ));
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.upload(source)?;

        // An IDR where the guest asked for one, at the first picture, and each time the interval is
        // spent (`vkenc_gop.c`'s `f % gop == 0`).
        let gop = u64::from(source.gop.max(1));
        // One slot cannot hold a picture to predict from, so every picture is an IDR, which is
        // legal for any picture it stands in for (`SLOTS_USED`).
        let keyframe = SLOTS_USED < 2
            || source.keyframe
            || state.pictures == 0
            || u64::from(state.since_idr) >= gop;
        let offset_alignment = self.shared.probed.bitstream_offset_alignment.max(1);
        let mut prefix = Vec::new();
        if keyframe {
            // HEVC's pictures name their VPS before the SPS and PPS; H.264's have none.
            let sets: &[&Vec<u8>] = if self.codec == CODEC_HEVC {
                &[&self.vps, &self.sps, &self.pps]
            } else {
                &[&self.sps, &self.pps]
            };
            for nal in sets {
                prefix.extend_from_slice(&[0, 0, 0, 1]);
                prefix.extend_from_slice(nal);
            }
        }
        let dst_offset = round_up_u64(prefix.len() as u64, offset_alignment);
        let buffer_bytes =
            round_up_u64(BITSTREAM_BYTES, self.shared.probed.bitstream_size_alignment);
        // The buffer's clear and the read-back below both go by `buffer_bytes`, the size three
        // places compute alike; the mapping's own size is what keeps a drift among them from
        // writing past it (the arm's clear is the whole buffer, not one picture's bytes).
        if self.output_bytes.is_null() || buffer_bytes > self.output_size {
            return Err(format!(
                "the bitstream mapping holds {} bytes, the encode writes {buffer_bytes}",
                self.output_size
            ));
        }
        // SAFETY: the mapping holds an `output_size` of at least `buffer_bytes` bytes, which the
        // prefix and the sink fit.
        unsafe {
            std::ptr::write_bytes(self.output_bytes, 0, buffer_bytes as usize);
            std::ptr::copy_nonoverlapping(prefix.as_ptr(), self.output_bytes, prefix.len());
        }

        // Before the picture's own scope: the DPB's reset and the rate control belong to a scope of
        // their own (`Self::configure`). A rate that changed since is set at a keyframe's boundary
        // alone, which is where a driver may take one.
        if state.configured != Some((source.bitrate, source.frame_rate.0, source.frame_rate.1))
            && (state.configured.is_none() || keyframe)
        {
            self.configure(&mut state, source)?;
        }
        self.record(&mut state, source, keyframe, dst_offset)?;

        let mut feedback = [0_u32; 2];
        // SAFETY: the query pool holds one query, whose feedback is two `u32`s four bytes apart
        // (`vkGetQueryPoolResults`'s `stride`), and the submission that wrote it was waited on. The
        // device's own entry point is called rather than the helper: `ash`'s helper passes the
        // slice's length for `queryCount`, so a `[u32; 2]` asks a one-query pool for two queries
        // and the driver reads a query it never made (`vkenc_gop.c` passes 1, 8 and 4).
        unsafe {
            (self.shared.device.fp_v1_0().get_query_pool_results)(
                self.shared.device.handle(),
                self.query,
                0,
                1,
                std::mem::size_of_val(&feedback),
                feedback.as_mut_ptr().cast(),
                std::mem::size_of::<u32>() as vk::DeviceSize,
                vk::QueryResultFlags::WAIT,
            )
        }
        .result()
        .map_err(|error| format!("the encode feedback could not be read: {error}"))?;
        let written = u64::from(feedback[1]);
        let total = dst_offset
            .checked_add(written)
            .ok_or_else(|| "the access unit's size overflows".to_owned())?;
        if total > buffer_bytes {
            return Err(format!(
                "the access unit's {total} bytes pass the {buffer_bytes}-byte bitstream buffer"
            ));
        }
        // SAFETY: `total` bytes were written in the mapping, which holds `buffer_bytes`.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.output_bytes, usize::try_from(total).unwrap_or(0))
        }
        .to_vec();
        state.pictures = state.pictures.saturating_add(1);
        if keyframe {
            state.since_idr = 0;
            state.idrs = state.idrs.saturating_add(1);
        } else {
            state.since_idr = state.since_idr.saturating_add(1);
        }
        Ok(Encoded { bytes, keyframe })
    }

    /// Writes the source's planes into the linear image's mapping, the rows past the picture's crop
    /// zeroed (`self.height` is the coded extent, `source.height` the picture's).
    ///
    /// `Err` where the source does not fit the image as it was made: a plane's bytes fewer than the
    /// rows it names, a row wider than the image's pitch, or rows past the mapping. The caller's
    /// source is the guest's, and a plane that does not fit must fail the picture rather than have
    /// the copy write outside the mapping.
    fn upload(&self, source: &Source<'_>) -> Result<(), String> {
        if self.source_bytes.is_null() {
            return Err("the source image's mapping is null".to_owned());
        }
        let planes = [
            (
                "luma",
                PlaneSource {
                    rows: source.height as usize,
                    ..source.luma
                },
                self.luma_layout,
                self.height as usize,
            ),
            (
                "chroma",
                PlaneSource {
                    rows: source.height as usize / 2,
                    ..source.chroma
                },
                self.chroma_layout,
                self.height as usize / 2,
            ),
        ];
        for (name, plane, (offset, pitch), coded_rows) in planes {
            let (offset, pitch) = (offset as usize, pitch as usize);
            // Bytes a row is the plane's own, capped by the pitch it is written at.
            let count = plane.row_bytes.min(pitch);
            let named = plane
                .bytes_per_row
                .checked_mul(plane.rows)
                .ok_or_else(|| format!("the {name} plane's rows overflow"))?;
            if count == 0 || pitch == 0 || plane.rows == 0 {
                return Err(format!(
                    "the {name} plane is of no bytes: {} rows of {} at a {pitch} pitch",
                    plane.rows, plane.bytes_per_row
                ));
            }
            if plane.bytes.len() < named {
                return Err(format!(
                    "the {name} plane names {} rows of {} bytes, past its {} bytes",
                    plane.rows,
                    plane.bytes_per_row,
                    plane.bytes.len()
                ));
            }
            if count > pitch {
                return Err(format!(
                    "the {name} plane's {count} bytes a row pass the image's {pitch} pitch"
                ));
            }
            let end = pitch
                .checked_mul(coded_rows)
                .and_then(|rows| offset.checked_add(rows))
                .ok_or_else(|| format!("the {name} plane's rows overflow"))?;
            if end as u64 > self.source_size {
                return Err(format!(
                    "the {name} plane's rows end at {end}, past the image's {} bytes",
                    self.source_size
                ));
            }
            // SAFETY: `count <= pitch`, the plane's own bytes hold the rows it names, and
            // `offset + pitch * coded_rows` is inside the mapping, whose size `source_size` is.
            unsafe {
                copy_plane(
                    plane.bytes,
                    plane.bytes_per_row,
                    plane.rows,
                    count,
                    self.source_bytes.add(offset),
                    pitch,
                );
                // The coded extent's rows past the crop: the driver codes them, so they must not
                // keep the last picture's bytes (1080 becomes 1088).
                if plane.rows < coded_rows {
                    std::ptr::write_bytes(
                        self.source_bytes.add(offset + pitch * plane.rows),
                        0,
                        pitch * (coded_rows - plane.rows),
                    );
                }
            }
        }
        Ok(())
    }

    /// Records one picture's encode, submits it and waits for it.
    fn record(
        &self,
        state: &mut Mutable,
        source: &Source<'_>,
        keyframe: bool,
        dst_offset: u64,
    ) -> Result<(), String> {
        let device = &self.shared.device;
        // SAFETY: the pool is the session's, and nothing of its is in flight.
        unsafe { device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()) }
            .map_err(|error| format!("the command pool could not be reset: {error}"))?;
        let mut allocate = vk::CommandBufferAllocateInfo::default();
        allocate.command_pool = self.pool;
        allocate.level = vk::CommandBufferLevel::PRIMARY;
        allocate.command_buffer_count = 1;
        // SAFETY: the pool is the session's.
        let buffers = unsafe { device.allocate_command_buffers(&allocate) }
            .map_err(|error| format!("a command buffer could not be allocated: {error}"))?;
        let command = buffers[0];
        let mut begin = vk::CommandBufferBeginInfo::default();
        begin.flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        // SAFETY: the command buffer is fresh, and the structure lives for the recording.
        unsafe {
            device
                .begin_command_buffer(command, &begin)
                .map_err(|error| format!("the command buffer could not begin: {error}"))?;
            device.cmd_reset_query_pool(command, self.query, 0, 1);
        }

        self.barriers(state, command);
        self.coding(state, command, source, keyframe, dst_offset);

        // SAFETY: the barrier's structure is this call's, and the command buffer is recording.
        unsafe {
            let mut barrier = vk::BufferMemoryBarrier2::default();
            barrier.src_stage_mask = vk::PipelineStageFlags2::VIDEO_ENCODE_KHR;
            barrier.src_access_mask = vk::AccessFlags2::VIDEO_ENCODE_WRITE_KHR;
            barrier.dst_stage_mask = vk::PipelineStageFlags2::HOST;
            barrier.dst_access_mask = vk::AccessFlags2::HOST_READ;
            barrier.buffer = self.output_buffer;
            barrier.offset = 0;
            barrier.size = vk::WHOLE_SIZE;
            let mut dependency = vk::DependencyInfo::default();
            dependency.buffer_memory_barrier_count = 1;
            dependency.p_buffer_memory_barriers = &barrier;
            device.cmd_pipeline_barrier2(command, &dependency);
            device
                .end_command_buffer(command)
                .map_err(|error| format!("the command buffer could not end: {error}"))?;
        }

        let mut submit = vk::CommandBufferSubmitInfo::default();
        submit.command_buffer = command;
        let mut info = vk::SubmitInfo2::default();
        info.command_buffer_info_count = 1;
        info.p_command_buffer_infos = &submit;
        // SAFETY: the command buffer is ended, and the fence is the session's.
        unsafe {
            device
                .queue_submit2(self.shared.queue, &[info], self.fence)
                .map_err(|error| format!("vkQueueSubmit2 answered {error}"))?;
            device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|error| format!("vkWaitForFences answered {error}"))?;
            device
                .reset_fences(&[self.fence])
                .map_err(|error| format!("vkResetFences answered {error}"))?;
        }
        Ok(())
    }

    /// The barriers that take the source image and the reference pictures to the encode.
    fn barriers(&self, state: &mut Mutable, command: vk::CommandBuffer) {
        let (source_old, source_from) = if state.started {
            // `upload` writes the planes into the mapping every picture, so the barrier's source is
            // the host's write every picture, as `vkenc_gop.c`'s is; naming the encode's own read
            // instead leaves this frame's upload unordered against the encode.
            (
                vk::ImageLayout::VIDEO_ENCODE_SRC_KHR,
                (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_WRITE),
            )
        } else {
            (
                vk::ImageLayout::UNDEFINED,
                (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_WRITE),
            )
        };
        let dpb_old = if state.started {
            vk::ImageLayout::VIDEO_ENCODE_DPB_KHR
        } else {
            vk::ImageLayout::UNDEFINED
        };

        let mut source = vk::ImageMemoryBarrier2::default();
        source.src_stage_mask = source_from.0;
        source.src_access_mask = source_from.1;
        source.dst_stage_mask = vk::PipelineStageFlags2::VIDEO_ENCODE_KHR;
        source.dst_access_mask = vk::AccessFlags2::VIDEO_ENCODE_READ_KHR;
        source.old_layout = source_old;
        source.new_layout = vk::ImageLayout::VIDEO_ENCODE_SRC_KHR;
        source.image = self.source_image;
        source.subresource_range.aspect_mask = vk::ImageAspectFlags::COLOR;
        source.subresource_range.level_count = 1;
        source.subresource_range.layer_count = 1;

        let mut dpb = vk::ImageMemoryBarrier2::default();
        dpb.src_stage_mask = if state.started {
            vk::PipelineStageFlags2::VIDEO_ENCODE_KHR
        } else {
            vk::PipelineStageFlags2::NONE
        };
        dpb.src_access_mask = if state.started {
            vk::AccessFlags2::VIDEO_ENCODE_READ_KHR | vk::AccessFlags2::VIDEO_ENCODE_WRITE_KHR
        } else {
            vk::AccessFlags2::NONE
        };
        dpb.dst_stage_mask = vk::PipelineStageFlags2::VIDEO_ENCODE_KHR;
        dpb.dst_access_mask =
            vk::AccessFlags2::VIDEO_ENCODE_READ_KHR | vk::AccessFlags2::VIDEO_ENCODE_WRITE_KHR;
        dpb.old_layout = dpb_old;
        dpb.new_layout = vk::ImageLayout::VIDEO_ENCODE_DPB_KHR;
        dpb.image = self.dpb_image;
        dpb.subresource_range.aspect_mask = vk::ImageAspectFlags::COLOR;
        dpb.subresource_range.level_count = 1;
        dpb.subresource_range.layer_count = self.shared.probed.max_dpb_slots;

        let barriers = [source, dpb];
        let mut dependency = vk::DependencyInfo::default();
        dependency.image_memory_barrier_count = 2;
        dependency.p_image_memory_barriers = barriers.as_ptr();
        // SAFETY: the structures live until the call returns, and the command buffer is recording.
        unsafe {
            self.shared
                .device
                .cmd_pipeline_barrier2(command, &dependency)
        };
        state.started = true;
    }

    /// Records the begin, the control, the picture and the end.
    fn coding(
        &self,
        state: &mut Mutable,
        command: vk::CommandBuffer,
        source: &Source<'_>,
        keyframe: bool,
        dst_offset: u64,
    ) {
        let extent = vk::Extent2D {
            width: self.width,
            height: self.height,
        };
        if self.codec == CODEC_HEVC {
            self.coding_hevc(state, command, source, keyframe, dst_offset);
            return;
        }
        let gop = u32::from(source.gop.max(1));

        // Where this picture goes in the DPB and where the picture it predicts from lies: two of
        // the session's slots, turned over picture by picture (`vkenc_gop.c`'s `NSLOTS`). An IDR
        // predicts from nothing, so it takes its slot alone.
        let cur = (state.pictures % SLOTS_USED) as u32;
        // One slot: the picture's own, which no picture before it lies in.
        let prev = ((state.pictures + SLOTS_USED.saturating_sub(1)) % SLOTS_USED) as u32;
        // The picture's `frame_num`: 0 at an IDR, one more each picture after it.
        let frame_num = state.since_idr;
        let poc = 2 * frame_num.cast_signed();
        // One slot holds one picture at a time, which a second IDR overwrites: the id every IDR of
        // an all-keyframe stream carries, as the arm's first form coded it.
        let idr_pic_id = if SLOTS_USED < 2 {
            0
        } else {
            (state.idrs & 1) as u16
        };

        let resource = |layer: u32| {
            let mut resource = vk::VideoPictureResourceInfoKHR::default();
            resource.coded_extent = extent;
            resource.base_array_layer = layer;
            resource.image_view_binding = self.dpb_view;
            resource
        };
        let cur_resource = resource(cur);
        let prev_resource = resource(prev);

        let cur_info = StdReferenceInfo::new(keyframe, frame_num, poc);
        // The picture a P frame predicts from: the one coded before it, an IDR when it opened the
        // interval (`vkenc_gop.c`'s `ri_prev`).
        let prev_keyframe = !keyframe && frame_num == 1;
        let prev_frame_num = frame_num.saturating_sub(1);
        let prev_info = StdReferenceInfo::new(
            prev_keyframe,
            prev_frame_num,
            2 * prev_frame_num.cast_signed(),
        );

        let mut cur_dpb = vk::VideoEncodeH264DpbSlotInfoKHR::default();
        cur_dpb.p_std_reference_info = &cur_info.0;
        let mut prev_dpb = vk::VideoEncodeH264DpbSlotInfoKHR::default();
        prev_dpb.p_std_reference_info = &prev_info.0;

        let mut setup = vk::VideoReferenceSlotInfoKHR::default();
        setup.slot_index = cur.cast_signed();
        setup.p_picture_resource = &cur_resource;
        setup.p_next = (&cur_dpb as *const vk::VideoEncodeH264DpbSlotInfoKHR).cast();
        let mut ref_slot = vk::VideoReferenceSlotInfoKHR::default();
        ref_slot.slot_index = prev.cast_signed();
        ref_slot.p_picture_resource = &prev_resource;
        ref_slot.p_next = (&prev_dpb as *const vk::VideoEncodeH264DpbSlotInfoKHR).cast();
        // Constraint 5: the begin binds the picture's own slot unbound (-1), and the slot it reads
        // at that slot's own index; the setup reference slot then activates the picture's.
        let mut begin_slots = [vk::VideoReferenceSlotInfoKHR::default(); 2];
        begin_slots[0].slot_index = -1;
        begin_slots[0].p_picture_resource = &cur_resource;
        begin_slots[0].p_next = (&cur_dpb as *const vk::VideoEncodeH264DpbSlotInfoKHR).cast();
        begin_slots[1].slot_index = prev.cast_signed();
        begin_slots[1].p_picture_resource = &prev_resource;
        begin_slots[1].p_next = (&prev_dpb as *const vk::VideoEncodeH264DpbSlotInfoKHR).cast();

        let mut begin = vk::VideoBeginCodingInfoKHR::default();
        begin.video_session = self.video_session;
        begin.video_session_parameters = self.parameters;
        begin.reference_slot_count = if keyframe { 1 } else { 2 };
        begin.p_reference_slots = begin_slots.as_ptr();

        let mut layer = vk::VideoEncodeRateControlLayerInfoKHR::default();
        layer.average_bitrate = source.bitrate;
        layer.max_bitrate = source.bitrate;
        layer.frame_rate_numerator = source.frame_rate.0.max(1);
        layer.frame_rate_denominator = source.frame_rate.1.max(1);

        let mut h264_rate = vk::VideoEncodeH264RateControlInfoKHR::default();
        h264_rate.flags = vk::VideoEncodeH264RateControlFlagsKHR::REFERENCE_PATTERN_FLAT
            | vk::VideoEncodeH264RateControlFlagsKHR::REGULAR_GOP;
        // The interval the pictures really go by: an IDR each `gop`, one P after another between
        // (`vkenc_gop.c`'s `rc264.gopFrameCount` and `rc264.idrPeriod`).
        h264_rate.idr_period = gop;
        h264_rate.gop_frame_count = gop;
        h264_rate.consecutive_b_frame_count = 0;
        h264_rate.temporal_layer_count = 1;

        let cbr = source.bitrate > 0;
        let mut rate = vk::VideoEncodeRateControlInfoKHR::default();
        rate.p_next = (&h264_rate as *const vk::VideoEncodeH264RateControlInfoKHR).cast();
        rate.rate_control_mode = if cbr {
            vk::VideoEncodeRateControlModeFlagsKHR::CBR
        } else {
            vk::VideoEncodeRateControlModeFlagsKHR::DISABLED
        };
        rate.virtual_buffer_size_in_ms = 8000;
        rate.initial_virtual_buffer_size_in_ms = 4000;
        // Constraint 4: a disabled mode carries no layer.
        rate.layer_count = u32::from(cbr);
        rate.p_layers = if cbr {
            &layer as *const vk::VideoEncodeRateControlLayerInfoKHR
        } else {
            std::ptr::null()
        };

        // The begin declares the rate-control state the control below sets, as `vkenc_gop.c`'s
        // does (`begin.pNext = &rc`): the driver reads the scope's state at the begin, and a begin
        // that leaves it out leaves it no layers to read at the rates above.
        begin.p_next = (&rate as *const vk::VideoEncodeRateControlInfoKHR).cast();

        let slice_header = StdSliceHeader::new(keyframe);
        let mut nal_slice = vk::VideoEncodeH264NaluSliceInfoKHR::default();
        nal_slice.constant_qp = source.qp;
        nal_slice.p_std_slice_header = &slice_header.0;

        // SAFETY: the structure is plain data whose zero is the C `= {0}`.
        let mut lists: vstd::StdVideoEncodeH264ReferenceListsInfo = unsafe { std::mem::zeroed() };
        // Constraint 6: every entry is an empty one, save the slot a P frame predicts from
        // (`vkenc_gop.c`'s `reflist.RefPicList0[0] = prev`); an IDR reads none.
        lists.RefPicList0 = [NO_REFERENCE_PICTURE; 32];
        lists.RefPicList1 = [NO_REFERENCE_PICTURE; 32];
        lists.num_ref_idx_l0_active_minus1 = 0;
        lists.num_ref_idx_l1_active_minus1 = 0;
        if !keyframe {
            lists.RefPicList0[0] = prev as u8;
        }
        // `frame_num` counts from 0 at each IDR and wraps at MaxFrameNum = 2^(log2(.)+4) = 256,
        // which the interval cannot pass (`vkenc_gop.c` counts `f % gop`): a slice header past it
        // is invalid, and the DPB keys pictures by it.
        let mut picture = std_picture_info(keyframe, frame_num, poc, idr_pic_id);
        picture.pRefLists = &lists;

        let mut h264_picture = vk::VideoEncodeH264PictureInfoKHR::default();
        h264_picture.nalu_slice_entry_count = 1;
        h264_picture.p_nalu_slice_entries = &nal_slice;
        h264_picture.p_std_picture_info = &picture;

        let mut src_resource = vk::VideoPictureResourceInfoKHR::default();
        src_resource.coded_extent = vk::Extent2D {
            width: self.width,
            height: self.height,
        };
        src_resource.base_array_layer = 0;
        src_resource.image_view_binding = self.source_view;

        let mut encode = vk::VideoEncodeInfoKHR::default();
        encode.p_next = (&h264_picture as *const vk::VideoEncodeH264PictureInfoKHR).cast();
        encode.dst_buffer = self.output_buffer;
        encode.dst_buffer_offset = dst_offset;
        encode.dst_buffer_range = self.output_bytes_range(dst_offset);
        encode.src_picture_resource = src_resource;
        encode.p_setup_reference_slot = &setup;
        // An IDR reads no reference; a P frame reads the slot the picture before it lies in.
        encode.reference_slot_count = u32::from(!keyframe);
        encode.p_reference_slots = if keyframe {
            std::ptr::null()
        } else {
            &ref_slot
        };

        let end = vk::VideoEndCodingInfoKHR::default();

        // SAFETY: every structure a call names lives until the call returns, and the command
        // buffer is recording. The command-buffer commands take the buffer alone.
        unsafe {
            (self.shared.video_queue.fp().cmd_begin_video_coding_khr)(command, &begin);
            // Constraint 3: the query is begun and ended around the encode, never inlined.
            self.shared.device.cmd_begin_query(
                command,
                self.query,
                0,
                vk::QueryControlFlags::empty(),
            );
            (self.shared.encode_queue.fp().cmd_encode_video_khr)(command, &encode);
            self.shared.device.cmd_end_query(command, self.query, 0);
            (self.shared.video_queue.fp().cmd_end_video_coding_khr)(command, &end);
        }
    }

    /// Records one HEVC picture: the begin's setup slot, the slice segments the driver codes it in,
    /// the picture's info and the encode itself. Every picture this arm codes is an IDR
    /// (`SLOTS_USED`), so the setup slot is the only slot the scope names.
    ///
    /// The driver codes a picture in slice segments and reads one NALU entry per segment: a
    /// picture given one entry came out with only its first segment's CTBs and a decoder concealed
    /// the rest (measured with `vkenc_h265.c`). The grid below is therefore the driver's own bound,
    /// `maxSliceSegmentCount`, spread over the picture's coding tree blocks, the last segment
    /// reaching the end.
    fn coding_hevc(
        &self,
        state: &mut Mutable,
        command: vk::CommandBuffer,
        source: &Source<'_>,
        keyframe: bool,
        dst_offset: u64,
    ) {
        let extent = vk::Extent2D {
            width: self.width,
            height: self.height,
        };
        let gop = source.gop.max(1);
        // One slot holds every picture in turn (`SLOTS_USED`), so each picture is an IDR and reads
        // nothing: `keyframe` is always set here, and the caller's ask adds nothing to it.
        let _ = keyframe;
        let cur = (state.pictures % SLOTS_USED) as u32;

        let mut resource = vk::VideoPictureResourceInfoKHR::default();
        resource.coded_extent = extent;
        resource.base_array_layer = cur;
        resource.image_view_binding = self.dpb_view;

        // SAFETY: the structure is plain data whose zero is the C `= {0}`.
        let mut reference: vstd::StdVideoEncodeH265ReferenceInfo = unsafe { std::mem::zeroed() };
        reference.pic_type = vstd::StdVideoH265PictureType_STD_VIDEO_H265_PICTURE_TYPE_IDR;
        reference.PicOrderCntVal = 0;
        reference.TemporalId = 0;
        let mut dpb = vk::VideoEncodeH265DpbSlotInfoKHR::default();
        dpb.p_std_reference_info = &reference;

        // Constraint 5: the begin binds the picture's resource unbound (-1), and the setup slot
        // activates it at its own index.
        let mut begin_slot = vk::VideoReferenceSlotInfoKHR::default();
        begin_slot.slot_index = -1;
        begin_slot.p_picture_resource = &resource;
        begin_slot.p_next = (&dpb as *const vk::VideoEncodeH265DpbSlotInfoKHR).cast();
        let mut setup = vk::VideoReferenceSlotInfoKHR::default();
        setup.slot_index = cur.cast_signed();
        setup.p_picture_resource = &resource;
        setup.p_next = (&dpb as *const vk::VideoEncodeH265DpbSlotInfoKHR).cast();

        let mut begin = vk::VideoBeginCodingInfoKHR::default();
        begin.video_session = self.video_session;
        begin.video_session_parameters = self.parameters;
        begin.reference_slot_count = 1;
        begin.p_reference_slots = &begin_slot;

        let mut h265_rate = vk::VideoEncodeH265RateControlInfoKHR::default();
        h265_rate.flags = vk::VideoEncodeH265RateControlFlagsKHR::REFERENCE_PATTERN_FLAT
            | vk::VideoEncodeH265RateControlFlagsKHR::REGULAR_GOP;
        h265_rate.gop_frame_count = gop;
        h265_rate.idr_period = gop;
        h265_rate.consecutive_b_frame_count = 0;
        h265_rate.sub_layer_count = 1;
        let mut rate = vk::VideoEncodeRateControlInfoKHR::default();
        rate.p_next = (&h265_rate as *const vk::VideoEncodeH265RateControlInfoKHR).cast();
        rate.rate_control_mode = vk::VideoEncodeRateControlModeFlagsKHR::DISABLED;
        rate.virtual_buffer_size_in_ms = 8000;
        rate.initial_virtual_buffer_size_in_ms = 4000;
        // Constraint 4: a disabled mode carries no layer.
        rate.layer_count = 0;
        rate.p_layers = std::ptr::null();
        begin.p_next = (&rate as *const vk::VideoEncodeRateControlInfoKHR).cast();

        // The picture's coding tree blocks (the SPS's 64x64 CTB), and the slice segments its encode
        // is asked for: the driver's bound, spread over them.
        let addresses = hevc_slice_addresses(self.width, self.height, self.slices);
        let mut headers = Vec::with_capacity(addresses.len());
        for (index, address) in addresses.into_iter().enumerate() {
            // SAFETY: the structure is plain data whose zero is the C `= {0}`.
            let mut header: vstd::StdVideoEncodeH265SliceSegmentHeader =
                unsafe { std::mem::zeroed() };
            header
                .flags
                .set_first_slice_segment_in_pic_flag(u32::from(index == 0));
            header.slice_type = vstd::StdVideoH265SliceType_STD_VIDEO_H265_SLICE_TYPE_I;
            header.slice_segment_address = address;
            header.MaxNumMergeCand = 5;
            header.slice_qp_delta = 0;
            headers.push(header);
        }
        let mut entries = Vec::with_capacity(headers.len());
        for header in &headers {
            let mut entry = vk::VideoEncodeH265NaluSliceSegmentInfoKHR::default();
            entry.constant_qp = source.qp;
            entry.p_std_slice_segment_header = header;
            entries.push(entry);
        }

        // SAFETY: the structure is plain data whose zero is the C `= {0}`.
        let mut picture: vstd::StdVideoEncodeH265PictureInfo = unsafe { std::mem::zeroed() };
        picture.flags.set_is_reference(1);
        picture.flags.set_IrapPicFlag(1);
        picture.flags.set_pic_output_flag(1);
        picture.pic_type = vstd::StdVideoH265PictureType_STD_VIDEO_H265_PICTURE_TYPE_IDR;
        picture.sps_video_parameter_set_id = 0;
        picture.pps_seq_parameter_set_id = 0;
        picture.pps_pic_parameter_set_id = 0;
        picture.PicOrderCntVal = 0;
        picture.TemporalId = 0;

        let mut hevc_picture = vk::VideoEncodeH265PictureInfoKHR::default();
        hevc_picture.nalu_slice_segment_entry_count = entries.len() as u32;
        hevc_picture.p_nalu_slice_segment_entries = entries.as_ptr();
        hevc_picture.p_std_picture_info = &picture;

        let mut src_resource = vk::VideoPictureResourceInfoKHR::default();
        src_resource.coded_extent = extent;
        src_resource.base_array_layer = 0;
        src_resource.image_view_binding = self.source_view;

        let mut encode = vk::VideoEncodeInfoKHR::default();
        encode.p_next = (&hevc_picture as *const vk::VideoEncodeH265PictureInfoKHR).cast();
        encode.dst_buffer = self.output_buffer;
        encode.dst_buffer_offset = dst_offset;
        encode.dst_buffer_range = self.output_bytes_range(dst_offset);
        encode.src_picture_resource = src_resource;
        encode.p_setup_reference_slot = &setup;
        // An IDR reads no reference picture: the setup slot is the picture's own.
        encode.reference_slot_count = 0;
        encode.p_reference_slots = std::ptr::null();

        let end = vk::VideoEndCodingInfoKHR::default();
        // SAFETY: every structure the calls name lives until they return, and the command buffer is
        // recording.
        unsafe {
            (self.shared.video_queue.fp().cmd_begin_video_coding_khr)(command, &begin);
            // Constraint 3: the query is begun and ended around the encode, never inlined.
            self.shared.device.cmd_begin_query(
                command,
                self.query,
                0,
                vk::QueryControlFlags::empty(),
            );
            (self.shared.encode_queue.fp().cmd_encode_video_khr)(command, &encode);
            self.shared.device.cmd_end_query(command, self.query, 0);
            (self.shared.video_queue.fp().cmd_end_video_coding_khr)(command, &end);
        }
    }

    /// Sets the session's rate control and resets its DPB, in a coding scope of its own, before any
    /// picture is coded (`vkenc_gop.c`'s "configure the session once", and the reason its comment
    /// gives: every picture's begin may then *declare* the state, which the driver reads there).
    ///
    /// A control recorded inside a picture's own scope, after that scope bound its slots and its
    /// reference, is a state the driver does not expect: on the 780M it faults inside `amdenc64`
    /// on the first P picture (a null read at `amdvlk64.dll+0x2f61a9d`), which is why this runs
    /// apart. The DPB it resets is empty again here: only a keyframe at a new rate calls it after
    /// the first picture.
    fn configure(&self, state: &mut Mutable, source: &Source<'_>) -> Result<(), String> {
        let key = (source.bitrate, source.frame_rate.0, source.frame_rate.1);
        if state.configured == Some(key) {
            return Ok(());
        }
        // A rate that changed mid-session is set without the reset: the DPB's pictures are the
        // session's, and a reset the driver was not told to expect between two pictures is what
        // faults it inside `amdenc64` at the second slot the arm turns over. Only a keyframe's
        // boundary may carry one, and only the session's first scope does.
        let reset = state.configured.is_none();
        let device = &self.shared.device;
        let gop = u32::from(source.gop.max(1));

        let mut layer = vk::VideoEncodeRateControlLayerInfoKHR::default();
        layer.average_bitrate = source.bitrate;
        layer.max_bitrate = source.bitrate;
        layer.frame_rate_numerator = source.frame_rate.0.max(1);
        layer.frame_rate_denominator = source.frame_rate.1.max(1);

        let mut h264_rate = vk::VideoEncodeH264RateControlInfoKHR::default();
        h264_rate.flags = vk::VideoEncodeH264RateControlFlagsKHR::REFERENCE_PATTERN_FLAT
            | vk::VideoEncodeH264RateControlFlagsKHR::REGULAR_GOP;
        h264_rate.idr_period = gop;
        h264_rate.gop_frame_count = gop;
        h264_rate.consecutive_b_frame_count = 0;
        h264_rate.temporal_layer_count = 1;
        let mut h265_rate = vk::VideoEncodeH265RateControlInfoKHR::default();
        h265_rate.flags = vk::VideoEncodeH265RateControlFlagsKHR::REFERENCE_PATTERN_FLAT
            | vk::VideoEncodeH265RateControlFlagsKHR::REGULAR_GOP;
        h265_rate.idr_period = gop;
        h265_rate.gop_frame_count = gop;
        h265_rate.consecutive_b_frame_count = 0;
        h265_rate.sub_layer_count = 1;

        // HEVC is coded at a fixed QP alone: the SPS writes no HRD for the CBR mode to be read
        // against (`hevc_sps_nal`), so a bitrate does not switch it on.
        let cbr = source.bitrate > 0 && self.codec != CODEC_HEVC;
        let mut rate = vk::VideoEncodeRateControlInfoKHR::default();
        rate.p_next = if self.codec == CODEC_HEVC {
            (&h265_rate as *const vk::VideoEncodeH265RateControlInfoKHR).cast()
        } else {
            (&h264_rate as *const vk::VideoEncodeH264RateControlInfoKHR).cast()
        };
        rate.rate_control_mode = if cbr {
            vk::VideoEncodeRateControlModeFlagsKHR::CBR
        } else {
            vk::VideoEncodeRateControlModeFlagsKHR::DISABLED
        };
        rate.virtual_buffer_size_in_ms = 8000;
        rate.initial_virtual_buffer_size_in_ms = 4000;
        // Constraint 4: a disabled mode carries no layer.
        rate.layer_count = u32::from(cbr);
        rate.p_layers = if cbr {
            &layer as *const vk::VideoEncodeRateControlLayerInfoKHR
        } else {
            std::ptr::null()
        };

        let mut control = vk::VideoCodingControlInfoKHR::default();
        control.p_next = (&rate as *const vk::VideoEncodeRateControlInfoKHR).cast();
        control.flags = vk::VideoCodingControlFlagsKHR::from_raw(
            CODING_CONTROL_ENCODE_RATE_CONTROL | if reset { CODING_CONTROL_RESET } else { 0 },
        );

        // SAFETY: the pool is the session's, and nothing of its is in flight.
        unsafe { device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()) }
            .map_err(|error| format!("the command pool could not be reset: {error}"))?;
        let mut allocate = vk::CommandBufferAllocateInfo::default();
        allocate.command_pool = self.pool;
        allocate.level = vk::CommandBufferLevel::PRIMARY;
        allocate.command_buffer_count = 1;
        // SAFETY: the pool is the session's.
        let buffers = unsafe { device.allocate_command_buffers(&allocate) }
            .map_err(|error| format!("a command buffer could not be allocated: {error}"))?;
        let command = buffers[0];
        let mut begin_info = vk::CommandBufferBeginInfo::default();
        begin_info.flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        // SAFETY: the command buffer is fresh, and every structure the commands name lives until
        // they are recorded; the submission is waited on below, so nothing outlives the call.
        unsafe {
            device
                .begin_command_buffer(command, &begin_info)
                .map_err(|error| format!("the command buffer could not begin: {error}"))?;
            // The scope names the session it configures; no slots, as `vkenc_gop.c`'s own does.
            let mut begin = vk::VideoBeginCodingInfoKHR::default();
            begin.video_session = self.video_session;
            begin.video_session_parameters = self.parameters;
            (self.shared.video_queue.fp().cmd_begin_video_coding_khr)(command, &begin);
            (self.shared.video_queue.fp().cmd_control_video_coding_khr)(command, &control);
            let end = vk::VideoEndCodingInfoKHR::default();
            (self.shared.video_queue.fp().cmd_end_video_coding_khr)(command, &end);
            device
                .end_command_buffer(command)
                .map_err(|error| format!("the command buffer could not end: {error}"))?;
        }

        let mut submit = vk::CommandBufferSubmitInfo::default();
        submit.command_buffer = command;
        let mut info = vk::SubmitInfo2::default();
        info.command_buffer_info_count = 1;
        info.p_command_buffer_infos = &submit;
        // SAFETY: the command buffer is ended, and the fence is the session's.
        unsafe {
            device
                .queue_submit2(self.shared.queue, &[info], self.fence)
                .map_err(|error| format!("vkQueueSubmit2 answered {error}"))?;
            device
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|error| format!("vkWaitForFences answered {error}"))?;
            device
                .reset_fences(&[self.fence])
                .map_err(|error| format!("vkResetFences answered {error}"))?;
        }
        state.configured = Some(key);
        Ok(())
    }

    /// The bitstream buffer's bytes from `offset`.
    fn output_bytes_range(&self, offset: u64) -> u64 {
        let size = round_up_u64(BITSTREAM_BYTES, self.shared.probed.bitstream_size_alignment);
        size.saturating_sub(offset)
    }

    /// Frees everything the session made.
    fn free(&mut self) {
        let device = &self.shared.device;
        // SAFETY: every object is this session's, made on this device, and nothing is in flight
        // (a failed make freed what it made before the failure, and a drop waits the device idle).
        unsafe {
            for memory in self.memory.drain(..) {
                device.free_memory(memory, None);
            }
            if !self.parameters.is_null() {
                (self
                    .shared
                    .video_queue
                    .fp()
                    .destroy_video_session_parameters_khr)(
                    device.handle(),
                    self.parameters,
                    std::ptr::null(),
                );
            }
            if !self.video_session.is_null() {
                (self.shared.video_queue.fp().destroy_video_session_khr)(
                    device.handle(),
                    self.video_session,
                    std::ptr::null(),
                );
            }
            if !self.dpb_view.is_null() {
                device.destroy_image_view(self.dpb_view, None);
            }
            if !self.dpb_image.is_null() {
                device.destroy_image(self.dpb_image, None);
            }
            if !self.dpb_memory.is_null() {
                device.free_memory(self.dpb_memory, None);
            }
            if !self.source_view.is_null() {
                device.destroy_image_view(self.source_view, None);
            }
            if !self.source_image.is_null() {
                device.destroy_image(self.source_image, None);
            }
            if !self.source_memory.is_null() {
                device.free_memory(self.source_memory, None);
            }
            if !self.output_buffer.is_null() {
                device.destroy_buffer(self.output_buffer, None);
            }
            if !self.output_memory.is_null() {
                device.free_memory(self.output_memory, None);
            }
            if !self.query.is_null() {
                device.destroy_query_pool(self.query, None);
            }
            if !self.pool.is_null() {
                device.destroy_command_pool(self.pool, None);
            }
            if !self.fence.is_null() {
                device.destroy_fence(self.fence, None);
            }
        }
        self.video_session = vk::VideoSessionKHR::null();
        self.parameters = vk::VideoSessionParametersKHR::null();
        self.dpb_view = vk::ImageView::null();
        self.dpb_image = vk::Image::null();
        self.dpb_memory = vk::DeviceMemory::null();
        self.source_view = vk::ImageView::null();
        self.source_image = vk::Image::null();
        self.source_memory = vk::DeviceMemory::null();
        self.output_buffer = vk::Buffer::null();
        self.output_memory = vk::DeviceMemory::null();
        self.query = vk::QueryPool::null();
        self.pool = vk::CommandPool::null();
        self.fence = vk::Fence::null();
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: nothing of this device is in flight but this session's own work, which each
        // encode waited for.
        unsafe { self.shared.device.device_wait_idle() }.ok();
        self.free();
    }
}

/// `StdVideoH264SequenceParameterSet`, zeroed and filled as the written SPS says.
struct StdSps(vstd::StdVideoH264SequenceParameterSet);

impl StdSps {
    fn new(
        width: u32,
        height: u32,
        crop_width: u32,
        crop_height: u32,
        level: vstd::StdVideoH264LevelIdc,
    ) -> Self {
        // SAFETY: the structure is plain data whose zero is the C `= {0}`.
        let mut sps: vstd::StdVideoH264SequenceParameterSet = unsafe { std::mem::zeroed() };
        sps.flags.set_direct_8x8_inference_flag(1);
        sps.flags.set_frame_mbs_only_flag(1);
        sps.profile_idc = vstd::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH;
        sps.level_idc = level;
        sps.chroma_format_idc =
            vstd::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
        sps.seq_parameter_set_id = 0;
        // `vkenc_gop.c` writes 4: frame_num then counts to 255, which a picture's number passes as
        // soon as the arm stops coding every picture as an IDR.
        sps.log2_max_frame_num_minus4 = 4;
        sps.pic_order_cnt_type = vstd::StdVideoH264PocType_STD_VIDEO_H264_POC_TYPE_2;
        sps.max_num_ref_frames = 1;
        sps.pic_width_in_mbs_minus1 = (width / 16).saturating_sub(1);
        sps.pic_height_in_map_units_minus1 = (height / 16).saturating_sub(1);
        if crop_width > 0 || crop_height > 0 {
            sps.flags.set_frame_cropping_flag(1);
            // CropUnitX and CropUnitY are 2 for 4:2:0 frames.
            sps.frame_crop_right_offset = crop_width / 2;
            sps.frame_crop_bottom_offset = crop_height / 2;
        }
        Self(sps)
    }
}

/// `StdVideoH264PictureParameterSet`, zeroed and filled.
fn std_pps() -> vstd::StdVideoH264PictureParameterSet {
    // SAFETY: the structure is plain data whose zero is the C `= {0}`.
    let mut pps: vstd::StdVideoH264PictureParameterSet = unsafe { std::mem::zeroed() };
    pps.flags.set_deblocking_filter_control_present_flag(1);
    pps.flags.set_entropy_coding_mode_flag(1);
    pps.seq_parameter_set_id = 0;
    pps.pic_parameter_set_id = 0;
    pps
}

/// `StdVideoEncodeH264ReferenceInfo`, zeroed and filled.
struct StdReferenceInfo(vstd::StdVideoEncodeH264ReferenceInfo);

impl StdReferenceInfo {
    /// The reference info of a picture that is `keyframe`'s kind, numbered `frame_num` and ordered
    /// `poc`: what the DPB slot is told a picture is, both for the one being reconstructed and for
    /// the one a later picture predicts from (`vkenc_gop.c`'s `ri_cur` and `ri_prev`).
    fn new(keyframe: bool, frame_num: u32, poc: i32) -> Self {
        // SAFETY: the structure is plain data whose zero is the C `= {0}`.
        let mut info: vstd::StdVideoEncodeH264ReferenceInfo = unsafe { std::mem::zeroed() };
        info.primary_pic_type = if keyframe {
            vstd::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_IDR
        } else {
            vstd::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_P
        };
        info.FrameNum = frame_num;
        info.PicOrderCnt = poc;
        Self(info)
    }
}

/// `StdVideoEncodeH264SliceHeader`, zeroed and filled: one intra slice at macroblock 0.
struct StdSliceHeader(vstd::StdVideoEncodeH264SliceHeader);

impl StdSliceHeader {
    /// The header of one slice, of the kind `keyframe`'s picture takes: an `I` slice for an IDR, a
    /// `P` slice for a picture that predicts from the one before it (`vkenc_gop.c`'s `stype` and
    /// its `direct_spatial_mv_pred_flag`).
    fn new(keyframe: bool) -> Self {
        // SAFETY: the structure is plain data whose zero is the C `= {0}`.
        let mut header: vstd::StdVideoEncodeH264SliceHeader = unsafe { std::mem::zeroed() };
        header
            .flags
            .set_direct_spatial_mv_pred_flag(u32::from(keyframe));
        header.first_mb_in_slice = 0;
        header.slice_type = if keyframe {
            vstd::StdVideoH264SliceType_STD_VIDEO_H264_SLICE_TYPE_I
        } else {
            vstd::StdVideoH264SliceType_STD_VIDEO_H264_SLICE_TYPE_P
        };
        header.slice_qp_delta = 0;
        header.disable_deblocking_filter_idc =
            vstd::StdVideoH264DisableDeblockingFilterIdc_STD_VIDEO_H264_DISABLE_DEBLOCKING_FILTER_IDC_DISABLED;
        Self(header)
    }
}

/// The values `StdPictureInfo::new` fills.
type StdPictureInfo = vstd::StdVideoEncodeH264PictureInfo;

/// `StdVideoEncodeH264PictureInfo`, zeroed and filled: an IDR or I picture, no reference read.
fn std_picture_info(keyframe: bool, frame_num: u32, poc: i32, idr_pic_id: u16) -> StdPictureInfo {
    // SAFETY: the structure is plain data whose zero is the C `= {0}`.
    let mut info: StdPictureInfo = unsafe { std::mem::zeroed() };
    info.flags.set_IdrPicFlag(u32::from(keyframe));
    info.flags.set_is_reference(1);
    info.seq_parameter_set_id = 0;
    info.pic_parameter_set_id = 0;
    info.idr_pic_id = idr_pic_id;
    info.primary_pic_type = if keyframe {
        vstd::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_IDR
    } else {
        vstd::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_P
    };
    info.frame_num = frame_num;
    info.PicOrderCnt = poc;
    info.temporal_id = 0;
    info
}

/// The bit writer the SPS and PPS are written with (7.3.1's `RBSP`).
struct BitWriter {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bits: 0,
        }
    }

    fn put(&mut self, value: u32, count: usize) {
        for index in (0..count).rev() {
            if self.bits % 8 == 0 {
                self.bytes.push(0);
            }
            if (value >> index) & 1 != 0 {
                let byte = self.bytes.len() - 1;
                self.bytes[byte] |= 0x80 >> (self.bits % 8);
            }
            self.bits += 1;
        }
    }

    /// `ue(v)`: the unsigned Exp-Golomb code.
    fn ue(&mut self, value: u32) {
        let mut code = u64::from(value) + 1;
        let mut length = 0;
        while code > 0 {
            length += 1;
            code >>= 1;
        }
        self.put(0, length - 1);
        self.put(
            u32::try_from(u64::from(value) + 1).unwrap_or(u32::MAX),
            length,
        );
    }

    /// `se(v)`: the signed Exp-Golomb code.
    fn se(&mut self, value: i32) {
        let code = if value <= 0 {
            u32::try_from(-2 * i64::from(value)).unwrap_or(0)
        } else {
            u32::try_from(2 * i64::from(value) - 1).unwrap_or(0)
        };
        self.ue(code);
    }

    /// `rbsp_trailing_bits()`.
    fn trailing(&mut self) {
        self.put(1, 1);
        while self.bits % 8 != 0 {
            self.put(0, 1);
        }
    }

    /// The bytes, with the emulation prevention the `RBSP` needs.
    fn finish(self) -> Vec<u8> {
        let mut escaped = Vec::with_capacity(self.bytes.len() + 4);
        let mut zeros = 0_u32;
        for byte in self.bytes {
            if zeros >= 2 && byte <= 3 {
                escaped.push(3);
                zeros = 0;
            }
            if byte == 0 {
                zeros += 1;
            } else {
                zeros = 0;
            }
            escaped.push(byte);
        }
        escaped
    }
}

/// The SPS NAL unit, header byte first (7.3.2.1), High profile, CABAC frames only, cropped to the
/// asked picture from the coded extent.
fn sps_nal(
    coded_width: u32,
    coded_height: u32,
    crop_width: u32,
    crop_height: u32,
    level: u32,
) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(0x67, 8); // forbidden_zero 0, nal_ref_idc 3, nal_unit_type 7
    w.put(100, 8); // profile_idc: High
    w.put(0, 8); // constraint flags
    w.put(level, 8); // level_idc
    w.ue(0); // seq_parameter_set_id
    w.ue(1); // chroma_format_idc: 4:2:0
    w.ue(0); // bit_depth_luma_minus8
    w.ue(0); // bit_depth_chroma_minus8
    w.put(0, 1); // qpprime_y_zero_transform_bypass_flag
    w.put(0, 1); // seq_scaling_matrix_present_flag
    w.ue(4); // log2_max_frame_num_minus4: frame_num counts to 255, as the std SPS says
    w.ue(2); // pic_order_cnt_type: 2
    w.ue(1); // max_num_ref_frames
    w.put(0, 1); // gaps_in_frame_num_value_allowed_flag
    w.ue((coded_width / 16).saturating_sub(1)); // pic_width_in_mbs_minus1
    w.ue((coded_height / 16).saturating_sub(1)); // pic_height_in_map_units_minus1
    w.put(1, 1); // frame_mbs_only_flag
    w.put(1, 1); // direct_8x8_inference_flag
    let cropped = crop_width > 0 || crop_height > 0;
    w.put(u32::from(cropped), 1); // frame_cropping_flag
    if cropped {
        w.ue(0); // frame_crop_left_offset
        w.ue(crop_width / 2); // frame_crop_right_offset: CropUnitX 2
        w.ue(0); // frame_crop_top_offset
        w.ue(crop_height / 2); // frame_crop_bottom_offset: CropUnitY 2
    }
    w.put(0, 1); // vui_parameters_present_flag
    w.trailing();
    w.finish()
}

/// The PPS NAL unit (7.3.2.2): CABAC, deblocking's control present.
fn pps_nal() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(0x68, 8); // forbidden_zero 0, nal_ref_idc 3, nal_unit_type 8
    w.ue(0); // pic_parameter_set_id
    w.ue(0); // seq_parameter_set_id
    w.put(1, 1); // entropy_coding_mode_flag: CABAC
    w.put(0, 1); // bottom_field_pic_order_in_frame_present_flag
    w.ue(0); // num_slice_groups_minus1
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0); // num_ref_idx_l1_default_active_minus1
    w.put(0, 1); // weighted_pred_flag
    w.put(0, 2); // weighted_bipred_idc
    w.se(0); // pic_init_qp_minus26
    w.se(0); // pic_init_qs_minus26
    w.se(0); // chroma_qp_index_offset
    w.put(1, 1); // deblocking_filter_control_present_flag
    w.put(0, 1); // constrained_intra_pred_flag
    w.put(0, 1); // redundant_pic_cnt_present_flag
    w.trailing();
    w.finish()
}

/// The `slice_segment_address` of each slice segment an HEVC picture of `width` by `height` is coded
/// in: the first is 0, then every `per`-th coding tree block, at most `max_slices` segments. The
/// driver codes a picture in slices and reads one NALU entry per slice, and a segment runs to the
/// next entry's address (the last to the picture's end), so the entries must be in order and inside
/// the picture.
fn hevc_slice_addresses(width: u32, height: u32, max_slices: u32) -> Vec<u32> {
    /// The SPS's coding tree block: 8 plus its `log2_diff_max_min_luma_coding_block_size`.
    const CTB: u32 = 64;
    let ctbs = width.div_ceil(CTB) * height.div_ceil(CTB);
    let slices = max_slices.clamp(1, ctbs.max(1));
    let per = ctbs.div_ceil(slices).max(1);
    (0..slices)
        .map(|index| (index * per).min(ctbs - 1))
        .collect()
}

/// The profile, tier and level an HEVC VPS and SPS carry: Main, progressive, frames only, at
/// `level_idc` (`general_level_idc`, 30 times the level).
fn hevc_profile_tier_level(level_idc: u32) -> vstd::StdVideoH265ProfileTierLevel {
    // SAFETY: the structure is plain data whose zero is the C `= {0}`.
    let mut ptl: vstd::StdVideoH265ProfileTierLevel = unsafe { std::mem::zeroed() };
    ptl.flags.set_general_tier_flag(0);
    ptl.flags.set_general_progressive_source_flag(1);
    ptl.flags.set_general_interlaced_source_flag(0);
    ptl.flags.set_general_non_packed_constraint_flag(1);
    ptl.flags.set_general_frame_only_constraint_flag(1);
    ptl.general_profile_idc = vstd::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN;
    ptl.general_level_idc = std_hevc_level(hevc_level_of_idc(level_idc));
    ptl
}

/// The level an HEVC picture of `width` by `height` is coded at, as the level number the wire
/// reports (50 is 5.0): 5.0, whose `MaxLumaPs` holds every picture to 4K, and the two levels above
/// it. The measured reference codes 1080p at 5.0, and a level a picture does not need costs a
/// decoder nothing.
fn hevc_level_for(width: u32, height: u32) -> u32 {
    let pixels = u64::from(width) * u64::from(height);
    if pixels <= 8_912_896 {
        50
    } else if pixels <= 22_249_984 {
        52
    } else {
        62
    }
}

/// The `general_level_idc` of a level number: 30 times the level, plus 3 for each tenth (4.1 is
/// 123, 5.0 is 150).
fn hevc_level_idc_value(level: u32) -> u32 {
    30 * (level / 10) + 3 * (level % 10)
}

/// The level number of a `general_level_idc` (123 is 4.1).
fn hevc_level_of_idc(level_idc: u32) -> u32 {
    (level_idc / 30) * 10 + (level_idc % 30) / 3
}

/// The `StdVideoH265LevelIdc` of a level number: the enum counts levels, 0 being 1.0.
fn std_hevc_level(level: u32) -> vstd::StdVideoH265LevelIdc {
    match level {
        10 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0,
        20 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0,
        21 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_1,
        30 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_0,
        31 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1,
        40 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0,
        41 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1,
        50 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0,
        51 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
        52 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2,
        60 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0,
        61 => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1,
        _ => vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2,
    }
}

/// The level number of a `StdVideoH265LevelIdc`, the inverse of [`std_hevc_level`].
fn hevc_level_number(level: vstd::StdVideoH265LevelIdc) -> u32 {
    match level {
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0 => 10,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0 => 20,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_1 => 21,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_0 => 30,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1 => 31,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0 => 40,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1 => 41,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0 => 50,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1 => 51,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2 => 52,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0 => 60,
        vstd::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1 => 61,
        _ => 62,
    }
}

/// An HEVC session's parameter sets: the structures the driver codes against, and the NAL units a
/// keyframe carries. The two must say the same thing, and the units are written here rather than
/// asked of the driver: `vkGetEncodedVideoSessionParametersKHR` answers zero bytes on amdvlk, for
/// H.264 and HEVC alike.
///
/// The two fields that make a picture decode are the measured ones (`vkenc_h265.c`): the SPS's
/// `sample_adaptive_offset_enabled_flag` is set, because the slice header the driver writes carries
/// the two SAO flags that the flag makes room for, and `max_transform_hierarchy_depth_inter` and
/// `_intra` are 1, because it codes a residual quadtree. Either at 0 and a decoder reads a flat
/// grey picture, with no error from it.
struct HevcParameterSets {
    /// The profile, tier and level the VPS and the SPS point at.
    ptl: vstd::StdVideoH265ProfileTierLevel,
    /// The DPB's bounds the VPS and the SPS point at.
    dpb: vstd::StdVideoH265DecPicBufMgr,
    /// The VPS.
    vps: vstd::StdVideoH265VideoParameterSet,
    /// The SPS.
    sps: vstd::StdVideoH265SequenceParameterSet,
    /// The PPS.
    pps: vstd::StdVideoH265PictureParameterSet,
    /// The VPS's NAL unit.
    vps_nal: Vec<u8>,
    /// The SPS's NAL unit.
    sps_nal: Vec<u8>,
    /// The PPS's NAL unit.
    pps_nal: Vec<u8>,
}

/// The parameter sets of a `coded_width` by `coded_height` HEVC session whose picture is
/// `crop_width` by `crop_height` smaller, at `level` (a level number: 50 is 5.0).
fn hevc_parameter_sets(
    coded_width: u32,
    coded_height: u32,
    crop_width: u32,
    crop_height: u32,
    level: u32,
) -> Box<HevcParameterSets> {
    let level_idc = hevc_level_idc_value(level);
    let ptl = hevc_profile_tier_level(level_idc);
    // SAFETY: the structure is plain data whose zero is the C `= {0}`.
    let mut dpb: vstd::StdVideoH265DecPicBufMgr = unsafe { std::mem::zeroed() };
    // Two pictures are kept, as the H.264 SPS's `max_num_ref_frames` keeps one: the slot the
    // picture is activated into, and the one the driver reconstructs into.
    dpb.max_dec_pic_buffering_minus1[0] = 1;
    dpb.max_num_reorder_pics[0] = 0;
    dpb.max_latency_increase_plus1[0] = 0;

    // SAFETY: the structures are plain data whose zero is the C `= {0}`.
    let mut vps: vstd::StdVideoH265VideoParameterSet = unsafe { std::mem::zeroed() };
    vps.flags.set_vps_temporal_id_nesting_flag(1);
    vps.flags.set_vps_sub_layer_ordering_info_present_flag(1);
    vps.vps_video_parameter_set_id = 0;
    vps.vps_max_sub_layers_minus1 = 0;

    // SAFETY: as above.
    let mut sps: vstd::StdVideoH265SequenceParameterSet = unsafe { std::mem::zeroed() };
    sps.flags.set_sps_temporal_id_nesting_flag(1);
    sps.flags.set_sample_adaptive_offset_enabled_flag(1);
    sps.chroma_format_idc = vstd::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420;
    sps.pic_width_in_luma_samples = coded_width;
    sps.pic_height_in_luma_samples = coded_height;
    sps.sps_video_parameter_set_id = 0;
    sps.sps_max_sub_layers_minus1 = 0;
    sps.sps_seq_parameter_set_id = 0;
    sps.bit_depth_luma_minus8 = 0;
    sps.bit_depth_chroma_minus8 = 0;
    sps.log2_max_pic_order_cnt_lsb_minus4 = 4;
    sps.log2_min_luma_coding_block_size_minus3 = 0; // 8x8
    sps.log2_diff_max_min_luma_coding_block_size = 3; // 64x64 coding tree blocks
    sps.log2_min_luma_transform_block_size_minus2 = 0; // 4x4
    sps.log2_diff_max_min_luma_transform_block_size = 3; // 32x32
    sps.max_transform_hierarchy_depth_inter = 1;
    sps.max_transform_hierarchy_depth_intra = 1;
    sps.num_short_term_ref_pic_sets = 0;
    sps.num_long_term_ref_pics_sps = 0;
    if crop_width > 0 || crop_height > 0 {
        sps.flags.set_conformance_window_flag(1);
        // SubWidthC and SubHeightC are 2 for 4:2:0.
        sps.conf_win_right_offset = crop_width / 2;
        sps.conf_win_bottom_offset = crop_height / 2;
    }

    // SAFETY: as above.
    let mut pps: vstd::StdVideoH265PictureParameterSet = unsafe { std::mem::zeroed() };
    pps.pps_pic_parameter_set_id = 0;
    pps.pps_seq_parameter_set_id = 0;
    pps.sps_video_parameter_set_id = 0;
    pps.num_extra_slice_header_bits = 0;
    pps.num_ref_idx_l0_default_active_minus1 = 0;
    pps.num_ref_idx_l1_default_active_minus1 = 0;

    let mut sets = Box::new(HevcParameterSets {
        ptl,
        dpb,
        vps,
        sps,
        pps,
        vps_nal: Vec::new(),
        sps_nal: Vec::new(),
        pps_nal: Vec::new(),
    });
    // The structures point at the two they share, which the box keeps still.
    let ptl: *const vstd::StdVideoH265ProfileTierLevel = &sets.ptl;
    let dpb: *const vstd::StdVideoH265DecPicBufMgr = &sets.dpb;
    sets.vps.pProfileTierLevel = ptl;
    sets.vps.pDecPicBufMgr = dpb;
    sets.sps.pProfileTierLevel = ptl;
    sets.sps.pDecPicBufMgr = dpb;

    sets.vps_nal = hevc_vps_nal(level_idc);
    sets.sps_nal = hevc_sps_nal(
        coded_width,
        coded_height,
        crop_width,
        crop_height,
        level_idc,
    );
    sets.pps_nal = hevc_pps_nal();
    sets
}

/// The VPS NAL unit (7.3.2.1): one layer, one sub-layer, the profile's tier and level.
fn hevc_vps_nal(level_idc: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(32 << 1, 8); // forbidden_zero 0, nal_unit_type 32, nuh_layer_id 0
    w.put(1, 8); // nuh_layer_id's low bits 0, nuh_temporal_id_plus1 1
    w.put(0, 4); // vps_video_parameter_set_id
    w.put(1, 1); // vps_base_layer_internal_flag
    w.put(1, 1); // vps_base_layer_available_flag
    w.put(0, 6); // vps_max_layers_minus1
    w.put(0, 3); // vps_max_sub_layers_minus1
    w.put(1, 1); // vps_temporal_id_nesting_flag
    w.put(0xFFFF, 16); // vps_reserved_0xffff_16bits
    hevc_profile_tier_level_bits(&mut w, level_idc);
    w.put(1, 1); // vps_sub_layer_ordering_info_present_flag
    w.ue(1); // vps_max_dec_pic_buffering_minus1[0]
    w.ue(0); // vps_max_num_reorder_pics[0]
    w.ue(0); // vps_max_latency_increase_plus1[0]
    w.put(0, 6); // vps_max_layer_id
    w.ue(0); // vps_num_layer_sets_minus1
    w.put(0, 1); // vps_timing_info_present_flag
    w.put(0, 1); // vps_extension_flag
    w.trailing();
    w.finish()
}

/// The SPS NAL unit (7.3.2.2): Main 8-bit 4:2:0, the coded extent cropped to the picture.
fn hevc_sps_nal(
    coded_width: u32,
    coded_height: u32,
    crop_width: u32,
    crop_height: u32,
    level_idc: u32,
) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(33 << 1, 8); // nal_unit_type 33
    w.put(1, 8); // nuh_layer_id 0, nuh_temporal_id_plus1 1
    w.put(0, 4); // sps_video_parameter_set_id
    w.put(0, 3); // sps_max_sub_layers_minus1
    w.put(1, 1); // sps_temporal_id_nesting_flag
    hevc_profile_tier_level_bits(&mut w, level_idc);
    w.ue(0); // sps_seq_parameter_set_id
    w.ue(1); // chroma_format_idc: 4:2:0
    w.ue(coded_width); // pic_width_in_luma_samples
    w.ue(coded_height); // pic_height_in_luma_samples
    let cropped = crop_width > 0 || crop_height > 0;
    w.put(u32::from(cropped), 1); // conformance_window_flag
    if cropped {
        w.ue(0); // conf_win_left_offset
        w.ue(crop_width / 2); // conf_win_right_offset
        w.ue(0); // conf_win_top_offset
        w.ue(crop_height / 2); // conf_win_bottom_offset
    }
    w.ue(0); // bit_depth_luma_minus8
    w.ue(0); // bit_depth_chroma_minus8
    w.ue(4); // log2_max_pic_order_cnt_lsb_minus4
    w.put(1, 1); // sps_sub_layer_ordering_info_present_flag
    w.ue(1); // sps_max_dec_pic_buffering_minus1[0]
    w.ue(0); // sps_max_num_reorder_pics[0]
    w.ue(0); // sps_max_latency_increase_plus1[0]
    w.ue(0); // log2_min_luma_coding_block_size_minus3
    w.ue(3); // log2_diff_max_min_luma_coding_block_size
    w.ue(0); // log2_min_luma_transform_block_size_minus2
    w.ue(3); // log2_diff_max_min_luma_transform_block_size
    w.ue(1); // max_transform_hierarchy_depth_inter
    w.ue(1); // max_transform_hierarchy_depth_intra
    w.put(0, 1); // scaling_list_enabled_flag
    w.put(0, 1); // amp_enabled_flag
    w.put(1, 1); // sample_adaptive_offset_enabled_flag
    w.put(0, 1); // pcm_enabled_flag
    w.ue(0); // num_short_term_ref_pic_sets
    w.put(0, 1); // long_term_ref_pics_present_flag
    w.put(0, 1); // sps_temporal_mvp_enabled_flag
    w.put(0, 1); // strong_intra_smoothing_enabled_flag
    w.put(0, 1); // vui_parameters_present_flag
    w.put(0, 1); // sps_extension_present_flag
    w.trailing();
    w.finish()
}

/// The PPS NAL unit (7.3.2.3): every tool at its default, one slice segment a picture.
fn hevc_pps_nal() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(34 << 1, 8); // nal_unit_type 34
    w.put(1, 8); // nuh_layer_id 0, nuh_temporal_id_plus1 1
    w.ue(0); // pps_pic_parameter_set_id
    w.ue(0); // pps_seq_parameter_set_id
    w.put(0, 1); // dependent_slice_segments_enabled_flag
    w.put(0, 1); // output_flag_present_flag
    w.put(0, 3); // num_extra_slice_header_bits
    w.put(0, 1); // sign_data_hiding_enabled_flag
    w.put(0, 1); // cabac_init_present_flag
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0); // num_ref_idx_l1_default_active_minus1
    w.se(0); // init_qp_minus26
    w.put(0, 1); // constrained_intra_pred_flag
    w.put(0, 1); // transform_skip_enabled_flag
    w.put(0, 1); // cu_qp_delta_enabled_flag
    w.se(0); // pps_cb_qp_offset
    w.se(0); // pps_cr_qp_offset
    w.put(0, 1); // pps_slice_chroma_qp_offsets_present_flag
    w.put(0, 1); // weighted_pred_flag
    w.put(0, 1); // weighted_bipred_flag
    w.put(0, 1); // transquant_bypass_enabled_flag
    w.put(0, 1); // tiles_enabled_flag
    w.put(0, 1); // entropy_coding_sync_enabled_flag
    w.put(0, 1); // pps_loop_filter_across_slices_enabled_flag
    w.put(0, 1); // deblocking_filter_control_present_flag
    w.put(0, 1); // pps_scaling_list_data_present_flag
    w.put(0, 1); // lists_modification_present_flag
    w.ue(0); // log2_parallel_merge_level_minus2
    w.put(0, 1); // slice_segment_header_extension_present_flag
    w.put(0, 1); // pps_extension_present_flag
    w.trailing();
    w.finish()
}

/// `profile_tier_level(profilePresentFlag = 1, maxNumSubLayersMinus1 = 0)`'s bits (7.3.3), Main at
/// `level_idc`.
fn hevc_profile_tier_level_bits(w: &mut BitWriter, level_idc: u32) {
    w.put(0, 2); // general_profile_space
    w.put(0, 1); // general_tier_flag
    w.put(1, 5); // general_profile_idc: Main
    w.put(1 << 30, 32); // general_profile_compatibility_flag[1]
    w.put(1, 1); // general_progressive_source_flag
    w.put(0, 1); // general_interlaced_source_flag
    w.put(1, 1); // general_non_packed_constraint_flag
    w.put(1, 1); // general_frame_only_constraint_flag
    w.put(0, 32); // general_reserved_zero_43bits, high half
    w.put(0, 11); // ... and the rest of the 43 bits
    w.put(0, 1); // general_inbld_flag
    w.put(level_idc, 8); // general_level_idc
}

#[cfg(test)]
mod parameter_sets {
    //! The SPS and PPS this module writes, read back by a reader of this module's own and by
    //! `ffmpeg`'s CBS, against `vkenc_gop.c`'s writers: gate 2 of `docs/implementer-notes.md`
    //! section 8, which is CPU only and so needs no `VkDevice` and no encoder-capable GPU.

    use std::io::Write as _;
    use std::process::{Command, Stdio};

    use super::{BitWriter, StdSps, h264_level_idc, pps_nal, sps_nal, std_h264_level, std_pps};

    /// `vkenc_gop.c`'s `make_sps` at its `W` 1920 and `H` 1088 with `g_hrd` 0: the SPS the C
    /// reference writes, byte for byte (its `bw_put`, `bw_ue` and `make_sps` compiled as they are).
    const REFERENCE_SPS: &str = "67640028ac2b403c011320";

    /// `vkenc_gop.c`'s `make_pps`.
    const REFERENCE_PPS: &str = "68ee3c80";

    /// The bytes as hex, for a message that shows what was written.
    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// A reader over an RBSP's bits (7.2), written here so that the SPS is read back by a reader
    /// the encoder's writer shares nothing with.
    struct Rbsp<'a> {
        bytes: &'a [u8],
        bit: usize,
    }

    impl<'a> Rbsp<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, bit: 0 }
        }

        /// `u(n)`: the next `count` bits, the first of them the most significant.
        fn u(&mut self, count: usize) -> Result<u32, String> {
            let mut value = 0_u32;
            for _ in 0..count {
                let byte = *self
                    .bytes
                    .get(self.bit / 8)
                    .ok_or_else(|| "the unit ends inside a field".to_string())?;
                value = (value << 1) | u32::from((byte >> (7 - self.bit % 8)) & 1);
                self.bit += 1;
            }
            Ok(value)
        }

        /// `f(1)`: one bit as a flag.
        fn flag(&mut self) -> Result<bool, String> {
            Ok(self.u(1)? != 0)
        }

        /// `ue(v)`: the unsigned Exp-Golomb code.
        fn ue(&mut self) -> Result<u32, String> {
            let mut zeros = 0_u32;
            while self.u(1)? == 0 {
                zeros += 1;
                if zeros > 31 {
                    return Err("an Exp-Golomb code longer than 32 bits".to_string());
                }
            }
            if zeros == 0 {
                return Ok(0);
            }
            let rest = self.u(zeros as usize)?;
            Ok((1_u32 << zeros) - 1 + rest)
        }

        /// `se(v)`: the signed Exp-Golomb code, as `se` writes it (`ue` of 2v or 2v-1).
        fn se(&mut self) -> Result<i32, String> {
            let code = self.ue()?;
            let magnitude = i32::try_from(code / 2).map_err(|_| "se(v) past i32".to_string())?;
            Ok(if code % 2 == 0 {
                -magnitude
            } else {
                magnitude + 1
            })
        }

        /// `rbsp_trailing_bits()` (7.3.2.11) to the end of the unit: the stop bit, zeros to the
        /// byte, and nothing after.
        fn trailing(&mut self) -> Result<(), String> {
            if self.u(1)? != 1 {
                return Err("no rbsp_stop_one_bit where the RBSP ends".to_string());
            }
            while self.bit % 8 != 0 {
                if self.u(1)? != 0 {
                    return Err("a rbsp_alignment_zero_bit is set".to_string());
                }
            }
            if self.bit != self.bytes.len() * 8 {
                return Err(format!(
                    "{} bytes follow rbsp_trailing_bits()",
                    self.bytes.len() - self.bit / 8
                ));
            }
            Ok(())
        }
    }

    /// The RBSP of a NAL unit (7.4.1): its emulation prevention bytes removed, and every `0x03`
    /// that follows two zero bytes checked to be one.
    fn rbsp(nal: &[u8]) -> Result<Vec<u8>, String> {
        let mut out: Vec<u8> = Vec::with_capacity(nal.len());
        for (index, &byte) in nal.iter().enumerate() {
            let after_two_zeros =
                out.len() >= 2 && out[out.len() - 2] == 0 && out[out.len() - 1] == 0;
            if after_two_zeros && byte == 3 {
                let next = *nal
                    .get(index + 1)
                    .ok_or_else(|| "an emulation prevention byte ends the unit".to_string())?;
                if next > 3 {
                    return Err(format!("0x000003{next:02x} is no emulation prevention"));
                }
                continue;
            }
            if after_two_zeros && byte <= 2 {
                return Err(format!("unescaped 0x0000{byte:02x}"));
            }
            out.push(byte);
        }
        Ok(out)
    }

    /// `rbsp`'s bytes with the emulation prevention bytes (7.4.1.1) put back, written here
    /// independently of the encoder's writer.
    fn escape(rbsp: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(rbsp.len() + 4);
        for (index, &byte) in rbsp.iter().enumerate() {
            let after_two_zeros = index >= 2 && rbsp[index - 2] == 0 && rbsp[index - 1] == 0;
            if after_two_zeros && byte <= 3 {
                out.push(3);
            }
            out.push(byte);
        }
        out
    }

    /// What a written SPS says, field by field, as [`Rbsp`] reads it.
    #[derive(Debug, PartialEq, Eq)]
    struct Sps {
        nal_header: u8,
        profile_idc: u8,
        constraint_flags: u8,
        level_idc: u8,
        seq_parameter_set_id: u32,
        chroma_format_idc: u32,
        bit_depth_luma_minus8: u32,
        bit_depth_chroma_minus8: u32,
        qpprime_y_zero_transform_bypass_flag: bool,
        seq_scaling_matrix_present_flag: bool,
        log2_max_frame_num_minus4: u32,
        pic_order_cnt_type: u32,
        max_num_ref_frames: u32,
        gaps_in_frame_num_value_allowed_flag: bool,
        pic_width_in_mbs_minus1: u32,
        pic_height_in_map_units_minus1: u32,
        frame_mbs_only_flag: bool,
        direct_8x8_inference_flag: bool,
        frame_cropping_flag: bool,
        frame_crop_left_offset: u32,
        frame_crop_right_offset: u32,
        frame_crop_top_offset: u32,
        frame_crop_bottom_offset: u32,
        vui_parameters_present_flag: bool,
    }

    /// The values `vkenc_gop.c`'s `make_sps` writes at 1920 by 1088, cropped to nothing.
    fn c_reference_sps() -> Sps {
        Sps {
            nal_header: 0x67, // forbidden_zero 0, nal_ref_idc 3, nal_unit_type 7
            profile_idc: 100, // High
            constraint_flags: 0,
            level_idc: 40, // 4.0
            seq_parameter_set_id: 0,
            chroma_format_idc: 1, // 4:2:0
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            log2_max_frame_num_minus4: 4, // frame_num counts to 255: MaxFrameNum 256
            pic_order_cnt_type: 2,
            max_num_ref_frames: 1,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs_minus1: 1920 / 16 - 1,
            pic_height_in_map_units_minus1: 1088 / 16 - 1,
            frame_mbs_only_flag: true,
            direct_8x8_inference_flag: true,
            frame_cropping_flag: false,
            frame_crop_left_offset: 0,
            frame_crop_right_offset: 0,
            frame_crop_top_offset: 0,
            frame_crop_bottom_offset: 0,
            vui_parameters_present_flag: false, // no VUI, so no HRD and no timing either
        }
    }

    /// What a written PPS says, field by field.
    #[derive(Debug, PartialEq, Eq)]
    struct Pps {
        nal_header: u8,
        pic_parameter_set_id: u32,
        seq_parameter_set_id: u32,
        entropy_coding_mode_flag: bool,
        bottom_field_pic_order_in_frame_present_flag: bool,
        num_slice_groups_minus1: u32,
        num_ref_idx_l0_default_active_minus1: u32,
        num_ref_idx_l1_default_active_minus1: u32,
        weighted_pred_flag: bool,
        weighted_bipred_idc: u32,
        pic_init_qp_minus26: i32,
        pic_init_qs_minus26: i32,
        chroma_qp_index_offset: i32,
        deblocking_filter_control_present_flag: bool,
        constrained_intra_pred_flag: bool,
        redundant_pic_cnt_present_flag: bool,
    }

    /// The values `vkenc_gop.c`'s `make_pps` writes: CABAC, one slice group, deblocking's control.
    fn c_reference_pps() -> Pps {
        Pps {
            nal_header: 0x68, // forbidden_zero 0, nal_ref_idc 3, nal_unit_type 8
            pic_parameter_set_id: 0,
            seq_parameter_set_id: 0,
            entropy_coding_mode_flag: true, // CABAC
            bottom_field_pic_order_in_frame_present_flag: false,
            num_slice_groups_minus1: 0,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_pred_flag: false,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            deblocking_filter_control_present_flag: true,
            constrained_intra_pred_flag: false,
            redundant_pic_cnt_present_flag: false,
        }
    }

    /// The SPS a NAL unit writes, as [`Rbsp`] reads it, its trailing bits checked by the read.
    fn read_sps(nal: &[u8]) -> Result<Sps, String> {
        let bytes = rbsp(nal)?;
        let mut r = Rbsp::new(&bytes);
        let sps = Sps {
            nal_header: r.u(8)? as u8,
            profile_idc: r.u(8)? as u8,
            constraint_flags: r.u(8)? as u8,
            level_idc: r.u(8)? as u8,
            seq_parameter_set_id: r.ue()?,
            chroma_format_idc: r.ue()?,
            bit_depth_luma_minus8: r.ue()?,
            bit_depth_chroma_minus8: r.ue()?,
            qpprime_y_zero_transform_bypass_flag: r.flag()?,
            seq_scaling_matrix_present_flag: r.flag()?,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            max_num_ref_frames: 0,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs_minus1: 0,
            pic_height_in_map_units_minus1: 0,
            frame_mbs_only_flag: false,
            direct_8x8_inference_flag: false,
            frame_cropping_flag: false,
            frame_crop_left_offset: 0,
            frame_crop_right_offset: 0,
            frame_crop_top_offset: 0,
            frame_crop_bottom_offset: 0,
            vui_parameters_present_flag: false,
        };
        if sps.seq_scaling_matrix_present_flag {
            return Err("the written SPS has scaling lists".to_string());
        }
        let sps = Sps {
            log2_max_frame_num_minus4: r.ue()?,
            pic_order_cnt_type: r.ue()?,
            ..sps
        };
        match sps.pic_order_cnt_type {
            // Only type 2 writes no further field: a change to 0 or 1 is read as no SPS here.
            0 | 1 => {
                return Err(format!(
                    "pic_order_cnt_type {} carries fields this reader does not follow",
                    sps.pic_order_cnt_type
                ));
            }
            _ => {}
        }
        let sps = Sps {
            max_num_ref_frames: r.ue()?,
            gaps_in_frame_num_value_allowed_flag: r.flag()?,
            pic_width_in_mbs_minus1: r.ue()?,
            pic_height_in_map_units_minus1: r.ue()?,
            frame_mbs_only_flag: r.flag()?,
            direct_8x8_inference_flag: r.flag()?,
            frame_cropping_flag: r.flag()?,
            ..sps
        };
        if !sps.frame_mbs_only_flag {
            // mb_adaptive_frame_field_flag follows a frame_mbs_only_flag of 0.
            return Err("the written SPS lets pictures be fields".to_string());
        }
        let sps = if sps.frame_cropping_flag {
            Sps {
                frame_crop_left_offset: r.ue()?,
                frame_crop_right_offset: r.ue()?,
                frame_crop_top_offset: r.ue()?,
                frame_crop_bottom_offset: r.ue()?,
                ..sps
            }
        } else {
            sps
        };
        let sps = Sps {
            vui_parameters_present_flag: r.flag()?,
            ..sps
        };
        if sps.vui_parameters_present_flag {
            return Err("the written SPS has a VUI".to_string());
        }
        r.trailing()?;
        Ok(sps)
    }

    /// The PPS a NAL unit writes, as [`Rbsp`] reads it, its trailing bits checked by the read.
    fn read_pps(nal: &[u8]) -> Result<Pps, String> {
        let bytes = rbsp(nal)?;
        let mut r = Rbsp::new(&bytes);
        let pps = Pps {
            nal_header: r.u(8)? as u8,
            pic_parameter_set_id: r.ue()?,
            seq_parameter_set_id: r.ue()?,
            entropy_coding_mode_flag: r.flag()?,
            bottom_field_pic_order_in_frame_present_flag: r.flag()?,
            num_slice_groups_minus1: r.ue()?,
            num_ref_idx_l0_default_active_minus1: r.ue()?,
            num_ref_idx_l1_default_active_minus1: r.ue()?,
            weighted_pred_flag: r.flag()?,
            weighted_bipred_idc: r.u(2)?,
            pic_init_qp_minus26: r.se()?,
            pic_init_qs_minus26: r.se()?,
            chroma_qp_index_offset: r.se()?,
            deblocking_filter_control_present_flag: r.flag()?,
            constrained_intra_pred_flag: r.flag()?,
            redundant_pic_cnt_present_flag: r.flag()?,
        };
        r.trailing()?;
        Ok(pps)
    }

    /// The NALs a session at the `coded` extent for a `visible` picture writes: `sps_nal` takes
    /// the extent it codes and the padding either side of the picture.
    fn written(coded: (u32, u32), visible: (u32, u32)) -> (Vec<u8>, Vec<u8>) {
        (
            sps_nal(
                coded.0,
                coded.1,
                coded.0 - visible.0,
                coded.1 - visible.1,
                40,
            ),
            pps_nal(),
        )
    }

    #[test]
    fn sps_is_the_c_references_sps() -> Result<(), String> {
        let (sps, _) = written((1920, 1088), (1920, 1088));
        assert_eq!(hex(&sps), REFERENCE_SPS, "the SPS's bytes");
        let read = read_sps(&sps)?;
        assert_eq!(read, c_reference_sps(), "the SPS's fields");
        // The emulation prevention the writer adds is exactly what the standard asks, and at
        // this size there is none to add.
        assert_eq!(escape(&rbsp(&sps)?), sps, "the SPS's emulation prevention");
        // The picture info's `frame_num` is `state.pictures % 256`: the field's width here.
        assert_eq!(
            1_u32 << (read.log2_max_frame_num_minus4 + 4),
            256,
            "MaxFrameNum"
        );
        Ok(())
    }

    #[test]
    fn sps_of_a_1080_picture_crops_only_what_it_pads() -> Result<(), String> {
        let (sps, _) = written((1920, 1088), (1920, 1080));
        let mut expected = c_reference_sps();
        // CropUnitX and CropUnitY are 2 for 4:2:0 frames, so 1088 - 1080 becomes 4.
        expected.frame_cropping_flag = true;
        expected.frame_crop_bottom_offset = 4;
        assert_eq!(read_sps(&sps)?, expected, "the SPS's fields");
        assert_eq!(escape(&rbsp(&sps)?), sps, "the SPS's emulation prevention");
        Ok(())
    }

    #[test]
    fn pps_is_the_c_references_pps() -> Result<(), String> {
        let (_, pps) = written((1920, 1088), (1920, 1080));
        assert_eq!(hex(&pps), REFERENCE_PPS, "the PPS's bytes");
        assert_eq!(read_pps(&pps)?, c_reference_pps(), "the PPS's fields");
        assert_eq!(escape(&rbsp(&pps)?), pps, "the PPS's emulation prevention");
        Ok(())
    }

    #[test]
    fn the_std_sps_says_what_the_rbsp_says() -> Result<(), String> {
        let level = std_h264_level(40);
        assert_eq!(h264_level_idc(level), 40, "level_idc 4.0's enumeration");
        let std_sps = StdSps::new(1920, 1088, 0, 8, level);
        let sps = read_sps(&sps_nal(1920, 1088, 0, 8, 40))?;
        assert_eq!(u32::from(sps.profile_idc), std_sps.0.profile_idc as u32);
        assert_eq!(
            h264_level_idc(std_sps.0.level_idc),
            u32::from(sps.level_idc)
        );
        assert_eq!(
            u32::from(sps.chroma_format_idc as u8),
            std_sps.0.chroma_format_idc as u32
        );
        assert_eq!(
            u32::from(sps.seq_parameter_set_id as u8),
            u32::from(std_sps.0.seq_parameter_set_id)
        );
        assert_eq!(
            u32::from(sps.log2_max_frame_num_minus4 as u8),
            u32::from(std_sps.0.log2_max_frame_num_minus4)
        );
        assert_eq!(
            u32::from(sps.pic_order_cnt_type as u8),
            std_sps.0.pic_order_cnt_type as u32
        );
        assert_eq!(
            u32::from(sps.max_num_ref_frames as u8),
            u32::from(std_sps.0.max_num_ref_frames)
        );
        assert_eq!(
            sps.pic_width_in_mbs_minus1,
            std_sps.0.pic_width_in_mbs_minus1
        );
        assert_eq!(
            sps.pic_height_in_map_units_minus1,
            std_sps.0.pic_height_in_map_units_minus1
        );
        assert_eq!(std_sps.0.flags.frame_mbs_only_flag(), 1);
        assert_eq!(std_sps.0.flags.direct_8x8_inference_flag(), 1);
        assert_eq!(std_sps.0.flags.frame_cropping_flag(), 1);
        assert_eq!(
            std_sps.0.frame_crop_right_offset,
            sps.frame_crop_right_offset
        );
        assert_eq!(
            std_sps.0.frame_crop_bottom_offset,
            sps.frame_crop_bottom_offset
        );
        // The RBSP has no VUI, and the std SPS points at none either.
        assert!(std_sps.0.pSequenceParameterSetVui.is_null());
        assert!(std_sps.0.pScalingLists.is_null());

        let std_pps = std_pps();
        let pps = read_pps(&pps_nal())?;
        assert_eq!(std_pps.flags.entropy_coding_mode_flag(), 1);
        assert_eq!(std_pps.flags.deblocking_filter_control_present_flag(), 1);
        assert!(pps.entropy_coding_mode_flag);
        assert!(pps.deblocking_filter_control_present_flag);
        assert_eq!(
            u32::from(pps.pic_parameter_set_id as u8),
            u32::from(std_pps.pic_parameter_set_id)
        );
        assert_eq!(
            u32::from(pps.seq_parameter_set_id as u8),
            u32::from(std_pps.seq_parameter_set_id)
        );
        Ok(())
    }

    #[test]
    fn rbsp_trailing_bits_are_checked() -> Result<(), String> {
        let (sps, _) = written((1920, 1088), (1920, 1080));
        assert!(read_sps(&sps).is_ok(), "the written SPS reads");
        // A byte after the trailing bits is not the SPS's.
        let mut extra = sps.clone();
        extra.push(0x80);
        let error = read_sps(&extra).err().ok_or("a byte past the SPS's end")?;
        assert!(
            error.contains("follow rbsp_trailing_bits"),
            "unexpected error {error:?}"
        );
        // Nor is a stop bit cleared: the reader then finds no `rbsp_stop_one_bit`. The stop bit is
        // the last bit set in the unit.
        let mut unterminated = sps.clone();
        let last = unterminated
            .iter()
            .rposition(|&byte| byte != 0)
            .ok_or("an SPS of zeros")?;
        unterminated[last] &= !(1 << unterminated[last].trailing_zeros());
        let error = read_sps(&unterminated)
            .err()
            .ok_or("a stop bit that is not one")?;
        assert!(
            error.contains("no rbsp_stop_one_bit"),
            "unexpected error {error:?}"
        );
        Ok(())
    }

    /// An IDR slice's header alone: enough that `ffmpeg`'s demuxer builds an access unit and
    /// applies the SPS and PPS to it. Its slice data is the test's own, not an encoder's.
    fn idr_slice_nal() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(0x65, 8); // nal_ref_idc 3, nal_unit_type 5: an IDR picture
        w.ue(0); // first_mb_in_slice
        w.ue(7); // slice_type: I, all slices of the picture
        w.ue(0); // pic_parameter_set_id
        w.put(0, 8); // frame_num: log2_max_frame_num_minus4 + 4 bits
        w.ue(0); // idr_pic_id
        w.put(0, 1); // no_output_of_prior_pics_flag
        w.put(0, 1); // long_term_reference_flag
        w.se(0); // slice_qp_delta
        w.ue(0); // disable_deblocking_filter_idc
        w.se(0); // slice_alpha_c0_offset_div2
        w.se(0); // slice_beta_offset_div2
        w.put(1, 1); // cabac_alignment_one_bit
        while w.bits % 8 != 0 {
            w.put(0, 1);
        }
        let mut nal = w.finish();
        nal.extend_from_slice(&[0xff; 8]); // slice data this test does not code
        nal
    }

    /// The trace `ffmpeg`'s CBS (`trace_headers`) and its demuxer write of `stream`, or `None`
    /// where this host has no `ffmpeg`.
    fn ffmpeg_trace(stream: &[u8]) -> Result<Option<String>, String> {
        let mut child = match Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-f",
                "h264",
                "-i",
                "pipe:0",
                "-c",
                "copy",
                "-bsf:v",
                "trace_headers",
                "-f",
                "null",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(child) => child,
            Err(error) => {
                eprintln!("no ffmpeg on this host ({error}): the CBS half is skipped");
                return Ok(None);
            }
        };
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "ffmpeg's stdin is not a pipe".to_string())?;
        stdin
            .write_all(stream)
            .map_err(|error| format!("writing the stream to ffmpeg: {error}"))?;
        drop(stdin);
        let output = child
            .wait_with_output()
            .map_err(|error| format!("waiting for ffmpeg: {error}"))?;
        let log = String::from_utf8_lossy(&output.stderr).into_owned();
        if !output.status.success() {
            return Err(format!("ffmpeg answered {}: {log}", output.status));
        }
        Ok(Some(log))
    }

    /// The `field = value` rows of the trace's `section`, in order: the CBS reads each parameter
    /// set a field at a time, and the trace prints them with their bit positions.
    fn traced_fields<'a>(log: &'a str, section: &str) -> Vec<(&'a str, i64)> {
        let mut fields = Vec::new();
        let mut inside = false;
        for line in log.lines() {
            let Some((_, rest)) = line.split_once("] ") else {
                continue;
            };
            let rest = rest.trim();
            if rest == section {
                inside = true;
                continue;
            }
            if !inside {
                continue;
            }
            let Some((left, right)) = rest.rsplit_once(" = ") else {
                break;
            };
            let mut words = left.split_whitespace();
            let (Some(_bit), Some(name)) = (words.next(), words.next()) else {
                break;
            };
            let Ok(value) = right.trim().parse::<i64>() else {
                break;
            };
            fields.push((name, value));
        }
        fields
    }

    /// The one value `fields` holds for `name`.
    fn traced(fields: &[(&str, i64)], name: &str) -> Result<i64, String> {
        fields
            .iter()
            .find(|(field, _)| *field == name)
            .map(|(_, value)| *value)
            .ok_or_else(|| format!("ffmpeg's trace has no {name}"))
    }

    #[test]
    fn ffmpeg_reads_the_written_sps_and_pps() -> Result<(), String> {
        for (coded, visible) in [
            ((1920_u32, 1088_u32), (1920_u32, 1088_u32)),
            ((1920, 1088), (1920, 1080)),
        ] {
            let (sps, pps) = written(coded, visible);
            let slice = idr_slice_nal();
            let mut stream = Vec::new();
            for nal in [&sps, &pps, &slice] {
                stream.extend_from_slice(&[0, 0, 0, 1]);
                stream.extend_from_slice(nal);
            }
            let Some(log) = ffmpeg_trace(&stream)? else {
                return Ok(());
            };
            let fields = traced_fields(&log, "Sequence Parameter Set");
            assert_eq!(traced(&fields, "nal_unit_type")?, 7);
            assert_eq!(traced(&fields, "profile_idc")?, 100, "High");
            assert_eq!(traced(&fields, "level_idc")?, 40, "4.0");
            assert_eq!(traced(&fields, "seq_parameter_set_id")?, 0);
            assert_eq!(traced(&fields, "chroma_format_idc")?, 1, "4:2:0");
            assert_eq!(traced(&fields, "bit_depth_luma_minus8")?, 0);
            assert_eq!(traced(&fields, "bit_depth_chroma_minus8")?, 0);
            assert_eq!(traced(&fields, "qpprime_y_zero_transform_bypass_flag")?, 0);
            assert_eq!(traced(&fields, "seq_scaling_matrix_present_flag")?, 0);
            assert_eq!(traced(&fields, "log2_max_frame_num_minus4")?, 4);
            assert_eq!(traced(&fields, "pic_order_cnt_type")?, 2);
            assert_eq!(traced(&fields, "max_num_ref_frames")?, 1);
            assert_eq!(traced(&fields, "gaps_in_frame_num_allowed_flag")?, 0);
            assert_eq!(traced(&fields, "pic_width_in_mbs_minus1")?, 1920 / 16 - 1);
            assert_eq!(
                traced(&fields, "pic_height_in_map_units_minus1")?,
                1088 / 16 - 1
            );
            assert_eq!(traced(&fields, "frame_mbs_only_flag")?, 1);
            assert_eq!(traced(&fields, "direct_8x8_inference_flag")?, 1);
            let padded = i64::from(u8::from(coded.1 != visible.1));
            assert_eq!(traced(&fields, "frame_cropping_flag")?, padded);
            if padded == 1 {
                assert_eq!(traced(&fields, "frame_crop_left_offset")?, 0);
                assert_eq!(traced(&fields, "frame_crop_right_offset")?, 0);
                assert_eq!(traced(&fields, "frame_crop_top_offset")?, 0);
                assert_eq!(
                    traced(&fields, "frame_crop_bottom_offset")?,
                    i64::from((coded.1 - visible.1) / 2),
                    "CropUnitY 2"
                );
            }
            // No VUI, so no HRD, no timing and no bitstream restriction.
            assert_eq!(traced(&fields, "vui_parameters_present_flag")?, 0);
            // `rbsp_trailing_bits()`: the stop bit, then zeros to the byte and nothing more.
            let stop = fields
                .iter()
                .position(|(field, _)| *field == "rbsp_stop_one_bit")
                .ok_or_else(|| "ffmpeg's trace has no rbsp_stop_one_bit".to_string())?;
            assert_eq!(fields[stop].1, 1);
            for (field, value) in &fields[stop + 1..] {
                assert_eq!((*field, *value), ("rbsp_alignment_zero_bit", 0));
            }
            assert_eq!(
                fields.last().map(|(_, value)| *value),
                Some(0),
                "the SPS ends in an alignment zero bit"
            );

            let pps_fields = traced_fields(&log, "Picture Parameter Set");
            assert_eq!(traced(&pps_fields, "nal_unit_type")?, 8);
            assert_eq!(traced(&pps_fields, "pic_parameter_set_id")?, 0);
            assert_eq!(traced(&pps_fields, "seq_parameter_set_id")?, 0);
            assert_eq!(traced(&pps_fields, "entropy_coding_mode_flag")?, 1, "CABAC");
            assert_eq!(
                traced(&pps_fields, "bottom_field_pic_order_in_frame_present_flag")?,
                0
            );
            assert_eq!(traced(&pps_fields, "num_slice_groups_minus1")?, 0);
            assert_eq!(traced(&pps_fields, "weighted_pred_flag")?, 0);
            assert_eq!(
                traced(&pps_fields, "deblocking_filter_control_present_flag")?,
                1
            );
            assert_eq!(traced(&pps_fields, "constrained_intra_pred_flag")?, 0);
            assert_eq!(traced(&pps_fields, "redundant_pic_cnt_present_flag")?, 0);

            // The demuxer's own report, which is the SPS applied to a picture: its size and its
            // profile as a decoder reads them.
            assert!(
                log.contains("Video: h264 (High)"),
                "ffmpeg reads no High profile stream: {log}"
            );
            let size = format!("{}x{}", visible.0, visible.1);
            assert!(
                log.contains(&size),
                "ffmpeg reports no {size} picture: {log}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod hevc_parameter_sets {
    use super::{hevc_level_for, hevc_level_idc_value, hevc_slice_addresses};

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// The units of a 1920 by 1088 picture at level 5.0 must be the ones measured off the working
    /// C reference (`experiments/vkenc_h265.c`, run on the Radeon 780M): a decoder reads these and
    /// the picture decodes, so a byte that moves here is a stream that may not.
    #[test]
    fn writes_the_measured_units() {
        let sets = super::hevc_parameter_sets(1920, 1088, 0, 0, 50);
        assert_eq!(
            hex(&sets.vps_nal),
            "40010c01ffff014000000300b00000030000030096ac09"
        );
        assert_eq!(
            hex(&sets.sps_nal),
            "420101014000000300b00000030000030096a003c080110596b92448a080"
        );
        assert_eq!(hex(&sets.pps_nal), "4401c0718012");
    }

    /// A picture whose height is not a multiple of the coding tree block is cropped by the SPS's
    /// conformance window: 1080 from 1088 is four chroma rows on each side? No: eight luma rows at
    /// the bottom, which is four chroma rows.
    #[test]
    fn crops_a_picture_that_is_not_whole_blocks() {
        let cropped = super::hevc_parameter_sets(1920, 1088, 0, 8, 50);
        let whole = super::hevc_parameter_sets(1920, 1088, 0, 0, 50);
        assert_eq!(cropped.sps.pic_height_in_luma_samples, 1088);
        assert_eq!(cropped.sps.conf_win_bottom_offset, 4);
        assert_eq!(whole.sps.flags.conformance_window_flag(), 0);
        assert_eq!(whole.sps.conf_win_bottom_offset, 0);
        // The window costs the SPS its crop syntax: eight more bits than the uncropped one.
        assert!(cropped.sps_nal.len() > whole.sps_nal.len());
    }

    /// The level a picture is coded at is the smallest the level table holds it in.
    #[test]
    fn picks_the_level_the_picture_fits() {
        assert_eq!(hevc_level_for(1920, 1088), 50);
        assert_eq!(hevc_level_for(1280, 720), 50);
        assert_eq!(hevc_level_for(3840, 2160), 50);
        assert_eq!(hevc_level_for(5120, 2880), 52);
        assert_eq!(hevc_level_for(8192, 4352), 62);
        assert_eq!(hevc_level_idc_value(41), 123);
        assert_eq!(hevc_level_idc_value(50), 150);
    }

    /// Every coding tree block is in one slice segment and the segments are in order: a picture
    /// whose entries skip a block would have that block concealed by the decoder.
    #[test]
    fn the_slice_grid_covers_the_picture() {
        for (width, height, bound) in [
            (1920, 1088, 8),
            (64, 64, 8),
            (1920, 1088, 1),
            (3840, 2160, 8),
        ] {
            let addresses = hevc_slice_addresses(width, height, bound);
            let ctbs = (width.div_ceil(64) * height.div_ceil(64)) as usize;
            assert!(addresses.len() <= ctbs);
            assert_eq!(addresses[0], 0);
            assert!(addresses.windows(2).all(|pair| pair[1] > pair[0]));
            assert!(*addresses.last().unwrap() < ctbs as u32);
            // The last segment's own extent reaches the end: per * (n - 1) < ctbs <= per * n.
            let per = if addresses.len() > 1 {
                addresses[1]
            } else {
                ctbs as u32
            };
            assert!((per as usize) * (addresses.len() - 1) < ctbs);
        }
        assert_eq!(
            hevc_slice_addresses(1920, 1088, 8),
            vec![0, 64, 128, 192, 256, 320, 384, 448]
        );
        assert_eq!(hevc_slice_addresses(64, 64, 8), vec![0]);
    }
}

#[cfg(test)]
mod gpu {
    use ash::vk;

    use crate::video_encode::{CODEC_HEVC, Encoder, PlaneSource, Source, probe};

    /// The arm's HEVC pictures, coded on a device that has an HEVC encoder and read back by a
    /// decoder: a GPU test, run with `cargo test -- --ignored` on such a host. It writes the access
    /// unit to `RVG_HEVC_OUT` (or `hevc-au.h265`), which `ffmpeg -i` decodes to the ramp it coded:
    /// the ramp the C reference (`experiments/vkenc_h265.c`) feeds, so the two are comparable
    /// pixel for pixel.
    #[test]
    #[ignore = "needs a GPU whose driver encodes HEVC"]
    fn encodes_a_picture_a_decoder_reads() {
        // SAFETY: the loader is loaded and an instance made with no layers and no extensions.
        let entry = unsafe { ash::Entry::load() }.expect("a Vulkan loader");
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let create = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: as above.
        let instance = unsafe { entry.create_instance(&create, None) }.expect("an instance");
        // SAFETY: the device is one of the instance's, read only.
        let (physical, probed) = (unsafe { instance.enumerate_physical_devices() }
            .expect("devices"))
        .into_iter()
        .find_map(|physical| {
            probe(&instance, physical)
                .ok()
                .map(|probed| (physical, probed))
        })
        .expect("a device with a Vulkan Video encoder");
        assert!(
            (probed.codecs.iter()).any(|codec| codec.codec == CODEC_HEVC),
            "the driver lists no HEVC encoder"
        );
        let encoder = Encoder::open(&instance, physical, &probed).expect("a device");
        let (width, height) = (1920_u32, 1080_u32);
        let session = encoder
            .session(CODEC_HEVC, width, height)
            .expect("a session");
        let (coded_width, coded_height) = session.extent();

        // The ramp the C reference feeds, and a neutral chroma.
        let mut luma = vec![0_u8; (coded_width * coded_height) as usize];
        for y in 0..coded_height {
            for x in 0..coded_width {
                let value = if x < 64 {
                    235
                } else {
                    ((u64::from(x) * 120 / u64::from(width)) + u64::from(y / 24)) as u8
                };
                luma[(y * coded_width + x) as usize] = value;
            }
        }
        let chroma = vec![128_u8; (coded_width * coded_height / 2) as usize];

        let encoded = encoder
            .encode(
                &session,
                &Source {
                    luma: PlaneSource {
                        bytes: &luma,
                        bytes_per_row: coded_width as usize,
                        row_bytes: width as usize,
                        rows: height as usize,
                    },
                    chroma: PlaneSource {
                        bytes: &chroma,
                        bytes_per_row: coded_width as usize,
                        row_bytes: width as usize,
                        rows: (height / 2) as usize,
                    },
                    width,
                    height,
                    keyframe: true,
                    gop: 1,
                    bitrate: 0,
                    frame_rate: (60, 1),
                    qp: 27,
                    level_idc: 0,
                },
            )
            .expect("an encode");
        assert!(encoded.keyframe, "the first picture is an IDR");
        // The parameter sets ride the keyframe: the VPS's NAL unit comes first, then the SPS and
        // PPS (`hevc_parameter_sets`).
        assert!(
            encoded.bytes.starts_with(&[0, 0, 0, 1, 0x40]),
            "the access unit opens with the VPS: {:02x?}",
            &encoded.bytes[..encoded.bytes.len().min(8)]
        );
        let out = std::env::var("RVG_HEVC_OUT").unwrap_or_else(|_| "hevc-au.h265".to_owned());
        std::fs::write(&out, &encoded.bytes).expect("a write");
        println!(
            "wrote {out}: {} bytes of {width}x{height}",
            encoded.bytes.len()
        );
    }
}
