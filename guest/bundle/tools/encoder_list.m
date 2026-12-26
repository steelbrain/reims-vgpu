// encoder_list: the video encoders VideoToolbox lists, one a line, and whether a session that asks
// for no GPU of its own always gets our hardware HEVC encoder.
//
// macOS's HEVC encoder looks for the device's only in a session that names no GPU. An entry of that
// encoder that names a GPU beside the one that names none is taken in some boots and not in others,
// as VideoToolbox lists its GPUs in the order of their registry IDs, which each boot gives anew. So
// one boot tells what seven would: the list of a guest with hardware HEVC encode has one hardware
// HEVC encoder and it names no GPU, and a session that requires the hardware is made and codes a
// frame.
//   encoder_list [-n]
//     -n    the host encodes no HEVC: the list must have no hardware HEVC encoder.
// The exit status is 0 where the list is as said, else 1 with a line that starts FAIL.
// Build: make encoder-list (build/encoder_list-x86_64, an x86-64 guest's).
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <stdio.h>
#include <string.h>

static int fail(const char *why)
{
	printf("encoder_list: FAIL: %s\n", why);
	return 1;
}

// The status a session of 1080p HEVC that requires the hardware ends its one frame with, or its make.
static OSStatus encodesOne(void)
{
	NSDictionary *spec = @{
		(id)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder : @YES
	};
	VTCompressionSessionRef session = NULL;
	OSStatus status = VTCompressionSessionCreate(NULL, 1920, 1080, kCMVideoCodecType_HEVC,
	                                             (__bridge CFDictionaryRef)spec, NULL, NULL, NULL, NULL,
	                                             &session);
	if (status != noErr)
		return status;
	CVPixelBufferRef frame = NULL;
	NSDictionary *made = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
	status = CVPixelBufferCreate(NULL, 1920, 1080, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
	                             (__bridge CFDictionaryRef)made, &frame);
	if (status == noErr) {
		__block OSStatus coded = -1;
		status = VTCompressionSessionEncodeFrameWithOutputHandler(
		    session, frame, CMTimeMake(0, 60), kCMTimeInvalid, NULL, NULL,
		    ^(OSStatus s, VTEncodeInfoFlags flags, CMSampleBufferRef sample) {
			    (void)flags;
			    coded = s != noErr ? s : sample != NULL ? noErr : -1;
		    });
		if (status == noErr)
			status = VTCompressionSessionCompleteFrames(session, kCMTimeInvalid);
		if (status == noErr)
			status = coded;
		CVPixelBufferRelease(frame);
	}
	VTCompressionSessionInvalidate(session);
	CFRelease(session);
	return status;
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		const bool none = argc == 2 && strcmp(argv[1], "-n") == 0;
		CFArrayRef copied = NULL;
		const OSStatus listed = VTCopyVideoEncoderList(NULL, &copied);
		if (listed != noErr || copied == NULL)
			return fail("VideoToolbox lists no encoder");
		NSArray<NSDictionary *> *list = CFBridgingRelease(copied);
		int hardware = 0, ofGpu = 0;
		for (NSDictionary *e in list) {
			const uint32_t codec = [e[(id)kVTVideoEncoderList_CodecType] unsignedIntValue];
			const bool hard = [e[(id)kVTVideoEncoderList_IsHardwareAccelerated] boolValue];
			NSNumber *gpu = e[(id)kVTVideoEncoderList_GPURegistryID];
			printf("encoder_list: %c%c%c%c %s %s, GPU %s\n", (char)(codec >> 24), (char)(codec >> 16),
			       (char)(codec >> 8), (char)codec, [e[(id)kVTVideoEncoderList_EncoderID] UTF8String],
			       hard ? "hardware" : "software", gpu != nil ? gpu.stringValue.UTF8String : "not named");
			if (codec == kCMVideoCodecType_HEVC && hard) {
				hardware++;
				ofGpu += gpu != nil;
			}
		}
		if (none)
			return hardware != 0 ? fail("a hardware HEVC encoder is listed") : 0;
		if (hardware == 0)
			return fail("no hardware HEVC encoder is listed");
		if (ofGpu != 0)
			return fail("a hardware HEVC encoder names a GPU: some boots would encode in software");
		const OSStatus coded = encodesOne();
		if (coded != noErr) {
			printf("encoder_list: FAIL: a session that requires the hardware ended with %d\n", (int)coded);
			return 1;
		}
		printf("encoder_list: OK\n");
		return 0;
	}
}
