/*
 * RgfxPointerDevice: the guest's own mouse, which POINTER_MOTION drives (RgfxPointerDevice.hpp).
 */

#include "RgfxPointerDevice.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/hid/IOHIDKeys.h>
#include <IOKit/hid/IOHIDUsageTables.h>

OSDefineMetaClassAndFinalStructors(RgfxPointerDevice, IOHIDDevice);

#if !RGFX_GUEST_ARM64
RgfxPointerDevice *RgfxPointerDevice::withProvider(IOService *provider, bool scroller)
#else
RgfxPointerDevice *RgfxPointerDevice::withProvider(IOService *provider)
#endif
{
	RgfxPointerDevice *device = OSTypeAlloc(RgfxPointerDevice);
	if (!device) {
		IOLog("RgfxPointerDevice: no memory for a pointer device\n");
		return nullptr;
	}
	device->reportLoop = nullptr;
	device->reportBuffer = nullptr;
#if !RGFX_GUEST_ARM64
	device->buttons = 0;
	device->scroller = scroller;
	device->rest[0] = device->rest[1] = 0;
	device->published = nullptr;
	device->service = nullptr;
	device->glideUp = {};
	device->glideRight = {};
	device->paceUp = {};
	device->paceRight = {};
	device->told = {};
	device->momentumTold = false;
	device->coasting = {};
#endif
	if (!device->init(nullptr)) {
		IOLog("RgfxPointerDevice: the class's init refused\n");
		device->release();
		return nullptr;
	}
	device->reportLoop = IOWorkLoop::workLoop();
	if (!device->reportLoop) {
		IOLog("RgfxPointerDevice: no memory for its work loop\n");
		device->release();
		return nullptr;
	}
#if !RGFX_GUEST_ARM64
	// Told of its event service before macOS's event system is, which reads the curve once
	// (setCurve).
	if (scroller)
		if (OSDictionary *services = serviceMatching("IOHIDEventService"))
			device->published =
			    addMatchingNotification(gIOPublishNotification, services, setCurve, device);
#endif
	device->reportBuffer =
	    IOBufferMemoryDescriptor::withCapacity(kRgfxMouseReportBytes, kIODirectionOutIn);
	if (!device->reportBuffer || !device->attach(provider)) {
		IOLog("RgfxPointerDevice: %s\n",
		      device->reportBuffer ? "not attached to the display" : "no memory for its reports");
#if !RGFX_GUEST_ARM64
		device->dropEventService();
#endif
		device->release();
		return nullptr;
	}
	if (!device->start(provider)) {
		IOLog("RgfxPointerDevice: IOHIDDevice's start refused\n");
#if !RGFX_GUEST_ARM64
		device->dropEventService();
#endif
		device->detach(provider);
		device->release();
		return nullptr;
	}
	return device;
}

IOWorkLoop *RgfxPointerDevice::getWorkLoop() const
{
	return reportLoop;
}

void RgfxPointerDevice::post(const RgfxMotion &motion)
{
	uint8_t reports[kRgfxMouseReportsMax][kRgfxMouseReportBytes];
	const uint32_t n = rgfxMouseReports(motion, reports);
	for (uint32_t i = 0; i < n; i++) {
		reportBuffer->writeBytes(0, reports[i], kRgfxMouseReportBytes);
		reportBuffer->setLength(kRgfxMouseReportBytes);
		handleReport(reportBuffer, kIOHIDReportTypeInput, 0);
	}
#if !RGFX_GUEST_ARM64
	buttons = motion.buttons;
#endif
}

#if !RGFX_GUEST_ARM64
void RgfxPointerDevice::scroll(const RgfxScrolled &scrolled)
{
	glideUp.turned(scrolled.notchesUp);
	glideRight.turned(scrolled.notchesRight);
	RgfxMotion motion = {};
	motion.wheel = scrolled.notchesUp;
	motion.pan = scrolled.notchesRight;
	motion.buttons = buttons;
	post(motion);
}

void RgfxPointerDevice::scrollFine(const RgfxScrolled &scrolled)
{
	if (eventService()) {
		gesture(scrolled);
		return;
	}
	RgfxMotion motion = {};
	motion.wheel = rgfxScrollerCounts(&rest[0], scrolled.fineUp);
	motion.pan = rgfxScrollerCounts(&rest[1], scrolled.fineRight);
	if (motion.wheel || motion.pan)
		post(motion);
}
#endif

IOReturn RgfxPointerDevice::newReportDescriptor(IOMemoryDescriptor **descriptor) const
{
#if !RGFX_GUEST_ARM64
	IOBufferMemoryDescriptor *buffer =
	    scroller ? IOBufferMemoryDescriptor::withBytes(kRgfxScrollerReportDescriptor,
	                                                   sizeof(kRgfxScrollerReportDescriptor),
	                                                   kIODirectionOutIn)
	             : IOBufferMemoryDescriptor::withBytes(kRgfxMouseReportDescriptor,
	                                                   sizeof(kRgfxMouseReportDescriptor),
	                                                   kIODirectionOutIn);
#else
	IOBufferMemoryDescriptor *buffer = IOBufferMemoryDescriptor::withBytes(
	    kRgfxMouseReportDescriptor, sizeof(kRgfxMouseReportDescriptor), kIODirectionOutIn);
#endif
	if (!buffer)
		return kIOReturnNoResources;
	*descriptor = buffer;
	return kIOReturnSuccess;
}

OSString *RgfxPointerDevice::newManufacturerString() const
{
	return OSString::withCString("Reims vGPU");
}

OSString *RgfxPointerDevice::newProductString() const
{
#if !RGFX_GUEST_ARM64
	if (scroller)
		return OSString::withCString("Reims vGPU Scroller");
#endif
	return OSString::withCString("Reims vGPU Mouse");
}

OSNumber *RgfxPointerDevice::newVendorIDNumber() const
{
	return OSNumber::withNumber(0x1234ULL, 32);
}

OSNumber *RgfxPointerDevice::newProductIDNumber() const
{
#if !RGFX_GUEST_ARM64
	if (scroller)
		return OSNumber::withNumber(0x5248ULL, 32);
#endif
	return OSNumber::withNumber(0x5247ULL, 32);
}

OSNumber *RgfxPointerDevice::newPrimaryUsageNumber() const
{
	return OSNumber::withNumber(static_cast<unsigned long long>(kHIDUsage_GD_Mouse), 32);
}

OSNumber *RgfxPointerDevice::newPrimaryUsagePageNumber() const
{
	return OSNumber::withNumber(static_cast<unsigned long long>(kHIDPage_GenericDesktop), 32);
}

#if defined(__arm64e__)
OSString *RgfxPointerDevice::newTransportString() const
{
	return OSString::withCString(kRgfxMouseTransport);
}
#endif

bool RgfxPointerDevice::willTerminate(IOService *provider, IOOptionBits options)
{
	return IOHIDDevice::willTerminate(provider, options);
}

bool RgfxPointerDevice::didTerminate(IOService *provider, IOOptionBits options, bool *defer)
{
	return IOHIDDevice::didTerminate(provider, options, defer);
}

IOReturn RgfxPointerDevice::updateElementValues(IOHIDElementCookie *cookies, UInt32 cookieCount,
                                                IOOptionBits options, UInt32 completionTimeout,
                                                IOHIDCompletion *completion,
                                                IOBufferMemoryDescriptor *elementData)
{
	return IOHIDDevice::updateElementValues(cookies, cookieCount, options, completionTimeout,
	                                        completion, elementData);
}

IOReturn RgfxPointerDevice::postElementValues(IOHIDElementCookie *cookies, UInt32 cookieCount,
                                              IOOptionBits options, UInt32 completionTimeout,
                                              IOHIDCompletion *completion)
{
	return IOHIDDevice::postElementValues(cookies, cookieCount, options, completionTimeout,
	                                      completion);
}

void RgfxPointerDevice::free()
{
	if (reportBuffer) {
		reportBuffer->release();
		reportBuffer = nullptr;
	}
	// The class lets its own hold on the loop go in its free, and the loop's end comes after it.
	IOWorkLoop *loop = reportLoop;
	IOHIDDevice::free();
	if (loop)
		loop->release();
}
