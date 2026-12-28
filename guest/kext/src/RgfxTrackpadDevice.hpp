// RgfxTrackpadDevice: the guest's own trackpad, on which the host puts the fingers of a gesture on
// its touchpad (TOUCHES, RgfxTrackpad.hpp, design.md "The guest's trackpad"). A HID device with no
// bus under it, a child of display 0's framebuffer as the guest's mouse is (RgfxPointerDevice.hpp),
// which macOS's own trackpad driver matches and drives.
//
// It is made at the host's first TOUCHES, which a host sends as soon as it knows of a touchpad of
// its own, so a guest whose host has none has no trackpad in its System Settings either.
//
// It has a work loop of its own, as the mouse has and for its reason (RgfxPointerDevice.hpp): a
// report handed over while the display's gate is held would wait for it on the thread that takes the
// device's answers. The timer that sends the reports in their pace is on that loop, and its gate
// guards the fingers.
//
// It imports only what every release of the set defines, each IOHIDDevice method an older release
// lacks overridden as in RgfxPointerDevice, whose header says why.
//
// Our own code.
#ifndef RGFX_TRACKPAD_DEVICE_HPP_
#define RGFX_TRACKPAD_DEVICE_HPP_

#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOTimerEventSource.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/hid/IOHIDDevice.h>

#include "RgfxTrackpad.hpp"

class RgfxTrackpadDevice final : public IOHIDDevice
{
	OSDeclareFinalStructors(RgfxTrackpadDevice);

public:
	// The device, attached to `provider` and started: nullptr where it does not start.
	static RgfxTrackpadDevice *withProvider(IOService *provider);

	// The device's own (above), from before it is attached until it is freed.
	IOWorkLoop *getWorkLoop() const override;

	// Puts a TOUCHES' fingers on the trackpad, or lifts all. Nothing until macOS's driver takes them.
	// On any thread that holds no gate a thread waiting for a ring's answer holds.
	void put(const RgfxTouched &touched);
	void lift();
	// No report goes from here. Before the device goes, once nothing is put on it.
	void end();
	// Whether macOS's driver takes the fingers.
	bool isTaken() const { return __atomic_load_n(&taken, __ATOMIC_ACQUIRE); }

	IOReturn newReportDescriptor(IOMemoryDescriptor **descriptor) const override;
	OSString *newTransportString() const override;
	OSString *newManufacturerString() const override;
	OSString *newProductString() const override;
	OSNumber *newVendorIDNumber() const override;
	OSNumber *newProductIDNumber() const override;
	OSNumber *newPrimaryUsageNumber() const override;
	OSNumber *newPrimaryUsagePageNumber() const override;

	// The feature reports the driver asks for and writes as it starts, on its thread.
	IOReturn getReport(IOMemoryDescriptor *report, IOHIDReportType type,
	                   IOOptionBits options) override;
	IOReturn setReport(IOMemoryDescriptor *report, IOHIDReportType type,
	                   IOOptionBits options) override;

	// IOHIDDevice's own methods that an older release's does not define (RgfxPointerDevice.hpp).
	bool willTerminate(IOService *provider, IOOptionBits options) override;
	bool didTerminate(IOService *provider, IOOptionBits options, bool *defer) override;
	using IOHIDDevice::postElementValues;
	using IOHIDDevice::updateElementValues;
	IOReturn updateElementValues(IOHIDElementCookie *cookies, UInt32 cookieCount,
	                             IOOptionBits options, UInt32 completionTimeout,
	                             IOHIDCompletion *completion = 0,
	                             IOBufferMemoryDescriptor *elementData = 0) override;
	IOReturn postElementValues(IOHIDElementCookie *cookies, UInt32 cookieCount,
	                           IOOptionBits options, UInt32 completionTimeout,
	                           IOHIDCompletion *completion = 0) override;

private:
	void free() override;
	// In RgfxPointerReporting.cpp, as RgfxPointerDevice's.
	IOReturn configureReport(IOReportChannelList *channels, IOReportConfigureAction action,
	                         void *result, void *destination) override;
	IOReturn updateReport(IOReportChannelList *channels, IOReportUpdateAction action, void *result,
	                      void *destination) override;

	// Sends each report whose time has come, and has the timer send the next. In the loop's gate.
	void send();
	static void sendAtTime(OSObject *owner, IOTimerEventSource *timer);
	// `put`'s fingers, or `lift` where `touched` is nullptr.
	static IOReturn putInGate(OSObject *owner, void *touched, void *, void *, void *);

	// The buffer each input report is written into before the HID stack reads it.
	IOBufferMemoryDescriptor *reportBuffer;
	// The driver's asks, under `lock`, and whether it takes the fingers now.
	IOLock *lock;
	RgfxTrackpadFeatures features;
	bool taken;
	// getWorkLoop's, and the timer on it, until `end` takes it off.
	IOWorkLoop *reportLoop;
	IOTimerEventSource *timer;
	// In the loop's gate.
	RgfxTrackpadFingers fingers;
};

#endif // RGFX_TRACKPAD_DEVICE_HPP_
