/*
 * The scroll events of the guest's mouse and scroller (RgfxPointerDevice.hpp) that no HID report
 * carries, each dispatched on the event service macOS made for the device. A report holds whole
 * counts, a line of the mouse's and 10 points of the scroller's, and no phase; the service's own
 * dispatchScrollWheelEventWithFixed takes parts of them, in 16.16, and the options that carry a
 * gesture's phases and leave the acceleration off.
 *
 * It imports nothing of IOHIDEventService's, whose dispatch is protected, for the drivers derived
 * from it: a name a release lacked would keep the whole kext out of that release (docs/lessons.md,
 * a weak kernel import). The service is found by its class's name, and the dispatch, which is
 * virtual, called through its vtable at kRgfxScrollDispatchSlot. The slot is one of the class's
 * reserved ones, which IOHIDFamily has used for it since macOS 11.0.1 (1633.40.25, read from its
 * source alone). guest/tools/kc-slot.py checks a release's kernel collection for it, in
 * IOHIDEventService's vtable and every derived class's there: 11.7.11, 12.7.6, 13.7.8, 14.8.9,
 * 15.8.2 and 26.7.2 hold it.
 */

#include "RgfxPointerDevice.hpp"

#include <IOKit/IOLib.h>

namespace {
// dispatchScrollWheelEventWithFixed(timeStamp, up, left, 0, options), the service first.
using ScrollDispatch = void (*)(IOService *, AbsoluteTime, int32_t, int32_t, int32_t, IOOptionBits);

// Whether `entry` is an event service, whose vtable has the slot.
bool isEventService(const IORegistryEntry *entry)
{
	return entry->metaCast("IOHIDEventService") != nullptr;
}
} // namespace

// The device's event service, found below it in the registry once macOS has matched its driver,
// and kept until it goes.
IOService *RgfxPointerDevice::eventService()
{
	if (service && !service->isInactive())
		return service;
	dropEventService();
	IORegistryIterator *below =
	    IORegistryIterator::iterateOver(this, gIOServicePlane, kIORegistryIterateRecursively);
	if (!below)
		return nullptr;
	while (IORegistryEntry *entry = below->getNextObject()) {
		if (isEventService(entry)) {
			entry->retain();
			service = static_cast<IOService *>(entry);
			break;
		}
	}
	below->release();
	return service;
}

void RgfxPointerDevice::dropEventService()
{
	if (service)
		service->release();
	service = nullptr;
}

int32_t RgfxPointerDevice::scrollSpeed()
{
	int32_t speed = kRgfxScrollSpeedDefault;
	IOService *from = eventService();
	OSObject *held = from ? from->copyProperty("HIDEventServiceProperties") : nullptr;
	if (OSDictionary *settings = OSDynamicCast(OSDictionary, held))
		if (OSNumber *set = OSDynamicCast(OSNumber, settings->getObject("HIDMouseScrollAcceleration")))
			speed = static_cast<int32_t>(set->unsigned32BitValue());
	if (held)
		held->release();
	return speed;
}

bool RgfxPointerDevice::dispatchScroll(int32_t up, int32_t right, uint32_t options)
{
	IOService *to = eventService();
	if (!to || !isEventService(to))
		return false;
	const ScrollDispatch dispatch =
	    (*reinterpret_cast<const ScrollDispatch *const *>(to))[kRgfxScrollDispatchSlot];
	const RgfxScrollDispatch scroll = rgfxScrollDispatch(up, right);
	dispatch(to, mach_absolute_time(), scroll.up, scroll.left, 0, options);
	return true;
}

namespace {
uint64_t nowNs()
{
	uint64_t ns = 0;
	absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
	return ns;
}
} // namespace

bool RgfxPointerDevice::glide(const RgfxScrolled &scrolled)
{
	if (!eventService())
		return false;
	const uint64_t now = nowNs();
	const int32_t speed = scrollSpeed();
	glideUp.add(paceUp.distance(scrolled.notchesUp, now, speed), now);
	glideRight.add(paceRight.distance(scrolled.notchesRight, now, speed), now);
	stepGlide();
	return true;
}

void RgfxPointerDevice::stepGlide()
{
	if (!glides())
		return;
	const uint64_t now = nowNs();
	const int32_t up = glideUp.step(now), right = glideRight.step(now);
	if (up || right)
		dispatchScroll(up, right, kRgfxScrollUnaccelerated);
	if (!coasting.active())
		return;
	int32_t fine[2];
	coasting.step(now, fine);
	scrollPoints(fine, rgfxScrollOptions(RGFX_SCROLL_PHASE_CHANGED, RGFX_SCROLL_PHASE_NONE));
	if (!coasting.active())
		endGesture(RGFX_SCROLL_PHASE_ENDED);
}

void RgfxPointerDevice::endGlide()
{
	glideUp.end();
	glideRight.end();
	// Cancelled, and not ended: AppKit coasts on by itself from an end at speed.
	if (coasting.active()) {
		coasting.end();
		endGesture(RGFX_SCROLL_PHASE_CANCELLED);
	}
}

void RgfxPointerDevice::endGesture(uint32_t phase)
{
	const int32_t none[2] = {0, 0};
	scrollPoints(none, rgfxScrollOptions(phase, RGFX_SCROLL_PHASE_NONE));
}

void RgfxPointerDevice::coast(int32_t up, int32_t right)
{
	coasting.start(up, right, nowNs());
	if (!coasting.active())
		endGesture(RGFX_SCROLL_PHASE_ENDED);
}

void RgfxPointerDevice::scrollPoints(const int32_t fine[2], uint32_t options)
{
	const int32_t up = rgfxScrollerCounts(&rest[0], fine[0], kRgfxScrollerFinePerPoint);
	const int32_t right = rgfxScrollerCounts(&rest[1], fine[1], kRgfxScrollerFinePerPoint);
	const bool linesUp = lineCounts[0].passes(up), linesRight = lineCounts[1].passes(right);
	if ((!linesUp && !linesRight) || !lines || !lines->eventService()) {
		if (up || right || options)
			dispatchScroll(up, right, options);
		return;
	}
	const int32_t restUp = linesUp ? 0 : up, restRight = linesRight ? 0 : right;
	const bool parts = restUp || restRight;
	lines->dispatchScroll(up - restUp, right - restRight,
	                      parts ? rgfxScrollPart(options, true) : options);
	if (parts)
		dispatchScroll(restUp, restRight, rgfxScrollPart(options, false));
}
