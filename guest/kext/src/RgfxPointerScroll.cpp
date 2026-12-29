/*
 * The scroll events of the guest's mouse and scroller (RgfxPointerDevice.hpp) that no HID report
 * carries, a wheel's glides and a touchpad's gestures, each dispatched on the event service macOS
 * made for the device. A report holds whole counts and no phase, and macOS accelerates it; the
 * service's own dispatchScrollWheelEventWithFixed takes 16.16, a gesture's phases, and an option
 * that leaves the acceleration off.
 *
 * It imports nothing of IOHIDEventService's, whose dispatch is protected, for the drivers derived
 * from it: a name a release lacked would keep the whole kext out of that release (docs/lessons.md,
 * a weak kernel import). The service is found by its class's name, and the dispatch, which is
 * virtual, called through its vtable at kRgfxScrollDispatchSlot. The slot is one of the class's
 * reserved ones, which IOHIDFamily has used for it since macOS 11.0.1 (1633.40.25, read from its
 * source alone). guest/tools/kc-slot.py checks a release's kernel collection for it, in
 * IOHIDEventService's vtable and every derived class's there: x86-64 11.7.11, 12.7.6, 13.7.8,
 * 14.8.9, 15.8.2 and 26.7.2 hold it, and arm64 14.6.1, 15.6.1, 26.6.2 and 27.3.1.
 *
 * On arm64e the pointer to a vtable and each of its slots are signed, the slot for the method of
 * that name: another method there stops the kernel at the call, and is not run.
 */

#include "RgfxPointerDevice.hpp"
#include "RgfxUptime.hpp"

#include <IOKit/IOLib.h>
#if defined(__arm64e__)
#include <ptrauth.h>
#endif

namespace {
// dispatchScrollWheelEventWithFixed(timeStamp, up, left, 0, options), the service first.
using ScrollDispatch = void (*)(IOService *, AbsoluteTime, int32_t, int32_t, int32_t, IOOptionBits);

// The method in `service`'s vtable at the slot.
ScrollDispatch scrollDispatchOf(IOService *service)
{
#if defined(__arm64e__)
	const auto *table = ptrauth_auth_data(
	    *reinterpret_cast<const ScrollDispatch *const *>(service),
	    ptrauth_key_process_independent_data,
	    ptrauth_blend_discriminator(service, ptrauth_string_discriminator("_ZTV15OSMetaClassBase")));
	const ScrollDispatch *slot = table + kRgfxScrollDispatchSlot;
	// Signed anew as the pointer the call takes it for, by its type.
	return ptrauth_auth_and_resign(
	    *slot, ptrauth_key_process_independent_code,
	    ptrauth_blend_discriminator(
	        slot, ptrauth_string_discriminator(
	                  "_ZN17IOHIDEventService33dispatchScrollWheelEventWithFixedEyiiij")),
	    ptrauth_key_function_pointer, __builtin_ptrauth_type_discriminator(ScrollDispatch));
#else
	return (*reinterpret_cast<const ScrollDispatch *const *>(service))[kRgfxScrollDispatchSlot];
#endif
}

// Whether `entry` is an event service, whose vtable has the slot.
bool isEventService(const IORegistryEntry *entry)
{
	return entry->metaCast("IOHIDEventService") != nullptr;
}

// Puts the 32-bit number `value` in `in` at `name`.
void setNumber(OSDictionary *in, const char *name, uint32_t value)
{
	if (OSNumber *number = OSNumber::withNumber(value, 32)) {
		in->setObject(name, number);
		number->release();
	}
}
} // namespace

// The device's event service, found below it in the registry once macOS has matched its driver,
// and kept until it goes.
IOService *RgfxPointerDevice::eventService()
{
	if (service && !service->isInactive())
		return service;
	if (service)
		service->release();
	service = nullptr;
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

bool RgfxPointerDevice::setCurve(void *device, void *, IOService *made, IONotifier *)
{
	const IORegistryEntry *above = made;
	while (above && above != static_cast<RgfxPointerDevice *>(device))
		above = above->getParentEntry(gIOServicePlane);
	if (!above)
		return true;
	OSDictionary *curve = OSDictionary::withCapacity(2);
	if (!curve)
		return true;
	setNumber(curve, "HIDAccelIndex", 0);
	setNumber(curve, "HIDAccelGainLinear", kRgfxScrollerGain);
	const OSObject *one[] = {curve};
	if (OSArray *curves = OSArray::withObjects(one, 1)) {
		made->setProperty("HIDScrollAccelCurves", curves);
		curves->release();
	}
	curve->release();
	// The speed macOS scales a curve by is the property this one names, the mouse's
	// HIDMouseScrollAcceleration where it is not set. A name of the scroller's own keeps it out of
	// the guest's scrolling speed, which is for wheels, and which below 0 leaves the curve out (read
	// from IOHIDPointerScrollFilter.cpp): ten times as far here.
	made->setProperty("HIDScrollAccelerationType", "ReimsScrollAcceleration");
	made->setProperty("ReimsScrollAcceleration", 0x10000ull, 32);
	return true;
}

void RgfxPointerDevice::dropEventService()
{
	if (published)
		published->remove();
	published = nullptr;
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

bool RgfxPointerDevice::dispatchScroll(const RgfxScrollDispatch &scroll, uint32_t options)
{
	IOService *to = eventService();
	if (!to || !isEventService(to))
		return false;
	const ScrollDispatch dispatch = scrollDispatchOf(to);
	dispatch(to, mach_absolute_time(), scroll.up, scroll.left, 0, options);
	return true;
}

bool RgfxPointerDevice::glide(const RgfxScrolled &scrolled)
{
	if (!eventService())
		return false;
	const uint64_t now = rgfxUptimeNs();
	const int32_t speed = scrollSpeed();
	glideUp.add(paceUp.distance(scrolled.notchesUp, now, speed), now);
	glideRight.add(paceRight.distance(scrolled.notchesRight, now, speed), now);
	stepGlide();
	return true;
}

void RgfxPointerDevice::stepGlide()
{
	const uint64_t now = rgfxUptimeNs();
	const int32_t up = glideUp.step(now), right = glideRight.step(now);
	if (up || right)
		dispatchScroll(rgfxScrollDispatch(up, right, 10), kRgfxScrollUnaccelerated);
	if (coasting.active())
		stepCoast(now, RGFX_SCROLL_PHASE_CHANGED);
}

void RgfxPointerDevice::endGlide()
{
	glideUp.end();
	glideRight.end();
	if (!coasting.active())
		return;
	coasting.end();
	endMomentum();
	if (momentumTold)
		touch();
}

void RgfxPointerDevice::gesture(const RgfxScrolled &scrolled)
{
	// A gesture's points are its own: it takes no part of one the last left.
	if (scrolled.phase == RGFX_SCROLL_PHASE_BEGAN)
		rest[0] = rest[1] = 0;
	const uint32_t phase = told.take(scrolled.phase, scrolled.fineUp, scrolled.fineRight);
	const bool ends = phase >= RGFX_SCROLL_PHASE_ENDED;
	if (ends)
		scrollPoints(0, 0, rgfxScrollOptions(phase, RGFX_SCROLL_PHASE_NONE));
	if (!(scrolled.flags & RGFX_SCROLL_STEP_COAST)) {
		if (ends)
			touch();
		scrollPoints(scrolled.fineUp, scrolled.fineRight,
		             ends ? 0 : rgfxScrollOptions(phase, scrolled.momentum));
		return;
	}
	// Its distances are the speed the fingers lifted at.
	const uint64_t now = rgfxUptimeNs();
	momentumTold = ends;
	coasting.start(scrolled.fineUp, scrolled.fineRight, now - kRgfxCoastLeadNs);
	if (coasting.active())
		stepCoast(now, RGFX_SCROLL_PHASE_BEGAN);
}

void RgfxPointerDevice::stepCoast(uint64_t now, uint32_t momentum)
{
	int32_t fine[2];
	coasting.step(now, fine);
	scrollPoints(fine[0], fine[1],
	             momentumTold ? rgfxScrollOptions(RGFX_SCROLL_PHASE_NONE, momentum) : 0);
	if (!coasting.active())
		endMomentum();
}

void RgfxPointerDevice::endMomentum()
{
	if (momentumTold)
		scrollPoints(0, 0, rgfxScrollOptions(RGFX_SCROLL_PHASE_NONE, RGFX_SCROLL_PHASE_ENDED));
}

void RgfxPointerDevice::touch()
{
	scrollPoints(0, 0, rgfxScrollOptions(RGFX_SCROLL_PHASE_MAY_BEGIN, RGFX_SCROLL_PHASE_NONE));
	scrollPoints(0, 0, rgfxScrollOptions(RGFX_SCROLL_PHASE_CANCELLED, RGFX_SCROLL_PHASE_NONE));
}

void RgfxPointerDevice::scrollPoints(int32_t fineUp, int32_t fineRight, uint32_t options)
{
	const int32_t up = rgfxScrollerCounts(&rest[0], fineUp);
	const int32_t right = rgfxScrollerCounts(&rest[1], fineRight);
	// A step between a start and an end says nothing without a point.
	constexpr uint32_t kBetween =
	    rgfxScrollOptions(RGFX_SCROLL_PHASE_CHANGED, RGFX_SCROLL_PHASE_CHANGED);
	if (up || right || (options & ~kBetween))
		dispatchScroll(rgfxScrollDispatch(up, right, 1), options);
}
