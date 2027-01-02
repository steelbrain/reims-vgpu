/*
 * ReimsGraphics: the reims-graphics device's display driver for x86-64 macOS
 * guests, an IOFramebuffer on the PCI device (docs/graphics-kext/design.md,
 * Decided 12 and "Stage 2 wire protocol").
 *
 * The scanout buffer sits in BAR2 at the start of the guest's allocations, and
 * WindowServer's surfaces are presented by their IOSurface IDs; the device shows
 * either, so the driver itself never draws a pixel. Everything else is the
 * control ring: modes, scanout, cursor, vblank and display changes.
 *
 * Several displays (design.md, "Multiple displays"; RgfxDisplayTable.hpp): the
 * framebuffer the kext's personality starts owns the device and drives display
 * 0. Where it took MULTI_DISPLAY and the device lists more displays, its start
 * makes a framebuffer of this class for each display from 1, a head, attached
 * to the PCI device and registered after display 0's, all of one GPU
 * (IOFBDependentID display 0's registry ID, IOFBDependentIndex the display's):
 * each with its own modes, timings, EDID, cursor, interrupts, scanout room and
 * server connection, posting on display 0's control ring under its lock and
 * handed its display's events by display 0's work loop. Display 0's is the
 * device (`device` is itself); a head's `device` is display 0's.
 *
 * Threads: IOFramebuffer calls in on its own threads. Commands with an answer
 * wait for it, but for SET_CURSOR (RgfxCursorSlot.hpp); that and commands
 * without one (MOVE_CURSOR, SET_VBLANK) never wait for the host, since
 * IOFramebuffer may move the cursor with a spin lock held. The
 * driver's work loop is the control completion ring's only consumer: it
 * drains it on MSI-X vector 0, hands answers to the waiting threads, and
 * turns VBLANK and DISPLAY_CHANGED into IOFramebuffer's interrupts.
 *
 * The control ring is the guest's one ring to the device besides the command
 * queues' own, so the accelerator posts the Metal processes' object lifecycle
 * on it too (postLifecycle), under the same lock; the work loop hands each of
 * those its answer (a COMPLETE, a pipeline's reflection, a heap texture
 * size, a sampler's resource id) by seqno.
 */

#ifndef REIMS_GRAPHICS_HPP_
#define REIMS_GRAPHICS_HPP_

#include <IOKit/IOCommandGate.h>
#include <IOKit/IOFilterInterruptEventSource.h>
#include <IOKit/IOInterruptEventSource.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/pci/IOPCIDevice.h>
#if defined(__arm64e__)
#include <graft/IOMobileFramebufferLegacy.h>
// The Graft SDK stand-in's methods answer graft_iomfb_word, a uint64_t; the arm64e front end
// (ReimsGraphicsMobile.cpp) names it RgfxIOMFBWord.
typedef graft_iomfb_word RgfxIOMFBWord;
#include "RgfxLateDisplays.hpp"
#include "RgfxLegacySwapInfo.hpp"
#include "RgfxLegacySwapLayout.hpp"
#include "RgfxMobileCursor.hpp"
#include "RgfxMobileICC.hpp"
#include "RgfxModesChange.hpp"
#include "RgfxRegisterHold.hpp"
#include "RgfxSwapRate.hpp"
#include "RgfxVblankRest.hpp"
#endif
#include <kern/thread_call.h>

#include "RgfxAnswerWait.hpp"
#include "RgfxBattery.hpp"
#include "RgfxBootConsole.hpp"
#include "RgfxBootPicture.hpp"
#include "RgfxCursorSlot.hpp"
#include "RgfxDeferredAnswers.hpp"
#include "RgfxDisplayBounds.hpp"
#include "RgfxDisplayModes.hpp"
#include "RgfxDisplayPlaces.hpp"
#include "RgfxDisplayTable.hpp"
#include "RgfxHiddenCursor.hpp"
#include "RgfxKeptPosts.hpp"
#include "RgfxKickGate.hpp"
#include "RgfxModeTiming.hpp"
#include "RgfxPipeClients.hpp"
#include "RgfxPointerOver.hpp"
#include "RgfxPassWanted.hpp"
#include "RgfxRingRoom.hpp"
#include "RgfxScanoutOwner.hpp"
#include "RgfxSharedPipelines.hpp"
#include "RgfxSlowAnswers.hpp"
#include "RgfxVblankClock.hpp"
#include "reims_graphics_wire.h"

// The IOReturn of a wait for the host's answer that ended as `end` (RgfxAnswerWait.hpp).
inline IOReturn rgfxWaitReturn(RgfxWaitEnd end)
{
	return end == kRgfxWaitAnswered  ? kIOReturnSuccess
	       : end == kRgfxWaitTimedOut ? kIOReturnTimeout
	       : end == kRgfxWaitAborted  ? kIOReturnAborted
	                                  : kIOReturnNotReady;
}

class RgfxAccelerator;
class RgfxPointerDevice;
class RgfxTrackpadDevice;
class RgfxBatterySource;
class AppleVideoToolboxParavirtualizationDriver;

// The service the kext publishes, once a boot, where the host asks the guest to shut down
// (RgfxStopRequest.hpp): a child of display 0's framebuffer that a launchd job RgfxGate writes
// matches by its class, and which does nothing itself.
class RgfxStopRequestService : public IOService {
	OSDeclareDefaultStructors(RgfxStopRequestService);
};

// The display front end each architecture's WindowServer drives: an IOFramebuffer on x86-64, and
// on arm64, where WindowServer opens no IOFramebuffer, an IOMobileFramebuffer, the subclass of
// IOMobileFramebufferLegacy that Apple's own paravirtual display is (docs/graphics-kext/design.md,
// Decided 13). The device, its rings and its pipe clients are one for both.
#if defined(__x86_64__)
class ReimsGraphics : public IOFramebuffer {
#else
class ReimsGraphics : public IOMobileFramebufferLegacy {
#endif
	OSDeclareDefaultStructors(ReimsGraphics);

public:
	// IOService
	bool start(IOService *provider) override;
	bool willTerminate(IOService *provider, IOOptionBits options) override;
	void stop(IOService *provider) override;
	void free() override;
#if defined(__arm64e__)
	// The class's start registers the service as it ends; display 0's start holds each display's
	// registration until the heads have started, so every display's service registers together
	// (RgfxRegisterHold.hpp, holdRegistration).
	void registerService(IOOptionBits options = 0) override;
	// IORegistryEntry: a process's read of a property waits while the released services match
	// (RgfxRegisterWindow, waitRegistrations); the kernel's reads never wait. A process's read
	// asks for its key by its C string first (ReimsGraphicsMobile.cpp, copyProperty).
	OSObject *copyProperty(const char *aKey) const override;
#endif

#if defined(__x86_64__)
	// IOFramebuffer: the device and its modes
	IOReturn enableController() override;
	IODeviceMemory *getApertureRange(IOPixelAperture aperture) override;
	IODeviceMemory *getVRAMRange() override;
	const char *getPixelFormats() override;
	IOItemCount getDisplayModeCount() override;
	IOReturn getDisplayModes(IODisplayModeID *allDisplayModes) override;
	IOReturn getInformationForDisplayMode(IODisplayModeID displayMode,
	                                      IODisplayModeInformation *info) override;
	UInt64 getPixelFormatsForDisplayMode(IODisplayModeID displayMode, IOIndex depth) override;
	IOReturn getPixelInformation(IODisplayModeID displayMode, IOIndex depth,
	                             IOPixelAperture aperture, IOPixelInformation *pixelInfo) override;
	IOReturn getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) override;
	IOReturn setDisplayMode(IODisplayModeID displayMode, IOIndex depth) override;
	IOReturn getStartupDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) override;
	IOReturn setStartupDisplayMode(IODisplayModeID displayMode, IOIndex depth) override;
	IOReturn getTimingInfoForDisplayMode(IODisplayModeID displayMode,
	                                     IOTimingInformation *info) override;
	// IODisplay: a mode's valid, safe and default flags, which IOFramebuffer gives in place of
	// those getInformationForDisplayMode answers (modeFlags).
	IOReturn connectFlags(IOIndex connectIndex, IODisplayModeID displayMode,
	                      IOOptionBits *flags) override;

	// IOFramebuffer: the timings the OS programs, under the framebuffer's
	// kIOFBTimingRangeKey. The driver takes a timing whose size and rate are a
	// mode the device lists, and lists the programmed ones in place of its own.
	IOReturn validateDetailedTiming(void *description, IOByteCount descripSize) override;
	IOReturn setDetailedTimings(OSArray *array) override;

	// IOFramebuffer: attributes and the display's connection
	IOReturn getAttribute(IOSelect attribute, uintptr_t *value) override;
	IOReturn setAttribute(IOSelect attribute, uintptr_t value) override;
	IOItemCount getConnectionCount() override;
	IOReturn getAttributeForConnection(IOIndex connectIndex, IOSelect attribute,
	                                   uintptr_t *value) override;
	IOReturn setAttributeForConnection(IOIndex connectIndex, IOSelect attribute,
	                                   uintptr_t value) override;

	// IOFramebuffer: the display's EDID, made by the driver from the display's id, host screen's
	// scale and native mode (makeEdid), which IODisplay reads for the display's identity and size.
	bool hasDDCConnect(IOIndex connectIndex) override;
	IOReturn getDDCBlock(IOIndex connectIndex, UInt32 blockNumber, IOSelect blockType,
	                     IOOptionBits options, UInt8 *data, IOByteCount *length) override;

	// IOFramebuffer: the hardware cursor
	IOReturn setCursorImage(void *cursorImage) override;
	IOReturn setCursorState(SInt32 x, SInt32 y, bool visible) override;

	// IOFramebuffer: vblank and connect interrupts
	IOReturn registerForInterruptType(IOSelect interruptType, IOFBInterruptProc proc,
	                                  OSObject *target, void *ref,
	                                  void **interruptRef) override;
	IOReturn unregisterInterrupt(void *interruptRef) override;
	IOReturn setInterruptState(void *interruptRef, UInt32 state) override;

	// IOService: the user clients IOFramebuffer makes. The task a server connection
	// (kIOFBServerConnectType) is made for owns the scanout from then on
	// (RgfxScanoutOwner.hpp).
	IOReturn newUserClient(task_t owningTask, void *securityID, UInt32 type,
	                       IOUserClient **clientH) override;
	// IOFramebuffer's setup for the current mode, which gets no VRAM range (getVRAMRange).
	IOReturn setupForCurrentConfig() override;
#else
	// IOMobileFramebufferLegacy (ReimsGraphicsMobile.cpp): the class's own pure methods.
	RgfxIOMFBWord set_notify_tag_mask_gated(IOMFB_NotificationType type, IOMFBNotifyRequest *request,
	                                        uint32_t mask) override;
	RgfxIOMFBWord supported_frame_info(uint32_t index, uint32_t *count, char (*names)[64],
	                                   uint32_t *dataQueue) override;
	RgfxIOMFBWord factory_portal(void *field_0, task *owner) override;
	RgfxIOMFBWord executeFactoryConfigurations_gated() override;
	RgfxIOMFBWord set_frame_info_notification_state_gated(IOMFBNotifyRequest *request,
	                                                      bool on) override;
	RgfxIOMFBWord do_swap_info_notify_gated(IOMFBNotifyRequest *request,
	                                        const IOMobileFramebufferLegacy::SwapInfoBlob *blob) override;
	RgfxIOMFBWord notify_swap_done_gated(uint32_t field_0, ::SwapInfoBlob *blob, uint32_t *field_2,
	                                     uint32_t field_3) override;
	RgfxIOMFBWord notify_crc_ready_gated(uint32_t field_0) override;
	bool are_timings_enabled() const override;
	// And what a subclass implements for its display, none of it forwarded to the class, whose own
	// is for no display (ReimsGraphicsMobile.cpp): the hardware's start and stop, and a swap's
	// steps; a layer's surface map also presents it.
	RgfxIOMFBWord start_hardware() override;
	RgfxIOMFBWord stop_hardware_gated() override;
	RgfxIOMFBWord swap_begin_gated() override;
	RgfxIOMFBWord verify_swap(IOMFBSwapIORequest *request) override;
	RgfxIOMFBWord swap_layer_map(IOMFBSwapIORequest *request, uint32_t layer) override;
	RgfxIOMFBWord surface_layer_map(IOMFB::AP::DisplayedData *data, uint32_t layer,
	                                IOSurface *surface) override;
	RgfxIOMFBWord surface_layer_unmap(IOMFB::AP::DisplayedData *data, uint32_t layer) override;
	// And what the class reads of its provider as an AppleARMIODevice, which a PCI device is not
	// (ReimsGraphicsMobile.cpp): the dot pitch.
	RgfxIOMFBWord get_dot_pitch(uint32_t *pitch) override;
	// And the mode WindowServer sets of those the display publishes, by its colour and timing IDs
	// (ReimsGraphicsMobile.cpp), which the class answers kIOReturnUnsupported.
	RgfxIOMFBWord set_digital_out_mode(uint32_t colorId, uint32_t timingId) override;
	// And the colour matrix WindowServer sets with a swap (ReimsGraphicsMobile.cpp,
	// RgfxMobileColor.hpp), which the class answers kIOReturnUnsupported.
	RgfxIOMFBWord swap_set_color_matrix(IOMFBColorFixedMatrix *matrix,
	                                    IOMFBColorMatrixFunction function, uint32_t field_2) override;
	// And the colour filter scale WindowServer sets after that matrix (ReimsGraphicsMobile.cpp,
	// RgfxMobileColor.hpp), which the class answers kIOReturnUnsupported: its other parameters
	// go to the class.
	RgfxIOMFBWord set_parameter(IOMFBParameterName name, const uint64_t *values,
	                            uint32_t count) override;
	// And the ICC blocks WindowServer sets (ReimsGraphicsMobile.cpp, RgfxMobileICC.hpp), which the
	// class answers kIOReturnUnsupported: the display takes those that leave its chain the
	// identity.
	RgfxIOMFBWord set_block(task *owner, uint32_t type, uint32_t offset, const uint64_t *scalars,
	                        uint32_t count, const uint8_t *data, size_t size) override;
	// And the surface the display shows, which the class answers with its last swap's: the boot
	// screen until the first (ReimsGraphicsMobile.cpp).
	RgfxIOMFBWord get_displayed_surface(task *owner, uint32_t *port, uint32_t layer) override;
	IOReturn copyBootSurface(task *owner, uint32_t *port);
	// And whether the display is plugged in, which WindowServer reads as it takes a hot-plug
	// notice (ReimsGraphicsMobile.cpp, RgfxPlugNotices): the class answers it.
	RgfxIOMFBWord get_digital_out_state(uint32_t *state) override;
#endif

	// The display pipe (RgfxDisplayPipeUserClient, on the accelerator) presents through the
	// framebuffer, which owns the control ring. postPresent puts PRESENT_SURFACE for the
	// IOSurface of global ID `surfaceId` on the ring without waiting (thread context only),
	// answering kIOReturnNoSpace where the ring has no room: the caller waits for room with no
	// lock of the work loop's held (roomMark, waitForRoom), as the work loop hands the present's
	// answer over under the caller's lock. The host answers it once the display shows the
	// surface. addPipe adds an associated pipe client
	// (retained; RgfxPipeClients.hpp: IOPresentment associates several), and the hooks, both
	// called on the work loop for each client: `present(client, seqno, status, time)` for every
	// COMPLETE (each pipe client picks its own seqnos), `time` that of the refresh whose answer
	// it is, and, while the client's setPipeVblankEnabled is on, `vblank(client, count, time,
	// next)` for each VBLANK, `time` the refresh's and `next` the next one's. Times are the
	// guest's mach_absolute_time, the host's stamps mapped into it (RgfxVblankClock.hpp).
	// removePipe lets one go; the last one's going shows the scanout again where the pipe
	// showed a surface (thread context only).
	// The scanout as it is now (setScanout): its shape, bytes per row and offset in the region.
	// False before a mode is set.
	bool currentScanout(UInt32 *width, UInt32 *height, UInt32 *bytesPerRow, UInt64 *offset);
#if defined(__arm64e__)
	// The accelerator made WindowServer's client for process `pid` (RgfxAcceleratorUserClient,
	// RgfxLateDisplays.hpp).
	static void windowServerOpened(int pid);
#endif
	// The accelerator on our PCI device, retained for the caller, or nullptr before it started.
	RgfxAccelerator *copyAccelerator();
	// Whether the framebuffer has started: its start has taken the device and brought its rings
	// up, and is in the class's start or has returned true, and its stop has not begun. The rings
	// then carry the accelerator's messages. Before, after a start that failed (which resets the
	// device) and from the stop on (which resets it at its end), the device holds nothing of any
	// process's context (design.md, "Reset").
	bool hasStarted() const { return __atomic_load_n(&started, __ATOMIC_ACQUIRE); }
	// Whether this framebuffer is a head: it drives a display past display 0, and display 0's
	// framebuffer owns the device for it.
	bool isHead() const { return device && device != this; }
	// The displays the device's framebuffers drive (rgfxDisplaysDriven): 1 where the framebuffer
	// did not take MULTI_DISPLAY; 0 before display 0's start has read the device's displays.
	UInt32 drivenDisplays() const { return (isHead() ? device : this)->displayCount; }
	// Whether the device answers asks: started, and not stopped since (quiesce). A wait for the
	// host's answer ends where it does not.
	bool answers() const
	{
		return __atomic_load_n(&(isHead() ? device : this)->ready, __ATOMIC_ACQUIRE);
	}
	// The framebuffer that drives display `display` (0 is display 0's, the device's), retained for
	// the caller, or nullptr where none does.
	ReimsGraphics *copyDisplay(UInt32 display);
	// Names the accelerator by its service-plane `path` (IOAccelTypes) on display 0's framebuffer
	// and every head, where the name each holds is stale (rgfxAccelTypesStale).
	void nameAccelerator(const char *path);

	typedef void (*PipeVblankHook)(OSObject *client, UInt64 count, UInt64 time, UInt64 next);
	typedef void (*PipePresentHook)(OSObject *client, UInt64 seqno, UInt32 status, UInt64 time);
	// `flags` RGFX_PRESENT_KEEP, with `surfaceId` 0, keeps what the display shows: the present
	// shows only the colour posted before it.
	IOReturn postPresent(UInt32 surfaceId, UInt32 transactionId, UInt32 flags, UInt64 *seqno);
#if defined(__arm64e__)
	// The mobile front end's present, whose caller, in the class's gate, may not wait: as
	// postPresent, its seqno in mobilePresentSeqno, but where the ring has no room it is kept
	// (*kept), the display's newest alone, and the work loop posts it once there is some
	// (RgfxKeptPosts.hpp). kIOReturnNotReady where the device is stopped.
	IOReturn presentOrKeep(UInt32 surfaceId, UInt32 transactionId, bool *kept);
#endif
	// The display pipe's colour (RgfxPipeColor.hpp): displayColor is whether the host took
	// RGFX_FEATURE_DISPLAY_COLOR; postDisplayColor puts stage `stage`'s `count` entries (16
	// bytes each at `entries`) for transaction `transactionId` on the control ring as
	// DISPLAY_COLOR parts, in order, each waiting for room as post does: thread context only,
	// with no lock of the work loop's held. The host stages them for the next PRESENT_SURFACE.
	bool displayColor() const { return displayColorTaken; }
	// Whether IOAcceleratorFamily2 exports IOAccelMemoryMap::getAssignedGPUVirtualAddressLength()
	// const, which ReimsGraphics references weakly and never calls; read once at start. It picks
	// a display pipe client's completion word count (RgfxPipeNotifications.hpp).
	bool assignedLengthExported() const { return assignedLength; }
	IOReturn postDisplayColor(UInt32 transactionId, UInt32 stage, UInt32 count,
	                          const UInt8 *entries);
	// A pipe client's transaction posts its colour, then its present, holding the presents lock
	// across both, so no other client's post comes between them: the host applies the colour
	// parts to the next present it takes, and drops a stage whose parts a present cuts short.
	// Thread context only; the work loop never takes it.
	void lockPresents() { IOLockLock(presentsLock); }
	void unlockPresents() { IOLockUnlock(presentsLock); }
	// A new image for this display's cursor (RgfxCursorSlot.hpp): its place, for at most
	// kCursorMax x kCursorMax pixels as SET_CURSOR takes them, with cursorLock held until
	// endCursorImage: null, and no lock held, where the display is stopped. endCursorImage sets
	// it, `c` with its size and hot spot, or, `written` false, leaves the cursor as it was. Neither
	// waits for the host, as the caller holds the display class's gate: an image that finds the
	// slot taken or the ring full is sent by the work loop, and a refusal shows only in the log
	// and in `cursorRefused`. Thread context only.
	UInt8 *beginCursorImage();
	void endCursorImage(bool written, RgfxSetCursor c);
	// Room on the control ring for a post that found it full (RgfxRingRoom.hpp): roomMark, read
	// before the post's look, is the work loop's passes so far; waitForRoom sleeps until a pass
	// after `mark` (each device interrupt counts as one: the host has moved on), its backstop or
	// `deadline` (mach_absolute_time), and answers false once `deadline` has passed or the
	// device is not ready; past the deadline room may have come all the same, so its caller looks
	// a last time before it gives up. Thread context only, never on the work loop.
	UInt64 roomMark() const;
	bool waitForRoom(UInt64 mark, uint64_t deadline);
	// Tells the host that a post waits for room on the control ring (producer_waiting 1, then a
	// full fence), so its next take posts RGFX_EVT_SUBMIT_ROOM, whose pass wakes the post. The
	// caller then looks once more before waitForRoom: either that look finds what the host took,
	// or the host's take finds the flag.
	void askForRoom();
	bool addPipe(OSObject *client, PipeVblankHook vblank, PipePresentHook present);
	void removePipe(OSObject *client);
	void setPipeVblankEnabled(OSObject *client, bool enabled);

	// The device's one MSI-X vector also carries the command queues' completion interrupts
	// (each QUEUE_CREATE names it). setQueueInterrupt names the accelerator (retained) and its
	// hooks: `hook`, which the work loop calls after each pass over the control ring, and
	// `filter`, which the vector's filter calls as each interrupt arrives, at primary interrupt
	// context with interrupts disabled and queueFilterLock held, so it takes only spin locks
	// taken with interrupts disabled elsewhere, and neither blocks nor allocates. So the
	// accelerator looks at its queues' completion rings at every interrupt, and again in each pass
	// the interrupt runs (RgfxQueueWakes.hpp, RgfxPassWanted.hpp).
	// nullptr clears both; once it returns, no filter call holds the old target.
	typedef void (*QueueInterruptHook)(OSObject *target);
	void setQueueInterrupt(OSObject *target, QueueInterruptHook hook, QueueInterruptHook filter);

	// The accelerator's block releases, which no thread waits for. postReleases puts `count`
	// BLOCK_RELEASEs on the control ring in order, as many at a time as fit, under one hold of
	// its lock and with one doorbell at most, waiting for room as post does; it writes each one's
	// seqno into *waiterSeqnos[i] before the message is published, and counts those posted in
	// *posted, which is `count` on success. setReleaseAnswer names the accelerator (retained) and
	// its hook, which the work loop calls with each COMPLETE no lifecycle waiter takes, before the
	// display's; the hook answers whether the seqno was a release of its own. nullptr clears it.
	typedef bool (*ReleaseAnswerHook)(OSObject *target, UInt64 seqno, UInt32 status);
	void setReleaseAnswer(OSObject *target, ReleaseAnswerHook hook);
	IOReturn postReleases(const RgfxBlockRelease *releases, UInt32 count,
	                      UInt64 *const *waiterSeqnos, UInt32 *posted);
	// `count` messages of `type`, each `size` bytes at `messages` back to back, or, with `type`
	// 0 (the pad's, never a command's), each of the type and size its own header names, which no
	// thread waits for: on the control ring in order as postReleases puts its releases (each
	// one's seqno into *waiterSeqnos[i] where `waiterSeqnos` is not null), *posted those posted.
	// A process's batch (kRgfxAccelMethodSubmitBatch) and the block releases go so.
	IOReturn postRun(UInt32 type, const void *messages, UInt32 size, UInt32 count,
	                 UInt64 *const *waiterSeqnos, UInt32 *posted);
	// The control ring's `memory_room`, the memory the host has left for GPU objects in MiB, plus
	// 1; 0 where it tells none. Any thread.
	UInt32 memoryRoom() const;
	// A lifecycle message (a CONTEXT_CLOSE) no thread waits for here, its COMPLETE handed to the
	// setReleaseAnswer hook: as postLifecycle with `replyType` 0, but it writes the seqno into
	// *waiterSeqno before the message is published, so the answer, however soon it comes, finds
	// the caller's entry. Thread context only.
	IOReturn postAnswered(UInt32 type, const void *message, UInt32 size, UInt64 *waiterSeqno);

	// The accelerator's object lifecycle (a create or destroy, QUEUE_CREATE, CONTEXT_CLOSE) on
	// the control ring: `message` is the whole message in kernel memory, at most
	// kLifecycleMessageMax bytes, whose header is stamped here with `type`, its size and the
	// seqno (*seqno, when not null). With `replyType` 0 it returns once the message is on the
	// ring; else it takes a waiter of the type's kind (rgfxWaiterKind) and waits for the device's
	// answer of that type to this seqno, in `timeoutMs`'s mode (RgfxAnswerWait.hpp), and copies
	// it, header and all, into `reply` (*replyLength its bytes, at most `replyCapacity`). Both
	// waits, for a free waiter and for the answer, end unanswered at the device's stop
	// (kIOReturnNotReady), at a deadline where the mode has one, and in kLifecycleUntilAnswered
	// at the thread's abort. A wait for a waiter that ends so returns kIOReturnBusy, the message
	// not posted; one for the answer kIOReturnTimeout or kIOReturnAborted, the message posted and
	// the host's, answered or not. Thread context only, never on the work loop.
	static constexpr UInt32 kLifecycleMessageMax = RGFX_CONTROL_RING_DATA_SIZE / 2;
	static constexpr UInt32 kLifecycleReplyMax = 128;
	// The `timeoutMs` modes with no deadline (RgfxAnswerWait.hpp): THREAD_UNINT, for an ask
	// whose context's close waits for it (a pool block's, RgfxPoolBlocks.hpp), and
	// THREAD_INTERRUPTIBLE, for the processes' asks that wait behind the host's compiles.
	static constexpr UInt32 kLifecycleNoDeadline = kRgfxWaitNoDeadline;
	static constexpr UInt32 kLifecycleUntilAnswered = kRgfxWaitUntilAnswered;
	IOReturn postLifecycle(UInt32 type, const void *message, UInt32 size, UInt32 replyType,
	                       void *reply, UInt32 replyCapacity, UInt32 *replyLength, UInt64 *seqno,
	                       UInt32 timeoutMs);

	// A pipeline create of context `context` posted without waiting for its answer, which the
	// device's answer then waits for in a slot of the deferred answers (RgfxDeferredAnswers.hpp)
	// until takeDeferred takes it: as postLifecycle with `replyType` 0, but for its slot.
	// kIOReturnNoResources, posting nothing, where no slot is free: the caller posts the create
	// as postLifecycle does, and waits. `key`, where not null, is the pipeline key whose kept
	// answer answered the create (findSharedPipeline): where the device does not make its
	// pipeline, that answer is forgotten. A PIPELINE_AWAIT is posted so too, never as
	// postLifecycle posts it (rgfxSubmitOnlyDeferred). Thread context only.
	IOReturn postDeferred(UInt32 context, UInt32 type, const void *message, UInt32 size,
	                      UInt64 *seqno, const UInt8 *key = nullptr);
	// Copies context `context`'s answers to its deferred creates into the `capacity` bytes at
	// `out`, each whole, in their seqnos' order, while they fit, and frees their slots: the bytes
	// in `*length`, the answers in `*count`. Where `waitFor` is the seqno of one of its creates
	// still waiting, waits for its answer first, in `timeoutMs`'s mode (postLifecycle): the
	// answers taken all the same where that wait ends unanswered, its end returned
	// (kIOReturnNotReady, kIOReturnTimeout or kIOReturnAborted). Where `waitFor` is
	// kRgfxTakeAnyAnswer, waits until any of its deferred is answered, or none waits any more
	// (kIOReturnNotFound), and takes none. Thread context only.
	IOReturn takeDeferred(UInt32 context, UInt64 waitFor, UInt32 timeoutMs, UInt8 *out,
	                      UInt32 capacity, UInt32 *length, UInt32 *count);
	// Frees context `context`'s deferred slots, at its close, and lets its waiters go.
	void dropDeferred(UInt32 context);
	// The answer the kext keeps for the pipeline create of `key` (32 bytes), stamped with
	// `seqno` and `objId` (RgfxSharedPipelines.hpp), into `*out`: false where none is kept.
	bool findSharedPipeline(const UInt8 *key, UInt64 seqno, UInt64 objId,
	                        RgfxPipelineReflection *out);
	// Keeps the device's answer to a pipeline create, the `length` bytes of `reply`, where it
	// carries a made pipeline's key, for every process's equal creates.
	void learnSharedPipeline(const UInt8 *reply, UInt32 length);
	// Frees the deferred slot of the create at `seqno`, posted after its context closed.
	void forgetDeferred(UInt64 seqno);
	// Tells the host whether the guest's clock was `set` after a RESUMED (RgfxResumed.hpp).
	void tellClock(bool set);

private:
	// The display's modes. IDs stay with a mode (its size and rate) for the
	// driver's life, as IOFramebuffer asks, and are never reused.
	// (RgfxDisplayModes.hpp: the list IOFramebuffer sees, the mode set and the startup mode.)
	using Mode = RgfxMode;
	static constexpr UInt32 kMaxModes = 64;
	using Modes = RgfxDisplayModes<IODetailedTimingInformationV2, kMaxModes>;
	// The most display pipe clients served at once (RgfxPipeClients.hpp).
	static constexpr UInt32 kMaxPipeClients = 8;

	// The display's EDID: one base block, with no timings (rgfxDisplayEdid). makeEdid fills
	// block `index` (0, the base) and returns false past it. Call with stateLock held.
	static constexpr UInt32 kEdidBlockBytes = kRgfxDisplayEdidBytes;
	bool makeEdid(UInt32 index, UInt8 *block) const;

	static UInt32 refreshMhzOf(const IODetailedTimingInformationV2 &timing);
	// The device's preferred mode, the display's native one; `mode` where the device lists
	// none. Call with stateLock held.
	Mode nativeMode(const Mode &mode) const;
	// The physical size of a mode's display, in millimetres: its native mode's at the display's
	// density (RgfxDisplayIdentity.hpp).
	void imageSize(const Mode &mode, UInt16 *width, UInt16 *height) const;
	// The IODisplayModeInformation flags of a mode: the preferred one or not, and one the guest
	// may start on (RgfxDisplayModes::starts) or not.
	static UInt32 modeFlags(const Mode &mode, bool preferred, bool starts, UInt32 scale120ths);

	// One of IOFramebuffer's interrupt registrations.
	struct Interrupt {
		IOFBInterruptProc proc;
		OSObject *target;
		void *ref;
		bool enabled;
	};

	// A thread waiting in command() for a display-control message's answer (a COMPLETE or a
	// DISPLAYS), keyed by seqno as the lifecycle waiters are. A burst of PRESENT_SURFACE
	// completions, which also answer on the control ring, then matches no waiter and is dropped,
	// rather than evicting a control answer from a fixed ring before its thread reads it. Free
	// while `waiting` is false; `seqno` is 0 until the message is on the ring, then the answer's
	// thread fills `status`, sets `done`, and wakes this waiter alone.
	struct ControlWaiter {
		UInt64 seqno;
		UInt32 status;
		bool waiting;
		bool done;
	};
	static constexpr UInt32 kControlWaiters = 8;

	// A thread waiting for a lifecycle message's answer: free while replyType is 0; its seqno
	// is 0 until the message is on the ring. Split by kind, each kind taking only its own
	// (rgfxFreeWaiter, RgfxAnswerWait.hpp): 32 for the processes' creates and queries, which wait
	// with no deadline behind the host's compiles, 16 for the surfaces' pages and copies, and 16
	// for the device's own asks (a queue's create, a close, a pool's take), so the creates never
	// take the waiters WindowServer's asks need.
	struct LifecycleWaiter {
		UInt64 seqno;
		UInt32 replyType;
		UInt32 length;
		bool done;
		UInt8 reply[kLifecycleReplyMax];
		// Under stateLock, across successive downloads that use this slot.
		UInt8 downloadMisses = 0;
	};
	static constexpr UInt32 kLifecycleWaiters = kRgfxLifecycleWaiters;

	// The deferred creates' answers (postDeferred): 256 slots, at most 64 a context.
	static constexpr UInt32 kDeferredAnswers = 256;
	static constexpr UInt32 kDeferredPerContext = 64;
	typedef RgfxDeferredAnswers<kDeferredAnswers, kDeferredPerContext, kLifecycleReplyMax>
	    DeferredAnswers;
	// The answers kept by pipeline key (findSharedPipeline): 256 sets of 8, 2,048 answers.
	typedef RgfxSharedPipelines<256, 8> SharedPipelines;

	// Registers and the control rings.
	UInt32 readRegister(UInt32 offset) const;
	void writeRegister(UInt32 offset, UInt32 value);
	volatile UInt8 *ring(UInt32 offset) const;
	// A message is a full struct (RgfxSetScanout and the like) whose header
	// tryPost stamps with the type, size and seqno; the caller fills the rest.
	// `waiterSeqno`, when not null, gets the seqno before the message is
	// published, so its answer finds its waiter.
	bool tryPost(UInt32 type, const void *message, UInt32 size, UInt64 *seqno,
	             UInt64 *waiterSeqno = nullptr);
	IOReturn post(UInt32 type, const void *message, UInt32 size, UInt64 *seqno,
	              UInt64 *waiterSeqno = nullptr);
	// tryPost's halves, submitLock held: writeLocked writes one message where it fits, and
	// publishLocked publishes what was written, answering whether ring 0's doorbell is to be
	// rung, which ringControl does once the lock is let go.
	bool writeLocked(UInt32 type, const void *message, UInt32 size, UInt64 *seqno,
	                 UInt64 *waiterSeqno);
	bool publishLocked();
	void ringControl();
	// Logs ring 0's count line where it is due (RgfxRingPosts.hpp): the work loop's.
	void noteRingPosts();
	IOReturn command(UInt32 type, const void *message, UInt32 size);
	void kickWorkLoop();

	// The work loop: the completion ring and what follows from it.
	static void serviceAction(OSObject *owner, IOInterruptEventSource *sender, int count);
	// The vector's filter, at primary interrupt context: the accelerator's look at its queues'
	// completion rings (queueFilter), then why the work loop's pass is wanted (RgfxPassWanted.hpp),
	// counted (RgfxVectorCounts.hpp); the pass runs only where something wants it.
	static bool filterAction(OSObject *owner, IOFilterInterruptEventSource *sender);
	void service();
	// What service() sends for one display's framebuffer `fb`: the connect interrupt a change
	// waited with, its SET_VBLANK, its SET_DISPLAY_POWER and what it keeps for want of room
	// (postKept). Answers kServiceDid where it fired or tried to post anything, and
	// kServiceNoRoom where a post found no room.
	static constexpr UInt32 kServiceDid = 1u << 0;
	static constexpr UInt32 kServiceNoRoom = 1u << 1;
	UInt32 serviceDisplay(ReimsGraphics *fb);
	UInt32 postVblank(ReimsGraphics *fb, bool glides);
	UInt32 postKept(ReimsGraphics *fb);
	bool postCursor(const RgfxMoveCursor &m);
	// The next cursor image that waits, sent where the slot is free, as serviceDisplay answers.
	// Display 0's, cursorLock not held.
	UInt32 sendCursorImages();
	UInt32 sendCursorImagesLocked();
	// The slot's SET_CURSOR `seqno` answered with `status`, on the work loop.
	void cursorAnswered(UInt64 seqno, UInt32 status);
	// A PRESENT_SURFACE, with the surface's CPU generation where it is `cached`; makePresent makes
	// it of this display, and sendPresent puts it on the ring where it fits, and counts its
	// surface shown.
	struct Present {
		RgfxPresentSurface present;
		RgfxPresentSurfaceGen gen;
		bool cached;
	};
	Present makePresent(UInt32 surfaceId, UInt32 transactionId, UInt32 flags) const;
	bool sendPresent(const Present &p, UInt64 *seqno);
	// Display 0's framebuffer and the heads, each retained, into `out` (RGFX_DISPLAYS_MAX of room),
	// by display: their count. releaseDisplays lets them go.
	UInt32 copyDisplays(ReimsGraphics **out);
	static void releaseDisplays(ReimsGraphics **fbs, UInt32 n);
	// The driven display an event's display id names: the id itself where several are driven, and
	// display 0 where one is, whatever id the device gives it.
	UInt32 drivenIndex(UInt32 id) const { return displayCount > 1 ? id : 0; }
	void takeCompletions();
	static IOReturn takeAction(OSObject *owner, void *waiter, void *, void *, void *);
	void lookForAnswer(const LifecycleWaiter *w, UInt64 lookNs);
	// Takes the completion ring's records up to the producer `end`, and stores the consumer where
	// it moved.
	void drainEvents(UInt64 end);
	void handleEvent(UInt32 type, UInt64 seqno, const volatile UInt8 *payload, UInt32 size);
	UInt32 parseDisplays(const volatile UInt8 *payload, UInt32 size);
	// This framebuffer's display from the `n` displays a DISPLAYS answer listed (payload
	// `payload`), with stateLock held: its modes, connection and scale.
	void takeListing(const RgfxListedDisplay *listed, UInt32 n, const volatile UInt8 *payload);
	void answer(UInt64 seqno, UInt32 status);
	bool answerLifecycle(UInt32 type, UInt64 seqno, const volatile UInt8 *payload, UInt32 size);

	// Ending: the device stops answering (endAnswers, from willTerminate too), no more work loop
	// actions, then the device is reset; its mappings go only at the free (releaseMappings), once
	// nothing holds the framebuffer.
	void endAnswers();
	void quiesce();
	void teardown();
	void releaseMappings();

	// The boot framebuffer the OS had at the start, published (RgfxBootConsole.hpp).
	void publishBootConsole();

	// The heads (display 0's): made, attached to the PCI device and started once display 0's
	// framebuffer has started (startHeads, display by display with startHeadAt, which answers
	// whether the display's head started), and terminated as it stops (stopHeads). A head's own
	// start and stop (startHead, stopHead); dropHead takes `head` out of display 0's table.
	void startHeads();
	bool startHeadAt(UInt32 display);
	void stopHeads();
	bool startHead(IOService *provider);
	void stopHead(IOService *provider);
	void dropHead(ReimsGraphics *head);
	// The framebuffer's properties, display 0's and each head's: the accelerator it names, and on
	// x86-64 its dependent ID and index, the timings the OS may program and its class name.
	void publishFramebuffer();

	// Modes and scanout.
	static UInt32 strideFor(UInt32 width);
	// This framebuffer's display's scanout room (rgfxDisplayRoom), and its length.
	RgfxRoom scanoutRoom() const;
	UInt64 scanoutLimit() const;
	// The memory of the `length` bytes of a scanout room at region offset `offset`: BAR 2's, or
	// BAR 5's from RGFX_SCANOUTS_OFFSET (rgfxDisplayRoom), as a descriptor made for the caller;
	// and a kernel mapping of them, write-back. Null where the framebuffer has no such memory.
	IODeviceMemory *roomMemory(UInt64 offset, UInt64 length) const;
	IOMemoryMap *mapRoom(UInt64 offset, UInt64 length) const;
	IOReturn setScanout(const Mode &mode);
	void setDisplayRate(UInt32 refreshMhz);
#if defined(__arm64e__)
	bool holdScanout(const RgfxSetScanout &s, const RgfxRows &rows);
#endif
	// The boot screen in the scanout, black, once the display first shows a surface (handleEvent).
	void clearBootScreen();
	// The boot screen's picture, out of the scanout before a mode lays it out anew, and back into
	// it (RgfxBootPicture.hpp).
	struct BootPictureMove {
		RgfxRows from, to;
		RgfxPictureBox box;
		// The scanout's mapping, over the rows of both; and the picture meanwhile, null where it
		// is black or there was no memory for it.
		IOMemoryMap *map;
		UInt32 *kept;
	};
	void liftBootPicture(const RgfxRows &to, BootPictureMove *move);
	void layBootPicture(bool set, BootPictureMove *move);
	// The scanout's room, zeroed for a task that is not its last owner (newUserClient): false
	// where the kernel would not map it.
	bool zeroScanoutRoom();

	IOPCIDevice *pci;
	IOMemoryMap *registerMap;
	volatile UInt8 *registers;
	// `registers` is a mailbox page in the guest's RAM, which the host answers register accesses
	// in (RgfxRegisterMailbox.hpp).
	bool mailbox;
	IODeviceMemory *region;
	UInt64 regionSize;
	// BAR 5, the scanouts of displays 1 and up, where the framebuffer took DISPLAY_CONNECT
	// (displayConnectTaken); null otherwise. A head holds display 0's.
	IODeviceMemory *scanouts;
	IOMemoryMap *ringMap;
	volatile UInt8 *rings;
	// Ring 0's submit data from kRgfxControlWcFrom, write-combined (RgfxControlRing.hpp): null
	// where it is not mapped so.
	IOMemoryMap *controlDataMap;
	volatile UInt8 *controlData;
	// The cursor image's slot, at the region's end: kCursorMax x kCursorMax BGRA8, the largest
	// image the device takes (RGFX_CURSOR_MAX_SIZE). macOS hands over none larger.
	static constexpr UInt32 kCursorMax = RGFX_CURSOR_MAX_SIZE;
	static constexpr UInt64 kCursorSlot = static_cast<UInt64>(kCursorMax) * kCursorMax * 4;
	IOMemoryMap *cursorMap;
	UInt8 *cursorPixels;
	IOWorkLoop *workLoop;
	IOInterruptEventSource *msix;
	IOInterruptEventSource *kick;
	// Whether kickWorkLoop may signal `kick`: from its add to the work loop until quiesce, which
	// waits out the kicks in flight before it takes `kick` off the work loop, whose signal a kick
	// after that would follow through a null pointer.
	RgfxKickGate kickGate;
	// The work loop's gate as a waiter takes it, never waiting for it (lookForAnswer); none where
	// it was not made, and waiters then only sleep.
	IOCommandGate *lookGate;

	// The submission ring, under submitLock: the bytes produced and the
	// next seqno.
	IOSimpleLock *submitLock;
	UInt64 produced;
	UInt64 nextSeqno;

	// The cursor image's hotspot, which MOVE_CURSOR adds: set with
	// the image.
	UInt32 hotX;
	UInt32 hotY;

	// The completion ring's bytes consumed, and the count at which its last arm found it empty
	// (RgfxCompletionArm.hpp): the work loop's alone.
	UInt64 consumed;
	UInt64 armedAt;
	// The records the completion ring's takes handled (drainEvents), the work loop's gate's alone:
	// a waiter's take reads how many it took (takeAction).
	UInt64 eventsTaken;

	// The control ring's room (roomMark, waitForRoom): the work loop's passes, which it moves
	// at each, and the posts waiting for room, which a pass wakes under stateLock. Atomic.
	RgfxRingRoom room;
	// What the work loop's pass leaves for the vector's filter (RgfxPassWanted.hpp): the control
	// completion ring's count its last take left, and whether a post of its own found no room.
	RgfxPassWords passWords;
	// The host took DISPLAY_COLOR (displayColor), set before `ready`.
	bool displayColorTaken;
#if defined(__arm64e__)
	// The host took CURSOR_COLOR: it converts the cursor's image through the cursor layer's ICC
	// chain, which set_block then takes (RgfxMobileICC.hpp); set before `ready`.
	bool cursorColorTaken;
#endif
	// The host took DISPLAY_SCALE: its DISPLAYS answers carry each display's scale
	// (parseDisplays), set before `ready`.
	bool displayScaleTaken;
	// The host took DISPLAY_RATE (DRIVER_FEATURES_EXT): each mode set tells it the mode's rate
	// (setScanout), set before `ready`.
	bool displayRateTaken;
	// The host took DISPLAY_CONNECT (DRIVER_FEATURES_EXT): it lists every display, connected or
	// not, and displays 1 and up scan out in BAR 5 (scanouts, rgfxDisplayRoom); set before
	// `ready`.
	bool displayConnectTaken;
	// The host took STOP_REQUEST (DRIVER_FEATURES_EXT): a STOP_REQUEST event publishes the
	// RgfxStopRequestService (stopRequested), set before `ready`; and whether it has this boot.
	bool stopRequestTaken;
	bool stopRequestPublished;
	// The host took DISPLAY_POWER: the work loop tells it the display's panel (panelWanted), set
	// before `ready`.
	bool displayPowerTaken;
	// The sleeps for room (waitForRoom), under stateLock, and the SUBMIT_ROOM records the work
	// loop took (atomic), for the log line waitForRoom writes at most every kRoomLogMs.
	RgfxRingRoomStats roomStats;
	UInt64 roomRecords;

	// assignedLengthExported, set at start.
	bool assignedLength;

	// The display pipe's presents (lockPresents), taken before stateLock where both are.
	IOLock *presentsLock;
	// Under stateLock: answers, the lifecycle's waiters, the display and its modes, the mode
	// set, and the scanout's owner (its task referenced, its connection retained).
	IOLock *stateLock;
	RgfxScanoutOwner scanoutOwner;
	ControlWaiter controlWaiters[kControlWaiters];
	// Under stateLock too: the commands that waited long for their answer (RgfxSlowAnswers.hpp).
	RgfxSlowAnswers slowAnswers;
	LifecycleWaiter lifecycleWaiters[kLifecycleWaiters];
	// The deferred creates' answers; its waiters (takeDeferred) sleep on it, and each answer or
	// drop wakes them all.
	DeferredAnswers deferredAnswers;
	// The answers kept by pipeline key, allocated at start (null where it could not be: none is
	// kept, and every create waits), under stateLock.
	SharedPipelines *sharedPipelines;
	bool haveDisplay;
	UInt32 displayId;
	bool connected;
	// The scale of the host screen that shows the display, in 120ths (RgfxDisplayScale): 0 where
	// the host gives none.
	UInt32 displayScale;
	Modes modeSet;
	RgfxModeConfig modeConfig;
	UInt32 reportedCount;

	// kIOWindowServerActiveAttribute's value as WindowServer last set it: 0
	// (kIOWSAA_Unaccelerated) before any set. IOFramebuffer gets and sets it under its gate.
	UInt32 windowServerActive;

	// Under interruptLock: IOFramebuffer's registrations, whether it wants
	// VBLANK events, and a display change waiting for its connect interrupt.
	IOSimpleLock *interruptLock;
	Interrupt vblank;
	Interrupt connect;
	RgfxConnectChange displayChange;
	bool vblankWanted;
	// The display pipe's clients (each retained), which want VBLANK, and the surface shown; the
	// hooks every client takes.
	RgfxPipeClients<OSObject *, kMaxPipeClients> pipes;
	PipeVblankHook pipeVblankHook;
	PipePresentHook pipePresentHook;
	// The accelerator (retained) and its queue-interrupt hook; and, the same, its release hook.
	OSObject *queueTarget;
	QueueInterruptHook queueHook;
	// Under queueFilterLock, which the vector's filter takes at primary interrupt context and
	// every other holder with interrupts disabled: the accelerator queueTarget holds, for the
	// filter, and its filter hook. Display 0's framebuffer's alone, which owns the vector.
	IOSimpleLock *queueFilterLock;
	OSObject *queueFilterTarget;
	QueueInterruptHook queueFilter;
	OSObject *releaseTarget;
	ReleaseAnswerHook releaseHook;

	// Display 0's alone, held across the post of what a display keeps for want of room on ring 0
	// (RgfxKeptPosts.hpp) and of its SET_VBLANK (postVblank), before interruptLock and the ring's
	// submitLock where they are taken. On x86-64 hiddenLock is taken before it.
	IOSimpleLock *keptLock;
	// Under it: this display's MOVE_CURSOR that found no room (postCursor).
	RgfxKeptPost<RgfxMoveCursor> keptCursor;
	// And the rate of the mode set, which the host did not answer (setDisplayRate).
	RgfxKeptPost<RgfxSetDisplayRate> keptRate;
#if defined(__arm64e__)
	// And its present (presentOrKeep).
	RgfxKeptPost<Present> keptPresent;
	// The scanout of a mode set while the display shows the boot screen, which the host is told once
	// it shows a surface (holdScanout, clearBootScreen; under stateLock), and then the one that found
	// no room.
	RgfxSetScanout bootScanout;
	bool bootScanoutHeld;
	RgfxKeptPost<RgfxSetScanout> keptScanout;
#endif

	// The display's panel (RgfxDisplayPower.hpp): on x86-64, the notification of the display
	// wrangler's publication and the general interest in it the framebuffer registers, under
	// stateLock; and the panel the framebuffer wants lit, under interruptLock.
	IONotifier *wranglerNotifier;
	IONotifier *wranglerInterest;
	bool panelWanted;
	// Sets the panel the framebuffer wants lit, and has the work loop tell the host where it
	// changed: whether it changed.
	bool wantPanel(bool lit);
	void startDisplayPower();
	void stopDisplayPower();
	static bool wranglerPublished(void *target, void *refCon, IOService *wrangler,
	                              IONotifier *notifier);
#if defined(__arm64e__)
	// The host's word that this guest sets its clock itself (RgfxResumed.hpp), at RgfxGate's
	// publication, whose notification is under stateLock.
	IONotifier *gateNotifier;
	void startClock();
	void stopClock();
	static bool gatePublished(void *target, void *refCon, IOService *gate, IONotifier *notifier);
#endif
	static IOReturn wranglerMessage(void *target, void *refCon, UInt32 type, IOService *wrangler,
	                                void *argument, vm_size_t size);

	// Under display 0's keptLock: what this display's SET_VBLANK last asked (postVblank).
	bool vblankSent;
	// The work loop's alone, each framebuffer's for its display: what SET_DISPLAY_POWER last told
	// and the refreshes' times; and, display 0's, the displays whose DISPLAY_CHANGED asked for a
	// refresh, waiting to be sent or answered (RgfxDisplayRefresh). kVblanksRest is whether the
	// framebuffer's VBLANKs being off is its own rest from them (RgfxVblankRest.hpp).
#if defined(__arm64e__)
	static constexpr bool kVblanksRest = true;
#else
	static constexpr bool kVblanksRest = false;
#endif
	bool panelTold;
	RgfxVblankClock vblankClock;
	RgfxDisplayRefresh refreshes;

	// Several displays (the file's head; design.md, "Multiple displays"). `device` is the
	// framebuffer that owns the device: this one on display 0's, set at its start, and display 0's,
	// retained, on a head, set before the head is attached. Display 0's alone: the heads by display
	// (heads[0] unused; each retained, under interruptLock), the displays driven (displayCount: 1
	// without MULTI_DISPLAY, the device's count with it, fixed at the start's first DISPLAYS
	// answer), and whether the host took MULTI_DISPLAY. A head shares display 0's stateLock,
	// interruptLock and presentsLock, and frees none of them.
	ReimsGraphics *device;
	ReimsGraphics *heads[RGFX_DISPLAYS_MAX];
	UInt32 displayCount;
	bool multiDisplayTaken;
	// Display 0's alone: the cursor's one slot (RgfxCursorSlot.hpp; design.md, "One cursor slot")
	// and each display's image, null where its framebuffer has not started or stops. Under
	// cursorLock, which is held across a copy and a post and never across a wait: the work loop
	// takes it.
	IOLock *cursorLock;
	RgfxCursorSlot<RgfxSetCursor, RGFX_DISPLAYS_MAX> cursorSlot;
	UInt8 *cursorImages[RGFX_DISPLAYS_MAX];
	// This display's image, kCursorSlot bytes, from its first start to its free; made and shown
	// to display 0's framebuffer (`cursorImages`) at the start, and taken from it at the stop.
	UInt8 *cursorBuffer;
	bool startCursorImage();
	void stopCursorImage();
	// The host refused this display's last image: written by the work loop, taken by the next swap
	// on arm64, which sets it again.
	bool cursorRefused;

	// The guest's own mouse, which the host's POINTER_MOTION drives (RgfxPointerDevice.hpp),
	// display 0's alone: whether the host took POINTER_MOTION, set at the start's features; the
	// device, made once the framebuffer has started where it took it (startPointerDevice) and
	// stopped and let go in the stop once the work loop hands it nothing more
	// (stopPointerDevice); and handleEvent's POINTER_MOTION, which hands it the event's reports
	// on the work loop. The device is stored and read atomically: the work loop may take an
	// event while the start makes it.
	bool pointerMotionTaken;
	RgfxPointerDevice *pointerDevice;
	void startPointerDevice();
	void stopPointerDevice();
	void pointerMotion(const volatile UInt8 *payload, UInt32 size);
	// The guest's trackpad (RgfxTrackpadDevice.hpp), on which handleEvent's TOUCHES puts the fingers
	// of a gesture on the host's touchpad, on the work loop. The first TOUCHES has the thread call
	// make it, off the work loop, which its start would hold; the call comes once more, to see
	// whether macOS's driver took it (makeTrackpad). The call is made with the mouse; both go with it.
	RgfxTrackpadDevice *trackpadDevice;
	thread_call_t trackpadCall;
	bool trackpadAsked;
	void pointerTouches(const volatile UInt8 *payload, UInt32 size);
	void nameScrollDevices(bool trackpad);
	static void makeTrackpad(thread_call_param_t framebuffer, thread_call_param_t);
	// The host's battery (RgfxBattery.hpp), display 0's alone: what the host said of it last, which
	// handleEvent's BATTERY stores on the work loop; the thread call that has macOS told, off the
	// work loop, made before the driver is ready; and the power source, which the first battery
	// publishes and only the call touches until the stop has waited for it.
	RgfxBatteryWord batteryWord;
	thread_call_t batteryCall;
	RgfxBatterySource *batterySource;
	// The thread call's own: how often it still runs with no word of the host's (kRgfxBatteryLooks).
	uint32_t batteryLooks;
	// Display 0 stops, and the thread call enters itself no more.
	bool batteryStops;
	void startBattery();
	void stopBattery();
	void batteryTold(const volatile UInt8 *payload, UInt32 size);
	static void showBattery(thread_call_param_t framebuffer, thread_call_param_t);
	// The x86-64 kext's precise scroller beside the mouse (RgfxPointerDevice.hpp), made and
	// stopped with it and stored as it is, and null in the arm64e kext; and handleEvent's SCROLL and SCROLL_STEP, which hand
	// the mouse the event's notches, whole or to glide, and the scroller its distance, on the work
	// loop: the host sends them once the start has named the two (SCROLL_DEVICES, design.md
	// "Scrolling"). A glide steps at display 0's VBLANKs, which the work loop asks for
	// while one is under way (serviceDisplay).
	RgfxPointerDevice *scrollerDevice;
	void pointerScroll(const volatile UInt8 *payload, UInt32 size, bool step);
	bool pointerGlides();
	void pointerGlide();
	void endPointerGlide();
#if defined(__x86_64__)
	// The hidden cursor's place (RgfxHiddenCursor.hpp, ReimsGraphicsPointer.cpp), display 0's
	// alone: each driven display's cursor as the last MOVE_CURSOR of it left it and the place of
	// its hidden cursor last reported (hiddenCursors, by drivenIndex), and the looks at them
	// (hiddenWatch), under hiddenLock, which each framebuffer's setCursorState holds across its
	// post of MOVE_CURSOR; the thread call that looks, every kRgfxHiddenPollNs while a
	// POINTER_LOOK is recent (pointerLook, from handleEvent); and whether the host was told the
	// kext reports them (HIDDEN_PLACES, after each start). The lock is made in the start and freed
	// with the framebuffer; the call is made in the start (startPointer), and waited for and let
	// go once the work loop can start it no more (freePointer).
	IOSimpleLock *hiddenLock;
	RgfxHiddenCursor hiddenCursors[RGFX_DISPLAYS_MAX];
	RgfxHiddenWatch hiddenWatch;
	thread_call_t hiddenCall;
	void pointerLook(const volatile UInt8 *payload, UInt32 size);
	static void lookAtHiddenCursor(thread_call_param_t self, thread_call_param_t);
	// This framebuffer's shared cursor state's place, as WindowServer last wrote it.
	RgfxSharedCursorAt sharedCursorAt() const;
	// Whether the scanout's room may hold what an owner drew, for a new owner's open to zero
	// (RgfxScanoutOwner.hpp, newUserClient): marked by each listing that has the display plugged
	// in (takeListing), under stateLock.
	RgfxRoomWrites roomWrites;
#endif
	// The kext's VideoToolbox service (RgfxVtService.hpp), display 0's alone: whether the
	// host took VT_MESSAGES, set at the start's features; the service, published once the
	// framebuffer has started where it took it and the caps list a decoder (startVtService), and
	// stopped in the stop once the work loop hands it nothing more (stopVtService); and
	// handleEvent's VT_MESSAGE, which hands it the host's message on the work loop. The service
	// is stored and read atomically, as the mouse is.
	bool vtMessagesTaken;
	AppleVideoToolboxParavirtualizationDriver *vtService;
	void startVtService();
	void stopVtService();
	void vtMessage(const volatile UInt8 *payload, UInt32 size);
	// The VideoToolbox ring (RGFX_FEATURE_VT_RING, RgfxVtRing.hpp): the count the work loop has
	// taken it through, read from its header at the start as the control rings' counts are; and
	// handleEvent's VT_RING, which takes it through the event's count on the work loop, handing
	// each message to vtMessage as a VT_MESSAGE event's.
	UInt64 vtConsumed;
	void vtRing(const volatile UInt8 *payload, UInt32 size);

	// The boot screen the scanout holds until clearBootScreen: the boot framebuffer the OS had at
	// the start (publishBootConsole); the largest span a mode's scanout has had (setScanout, under
	// stateLock); the seqno of the latest present of a surface before the clear, which tryPost
	// writes before the host sees the present; and whether it was cleared (the work loop's).
	RgfxBootConsole bootConsole;
	UInt64 largestScanout;
	UInt64 bootScreenSeqno;
	bool bootScreenCleared;
	// The picture in it, and the rows it has there (under stateLock).
	RgfxBootPicture bootPicture;

	// The host's pointer over another display (POINTER_OVER, ReimsGraphicsPointer.cpp), display
	// 0's alone: the latest display, point and buttons the work loop took, under interruptLock,
	// and the thread call that moves the cursor there, off the work loop, as IOHIDSystem's
	// command gate may wait. Made in the start (startPointer), and waited for and let go once the
	// work loop can ask for it no more (freePointer).
	RgfxPointerAt pointerAt;
	thread_call_t pointerCall;
	bool startPointer();
	void freePointer();
	void pointerOver(const volatile UInt8 *payload, UInt32 size);
	// The host asked the guest to shut down (RGFX_EVT_STOP_REQUEST): publishes, once a boot, the
	// service RgfxGate's launchd job matches (RgfxStopRequest.hpp).
	void stopRequested();
	// The VM was suspended and has come back (RGFX_EVT_RESUMED): the guest's wall clock is set
	// from the machine's (RgfxResumed.hpp).
	void resumed();
	static void movePointer(thread_call_param_t self, thread_call_param_t);
	// Each driven display's rectangle in WindowServer's global space that the host may be told,
	// by display id (`placed`): on x86-64 each framebuffer's bounding rectangle, where WindowServer
	// placed it; on arm64 each one a landing of the cursor confirmed (RgfxDisplayPlaces.hpp).
	// Display 0's.
	void displayPlaces(RgfxGlobalRect *rects, bool *placed);

	// Each display's rectangle in the global space, told the host (DISPLAY_BOUNDS,
	// RgfxDisplayBounds.hpp), display 0's alone: whether the host took DISPLAY_BOUNDS with
	// POINTER_OVER and MULTI_DISPLAY, set at the start's features, and the rectangles it was
	// told, under interruptLock, forgotten at each start. tellBounds, from any display's move of
	// the cursor, posts each driven display's that changed. Never blocks.
	bool displayBoundsTaken;
	RgfxBoundsTold boundsTold;
	void tellBounds();
	void tellPlaces(const RgfxGlobalRect *rects, const bool *placed);
#if defined(__arm64e__)
	// The arm64 crossing (ReimsGraphicsPointer.cpp, RgfxDisplayPlaces.hpp), display 0's alone,
	// under interruptLock: each display's place as the cursor's landings showed it, the crossing
	// under way, and the count of POINTER_OVERs the work loop took (pointerTold), when it took the
	// last (pointerToldAt, after the host's hold began), and of those the thread call began a
	// crossing for (pointerCrossed), which is dated from pointerToldAt. landingCall gives up a
	// post's landing after kRgfxLandingWaitNs. cursorLanded takes each display's MOVE_CURSOR that shows the
	// cursor, from the swap, in the class's gate. Crossings that ended with the cursor elsewhere
	// are counted (crossingsMissed), the first logged. cursorMoves counts the MOVE_CURSORs every
	// display posted (each display's last numbered in its mobileCursor.seq), so a post's deadline
	// tells the cursor shown after the post from the cursor shown before it (crossing.postSeq).
	RgfxDisplayPlaces places;
	RgfxCrossing crossing;
	UInt64 pointerTold;
	UInt64 pointerToldAt;
	UInt64 pointerCrossed;
	UInt64 cursorMoves;
	UInt32 crossingsMissed;
	thread_call_t landingCall;
	static void landingWaited(thread_call_param_t self, thread_call_param_t);
	void crossingMissed(UInt32 display, UInt32 posts);
	void cursorLanded(UInt32 display, int32_t x, int32_t y);
#endif

#if defined(__arm64e__)
	// The arm64e front end's (ReimsGraphicsMobile.cpp): set up in start before the class's own
	// start, which it is the pipe client of, and let go in stop. The present of the latest swap's
	// surface waits for its answer; the transactions it posts are numbered from 1.
	bool startMobile();
	void stopMobile();
	// The display as IOMobileFramebuffer.framework finds it: its node in the device tree
	// (attachMobileNode, detachMobileNode) and the properties it reads of the framebuffer
	// (publishMobileDisplay).
	void attachMobileNode();
	void detachMobileNode();
	void publishMobileDisplay(uint32_t withheld = 0);
	void publishMobileModes(uint32_t withheld);
	// Shows the mode of a published colour and timing ID (set_digital_out_mode), and writes its
	// size where the class reads it; kIOReturnUnsupported for a pair it does not publish.
	IOReturn setMobileMode(uint32_t colorId, uint32_t timingId, Mode *mode);
	static void mobileVblank(OSObject *client, UInt64 count, UInt64 time, UInt64 next);
	static void mobilePresented(OSObject *client, UInt64 seqno, UInt32 status, UInt64 time);
	// The swaps (ReimsGraphicsMobile.cpp, swap_begin_gated): the next one begun, and the swap
	// whose surface the display is to show completed once the host answers its present, both in
	// the class's gate.
	void beginMobileSwaps();
	void completeMobileSwap();
	static void mobileSwapAnswered(OSObject *owner, IOInterruptEventSource *sender, int count);
	bool mobilePipe;
	// The display's node under /arm-io in the device tree (retained): the firmware's, or one start
	// attached (mobileNodeAttached), which stop detaches.
	IORegistryEntry *mobileNode;
	bool mobileNodeAttached;
	// Whether start_hardware joined power management, which stop_hardware_gated leaves.
	bool mobilePowerJoined;
	// The latest present's seqno, written before the host can answer it; the refresh its answer
	// came in (mach_absolute_time's, 0 until it comes) and the display's period then (its ticks),
	// which the swap's completion takes; and that swap's presentation time as its frame info
	// carries it (mach_continuous_time's, 0 where it showed nothing), which mobileFrameClock gives
	// (RgfxLegacySwapInfo.hpp), in the class's gate.
	UInt64 mobilePresentSeqno;
	UInt64 mobileShownAt;
	UInt64 mobileShownPeriod;
	UInt64 mobilePresentedAt;
	RgfxFrameInfoClock mobileFrameClock;
	UInt32 mobileTransaction;
	// The release's swap queue (RgfxLegacySwapLayout.hpp), null where the class's size is no
	// release's; the swap whose present waits for its answer, null where none does; and the event
	// source on the class's work loop (retained, with the work loop) that the answer signals.
	const RgfxLegacySwapLayout *mobileSwapLayout;
	void *mobileSwapShowing;
	// Whether the device sends the display's VBLANKs (RgfxVblankRest.hpp), under interruptLock with
	// the pipe's registration for them, which follows it. wakeMobileVblanks turns them on, ahead of
	// any present posted after it, `presents` where a swap's present follows.
	RgfxVblankRest mobileVblanks;
	void wakeMobileVblanks(bool presents);
	void restMobileVblanks();
	IOInterruptEventSource *mobileSwapAnswer;
	IOWorkLoop *mobileSwapLoop;
	// What the swaps did over the minute now running, logged once it is over (RgfxSwapRate.hpp),
	// and a minute in mach_absolute_time's ticks.
	RgfxSwapRate mobileSwapRate;
	UInt64 mobileSwapRateWindow;
	void noteMobileSwapRate(UInt64 now);
	// The swap-info records notify_swap_done_gated keeps while the class holds them
	// (RgfxLegacySwapInfo.hpp), in the class's gate.
	RgfxSwapInfoKept mobileSwapInfoKept;
	// The cursor a swap's layer 1 gives (RgfxMobileCursor.hpp): shown, moved or hidden in the
	// class's gate, as the swap begins (beginMobileSwaps). True where layer 1's surface has no
	// image, which the swap then shows in place of layer 0's.
	bool showMobileCursor(OSObject *surface, int32_t x, int32_t y);
	IOReturn setMobileCursorImage(OSObject *surface, const RgfxMobileCursorImage &image);
	bool postMobileCursorMove(int32_t x, int32_t y, bool visible);
	void postMobileCursorColor();
	void showUserCurve(const RgfxColorEntry *curve, UInt32 count);
	RgfxMobileCursor mobileCursor;
	// A change of the device's modes for the display (parseDisplays), taken to the processes as
	// the paravirtual display takes its host's (mobileDisplayChanged): owed from the list that
	// brought it until a refresh's answer, or the end of the class's start, takes it.
	RgfxModesChange mobileChange;
	// The thread call that republishes the display and tells the processes, off the device's work
	// loop, whose answers its mode set waits for: made in startMobile, waited for in stopMobile,
	// and let go once the work loop can ask for it no more (freeMobileChanges).
	thread_call_t mobileChangeCall;
	static void mobileDisplayChanged(thread_call_param_t self, thread_call_param_t);
	void freeMobileChanges();
	void republishMobileDisplay();
	// Whether the display last told the class's hot-plug clients it is plugged in (hotPlug_notify),
	// as the paravirtual display records it; and the timing the display shows (setMobileMode).
	bool mobileHotPlugged;
	// The hot-plug notices an only display tells a change by (republishMobileDisplay), under
	// stateLock, and the counts of them that were logged.
	RgfxPlugNotices mobilePlug;
	uint32_t mobilePlugAgain;
	uint32_t mobilePlugUntaken;
	void callMobileChangeIn(uint32_t milliseconds);
	uint32_t mobileTimingId;
	// The scale the display was last published at.
	UInt32 mobileScale;
	// The ICC pairs set_block holds (RgfxMobileICC.hpp), the framebuffer's own, under
	// mobileICCLock: both allocated in startMobile and let go in free; null where they could not
	// be, and then every block is refused.
	RgfxICCState *mobileICC;
	IOLock *mobileICCLock;
	// The registrations display 0's start holds while it starts the heads (RgfxRegisterHold.hpp),
	// display 0's alone, under stateLock: holdRegistration records display `display`'s where the
	// hold is open, and answers whether it did; releaseRegistrations ends the hold and registers
	// what it held, display 0's service first, then the heads' by display. With no lock held.
	RgfxRegisterHold registerHold;
	bool holdRegistration(UInt32 display, IOOptionBits options);
	void releaseRegistrations();
	// What the release hands its thread call (registerCall, display 0's, made in start): the
	// displays released and their options, and the window from the release until their services
	// have matched (RgfxRegisterWindow), under registerLock, which waitRegistrations and
	// registerReleased sleep on. registerReleased registers them one at a time, each once a
	// process has taken the one before, then closes the window. With no thread call, the release
	// registers them itself, with no window.
	IOLock *registerLock;
	thread_call_t registerCall;
	uint32_t releasedDisplays;
	uint32_t releasedOptions[RGFX_DISPLAYS_MAX];
	RgfxRegisterWindow registerWindow;
	static void registrationsReleased(thread_call_param_t self, thread_call_param_t);
	void registerReleased();
	void waitRegistrations(UInt32 display);
	void freeRegistrations();
	// The WindowServer that runs before the services register, and the looks at whether it gave up
	// on the displays (RgfxLateDisplays.hpp), display 0's alone: noteWindowServer finds it, before
	// the class's start registers any; watchWindowServer asks for the first look, once they have
	// registered. lateDisplays is the start's until then, and the thread call's from there.
	RgfxLateDisplays lateDisplays;
	thread_call_t lateCall;
	void noteWindowServer();
	void watchWindowServer();
	static void lateDisplaysDue(thread_call_param_t self, thread_call_param_t);
	bool displayOpen();
	// The displays whose node the firmware placed under /arm-io, counted from display 0 to the
	// first without one (countMobileNodes, as display 0's start takes the device): MULTI_DISPLAY
	// is taken only where display 1 has one (RgfxFeatures.hpp), and only displays with one get a
	// framebuffer (rgfxFramebuffersOf). Display 0's alone.
	static UInt32 countMobileNodes();
	UInt32 mobileNodes;
#endif

	bool ready;
	// start's and stop's alone: whether start reset the device to take it. Only a device taken is
	// reset when the kext lets it go; one refused before stays as the firmware left it.
	bool taken;
	// hasStarted's: set as start calls the class's start, cleared where the start fails and as
	// stop begins.
	bool started;
};

#endif // REIMS_GRAPHICS_HPP_
