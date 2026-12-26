/*
 * RgfxSharedEvent: the reims-graphics bundle's MTLSharedEvent wrapper (sync slice).
 * A shared event is a CPU/GPU-shared counter: encoders signal and wait on it on the
 * GPU timeline, and the CPU reads/sets its `signaledValue` and registers listeners
 * that fire when it reaches a value. Like RgfxEvent it carries its `rgfxObjId` (the
 * encoders slice names it on the wire) plus the base `label`.
 *
 * Created by `+sharedEventWithInitialValue:device:serializer:`, which routes an
 * RGFX_CMD_SHARED_EVENT_CREATE (carrying the initial value) through the serialiser
 * and wraps the result. The device category `newSharedEvent` (RgfxMetalDevice+Sync)
 * forwards to it with an initial value of 0.
 *
 * THE VALUE LIVES HOST-SIDE. The host's event is the one command buffers wait on and
 * signal (RGFX_OP_WAIT_EVENT / RGFX_OP_SIGNAL_EVENT). This process keeps the value as it
 * knows it: a CPU set goes to the host (RGFX_CMD_SHARED_EVENT_SET_VALUE) and raises it
 * here, and a command buffer's signal raises it once the host posts RGFX_EVT_EVENT_SIGNALLED:
 * as the host's event reaches the value where the buffer has work after the signal, else when
 * the buffer finishes, and ahead of its completion. It only rises, as Metal's does. The
 * notifyListener blocks fire on their listener's queue with the value they were registered
 * at, as Metal's do.
 *
 * ACROSS PROCESSES (design.md, "Shared events across processes"). Where the kext and the host
 * carry shared events' ports (the serializer's sharer, RgfxSerializer::setEventSharer), the
 * event's eventPort is a port that names its host event (asked once, at the first eventPort or
 * handle): where the kext names events by token, the Mach port of the event's token
 * (RgfxNewSharedEventToken), else a connection of the kext's, whose send right the kernel makes
 * immovable, so it reaches no other process. Its handle is Metal's own MTLSharedEventHandle over
 * it, which NSXPC carries to another process, and the device makes an event from either
 * (+sharedEventFromPort:label:device:serializer:reader:): the same host event, which both processes'
 * command buffers signal and wait on, its values from the other process's signals and sets
 * posted here as the host learns of them. An event made here from a port this process's own
 * event gave is that event's alias, every call of which is the event's, so each reads what the
 * other sets at once, as Metal's two do (measured, oracle_events values). It codes only through
 * an NSXPCCoder, as Metal's does: through its handle.
 *
 * Our own ObjC++: it conforms to the real MTLSharedEvent protocol but subclasses
 * only NSObject (via RgfxResource), so it instantiates and is unit-tested on the
 * Mac.
 */

#ifndef RGFX_SHARED_EVENT_H_
#define RGFX_SHARED_EVENT_H_

#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
class RgfxSerializer;
class RgfxReplyReader;
#endif

NS_ASSUME_NONNULL_BEGIN

/// A shared event's token, where the kext names events by token
/// (kRgfxKextFeatureSharedEventTokens, RgfxUserClientABI.hpp): an IOSurface of one page that
/// holds nothing, which the kext names the event by, and whose Mach port
/// (IOSurfaceCreateMachPort) is the event's eventPort. A connection's send right, which the
/// kernel makes immovable, ends its sender with EXC_GUARD (kGUARD_EXC_IMMOVABLE) at a Mach
/// message, XPC's among them (measured on a macOS 26.7.2 guest: oracle_events' spawn, kill and
/// xpc.service); the token's port crosses, and the process it reaches finds the token by it
/// (IOSurfaceLookupFromMachPort), which is what lets the kext make that process's event of it.
/// Retained, or NULL where IOSurface made none.
IOSurfaceRef _Nullable RgfxNewSharedEventToken(void) CF_RETURNS_RETAINED;

#ifdef __cplusplus
/// The kext's two calls of a token-named shared event, as the device makes them on the
/// accelerator's client (kRgfxAccelMethodSharedEventTokenExport and Import, RgfxUserClientABI.hpp;
/// RgfxMetalDevice.mm), with `context`; the shell tests give fakes. Each answers the call's
/// kern_return_t and the device's status in `*status` (RGFX_STATUS_OK where it took the call), the
/// import also the event's value in `*value`. `listenQueue` answers the device's queue that takes
/// the values other processes give its events, made at its first ask (0 where none was made).
struct RgfxEventTokenCalls {
	void *context;
	kern_return_t (*exportToken)(void *context, uint64_t event, uint64_t listen, uint32_t surfaceId,
	                             uint64_t *status);
	kern_return_t (*importToken)(void *context, uint64_t event, uint64_t listen, uint32_t surfaceId,
	                             uint64_t *status, uint64_t *value);
	uint64_t (*listenQueue)(void *context);
};

/// The port of shared event `event` where the kext names events by token: the Mach port of a new
/// token of its (RgfxNewSharedEventToken), which `calls` has the kext name the event by, its values
/// from other processes going to the listen queue `listen`. The process holds the token for the
/// event the port is given to: its reference stays until that event goes, whose dealloc lets go of
/// its send reference of the port first and of the token then, so that the kext, told as the
/// token's last client goes, finds no port of it left where none other is held, and lets the name
/// go at once (design.md, "Shared events across processes"). MACH_PORT_NULL, nothing held, where
/// the kext or the device refused it.
mach_port_t RgfxShareEventByToken(const RgfxEventTokenCalls *calls, uint64_t event,
                                  uint64_t listen);

/// The process's new shared event `event` made of the event the token behind `port` names: the
/// token found by the port (IOSurfaceLookupFromMachPort), then the listen queue asked
/// (`calls->listenQueue`), so a port that is no token's makes none, and the token imported, its
/// values from the other holders going to that queue, its value in `*value`; the token held for the
/// event of the port, as an export's is. False, nothing asked or held, where the port is no
/// IOSurface's; false, nothing held, where no listen queue was made or the kext or the device made
/// nothing.
bool RgfxTakeEventByToken(const RgfxEventTokenCalls *calls, mach_port_t port, uint64_t event,
                          uint64_t *value);

/// Whether this process holds a token for the event of port `port` (RgfxShareEventByToken,
/// RgfxTakeEventByToken), let go of as that event goes.
bool RgfxHoldsSharedEventToken(mach_port_t port);
#endif

@interface RgfxSharedEvent : RgfxResource <MTLSharedEvent, NSSecureCoding>

/// Creates a shared event starting at `initialValue`, serialising an
/// RGFX_CMD_SHARED_EVENT_CREATE through `serializer` (which picks the objId) and
/// seeding the value. `device` is the owning shell (nil in a unit
/// test). Returns nil if `serializer` is null (a shared event must have a route).
+ (nullable instancetype)sharedEventWithInitialValue:(uint64_t)initialValue
                                             device:(nullable id<MTLDevice>)device
                                         serializer:(nullable RgfxSerializer *)serializer;

/// The shared event the device's `newSharedEventWithOptions:` (SPI) answers: one of the form
/// without options for options 0 and 1, and nil for any other, as the AMD 5300M and the Intel 630
/// answer (measured under macOS 26.7.1, oracle_bundle events: options 2, 3, 4, 8 and 16 nil).
/// What the options mean no header states.
+ (nullable instancetype)sharedEventWithOptions:(NSInteger)options
                                         device:(nullable id<MTLDevice>)device
                                     serializer:(nullable RgfxSerializer *)serializer;

/// The shared event the device's newSharedEventWithMachPort: and newSharedEventWithHandle:
/// answer, made from `port`, a send right the caller holds, and labelled `label` (a handle's;
/// nil for a port): this process's own event's alias where one of its events gave the port, else
/// a new event of the host event the port names, at its value. nil, the port's references as they
/// were, for MACH_PORT_NULL, a dead name, a port this process receives, and a port that names no
/// shared event, as Metal's answers are (measured, oracle_events machport.*). The event holds a
/// send reference of the port of its own, let go at its dealloc, as Metal's does. A new one is
/// registered with `reader` (-rgfxRegisterWithReplyReader:) with no signal of the host's lost
/// since the import (RgfxReplyReader::beginEventImport); an alias needs none.
+ (nullable instancetype)sharedEventFromPort:(mach_port_t)port
                                       label:(nullable NSString *)label
                                      device:(nullable id<MTLDevice>)device
                                  serializer:(nullable RgfxSerializer *)serializer
                                      reader:(nullable RgfxReplyReader *)reader;

/// The same with no reader, whose event hears nothing of the host's: a unit test's.
+ (nullable instancetype)sharedEventFromPort:(mach_port_t)port
                                       label:(nullable NSString *)label
                                      device:(nullable id<MTLDevice>)device
                                  serializer:(nullable RgfxSerializer *)serializer;

/// Whether the event is another of this process's events' alias.
@property(nonatomic, readonly) BOOL rgfxIsAlias;

/// Metal's eventPort (SPI): the port of the token that names the event, asked of the kext at the
/// first ask and the same name at each; MACH_PORT_NULL where the device carries no events across
/// processes or the kext refused the port.
- (mach_port_t)eventPort;

/// Registers with `reader` for the host's RGFX_EVT_EVENT_SIGNALLED for this event's
/// obj_id: each one raises the value and fires the notifyListener blocks it reached.
/// The listener is removed on dealloc. The Sync device slice calls this after the create; a unit
/// test calls it directly before feeding the signal.
- (void)rgfxRegisterWithReplyReader:(RgfxReplyReader *)reader;

/// The host's event has reached `value`: this process's value rises to it where it is lower, and
/// the notifyListener blocks it reached fire, each once. The host's EVENT_SIGNALLED calls it, and
/// the completion of a command buffer that waited for the value (RgfxCmdBuffer's rgfxHostDone:).
- (void)rgfxRaiseTo:(uint64_t)value;

@end

NS_ASSUME_NONNULL_END

#endif // RGFX_SHARED_EVENT_H_
