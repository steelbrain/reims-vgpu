// One connection for the foreground Aqua session. The workspace notifications
// run on the main thread. A private queue serialises the pasteboard and all
// client calls except Wait, which sleeps on a thread of its own.
#import <CoreGraphics/CGSession.h>
#import <IOKit/IOKitLib.h>

#include "Pasteboard.hpp"

#include <atomic>
#include <unistd.h>

using namespace clipboard;

namespace {

bool switchedOut()
{
	CFDictionaryRef session = CGSessionCopyCurrentDictionary();
	if (!session)
		return false;
	bool away = CFDictionaryGetValue(session, kCGSessionOnConsoleKey) == kCFBooleanFalse;
	CFRelease(session);
	return away;
}

struct Port {
	io_connect_t connection;
	const std::atomic<uint64_t> &revision;
	uint64_t opened;

	bool live() const { return revision.load() == opened; }

	bool current(const RgfxClipboard &event) const
	{
		return live() && IOConnectCallStructMethod(connection, kRgfxClipboardValidate,
		                                            &event, sizeof(event), nullptr, nullptr) == KERN_SUCCESS;
	}

	Result read(const RgfxClipboard &event, uint8_t *bytes)
	{
		size_t size = event.length;
		kern_return_t kr = IOConnectCallStructMethod(connection, kRgfxClipboardRead, &event,
		                                              sizeof(event), bytes, &size);
		if (kr == kIOReturnAborted)
			return Result::cancelled;
		return kr == KERN_SUCCESS && size == event.length ? Result::done : Result::reconnect;
	}

	Result send(const RgfxClipboard &message, const uint8_t *data)
	{
		Bytes packet(sizeof(message) + message.length);
		memcpy(packet.data(), &message, sizeof(message));
		if (message.length)
			memcpy(packet.data() + sizeof(message), data, message.length);
		// The host queue can be full while it publishes an earlier copy. Retry
		// only the refused chunk, for at most a fraction of the transfer timeout.
		for (unsigned attempt = 0; attempt < 12; ++attempt) {
			if (!live())
				return Result::cancelled;
			kern_return_t kr = IOConnectCallStructMethod(connection, kRgfxClipboardSend,
			                                              packet.data(), packet.size(), nullptr, nullptr);
			if (kr == KERN_SUCCESS)
				return Result::done;
			if (kr == kIOReturnAborted)
				return Result::cancelled;
			if (kr != kIOReturnBusy)
				break;
			usleep(1000u << std::min(attempt, 4u));
		}
		return Result::reconnect;
	}
};

} // namespace

@interface ReimsAgent : NSObject <NSApplicationDelegate> {
	BOOL _console, _launched;
	std::atomic<uint64_t> _revision;
	dispatch_queue_t _queue;
	// Only the private queue accesses the fields below.
	BOOL _eligible, _waiting;
	uint64_t _opened;
	io_connect_t _connection;
	IONotificationPortRef _notifications;
	io_iterator_t _matches;
	dispatch_source_t _timer;
	Session _session;
}
- (void)connect;
@end

// Draining the iterator arms the next notification. The first drain also
// handles an accelerator registered just before the subscription.
static void matched(void *context, io_iterator_t matches)
{
	bool found = false;
	while (io_service_t service = IOIteratorNext(matches)) {
		IOObjectRelease(service);
		found = true;
	}
	if (found)
		[(__bridge ReimsAgent *)context connect];
}

@implementation ReimsAgent

- (instancetype)init
{
	if ((self = [super init])) {
		_revision.store(0);
		_queue = dispatch_queue_create("org.reims.ReimsIntegrationAgent.clipboard", DISPATCH_QUEUE_SERIAL);
		// For an agent launched in an inactive session, AppKit sends the resign
		// notification before applicationDidFinishLaunching.
		_console = YES;
		NSNotificationCenter *center = NSWorkspace.sharedWorkspace.notificationCenter;
		[center addObserver:self selector:@selector(sessionChanged:)
		              name:NSWorkspaceSessionDidResignActiveNotification object:nil];
		[center addObserver:self selector:@selector(sessionChanged:)
		              name:NSWorkspaceSessionDidBecomeActiveNotification object:nil];
	}
	return self;
}

- (void)applicationDidFinishLaunching:(NSNotification *)note
{
	_launched = YES;
	[self updateConsole];
}

- (void)sessionChanged:(NSNotification *)note
{
	_console = [note.name isEqualToString:NSWorkspaceSessionDidBecomeActiveNotification];
	if (_launched)
		[self updateConsole];
}

- (void)updateConsole
{
	BOOL eligible = _console;
	uint64_t revision = ++_revision;
	dispatch_async(_queue, ^{
		[self close];
		self->_eligible = eligible;
		self->_opened = revision;
		[self connect];
	});
}

- (void)stopPolling
{
	if (_timer) {
		dispatch_source_cancel(_timer);
		_timer = nil;
	}
}

- (void)close
{
	[self stopPolling];
	_session = {};
	if (_connection) {
		IOServiceClose(_connection); // wakes Wait
		_connection = IO_OBJECT_NULL;
	}
}

- (void)reconnect
{
	[self close];
	uint64_t opened = _opened;
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), _queue, ^{
		if (self->_opened == opened)
			[self connect];
	});
}

- (void)waitForService
{
	if (_matches)
		return;
	if (!_notifications) {
		_notifications = IONotificationPortCreate(MACH_PORT_NULL);
		if (!_notifications) {
			[self reconnect];
			return;
		}
		IONotificationPortSetDispatchQueue(_notifications, _queue);
	}
	kern_return_t kr = IOServiceAddMatchingNotification(
	    _notifications, kIOFirstMatchNotification, IOServiceMatching("RgfxAccelerator"),
	    matched, (__bridge void *)self, &_matches);
	if (kr == KERN_SUCCESS)
		matched((__bridge void *)self, _matches);
	else
		[self reconnect];
}

- (void)connect
{
	// Never reuse a port name until the last waiter has returned.
	if (!_eligible || _opened != _revision.load() || _connection || _waiting)
		return;
	if (switchedOut()) {
		[self reconnect];
		return;
	}
	io_service_t service =
	    IOServiceGetMatchingService(MACH_PORT_NULL, IOServiceMatching("RgfxAccelerator"));
	if (!service) {
		[self waitForService];
		return;
	}
	io_connect_t connection = IO_OBJECT_NULL;
	kern_return_t kr = IOServiceOpen(service, mach_task_self(), kRgfxClipboardClient, &connection);
	IOObjectRelease(service);
	if (kr != KERN_SUCCESS) {
		if (kr != kIOReturnUnsupported)
			[self reconnect];
		return;
	}
	// Keep the port name reserved even when close races the next Wait.
	// IOServiceClose must still run immediately to wake an outstanding Wait.
	if (IOConnectAddRef(connection) != KERN_SUCCESS) {
		IOServiceClose(connection);
		[self reconnect];
		return;
	}
	_connection = connection;
	_session.generation = NSPasteboard.generalPasteboard.changeCount;
	_waiting = YES;
	[NSThread detachNewThreadWithBlock:^{
		[self waitForEvents:connection];
		// The service may have converted the extra send right to a dead name.
		if (IOConnectRelease(connection) == KERN_INVALID_RIGHT)
			mach_port_deallocate(mach_task_self(), connection);
	}];
}

- (void)waitForEvents:(io_connect_t)connection
{
	for (;;) {
		RgfxClipboard event = {};
		size_t size = sizeof(event);
		kern_return_t kr = IOConnectCallStructMethod(connection, kRgfxClipboardWait, nullptr, 0,
		                                              &event, &size);
		__block BOOL again = NO;
		dispatch_sync(_queue, ^{
			@autoreleasepool {
				if (!self->_connection) {
					self->_waiting = NO;
					[self connect];
					return;
				}
				if (kr != KERN_SUCCESS || size != sizeof(event) ||
				    event.version != RGFX_CLIPBOARD_VERSION || ![self handle:event]) {
					self->_waiting = NO;
					[self reconnect];
					return;
				}
				again = YES;
			}
		});
		if (!again)
			return;
	}
}

- (BOOL)handle:(const RgfxClipboard &)event
{
	Port port{_connection, _revision, _opened};
	if (!port.live())
		return NO;
	if (event.operation == RGFX_CLIPBOARD_SET) {
		bool cancelled = false;
		Result result = _session.receive(event, port, [&](const Bytes &bytes, int64_t &generation) {
			return publish(bytes, generation, [&] {
				cancelled = !port.current(event);
				return !cancelled;
			});
		});
		return cancelled || result != Result::reconnect;
	}
	if (event.operation != RGFX_CLIPBOARD_ACTIVE || event.active > 1)
		return NO;
	[self stopPolling];
	int64_t current = event.active ? NSPasteboard.generalPasteboard.changeCount : 0;
	if (_session.activate(event, current))
		return [self observe];
	if (_session.active) {
		_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, _queue);
		constexpr uint64_t period = 100 * NSEC_PER_MSEC;
		dispatch_source_set_timer(_timer, dispatch_time(DISPATCH_TIME_NOW, period), period, 0);
		__weak ReimsAgent *weak = self;
		dispatch_source_set_event_handler(_timer, ^{
			@autoreleasepool {
				ReimsAgent *agent = weak;
				if (agent && agent->_session.active && ![agent observe])
					[agent close]; // Wait returns and reconnects.
			}
		});
		dispatch_resume(_timer);
	}
	return YES;
}

- (BOOL)observe
{
	Port port{_connection, _revision, _opened};
	if (!port.live())
		return YES;
	NSPasteboard *board = NSPasteboard.generalPasteboard;
	NSInteger count = board.changeCount;
	if (!_session.changed(count))
		return YES;
	Item item;
	bool supported = collect(board.pasteboardItems, item);
	if (board.changeCount != count)
		return YES;
	if (!supported) {
		_session.generation = count;
		return YES;
	}
	return _session.push(item, count, port) != Result::reconnect;
}

@end

int main()
{
	@autoreleasepool {
		NSApplication *app = NSApplication.sharedApplication;
		[app setActivationPolicy:NSApplicationActivationPolicyProhibited];
		__attribute__((objc_precise_lifetime)) ReimsAgent *agent = [ReimsAgent new];
		app.delegate = agent;
		[app run];
	}
	return 0;
}
