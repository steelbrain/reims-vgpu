// A console user's one clipboard connection. Wait holds no lock over sleep. Send
// waits for COMPLETE before another writer can reuse the PUSH area. The completion
// ring's work loop only takes stateLock, never clipboardLock.
#include "RgfxClipboardUserClient.hpp"

#include <IOKit/IOKitKeys.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <kern/task.h>
#include <kern/task_ref.h>

#include "ReimsGraphics.hpp"
#include "RgfxAccelerator.hpp"

#define super IOUserClient
OSDefineMetaClassAndStructors(RgfxClipboardUserClient, IOUserClient);

namespace {
IOReturn postClipboard(ReimsGraphics *display, const RgfxClipboard &command)
{
	RgfxComplete answer = {};
	UInt32 length = 0;
	IOReturn result = display->postLifecycle(RGFX_CMD_CLIPBOARD, &command, sizeof(command),
	                                         RGFX_EVT_COMPLETE, &answer, sizeof(answer),
	                                         &length, nullptr, 5000);
	if (result != kIOReturnSuccess)
		return result;
	if (length != sizeof(answer))
		return kIOReturnError;
	if (answer.status == RGFX_STATUS_REFUSED)
		return kIOReturnBusy;
	return answer.status == RGFX_STATUS_OK ? kIOReturnSuccess : kIOReturnError;
}

IOReturn tellClipboard(ReimsGraphics *display, UInt32 operation)
{
	RgfxClipboard command = {};
	command.version = RGFX_CLIPBOARD_VERSION;
	command.operation = operation;
	return postClipboard(display, command);
}

// For a long message IOKit can supply both an inline buffer and a descriptor.
// The descriptor is then the caller's buffer and has its own length.
IOReturn copyOut(IOExternalMethodArguments *a, const void *data, UInt32 size)
{
	if (IOMemoryDescriptor *desc = a->structureOutputDescriptor) {
		IOReturn result = desc->prepare(kIODirectionIn);
		if (result != kIOReturnSuccess)
			return result;
		const bool written = desc->writeBytes(0, data, size) == size;
		desc->complete(kIODirectionIn);
		return written ? kIOReturnSuccess : kIOReturnBadArgument;
	}
	if (!a->structureOutput || a->structureOutputSize != size)
		return kIOReturnBadArgument;
	memcpy(a->structureOutput, data, size);
	return kIOReturnSuccess;
}

UInt64 outputSize(IOExternalMethodArguments *a)
{
	return a->structureOutputDescriptor ? a->structureOutputDescriptorSize : a->structureOutputSize;
}
} // namespace

bool RgfxClipboardUserClient::onConsole() const
{
	// XNU's kIOClientPrivilegeConsoleSession checks the audit session of the
	// user on the console. Its spelling is in IOKitKeysPrivate.h, outside the SDK.
	return clientHasPrivilege(task, "consolesession") == kIOReturnSuccess;
}

bool RgfxClipboardUserClient::initWithTask(task_t owningTask, void *securityID, UInt32 type,
                                           OSDictionary *properties)
{
	if (owningTask != current_task() || type != kRgfxClipboardClient ||
	    !super::initWithTask(owningTask, securityID, type, properties))
		return false;
	task_reference(owningTask);
	task = owningTask;
	// XNU can otherwise take a shared lock for Wait and the exclusive side
	// for IOServiceClose, which must wake that Wait before it can return.
	return onConsole() && setProperty(kIOUserClientDefaultLockingKey, kOSBooleanFalse);
}

bool RgfxClipboardUserClient::start(IOService *provider)
{
	auto *accelerator = OSDynamicCast(RgfxAccelerator, provider);
	if (!accelerator || !super::start(provider))
		return false;
	fb = accelerator->copyFramebuffer();
	if (!fb || !fb->clipboardTaken || !fb->clipboardLock)
		return false;
	IOLockLock(fb->clipboardLock);
	IOLockLock(fb->stateLock);
	RgfxClipboardUserClient *previous = fb->clipboardOwner;
	IOLockUnlock(fb->stateLock);
	// A session switch can beat the old LaunchAgent to its close. An owner's
	// stop takes clipboardLock before releasing it. Resume can revoke ownership
	// while we hold that lock, so check it again at the handover.
	if (previous && !previous->onConsole())
		previous->closeLocked();
	if (fb->clipboardNeedsClose && fb->answers())
		fb->clipboardNeedsClose = tellClipboard(fb, RGFX_CLIPBOARD_CLOSED) != kIOReturnSuccess;
	const bool eligible = !fb->clipboardNeedsClose && onConsole();
	IOLockLock(fb->stateLock);
	bool opened = eligible && fb->answers() && !fb->clipboardOwner;
	if (opened) {
		fb->clipboardMailbox.clear();
		fb->clipboardOwner = this;
	}
	IOLockUnlock(fb->stateLock);
	if (opened) {
		// An ACTIVE can arrive before READY's COMPLETE.
		IOReturn result = tellClipboard(fb, RGFX_CLIPBOARD_READY);
		IOLockLock(fb->stateLock);
		opened = result == kIOReturnSuccess && fb->clipboardOwner == this;
		IOLockUnlock(fb->stateLock);
		if (!opened)
			closeLocked();
	}
	IOLockUnlock(fb->clipboardLock);
	return opened;
}

void RgfxClipboardUserClient::closeLocked()
{
	IOLockLock(fb->stateLock);
	const bool owned = fb->clipboardOwner == this;
	if (owned) {
		fb->clipboardOwner = nullptr;
		fb->clipboardMailbox.clear();
		IOLockWakeup(fb->stateLock, &fb->clipboardMailbox, false);
	}
	IOLockUnlock(fb->stateLock);
	// Drain the previous client's events before granting another client access.
	if (owned && fb->answers())
		fb->clipboardNeedsClose = tellClipboard(fb, RGFX_CLIPBOARD_CLOSED) != kIOReturnSuccess;
}

void RgfxClipboardUserClient::closeClipboard()
{
	if (fb && fb->clipboardLock) {
		IOLockLock(fb->clipboardLock);
		closeLocked();
		IOLockUnlock(fb->clipboardLock);
	}
}

bool RgfxClipboardUserClient::willTerminate(IOService *provider, IOOptionBits options)
{
	closeClipboard();
	return super::willTerminate(provider, options);
}

void RgfxClipboardUserClient::stop(IOService *provider)
{
	closeClipboard();
	super::stop(provider);
}

void RgfxClipboardUserClient::free()
{
	OSSafeReleaseNULL(fb);
	if (task)
		task_deallocate(task);
	super::free();
}

IOReturn RgfxClipboardUserClient::clientClose()
{
	closeClipboard();
	if (!isInactive())
		terminate();
	return kIOReturnSuccess;
}

IOReturn RgfxClipboardUserClient::clientDied()
{
	closeClipboard();
	return super::clientDied();
}

IOReturn RgfxClipboardUserClient::wait(RgfxClipboard &event)
{
	IOLockLock(fb->stateLock);
	IOReturn result = kIOReturnNotOpen;
	while (fb->clipboardOwner == this) {
		if (fb->clipboardMailbox.take(event)) {
			result = kIOReturnSuccess;
			break;
		}
		if (IOLockSleep(fb->stateLock, &fb->clipboardMailbox, THREAD_INTERRUPTIBLE) ==
		    THREAD_INTERRUPTED) {
			result = kIOReturnAborted;
			break;
		}
	}
	IOLockUnlock(fb->stateLock);
	return result;
}

IOReturn RgfxClipboardUserClient::readChunk(const RgfxClipboard &event, void *out)
{
	auto current = [&] {
		IOLockLock(fb->stateLock);
		const bool valid = fb->clipboardOwner == this && fb->clipboardMailbox.readable(event);
		IOLockUnlock(fb->stateLock);
		return valid;
	};
	if (!current())
		return kIOReturnAborted;
	const auto *sequence =
	    reinterpret_cast<const volatile uint64_t *>(fb->ring(RGFX_CLIPBOARD_SEQUENCE_OFFSET));
	const bool copied = rgfxClipboardCopy(sequence, event.sequence, [&] {
		if (out)
			memcpy(out, const_cast<const UInt8 *>(fb->ring(RGFX_CLIPBOARD_SET_OFFSET)), event.length);
	});
	// No caller sees the private copy if either the sequence or the mailbox changed.
	return copied && current() && onConsole() ? kIOReturnSuccess : kIOReturnAborted;
}

IOReturn RgfxClipboardUserClient::send(const RgfxClipboard &command, const UInt8 *bytes)
{
	IOLockLock(fb->clipboardLock);
	IOLockLock(fb->stateLock);
	const bool owned = fb->clipboardOwner == this;
	const bool current = owned && fb->clipboardMailbox.accepts(command);
	IOLockUnlock(fb->stateLock);
	IOReturn result = owned ? kIOReturnAborted : kIOReturnNotOpen;
	if (current && onConsole()) {
		if (command.length)
			memcpy(const_cast<UInt8 *>(fb->ring(RGFX_CLIPBOARD_PUSH_OFFSET)), bytes, command.length);
		result = postClipboard(fb, command);
		if (result == kIOReturnSuccess) {
			IOLockLock(fb->stateLock);
			if (fb->clipboardOwner == this)
				fb->clipboardMailbox.sent(command);
			else
				result = kIOReturnNotOpen;
			IOLockUnlock(fb->stateLock);
		} else if (result != kIOReturnBusy) {
			// A timeout can leave a PUSH on ring 0. No staging reuse until the
			// CLOSED behind it is answered.
			closeLocked();
		}
	}
	IOLockUnlock(fb->clipboardLock);
	return result;
}

IOReturn RgfxClipboardUserClient::transfer(uint32_t selector, IOExternalMethodArguments *a)
{
	IOMemoryDescriptor *desc = a->structureInputDescriptor;
	const UInt64 size = desc ? desc->getLength() : a->structureInputSize;
	const UInt64 out = outputSize(a);
	const bool read = selector == kRgfxClipboardRead;
	const bool validate = selector == kRgfxClipboardValidate;
	if (validate && (size != sizeof(RgfxClipboard) || out))
		return kIOReturnBadArgument;
	if (size < sizeof(RgfxClipboard) || size > sizeof(RgfxClipboard) + RGFX_CLIPBOARD_CHUNK ||
	    (read ? (size != sizeof(RgfxClipboard) || !out || out > RGFX_CLIPBOARD_CHUNK) : out != 0))
		return kIOReturnBadArgument;

	// Copy once, before validating. Never consult the caller's lengths again.
	UInt8 *data = static_cast<UInt8 *>(IOMalloc(size + out));
	if (!data)
		return kIOReturnNoMemory;
	IOReturn result = kIOReturnSuccess;
	if (desc) {
		result = desc->prepare(kIODirectionOut);
		if (result == kIOReturnSuccess) {
			if (desc->readBytes(0, data, size) != size)
				result = kIOReturnBadArgument;
			desc->complete(kIODirectionOut);
		}
	} else if (a->structureInput) {
		memcpy(data, a->structureInput, size);
	} else {
		result = kIOReturnBadArgument;
	}
	if (result == kIOReturnSuccess) {
		RgfxClipboard record;
		memcpy(&record, data, sizeof(record));
		UInt8 *bytes = data + sizeof(record);
		if (validate) {
			result = readChunk(record, nullptr);
		} else if (read && out == record.length) {
			result = readChunk(record, bytes);
			if (result == kIOReturnSuccess)
				result = copyOut(a, bytes, record.length);
		} else if (!read && rgfxClipboardSend(record, size)) {
			result = send(record, bytes);
		} else {
			result = kIOReturnBadArgument;
		}
	}
	IOFree(data, size + out);
	return result;
}

IOReturn RgfxClipboardUserClient::externalMethod(uint32_t selector, IOExternalMethodArguments *a,
                                                 IOExternalMethodDispatch *, OSObject *, void *)
{
	if (!fb || task != current_task() || !onConsole())
		return kIOReturnNotPrivileged;
	if (!a || a->scalarInputCount || a->scalarOutputCount || a->asyncWakePort)
		return kIOReturnBadArgument;
	if (selector == kRgfxClipboardWait) {
		RgfxClipboard event = {};
		if (a->structureInputSize || a->structureInputDescriptor || outputSize(a) != sizeof(event))
			return kIOReturnBadArgument;
		IOReturn result = wait(event);
		if (result != kIOReturnSuccess)
			return result;
		return onConsole() ? copyOut(a, &event, sizeof(event)) : kIOReturnNotPrivileged;
	}
	if (selector != kRgfxClipboardRead && selector != kRgfxClipboardSend &&
	    selector != kRgfxClipboardValidate)
		return kIOReturnUnsupported;
	// Bound kernel memory to a single chunk even when several threads call at once.
	if (__atomic_exchange_n(&transferring, true, __ATOMIC_ACQUIRE))
		return kIOReturnBusy;
	IOReturn result = transfer(selector, a);
	__atomic_store_n(&transferring, false, __ATOMIC_RELEASE);
	return result;
}
