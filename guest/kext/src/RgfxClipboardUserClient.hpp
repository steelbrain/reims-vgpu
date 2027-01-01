// The console session's connection. It maps no device memory into a task.
#pragma once

#include <IOKit/IOUserClient.h>

#include "RgfxClipboardABI.h"

class ReimsGraphics;

class RgfxClipboardUserClient : public IOUserClient {
	OSDeclareDefaultStructors(RgfxClipboardUserClient);

public:
	bool initWithTask(task_t owningTask, void *securityID, UInt32 type,
	                  OSDictionary *properties) override;
	bool start(IOService *provider) override;
	bool willTerminate(IOService *provider, IOOptionBits options) override;
	void stop(IOService *provider) override;
	void free() override;
	IOReturn clientClose() override;
	IOReturn clientDied() override;
	IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *arguments,
	                        IOExternalMethodDispatch *dispatch, OSObject *target,
	                        void *reference) override;

private:
	bool onConsole() const;
	void closeClipboard();
	void closeLocked();
	IOReturn wait(RgfxClipboard &event);
	IOReturn transfer(uint32_t selector, IOExternalMethodArguments *arguments);
	IOReturn readChunk(const RgfxClipboard &event, void *out);
	IOReturn send(const RgfxClipboard &command, const UInt8 *bytes);
	task_t task = nullptr;
	ReimsGraphics *fb = nullptr;
	bool transferring = false;
};
