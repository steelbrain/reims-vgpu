// Shared by RgfxClipboardUserClient and the agent. The connection is on RgfxAccelerator.
#pragma once

#include "reims_graphics_wire.h"

enum {
	kRgfxClipboardClient = 0x52474342,
	// IOConnectCallStructMethod selectors
	kRgfxClipboardWait = 0, // no input, one RgfxClipboard (ACTIVE or SET) out
	kRgfxClipboardRead = 1, // the SET just received in, its length bytes out
	kRgfxClipboardSend = 2, // ACK or PUSH followed by length bytes in, no output
	kRgfxClipboardValidate = 3, // SET in, still current just before publication
};

// The kext stamps the ring header. On input leave it zero and set version to
// RGFX_CLIPBOARD_VERSION. ACK echoes the SET's session, set_epoch and transfer, with
// offset just past the chunk and total, active, length and sequence zero. PUSH uses
// the last SET or ACTIVE's session and set_epoch. kIOReturnAborted on Read or Send
// cancels the item. kIOReturnBusy on Send permits retrying the same chunk.
