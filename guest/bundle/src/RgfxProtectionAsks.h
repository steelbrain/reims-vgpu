/*
 * RgfxProtectionAsks: a diagnostic of the makes that ask for protection options, the
 * `protectionOptions` a texture's or a heap's descriptor carries: a texture, a heap, and a
 * texture over an IOSurface. The device protects no content, and each such make answers exactly
 * as it does without the options; this only says, in the guest's log, which process asks, at
 * which make and with which options, and how often.
 *
 * Per process and per kind of make, the first ask is logged with the options' value and the
 * process's name, and every ask is counted; the count is logged again, with the process's name,
 * each time it reaches a power of two (2, 4, 8, ...), with the options of every ask so far.
 *
 * Our own ObjC++; no Apple private SPI is called but the descriptors' `protectionOptions`, asked
 * only where they answer it.
 */

#ifndef RGFX_PROTECTION_ASKS_H_
#define RGFX_PROTECTION_ASKS_H_

#import <Foundation/Foundation.h>

#include <cstdint>

/// The makes that can ask for protection options.
enum class RgfxProtectionMake : uint8_t {
	texture,        // a texture, of the device, a heap or a buffer
	heap,           // a heap
	surfaceTexture, // a texture over an IOSurface
};

/// The protection options `descriptor` (a texture's or a heap's) asks for: its
/// `protectionOptions` where it answers one, else 0.
uint64_t rgfxProtectionAskedOf(id _Nullable descriptor);

/// Notes a make of `kind` whose descriptor asks for protection options, if it asks for any:
/// counted, and logged as the header says. Changes nothing of the make. Thread-safe.
void rgfxNoteProtectionAsk(RgfxProtectionMake kind, id _Nullable descriptor);

/// The asks of `kind` noted in this process (for the tests).
uint64_t rgfxProtectionAsks(RgfxProtectionMake kind);

#endif // RGFX_PROTECTION_ASKS_H_
