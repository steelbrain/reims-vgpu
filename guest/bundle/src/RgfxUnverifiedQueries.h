/*
 * RgfxUnverifiedQueries: a diagnostic of the device's MTLDeviceSPI feature queries the register
 * lists %spi-unverified (tests/protocol_members.txt): the queries the M3 Max, the AMD 5300M and
 * the Intel UHD 630 all answer YES, which the device's IOGPU base answers NO, and of which what
 * they gate is not established. The device answers each as its base does; this only says, in the
 * guest's log, which process asks which of them, and how often.
 *
 * Per process and per query, the first ask is logged with the process's name and the answer, and
 * every ask is counted.
 *
 * The queries join the device's class at the bundle's load (RgfxMetalDevice+UnverifiedQueries.mm),
 * each only where the base answers it with no argument and a BOOL, with the base's own type
 * encoding, so what the device responds to and what it answers are unchanged. Our own ObjC++; no
 * Apple private SPI is called but the base's own answer to each query.
 */

#ifndef RGFX_UNVERIFIED_QUERIES_H_
#define RGFX_UNVERIFIED_QUERIES_H_

#import <Foundation/Foundation.h>

#include <cstddef>
#include <cstdint>

/// The number of queries: the register's %spi-unverified lines.
constexpr size_t kRgfxUnverifiedQueryCount = 21;

/// The queries' selector names, in the register's order.
extern const char *const kRgfxUnverifiedQueryNames[kRgfxUnverifiedQueryCount];

/// Adds to `cls` each query its superclass answers with no argument and a BOOL and `cls` does not
/// answer itself, answering what the superclass answers, noted as the header says. The number
/// added.
size_t rgfxInstallUnverifiedQueries(Class cls);

/// The asks of the query named `name` noted in this process; 0 for a name not among them (for the
/// tests).
uint64_t rgfxUnverifiedQueryAsks(const char *name);

#endif // RGFX_UNVERIFIED_QUERIES_H_
