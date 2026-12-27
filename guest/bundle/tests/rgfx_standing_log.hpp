/*
 * rgfx_standing_log: the process's log, standing where a test says. os_log's own call,
 * _os_log_impl, is this file's in the test's binary, over libsystem_trace's: it holds a line whose
 * format holds `StandingLog::at` until the test sets another, as os_log holds its caller while
 * logd waits for the disk, and hands every line on. Included by one source of a binary.
 */
#pragma once

#include <dlfcn.h>
#include <os/log.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstring>

struct StandingLog {
	/// The part of a format whose lines stand, or null for none.
	static inline std::atomic<const char *> at{nullptr};
	/// The lines that stood, or stand.
	static inline std::atomic<int> held{0};
};

extern "C" void _os_log_impl(void *dso, os_log_t log, os_log_type_t type, const char *format,
                             uint8_t *buf, uint32_t size)
{
	static const auto next =
	    reinterpret_cast<decltype(&_os_log_impl)>(dlsym(RTLD_NEXT, "_os_log_impl"));
	const char *at = StandingLog::at.load();
	if (at != nullptr && std::strstr(format, at) != nullptr) {
		StandingLog::held++;
		while (StandingLog::at.load() == at)
			usleep(1000);
	}
	if (next != nullptr)
		next(dso, log, type, format, buf, size);
}
