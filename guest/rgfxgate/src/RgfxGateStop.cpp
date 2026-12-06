// RgfxGate's launchd job of the device's stop request (rgfx_stop_daemon.h).
// On every normal boot of an x86-64 guest the install thread reads the job's
// file and, where it is missing or holds other bytes than the job's, writes the
// job to a temp sibling and renames it over the file, so launchd never reads a
// half-written one. The write runs in kernel context, as root, through the
// ordinary VFS path, as the AppleGVA preference's does (RgfxGatePrefs.cpp):
// /Library/LaunchDaemons is on the Data volume and no SIP-restricted path. The
// file is made root's, mode 0644, as launchd takes a system daemon's.
#include "RgfxGateFile.hpp"

#include <IOKit/IOLib.h>
#include <sys/fcntl.h>
#include <sys/vnode.h>

#include "RgfxGate.hpp"
#include "RgfxGateStop.hpp"
#include "rgfx_match.h"
#include "rgfx_stop_daemon.h"

namespace rgfxgate {

void keepStopDaemon() {
#if defined(__x86_64__)
	// A larger file is no job of ours: it is read as other bytes and replaced.
	constexpr size_t kMaxJobBytes = 64 * 1024;
	vfs_context_t ctx = vfs_context_create(nullptr);
	if (ctx == nullptr)
		return;
	vnode_t vp = nullptr;
	// Installer/Recovery: do nothing.
	bool installer = vnode_lookup("/System/Installation", 0, &vp, ctx) == 0;
	if (installer)
		vnode_put(vp);
	vp = nullptr;
	int found = vnode_lookup(RGFX_STOP_DAEMON_PATH, VNODE_LOOKUP_NOFOLLOW, &vp, ctx);
	if (found == 0)
		vnode_put(vp);
	vfs_context_rele(ctx);
	if (installer)
		return;
	if (found != 0 && found != ENOENT) {
		graft_client_log(kClientID, "stop job: lookup failed (%d); left", found);
		return;
	}
	size_t size = 0;
	uint8_t *file = found == 0 ? readFile(RGFX_STOP_DAEMON_PATH, size, kMaxJobBytes) : nullptr;
	const RgfxStopDaemon verdict = rgfx_stop_daemon_verdict(file, size);
	if (file != nullptr)
		IOFree(file, size);
	if (verdict == kRgfxStopDaemonKeep) {
		graft_client_log(kClientID, "stop job kept");
		return;
	}
	char tmp[128];
	if (!rgfx_sibling_path(RGFX_STOP_DAEMON_PATH, ".rgfxtmp", tmp, sizeof(tmp))) {
		graft_client_log(kClientID, "stop job temp path too long; left");
		return;
	}
	const char *verb = found == 0 ? "replace" : "create";
	int err = writeFile(tmp, kRgfxStopDaemon, kRgfxStopDaemonSize,
	                    O_CREAT | O_TRUNC | O_WRONLY | O_NOFOLLOW, 0644);
	if (err != 0) {
		graft_client_log(kClientID, "stop job %s FAILED (%d)", verb, err);
		return;
	}
	vfs_context_t wctx = vfs_context_create(nullptr);
	bool renamed = wctx != nullptr && rgfxRenameNode(tmp, RGFX_STOP_DAEMON_PATH, false, wctx);
	if (wctx != nullptr)
		vfs_context_rele(wctx);
	graft_client_log(kClientID, "stop job %s %s", verb, renamed ? "written" : "rename FAILED; left");
#endif
}

} // namespace rgfxgate
