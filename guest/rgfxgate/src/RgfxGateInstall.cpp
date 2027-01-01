// RgfxGate's boot-time install. On the first normal boot, before the
// accelerator looks for a GPU bundle, the kext writes its embedded
// reims-graphics.bundle to /Library/GPUBundles in kernel context and gives the
// tree the SIP rootless storage class a stock host carries there, so the Metal
// loader trusts it (RgfxGate.hpp). The write is atomic: the whole tree is built
// and tagged in a sibling staging directory (NAME.bundle.new), then renamed
// over the live bundle, so a reader sees either the whole old tree or the whole
// new one, never a half-written one. The container is created first if the Data
// volume lacks it. Later boots are no-ops once the bundle is current and
// tagged. A newer kext whose embedded executable differs -- even at the same
// wire version -- replaces the bundle the same way: the staged tree is swapped
// in with a single rename (VNOP_RENAMEX, exchanging it with the live tree) and
// the old tree, swapped aside, is dropped. The container is never unlocked, so
// SIP is relaxed for nothing even mid-upgrade. A bundle that is current but
// untagged -- staged under relaxed SIP, then booted SIP-on -- is tagged in
// place without a rewrite. The staging writes are admitted by the vnode hooks
// (RgfxGateHooks.cpp) only while gInstalling is set on this thread and the
// target is under the bundle path; the tags, the renames and the removes run
// below the MAC layer, as the directory creates do. In x86-64's installer and
// Recovery the kext does nothing. In arm64's BaseSystem (FileVault's unlock,
// Recovery, the obliteration boots) it installs the bundle into the BaseSystem's
// temporary Data volume, then passes again on each Data volume the boot moves to
// without restarting the kernel (rgfx_pass.h). The pass is published on
// IOResources from its start to its end (RgfxGate.hpp), and the accelerator
// registers only once it has ended.
#include "RgfxGateFile.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/IOService.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/libkern.h>
#include <mach/thread_act.h>
#include <sys/errno.h>
#include <sys/fcntl.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/dirent.h>
#include <sys/uio.h>
#include <sys/vnode.h>
#include <sys/vnode_if.h>

#include "RgfxGate.hpp"
#include "RgfxGatePayload.h"
#include "RgfxAgentPayload.h"
#include "reims_graphics_wire.h"
#include "RgfxGatePrefs.hpp"
#include "RgfxGateStop.hpp"
#include "RgfxGateVnop.hpp"
#include "rgfx_match.h"
#include "rgfx_pass.h"
#include "rgfx_alias.h"
#include "rgfx_bluetool.h"
#include "rgfx_tree.h"
#include "rgfx_place.h"

namespace rgfxgate {

using namespace rgfx_payload;

// The errno of the install pass's first failed write, mkdir or rename, which
// the pass's result carries (kInstallResultKey); 0 while none has failed. Only
// the install thread writes it: the helpers that note an errno are shared with
// the AppleGVA preference's write (RgfxGatePrefs.cpp), whose errors are not the
// pass's.
static int gPassErrno = 0;

static void noteErrno(int err) {
	if (err != 0 && gPassErrno == 0 && gInstalling && current_thread() == gInstallThread)
		gPassErrno = err;
}

static void joinPath(char *out, size_t cap, const char *a, const char *b) {
	size_t n = strlcpy(out, a, cap);
	if (n < cap)
		n += strlcpy(out + n, "/", cap - n);
	if (n < cap)
		strlcpy(out + n, b, cap - n);
}

// Look up the parent directory of `path` and fill `cn` (a componentname with
// the given nameiop) with its leaf; `leafbuf` (leafcap bytes) backs the name
// and must outlive the VNOP call. Returns the parent vnode, which the caller
// puts, or nullptr. Shared by the rename and rmdir helpers, which call the
// VNOP KPIs directly, below the vn_* MAC layer, as the directory creates do.
static vnode_t parentAndLeaf(const char *path, uint32_t nameiop,
                             struct componentname *cn, char *leafbuf,
                             size_t leafcap, vfs_context_t ctx) {
	const char *slash = nullptr;
	for (const char *q = path; *q; q++)
		if (*q == '/')
			slash = q;
	if (slash == nullptr || slash == path)
		return nullptr;
	size_t plen = (size_t)(slash - path);
	char parent[1024];
	if (plen >= sizeof(parent))
		return nullptr;
	memcpy(parent, path, plen);
	parent[plen] = '\0';
	const char *leaf = slash + 1;
	if (strlcpy(leafbuf, leaf, leafcap) >= leafcap)
		return nullptr;
	vnode_t dvp = nullptr;
	if (vnode_lookup(parent, 0, &dvp, ctx) != 0)
		return nullptr;
	bzero(cn, sizeof(*cn));
	cn->cn_nameiop = nameiop;
	cn->cn_flags = 0;
	cn->cn_pnbuf = leafbuf;
	cn->cn_pnlen = (int)strlen(leafbuf);
	cn->cn_nameptr = leafbuf;
	cn->cn_namelen = (int)strlen(leafbuf);
	return dvp;
}

// Create one directory by full path if it is not already there. Returns true
// if it exists afterwards.
static bool ensureDir(const char *path, vfs_context_t ctx) {
	vnode_t vp = nullptr;
	if (vnode_lookup(path, 0, &vp, ctx) == 0) {
		vnode_put(vp);
		return true; // already present
	}
	// Split into parent + leaf.
	const char *slash = nullptr;
	for (const char *p = path; *p; p++)
		if (*p == '/')
			slash = p;
	if (slash == nullptr || slash == path)
		return false;
	char parent[1024];
	size_t plen = (size_t)(slash - path);
	if (plen >= sizeof(parent))
		return false;
	memcpy(parent, path, plen);
	parent[plen] = '\0';
	const char *leaf = slash + 1;

	vnode_t dvp = nullptr;
	if (vnode_lookup(parent, 0, &dvp, ctx) != 0)
		return false;

	struct componentname cn;
	bzero(&cn, sizeof(cn));
	cn.cn_nameiop = CREATE;
	cn.cn_flags = 0;
	cn.cn_pnbuf = (char *)leaf;
	cn.cn_pnlen = (int)strlen(leaf);
	cn.cn_nameptr = (char *)leaf;
	cn.cn_namelen = (int)strlen(leaf);

	struct vnode_attr va;
	VATTR_INIT(&va);
	VATTR_SET(&va, va_type, VDIR);
	VATTR_SET(&va, va_mode, 0755);
	VATTR_SET(&va, va_uid, 0);
	VATTR_SET(&va, va_gid, 0);

	vnode_t nvp = nullptr;
	int err = rgfxVnopMkdir(dvp, &nvp, &cn, &va, ctx);
	if (nvp)
		vnode_put(nvp);
	vnode_put(dvp);
	noteErrno(err);
	return err == 0;
}

// The embedded executable's bytes, for the idempotency compare.
static const PayloadFile *embeddedExec() {
	for (uint32_t i = 0; i < kFileCount; i++)
		if (kFiles[i].is_exec)
			return &kFiles[i];
	return nullptr;
}

// True if the on-disk bundle is missing, has a different executable, or is
// missing the wire-version marker.
static bool installNeeded(vfs_context_t ctx) {
	const PayloadFile *ex = embeddedExec();
	if (ex == nullptr)
		return false;
	char execPath[1024], markerPath[1024];
	joinPath(execPath, sizeof(execPath), kBundlePath, kExecRel);
	joinPath(markerPath, sizeof(markerPath), kBundlePath, kMarkerRel);

	size_t sz = 0;
	uint8_t *buf = readFile(execPath, sz, ex->size);
	if (buf == nullptr)
		return true;
	bool differ = (sz != ex->size) || (memcmp(buf, ex->data, ex->size) != 0);
	IOFree(buf, sz);
	if (differ)
		return true;

	// The marker is empty, and readFile refuses an empty file,
	// so test that it exists, as the accelerator does.
	vnode_t vp = nullptr;
	if (vnode_lookup(markerPath, 0, &vp, ctx) != 0)
		return true;
	vnode_put(vp);
	return false;
}

static bool writeOne(const char *root, const PayloadFile *f, vfs_context_t ctx) {
	char path[1024];
	joinPath(path, sizeof(path), root, f->rel);
	int cmode = f->is_exec ? 0755 : 0644;
	int err = writeFile(path, (void *)(uintptr_t)f->data, f->size,
	                                    O_CREAT | O_TRUNC | O_WRONLY | O_NOFOLLOW, cmode);
	if (err != 0)
		graft_client_log(kClientID, "write %s failed (%d)", f->rel, err);
	noteErrno(err);
	return err == 0;
}

// The container the bundle lives in, and the SIP rootless storage class a stock
// host gives /Library/GPUBundles. Metal's gpu_bundle_find_trusted loads a GPU
// bundle only from a path whose storage class is this one (or from the sealed
// system volume), so the bundle we write to the Data volume must carry it to be
// loaded with SIP on, exactly as the kext-management tools tag the bundles they
// stage there.
static const char kContainerPath[] = "/Library/GPUBundles";
static const char kRootlessXattr[] = "com.apple.rootless";
static const char kKextMgmtClass[] = "KernelExtensionManagement";

// Give one path that storage class and the restricted flag. The direct
// VNOP_SETXATTR and vnode_setattr run below the vn_* MAC layer, as VNOP_MKDIR
// does for the directory creates, so the attributes are written from kernel
// context without relaxing SIP for anything else; only this path is tagged.
static void tagRootlessAt(const char *path, int lookupFlags, vfs_context_t ctx) {
	vnode_t vp = nullptr;
	if (vnode_lookup(path, lookupFlags, &vp, ctx) != 0) {
		graft_client_log(kClientID, "tag: %s not found", path);
		return;
	}
	uio_t uio = uio_create(1, 0, UIO_SYSSPACE, UIO_WRITE);
	if (uio != nullptr) {
		uio_addiov(uio, (user_addr_t)(uintptr_t)kKextMgmtClass,
		           sizeof(kKextMgmtClass) - 1);
		int xerr = VNOP_SETXATTR(vp, kRootlessXattr, uio, 0, ctx);
		if (xerr != 0)
			graft_client_log(kClientID, "set rootless class on %s failed (%d)", path, xerr);
		uio_free(uio);
	}
	struct vnode_attr va;
	VATTR_INIT(&va);
	VATTR_SET(&va, va_flags, SF_RESTRICTED);
	int ferr = vnode_setattr(vp, &va, ctx);
	if (ferr != 0)
		graft_client_log(kClientID, "set restricted flag on %s failed (%d)", path, ferr);
	vnode_put(vp);
}

static void tagRootless(const char *path, vfs_context_t ctx) {
	tagRootlessAt(path, 0, ctx);
}

// Tag one tree (files, then directories deepest first, then its own root) with
// the GPU-bundle storage class and restricted flag. The root is tagged last, so
// a tagged root means a tagged tree. The container is tagged separately: it is
// never unlocked, so an upgrade does not widen SIP around it.
static void tagTree(const char *root, vfs_context_t ctx) {
	char p[1024];
	for (uint32_t i = 0; i < kFileCount; i++) {
		joinPath(p, sizeof(p), root, kFiles[i].rel);
		tagRootless(p, ctx);
	}
	for (uint32_t i = kDirCount; i-- > 0;) {
		joinPath(p, sizeof(p), root, kDirs[i]);
		tagRootless(p, ctx);
	}
	tagRootless(root, ctx);
}

// True if the bundle directory carries both the storage class and the
// restricted flag. The tag sets the bundle directory after everything inside
// it, so a tagged directory means a tagged tree. The flag alone does not
// count: a bundle copied into the restricted container under relaxed SIP is
// given the restricted flag but never the class, and the Metal loader reads
// the class.
static bool bundleTagged(vfs_context_t ctx) {
	vnode_t vp = nullptr;
	if (vnode_lookup(kBundlePath, 0, &vp, ctx) != 0)
		return false;
	struct vnode_attr va;
	VATTR_INIT(&va);
	VATTR_WANTED(&va, va_flags);
	bool restricted = vnode_getattr(vp, &va, ctx) == 0 &&
	                  VATTR_IS_SUPPORTED(&va, va_flags) &&
	                  (va.va_flags & SF_RESTRICTED) != 0;
	bool classed = false;
	char cls[64];
	uio_t uio = uio_create(1, 0, UIO_SYSSPACE, UIO_READ);
	if (uio != nullptr) {
		uio_addiov(uio, (user_addr_t)(uintptr_t)cls, sizeof(cls));
		size_t xsz = 0;
		if (VNOP_GETXATTR(vp, kRootlessXattr, uio, &xsz, 0, ctx) == 0) {
			size_t got = sizeof(cls) - (size_t)uio_resid(uio);
			classed = got == sizeof(kKextMgmtClass) - 1 &&
			          memcmp(cls, kKextMgmtClass, got) == 0;
		}
		uio_free(uio);
	}
	vnode_put(vp);
	return restricted && classed;
}

// Undo tagRootless for one path so the install can remove it: drop the storage
// class and the restricted flag, below the MAC layer as the tag sets them. A
// symbolic link is cleared itself, never what it names.
static void clearRootless(const char *path, vfs_context_t ctx) {
	vnode_t vp = nullptr;
	if (vnode_lookup(path, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
		return;
	rgfxVnopRemovexattr(vp, kRootlessXattr, 0, ctx);
	struct vnode_attr va;
	VATTR_INIT(&va);
	VATTR_SET(&va, va_flags, 0);
	vnode_setattr(vp, &va, ctx);
	vnode_put(vp);
}

// Unlink one file by full path, below the MAC layer as the directory creates
// use VNOP_MKDIR. Already absent counts as success. A symbolic link is
// unlinked itself, never what it names.
static void removeFile(const char *path, vfs_context_t ctx) {
	vnode_t vp = nullptr;
	if (vnode_lookup(path, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
		return;
	const char *slash = nullptr;
	for (const char *q = path; *q; q++)
		if (*q == '/')
			slash = q;
	char parent[1024];
	size_t plen = (slash == nullptr) ? 0 : (size_t)(slash - path);
	if (slash == nullptr || slash == path || plen >= sizeof(parent)) {
		vnode_put(vp);
		return;
	}
	memcpy(parent, path, plen);
	parent[plen] = '\0';
	const char *leaf = slash + 1;
	vnode_t dvp = nullptr;
	if (vnode_lookup(parent, 0, &dvp, ctx) == 0) {
		struct componentname cn;
		bzero(&cn, sizeof(cn));
		cn.cn_nameiop = DELETE;
		cn.cn_flags = 0;
		cn.cn_pnbuf = (char *)leaf;
		cn.cn_pnlen = (int)strlen(leaf);
		cn.cn_nameptr = (char *)leaf;
		cn.cn_namelen = (int)strlen(leaf);
		rgfxVnopRemove(dvp, vp, &cn, 0, ctx);
		vnode_put(dvp);
	}
	vnode_put(vp);
}

// Remove one empty directory by full path, below the MAC layer as removeFile
// unlinks files. Non-empty or absent is left as it is (best effort).
static void removeDir(const char *path, vfs_context_t ctx) {
	vnode_t vp = nullptr;
	if (vnode_lookup(path, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
		return;
	char leaf[256];
	struct componentname cn;
	vnode_t dvp = parentAndLeaf(path, DELETE, &cn, leaf, sizeof(leaf), ctx);
	if (dvp != nullptr) {
		rgfxVnopRmdir(dvp, vp, &cn, ctx);
		vnode_put(dvp);
	}
	vnode_put(vp);
}

// The VFS's record of a renamed vnode's name and parent, which vn_rename updates
// after the file system's rename and a VNOP called directly does not: without
// it the vnode keeps its old name, so every path the kernel builds for it and
// for what lies under it (vn_getpath, fcntl(F_GETPATH)) names the old path. The
// flags are vn_rename's: the name where it changed, the parent where it moved.
static void renameIdentity(vnode_t vp, vnode_t olddvp, const char *oldleaf, vnode_t newdvp,
                           const char *newleaf) {
	int flags = 0;
	if (strcmp(oldleaf, newleaf) != 0)
		flags |= VNODE_UPDATE_NAME;
	if (olddvp != newdvp)
		flags |= VNODE_UPDATE_PARENT;
	if (flags != 0)
		vnode_update_identity(vp, newdvp, newleaf, (int)strlen(newleaf), 0, flags);
}

// Rename `from` onto `to`, below the vn_* MAC layer as the directory creates
// use VNOP_MKDIR, so the container's restricted flag does not block it. With
// swap (both ends must exist), the two are exchanged atomically
// (VFS_RENAME_SWAP): a reader of `to` always sees one whole tree, never a
// half-swapped one. Without swap, `from` replaces `to`, which need not exist.
// Each renamed vnode then takes its new name and parent (renameIdentity), as
// after vn_rename: the installed bundle's vnodes would otherwise keep the
// staging name, reims-graphics.bundle.new. Neither end is followed, as
// rename(2) follows neither: a symbolic link at `to` is the node replaced or
// exchanged, never what it names, so the vnodes passed are the ones the parent
// and name give (a followed link would hand the VNOP the link's target, in
// another directory, under the link's own name).
// Shared with the AppleGVA preference's atomic write (RgfxGatePrefs.cpp).
bool rgfxRenameNode(const char *from, const char *to, bool swap,
                    vfs_context_t ctx) {
	vnode_t fvp = nullptr;
	if (vnode_lookup(from, VNODE_LOOKUP_NOFOLLOW, &fvp, ctx) != 0)
		return false; // nothing to rename
	vnode_t tvp = nullptr;
	if (vnode_lookup(to, VNODE_LOOKUP_NOFOLLOW, &tvp, ctx) != 0)
		tvp = nullptr; // target absent: a plain rename into a free name
	bool ok = false;
	if (!(swap && tvp == nullptr)) {
		char fleaf[256], tleaf[256];
		struct componentname fcn, tcn;
		vnode_t fdvp = parentAndLeaf(from, RENAME, &fcn, fleaf, sizeof(fleaf), ctx);
		vnode_t tdvp = parentAndLeaf(to, RENAME, &tcn, tleaf, sizeof(tleaf), ctx);
		if (fdvp != nullptr && tdvp != nullptr) {
			int err = swap ? rgfxVnopRenamex(fdvp, fvp, &fcn, tdvp, tvp, &tcn, VFS_RENAME_SWAP, ctx)
			               : rgfxVnopRename(fdvp, fvp, &fcn, tdvp, tvp, &tcn, ctx);
			ok = err == 0;
			if (!ok)
				graft_client_log(kClientID, "rename %s -> %s failed (%d)", from, to, err);
			noteErrno(err);
			if (ok) {
				renameIdentity(fvp, fdvp, fleaf, tdvp, tleaf);
				if (swap)
					renameIdentity(tvp, tdvp, tleaf, fdvp, fleaf);
			}
		}
		if (tdvp)
			vnode_put(tdvp);
		if (fdvp)
			vnode_put(fdvp);
	}
	if (tvp)
		vnode_put(tvp);
	vnode_put(fvp);
	return ok;
}

// The file system rgfx_tree_remove walks (rgfx_tree.h): lookups that do not
// follow a final symbolic link, a directory's entries as VNOP_READDIR gives
// them, and each node unlocked (clearRootless) and removed below the MAC layer.
// `buf` holds one read of a directory's records.
struct KernelTree {
	vfs_context_t ctx;
	uint8_t *buf;
	size_t cap;

	RgfxNodeKind kind(const char *path) {
		vnode_t vp = nullptr;
		if (vnode_lookup(path, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
			return kRgfxNodeAbsent;
		const RgfxNodeKind k = vnode_isdir(vp) ? kRgfxNodeDir : kRgfxNodeFile;
		vnode_put(vp);
		return k;
	}

	// The first entry of `dir` other than "." and "..": its reads from the
	// directory's start, each as many `struct direntry` records as `buf` holds,
	// until one holds such an entry or the directory ends.
	bool first(const char *dir, char *name, size_t namecap) {
		vnode_t vp = nullptr;
		if (vnode_open(dir, FREAD, 0, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
			return false;
		bool found = false;
		uio_t uio = uio_create(1, 0, UIO_SYSSPACE, UIO_READ);
		off_t offset = 0;
		for (int reads = 0; uio != nullptr && reads < 64; reads++) {
			uio_reset(uio, offset, UIO_SYSSPACE, UIO_READ);
			uio_addiov(uio, (user_addr_t)(uintptr_t)buf, cap);
			int eof = 0, count = 0;
			if (rgfxVnopReaddir(vp, uio, VNODE_READDIR_EXTENDED, &eof, &count, ctx) != 0)
				break;
			const size_t got = cap - (size_t)uio_resid(uio);
			size_t pos = 0;
			const char *n = nullptr;
			size_t nl = 0;
			if (rgfx_dir_next<struct direntry>(buf, got, &pos, &n, &nl)) {
				if (nl < namecap) {
					memcpy(name, n, nl);
					name[nl] = '\0';
					found = true;
				}
				break;
			}
			if (eof || got == 0)
				break;
			offset = uio_offset(uio);
		}
		if (uio != nullptr)
			uio_free(uio);
		vnode_close(vp, FREAD, ctx);
		return found;
	}

	void remove(const char *path, RgfxNodeKind kind) {
		clearRootless(path, ctx);
		if (kind == kRgfxNodeDir)
			removeDir(path, ctx);
		else
			removeFile(path, ctx);
	}
};

// Remove a staged or swapped-out tree rooted at `root`: every file and
// directory under it, whichever build staged them, deepest first, then the
// root (rgfx_tree_remove). Reading the directories, rather than the payload's
// list of this build's files, removes a file an older build staged and this
// one dropped: one left would keep the root, and the next install would stage
// into that root and swap it in as the live bundle, the old file with it. Best
// effort: a node that cannot be removed is logged, and the root then stays.
static void removeTree(const char *root, vfs_context_t ctx) {
	vnode_t vp = nullptr;
	if (vnode_lookup(root, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
		return; // nothing there
	vnode_put(vp);
	struct Scratch {
		char path[1024];
		uint8_t records[2048];
	};
	Scratch *s = static_cast<Scratch *>(IOMalloc(sizeof(Scratch)));
	if (s == nullptr) {
		graft_client_log(kClientID, "no memory to remove %s", root);
		return;
	}
	if (strlcpy(s->path, root, sizeof(s->path)) < sizeof(s->path)) {
		KernelTree fs = {ctx, s->records, sizeof(s->records)};
		if (!rgfx_tree_remove(fs, s->path, sizeof(s->path)))
			graft_client_log(kClientID, "%s could not be removed whole", root);
	}
	IOFree(s, sizeof(Scratch));
}

// Build the whole bundle tree under `root` (the staging sibling) and write its
// files: directories first, then the non-executable, non-marker files, the
// executable, and the wire-version marker last. The order does not matter in
// staging (nothing reads it), but it mirrors the tag order.
static bool stageTree(const char *root, vfs_context_t ctx) {
	if (!ensureDir(root, ctx))
		return false;
	char p[1024];
	for (uint32_t i = 0; i < kDirCount; i++) {
		joinPath(p, sizeof(p), root, kDirs[i]);
		if (!ensureDir(p, ctx))
			return false;
	}
	bool ok = true;
	for (uint32_t i = 0; ok && i < kFileCount; i++)
		if (!kFiles[i].is_exec && !kFiles[i].is_marker)
			ok = writeOne(root, &kFiles[i], ctx);
	for (uint32_t i = 0; ok && i < kFileCount; i++)
		if (kFiles[i].is_exec)
			ok = writeOne(root, &kFiles[i], ctx);
	for (uint32_t i = 0; ok && i < kFileCount; i++)
		if (kFiles[i].is_marker)
			ok = writeOne(root, &kFiles[i], ctx);
	return ok;
}

// The bundle's place on a full system. A sandbox profile built on the system's
// base profile lets its process read under /System, and /Library/GPUBundles
// only where it also takes the system's graphics rules; a sandboxed process
// without them was refused the bundle's files, so it found no Metal device on
// our GPU, where on a real Mac it has one. A browser engine's GPU-process
// profile reads /Library/GPUBundles and /System/Library/CoreServices/
// CoreTypes.bundle but not the rest of /System. The sandbox judges a file of
// the Data volume by its path under the system's firmlink and a symbolic link
// at its target, and the sealed system volume takes no write, not even below
// the MAC layer. The tree therefore sits in
// /System/Library/CoreServices/CoreTypes.bundle/Contents/Library/
// ai.aneesiqbal.reims-graphics, a directory of the Data volume whose path is
// under /System (the system's firmlink of CoreTypes.bundle/Contents/Library),
// which both profiles read, with the same storage class and restricted flag,
// and /Library/GPUBundles/NAME.bundle, where Metal looks for it, is a symbolic
// link to it. The pass installs at the link's path as before: installBundle
// first removes the link and moves the placed tree back to the link's path, so
// the install's swap exchanges it whole and a failed install leaves it there.
// The pass then moves the tree, new or old, to its place and makes the link
// (placeBundle); a pass that finds the link in place only tags the link again.
// The steps' order is rgfx_place.h's. Its writes go below the VFS, so the steps
// first ask whether the place's volume takes writes (KernelPlace::writable): on
// a read-only one the tree stays at the link's path. A base system keeps the
// tree in /Library/GPUBundles: x86-64's installer and Recovery write nothing,
// and arm64's BaseSystem's WindowServer reads /Library/GPUBundles under its own
// rules.
static const char kPlaceDir[] =
    "/System/Library/CoreServices/CoreTypes.bundle/Contents/Library/ai.aneesiqbal.reims-graphics";

// The tree's path in the place `dir`: the bundle's own name there.
static void placePath(char *out, size_t cap, const char *dir) {
	const char *slash = nullptr;
	for (const char *q = kBundlePath; *q; q++)
		if (*q == '/')
			slash = q;
	joinPath(out, cap, dir, slash != nullptr ? slash + 1 : kBundlePath);
}

// The file system rgfx_place.h's steps run on: lookups that do not follow a
// final symbolic link, and every change below the MAC layer, as the directory
// creates use VNOP_MKDIR.
struct KernelPlace {
	vfs_context_t ctx;

	RgfxPlaceNode node(const char *path) {
		vnode_t vp = nullptr;
		if (vnode_lookup(path, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
			return kRgfxPlaceAbsent;
		const enum vtype t = vnode_vtype(vp);
		vnode_put(vp);
		return t == VDIR ? kRgfxPlaceDir : t == VLNK ? kRgfxPlaceLink : kRgfxPlaceOther;
	}
	bool unlink(const char *path) {
		clearRootless(path, ctx);
		removeFile(path, ctx);
		return node(path) == kRgfxPlaceAbsent;
	}
	bool rename(const char *from, const char *to, bool swap) { return rgfxRenameNode(from, to, swap, ctx); }
	int symlink(const char *path, const char *target) {
		char leaf[256], tbuf[1024];
		if (strlcpy(tbuf, target, sizeof(tbuf)) >= sizeof(tbuf))
			return ENAMETOOLONG;
		struct componentname cn;
		vnode_t dvp = parentAndLeaf(path, CREATE, &cn, leaf, sizeof(leaf), ctx);
		if (dvp == nullptr)
			return ENOENT;
		struct vnode_attr va;
		VATTR_INIT(&va);
		VATTR_SET(&va, va_type, VLNK);
		VATTR_SET(&va, va_mode, 0755);
		VATTR_SET(&va, va_uid, 0);
		VATTR_SET(&va, va_gid, 0);
		vnode_t lvp = nullptr;
		const int err = rgfxVnopSymlink(dvp, &lvp, &cn, &va, tbuf, ctx);
		if (lvp != nullptr)
			vnode_put(lvp);
		vnode_put(dvp);
		return err;
	}
	void removeTree(const char *root) { rgfxgate::removeTree(root, ctx); }
	bool ensureDir(const char *path) { return rgfxgate::ensureDir(path, ctx); }
	bool stage(const char *root) {
		if (!stageTree(root, ctx))
			return false;
		tagTree(root, ctx);
		return true;
	}
	void tagLink(const char *path) { tagRootlessAt(path, VNODE_LOOKUP_NOFOLLOW, ctx); }
	void tagDir(const char *path) { tagRootless(path, ctx); }
	// The writes below the VFS skip its read-only check (lessons.md), as the
	// BaseSystem's install does for /Library (doInstall): the volume the path
	// resolves to, a firmlink followed, or its nearest existing ancestor's.
	bool writable(const char *path) {
		char p[1024];
		if (strlcpy(p, path, sizeof(p)) >= sizeof(p))
			return false;
		for (;;) {
			vnode_t vp = nullptr;
			if (vnode_lookup(p, 0, &vp, ctx) == 0) {
				const bool w = !vfs_isrdonly(vnode_mount(vp));
				vnode_put(vp);
				return w;
			}
			char *slash = nullptr;
			for (char *q = p; *q; q++)
				if (*q == '/')
					slash = q;
			if (slash == nullptr || slash == p)
				return false;
			*slash = '\0';
		}
	}
	void note(RgfxPlaceNote what, int err) {
		switch (what) {
		case kRgfxNoteLinkInPlace:
			graft_client_log(kClientID, "place: the link is in place");
			break;
		case kRgfxNoteNothingToPlace:
			graft_client_log(kClientID, "place: no tree at %s; nothing moved", kBundlePath);
			break;
		case kRgfxNotePlaceDirNotMade:
			graft_client_log(kClientID, "place: %s not made", kPlaceDir);
			break;
		case kRgfxNoteTreeNotMoved:
			graft_client_log(kClientID, "place: the tree did not move");
			break;
		case kRgfxNoteLinkFailed:
			graft_client_log(kClientID, "place: link failed (%d); the tree goes back", err);
			break;
		case kRgfxNotePlaced:
			graft_client_log(kClientID, "place: the tree is in %s, linked from %s", kPlaceDir, kBundlePath);
			break;
		case kRgfxNoteLinkStays:
			graft_client_log(kClientID, "unplace: the link at %s could not be removed; no install", kBundlePath);
			break;
		case kRgfxNoteTreeBack:
			graft_client_log(kClientID, "unplace: the placed tree is back at %s for the install", kBundlePath);
			break;
		case kRgfxNoteTreeNotBack:
			graft_client_log(kClientID, "unplace: the placed tree did not move back; the link is made again, no install");
			break;
		case kRgfxNoteStagedOverLink:
			graft_client_log(kClientID, "install: a link at %s; the staged tree does not go in", kBundlePath);
			break;
		case kRgfxNotePlaceReadOnly:
			graft_client_log(kClientID, "place: %s is on a read-only volume; the tree stays at %s", kPlaceDir,
			                 kBundlePath);
			break;
		case kRgfxNotePlacedReadOnly:
			graft_client_log(kClientID, "unplace: the placed tree is on a read-only volume; no install");
			break;
		}
	}
};

static void placeBundle(vfs_context_t ctx) {
	char placed[1024];
	placePath(placed, sizeof(placed), kPlaceDir);
	KernelPlace fs = {ctx};
	rgfx_place(fs, kPlaceDir, kBundlePath, placed);
}

// The sibling staging directory's suffix: NAME.bundle.new beside NAME.bundle,
// under the same container, so its writes are admitted (installWriteAllowed)
// and its rename onto the bundle stays on one volume.
static const char kStageSuffix[] = ".new";

// Install or replace the bundle atomically (rgfx_install). Build and tag the
// whole tree in the staging sibling, then put it in place with one rename: a
// live bundle is exchanged with it (VFS_RENAME_SWAP) and the old tree dropped,
// and where there is none the staged tree is moved in. A reader never sees a
// half-written bundle, so an upgrade that keeps the wire version (the rewrite
// race) can no longer brick the boot, and a failed install leaves the old tree
// whole, a placed one moved back to the bundle's path first (rgfx_unplace). The
// container is created if the Data volume lacks it and is never unlocked.
// Returns whether the new bundle is in place afterwards.
static bool installBundle(vfs_context_t ctx) {
	char stageRoot[1024];
	if (!rgfx_sibling_path(kBundlePath, kStageSuffix, stageRoot, sizeof(stageRoot))) {
		graft_client_log(kClientID, "staging path too long; no install");
		return false;
	}
	char placed[1024];
	placePath(placed, sizeof(placed), kPlaceDir);
	KernelPlace fs = {ctx};
	return rgfx_install(fs, kContainerPath, kBundlePath, stageRoot, placed);
}

#if !defined(__arm64e__)
// The HEVC encoder plug-in's driver path, which RgfxGate links to the bundle's
// executable (rgfx_alias.h): AppleGVAHEVCEncoder loads the driver its Intel
// nub's IOGVACodec names ("Gen9", the accelerator's publishHevcEncoder) from
// /Library/GPUBundles before /System/Library/Extensions, and macOS ships no
// driver in /Library/GPUBundles. x86-64 only: an arm64 guest takes no GPU video
// driver.
extern "C" int VNOP_LINK(vnode_t, vnode_t, struct componentname *, vfs_context_t);
static const char kHevcDriverBundle[] = "/Library/GPUBundles/AppleIntelSKLGraphicsVADriver.bundle";
static const char kHevcDriverContents[] =
    "/Library/GPUBundles/AppleIntelSKLGraphicsVADriver.bundle/Contents";
static const char kHevcDriverMacOS[] =
    "/Library/GPUBundles/AppleIntelSKLGraphicsVADriver.bundle/Contents/MacOS";
static const char kHevcDriverExec[] =
    "/Library/GPUBundles/AppleIntelSKLGraphicsVADriver.bundle/Contents/MacOS/"
    "AppleIntelSKLGraphicsVADriver";

// The file system rgfx_alias_update works on: lookups that do not follow a
// final symbolic link, and each write below the MAC layer, as the install's.
struct KernelAlias {
	vfs_context_t ctx;

	bool file_id(const char *path, uint64_t *id) {
		vnode_t vp = nullptr;
		if (vnode_lookup(path, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
			return false;
		struct vnode_attr va;
		VATTR_INIT(&va);
		VATTR_WANTED(&va, va_fileid);
		const bool ok = vnode_getattr(vp, &va, ctx) == 0 && VATTR_IS_SUPPORTED(&va, va_fileid);
		if (ok)
			*id = va.va_fileid;
		vnode_put(vp);
		return ok;
	}
	void remove(const char *path) {
		clearRootless(path, ctx);
		removeFile(path, ctx);
	}
	bool ensure_dir(const char *path) { return ensureDir(path, ctx); }
	bool link(const char *target, const char *path) {
		vnode_t vp = nullptr;
		if (vnode_lookup(target, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
			return false;
		char leaf[256];
		struct componentname cn;
		int err = -1;
		vnode_t dvp = parentAndLeaf(path, CREATE, &cn, leaf, sizeof(leaf), ctx);
		if (dvp != nullptr) {
			err = VNOP_LINK(vp, dvp, &cn, ctx);
			vnode_put(dvp);
		}
		vnode_put(vp);
		return err == 0;
	}
	void tag(const char *path) { tagRootless(path, ctx); }
};

// Keeps the HEVC encoder plug-in's driver path a hard link to the installed
// executable (rgfx_alias.h), logging what it did.
static void linkHevcDriver(vfs_context_t ctx) {
	char exec[1024];
	joinPath(exec, sizeof(exec), kBundlePath, kExecRel);
	static const char *const dirs[] = {kHevcDriverBundle, kHevcDriverContents, kHevcDriverMacOS};
	KernelAlias fs{ctx};
	const RgfxAliasResult r = rgfx_alias_update(fs, exec, dirs, 3, kHevcDriverExec);
	static const char *const said[] = {"current", "linked", "no executable", "FAILED"};
	graft_client_log(kClientID, "HEVC driver link %s: %s", kHevcDriverExec, said[r]);
}
#endif

// Records the install's outcome: on IOResources as kInstallResultKey, `result`
// (an RGFX_GATE_*) with the errno of the pass's first failed write in bits 8
// to 15, which the accelerator tells the host as WindowServer opens the
// display (GUEST_BUNDLE), so a pass that left another version's bundle in
// place says why on the host; and on arm64 as RgfxGate's Graft client state
// too (GraftClient.ai.aneesiqbal.RgfxGate, "<state>: <reason>"), which its
// boots read back. A refusal is never hidden behind the install-done flag,
// which only says the pass ended.
static void recordInstallState(uint32_t result, const char *state, const char *reason) {
	const uint32_t err = result == RGFX_GATE_FAILED ? static_cast<uint32_t>(gPassErrno) & 0xff : 0;
	OSNumber *n = OSNumber::withNumber(result | err << 8, 32);
	if (n != nullptr) {
		IOService::publishResource(kInstallResultKey, n);
		n->release();
	}
#if defined(__arm64e__)
	graft_client_state(kClientID, state, reason);
#else
	(void)state;
	(void)reason;
#endif
}

// Whether this build installs into a base system's Data volume (rgfx_pass.h):
// arm64e's BaseSystem draws through Metal, x86-64's Recovery and installer do not.
#if defined(__arm64e__)
static constexpr bool kInstallsInBaseSystem = true;
#else
static constexpr bool kInstallsInBaseSystem = false;
#endif

static void doInstall() {
	gPassErrno = 0;
#if defined(__arm64e__)
	// Each pass starts with the trust answer off and turns it on only on the BaseSystem (below):
	// the pass the watch runs once FileVault's unlock has moved the boot to the full system, with
	// the kernel and this kext still loaded, leaves the Sandbox policy's own answer standing there.
	gBaseSystemRoot = false;
#endif
	vfs_context_t ctx = vfs_context_create(nullptr);
	if (ctx == nullptr) {
		recordInstallState(RGFX_GATE_REFUSED, "refused", "no VFS context for the install");
		return;
	}

	// A base system (rgfx_pass.h): x86-64's installer and Recovery, where nothing
	// is written; arm64's BaseSystem, where the bundle goes into its temporary
	// Data volume.
	bool baseSystem = false;
	vnode_t inst = nullptr;
	if (vnode_lookup("/System/Installation", 0, &inst, ctx) == 0) {
		vnode_put(inst);
		baseSystem = true;
		if (rgfx_pass_kind(true, kInstallsInBaseSystem) == kRgfxPassSkip) {
			recordInstallState(RGFX_GATE_SKIPPED, "skipped", "installer or Recovery environment");
			vfs_context_rele(ctx);
			return;
		}
#if defined(__arm64e__)
		// The install writes below the VFS, which skips its read-only check (lessons.md): the
		// volume /Library resolves to, the BaseSystem's Data volume, must be one that takes
		// writes, its temporary one.
		vnode_t lib = nullptr;
		bool writable = vnode_lookup("/Library", 0, &lib, ctx) == 0;
		if (writable) {
			writable = !vfs_isrdonly(vnode_mount(lib));
			vnode_put(lib);
		}
		if (!writable) {
			graft_client_log(kClientID, "BaseSystem: its Data volume is read-only; no install");
			recordInstallState(RGFX_GATE_SKIPPED, "skipped", "the BaseSystem's Data volume is read-only");
			vfs_context_rele(ctx);
			return;
		}
#endif
		graft_client_log(kClientID, "BaseSystem: the bundle goes into its temporary Data volume");
#if defined(__arm64e__)
		// The Sandbox policy_syscall hook answers the rootless trust query only
		// here, on the BaseSystem; a full system's pass leaves it chained.
		gBaseSystemRoot = true;
#endif
	}

#if defined(__arm64e__)
	// The arm64 install writes through the vnode op vector, whose offset in
	// struct vnode is a measured per-release fact. Confirm it against a live
	// vnode before any op-vector call: a failed check refuses the install
	// rather than dereferencing an unverified layout.
	{
		const char *why = nullptr;
		if (!rgfxVnopReady(ctx, &why)) {
			graft_client_log(kClientID, "vnode op vector unverified (%s); no install", why);
			recordInstallState(RGFX_GATE_REFUSED, "refused", why);
			vfs_context_rele(ctx);
			return;
		}
	}
#endif

	bool needWrite = installNeeded(ctx);
	bool tagged = bundleTagged(ctx);
	if (!needWrite && tagged) {
#if !defined(__arm64e__)
		gInstallThread = current_thread();
		gInstalling = true;
		linkHevcDriver(ctx);
		gInstalling = false;
		gInstallThread = nullptr;
#endif
		if (!baseSystem)
			placeBundle(ctx);
		graft_client_log(kClientID, "bundle current and tagged; no install");
		recordInstallState(RGFX_GATE_PRESENT, "present", "bundle already installed and tagged");
		vfs_context_rele(ctx);
		return;
	}

	gInstallThread = current_thread();
	gInstalling = true;

	bool ok;
	if (needWrite) {
		// Stage the whole tree and swap it over the live bundle atomically, so a
		// reader never sees a half-written one.
		ok = installBundle(ctx);
	} else {
		// The bundle is byte-current but untagged (staged under relaxed SIP,
		// then first seen SIP-on): tag it in place, with no rewrite and no
		// window, so the stock Metal loader trusts it.
		ensureDir(kContainerPath, ctx);
		tagTree(kBundlePath, ctx);
		tagRootless(kContainerPath, ctx);
		ok = true;
	}
#if !defined(__arm64e__)
	if (ok)
		linkHevcDriver(ctx);
#endif
	// The tree at the bundle's path goes to its place whether the install
	// succeeded or not: after a failure it is the old one, which the install
	// moved back from its place first, and goes back there.
	if (!baseSystem)
		placeBundle(ctx);

	gInstalling = false;
	gInstallThread = nullptr;
	vfs_context_rele(ctx);
	graft_client_log(kClientID, "bundle %s %s", needWrite ? "install" : "tag",
	       ok ? "complete" : "FAILED");
	if (ok)
		recordInstallState(needWrite ? RGFX_GATE_INSTALLED : RGFX_GATE_TAGGED,
		                   needWrite ? "installed" : "tagged",
		                   needWrite ? "wrote the bundle to /Library/GPUBundles and tagged it"
		                             : "tagged the current bundle in place");
	else
		recordInstallState(RGFX_GATE_FAILED, "failed", "the bundle write did not complete");
}

// Publishes the install pass on IOResources (RgfxGate.hpp): `done` false while
// it runs, true once it has ended.
static void publishPass(bool done) {
	IOService::publishResource(kInstallDoneKey, done ? kOSBooleanTrue : kOSBooleanFalse);
}

// The agent runs as the logged-in user. Its signature is verified at build
// time and by macOS as for any executable. It gets no Metal bundle tags.
static bool agentPath(const char *path, bool directory, int mode, vfs_context_t ctx) {
	vnode_t vp = nullptr;
	if (vnode_lookup(path, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) != 0)
		return false;
	struct vnode_attr attr;
	VATTR_INIT(&attr);
	VATTR_WANTED(&attr, va_mode);
	VATTR_WANTED(&attr, va_uid);
	const bool ok = (directory ? vnode_isdir(vp) : vnode_isreg(vp)) &&
	                vnode_getattr(vp, &attr, ctx) == 0 &&
	                VATTR_IS_SUPPORTED(&attr, va_uid) && attr.va_uid == 0 &&
	                VATTR_IS_SUPPORTED(&attr, va_mode) &&
	                (directory ? !(attr.va_mode & 0022) : (attr.va_mode & 07777) == mode);
	vnode_put(vp);
	return ok;
}

static bool keepAgentFile(const char *path, const uint8_t *bytes, size_t count, int mode,
                          vfs_context_t ctx) {
	if (agentPath(path, false, mode, ctx)) {
		size_t size = 0;
		uint8_t *file = readFile(path, size, count);
		const bool current = file && size == count && memcmp(file, bytes, count) == 0;
		if (file)
			IOFree(file, size);
		if (current)
			return true;
	}
	char tmp[128];
	if (!rgfx_sibling_path(path, ".rgfxtmp", tmp, sizeof(tmp)))
		return false;
	// Discard any interrupted staging file. Never truncate an existing inode.
	removeFile(tmp, ctx);
	vnode_t stale = nullptr;
	const int found = vnode_lookup(tmp, VNODE_LOOKUP_NOFOLLOW, &stale, ctx);
	if (found == 0)
		vnode_put(stale);
	if (found != ENOENT)
		return false;
	if (writeFile(tmp, bytes, count, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, mode))
		return false;
	if (agentPath(tmp, false, mode, ctx) && rgfxRenameNode(tmp, path, false, ctx))
		return true;
	removeFile(tmp, ctx);
	return false;
}

static void keepAgent() {
	vfs_context_t ctx = vfs_context_create(nullptr);
	if (!ctx)
		return;
	vnode_t installer = nullptr;
	const int found = vnode_lookup("/System/Installation", 0, &installer, ctx);
	if (found == 0)
		vnode_put(installer);
	if (found == ENOENT) {
		const char *dir = "/Library/Application Support/Reims";
		// A new job is visible only after its whole executable is in place.
		if (!ensureDir(dir, ctx) || !agentPath(dir, true, 0, ctx) ||
		    !agentPath("/Library/LaunchAgents", true, 0, ctx) ||
		    !keepAgentFile("/Library/Application Support/Reims/ReimsIntegrationAgent",
		                   kAgent, sizeof(kAgent), 0755, ctx) ||
		    !keepAgentFile("/Library/LaunchAgents/org.reims.ReimsIntegrationAgent.plist",
		                   kAgentJob, sizeof(kAgentJob), 0644, ctx))
			graft_client_log(kClientID, "integration agent install failed");
	}
	vfs_context_rele(ctx);
}

// The files the pass keeps on a full system's Data volume beside the bundle, each
// left alone in a base system: the agent, AppleGVA's preference, the stop request's job and
// the keyboard's type, last as it can wait for the keyboard.
// arm64 writes them as the install writes the bundle, through the vnode op
// vector, so only where the live kernel's has been confirmed.
static void keepDataFiles() {
#if defined(__arm64e__)
	vfs_context_t ctx = vfs_context_create(nullptr);
	const char *why = nullptr;
	const bool ready = ctx != nullptr && rgfxVnopReady(ctx, &why);
	if (ctx != nullptr)
		vfs_context_rele(ctx);
	if (!ready)
		return;
#endif
	keepAgent();
	keepVideoPreference();
	keepStopDaemon();
	keepKeyboardType();
}

#if defined(__arm64e__)
// The wall-clock time, for log lines read beside launchd's.
static void logAt(const char *what) {
	clock_sec_t secs = 0;
	clock_usec_t usecs = 0;
	clock_get_calendar_microtime(&secs, &usecs);
	graft_client_log(kClientID, "%s at %lu.%06u", what, (unsigned long)secs, (unsigned)usecs);
}

// Whether the root is a base system: the pass's own test (doInstall).
static bool inBaseSystem() {
	vfs_context_t ctx = vfs_context_create(nullptr);
	if (ctx == nullptr)
		return false;
	vnode_t vp = nullptr;
	bool base = vnode_lookup("/System/Installation", 0, &vp, ctx) == 0;
	if (base)
		vnode_put(vp);
	vfs_context_rele(ctx);
	return base;
}

// The Data volume /Library/Preferences is on, by its file system's id; false where that
// directory is not there.
static bool dataVolumeId(uint64_t *id) {
	vfs_context_t ctx = vfs_context_create(nullptr);
	if (ctx == nullptr)
		return false;
	vnode_t vp = nullptr;
	bool have = false;
	if (vnode_lookup("/Library/Preferences", 0, &vp, ctx) == 0) {
		mount_t mp = vnode_mount(vp);
		struct vfsstatfs *st = mp != nullptr ? vfs_statfs(mp) : nullptr;
		if (st != nullptr) {
			*id = (static_cast<uint64_t>(static_cast<uint32_t>(st->f_fsid.val[0])) << 32) |
			      static_cast<uint32_t>(st->f_fsid.val[1]);
			have = true;
		}
		vnode_put(vp);
	}
	vfs_context_rele(ctx);
	return have;
}

// The root file system's id, as the accelerator reads it to hold a read of its MetalPluginName
// (RgfxAccelerator.cpp, rootId, kept in step by hand); false before there is a root.
static bool rootId(uint64_t *id) {
	vnode_t root = vfs_rootvnode();
	if (root == nullptr)
		return false;
	mount_t mp = vnode_mount(root);
	struct vfsstatfs *st = mp != nullptr ? vfs_statfs(mp) : nullptr;
	if (st != nullptr)
		*id = (static_cast<uint64_t>(static_cast<uint32_t>(st->f_fsid.val[0])) << 32) |
		      static_cast<uint32_t>(st->f_fsid.val[1]);
	vnode_put(root);
	return st != nullptr;
}

// Publishes the root the pass that just ran ended under (RgfxGate.hpp, kPassRootKey), before the
// pass itself is published as ended: from then on a read of the accelerator's MetalPluginName on
// that root goes on, where one on any other root waits for its own pass.
static void publishPassRoot() {
	uint64_t root = 0;
	if (!rootId(&root))
		return;
	OSNumber *n = OSNumber::withNumber(root, 64);
	if (n == nullptr)
		return;
	IOService::publishResource(kPassRootKey, n);
	n->release();
}

// How often the watch looks for the next Data volume.
static constexpr uint32_t kDataWatchMs = 100;

// After a pass in arm64's BaseSystem, the boot leaves it by a userspace reboot that keeps the
// kernel, and with it this kext and the accelerator the bundle registered: to the full system
// once FileVault's password unlocks its Data volume, where WindowServer loads the bundle from
// that volume's /Library/GPUBundles, or to another BaseSystem, whose rc.temporaryDataVolume
// makes a new temporary Data volume, without the bundle. So each Data volume the boot moves to
// gets a pass of its own, published as the first was: the full system's bundle is then the
// kext's, as on a boot that starts there. The accelerator stays registered across that reboot,
// so what orders the full system's WindowServer after the pass is the root each pass publishes
// (publishPassRoot): Metal reads the accelerator's MetalPluginName before it loads the bundle,
// and the accelerator holds a read made on a root no pass has ended under yet. The watch ends
// once the root is a full system whose Data volume has had its pass (rgfx_pass.h), and says so
// with the property's false.
static void watchDataVolumes(uint64_t last) {
	for (;;) {
		IOSleep(kDataWatchMs);
		uint64_t id = 0;
		const bool have = dataVolumeId(&id);
		const bool base = inBaseSystem();
		if (rgfx_watch_passes(have, id, last)) {
			last = id;
			logAt(base ? "a new Data volume in the BaseSystem: the pass again"
			           : "the full system's Data volume: the pass again");
			publishPass(false);
			doInstall();
			publishPassRoot();
			publishPass(true);
			logAt("the pass ended");
		}
		if (rgfx_watch_ends(base, have, id, last)) {
			IOService::publishResource(kPassRootKey, kOSBooleanFalse);
			// Here and not after each pass: the full system's Data volume can be there, and have
			// its pass, before the root moves off the BaseSystem, where nothing is kept.
			keepDataFiles();
			logAt("the full system's Data volume has had its pass: the watch ends");
			return;
		}
	}
}
#endif

#if defined(__x86_64__)
// The file that has BlueTool leave out the internal module's firmware
// (rgfx_bluetool.h), kept as this boot's arguments ask. BlueTool looks for it
// once, soon after the Data volume mounts, so this runs before the install. Where
// it comes too late, Bluetooth is off in this boot and on from the next. x86-64
// alone: an arm64 guest has no such adapter.
static void keepBluetoolSkip() {
	vfs_context_t ctx = vfs_context_create(nullptr);
	if (ctx == nullptr)
		return;
	vnode_t vp = nullptr;
	// Installer/Recovery: do nothing.
	if (vnode_lookup("/System/Installation", 0, &vp, ctx) == 0) {
		vnode_put(vp);
		vfs_context_rele(ctx);
		return;
	}
	vp = nullptr;
	const bool exists = vnode_lookup(RGFX_BLUETOOL_SKIP_PATH, VNODE_LOOKUP_NOFOLLOW, &vp, ctx) == 0;
	if (exists)
		vnode_put(vp);
	const bool wanted = rgfxgate::bootNamesUsbAdapter();
	size_t size = 0;
	uint8_t *file = exists && !wanted ? readFile(RGFX_BLUETOOL_SKIP_PATH, size, kRgfxBluetoolSkipSize) : nullptr;
	const RgfxBluetoolSkip verdict = rgfx_bluetool_skip_verdict(wanted, exists, file, size);
	if (file != nullptr)
		IOFree(file, size);
	if (verdict == kRgfxBluetoolSkipWrite) {
		const int err = ensureDir(RGFX_BLUETOOL_DIR, ctx)
		                    ? writeFile(RGFX_BLUETOOL_SKIP_PATH, kRgfxBluetoolSkip, kRgfxBluetoolSkipSize,
		                                O_CREAT | O_TRUNC | O_WRONLY | O_NOFOLLOW, 0644)
		                    : ENOENT;
		if (err == 0)
			graft_client_log(kClientID, "BlueTool's skip file written");
		else
			graft_client_log(kClientID, "BlueTool's skip file FAILED (%d)", err);
	} else if (verdict == kRgfxBluetoolSkipRemove) {
		removeFile(RGFX_BLUETOOL_SKIP_PATH, ctx);
		graft_client_log(kClientID, "BlueTool's skip file removed: no USB adapter in this boot's arguments");
	}
	vfs_context_rele(ctx);
}
#endif

static void installEntry(void *, wait_result_t) {
	// Wait for the Data volume to mount, then install. /Library/Preferences only
	// exists once Data is up, so waiting on it (rather than /Library, a firmlink
	// that can resolve to the read-only system volume first) means a container
	// we create afterwards always lands on Data, not a placeholder Data later
	// shadows. After 60 s without it the pass is published as ended, and the wait
	// goes on (rgfx_data_wait). Sleep before the first
	// lookup: this thread is entered as a continuation very early in boot, and
	// IOSleep yields it through the scheduler into a normal preemptible state
	// before it takes the VFS namecache lock, which a development kernel
	// otherwise faults on (lock_rw_old.c, preemption check). The VFS context
	// waits for IOBSD too: Graft starts this kext before BSD is up on some
	// releases, and a credential taken before the kernel task has its BSD
	// process panics (Darwin 20: "thread wants credential but has no BSD
	// process").
	vfs_context_t ctx = nullptr;
	bool endedForNow = false;
	for (uint64_t look = 1;; look++) {
		IOSleep(rgfx_data_look_ms(look));
		if (!ctx) {
			IOService *resources = IOService::getResourceService();
			if (resources && resources->getProperty("IOBSD"))
				ctx = vfs_context_create(nullptr);
		}
		vnode_t vp = nullptr;
		const bool have = ctx && vnode_lookup("/Library/Preferences", 0, &vp, ctx) == 0;
		if (have)
			vnode_put(vp);
		const RgfxDataWait wait = rgfx_data_wait(have, look);
		if (wait == kRgfxDataWaitOver)
			break;
		if (wait == kRgfxDataWaitEndedForNow) {
			graft_client_log(kClientID, "no Data volume after 60 s; the pass runs once it mounts");
			recordInstallState(RGFX_GATE_NO_DATA_VOLUME, "refused", "Data volume not mounted yet");
			publishPass(true);
			endedForNow = true;
		}
	}
	vfs_context_rele(ctx);
	if (endedForNow)
		publishPass(false);
#if defined(__x86_64__)
	keepBluetoolSkip();
#endif
#if defined(__arm64e__)
	// The Data volume the first pass runs on, and whether the watch follows it.
	uint64_t firstData = 0;
	const bool watch = dataVolumeId(&firstData) &&
	                   rgfx_pass_kind(inBaseSystem(), kInstallsInBaseSystem) ==
	                       kRgfxPassInstallThenWatch;
	if (watch)
		logAt("BaseSystem: the pass");
#endif
	doInstall();
#if defined(__arm64e__)
	if (watch)
		publishPassRoot();
#endif
	publishPass(true);
	keepDataFiles();
#if defined(__arm64e__)
	if (watch) {
		logAt("the pass ended");
		watchDataVolumes(firstData);
	}
#endif
	thread_terminate(current_thread());
}

void startInstaller() {
	publishPass(false);
#if defined(__arm64e__)
	graft_client_state(kClientID, "pending", "install thread starting");
#endif
	thread_t t = nullptr;
	if (kernel_thread_start(installEntry, nullptr, &t) == KERN_SUCCESS)
		thread_deallocate(t);
	else {
		graft_client_log(kClientID, "could not start install thread");
		recordInstallState(RGFX_GATE_REFUSED, "refused", "could not start the install thread");
		publishPass(true);
	}
}

} // namespace rgfxgate
