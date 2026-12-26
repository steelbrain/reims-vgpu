// RgfxGate's two macOS preferences: AppleGVA's, and the keyboard's type
// (keepKeyboardType, at the end). AppleGVA, the framework behind VideoToolbox's
// hardware sessions, picks a Mac's vendor video driver from its accelerator,
// and on a Mac with AMD graphics only where its preferences have gvaForceAMDKE
// true; our accelerator answers as AMD's would, so with the key the sessions
// reach our bundle's video driver. AppleGVA runs in the process that decodes:
// VTDecoderXPCService for most clients, which reads com.apple.AppleGVA's domain,
// but Safari's H.264 decodes in WebKit's GPU process, whose sandbox denies it
// com.apple.AppleGVA's file and lets it read the global domains. AppleGVA there
// never saw the key, found no Intel GPU, and its sessions decoded in software;
// with the key in the global domain the same process's sessions reached the
// driver (measured on the guest, macOS 26.6.1, Safari's 4K60 H.264 on the RTX
// 5080). So on x86-64 the key is kept in both: com.apple.AppleGVA's file and
// the global domain's for every user, /Library/Preferences/.GlobalPreferences.plist,
// which CFPreferences searches after an application's own (an arm64 guest keeps
// it in the AppleGVA file alone, as before). On every normal boot the
// install thread checks each file and sets the key where it is not true,
// keeping the file's other keys (rgfx_gva_pref.h): an absent file is made, an
// XML plist edited in place, a binary one (cfprefsd's, as `defaults delete`
// leaves it) edited with every object kept; an unreadable one is logged and
// left. An edited XML plist must parse, as the kernel's XML parser reads it, to
// a dict with the key true and every other key kept, and an edited binary one
// must read back so (rgfx_gva_pref_binary_kept), or nothing is written. The
// write runs in kernel context, as root, through the ordinary VFS path:
// /Library/Preferences is no SIP-restricted path.
#include "RgfxGateFile.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/IOService.h>
#include <libkern/c++/OSBoolean.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <libkern/c++/OSUnserialize.h>
#include <sys/fcntl.h>
#include <sys/vnode.h>

#include "RgfxGate.hpp"
#include "RgfxGatePrefs.hpp"
#include "rgfx_gva_pref.h"
#include "rgfx_keyboard.h"
#include "rgfx_match.h"

namespace rgfxgate {

static const char kGvaPrefPath[] = "/Library/Preferences/com.apple.AppleGVA.plist";
static const char kGvaKey[] = "gvaForceAMDKE";
// A larger file is no preferences file of these: left as it is.
static constexpr size_t kMaxPrefBytes = 64 * 1024;
// Room the edit adds at most: a key and its value. A binary plist's edit also
// copies its top-level dict's references and writes its offset table again, in
// entries one byte wider at most: within 4 times the file, and the room.
static constexpr size_t kEditRoom = 512;
static constexpr size_t kBinaryGrowth = 4;

// The dict `bytes` holds as an XML plist, retained; nullptr where it holds
// none.
static OSDictionary *parseDict(const char *bytes, size_t len) {
	char *z = static_cast<char *>(IOMalloc(len + 1));
	if (z == nullptr)
		return nullptr;
	memcpy(z, bytes, len);
	z[len] = '\0';
	OSObject *obj = OSUnserializeXML(z, len + 1);
	IOFree(z, len + 1);
	OSDictionary *dict = OSDynamicCast(OSDictionary, obj);
	if (dict == nullptr && obj != nullptr)
		obj->release();
	return dict;
}

// Whether `edited` reads as `before` (nullptr: an absent file) with the key
// true and nothing else changed in its count of keys.
static bool editKept(OSDictionary *before, const char *edited, size_t len) {
	OSDictionary *after = parseDict(edited, len);
	if (after == nullptr)
		return false;
	bool hadKey = before != nullptr && before->getObject(kGvaKey) != nullptr;
	unsigned int expected = (before ? before->getCount() : 0) + (hadKey ? 0 : 1);
	bool kept = after->getObject(kGvaKey) == kOSBooleanTrue && after->getCount() == expected;
	after->release();
	return kept;
}

// Writes a temp sibling, then renames it over the file at `path`, so a torn write
// or a concurrent cfprefsd write never leaves a reader a half-written plist.
// /Library/Preferences is not SIP-restricted, so the rename needs no hook
// (rgfxRenameNode, shared with the install's swap). `what` and `verb` name the
// file and the write in the log lines.
static void replacePref(const char *path, const char *what, const char *verb, const char *bytes, size_t len) {
	char tmp[96];
	if (!rgfx_sibling_path(path, ".rgfxtmp", tmp, sizeof(tmp))) {
		graft_client_log(kClientID, "%s preferences temp path too long; left", what);
		return;
	}
	const int err = writeFile(tmp, bytes, len, O_CREAT | O_TRUNC | O_WRONLY | O_NOFOLLOW, 0644);
	if (err != 0) {
		graft_client_log(kClientID, "%s preferences %s FAILED (%d)", what, verb, err);
		return;
	}
	vfs_context_t ctx = vfs_context_create(nullptr);
	const bool renamed = ctx != nullptr && rgfxRenameNode(tmp, path, false, ctx);
	if (ctx != nullptr)
		vfs_context_rele(ctx);
	graft_client_log(kClientID, "%s preferences %s %s", what, verb,
	                 renamed ? "written" : "rename FAILED; left");
}

// Keeps the key true in the preferences file at `path` (`what` names it in the
// log lines), as the file's comment says.
static void keepKeyIn(const char *path, const char *what) {
	vfs_context_t ctx = vfs_context_create(nullptr);
	if (ctx == nullptr)
		return;
	vnode_t vp = nullptr;
	int found = vnode_lookup(path, 0, &vp, ctx);
	if (found == 0)
		vnode_put(vp);
	vfs_context_rele(ctx);
	if (found != 0 && found != ENOENT) {
		graft_client_log(kClientID, "%s preferences: lookup failed (%d); left", what, found);
		return;
	}

	uint8_t *file = nullptr;
	size_t size = 0;
	if (found == 0) {
		file = readFile(path, size, kMaxPrefBytes);
		if (file == nullptr || size > kMaxPrefBytes) {
			graft_client_log(kClientID, "%s preferences unreadable (%zu bytes); left", what, size);
			if (file != nullptr)
				IOFree(file, size);
			return;
		}
	}
	const char *in = reinterpret_cast<const char *>(file);
	bool binary = in != nullptr && rgfx_starts(in, size, 0, "bplist");
	OSDictionary *before = nullptr;
	size_t cap = (binary ? kBinaryGrowth * size : size) + kEditRoom;
	char *out = static_cast<char *>(IOMalloc(cap));
	size_t outLen = 0;
	RgfxGvaPref verdict = kRgfxGvaPrefUnreadable;
	if (out != nullptr)
		verdict = rgfx_gva_pref_edit(in, size, out, cap, &outLen);
	// An XML file the kernel's parser does not read as a dict is left too.
	if (verdict == kRgfxGvaPrefWrite && in != nullptr && !binary) {
		before = parseDict(in, size);
		if (before == nullptr)
			verdict = kRgfxGvaPrefUnreadable;
	}
	switch (verdict) {
	case kRgfxGvaPrefSet:
		graft_client_log(kClientID, "%s preferences already set", what);
		break;
	case kRgfxGvaPrefBinary:
		graft_client_log(kClientID, "%s preferences are a binary plist the edit cannot take; left", what);
		break;
	case kRgfxGvaPrefUnreadable:
		graft_client_log(kClientID, "%s preferences are no XML plist with a dict; left", what);
		break;
	case kRgfxGvaPrefWrite:
		if (binary ? !rgfx_gva_pref_binary_kept(file, size, reinterpret_cast<uint8_t *>(out), outLen)
		           : !editKept(before, out, outLen)) {
			graft_client_log(kClientID, "%s preferences edit does not read back; left", what);
			break;
		}
		replacePref(path, what, found == 0 ? "edit" : "create", out, outLen);
		break;
	}
	if (before != nullptr)
		before->release();
	if (out != nullptr)
		IOFree(out, cap);
	if (file != nullptr)
		IOFree(file, size);
}

// What a lookup of `path` answers: 0 where it is there.
static int lookup(const char *path) {
	vfs_context_t ctx = vfs_context_create(nullptr);
	if (ctx == nullptr)
		return ENOMEM;
	vnode_t vp = nullptr;
	const int found = vnode_lookup(path, VNODE_LOOKUP_NOFOLLOW, &vp, ctx);
	if (found == 0)
		vnode_put(vp);
	vfs_context_rele(ctx);
	return found;
}

// Whether this is a full system, not the installer or Recovery.
static bool fullSystem() {
	return lookup("/System/Installation") == ENOENT;
}

void keepVideoPreference() {
	if (!fullSystem())
		return;
	keepKeyIn(kGvaPrefPath, "AppleGVA");
#if defined(__x86_64__)
	// The global domain only where AppleGVA's AMD flow, the key's one reader,
	// runs: x86-64. The arm64e shared cache of macOS 27.0.1 holds no image
	// with the key's name, so an arm64 guest's global domain is left as it was.
	keepKeyIn("/Library/Preferences/.GlobalPreferences.plist", "Global");
#endif
}

// How often the keyboard is looked for, and how many times: for 20 s. The Data
// volume can mount before USB has it; the login, which asks for the type, comes
// seconds later.
static constexpr unsigned kKeyboardLookMs = 250;
static constexpr unsigned kKeyboardLooks = 80;

// The device version of the VM's keyboard; 0 where it has none, or no such
// keyboard comes in time. From its USB device, which is there about a second
// into the boot: an x86-64 guest makes the HID device only as the login window
// comes, half a minute and more later (measured, macOS 12.7.6).
static uint32_t keyboardVersion() {
	OSDictionary *matching = IOService::serviceMatching("IOUSBHostDevice");
	OSDictionary *properties = OSDictionary::withCapacity(3);
	OSNumber *vendor = OSNumber::withNumber(kRgfxKeyboardVendor, 16);
	OSNumber *product = OSNumber::withNumber(kRgfxKeyboardProduct, 16);
	// The VM's tablet has the same IDs.
	OSString *name = OSString::withCString(kRgfxKeyboardName);
	IOService *keyboard = nullptr;
	if (matching != nullptr && properties != nullptr && vendor != nullptr && product != nullptr && name != nullptr &&
	    properties->setObject("idVendor", vendor) && properties->setObject("idProduct", product) &&
	    properties->setObject("USB Product Name", name) && matching->setObject("IOPropertyMatch", properties)) {
		for (unsigned look = 0; keyboard == nullptr && look < kKeyboardLooks; look++) {
			if (look != 0)
				IOSleep(kKeyboardLookMs);
			keyboard = IOService::copyMatchingService(matching);
		}
	}
	uint32_t version = 0;
	if (keyboard != nullptr) {
		OSObject *held = keyboard->copyProperty("bcdDevice");
		OSNumber *number = OSDynamicCast(OSNumber, held);
		version = number != nullptr ? number->unsigned32BitValue() : 0;
		if (held != nullptr)
			held->release();
		keyboard->release();
	}
	OSObject *const made[] = {name, product, vendor, properties, matching};
	for (OSObject *object : made)
		if (object != nullptr)
			object->release();
	return version;
}

void keepKeyboardType() {
	// A type saved before stays: the user's, or this one from an earlier boot.
	if (!fullSystem() || lookup(RGFX_KEYBOARD_PREF_PATH) != ENOENT)
		return;
	const unsigned type = rgfx_keyboard_type(keyboardVersion());
	if (type == 0) {
		graft_client_log(kClientID, "the keyboard says no kind: macOS asks for it at the login");
		return;
	}
	char file[512];
	const size_t len = rgfx_keyboard_pref(type, file, sizeof(file));
	// Looked for again after the wait, in which a login may have saved one.
	if (len != 0 && lookup(RGFX_KEYBOARD_PREF_PATH) == ENOENT)
		replacePref(RGFX_KEYBOARD_PREF_PATH, "keyboard type", "create", file, len);
}

} // namespace rgfxgate
