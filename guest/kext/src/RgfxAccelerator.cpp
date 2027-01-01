/*
 * RgfxAccelerator: see RgfxAccelerator.hpp for the service's role, the Metal
 * discovery keys it carries, and the boot-gated base-class decision.
 */

#include "RgfxAccelerator.hpp"

#include "ReimsGraphics.hpp"
#include "RgfxAcceleratorUserClient.hpp"
#include "RgfxDisplayPipeUserClient.hpp"
#include "RgfxClipboardUserClient.hpp"
#include "RgfxGLUserClients.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <kern/clock.h>
#include <kern/thread_call.h>
#include <sys/mount.h>
#include <sys/proc.h>
#include <sys/vnode.h>

#include "RgfxAccelTypes.hpp"
#include "RgfxBundlePaths.hpp"
#include "RgfxDeviceBars.hpp"
#include "RgfxFeatures.hpp"
#include "RgfxGpuTime.hpp"
#include "RgfxIOSurfaceKPI.hpp"
#include "RgfxKeptService.hpp"
#include "RgfxPciClass.hpp"
#include "RgfxRegionMapping.hpp"
#include "RgfxSurfaceLimits.hpp"
#include "RgfxSurfaceRows.hpp"
#include "RgfxTrace.hpp"
#include "RgfxUptime.hpp"
#include "RgfxVideoCodecs.hpp"

#define super IOAccelerator
OSDefineMetaClassAndStructors(RgfxAccelerator, IOAccelerator);

namespace {
// The started framebuffer copyFramebuffer found, retained, under keptLock (made at the
// accelerator's start), handed out while it is live (RgfxKeptService.hpp): one accelerator per
// device, one device per guest, as the contexts' state (RgfxAcceleratorContexts.cpp), and kept out
// of the class, whose layout stays as the loader's sites were taken from (RgfxAccelerator.hpp).
IOLock *keptLock = nullptr;
ReimsGraphics *keptFramebuffer = nullptr;

// A framebuffer is live while it has started and its termination has not begun.
struct KeptOps {
	bool live(ReimsGraphics *fb) { return fb->hasStarted() && !fb->isInactive(); }
	void retain(ReimsGraphics *fb) { fb->retain(); }
};
} // namespace

// MARK: - The bundle
//
// Metal finds a GPU by its registered IOAccelerator, and loads the bundle the accelerator's
// MetalPluginName names. Where the accelerator is registered and its bundle is not on disk (an
// install boot before the bundle is installed, Recovery, the installer), every WindowServer
// aborts in CoreDisplay as it brings the display up, and launchd starts another until it gives
// up: the screen stays black. Where no accelerator is registered, WindowServer composites in
// software on the framebuffer (measured on msi: an accelerator that does not start leaves
// WindowServer up with a console session and the desktop drawn, the framebuffer still naming it
// in IOAccelTypes; a registered accelerator, the framebuffer not naming it, still aborts).
//
// So the accelerator registers only once the bundle is on disk. It starts as before, but a
// check repeats from its start: none before the root file system is mounted, then a lookup of
// the bundle's executable every kBundleCheckMs. /Library/GPUBundles is on the data volume,
// which launchd mounts early in boot, well before it starts WindowServer, so on a guest with the
// bundle the accelerator is registered before WindowServer looks for a GPU. WindowServer's
// first server connection to the framebuffer settles it (settleBundle, from
// ReimsGraphics::newUserClient, before IOFramebuffer makes the connection, which WindowServer
// opens before any of the accelerator's user clients): one last check there, and none after.
// Without the bundle by then, the accelerator stays unregistered for the rest of the boot, so
// WindowServer never sees a GPU appear under it; a bundle installed later is used from the next
// boot. Neither the check nor its wait runs on the kext's start or the framebuffer's console.
//
// The bundle must also be of the kext's wire version (design.md, "The wire's version"): it maps
// the region and speaks the messages. Its package carries an empty marker named for the version
// it was built with (RgfxBundlePaths.hpp), and only the executable with the marker of this
// kext's RGFX_VERSION counts as the bundle on disk. A bundle of another version is left as if
// there were none, so WindowServer composites in software: a bundle that refused to make a
// device under a registered accelerator would leave WindowServer aborting, as with no bundle.
//
// The accelerator registers only once the framebuffer has started too (ReimsGraphics::hasStarted):
// a process's context reaches the device only through the framebuffer's rings, so with no
// framebuffer (one whose start failed, as arm64 27.0.1's once did) every context Metal opened
// would have its messages and its close refused. The check repeats until both hold; with the
// bundle found and no framebuffer started it says so once.
//
// Nothing on disk counts before RgfxGate's install pass has ended with its own bundle in place
// (rgfxGateAdmits): RgfxGate's hooks admit that executable alone, so macOS refuses to load an older
// build's of the same wire version, which an update leaves where the pass fails (a full disk), and
// any at all where Graft or a hook was refused. WindowServer would abort for it as it does for
// none. The pass publishes itself and its result on IOResources (kRgfxGateInstallDoneKey,
// kRgfxGateInstallResultKey), and the check looks again until it has ended. The settling
// connection waits up to kGatePassWaitMs for a pass under way; one still under way then, one that
// failed, and no RgfxGate leave the accelerator unregistered for the boot.
//
// On arm64 every boot starts in the paired recoveryOS's BaseSystem, and one that stays there
// (FileVault's unlock, Recovery) registers the accelerator for the bundle RgfxGate's pass puts
// into the BaseSystem's temporary Data volume. Leaving for the full system keeps the kernel and
// the registration, so there a process's read of MetalPluginName waits for RgfxGate's pass of the
// full system's Data volume instead (holdMetalName).
namespace {
// How often the check repeats until the bundle is found or WindowServer settles it.
constexpr UInt32 kBundleCheckMs = 100;
// How long the settling connection waits for a registration in flight to finish.
constexpr UInt32 kBundleRegisterWaitMs = 5000;
// How long the settling connection waits for RgfxGate's install pass to end, and how often it
// looks.
constexpr UInt32 kGatePassWaitMs = 5000;
constexpr UInt32 kGatePassLookMs = 10;
// How long the start waits for IOSurfaceRoot to align the rows it lays out.
constexpr uint64_t kSurfaceRootWaitNs = 10ull * 1000 * 1000 * 1000;

enum : UInt32 {
	// The check repeats.
	kBundleWatching,
	// The bundle was found; registerService is under way (the service may be published already).
	kBundleRegistering,
	// registerService has returned: the accelerator is registered.
	kBundleRegistered,
	// WindowServer opened the display without the bundle: the accelerator stays unregistered.
	kBundleSettled,
};

// One accelerator per device, one device per guest. The state stays out of the class, as the
// contexts' does (RgfxAcceleratorContexts.cpp).
struct BundleWatch {
	// Under lock: where the accelerator stands (above).
	IOLock *lock;
	UInt32 state;
	// The repeating check, and under lock whether it is running (stop waits for it to end).
	thread_call_t call;
	bool running;
	// The bundle's executable and its marker for this kext's wire version, NAME the
	// accelerator's MetalPluginName (the bundle's Makefile names its executable so).
	RgfxBundlePaths paths;
	// The check's own: whether it has said the bundle waits for the framebuffer.
	bool toldFramebuffer;
	// Under lock: whether the settling connection has told the host what it found (tellBundle).
	bool toldHost;
};
BundleWatch bundle = {nullptr, kBundleWatching, nullptr, false, {}, false, false};

// What the lookups find.
enum BundleFound : UInt32 {
	// No executable, or no root file system yet.
	kBundleAbsent,
	// The executable, without the marker of this kext's wire version.
	kBundleOtherVersion,
	// The executable and the marker: the bundle to register for.
	kBundleOurs,
};

UInt32 bundleState()
{
	if (!bundle.lock)
		return kBundleSettled;
	IOLockLock(bundle.lock);
	UInt32 state = bundle.state;
	IOLockUnlock(bundle.lock);
	return state;
}

// Moves the watch from Watching to `to`, and ends the repeating check where `to` is not Watching;
// false where it was no longer Watching.
bool leaveWatching(UInt32 to)
{
	IOLockLock(bundle.lock);
	bool moved = bundle.state == kBundleWatching;
	if (moved)
		bundle.state = to;
	IOLockUnlock(bundle.lock);
	if (moved)
		thread_call_cancel(bundle.call);
	return moved;
}

// Whether `path` is there.
bool onDisk(const char *path, vfs_context_t context)
{
	vnode_t found = nullptr;
	errno_t error = vnode_lookup(path, 0, &found, context);
	if (!error)
		vnode_put(found);
	return !error;
}

// RgfxGate's install pass, from its property on IOResources (above).
RgfxGatePass gatePass()
{
	IOService *resources = IOService::getResourceService();
	OSObject *value = resources ? resources->copyProperty(kRgfxGateInstallDoneKey) : nullptr;
	OSBoolean *done = OSDynamicCast(OSBoolean, value);
	RgfxGatePass pass = !done ? kRgfxGateAbsent
	                          : done->isTrue() ? kRgfxGateDone : kRgfxGateInstalling;
	if (value)
		value->release();
	return pass;
}

// The number RgfxGate's last install pass published (kRgfxGateInstallResultKey) into `result`;
// false where it published none.
bool gateResult(uint32_t *result)
{
	IOService *resources = IOService::getResourceService();
	OSObject *value = resources ? resources->copyProperty(kRgfxGateInstallResultKey) : nullptr;
	OSNumber *number = OSDynamicCast(OSNumber, value);
	if (number)
		*result = number->unsigned32BitValue();
	if (value)
		value->release();
	return number != nullptr;
}

// Whether RgfxGate's pass, `pass` as gatePass read it, ended with its own bundle in place
// (rgfxGateAdmits). A pass publishes its result before it publishes itself ended, so a pass read
// as ended has its result there.
bool gateAdmits(RgfxGatePass pass)
{
	uint32_t result = 0;
	const bool told = gateResult(&result);
	return rgfxGateAdmits(pass, told, result);
}

// The wire version of the marker another version's bundle carries, 1 to kRgfxOtherMarkerMax,
// `name` the accelerator's MetalPluginName; 0 where it carries none of theirs.
unsigned otherMarker(const char *name)
{
	vfs_context_t context = vfs_context_create(nullptr);
	if (!context)
		return 0;
	unsigned version = 0;
	for (unsigned v = 1; v <= kRgfxOtherMarkerMax && version == 0; v++) {
		RgfxBundlePaths paths;
		if (v != RGFX_VERSION && rgfxBundlePaths(name, v, &paths) && onDisk(paths.marker, context))
			version = v;
	}
	vfs_context_rele(context);
	return version;
}

// Which bundle is on disk (above); none before the root file system is mounted.
BundleFound bundleOnDisk()
{
	vnode_t root = vfs_rootvnode();
	if (!root)
		return kBundleAbsent;
	vnode_put(root);
	vfs_context_t context = vfs_context_create(nullptr);
	if (!context)
		return kBundleAbsent;
	BundleFound found = kBundleAbsent;
	if (onDisk(bundle.paths.executable, context))
		found = onDisk(bundle.paths.marker, context) ? kBundleOurs : kBundleOtherVersion;
	vfs_context_rele(context);
	return found;
}

void armBundleCheck()
{
	uint64_t deadline = 0;
	clock_interval_to_deadline(kBundleCheckMs, kMillisecondScale, &deadline);
	thread_call_enter_delayed(bundle.call, deadline);
}

// Registers the accelerator, which the caller moved to Registering, and marks it Registered once
// registerService returns: synchronously, so the matching (and Metal's notification) is done.
void registerAccelerator(RgfxAccelerator *accelerator, const char *when)
{
	IOLog("RgfxAccelerator: the bundle is at %s%s: registered\n", bundle.paths.executable, when);
	accelerator->registerService(kIOServiceSynchronous);
	accelerator->publishHevcEncoder();
	IOLockLock(bundle.lock);
	bundle.state = kBundleRegistered;
	IOLockUnlock(bundle.lock);
}

// The repeating check, on a thread call: registers the accelerator once the bundle is there and
// the framebuffer has started.
void checkBundle(thread_call_param_t accelerator, thread_call_param_t)
{
	IOLockLock(bundle.lock);
	bundle.running = true;
	IOLockUnlock(bundle.lock);
	// The pass first: once it has ended, the disk holds what it left.
	const bool admitted = gateAdmits(gatePass());
	const bool ours = admitted && bundleOnDisk() == kBundleOurs;
	const bool framebuffer = static_cast<RgfxAccelerator *>(accelerator)->framebufferStarted();
	bool found = rgfxBundleRegisters(admitted, ours, framebuffer);
	if (ours && !framebuffer && !bundle.toldFramebuffer) {
		bundle.toldFramebuffer = true;
		IOLog("RgfxAccelerator: the bundle is at %s, and the framebuffer has not started: not "
		      "registered until it has\n",
		      bundle.paths.executable);
	}
	IOLockLock(bundle.lock);
	bool watching = bundle.state == kBundleWatching;
	if (watching && found)
		bundle.state = kBundleRegistering;
	else if (watching)
		armBundleCheck();
	IOLockUnlock(bundle.lock);
	if (watching && found)
		registerAccelerator(static_cast<RgfxAccelerator *>(accelerator), "");
	IOLockLock(bundle.lock);
	bundle.running = false;
	IOLockWakeup(bundle.lock, &bundle.running, false);
	IOLockUnlock(bundle.lock);
}

// The device's GPU busy time and its statistics (RgfxGpuTime.hpp).
// The busy time every client charged, added atomically (addGpuBusy); and the repeating tick that
// publishes its share of each second as PerformanceStatistics, as Intel's and AMD's accelerators
// publish theirs, so an idle device reads 0 again. Under lock: whether the tick runs and whether
// the stop has begun (stop waits for a running tick, as for the bundle's check).
volatile SInt64 gpuBusyNs = 0;
struct GpuStats {
	IOLock *lock;
	thread_call_t call;
	bool running;
	bool stopping;
	// The tick's own: the busy time and the uptime at the last tick.
	uint64_t lastBusy;
	uint64_t lastTickNs;
};
GpuStats gpuStats = {nullptr, nullptr, false, false, 0, 0};

// The statistics' period: 1 s.
constexpr uint32_t kGpuStatsMs = 1000;

// Under gpuStats.lock.
void armGpuStats()
{
	uint64_t deadline = 0;
	clock_interval_to_deadline(kGpuStatsMs, kMillisecondScale, &deadline);
	thread_call_enter_delayed(gpuStats.call, deadline);
}

// The tick: the share of the last period the device was busy, published under the keys the
// GPU History and other monitors read, with no lock of the kext's held.
void tickGpuStats(thread_call_param_t accelerator, thread_call_param_t)
{
	IOLockLock(gpuStats.lock);
	if (gpuStats.stopping) {
		IOLockUnlock(gpuStats.lock);
		return;
	}
	gpuStats.running = true;
	IOLockUnlock(gpuStats.lock);
	const uint64_t now = rgfxUptimeNs();
	const uint64_t busy = static_cast<uint64_t>(OSAddAtomic64(0, &gpuBusyNs));
	const uint32_t share = gpuStats.lastTickNs == 0
	                           ? 0
	                           : rgfxGpuUtilization(busy - gpuStats.lastBusy,
	                                                now - gpuStats.lastTickNs);
	gpuStats.lastBusy = busy;
	gpuStats.lastTickNs = now;
	OSDictionary *stats = OSDictionary::withCapacity(4);
	OSNumber *percent = OSNumber::withNumber(static_cast<unsigned long long>(share), 32);
	OSNumber *none = OSNumber::withNumber(0ULL, 32);
	if (stats && percent && none) {
		stats->setObject("Device Utilization %", percent);
		stats->setObject("GPU Activity(%)", percent);
		stats->setObject("Renderer Utilization %", percent);
		stats->setObject("Tiler Utilization %", none);
		static_cast<RgfxAccelerator *>(accelerator)->setProperty("PerformanceStatistics", stats);
	}
	OSSafeReleaseNULL(none);
	OSSafeReleaseNULL(percent);
	OSSafeReleaseNULL(stats);
	IOLockLock(gpuStats.lock);
	gpuStats.running = false;
	if (!gpuStats.stopping)
		armGpuStats();
	IOLockWakeup(gpuStats.lock, &gpuStats.running, false);
	IOLockUnlock(gpuStats.lock);
}

// Starts the tick; nothing where there is no memory for it (the statistics then stay unpublished).
void startGpuStats(RgfxAccelerator *accelerator)
{
	// The lock a stop left is taken again (it is never freed: stopGpuStats).
	IOLock *lock = gpuStats.lock ? gpuStats.lock : IOLockAlloc();
	thread_call_t call = thread_call_allocate(tickGpuStats, accelerator);
	if (!lock || !call) {
		if (lock && lock != gpuStats.lock)
			IOLockFree(lock);
		if (call)
			thread_call_free(call);
		return;
	}
	gpuStats.lock = lock;
	IOLockLock(gpuStats.lock);
	gpuStats.call = call;
	gpuStats.running = false;
	gpuStats.stopping = false;
	gpuStats.lastBusy = 0;
	gpuStats.lastTickNs = 0;
	armGpuStats();
	IOLockUnlock(gpuStats.lock);
}

// Ends the tick: once the stop has begun no tick arms another, a pending one is cancelled, and a
// running one, however far it got, is waited for (thread_call_cancel_wait), so none runs after.
// The lock stays, as the bundle's check's does: a tick that began before the stop may still take
// it as it ends.
void stopGpuStats()
{
	if (!gpuStats.lock || !gpuStats.call)
		return;
	IOLockLock(gpuStats.lock);
	gpuStats.stopping = true;
	IOLockUnlock(gpuStats.lock);
	thread_call_cancel_wait(gpuStats.call);
	IOLockLock(gpuStats.lock);
	while (gpuStats.running)
		IOLockSleep(gpuStats.lock, &gpuStats.running, THREAD_UNINT);
	IOLockUnlock(gpuStats.lock);
	thread_call_free(gpuStats.call);
	gpuStats.call = nullptr;
}
} // namespace

void RgfxAccelerator::addGpuBusy(uint64_t ns)
{
	OSAddAtomic64(static_cast<SInt64>(ns), &gpuBusyNs);
}

bool RgfxAccelerator::watchBundle()
{
	OSString *name = OSDynamicCast(OSString, getProperty("MetalPluginName"));
	if (!name) {
		IOLog("RgfxAccelerator: no MetalPluginName: not registered\n");
		return false;
	}
	const char *n = name->getCStringNoCopy();
	if (!rgfxBundlePaths(n, RGFX_VERSION, &bundle.paths)) {
		IOLog("RgfxAccelerator: MetalPluginName %s is too long: not registered\n", n);
		return false;
	}
	IOLock *lock = IOLockAlloc();
	thread_call_t call = thread_call_allocate(checkBundle, this);
	if (!lock || !call) {
		IOLog("RgfxAccelerator: no memory for the bundle's check: not registered\n");
		if (lock)
			IOLockFree(lock);
		if (call)
			thread_call_free(call);
		return false;
	}
	bundle.call = call;
	bundle.lock = lock;
	IOLockLock(bundle.lock);
	armBundleCheck();
	IOLockUnlock(bundle.lock);
	return true;
}

void RgfxAccelerator::settleBundle()
{
	// What the host is told (tellBundle): the accelerator's own bundle, unless the last check
	// below leaves it unregistered.
	uint32_t told = RGFX_GUEST_BUNDLE_OURS;
	unsigned version = 0;
	RgfxGatePass gate = gatePass();
	if (bundleState() == kBundleWatching) {
		for (UInt32 waited = 0; gate == kRgfxGateInstalling && waited < kGatePassWaitMs;
		     waited += kGatePassLookMs) {
			IOSleep(kGatePassLookMs);
			gate = gatePass();
		}
		BundleFound found = gate == kRgfxGateInstalling ? kBundleAbsent : bundleOnDisk();
		// The framebuffer that calls this is registered, its start under way or done: its
		// connection is the server's first.
		if (rgfxBundleRegisters(gateAdmits(gate), found == kBundleOurs, true)) {
			if (leaveWatching(kBundleRegistering))
				registerAccelerator(this, " as WindowServer opens the display");
		} else if (leaveWatching(kBundleSettled)) {
			told = gate == kRgfxGateInstalling    ? RGFX_GUEST_BUNDLE_GATE_BUSY
			       : found == kBundleOtherVersion ? RGFX_GUEST_BUNDLE_OTHER_VERSION
			       : found == kBundleOurs         ? RGFX_GUEST_BUNDLE_NOT_ADMITTED
			                                      : RGFX_GUEST_BUNDLE_ABSENT;
			OSString *name = OSDynamicCast(OSString, getProperty("MetalPluginName"));
			if (told == RGFX_GUEST_BUNDLE_OTHER_VERSION && name)
				version = otherMarker(name->getCStringNoCopy());
			if (gate == kRgfxGateInstalling)
				IOLog("RgfxAccelerator: RgfxGate's install pass has not ended as WindowServer "
				      "opens the display: not registered this boot\n");
			else if (found == kBundleOtherVersion)
				IOLog("RgfxAccelerator: the bundle at %s is not of wire version %u (no %s) as "
				      "WindowServer opens the display: not registered this boot. The bundle, the "
				      "kext and the host must come from one build.\n",
				      bundle.paths.executable, RGFX_VERSION, bundle.paths.marker);
			else if (found == kBundleOurs)
				IOLog("RgfxAccelerator: RgfxGate's install pass did not leave its own bundle at %s "
				      "as WindowServer opens the display, and macOS refuses any other: not "
				      "registered this boot\n",
				      bundle.paths.executable);
			else
				IOLog("RgfxAccelerator: no bundle at %s as WindowServer opens the display: not "
				      "registered this boot\n",
				      bundle.paths.executable);
		}
	}
	// A registration the repeating check began finishes before the connection is made.
	for (UInt32 waited = 0; bundleState() == kBundleRegistering && waited < kBundleRegisterWaitMs;
	     waited++)
		IOSleep(1);
	tellBundle(told, version, gate);
}

void RgfxAccelerator::tellBundle(uint32_t found, unsigned version, unsigned pass)
{
	if (!bundle.lock || !registers)
		return;
	IOLockLock(bundle.lock);
	const bool first = !bundle.toldHost;
	bundle.toldHost = true;
	IOLockUnlock(bundle.lock);
	if (!first)
		return;
	uint32_t result = 0;
	const bool published = gateResult(&result);
	writeRegister(RGFX_REG_GUEST_BUNDLE,
	              rgfxGuestBundleValue(found, version, static_cast<RgfxGatePass>(pass), published,
	                                   result));
}

#if defined(__arm64e__)
namespace {
// How long a process's read of MetalPluginName waits for RgfxGate's pass of its root, and how
// often it looks.
constexpr UInt32 kMetalNameHoldMs = 10000;
constexpr UInt32 kMetalNameLookMs = 10;

// The root file system's id (RgfxGate's rootId, RgfxGateInstall.cpp, kept in step by hand); false
// before there is a root.
bool rootId(unsigned long long *id)
{
	vnode_t root = vfs_rootvnode();
	if (!root)
		return false;
	mount_t mp = vnode_mount(root);
	struct vfsstatfs *st = mp ? vfs_statfs(mp) : nullptr;
	if (st)
		*id = (static_cast<unsigned long long>(static_cast<uint32_t>(st->f_fsid.val[0])) << 32) |
		      static_cast<uint32_t>(st->f_fsid.val[1]);
	vnode_put(root);
	return st != nullptr;
}

// Whether a read of MetalPluginName on the current root waits (rgfxMetalNameWaits), from
// RgfxGate's property on IOResources and the root.
bool metalNameWaits()
{
	IOService *resources = IOService::getResourceService();
	OSObject *value = resources ? resources->copyProperty(kRgfxGatePassRootKey) : nullptr;
	OSNumber *number = OSDynamicCast(OSNumber, value);
	const bool watching = number != nullptr;
	const unsigned long long passRoot = number ? number->unsigned64BitValue() : 0;
	if (value)
		value->release();
	unsigned long long root = 0;
	const bool haveRoot = watching && rootId(&root);
	return rgfxMetalNameWaits(watching, passRoot, haveRoot, root);
}

bool isMetalName(const char *key)
{
	return key && !strcmp(key, "MetalPluginName");
}

// A boot that starts in arm64's BaseSystem (FileVault's unlock, Recovery) registers the
// accelerator there, once RgfxGate's pass has put the bundle into the BaseSystem's temporary Data
// volume. The unlock then leaves for the full system by a userspace reboot that keeps the kernel,
// and the accelerator stays registered: the full system's WindowServer finds it at once, while
// RgfxGate's pass of the full system's Data volume, whose bundle may be another build's, has not
// run yet. Metal reads MetalPluginName before it loads the bundle the name names, so a process's
// read waits here, with no lock held, until the pass of its root has ended (RgfxGate publishes the
// root each pass ends under), up to kMetalNameHoldMs. A read in the kernel, and every read on a
// boot that starts in its full system, where RgfxGate publishes no root, goes on at once.
void holdMetalName(const char *what)
{
	if (proc_selfpid() == 0 || !metalNameWaits())
		return;
	UInt32 waited = 0;
	bool waits = true;
	while (waits && waited < kMetalNameHoldMs) {
		IOSleep(kMetalNameLookMs);
		waited += kMetalNameLookMs;
		waits = metalNameWaits();
	}
	char name[64] = {};
	proc_selfname(name, sizeof(name));
	if (waits)
		IOLog("RgfxAccelerator: %s (pid %d) read %s on a root RgfxGate's pass has not reached in "
		      "%u ms: answered without it\n",
		      name, proc_selfpid(), what, waited);
	else
		IOLog("RgfxAccelerator: %s (pid %d) read %s on a root RgfxGate's pass had not reached: "
		      "held %u ms, until the pass ended\n",
		      name, proc_selfpid(), what, waited);
}
} // namespace
#endif

// MARK: - Registers

UInt32 RgfxAccelerator::readRegister(UInt32 offset) const
{
	return rgfxDeviceRead32(registers, offset, mailbox);
}

void RgfxAccelerator::writeRegister(UInt32 offset, UInt32 value)
{
	rgfxDeviceWrite32(registers, offset, value, mailbox);
}

uint64_t RgfxAccelerator::featureWord() const
{
	return featureCopy.get([this] { return readFeatureWord(); });
}

void RgfxAccelerator::resumedOnHost()
{
	if (featureCopy.kept())
		featureCopy.keep(readFeatureWord());
}

uint64_t RgfxAccelerator::readFeatureWord() const
{
	const uint64_t offered = (static_cast<uint64_t>(readRegister(RGFX_REG_FEATURES_HI)) << 32) |
	                         readRegister(RGFX_REG_FEATURES_LO);
	const uint64_t taken = (static_cast<uint64_t>(readRegister(RGFX_REG_DRIVER_FEATURES_HI)) << 32) |
	                       readRegister(RGFX_REG_DRIVER_FEATURES_LO);
	return rgfxFeatureWord(offered, taken);
}

uint32_t RgfxAccelerator::featureExtTaken() const
{
	return readRegister(RGFX_REG_DRIVER_FEATURES_EXT);
}

// MARK: - IOService

namespace {
// The size, in bits, of the driver keys' numbers: 64, as the kernel makes a plist's <integer>, so
// a process reads each as a 64-bit CFNumber (kCFNumberSInt64Type).
constexpr unsigned kDriverKeyNumberBits = 64;

// The renderer ID the video driver's IOVARendererID carries: the AMD Navi family's, as an
// iMac20,1's Radeon Pro answers (the bundle's RgfxVideoDriver.cpp answers the same).
constexpr unsigned long long kVideoRendererID = 0x1020004ull;

// The accelerator's driver keys, on its registry entry, where the guest's frameworks read them:
// Metal the bundle and the class it makes the device of (MetalPluginName, MetalPluginClassName),
// OpenGL its renderer (IOGLBundleName), the display pipe's capabilities (AcceleratorProperties),
// and the display count (DisplayPortCount); the same on x86-64 and arm64. AppleGVA's video driver
// is named where the host decodes video, on x86-64 (publishVideoCodecs). The personality holds
// only what matches the provider and names the driver: Graft records the rest of a personality as
// the provider's matching. Set at the start of start, before registerService lets any process
// find the accelerator and before the bundle's check reads MetalPluginName.
bool setDriverKeys(IOService *service)
{
	OSDictionary *pipe = OSDictionary::withCapacity(2);
	OSDictionary *accel = OSDictionary::withCapacity(2);
	OSString *category = OSString::withCString("IOAccelerator");
	OSNumber *ports = OSNumber::withNumber(1ull, kDriverKeyNumberBits);
	bool set = pipe && accel && category && ports &&
	           pipe->setObject("DisplayPipeSupported", kOSBooleanTrue) &&
	           pipe->setObject("TransactionsSupported", kOSBooleanTrue) &&
	           accel->setObject("IOAccelDisplayPipeCapabilities", pipe) &&
	           accel->setObject("IOMatchCategory", category) &&
	           service->setProperty("AcceleratorProperties", accel) &&
	           service->setProperty("DisplayPortCount", ports) &&
	           service->setProperty("IOGLBundleName", "AppleMetalOpenGLRenderer") &&
	           service->setProperty("MetalPluginClassName", "RgfxMetalDevice") &&
	           service->setProperty("MetalPluginName", "reims-graphics");
	OSSafeReleaseNULL(ports);
	OSSafeReleaseNULL(category);
	OSSafeReleaseNULL(accel);
	OSSafeReleaseNULL(pipe);
	return set;
}
} // namespace

bool RgfxAccelerator::start(IOService *provider)
{
	ReimsGraphics *fb = nullptr;
	if (!setDriverKeys(this)) {
		IOLog("RgfxAccelerator: no memory for its driver keys: not starting\n");
		return false;
	}
	pci = OSDynamicCast(IOPCIDevice, provider);
	if (!pci)
		return false;
	// The framebuffer enables these too; doing so again is harmless. The
	// accelerator needs BAR 0 for the doorbell and BAR 2 to hand to the bundle.
	pci->setMemoryEnable(true);
	// setBusMasterEnable rather than setBusLeadEnable, which macOS 11 does not export: a call
	// through IOPCIDevice's vtable, the same slot on macOS 11 to 26 (ReimsGraphics::start).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	pci->setBusMasterEnable(true);
#pragma clang diagnostic pop

	if (!rgfxMapRegisters(pci, "RgfxAccelerator", &registerMap, &registers, &mailbox))
		goto fail;

	if (!rgfxFindRegion(pci, "RgfxAccelerator", registers, mailbox, RGFX_ALLOCATIONS_OFFSET,
	                    &region, &regionSize))
		goto fail;

	// The Metal discovery keys (MetalPluginName / MetalPluginClassName) that make Metal
	// load the bundle are on this service already (setDriverKeys, above); so is
	// IOGLBundleName, the GL renderer OpenGL loads for it (AppleMetalOpenGLRenderer,
	// which runs on the bundle's Metal device). The
	// accelerator does not touch pixels or the control ring (the framebuffer owns
	// those); it only publishes those keys and vends the region-map + doorbell user
	// client. registerService lets Metal's IOServiceMatching("IOAccelerator")
	// notification see it, once the bundle is on disk ("The bundle", above).
	if (!super::start(provider))
		goto fail;
	// The accelerator's index, the one the framebuffer names it by (ReimsGraphics' IOAccelIndex):
	// IOPresentment reads it here, before registerService, to match the display to this GPU.
	setProperty(kIOAccelIndexKey, 0ull, 32);
	// The GPU's memory, as a Mac's GPU states it (RgfxMemorySize.hpp): VRAM,totalMB on the PCI
	// device, where system_profiler reads a discrete GPU's, and on the accelerator, where an
	// Intel GPU states it. A host that gave no working set has none stated.
	{
		RgfxMemorySize memory;
		if (readMemorySize(&memory) && memory.vramMB) {
			pci->setProperty("VRAM,totalMB", memory.vramMB, 32);
			setProperty("VRAM,totalMB", memory.vramMB, 32);
		}
	}
	// The GPU's name, as a Mac's GPU states it (RgfxDeviceName.hpp): `model` on the PCI device,
	// which System Information shows as its Chipset Model. On an arm64 guest a host that gave no
	// name has none stated.
	{
		uint8_t model[kRgfxDeviceModelMax];
		const size_t length = readDeviceModel(model);
		if (OSData *data = length ? OSData::withBytes(model, static_cast<unsigned>(length)) : nullptr) {
			pci->setProperty("model", data);
			data->release();
		}
	}
	// The GPU's class, as a Mac's GPU states it (RgfxPciClass.hpp): `class-code` on the PCI
	// device, where software in the guest lists the Mac's GPUs.
	if (OSData *data = OSData::withBytes(kRgfxMacGpuClassCode, sizeof(kRgfxMacGpuClassCode))) {
		pci->setProperty("class-code", data);
		data->release();
	}
	nameProviderForVideo();
	// AppleGVA reads the video codecs off this service once Metal's matching sees it, after
	// registerService.
	publishVideoCodecs();
	// Before any process that lays out a surface: WindowServer starts after the kernel's boot.
	setSurfaceLimits();
	// Name this accelerator on the framebuffer, if it has started already (else the display
	// pipe's first association does).
	if (!keptLock)
		keptLock = IOLockAlloc();
	OSSafeReleaseNULL(fb);
	fb = copyFramebuffer();
	// The display count, where the framebuffer drives more than one (ReimsGraphics' start sets it
	// too, where it starts after).
	if (fb && fb->drivenDisplays() > 1)
		setProperty("DisplayPortCount", static_cast<unsigned long long>(fb->drivenDisplays()), 64);
	// Without the check (no bundle named, no memory for it) the accelerator stays unregistered,
	// as without the bundle.
	if (watchBundle())
		IOLog("RgfxAccelerator: ready, region 0x%llx bytes, framebuffer %s; registers once %s "
		      "and %s are on disk\n",
		      regionSize, fb ? "named" : "not yet started", bundle.paths.executable,
		      bundle.paths.marker);
	// The GPU statistics (RgfxGpuTime.hpp).
	startGpuStats(this);
	OSSafeReleaseNULL(fb);
	return true;
fail:
	// What the start mapped goes at the free.
	return false;
}

void RgfxAccelerator::stop(IOService *provider)
{
	// The GPU statistics' tick ends first: it reaches the accelerator's properties.
	stopGpuStats();
	// The check ends: a pending one is cancelled, a running one (registerService included)
	// finishes first, and one that starts after finds the watch settled and does nothing.
	if (bundle.lock) {
		leaveWatching(kBundleSettled);
		IOLockLock(bundle.lock);
		while (bundle.running)
			IOLockSleep(bundle.lock, &bundle.running, THREAD_UNINT);
		IOLockUnlock(bundle.lock);
		thread_call_free(bundle.call);
	}
	// The HEVC encoder's nub hangs off IOResources, which stays (publishHevcEncoder).
	if (hevcEncoder)
		hevcEncoder->terminate();
	OSSafeReleaseNULL(hevcEncoder);
	// The framebuffer stops calling queueFilter, queueInterrupt and the release hook (and lets
	// this accelerator go).
	if (ReimsGraphics *fb = copyFramebuffer()) {
		fb->setQueueInterrupt(nullptr, nullptr, nullptr);
		fb->setReleaseAnswer(nullptr, nullptr);
		fb->release();
	}
	if (keptLock) {
		IOLockLock(keptLock);
		ReimsGraphics *kept = keptFramebuffer;
		keptFramebuffer = nullptr;
		IOLockUnlock(keptLock);
		OSSafeReleaseNULL(kept);
	}
	super::stop(provider);
}

// The registers' mapping and the region's descriptor stay until the accelerator is freed, not
// just stopped: a CPU lock of a surface in any process (the surfaces' control function,
// RgfxAcceleratorLocks.cpp) and the release worker reach the accelerator with no client of its
// own, and may write a block's runs through the region (writeRuns) after its stop.
void RgfxAccelerator::free()
{
	OSSafeReleaseNULL(region);
	OSSafeReleaseNULL(registerMap);
	registers = nullptr;
	super::free();
}


// MARK: - The user client

IOReturn RgfxAccelerator::newUserClient(task_t owningTask, void *securityID, UInt32 type,
                                        OSDictionary *properties, IOUserClient **handler)
{
	// The types served: the display pipe (4), the one the IOGPUMetalDevice base builds its
	// device over (5), ours, and a GL window's drawable (7) and surface (0x20)
	// (RgfxGLUserClients.hpp). Any other is refused, logged once per type. IOAccel surfaces (0)
	// are among them: CoreDisplay opens them at display start for its display surface, and maps
	// the framebuffer's memory for it when they are refused.
	RgfxCaller caller;
	// Unregistered, without its bundle, the accelerator is no GPU ("The bundle"): a task that
	// reaches it by path (the framebuffer's IOAccelTypes) is refused, logged once per type.
	UInt32 standing = bundleState();
	if (standing != kBundleRegistering && standing != kBundleRegistered) {
		static char site;
		if (rgfxFirstCalls(&site, type, 1))
			IOLog("RGFX: user client type %u from %s[%d] refused: the accelerator is not "
			      "registered\n",
			      type, caller.name, caller.pid);
		return kIOReturnNotReady;
	}
	if (type == kRgfxClipboardClient) {
		if (!(featureExtTaken() & RGFX_FEATURE_EXT_CLIPBOARD))
			return kIOReturnUnsupported;
		return openClient(OSTypeAlloc(RgfxClipboardUserClient), owningTask, securityID, type,
		                  properties, kIOReturnNotPrivileged, handler);
	}
	if (type == kRgfxDisplayPipeUserClientType)
		return newDisplayPipe(owningTask, securityID, type, properties, handler);
	if (type == kRgfxGLDrawableUserClientType || type == kRgfxGLSurfaceUserClientType)
		return newGLClient(owningTask, securityID, type, properties, handler);
	if (type != kRgfxAccelUserClientType && type != kRgfxIOGPUDeviceUserClientType) {
		static char site;
		if (rgfxFirstCalls(&site, type, 1))
			IOLog("RGFX: user client type %u from %s[%d] is not supported\n", type, caller.name,
			      caller.pid);
		return kIOReturnUnsupported;
	}

	return openClient(OSTypeAlloc(RgfxAcceleratorUserClient), owningTask, securityID, type, properties,
	                  kIOReturnBadArgument, handler);
}

IOReturn RgfxAccelerator::openClient(IOUserClient *client, task_t owningTask, void *securityID,
                                     UInt32 type, OSDictionary *properties, IOReturn refused,
                                     IOUserClient **handler)
{
	if (!client)
		return kIOReturnNoMemory;
	if (!client->initWithTask(owningTask, securityID, type, properties)) {
		client->release();
		return refused;
	}
	if (!client->attach(this)) {
		client->release();
		return kIOReturnInternalError;
	}
	if (!client->start(this)) {
		client->detach(this);
		client->release();
		return kIOReturnInternalError;
	}
	*handler = client;
	return kIOReturnSuccess;
}

// The display pipe WindowServer presents through (RgfxDisplayPipeUserClient).
IOReturn RgfxAccelerator::newDisplayPipe(task_t owningTask, void *securityID, UInt32 type,
                                         OSDictionary *properties, IOUserClient **handler)
{
	return openClient(OSTypeAlloc(RgfxDisplayPipeUserClient), owningTask, securityID, type, properties,
	                  kIOReturnBadArgument, handler);
}

// A GL window's drawable or surface (RgfxGLUserClients.hpp).
IOReturn RgfxAccelerator::newGLClient(task_t owningTask, void *securityID, UInt32 type,
                                      OSDictionary *properties, IOUserClient **handler)
{
	IOUserClient *client = nullptr;
	if (type == kRgfxGLDrawableUserClientType)
		client = OSTypeAlloc(RgfxGLDrawableUserClient);
	else
		client = OSTypeAlloc(RgfxGLSurfaceUserClient);
	return openClient(client, owningTask, securityID, type, properties, kIOReturnNoResources,
	                  handler);
}

// MARK: - Reached from the user client

ReimsGraphics *RgfxAccelerator::copyFramebuffer()
{
	// The one kept, while it is live: a lookup walks the PCI device's clients and builds this
	// accelerator's path under the registry's lock, which every message the kext posts paid for.
	// One that stopped or was terminated is let go, and the lookup made again (RgfxKeptService.hpp).
	KeptOps ops;
	if (keptLock) {
		ReimsGraphics *dropped = nullptr;
		IOLockLock(keptLock);
		ReimsGraphics *kept = rgfxKeptTake(keptFramebuffer, ops, &dropped);
		IOLockUnlock(keptLock);
		OSSafeReleaseNULL(dropped);
		if (kept)
			return kept;
	}
	if (!pci)
		return nullptr;
	ReimsGraphics *found = nullptr;
	OSIterator *clients = pci->getClientIterator();
	if (clients) {
		// Display 0's, which owns the device: the other displays' framebuffers (heads) are the
		// PCI device's clients too.
		while (OSObject *o = clients->getNextObject()) {
			found = OSDynamicCast(ReimsGraphics, o);
			if (found && !found->isHead()) {
				found->retain();
				break;
			}
			found = nullptr;
		}
		clients->release();
	}
	// Named by this accelerator's path as it stands (RgfxAccelTypes.hpp), on every display's
	// framebuffer: the framebuffer, started first, named it through the PCI device's name before
	// nameProviderForVideo renamed the device GFX0, a path that no longer leads anywhere.
	if (found) {
		char path[512];
		int length = sizeof(path);
		if (getPath(path, &length, gIOServicePlane))
			found->nameAccelerator(path);
	}
	// Kept once it is live, as named: the rename is this accelerator's own, at its start, before
	// any lookup (nameProviderForVideo), so the path stays as it stands now.
	if (found && keptLock) {
		IOLockLock(keptLock);
		rgfxKeptOffer(keptFramebuffer, ops, found);
		IOLockUnlock(keptLock);
	}
	return found;
}

ReimsGraphics *RgfxAccelerator::copyDisplay(UInt32 display)
{
	ReimsGraphics *fb = copyFramebuffer();
	if (!fb)
		return nullptr;
	ReimsGraphics *driver = fb->copyDisplay(display);
	fb->release();
	return driver;
}

bool RgfxAccelerator::framebufferStarted()
{
	ReimsGraphics *fb = copyFramebuffer();
	const bool started = fb && fb->hasStarted();
	OSSafeReleaseNULL(fb);
	return started;
}

IODeviceMemory *RgfxAccelerator::copyRegion() const
{
	if (region)
		region->retain();
	return region;
}

bool RgfxAccelerator::readMemorySize(RgfxMemorySize *out) const
{
	if (!region)
		return false;
	// The device info's pages that hold the two answers, mapped into the kernel write-back as
	// the user client's device info is: the region is BAR memory, which a physical copy does not
	// read.
	const UInt64 first = RGFX_DEVICE_INFO_OFFSET + kRgfxMemorySizeFirst;
	const UInt64 page = first & ~0xfffull;
	const UInt64 length =
	    ((RGFX_DEVICE_INFO_OFFSET + kRgfxMemorySizeEnd + 0xfffull) & ~0xfffull) - page;
	IOMemoryMap *map = region->createMappingInTask(
	    kernel_task, 0, kIOMapAnywhere | kIOMapCopybackCache | kIOMapReadOnly, page, length);
	if (!map)
		return false;
	*out = rgfxMemorySizeFrom(reinterpret_cast<const uint8_t *>(map->getVirtualAddress()) +
	                          (first - page));
	map->release();
	return true;
}

size_t RgfxAccelerator::readDeviceModel(uint8_t (&out)[kRgfxDeviceModelMax]) const
{
	const void *info = nullptr;
	IOMemoryMap *map = mapDeviceInfo(kRgfxDeviceNameEnd, &info);
	if (!map)
		return 0;
	const size_t length =
	    rgfxDeviceModelFrom(static_cast<const uint8_t *>(info) + kRgfxDeviceNameFirst, out);
	map->release();
	return length;
}

IOMemoryMap *RgfxAccelerator::mapDeviceInfo(UInt64 size, const void **info) const
{
	if (!region)
		return nullptr;
	// Its pages, mapped into the kernel write-back as the framebuffer maps the rings: the
	// region is BAR memory, which a physical copy does not read.
	const UInt64 page = RGFX_DEVICE_INFO_OFFSET & ~0xfffull;
	const UInt64 length = ((RGFX_DEVICE_INFO_OFFSET + size + 0xfffull) & ~0xfffull) - page;
	IOMemoryMap *map = region->createMappingInTask(
	    kernel_task, 0, kIOMapAnywhere | kIOMapCopybackCache | kIOMapReadOnly, page, length);
	if (map)
		*info = reinterpret_cast<const UInt8 *>(map->getVirtualAddress()) +
		        (RGFX_DEVICE_INFO_OFFSET - page);
	return map;
}

void RgfxAccelerator::nameProviderForVideo()
{
	// AppleGVA's hardware video routes to its vendor driver through the GPU it finds by the
	// name real AMD Macs give the GPU's PCI device, GFX0 (on an iMac20,1 with
	// forceOfflineRenderer it looks for GFX0/IGPU). HEVC decode needs it: without it
	// VTDecompressionSessionCreate refuses every HEVC stream with -12913 and our driver is
	// never called, while H.264 decodes all the same and the IOGVACodec name makes no
	// difference (measured on the msi 5080, 2026-11-03: three boots with the provider's
	// default name refused HEVC, a fourth that only named it GFX0 decoded every frame). So
	// the provider is named GFX0, as the hardware does, before registerService lets any
	// AppleGVA lookup see it. Where another device already carries the name (a renamer like
	// WhateverGreen, or a second GPU), the name is left as it was, so two GFX0s are never
	// published.
	if (OSDictionary *match = IOService::nameMatching("GFX0")) {
		IOService *existing = IOService::copyMatchingService(match);
		match->release();
		if (existing) {
			IOLog("RgfxAccelerator: a device is already named GFX0; leaving the provider named %s\n",
			      pci->getName());
			existing->release();
			return;
		}
	}
	pci->setName("GFX0");
}

static_assert(kRgfxIOSurfaceNoLimit == kRgfxSurfaceNoLimit, "IOSurfaceRoot's own limit");

void RgfxAccelerator::setSurfaceLimits()
{
	const void *info = nullptr;
	const uint64_t end = kRgfxSurfaceRowsEnd > kRgfxSurfaceLimitsEnd ? kRgfxSurfaceRowsEnd
	                                                                 : kRgfxSurfaceLimitsEnd;
	IOMemoryMap *map = mapDeviceInfo(end, &info);
	if (!map)
		return;
	const uint8_t *bytes = static_cast<const uint8_t *>(info);
	const uint32_t align = rgfxSurfaceRowAlignmentFrom(bytes + kRgfxSurfaceRowsFirst);
	const RgfxSurfaceLimits limits = rgfxSurfaceLimitsFrom(bytes + kRgfxSurfaceLimitsFirst);
	map->release();
	// IOSurfaceRoot starts with IOSurface.kext, which a GPU's accelerator waits for as well.
	OSDictionary *matching = IOService::serviceMatching("IOSurfaceRoot");
	IOService *root =
	    matching ? IOService::waitForMatchingService(matching, kSurfaceRootWaitNs) : nullptr;
	OSSafeReleaseNULL(matching);
	if (!root) {
		IOLog("RgfxAccelerator: no IOSurfaceRoot: surfaces' rows stay at IOSurface's alignment, "
		      "not the host GPU's %u bytes, and IOSurface's limits stay its own\n",
		      align);
		return;
	}
	// The plane offsets IOSurface works out take the host's alignment as the rows do, as the
	// GPU's linear images start there; a mask of 0 ORs nothing in: IOSurface's own alignment
	// where the host asks no more.
	const uint32_t mask = align > kRgfxSurfaceRowsLeast ? align - 1 : 0;
	rgfxIOSurfaceRootUpdateLimits(root, mask, mask, limits.bytesPerRow, limits.width,
	                              limits.height);
	root->release();
	if (align > kRgfxSurfaceRowsLeast)
		IOLog("RgfxAccelerator: IOSurface aligns the bytes per row and plane offsets it works out "
		      "to %u, as the host's GPU takes linear images in place\n",
		      align);
	IOLog("RgfxAccelerator: IOSurface answers surfaces of at most %u x %u and %u bytes a row, as "
	      "the device's textures take them\n",
	      limits.width, limits.height, limits.bytesPerRow);
}

void RgfxAccelerator::publishVideoCodecs()
{
	static_assert(RGFX_VIDEO_CAPS_OFFSET == RGFX_DEVICE_INFO_OFFSET + sizeof(RgfxDeviceInfo),
	              "the video caps follow the device info");
	// An arm64 guest's AppleGVA takes no session to our video driver: named, VideoToolbox would
	// answer hardware HEVC decode that no session can have (RgfxVideoCodecs.hpp).
	if (!kRgfxGuestVideoDriver) {
		IOLog("RgfxAccelerator: an arm64 guest takes no GPU video driver: no video driver for "
		      "AppleGVA\n");
		return;
	}
	const void *info = nullptr;
	IOMemoryMap *map = mapDeviceInfo(sizeof(RgfxDeviceInfo) + sizeof(RgfxVideoCaps), &info);
	if (!map)
		return;
	RgfxVideoCaps caps;
	memcpy(&caps, reinterpret_cast<const UInt8 *>(info) + sizeof(RgfxDeviceInfo), sizeof(caps));
	map->release();
	// AppleGVA's video driver, the bundle (IODVDBundleName), where the host decodes video:
	// named on a host with no decoder, VideoToolbox would answer a hardware H.264 decoder and
	// list a hardware H.264 encoder that no session can have (RgfxVideoCodecs.hpp).
	if (!rgfxDecodesVideo(caps)) {
		IOLog("RgfxAccelerator: the host decodes no video: no video driver for AppleGVA\n");
		return;
	}
	if (OSNumber *renderer = OSNumber::withNumber(kVideoRendererID, kDriverKeyNumberBits)) {
		setProperty("IODVDBundleName", "reims-graphics");
		setProperty("IOGVACodec", "RgfxVideo");
		setProperty("IOVARendererID", renderer);
		renderer->release();
	}
	if (rgfxH264Encode(caps)) {
		OSDictionary *h264 = OSDictionary::withCapacity(2);
		OSNumber *rating = OSNumber::withNumber(kRgfxH264EncodeRating, 32);
		OSNumber *quality = OSNumber::withNumber(kRgfxH264EncodeQualityRating, 32);
		if (h264 && rating && quality && h264->setObject("VTRating", rating) &&
		    h264->setObject("VTQualityRating", quality)) {
			setProperty("IOGVAH264EncodeCapabilities", h264);
			IOLog("RgfxAccelerator: H.264 encode\n");
		}
		OSSafeReleaseNULL(quality);
		OSSafeReleaseNULL(rating);
		OSSafeReleaseNULL(h264);
	}
	// A host that decodes and encodes no H.264: AppleGVA's encoder stays off VideoToolbox's list,
	// where no session on it could be made, and apps take macOS's software encoder.
	if (rgfxHidesH264Encoder(caps)) {
		setProperty("IOGVAEncoderRestricted", kOSBooleanTrue);
		IOLog("RgfxAccelerator: the host encodes no H.264: AppleGVA's encoder is hidden\n");
	}
	RgfxHevcEncode hevcEncode;
	if (rgfxHevcEncode(caps, &hevcEncode)) {
		hevcEncodeLevel = hevcEncode.maxLevel;
		hevcEncodeMain10 = hevcEncode.main10;
	}
	RgfxHevcDecode hevc;
	if (!rgfxHevcDecode(caps, &hevc))
		return;
	OSArray *profiles = OSArray::withCapacity(hevc.count);
	OSDictionary *details = OSDictionary::withCapacity(hevc.count);
	OSDictionary *capabilities = OSDictionary::withCapacity(2);
	OSNumber *level = OSNumber::withNumber(hevc.maxLevel, 32);
	OSDictionary *profileDetail = OSDictionary::withCapacity(1);
	bool made = profiles && details && capabilities && level && profileDetail &&
	            profileDetail->setObject("VTMaxDecodeLevel", level);
	for (uint32_t i = 0; made && i < hevc.count; i++) {
		char key[4];
		snprintf(key, sizeof key, "%u", hevc.profiles[i]);
		OSNumber *profile = OSNumber::withNumber(hevc.profiles[i], 32);
		made = profile && profiles->setObject(profile) && details->setObject(key, profileDetail);
		OSSafeReleaseNULL(profile);
	}
	if (made && capabilities->setObject("VTSupportedProfileArray", profiles) &&
	    capabilities->setObject("VTPerProfileDetails", details)) {
		setProperty("IOGVAHEVCDecode", "1");
		setProperty("IOGVAHEVCDecodeCapabilities", capabilities);
		IOLog("RgfxAccelerator: HEVC decode, %u profiles, level %u\n", hevc.count, hevc.maxLevel);
	}
	OSSafeReleaseNULL(profileDetail);
	OSSafeReleaseNULL(level);
	OSSafeReleaseNULL(capabilities);
	OSSafeReleaseNULL(details);
	OSSafeReleaseNULL(profiles);
}

// The guest's HEVC encoder plug-in (AppleGVAHEVCEncoder) finds a GPU encoder on an x86-64 Mac by
// name alone: the last service named IntelAccelerator whose IOGVACodec names an Intel generation
// ("Gen9" picks the driver at AppleIntelSKLGraphicsVADriver.bundle, which RgfxGate links to the
// bundle), with IOGVAHEVCEncode and IOVARendererID on it, and VideoToolbox lists that encoder
// with the capabilities IOGVAHEVCEncodeCapabilities carries. The nub is a plain IOService with no
// IODVDBundleName, which AppleGVA's own loader skips: no Metal device, no framebuffer, and none
// of AppleGVA's other routes moves to it (their Intel route looks only under IGPU@2 or GFX0@2).
// It lists Main, and Main 10 where the host encodes it, up to the host encoder's level
// (rgfxHevcEncode).
//
// The nub hangs off IOResources and not off the accelerator. VideoToolbox lists the encoder once
// for each GPU it finds IOGVAHEVCEncode on or below: for the service named IntelAccelerator with
// no GPU named, and for a Metal device in a slot by the device's registry ID. The plug-in looks
// for an Intel GPU only for a session that names none, and VideoToolbox walks its GPUs in the
// order of a dictionary keyed by registry IDs, which change at each boot: with the nub below the
// accelerator, a GPU in a slot had no hardware HEVC encoder in the boots that listed it first
// (read in macOS 26.7.2's VideoToolbox and in the plug-in; measured, one boot in seven).
//
// IOGVAHEVCEncode tells the plug-in the depths, as a number: 2, an Intel GPU's of 8 and 10 bits
// (Kaby Lake and later), or 1, one's of 8 bits alone (Skylake). At 1 the plug-in asks VideoToolbox
// for 420v and 420f frames alone, lists Main alone, and refuses a session's Main 10 with -12900
// (kVTPropertyNotSupportedErr); at 2 it takes x420 and xf20 frames too, whatever profiles are
// listed (read in the plug-ins and kexts of macOS 11.7.11, 14.8.9 and 26.7.2).
void RgfxAccelerator::publishHevcEncoder()
{
	const uint32_t level = hevcEncodeLevel;
	if (level == 0)
		return;
	IOService *nub = OSTypeAlloc(IOService);
	if (!nub || !nub->init()) {
		OSSafeReleaseNULL(nub);
		IOLog("RgfxAccelerator: no HEVC encoder: no memory\n");
		return;
	}
	nub->setName("IntelAccelerator");
	nub->setProperty("IOGVACodec", "Gen9");
	nub->setProperty("IOGVAHEVCEncode", hevcEncodeMain10 ? "2" : "1");
	nub->setProperty("IOVARendererID", kVideoRendererID, kDriverKeyNumberBits);
	OSArray *profiles = OSArray::withCapacity(2);
	OSDictionary *details = OSDictionary::withCapacity(2);
	OSDictionary *capabilities = OSDictionary::withCapacity(4);
	OSNumber *maxLevel = OSNumber::withNumber(level, 32);
	OSNumber *rating = OSNumber::withNumber(rgfxHevcEncodeRating(hevcEncodeMain10), 32);
	OSNumber *quality = OSNumber::withNumber(kRgfxHevcEncodeQualityRating, 32);
	OSNumber *mainProfile = OSNumber::withNumber(1, 32);
	OSNumber *main10Profile = OSNumber::withNumber(2, 32);
	OSDictionary *profileDetail = OSDictionary::withCapacity(1);
	const bool made = profiles && details && capabilities && maxLevel && rating && quality &&
	                  mainProfile && main10Profile && profileDetail &&
	                  profileDetail->setObject("VTMaxEncodeLevel", maxLevel) &&
	                  profiles->setObject(mainProfile) && details->setObject("1", profileDetail) &&
	                  (!hevcEncodeMain10 || (profiles->setObject(main10Profile) &&
	                                         details->setObject("2", profileDetail))) &&
	                  capabilities->setObject("VTSupportedProfileArray", profiles) &&
	                  capabilities->setObject("VTPerProfileDetails", details) &&
	                  capabilities->setObject("VTRating", rating) &&
	                  capabilities->setObject("VTQualityRating", quality) &&
	                  nub->setProperty("IOGVAHEVCEncodeCapabilities", capabilities);
	// VideoToolbox reads the capabilities of an encoder that names no GPU from the one it takes for
	// the built-in one, the nub, or this where it is not in a slot either.
	if (made)
		setProperty("IOGVAHEVCEncodeCapabilities", capabilities);
	OSSafeReleaseNULL(profileDetail);
	OSSafeReleaseNULL(main10Profile);
	OSSafeReleaseNULL(mainProfile);
	OSSafeReleaseNULL(quality);
	OSSafeReleaseNULL(rating);
	OSSafeReleaseNULL(maxLevel);
	OSSafeReleaseNULL(capabilities);
	OSSafeReleaseNULL(details);
	OSSafeReleaseNULL(profiles);
	IOService *resources = IOService::getResourceService();
	if (made && resources && nub->attach(resources)) {
		nub->registerService();
		hevcEncoder = nub;
		hevcEncoder->retain();
		IOLog("RgfxAccelerator: HEVC encode, %s, level %u\n",
		      hevcEncodeMain10 ? "Main and Main 10" : "Main alone", level);
	} else {
		IOLog("RgfxAccelerator: no HEVC encoder: its nub not made\n");
	}
	nub->release();
}

// A queue's doorbell exits to the host, which may offer the ring's next command buffer to its
// decoder before the write returns: the write holds no lock and leaves interrupts as they are, so
// the CPU takes its IPIs (a TLB shootdown's among them) however long the host takes, and the
// other CPUs' rings go to the host meanwhile. A ring id is one 32-bit write, which needs no lock.
void RgfxAccelerator::ringDoorbell(UInt32 ringId)
{
	if (!registers)
		return;
	writeRegister(RGFX_REG_DOORBELL, ringId);
}

#if defined(__arm64e__)
// MARK: - The properties processes read
//
// On arm64 a read of MetalPluginName waits for RgfxGate's pass of the reader's root first
// (holdMetalName, "the bundle").

OSObject *RgfxAccelerator::copyProperty(const OSSymbol *aKey) const
{
	if (aKey && isMetalName(aKey->getCStringNoCopy()))
		holdMetalName("MetalPluginName");
	return super::copyProperty(aKey);
}

OSObject *RgfxAccelerator::copyProperty(const OSString *aKey) const
{
	if (aKey && isMetalName(aKey->getCStringNoCopy()))
		holdMetalName("MetalPluginName");
	return super::copyProperty(aKey);
}

OSObject *RgfxAccelerator::copyProperty(const char *aKey) const
{
	if (isMetalName(aKey))
		holdMetalName("MetalPluginName");
	return super::copyProperty(aKey);
}

bool RgfxAccelerator::serializeProperties(OSSerialize *s) const
{
	holdMetalName("its properties");
	return super::serializeProperties(s);
}
#endif
