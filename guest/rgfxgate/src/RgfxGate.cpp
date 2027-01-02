// IOResources matching loads this kext; initialization runs from its start glue.
#include <IOKit/IOService.h>
#include <libkern/version.h>
#include "RgfxGate.hpp"
#include "rgfx_gpu_stat.h"
#if defined(__arm64e__)
#include "rgfx_wake.h"
#include <ptrauth.h>
#endif

namespace rgfxgate {
void publishedClientState(char *out, size_t size)
{
    if (size == 0)
        return;
    out[0] = '\0';
    char key[160];
    snprintf(key, sizeof(key), "GraftClient.%s", kClientID);
    if (IORegistryEntry *root = IORegistryEntry::getRegistryRoot()) {
        if (OSObject *held = root->copyProperty(key)) {
            if (OSString *s = OSDynamicCast(OSString, held))
                strlcpy(out, s->getCStringNoCopy(), size);
            held->release();
        }
    }
}
} // namespace rgfxgate

namespace {
// The platform function ReimsGraphics calls on this service (callPlatformFunction) to charge
// GPU time to the calling thread, as Intel's and AMD's GPU drivers charge it: param1 is the
// nanoseconds. ReimsGraphics names it the same (kRgfxGpuStatFunction, RgfxGpuTime.hpp).
constexpr const char *kGpuStatFunction = "rgfx-gpu-stat-update";

// The platform function ReimsGraphics calls on this service where the VM was suspended to disk and
// has come back, with no parameters: it sets the wall clock. ReimsGraphics names it the same
// (kRgfxResumedFunction, RgfxResumed.hpp).
constexpr const char *kResumedFunction = "rgfx-resumed";

#if defined(__arm64e__)
// The platform function ReimsGraphics calls on this service at an arm64 guest's start, with no
// parameters: whether kResumedFunction sets the wall clock. ReimsGraphics names it the same
// (kRgfxSetsClockFunction, RgfxResumed.hpp).
constexpr const char *kSetsClockFunction = "rgfx-sets-clock";
#endif

using t_ml_gpu_stat_update = void (*)(uint64_t);

// ml_gpu_stat_update, once looked up (lookUpGpuStat); null where it was not, or not found. Kept
// here, never published: a kernel address in the registry would show the kernel's slide to every
// process. Written once, at the client's initialization, before any process charges, with a
// release store, and read with an acquire load.
t_ml_gpu_stat_update gGpuStatUpdate = nullptr;

// Looks `symbol`, a function no KPI exports, up by name through Graft (graft_kernel_symbol),
// leaving the client's published state (GraftClient.<id> on the registry root, "<state>:
// <reason>") as it was: a miss would set it to "refused", naming the symbol, though the client's
// hooks are in place, so the look-up runs only where that state can be put back, and a miss puts it
// back (rgfx_gpu_stat.h). The address, or 0, logged as `what`'s.
uint64_t lookUpKeepingState(const char *what, const char *symbol)
{
    char published[sizeof(rgfx_client_state::reason) + sizeof(rgfx_client_state::state)] = {};
    rgfxgate::publishedClientState(published, sizeof(published));
    const uint64_t address = rgfx_look_up_keeping_state(
        published[0] ? published : nullptr, symbol,
        [](const char *name, uint64_t *found) {
            return graft_kernel_symbol(rgfxgate::kClientID, name, found);
        },
        [](const char *state, const char *reason) {
            graft_client_state(rgfxgate::kClientID, state, reason);
        });
    if (address == 0)
        graft_client_log(rgfxgate::kClientID, "%s: %s %s", what, symbol,
                         published[0] ? "not found, the client's state kept"
                                      : "not looked up, no client state to keep");
    return address;
}

#if defined(__arm64e__)
// The kernel's step at a wake from sleep, signed as a C function pointer; null where the kernel
// showed any doubt (findWakeCalendar). Written once, at the client's initialization, with a release
// store, and read with an acquire load; never published, as gGpuStatUpdate.
void (*gWakeCalendar)(void) = nullptr;

// Finds the kernel's step at a wake, which an arm64 kernel does not name (rgfx_wake.h), once, at the
// client's initialization, and logs what did not agree where it is not found: a suspended guest's
// clock is then left alone.
void findWakeCalendar()
{
    const auto address = [](const char *symbol) { return lookUpKeepingState("resume", symbol); };
    const rgfx_wake_names names = {address(kRgfxWakeDone), address(kRgfxWakeReader),
                                   address(kRgfxWakeSysctl), address(kRgfxWakeLock),
                                   address(kRgfxWakeUnlock)};
    const char *why = "";
    const uint64_t step = rgfx_wake_find(
        names, [](uint64_t at) { return *reinterpret_cast<const volatile uint32_t *>(at); }, &why);
    if (step == 0) {
        graft_client_log(rgfxgate::kClientID,
                         "resume: this kernel's step at a wake was not found (%s): a suspended "
                         "VM's clock stays behind",
                         why);
        return;
    }
    // Signed as installHooks signs the functions it looks up (RgfxGateHooks.cpp).
    __atomic_store_n(&gWakeCalendar,
                     reinterpret_cast<void (*)(void)>(ptrauth_sign_unauthenticated(
                         reinterpret_cast<void *>(step), ptrauth_key_function_pointer, 0)),
                     __ATOMIC_RELEASE);
    graft_client_log(rgfxgate::kClientID, "resume: this kernel's step at a wake was found");
}
#endif

// Sets the wall clock forward to the machine's clock with clock_wakeup_calendar, the kernel's own
// step at a wake from sleep: it reads the clock the firmware or the machine keeps, which ran on while
// the VM was suspended, moves the wall clock forward to it and never back, counts the time in between
// as time asleep, and tells every process that asked about a change of the clock. False where it is
// not found, and nothing is changed.
//
// On x86-64 it takes its branch for a machine with no kern.monotonicclock_usecs, which AppleSMCRTC
// alone registers, for the ACPI000E clock no VM of ours has; it compares the machine's clock with the
// wall clock and keeps no mark of a last sleep, so it holds for a guest that never slept
// (docs/lessons.md). Looked up at the call, so a guest that is never suspended looks nothing up;
// x86-64 kernels from macOS 11 to 26 define it.
//
// On arm64e it reads kern.monotonicclock_usecs, the VM's clock chip, and takes what that has gained on
// the time counter since boot, or since the step before, as time asleep, so a RESUMED where no time
// was lost changes nothing. An arm64 kernel has no name for it: findWakeCalendar.
bool wakeCalendar()
{
#if defined(__x86_64__)
    const uint64_t address = lookUpKeepingState("resume", "_clock_wakeup_calendar");
    if (address == 0)
        return false;
    reinterpret_cast<void (*)(void)>(address)();
#else
    void (*step)(void) = __atomic_load_n(&gWakeCalendar, __ATOMIC_ACQUIRE);
    if (!step)
        return false;
    step();
#endif
    return true;
}

// Looks ml_gpu_stat_update up from Darwin 25 (macOS 26) on. ml_gpu_stat_update is no KPI a
// third-party kext links, so it is looked up by name (lookUpKeepingState), once, at the client's
// initialization, and only on x86-64 there (its kernel was checked to define it; an arm64e call
// through a looked-up address would also need the address signed). A kernel without the function
// charges no thread, and nothing else changes.
void lookUpGpuStat()
{
#if defined(__x86_64__)
    constexpr int kGpuStatFirstDarwin = 25;
    if (version_major < kGpuStatFirstDarwin)
        return;
    const uint64_t address = lookUpKeepingState("GPU time", "_ml_gpu_stat_update");
    if (address == 0)
        return;
    __atomic_store_n(&gGpuStatUpdate, reinterpret_cast<t_ml_gpu_stat_update>(address),
                     __ATOMIC_RELEASE);
#endif
}
} // namespace

class RgfxGate : public IOService {
    OSDeclareDefaultStructors(RgfxGate)

public:
    // Registered, so ReimsGraphics finds the service (IOService::copyMatchingService) to charge
    // GPU time through it (callPlatformFunction), and is told of it at an arm64 guest's start. The
    // client's initialization is over by then: it runs in the kext's start routine, before any
    // service of the kext's is made. Nothing matches on RgfxGate, and it has no user client:
    // registering opens nothing to a process.
    bool start(IOService *provider) override
    {
        if (!IOService::start(provider))
            return false;
        registerService();
        return true;
    }

    // kGpuStatFunction: charges param1 nanoseconds of GPU time to the calling thread, where the
    // client found ml_gpu_stat_update; kIOReturnUnsupported where it did not. kResumedFunction:
    // sets the wall clock (wakeCalendar); kIOReturnUnsupported where the kernel's function is not
    // found. kSetsClockFunction: whether kResumedFunction does, with nothing set. Every other name
    // goes to IOService's.
    IOReturn callPlatformFunction(const OSSymbol *functionName, bool waitForFunction, void *param1,
                                  void *param2, void *param3, void *param4) override
    {
        if (functionName && functionName->isEqualTo(kGpuStatFunction)) {
            t_ml_gpu_stat_update update = __atomic_load_n(&gGpuStatUpdate, __ATOMIC_ACQUIRE);
            if (!update)
                return kIOReturnUnsupported;
            update(reinterpret_cast<uint64_t>(param1));
            return kIOReturnSuccess;
        }
        if (functionName && functionName->isEqualTo(kResumedFunction))
            return wakeCalendar() ? kIOReturnSuccess : kIOReturnUnsupported;
#if defined(__arm64e__)
        if (functionName && functionName->isEqualTo(kSetsClockFunction))
            return __atomic_load_n(&gWakeCalendar, __ATOMIC_ACQUIRE) ? kIOReturnSuccess
                                                                     : kIOReturnUnsupported;
#endif
        return IOService::callPlatformFunction(functionName, waitForFunction, param1, param2,
                                               param3, param4);
    }

#if !defined(__arm64e__)
    // The properties with the free-page order route's state and counters added
    // (RgfxGateFreeOrder.cpp), made as the registry is read: a copy of the service's properties
    // is serialized with RgfxFreeOrder in it, so nothing is set on the service while its own
    // table is being serialized.
    bool serializeProperties(OSSerialize *s) const override
    {
        OSDictionary *copy = dictionaryWithProperties();
        if (!copy)
            return IOService::serializeProperties(s);
        rgfxgate::addFreeOrder(copy);
        const bool ok = copy->serialize(s);
        copy->release();
        return ok;
    }
#endif
};
OSDefineMetaClassAndStructors(RgfxGate, IOService)

void graft_client_initialize() {
    if (!graft_client_ready(rgfxgate::kClientID))
        return;
#if defined(__arm64e__)
    // Before the hooks: an Apple Account's services are to read it right at their first start.
    rgfxgate::installVmPresent();
    rgfxgate::installWifiAddress();
#endif
    if (!rgfxgate::installHooks())
        return;
#if !defined(__arm64e__)
    // First of what can fail by itself: until it has run, the scheduler can panic on such a host.
    rgfxgate::installClock();
    rgfxgate::installXstate();
    // Each its own request, keeping the client's published state (RgfxGateFreeOrder.cpp,
    // RgfxGateVmPresent.cpp).
    rgfxgate::installFreeOrder();
    rgfxgate::installVmPresent();
#endif
    // After the hooks, whose routing publishes the client's state, which a look-up that misses
    // puts back (lookUpKeepingState), and before the installer, which publishes it on arm64e.
    lookUpGpuStat();
#if defined(__arm64e__)
    findWakeCalendar();
#endif
    rgfxgate::startInstaller();
}
