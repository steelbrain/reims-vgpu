/*
 * RgfxBatterySource: the host's battery as macOS's power source (RgfxBatterySource.hpp).
 */

#include "RgfxBatterySource.hpp"

#include <IOKit/IOLib.h>
#include <IOKit/pwr_mgt/IOPM.h>

OSDefineMetaClassAndFinalStructors(RgfxBatterySource, IOPMPowerSource);

namespace {
// What a Mac's platform driver gives the power daemon to change of the settings macOS comes with: a
// dictionary of the settings on each source of power, which the daemon takes only where it has all
// three, or one with nothing in it, as the root domain makes it (read from their published source).
constexpr char kSettingsKey[] = "SystemPowerProfileOverrideDict";
constexpr const char *kSourceKeys[] = {"AC Power", "UPS Power", "Battery Power"};
constexpr char kDisplaySleepKey[] = "Display Sleep Timer";
constexpr char kDimKey[] = "ReduceBrightness";
// The minutes after which macOS turns an idle Mac's display off on external power.
constexpr uint32_t kDisplaySleepMinutes = 10;

// Has macOS turn the display off on the battery as late as on external power, and dim nothing there,
// where its user chose no other time: on a battery it comes with 2 minutes, by which a Mac saves
// what its panel takes. A VM's display is a window of the host's, whose panel the host turns off, and
// on an arm64 guest the window stands still while macOS has its display off. Whether it changed
// anything: nothing where it is done already, and it is done again where the platform driver made the
// dictionary anew since, as an x86-64 guest's does some time in its start.
bool keepDisplayOn(IOPMrootDomain *root)
{
	OSObject *is = root->copyProperty(kSettingsKey);
	OSDictionary *settings = OSDynamicCast(OSDictionary, is);
	OSDictionary *made = OSDictionary::withCapacity(3);
	OSNumber *minutes = OSNumber::withNumber(kDisplaySleepMinutes, 32);
	OSNumber *none = OSNumber::withNumber(0ull, 32);
	bool complete = made && minutes && none;
	bool changes = false;
	for (const char *source : kSourceKeys) {
		OSDictionary *old =
		    settings ? OSDynamicCast(OSDictionary, settings->getObject(source)) : nullptr;
		// One of no source's own holds them for every source alike, which is no Mac's today.
		if (!old && settings && settings->getCount())
			complete = false;
		if (!complete)
			break;
		OSDictionary *now = old ? OSDictionary::withDictionary(old) : OSDictionary::withCapacity(2);
		complete = now != nullptr;
		if (now && source == kSourceKeys[2] && !now->getObject(kDisplaySleepKey)) {
			complete = now->setObject(kDisplaySleepKey, minutes) && now->setObject(kDimKey, none);
			changes = true;
		}
		complete = complete && made->setObject(source, now);
		OSSafeReleaseNULL(now);
	}
	const bool done = complete && changes && root->setProperty(kSettingsKey, made);
	OSSafeReleaseNULL(made);
	OSSafeReleaseNULL(minutes);
	OSSafeReleaseNULL(none);
	OSSafeReleaseNULL(is);
	return done;
}

// Has the power daemon read the settings again. It does where the Mac's power source changes and
// where a driver publishes a feature or takes one back, and looks at no property meanwhile (read from
// its source): so one of ours comes and goes.
void readSettingsAgain(IOPMrootDomain *root)
{
	uint32_t feature = 0;
	root->publishFeature("RgfxHostBattery", kIOPMSupportedOnBatt, &feature);
	if (feature != 0)
		root->removePublishedFeature(feature);
}
} // namespace

RgfxBatterySource *RgfxBatterySource::withProvider(IOService *provider, RgfxBatteryWord word)
{
	RgfxBatterySource *source = OSTypeAlloc(RgfxBatterySource);
	if (!source)
		return nullptr;
	source->awake = kIOPMUndefinedDriverAssertionID;
	if (!source->init()) {
		source->release();
		return nullptr;
	}
	if (!source->attach(provider)) {
		source->release();
		return nullptr;
	}
	if (!source->start(provider)) {
		source->detach(provider);
		source->release();
		return nullptr;
	}
	source->say(word);
	// The daemon reads it as it finds it, so it says all it has to before it can be found.
	source->registerService();
	return source;
}

// The settings IOPMPowerSource has no setter for, which an arm64 guest's daemon reads: that the
// battery is full, where an x86-64 guest's goes by the charge alone, and that power is connected, as
// without it the level never rises while the battery charges (read from the daemon's source).
void RgfxBatterySource::setFlag(const char *key, bool is)
{
	if (const OSSymbol *name = OSSymbol::withCString(key)) {
		setPSProperty(name, is ? kOSBooleanTrue : kOSBooleanFalse);
		name->release();
	}
}

void RgfxBatterySource::say(RgfxBatteryWord word)
{
	const RgfxBatterySays says = rgfxBatterySays(word);
	setBatteryInstalled(true);
	setExternalConnected(says.external);
	setFlag("AppleRawExternalConnected", says.external);
	setExternalChargeCapable(says.external);
	setIsCharging(says.charging);
	setFlag(kIOPMFullyChargedKey, says.full);
	setCurrentCapacity(says.percent);
	setMaxCapacity(100);
	setTimeRemaining(says.minutes);
	IOPMrootDomain *root = getPMRootDomain();
	if (root && keepDisplayOn(root))
		readSettingsAgain(root);
	// Never the warning or critical level, and never the kernel's power emergency: those have a Mac
	// sleep by itself, and the host decides that.
	updateStatus();
	if (!root)
		return;
	const IOPMDriverAssertionLevel level =
	    rgfxBatteryHoldsSleep(word) ? kIOPMDriverAssertionLevelOn : kIOPMDriverAssertionLevelOff;
	if (awake == kIOPMUndefinedDriverAssertionID)
		awake = root->createPMAssertion(kIOPMDriverAssertionPreventSystemIdleSleepBit, level, this,
		                                "the host's battery: the host decides when its VM sleeps");
	else
		root->setPMAssertionLevel(awake, level);
}

// As updateStatus does, which tells no one where no setting changed since the last time.
void RgfxBatterySource::tellAgain()
{
	messageClients(kIOPMMessageBatteryStatusHasChanged);
}

void RgfxBatterySource::end()
{
	IOPMrootDomain *root = getPMRootDomain();
	if (root && awake != kIOPMUndefinedDriverAssertionID)
		root->releasePMAssertion(awake);
	awake = kIOPMUndefinedDriverAssertionID;
}
