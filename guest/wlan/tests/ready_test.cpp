// When macOS hears that the adapter is there and up (RwlnReady.hpp).
#include "RwlnReady.hpp"
#include "source.hpp"

namespace {

void onceItCanBeUsed()
{
	RwlnReady ready = {};
	check(!ready.says(true, true), "nothing before the device starts");
	ready.again();
	check(!ready.says(false, true), "nor before the data path is up");
	check(!ready.says(true, false), "nor while Wi-Fi is off");
	check(ready.says(true, true), "then macOS is told");
	check(!ready.says(true, true), "once");
	ready.again();
	check(ready.says(true, true), "and again as Wi-Fi came on, or the device started anew");
}

#if !RWLN_SKYWALK
void untilThePowerIsSet()
{
	RwlnReady ready = {};
	RwlnPower power = {};
	check(!ready.saysAgain(false, power.wasSet, true), "nothing without an interface");
	check(!ready.saysAgain(true, power.wasSet, false) && ready.tellings == 0,
	      "nor before macOS asks for anything, which takes none of its times");
	check(ready.saysAgain(true, power.wasSet, true) && ready.saysAgain(true, power.wasSet, true),
	      "then each second");
	check(!power.set(0) && power.wasSet, "until macOS sets the power, also to what it is");
	check(!ready.saysAgain(true, power.wasSet, true), "and not after that");
	check(power.set(1) && power.now == 1 && !power.set(1), "which it may change later");

	RwlnReady alone = {};
	uint32_t said = 0;
	for (int second = 0; second < 600; second++)
		said += alone.saysAgain(true, false, true);
	check(said == 60, "a macOS that never sets it hears it for a minute");
}
#endif

// The kext goes by it: where it is due, and what it then says.
void sourceGoesByIt()
{
	const std::string station = sourceOf("ReimsWlanInterface.cpp");
	check(has(functionOf(station, "bool ReimsWlanInterface::startDevice()"), "readiness.again()"),
	      "it is due as the device starts");
	check(has(functionOf(station, "void ReimsWlanInterface::setPower("),
	          "if (came) {\n\t\t\treadiness.again();\n\t\t\tserviceSoon();"),
	      "and each time Wi-Fi comes on");
	check(has(functionOf(station, "void ReimsWlanInterface::service()"),
	          "if (readiness.says(enabled, powered))\n\t\tonReady();"),
	      "and a pass says it");
	check(has(functionOf(station, "void ReimsWlanInterface::onReady()"), "tell(kRwlnDriverAvailable"),
	      "in the driver's own word");
	check(has(functionOf(station, "void ReimsWlanInterface::report()"),
	          "#if !RWLN_SKYWALK\n\ttellUntilPower();"),
	      "which macOS 13 and older hear each second");
	const std::string ethernet = sourceOf("ReimsWlanEthernet.cpp");
	check(before(functionOf(ethernet, "void ReimsWlanInterface::tellUntilPower()"), "readiness.saysAgain(",
	             "tell(kRwlnDriverAvailable"),
	      "for as long as it is due");
	check(has(functionOf(ethernet, "IOReturn ReimsWlan::take("), "if (power.set("),
	      "and the power is what macOS set");
}

} // namespace

int main()
{
	onceItCanBeUsed();
#if !RWLN_SKYWALK
	untilThePowerIsSet();
#endif
	sourceGoesByIt();
	std::printf("ready_test: OK (%d checks)\n", checks);
	return 0;
}
