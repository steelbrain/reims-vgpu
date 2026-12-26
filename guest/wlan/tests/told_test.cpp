// What macOS hears of the adapter and the host's link without having asked, and what the device hears of
// macOS's side. Each of these left a guest without Wi-Fi, or with its wired card down, as it was missing
// or late, and only a guest shows it: these are the places in the source that say it.
#include "source.hpp"

namespace {

const std::string station = sourceOf("ReimsWlanInterface.cpp");
const std::string ethernet = sourceOf("ReimsWlanEthernet.cpp");

// macOS joins the networks it knows only once the driver has said that it is there and up.
void thatTheAdapterIsUp()
{
	check(has(functionOf(station, "bool ReimsWlanInterface::startDevice()"), "readyDue = true"),
	      "it is due as the device starts");
	const std::string power = functionOf(station, "void ReimsWlanInterface::setPower(");
	check(has(power, "if (came) {\n\t\t\treadyDue = true;\n\t\t\tserviceSoon();"), "and each time Wi-Fi comes on");
	const std::string pass = functionOf(station, "void ReimsWlanInterface::service()");
	check(has(pass, "if (readyDue && enabled && powered) {\n\t\treadyDue = false;\n\t\tonReady();"),
	      "and said by the first pass with the data path up and Wi-Fi on");
	check(has(functionOf(station, "void ReimsWlanInterface::onReady()"), "tell(kRwlnDriverAvailable"),
	      "in the driver's own word");
}

// macOS 13 and older set the power where they hear of the adapter, and may listen only later.
void untilThePowerIsSet()
{
	const std::string report = functionOf(station, "void ReimsWlanInterface::report()");
	check(has(report, "#if !RWLN_SKYWALK\n\ttellUntilPower();"), "it is said again each second");
	const std::string tells = functionOf(ethernet, "void ReimsWlanInterface::tellUntilPower()");
	check(before(tells, "powerWasSet()", "tell(kRwlnDriverAvailable"), "until the power was set");
	check(before(functionOf(ethernet, "IOReturn ReimsWlan::take("), "powerSet = true", "if (want != power)"),
	      "to on or to off, also where that changes nothing");
}

// macOS 13's Wi-Fi service looks for the interface once, as the kernel says that it is attached.
void whatTheInterfaceIsBeforeItsAttach()
{
	const std::string attach = functionOf(ethernet, "IOReturn ReimsWlanInterface::attachToDataLinkLayer(");
	const std::string family = "IO80211Interface::attachToDataLinkLayer(";
	check(has(attach, "\"IOInterfaceName\"") && has(attach, "\"IO80211InterfaceRole\""), "by two properties");
	for (const char *property : {"setProperty(kName", "setProperty(kRole"})
		check(before(attach, property, family), "which it has before the attach");
	for (const char *property : {"removeProperty(kName)", "removeProperty(kRole)"})
		check(before(attach, family, property), "and loses where that fails");
}

// macOS 15 keeps a scan's result only while a scan runs, and its first may come a minute late.
void ofTheHostsNetworkBeforeAScan()
{
	const std::string take = functionOf(station, "void ReimsWlanInterface::takeLink()");
	check(before(take, "tell(kRwlnScanResult", "#else") && before(take, "#else", "tell(kRwlnHeard"),
	      "macOS 15 hears of it outside a scan");
	check(has(take, "if (!heardOf || scanId != 0)"), "and is asked only once it has, and no scan runs");
	check(before(take, "tell(kRwlnHeard", "takeIn(kHeardMs)") &&
	          before(take, "takeIn(kHeardMs)", "rwlnRouteToFamily("),
	      "a little later");
}

// macOS 14's controller only logs what is posted through it.
void byTheInterfaceOnMacos14()
{
	const std::string tell = functionOf(station, "void ReimsWlanInterface::tell(");
	const size_t older = tell.find("#else"), skywalk = tell.find("#if RWLN_SKYWALK");
	check(older != std::string::npos && !has(tell.substr(older), "controller->"),
	      "no message of macOS 14's goes through the controller");
	check(skywalk != std::string::npos && older < skywalk &&
	          has(tell.substr(skywalk), "super::postMessage(code, data, length, true)"),
	      "but by the interface's own way");
}

// The host keeps the guest's wired card down for as long as macOS says that it has the link.
void theDeviceThatMacosHasTheLink()
{
	check(has(functionOf(station, "void ReimsWlanInterface::withdraw()"), "device->link(false)"),
	      "the device hears of the link's end");
	const std::string requests = sourceOf("ReimsWlanRequests.cpp");
	check(has(functionOf(requests, "IOReturn ReimsWlanInterface::setWCL_LINK_STATE_UPDATE("),
	          "device->link(up && hostLink.told)"),
	      "and of the link by macOS's own word");
	const std::string up = functionOf(station, "void ReimsWlanInterface::announce()");
	check(before(up, "#if RWLN_MACOS < 15", "device->link(true)"),
	      "or, before macOS 15, which has none, as macOS takes it");
	check(has(functionOf(sourceOf("RwlnDevice.cpp"), "void RwlnDevice::stop()"), "linked = false"),
	      "and a device that stops has told of none");
}

// The registry counts each move of the host's, the one back to where the guest joined too.
void eachMoveOfTheHosts()
{
	const std::string link = functionOf(station, "void ReimsWlanInterface::onLink(");
	check(before(link, "memcmp(now.bssid, hostAt, 6)", "memcpy(hostAt, now.bssid, 6)") &&
	          before(link, "memcpy(hostAt, now.bssid, 6)", "hostLink.stays("),
	      "by where the host was last");
	check(has(link, "if (elsewhere)\n\t\t\tcounters.moves++"), "not by where macOS joined");
}

} // namespace

int main()
{
	thatTheAdapterIsUp();
	untilThePowerIsSet();
	whatTheInterfaceIsBeforeItsAttach();
	ofTheHostsNetworkBeforeAScan();
	byTheInterfaceOnMacos14();
	theDeviceThatMacosHasTheLink();
	eachMoveOfTheHosts();
	std::printf("told_test: OK (%d checks)\n", checks);
	return 0;
}
