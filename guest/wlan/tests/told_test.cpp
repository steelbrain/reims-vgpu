// What macOS hears of the adapter and the host's link without having asked, and what the device hears of
// macOS's side. Each of these left a guest without Wi-Fi, or with its wired card down, as it was missing
// or late, and only a guest shows it: these are the places in the source that say it.
#include "source.hpp"

namespace {

const std::string station = sourceOf("ReimsWlanInterface.cpp");
const std::string ethernet = sourceOf("ReimsWlanEthernet.cpp");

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

} // namespace

int main()
{
	whatTheInterfaceIsBeforeItsAttach();
	ofTheHostsNetworkBeforeAScan();
	byTheInterfaceOnMacos14();
	theDeviceThatMacosHasTheLink();
	std::printf("told_test: OK (%d checks)\n", checks);
	return 0;
}
