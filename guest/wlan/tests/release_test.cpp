// What macOS 14 alone needs of the station's interface. Without either it has no Wi-Fi port, though the
// kext starts: only a guest shows it.
#include "source.hpp"

#include <set>

namespace {

// It makes no network interface of four transmit queues unless each class of service has one.
void aQueueForEachClass()
{
	const std::string text = sourceOf("ReimsWlanInterface.cpp");
	const std::string name = "static constexpr uint32_t kServiceClasses[] = {";
	const size_t from = text.find(name);
	check(from != std::string::npos && text.rfind("#if RWLN_MACOS == 14", from) > text.rfind("#endif", from),
	      "macOS 14's classes of service are listed");
	std::set<unsigned long> classes;
	const char *at = text.c_str() + from + name.size();
	for (char *end = nullptr; *at != '}'; at = *end == ',' ? end + 1 : end)
		classes.insert(std::strtoul(at, &end, 0));
	check(classes == std::set<unsigned long>{0x00100080, 0x00000000, 0x00380100, 0x00400180},
	      "background, best effort, video and voice");
	const std::string queues = functionOf(text, "bool ReimsWlanInterface::makeQueues()");
	check(has(queues, "#if RWLN_MACOS == 14\n\t\t    this, 0, kServiceClasses[i]);"),
	      "and each transmit queue is made with its own");
	check(has(sourceOf("ReimsWlanInterface.hpp"), "kSubmissions = 4"), "of which there are four");
}

// Its family has no registerInfraEthernetInterface(), for which Graft refuses a kext.
void registeredAsAnyInterface()
{
	check(!has(sourceOf("abi/macos14/IO80211InfraInterface.h"), "registerInfraEthernetInterface"),
	      "a method that macOS 14 lacks is not declared for it");
	const std::string publish =
	        functionOf(sourceOf("ReimsWlanInterface.cpp"), "bool ReimsWlanInterface::publish()");
	const size_t guard = publish.find("#if RWLN_MACOS >= 15");
	check(guard != std::string::npos, "the later releases' call is theirs alone");
	const std::string later = publish.substr(guard);
	check(before(later, "registerInfraEthernetInterface(", "#else") &&
	          before(later, "#else", "registerEthernetInterface(") &&
	          publish.find("registerInfraEthernetInterface(") > guard,
	      "and macOS 14's has the method every Skywalk interface has");
}

} // namespace

int main()
{
	aQueueForEachClass();
	registeredAsAnyInterface();
	std::printf("release_test: OK (%d checks)\n", checks);
	return 0;
}
