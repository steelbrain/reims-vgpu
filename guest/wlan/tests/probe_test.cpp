// What the kext does on a macOS it doesn't know, which it may meet in a guest that was updated. The list
// is build_test.cpp's.
#include "source.hpp"

int main()
{
	const std::string text = sourceOf("ReimsWlan.cpp");
	const std::string probe = functionOf(text, "IOService *ReimsWlan::probe(");
	const std::string known = "if (!rwlnKernelKnown(version))", refuses = "return nullptr;";
	const std::string says = "provider->setProperty(kRefused, version)";
	check(before(probe, known, refuses) && before(probe, refuses, "super::probe("),
	      "nothing of the family's is called on it, whose slots it may not have there");
	check(before(probe, known, says) && before(probe, says, refuses),
	      "the registry says so, as macOS keeps the log's line to itself");

	const std::string direct = "#if RWLN_AWDL\nconst char kRefused[] = \"ReimsWlanAwdlUnknownKernel\"";
	const std::string plain = "#else\nconst char kRefused[] = \"ReimsWlanUnknownKernel\"";
	check(before(text, direct, plain), "the kext with AWDL has a mark of its own");
	check(before(text, "#define RWLN_WITHOUT \"AWDL\"", plain) &&
	          before(text, plain, "#define RWLN_WITHOUT \"Wi-Fi\"") && has(probe, "no \" RWLN_WITHOUT"),
	      "and says that the guest goes without AWDL, not without Wi-Fi");
	std::printf("probe_test: OK (%d checks)\n", checks);
	return 0;
}
