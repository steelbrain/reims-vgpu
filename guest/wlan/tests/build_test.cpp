// The kernels the kext starts on (RwlnBuild.hpp): the ones its declarations describe, by the whole
// of their version, and no other.
#include "RwlnBuild.hpp"
#include "check.hpp"

#include <cstring>

int main()
{
	check(rwlnKernelKnown("Darwin Kernel Version 25.6.0: Thu Oct  8 2026; "
	                      "root:xnu-12377.161.15.701.48~2/RELEASE_X86_64"),
	      "macOS 26.7.2");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.700.19~2/RELEASE_X86_64"), "macOS 26.7.1");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.702.13~1/RELEASE_X86_64"), "macOS 26.7.3");
	check(rwlnKernelKnown("root:xnu-12377.161.15.702.20~3/RELEASE_X86_64"), "macOS 26.7.5");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.701.48~21/RELEASE_X86_64"), "a longer build number");
	check(rwlnKernelKnown("root:xnu-12377.161.13~4/RELEASE_X86_64"), "macOS 26.6.1");
	check(!rwlnKernelKnown("root:xnu-12377.161.15~1/RELEASE_X86_64"), "another 26");
	check(!rwlnKernelKnown("root:xnu-11417.140.69.712.4~1/RELEASE_X86_64"), "macOS 15");
	check(!rwlnKernelKnown("root:xnu-7195.50.7.100.1~1/RELEASE_X86_64"), "macOS 11");
	check(!rwlnKernelKnown("xnu-12377.161.15.701.48"), "a version cut short");
	check(!rwlnKernelKnown(""), "nothing");
	// Darwin 25's xnu alone, so that the kext, given to an older macOS against its MinKernel, does
	// not start there either.
	for (const char *known : kRwlnKernels)
		check(std::strncmp(known, "xnu-12377.", 10) == 0, "a kernel of macOS 26");
	std::printf("build_test: OK (%d checks)\n", checks);
	return 0;
}
