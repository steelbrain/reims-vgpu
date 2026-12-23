// The kernels the kext starts on (RwlnBuild.hpp): the ones its declarations describe, by the whole
// of their version, and no other.
#include "RwlnBuild.hpp"
#include "check.hpp"

int main()
{
	check(rwlnKernelKnown("Darwin Kernel Version 25.6.0: Thu Oct  8 2026; "
	                      "root:xnu-12377.161.15.701.48~2/RELEASE_X86_64"),
	      "macOS 26.7.2");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.700.19~2/RELEASE_X86_64"), "macOS 26.7.1");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.702.13~1/RELEASE_X86_64"), "macOS 26.7.3");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.701.48~21/RELEASE_X86_64"), "a longer build number");
	check(!rwlnKernelKnown("root:xnu-12377.161.15~1/RELEASE_X86_64"), "another 26");
	check(!rwlnKernelKnown("root:xnu-11417.140.69.712.4~1/RELEASE_X86_64"), "macOS 15");
	check(!rwlnKernelKnown("xnu-12377.161.15.701.48"), "a version cut short");
	check(!rwlnKernelKnown(""), "nothing");
	std::printf("build_test: OK (%d checks)\n", checks);
	return 0;
}
