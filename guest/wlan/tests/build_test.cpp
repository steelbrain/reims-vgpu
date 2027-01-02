// The kernels the kext starts on (RwlnBuild.hpp): the ones its declarations describe, by the whole
// of their version, and no other. The kexts for the other releases each leave the others' kernels.
#include "RwlnBuild.hpp"
#include "check.hpp"

#include <cstring>

#if defined(RWLN_TEST_ARM64E)
// An arm64 kernel has the version text of the x86-64 one of its build, up to the architecture's
// name, and each architecture's kext a list of its own.
int main()
{
	check(rwlnKernelKnown("Darwin Kernel Version 25.6.0: Fri Jul 31 2026; "
	                      "root:xnu-12377.161.14~5/RELEASE_ARM64_VMAPPLE") == (RWLN_MACOS == 26),
	      "macOS 26.6.2");
	check(rwlnKernelKnown("Darwin Kernel Version 23.6.0: Mon Jul 29 2024; "
	                      "root:xnu-10063.141.2~1/RELEASE_ARM64_VMAPPLE") == (RWLN_MACOS == 14),
	      "macOS 14.6.1");
	check(!rwlnKernelKnown("root:xnu-10063.141.2~12/RELEASE_ARM64_VMAPPLE"),
	      "a longer build number of 14's");
	check(rwlnKernelKnown("Darwin Kernel Version 24.6.0: Mon Jul 14 2025; "
	                      "root:xnu-11417.140.69~1/RELEASE_ARM64_VMAPPLE") == (RWLN_MACOS == 15),
	      "macOS 15.6.1");
	check(!rwlnKernelKnown("root:xnu-11417.140.69.713.47~2/RELEASE_ARM64_VMAPPLE"), "macOS 15.8.2");
	check(!rwlnKernelKnown("root:xnu-12377.161.14~51/RELEASE_ARM64_VMAPPLE"), "a longer build number");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.701.48~2/RELEASE_ARM64_VMAPPLE"), "macOS 26.7.2");
	check(rwlnKernelKnown("Darwin Kernel Version 27.3.0: Sat Nov 14 2026; "
	                      "root:xnu-13432.61.2~6/RELEASE_ARM64_VMAPPLE") == (RWLN_MACOS == 27),
	      "macOS 27.3 and 27.3.1, which have one kernel");
	check(!rwlnKernelKnown("root:xnu-13432.61.2~61/RELEASE_ARM64_VMAPPLE"), "a longer build number of 27's");
	check(!rwlnKernelKnown("root:xnu-10063.141.1~2/RELEASE_ARM64_VMAPPLE"), "another 14");
	check(!rwlnKernelKnown("root:xnu-10063.141.1.713.39~1/RELEASE_ARM64_VMAPPLE"), "macOS 14.8.9");
	check(!rwlnKernelKnown(""), "nothing");
	std::printf("build_test: OK (%d checks)\n", checks);
	return 0;
}
#else
int main()
{
	check(rwlnKernelKnown("root:xnu-12377.161.14~5/RELEASE_X86_64") == (RWLN_MACOS == 26), "macOS 26.6.2");
	check(!rwlnKernelKnown("root:xnu-12377.161.14~51/RELEASE_X86_64"), "a longer build number of 26.6.2's");
	check(rwlnKernelKnown("Darwin Kernel Version 25.6.0: Thu Oct  8 2026; "
	                      "root:xnu-12377.161.15.701.48~2/RELEASE_X86_64") == (RWLN_MACOS == 26),
	      "macOS 26.7.2");
	check(rwlnKernelKnown("Darwin Kernel Version 24.6.0: Thu Oct  8 2026; "
	                      "root:xnu-11417.140.69.713.47~2/RELEASE_X86_64") == (RWLN_MACOS == 15),
	      "macOS 15.8.2");
	check(rwlnKernelKnown("root:xnu-11417.140.69.711.44~1/RELEASE_X86_64") == (RWLN_MACOS == 15 && !RWLN_AWDL),
	      "macOS 15.7.9");
	check(rwlnKernelKnown("Darwin Kernel Version 23.6.0: Thu Oct  8 2026; "
	                      "root:xnu-10063.141.1.713.39~1/RELEASE_X86_64") == (RWLN_MACOS == 14),
	      "macOS 14.8.9 and 14.8.10, which have one kernel");
	check(rwlnKernelKnown("Darwin Kernel Version 24.6.0: Fri Nov 20 15:31:39 PST 2026; "
	                      "root:xnu-11417.140.69.714.21~3/RELEASE_X86_64") == (RWLN_MACOS == 15),
	      "macOS 15.8.5");
	check(rwlnKernelKnown("root:xnu-8796.141.3.713.2~2/RELEASE_X86_64") == (RWLN_MACOS == 13),
	      "macOS 13.7.8");
	check(rwlnKernelKnown("root:xnu-8020.240.18.709.2~1/RELEASE_X86_64") == (RWLN_MACOS == 12),
	      "macOS 12.7.6");
	check(rwlnKernelKnown("root:xnu-12377.161.15.700.19~2/RELEASE_X86_64") == (RWLN_MACOS == 26),
	      "macOS 26.7 and 26.7.1, which have one kernel");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.702.13~1/RELEASE_X86_64"), "a 26.7 of a build we have not seen");
	check(rwlnKernelKnown("root:xnu-12377.161.15.702.20~3/RELEASE_X86_64") == (RWLN_MACOS == 26 && !RWLN_AWDL),
	      "macOS 26.7.5");
	check(!rwlnKernelKnown("root:xnu-12377.161.15.701.48~21/RELEASE_X86_64"), "a longer build number");
	check(rwlnKernelKnown("root:xnu-12377.161.13~4/RELEASE_X86_64") == (RWLN_MACOS == 26 && !RWLN_AWDL),
	      "macOS 26.6.1");
	check(!rwlnKernelKnown("root:xnu-12377.161.15~1/RELEASE_X86_64"), "another 26");
	check(rwlnKernelKnown("root:xnu-11417.140.69.712.69~1/RELEASE_X86_64") == (RWLN_MACOS == 15 && !RWLN_AWDL),
	      "macOS 15.8 and 15.8.1, which have one kernel");
	check(!rwlnKernelKnown("root:xnu-11417.140.69.713.47~21/RELEASE_X86_64"),
	      "a longer build number of 15's");
	check(rwlnKernelKnown("root:xnu-7195.141.49.702.12~1/RELEASE_X86_64") == (RWLN_MACOS == 11),
	      "macOS 11.7.11 and 11.7.10");
	check(!rwlnKernelKnown("root:xnu-7195.50.7.100.1~1/RELEASE_X86_64"), "macOS 11.1");
	check(!rwlnKernelKnown("xnu-12377.161.15.701.48"), "a version cut short");
	check(!rwlnKernelKnown(""), "nothing");
	// The xnu of Darwin 25 alone, or of 24 or 23, so that a kext given to another macOS against its
	// MinKernel and MaxKernel does not start there either.
	const char *const xnu = RWLN_MACOS == 26   ? "xnu-12377."
	                        : RWLN_MACOS == 15 ? "xnu-11417."
	                        : RWLN_MACOS == 14 ? "xnu-10063."
	                        : RWLN_MACOS == 13 ? "xnu-8796."
	                        : RWLN_MACOS == 12 ? "xnu-8020."
	                                           : "xnu-7195.";
	for (const char *known : kRwlnKernels)
		check(std::strncmp(known, xnu, std::strlen(xnu)) == 0, "a kernel of the kext's own macOS");
#if RWLN_TYPES
	for (const RwlnKnownTypes &known : kRwlnKnownTypes) {
		check(rwlnTypesKnown(known.family, known.skywalk) == &known, "known types");
		check(!rwlnTypesKnown({known.family.count, known.family.sum + 1}, known.skywalk), "a type changed");
		check(!rwlnTypesKnown(known.family, {known.skywalk.count + 1, known.skywalk.sum}), "a type more");
	}
	check(!rwlnTypesKnown({}, {}), "no types");
#endif
	std::printf("build_test: OK (%d checks)\n", checks);
	return 0;
}
#endif
