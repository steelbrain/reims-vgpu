# The kext's native tests (`make test`): its rules that need no kernel, built for this Mac, one
# program a tests/*_test.cpp, with the release the kext is for in RWLN_MACOS, and RWLN_TEST_ARM64E
# where it is for arm64. A test that reads the
# kext's sources finds them at RWLN_SRC. tests/layouts_check.py reads what Graft recorded of the
# built kext's classes. A division by 0 ends a test, as it ends an x86-64 guest: an arm64 Mac answers 0
# to one.

TEST_CXX = xcrun clang++ -std=c++17 -Wall -Wextra -Werror '-DRWLN_SRC="$(CURDIR)/src"' \
	-fsanitize=integer-divide-by-zero -fsanitize-trap=integer-divide-by-zero \
	-DRWLN_MACOS=$(RWLN_MACOS) $(if $(AWDL),-DRWLN_AWDL=1) $(if $(filter arm64e,$(ARCH_NAME)),-DRWLN_TEST_ARM64E) -Isrc -I$(WIRE) -I$(GATE)
TEST_DEPS = $(HEADERS) $(WIRE)/reims_wlan_wire_sizes.h src/Info.plist tests/check.hpp tests/source.hpp Makefile \
	tests.mk
TESTS = $(patsubst tests/%.cpp,$(BUILD)/tests/%,$(wildcard tests/*_test.cpp))

$(BUILD)/tests/%: tests/%.cpp $(TEST_DEPS)
	@mkdir -p $(@D)
	$(TEST_CXX) $< -o $@

# The wire's records as the guest lays them out too.
$(BUILD)/tests/wire_test: tests/wire_test.cpp $(TEST_DEPS)
	@mkdir -p $(@D)
	$(TEST_CXX) -fsyntax-only -arch x86_64 -mmacosx-version-min=11.0 $<
	$(TEST_CXX) $< -o $@

# What a kext tells AWDL goes by its own architecture as well as by its release.
$(BUILD)/tests/channel_test: tests/channel_test.cpp $(TEST_DEPS)
	@mkdir -p $(@D)
	$(TEST_CXX) -DRWLN_TEST_AS_KEXT=1 -fsyntax-only $(ARCH) $<
	$(TEST_CXX) $< -o $@

# Graft binds what the kext takes from Apple's Wi-Fi kexts. One such name left to the kernel's own
# linker, for want of its class in graft*.json, keeps the whole kext out of the guest's kernel. An
# x86-64 kext holds no such name; an arm64e one lists those Graft binds too, and `make kc-check` in
# ../ holds it to a guest's kernel. macOS 11's kernel lacks a name of IOPCIDevice's that later ones have.
# Each release's own headers are among those the objects depend on: without, an old object stayed in a kext.
test: $(TESTS) $(BINARY) signing-test
	$(if $(filter x86_64,$(ARCH_NAME)),@! nm -u $(BINARY) | grep -E 'IO80211|IOSkywalk' || { echo 'linked past Graft'; exit 1; })
	$(if $(filter 11,$(RWLN_MACOS)),@! nm -u $(BINARY) | grep setBusLeadEnable || { echo 'macOS 11 has no such method'; exit 1; })
	@test $(words $(filter $(wildcard src/abi/macos*/*.h),$(HEADERS))) -gt 0
	@for t in $(TESTS); do $$t || exit 1; done
	@python3 -I -B tests/layouts_check.py $(RWLN_MACOS) $(ARCH_NAME) $(BUILD)/graft/layouts.json $(if $(AWDL),awdl)

# The check of an arm64e kext's signed slots (../tools/kc-signing.py), on two small kexts of its own.
signing-test: $(GRAFT_TOOL)
	$(MAKE) -C tests/signing BUILD=$(abspath $(BUILD))/signing/right GRAFT_KEXT=$(abspath $(GRAFT_TOOL))
	$(MAKE) -C tests/signing BUILD=$(abspath $(BUILD))/signing/wrong GRAFT_KEXT=$(abspath $(GRAFT_TOOL)) DECLARED=wrong
	python3 -I -B tests/signing/signing_test.py $(BUILD)/signing/right/SignChild.kext $(BUILD)/signing/wrong/SignChild.kext

# An arm64e build against a release's kernel, whose numbers and sizes TABLE holds in the form
# ../tools/kc-signing.py describes: its slots, then the size of each class its own derive from, as
# the compiler has them.
#   make ARCH_NAME=arm64e BUILD=build/arm64e TABLE=<file> kernel-check
kernel-check: $(BINARY)
	python3 -I -B ../tools/kc-signing.py --sizes $(TABLE) $(KEXT) > $(BUILD)/kernel_sizes.cpp
	xcrun clang++ $(CXXFLAGS) -Isrc -include ReimsWlan.hpp -include ReimsWlanInterface.hpp \
		$(if $(AWDL),-include ReimsWlanAwdl.hpp) \
		-fsyntax-only $(BUILD)/kernel_sizes.cpp
	python3 -I -B ../tools/kc-signing.py $(TABLE) $(KEXT)

.PHONY: test signing-test kernel-check
