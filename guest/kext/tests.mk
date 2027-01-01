# The kext's native tests (`make test`): header-only rules of the kext's, built for this Mac, one
# program a tests/*_test.cpp. Included by the Makefile and no source of the prebuilt sets, so
# nothing the kext itself is built from belongs here.
#
# A test that reads the kext's sources finds them at RGFX_KEXT_SRC as it runs.
#
# A division by 0 ends a test, as it ends an x86-64 guest: an arm64 Mac answers 0 to one.

WIRE = ../../crates/reims-vgpu-graphics/include
TEST_CXX = xcrun clang++ -std=c++17 -Wall -Wextra -Werror '-DRGFX_KEXT_SRC="$(CURDIR)/src"' \
	-fsanitize=integer-divide-by-zero -fsanitize-trap=integer-divide-by-zero \
	$(TEST_FLAGS) -Isrc -I$(WIRE)
TEST_DEPS = $(HEADERS) $(wildcard tests/*.hpp) $(WIRE)/reims_graphics_wire.h Makefile tests.mk

NATIVE_TESTS = $(patsubst tests/%.cpp,$(BUILD)/tests/%,$(wildcard tests/*_test.cpp))
# The tests whose rules the arm64e kext builds otherwise, a second time as it builds them: its
# 16 KiB pages and no write-combined part, the pointer's transport and scroll slot, the host's name whole, no video
# published, VT_STATUS among the waited answers.
ARM64_TESTS = $(patsubst %,$(BUILD)/tests/%_arm64_test,surface_hold control_ring pointer_motion \
	device_name features block_zero video_codecs lifecycle_answers)
TESTS = $(NATIVE_TESTS) $(ARM64_TESTS)

# The region's rules are the arm64e kext's alone (RgfxRegionMapping.hpp).
$(ARM64_TESTS) $(BUILD)/tests/arm64_region_test: TEST_FLAGS = -DRGFX_GUEST_ARM64=1

# The test's stand-ins for the kernel's IOKit classes, a device of its own.
$(BUILD)/tests/device_bars_test: TEST_FLAGS = -Itests/iokit
$(BUILD)/tests/device_bars_test: $(wildcard tests/iokit/IOKit/*.h tests/iokit/IOKit/pci/*.h)

$(filter-out %/wire_sizes_test,$(NATIVE_TESTS)): $(BUILD)/tests/%: tests/%.cpp $(TEST_DEPS)
	@mkdir -p $(@D)
	$(TEST_CXX) $< -o $@

$(ARM64_TESTS): $(BUILD)/tests/%_arm64_test: tests/%_test.cpp $(TEST_DEPS)
	@mkdir -p $(@D)
	$(TEST_CXX) $< -o $@

# The wire's records at the sizes the table pins to the wire's version, as each guest's target
# lays them out too (x86-64 for macOS 11, arm64e for 13).
$(BUILD)/tests/wire_sizes_test: tests/wire_sizes_test.cpp $(WIRE)/reims_graphics_wire_sizes.h $(TEST_DEPS)
	@mkdir -p $(@D)
	$(TEST_CXX) -fsyntax-only -arch x86_64 -mmacosx-version-min=11.0 $<
	$(TEST_CXX) -fsyntax-only -arch arm64e -mmacosx-version-min=13.0 $<
	$(TEST_CXX) $< -o $@

test: $(TESTS)
	@for t in $(TESTS); do $$t || exit 1; done

.PHONY: test
