# The kext's native tests (`make test`): its rules that need no kernel, built for this Mac, one
# program a tests/*_test.cpp, with the release the kext is for in RWLN_MACOS. A test that reads the
# kext's sources finds them at RWLN_SRC. tests/layouts_check.py reads what Graft recorded of the
# built kext's classes.

TEST_CXX = xcrun clang++ -std=c++17 -Wall -Wextra -Werror '-DRWLN_SRC="$(CURDIR)/src"' \
	-DRWLN_MACOS=$(RWLN_MACOS) -Isrc -I$(WIRE)
TEST_DEPS = $(HEADERS) $(WIRE)/reims_wlan_wire_sizes.h src/Info.plist tests/check.hpp Makefile \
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

test: $(TESTS) $(BINARY)
	@for t in $(TESTS); do $$t || exit 1; done
	@python3 -I -B tests/layouts_check.py $(RWLN_MACOS) $(BUILD)/graft/layouts.json

.PHONY: test
