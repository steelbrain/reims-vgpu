# RgfxGate's native tests (`make test`) and the guest's proof (`make sigproof`). Included by the
# Makefile and no source of the prebuilt sets, so nothing RgfxGate itself is built from belongs
# here.
#
# A test that reads RgfxGate's sources finds them at RGFX_GATE_SRC as it runs. A division by 0 ends a
# test, as it ends an x86-64 guest: an arm64 Mac answers 0 to one.

sigproof: $(BUILD)/xstate_sigproof-x86_64

$(BUILD)/xstate_sigproof-x86_64: tests/xstate_sigproof.c Makefile tests.mk
	@mkdir -p $(BUILD)
	xcrun --sdk macosx clang -arch x86_64 -O2 -mmacosx-version-min=11.0 -Wall -Werror $< -o $@

TESTS = $(patsubst tests/%.cpp,%,$(wildcard tests/*_test.cpp))

# Each test is built and run in turn. The guest's proof is built here, not run: it runs in an
# x86-64 guest.
test: sigproof
	@mkdir -p $(BUILD)/obj
	@for t in $(TESTS); do \
		xcrun --sdk macosx clang++ -std=c++17 -Wall -Wextra -Werror '-DRGFX_GATE_SRC="$(CURDIR)/src"' \
			-fsanitize=integer-divide-by-zero -fsanitize-trap=integer-divide-by-zero \
			-Isrc -I../kext/src -I../kext/tests -I../../crates/reims-vgpu-graphics/include tests/$$t.cpp \
			-framework CoreFoundation -o $(BUILD)/obj/$$t && $(BUILD)/obj/$$t || exit 1; \
	done
	bash tests/payload_test.sh $(BUILD)/payload-test
	python3 -I -B tests/agent_test.py

.PHONY: test sigproof
