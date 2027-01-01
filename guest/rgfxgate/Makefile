# RgfxGate: a Graft client kext (docs/graphics-kext). It lets macOS load exactly
# our reims-graphics Metal bundle with SIP fully on and installs that bundle
# itself at first boot. Builds on a Mac with Xcode's clang/ld against the SDK's
# Kernel.framework and Graft's header and start glue (../graft), with nothing
# fetched. Output under build/, never committed.
#
#   make BUNDLE_DIR=<signed reims-graphics.bundle dir>   build/RgfxGate.kext
#   make test                                            native tests of the matching and preference logic,
#                                                        the tree removal, the install's order of steps,
#                                                        the HEVC driver link, the pass's decisions, the AVX-512
#                                                        state copy, the GPU-time look-up's kept state, the
#                                                        free-page order route's reversal and link check, who sees
#                                                        the VM, the stop request's launchd job, and when the
#                                                        payload is made again
#   make sigproof                                        build/xstate_sigproof-x86_64, the guest's own proof
#                                                        of what a thread keeps across signals and thread
#                                                        state (tests/xstate_sigproof.c); run in a guest
#   make clean
#
# BUNDLE_DIR is the signed bundle to embed; packaging reads its cdhash with
# codesign and writes build/gen/RgfxGatePayload.h. The payload is made again
# whenever the bundle it would embed changes: a BUNDLE_DIR or a cdhash other
# than the last packed (build/gen/bundle-dir holds both), or a file of
# BUNDLE_DIR newer than it. A make with no BUNDLE_DIR keeps the payload made
# last.

NAME    = RgfxGate
VERSION = 1.0.0
SDK    ?= $(shell xcrun --sdk macosx --show-sdk-path)
GRAFT   = ../graft
KHEADERS = $(SDK)/System/Library/Frameworks/Kernel.framework/Headers
BUILD  ?= build
GEN     = $(BUILD)/gen
KEXT    = $(BUILD)/$(NAME).kext
BIN     = $(KEXT)/Contents/MacOS/$(NAME)
PLIST   = $(KEXT)/Contents/Info.plist
PAYLOAD = $(GEN)/RgfxGatePayload.h
BUNDLE_DIR ?=
BUNDLE_STAMP = $(GEN)/bundle-dir
AGENT_ARCH = $(if $(filter arm64e,$(ARCH_NAME)),arm64,x86_64)
AGENT_PLIST = ../integration/org.reims.ReimsIntegrationAgent.plist
AGENT_HEADER = $(GEN)/RgfxAgentPayload.h

# The guest's architecture: x86_64 (macOS 11 and later) or arm64e (macOS 14 and later, built for
# a deployment target of 13.0). The red zone is x86's alone.
ARCH_NAME ?= x86_64
ifeq ($(ARCH_NAME),arm64e)
MIN_OS = 13.0
REDZONE =
else
MIN_OS = 11.0
REDZONE = -mno-red-zone
endif
FLAGS = -arch $(ARCH_NAME) -mmacosx-version-min=$(MIN_OS) -isysroot $(SDK) -mkernel -nostdlib -fno-builtin -fno-stack-protector \
	$(REDZONE) -Os -Wall -Wextra -Werror -Wno-unused-parameter
CXXFLAGS = $(FLAGS) -MMD -MP -std=c++17 -fapple-kext -fno-rtti -fno-exceptions \
	-DKERNEL -DKERNEL_PRIVATE -nostdinc -isystem $(KHEADERS) \
	-DGRAFT_CLIENT_ID=ai.aneesiqbal.RgfxGate -DGRAFT_CLIENT_VERSION=\"$(VERSION)\" \
	-I$(GEN) -Isrc -I$(GRAFT)/sdk/include -I../../crates/reims-vgpu-graphics/include

OBJS = $(BUILD)/obj/RgfxGate.o $(BUILD)/obj/RgfxGateHooks.o \
	$(BUILD)/obj/RgfxGateInstall.o $(BUILD)/obj/RgfxGatePrefs.o $(BUILD)/obj/RgfxGateStop.o \
	$(BUILD)/obj/RgfxGateXstate.o $(BUILD)/obj/RgfxGateFreeOrder.o $(BUILD)/obj/RgfxGateVmPresent.o \
	$(BUILD)/obj/RgfxGateClock.o \
	$(BUILD)/obj/GraftStart.o

.PHONY: all clean FORCE
all: $(PLIST)

-include $(OBJS:.o=.d)
$(OBJS): Makefile

# A payload over another bundle than the one given would gate-tag a bundle that is not
# installed, and the given one would load untagged. So the payload is packed again whenever
# BUNDLE_DIR's path and cdhash differ from those the stamp holds from the last pack, which no
# file time decides (make compares whole seconds), and whenever a file of BUNDLE_DIR is newer.
ifneq ($(BUNDLE_DIR),)
BUNDLE_KEY := $(abspath $(BUNDLE_DIR)) $(shell codesign -dvvv '$(BUNDLE_DIR)' 2>&1 | sed -n 's/^CDHash=//p')
$(PAYLOAD): $(shell find '$(BUNDLE_DIR)' -type f 2>/dev/null)
ifneq ($(BUNDLE_KEY),$(shell cat '$(BUNDLE_STAMP)' 2>/dev/null))
$(PAYLOAD): FORCE
endif
endif

$(PAYLOAD):
	@test -n "$(BUNDLE_DIR)" || { echo "set BUNDLE_DIR=<signed reims-graphics.bundle dir>" >&2; exit 2; }
	@mkdir -p $(GEN)
	python3 -I tools/pack-payload.py "$(BUNDLE_DIR)" $(PAYLOAD) $(ARCH_NAME)
	@echo '$(BUNDLE_KEY)' > $(BUNDLE_STAMP)

# The compiler writes what each object includes (-MMD), the payload among it, which must be there
# before the first compile.
ifndef AGENT
AGENT = $(abspath $(BUILD))/integration/ReimsIntegrationAgent
$(AGENT): FORCE
	$(MAKE) -C ../integration BUILD=$(abspath $(BUILD))/integration ARCH=$(AGENT_ARCH)
endif

# Keep the launch agent separate from the Metal bundle's signature admission.
# Compare bytes on each build, including rebuilds within the same second.
$(AGENT_HEADER): FORCE $(AGENT) $(AGENT_PLIST) tools/pack-agent.py
	@mkdir -p $(GEN)
	codesign --verify --strict "$(AGENT)"
	lipo "$(AGENT)" -verify_arch $(AGENT_ARCH)
	python3 -I tools/pack-agent.py "$(AGENT)" $(AGENT_PLIST) $@

$(BUILD)/obj/RgfxGateInstall.o: $(AGENT_HEADER)

$(filter-out %/GraftStart.o,$(OBJS)): $(BUILD)/obj/%.o: src/%.cpp | $(PAYLOAD)
	@mkdir -p $(BUILD)/obj
	xcrun --sdk macosx clang++ $(CXXFLAGS) -c $< -o $@

$(BUILD)/obj/GraftStart.o: $(GRAFT)/sdk/Start.cpp
	@mkdir -p $(BUILD)/obj
	xcrun --sdk macosx clang++ $(CXXFLAGS) -c $< -o $@

$(BIN): $(OBJS)
	@mkdir -p $(KEXT)/Contents/MacOS
	xcrun --sdk macosx ld -arch $(ARCH_NAME) -kext -undefined dynamic_lookup $(OBJS) -o $(BIN)

$(KEXT): $(PLIST)

$(PLIST): $(BIN) Info.plist Makefile
	sed 's/@VERSION@/$(VERSION)/g' Info.plist > $(KEXT)/Contents/Info.plist
	@nm $(BIN) | grep ' _kmod_info$$' > /dev/null || { echo "no _kmod_info in $(BIN): OpenCore refuses it" >&2; exit 1; }
	@echo "built $(KEXT)"

# The native tests, in a file of their own: this one is a source of the prebuilt sets
# (../tools/prebuilt.py), which a test's rule is not.
include tests.mk

clean:
	rm -rf $(BUILD)/obj $(BUILD)/gen $(KEXT) $(BUILD)/xstate_sigproof-x86_64
