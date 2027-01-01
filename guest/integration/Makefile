# The agent runs in the logged-in user's Aqua session. The arm64e kext ships the
# ordinary arm64 user-space build. The parent build sets BUILD beside the kext.
BUILD ?= ../../target/integration
ARCH ?= x86_64
KEXT ?= ../kext/src
WIRE ?= ../../crates/reims-vgpu-graphics/include
HEADERS = src/Clipboard.hpp $(KEXT)/RgfxClipboardABI.h $(WIRE)/reims_graphics_wire.h
FLAGS = -std=c++17 -Wall -Wextra -Werror -Isrc -I$(KEXT) -I$(WIRE)
MAC = -fobjc-arc -framework AppKit -framework IOKit -framework CoreGraphics -framework CoreFoundation -framework ImageIO
MIN = $(if $(filter arm64,$(ARCH)),14.0,11.0)

.PHONY: all test
all: $(BUILD)/ReimsIntegrationAgent

$(BUILD):
	mkdir -p $@

$(BUILD)/ReimsIntegrationAgent: src/Agent.mm src/Pasteboard.hpp $(HEADERS) Makefile | $(BUILD)
	xcrun clang++ $(FLAGS) $(MAC) -arch $(ARCH) -mmacosx-version-min=$(MIN) -Os $< -o $@
	codesign --force --sign - --identifier org.reims.ReimsIntegrationAgent $@
	codesign --verify --strict $@

$(BUILD)/clipboard_test: tests/clipboard_test.cpp $(HEADERS) $(KEXT)/RgfxClipboard.hpp Makefile | $(BUILD)
	$(CXX) $(FLAGS) $< -o $@

test: $(BUILD)/clipboard_test
	$(BUILD)/clipboard_test
ifeq ($(shell uname -s),Darwin)
	xcrun clang++ $(FLAGS) $(MAC) tests/pasteboard_test.mm -o $(BUILD)/pasteboard_test
	$(BUILD)/pasteboard_test
	plutil -lint org.reims.ReimsIntegrationAgent.plist
endif
