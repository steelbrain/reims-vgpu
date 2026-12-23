# ReimsWlan, the guest's Wi-Fi kext for x86-64 macOS 26: an adapter of macOS's own Wi-Fi family on
# the reims-wlan device (src/ReimsWlan.hpp; the wire is
# ../../crates/reims-vgpu-wireless/include/reims_wlan_wire.h). Builds on a Mac with Xcode's clang
# and ld against the macOS SDK's Kernel.framework, and stages the kext with Graft's consumer rules
# (../graft/sdk/consumer.mk, src/graft.json): dormant, for Graft to bind to the Wi-Fi family of
# the guest's kernel collection.
#
#   make        build/ReimsWlan.kext
#   make test   build and run the native tests of the kext's own rules (tests/*.cpp, against the
#               headers they test)
#   make clean  remove build/
#
# src/abi declares classes of Apple's that no SDK header does. src/abi/NOTICE says where the
# declarations are from, and carries the notices of its sources.
#
# Everything lands in build/, never committed.

NAME     = ReimsWlan
VERSION  = 1.0.0
# The macOS whose Wi-Fi classes the kext declares (src/abi/Release.h).
RWLN_MACOS = 26
SDK     ?= $(shell xcrun --sdk macosx --show-sdk-path)
KERNEL   = $(SDK)/System/Library/Frameworks/Kernel.framework/Headers

BUILD   ?= build
KEXT     = $(BUILD)/$(NAME).kext
BINARY   = $(KEXT)/Contents/MacOS/$(NAME)
NOTICE   = $(KEXT)/Contents/Resources/NOTICE

ARCH = -arch x86_64 -isysroot $(SDK) -mmacosx-version-min=11.0
GRAFT_SDK ?= ../graft/sdk
WIRE = ../../crates/reims-vgpu-wireless/include

# A method of Apple's classes often shares its name with one of a parent's: the declarations keep
# both, as the slots do.
FLAGS = $(ARCH) -mkernel -nostdinc -isystem $(KERNEL) -I$(WIRE) \
	-DKERNEL -DBUNDLE_VERSION='"$(VERSION)"' -DRWLN_MACOS=$(RWLN_MACOS) \
	-Os -Wall -Wextra -Wshadow-all -Werror -Wno-unused-parameter \
	-Wno-overloaded-virtual -Wno-deprecated-declarations

CXXFLAGS = $(FLAGS) -std=c++17 -fapple-kext -fno-rtti -fno-exceptions
CFLAGS   = $(FLAGS) -std=c11

HEADERS = $(wildcard src/*.hpp src/abi/*.h) $(WIRE)/reims_wlan_wire.h
OBJECTS = $(BUILD)/obj/ReimsWlan.o $(BUILD)/obj/ReimsWlanInterface.o \
	$(BUILD)/obj/ReimsWlanRequests.o $(BUILD)/obj/RwlnDevice.o $(BUILD)/obj/kmod_info.o

all: $(BINARY) $(NOTICE)

$(BUILD)/obj/%.o: src/%.cpp $(HEADERS) Makefile
	@mkdir -p $(@D)
	xcrun clang++ $(CXXFLAGS) -c $< -o $@

$(BUILD)/obj/%.o: src/%.c Makefile
	@mkdir -p $(@D)
	xcrun clang $(CFLAGS) -c $< -o $@

# Graft owns the two-pass link and dormant staging of this consumer.
include $(GRAFT_SDK)/consumer.mk

# The declarations' notices go with the kext, whose staging replaces the bundle.
$(NOTICE): src/abi/NOTICE $(BINARY)
	@mkdir -p $(@D)
	cp src/abi/NOTICE $@

# The native tests, in a file of their own, which nothing the kext is built from belongs in.
include tests.mk

clean:
	rm -rf $(BUILD)

.PHONY: all clean
