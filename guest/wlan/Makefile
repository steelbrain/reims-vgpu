# ReimsWlan, the guest's Wi-Fi kext for macOS 26 and 15 to 11 on x86-64, and 27, 26, 15 and 14 on arm64: an
# adapter of macOS's own Wi-Fi family on the reims-wlan device (src/ReimsWlan.hpp; the wire is
# ../../crates/reims-vgpu-wireless/include/reims_wlan_wire.h). Builds on a Mac with Xcode's clang
# and ld against the macOS SDK's Kernel.framework, and stages the kext with Graft's consumer rules
# (../graft/sdk/consumer.mk, src/graft.json): dormant, for Graft to bind to the Wi-Fi family of
# the guest's kernel collection.
#
#   make        build/ReimsWlan.kext, for macOS 26, for macOS 15 to 11 one each,
#               build/15/ReimsWlan15.kext and so on, and with AWDL (AWDL below) macOS 26's,
#               build/awdl/ReimsWlanAwdl.kext, and 15's to 11's, build/15/awdl/ReimsWlan15Awdl.kext
#               and so on
#   make ARCH_NAME=arm64e BUILD=build/arm64e
#               macOS 26's, 27's, 15's and 14's alone, and 26's with AWDL, for an arm64 guest, in
#               a build directory of its own
#   make test   all of them, with the layouts Graft holds a guest's classes to, and the native tests
#               of the kext's own rules (tests/*.cpp, against the headers they test), for each
#   make test-15  one release's alone, or test-awdl, test-15-awdl, test-14-awdl to test-11-awdl
#   make clean  remove build/
#
# The family's classes have other sizes and slots on each release, which a kext derived from
# them has compiled in, so there is a kext for each from the one source. RWLN_MACOS says whose
# classes a build declares (src/abi/Release.h). Each has an ID of its own, as one OpenCore image
# holds them all.
#
# src/abi declares classes of Apple's that no SDK header does. src/abi/NOTICE says where the
# declarations are from, and carries the notices of its sources.
#
# Everything lands in build/, never committed.

NAME     = ReimsWlan
VERSION  = 1.0.0
RWLN_MACOS = 26
# 1: the kext for macOS 26, or 15 to 11 on x86-64, that has AWDL too, for a VM whose host offers it.
# It stands before the one that has not in what the VM boots with (its OpenCore image, or an arm64
# VM's bundle for Ambrosia). Both match the device, and it comes first; where Graft refuses it, for
# want of a class of AWDL's as it is declared here, the other takes the device.
AWDL =
# The releases whose controller, and its interface's data path, are of the older kind.
ETHERNET = 11 12 13
SDK     ?= $(shell xcrun --sdk macosx --show-sdk-path)
KERNEL   = $(SDK)/System/Library/Frameworks/Kernel.framework/Headers

BUILD   ?= build
BUNDLE   = $(NAME)$(filter-out 26,$(RWLN_MACOS))$(if $(AWDL),Awdl)
KEXT     = $(BUILD)/$(BUNDLE).kext
BINARY   = $(KEXT)/Contents/MacOS/$(NAME)
NOTICE   = $(KEXT)/Contents/Resources/NOTICE

# The guest's architecture: x86_64, or arm64e, whose kexts are built for macOS 13 and later.
ARCH_NAME ?= x86_64
ARCH = -arch $(ARCH_NAME) -isysroot $(SDK) \
	-mmacosx-version-min=$(if $(filter arm64e,$(ARCH_NAME)),13.0,11.0)
GRAFT_SDK ?= ../graft/sdk
WIRE = ../../crates/reims-vgpu-wireless/include
# RgfxGate's, for the address it names in an arm64 guest's device tree (src/RwlnAddress.hpp).
GATE = ../rgfxgate/src

# A method of Apple's classes often shares its name with one of a parent's: the declarations keep
# both, as the slots do.
FLAGS = $(ARCH) -mkernel -nostdinc -isystem $(KERNEL) -I$(WIRE) -I$(GATE) \
	-DKERNEL -DBUNDLE_VERSION='"$(VERSION)"' -DBUNDLE_ID=ai.aneesiqbal.$(BUNDLE) \
	-DRWLN_MACOS=$(RWLN_MACOS) $(if $(AWDL),-DRWLN_AWDL=1) \
	-Os -Wall -Wextra -Wshadow-all -Werror -Wno-unused-parameter \
	-Wno-overloaded-virtual -Wno-deprecated-declarations

CXXFLAGS = $(FLAGS) -std=c++17 -fapple-kext -fno-rtti -fno-exceptions
CFLAGS   = $(FLAGS) -std=c11

HEADERS = $(wildcard src/*.hpp src/abi/*.h src/abi/*/*.h) $(WIRE)/reims_wlan_wire.h $(GATE)/rgfx_wifi_address.h
OBJECTS = $(BUILD)/obj/$(if $(filter $(ETHERNET),$(RWLN_MACOS)),ReimsWlanEthernet,ReimsWlan).o $(BUILD)/obj/ReimsWlanInterface.o \
	$(BUILD)/obj/ReimsWlanRequests.o $(BUILD)/obj/RwlnDevice.o $(BUILD)/obj/kmod_info.o \
	$(if $(AWDL),$(BUILD)/obj/ReimsWlanAwdl.o \
	$(if $(filter $(ETHERNET),$(RWLN_MACOS)),$(BUILD)/obj/ReimsWlanAwdlEthernet.o))

all: $(BINARY) $(NOTICE)

# macOS 14 lacks a class of the family that the kext makes on the later releases, and 13 and older
# have another kind of adapter, on 13 and 12 in a family with an ID of its own.
# With AWDL it makes one more.
GRAFT_DECL = src/graft$(if $(filter 12 13,$(RWLN_MACOS)),13,$(filter 11 14,$(RWLN_MACOS)))$(if $(AWDL),-awdl).json

# The kext that compares the types of Apple's Wi-Fi (RWLN_TYPES, src/abi/Release.h) has Graft find
# the headers of two of Apple's kexts too. A name graft.json gives and the kext does not use is an
# error of Graft's, so it is in the declaration of that kext alone.
ifeq ($(ARCH_NAME)$(AWDL),x86_64)
ifneq ($(filter 14 15 26,$(RWLN_MACOS)),)
GRAFT_CLASSES := $(GRAFT_DECL)
GRAFT_DECL = $(BUILD)/graft.json
OBJECTS += $(BUILD)/obj/RwlnTypes.o
$(GRAFT_DECL): $(GRAFT_CLASSES) src/graft-types.json Makefile
	@mkdir -p $(@D)
	{ sed '$$d' $(GRAFT_CLASSES); echo '  ,'; sed 1d src/graft-types.json; } > $@
endif
endif

# The kext for these is linked against that family, and against neither Skywalk nor the capture of
# Wi-Fi faults.
ETHERNET_LIBRARIES = -e '/com.apple.driver.corecapture/,/<string>/d' \
	-e '/com.apple.iokit.IOSkywalkFamily/,/<string>/d' \
	-e 's/IO80211Family</IO80211Family$(if $(filter 11,$(RWLN_MACOS)),,Legacy)</' \
	-e 's/1200.13.1/600.0/'

# The kext's Info.plist, with its ID and the release it is for.
GRAFT_INFO_PLIST = $(BUILD)/Info.plist
$(GRAFT_INFO_PLIST): src/Info.plist Makefile
	@mkdir -p $(@D)
	sed -e 's/@BUNDLE_ID@/ai.aneesiqbal.$(BUNDLE)/' -e 's/@MACOS@/$(RWLN_MACOS)/' \
		-e 's/@CLASS@/$(if $(AWDL),ReimsWlanDirect,ReimsWlan)/' -e 's/@SCORE@/$(if $(AWDL),31000,30000)/' \
		$(if $(filter $(ETHERNET),$(RWLN_MACOS)),$(ETHERNET_LIBRARIES)) $< > $@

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

# The other releases', and macOS 26's with AWDL, with the tool that staged macOS 26's. For arm64
# those of the releases our arm64 guests can have; macOS 27 runs on no Intel Mac.
ifeq ($(RWLN_MACOS)$(AWDL),26)
FOR_11 = RWLN_MACOS=11 BUILD=$(BUILD)/11 GRAFT_KEXT=$(GRAFT_KEXT)
FOR_12 = RWLN_MACOS=12 BUILD=$(BUILD)/12 GRAFT_KEXT=$(GRAFT_KEXT)
FOR_13 = RWLN_MACOS=13 BUILD=$(BUILD)/13 GRAFT_KEXT=$(GRAFT_KEXT)
FOR_14 = RWLN_MACOS=14 BUILD=$(BUILD)/14 GRAFT_KEXT=$(GRAFT_KEXT)
FOR_15 = RWLN_MACOS=15 BUILD=$(BUILD)/15 GRAFT_KEXT=$(GRAFT_KEXT)
FOR_27 = RWLN_MACOS=27 BUILD=$(BUILD)/27 GRAFT_KEXT=$(GRAFT_KEXT)

FOR_awdl = AWDL=1 BUILD=$(BUILD)/awdl GRAFT_KEXT=$(GRAFT_KEXT)
FOR_15-awdl = RWLN_MACOS=15 AWDL=1 BUILD=$(BUILD)/15/awdl GRAFT_KEXT=$(GRAFT_KEXT)
FOR_14-awdl = RWLN_MACOS=14 AWDL=1 BUILD=$(BUILD)/14/awdl GRAFT_KEXT=$(GRAFT_KEXT)
FOR_11-awdl = RWLN_MACOS=11 AWDL=1 BUILD=$(BUILD)/11/awdl GRAFT_KEXT=$(GRAFT_KEXT)
FOR_12-awdl = RWLN_MACOS=12 AWDL=1 BUILD=$(BUILD)/12/awdl GRAFT_KEXT=$(GRAFT_KEXT)
FOR_13-awdl = RWLN_MACOS=13 AWDL=1 BUILD=$(BUILD)/13/awdl GRAFT_KEXT=$(GRAFT_KEXT)

OTHERS = 15 14 awdl $(if $(filter arm64e,$(ARCH_NAME)),27,13 12 11 15-awdl 14-awdl 13-awdl 12-awdl 11-awdl)
all: $(OTHERS:%=all-%)
$(OTHERS:%=all-%): all-%: $(GRAFT_KEXT)
	$(MAKE) $(FOR_$*) all

test: $(OTHERS:%=test-%)
$(OTHERS:%=test-%): test-%: all-%
	$(MAKE) $(FOR_$*) test
endif

clean:
	rm -rf $(BUILD)

.PHONY: all all-11 all-12 all-13 all-14 all-15 all-27 all-awdl all-15-awdl all-14-awdl all-13-awdl \
	all-12-awdl all-11-awdl test-11 test-12 test-13 \
	test-14 test-15 test-27 test-awdl test-15-awdl test-14-awdl test-13-awdl test-12-awdl test-11-awdl clean
