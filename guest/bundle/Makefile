# The reims-graphics guest Metal-plugin bundle: the serialiser core and the Metal
# shell that drives it.
#
# The serialiser core (src/Rgfx{ObjectModel,Caps,RingWriter,Serializer,Encoder,
# WireLayout}.* and the rest of CORE_SRCS) is our own code, depends only on the
# committed wire header (and CommonCrypto, for a library's key), needs no Apple
# Metal SPI, and builds for the guest's arch (x86_64).
#
# The Metal shell is the ObjC++ layer Apple's Metal loads as the guest's MTLDevice:
#   - the NSObject-based object wrappers (src/RgfxResource.*, src/RgfxBuffer.*, and
#     the resource/pipeline/… wrappers the later slices add) subclass only NSObject,
#     so they instantiate and are unit-tested on the Mac; and
#   - the device shell (src/RgfxMetalDevice.*) subclasses an Apple-private class
#     whose symbols resolve only at load time in the guest, so it is COMPILED into
#     the bundle but excluded from the user-space unit test.
#
#   make            build the serialiser objects (x86_64, the guest's arch)
#   make test, and the guest's probes and benchmarks
#                   the checks and tools of tests.mk, which lists them
#   make bundle     compile + bundle-link the whole x86_64 loadable bundle, device
#                   shell included (links clean with -undefined dynamic_lookup; it
#                   only needs to COMPILE off the guest, not run).
#   make clean      remove build/
#
# Everything lands in build/, never committed.

SDK     ?= $(shell xcrun --sdk macosx --show-sdk-path)
# ARCH is the guest's arch (serialiser core, the bundle and its checks). No inline comment
# on it: make keeps the spaces before a `#`, and a trailing space breaks the object paths below.
ARCH    ?= x86_64
WIRE     = ../../crates/reims-vgpu-graphics/include
BUILD    = build

CXX      = xcrun clang++

# Shared flags. The serialiser check already builds -Wall -Wextra -Werror; the
# shell holds to the same bar. The deployment target is macOS 11.0, the oldest
# release the guest kexts serve: every symbol the SDK marks newer is then a weak
# import, which dyld leaves NULL on a release that lacks it, where a strong one
# would make dyld refuse the whole bundle. A tool of tests.mk that sets its own
# -mmacosx-version-min later on its line overrides it.
CXXFLAGS = -isysroot $(SDK) -mmacosx-version-min=11.0 -std=c++17 -Os \
	-Wall -Wextra -Werror -Wno-unused-parameter \
	-I src -I $(WIRE)

# ObjC++ (.mm) also needs ARC and three warning suppressions (unguarded-availability-new:
# we target the running OS's SPI; deprecated-declarations: the device protocol has members
# Apple deprecated on macOS 27 — location/peer*/locationNumber/didModifyRange — that we still
# implement for MTLDevice/MTLBuffer conformance and older guests; objc-protocol-method-
# implementation: the device's category split implements MTLDevice protocol methods in
# categories whose primary class declares the conformance).
OBJCXXFLAGS = -fobjc-arc -Wno-unguarded-availability-new -Wno-deprecated-declarations \
	-Wno-objc-protocol-method-implementation
# The macOS 27 SDK's names the ObjC++ files use, declared ahead of each file on an older SDK
# (src/RgfxSdkCompat.h); compile lines only, as a link would take it as an unused argument.
SDK_COMPAT = -include src/RgfxSdkCompat.h
# The protocol-completeness diagnostics: a Metal protocol member a wrapper class leaves out is
# a warning, never an error, so what is left shows on every build of the file. A member the
# device does not support is not left out: it is marked RGFX_UNSUPPORTED (src/RgfxUnsupported.h),
# and the bundle's build prints how many there are. The device's own files (RgfxMetalDevice*.mm)
# keep them quiet: its members live in its categories and in the IOGPU base, which these
# diagnostics do not see, so they would list every member. tools/protocol_audit.m checks
# the device at run time instead, through the base.
PROTOCOL_WARN  = -Wprotocol -Wincomplete-implementation -Wobjc-protocol-property-synthesis \
	-Wno-error=protocol -Wno-error=incomplete-implementation \
	-Wno-error=objc-protocol-property-synthesis
PROTOCOL_QUIET = -Wno-protocol -Wno-incomplete-implementation \
	-Wno-objc-protocol-property-synthesis
PROTOCOL_FLAGS = $(PROTOCOL_WARN)
FRAMEWORKS  = -framework Metal -framework Foundation -framework IOKit -framework IOSurface
# The device shell subclasses IOGPUMetalDevice, whose ObjC class symbol
# (_OBJC_CLASS_$_IOGPUMetalDevice) is a hard link-time dependency. It lives in
# the private IOGPU framework, which the SDK ships a .tbd stub for. We link it
# TWO-LEVEL (not dynamic_lookup) so the bundle records an LC_LOAD_DYLIB for
# IOGPU and dyld auto-loads it at the bundle's load in the guest, resolving the
# superclass — exactly as Apple's AppleParavirtGPUMetalIOGPUFamily.bundle does.
# A flat-namespace dynamic_lookup of this symbol does NOT resolve when Metal
# dlopens the plugin (Metal's process is two-level; IOGPU's symbols aren't in
# the flat namespace), so the class never realises and MTLCopyAllDevices=0.
PRIVFW      = -F $(SDK)/System/Library/PrivateFrameworks -framework IOGPU

HEADERS      = $(wildcard src/*.hpp) $(wildcard src/*.h) ../kext/src/RgfxUserClientABI.hpp \
               ../kext/src/RgfxSurfaceRefill.hpp ../kext/src/RgfxDeviceName.hpp

# Serialiser core (C++).
CORE_SRCS = src/RgfxObjectModel.cpp src/RgfxCaps.cpp src/RgfxRingWriter.cpp \
	src/RgfxKextMessage.cpp src/RgfxSerializer.cpp src/RgfxEncoder.cpp src/RgfxPassState.cpp src/RgfxPieces.cpp src/RgfxWireLayout.cpp \
	src/RgfxRegion.cpp src/RgfxReplyReader.cpp src/RgfxLibraryKey.cpp \
	src/RgfxCompletionThread.cpp src/RgfxFunctionConstants.cpp \
	src/RgfxBinaryArchiveFile.cpp src/RgfxAirArguments.cpp src/RgfxKnownPipelines.cpp \
	src/RgfxSlabs.cpp src/RgfxIcbSlotTable.cpp \
	src/RgfxLibraryStream.cpp src/RgfxMetallibWriter.cpp src/RgfxGLLowering.cpp \
	src/RgfxClMode.cpp src/RgfxLog.cpp src/RgfxFilePages.cpp src/RgfxMemoryShadow.cpp src/RgfxFiles.cpp \
	src/RgfxMpsCaller.cpp src/RgfxGLCaller.cpp src/RgfxAngleCaller.cpp

# The video driver AppleGVA loads from this bundle (C++, src/RgfxVideoDriver.cpp): bundle only.
VIDEO_SRCS = src/RgfxVideoDriver.cpp src/RgfxVideoH264.cpp src/RgfxVideoH265.cpp
VIDEO_OBJ_ARCH = $(VIDEO_SRCS:src/%.cpp=$(BUILD)/obj/$(ARCH)/core/%.o)
# The whole Metal shell (ObjC++): wrappers + the device. Goes in the bundle. Globbed
# so each later slice's wrappers + category are picked up with no Makefile edit, and
# sorted, as make's wildcard lists a folder in no fixed order and the link keeps the order:
# the same sources give the same bytes in every checkout.
SHELL_SRCS = $(sort $(wildcard src/*.mm))

# Objects are kept per-arch (so the x86_64 and native builds never clobber) and
# split core/ (C++) vs shell/ (ObjC++) so each compile rule has a unique target
# directory — GNU make 3.81 mishandles two pattern rules sharing one target dir.
CORE_OBJ_ARCH  = $(CORE_SRCS:src/%.cpp=$(BUILD)/obj/$(ARCH)/core/%.o)
SHELL_OBJ_ARCH = $(SHELL_SRCS:src/%.mm=$(BUILD)/obj/$(ARCH)/shell/%.o)

BUNDLEBIN     = $(BUILD)/reims-graphics.bundle

all: $(CORE_OBJ_ARCH)

# --- compile rules (per arch; C++ and ObjC++) --------------------------------

$(BUILD)/obj/$(ARCH)/core/%.o: src/%.cpp $(HEADERS) $(WIRE)/reims_graphics_wire.h Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) -c $< -o $@

$(BUILD)/obj/$(ARCH)/core/RgfxWireLayout.o: $(WIRE)/reims_graphics_wire_sizes.h

$(BUILD)/obj/$(ARCH)/shell/%.o: src/%.mm $(HEADERS) $(WIRE)/reims_graphics_wire.h Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) $(SDK_COMPAT) $(PROTOCOL_FLAGS) -c $< -o $@

# Keep the default code size for the driver as a whole. Optimize the
# command stream writer and the Metal calls that feed it for throughput.
$(BUILD)/obj/$(ARCH)/shell/RgfxCommandObjects.o \
$(BUILD)/obj/$(ARCH)/core/RgfxEncoder.o \
$(BUILD)/obj/$(ARCH)/core/RgfxSerializer.o: CXXFLAGS += -O2

# What lowers a GL shader variant: these files whole, so that the variants an app keeps on disk
# (src/RgfxGLStore.hpp) are named by a digest of them, not by the bundle's build, and stay good in
# a bundle in which only other files changed. A file the lowering takes code from and this list
# lacks would leave a stale variant in use: `make test` checks the list against the compiler's
# (tests/gl_lowering_sources_check.sh).
GL_LOWERING_SRCS = src/RgfxGLLowering.cpp src/RgfxGLLowering.hpp src/RgfxMetallibWriter.cpp \
	src/RgfxMetallibWriter.hpp
GL_LOWERING_DIGEST = $(shell cat $(GL_LOWERING_SRCS) | shasum -a 256 | cut -c1-32)
GL_LOWERING_OBJ = $(BUILD)/obj/$(ARCH)/core/RgfxGLLowering.o
$(GL_LOWERING_OBJ): CXXFLAGS += -DRGFX_GL_LOWERING_DIGEST='"$(GL_LOWERING_DIGEST)"'
$(GL_LOWERING_OBJ): $(GL_LOWERING_SRCS)

# The device's files keep the protocol diagnostics quiet (above).
$(patsubst src/%.mm,$(BUILD)/obj/$(ARCH)/shell/%.o,$(wildcard src/RgfxMetalDevice*.mm)): \
	PROTOCOL_FLAGS = $(PROTOCOL_QUIET)

# --- the loadable bundle (x86_64, device shell included) ---------------------
# The IOGPUMetalDevice superclass is linked two-level against IOGPU (PRIVFW), so
# dyld auto-loads IOGPU and resolves the device shell's base class when Metal
# dlopens the plugin in the guest. The remaining private Metal SPI (instance
# methods, resolved via the base at runtime) stays -undefined dynamic_lookup.

bundle: $(BUNDLEBIN)

# arm64e: the linker's message-send stubs (__objc_stubs) in their small form, which branch to
# objc_msgSend's own stub. In their default form each loads objc_msgSend from a slot of the
# authenticated GOT of its own, and ld (ld-27106.1) then makes two slots for objc_msgSend, one
# for those stubs and one for its call stub, and gives each its slot in either order from one
# link to the next: the bundle's bytes, and so RgfxGate's, alternated between two builds of one
# tree (measured on the M3 Max, 2026-11-08; docs/lessons.md). One slot, one build.
BUNDLE_LDFLAGS = $(if $(filter arm64e,$(ARCH)),-Wl$(comma)-objc_stubs_small)
comma := ,

$(BUNDLEBIN): $(CORE_OBJ_ARCH) $(SHELL_OBJ_ARCH) $(VIDEO_OBJ_ARCH) Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) $(BUNDLE_LDFLAGS) \
		-bundle -undefined dynamic_lookup $(FRAMEWORKS) $(PRIVFW) \
		$(CORE_OBJ_ARCH) $(SHELL_OBJ_ARCH) $(VIDEO_OBJ_ARCH) -o $@
	@echo "$(notdir $@): $$(cat src/*.mm | grep -o 'RGFX_UNSUPPORTED[A-Z_]*(' | wc -l | tr -d ' ')" \
	      "members marked RGFX_UNSUPPORTED (src/RgfxUnsupported.h)"

# --- the installable bundle: the directory Metal loads from /Library/GPUBundles -----
# Contents/Info.plist and Contents/MacOS/reims-graphics, ad-hoc signed: WindowServer is a
# platform process, whose Library Validation refuses an unsigned bundle (dlopen error 71),
# whatever amfi_get_out_of_my_way says; an ad-hoc signature it takes. The tarball is the same
# directory, as the guest install takes it.
#
# Contents/Resources/wire-version-N, empty, names the wire's version the bundle speaks
# (RGFX_VERSION in the wire header): the kext registers its accelerator only for a bundle
# carrying the marker of its own version (guest/kext/src/RgfxBundlePaths.hpp; design.md, "The
# wire's version"). It lies under the signature, as every file of the bundle does.

PACKAGE    = $(BUILD)/package/reims-graphics.bundle
PACKAGETGZ = $(BUILD)/reims-graphics.bundle.tgz
WIRE_H       = ../../crates/reims-vgpu-graphics/include/reims_graphics_wire.h
WIRE_VERSION = $(shell sed -n 's/^\#define RGFX_VERSION \([0-9][0-9]*\)$$/\1/p' $(WIRE_H))

package: $(PACKAGETGZ)

# PACKAGE_ARCHS: the architectures the installable bundle's executable carries; one is ARCH's
# build itself, more are each built with ARCH set to it and joined with lipo. An arm64 guest
# runs arm64e system processes (WindowServer) and arm64 apps, and Metal loads the bundle into
# both, so its package is PACKAGE_ARCHS="arm64e arm64".
PACKAGE_ARCHS ?= $(ARCH)
ifeq ($(words $(PACKAGE_ARCHS)),1)
PACKAGEBIN = $(BUNDLEBIN)
else
PACKAGEBIN = $(BUILD)/reims-graphics.universal
PACKAGESLICES = $(foreach a,$(PACKAGE_ARCHS),$(BUILD)/reims-graphics-$(a).bundle)
.PHONY: package-slices
package-slices:
	@for a in $(PACKAGE_ARCHS); do \
		$(MAKE) ARCH=$$a PACKAGE_ARCHS=$$a BUILD=$(BUILD) BUNDLEBIN=$(BUILD)/reims-graphics-$$a.bundle bundle || exit 1; \
	done
$(PACKAGEBIN): package-slices
	lipo -create $(PACKAGESLICES) -output $@
endif

$(PACKAGETGZ): $(PACKAGEBIN) Info.plist $(WIRE_H) Makefile
	@test -n "$(WIRE_VERSION)" || { echo "no RGFX_VERSION in $(WIRE_H)"; exit 1; }
	rm -rf $(PACKAGE)
	@mkdir -p $(PACKAGE)/Contents/MacOS $(PACKAGE)/Contents/Resources
	plutil -lint Info.plist > /dev/null
	cp Info.plist $(PACKAGE)/Contents/Info.plist
	cp $(PACKAGEBIN) $(PACKAGE)/Contents/MacOS/reims-graphics
	: > $(PACKAGE)/Contents/Resources/wire-version-$(WIRE_VERSION)
	codesign --force --sign - $(PACKAGE)
	codesign -v --strict $(PACKAGE)
	COPYFILE_DISABLE=1 tar -C $(dir $(PACKAGE)) -czf $@ reims-graphics.bundle
	@echo "$(notdir $@): $(PACKAGE), ad-hoc signed"

# The checks, the guest's probes and the benchmarks, in a file of their own: this one is a source
# of the prebuilt sets (../tools/prebuilt.py), which their rules are not.
include tests.mk

clean:
	rm -rf $(BUILD)

.PHONY: all bundle package clean
