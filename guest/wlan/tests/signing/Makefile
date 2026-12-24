# The kext signing_test.py checks ../../../tools/kc-signing.py on: SignChild.cpp for arm64e, staged by
# Graft's rules as our own kexts are, and never loaded. DECLARED=wrong takes its parents'
# declaration with three mistakes (SignFamily.hpp). ../../tests.mk builds both.
#
#   make BUILD=<dir> [DECLARED=wrong] [GRAFT_KEXT=<graft-kext, else built here>]

NAME     = SignChild
VERSION  = 1.0.0
DECLARED ?= right
BUILD    ?= build
KEXT     = $(BUILD)/$(NAME).kext
BINARY   = $(KEXT)/Contents/MacOS/$(NAME)
SDK     ?= $(shell xcrun --sdk macosx --show-sdk-path)
KERNEL   = $(SDK)/System/Library/Frameworks/Kernel.framework/Headers

ARCH = -arch arm64e -isysroot $(SDK) -mmacosx-version-min=13.0
CXXFLAGS = $(ARCH) -mkernel -nostdinc -isystem $(KERNEL) -I. -DKERNEL -Os -Wall -Wextra -Werror -std=c++17 \
	-fapple-kext -fno-rtti -fno-exceptions $(if $(filter wrong,$(DECLARED)),-DSIGN_WRONG)
HEADERS = SignFamily.hpp SignChild.hpp
OBJECTS = $(BUILD)/SignChild.o
GRAFT_DECL = graft.json
GRAFT_INFO_PLIST = Info.plist

all: $(BINARY)

$(BUILD)/SignChild.o: SignChild.cpp $(HEADERS) Makefile
	@mkdir -p $(@D)
	xcrun clang++ $(CXXFLAGS) -c $< -o $@

include ../../../graft/sdk/consumer.mk

.PHONY: all
