# The guest side of the reims-graphics device (QEMU's reims-graphics-pci) for
# x86-64 macOS 11 to 26 guests, and the kext set their OpenCore image injects
# for it, and the arm64e set for the arm64 macOS 14 and later guests Ambrosia
# boots (prebuilt-arm64e/, which Ambrosia's config bundle places):
# Graft (graft/, vendored from Graft's repository with its record),
# ReimsGraphics (kext/), injected dormant for Graft to bind against the
# System kernel collection's libraries, and RgfxGate (rgfxgate/), a Graft
# client that carries the Metal bundle (bundle/). Both sets hold
# ReimsWlan (wlan/) too, the driver of QEMU's Wi-Fi device reims-wlan, dormant
# as well: a kext for macOS 26, and one each for macOS 15 to 11, of which the
# arm64e set has 15's and 14's, and macOS 27's beside them; reims-ctl gives them to no VM without that device. Builds on a Mac
# with Xcode alone: no KDK and nothing fetched.
#
#   make set [OUT=build/set]
#       build each part in build/set-work/ and write OUT: the set's bundles
#       and set.toml, their Kernel > Add entries in order (tools/prebuilt.py)
#   make prebuilt
#       the set built afresh into prebuilt/, which the repository carries
#       for hosts that cannot build it, and prebuilt/sources.toml, the
#       record of the sources it was built from; commit prebuilt/ with the
#       change to those sources
#   make set-arm64e [OUT64=build/set-arm64e]
#       the arm64e set: Graft's arm64e build, and ReimsGraphics, RgfxGate and
#       ReimsWlan for arm64e, with the Metal bundle for arm64e and arm64
#       inside RgfxGate
#   make prebuilt-arm64e
#       that set built afresh into prebuilt-arm64e/ with its own sources.toml
#   make prebuilt-check
#       fail unless prebuilt/ and prebuilt-arm64e/ are each what their
#       sources.toml records, the tree's sources are the ones they were built
#       from, graft/ is the copy its source.toml records, no kext leaves
#       one of our own symbols undefined that no kext before it defines, and
#       no x86-64 kext imports a name weakly (both of which staging a set
#       checks too); hashes and symbol tables only, on any host. On a Mac it
#       also fails where a set uses a name of macOS's that names.txt has no
#       line of, or that a release it boots lacks (tools/guest-names.py), or
#       where its bundle parks an object in a caller's autorelease pool
#       (bundle/tests/bundle_autorelease_check.py); `make prebuilt` and `make
#       prebuilt-arm64e` end with both checks of the set they wrote
#   make set-check KEXTINJECT=<OpenCorePkg's TestKextInject binary>
#               BOOT_KC=<the guest's x86_64 BootKernelExtensions.kc> [SET=prebuilt]
#       link SET into BOOT_KC with OpenCore's linker, in user space, in
#       Kernel > Add order; check every kext injects and every name
#       resolves, and that ReimsGraphics stays bindable by Graft
#       (tools/oc-link-set.sh)
#   make kc-check KC=<an x86-64 guest's BootKernelExtensions.kc>
#                 KC64=<an arm64 guest's kernelcache> [SET=prebuilt] [SET64=prebuilt-arm64e]
#       check that a release's kernel collection defines every name the set
#       it boots imports (tools/kc-imports.py): SET against KC, SET64 against
#       KC64, each where it is given; and that each holds the scroll dispatch
#       in the vtable slot its kext calls it by (tools/kc-slot.py). After
#       `make prebuilt` and `make prebuilt-arm64e`, run it against the oldest
#       release of each set (x86-64 11.7.11, arm64 14.6.1) and the newest:
#       the SDK's headers are the newest release's, and an import an older
#       release lacks keeps the set off it (Ambrosia refuses the boot); a kext
#       is checked between its own MinKernel and MaxKernel. The
#       collections are the guests' own, copied out of a guest, kept local
#       and never committed (docs/development.md, Testing)
#   make test   that nothing in the kexts divides by what can be 0 (tools/divisors.py);
#               the parts' own tests: kext/, rgfxgate/, wlan/ (for x86-64, and again
#               for arm64) and bundle/, and on an
#               Apple-silicon Mac bundle/'s again for arm64, natively, in a
#               build of their own (bundle/build/arm64): the arm64 guest's
#               bundle, with its 16 KiB pages and its own answers; then the
#               bundle's autorelease check (bundle/tests/bundle_autorelease_check.py)
#               over its arm64e build (bundle/build/arm64e) and over the bundles
#               prebuilt/ and prebuilt-arm64e/ carry, as committed; then the names of
#               macOS's that the bundle and the kexts use, held to the releases that have
#               them (tools/guest-names.py, names.txt)
#   make clean  remove build/
#
# Everything but prebuilt/ lands in build/ or the parts' own build/, never
# committed. To take a new Graft, replace graft/ with Graft's
# tools/vendor.py and rebuild prebuilt/.

OUT ?= build/set
OUT64 ?= build/set-arm64e
SET ?= prebuilt
SET64 ?= prebuilt-arm64e
WORK = $(abspath build/set-work)
WORK64 = $(abspath build/set-work-arm64e)
BUNDLE = $(WORK)/bundle/package/reims-graphics.bundle
BUNDLE64 = $(WORK64)/bundle/package/reims-graphics.bundle
KEXTINJECT ?=
BOOT_KC ?=
KC ?=
KC64 ?=

# The parts' Makefiles get only the variables given them below, not this
# command line's (OUT would set theirs).
MAKEOVERRIDES =

# Holds the names of macOS's that the sets given it use to the releases that have them.
NAMES_CHECK = python3 -I -B tools/guest-names.py check names.txt bundle/src

# Holds the bundles the sets given it carry to parking no object in a caller's autorelease pool.
GATE = RgfxGate.kext/Contents/MacOS/RgfxGate
POOL_CHECK = python3 -I -B bundle/tests/bundle_autorelease_check.py --embedded

.PHONY: set prebuilt set-arm64e prebuilt-arm64e prebuilt-check set-check kc-check test clean
set:
	$(MAKE) -C kext BUILD=$(WORK)/kext
	$(MAKE) -C bundle BUILD=$(WORK)/bundle package
	$(MAKE) -C rgfxgate BUILD=$(WORK)/rgfxgate BUNDLE_DIR=$(BUNDLE)
	$(MAKE) -C wlan BUILD=$(WORK)/wlan
	ditto graft/Graft.kext $(WORK)/Graft.kext
	python3 -I -B tools/prebuilt.py stage $(OUT) $(WORK)

prebuilt:
	rm -rf $(WORK)
	$(MAKE) set OUT=prebuilt
	python3 -I -B tools/prebuilt.py record prebuilt
	$(NAMES_CHECK) prebuilt
	$(POOL_CHECK) prebuilt/$(GATE)

set-arm64e:
	$(MAKE) -C kext ARCH_NAME=arm64e BUILD=$(WORK64)/kext
	$(MAKE) -C bundle ARCH=arm64e PACKAGE_ARCHS="arm64e arm64" BUILD=$(WORK64)/bundle package
	$(MAKE) -C rgfxgate ARCH_NAME=arm64e BUILD=$(WORK64)/rgfxgate BUNDLE_DIR=$(BUNDLE64)
	$(MAKE) -C wlan ARCH_NAME=arm64e BUILD=$(WORK64)/wlan
	ditto graft/Graft-arm64e.kext $(WORK64)/Graft-arm64e.kext
	python3 -I -B tools/prebuilt.py stage-arm64e $(OUT64) $(WORK64)

prebuilt-arm64e:
	rm -rf $(WORK64)
	$(MAKE) set-arm64e OUT64=prebuilt-arm64e
	python3 -I -B tools/prebuilt.py record prebuilt-arm64e
	$(NAMES_CHECK) prebuilt-arm64e
	$(POOL_CHECK) prebuilt-arm64e/$(GATE)

prebuilt-check:
	python3 -I -B tools/prebuilt.py check
	python3 -I -B tools/prebuilt.py check prebuilt-arm64e
	$(if $(MACOS),$(NAMES_CHECK) prebuilt prebuilt-arm64e)
	$(if $(MACOS),$(POOL_CHECK) prebuilt/$(GATE) prebuilt-arm64e/$(GATE))

set-check:
	bash tools/oc-link-set.sh "$(KEXTINJECT)" "$(BOOT_KC)" $(SET) build/set-check

kc-check:
	@[ -n "$(KC)$(KC64)" ] || { echo "kc-check: give KC (an x86-64 guest's Boot KC), KC64 (an arm64 guest's kernelcache) or both" >&2; exit 2; }
	$(if $(KC),python3 -I -B tools/kc-imports.py "$(KC)" $(SET))
	$(if $(KC64),python3 -I -B tools/kc-imports.py "$(KC64)" $(SET64))
	python3 -I -B tools/kc-slot.py $(if $(KC),"$(KC)") $(if $(KC64),"$(KC64)")

# A Mac, whose tools read the bundle's names.
MACOS := $(filter Darwin,$(shell uname -s))

# An Apple-silicon Mac, which runs bundle/'s arm64 checks natively.
APPLE_SILICON := $(filter arm64,$(shell uname -m))

test:
	python3 -I -B tools/divisors.py kext/src rgfxgate/src wlan/src
	$(MAKE) -C kext test
	$(MAKE) -C rgfxgate test
	$(MAKE) -C wlan test
	$(MAKE) -C wlan ARCH_NAME=arm64e BUILD=build/arm64e test
	$(MAKE) -C bundle test
	$(if $(APPLE_SILICON),$(MAKE) -C bundle ARCH=arm64 BUILD=build/arm64 test)
	$(MAKE) -C bundle ARCH=arm64e BUILD=build/arm64e autorelease-check
	$(POOL_CHECK) prebuilt/$(GATE) prebuilt-arm64e/$(GATE)
	python3 -I -B tools/guest-names-test.py names.txt bundle/src prebuilt
	$(NAMES_CHECK) bundle/build/reims-graphics.bundle \
		bundle/build/arm64e/reims-graphics.bundle prebuilt prebuilt-arm64e

clean:
	rm -rf build
