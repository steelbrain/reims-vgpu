# The Rust library and its tooling. The Cargo workspace is at the
# repository root.
#
#   make        the library as a plain library (cargo xtask dist) in its dist
#               tree, target/dist-vulkan: libreims_vgpu.a, reims_vgpu.h and
#               reims-vgpu.pc
#   make qemu   the library as a plain library (cargo xtask dist), then
#               vendor/qemu's qemu-system-x86_64 with reims-graphics-pci on
#               its C API, linked statically through pkg-config, in
#               build/qemu (docs/qemu.md), with a copy of the dist tree's
#               stage helper, reims-vgpu-compile, beside it, and on Linux
#               of the Bluetooth sharing and AirDrop services' programs,
#               reims-vgpu-bt-arbiter and reims-vgpu-awdl-radio
#   make vulkan-links
#               on a Mac, links in build/lib to Homebrew's Vulkan loader and
#               Mesa's KosmicKrisp driver, which the library's rt platform
#               loads from ../lib of a QEMU in build/qemu or in a directory
#               beside it (make qemu makes them too); nothing elsewhere
#   make check-ctl
#               reims-ctl's checks (AGENTS.md, "Checking a change") in each
#               of its three workspaces, crates/reims-ctl, crates/reims-ctl-gui
#               and crates/reims-restore
#               (with reims-apfs), which cargo xtask check reaches neither of:
#               rustfmt, clippy and rustdoc, both for x86-64 Windows too, then
#               the tests, under cargo-nextest; it stops where
#               x86_64-w64-mingw32-gcc is not on the PATH. CTL_UNDER=COMMAND
#               runs the tests under it
#   make check-ctl-lints
#               the lints of check-ctl alone, each run whatever failed before;
#               CTL_RUSTDOC= leaves rustdoc out
#   make clean  remove build/, QEMU's build included
#
# QEMU_CONFIGURE adds options to QEMU's configure and runs it again.
# CARGO_TARGET_DIR moves the build, and with it RUST_TARGET, out of target.

BUILD := build
# $(BUILD) made absolute without abspath, which splits a path with spaces.
BUILD_DIR := $(if $(filter /%,$(BUILD)),$(BUILD),$(CURDIR)/$(BUILD))
QEMU_CONFIGURE ?=
QEMU_BUILD := $(BUILD_DIR)/qemu
QEMU_SRC := $(CURDIR)/vendor/qemu
# Cargo's target directory, made absolute the same way: the dist tree is
# under it, which QEMU's config.status records, and cargo resolves a
# relative one against the directory it runs in.
RUST_TARGET_REL := $(or $(CARGO_TARGET_DIR),target)
RUST_TARGET := $(if $(filter /%,$(RUST_TARGET_REL)),$(RUST_TARGET_REL),$(CURDIR)/$(RUST_TARGET_REL))
# The dist tree cargo xtask dist writes (xtask/src/dist.rs).
RUST_DIST := $(RUST_TARGET)/dist-vulkan
# The library's stage helper, in the dist tree's bin, which the library starts
# from beside the process's executable
# (crates/reims-vgpu-vulkan/src/rt_platform/stage.rs).
HELPER := reims-vgpu-compile$(if $(filter Windows_NT,$(OS)),.exe)
# The Bluetooth sharing and AirDrop services' programs, which reims-ctl installs
# the services from (crates/reims-ctl/src/bluetooth_sharing.rs): a Linux dist
# tree has them.
SERVICES := $(if $(filter Linux,$(shell uname -s)),reims-vgpu-bt-arbiter reims-vgpu-awdl-radio)

.PHONY: all qemu vulkan-links check-ctl check-ctl-lints clean

all:
	CARGO_TARGET_DIR="$(RUST_TARGET)" cargo xtask dist

vendor/qemu/configure:
	@echo "vendor/qemu is empty: git submodule update --init vendor/qemu" >&2
	@exit 1

# QEMU finds reims-vgpu.pc in the dist tree and links libreims_vgpu.a, so the
# binary records no path to the library; reims-graphics-pci calls its C API
# (reims_vgpu.h). Configure runs once, out of tree, and again whenever
# QEMU_CONFIGURE is set or config.status was made from another source or with
# another PKG_CONFIG_PATH. It also runs again when
# reims-vgpu.pc differs from the one it last read: meson keeps the package's
# flags from configure, so a framework the library came to need (its
# Libs.private) would otherwise be missing from QEMU's link. And it runs again
# where vendor/qemu's configure, the meson options it writes, its Python
# dependencies or its VERSION are newer than config-host.mak, as QEMU's own
# Makefile reruns it.
#
# ninja builds the binary, at its own default parallelism or a caller's -jN:
# QEMU's Makefile hands ninja -j1 where make was given no -j, which took
# 310 s for a clean build where ninja's default took 59 s (docs/qemu.md).
# ninja has meson regenerate build.ninja where a meson file changed, as
# install-ctl.sh's build relies on.
#
# vendor/qemu at another commit than the one build/qemu was configured from
# builds in an empty directory, as install-ctl.sh's does: meson, configuring
# or regenerating in place, deletes each file the last build made that the new
# build.ninja does not name, even one it has just written at configure
# (qemu-version.h of QEMU of 2026-11-13, docs/lessons.md). A clean build takes
# about a minute, and edits not yet committed keep the directory.
QEMU_PKG_CONFIG := $(RUST_DIST)/lib/pkgconfig
QEMU_PC_READ := $(QEMU_BUILD)/reims-vgpu.pc.configured
QEMU_CONFIGURE_INPUTS := configure scripts/meson-buildoptions.sh pythondeps.toml VERSION

qemu: all vendor/qemu/configure vulkan-links
	@src=$$(git -C "$(QEMU_SRC)" rev-parse HEAD 2>/dev/null); \
		if [ -n "$$src" ] && [ "$$(cat "$(QEMU_BUILD)/qemu-source" 2>/dev/null)" != "$$src" ]; then \
			rm -rf "$(QEMU_BUILD)"; \
		fi
	@mkdir -p "$(QEMU_BUILD)"
	@if [ ! -f "$(QEMU_BUILD)/build.ninja" ] || [ -n "$(QEMU_CONFIGURE)" ] \
			|| ! grep -qF -- "exec '$(QEMU_SRC)/configure'" "$(QEMU_BUILD)/config.status" 2>/dev/null \
			|| ! grep -qxF -- "PKG_CONFIG_PATH='$(QEMU_PKG_CONFIG)'" "$(QEMU_BUILD)/config.status" \
			|| ! cmp -s "$(QEMU_PKG_CONFIG)/reims-vgpu.pc" "$(QEMU_PC_READ)" \
			|| [ -n "$$(cd "$(QEMU_SRC)" && find $(QEMU_CONFIGURE_INPUTS) -newer "$(QEMU_BUILD)/config-host.mak" 2>/dev/null)" ]; then \
		cd "$(QEMU_BUILD)" && PKG_CONFIG_PATH="$(QEMU_PKG_CONFIG)" "$(QEMU_SRC)/configure" \
			--target-list=x86_64-softmmu --enable-reims-vgpu \
			--disable-docs $(QEMU_CONFIGURE) \
			&& cp "$(QEMU_PKG_CONFIG)/reims-vgpu.pc" "$(QEMU_PC_READ)"; \
	fi
	@git -C "$(QEMU_SRC)" rev-parse HEAD >"$(QEMU_BUILD)/qemu-source" 2>/dev/null || rm -f "$(QEMU_BUILD)/qemu-source"
	ninja -C "$(QEMU_BUILD)" $(filter-out -j,$(filter -j%,$(MAKEFLAGS))) qemu-system-x86_64
	cp -p "$(RUST_DIST)/bin/$(HELPER)" "$(QEMU_BUILD)/$(HELPER)"
	$(if $(SERVICES),cp -p $(SERVICES:%="$(RUST_DIST)/bin/%") "$(QEMU_BUILD)/")

# On a Mac, the library's rt platform loads the Vulkan loader and Mesa's
# KosmicKrisp driver only from beside the process's executable or from ../lib
# (crates/reims-vgpu-vulkan/src/os/macos/rt_driver.rs). build/lib is ../lib
# from build/qemu and from any QEMU build directory beside it, such as the
# arm64 one docs/qemu.md configures. It holds a link to each file in its
# Homebrew formula's opt directory, which brew upgrade moves to the new
# version: the loader to vulkan-loader's, KosmicKrisp to mesa's (whose build
# has KosmicKrisp on macOS 26 and later). A file Homebrew lacks is named and
# not linked, and the rt platform then makes its own instance, or searches for
# the loader itself.
VULKAN_LIBS := $(BUILD_DIR)/lib

vulkan-links:
	@[ "$$(uname -s)" = Darwin ] || exit 0; \
	hb=$$(brew --prefix 2>/dev/null) || { echo "vulkan-links: no Homebrew: nothing linked in $(VULKAN_LIBS)" >&2; exit 0; }; \
	mkdir -p "$(VULKAN_LIBS)"; \
	for f in vulkan-loader/lib/libvulkan.1.dylib mesa/lib/libvulkan_kosmickrisp.dylib; do \
		if [ -f "$$hb/opt/$$f" ]; then \
			ln -sfn "$$hb/opt/$$f" "$(VULKAN_LIBS)/$${f##*/}"; \
		else \
			echo "vulkan-links: Homebrew's $${f%%/*} has no $$hb/opt/$$f: $${f##*/} not linked in $(VULKAN_LIBS)" >&2; \
		fi; \
	done

# reims-ctl's checks, run in each of its workspaces by --manifest-path, never
# through the library's xtask: reims-ctl, reims-ctl-gui and reims-restore are
# workspaces of their own, so they build without the metal2vulkan the
# library's workspace fetches. The cheapest step first, and the first failure stops it. clippy for
# x86_64-pc-windows-gnullvm, the Windows build, is the one check on the Mac or
# Linux that sees a break of it, as a dependency written for Unix alone
# makes: its build scripts compile
# C for Windows (ring's, under ureq's rustls) with MinGW's gcc and ar, which
# a Mac has from Homebrew's mingw-w64. Where they are missing it says so and
# stops, before any step runs. It adds the target to the toolchain, which
# lists none (rust-toolchain.toml). On Windows, where reims-ctl builds for that
# target natively (MSYS2's CLANG64), the host's clippy is that check, and it
# says so in place of a second run. rustdoc runs for the same two targets, its
# warnings denied, private items and every feature in: a link in a doc to an
# item that only some hosts build breaks on the others alone.
CTL_WORKSPACES := crates/reims-ctl crates/reims-ctl-gui crates/reims-restore
CTL_WINDOWS := x86_64-pc-windows-gnullvm
CTL_MINGW := x86_64-w64-mingw32
# What the lints build for, and with which C compiler: on Windows its own host is that target.
# Cargo's build.warnings denies the warnings of every crate of this tree. `-D warnings` reaches the
# workspaces' members alone, and a crate under reims-ctl-gui's vendor/, which is none, would print its
# own at each user's install. And kache shares no build script's directory for a lint, as it can
# refuse a crate over it (scripts/internal/dev-env.sh).
CTL_LINT := env CARGO_BUILD_WARNINGS=deny KACHE_BUILD_SCRIPT_HERMETIC=0
ifeq ($(OS),Windows_NT)
CTL_TARGETS := host
CTL_ENV := $(CTL_LINT)
else
CTL_TARGETS := host $(CTL_WINDOWS)
CTL_ENV := $(CTL_LINT) CC_x86_64_pc_windows_gnullvm=$(CTL_MINGW)-gcc AR_x86_64_pc_windows_gnullvm=$(CTL_MINGW)-ar
endif
CTL_RUSTDOC := yes
CTL_DOC := --workspace --no-deps --document-private-items --all-features

# Its lints, all of them, whatever one before found: the last line names each that failed.
check-ctl-lints:
ifneq ($(OS),Windows_NT)
	@for t in gcc ar; do command -v $(CTL_MINGW)-$$t >/dev/null || { \
		echo "check-ctl: $(CTL_MINGW)-$$t is not on the PATH, and clippy for $(CTL_WINDOWS) needs it for the C its dependencies build (on a Mac: brew install mingw-w64)" >&2; \
		exit 1; }; done
	rustup target add $(CTL_WINDOWS)
endif
	@bad=; lint() { \
		echo "check-ctl: $$1"; what=$$1; shift; "$$@" || bad="$$bad; $$what"; }; \
	for w in $(CTL_WORKSPACES); do \
		lint "rustfmt in $$w" cargo fmt --manifest-path $$w/Cargo.toml --all --check; \
	done; \
	for t in $(CTL_TARGETS); do \
		on=; set --; \
		if [ $$t != host ]; then on=" for $$t"; set -- --target $$t; fi; \
		for w in $(CTL_WORKSPACES); do \
			lint "clippy$$on in $$w" $(CTL_ENV) \
				cargo clippy --manifest-path $$w/Cargo.toml --workspace --all-targets --keep-going "$$@" -- -D warnings; \
			[ -z "$(CTL_RUSTDOC)" ] || lint "rustdoc$$on in $$w" $(CTL_ENV) RUSTDOCFLAGS="-D warnings" \
				cargo doc --manifest-path $$w/Cargo.toml $(CTL_DOC) --keep-going "$$@"; \
		done; \
	done; \
	[ -z "$$bad" ] || { echo "check-ctl: failed: $${bad#; }" >&2; exit 1; }

# nextest runs each test in a process of its own: the tests that set the environment hold a lock of
# their process (testenv.rs), and wait for each other where they share one. These workspaces have one
# nextest profile, the default, which is given over CI's NEXTEST_PROFILE. CTL_UNDER is a command that
# runs them once they are built, as GitHub's runners do under .github/odd-host.sh.
CTL_UNDER :=
check-ctl: check-ctl-lints
	@for w in $(CTL_WORKSPACES); do \
		echo "check-ctl: tests in $$w"; \
		set -- --config-file .config/nextest-ctl.toml --profile default \
			--manifest-path $$w/Cargo.toml --workspace; \
		cargo nextest run "$$@" --no-run || exit 1; \
		$(CTL_UNDER) cargo nextest run "$$@" --no-fail-fast || exit 1; \
		cargo test --doc --manifest-path $$w/Cargo.toml --workspace || exit 1; \
	done
	@echo "check-ctl: ok"

clean:
	rm -rf "$(BUILD_DIR)"
