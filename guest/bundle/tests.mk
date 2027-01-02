# The bundle's checks (`make test`), the guest's probes and the benchmarks. Included by the
# Makefile and no source of the prebuilt sets, so nothing the bundle itself is built from belongs
# here.
#
#   make test       build + run the checks: the serialiser check (x86_64, under
#                   Rosetta), the AIR argument reader's check (x86_64, under Rosetta,
#                   over .metallibs built from tests/air_arguments.metal,
#                   tests/air_arguments_old.metal, tests/air_arguments_11.metal and
#                   tests/program_scope.metal, the module
#                   of every function of the first, and the repo's committed metallibs), the
#                   Metal-shell wrapper/routing check (x86_64, under Rosetta; the
#                   device shell is not in its binary), and the device's base-class
#                   check (x86_64, under Rosetta), which loads the bundle
#                   (tests/inherited_tests.mm), the protocol members' check against
#                   their register (x86_64, under Rosetta, which loads the bundle:
#                   tests/protocol_members_tests.mm, tests/protocol_members.txt,
#                   tests/protocol_members_releases.txt), the device inside Metal's
#                   API validation and GPU capture layers (x86_64, under Rosetta:
#                   tests/metal_tools_tests.mm), and the
#                   video driver's H.264 and HEVC parameter-set checks and its entry
#                   points' check (x86_64, under Rosetta, tests/video_h264_tests.cpp,
#                   tests/video_h265_tests.cpp, tests/video_driver_tests.cpp), and that the bundle
#                   parks no object in its caller's autorelease pool to read a pointer into it
#                   (tests/bundle_autorelease_check.py, over the built bundle) nor through an
#                   out-parameter that names no ownership (the same, over src), and that each
#                   device makes one copy reserve, once, as it starts (tests/copy_reserve_check.py),
#                   and that the digest a kept GL variant is named by takes every file it is
#                   lowered by (tests/gl_lowering_sources_check.sh).
#                   With ARCH=arm64 the arch's checks run natively instead, over the
#                   arm64 bundle, as `make -C .. test` runs them on an Apple-silicon Mac
#                   in BUILD=build/arm64.
#   make autorelease-check
#                   that last check alone, over the bundle built for ARCH (arm64e among them).
#   make sweep      the guest's correctness sweep of the system frameworks on the device
#                   (tools/sweep), build/sweep-x86_64; ARCH=arm64 for an Apple-silicon Mac.
#   make pipelines  shader and pipeline costs (tools/pipelines), build/pipelines-x86_64 and
#                   build/pipelines-metallibs/; ARCH=arm64 for an Apple-silicon Mac.
#   make bench      the GPU benchmark (tools/bench), build/bench-x86_64; ARCH=arm64 for an
#                   Apple-silicon Mac.
#   make res        what resources cost (tools/res), build/res-x86_64; ARCH=arm64 likewise.
#   make submit-probe
#                   a command buffer's fixed cost and latency (tools/submit_probe.m),
#                   build/submit_probe-x86_64; ARCH=arm64 likewise.
#   make upload-probe
#                   what the CPU's uploads into Managed resources cost at WindowServer's shapes
#                   (tools/upload_probe.m), build/upload_probe-x86_64; ARCH=arm64 likewise.
#   make managed-loop
#                   Managed textures made and freed on a thread with no autorelease pool
#                   (tools/managed_loop.mm), build/managed_loop-x86_64; ARCH=arm64 likewise.
#   make refused-probe
#                   what a command buffer that names a buffer the host refused answers, and its
#                   event's waiter (tools/refused_probe.mm), build/refused_probe-x86_64; ARCH=arm64
#                   likewise.
#   make encoder-list
#                   whether every session that asks for no GPU gets our hardware HEVC encoder
#                   (tools/encoder_list.m), build/encoder_list-x86_64.
#   make shtex-probe
#                   a texture shared across processes, drawn in one and read in another
#                   (tools/shtex_probe.m), build/shtex_probe-x86_64; ARCH=arm64 likewise.
#   make icb-probe  what the CPU's encodes into indirect command buffers and its writes into
#                   IOSurfaces cost (tools/icb_probe.m), build/icb_probe-x86_64; ARCH=arm64 likewise.
#   make encode-probe
#                   what the hot encoder calls cost the calling thread, in ns a call
#                   (tools/encode_probe.m), build/encode_probe-x86_64; ARCH=arm64 likewise.
#   make residency-probe
#                   what a kernel reads and writes through a residency set alone
#                   (tools/residency_probe.m), build/residency_probe-x86_64; ARCH=arm64 likewise,
#                   which a guest that makes residency sets needs.
#   make reflection-check
#                   the stitchable functions' reflection the bundle builds against Metal's own,
#                   build/reflection_check-x86_64 (ARCH=arm64 likewise) over
#                   build/air_arguments.metallib.
#   make pipeline-reflection-check
#                   pipelines' reflection the bundle builds against Metal's own,
#                   build/pipeline_reflection_check-x86_64 (ARCH=arm64 likewise) over
#                   build/oracle_reflection.metallib (its c_atomic_texture case over
#                   build/oracle_reflection_31.metallib, program_scope over program_scope.metallib,
#                   annotations over annotations.metallib,
#                   c_width over oracle_reflection_24.metallib,
#                   and c_ab_depth over oracle_bundle_ds.metallib).

# What each rule here is made again for.
MK = Makefile tests.mk

TESTHEADERS = $(wildcard tests/*.hpp)
# The NSObject-based wrappers alone: the device shell + its category slices subclass the
# Apple-private base, so they compile only into the bundle, never the shell unit test.
WRAP_SRCS  = $(filter-out $(wildcard src/RgfxMetalDevice*.mm),$(wildcard src/*.mm))
WRAP_OBJ_ARCH  = $(WRAP_SRCS:src/%.mm=$(BUILD)/obj/$(ARCH)/shell/%.o)

SER_TESTBIN   = $(BUILD)/serializer_tests
AIR_TESTBIN   = $(BUILD)/air_arguments_test
SHELL_TESTBIN = $(BUILD)/shell_tests
INHERIT_TESTBIN = $(BUILD)/inherited_tests
GODOT_CALLER = $(BUILD)/godot_caller.dylib
MEMBERS_TESTBIN = $(BUILD)/protocol_members_tests
TOOLS_TESTBIN = $(BUILD)/metal_tools_tests
VIDEO_TESTBIN = $(BUILD)/video_h264_tests
VIDEO_H265_TESTBIN = $(BUILD)/video_h265_tests
VIDEO_DRIVER_TESTBIN = $(BUILD)/video_driver_tests

# $(call METALLIB,name,directory,language,oldest macOS): build/NAME.metallib from DIRECTORY/NAME.metal,
# by way of build/NAME.air; built here, never committed.
define METALLIB
$(BUILD)/$(1).metallib: $(2)/$(1).metal $(MK)
	@mkdir -p $$(@D)
	xcrun -sdk macosx metal -c -std=$(3) -mmacosx-version-min=$(4) $$< -o $(BUILD)/$(1).air
	xcrun -sdk macosx metallib $(BUILD)/$(1).air -o $$@
endef

# --- the serialiser check (x86_64, Rosetta) ----------------------------------

$(SER_TESTBIN): $(CORE_OBJ_ARCH) tests/serializer_tests.cpp tests/slab_tests.cpp \
	tests/heap_home_tests.cpp tests/library_stream_tests.cpp tests/function_constants_tests.cpp \
	tests/pipeline_awaits_tests.cpp $(HEADERS) $(TESTHEADERS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) -I tests $(CORE_OBJ_ARCH) tests/serializer_tests.cpp \
		tests/slab_tests.cpp tests/heap_home_tests.cpp tests/library_stream_tests.cpp \
		tests/function_constants_tests.cpp tests/pipeline_awaits_tests.cpp -o $@

# --- the Metal-shell wrapper/routing check (x86_64, Rosetta) -----------------
# The NSObject wrappers + serialiser core + the routing test; no device shell. Built from the
# bundle's own objects for ARCH and run under `arch -$(ARCH)`, as the other checks, so its x86_64
# branches run on an Apple-silicon Mac too, and its arm64 ones in the arm64 pass.

SHELL_TESTSRCS = tests/shell_tests.mm tests/protocol_tests.mm tests/archive_tests.mm \
	tests/resource_tests.mm tests/queue_tests.mm \
	tests/create_tests.mm tests/known_pipeline_tests.mm tests/descriptor_tests.mm tests/draw_copy_tests.mm \
	tests/icb_tests.mm tests/gl_tests.mm \
	tests/gl_store_tests.mm tests/cl_mode_tests.mm tests/residency_tests.mm tests/files_tests.mm \
	tests/pool_less_tests.mm

# The wire's ops, a WIRE_OP(name) line each, for the test that wants a row for every one
# (test_each_op_s_words).
WIRE_OPS = $(BUILD)/wire_ops.inc
$(WIRE_OPS): $(WIRE_H) $(MK)
	@mkdir -p $(@D)
	sed -nE '/ RGFX_OP_(GROUP_|BODY_OFFSET)/d; s/^#define (RGFX_OP_[A-Z0-9_]+) [0-9]+$$/WIRE_OP(\1)/p' \
		$< > $@

$(SHELL_TESTBIN): $(CORE_OBJ_ARCH) $(WRAP_OBJ_ARCH) $(SHELL_TESTSRCS) $(HEADERS) $(TESTHEADERS) \
	$(WIRE_OPS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) $(PROTOCOL_QUIET) -I tests -I $(BUILD) \
		$(CORE_OBJ_ARCH) $(WRAP_OBJ_ARCH) $(SHELL_TESTSRCS) $(FRAMEWORKS) -framework CoreVideo -o $@

# A Core Image kernel library, compiled from tests/ci_kernel.metal for the shell tests' extern
# functions; built here, never committed. Built for macOS 14 and Metal 3.1: a guest's Metal on
# macOS 26 refuses the macOS 27 SDK's default language version and deployment target.
CI_KERNEL = $(BUILD)/ci_kernel.metallib

$(CI_KERNEL): tests/ci_kernel.metal $(MK)
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -fcikernel -std=metal3.1 -mmacosx-version-min=14.0 \
		tests/ci_kernel.metal -o $(BUILD)/ci_kernel.air
	xcrun -sdk macosx metallib -cikernel $(BUILD)/ci_kernel.air -o $@

# The stitchable functions of tests/stitchable.metal, for the shell tests' stitched library.
$(eval $(call METALLIB,stitchable,tests,metal3.1,14.0))

# The stitchable functions of tests/stitch_constants.metal, specialised by constant values before
# the shell tests stitch them.
$(eval $(call METALLIB,stitch_constants,tests,metal3.1,14.0))

# A committed .metallib of our own (tests/shaders), which the shell tests read at URLs of each form
# as the device's newLibraryWithURL:error: reads them.
LIBRARY_FILE = ../../tests/shaders/compute_add.metallib

# The post-tessellation vertex functions of tests/patch.metal, for the shell tests' patch answers.
$(eval $(call METALLIB,patch,tests,metal3.1,14.0))

# The [[stage_in]] kernels of tests/stage_in_oracle.metal, against which the shell tests run a GL
# kernel made one under a stage input descriptor on this Mac's GPU.
$(eval $(call METALLIB,stage_in_oracle,tests,metal3.1,14.0))

# --- the AIR argument reader's check (x86_64, Rosetta) ------------------------
# The reader (src/RgfxAirArguments.*) over a .metallib Apple's Metal compiler builds here from
# tests/air_arguments.metal, never committed; its function constants against the library's CNST
# tags (src/RgfxFunctionConstants.*). AIR_MODULE is the compiler's module of every function of the
# source, which `metallib` splits into the library's one module a function: the reader's answers
# for a module of several entry points.
$(eval $(call METALLIB,air_arguments,tests,metal3.1,14.0))
AIR_MODULE = $(BUILD)/air_arguments.air
# The same library built for macOS 26, whose functions Metal's library reflection answers
# (tests/protocol_tests.mm, test_argument_encoders_of_bindings).
AIR_REFLECTED = $(BUILD)/air_arguments_reflected.metallib

$(AIR_REFLECTED): tests/air_arguments.metal $(MK)
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=26.0 tests/air_arguments.metal -o $@

# Pipelines' reflection (src/RgfxPipelineReflection.*) over the oracle probe's library
# (tools/oracle/oracle_reflection.metal), built for macOS 26 and Metal 3.0 as build.sh builds it,
# whose pipelines' reflection the x86 Macs' answers were measured over; never committed.
$(eval $(call METALLIB,oracle_reflection,tools/oracle,metal3.0,26.0))

# The overlapping arguments' functions of the oracle probe oracle_overlap
# (tools/oracle/oracle_overlap.metal), built for macOS 26 and Metal 3.0 as build.sh builds it, whose
# specialisations the x86 Macs' and the M3 Max's answers were measured over; never committed.
$(eval $(call METALLIB,oracle_overlap,tools/oracle,metal3.0,26.0))

# The stage input attributes' functions of the oracle probe oracle_fnreflect
# (tools/oracle/oracle_fnreflect.metal), built for macOS 26 and Metal 3.0 as build.sh builds it, whose
# functions' attributes the x86 Macs' and the M3 Max's answers were measured over, and the shell
# tests' own (tests/stage_attributes.metal); never committed.
$(eval $(call METALLIB,oracle_fnreflect,tools/oracle,metal3.0,26.0))
$(eval $(call METALLIB,stage_attributes,tests,metal3.1,14.0))

# The shell tests' functions of arguments under function constants (tests/predicated_arguments.metal),
# built for macOS 26 and Metal 3.0 as the oracle probe that measured them was; never committed.
$(eval $(call METALLIB,predicated_arguments,tests,metal3.0,26.0))

# The shell tests' functions of arguments at locations function constants give
# (tests/undecided_locations.metal), built for macOS 26 and Metal 3.0; never committed.
$(eval $(call METALLIB,undecided_locations,tests,metal3.0,26.0))

# The library of pipeline_reflection_check's c_atomic_texture case, of a language Metal 3.0 has not
# (tools/oracle/oracle_reflection_31.metal); never committed.
$(eval $(call METALLIB,oracle_reflection_31,tools/oracle,metal3.1,26.0))

# The library of its c_width case, of the last language that gives [[thread_execution_width]] an AIR
# kind of its own (tools/oracle/oracle_reflection_24.metal); never committed.
$(eval $(call METALLIB,oracle_reflection_24,tools/oracle,macos-metal2.4,12.0))

# The library of its c_ab_depth case (tools/oracle/oracle_bundle_ds.metal), of the first language
# whose argument buffers hold a depth/stencil state that this toolchain has; never committed.
ORACLE_BUNDLE_DS_LIB = $(BUILD)/oracle_bundle_ds.metallib

$(ORACLE_BUNDLE_DS_LIB): tools/oracle/oracle_bundle_ds.metal $(MK)
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -std=metal3.2 -mmacosx-version-min=26.0 $< -o $@ 2> /dev/null || \
		xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 $< -o $@

# The same reader over modules built for macOS 10.12, of LLVM 3.5's metadata nodes
# (tests/air_arguments_old.metal).
$(eval $(call METALLIB,air_arguments_old,tests,macos-metal1.2,10.12))

# The same reader, and pipelines' reflection, over modules built for macOS 11, whose AIR names no
# air.address_space on a buffer argument (tests/air_arguments_11.metal).
$(eval $(call METALLIB,air_arguments_11,tests,macos-metal2.3,11.0))

# The same reader over functions that reach bindings their program names at its own scope, which
# Metal takes from 3.2 on (tests/program_scope.metal), and the shell tests' writes of a surface so.
$(eval $(call METALLIB,program_scope,tests,metal3.2,15.0))

# The shell tests' functions of [[user_annotation]] (tests/annotations.metal), which Metal takes from
# 4.0 on.
$(eval $(call METALLIB,annotations,tests,metal4.0,26.0))

# The repo's committed metallibs, which Apple's compiler built from our own sources: the reader
# finds every function of them (tests/air_arguments_test.cpp).
COMMITTED_METALLIBS = ../../tests/suite/fixtures/shaders:../../crates/reims-vgpu-vulkan/metallibs

AIR_TESTOBJS = $(BUILD)/obj/$(ARCH)/core/RgfxAirArguments.o \
	$(BUILD)/obj/$(ARCH)/core/RgfxFunctionConstants.o

$(AIR_TESTBIN): $(AIR_TESTOBJS) tests/air_arguments_test.cpp $(HEADERS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(AIR_TESTOBJS) tests/air_arguments_test.cpp -o $@

# --- the device's base-class check (x86_64, Rosetta) --------------------------
# Loads the bundle and checks, at run time, that every creator of the device's base classes is
# answered by the device or listed as left to the base (tests/inherited_tests.mm).

$(INHERIT_TESTBIN): tests/inherited_tests.mm $(GODOT_CALLER) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) tests/inherited_tests.mm -framework Foundation \
		-o $@

# The image it loads in place of a Godot game's executable.
$(GODOT_CALLER): tests/godot_caller.mm $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) -dynamiclib tests/godot_caller.mm \
		-framework Foundation -o $@

# --- the protocol members' check (x86_64, Rosetta) ----------------------------
# Loads the bundle and checks every member of every Metal protocol its classes adopt, with each
# one's SPI counterpart and the members only older guests' protocols carry
# (tests/protocol_members_releases.txt), against the register tests/protocol_members.txt,
# reading the members' bodies from src/: a member the
# register does not list, or one listed as carried out whose body does nothing or answers a
# constant, fails (tests/protocol_members_tests.mm).

$(MEMBERS_TESTBIN): tests/protocol_members_tests.mm $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) tests/protocol_members_tests.mm \
		-framework Foundation -o $@

# --- the device inside Metal's developer tools (x86_64, Rosetta) --------------
# Loads the bundle, has this Mac's Metal make its device in place of the Mac's own, over a stand-in
# for the kext and the host, and runs an app's workload with Metal's API validation layer on, and
# with its GPU capture layer (tests/metal_tools_tests.mm): a member a layer needs that the bundle's
# objects lack, or answer otherwise than Metal's, fails here. It needs a Mac with a Metal device,
# and runs no GPU work.

# The stages of the mesh pipeline whose creates its case `refusals` has refused; never committed.
$(eval $(call METALLIB,pipeline_refusals,tests,metal3.1,14.0))

$(TOOLS_TESTBIN): $(CORE_OBJ_ARCH) tests/metal_tools_tests.mm $(HEADERS) $(TESTHEADERS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) -I tests $(CORE_OBJ_ARCH) \
		tests/metal_tools_tests.mm $(FRAMEWORKS) -o $@

# --- the video driver's H.264 parameter-set check (x86_64, Rosetta) ----------

$(VIDEO_TESTBIN): $(BUILD)/obj/$(ARCH)/core/RgfxVideoH264.o tests/video_h264_tests.cpp \
	tests/video_h264_cases.hpp $(HEADERS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) -I tests $(BUILD)/obj/$(ARCH)/core/RgfxVideoH264.o \
		tests/video_h264_tests.cpp -o $@

# --- the video driver's HEVC parameter-set check (x86_64, Rosetta) ----------

$(VIDEO_H265_TESTBIN): $(BUILD)/obj/$(ARCH)/core/RgfxVideoH265.o tests/video_h265_tests.cpp \
	tests/video_h265_cases.hpp $(HEADERS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) -I tests $(BUILD)/obj/$(ARCH)/core/RgfxVideoH265.o \
		tests/video_h265_tests.cpp -o $@

# --- the video driver's entry points over a stand-in for the host's sessions (x86_64, Rosetta) ----
# The driver logs through the bundle's log object (src/RgfxLog.cpp).

VIDEO_DRIVER_TESTOBJS = $(VIDEO_OBJ_ARCH) $(BUILD)/obj/$(ARCH)/core/RgfxLog.o

$(VIDEO_DRIVER_TESTBIN): $(VIDEO_DRIVER_TESTOBJS) tests/video_driver_tests.cpp $(HEADERS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) -I tests $(VIDEO_DRIVER_TESTOBJS) tests/video_driver_tests.cpp \
		-framework IOSurface -framework CoreFoundation -o $@

# The libraries the AIR reader's check and the shell's read.
TEST_LIBS = $(CI_KERNEL) $(AIR_REFLECTED) $(patsubst %,$(BUILD)/%.metallib,air_arguments \
	air_arguments_old air_arguments_11 oracle_reflection oracle_overlap oracle_fnreflect \
	stage_attributes predicated_arguments undecided_locations stitchable stitch_constants patch \
	stage_in_oracle oracle_bundle_ds program_scope annotations pipeline_refusals)

test: $(SER_TESTBIN) $(AIR_TESTBIN) $(SHELL_TESTBIN) $(TEST_LIBS) $(INHERIT_TESTBIN) \
	$(MEMBERS_TESTBIN) $(TOOLS_TESTBIN) $(VIDEO_TESTBIN) $(VIDEO_H265_TESTBIN) $(VIDEO_DRIVER_TESTBIN) \
	$(BUNDLEBIN)
	bash tests/bundle_exit_check.sh $(BUNDLEBIN) $(CORE_OBJ_ARCH) $(SHELL_OBJ_ARCH) $(VIDEO_OBJ_ARCH)
	arch -$(ARCH) $(SER_TESTBIN)
	RGFX_AIR_ARGUMENTS=$(BUILD)/air_arguments.metallib RGFX_AIR_MODULE=$(AIR_MODULE) \
		RGFX_AIR_ARGUMENTS_OLD=$(BUILD)/air_arguments_old.metallib \
		RGFX_AIR_ARGUMENTS_11=$(BUILD)/air_arguments_11.metallib \
		RGFX_PROGRAM_SCOPE=$(BUILD)/program_scope.metallib \
		RGFX_ORACLE_REFLECTION=$(BUILD)/oracle_reflection.metallib \
		RGFX_COMMITTED_METALLIBS=$(COMMITTED_METALLIBS) arch -$(ARCH) $(AIR_TESTBIN)
	RGFX_CI_KERNEL=$(CI_KERNEL) RGFX_STITCHABLE=$(BUILD)/stitchable.metallib \
		RGFX_STITCH_CONSTANTS=$(BUILD)/stitch_constants.metallib \
		RGFX_AIR_ARGUMENTS=$(BUILD)/air_arguments.metallib \
		RGFX_AIR_ARGUMENTS_11=$(BUILD)/air_arguments_11.metallib \
		RGFX_PROGRAM_SCOPE=$(BUILD)/program_scope.metallib \
		RGFX_ANNOTATIONS=$(BUILD)/annotations.metallib \
		RGFX_LIBRARY_FILE=$(LIBRARY_FILE) RGFX_AIR_REFLECTED=$(AIR_REFLECTED) \
		RGFX_ORACLE_REFLECTION=$(BUILD)/oracle_reflection.metallib \
		RGFX_PATCH=$(BUILD)/patch.metallib RGFX_ORACLE_OVERLAP=$(BUILD)/oracle_overlap.metallib \
		RGFX_STAGE_IN_ORACLE=$(BUILD)/stage_in_oracle.metallib \
		RGFX_ORACLE_FNREFLECT=$(BUILD)/oracle_fnreflect.metallib \
		RGFX_STAGE_ATTRIBUTES=$(BUILD)/stage_attributes.metallib \
		RGFX_STAGE_ATTRIBUTES_SRC=tests/stage_attributes.metal \
		RGFX_PREDICATED_ARGUMENTS=$(BUILD)/predicated_arguments.metallib \
		RGFX_UNDECIDED_LOCATIONS=$(BUILD)/undecided_locations.metallib \
		RGFX_ORACLE_BUNDLE_DS=$(ORACLE_BUNDLE_DS_LIB) \
		RGFX_ORACLE_FNREFLECT_SRC=tools/oracle/oracle_fnreflect.metal \
		RGFX_GL_LOWERING_DIGEST=$(GL_LOWERING_DIGEST) \
		arch -$(ARCH) $(SHELL_TESTBIN)
	arch -$(ARCH) $(INHERIT_TESTBIN) $(BUNDLEBIN) $(GODOT_CALLER)
	arch -$(ARCH) $(MEMBERS_TESTBIN) $(BUNDLEBIN) tests/protocol_members.txt \
		tests/protocol_members_releases.txt src
	RGFX_PIPELINE_REFUSALS=$(BUILD)/pipeline_refusals.metallib \
		arch -$(ARCH) $(TOOLS_TESTBIN) $(BUNDLEBIN) ../../tests/shaders
	arch -$(ARCH) $(VIDEO_TESTBIN)
	arch -$(ARCH) $(VIDEO_H265_TESTBIN)
	arch -$(ARCH) $(VIDEO_DRIVER_TESTBIN)
	bash tests/bundle_files_check.sh $(BUNDLEBIN)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) -MM $(filter %.cpp,$(GL_LOWERING_SRCS)) | \
		bash tests/gl_lowering_sources_check.sh $(GL_LOWERING_SRCS)
	bash tests/bundle_sync_check.sh $(BUNDLEBIN) src
	bash tests/bundle_log_check.sh $(BUNDLEBIN) Info.plist src/RgfxLog.hpp
	bash tests/kext_message_check.sh src
	python3 -I -B tests/bundle_autorelease_check.py --sources src $(BUNDLEBIN)
	python3 -I -B tests/copy_reserve_check.py src

# The bundle's reads through a pointer into an object, in the built bundle of ARCH alone
# (tests/bundle_autorelease_check.py): `make -C .. test` runs it for arm64e, the arm64 guests'
# system processes' arch, whose build no check here runs.
autorelease-check: $(BUNDLEBIN)
	python3 -I -B tests/bundle_autorelease_check.py $(BUNDLEBIN)

# --- the guest's correctness sweep (tools/sweep; sweep.m says what it checks) ----------------
# One binary for ARCH (x86_64, the guest's; ARCH=arm64 for an Apple-silicon Mac), run in a guest
# or on a Mac, never in `make test`: it needs the system frameworks on a real device.
SWEEP_SRCS = $(wildcard tools/sweep/*.m)
SWEEP_FW   = -framework Foundation -framework CoreGraphics -framework ImageIO -framework Metal \
	-framework MetalPerformanceShaders -framework CoreImage -framework AVFoundation \
	-framework CoreMedia -framework CoreVideo -framework VideoToolbox -framework Accelerate \
	-framework QuartzCore
SWEEPBIN   = $(BUILD)/sweep-$(ARCH)

sweep: $(SWEEPBIN)

$(SWEEPBIN): $(SWEEP_SRCS) $(wildcard tools/sweep/*.h) $(MK)
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter $(SWEEP_SRCS) $(SWEEP_FW) -o $@

# --- the probes and benchmarks of one source file -------------------------------------------------
# One binary for ARCH each (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon
# Mac), run on a real device, never in `make test`. Each source's header says what it measures.
# $(call TOOL,target,source,frameworks[,oldest macOS, else 14.0]): build/NAME-ARCH, NAME the source's.
define TOOL
$(1): $(BUILD)/$(basename $(notdir $(2)))-$(ARCH)
$(BUILD)/$(basename $(notdir $(2)))-$(ARCH): $(2) tools/probe_common.h $(MK)
	@mkdir -p $$(@D)
	$(if $(filter %.mm,$(2)),$(CXX) -std=c++17,xcrun clang) -arch $(ARCH) -isysroot $$(SDK) \
		-mmacosx-version-min=$(or $(4),14.0) -fobjc-arc -O2 -Wall -Wextra -Werror \
		-Wno-unused-parameter $$< $(addprefix -framework ,$(3)) -o $$@
.PHONY: $(1)
endef
$(eval $(call TOOL,bench,tools/bench/bench.m,Foundation Metal MetalPerformanceShaders QuartzCore AppKit))
$(eval $(call TOOL,res,tools/res/res.m,Foundation Metal IOSurface))
$(eval $(call TOOL,submit-probe,tools/submit_probe.m,Foundation Metal))
$(eval $(call TOOL,upload-probe,tools/upload_probe.m,Foundation Metal))
$(eval $(call TOOL,managed-loop,tools/managed_loop.mm,Foundation Metal))
$(eval $(call TOOL,shtex-probe,tools/shtex_probe.m,Foundation Metal IOSurface))
$(eval $(call TOOL,icb-probe,tools/icb_probe.m,Foundation Metal IOSurface))
$(eval $(call TOOL,encode-probe,tools/encode_probe.m,Foundation Metal))
$(eval $(call TOOL,residency-probe,tools/residency_probe.m,Foundation Metal,15.0))
# Built for macOS 11, the oldest guest's.
$(eval $(call TOOL,refused-probe,tools/refused_probe.mm,Foundation Metal,11.0))
$(eval $(call TOOL,encoder-list,tools/encoder_list.m,Foundation CoreMedia CoreVideo VideoToolbox,11.0))

# --- the shader and pipeline costs (tools/pipelines; pipelines.m says what each case measures) --
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`. Its source compiles in (pipelines_source.h, from
# pipelines.metal) for newLibraryWithSource:, and into PIPELINES_LIBS metallibs, one nonce each,
# for newLibraryWithData:. Their nonces come from PIPELINES_SEED (default: the build's clock), so
# a new build's metallibs are new to every cache. Built for macOS 14 and Metal 3.0, which a
# guest's Metal on macOS 26 takes.
PIPELINESBIN  = $(BUILD)/pipelines-$(ARCH)
PIPELINES_LIBDIR = $(BUILD)/pipelines-metallibs
PIPELINES_LIBS = 8
PIPELINES_SEED ?= $(shell expr $$(date +%s) % 1000000 + 1000000)

pipelines: $(PIPELINESBIN) $(PIPELINES_LIBDIR)/stamp

$(BUILD)/pipelines_source.h: tools/pipelines/pipelines.metal $(MK)
	@mkdir -p $(@D)
	cd tools/pipelines && xxd -i -n pipelines_metal pipelines.metal > ../../$@

$(PIPELINESBIN): tools/pipelines/pipelines.m tools/probe_common.h $(BUILD)/pipelines_source.h $(MK)
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter -I $(BUILD) tools/pipelines/pipelines.m \
		-framework Foundation -framework Metal -o $@

$(PIPELINES_LIBDIR)/stamp: tools/pipelines/pipelines.metal $(MK)
	@mkdir -p $(@D)
	rm -f $(@D)/pipelines-*.metallib $(@D)/*.air
	for i in $$(seq 0 $$(($(PIPELINES_LIBS) - 1))); do \
		n=$$(( $(PIPELINES_SEED) * 16 + i )); \
		xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=14.0 -DRGFX_NONCE=$${n}u \
			tools/pipelines/pipelines.metal -o $(@D)/p$$i.air && \
		xcrun -sdk macosx metallib $(@D)/p$$i.air -o $(@D)/pipelines-$$(printf %02d $$i).metallib || exit 1; \
	done
	rm -f $(@D)/*.air
	echo $(PIPELINES_SEED) > $@

# --- the stitchable reflection's check against Metal's own (tools/reflection_check.mm) ---------
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`: it compares with Metal's own compiler's answers.
# Its library is the AIR reader's, air_arguments.
REFLECTBIN = $(BUILD)/reflection_check-$(ARCH)

reflection-check: $(REFLECTBIN) $(BUILD)/air_arguments.metallib

$(REFLECTBIN): tools/reflection_check.mm src/RgfxReflection.mm src/RgfxAirArguments.cpp $(HEADERS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) -mmacosx-version-min=14.0 -x objective-c++ \
		tools/reflection_check.mm src/RgfxReflection.mm -x c++ src/RgfxAirArguments.cpp \
		-framework Foundation -framework Metal -o $@

# --- pipelines' reflection's check against Metal's own (tools/pipeline_reflection_check.mm) ------
# As reflection-check: one binary for ARCH, run on a real device (an x86 Mac's: the answers the
# bundle's are of), never in `make test`. Its libraries are oracle_reflection and its cases' own.
PIPEREFLECTBIN = $(BUILD)/pipeline_reflection_check-$(ARCH)

pipeline-reflection-check: $(PIPEREFLECTBIN) $(BUILD)/oracle_reflection.metallib \
	$(BUILD)/oracle_reflection_31.metallib $(BUILD)/oracle_reflection_24.metallib \
	$(ORACLE_BUNDLE_DS_LIB) $(BUILD)/program_scope.metallib $(BUILD)/annotations.metallib

$(PIPEREFLECTBIN): tools/pipeline_reflection_check.mm tools/oracle/oracle_walk.h src/RgfxPipelineReflection.mm \
	src/RgfxAirArguments.cpp $(HEADERS) $(MK)
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) -I tools -mmacosx-version-min=26.0 -x objective-c++ \
		tools/pipeline_reflection_check.mm src/RgfxPipelineReflection.mm -x c++ src/RgfxAirArguments.cpp \
		-framework Foundation -framework Metal -o $@

.PHONY: test autorelease-check sweep pipelines reflection-check pipeline-reflection-check
