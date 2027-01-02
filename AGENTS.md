# Working on this repository

This repository builds `libreims_vgpu`, a Rust library that is the host
side of the reims-graphics device (PCI 1234:5247), the GPU our own guest
drivers drive in x86-64 macOS guests:
- the library and its C API, `reims_vgpu.h`, which `cargo xtask dist`
  writes into its dist tree with a pkg-config package;
- the guest's side (`guest/`): our kexts, their loader and the Metal bundle,
  which reims-ctl adds to an x86-64 VM's OpenCore image as a prebuilt set,
  and their arm64e builds, a second prebuilt set that Ambrosia's config
  bundle adds to an arm64 VM's kernel collection. They are to work on every
  x86-64 macOS release from 11.0 to 26's last, and on the arm64 releases
  Ambrosia boots, from macOS 14 (arm64 macOS 11 to 13 are not supported for
  now);
- the option ROM (`firmware/`), the device's UEFI driver in C, which an
  x86-64 guest's firmware runs, and its driver module for Ambrosia
  (`firmware/ambrosia`), which gives an arm64 guest's firmware an early
  console on the device;
- QEMU's `reims-graphics-pci` (`vendor/qemu`), in C on that API, which finds
  the library through pkg-config and links it statically;
- `reims-ctl` (`crates/reims-ctl`), the VM manager users run.

The guest's Metal bundle serialises its Metal calls onto the device's rings,
and the library carries them out on the host's GPU, on the Vulkan platform
(`crates/reims-vgpu-vulkan`), over metal2vulkan's Metal-shaped runtime,
metal2vulkan-runtime, on Vulkan on Linux, Windows and macOS hosts: on a Mac over
Mesa's KosmicKrisp from Homebrew's `mesa`, Vulkan rather than Metal, and
not MoltenVK, which rt's floor refuses. x86-64 VMs run on Linux and Windows
hosts, and arm64 VMs on Ambrosia
under HVF on arm64 Macs, KVM on arm64 Linux, and on x86-64 Linux and Windows
on Rootstock where it can run them, else under TCG. Windows
is tested on homelab-mac-mini-2018.
The device's video decodes run on the host's VA-API or NVDEC.

[README.md](README.md) says what the project is, and
[docs/development.md](docs/development.md) how it is laid out. This file
covers what holds the code, how to check a change, and the rules for
changing it. [docs/architecture.md](docs/architecture.md) describes the
code, [docs/graphics-kext/design.md](docs/graphics-kext/design.md) the
device and its protocol, and [docs/conventions.md](docs/conventions.md) the
conventions the code follows.

**The codebase is its own reference.** Its unit tests record what it does.
Every landing passes the checks a landing runs ("Checking a change"), and
what GitHub's CI or the Windows host finds after it is mended at once.

## Start here

```sh
make                # the library in its dist tree (cargo xtask dist), target/dist-vulkan:
                    # libreims_vgpu.a, reims_vgpu.h and reims-vgpu.pc
make qemu           # then QEMU's qemu-system-x86_64 with reims-graphics-pci, in build/qemu
cargo xtask check   # lints, rustfmt, clippy and every test (Checking a change)
```

The Makefile's header lists every target.
[docs/development.md](docs/development.md) lists the requirements.

## Where things are

| what | where |
|---|---|
| the Cargo workspace: nine crates and `xtask` | `Cargo.toml`, `crates/`, `xtask/` |
| `reims-ctl`, the VM manager users run, and its installer | `crates/reims-ctl` (a workspace of its own, linking nothing of the library), `scripts/install-ctl.sh`, and on Windows `scripts/install.ps1`, which runs it in MSYS2's CLANG64 shell; `scripts/get.sh` and `scripts/get.ps1` download a release instead; reims-util, which it runs to make an x86-64 VM's OpenCore image and download its installer, is pinned in `crates/reims-ctl/src/reims_util.rs` |
| `reims-ctl-gui`, reims-ctl's desktop interface, drawn on the CPU | `crates/reims-ctl-gui` (a workspace of its own), which shows what `crates/reims-ctl/src/tui/desktop.rs` gives it: the terminal interface's own state, forms and questions |
| the C API | `crates/reims-vgpu-c/include/reims_vgpu.h`, specified in [docs/api.md](docs/api.md) |
| the device: its wire, rings and transport | `crates/reims-vgpu-graphics`, whose `include/reims_graphics_wire.h` the guest's kexts and the option ROM compile; its design and protocol are [docs/graphics-kext](docs/graphics-kext) |
| the device over the platform: the Metal-call decoder, the display and its window, the host's read-back | `crates/reims-vgpu/src/graphics.rs` and `graphics/` |
| the display's shaders | `crates/reims-vgpu-vulkan/src/gpu/shaders.metal` |
| the Vulkan platform | `crates/reims-vgpu-vulkan`'s `RtPlatform` (`src/rt_platform.rs`, `src/rt_platform/`), over metal2vulkan's runtime, metal2vulkan-runtime, at the commit of its public repository `Cargo.toml` names; where its answers can differ from Metal's, and what it has not built or rt refuses, is [docs/accuracy-ledger.md](docs/accuracy-ledger.md) |
| core: the platform traits, the runtime, raises and deaths, the guest's RAM, the testkit | `crates/reims-vgpu-vulkan/src/core.rs` and `core/`, the Vulkan crate's module `core`; the testkit is its `testkit` feature |
| the Vulkan platform's metallibs, which every build copies, but a Mac's where a shader's source changed since | `crates/reims-vgpu-vulkan/metallibs`, written on a Mac by `cargo xtask metallibs` (docs/development.md, "Building") |
| a display's own window, and the register of what it does | `crates/reims-vgpu-window`, its `features.md` and its manual walk on macOS, `scripts/internal/walk_window_macos.sh`; the wiring is `crates/reims-vgpu/src/window.rs` |
| the reims-graphics device's video on the host, on NVDEC or VA-API, and on a Mac on VideoToolbox | `crates/reims-vgpu-video`, in modules: `core` (what the arms share: their runtime, locks, a guest surface's memory and bounded waits), `codec` (the codecs above the hardware), and on Linux `vaapi` and `nvidia`, on Windows `vaapi` and on macOS `videotoolbox` (the hardware's); its subcrate `conformance` is the test streams' readers and writers; the arms are reims-vgpu's `crates/reims-vgpu/src/graphics/{nvidia,vaapi,videotoolbox,video_choice,video_host}.rs`, on the runtime in `crates/reims-vgpu/src/video/runtime.rs` |
| the video docs | [docs/video](docs/video): `devices.md` is what the device answers and what a decode does, `backends.md` the arms, the crate and the conformance suite (`crates/reims-vgpu-video/tools/h264-check.sh` and `hevc-check.sh`), `core.md`, `vaapi.md` and `nvidia.md` its modules, `hand-overs.md` every point where one API writes a picture and another reads it, with its wait and test, `bugs.md` what is wrong or put off |
| the guest's kexts, loader and Metal bundle | `guest/`, the prebuilt set reims-ctl carries, `guest/prebuilt`, and the arm64e set Ambrosia's config bundle takes, `guest/prebuilt-arm64e` |
| the dist tree QEMU links | `xtask/src/dist.rs` (`cargo xtask dist`) |
| the option ROM reims-ctl gives the device | `firmware/`, and the prebuilt ROM, `firmware/prebuilt/ReimsGraphics.rom`, described in [docs/architecture.md](docs/architecture.md) section 11.4 |
| the device's driver module for Ambrosia, the arm64 guests' firmware | `firmware/ambrosia`, described in [docs/architecture.md](docs/architecture.md) section 11.5; how a guest boots with it is [docs/qemu.md](docs/qemu.md), "arm64 guests" |
| `cargo xtask` | `xtask/` |
| the tests' metallibs and their sources | `tests/shaders` (`tests/suite/fixtures/shaders` links to it, for `guest/bundle`'s build and tools) |
| QEMU and VM boots | `vendor/qemu`, `vendor/qemu/hw/display/reims-graphics-pci.c`, [docs/qemu.md](docs/qemu.md) |
| the architecture | [docs/architecture.md](docs/architecture.md) |
| traps that tests, reviews and boots caught | [docs/lessons.md](docs/lessons.md) |
| measured platform facts | the docs of the modules that rely on them |

## The contract

The guest's kexts and Metal bundle speak the device's protocol
([docs/graphics-kext/design.md](docs/graphics-kext/design.md)), and the
host drives the library through its C API, as QEMU's `reims-graphics-pci`
does. What the guest and the host observe is the contract, in its order:
- C API results: every status, returned value and refusal;
- host callbacks, with their arguments and their order, on the threads the
  header names for each ([docs/api.md](docs/api.md) section 5);
- guest memory and MMIO reads, and what the device writes into its region:
  its rings' messages and events;
- interrupts, and their order relative to guest-visible writes;
- the display's frames, pixels, modes and the cursor;
- GPU results: what documented Metal lets the guest observe, with Metal's
  answer the reference. Arithmetic and value answers (float/half maths, NaN
  bits, rounding, texel and colour conversion, filtering) are the device's
  own, and an operation whose answer can differ from Metal's carries a
  static note. Undocumented or undefined Metal behaviour is not emulated,
  with one exception: behaviour that the guest's own frameworks
  demonstrably rely on, shown by a guest-visible failure, counts as
  observable. It is kept, with a replay snippet or test that pins it;
- every value that reaches the guest: object IDs, GPU addresses, resource
  indices and numbering;
- where a run dies or hangs.

An effect that shows at the API only under a race, a mid-operation release
or exhaustion is still part of it.

**What is free**: which library thread runs what where the header names no
thread, internal locking, the retention machinery (autorelease pools,
retains) where the order of releases the host sees is unchanged, Metal's
internal call order where no result or guest-visible value changes, and
diagnostics (log lines and their targets, thread and queue names, Metal
labels, crash messages, signals).

**The C API is ours, and so is its host.** QEMU's `reims-graphics-pci`, in
this repository, is the API's one host: a change to the API lands with
QEMU's side of it, and a VM boot checks the two together. `cargo xtask
header --check` keeps the committed header equal to cbindgen's output.

## Checking a change

Before a check, say which decision its result changes for this diff. If none,
don't run it. The table has those a landing runs here
(`scripts/internal/land.py` works them out from the changed paths): that it
compiles, clippy, the tests of what changed, each once on one machine, and what
GitHub's runners cannot do. **GitHub's CI runs the rest after the push**: the
library's tests that need no GPU on Linux, macOS and Windows, its device tests
on lavapipe, all of reims-ctl's tests on the three, the Mac's rustdoc, the guest's
tests, and QEMU's build and tests ([docs/development.md](docs/development.md), "CI"). A
red run there is mended forward at once, before the next landing. Measured on
the M3 Max on 2026-11-20, the workspace's tests take 13 s of GPU time after
their build (`cargo nextest run --workspace`, 2260 tests).

| the change touches | check it with |
|---|---|
| the library (`crates/reims-vgpu*`), the C API or its header | while the change is being made, `cargo xtask check --since development`, which lints and tests only the crates it reaches; for its landing, `cargo xtask check --lints` and rustdoc, as GitHub's CI runs it, on Linux, and `scripts/internal/mac-lints.sh library` where a file of the Mac's own changes; where a crate whose tests make a GPU device changes (`reims-vgpu`, `-vulkan`, `-c`, `-graphics`, `-video`), the workspace's tests on a GPU of each kind, AMD, NVIDIA, Intel and the Mac's, there but for those that open a window (`scripts/internal/test-archive.sh`, `mac-tests.sh`); after the push, but for a change to `-video` alone, those that make an rt device once more, one at a time on an empty machine, from the card's lowest clock (`tests-at-rest`) |
| what the Vulkan platform ends the process on, or what device info, GPU families or feature queries answer | the library's checks; before it lands, a cold boot of each guest the change can reach (1) |
| a `.metal` source of the Vulkan crate, `shaders.metal` among them | `cargo xtask metallibs` on a Mac, committing the metallibs it writes with the change; then the library's checks |
| the video crate (`crates/reims-vgpu-video`), or its arms in `reims-vgpu` | the library's checks; both crates' ignored tests of the arms on an AMD, an Intel and an NVIDIA card (2); where the `vaapi` module's decoders change, the conformance suite, `crates/reims-vgpu-video/tools/h264-check.sh` and `hevc-check.sh`, on a VA-API host (2); where the `videotoolbox` module or its arm changes, `crates/reims-vgpu-video/tools/vt-check.sh` on a Mac (3) |
| Windows-only code (`cfg(windows)` files) | the library's lints; after the landing, `scripts/internal/windows-tests.sh -p <crate>` for the crate's tests on homelab-mac-mini-2018 (4) |
| `xtask/` | the library's lints; `cargo nextest run -p xtask` |
| `crates/reims-ctl`, `crates/reims-ctl-gui` or `crates/reims-restore` | `scripts/internal/mac-lints.sh ctl` and the tests of the modules it touches, on one Linux host (5); after the landing, where the change is to the QEMU command reims-ctl builds, or to `scripts/install-ctl.sh` or `scripts/install.ps1`, an install and a VM boot on each kind of host it touches |
| a file elsewhere that reims-ctl's sources name (one of `scripts/`, some docs) | the tests of the modules that name it (5) |
| `guest/` (kext, bundle, rgfxgate, loader) | GitHub's CI, `make -C guest test` (6); where a source the sets are built from changes, `make -C guest prebuilt` and `make -C guest prebuilt-arm64e`, committing `guest/prebuilt` and `guest/prebuilt-arm64e` with it |
| `firmware/`, the option ROM | `make -C firmware`; where what `ReimsGraphics.rom` is built from changes, `make -C firmware prebuilt` on a Mac, committing the ROM and record it writes (7) |
| `firmware/ambrosia` | `make -C firmware/ambrosia bundle`; where what it does with the device changes, an arm64 guest's boot on Ambrosia with the device and the module ([docs/qemu.md](docs/qemu.md), "arm64 guests") |
| `vendor/qemu` | GitHub's CI, which builds it and starts every command of reims-ctl's on it with the guest standing still; where `hw/display/reims-graphics-pci.c` or what QEMU calls changes, a VM boot, and with it `qtest/reims-graphics-load-test` where the interrupt, a load or the first run does ([docs/lessons.md](docs/lessons.md), [docs/qemu.md](docs/qemu.md)) |
| `README.md` | the library's lints (its length, and its links) |
| other docs | nothing |

The table's notes:
1. "A boot is the only check", below, says why and how.
2. "The video crates' checks", below.
3. `vt-check.sh` checks the hardware decoders against ffmpeg's MD5s.
4. `cargo xtask check` on the Mac or Linux clippy-checks the Windows target,
   and the Linux targets that are not the host's own (arm64 Linux among them,
   where C's `char` is unsigned).
   `windows-tests.sh` runs two potluck jobs on the mini: the build, which
   starts from the mini's kept base build (`MINIBASE=0` builds from
   nothing), then the tests holding its UHD 630 (`--gpu 8086:3e9b`; the
   tests' job peaked at 14.7 to 20.7 GiB of commit charge, and reserves
   26 GiB, or 8 where a filter names the tests).
5. `make check-ctl` runs rustfmt, clippy and rustdoc, the last two for
   `x86_64-pc-windows-gnullvm` too, and then the tests under nextest, in each
   of the three workspaces, `crates/reims-ctl`, `crates/reims-ctl-gui` and
   `crates/reims-restore` (with reims-apfs); `cargo xtask check` reaches none
   of them. `make check-ctl-lints` runs the lints alone, all of them whatever
   failed before, and names those that failed.
   The Windows clippy is the one check that sees a break of their Windows
   build, and needs a MinGW C compiler for ring's build script: on the Mac, Homebrew's `mingw-w64`,
   which the target gives as
   `CC_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-gcc` and
   `AR_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-ar`; where
   `x86_64-w64-mingw32-gcc` is not on the PATH, a Linux host's among them,
   the target says so and fails. `scripts/internal/mac-lints.sh ctl` runs the
   target on Linux for x86-64 and arm64 Linux, Windows and the Mac, with a
   compiler that makes empty objects in the other targets' place, as clippy
   and rustdoc link nothing. The tests are nextest's
   with a filter: `cargo nextest run --manifest-path
   crates/reims-ctl/Cargo.toml -E 'test(/^usb::/)'` for `src/usb.rs`. Every
   test runs after the push, on GitHub's CI, and a red there is mended forward.
6. On Apple silicon it also runs the bundle's checks a second time for
   arm64, natively, in `guest/bundle/build/arm64` (its x86_64 checks run
   under Rosetta there, and natively on an x86-64 Mac). `make -C guest
   prebuilt-check`, which checks both sets, fails where a set was not
   rewritten with its sources.
7. A change not meant to alter what the guest's firmware sees keeps the
   ROM's bytes. The ROM is built from its sources, the Makefile and
   `crates/reims-vgpu-graphics/include/reims_graphics_wire.h`.

`cargo xtask check` builds and runs neither QEMU nor the option ROM, and
boots no guest. When a rule here seems to ask for a check the change cannot
affect, say why it is skipped.

The video crates' checks:
- **The Linux tests**, in a potluck job on a host with libva (radeonsi) and
  in one on a host with an NVIDIA GPU, each holding the GPU it tests
  (`--gpu`; "GPU and VM discipline", below), and with no core dumps, since
  the death tests crash on purpose and systemd-coredump keeps each crash:
  ```sh
  ulimit -c 0
  cargo nextest run --workspace --no-fail-fast
  # on the NVIDIA host, the same with --profile nvidia
  # on a Radeon under a kernel older than 7.3.10, with --profile radeon-userptr (docs/testing.md)
  cargo nextest run -p reims-vgpu-video --run-ignored only -E 'test(/^vaapi::/)'   # the VA-API host
  cargo nextest run -p reims-vgpu-video --run-ignored only -E 'test(/^nvidia::/)'  # the NVIDIA host
  ```
  A landing runs the first in the library's checks, and the ignored tests
  of both crates with them, reims-vgpu's of its arms too (`VIDEO_VAAPI` and
  `VIDEO_NVIDIA` in `scripts/internal/land.py`). The ignored tests check
  the bindings against libva's and NVIDIA's headers, and the hardware's own
  answers on the GPU. The NVIDIA host's `nvidia` profile runs at most three
  tests that make a Vulkan device at a time (`.config/nextest.toml`): each
  test process makes a device of its own, up to 16 at once where a QEMU
  makes one, and an RTX 2080 behind a Thunderbolt link, whose BAR1 is
  256 MiB, refuses a new device once the live ones hold too much of it.
- **The conformance suite**, where the `vaapi` module's decoders change:
  `crates/reims-vgpu-video/tools/h264-check.sh NODE` and
  `hevc-check.sh NODE` on each render node
  ([docs/video/backends.md](docs/video/backends.md), "The conformance
  suite"), each in a potluck job holding that node's GPU.


Three tiers:

1. **The loop**, while editing: build, then run only the affected tests
   (`cargo nextest run -p <crate> -E 'test(/<pattern>/)'`). The loop never
   runs clippy, rustfmt or rustdoc.
2. **The task**, once: one commit per task, staging only the task's own
   paths (`git add <new files>`, then `git commit -m ... -- <paths>`), never
   `git add -A` or `git commit -a`. A commit runs no full check.
3. **The landing**, once per batch of finished branches, by whoever lands
   them: `scripts/internal/land.py` freezes one tip, the branches rebased on
   origin's `development`, and runs the checks their changes reach (the
   table) on it. The cheap ones run first (the lints), and the first
   red stops the rest. A failure gets a fix commit on its branch; a later
   fix, or a branch that finishes meanwhile, goes into the next landing, never
   into a frozen tip. A GPU test's failure under load is one only as "GPU and
   VM discipline" says. Nothing runs beyond that for its own sake: no sweep,
   review or confirming run.

- **Wall-clock first, nothing skipped.** Checks run in the background,
  cheapest to fail first (the affected tests, then the lints), and
  stop at the first failure. While a slow run or a boot is in flight, work
  the runs have already shown goes on. Work may be reordered freely; a check
  the change reaches is never skipped, here or on GitHub's CI, a result never
  faked and a comparison never loosened.
- **A boot is the only check of what guests choose.** The unit tests run
  the library's own shaders, and guest shaders are never committed, so they
  do not see which code a guest's frameworks pick from the device's answers,
  nor a death every boot reaches ([docs/lessons.md](docs/lessons.md)). For
  the table's row: first look up each code the change would end the process
  on in the last good boot's logged degradation counts (its last
  `reims-vgpu: degradation counts:` line, [docs/conventions.md](docs/conventions.md)),
  which needs no GPU; then boot each guest cold and fail on any
  `reims-vgpu: fatal` line, and on a guest that restarts by itself, as macOS
  does after a kernel panic ([docs/qemu.md](docs/qemu.md), "Booting a guest to
  check a change"). An
  answer stays as it was until the guests boot with the new one, and each
  exact fix of a death lands with a test of its pattern in a shader of our
  own.

## Working in parallel

- **Each agent works in a worktree of its own**, from its first edit, docs
  included, on a branch of its own. The main checkout is the owner's: agents
  do not edit it, and its `development` follows each landing.
  - Make it with `scripts/internal/new-worktree.sh PATH BRANCH [START]`, not
    `git worktree add`: it adds the worktree from the main checkout, whose
    sparse-checkout settings a new worktree takes. PATH is on
    the lab's network storage; the script refuses one under `~/.cache` or
    `/tmp` ("Conventions").
- **Each worktree builds in its own `target/`**, cargo's default, with no
  `CARGO_TARGET_DIR`, started empty, in the environment of
  `scripts/internal/dev-env.sh`, sourced from the worktree's root before
  each cargo command (`. scripts/internal/dev-env.sh && cargo ...`):
  incremental, as the check builds, and through kache where it is installed
  ([docs/development.md](docs/development.md), "Building through kache").
  A target shared between trees runs another tree's `xtask`, and one copied
  from a build without kache misses kache's store in every workspace crate
  ([docs/lessons.md](docs/lessons.md)); kache seeds incremental state only
  between targets inside their worktrees.
- **At most 15 agents live at once**, each stopped when its work is done.
- **Set work aside with a WIP commit or a patch**, never `git stash`, whose
  list every worktree shares.
- **Never initialise `vendor/qemu` inside a worktree** that shares the main
  checkout's module repository: it rewrites the module's `core.worktree`
  ([docs/lessons.md](docs/lessons.md)). A worktree that builds QEMU clones
  the submodule for itself. Before such a clone goes, and as a branch that
  names a commit of it is parked, run `scripts/internal/keep_qemu.py`: a branch
  holds only that commit's number, and the clone alone the commit.
- **Whoever lands resolves the conflicts.** Uncommitted work is never called
  merged, or clean to merge, before a hunk-level comparison shows it.
- **Clean up after merged work**: remove its worktree (saving any dirty
  diff first) and its target directory. When a VM round ends, remove its
  disk clones and keep its logs. Never remove a worktree or cache someone
  else made.
- **The metal2vulkan pin in `Cargo.toml` is an exact commit on
  metal2vulkan's `development` branch**: never a branch name, a side
  branch or a bundle of chosen commits. The commit is on the remote's
  `development` before reims-vgpu's `development` is pushed. The pin moves
  forward to a newer development commit in a merge batch of its own, with
  one merge's checks for the move, never a check per runtime commit: when
  something we wait on is in it, else once a day at most, but the fix of a
  regression metal2vulkan caused is pinned at once. Until then, develop
  against a local checkout of it ([docs/development.md](docs/development.md),
  "A local metal2vulkan"). A regression a move brings is fixed forward on
  development, in metal2vulkan or here. Holding, dropping or rolling back the
  pin never routes around it.
- **Decide what the rules decide.** A routine trade-off (a residual, an
  interim difference, where a death goes, the order of work) is decided from
  these rules and the docs, and reported with its reason. The owner decides
  large spends of time or money, the project's direction and rules, and
  anything irreversible or outward-facing. A question for the owner never
  blocks the rest of the work.

## Landing work

Finished lanes land in batches through the merge pipeline:
[docs/orchestration.md](docs/orchestration.md) is its procedure, the
agents' and queues' included.

- **Green lands by itself.** The moment a landing's last check passes,
  `land.py --push` moves origin's `development` and `master` to its tip in
  one push, never forced. Nobody is asked, and nothing green waits for a
  bigger batch, a time of day or a nightly. A push whose last commit says
  `[ci skip]` over code is refused, since GitHub's CI would not run.
- **The Windows host's checks never hold a landing.** homelab-mac-mini-2018's
  UHD 630 is the one Windows GPU, so a landing does not wait for its checks
  there. They run after the push, and what they find is mended forward. No
  lane holds other work for a slot on the mini. One exception: a metal2vulkan
  pin whose range changes what a device without the attachment feedback loop
  does runs the Windows tests on the UHD 630 before it lands, as every other
  test device takes the loop and none reaches that path
  ([docs/lessons.md](docs/lessons.md)).
- **The tests from a card's lowest clock never hold a landing either.** They
  need a machine with nothing else to do, which can be an hour away, so
  `land.py` runs them behind the push. A red one is mended forward at once.

## Rules for changing code

- **Behaviour changes are deliberate.** A change meant to alter what the
  guest or host observes is its own commit: it changes the tests that held
  the old behaviour in that commit, its message says what changed for the
  guest or the host and why, and the diff is reviewed with the change. Some
  behaviours look odd and are kept because the guest's frameworks rely on
  Metal behaving that way; each carries a doc comment and a test named for
  it ([docs/conventions.md](docs/conventions.md), "An odd behaviour";
  docs/architecture.md 17.2), and changing one is such a change.
- **A fix has a test.** A branch that fixes product code (`crates/`,
  `guest/`, `firmware/`, QEMU) in a `:bug:` commit adds or changes a test
  that would have caught it: a Rust test, one of the guest's, a unit test of
  QEMU's or a conformance case. Where none can hold it, the commit's message
  has a line `No test: <why>`; `land.py` refuses a fix with neither, and
  prints each reason.
- **A fix keeps its kind from coming back.** The message of such a commit has
  a line `Guard: <what>`: the type that can't hold the mistake, the lint that
  refuses it, or the test or check that finds the next one, best in that
  order. Where nothing cheap would, it is `Guard: none, <why>`. The line may
  stand in a later commit of the branch. `land.py` refuses a fix without it,
  and prints it.
- **The window's features are a register.** What a display's window does
  for the person at the host is listed in
  `crates/reims-vgpu-window/features.md`, each entry with its guard: a named
  test, which `features_md_guards_exist` keeps, or a manual check on a VM
  boot. Dropping or changing an entry is a deliberate change, made in its
  own commit that updates the file and says why.
- **The code's conventions** are [docs/conventions.md](docs/conventions.md)'s,
  the Vulkan platform's rules (where its code goes and how it gets fast) and
  the rule never to guess a name among them.
- **No switches for tuning.** reims-vgpu is to work its best on the host's
  hardware out of the box, so an environment variable or flag a
  contribution adds to tune behaviour or performance is removed in
  fix-forward, and every user gets the behaviour that is best for their
  hardware.
- **Say what the code does.** Comments and docs describe the code and what
  the guest or host observes. They do not cite the earlier ports, which
  stay at their tags (`byte-exact-parity`, `rust-port-parity`,
  `native-parity`).
- **README.md is an introduction, not a record.** It is one short page for
  someone who visits the project for the first time: what it is, what it
  runs on, how to start, and where to read on. A feature, a tested system, a
  requirement, a workaround or a how-to goes into the doc it belongs to
  under `docs/` (a user's into install.md, using-reims-ctl.md or
  known-issues.md), never into README.md. The check refuses a README.md of
  more than 400 words (`lint::readme`): shorten it, and do not raise the
  limit without the owner's word.
- **Linux, Windows and macOS hosts; the Mac builds arm64.** The library
  runs on Linux as `x86_64-unknown-linux-gnu` and on Windows as
  `x86_64-pc-windows-gnullvm`, each built on its own host, Windows' under
  MSYS2 CLANG64. Every Rust binary built for macOS is arm64
  (`aarch64-apple-darwin`): rustc's arm64e target has no pointer
  authentication, and its binaries crash before `main`
  (`rust-toolchain.toml`). No x86-64 macOS binary ships. What `cargo xtask
  check` builds and runs for the other targets on each host is
  [docs/development.md](docs/development.md)'s ("Build and test").
- **Never commit build output.** Before each commit, `git diff --cached
  --name-only | grep -E
  '(^|/)target[^/]*/|\.(bin|o|obj|rlib|rmeta|dylib|a|efi|rom)$' | grep -vxF
  firmware/prebuilt/ReimsGraphics.rom` must print nothing.
  The exceptions are these outputs, each written on a Mac and committed with
  the sources it is built from (`guest/Makefile`'s and `firmware/Makefile`'s
  headers list their files):
  - the metallibs of this repository's own `.metal` sources, which only
    Apple's compiler makes: the Vulkan platform's,
    `crates/reims-vgpu-vulkan/metallibs`, which `cargo xtask metallibs`
    writes and a build copies (a stale one fails the Mac's `cargo xtask
    check` and the Linux build, and a Mac's build compiles its own in its
    place), and the tests', in `tests/shaders`;
  - the device's option ROM, `firmware/prebuilt/ReimsGraphics.rom`, which
    reims-ctl embeds, with its record: `make -C firmware prebuilt` writes
    them, and `make -C firmware prebuilt-check`, which `cargo xtask check`
    and reims-ctl's `cargo test` run, fails where they are stale;
  - the guest's two kext sets with their records, `guest/prebuilt` for an
    x86-64 VM's OpenCore image and `guest/prebuilt-arm64e` for an arm64
    VM's kernel collection: `make -C guest prebuilt` and `make -C guest
    prebuilt-arm64e` write them, and `make -C guest prebuilt-check`, which
    `cargo xtask check` runs, fails where either is stale. It also verifies
    Graft, which is not built here: `guest/graft` is Graft's release (its
    source tree, kexts and SDK) as its `tools/vendor.py` copies it, with its
    record, `guest/graft/source.toml`, and a new Graft replaces the
    directory and its record together.
- **Never commit Apple binaries.** The build needs none: the option ROM is
  built from `firmware/`, and the kexts from `guest/`. The committed
  metallibs hold only our shaders and constant samplers, with no Apple code
  linked in. Nothing taken from a guest or from Apple's binaries is
  committed or pushed either: a guest's shader caches and metallibs, what is
  translated or dumped from them, logs that carry its serialized
  descriptors, excerpts of Apple's code. A report to an upstream project
  carries inputs written from scratch.

## Fixing bugs

- **Fix what runs show.** Boot guests and use their apps, and fix the
  deaths, glitches, stalls and slow frames they show, biggest first, end to
  end. A gap no run reaches waits, unless it is cheap.
- **Fix a case by its class.** A boot shows only its first death, and users
  would meet the rest: when a run finds one unhandled case, find every case
  of its kind (every pixel format, every death site, every refusal of the
  runtime) and fix them together.
- **Reproduce under the conditions the bug was seen in**, not under a
  theory's trigger. Size a proof window from the measured failure rate, and
  ship a cheap, low-risk fix as soon as the evidence points to it, with its
  confirmation run behind it.
- **Check a claim before relaying it.** A claim about Metal is tagged
  measured or read from code ([docs/testing.md](docs/testing.md), "Tags").
  A claim that the hardware cannot do something is checked against the
  driver (its format features and extensions) first.

## GPU and VM discipline

Some tests crash processes on purpose, and the GPU watchdog corrupts
concurrent work.

- **A VM boot never overlaps GPU work.** No test boots a VM. A boot's
  potluck job holds the GPU it boots on ([docs/qemu.md](docs/qemu.md),
  "Booting a guest to check a change", which also says how a boot checks its
  screen and which crashes are out of scope).
- **A boot writes only a copy** of a guest's disk (a clone, or a
  `snapshot=on` overlay), and a step that changes the guest's state runs
  only there. A damaged disk is copied again from its source.
- **Measure what users get.** Boots and timings run on hosts set up as
  users' are: no option that dodges a host policy users have (a renamed
  process, a raised priority, a stopped daemon). Undo only what the harness
  itself adds. Contention under such a policy is the code's to fix.
- **A GPU test can fail beside GPU work or heavy load elsewhere on the
  host**, a check's own included: one that failed under load runs once more
  alone before it counts, and passing alone, it is not a failure. The reverse is
  one: a test that passes in the suite and fails alone, as work beside it keeps
  the card's clock up and hides some faults ([docs/lessons.md](docs/lessons.md)). A test
  process that died by a signal is one at once, whatever it does alone: load
  makes a test late, and doesn't make it crash. So is a red of the tests a
  landing repeats on one card, up to 20 rounds of those it adds or changes (no
  round starts that would end past two minutes): each passed once there
  already. The lane that owns the change mends it, in the test or in the code.
  Where the cause is shown to lie outside both, as a lost card or a machine
  out of memory does, whoever lands says so in the landing's record and
  repeats the run.
- **potluck is the only scheduler.** Every build, test, boot and copy on a
  machine shared with other projects is a potluck job, and what it asks for is
  the only lock and the only order: no permit, token, booking or fence beside
  it but a lane's hold (below), and no waiting for another session's word. Two full checks at once can
  exceed a machine's RAM, so each job reserves what it takes. `--gpu` holds a
  GPU for the job, `--exclusive` gives a timing run the whole machine
  (`--hold-line` keeps later jobs from starting beside it), and `--ram`
  reserves and caps its memory. A build holds no GPU: it runs in a job without
  `--gpu`, and the tests then run in the same workspace (`--workspace`)
  holding one.
- **A job names its machine, and goes through `scripts/internal/dispatch.sh`.**
  Potluck places a job that asks for `linux`, or for a GPU alone, on any
  machine that has it, and some are another person's or project's to use. The
  script is `potluck dispatch` with a refusal: it reads the machines that take
  no job of ours from git's configuration (`land.never`), sends none there,
  and sends none that names no machine. A machine that takes only so many of
  our jobs without a GPU at a time is `land.atmost` there: a refused one goes
  to another machine, and with 0 it takes only jobs that hold a GPU. One that
  overheats gives each of our jobs so many CPUs alone, `land.cpus`.
  On one where none of our jobs may start a VM, `land.no-vm`, a job has to say
  with the label `vm=no` that it starts none.
  A lane that measures on a machine holds it with `scripts/internal/hold.py
  MACHINE LANE 90m`, for 3 hours at most: until then only jobs with its label
  `lane=LANE` go there, and landings take another machine or wait. It is the one
  booking beside potluck, and binds our jobs alone. No job of ours starts beside
  another lane's job labelled `timed=yes`, of any project: the script refuses
  it, but where both lanes agreed on it, with `--beside JOB`. So a job that
  measures time has that label.
- **Stop only the processes you started**, by their pids.

## Conventions

- Branches are prefixed `steelbrain/`.
- Commit messages use an emoji prefix (`:new:`, `:bug:`, `:art:`,
  `:racehorse:`, `:fire:`, `:memo:`, `:white_check_mark:`), imperative mood,
  a subject of at most 72 characters, and a body wrapped at 80 that explains
  why. Docs-only commits carry `[ci skip]`, but not as a branch's last commit
  over code.
- Never `git push` unless asked, but for a landing's own push ("Landing
  work").
- Merged commits are not rewritten: a fix to merged work, a review's
  included, is a new commit on top. Amend only a commit the owner names; a
  flaw only in a merged commit's message stays.
- **Nothing of ours goes under `~/.cache` or `/tmp`**, or in another
  directory made for it in the home, on any machine: no worktree, target
  directory, build, carry, log, note or temporary file. `/tmp` is memory on
  the lab's hosts. A job works in its potluck workspace, its temporary files
  (`TMPDIR`) among them. On the owner's Mac, scratch, a worktree to edit in
  among it, goes on the lab's network storage, and so does what must be kept
  beside the repository. Scratch is removed when its work is done, and work
  is committed on its branch. (The product's own caches, `~/.cache/reims-ctl`
  and the compiled shaders' among them, are a user's: docs/uninstall.md
  lists them.)
- Instruments' recordings are scratch. `xctrace record` writes its raw trace
  to `$TMPDIR/instruments*.ktrace`, gigabytes a run, and can leave it behind:
  189 left there by two days of profiling held 254 GiB. A profiling run
  removes its `.trace` and the `.ktrace` files it made when it is done.

## Recording what was learned

- A trap about what decides behaviour, found by a test, a review or a boot,
  goes in [docs/lessons.md](docs/lessons.md): what went wrong, why, and how
  to spot the next one.
- A measured platform fact goes in the `//!` doc of the module that relies on
  it.
- QEMU and VM measurements go in [docs/qemu.md](docs/qemu.md).
