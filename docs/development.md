# Developing reims-vgpu

The repository's layout, its tests, and the Rust library's crates, commands, build profiles and
features. [AGENTS.md](../AGENTS.md) has the rules for changing it.

## How the parts fit together

The reims-graphics device (PCI `1234:5247`) and everything on both sides of it are ours. In the
guest, our kexts drive the device, and our Metal bundle turns macOS's Metal calls into the
device's command stream. On the host, QEMU's `reims-graphics-pci` hands that stream to the
library, which runs it on Vulkan through [`metal2vulkan`](https://github.com/steelbrain/metal2vulkan)
and draws the guest's display into a window of its own. On a Mac the library runs on Vulkan too,
on Mesa's KosmicKrisp driver rather than on Metal, and the guest's side is built there. x86-64 VMs
run on Linux and Windows hosts, and arm64 VMs under HVF on Apple silicon Macs, under KVM on arm64
Linux and, on x86-64 Linux and Windows, on Rootstock where it can run them, else under TCG
([qemu.md](qemu.md), "arm64 guests").

The library's C API (`crates/reims-vgpu-c/include/reims_vgpu.h`, specified in [api.md](api.md)) is
its interface to QEMU: `cargo xtask dist` writes the library, the header and a pkg-config package
into `target/dist-vulkan`, which QEMU links. `scripts/install-ctl.sh` installs what it needs itself;
working on the code needs what "What you need", below, lists.

- The library: `crates/`. Core holds the behavior, generic over its platform; beside it are the
  Vulkan platform, which runs on metal2vulkan, the reims-graphics device's host side
  (`crates/reims-vgpu-graphics`), a display's window, host video on VA-API and NVDEC/NVENC, the Rust
  API and the C API ("Crates", below).
- The guest's side: `guest/`, the kexts that drive the device and the Metal bundle that turns the
  guest's Metal calls into its command stream. `guest/prebuilt` holds the built set, which
  reims-ctl puts in each VM's OpenCore image.
- QEMU: `vendor/qemu` tracks
  [`steelbrain/qemu-reims-vgpu@steelbrain/reims-vgpu-v11.2.0`](https://github.com/steelbrain/qemu-reims-vgpu/tree/steelbrain/reims-vgpu-v11.2.0):
  `reims-graphics-pci` in C on the C API, which finds the library through pkg-config and links it
  statically.
- The option ROM: `firmware/`, the device's UEFI driver, in C, which the guest's firmware runs.
  `firmware/prebuilt` holds the built ROM, which reims-ctl gives the device. `firmware/ambrosia`
  is the device's driver module for Ambrosia, which gives an arm64 guest's firmware an early
  console on the device, with our configuration of Ambrosia and the check of a guest's boot on it.
- The Vulkan platform's runtime: metal2vulkan's public repository, at the commit the workspace's
  `Cargo.toml` names.
- VMs: `reims-ctl` (`crates/reims-ctl`) creates, boots and manages them.

## Repo layout

[AGENTS.md](../AGENTS.md), "Where things are", lists the crates, the guest's side, the firmware and
QEMU. What is left:

```text
scripts/                    what a person installing reims-ctl runs
  install-ctl.sh            builds and installs reims-ctl and its QEMU (and
                            reims-util, on Linux and Windows); on Windows,
                            in MSYS2's CLANG64 shell
  install.ps1               on Windows: installs MSYS2 and Git for Windows
                            with winget, turns on the Windows Hypervisor
                            Platform, then runs install-ctl.sh in CLANG64
scripts/internal/           what developing the project runs
  dev-env.sh                the environment a developer's builds run in,
                            through kache where it is installed (below)
  test-archive.sh           the workspace's tests on several Linux GPUs from
                            one build (below)
  at-rest.sh                runs one test from the card's lowest clock, as
                            test-archive.sh --alone has them
                            (test_archive_test.py tests it too)
  land.py                   lands finished branches: the checks, then the push
                            (land_test.py is its test, which xtask's tests run)
  tidy_disk.py              removes what landings and lanes leave on the disk,
                            and says what is ours; land.py runs it after a
                            push (tidy_disk_test.py is its test, as land.py's)
  keep_qemu.py              keeps the commits of QEMU that branches name and
                            only a lane's clone has; tidy_disk.py runs it
                            (keep_qemu_test.py is its test, as land.py's)
  rootstock_pin.py          moves the release of Rootstock that installs take
                            to its newest published one
                            (rootstock_pin_test.py is its test, as land.py's)
  dispatch.sh               potluck's dispatch for a job that names its machine,
                            and to no machine that takes no job of ours; one
                            that asks for no GPU is shown none, and where no
                            VM may start the job has to say it starts none
                            (dispatch_test.py is its test, as land.py's)
  hold.py                   holds a machine for one lane's measurement, for 3
                            hours at most: dispatch.sh sends it no other job
                            (dispatch_test.py tests it too)
  cancel.py                 cancels jobs of the lane that it is given, and
                            refuses any other's (cancel_test.py is its test,
                            as land.py's)
  release.py                ends workspaces' holds, but not that of the
                            build that the Windows machine's start from
                            (windows_tests_test.py tests it)
  mac-lints.sh              clippy for the Mac, and reims-ctl's
                            lints for the Mac, Windows and arm64 Linux, on Linux
  conformance.sh            the video decoders' conformance suite in a job,
                            its streams kept between runs
  mac-tests.sh              the library's tests on a Mac's GPU, in land.py's
                            jobs
  new-worktree.sh           a new worktree on a new branch
  lane-gate/guest/webgl.html
                            a page that checks a guest's WebGL, which the
                            app walks open in Safari
  opencore-add-kexts.sh     a copy of a VM's OpenCore image with kexts added
  guest-minibuddy-off.sh    keeps Setup Assistant's panes from a guest's
                            next login
  walk_window_macos.sh      the manual walk of a display's window on macOS
docs/
  api.md                    the C API and the Rust API it wraps, with the
                            settings and environment variables
  architecture.md           how the code is built
  conventions.md            the conventions the code follows
  development.md            this file: what working on the code needs, the
                            layout, the tests, the crates and their commands
  install.md                what a user's computer needs, installing a
                            release, updating
  install-from-source.md    building and installing it instead
  using-reims-ctl.md        creating and running VMs, and their windows
  uninstall.md              what an install leaves where
  known-issues.md           what a user can meet that is wrong today
  wireless.md               Wi-Fi, Bluetooth and AirDrop in a VM
  mcp-server.md             letting an AI client use a VM
  testing.md                how the code is tested, and the tags a claim
                            about Metal carries
  qemu.md                   QEMU on the library: its build, VM boots and
                            what they measured
  lessons.md                traps that tests, reviews and boots found
  orchestration.md          how several agents' work lands: the merge
                            pipeline and the shared machines' queues
  accuracy-ledger.md        where the Vulkan platform's answers can
                            differ from Metal's, and what it has not
                            built or rt refuses
  graphics-kext/            the reims-graphics device: its design and the
                            dGPU oracle
  video/                    the device's host video: what it answers, its
                            arms, the video crate and the open bugs
assets/readme/              the README's screenshots
LICENSE                     the license, and LICENSES/ its texts ("License", below)
```

## What you need

- A Linux host for the library and for VMs (on x86-64, x86-64 VMs under KVM and arm64 VMs on
  Rootstock or under TCG;
  on arm64, arm64 VMs under KVM; VMs on our GPU need Linux 7.2 or later), and an Apple silicon Mac
  for the metallibs and the guest's kexts, where arm64 VMs run under HVF. Every Rust binary built on
  the Mac is arm64 (`aarch64-apple-darwin`): rustc's arm64e target has no pointer authentication,
  and its binaries crash before `main` (`rust-toolchain.toml`). An x86-64 Windows PC runs x86-64 VMs
  under WHPX and arm64 VMs on Rootstock or under TCG, with the library and QEMU built in MSYS2's CLANG64 shell
  (`scripts/install.ps1`).
- The toolchain `rust-toolchain.toml` pins: nightly-2026-11-03 with rustfmt and clippy, for rustc's
  parallel front end (`-Zthreads`, in `.cargo/config.toml`) and for builds of one crate that share
  the workspace's (`feature-unification`, there too). rustup installs it on first use.
- `cargo-nextest`, which runs the tests in `cargo xtask check`
  (`cargo install --locked cargo-nextest`).
- cbindgen 0.29.4, for `cargo xtask header` (`cargo install --locked cbindgen --version 0.29.4`).
- On the Mac, Xcode's clang, for objc2's exception helper (which the `cc` crate builds), Xcode's
  Metal toolchain, with which the Vulkan platform's crate compiles its metallibs as it builds
  (`xcodebuild -downloadComponent MetalToolchain`), and Homebrew's `vulkan-loader` and `mesa`,
  whose KosmicKrisp, on macOS 26 and later, is the Vulkan driver the library runs on there. The
  guest's kexts build with Xcode alone (`guest/Makefile`).
- clang and lld for the option ROM and the Ambrosia module (`firmware/`; on a Mac, Homebrew's
  `lld`). reims-ctl's build makes the module itself with clang and the Rust toolchain's own lld.
- For `make qemu`: the `vendor/qemu` submodule (`git submodule update --init vendor/qemu`) and
  QEMU's build dependencies (`meson`, `ninja`, `pkg-config`, `glib`, `pixman` and so on).

On x86-64 Linux the library builds on the Vulkan platform alone, with no Mac and no Xcode. It needs
the toolchain above (cargo fetches metal2vulkan at the commit the workspace's `Cargo.toml` names),
CMake and a C compiler for SDL3, which the build compiles from its pinned source, and `make` for
jemalloc, the allocator the library uses, which the build also compiles.

## Building

```sh
make              # the library (cargo xtask dist), in target/dist-vulkan
make qemu         # qemu-system-x86_64 with reims-graphics-pci on the library, in build/qemu
make clean        # remove build/
make -C guest test     # the guest side's tests, on a Mac
make -C firmware       # the option ROM, in firmware/build
make -C firmware/ambrosia bundle   # the Ambrosia module and a bundle that starts it, in firmware/ambrosia/build
make -C firmware/ambrosia config-bundle GRAFT=... REIMS_GRAPHICS=... RGFXGATE=...
                                   # our configuration: the module, Graft and our kexts (arm64e builds)
```

The Makefile's header describes every target and its variables. `make` runs `cargo`, which you can
drive directly.

If you have [kache](https://github.com/kunobi-ninja/kache) installed, run
`. scripts/internal/dev-env.sh` before cargo and your builds go through it, so a new worktree reuses
what other worktrees on your machine already compiled. It's optional: without kache, builds are
cargo's own. "Building through kache", below, has the setup.

The Vulkan platform's shaders are metallibs, which only Apple's compiler makes. A Mac compiles its
own as it builds; any other host copies those a Mac compiled, committed in
`crates/reims-vgpu-vulkan/metallibs`, once their `metallibs.toml` names each with the sha256 of the
commands and sources this tree compiles it from (`crates/reims-vgpu-vulkan/build.rs`).

```sh
cargo xtask metallibs   # on a Mac: compile them into crates/reims-vgpu-vulkan/metallibs
```

A change to a `.metal` source of the Vulkan crate, `shaders.metal` among them, commits
the metallibs `cargo xtask metallibs` writes with it: until then a test of `cargo xtask check` fails
on the Mac (`the_committed_metallibs_are_this_trees`), and the build fails on Linux.

## From a checkout to a VM

What a first build meets besides:

- **SDL3's headers on Linux.** The library compiles SDL3 from source, and SDL's build stops where
  the development packages of X11 or Wayland are missing. `LIBRARY_APT` in
  `.github/workflows/ci.yml` lists all the library needs beside a compiler, by Ubuntu's names.
  `scripts/install-ctl.sh` holds the names on Debian and Ubuntu, Fedora and Arch (`apt_pkgs`,
  `dnf_pkgs`, `pacman_pkgs`), with those QEMU's build needs, and installs them.
- **A changed `Cargo.lock`.** The committed one leaves out the `source` lines of the three
  metal2vulkan packages, and cargo writes them back at the first build. Leave them out of your
  commits. If the changed file stops a pull, `git checkout Cargo.lock` puts the committed one back.
- **Tests with no GPU.** On a machine with no Vulkan driver for a GPU, `NEXTEST_PROFILE=ci cargo
  xtask check` runs everything but the tests that need a device.
- **Core dumps.** Some tests crash a process on purpose. `ulimit -c 0`, in the shell the tests run
  in, keeps a Linux host from saving a core dump of each.
- **What only a Mac builds.** The metallibs, the option ROM and the guest's kexts are committed as
  built on a Mac with Xcode. After a change to what they are built from, the wire header among it,
  `cargo xtask check` fails at `prebuilt-check` until a Mac has built them again, and runs its other
  steps all the same. After a change to a `.metal` source of the Vulkan crate, the library itself
  doesn't build elsewhere until then. Of the wire header, only the definitions the option ROM's
  sources use count for the ROM: `make -C firmware prebuilt-check` says whether a change reaches
  them. If you have no Mac, say so with your change.

To run a VM on the QEMU you built, name it in `REIMS_CTL_QEMU`. `make qemu` builds no `qemu-img`,
which reims-ctl takes from beside that QEMU, so build it too:

```sh
make qemu
ninja -C build/qemu qemu-img
REIMS_CTL_QEMU="$PWD/build/qemu/qemu-system-x86_64" \
  cargo run --manifest-path crates/reims-ctl/Cargo.toml -- start NAME
```

`cargo run` starts the VM with this checkout's reims-ctl, which carries its option ROM and kexts. An
installed `reims-ctl` takes the variable too, with the ROM and kexts of its own build. Both use the
VMs you already have, so try a change on one you can lose.

This QEMU runs x86-64 VMs. An arm64 VM, the only kind a Mac runs, needs a `qemu-system-aarch64`,
which `make qemu` doesn't build: [qemu.md](qemu.md), "arm64 guests: the device on Ambrosia", has the
commands, and `REIMS_CTL_QEMU` names that one the same way.

If you package reims-ctl with a script in QEMU's place that runs the real QEMU beside it with `exec`, a
VM brought back from a suspend starts through that script again, which must then pass the arguments it
gets on unchanged: with others, reims-ctl starts the real QEMU itself.

On an x86-64 host, where TCG emulates the CPU of an arm64 VM, `reims-ctl` asks that QEMU for its
accelerators (`-accel help`). One that QEMU itself doesn't have is asked whether it can run the VM's
macOS on this computer: `qemu-system-aarch64 -machine none -nodefaults -display none -accel
NAME,check=27.3` says so in one sentence and ends with 0. With any other exit code, or without a
`check` option, the VM runs on TCG, and a start and `reims-ctl show` give the sentence. A VM
that was suspended comes back on what it ran on. `crates/reims-ctl/src/engine.rs` decides all of it.
That accelerator is Rootstock's: `scripts/install-ctl.sh` configures QEMU with it where QEMU's source
has it for the host's system, Linux or Windows, and puts the monitor of the release that `crates/reims-ctl/src/rootstock.rs` names beside it.
That is always a published release of Rootstock's, never a commit, and
`scripts/internal/rootstock_pin.py` moves it to the newest published one. It checks the archive
against the release's `SHA256SUMS`, and that its monitor speaks the version of `vendor/qemu`'s half,
and it commits nothing.

## reims-ctl's window

`crates/reims-ctl-gui` draws reims-ctl's window with [iced](https://iced.rs) and its tiny-skia
renderer, on the CPU: no GPU API is built into it. It holds no rule of reims-ctl's. The terminal
interface's own state runs on a thread with no terminal (`crates/reims-ctl/src/tui/desktop.rs`), the
window sends it what the person does, and it sends back what there is to show, only where that
changed. So an option or question added to the terminal interface shows in the window too; a form's
field that no page names is under "Other". While no VM runs and no work is under way, nothing wakes
either thread; a text field that has the keyboard blinks its caret twice a second.

`cargo run --features shots --bin shots -- DIR`, in that crate, draws every page into DIR as PNGs,
light and dark, with no window. The window has no names for a screen reader, as iced gives none;
`reims-ctl` in a terminal and its commands do all that the window does.

## Testing

- **`cargo xtask check`** runs the lints, rustfmt, clippy and every unit test. `--lints` and
  `--tests` run one half.
- **`make check-ctl`** runs reims-ctl's checks, which `cargo xtask check` does not reach:
  rustfmt, clippy and rustdoc, both for x86-64 Windows (`x86_64-pc-windows-gnullvm`) too, and the
  tests under nextest, in each of reims-ctl's three workspaces, `crates/reims-ctl`, `crates/reims-ctl-gui` and
  `crates/reims-restore` (with reims-apfs), each by its own manifest, never through the library's
  workspace. The two for Windows
  need MinGW's `x86_64-w64-mingw32-gcc` and `-ar` on the PATH (on a Mac, Homebrew's `mingw-w64`), for
  the C ring's build script compiles; where they are missing, the target says so and fails. `make check-ctl-lints` runs its lints alone,
  every one of them whatever failed before, and names those that failed. A compiler warning in a crate
  under `crates/reims-ctl-gui/vendor` fails them too, as an install would print it.
- **Unit tests** sit beside the code. A test of the Vulkan platform runs on an rt device of the
  host's GPU ([testing.md](testing.md)).
- **VM boots** are the only check of what a guest's frameworks choose and of QEMU's side of the C
  API ([qemu.md](qemu.md), "Booting a guest to check a change").
- **The guest's kext sets against old releases**: a rebuild of `guest/prebuilt` or
  `guest/prebuilt-arm64e` runs `make -C guest kc-check KC=<Boot KC> KC64=<kernelcache>` on a Mac
  against the oldest release of each set, x86-64 11.7.11 and arm64 14.6.1, and the newest. It
  fails where a kext imports a name that release's kernel collection does not define, which the
  newest SDK's headers make easy and a boot of only the newest releases does not see
  ([lessons.md](lessons.md)). A kext with bounds of its own is checked within them alone, so the
  Wi-Fi kext for macOS 15 takes a run on x86-64 15.8.2 too. 11.7.11 stands for 12 here: 12.7.6's IOHIDDevice defines every name
  11.7.11's does and lacks the same ones (measured 2026-11-16). 12.7.6 is not a superset in
  general: it drops other names 11.7.11 defines, none that the sets import today, so a set that
  starts importing from another class runs the check on 12.7.6 too. It also checks
  that `IOHIDEventService` and every class derived from it hold the scroll dispatch in the vtable
  slot the kext calls (`guest/tools/kc-slot.py`) in each collection it is given. A change to that
  slot runs it on every release it can: a wrong slot panics the guest at the first notch. The collections are the guests' own, read from a VM and kept local,
  never committed: an x86-64 guest's `/System/Library/KernelCollections/BootKernelExtensions.kc`
  (`scp` from the running guest), and an arm64 guest's kernelcache, from its Preboot volume's
  `<volume UUID>/boot/<hash>/System/Library/Caches/com.apple.kernelcaches/kernelcache` (on an APFS
  clone of the VM's `disk.img`, attached with `hdiutil attach -nomount -readonly -imagekey
  diskimage-class=CRawDiskImage` and the Preboot volume mounted read-only).

### The names of macOS's

The SDK the guest's code is built with is the newest release's, and the code runs on every release
from macOS 11 on. A name that an older release lacks (an import of the bundle's or of a kext's, or a
selector the bundle sends) builds, and fails on that release alone. `guest/names.txt` lists each
name of macOS's that the committed sets use, with the releases that lack it, and `make -C guest
test` fails on one it has not, on an import that a release lacks, and on a selector that one lacks
and the bundle's sources never ask an object for (`guest/tools/guest-names.py`).
`make -C guest prebuilt` and `make -C guest prebuilt-arm64e` end with the same check of the set they
write, and on a Mac `make -C guest prebuilt-check` runs it too.

A new name is looked for on each release, in guests of our own:
1. `python3 -I -B guest/tools/guest-names.py list guest/prebuilt guest/prebuilt-arm64e` prints the
   bundle's names, once the sets are built with it. Run `names_probe`
   (`guest/bundle/tools/names_probe.m`, whose head says how it is built) in a guest of each release,
   with that list on its standard input, and keep what it prints in a file for each release.
2. Copy the guest's `BootKernelExtensions.kc` and `SystemKernelExtensions.kc` out of
   `/System/Library/KernelCollections`, or an arm64 guest's kernelcache (above), and add to its file
   what `guest-names.py kernel KC... -- guest/prebuilt guest/prebuilt-arm64e` prints. The
   collections stay local, and are never committed.
3. `guest-names.py record guest/names.txt FILE... -- guest/prebuilt guest/prebuilt-arm64e` writes
   the list. It keeps the reasons the old one gives.

A change that means to alter behaviour changes the tests that hold it in the same commit, so the
diff shows exactly what changed for the guest and the host.

## CI

GitHub runs `.github/workflows/ci.yml` on each push to `master`, on pull requests, and by hand. A
push to `development` alone runs nothing: each push there moves `master` to the same commit, whose
run is the answer for both. Its runners have no GPU, so it runs the checks that need neither a GPU nor a
guest, and a landing leaves those to it, but for the quick lints (below). A red run on `master` is
mended forward at once, before the next landing ([orchestration.md](orchestration.md)).
GitHub runs nothing for a push whose last commit's message holds `[ci skip]`, as docs-only commits'
do. A new run of a pull request, or one started by hand on another branch, cancels that ref's run
in progress; on `master` a new run waits for the one in progress to end. So that a step that stands
does not hold the next run for long, a job ends at about three times the time it usually takes
(`timeout-minutes`), and a stuck test at its own limit, by its name, as in every other run: five
minutes, and twelve for a few and for reims-ctl's (`.config/nextest.toml`, `.config/nextest-ctl.toml`).

| job | what it runs |
|---|---|
| Linux, cargo xtask check | `cargo xtask check`, its tests under nextest's `ci` profile (below) |
| Linux, make check-ctl | `make check-ctl`, with Ubuntu's MinGW for the Windows clippy and its `qemu-img` for the tests |
| Linux, rustdoc | `cargo doc --document-private-items` with `-D warnings`, for Linux and for `x86_64-pc-windows-gnullvm` |
| Linux, QEMU and its unit tests | `make qemu`, then each kind of command reims-ctl starts an x86-64 VM with, on that QEMU with its guest standing still (`a_qemu_starts_on_every_command_of_an_x86_64_vm`), then the fork's unit tests and qtests that `FORK_TESTS` in `ci.yml` names, in that build, with the `pipewire` package installed and a skip of `audio-pipewire-test`'s cases failing the job |
| Linux, device tests on lavapipe | the tests the `ci` profile leaves out, on Mesa's lavapipe in metal2vulkan's lavapipe image at the commit `Cargo.toml` pins, to which the job adds gcc and git from the image's own Arch Linux Archive date: every one but the tests `.github/lavapipe-expected-failures` names, each under its reason, must pass, and each of those must fail |
| macOS, clippy and rustdoc | `cargo clippy --all-features` and `cargo doc --all-features --document-private-items`, each with `-D warnings`: the check's other lints read the same on Linux |
| macOS, cargo xtask check --tests | the check's tests |
| macOS, make check-ctl | `make check-ctl`, with Homebrew's `mingw-w64` and the `qemu-img` of its `qemu` |
| macOS, guest tests | `make -C guest test` on the `xcode-27` image, with its Xcode 27.2 and Metal compiler |
| Windows, clippy and tests | in MSYS2's CLANG64 with the pinned nightly's `x86_64-pc-windows-gnullvm` host toolchain: clippy with every feature, and the tests of `reims-vgpu-graphics`, `reims-vgpu-vulkan`, `reims-vgpu-window`, `reims-vgpu`, `reims-vgpu-c`, `reims-vgpu-video` and `reims-vgpu-wireless`; then what a dist makes of the library's archive for QEMU's link, on the archive those tests were built with, and a link of the C harness with it |
| Windows, make check-ctl | `make check-ctl` in CLANG64, with the `qemu-img` of a release of ours, kept in GitHub's cache |

reims-ctl's tests run there as on a person's computer that is unlike a runner, by
`.github/odd-host.sh`: the home directory and the one for temporary files, which holds the tests'
VMs, are in a folder whose name has a space, an apostrophe and letters outside ASCII, `SHELL` is not
set, and the language is Turkish, whose decimal point is a comma. A landing runs them in the lab with
such a folder for temporary files and the rest of the host as it is, so each run finds what the
other can't. `make check-ctl CTL_UNDER=.github/odd-host.sh` runs
them so by hand. The Linux job then runs the tests of a VM's own files, its snapshots and its
suspend, with the VMs on a FAT disk (`.github/fat-disk.sh`), as an external drive's is, which has no
links, holes, sockets or permissions. A test of those modules that makes one of them itself is left
out by name in the workflow.

The tests run under nextest's `ci` profile (`.config/nextest.toml`), which the workflow selects with
`NEXTEST_PROFILE=ci`: every test but those that make an rt device. The lavapipe job runs those with
the profile's filter turned over (`--profile ci --ignore-default-filter -E 'not default()'`). The
tests `#[ignore]` keeps for a hardware host stay ignored everywhere.

What a landing runs in the lab beside it (`scripts/internal/land.py`, AGENTS.md, "Checking a
change"): the lints, which take a few minutes; the library's tests on real GPUs; and the tests of the
modules of reims-ctl that a change touches, or that read a file it touches, on one Linux host. The
rest is this workflow's alone, all of reims-ctl's tests among it.
Those tests need a `qemu-img`: `REIMS_CTL_TEST_QEMU_IMG` names one, else it is the PATH's or the
installed reims-ctl's, and without one they fail. `REIMS_CTL_TEST_QEMU_IMG=none` leaves out those
that run it.

What stays in the lab: the tests ignored for a hardware host (VA-API, NVDEC and NVENC,
VideoToolbox, Direct3D 11, and their streams); the device tests on real GPUs, the Windows host's
UHD 630 among them; every guest boot, with its gates and sample counts; the video conformance
suite; the rebuilds of the metallibs, the option ROM and the kext sets; and every timing.

rust-cache keeps each job's dependencies, saved from `master` alone. GitHub lets every run read the
default branch's caches, so a pull request's finds them too. A job whose target directories hold more than 4 GiB
(`CACHE_TARGET_MAX_GIB`) saves cargo's home alone.

## Releases

`.github/workflows/release.yml` publishes reims-vgpu's binaries and Reims OS's installer ISO as
GitHub releases, each day at 08:00 UTC, from master's head, and at 12:00 UTC where that made no
nightly:

- A commit's version is its committer date in UTC and the first 7 characters of its hash:
  `2026-12-05.c5bc54c`. `reims-ctl --version` prints it, from
  `REIMS_VGPU_VERSION` where the build is given it, as the workflow gives it, else from git, else
  `unversioned` (`crates/reims-ctl/src/build_version.rs`).
- Each day it makes a nightly release, tagged `nightly-<version>` and marked as a pre-release, and
  on Mondays a weekly release of the same build too, tagged `<version>`, with GitHub's notes since
  the last weekly. A weekly is also due on any day once the newest one is more than 7 days old,
  so a week whose Monday run failed still gets one. The run at 12:00 UTC does the same, from
  master's head of that moment, where the day has no nightly yet, and otherwise ends in its first
  job (`release.sh nightly-out`). A head that already has the release gets none
  again. It then deletes, with
  their tags, the nightlies published more than 7 days before, but the head's own, so an idle
  master keeps one. Weeklies are never deleted.
- Each release has an archive per platform, `reims-vgpu-<version>-<platform>.tar.gz` (a `.zip` on
  Windows) for `linux-x86_64`, `linux-arm64`, `macos-arm64` and `windows-x86_64`, and
  `SHA256SUMS`. An archive is what `scripts/install-ctl.sh` installs on that platform's GitHub
  runner, on Linux in Debian 13's container: `bin/` (reims-ctl and reims-ctl-gui, and
  reims-util where x86-64 VMs run) and `qemu/`, the QEMU build with reims-vgpu's device, without the headers,
  static libraries and pkg-config files its install holds for builds, which reims-ctl runs from
  beside its `bin/` (`crates/reims-ctl/src/install.rs`, `packed_qemu`). The Windows one has
  `Open Reims vGPU.exe` at its top (`crates/reims-ctl-gui/open`), for the person who unpacks it: it
  starts `bin/reims-ctl-gui.exe`, or says to extract the whole zip where that isn't beside it. Beside
  these, at their paths in the checkout, is the guest's side that reims-ctl embeds, as files: the kext sets
  `guest/prebuilt/` and `guest/prebuilt-arm64e/`, and the option ROM
  `firmware/prebuilt/ReimsGraphics.rom` with its record, `ReimsGraphics.toml`. `VERSION` names the
  commit and vendor/qemu's, and `THIRD-PARTY.txt` lists what is not ours (on Windows, the MSYS2
  packages whose DLLs QEMU loads, with their licence texts in `third-party/`: each package's own,
  or where it installs no licence text, our copies of the texts its licence names, from
  `LICENSES/` and `.github/third-party/`) and what the programs need from the system.
  `third-party/rust/crates.txt` has each Rust crate the programs are built with, by the versions
  the `Cargo.lock` files name, with its licence texts (`release.sh`'s `rust_licences`, from `cargo
  metadata` and the crates' own files). The check of an archive fails where one of its programs
  names a crate that the list lacks.
  VERSION's `committed` line is the commit's time in UTC, by which `reims-ctl update` orders two
  builds of one day.
- The Linux archives need glibc 2.39 and glib 2.80, Ubuntu 24.04's, or newer ones (`release.sh`'s
  `GLIBC_FLOOR` and `GLIB_FLOOR`). They are built in Debian 13's container, and linked against its
  libraries. Its glib is newer, so `scripts/install-ctl.sh` keeps QEMU's files to glib 2.66's
  functions. The check of an archive fails where one of its ELF files does not load in that
  container, a library, version or symbol it names missing (`ldd -r`), needs a newer glibc, calls a
  function of a newer glib, or names a library that `release.sh`'s `LINUX_LIBRARIES` does not list:
  those that Debian 13, Ubuntu 24.04, Arch Linux, Fedora 44 and openSUSE each have under the same
  name. ncurses is not one, as openSUSE's has other symbol versions than Debian's, so QEMU is built
  without its curses display. bzip2's library has no one name (Debian's `libbz2.so.1.0` is
  `libbz2.so.1` in Fedora), so QEMU links Debian's static one. `qemu-nbd`, which names libselinux and
  which nothing of ours runs, is left out. QEMU is built against Debian 13's
  SPICE server, 0.15, and libslirp, 4.8. It leaves out the SPICE server 0.16's multi-plane GL
  scanout (`spice_qxl_gl_scanout2`), which only `-spice gl=on` reaches and reims-ctl never passes,
  and polls libslirp's sockets through 4.8's calls by file descriptor, which 4.9's calls by socket
  replace (`net/slirp.c`): on Linux, a socket is its file descriptor.
- The x86-64 Linux archive, Reims OS's package, and the Windows archive once `vendor/qemu` has
  Rootstock's accelerator for Windows, have Rootstock's monitor in
  `qemu/share/qemu/rootstock.bin`, and its licence texts beside it in `rootstock/`. An install goes on
  without them where Rootstock's release can't be downloaded. The packing tries the download for five
  minutes more, then stops, and it stops where the monitor and QEMU don't go together (`release.sh`'s
  `with_rootstock`).
- Each release also has Reims OS's installer ISO, `reimsos-<version>-x86_64.iso`, and its package
  list, `reimsos-<version>-x86_64.pkgs.txt`, which `SHA256SUMS` covers too. The Reims OS job builds
  them from the same commit, in Arch Linux's container: Reims OS's packages (`os/build-pkgs.sh`),
  whose reims-vgpu is a build of the commit of its own against Arch Linux's libraries (the Linux
  archive links Debian's), and the ISO that carries them (`os/build-iso.sh`), which must stay under
  2 GiB, the most a release takes in one file. The packages are in the release too, with their
  pacman database (`reimsos.db` and `reimsos.files`), all in `SHA256SUMS`, so a release is itself a
  pacman repository ("How an install follows the releases", below). The installer, CachyOS's
  cachyos-calamares, is linked to one version of each library it uses, which Arch Linux can replace
  before CachyOS builds the installer against the new one: the build then takes the version the
  installer was built with from Arch Linux's archive of that day, signed as every package of Arch
  Linux's, for the installer alone: kpmcore as a package of the live system, and of any other
  package the missing library, beside the new version. The installed system has neither. The build
  fails where a library that the installer or one of its modules names is missing from the live
  system. The job then boots each of the ISO's UEFI entries and its BIOS entry in a VM with KVM
  (`os/check-boot.sh`, below), and a failed check fails it; where the runner gives no KVM, the job
  fails without booting. It also checks what the installer's driver step gives an NVIDIA card
  (`os/check-chwd.sh`, below), and a failed check fails it too. A check job installs the packages in
  new containers (`os/check-pkgs.sh` fresh and corrupt), and updates an install through a server of
  its own that answers as the releases do (`releases`, below). Where either job fails, the release
  is made with the archives alone, its notes say that Reims OS's jobs failed, and the run ends
  failed. The run's artifacts keep the ISO and the boot check's serial logs, reads and screendumps
  for 7 days.
- Don't push a change of a file in `.github/workflows` to master while a scheduled run is under
  way, about 45 minutes from 08:00 UTC. GitHub refuses a release of a commit whose workflow files
  differ from the default branch's, with "HTTP 403: Resource not accessible by integration" or a
  404, unless the token has the permission "workflows", which a run's own token can't be given
  ([its documentation](https://docs.github.com/en/rest/releases/releases#create-a-release), a note
  at "Create a release"). `publish` says so where it happens. Running that run again fails the
  same way; the next scheduled one makes the release.
- `.github/release.sh` holds the workflow's steps: the version, the packing, the check of an
  archive unpacked with no install and no checkout (on Linux, that its programs load and need no
  newer glibc; everywhere, that its guest files are the bytes its reims-ctl embeds), the notes,
  and the choice of the nightlies to delete. Run `.github/release.sh` with no arguments for its
  usage.
- A push that changes the workflow, `release.sh`, `os/`, `scripts/install-ctl.sh` (each
  platform's build), `scripts/install.ps1` (which runs it on a user's Windows), `vendor/qemu`, or
  the release of Rootstock that goes with that QEMU (`scripts/rootstock.sh` and
  `crates/reims-ctl/src/rootstock.rs`), on any branch but master, runs it all as a test, making no release and no tag and deleting nothing: it prints what
  each archive holds, their checksums, the commands that would make the releases and the nightlies
  a scheduled run would delete. It also builds the commit as a user does, with no version given, by
  `scripts/install-ctl.sh` and then by that install's `reims-ctl update`, and fails unless their
  `reims-ctl --version` prints the archive's line. Only the run on
  the schedule, on master, and an extra release's publish, and only the first deletes.
- An extra release, between two scheduled ones, is made by hand, and rarely, by a push of master's head to
  `steelbrain/release-now`: `git push origin refs/remotes/origin/master:refs/heads/steelbrain/release-now`
  (`.github/workflows/extra-release.yml`). It makes the nightly and the weekly of that commit, each
  where it has none yet, on any day, and deletes nothing. It fails at once for any other commit. Only
  who may push to this repository can start it: a pull request's run, or a fork's, makes none here.
- A push to `steelbrain/release-rehearsal` rehearses a publish for real: it makes the nightly's
  release under the tag `rehearsal-<version>`, which the prune and the weekly's notes never take,
  reads it back (a pre-release, its files at their sizes, its tag at the commit, one archive
  downloaded against `SHA256SUMS`), then deletes it with its tag, whatever happened before, and
  reads back that both are gone. It runs nowhere else.

The workflow uses the run's own `GITHUB_TOKEN`, with `contents: write` in its publish job alone,
and no other secret. macOS's binaries are ad-hoc signed and not notarized, which would need
Apple's credentials.

### How an install follows the releases

`reims-ctl update` (`crates/reims-ctl/src/update.rs`) builds only where a checkout built it. An
unpacked archive and Reims OS take the releases, the weekly ones or, after `--channel nightly`, the
nightly ones. `crates/reims-ctl/src/release.rs` finds the newest without GitHub's API, which limits
the requests of an address: the newest weekly's tag is where `releases/latest` redirects, and the
newest nightly's is that of `releases.atom`'s `nightly-` entry of the latest day, and of that day's
the last published (`<updated>`), as `scripts/get.sh` and `scripts/get.ps1` read it too. So the
names of the tags and of a release's files, and which releases are marked as pre-releases, are an
interface that installed copies read, and a change to them strands those. Its requests carry
`User-Agent: reims-ctl` and nothing of the user or the machine.

An unpacked archive is updated in its own directory (`release/archive.rs`). The new QEMU goes in
beside the old one, as `qemu-<version>/`, and `bin/reims-ctl`, which runs the QEMU of its own
version, is replaced last, by a rename. So the install is the old one, whole, until that rename, and
a QEMU that a VM runs is never written. `update-channel` in the directory names the channel.

On Reims OS, pacman does it (`release/system.rs`). `/usr/lib/reimsos/reimsos-channel`, of
reimsos-settings, puts the repository `[reimsos]` first in `/etc/pacman.conf`, as an `Include` of
`/etc/pacman.d/reimsos-mirrorlist`, which holds its servers and its signature rule. The installer
runs it, and so does each upgrade of reimsos-settings. `reims-ctl update` looks up the newest
nightly where the system follows those, has the script write the servers, and that runs
`pacman -Syu`. A plain `sudo pacman -Syu` takes the newest weekly too, and on the nightly releases
the last one that `reims-ctl update` found, or the newest weekly once that nightly is deleted.

- The reims-vgpu package depends on the libraries it links by the versions of their interfaces
  (`libslirp.so=0-64`) and on the glibc it needs. Where Arch Linux moves one before our next
  release, pacman refuses the whole update, with nothing changed, rather than leave a QEMU that
  doesn't start; `reims-ctl update` says which library it is, and that a newer nightly may have the
  rebuild. Over the year to 2026-12-21, read from 27 of Arch Linux's daily snapshots, none of the
  libraries whose package declares such a version changed it. 7 of those we link declare none, so
  pacman can't refuse for them.
- The packages are not signed. `SigLevel = Never` is for `[reimsos]` alone: pacman checks each
  package against the SHA-256 in the database, and both come from GitHub over HTTPS, as the ISO
  did. That finds a damaged download. It does not find a release whose files someone with access
  to it replaced, database and all, and those packages would run as root at the next update. A
  release that brings signatures can turn their check on in the same update that installs
  the key, since the rule is in the file that reimsos-channel writes.
- The newest weekly has no packages where its Reims OS jobs failed. The last of the servers is
  `/var/lib/reimsos/no-repository`, an empty repository that reimsos-channel writes, so `pacman
  -Syu` then updates the rest of the system, as it does where GitHub is out of reach. A repository
  that answers with no database at all would stop it for every package.

`os/check-pkgs.sh releases` runs all of this in a container against `os/check-release-pages.py`,
which answers as GitHub's pages do, and so do reims-ctl's tests (`release/tests.rs`) for the
archives.

### Reims OS's boot menus

The ISO boots through UEFI with systemd-boot (`os/profile/efiboot/loader/entries`) and through
BIOS with syslinux (`os/profile/syslinux/syslinux.cfg`). Its initramfs carries the GPUs' kernel
modules, nouveau, i915 and xe among them (mkinitcpio's kms hook), which load as the initramfs's
udev finds their cards.

- UEFI's default entry, "Reims OS installer", boots with `module_blacklist=nouveau`. On an NVIDIA
  card the live session then draws on the framebuffer the firmware set up (simpledrm), which
  nouveau would otherwise take over in the initramfs. The installed system is not affected: on an
  NVIDIA card it boots NVIDIA's own driver, whose package blacklists nouveau.
- UEFI's second entry, "Reims OS installer (safe graphics)", is the default's with `nomodeset`,
  for a screen that stops during boot: the GPUs' kernel drivers drive no card, and the live
  session draws on the firmware's framebuffer whatever the GPU. It is the fallback where another
  driver than nouveau stops a boot, such as i915 or xe, which load at the same point.
- BIOS's one entry, "Reims OS installer", boots with `vga=0x318` and `module_blacklist=nouveau`.
  `vga=0x318` has the kernel's setup code set VESA mode 0x118 (1024x768, true colour) through the
  card's video BIOS, a framebuffer the kernel gives simpledrm; without it a BIOS boot starts in
  text mode, which gives simpledrm none. On an NVIDIA card the live session then draws on that
  framebuffer, as on UEFI. A video BIOS that lacks mode 0x118 has the kernel wait 30 s at its
  video mode prompt and then start in text mode, with no DRM card (measured under SeaBIOS with a
  mode its standard VGA lacks): with nouveau kept off, a machine whose only GPU is an NVIDIA card
  then shows no live session, and its UEFI boot is the way to install.

`os/check-boot.sh` boots each UEFI entry once in a VM, with virtio-vga under OVMF and no
network, and the BIOS entry once, under SeaBIOS with QEMU's standard VGA, whose DRM driver
(bochs) it keeps out at syslinux's prompt (`modprobe.blacklist=bochs`) so that only the video
BIOS's framebuffer can give a DRM card. It reads the guest over its serial console: the default
entry's command line, nouveau not loaded and refused by the kernel, and the session's sway; the
safe graphics entry's command line, its DRM card on simpledrm, and the session's sway; the BIOS
entry's command line, nouveau not loaded and refused, its DRM card on simpledrm, and the
session's sway. In each the installer's window must show within 120 s of the session. Each boot
that read its guest ends by the guest's own power-off, which a shell on its serial console asks
for and does not wait on: QMP's `SHUTDOWN` event with the reason `guest-shutdown` must come
within 60 s, which fails the entry otherwise, and the check then has the guest's kernel list
its tasks on the serial console and names the programs that still ran; QEMU is quit only after
that ([lessons.md](lessons.md)). A UEFI boot whose serial console holds nothing past OVMF's
line for starting systemd-boot, that line or none, and has not grown for 60 s, is booted once
more with new UEFI variables: OVMF stalled after its screen set-up on a release's runner, and
on the same QEMU and OVMF in the lab with a vCPU busy and QEMU's main loop idle, until a QMP
command released it. The restart is printed on the entry's line (`restarts=1`) with the CPU
seconds of QEMU's main thread and vCPU threads over the quiet seconds, the stalled attempt's
serial log and screendump are kept, and a second stall fails the entry. The release's job runs
these boots on the QEMU of the reims-vgpu package it has just built, with that install's own
UEFI firmware and SeaBIOS, rather than on Arch Linux's, whose qemu-system-x86 11.1.4-1 with
edk2-ovmf 202611-1 stalls in OVMF on about one UEFI boot in six until a QMP command wakes it.
The check reads QEMU's own log of the serial console from the VM's start, not the script's
socket, which gets only what the VM writes while it is connected; `os/check-boot-test.py` tests
it and the power-off. These entries have not been booted on a machine with an NVIDIA card: the
release job and the lab (`os/check-boot.sh`) boot the ISO in VMs alone.

### Reims OS's session

An installed Reims OS starts into its user's session, which ly logs in on the second console: sway
with Arch Linux's configuration, `/etc/sway/config`, which reads reimsos-settings'
`/etc/sway/config.d/60-reimsos.conf` last. That file sets:

- the start: reims-ctl's window, `reims-ctl-gui`. sway opens it as the session starts and not at
  a reload of its configuration;
- the layout: each window takes the whole screen under the bar, in front of the others, with a
  tab above it for each window. A VM's window so opens in front of reims-ctl's at full size, and
  that one shows again once it closes. Closing reims-ctl's window stops no VM: each runs in a systemd
  scope of its own, for which the session has the user's systemd manager outlast the login
  (`loginctl enable-linger`), as sway runs outside it;
- the keyboard's layout, from `/etc/profile.d/reimsos-session.sh`: the installer writes it to
  `/etc/X11/xorg.conf.d/00-keyboard.conf`, which sway does not read. `localectl set-x11-keymap
  LAYOUT` changes it, from the next login. The live session's `reimsos-live-keyboard` gives sway
  the installer's choice as it is made;
- the background, which shows while no window is open: reims-vgpu's mark on black;
- the bar (waybar, with reimsos-settings' `waybar.json` and `waybar.css`), whose reims-ctl button
  brings reims-ctl's window to the front, or opens it again, and whose Terminal button opens a
  terminal (foot). It names the keys to open a terminal, open an app, close a window, and log out
  or shut down, and shows the network, the sound, a laptop's battery and the time. A click on the
  network opens the list of networks (nmtui), and on the sound pavucontrol. The keys are Arch
  Linux's. While a VM's window has the keyboard they go to macOS, until Ctrl+Alt+Super, which the
  window's title and tab name;
- Windows+D, which lists the installed apps (wofi), reims-ctl among them, where Arch Linux's
  configuration lists every command;
- Windows+Shift+E, which asks whether to log out, restart or shut down
  (`/usr/lib/reimsos/reimsos-leave`). logind allows the person at the machine all three without a
  password (its polkit rules for an active session). A restart or shutdown ends a running VM as a
  cut of its power does, and a logout takes its window for good while the VM runs on, so where
  one runs, a second bar names the VMs and offers to go on anyway or to go back. The computer's
  power button brings up the same bar while one runs, and shuts down otherwise.
  logind itself refuses a restart or shutdown meanwhile, from the menu or a terminal, unless told
  to go on (`systemctl poweroff -i`): reims-ctl holds one of its locks while macOS runs
  (`crates/reims-ctl/src/shutdown_lock.rs`).

Anyone at the keyboard has the whole machine: an installed Reims OS starts into the user's session
and asks for no password there, and no password logs in from the network. The installer asks for
no name and no password. Its module `reimsos-user`, in place of Calamares's users page, makes the
user `reims` and names the computer `reims-os`, and its step `shellprocess@reimsos-no-password`
runs reimsos-settings' `/usr/lib/reimsos/reimsos-no-password` in the installed system, which sets
up:

- ly, which logs the user in to sway once as it starts (`auto_login_user` and
  `auto_login_session` in `/etc/ly/config.ini`). After a logout it shows its login, which takes
  the empty password. Calamares's own step for this, displaymanager, does not know ly;
- the user's password, empty rather than locked, so that `passwd` sets one. Root's is locked, so
  a start that ends in systemd's emergency mode gives no shell there;
- sudo (`/etc/sudoers.d/90-reimsos-no-password`) and polkit
  (`/etc/polkit-1/rules.d/49-reimsos-no-password.rules`), which ask the wheel group for none;
- the SSH server, installed and not started, which takes keys alone
  (`/etc/ssh/sshd_config.d/10-reimsos-no-password.conf`).

A disk the installer encrypts still asks for its passphrase at each start.

`os/check-session.sh`, in the release's `os-check` job, starts that session in a container, on
sway's headless backend, from the packages the release built, and checks each of these, with a
picture of each step.

### The disk Reims OS needs

The installer's welcome page requires a disk of 32 GiB (`reimsos-welcome.conf`): the system takes
about 11 GiB, 4 of them its boot partition's, and its updates and their snapshots need room.
Calamares counts every disk that is connected, the one it runs from included. Where no other disk
has 100 GiB, `reimsos-live-disk` says in a bar over the installer that a macOS VM needs 40 GiB
more.

### Reims OS beside another Linux

A disk's systems share its EFI system partition, and those that start with Limine share its
`limine.conf`, in which Limine's entry tool finds each system's entry by a machine-id comment.
CachyOS's bootloader step writes that file anew, so the installer keeps a copy of it before
(`limine.conf.before-reimsos`, beside it) and `reimsos-boot-entries` puts the other systems'
entries after Reims OS's: CachyOS's, an earlier Reims OS's (named "Reims OS (installed before)")
and those of a `limine.conf` elsewhere on the partition, which would hide Reims OS's own if it
stayed in `EFI/limine`. An entry whose root file system is on no disk any more is left out. The
session check runs both steps on such a partition's files.

### NVIDIA's drivers on Reims OS

The ISO carries no NVIDIA driver: its live session draws on the firmware's framebuffer
(simpledrm) on an NVIDIA card, and the installer installs the driver into the installed system.
Its driver step is CachyOS's chwd (Calamares's chwd job runs `chwd --autoconfigure` in the
installed system after pacstrap), which installs, for each GPU, the matching profile of highest
priority in its `graphic_drivers/profiles.toml`, from the repositories, as the rest of the online
install does: the install needs the network, which the installer's welcome page requires. By
NVIDIA's generation, the ISO's chwd (1.25.0) chooses:

- Turing (RTX 20 and GTX 16) and every later card, the RTX 50 series among them:
  `nvidia-open-dkms`, NVIDIA's open kernel modules, prebuilt for each CachyOS kernel installed
  (`linux-cachyos-nvidia-open`), with `nvidia-utils` and NVIDIA's libraries;
- Maxwell, Pascal and Volta (the ids in chwd's `nvidia-580.ids`): `nvidia-dkms-580xx`, NVIDIA's
  closed 580xx driver, which DKMS builds;
- Kepler (`nvidia-470.ids`): `nvidia-dkms-470xx`, NVIDIA's closed 470xx driver;
- Fermi and older (`nouveau.ids`): `nouveau`, the base's choice, unchanged.

The driver packages of the first three, `nvidia-utils`, `nvidia-580xx-utils` and
`nvidia-470xx-utils`, each blacklist nouveau and nova (`/usr/lib/modprobe.d/`, read from the
repositories' packages on 2026-12-08), so nouveau stays off the installed system wherever chwd
installs NVIDIA's driver. On that driver sway shows a swaynag bar saying that proprietary GPU
drivers are not supported, unless `SWAY_UNSUPPORTED_GPU=true` is set, which reimsos-settings'
`/etc/profile.d/reimsos-session.sh` does on every machine.

No machine with an NVIDIA card has run the install. `os/check-chwd.sh`, in the release's Reims OS
job, checks the ISO's own chwd and profiles: chwd's choice for fake cards (a PCI tree of its own
in a mount namespace, the chassis read as a desktop's), which must be `nvidia-open-dkms` for a
Turing card and a 50-series card, with what a Pascal card and a Fermi card get printed; that the
open profile's packages, with the modules of the kernels the installed system has when chwd runs
(`linux-cachyos` and `linux-cachyos-lts`, which `reimsos-kernels` removes after it), resolve in
the repositories on the build's day; and that `linux-cachyos-nvidia-open`'s `nvidia.ko` is built
for the ISO's kernel (its vermagic), so a kernel update whose module is not yet built fails the
job.

## The Rust library

[architecture.md](architecture.md) describes the crates, threads and locks, the raise and death
model, the platform boundary, the APIs, the option ROM and QEMU. Each module's `//!`
doc holds its area's ordering contracts and the measured platform facts it relies on.

### Crates

| crate | path | role |
|---|---|---|
| `reims-vgpu-vulkan` | `crates/reims-vgpu-vulkan` | `core` (`src/core.rs`, `src/core/`), what the platform and the device share, generic over `P: Platform`: the platform traits, the runtime, raises and deaths, the testkit, using nothing else of the crate; and the `Platform` over metal2vulkan-runtime, `RtPlatform` (`src/rt_platform.rs`, `src/rt_platform/`), the library's only one: on Linux and Windows, and on macOS on Mesa's KosmicKrisp; the pick of the host's GPU (`src/device_choice.rs`); its OS services (on macOS Mach VM, threads and the Objective-C message layer the window's AppKit side sends through), and the library's shaders (`src/gpu/shaders.metal`) |
| `reims-vgpu-window` | `crates/reims-vgpu-window` | the device's own window: AppKit's on macOS, SDL3's on Linux and Windows, its input and the host's screens; knows nothing of devices or displays. `features.md` lists what the window does, each entry deliberate |
| `reims-vgpu` | `crates/reims-vgpu` | the public Rust API: the reims-graphics device over the platform, its Metal-call decoder and its window; the process's platform |
| `reims-vgpu-c` | `crates/reims-vgpu-c` | the C API (`rvg_*`, `include/reims_vgpu.h`), which QEMU links; `cdylib`, `staticlib` and `rlib` |
| `reims-vgpu-video` | `crates/reims-vgpu-video` | the reims-graphics device's video on the host, independent of the library and QEMU: `core` (what the video arms share), `codec` (the codecs above the hardware, in plain Rust), `paravirt` (the host's side of an arm64 guest's VideoToolbox), `known_streams` (streams whose every decoded sample is known, for checks of a decoder), on Linux and Windows `vaapi` (VA-API through libva) and `nvidia` (NVDEC and NVENC over the CUDA driver API), their libraries loaded at run time, and on macOS `videotoolbox` |
| `reims-vgpu-video-conformance` | `crates/reims-vgpu-video/conformance` | the test streams' readers and writers the video examples use: MP4 in and out, and frames hashed as ffmpeg's `framemd5` does |
| `reims-vgpu-graphics` | `crates/reims-vgpu-graphics` | the reims-graphics device (1234:5247, `docs/graphics-kext/design.md`): its wire format, whose C header (`include/reims_graphics_wire.h`) the guest's kext and option ROM include, and its host side |
| `reims-vgpu-wireless` | `crates/reims-vgpu-wireless` | the host side of the guest's Wi-Fi and Bluetooth: in its module `bluetooth`, the controller of a USB Bluetooth adapter (`rvg_bluetooth_device_*`, QEMU's `usb-reims-bt`), which answers the guest's own Bluetooth stack and links to the arbiter below; and, in its module `station`, the host side of the reims-wlan device (`rvg_station_*`, QEMU's `reims-wlan`), whose guest driver is `guest/wlan`: the device's wire format and its C headers (`include/reims_wlan_wire.h`), and the guest's scans and joins carried out on a radio; in its module `awdl`, the device's second part (`rvg_awdl_*`), the guest's direct Wi-Fi link, over `reims-vgpu-awdl`; and nothing of the platform |
| `reims-vgpu-bt-arbiter` | `crates/reims-vgpu-bt-arbiter` | the Bluetooth sharing arbiter: one host adapter (R) shared between the host's stack (H) and a guest's (G), each answered as a controller of its own; commands onto R one at a time, the host's first, each stack given one credit; every connection handle owned by one stack; vendor commands and stored-key writes never reach R; every queue and table bounded; the arbiter itself plain state over HCI bytes, with no threads and no clock, which its runner (Unix) drives over file descriptors in one thread, a guest's stream at a time from a UNIX socket; and its binary, `reims-vgpu-bt-arbiter`, which on a Linux host opens R's user channel and H on /dev/vhci and runs it |
| `reims-vgpu-awdl` | `crates/reims-vgpu-awdl` | the radio's end of AWDL, Apple's direct Wi-Fi link, for a guest whose macOS runs the rest of it: its frames, its clock of windows, when each of the guest's frames goes on the air, and a made-up air that needs no radio; plain state over bytes, with no threads and no clock, and every queue and table bounded; and the messages between a guest's process and the service that has the radio, which `reims-vgpu-wireless`'s module `awdl` sends |
| `reims-vgpu-awdl-radio` | `crates/reims-vgpu-awdl-radio` | the service that puts a guest's AWDL on a Linux host's own Wi-Fi card, `reims-vgpu-awdl-radio`: a Wi-Fi Direct group owner and a listening interface beside the host's connection, which the kernel deletes however the service ends; on which channel, 6 or where the guest's peer is most while a file goes; what a guest may send and for how much of the air's time; and `--check`, which says whether this host's card can do it. Its rules are plain state over bytes; `tools/hwsim.sh` runs the whole of it on the kernel's made-up cards (mac80211_hwsim) in a throwaway KVM guest, with NetworkManager there, and needs no root and no radio |
| `xtask` | `xtask` | `cargo xtask`, below |

### Build and test

Run from the repository root. `cargo xtask` is an alias for `cargo run --package xtask --`
(`.cargo/config.toml`), and with no command it lists the commands.

```sh
cargo build --workspace
cargo nextest run --workspace
cargo xtask check          # the lints, rustfmt, clippy and every test (AGENTS.md says when)
make check-ctl             # reims-ctl's, reims-ctl-gui's and reims-restore's checks
cargo xtask dist           # target/dist-vulkan: the library, its header and reims-vgpu.pc,
                           # for a host that links it through pkg-config
cargo xtask metallibs      # on a Mac: the Vulkan platform's metallibs and their record
```

| command | what it does |
|---|---|
| `header [--check]` | `include/reims_vgpu.h` from cbindgen; `--check` fails when the committed header drifts from cbindgen's output |
| `dist` | the library as a plain library, below |
| `metallibs` | the Vulkan platform's metallibs and their record, `metallibs.toml`, compiled on a Mac into `crates/reims-vgpu-vulkan/metallibs`, which every build takes them from, but a Mac's where a shader's source changed since |
| `check` | the paths', the testkit's and README.md's checks, `header --check`, the records of the prebuilt option ROM and kext set, rustfmt, clippy and the tests ([architecture.md](architecture.md) 13.1); `--lints` runs every step but the tests, and `--tests` the tests alone; `--since REV` lints and tests only the crates a change reaches (below) |

`cargo xtask check` tests with the testkit features, and lints with every feature too. On a Mac and on Linux it also
clippy-checks the Linux targets that are not the host's own, of `x86_64-unknown-linux-gnu` and
`aarch64-unknown-linux-gnu`, and the Windows target, `x86_64-pc-windows-gnullvm`; it adds them to the
toolchain itself (`rustup target add`), as `rust-toolchain.toml` lists none, so that an install from
source downloads its own host's standard library alone. Its cargo steps run in the environment it was started in,
incremental as cargo's dev and test profiles are, so a check run again after a fix rebuilds what
the fix changed.

`cargo xtask check --since REV` is the check while a change is being made; the whole one runs once,
on the batch that lands. It takes the files changed since the branch left REV, uncommitted and new
ones among them, and runs clippy (for this host, both Linux targets and Windows, as the whole check does) and the
tests for the crates they are in, the crates that depend on those, and the crates that read them:
sources name files of other crates and of `guest/`, `tests/` and `docs/`, and
`xtask/src/since.rs` finds the names. It prints each crate with the reason. A change to a
`Cargo.toml`, `Cargo.lock`, `.config`, `.cargo` or the toolchain, or to a file no rule there knows,
takes the whole workspace. The other lints read the whole tree every time. It runs none of `make
check-ctl`, and says where a change reaches it. This check and the whole one take each other's
builds.

#### A local metal2vulkan

To build on a metal2vulkan that isn't pushed or pinned yet, keep a file outside both repositories,
say `m2v.toml`, that names a checkout of it:

```toml
[patch."https://github.com/steelbrain/metal2vulkan"]
metal2vulkan.path = "/path/to/metal2vulkan/crates/metal2vulkan"
metal2vulkan-runtime.path = "/path/to/metal2vulkan/crates/metal2vulkan-runtime"
```

and give it to each cargo command, after the subcommand: `cargo nextest run -p reims-vgpu-vulkan
--config /path/to/m2v.toml`, and `build` and `clippy` alike. Cargo then builds the checkout as it is,
uncommitted edits among them. `Cargo.lock` stays as committed, unless the checkout's own
dependencies differ from the pin's. `cargo xtask` runs its cargo steps on the pin, so a change that
needs the newer metal2vulkan is checked and lands after the pin has moved.

The shader cache's key holds metal2vulkan's `SEMANTICS_VERSION` and none of its code, so a changed
copy that keeps the version reads shaders of the code before the change. The tests on a local copy
therefore keep a cache beside each test program, new with each build; a QEMU linked with one takes
the user's own (`~/.cache/reims-vgpu-rt`), so run it with `HOME` set to an empty directory.

#### Building through kache

[kache](https://github.com/kunobi-ninja/kache) is a compiler cache: run in front of rustc, it stores
each unit's outputs on the host, keyed by everything the unit is built from, and restores them as
clones of the stored files (APFS clones on a Mac, reflinks on btrfs), so a worktree builds only the
units no tree on the host built before. It is a tool on the PATH, version 2.0.0 or later (`cargo
install --locked kache --version 2.0.0`, which installs `kache` and `kache-engine` together; run
`kache daemon restart` after an upgrade), never a dependency and never Cargo's configured wrapper:
a host without it builds as before. A
developer's builds take it up through `scripts/internal/dev-env.sh`, sourced from the worktree's
root before each cargo command:

```sh
. scripts/internal/dev-env.sh && cargo nextest run -p reims-vgpu-vulkan -E 'test(/^core::/)'
```

which, where `kache` is on the PATH, sets `RUSTC_WRAPPER=kache`, `KACHE_LOCAL_ONLY=1` and
`KACHE_BUILD_SCRIPT_HERMETIC=1` (0 for `cargo check`, `clippy` and `doc`, below), and leaves the build
incremental (it unsets `CARGO_INCREMENTAL`).
`cargo xtask check` and `make` run their cargo steps in the environment they are started in.

Builds are incremental, and kache keeps their incremental state (`adaptive_incremental` and
`seed_incremental` in the host's configuration, below). A unit whose inputs match an entry in the
store is restored from it. A workspace crate or path dependency whose sources or dependencies
changed since its last build in the same target directory (an edit, a pull, a branch switch, a
rebase) compiles incrementally instead, with incremental state of its own in the target directory,
and kache neither stores nor restores it for up to eight builds, each within 15 minutes of the
last. A compile error keeps the state. A worktree's first incremental compile of a unit imports
compatible finished incremental state from another worktree's build of it on the host, as clones,
so a new worktree's edits start warm (rustc 1.98 or later).

kache seeds only between target directories inside their worktrees, cargo's default `target/` with
no `CARGO_TARGET_DIR`. It maps the compiler's working directory, the worktree's root, to one path
(`-Zremap-cwd-prefix=/src`), and a target directory elsewhere puts a path of its own in the
compiler's arguments, so each target's state is compatible with no other's.

A unit is shared between worktrees when nothing it is built from names the worktree's path, and a
build script's run when nothing it writes does. So the tests find the tree at run time: they read
`CARGO_MANIFEST_DIR` and `OUT_DIR` with `std::env::var_os`, which cargo and nextest set for a
package's test processes (`OUT_DIR` where the package has a build script), and
`CARGO_TARGET_TMPDIR`, which neither sets at run time, the same way, with the system's temporary
directory in its place (measured with cargo 1.98.1 and nextest 0.9.140). `env!` of any of them
compiles the worktree's path into the test. `include_bytes!` and `include_str!` compile in a file's
bytes, which kache keys by content, so a test includes a fixture unless the fixture's bytes name the
worktree, and then reads it at run time. These are built again in each worktree:
- `xtask` and its tests: the binary finds the repository from where it was built
  (`env!("CARGO_MANIFEST_DIR")`), so a run of another tree's binary acts on the tree that built it;
- on a Mac, the Vulkan crate's build script, whose AIR files name their sources' paths: a
  workspace package's hermetic run (below) is keyed by its manifest directory.

A build script runs hermetically (`KACHE_BUILD_SCRIPT_HERMETIC=1`): kache runs it with its `OUT_DIR`
in the store, under `out-dirs/v2/`, in a directory named by everything the script sees but its
`OUT_DIR`, and makes the target directory's `OUT_DIR` a link to it. So worktrees share a registry
package's run even where what it writes names its `OUT_DIR`, as SDL3's library does (`sdl3-sys`). A
run kache cannot share (one that fails, writes outside its `OUT_DIR` or declares other inputs) runs
in the target directory, as without it. kache's gc removes a run no target directory has linked to
for a week; removing the store leaves the links dangling, so remove the target directories built
through it with it.

`cargo check`, `clippy` and `doc` share no build script's directory: `dev-env.sh` makes `cargo` a
function of the shell that turns the switch off for them, and `cargo xtask check` and the Makefile
turn it off for theirs. With it on, kache 2.6.0 refuses a crate now and then, in a new target
directory most of all: "the existing OUT_DIR for ash links to a sealed build-script run". It shares a
script's directory only with a crate whose dependencies hold no macro. Its proof of that has each
library's times in it, and Cargo sets those again of a library it only checked, once kache has ended.
A crate that starts after that counts as one with a macro. The same command then fails again in that
target directory; `cargo clean -p CRATE` mends it, as a new target directory does. A build that meets
it (`nice cargo clippy` goes past the function) is mended so too.

With kache 2.6.0 a new worktree often builds SDL and jemalloc again all the same: it shares their
runs only while each compile of them can show that no dependency runs a macro, and one that cannot
leaves a marker, `out-dirs/writable-consumers/PACKAGE-HASH` in the store, which stops the sharing for
every worktree on the host. It also stores no crate that has both a build script and a macro among
its dependencies while the switch is on, most of this workspace among them, so a second workspace's
build of one tip took 53 s where the first took 51 s (**measured** 2026-12-25, an i9-13900H). A
wrapper that turned the switch off for those crates took 4.5 s on a store without the markers and
57 s with them, and a build without it wrote one again within nine minutes, so there is none.

A job on another machine builds through kache too: its body sources `scripts/internal/dev-env.sh`
before cargo and never clears `RUSTC_WRAPPER`, since its workspace is one more worktree there.

A second worktree's build of a tree the host has built, tests and all, took 1.5 s on a Ryzen 7
7840HS and 9.5 s on an M3 Max beside other work (**measured** 2026-10-26).

kache does not restore what a build script writes outside its `OUT_DIR`. The one such write here,
`cargo xtask metallibs`' export, always runs: the export rewrites the record it declares as an
input, and kache records no run whose declared input changed while it ran (measured with kache
1.2.2).

Each host keeps one configuration, `~/.config/kache/config.toml`, read by every build through
kache on it:

```toml
[cache]
local_only = true                   # no remote storage, no planner: nothing leaves the host
local_max_size = "100GiB"           # the store's ceiling, kept by kache (40GiB on Linux)
daemon_idle_timeout_secs = 1800     # the daemon exits when idle
auto_clean_orphaned_targets = false # kache never removes or rewrites a target directory
auto_share_target_files = false
auto_clean_unused_units_days = 0
auto_clean_idle_targets_days = 0
auto_recover_targets = false
seed_new_targets = false            # nor copies one tree's build units into another's
adaptive_incremental = true         # a unit being edited compiles incrementally
seed_incremental = true             # its incremental state seeded from another worktree's
```

Never run `kache init`, which writes the wrapper into `~/.cargo/config.toml` for every project on
the host, links compiler shims into the shell's PATH and installs a login service, nor `kache
login`. A script that gives its build a home or XDG directories of its own, as one that installs
reims-ctl does, names no path of kache's: `dev-env.sh` names the store and the configuration of the
user's account (`KACHE_CACHE_DIR`, `KACHE_CONFIG`), and they hold after `HOME` changes. Job scripts that
named Linux's store themselves filled a second one of 10 GiB on a Mac.

kache's store is under `~/Library/Caches/kache` on a Mac and `~/.cache/kache` on Linux:
`kache stats` shows its size and limit, `kache explain CRATE` why a unit missed, and removing the
directory (with no build running) empties it. kache 2 compiles through its daemon (`kache-engine`),
which a build through kache starts where none runs, as `kache stats` does, and which exits after
`daemon_idle_timeout_secs` with nothing to do (`kache daemon stop` ends it at once). The
ceiling counts what the store alone holds: evicting a file still cloned into a target directory
frees nothing, so kache keeps it until that target directory is gone.

#### One build for several GPUs

A tip's tests run on several Linux GPUs from one build of them:

```sh
scripts/internal/test-archive.sh --build-on NODE 1002:744c 8086:a7a0 10de:1e87
```

One potluck job builds the tests on NODE, through kache and holding no GPU, into an archive
(`cargo nextest archive`). Then a job per card, all at once, copies the archive over the network
storage the Linux nodes mount (`git config land.archives` names a directory there) and runs it from
its own checkout (`--workspace-remap`), compiling nothing. The script prints each card's result and
fails where one failed; its header says how a run is held to the GPU its job holds, and what is
left behind. A machine that does not mount the storage builds its own: a job with no GPU that ends
in `--no-run`, then the tests in its workspace.
A card's job took 26 s on an Iris Xe and 34 s on an RX 7900 XTX, where one that built the tests
itself took 72 s and 111 s, 49 s and 82 s of them compiling with the GPU held (**measured**
2026-12-25, each build after a change to the Vulkan crate, with the same 5,127 tests and results).

What a test reads must therefore not name the machine that built it: its files by
`std::env::var_os("CARGO_MANIFEST_DIR")`, as above, and its programs beside
`std::env::current_exe()`. `env!("CARGO_MANIFEST_DIR")` passes where the build's workspace is still
there and fails on every other machine.

`--alone CARD` has a job of its own run the tests that make an rt device once more on a Radeon, one at a
time, with the machine to itself and each test from the card's lowest clock. Work beside a test keeps the
clock up, and hides faults that a desktop at rest shows ([lessons.md](lessons.md)). On a Radeon 780M the 948
tests took 130 s so (**measured** 2026-12-30).

#### Dist

```sh
cargo xtask dist                   # release, into target/dist-vulkan
cargo xtask dist --profile dev --out build/dist
```

`cargo xtask dist` builds `reims-vgpu-c` and writes the library for a host that links it the way it
links its other dependencies, through pkg-config: the header, the static library, the package and the
license ([architecture.md](architecture.md) 11.3). QEMU links `libreims_vgpu.a`, so the library is
part of its binary; the C API's tests link the `cdylib` Cargo builds beside them. The library is
built on the Vulkan platform, its only one. `CARGO_TARGET_DIR`
moves every output, the dist tree included, out of `target`.

#### The link order

On Linux the archive lays out the library's functions that `crates/reims-vgpu-c/link-order.txt`
lists ahead of the rest of its code, in the list's order: `dist` renames each one's section to
`.text.sorted.NNNNNN`, which GNU ld's default script sorts by name ahead of `.text`, and prints how
many of the list's functions it placed (`xtask/src/dist/order.rs`). The list names functions as GNU
`nm -C` prints them, without crate disambiguators, so a new metal2vulkan pin keeps it; a function
renamed or removed since is skipped, and a stale list costs only the order's speed, never the build.
`dist` warns where more than a tenth of the list is gone. To refresh it, on a Linux host: build the
tree's dist and QEMU linked by lld (`make qemu QEMU_CONFIGURE=--extra-ldflags=-fuse-ld=lld`); record
QEMU's threads with the LBR's taken branches while the guest's desktop works (`perf record -e
cycles:u -j any,u,save_type -p <QEMU>` over window drags and Apps opening and closing); count each
call or jump between two of the binary's functions into a call graph, one `caller callee count` a
line, which lld reads; link QEMU again with `-Wl,--call-graph-ordering-file=<graph>`, so lld
clusters callers with their callees; then `cargo xtask link-order <that qemu-system-x86_64> <graph>`
rewrites the list from that binary's order.

### Profiles

Set in `Cargo.toml`: `dev` for the tests, `debugging` for a debugger and `release` for the product,
each with its reasons in [architecture.md](architecture.md) 2.3.

### Features

- `reims-vgpu-window/sdl-no-link`: SDL left unbuilt, for the clippy of a Linux or Windows target
  that isn't the host's own.
- `reims-vgpu-vulkan/testkit`: `core::testkit` for other crates' tests.
- `reims-vgpu/testkit`: the same, through the public crate, and each handle's core object.

[api.md](api.md) section 2 lists the device's settings and the environment variables the library
reads.

## License

The repository is free software under the GNU General Public License, version 2 or later, or the
GNU Lesser General Public License, version 3 or later, at the recipient's choice:
`GPL-2.0-or-later OR LGPL-3.0-or-later`, the workspace's `license` in `Cargo.toml`.
[LICENSE](../LICENSE) says so, and `LICENSES/` holds the texts, the GPL's version 3 among them, since
the LGPL's version 3 adds its permissions to it.

QEMU (`vendor/qemu`) keeps QEMU's licenses. The crates the build takes keep their own:
metal2vulkan's, which the Vulkan platform links, and SDL3's sources, which the window crate builds
and links statically, among them.
