# Running macOS 27 on x86-64 with reims-vgpu

This branch carries the changes and the operating notes used to run an
existing macOS 27.2 x86-64 guest on reims-vgpu. It is a working guide for
this fork, not an upstream release note and not a general macOS installer
guide.

The tested path is:

- an existing `mac27` VM, made from the Golden Gate OpenCore image, with
  macOS 27.2 already installed;
- the Windows x86-64 host below, with WHPX, 6 vCPU and 16 GiB of guest RAM;
- QEMU with the `reims-graphics-pci` device and the matching
  `ReimsGraphics.rom`;
- a display of 2848x1608, with WindowServer driving the Reims device.

## Tested host and guest

These are the machine this guide was written on and the VM it booted,
read from Windows and from the guest. They are one data point, not a
supported-hardware list.

Host:

| Item | Value |
|---|---|
| Machine | Lecoo N155A laptop |
| OS | Windows 11 Pro, `10.0.26300`, build 26300, 64-bit |
| CPU | AMD Ryzen 7 H 255 w/ Radeon 780M Graphics, 8 cores, 16 threads |
| Host RAM | 33,035,005,952 bytes (30.8 GiB) |
| GPU | AMD Radeon 780M Graphics, PCI `1002:1900`, driver `32.0.32029.2010` |
| Vulkan | 1.4, AMD proprietary driver 26.11.2 (LLPC), 10.76 GiB device-local |
| Hypervisor | Windows Hypervisor Platform, `-accel whpx,hyperv=off` |
| Guest RAM on the host disk | 100 GiB virtual qcow2, 40.5 GiB allocated |

`Win32_VideoController.AdapterRAM` reports 1 GiB for this GPU, which is a
32-bit WMI field; the 10.76 GiB device-local figure is the one Vulkan
reports and the one the VM has.

Guest:

| Item | Value |
|---|---|
| macOS | 27.2.1, build `26B131` |
| Kernel | Darwin 27.2.0, `xnu-13432.41.4~25`, `x86_64` |
| CPU / RAM | 6 vCPU / 17,179,869,184 bytes (16 GiB) |
| Disk | NVMe, qcow2, 100 GiB virtual |
| OpenCore image | raw, 285,212,672 bytes (272 MiB), GPT with a FAT32 ESP |
| Firmware | OVMF code 3,653,632 bytes, variables 540,672 bytes |
| Display | 2848x1608, 120 Hz, "UI Looks like 1424x804" |
| GPU | Reims Display, vendor `0x1234`, device `0x5247`, Metal 3 |

Host tools seen in the run: QEMU 11.1.90 (the tree at
`D:\reims-ctl-data\qemu\20261211-52f7aaf5a`), `reims-ctl` built from
`f86c73ab8`, and MinGW's LLVM toolchain in MSYS2's CLANG64 shell for the
build.

The guest reached the desktop with Darwin 27.2.0
(`xnu-13432.41.4~25`), and About This Mac reports the presented
iMac20,1 with the host's Intel Core i7 family. The screenshots below are
from that run: the desktop with About This Mac open, and the login window
before signing in.

![macOS 27 desktop with About This Mac on the tested x86-64 VM](docs/images/macos-27-desktop.png)

About This Mac reports:

| Field | Value |
|---|---|
| Model | iMac |
| Chip | 3.8 GHz 8-Core Intel Core i7 |
| Memory | 16 GB 2666 MHz DDR4 |
| Serial number | 9VT7B65NM7UZ |
| macOS | Golden Gate 27.2.1 |

The login window of the same VM:

![macOS 27 login window on the tested x86-64 VM](docs/images/macos-27-login.png)

The guide is intentionally explicit about what was **not** measured. No
Geekbench, Cinebench or Metal benchmark score was captured. The numbers in
"Measured performance" are runtime counters from the graphics stack and
the guest's login-window session, not benchmark scores.

## The failure this fixes

`reims-ctl update-opencore` (and the renewal a start performs when it finds
older reims-vgpu kexts) used to have `reims-util` build a completely new
OpenCore image. That image contained the guest kexts reims-ctl carries, but
not the OpenCore support kexts, drivers and patches an existing Golden Gate
image had.

For the tested `mac27` image, the difference was:

| Part | Golden Gate image | A freshly generated image |
|---|---|---|
| `Kernel > Add` | 10 kexts | 0, or only the 3 Reims kexts |
| Support kexts | Lilu, CryptexFixup, IntelCommpage, HaoExec, VirtualSMC, AppleIntelCPUPowerManagement and its Client | missing |
| Drivers | OpenRuntime, HfsPlus, `apfs_aligned` | no APFS driver |
| `Kernel > Patch` | 5 entries | 2 entries |

Booting the regenerated image with either QEMU build stalled after
OpenCore handed control to XNU, because macOS no longer had the support
kexts, the APFS driver or the three missing kernel patches. QEMU and the
three Reims kexts were not the problem: the same QEMU booted the old image,
and the old QEMU stalled on the new image too.

The fix in this branch does not replace the image. It copies the old raw
image and replaces **only the three carried Reims kext bundles** in place.
Everything else stays byte for byte, including the other kexts, the APFS
driver, `Kernel > Patch`, `config.plist`, the Mac identity and the picker.

## What is in this branch

The branch combines two changes and this guide:

1. **A merging renewal** (`opencore::renew`).
   When the old image is raw, its config loads every carried bundle, each
   bundle's executable path matches the carried path (when the config names
   one), and each bundle file exists, `renew`:
   - copies the image to `opencore.new.img`;
   - replaces the files of `Graft.kext`, `ReimsGraphics.kext` and
     `RgfxGate.kext`;
   - teaches the FAT32 writer to allocate or free clusters and to update a
     directory entry when a file changes size;
   - verifies the identity, the picker, the loaded kext list and every
     written file;
   - renames the verified copy over `opencore.img`.
   Images that cannot be merged, including qcow2 images, keep the old
   regeneration path. The merge deliberately does not touch a qcow2 image
   whose unallocated clusters the current writer cannot allocate.

2. **Per-VM QEMU, ROM, accelerator, CPU and image-retention settings.**
   `vm.toml` can now name its own QEMU binary, its own Reims option ROM,
   the whole `-accel` value, the whole `-cpu` value, and whether starts
   must leave the OpenCore image alone. `create` and `set` expose the same
   settings, and `reims-ctl show` prints the effective values.

3. **This guide**, the desktop and login screenshots, and the measured
   counters.

The isolated review branches are:

| Branch | Purpose |
|---|---|
| `steelbrain/renew-merge` | merging renewal only |
| `steelbrain/vm-overrides` | per-VM settings only |
| `steelbrain/macos-27-x86-64` | both changes and this guide |

## Requirements

- An x86-64 host with hardware virtualization: Windows Hypervisor Platform
  on Windows, KVM on Linux. The tested host is Windows 11 Pro with WHPX;
  the code path is also the one used on Linux with KVM, but this guide was
  only exercised on Windows with WHPX.
- A host GPU whose Vulkan driver reims-vgpu's backend runs on, plus a QEMU
  build with `reims-graphics-pci` and its library. On the tested host that
  is an AMD Radeon 780M under Vulkan 1.4 with AMD's proprietary driver
  26.11.2 (LLPC).
- MSYS2's CLANG64 shell on Windows for the build. The tested build used
  its LLVM/MinGW toolchain; `make check-ctl` also needs
  `x86_64-w64-mingw32-clang` on the PATH.
- A QEMU build and a `ReimsGraphics.rom` that belong together. A ROM from a
  different build can boot but is not a tested pair.
- An existing macOS 27 x86-64 disk and an OpenCore image that already
  contains the support kexts and APFS driver. The tested path is an
  existing Golden Gate `mac27` image; this guide does not claim that a
  freshly generated image is sufficient for a new install.
- Enough free disk space for a full copy of the OpenCore image during the
  merge (285 MB in the tested image), plus your normal backups.
- Apple's macOS licence. Do not redistribute Apple binaries, kexts or
  installation media.

## Build and install reims-ctl

Build the branch from its own workspace. On Windows, use MSYS2's CLANG64
shell, because the project's QEMU and reims-ctl builds expect its tools.

```sh
git switch steelbrain/macos-27-x86-64
cd crates/reims-ctl
cargo build --release
cp target/release/reims-ctl.exe "$HOME/.cargo/bin/reims-ctl.exe"
reims-ctl --version
```

`make check-ctl` is the project check for this workspace. It runs rustfmt,
clippy, the tests of `crates/reims-ctl` and the tests of
`crates/reims-restore`:

```sh
cd ../..
make check-ctl
```

The branch passed this check on Windows, with 485 reims-ctl tests and 135
reims-restore tests passing. The isolated per-VM branch passes with 484
reims-ctl tests because it does not carry the new renewal test.

## Put the QEMU and ROM beside the VM

The tested VM names its binary and ROM explicitly, so a `reims-ctl` update
does not silently change them. Keep the QEMU tree intact: its `bin/`
directory contains the executable and its DLLs, and its data directory
contains the firmware files QEMU needs.

Example values from the tested host:

```text
QEMU binary: D:/reims-ctl-data/qemu/20261211-52f7aaf5a/bin/qemu-system-x86_64.exe
QEMU data:   D:/reims-ctl-data/qemu/20261211-52f7aaf5a/share
ROM:         D:/reims-ctl-data/prebuilt/ReimsGraphics.rom
```

The QEMU data directory is the directory that contains files such as
`bios-256k.bin` and `edk2-x86_64-code.fd`. In some builds that directory is
`share/qemu`; in the tested build it is `share`. Check before setting it.

## Configure the VM

Back up the VM directory first. It contains `vm.toml`, the OpenCore image,
the OVMF code and variables, and the logs:

```sh
cp -a "$VMS/mac27" "$VMS/mac27.backup-$(date +%Y%m%d-%H%M%S)"
```

Set the per-VM values. The paths below are examples; substitute your QEMU,
data and ROM paths:

```sh
reims-ctl set mac27 \
  --qemu 'D:/reims-ctl-data/qemu/20261211-52f7aaf5a/bin/qemu-system-x86_64.exe' \
  --graphics-rom 'D:/reims-ctl-data/prebuilt/ReimsGraphics.rom' \
  --accel 'whpx,hyperv=off' \
  --cpu 'Haswell-noTSX,stepping=3,vendor=GenuineIntel,+ssse3,+sse4.2,+popcnt,+avx,+avx2,+aes,+xsave,+xsaveopt,-arat,-pcid,-tsc-deadline,enforce'
```

The resulting `vm.toml` has, among its normal settings:

```toml
qemu = "D:/reims-ctl-data/qemu/20261211-52f7aaf5a/bin/qemu-system-x86_64.exe"
graphics = "reims-vgpu"

extra_args = [
    "-global", "ICH9-LPC.disable_s4=1",
    "-L", "D:/reims-ctl-data/qemu/20261211-52f7aaf5a/share",
]

[q35]
opencore = "opencore.img"
opencore_format = "raw"
firmware_code = "OVMF_CODE.fd"
firmware_vars = "OVMF_VARS.fd"
accel = "whpx,hyperv=off"
cpu = "Haswell-noTSX,stepping=3,vendor=GenuineIntel,+ssse3,+sse4.2,+popcnt,+avx,+avx2,+aes,+xsave,+xsaveopt,-arat,-pcid,-tsc-deadline,enforce"
graphics_rom = "D:/reims-ctl-data/prebuilt/ReimsGraphics.rom"
keep_opencore = false
disk_controller = "nvme"
```

Why these values matter:

- `qemu` pins the binary that was measured with this image. Without it,
  a `reims-ctl update` may prefer another installed QEMU.
- `--accel` and `--cpu` are given whole. Putting the same `-accel` or
  `-cpu` in `extra_args` as well would pass it twice, and QEMU would take
  the last one. Use the per-VM settings instead.
- `graphics_rom` pins the option ROM that belongs to the QEMU build.
- `-L` must name the QEMU data directory. QEMU otherwise looks in its
  compiled-in prefix, which may not be the directory you copied.
- `keep_opencore = false` allows the next start or
  `reims-ctl update-opencore mac27` to perform the merge. Set it to `true`
  only when you want starts to leave the image completely alone, including
  the host processor-family update.
- With NVMe, reims-ctl presents OpenCore on an NVMe namespace as
  `reims-oc` and the system disk on another. The OVMF variables keep their
  boot entry.

## Merge the image, do not regenerate it

With the old image at `opencore.img` (raw), run:

```sh
reims-ctl update-opencore mac27
```

The expected first line is:

```text
mac27: keeping .../opencore.img, replacing reims-vgpu's macOS drivers in it
```

and the result line says:

```text
mac27: kept its OpenCore image, with reims-vgpu's macOS drivers
(Graft.kext, ReimsGraphics.kext, RgfxGate.kext) replaced by this reims-ctl's
```

If the output says it made a **new** image instead, stop. Check:

- the image is raw (`opencore_format = "raw"`);
- the config loads `Graft.kext`, `ReimsGraphics.kext` and `RgfxGate.kext`;
- the bundle files exist on the EFI system partition.

The merge only runs when those conditions hold. A qcow2 image is not
merged; the current writer refuses to allocate its unallocated clusters.
For a qcow2 image, either keep the old image with `keep_opencore = true`,
convert the image to raw with a QEMU built for this tree, or perform the
merge manually with the same three files. Do not assume that regeneration
preserves the support kexts.

Before booting, verify the image contents. The tested image is a GPT with
the EFI system partition starting at sector 2048. With mtools:

```sh
dd if=opencore.img of=esp.img bs=512 skip=2048 count=554975 status=none
mdir -i esp.img ::/EFI/OC/Kexts
mdir -i esp.img ::/EFI/OC/Drivers
```

For the tested image, the merge must leave:

- the 10 kext bundles, including Lilu, CryptexFixup, IntelCommpage,
  HaoExec, VirtualSMC and both AppleIntelCPUPowerManagement bundles;
- OpenRuntime.efi, HfsPlus.efi and `apfs_aligned.efi`;
- the same five `Kernel > Patch` entries;
- the same `config.plist` bytes (apart from any later processor-family
  update);
- the three Reims executables with the hashes of this branch's
  `guest/prebuilt` set.

## Boot and verify

```sh
reims-ctl start mac27
reims-ctl list
reims-ctl logs mac27 --serial --lines 200
```

Success is visible in the serial log:

```text
Darwin Kernel Version 27.2.0 ... root:xnu-13432.41.4~25/RELEASE_X86_64
ReimsGraphics: 4 displays, each a framebuffer of its own; display 0's scanout room ...
ReimsGraphics: the scanout's owner is WindowServer[174], which holds the server connection
ReimsGraphics: the VRAM range goes to the scanout's owner WindowServer[174]
```

The QEMU log should contain Metal pipeline creation, not a driver mismatch,
and `reims-vgpu: window shown: display 0`. The guest then shows its login
window, and signing in shows the desktop with the Reims device driving the
screen. The two screenshots above are those points. About This Mac in the
desktop screenshot names the presented iMac and the Intel Core i7 family,
which the per-VM CPU and the processor-family update produce.

Useful checks while the VM runs:

```sh
reims-ctl show mac27
reims-ctl command mac27      # prints the exact QEMU command
reims-ctl list               # running/stopped and the VM's resources
```

`reims-ctl show mac27` must print the per-VM QEMU, `opencore.img`, the
accelerator, the CPU and the graphics ROM. If it prints the installed QEMU
rather than the per-VM path, the `qemu` setting was not read.

## Measured performance

Two runs are recorded: the login-window run whose screenshot appears
above as the second image, and the signed-in desktop run whose About This
Mac window is the first image. Both are counters from the graphics stack
on the tested Windows/WHPX host, not benchmark scores.

### Login-window run

The run existed from 13:34:45 to 13:53:16 local time (18 minutes 31
seconds). It was a cold, mostly static login screen, not a benchmark
workload.

| Measurement | Result |
|---|---|
| Guest kernel | Darwin 27.2.0, `xnu-13432.41.4~25`, x86_64 |
| Guest CPU / RAM | 6 vCPU / 16 GiB, WHPX |
| Display | 2848x1608, 32 bits per pixel, 11520 bytes per row |
| WindowServer ownership | scanout owner was `WindowServer[174]` |
| Frames presented | 4,554 after the first, over 18m31s |
| Over-copies per frame | mean 3.92, worst 116 |
| Over-copy bytes per frame | mean 125,436, worst 55,173,952 |
| Submissions per frame | mean 5.15, worst 55 |
| Pipelines created | 312 created, 305 finished |
| Pipeline compilation time | 32,448.9 ms total |
| First-use pipeline waits | 8 waits, 15,011.5 ms total, longest 7,157.6 ms |
| Completion handlers | 36,530 run; p50 0.007 ms, p99 0.066 ms, max 0.385 ms |
| Textures cleared | 1,077 textures, 1,323 MiB |
| Longest texture-block allocation | 28.756 ms for 66,846,720 bytes |
| Consumer allocation time | 1,376.394 ms over 1,305 calls |

### Signed-in desktop run

This run covers the session whose About This Mac window is the first
image, from 14:41:48 to 15:07:10 local time (25 minutes 22 seconds). The
guest was sitting on the desktop with Finder and About This Mac open, not
running a benchmark.

| Measurement | Result |
|---|---|
| Guest kernel | Darwin 27.2.0, `xnu-13432.41.4~25`, x86_64 |
| Guest CPU / RAM | 6 vCPU / 16 GiB, WHPX |
| WindowServer ownership | scanout owner was `WindowServer[173]` |
| Frames presented | 4,598 after the first, over 25m22s |
| Over-copies per frame | mean 2.49, worst 50 |
| Over-copy bytes per frame | mean 712,944, worst 55,245,671 |
| Submissions per frame | mean 5.25, worst 57 |
| Pipelines created | 273 created, 270 finished |
| Pipeline compilation time | 417.7 ms total |
| First-use pipeline waits | 3 waits, 9.8 ms total, longest 9.5 ms |
| Completion handlers | 37,140 run; p50 0.007 ms, p99 0.074 ms, max 0.588 ms |
| Textures cleared | 1,092 textures, 1,068 MiB |
| Metal fallbacks recorded | 8 degradation counters; the largest was color conversion |

The desktop run's pipeline total is far below the login run's 32.4 s
because the picture had already been drawn once and the pipeline cache was
warm. Its `bytes mean` per frame is higher because dragging and redrawing
windows moves larger regions than a static login screen.

### What the numbers do and do not say

- **Frames are not a frame rate.** The login window and an idle desktop
  present frames only when something changes. 4,554 frames over 1,111 s
  is about 4.1 per second, which measures screen changes, not rendering
  throughput.
- **Pipeline compilation is a cold-start cost.** The login run's 32.4 s
  covers first-use Metal pipeline creation; the desktop run's 0.4 s is the
  same work with a warm cache.
- **Completion-handler percentiles are host-side latency.** At p99
  0.066–0.074 ms, the library's completion callbacks are not the
  bottleneck. They are not guest GPU frame times.
- **No Geekbench, Cinebench or Metal score was measured.** The guest was
  not logged in for a scored run. These tables must not be presented as
  CPU or GPU benchmark results.
- **One host, one GPU.** The AMD Radeon 780M result says nothing about
  other GPUs, drivers or hosts.

If you need score comparisons, log in to the guest, run the benchmark you
intend to publish, and record the guest build, host build, QEMU revision,
resolution, GPU driver, and whether the run was cold or warm. Do not
compare a login-window or desktop counter run with a scored benchmark.

## Troubleshooting

### The guest stops at the Apple logo or immediately after OpenCore

Most likely the OpenCore image was regenerated and lost the support kexts,
the APFS driver, or kernel patches. Check the image with the mtools commands
above. Restore the backup:

```sh
rm -rf "$VMS/mac27"
cp -a "$VMS/mac27.backup-<timestamp>" "$VMS/mac27"
```

Then run the merge again with the old raw image. Do not boot a regenerated
image expecting the support kexts to be there.

### `-accel` or `-cpu` appears more than once

Remove it from `extra_args`. The per-VM `accel` and `cpu` settings are
whole replacements for reims-ctl's generated values. For example, a
`--extra-args` containing `-accel whpx,hyperv=off` on top of the `accel`
setting produces two `-accel` options.

### QEMU cannot find its firmware or BIOS files

`-L` must point at the data directory of the same QEMU build. On the tested
build that is `.../qemu/<version>/share`; other builds use
`.../share/qemu`. The directory contains `bios-256k.bin` and the
`edk2-*.fd` files. Do not point it at a different QEMU's `share` directory.

### The merge refuses a qcow2 image

This is deliberate. The current FAT32 writer can update a raw image but
cannot allocate new qcow2 clusters. Keep the old image and set
`keep_opencore = true`, convert the OpenCore image to raw with a matching
`qemu-img`, or merge the three bundles with an external tool. Regeneration
is not a merge and does not preserve the support kexts.

### `keep_opencore` is on and the image does not change

`keep_opencore = true` makes starts leave the image alone, including the
host processor-family update. Set it to `false` when you want the next
start or `update-opencore` to merge the carried kexts.

### The VM window is black but the VM is running

Check `reims-ctl show mac27` for the graphics device and ROM, the
`reims-graphics-pci` line in `reims-ctl command mac27`, and the QEMU log for
`window shown`. Check that the per-VM QEMU has the reims-graphics device
and that the ROM is the one built for that QEMU.

## Rollback

The merge is designed to be reversible before you throw the backup away:

```sh
reims-ctl stop mac27
rm -rf "$VMS/mac27"
cp -a "$VMS/mac27.backup-<timestamp>" "$VMS/mac27"
```

If you also replaced the installed binary, restore the saved
`reims-ctl.exe` and start with the old QEMU. The original `opencore.img`
is in the backup directory.

## Limits and status

- Only x86-64 macOS is discussed here. arm64 guests use Ambrosia and a
  different configuration.
- Only the tested host is claimed: a Lecoo N155A laptop with a Ryzen 7 H
  255 and a Radeon 780M, Windows 11 Pro build 26300, WHPX, Vulkan 1.4 with
  AMD's proprietary driver 26.11.2 (LLPC). The same settings are intended
  to work on Linux/KVM and on other Vulkan GPUs, but no other host or GPU
  was booted here.
- Only the tested existing image is claimed. A fresh install may need a
  different OpenCore image and is outside this guide.
- The merge is a targeted fix for images that already load the carried
  Reims bundles. It is not a general OpenCore image migration tool.
- The performance tables are counter runs from a login window and an idle
  desktop, not benchmarks. No published score is claimed.
- macOS is Apple's software. Use it only where your licence allows it, and
  do not redistribute Apple's binaries, kexts or installers.

## Legal and upstream

This is a fork's working branch. The changes are written to be reviewable
as separate commits, but they are not an official reims-vgpu change and
have not been merged upstream. If you send them upstream, follow the
project's `AGENTS.md`: `steelbrain/` branch prefixes, gitmoji subjects of at
most 72 characters, bodies wrapped at 80 columns, one commit per task, and
`make check-ctl` before a merge. The upstream maintainers may prefer a
different renewal design; discuss the failure and the merge in an issue
before assuming this exact patch will land.
