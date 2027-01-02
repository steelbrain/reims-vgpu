# Running QEMU on the library

`vendor/qemu` is QEMU with `reims-graphics-pci`, the GPU device our own
kexts drive (`guest/`), in C on this library's C API. `make qemu` builds
its `qemu-system-x86_64` on the checkout's library, linked statically
through pkg-config. On Linux it runs x86-64 macOS guests under KVM, and on
Windows under WHPX ("Windows hosts", below), and users run them with
`reims-ctl`, whose installer, `scripts/install-ctl.sh` (on Windows run by
`scripts/install.ps1`), builds the same QEMU on the library's Vulkan
platform. This file says how QEMU is built and uses the library, and the
measured facts QEMU's side and the guests rely on.

`make qemu` builds no `qemu-system-aarch64`. QEMU's `vmapple` machine
builds in an `aarch64-softmmu` build, for Ambrosia, our own arm64
firmware ("arm64 guests", below). `reims-ctl` makes an arm64 VM by
restoring macOS from an IPSW onto its disk (`crates/reims-restore`), and
starts it on `vmapple`: under HVF on an arm64 Mac, under KVM on arm64
Linux, and on x86-64 Linux and Windows on Rootstock where that can run it,
or under TCG ("arm64 guests"). `scripts/install-ctl.sh`
builds the `qemu-system-aarch64` it runs on each of those hosts, beside
`qemu-system-x86_64` on x86-64 Linux and Windows. Each VM needs one boot
before it is ready: macOS makes its Data volume at its first boot and
resets the VM. reims-ctl runs that boot with `-no-reboot` and a second QMP
socket, waits there for QEMU's SHUTDOWN at the reset, and starts the VM
again, which first finishes it so that its next boot unlocks the Data
volume, or, where that boot failed or left its request for the Data volume
behind, readies it for one more first boot (`crates/reims-ctl/src/first_boot.rs`,
`crates/reims-restore/docs/design.md`, "The Data volume, by EACS").

No test runs QEMU, so a VM boot is the only check of QEMU's side of the
API ([lessons.md](lessons.md)). Each measurement below names its host and
guest. Anything not measured is marked **unknown**.

## The QEMU build

```sh
make qemu          # cargo xtask dist, then build/qemu/qemu-system-x86_64
```

Beside the binary it copies the dist tree's `bin/reims-vgpu-compile`, the
library's stage helper, which the library starts from beside the process's
executable to compile a kernel's pipeline past rt's stage bound
(`crates/reims-vgpu-vulkan/src/rt_platform/stage.rs`), and on Windows to try
the GPU driver's HEVC encoder (`crates/reims-vgpu/src/graphics/vaapi/tried_hevc.rs`).
A QEMU without it beside it refuses those pipelines' makes, and skips a dispatch of one, whose
command buffer then fails with Metal's `Internal` error (1). On Linux it copies
`bin/reims-vgpu-bt-arbiter` and `bin/reims-vgpu-awdl-radio` too, the programs of
the host's Bluetooth sharing and AirDrop services, from which `reims-ctl
bluetooth-sharing install` installs the services
(`crates/reims-ctl/src/bluetooth_sharing.rs`).

`make qemu` runs `cargo xtask dist`, which writes the library into the dist
tree, `<target>/dist-vulkan` (`target`, or `CARGO_TARGET_DIR`), on Vulkan:
on a Mac on Mesa's KosmicKrisp (below). Then it configures `vendor/qemu` out of tree in
`build/qemu`, on Linux:

```sh
PKG_CONFIG_PATH=$PWD/target/dist-vulkan/lib/pkgconfig vendor/qemu/configure \
  --target-list=x86_64-softmmu --enable-reims-vgpu --disable-docs
```

It configures once, and again whenever `QEMU_CONFIGURE` (extra configure
options) is set, or `config.status` came from another source or another
`PKG_CONFIG_PATH`, or the dist tree's `reims-vgpu.pc` differs from the copy it
keeps of the one it configured with (`build/qemu/reims-vgpu.pc.configured`), or
vendor/qemu's `configure`, `scripts/meson-buildoptions.sh`, `pythondeps.toml`
or `VERSION` is newer than `build/qemu/config-host.mak`, as QEMU's own Makefile
configures again. Then ninja builds `qemu-system-x86_64`, at its own default
parallelism or a caller's `-jN` (QEMU's Makefile, called with no `-j`, hands
ninja `-j1`), and has meson regenerate `build.ninja` where a meson file
changed. **Measured** on a Ryzen 7 8745H (16 threads, 2026-11-13): a clean
`make qemu` after the library's dist built QEMU's 1951 steps in 310 s through
QEMU's Makefile at `-j1`, and in 59 s through ninja at its default, to the same
binary. configure fetches meson subprojects (`dtc`, `keycodemapdb`, ...) into
the source's `subprojects/`, which its own `.gitignore` covers.

- **The library.** configure records `PKG_CONFIG_PATH` in `config.status`,
  and meson keeps it as its `pkg_config_path`, so ninja's own reconfigures
  find the package too. The `reims_vgpu` dependency (`--enable-reims-vgpu`)
  is `dependency('reims-vgpu', method: 'pkg-config', static: true)`, looked
  for on Linux, macOS and Windows hosts, so QEMU links `libreims_vgpu.a` and what its
  `Libs.private` names, and records no path to the library: nothing of it
  is loaded from a file at run time.
- **The package's flags are configure's.** meson reads `reims-vgpu.pc` at
  configure and keeps what it read, so a build configured against an older
  package relinks a newer archive without the libraries it added to
  `Libs.private`, and fails to link; hence the reconfigure when the package
  changes ([lessons.md](lessons.md)).
- **The device.** Where the library is found, `CONFIG_REIMS_GRAPHICS` is
  set for every target, whatever its accelerator, and
  `hw/display/meson.build` builds `reims-graphics-pci.c`
  (`CONFIG_REIMS_GRAPHICS_PCI`). configure's summary says whether it found
  reims-vgpu. The device has no default option ROM: `reims-ctl` gives it
  `firmware/prebuilt/ReimsGraphics.rom` as its `romfile`.
- **Hosts.** On Linux the guest runs under KVM. On a Mac the same
  `qemu-system-x86_64` runs it under TCG, on KosmicKrisp, which realizes the
  device and checks it paused ("The reims-graphics device", below). On
  Windows QEMU builds in MSYS2's CLANG64 environment and runs the guest
  under WHPX ("Windows hosts", below).
- **The platform's Vulkan on a Mac.** The library's platform loads
  the Vulkan loader, `libvulkan.1.dylib`, and Mesa's KosmicKrisp driver,
  `libvulkan_kosmickrisp.dylib`, only from beside QEMU's binary or from
  `../lib` (`crates/reims-vgpu-vulkan/src/os/macos/rt_driver.rs`). On a Mac
  `make qemu` (or `make vulkan-links` alone) puts a link to each in
  `build/lib`, which is `../lib` from `build/qemu` and from any build
  directory beside it: the loader to Homebrew's `vulkan-loader`, KosmicKrisp
  to Homebrew's `mesa`, whose build has it on macOS 26 and later, each
  through the formula's `opt` directory, so `brew upgrade` reaches it. A
  file Homebrew lacks is named and not linked. `scripts/install-ctl.sh`
  makes the same links in the `lib` directory of the QEMU it installs, and
  a release's archive has the files themselves there, with the libraries
  they and QEMU load (`.github/release.sh`, `homebrew_carried`).
  Neither installs `mesa`: where Homebrew has no KosmicKrisp, no link to it
  is made, and the platform makes rt's own instance, whose device the
  system's drivers give (MoltenVK), which rt's floor refuses. On the M3 Max
  (2026-11-19, macOS 27.0.1 guest under HVF, Mesa 26.3.1), a build of the
  platform with both links in its `lib` passed all 16 of
  `firmware/ambrosia/check-boot.sh`'s checks on KosmicKrisp.

## What vendor/qemu carries

`vendor/qemu` is upstream QEMU's release 11.2.0 (`v11.2.0`, `88504569ca`)
with our commits on top, on the branch `.gitmodules` names.
`git -C vendor/qemu log 88504569ca..` lists them, and each one's message
says what it changes and why. What a VM's command line uses of them is told
where this page tells of the device, the host or the guest it is for.

Their tests are under its `tests/unit` and `tests/qtest`, and GitHub's CI runs
those `FORK_TESTS` in `.github/workflows/ci.yml` names. The PipeWire and
PulseAudio backends' own (`test-pwaudio`, `test-paaudio`) stand in for the
sound server, so they need none. `qtest/reims-graphics-load-test` starts the
device and skips where it does not start, as on a CI runner, which has no GPU
for it. Whoever changes the device's interrupt, its save or load, or what it
does as a VM first runs (`hw/display/reims-graphics-pci.c`) runs it before the
change lands, in the job of the VM boot that change takes, which has this QEMU
and holds a GPU:

```sh
ninja -C build/qemu tests/qtest/reims-graphics-load-test
cd build/qemu
QTEST_QEMU_BINARY=./qemu-system-x86_64 tests/qtest/reims-graphics-load-test
```

The NVMe controller's cases run as CI runs them, all in one process. `qos-test`
resets the QEMU of the case before where the command line is the same, and starts
a new one otherwise. So a case can meet the memory, the drives and the limits
that another left, which one run in a process of its own never shows:

```sh
ninja -C build/qemu qemu-system-x86_64 tests/qtest/qos-test
cd build/qemu
export QTEST_QEMU_BINARY=./qemu-system-x86_64
cases=()
for c in $(tests/qtest/qos-test -l | sed -n 's,^# \(/.*/nvme/nvme-tests/.*\),\1,p'); do
  cases+=(-p "$c")
done
tests/qtest/qos-test --tap -k "${cases[@]}"
```

`qtest/save-shutdown-test` holds that a shutdown waits for a VM's save. That
QEMU ignores the close of the device's window meanwhile has no test: the close
comes from the library, which opens a window for it.

`qtest/migration-test`'s `multifd/unix/channel-cut` cases hold that a load whose
channel ends early fails, where upstream's waits for that channel for ever, in
the main loop's thread (`multifd_recv_sync_main`, `migration/multifd.c`).

## The reims-graphics device

`reims-graphics-pci` is the device of the library's own guest driver for
x86-64 macOS guests (`docs/graphics-kext/design.md`): its own PCI ID,
1234:5247, class 0x0380, which Apple's paravirtualized graphics kext never
matches. Its host side is the library's graphics device
(`rvg_graphics_device_*`, docs/api.md); `hw/display/reims-graphics-pci.c`
is its transport:
- **BAR 0**, 4 KiB: the library's 32-bit registers below 0x800, the MSI-X
  table at 0x800 and its PBA at 0xc00, one vector. The vCPU calls the
  library itself, with no BQL: an access waits at most for the command the
  control thread is taking, and a STATUS write of 0 also for the GPU work
  committed before it (docs/api.md section 1, "Waiting"), neither of which
  waits for anything of QEMU's. A write of 0, the control ring's id, to
  DOORBELL (0x20) is taken by an ioeventfd (an eventfd on Linux, a pipe on a
  Mac), whose file the library's control thread polls. So is a write of a
  command queue's ring the library routes (`route_doorbell`, on Linux, where
  the guest took `DOORBELL_ASKS`): an ioeventfd matching the ring's id
  exactly signals the queue's eventfd, which its thread polls, so the vCPU
  goes back to the guest with no exit to QEMU. The device adds and drops
  these under the BQL as the library's queues are made and end, at most 128
  at once. Every other register write goes to the library through
  `rvg_graphics_device_mmio_write_taking`: a write of a command queue's ring
  (with bit 0 set, where the guest took `DOORBELL_ASKS`) may answer the
  queue's next command buffer on the vCPU, posting its `CB_SUBMITTED` and
  raising the interrupt inside the call, and wakes the queue's thread, which
  takes the buffer either way.
- **BAR 4**, 4 MiB of 32-bit MMIO: the doorbell pages, 256 of 16 KiB, which
  the guest's kext binds to its contexts and maps into their processes
  (design.md, "BAR4: the doorbell pages"). Reads answer 0, and every write
  goes to the library (`rvg_graphics_device_doorbell_write`), on the vCPU
  with no BQL, but a write the library routes: a command queue whose context
  has a page has its plain doorbell's ioeventfd at the page's first byte
  (`route_doorbell`), matching the ring's id, in place of DOORBELL's. The
  routes on the pages count among the 128.
- **BAR 2**, 64-bit and prefetchable: the library's region
  (`rvg_graphics_device_region`), 1 GiB of memory of QEMU's process (on
  Linux a shared mapping of a memfd of the library's, on macOS private
  anonymous memory), as one RAM region over the mapping: the control rings,
  below `RVG_GRAPHICS_ALLOCATIONS_OFFSET` (0x400000), and the guest's
  allocations from there. While a display's window shows the guest's
  scanout, the device keeps `DIRTY_MEMORY_VGA` logging on the scanout's BAR
  and answers the library's `scanout_written` from the log, so the window
  draws the scanout again only at a refresh after the guest wrote it, at
  most 60 times a second; with no such watch, neither BAR logs (docs/api.md,
  "The scanout's watch"). The main loop takes the log of each BAR once a
  take, in whole pages of the host's size (HVF write-protects the cleared
  range and asserts on any other), and the callback answers what the last
  take found, one refresh behind the guest's writes. A span counts as written
  at the take after it is new, after the log starts and after the BAR moves
  or is mapped, where the log may have missed a write. Under KVM the guest's
  next write to each page a take cleared faults once in the kernel; HVF
  write-protects the whole BAR as the log starts, and exits to QEMU at each
  page's first write. Each log's stop writes one line per BAR: how long it
  ran, its takes, the pages they found written and the BAR's page count. It
  reads nothing of the log: a walk of the 1 GiB BAR's bitmap there held the
  main loop 1.5 ms (**measured** under KVM).
- **The guest's Shared pool**: at realize the device reserves guest physical
  addresses with no RAM under them, as many as docs/api.md says ("The guest's
  Shared pool"): 16.6 GiB on a Radeon 780M, 47.5 GiB on an RTX 3090, at most
  the guest's RAM. It offers the library the room from the host bridge's
  `pci-hole64-end` rounded up to 1 GiB (0xac0000000, 43 GiB, on `reims-ctl`'s 8
  GiB q35 machine) to three quarters of the guest's physical address space, and
  under KVM and WHPX at most to the end of the host's (CPUID 0x80000008's bits,
  39 on a Windows host's Coffee Lake against the guest's default 40), which
  they refuse to map past, in whole GiB. After the create it reserves the range
  the library took of it (`rvg_graphics_device_pool_range`), its end rounded up
  to 1 GiB, which the `reims_graphics_pool_reserved` trace prints, and raises
  fw_cfg's `etc/reserved-memory-end` to that end, so OVMF places its 64-bit PCI
  window above it; macOS lays the device's BARs out below 4 GiB anyway. It adds
  no e820 entry: QEMU's e820 table is the i386 board's, which a device's common
  code cannot reach, and OVMF leaves reserved entries above 4 GiB out of the
  EFI memory map. On `vmapple`, which has no fw_cfg and places nothing past its
  RAM, the device offers the library the room the machine answers instead
  (`x-pool-room-base`, `x-pool-room-size`): from the end of RAM rounded up to 1
  GiB to the end of the guest's physical addresses, in whole GiB ("arm64
  guests"), and reserves nothing. The library maps its blocks of host memory
  into the range as the guest's pool grows (`pool_add`, docs/api.md) and takes
  them out as it shrinks (`pool_remove`). Each block is a RAM region of its
  own, unmergeable, owned by an object of its own. The main loop takes the asks
  at the head of its queue that are of one kind, adds or removals, and carries
  them out in one transaction, which sets each new block's flag too; an add is
  answered once its run has committed. An add removes nothing, and a removal
  touches no other piece. The device keeps its pieces sorted by address and
  finds one by binary search. A piece's end, which tells the library the memory
  may go, waits for the flat views and DMA maps that hold it. KVM's
  `KVM_X86_QUIRK_SLOT_ZAP_ALL` is turned off at realize
  (`KVM_CAP_DISABLE_QUIRKS2`), so a piece's removal zaps only its own slot's
  second-level maps. Under WHPX the hypervisor's map of an add and its unmap of
  a removal run on the library's thread, outside the BQL (`whpx_map_ahead`,
  `whpx_unmap_before_del`), and the listener skips them. The teardown takes
  every piece out before the library's release.
- **What a piece costs.** An add or a removal holds the BQL for a time that
  grows with the pieces already in, as each commit renders every flat view
  whole. **Measured** with a probe device on a paused machine, 16 MiB pieces in
  address order, the median in us of BQL, add / removal:

  | host, accelerator | pieces in: 0 | 500 | 2,000 |
  |---|---|---|---|
  | Ryzen 7 7840HS, KVM | 80 / 88 | 217 / 227 | 745 / 779 |
  | M3 Max, HVF | 32 / 26 | 184 / 173 | 584 / 565 |
  | Mac mini 2018, WHPX | 69 / 53 | 158 / 144 | 376 / 370 |

  Asks taken in runs of 8 cost an eighth to two fifths of that each. Pieces added
  in no address order cost more (1.3 ms at 2,000 under KVM). The most live
  blocks a recorded session held is 131.
- Under WHPX a guest's access to a piece while the hypervisor maps or unmaps
  it waits for the call, 35 to 50 ms for 1 GiB. The guest touches a piece only
  between the device's word that it is in and its own word that it emptied it,
  so it meets neither wait. Under HVF `hv_vm_map` takes about 3 us whatever
  the size, a first touch about 1.2 us a 16 KiB page, and an unmap about 70 ns
  a touched page; neither stalls a vCPU.
- A piece the runtime holds for reuse keeps its region in the guest's
  range, and the region goes only at the runtime's real free of the
  allocation: never remove a piece and add it again. Measured 11-18 under
  KVM, a piece used again with its slot kept took no EPT fault in 20 reps,
  where removing it and adding it again cost a full first touch, 140,289
  faults for 548 MiB, 184 ms on the 3090 and 262 ms on the 780M.
- **The pool's populate**: once a piece's add is answered, a thread of the
  VM's (`rgfx-prefault`) fills the second-level tables for it ahead of the
  guest's first touch, lowest address first, in 2 MiB slices, one call a
  slice. A piece's removal stops its populate between slices, and a call
  that fails leaves the rest of the piece to the guest's first touch. Under
  KVM the call is `KVM_PRE_FAULT_MEMORY` on a vCPU of the thread's own
  that never runs, with vCPU 0's CPUID and TSC frequency, its id one past
  every APIC id the machine can give (`KVM_CAP_MAX_VCPU_ID` is one higher
  for it, fw_cfg's CPU count unchanged; an id past 254 makes none). A call
  holds KVM's SRCU, which a slot change waits for, so each change of a
  piece's slot pauses the populate first, signalling the call in flight, and
  a 20 ms timer signals a call that a slot change from elsewhere left
  retrying on an obsolete root. A signal ends a call once the page fault it
  is in ends, which can take long: a fault on the GPU's memory waits while
  the GPU's driver allocates, 119 ms where the host compacted its memory
  (12-25). So the slots change on the library's thread, before the ask is
  queued and with no lock held: a piece's slots are made there
  (`kvm_map_ahead`) and deleted there (`kvm_unmap_before_del`), as WHPX maps
  and unmaps it there, and the memory transaction under the BQL then changes
  nothing in KVM and pauses nothing (`hw/display/reims-pool-asks.h`, and its
  `test-reims-pool-asks`). The delete also zaps what the populate mapped,
  3-8 ms for a 256 MiB piece on the 780M and the 3090. The vCPU's TSC is
  written to 0 after each reset-level put of a guest vCPU's, so it stays in
  their TSC generation and KVM's master clock stays on across a guest
  reboot. Under WHPX the call is `WHvAdviseGpaRange`'s populate, a
  partition call; the pool's maps and unmaps run outside the BQL there, and
  the populate takes no pause. HVF takes no populate. The
  `reims_graphics_prefault_*` traces give each piece's slices, cuts, wall
  and thread CPU time, each pause's wait, and the thread's totals at the
  device's teardown.
- **What the populate gives**, measured under KVM on an RTX 3090 and a Radeon
  780M: it fills a 256 MiB piece in 22 to 31 ms on its own thread, and the
  guest takes no fault on it. A removal holds the BQL 0.6 to 0.7 ms at the
  median, against 3.9 to 5.4 ms with its slot delete under the BQL. Under WHPX
  on a UHD 630 1 GiB takes 119 ms. The boot, the desktop and a GPU benchmark
  took the same time with it and without.
- **The guest's RAM**: on Linux the device gives the library the map of the RAM
  ranges that are a shared file in pages of the host's size (the memfd of
  `reims-ctl`'s VMs), with the files behind them, and the GPU uses an
  IOSurface's own pages in place. A range with no such file (anonymous or huge
  pages) is left out of the map, and a surface whose pages fall there is copied
  as every surface is without a map; since IOSurfaces live only in the main
  RAM, which the memfd backs, every surface maps in place. On macOS the device
  gives every RAM range in pages of the host's size, with no file (an fd of
  -1): the library views the process's own mapping of it (`mach_vm_remap`),
  which shares the pages HVF maps into the guest. There the library uses a
  surface in place only for a guest that lays its pages out in whole 16 KiB
  pages (`RGFX_FEATURE_PAGES_16K`, which the arm64e kext takes); an x86-64
  guest's surfaces are copied. QEMU gives the library no dirty log of the
  guest's RAM: with one, resolving the pages behind each IOSurface's import
  cost its thread about 5 ms a command buffer on a discrete GPU, more than the
  whole copies it saved.
- An interrupt the library raises, on a thread of its own, is written to
  the vector's irqfd where KVM's in-kernel irqchip injects MSI-X through one
  and MSI-X is enabled, and KVM injects it on the raising thread. On WHPX
  with the hypervisor's APIC (kernel-irqchip) the raising thread requests the
  enabled, unmasked vector's MSI from the hypervisor itself
  (`whpx_send_msi_direct`, WHvRequestInterrupt), and on HVF with the
  hypervisor's GIC (kernel-irqchip) it pulses the SPI that vector's message
  names (`hvf_pulse_spi`, `hv_gic_set_spi`), which the unmask worked out from
  the GICv2m frame. Elsewhere (TCG, a masked vector, WHPX and HVF without
  kernel-irqchip) a BH sends it under the BQL. The BH waits for the main
  loop.
- On WHPX, with kernel-irqchip and no interrupt request pending, the vCPU loop
  runs a vCPU without the BQL (`whpx_vcpu_pre_run`), as KVM's does, so one
  that exits to the device's lockless BARs, to ring a doorbell, does not wait
  for the BQL's holder.
- A screendump copies the console's surface under the BQL, then encodes and
  writes the copy on a thread of the pool with the BQL let go, as a PNG of
  2880x1620 takes about 120 ms.
- **Displays:** the `displays` property gives the device 1 to 4 displays
  (`RvgGraphicsDeviceConfig`'s `display_count`), 1 by default; realize
  refuses 0 and anything above 4. Display i is head i of QEMU's UI, with a
  console, a window and a cursor of its own (below), each the same as display
  0's. A guest whose driver takes `MULTI_DISPLAY`, which the device offers
  only with two displays or more, drives them all. Other guests, and the
  option ROM, drive display 0 alone, and the other displays show black
  (docs/graphics-kext/design.md, "Multiple displays"). A window's pointer
  goes to its own display's console in that display's pixels, and every
  window's keys reach the one keyboard. A VM has one `usb-tablet`, whose
  position the guest scales over the display its cursor is on, so the device
  first moves the cursor to the window's display with the event
  `POINTER_OVER` (docs/graphics-kext/design.md, "The pointer across
  displays"). With `displays=1` QEMU makes the same console, window,
  reads and callbacks as before.
- **Displays plugged in:** the `connected` property is a mask of the displays
  plugged in, display i where bit i is set. Without it the count is fixed and
  every display is plugged in. With it, displays 1 to 3 can be plugged in and
  out while the VM runs, for a guest that takes `DISPLAY_CONNECT`, and the
  device has **BAR 5**, 256 MiB, 32-bit and prefetchable, where they scan out
  (docs/graphics-kext/design.md, "The scanouts' BAR"). `reims-ctl` gives every
  x86-64 VM `displays=4` with the VM's own count plugged in.
- **The cursor's display:** the `cursor-display` property reads the display the
  guest's cursor is on, over which the guest scales the `usb-tablet`'s position.
  A set has the guest move its cursor to that display's middle, and the property
  reads that display once it has. The set fails where the guest can't. A program
  that moves the tablet over QMP, as `reims-ctl click` does, sets it first on a
  VM with several displays plugged in; a window's own pointer needs no such set.
- Under `-display none` the library opens a window for each display plugged in,
  unless `REIMS_VGPU_WINDOW` is `0`. Each opens at its size of the `resolution`
  property, `<width>x<height>` for every display or a comma-separated list of
  one size per display in the displays' order, each comma written `,,` on
  QEMU's command line (`resolution=2560x1440,,1920x1080`; another count of
  sizes than `displays` is refused at realize; 1920x1080 without it), a guest
  pixel per host point, shrunk to fit the screen; then the window keeps the
  size the person gives it, and the display offers the guest that size in
  pixels at the host screen's rate. An entry may be a shape, `<width>:<height>`
  (`resolution=16:9,,2560x1440` keeps display 0's window at 16:9 and leaves
  display 1's free): the window takes sizes in whole steps of the shape alone
  (16:9's step is 32x18 pixels), opening at the largest at most 1080 pixels
  high, and with no window the display's mode is that size. A shape whose step
  is more than `RVG_WINDOW_RATIO_STEP_MAX` (256) pixels either way is refused
  at realize (43:18 steps by 688x288). Its input is queued for a BH and reaches
  the guest's tablet and keyboard through its display's console. The pointer at
  the image's last column or row reaches the tablet at its maximum, which puts
  the guest's cursor in the display's last pixel (**measured** on macOS 26
  guests), where the last pixel itself leaves it one short. Closing any window
  asks first, and its Turn Off powers the VM off. With no window
  (`REIMS_VGPU_WINDOW=0`, which `reims-ctl start NAME --headless` gives QEMU
  for that start, or another display of QEMU's), each display offers the guest
  its size of the `resolution` property as its mode, its width rounded down to
  a multiple of 16 and its height to even, at 60 Hz (the config's
  `headless_mode_width` and `_height`, or with several sizes `headless_modes`).
- **The console** of each display shows what the display shows, with a window
  or without one: at each of its updates (a display change listener's refresh,
  or a screendump of its head) a thread of the device's pool asks the library
  for the display's frame (`rvg_graphics_device_display_frame_at`), the scanout
  or the IOSurface the guest presents, through the display's colour, at the
  display's mode. The GPU draws it and copies it into memory of the library's
  that the CPU caches, and a BH makes that memory the console's surface, flips
  the console to it, tells QEMU's displays the whole screen changed and says
  the update is done: the CPU copies nothing on the way. The surface the
  console leaves gives its memory back for the next frame, so a console holds
  one frame and the library keeps one more. The GPU never writes the surface a
  console shows, so VNC's compare with what its clients have, and a screendump,
  read one whole frame while the next is drawn. Where nothing changed the
  display since the console's frame (no present, colour, scanout, panel, mode,
  reset, load or GPU recovery), the update ends with no use of the GPU and the
  console stays as it is; while the display shows the guest's scanout, before
  the first present, each update has a new frame, as the guest writes it with
  no command. So QMP's `screendump` of head i saves display i's frame (head 0
  by default). One read of a display runs at a time; an update that comes while
  one is under way is done with it. The read waits for its draw on the GPU,
  never under the BQL, and the guest sees nothing of it. QEMU's D-Bus display,
  which mapped the console's one surface before, takes each changed frame whole
  over the bus. A `screendump` answers once the read is done, and QMP runs its
  commands one at a time, on every monitor, so none answers meanwhile; HMP's
  do. A read still under way 3 s after its start is late: a `screendump`
  waiting for it is answered then with what the console shows, the frame of the
  last read that ended, or QEMU's placeholder ("Guest has not initialized the
  display (yet).") where none has, and so is every update until the read ends,
  which starts no other read. The read's end updates the console. The 3 s leave
  `reims-ctl view`, which waits 5 s for a QMP answer, 2 s of margin. Without
  the bound a read waiting for a GPU that stopped answering (NVIDIA's Xid 109)
  holds every QMP monitor to the quit (**measured**).
- **The cursor** is each console's too: the library tells the device each
  display's guest cursor on its display thread (`cursor_glyph`,
  `cursor_show` and `cursor_move` of `RvgGraphicsCallbacks`, which name the
  display), and the BH, in order with the windows' input, gives the display's
  console its image and hot spot (`qemu_console_set_cursor`) and its place and
  whether it shows (`qemu_console_set_mouse`). The library gives the hot spot's
  place (`rvg_graphics_device_cursor_position`), and the console takes the
  image's top-left corner, as virtio-gpu gives it, so the device takes the hot
  spot off. QEMU's own displays (SPICE, VNC, GTK, D-Bus) draw the cursor from
  it. The image the console reads back has no cursor, and under `-display none`
  the console has no display: the window shows the cursor as the host's pointer.
- It has no default option ROM: `romfile=` names one.
- **QEMU's quit:** once `vm_shutdown` stopped the VM for good, a VM-state
  handler tears the device down, BAR 2 out of the guest's address space first,
  so that the library's release of its last device lets go of the GPU device
  before the process exits (docs/api.md, "The process's exit"). A quit of a VM
  that was not running (paused by QMP's `stop` or by a full disk, never started
  past `-S`, or paused by a shutdown whose action pauses, `-action
  shutdown=pause` or `-no-shutdown`) stops no running VM, so no VM-state
  handler hears it: the end of QEMU's cleanup tears such a device down (the
  cleanup notifier, `reims_graphics_pci_cleanup`), and QEMU then ends with
  `exit()`, as after a running VM's quit. A quit while a read of a display (a
  console's, above) still waits for its draw on the GPU keeps the device to the
  exit, and QEMU ends with `_exit`: the teardown waits for every display's read
  at most 5 s, under the BQL, as the reads use the device. A screendump still
  waiting for the read is answered first, with what the console last showed:
  QEMU's quit waits for QMP's dispatcher, which the screendump holds
  (`monitor_cleanup`), and a read that ends after the console closed updates
  nothing. Where the library answers that QEMU may not call `exit`, QEMU runs
  its exit notifiers, gives the terminal back and flushes its streams itself
  before `_exit` (`reims_graphics_pci_end`). A realize that fails once the
  library was asked for its device ends QEMU, and quiesces the library first
  (`reims_graphics_pci_realize_failed`): the exit goes on where the library
  holds no GPU device, and ends that way, the error said, where it holds one, a
  refused create's among them. An `exit` that skips both (a failed incoming
  migration, another device's refused realize) ends that way too, in a handler
  registered as the device is made. The trace
  event `reims_graphics_end` names each end through `_exit`. The release itself
  runs with the BQL let go, and nothing else of the teardown does:
  `route_doorbell`, which the library calls on its threads as a command queue
  is made or ends, takes the BQL, finds the routes the teardown closed and
  returns. No other callback takes the BQL, and no BH of the device's runs
  inside the release, which runs on the main loop's thread. A window or cursor
  callback can still run after the release (one already running on the window's
  thread as the release closes the window, or one of a device thread its 5 s
  left running), so the BH those callbacks schedule stays to the exit and drops
  their events once the console is closed.
- **Migration, and its known limit:** the device blocks no migration. It saves
  and loads its state through `rvg_graphics_device_snapshot_save` and
  `rvg_graphics_device_snapshot_load`, and quiesces the device from a
  migration's setup to its end or failure; a quiesce whose device work under
  way has not ended after 5 s, or whose compiles have not after 10 s, fails the
  migration there, and the VM goes on. What a save carries, how a load makes it
  again, and that it loads on the same GPU, driver version and build of the
  library alone is in [architecture.md](architecture.md) ("The save"), and what
  refuses one in the header (`rvg_graphics_device_snapshot_save`). NVIDIA's
  driver, Mesa's KosmicKrisp and lavapipe give no block of memory again at its
  GPU address, so a VM on them can't be saved. Mesa's driver for Intel gives a
  block again and no import of the guest's RAM (measured on Mesa 26.2.6 with an
  Iris Xe), so there a save is refused while something of the guest's may hold
  the address of a buffer over an import. That driver does give a sparse
  buffer's address again (read, Mesa 26.2.6), but it answers that a buffer made
  with any create flag takes no imported memory
  (`vkGetPhysicalDeviceExternalBufferProperties`), so none can be bound into
  one. In eight float and SNORM formats a
  texture that comes back can hold another code of the same value (a NaN's
  other bits, the lowest SNORM code, an RGB9E5 word), which a guest sees only
  where it reads the texture's raw bits, through an integer view or a copy to a
  buffer: measured on an RX 7900 XTX, whose driver copies a compressed image by
  value. A save loads into a VM with as many displays
  ([graphics-kext/design.md](graphics-kext/design.md), "Snapshots"). QEMU makes
  the device of a VM started with `-incoming` one that loads a snapshot
  (`loads_snapshot`), whose windows open at the load. The device's migration
  notifier asks the library for these refusals at the migration's setup
  (`rvg_graphics_device_snapshot_check`), before it quiesces the device and
  before QEMU writes any of the guest's RAM, so the migration fails there and
  the guest runs on; the save asks every refusal again. The device's
  `snapshot-refusal` property answers the same question at any time, "" where a
  save would go ahead, and reims-ctl's suspend reads it before it writes a
  file, takes a USB device out or pauses the guest. Each refusal's reason is
  the migration's error (`error-desc` of `query-migrate`), at every ask; the
  library's `snapshot refused` log line comes once a process for each kind.
- **The guest's RAM over several channels.** The `snapshot-channels` property is
  true where a save may go over QEMU's `multifd` channels, as a load in this QEMU
  ends where a channel ends early. reims-ctl uses them only on a QEMU that has the
  property ([architecture.md](architecture.md), section 15.5). The device's own
  state goes over the first stream, which no channel shares.
- **A shutdown asked for while a migration runs waits for its end**
  (`shutdown_waits_for_save`, `system/runstate.c`): a signal, or a window's close
  that crossed the save's start, would otherwise end QEMU and drop the save.
  Where the migration fails or is cancelled the shutdown is carried out then, and
  once it is whole QEMU stays up to 10 s for the `quit` of whoever asked for it.
  QMP's `quit` waits for nothing. The device ignores its window's close while a
  migration runs.
- **The CPUs' time counters across a save.** reims-ctl's VMs have an invariant
  TSC (`+invtsc`) and no fixed `tsc-frequency`. Upstream's KVM code lets no
  such VM be saved; this QEMU does where it knows the frequency, which the save
  carries, and reims-ctl gives the QEMU that loads it that `tsc-frequency`,
  which a host that can't run at it refuses. The load puts one offset from the
  host's counter on every vCPU (`KVM_VCPU_TSC_OFFSET`, Linux 5.16; without it a
  VM with an invariant TSC is not saved), so its CPUs stay together: the
  farthest of 40 loads is 30 ns apart (measured with a small Linux guest,
  [lessons.md](lessons.md)).
- **The guest's time counter stands still over a stop.** KVM's runs on
  while a VM stands still, and a guest that counted a second of it gives up
  waits it had only begun: macOS's video players then get no more frames
  ([lessons.md](lessons.md)). So QEMU sets it back, by the same step on every
  vCPU, as the VM runs on after a load (from the value it was saved with), after
  a stop in which a save was made and refused or given up, after a stop for a
  disk that does not answer, and, in a VM with reims-graphics, after any other,
  a pause of hours among them (`kvm_hold_tsc`, `target/i386/kvm/kvm.c`,
  `qtest/load-tsc-test`). It is read by the first handler of a stop and set back
  by the last one of a run, so the guest counts none of what QEMU does between
  them: after a save given up, the end of the dirty log alone takes up to 60 ms
  on a busy host (**measured**). The guest's time of day is behind by the stop,
  until the device has the guest set its clock
  ([graphics-kext/design.md](graphics-kext/design.md), "The resume"). A VM
  without the device has nothing that sets it, so its counter counts a pause.
  When suspend comes to Windows hosts, `whpx_cpu_update_state` has to stop the
  guest's time (`WHvSuspendPartitionTime`) at every stop, not only at one for a
  disk. An arm64 guest's counter has a rule of its own ("arm64 guests: the
  clock").
- **The machine:** macOS places every 64-bit prefetchable BAR below 4 GiB,
  where a 1 GiB BAR needs the window to start at or below 0x4000_0000. So a
  q35 machine with the device keeps at most 1 GiB of the guest's RAM below
  4 GiB (`-machine q35,...,max-ram-below-4g=1G`): with q35's default of
  2 GiB there, BAR 2 gets no address and the kext finds no region
  (docs/graphics-kext/design.md, the region; `REGION_SIZE` in
  `crates/reims-vgpu-graphics/src/device.rs`). `reims-ctl` gives its x86-64 VMs
  the device by default and adds the option with it
  (`crates/reims-ctl/src/qemu.rs`). Another host that adds the device adds
  the option too. Where it does not, the device's realize warns, naming the
  option: on a PC machine (one with the `max-ram-below-4g` property) with
  RAM at 1 GiB.

`CONFIG_REIMS_GRAPHICS` is set for every target when the library is found,
whatever its accelerator, so `make qemu` on a Mac builds the device into
`qemu-system-x86_64` too, where it runs under TCG.

**Measured** on an RTX 3090 (NVIDIA 620.70.06) under KVM, macOS 26.7.2 with
the window open: the guest's `shutdown -h now` ended QEMU 11 s later with
exit code 0, the library's let-go of its one GPU device logged
(`reims_vgpu_vulkan::let_go`, at debug), no `reims-vgpu: fatal` line and no
core. Realized paused (`-S`) and quit through QMP, QEMU exited 0 with the
device kept to the exit.

### The GPU check's object

`-object reims-gpu-check,id=check` (`hw/display/reims-gpu-check.c`) has the
library check that the host's GPU and its driver answer right
([api.md](api.md), "The GPU check"), as QEMU makes its early objects: before
the machine, the accelerator and the display. Then QEMU exits, with 0 where
every check that ran was right, else with 1. So a check by hand is

```sh
build/qemu/qemu-system-x86_64 -M none -nodefaults -display none -object reims-gpu-check,id=check
```

with the variables that pick the GPU (`MESA_VK_DEVICE_SELECT`,
`VK_DRIVER_FILES`) and `REIMS_VGPU_LOG=info` for what the video arms say.

### Measuring WindowServer's composites

dtrace in an x86-64 guest adds to what it measures, so WindowServer's
composite time (`CompositorMetal::CompositeLayersToDestination`, CLTD) is
read with that function's own entry and return probes and no others, and
QEMU's CPU time is read with no dtrace in the guest. A script that also
probes what CLTD calls splits its time up, but its total is no longer
CLTD's. On-CPU samples of a guest thread key their state on `tid`: a
`profile` probe does not see a thread's `self->` variables.

**Measured** on the RTX 5080 Laptop GPU host with a macOS 26.6.1 x86-64
guest, under KVM:
- each pid or objc probe that fires costs the guest about 10 µs. A script
  of about 50 of them a composite adds 0.4 to 0.5 ms to CLTD, with Apple's
  own driver as much as with ours;
- `profile-997` on the guest's eight vCPUs adds about 30% of a host core to
  QEMU's CPU time.

On the host, QEMU is never traced with a per-task perf recorder: `perf record
-p` or `-t`, or tracepoint or uprobe events its new threads inherit. Each
thread carries the events, so **measured** on the same host, a thread's exit
took 0.12 to 12 s and at least 0.13 s of CPU in `perf_event_exit_task`, and
as the host's bursts of graphics threads exited, those exits filled 22 to 23
of its 24 CPUs, starved the vCPUs and froze the guest for 1.3 to 10 s: frames
of up to 9.5 s. A host trace records system-wide (`perf record -a`), filtered
by pid, and measures only after perf's first sample, since attaching its
uprobes made present gaps of 378 and 521 ms.

### fbt probes in the guest's kexts

`dtrace -l -P fbt -m ai.aneesiqbal.ReimsGraphics` lists no probes in a guest
as users run it: with SIP on, the kernel makes no fbt probe in any module
(`dtrace_fbt_probes_restricted`), and our kext is in the Boot kernel
collection in memory alone, so the dtrace command finds no file with its
symbols (**read** from xnu's public source).

An image for tracing our kext would set three things: a `csr-active-config`
that allows dtrace, `keepsyms=1`, and `OSBundleForceDTraceInit` (true) in the
`Info.plist` of the ReimsGraphics.kext that OpenCore injects, which `make -C
guest/kext DTRACE=1 BUILD=build/dtrace` builds. **Not measured**: whether the
three give our global functions their probes. If they do, the command above
lists about 314 entry probes, and `/usr/bin/log show --last boot --predicate
'eventMessage CONTAINS "OSBundleForceDTraceInit"'` prints no line.

## Linux hosts

`reims-ctl` runs its VMs on Linux x86-64 hosts, under KVM, with the library
on its Vulkan platform. These are the facts of such hosts the library and
QEMU rely on.

### Linux hosts: guest RAM's pages and the kernel's release

A VM on the reims-graphics device needs Linux 7.2 or later, under any
accelerator. `reims-ctl` refuses to start one on an older kernel
(`MIN_LINUX`, `crates/reims-ctl/src/runtime.rs`), and the device's realize
fails there, naming the running release (`reims_graphics_linux_floor`, by
`qemu_linux_release_meets_floor` in `util/cutils.c`, whose test holds its
table: `uname`'s release by its leading `MAJOR.MINOR`, one that does not
parse counting as older). Why: Linux 6.11 to 7.1 build a udmabuf's
scatterlist over a large folio with entries that name its head page and an
offset past the page, which amdgpu's import binds to the wrong host pages
(issue 185: a macOS 26.7.2 guest's kernel memory overwritten on a Radeon 890M
with Linux 6.18.59; the arithmetic is in
`crates/reims-vgpu-vulkan/src/os/linux/dma_buf.rs`, "The pages' size"), and
7.2 builds it from the pages themselves (`sg_alloc_table_from_pages`,
upstream `5bf888673e0d`, read from v7.2's `drivers/dma-buf/udmabuf.c`).

QEMU puts the guest's RAM, the memfd of `reims-ctl`'s VMs, on 2 MiB pages: it
advises it `MADV_HUGEPAGE` (`ram_block_add`, `system/physmem.c`), as it does
the device's RAM from the library's memory (the region, BAR 2, and each piece
of the Shared pool), and collapses it into huge pages as it preallocates it.
Each of the prealloc's threads takes a band of the RAM: it touches one page of
each 2 MiB and collapses that, then fills what was refused with small pages
and asks for it once more (`qemu_prealloc_mem_collapse`,
`util/oslib-posix.c`). The backend logs one line: how many of the RAM's bytes
are on huge pages, how long the longest band's collapse took, the number of
threads, how long they took in all, and the first failure.

QEMU takes that advice back once the RAM is filled, on every kernel
(`qemu_ram_settle_shared_file`, `util/oslib-posix.c`). With it, khugepaged may
collapse the memfd's pages into huge ones for as long as the VM runs, and
kernels lose bytes of a file in use as they do it, by one fault after another:
- `1f54708f40b8`: the collapse drops the dirty bit of pages a huge page was
  split into, so reclaim can throw their new bytes away (on a host with swap);
- `6ac69b444b85`: udmabuf can pin the page a collapse has just replaced, so the
  GPU reads old bytes and what it writes is lost;
- `8c4adb787f77`: a collapse that fails can leave a CPU a mapping of a page
  already freed;
- `5cac0245ebe6` (mainline `ca13678be3c2`), on a host that swaps: reclaim takes
  a written page out of the page tables, puts the TLB flush off, decides to keep
  the page and unlocks it. A collapse then finds it unmapped, has nothing to
  flush, and copies it while other CPUs still write to the old page.

7.3.5 has the first three fixes, 7.3.9 the fourth; no 7.2 release has any of
them. The fourth fault is read from the sources of 7.3.8, whose own collapse
flushes the TLB before it copies on every path.
**Measured** with a test on Linux 7.3.1, whose pages move by `MADV_COLLAPSE`:
of 159,386 dma-bufs made over a block of a memfd just being collapsed, 1,323
did not show the memfd's bytes, and never did again until they were freed. Of
5,414 made anywhere in the file while its blocks moved, 34 did not. A page
first touched by a read, then written and collapsed, lost its write each time;
one first touched by a write, as the prealloc touches the RAM, lost none.

khugepaged does both without any `MADV_COLLAPSE`. **Measured** with tests on
Linux 7.3.1 in small VMs, with khugepaged's scan at its fastest:
- dma-bufs, on an AMD host, over 64 MiB of shared memory: 6 of 27,477 no longer
  showed the memory, while khugepaged moved 246 blocks;
- a process's writes, on an Intel host, in a VM that swapped to compressed
  memory: 86 lost, once, all in one 2 MiB block at one time, in 58 million
  rounds with 775 blocks collapsed beside them. The pages showed what had stood
  there 2 to 8 writes earlier. Three more such runs lost none, one on the Intel
  host (49 million rounds) and two on the AMD one (164 and 186 million);
- a vCPU's writes: none lost, in any run.

The small VM lost the process's writes itself, by none of the four faults. A
VM's kernel leaves the TLB flush of a vCPU that is put off to KVM
(`kvm-pv-tlb-flush`), and here the vCPU had run a VM of its own. **Measured** on
Linux 7.3.1, on one Intel CPU: 10 losses in 97,908 merges with both; none in
116,087 with that flush off, where 12 were expected; and none in 87,590 with no
inner VM, where 9 were. A computer that isn't itself a VM was not seen to lose a
write.

So our runs show the first two of the four faults. The other two are read from
the sources and seen in no run. By them, the fourth would need a host that
swaps, and guest memory that QEMU writes itself, such as what a disk read
brings, could turn old again. These are stress loops, and say nothing of how
often it happens in use. No loss in a macOS VM is traced to any of it.

The RAM, the region and the displays' scanouts take `MADV_NOHUGEPAGE`,
which refuses khugepaged whatever `shmem_enabled` says (without either advice
it still takes a memfd's pages at `always` and `within_size`). The advice
belongs to one mapping, so the library gives it to its own mappings of those
files (`crates/reims-vgpu-vulkan/src/os/linux/vm.rs`, "No huge page made of
them"). The Shared pool's pieces need none: they are the GPU driver's memory,
which khugepaged can't take. The prealloc's own collapse stays, as no vCPU or
device uses the RAM yet.

**What it doesn't cover**, before 7.3.9 on a host that swaps: the fourth fault
needs no khugepaged. Where another reclaimer writes such a page to swap before
the first one's flush, what QEMU or another program writes to it in that moment
is lost, a vCPU's writes again excepted. That is read from the sources too, and
seen in no run.

QEMU gives the advice to every block it maps from a shared file as it makes it
(`qemu_ram_kept_from_khugepaged`, `system/physmem.c`): any memory backend's,
the machine's other memory with `aux-ram-share=on`, and what another process
shares with it. A postcopy's destination leaves such blocks alone when it turns
huge pages on again. `reims-ctl` starts no VM of the last two kinds.

**Measured** on Linux 7.3.1 (64 MiB of a memfd, `shmem_enabled` `advise`):
after the advice every huge page is still there, KVM maps all of them at 2 MiB,
and khugepaged may no longer take the mapping. Three things are lost: a huge
page whose mapping goes, as a swapped one's does, comes back as 4 KiB pages; a
block the prealloc got no huge page for stays on 4 KiB pages (the share it gets
is below); and the region and the scanouts, which nothing fills first, are on
4 KiB pages from the start.

**Measured** on a Radeon 780M (macOS 26.7.2, 6 GiB, 3840 by 2160, one boot each
of one build on Linux 7.3.8, the second with the guard): the RAM was
on huge pages whole in both. Of the region, 44 to 46 MiB were ever touched, 44
MiB of them on huge pages in the first boot and none in the second. While a
Safari window was dragged at 60 frames a second, the 4 KiB pages cost nothing
that showed: 27.8 ms of vCPU time a frame against 29.6, and 3.53 ms of GPU time
against 3.56 (the means of five and six drags of 12 s; single drags of one boot
are up to 20 % apart in vCPU time and 4 % in GPU time).

The share depends on the host's free memory as the VM starts. **Measured** with
8 GiB of guest RAM and the host's memory full of cached files, twenty starts:
96.8 % of the RAM on huge pages at the median and 96.1 % in the worst start,
filled in 782 ms at the median. Filling with small pages first and collapsing
after gave 89.9 % and 78.5 %, in 1173 ms.

What decides the share is how much of the free memory still lies in blocks of
2 MiB. **Measured** in 88 starts on five hosts in one day (2026-12-28, Linux
7.2.8 to 7.3.8, 5 to 8 GiB of guest RAM): on four of them the median start put
all of the RAM on huge pages, and the worst 60, 67, 69 and 99.9 %. The fifth,
up for twelve days, runs builds all day: 63 % at the median, 0.6 % in the worst
start. A start with the whole RAM on huge pages took 0.2 to 0.5 s to fill it,
and one below 95 % 0.7 to 1.4 s (medians by host), spent on the kernel's
compaction.

A longer search does not help. **Measured** on that fifth host with 6 GiB of a
memfd, filled as the prealloc does it: 21 GB were free, 1,288 blocks of 2 MiB
among them, and 1,843 of 3,072 units got one. The refused units, asked for
again and again by one thread, gained none in 0.4 s and 37 in 3 s, though the
kernel looked through 279 million pages. In a second run 7 of 1,121 came in
1 s. `MADV_COLLAPSE` compacts and reclaims by itself, so there is nothing
stronger to ask for without root.

khugepaged would add little to such a start. At its defaults it takes at most 8
blocks (16 MiB) every 10 s, for all processes together, and after a refusal it
sleeps 60 s (read from the source; its counter rose by 0 to 13 in 10 s on five
hosts, with blocks that were huge already and only mapped anew in it). The
2.4 GiB a start at 60 % lacks would take it 26 minutes at best, with a free
block for each.

Measured on an RTX 5080 Laptop host (macos-26, 16 GiB, a drag and a UFO test, 2026-10-27),
with the RAM on huge pages from the THP settings at a fault: KVM mapped about
10 GiB of the guest at 2 MiB, and the vCPUs' time a frame was 6-7% lower than
on 4 KiB pages at the same frame rate.

### Linux hosts: guest RAM resident from the start

`reims-ctl` has QEMU allocate the guest's RAM whole as it starts
(`prealloc=on` on the memfd backend), with as many threads as the host has
CPUs (`prealloc-threads`; QEMU takes at most the host's online CPUs, 32,
and one thread for each 64 MiB of the RAM). Without it, the guest's first
touch of a page faults on a vCPU, and KVM resolves the fault through
`get_user_pages`, which
holds the process's mmap lock for read. Where the host backs the memfd with
transparent huge pages (above), that fault allocates a 2 MiB page, and with
`defrag` at `madvise` (the kernel's default) and QEMU's `MADV_HUGEPAGE` it
reclaims and compacts memory for it inside the fault. On a host whose free
memory is fragmented, compaction mostly fails and can take over a second. A
thread that asks for the lock for write meanwhile (glibc growing a heap by
`mprotect`, a view's `mmap`) waits behind the fault, and every later reader
waits behind it, the other vCPUs' faults among them.

Measured on an RTX 5080 Laptop host (CachyOS, Linux 7.2.8; transparent huge pages
`enabled` always, `defrag` madvise, `shmem_enabled` advise;
`compaction_proactiveness` 0; macos-26, 16 GiB, 8 vCPUs; Safari playing the
4K HEVC clips one, two and three at once; 2026-11-08), two boots each way:
- without prealloc, vCPUs stood in uninterruptible sleep, waiting for the
  lock, for 15 and 22 s of the boot in all, up to 1.0 s at a time; vCPUs'
  faults held it for up to 1.8 s, and 94 and 95% of the boot's direct
  compactions failed; the clips presented 1.1 to 57 frames a second and
  dropped up to 1,570 frames each;
- with prealloc, no vCPU took the mmap lock, the longest hold of it was
  1.9 ms, and the clips presented 50 to 58 frames a second, dropping 0 to 4;
- QEMU took 5.3 and 6.5 s from its start to its first vCPU thread, against
  0.05 s, and the process held 17.1 to 17.2 GiB at the guest's first Safari
  page, against 10.9 GiB (14.5 to 15.0 GiB at the end of the playback
  without prealloc).

Through `reims-ctl`, installed by `scripts/install-ctl.sh` (macos-26.7.2,
8 GiB, 8 vCPUs; 2026-11-08): on a Ryzen 7 8745H host (Radeon 780M) QEMU reached its first
vCPU thread 0.53 s after its start and `reims-ctl start` returned in 0.8 s;
on a Core i9-13900H host (Iris Xe) `start` returned in 8.9 s. Both reached the desktop with
all of the guest's RAM in 2 MiB pages.

A host without the free memory for a VM's RAM now refuses the VM as QEMU
starts, where before it overcommitted: the kernel kills QEMU during the
allocation, and `reims-ctl start` says what the VM needs and what the host
has available (seen with an 8 GiB VM in a 3 GiB memory cgroup).

An arm64 VM's RAM is allocated the same way on a Linux host, under KVM and
under TCG, as its first touches fault on its vCPUs' threads as an x86-64
VM's do. QEMU collapses it into huge pages only over 4 KiB base pages: on a
host of 16 KiB pages, as Asahi Linux's, it stays on the pages it was
allocated on. **Not measured**: an arm64 VM's stalls without it, and its
start with it, on an arm64 host.

### Linux hosts: `vm.max_map_count`

On Linux the library's views of guest memory take kernel mappings, which
count against `vm.max_map_count` (the kernel's default is 65,530; some
distributions raise it). An x86-64 macOS 15 or 26 guest hands out its pages
in clumps laid backwards where nothing reverses them, of 16 KiB at the stock
clump size and of 64 KiB under the `clump_size=16` that new OpenCore images
set (RgfxGate reverses them:
[docs/graphics-kext/design.md](graphics-kext/design.md), "Free-page order
(x86-64)"), and a mapping of a file runs only forwards, so a view mapped from
the guest's files then takes a mapping per 4 KiB page.
Measured on an RTX 5080 Laptop GPU host (Linux 7.2.8, `vm.max_map_count`
1,048,576) with a 16 GiB macOS 26.6.1 guest at 3840x2160 HiDPI on 2026-10-27:
- 99.97% of the views' mappings were single 4 KiB pages;
- within 190 s of a window drag, a resize and Safari scrolling, the views held
  1.03 million mappings over about 4 GiB of guest pages, each page in about
  one view. That passed the budget, and the process died.

So the library maps a view of scattered pages as dma-bufs of those pages,
made with `/dev/udmabuf`: one mapping per 4 MiB at udmabuf's stock
`list_limit` of 1,024 (`crates/reims-vgpu-vulkan/src/os/linux/vm.rs`, "Views
through dma-bufs"). How the GPU then takes those pages is rt's answer at
each import (`crates/reims-vgpu-vulkan/src/rt_platform/buffer.rs`, "Pages
no pin takes"); the library never hands rt a pointer into a dma-buf's
mapping, which no kernel pin takes:
- **RADV** imports a view's pages as a dma-buf of the files behind them, and
  imports no pointer to a memfd's pages, so every import takes the dma-buf
  route and the views stay small. It binds several dma-bufs behind one
  buffer (rt's `dma_buf_granule`, 64 KiB).
- **NVIDIA's driver** pins a pointer's pages, and refused a pointer into a
  udmabuf mapping (615 on an RTX 5080 Laptop, 2026-10-27; 620.70.06 on an
  RTX 3090, 2026-11-19). rt refuses its dma-buf of a view's pages too: rt
  imports a dma-buf only into a host-visible, host-coherent type, and the
  query of a udmabuf's descriptor offers types 0x11, neither of them both
  (RTX 3090, 620.70.06, 2026-11-20). At rt's first such refusal, once a
  process (`os/linux/import.rs`, `views_need_files`; counted
  `rt-imports-from-files-dma-buf-refused`):
  - The refused view's pages, and those of every later import that lies in
    a dma-buf's mapping, are mapped from their files and imported by their
    pointer (`vm.rs`, `unfold`; counted `rt-imports-from-files`).
  - Views are mapped from their files from then on, a mapping a run, while
    they fit 8,192 mappings short of the budget (`budget.rs`, `HEADROOM`),
    and through dma-bufs past that.
  - It binds no several dma-bufs behind one buffer (rt's `dma_buf_granule`
    is `None`, read as the device is made), so a view more than one dma-buf
    holds (udmabuf's defaults: 1,024 runs, and 64 MiB on Linux 7.2, no byte
    limit from 7.3) is mapped from its files from the first (`vm.rs`,
    `past_one_dma_buf`), counted with the most runs of one at the end of
    each `rt-diag import-paths` line (`views from files as too large N
    (most M runs)`).
- **ANV** imports a view's pages as a dma-buf of the files behind them from
  metal2vulkan d122da6ae3 on: rt takes the first type the query offers that is
  listed, device-local, host-visible and host-coherent, type 1 on the Iris
  Xe of RPL-P (offered 0x7f, type 0 device-local only; before d122da6ae3 rt tried
  type 0 alone and refused, as NVIDIA's above). It imports a pointer to a
  file's pages too, but a texture over such an import is made by copying its
  bytes out and back, so on an integrated GPU a view of one run, whose pages
  are mapped from their file, goes as a dma-buf as well (`buffer.rs`,
  "Dma-bufs of the pages"), and by its pointer, held as below, only where the
  host makes no dma-buf of it. It binds no several dma-bufs behind one buffer
  either, so a view more than one dma-buf holds is mapped from its files from
  the first and imported by its pointer (`vm.rs`, `past_one_dma_buf`), counted
  as above.
- **An import whose pages cannot be mapped so**, within 8,192 mappings of
  the budget, or whose pointer and dma-buf rt both refuse, is made over a
  copy: a Shared block of rt's own that holds the pages' bytes, synced by
  the bytes the CPU and the GPU changed at each commit and completion that
  use it (`buffer.rs`, "A copy at the refusal point"; counted
  `rt-imports-copied`). It takes no mapping.
- **Before anything would die or be refused at the whole budget**, the
  library folds back into dma-bufs the views' pages mapped from their files
  that no live import a device may pin holds, and weighs again (`vm.rs`,
  "Folding back"). Each import rt may take by its pointer holds its pages
  so from before it asks where they lie until rt frees it
  (`device_lend.rs`, `MappingsHeld`; `import.rs`, `Pinned`), and a hold
  recorded while a fold maps waits for that fold to end, so the import sees
  what the fold mapped and takes the dma-buf route there. ANV over i915
  lost its device when a fold came under a pointer it had imported
  (docs/lessons.md; the likely route, not traced: i915 takes the pages
  again from their new mapping). Only where the fold frees too
  little is a view or an import refused. A buffer's or heap's import short
  of the headroom folds the same way before it is copied, where the views
  grew or an import was freed since the last such fold. A map the kernel
  itself refuses at `vm.max_map_count`, when the rest of the process holds
  more than the 16,384 kept for it, folds the same way and is tried once
  more.
- **What is refused for want of mappings** answers as the same call does on
  Metal when memory runs out: a remap of guest pages, or a range
  a view is made of, answers `KERN_NO_SPACE` with nothing mapped, and the
  library's own memory none. Each is counted and
  logged at the first and at each power of two, those after the first at
  debug (docs/conventions.md).
- **Where `/dev/udmabuf` is not the process's** (the device node is the `kvm`
  group's on Ubuntu), every view is mapped from its files, so views past the
  budget are refused as above. At the kernel's default that is about 192 MiB
  of an x86-64 guest's views, so such a host needs udmabuf, not a higher
  limit.

The budget is `vm.max_map_count` less 16,384 mappings kept for the rest of
the process (QEMU, the C library, the driver, the runtime). On the same host,
with a 12 GiB guest on 2026-10-10, the process held 1.7k to 4.6k mappings
besides its views. The library's own count is exact at every map and unmap,
and views and imports that choose between files and dma-bufs are weighed
together as they are made, so threads making them at once cannot pass the
line between them.

What gets logged:
- Where udmabuf is not the process's, a warning when the guest's RAM is
  leased, if the RAM at a mapping per page (4 KiB, on an arm64 host 16 KiB, or the
  host's where that is larger) would not fit.
- Each answer given for want of mappings, counted, at the first and at each
  power of two (after the first at debug), and in the degradation counts as
  `out-of-host-memory`.
- On a device that needs pages mapped from their files, an information line
  if imports of all of the guest's RAM, a mapping per such page, would come
  within the headroom of the budget, with the `sysctl -w
  vm.max_map_count=...` value that covers them (2^23, 8,388,608, for a 16 GiB
  guest on x86-64): past that, buffers and heaps not bound in a chunk are copied.
- Each buffer or heap copied for want of mappings is counted with
  its bytes, logged at the first and at each power of two (after the first
  at debug), and written to
  the trace (`nrcopy`: first byte, length, mappings it would have taken).
- On a device that needs pages mapped from their files but takes no host
  memory by its pointer, an information line, once, that the guest's RAM is
  not used whole.

### Linux hosts: AMD GPUs and udmabuf

RADV refuses to import pages with a file behind them as host memory, and the
guest's RAM and the library's views are all memfd pages. Where the pointer
import is refused, the runtime imports dma-bufs of the same pages, which the
library makes with `/dev/udmabuf`, cut into chunks within udmabuf's limits as
the host has them (`crates/reims-vgpu-vulkan/src/os/linux/dma_buf.rs`). The
device node is the `kvm` group's on Ubuntu. Where QEMU cannot open it, an AMD
GPU takes such pages as a copy (`rt-imports-copied`, above), and views past the
mappings' budget are refused; a guest can then crash at higher resolutions.

What the chunks must hold, **measured** with a 14 GiB macOS 26.6.1 guest at
one 1920x1080 display on an RTX 3090 host, where every import is host
memory: at the idle desktop, 829 imports, the largest 63.3 MiB, 19 of more
than 1024 runs of file pages and the most 16,201 (4 KiB pieces); with Safari
open on wikipedia.org, 4,551 imports and 29 of more than 1024 runs. At
udmabuf's defaults (1024 runs, and 64 MiB on Linux 7.2, the oldest the device
runs on, no byte limit from 7.3: `size_limit_mb` is `INT_MAX` there, read in
upstream `drivers/dma-buf/udmabuf.c`) the 16,201-run import is 16 chunks, cut
by `list_limit` alone. On a Radeon 780M at its kernel's defaults the same
guest cold-boots to its desktop, and Safari loads wikipedia.org and quits,
with none of 5,119 dma-buf requests refused: 5,095 took one dma-buf, and the
rest 2 to 16.

### Linux hosts: udmabuf's `list_limit`

ANV binds no several dma-bufs behind one buffer (above), so a view of guest
pages in more runs than udmabuf's `list_limit` is mapped from its files and
imported by its pointer, and where the view is a surface's pages, each make
of a texture in place over that import copies the bytes under the texture
out and back (a restoring make, `rt-restoring-makes`). **Measured** on an Iris Xe (Mesa 26.2.6's ANV, Linux
7.3.1-1-cachyos) with a colour-grading benchmark of about 153 s in an x86-64
macOS 26.7.2 guest, two runs at each limit, alternated (potluck job
`96592`, 2026-12-09). At the kernel's default of 1,024, the guest's
14 to 15 MiB window surfaces, each in more than 1,024 runs, were imported by
their pointer. In each run, boot included, 206 and 196 restoring makes
copied 4.07 and 3.44 GB, waited 3.15 and 2.86 s for the GPU work ahead of
them, and spent 2.56 and 2.01 s in their spans (1.3 to 1.7% of the
benchmark's time), and QEMU held up to 36,563 mappings. At 32,768 ANV took
each of those surfaces as one dma-buf, refusing none: 82 and 53 restoring
makes copied 60 MB a run and spent 0.11 and 0.06 s in their spans, and QEMU
held up to 1,871 mappings. The benchmark's time and frame rate stayed the
same (152 to 154 s, 3.9 to 4.0 frames a second at either limit): the GPU's
work bounds it. The library reads the limit as the host has it and asks no
host to change it. Reims OS sets it to 32,768 at each start
(`os/pkg/reims-vgpu/PKGBUILD`).

### Linux hosts: Intel GPUs without a shared last-level cache

Arrow Lake-S's iGPU (`deviceID` 0x7d67, Xe-LPG; ANV of Mesa 26.2.4 on i915,
Linux 7.2) shares no last-level cache with the host, and ANV's one
host-cached memory type there (`DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED`)
is not coherent: the GPU reads stale 64-byte lines of what the host wrote
into it. A texture placed there for its host copy shows sparse, fully
transparent 4x4-pixel blocks (one line of a Tile4 32-bit image) in an x86-64
macOS 26 guest's boot logo, Dock icons and widgets (**measured**).
metal2vulkan keeps a host-copied texture out of memory the host maps without
coherence (since `edb5ffd8cc`), and the guest draws them whole.

### Linux hosts: Intel GPUs on i915: a reset of QEMU's context

i915 resets a context on the render engine (`rcs0`) that the GPU does not
preempt within the engine's `preempt_timeout_ms`, 7500 ms on Gen12 (Linux's
`CONFIG_DRM_I915_PREEMPT_TIMEOUT_COMPUTE`: Gen12 has no mid-thread
preemption), and logs `qemu-system-x86[PID] context reset due to GPU hang`.
With GuC submission, i915's default on Alder Lake-P, Raptor Lake-S and later
(`intel_uc.c`), GuC applies that timeout, which a context takes into its GuC
policy when it registers (`register_context`). The heartbeat
(`heartbeat_interval_ms`, 2500) raises its pulse's priority each interval
and waits twice the preempt timeout at the highest before i915 resets the
engine itself. The GPU preempts between commands and thread groups: i915
sets Gen12's compute preemption to thread groups
(`WaDisableGPGPUMidThreadPreemption:gen12`), and ANV (Mesa 26.0.8 and
26.2.6, `init_render_queue_state`) keeps compute there, sets 3D preemption
to mid-command-buffer, and on Gen12.0 turns preemption off during a draw. So
one draw or one thread group that runs past the timeout is reset, where a
command buffer of many runs on (**read from code**, Linux 7.0).

**Measured** on a Raptor Lake-P's Iris Xe (Linux 7.3.1, Mesa 26.2.6),
2026-11-16, with an x86-64 macOS 26.7.2 guest through its boot, Safari's
pages and videos in QuickTime Player: with i915's defaults nothing was reset,
nor with a preempt timeout of 50 ms, and the longest runtime command buffer
took 128 ms of GPU time. After a reset of the whole GT made through debugfs
(`i915_wedged`) the runtime made its `VkDevice` again in 209 ms and the guest
ran on with its video, but the contents of 449 textures were lost, the
desktop picture's among them, which stayed green.

### Linux hosts: NVIDIA's pipeline import budget

**Measured** by 2026-10-11 on an RTX 3090 and an RTX 5080 Laptop GPU, NVIDIA
driver 615.71.09, with the runtime of that time: once a process had loaded about
29 MB of pipeline code from a cache, `vkCreateGraphicsPipelines` answered
`VK_PIPELINE_COMPILE_REQUIRED` for the pipelines after it, so each of those
compiled, 14 to 24 s for each of the big glass pipelines (Xgc), on every boot:
on the 5080 about 10 of them fitted in a process. The budget was the same
whether the code came from `VkPipelineCache` data or from pipeline binaries
(`VK_KHR_pipeline_binary`), with the driver's own cache on or off, in one cache
or twelve, and destroying a cache gave none of it back. Only fewer bytes helped:
smaller shaders, fewer pipelines per state.

Boots since then do not show those compiles. **Measured** on x86-64 macOS
26.7.2, with the cache's greatest size in the boot, which is not what the driver
loaded from it:

| when | card, driver | runtime's cache at the start | pipelines | creation, summed | slowest | cache, at most | job |
|---|---|---|---|---|---|---|---|
| 2026-12-22 | RTX 5080 Laptop, 615.71.09 | without these pipelines | 397 | 8.27 s | 3.35 s | 71.4 MB | 106971 |
| 2026-12-22 | the same | warm | 400 | 0.56 s | 0.07 s | 79.0 MB | 109233 |
| 2026-12-06 | RTX 3090, 620.70.06 | warm | 704 | 0.22 s | not logged | 60.2 MB | 90273 |
| 2026-12-22 | RTX 2080, 620.85.02 | empty | 386 | 9.50 s | 3.17 s | 6.3 MB | 110383 |
| 2026-12-22 | the same | warm | 394 | 0.11 s | 0.03 s | 29.0 MB | 110383 |

The slowest render pipeline in any log kept of an NVIDIA card took 3.8 s, in a
boot from an empty cache that ran a GPU benchmark too (job 105488). Whether the
driver still has the limit is not known. No log counts the bytes a process loads
from a cache, and probably none of these boots loaded 29 MB: boots from an empty
cache left 6.3 to 12.5 MB, which is all that a repeat of them can load, and the
larger caches probably hold the pipelines of several builds.

### Linux hosts: a first boot's pipeline makes

The Vulkan platform gives the runtime a cache directory, `reims-vgpu-rt`
under the cache directory of the user QEMU runs as
(`crates/reims-vgpu-vulkan/src/rt_platform/device.rs`), where the runtime
keeps its lowered functions and pipeline caches. A guest's first boot on a
host fills it; later boots load from it.

The runtime makes that directory for its user alone, and closes one of the
user's own that is open to others. One that belongs to another user, root among
them, or that others can write to and that is marked as shared, is not
used: every start then compiles each shader again, and QEMU's log has a line
that says why (`the shader cache directory is not used`). On Windows nothing is
looked at.

**Measured** on 2026-11-20 on an RTX 2080 and x86-64 macOS 26.7.2: two boots
of the same guest disk, the first with the directory empty and the second
with the 31.2 MiB the first left there, each through the desktop, browser
pages and a 3D benchmark's first five scenes:

| | first boot | second boot |
|---|---|---|
| translations | 627 | 94 |
| pipeline creation, summed | 12.5 s | 3.7 s |
| translation, summed | 2.8 s | 0.45 s |
| the benchmark's first scene, loading | 7.5 s | 3.9 s |
| the benchmark, frames a second | 22.0 | 23.4 |

NVIDIA's driver keeps a disk cache of its own beside the runtime's,
`nvidia/GLCache` in the user's cache directory (by its README,
`XDG_CACHE_HOME`, else `.cache` under `HOME`). It keeps it only for a Vulkan
instance made while that directory exists, and does not make the directory
itself: an instance made before it exists keeps none, even once Mesa's
drivers or the runtime make the directory later in the same process.
With no `.cache` in `HOME` the driver wrote nothing, and with an empty one it
wrote its cache as the pipelines were made, however the process ended
(**measured** on 2026-11-20, NVIDIA 620.70.06). A user's `HOME` has `.cache`,
which `scripts/install-ctl.sh` makes for `~/.cache/reims-ctl`. So a boot that
stands for a user's first one starts QEMU with a `HOME` that is empty but for
an empty `.cache`.

### Mac hosts: Metal's cache of compiled shaders

On a Mac the driver, KosmicKrisp, writes each shader as Metal source, and
Apple's compiler service compiles it. The runtime's cache in `reims-vgpu-rt`
saves the translation to that source, not the compile, whose results Metal
keeps itself, in a folder named by the program's bundle identifier in the
user's cache directory (`getconf DARWIN_USER_CACHE_DIR`). The programs without
an identifier share one, `com.apple.metal`. One of them that finds it open in
another takes another part of it, which may hold none of its shaders (macOS's
log then has `list file already locked` from `libCoreFSCache.dylib`), and any
of them may reset it (`Invalidating cache`), as this repository's x86-64 bundle
tests did under Rosetta.

So QEMU's binary carries an Info.plist with an identifier,
`ai.aneesiqbal.reims-vgpu.qemu` (`vendor/qemu/pc-bios/qemu-Info.plist`), and
its cache is its own, in a folder of that name.

**Measured** on 2026-12-22 on an M3 Max with other jobs running, two boots of
macOS 27.0.1 under HVF, the first with that folder missing:

| | first boot | second boot |
|---|---|---|
| requests to Apple's compiler service | 640 | 94 |
| longest compile | 30.5 s | 3.5 s |
| first IOSurface on the display, after QEMU's start | 45.8 s | 12.8 s |

A release's first boot on a Mac still compiles everything. Most of the wait is
one WindowServer shader, 5.2 MB of Metal source from macOS 27's and 2.9 MB from
macOS 14.6.1's, whose compile took from 7 to 32 s in the day's boots, and in
which the display stood still. To see what a boot compiled, read the service's
lines for QEMU's pid:

```sh
/usr/bin/log show --last 10m --info --debug --predicate \
  'process == "MTLCompilerService" AND eventMessage CONTAINS "qemu_system"'
```

### Linux hosts: the guest's disk

`reims-ctl` gives a VM its system disk as an image file in the VM's
directory (qcow2 for a new disk), on QEMU's defaults (`cache=writeback`,
`aio=threads`) but for a qcow2 image's L2 cache, which may grow to 32 MiB
(`l2-cache-size=32M`: QEMU's own limit on Linux, and 8 MiB on Windows,
which maps 64 GiB of a disk of 64 KiB clusters, half a new disk; QEMU
keeps it to what the image's size needs). Each guest flush reaches the host's
disk, an install's too. Dropping an install's (`cache.no-flush=on`) made one
of macOS 26.7.5 reach Setup Assistant in 955 s rather than 1,120 s, one run of
each (2026-12-23, a two-minute build beside the slower run) on a bcachefs
volume of an NVMe SSD and an iSCSI drive, where a flush waits for the network
too; on an SSD alone it is not measured. A macOS that restarts keeps its QEMU,
though, so the VM would drop them until its next start, days of work later perhaps, and a power cut or a host
crash then can damage the disk. The disk is on NVMe for a VM reims-ctl makes. A VM whose settings name no controller, as those of a VM
made before NVMe was the default do, has it on AHCI until a start with no
installer attached moves it to NVMe and names NVMe in the settings; settings
that name another controller keep it ("x86-64 macOS guests: the disk on
NVMe"). AHCI drops the TRIMs the guest sends (QEMU's default
`discard=ignore`). NVMe and virtio pass them to a qcow2 image of version 3,
which keeps their clusters (`discard=unmap,discard-no-unref=on`, "x86-64
macOS guests: the disk on NVMe"); one of version 2 gets none. A raw disk gets
them on virtio alone. Virtio has an iothread of its own. On AHCI the guest's
flush (FLUSH CACHE EXT) is not queued: an x86-64 macOS 26.7.2 guest started no other disk
command while one ran, over 1,069 to 1,368
flushes a boot. On NVMe it went on reading and writing during its flushes
(4,870 to 17,485 commands a boot).

A disk that holds a snapshot of `reims-ctl snapshot take` also has
`lazy-refcounts=on` (`crates/reims-ctl/src/snapshot.rs`, `counts_lazily`).
Without it QEMU flushed the image's file twice for each of the guest's writes
to a cluster the snapshot shares, with the guest's other reads and writes
waiting. **Measured** on an NVMe SSD under btrfs (2026-12-23), QEMU's storage
daemon with the disk as reims-ctl gives it, one run a way, the disk without a
snapshot first and last:

| the disk | 4 KiB writes, one at a time | 512 KiB writes, 8 at a time | longest read beside these |
|---|---|---|---|
| no snapshot | 47,467, 34,603 a second | 388, 1,379 MiB/s | 1.2, 1.0 ms |
| a snapshot | 33 a second | 31 MiB/s | 4.07 s |
| a snapshot, `lazy-refcounts=on` | 11,546 a second | 374 MiB/s | 1.48 s |

The table is of a QEMU that lowered a replaced cluster's use at once. Ours keeps
such clusters in a list and lowers their uses together after a flush
(`qcow2_co_flush_replaced`), and before a write that needs a new L2 table or
refcount block it flushes the image with its other requests going on. Small
writes over a snapshot then ran at 12,000 to 13,000 a second there without the
option too. **Measured** on one NVMe SSD under btrfs (2026-12-23), 8 GiB of
512 KiB writes to new space, 8 at a time, without a snapshot, and a 4 KiB read
every 20 ms beside them, four runs of each QEMU in turn: the longest read of a
run was 0.39 to 1.45 s before and 0.01 to 0.08 s now.

A guest's flush waits for the host's disk. **Measured** on an NVMe SSD under
btrfs with `compress=zstd:1` (2026-12-25), 200 s of a guest's recorded disk
commands carried out again through the page cache with nothing else using the
disk, one run, into a fresh file: 973 flushes took 2.7 ms at the median, 34 ms
at the 99th percentile and 450 ms at most, and a read beside a flush 0.2, 14
and 25 ms.

With it QEMU writes how often each cluster is used as it closes the image. An
image whose QEMU was killed is marked, and the next QEMU counts its clusters
again before the VM starts: a 100 GiB image with a snapshot answered its first
read 0.27 s after QEMU's start there, against 0.02 s without the option.
**Unknown**: how long the count takes on a hard disk.

QEMU's log says so where a guest's read, write or flush takes 100 ms or longer
(`block/accounting.c`), with its time and size, and a bug report carries that
log: "disk 'disk' was slow: 9 flushes took 100 ms or more, the longest 1520 ms;
a write took 310 ms (1024 KiB)". The first is told at once, and those of the
next 20 s in one line, so a disk that is slow all the time makes three lines a
minute. The time is the device's own count, from the guest's request to its
answer, and a flush's wait for the writes before it is in it. A log without
such a line had no slow disk, but for the last 20 s before a crash. A TRIM is
left out.

A window can stand while the guest's flushes wait. QuartzCore writes a
signpost as an app presents a frame, and where the process's log buffer is
full, that call waits for `logd`. `logd` waits in its own file writes for
APFS's transaction, the transaction for the disk's flush, and the flush for
QEMU's `fdatasync` of the image. The app's later frames and their handlers
wait behind that present, as they do on a Mac: Metal runs scheduled and
completed handlers on one queue there too (**measured** on Apple silicon, macOS
27.0.1). The rest of the desktop goes on, unless WindowServer is the one that
logs. The chain was recorded whole on the 2026-12-22 release, macOS 15.8.5.

**Measured** on 2026-12-26 with macOS 15.8.5 and a program that presents 60
frames a second, while an app was copied into `/Applications` and opened (in
most rounds after a boot's first it was copied and did not open), on bcachefs
volumes of an NVMe SSD and an iSCSI drive that other work shared, and on an
NVMe SSD alone under btrfs. The runs were not at the same time, so the load
beside them differed. An overlay's base was on a network share:

| release, disk | rounds | the program's stands of 0.5 s or more | longest guest flush in the rounds |
|---|---|---|---|
| 12-22, overlay on the shared volume | 3 | in all three, up to 47 s | at least 11.7 s |
| 12-22, one file on the shared volume | 4 | in two, up to 6.3 s | not recorded |
| 12-26, overlay on the shared volume | 3 | none | 3.62 s |
| 12-26, one file on the shared volume | 3 | in the first, 1.1, 9.5, 18 and 3.1 s | 7.69 s |
| 12-26, one file on the SSD | 2 | none | 0.36 s |

In the stands of 12-26 a guest flush was open 99 to 100 % of the time, and the
guest never had two open at once. That overlap and the recorded chain are the
evidence that the flushes are the cause. A switch did not prove it: in rounds
between those of the last three rows the flushes were dropped, on throwaway
disks, and only one stand of 0.7 s came there, but the third and fifth rounds
of the one file had no stand either, with the flushes working.

Most of the time is the guest's own. In the stand of 9.5 s its 42 flushes made
53 `fdatasync`s: one each, 8.6 s in all, and 12 more, 2.6 s, which qcow2 makes
for its own order (`qcow2_co_flush_to_os`). The refcounts and the copied parts
of clusters have to be on the drive before the L2 tables that name them, so
one flush makes up to six. Syncs of 4 to 64 KiB took over a second too, so the
time is the drive's to commit and not that of unsaved data, and no round of
`block/write-out.c` ran in those stands. What could save some of that quarter
was compared on paper, and none is built:
- A disk with its metadata preallocated, or with larger clusters, needs fewer
  such syncs until a TRIM or a snapshot has writes change L2 again. It helps
  no disk that exists, and larger clusters copy more for a small write.
- `lazy-refcounts=on` drops the refcounts' half and keeps that of the copied
  parts. After a crash of the host the next start counts the clusters again.
- A larger L2 cache changes no sync.
- Sharing one `fdatasync` among flushes that wait together has nothing to
  share, as macOS sends one at a time.

**Measured** on two hosts (Linux 7.3.3; `/home` on btrfs,
`compress=zstd:1,ssd,discard=async`), cold boots of macOS 26.7.2 from a
reflink clone through a Safari page load, a window resize and a scroll
(2026-11-11 and 12). A wait is a span of 300 ms or more in which none of the
guest's outstanding disk commands completed:
- On a DRAM-less SSD (Lexar NM620), a single read took 0.3 to 2.0 s now and
  then. A guest command waits behind such a read, and a guest flush also
  waits behind btrfs's transaction commit, which comes every 30 s and took up
  to 2.5 s there; a flush writing back about 1 GB the guest had just written
  took 1.01 s. On QEMU's defaults six boots had 0 to 6 waits, 3.91 s in all
  at most.
- On a Samsung 970 EVO Plus eight boots, two of them on NVMe, had one wait,
  0.33 s in the firmware.

`reims-ctl` stays on the defaults, as no other choice did better on the Lexar:
- `aio=io_uring`: 0 and 1 wait, within the defaults' spread. Our QEMU is built
  without io_uring. With it the main loop runs on a ring too, and can sleep
  through a finished disk read ([lessons.md](lessons.md), "A QEMU built with
  io_uring"). What it would gain is in reads the host's page cache already
  holds: a 16 KiB read, one at a time on virtio, took 9.6 us against 18.4 with
  threads, where the same read took 98 to 160 us off a cold NVMe SSD
  (**measured** 2026-12-27).
- A nodatacow image (made in a `chattr +C` directory): 3 and 6. Before
  writing in place, btrfs checks that no other file shares the extent, and
  the flushes' fsyncs waited on those reads, up to 1.95 s.
- `cache=none`: 6 and 6. Btrfs writes a direct write to a checksummed file
  through the page cache, under the inode's lock, which held every other read
  and write of the image for up to 729 ms, and the guest's reads no longer hit
  the host's page cache.

The image is saved as the guest writes, and not only at its flushes. Linux
lets writes wait in RAM up to a share of the memory (`vm.dirty_ratio`, 20 % by
default), and a guest's flush then waits for all of them. macOS 26.7.2 panics
43 s after it sent a flush that does not end ("nvme: 3rd party NVMe
controller. Command timeout. Flush."), and 11.7.11 panics too, with another
text (**measured** 2026-12-24, on a drive that let no write through). So our
QEMU counts what a host file has not saved yet, and saves the file itself in
rounds as the guest writes (`block/write-out.c`, on every host). A round starts
at half of a limit, and at the whole of it the guest's next write waits for the
round. One limit is of bytes, 4 to 256 MiB, and one of writes 4 MiB or more from
the one before, 16 to 16,384, as a hard disk moves its head for each. A round
that took under 0.5 s or over 1.5 s moves the limit that had it start. The
rounds change when data goes out, never what a flush promises: a round that
fails gives its error to the guest's next flush. QEMU's trace event
`write_out_round` shows each round and the limits. `cache=none` and
`cache=unsafe` have no rounds.

**Measured** on 2026-12-24, one run of each, macOS 26.7.2 in a VM inside a Linux
VM whose drive was slowed on purpose, with a kernel that lets 2 GB of writes
wait. No guest panicked or restarted:

| the load | longest flush | longest write | longest read |
|---|---|---|---|
| writes for 80 s, on a drive that drops from its full speed to 30 MB/s | 5.30 s | 1.54 s | 1.33 s |
| 4,000 files of 8 KiB, a `sync` after each 40, on a drive of 150 writes a second | 1.39 s | 0.07 s | 0.09 s |

The longest waits are of what a fast drive had let wait as it slowed down: up to
256 MiB, which take 9 s at 30 MB/s. In an earlier run of the first load a flush
waited 7.58 s and a write 8.78 s, and 128 MiB were behind again 53 s after the
drop: a round beside a flush of the guest's found its work done and passed for a
fast drive's. Such a round now raises no limit.

Without the rounds, 6 GB written on a drive of 60 MB/s, where 3.2 GB could wait,
had a flush wait 26.2 s, and reads and writes 24.9 s.

**Measured** the same day, what the rounds cost where no drive is slow: QEMU's
storage daemon with and without them in turn, on one NVMe SSD under btrfs that
saves 1,086 MiB/s, medians of six runs of about 3 s, each with the flush that
ends it counted in, and a 4 KiB read of the SSD every 10 ms beside it. The
host's kernel let only 256 MiB wait, so without the rounds not much more could.

| the load | without | with | reads beside, 99th percentile |
|---|---|---|---|
| 4 KiB writes all over, one at a time | 3,637 a second | 3,469 | 8.9, 2.7 ms |
| the same, 32 at a time | 5,124 a second | 4,987 | 8.8, 7.9 ms |
| 2 GiB in 1 MiB writes | 1,085 MiB/s | 1,116 MiB/s | 1.9, 2.4 ms |
| small writes with a flush after each 128 | 1,514 a second | 1,441 | 1.4, 1.6 ms |

The mark set before was 0.95 of the rate and 1.1 times the reads' wait. The
rates and the median reads (0.89 to 1.01 times) met it, and the 99th percentile
of the reads beside the last two loads missed it (1.26 and 1.18 times). Each
QEMU had an image of its own, and what the two images' places on the drive did
to this is **unknown**.

**Unknown**: the same on a hard disk, on a network share and on a Windows
host's drive, where the rounds have not been measured.

### Linux hosts: KVM halt polling

QEMU sets no halt polling for a VM (`KVM_CAP_HALT_POLL`), and `reims-ctl`
gives no `-overcommit cpu-pm=on`, so a halted vCPU is the host's to wake.
KVM polls it for up to the module parameter `kvm.halt_poll_ns`, which it
reads at each halt of a VM that set no limit of its own (200 µs on x86
unless the host sets another), grows each vCPU's window from 10 µs up to
that limit and shrinks it again to fit how long its halts last, and stops
polling as soon as another task wants the CPU. A vCPU halted longer than its window sleeps, and its
host CPU may go to its deepest idle state. The measurements below are why
both stay so.

**Where a cold wake's time goes** (measured 2026-11-14; x86-64 macOS 26.7.2
on reims-graphics-pci, 8 vCPUs, `Skylake-Client-noTSX-IBRS`; exclusive jobs
on reflink clones with `restrict=on`, `jobs 29907` and `29908`). A
probe in the guest sleeps 2 ms, then times a syscall, a CPUID or its wake
of a thread blocked as long, and KVM's and the scheduler's tracepoints on
the host time the same halts. Each figure is a p50.
- On a Ryzen 7 8745H (Linux 7.3.3; `acpi_idle`, whose C3
  is entered by I/O port 0x415 with a declared exit latency of 350 µs;
  kvm_amd's `avic` off), a vCPU halted for 2.8 ms reached VM entry 48 to
  52 µs after the host's `sched_waking`, from C3 in 85 and 93% of the
  wakes. A wake by IPI, half to three quarters of them, took 28 µs for the
  target CPU to leave its idle state and 18 µs more to switch the vCPU
  thread in; a vCPU thread queued on the waking CPU itself reached VM entry
  in 39 to 43 µs; and VM entry came 16 to 17 µs after the switch-in. In the
  guest the thread's wake took 25 to 29 µs, and the first CPUID 4.2 to
  4.6 µs, against 1.9 µs after 200 µs asleep and 0.24 µs on the host itself.
- On a Core i9-13900H (Linux 7.3.1; `intel_idle`, with C2
  at MWAIT 0x21 and C3 at 0x60; kvm_intel's APICv on, IPI virtualization
  off), the same halts reached VM entry 20 to 23 µs after `sched_waking`,
  30 and 48% of them from C3. In the guest the wake took 5.1 to 5.9 µs and
  the first CPUID 1.0 to 1.25 µs, as after 200 µs asleep.
- The guest's first syscall after 2 ms asleep costs no more than the host's
  own: 3.0 to 4.1 µs on the 8745H, where Linux's takes 4.2 to 4.4 µs (1.0 µs
  back to back), and 0.6 to 0.7 µs on the 13900H, where Linux's takes 1.7 µs
  (0.25 µs). macOS on a MacBook Pro's Core i7-9750H takes 3.3 µs (1.2 µs;
  job `29818`).

**A longer poll.** The jobs below set `kvm.halt_poll_ns` live inside the
job and put it back at its end. In one boot per host, at 200 µs, 1 ms, 4 ms
and 200 µs again: 30 s of the idle desktop, 40 s of Safari playing H.264
1080p60, then the probe, and the `single.sleep` and `tex1.sleep` cases of
kcall_split, which times the guest's commit of a Metal command buffer after
its thread slept (medians of 500). Then Geekbench 7.1.0's Metal timed pass,
one cold boot per value, in the order 200 µs, 4 ms, 1 ms, 200 µs. Jobs
`30079` on the 8745H's Radeon 780M and `job 29946` on the 13900H's Iris
Xe, 2026-11-14. Package W is RAPL's package energy over the window or the
pass; poll CPUs is KVM's own halt-poll time.

| host | `halt_poll_ns` | GB total s | vCPU CPUs | poll CPUs | package W |
|---|---|---|---|---|---|
| 8745H | 200 µs | 173.1 | 0.53 | 0.026 | 16.8 |
| 8745H | 4 ms | 170.1 | 1.02 | 0.562 | 21.1 |
| 8745H | 1 ms | 172.5 | 0.66 | 0.179 | 18.4 |
| 8745H | 200 µs | 174.1 | 0.52 | 0.025 | 17.1 |
| 13900H | 200 µs | 286.6 | 0.48 | 0.025 | 37.4 |
| 13900H | 4 ms | 285.7 | 0.96 | 0.533 | 38.3 |
| 13900H | 1 ms | 286.3 | 0.56 | 0.105 | 38.1 |
| 13900H | 200 µs | 286.3 | 0.47 | 0.025 | 34.7 |

| host | `halt_poll_ns` | video W | vCPU CPUs | poll CPUs | wake after 2 ms, µs | CPUID after 2 ms, µs | `single.sleep` / `tex1.sleep` commit, µs |
|---|---|---|---|---|---|---|---|
| 8745H | 200 µs | 7.74 | 0.50 | 0.055 | 29.1 | 4.18 | 19.8 / 47.6 |
| 8745H | 1 ms | 7.53 | 0.65 | 0.267 | 28.5 | 4.04 | 24.4 / 49.6 |
| 8745H | 4 ms | 24.72 | 2.95 | 2.107 | 4.9 | 1.16 | 15.5 / 34.9 |
| 8745H | 200 µs | 7.38 | 0.50 | 0.053 | 25.0 | 4.50 | 24.0 / 52.0 |
| 13900H | 200 µs | 23.4 | 0.38 | 0.057 | 5.72 | 1.25 | 13.4 / 37.6 |
| 13900H | 1 ms | 24.0 | 0.52 | 0.274 | 6.15 | 1.20 | 12.0 / 27.4 |
| 13900H | 4 ms | 41.2 | 4.27 | 2.651 | 4.46 | 1.10 | 8.0 / 18.7 |
| 13900H | 200 µs | 25.0 | 0.44 | 0.084 | 5.86 | 1.00 | 12.8 / 29.1 |

Safari presented 474 to 491 frames in each 10 s file on the 8745H at every
value, and 487 to 491 on the 13900H, but for the boot's first file. The idle
desktop drew 3.2 to 3.8 W on the 8745H at every value, but for the second
200 µs window's 9.8 W, in which the guest kept 0.64 vCPUs busy. On the 13900H it
drew 18.5 and 19.5 W at 200 µs, 22.3 W at 1 ms and 23.7 W at 4 ms, with
0.25 CPUs polling.

No value beats KVM's default on either host. At 4 ms the guest's cold wake
is gone, a slept commit is 4 to 19 µs shorter, and the 8745H's Geekbench pass
is 1.7 to 2.3% shorter (in its Background Blur, Face Tracking, Super
Resolution and Feature Matching workloads), the 13900H's no shorter. For that the
host polls half a CPU more over the pass, 4 W more on the 8745H, and 2.1 to
2.7 CPUs while Safari plays a video, 16 to 18 W more on both hosts. At
1 ms the probe's 2 ms halts outlast the window, so its wake is unchanged;
the Geekbench totals fall inside or 0.6 s beside the two 200 µs passes'
spread; and the host polls 0.2 CPUs more during the video, and draws 1.3 to
1.6 W more over the 8745H's pass.

`-overcommit cpu-pm=on` lets the guest's HLT, MWAIT and PAUSE run without
exits, so each vCPU keeps a host CPU busy while the guest idles: in boots
of jobs `29907` and `29908`, 7.98 CPUs on the 8745H, its package
at 5.97 W where the idle windows without it drew 3.2 to 4.0 W, and 8.0 CPUs
on the 13900H, at 20.1 W where they drew 16.8 to 19.5 W but for one of 23.8 W.
On the 8745H the cold costs stay: the guest's 2 ms wake took 22 µs and its
CPUID after 2 ms 4.1 µs.

### Linux hosts: short command buffers one after another

An app that commits a command buffer, waits for it and only then makes the
next leaves the GPU idle in between. On a card whose clock follows its load,
that gap costs more than its own length, because the card also runs the
buffers at a low clock.

**Measured** 2027-01-02 on a Radeon RX 7900 XTX (radv, Mesa 26.3.2) with an
x86-64 macOS 26.7.2 guest (`jobs 217417` and `217851`), at the card's own
settings and beside other jobs on the host. Each buffer is one compute
dispatch of 65,536 threads that run a fixed number of integer rounds. They
went one at a time, by `waitUntilCompleted` or from the completed handler of
the one before, or with eight committed ahead. 5000 or 8000 buffers went to a
run, each run twice, in opposite orders. The gap is the period less the GPU's
run.

| rounds | run, one at a time | gap | GPU busy | run, eight ahead |
|---|---|---|---|---|
| 1600 | 156 to 157 µs | 159 to 196 µs | 44 to 50% | 84 to 86 µs |
| 6400 | 515 to 523 µs | 204 to 242 µs | 68 to 72% | 252 to 261 µs |
| 7500 | 604 to 611 µs | 210 to 281 µs, once 381 µs | 61 to 74% | 295 to 297 µs |
| 9000 | 588 to 696 µs | 187 to 276 µs | 72 to 76% | 341 to 342 µs |
| 12000 | 688 to 863 µs | 214 to 303 µs | 74 to 76% | 423 µs |

- **The clock keeps the card about 76% busy.** At 6400 rounds and below it
  stayed at about 1225 MHz, its floor under load. With longer buffers it rose
  only as far as left the card 76% busy, to 1900 MHz at most. Eight ahead, at
  98% busy, it was near 3000 MHz.
- **So a gap costs about four times its length** (calculated from that
  share). The clock leaves its floor once the gap is shorter than 0.32 times
  the buffer's run at the floor: 50 µs at 1600 rounds, 165 µs at 6400, 225 µs
  at 9000 and 285 µs at 12000. From there to the full clock the period is
  about 4.2 times the gap. The runs at 9000 and 12000 rounds in which the
  clock was up most of the time are within 3% of it.
- **The gap is not one number.** The same run at 9000 rounds had a gap of
  276 µs and, 45 s later, of 187 µs. A change worth 20 µs shows only over
  several boots, old and new alternated.

Where the gap goes, as means at 6400 rounds waited for one at a time
(`REIMS_VGPU_LOG` with `reims_vgpu::trip=debug`, which did not slow the runs
measurably):

| part | time |
|---|---|
| the driver and the card: the GPU's end until it is seen, 20 µs; the runtime's hand-over until the GPU starts, 66 µs, of it 27 µs in `vkQueueSubmit2` | 85 µs |
| the guest and the crossings: the interrupt to the app's next buffer, 55 µs; its encoding and post, 7 µs; the post until the library takes it, 10 µs | 72 µs |
| the library: the completion's way down, 6 µs; the next buffer's way up to the runtime's commit, 30 µs, with the runtime's calls made there | 35 µs |
| metal2vulkan's runtime: its submit thread's wake, and its handlers | 10 µs |

The guest's 55 µs holds two thread wakes in a row (read): the interrupt wakes
the process's completion thread, which takes the record and then wakes the
waiting thread, or the queue's completion queue where the buffer has a
handler.

**A wait that takes its own completion** would save one of the two. The
waiting thread would sleep in the kext beside the completion thread, as
`commitAndWaitUntilSubmitted` does, and take the record itself. It isn't
built. It would reach only a buffer with no handlers and nothing to write
back, as the others go through the queue's completion queue, and it needs a
lock held while completions are delivered, so that they stay in ring order.
It would save 15 to 25 µs a buffer (a guess, **unknown** until built). At
20 µs the period would fall by 6% at 1600 rounds, by 3% at 6400, and by 8 to
10% at 9000 and 12000, where the clock would rise too (calculated).

Geekbench 7.1.2's Super Resolution, which has such gaps, would gain about 1%
of its GPU work and gaps at most (calculated). **Measured** on the same card
and guest (`job 218301`), from the library's trace and two samples of 2 s:
- of its 1.8 s in gaps under 2 ms, 1.0 s were the card waiting for a buffer
  the app had not committed yet, though not for a completion: Metal
  Performance Shaders Graph was still encoding it. Another 0.7 s were 2580
  turns from a completion to the next buffer, 259 µs each at the mean;
- it waits with `waitUntilCompleted`, but on buffers to which Metal
  Performance Shaders adds handlers. Of the completion thread's samples in
  the delivery of a completion, 10 to 25% were in one delivered where it was
  seen, the only kind this would reach.

It is worth building once an app in use is shown to wait for most of its
buffers with no handler on them, and to spend much of its time in those
turns.

### Linux hosts: beside a build

A guest's frame rate beside a build is its vCPUs' share of the CPU. `reims-ctl`
starts QEMU in a systemd user scope of its own, `reims-ctl-NAME.scope`
(`runtime::launch`), which asks CPU weight 100
(`runtime::SCOPE_CPU_WEIGHT`), the weight of the user's other units.

- **Why a scope.** Within one cgroup nice alone divides the CPU, thread by
  thread. On CachyOS ananicy-cpp runs `qemu-system-x86_64` at nice 9 (its
  `Heavy_CPU` type) and `bash` at -4 (`Doc-View`), which the compilers of a
  build typed into a terminal inherit, so each of QEMU's threads weighs 137
  against a compiler's 2501. In the cgroup of the terminal that started it, a
  macOS 26.7.2 guest beside 16 spinning processes at nice 0 did not finish a
  10 s probe within 2 minutes; in a scope of its own it ran at 39.7 frames a
  second. Two scopes weigh alike, however many threads each runs.
- **Why a weight.** While no unit of the slice asks a weight, systemd leaves
  its CPU controller off, and nice divides the CPU between scopes too. One ask
  turns it on. **Measured** on a Ryzen 7 8745H with a Radeon 780M, macOS
  26.7.2 with 8 vCPUs scrolling a page in Safari beside a cold `cargo xtask
  dist` that weighs against QEMU as a terminal's build does, 2026-12-14:

  | the scope's weight | frames a second | largest frame gap | the build |
  |---|---|---|---|
  | no build beside it | 60.1 | 24 ms | 137 to 138 s (no VM beside it) |
  | none asked | 7.2, 3.4 | 15.6 to 20.8 s | 164, 166 s |
  | 100 | 49.9, 47.5 | 633, 697 ms | 166, 167 s |
  | 300 | 57.4, 57.4 | 184, 419 ms | 164, 177 s |
  | 1000 | 60.0, 59.2, 46.0 | 64, 70 ms, 2.4 s | 171 to 208 s |

  The higher weights cost the user's build. The third run at 1000 waited on
  the disk 31% of the time, which no weight helps. The start logs the
  cgroup's `cpu.weight` in the VM's `logs/qemu.log`, or a warning where the
  user's systemd manager has no CPU controller to give it.
- **What a weight leaves.** A guest's window stops while its vCPUs stand ready
  and no processor of the host runs them. **Measured** on a hybrid processor of
  24 threads with an RTX 5080, macOS 15.8.5 with 8 vCPUs opening Google Chrome
  for the first time, 2026-12-26, over eight boots in windows of 5 s: with the
  vCPUs waiting under 15% of the time that they ran or waited, the window stood
  for 0.4 to 1.1% of it; at 45 to 60% for 21 to 28%, and above that for 40 to
  41%. Each job beside the VM had a cgroup of its own, so weights divided the
  processors and QEMU's nice 9 did not. At weight 2500, with 19 to 21 of the 24
  processors busy beside QEMU, the vCPUs of two boots still waited 46 and 53%
  of the time, though they ran on only about 2.4 processors. **Unknown**: why
  that weight does not get them a processor sooner. Two arms of a comparison
  are alike only at the same such wait: `/proc/PID/task/TID/schedstat` has each
  vCPU's time run and time waited.
- **What does not help.** The device's threads are idle in a stall. Fewer
  vCPUs: 4 for 8 still left gaps of 365 ms and cost the guest nearly half its
  throughput on an idle host. KVM's pause filter never acts in it, and is a
  module's parameter. KVM polls a halted vCPU only while no other task wants
  its CPU ("Linux hosts: KVM halt polling"). `-overcommit cpu-pm=on` keeps
  idle vCPUs on the host's CPUs. KVM's paravirtual spinlocks and TLB flushes
  need a guest kernel that uses them, and macOS's does not.
- **The wake slice.** The threads on the guest's wake path ask the kernel for
  the shortest CPU slice it grants a fair task, 100 us, so a wake preempts a
  running compiler at once, while each thread's share of the CPU stays what
  its weight gives it. In QEMU these are the KVM vCPU threads
  (`kvm_vcpu_thread_fn`) and the main loop (`qemu_main_loop`, once the
  machine is made); in the library, the device's control, ring 0, queue and
  refresh threads and those that run a command buffer's scheduled and
  completed handlers. Each ask sets `SCHED_FLAG_RESET_ON_FORK`, so a thread
  an asking thread starts begins at the kernel's slice, and one that wants
  the wake slice asks itself (`crates/reims-vgpu-vulkan/src/os/linux/hints.rs`,
  "The wake slice", with the kernel's rules and their measurements).
  `logs/qemu.log` says once for each class of the library's threads the slice
  asked and the slice it runs with, or the kernel's refusal; QEMU's log only a
  refusal there, and trace each ask (`qemu_thread_wake_slice`). After a
  refusal a thread runs as it would have.

On a Mac host QEMU starts each HVF vCPU at the user-initiated QoS, above a
build's: an arm64 guest beside 64 spinning processes ran a probe at 59.9
frames a second with it, and at 22.5 at the default QoS. The library's walk
threads and its threads on the guest's wake path ("The wake slice", above, names
them) ask for the same class (`crates/reims-vgpu-vulkan/src/os/macos/hints.rs`).
So does QEMU's main loop (`qemu_main_loop`), which delivers each of the device's
interrupts under HVF, unless macOS runs its thread higher already.

QEMU's event loops wait with `poll()` on a Mac (`qemu_poll_ns`,
util/qemu-timer.c). GLib's `g_poll()` is `select()` there, whose waits macOS
may end late, to save power. **Measured**: in a background program on an M3
Max a 10 ms wait takes 109 ms with `select()` and 11 ms with `poll()`, at the
median, and 12.5 and 11.0 ms in a normal one. On GitHub's hosted Mac QEMU's
audio timer, due every 10 ms, ran up to 90 ms apart with `select()`, and its
sound broke, at worst about twice a second.

## Windows hosts

`scripts/install.ps1` installs reims-ctl on a Windows host as
[install-from-source.md](install-from-source.md) says ("Windows hosts: installing", below). The Windows host this chapter names is a
Mac mini 2018 (Windows 11 26H2, i7-8700B, 64 GiB, Intel UHD 630). QEMU builds
there in MSYS2's CLANG64 environment (clang and lld; QEMU builds on Windows
only with MinGW, `vendor/qemu/docs/about/build-platforms.rst`), and runs x86-64
guests under WHPX, the Windows Hypervisor Platform (`-accel whpx`):

```sh
../configure --target-list=x86_64-softmmu --enable-whpx --enable-sdl \
  --enable-gtk --enable-slirp --disable-rust --disable-docs --disable-werror
```

Without a `reims-vgpu.pc` on its `PKG_CONFIG_PATH`, configure finds no library
and leaves `reims-graphics-pci` out.

The library builds there too: `cargo xtask dist`, run in CLANG64 with
Rust's `x86_64-pc-windows-gnullvm` target, writes the dist tree
([architecture.md](architecture.md) 11.3), and configure takes it as on
Linux, with `PKG_CONFIG_PATH=<target>/dist-vulkan/lib/pkgconfig` and
`--enable-reims-vgpu`. meson's static lookup links `libreims_vgpu.a` by its
path, and the binary imports no DLL of the library.

- **CPUID leaf 4.** WHPX takes from QEMU's CPU model only the CPUID leaves
  in its exit list, and Hyper-V answers the rest. Before `cc128f0e` the list
  had no leaf 4, so the guest saw no cache levels: macOS counted 0 CPUs
  sharing the last-level cache and panicked 1.3 s into boot
  (`osfmk/i386/cpu_threads.c:198`, zero divisor), under `-cpu host` and
  `kernel-irqchip=off` alike.
- **The host's CPUID.** WHPX offers the guest no invariant TSC (CPUID
  80000007h EDX bit 8) and no ARAT (06h EAX bit 2) on the Windows host, so `check`
  warns about both. macOS boots without them: its kernel takes the TSC
  deadline timer, at 3.19 GHz.
- **No `dump-guest-core=off`.** QEMU refuses it on Windows ("Dumping guest
  memory cannot be disabled on this host") and exits, so a Windows host's
  `-machine` leaves it out.
- **Nested virtualization.** `reims-ctl` runs an x86-64 VM on
  `-accel whpx,nested-virt=off` where the QEMU it runs lists `nested-virt`
  in `-object whpx-accel,help`, and on `-accel whpx` where it does not, as a
  QEMU ends at its start on an accelerator property it does not know.
  Without the switch, QEMU gives the partition nested virtualization
  wherever the host's processor features offer it (`NestedVirtSupport`,
  which the Windows host's i7-8700B (Mac mini 2018, Windows 11 build 26300)
  reports). The guest has no VMX either way: WHPX answers CPUID leaf 1 from
  QEMU's CPU model, whose bit is clear in `reims-ctl`'s
  `Skylake-Client-noTSX-IBRS`, and `reims-ctl` adds `vmx=on` only on a Linux
  host whose KVM offers it.
  Six cold boots on that host showed no gain past their spread (**measured**
  2026-12-07).
- **`ssd` stays at its default.** `ssd=off` would give the partition no
  separate security domain and the guest none of the processor features
  IBRS, STIBP, IBPB, SSBD, IBRS_ALL and PSFD (`target/i386/whpx/whpx-all.c`).
- **The pages a display's guest writes.** In a region a display logs
  (`DIRTY_MEMORY_VGA`, the log the scanout's watch reads) Hyper-V tracks the
  guest's writes (`WHvMapGpaRangeFlagTrackDirtyPages`,
  `WHvQueryGpaRangeDirtyBitmap`; Windows 10 version 1809 and later). The
  log's start and stop map the region again in place, with no vCPU inside
  `WHvRunVirtualProcessor` meanwhile, and each sync marks the pages the query
  answers. No other memory is tracked. Where the host lacks the tracking or
  refuses it, a sync marks every page written, as upstream's does, with one
  warning. A query runs on the main loop under the BQL, so where two within
  10 s take 8 ms or more each, the VM asks no more and marks every page
  written, with one warning (`whpx_dirty_query_too_slow`).
  Measured on Windows 11 with an Intel UHD 630: a query over a screen of 3 MiB
  took 0.03 ms on average and 0.1 ms at the longest of 64,008, and a map again
  in place 0.45 ms and 1.7 ms. Over a macOS boot, with a scanout of 18 MiB, the
  window drew it again at 9.4 to 9.5% of the refreshes that asked (three
  boots), where it did at 98.6 and 99.8% with the tracking off (two), and the
  GPU's busiest engine was at 3.4 to 3.7% on average, where it was at 30%;
  QEMU's CPU time did not differ. No run has met a Hyper-V that refuses the
  tracking.
- **An AMD host.** Hyper-V on a Ryzen 5 5600G (Windows 11 Pro 26200, an
  RTX 3060 beside its Radeon iGPU) answers with #GP what an Intel guest
  does there that AMD's CPU does not, and macOS stopped at the Apple logo
  with no progress bar (**measured** 2026-11-16, Tahoe's recovery, Darwin
  25.6.0, on reims-ctl's Skylake-Client-noTSX-IBRS):
  - the TSC deadline timer: the reset of each vCPU logs
    `WHPX: Failed to set register 00002095, hr=c0350005`
    (`WHvX64RegisterTscDeadline`, which only the reset sets), while
    Hyper-V's CPUID offers the timer, and the guest's kernel, which takes
    the timer where CPUID offers it, waits for interrupts that never come.
    With `-tsc-deadline` in `vm.toml`'s `cpu_flags` the kernel took the
    local APIC's timer. From `c3704402` WHPX asks Hyper-V for the register
    at its init (of the vCPU of a partition of its own, with the guest's
    partition's processor) and, where it is refused,
    offers no TSC deadline timer, so the CPU model's `tsc-deadline` is
    dropped with `check`'s warning
    (`host doesn't support requested feature: CPUID[eax=01h].ECX.tsc-deadline
    [bit 24]`) and no flag is needed (read from code; no AMD host has run
    it). The Mac mini 2018's Hyper-V takes the register, and its guests keep
    the timer (**measured** 2026-11-16: a macOS 26.7.2 boot on `c3704402`
    lists `TSCTMR` in `machdep.cpu.features`, and QEMU logs no refusal).
  - the kernel's `wrmsr` of a 64-bit address to IA32_SYSENTER_EIP (0x176:
    AMD's SYSENTER MSRs hold 32 bits), then its `rdmsr` of IA32_MISC_ENABLE
    (0x1a0, in `commpage_post_ucode_update`): "Kernel trap ... type =
    13=general protection" each time, before the console was up, read from
    the stack over QMP with `debug=0x100` in the boot-args. From `40257041`
    WHPX intercepts such a #GP by default on a host that is not Intel's
    (`intercept-msr-gp`): Hyper-V gets the SYSENTER MSRs' low 32 bits, and
    QEMU answers MISC_ENABLE. The guest then reached
    Recovery, installed 26 and
    reached Setup Assistant. A further MSR Hyper-V refuses shows as
    `WHPX: unknown msr 0x...` in the QEMU log.

### Windows hosts: installing

A Windows user runs `scripts/install.ps1` in PowerShell, from GitHub
(`irm .../install.ps1 | iex`) or from a clone. It installs MSYS2 and Git
for Windows with winget where they are missing, turns the Windows
Hypervisor Platform on from an elevated PowerShell where it is off (Windows
then needs a restart), clones the repository into `%USERPROFILE%\reims-vgpu`
where it runs from no checkout, brings MSYS2's packages up to date
(`pacman -Syuu`, twice), and runs `scripts/install-ctl.sh --yes` in MSYS2's
CLANG64 shell. Run from no checkout again, it finds that clone, and where
the clone has the channel's branch checked out with no changes of its own
(the build's `Cargo.lock` aside, and vendor/qemu's commit) and the remote
branch has its commit, it says the commit it moves from and the one it
moves to and runs install-ctl.sh with `--update` too, the pull
`reims-ctl update` runs, which also fetches vendor/qemu at the new commit's.
Anywhere else (another branch, changes, no remote branch, a fetch that
fails, commits the remote lacks) it says why in one line and builds the
clone as it is (`Test-CloneUpdate`). Run from a checkout, it builds that
checkout as it is. install-ctl.sh installs its MSYS2 packages with pacman, in up to three
tries 5 seconds apart (a download from MSYS2's mirrors can stall, which
fails pacman's whole transaction), and, where
there is no rustup, rustup with the `x86_64-pc-windows-gnullvm` host, whose
builds link with CLANG64's clang and lld; it builds the library's dist tree
and QEMU, `qemu-system-x86_64` for x86-64 VMs and `qemu-system-aarch64` for
arm64 VMs under TCG (WHPX, GTK, slirp, gnutls, libusb and usbredir, no guest
agent), copies the CLANG64 DLLs QEMU and qemu-img load beside them, and
installs reims-ctl and reims-util into
`%USERPROFILE%\.cargo\bin`. `install.toml` records the
MSYS2 bash the install ran in, and `reims-ctl update` runs the script there,
with `MSYSTEM=CLANG64`. Whatever rustup's default host, the script builds
with `rust-toolchain.toml`'s channel for the `x86_64-pc-windows-gnullvm` host
(`RUSTUP_TOOLCHAIN`), which it installs with `rustup toolchain install`
where it is missing, leaving the user's default as it was: with Windows'
usual default host, `x86_64-pc-windows-msvc`, xtask, the build scripts,
reims-ctl and reims-util would build for MSVC, which links only with Visual
Studio's `link.exe`. QEMU's `usb-redir` device connects a guest USB port
to a chardev speaking the usbredir protocol. It is in the Windows build so
that a program on the host speaking that protocol can give a VM a USB
device. No VM reims-ctl starts has a `usb-redir` device: its own USB
passthrough is for x86-64 VMs there and uses `usb-host` ("x86-64 macOS guests:
USB passthrough on Windows hosts"). The build gets the parser from MSYS2's
`mingw-w64-clang-x86_64-usbredir` package, and the install stops where the
QEMU it staged lists no `usb-redir` device.

With `REIMS_INSTALL_SKIP_HOST_CHECKS=1` in its environment, install.ps1
skips the hypervisor platform's step, its check and its turning on, and
install-ctl.sh, which gets the variable in CLANG64's login shell, skips its
own check of the platform; every other step runs as without it. On Linux the
same variable skips install-ctl.sh's checks of the host for VMs (KVM,
`/dev/udmabuf`, `vm.max_map_count`, `min_ttl_ms`, the USB udev rule and the
kvm group), and on a Mac it skips nothing (each script's header).

**Measured** on the Windows host (2026-11-16): a first install into a scratch
MSYS2 and user profile took 19 min, of which the library's release build took 6
min, install.ps1 again 62 s, and `reims-ctl update` with nothing to update 52 s;
`doctor` then passed every line. With rustup's usual default host,
`x86_64-pc-windows-msvc`, the install took 943 s, and `rustup default`, the
user's PATH and rustup's uninstall entry were as before.

install.ps1's winget and hypervisor-platform steps ran only as dry runs
(`-DryRun`, with `REIMS_INSTALL_PRETEND_MISSING` naming each step's check as
failed): no clean PC has run them.

### Windows hosts: timing with the display on

Time anything on a Windows host's GPU with the host's display on for the
whole run, and log its state. With the display off, a GPU that gets little
work starts some of it up to half a second late; a person at the screen does
not meet that wait.

**Measured** on the Windows host (2026-12-22, Intel UHD 630, driver
31.0.101.2140, Balanced power plan) by a program with no window and no VM
running, which submits one timestamp at a time and reads how long after the
call the GPU ran it: 48 submissions after pauses of 100 ms to a second, and
90 in short bursts. Waits of 100 ms and more:

| display | API | after pauses | in bursts | longest |
|---|---|---|---|---|
| off | Vulkan | 75 of 192 | 22 of 180 | 511 ms |
| off | Direct3D 12 | 40 of 96 | 21 of 180 | 509 ms |
| on | Vulkan | 0 of 96 | 0 of 180 | 0.5 ms |
| on | Direct3D 12 | 0 of 96 | 0 of 180 | 0.5 ms |

- The waits went with the display's state inside one job of four minutes:
  off, on, off. While it was on, the program also held the request that
  keeps it on, so the two are not told apart.
- Work that keeps coming hardly waits: with the display off, 1 of 600
  submissions 33 ms apart did, and none of 4,500 copies at 300 a second.
- Read the display's state, do not assume it: the power plan there turns it
  off after 5 minutes without input, yet it stayed on for two and a half
  hours after a restart. A VM's window keeps it on only while the guest plays
  a video the host decodes (reims-vgpu-window's `awake`, read from code).
- `SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED)` keeps a lit
  display on, but did not light one that was off: an input did.
  `PowerSettingRegisterNotification` with `GUID_CONSOLE_DISPLAY_STATE` tells
  its state and each change.

### Windows hosts: drawing during a long compute command buffer

**Measured by the change's author**, and not repeated here, on an RTX 3070
(621.01), WHPX, x86-64 macOS 26.7.3, 24 GiB, display on. Two boots each of `2924cecdc` and `78b2de8e9` with the
same guest driver. The columns give the old and new results in that order.
The second pair ran the jobs in reverse order.
Time from a render's due time to its completion in the guest, including
late starts. The first render was due 1 ms after the compute queue's
commit began, then one every 1/120 s per queue. None were dropped.

| work in the guest | renders per build | p95, ms | over 1/30 s |
|---|---:|---:|---:|
| Changing filter sizes, one queue drawing | 1,536 | 41.76 → 4.99 | 166 → 15 |
| 257 dispatches, 1, 2, 4 or 8 queues drawing | 2,400 | 39.08 → 6.04 | 231 → 0 |

The filters used a compute encoder per pass and cleared 16 targets in
the same process or another. In the second test each encoder updated
4,718,592 words in alternate Private buffers, 128 threads per group,
`y[i] = x[i] * 1664525u + 1013904223u`. Each drawing queue copied a
texture with a full-screen triangle to ten 384 × 216 Private targets.
The guest checked both the buffers and the pixels after timing.

All 15 renders over 1/30 s came in the first same-process filter burst. Its
compute buffer took 231 ms to complete, up from 112 ms. On that boot
the same-process p95 rose from 47.92 to 53.73 ms. The 257-dispatch
buffers together took 13% longer in the first pair and 11% less in
the second. These are offscreen renders. A window's input and scanout
have their own waits. Both figures are of parts sized for 750 µs of GPU
time. They are sized for 3 ms now, which costs a long compute buffer less
and lets another queue wait some ms longer: `decode/split.rs`'s
`DISPATCH_SLICE` has what each size does.

### Windows hosts: the guest's disk

On a Windows host every drive takes QEMU's thread pool (`aio=threads`, the
`file` driver's default) with the host's cache kept, as on Linux and macOS:
no drive names an AIO. The fork's pool runs each request as one blocking
`ReadFile` or `WriteFile` on a thread of the pool, a request of many
segments (an NVMe transfer's 4 KiB pages) gathered into one call through a
buffer of the thread's own (`block/file-win32.c`), and retries a call
Windows refuses for want of a resource for up to 10 s.

QEMU's native AIO (`aio=native`, `block/win32-aio.c`, overlapped requests
completed through an I/O completion port on the event loop) was measured
against that pool with the guest's disk on NVMe: an x86-64 macOS 26 guest on
a Windows 11 26H2 host (Intel UHD 630), two rounds of each, arms alternated.

| measure | thread pool | native AIO |
|---|---|---|
| sequential write, MB/s | 535.5 | 547.8 (+2.3%) |
| sequential read, MB/s | 2848.2 | 1443.6 (-49.3%) |
| random 4 KiB read, queue depth 1, IOPS | 4032 | 3996 (-0.9%) |
| random 4 KiB read, queue depth 32, IOPS | 6913.5 | 6028 (-12.8%) |
| random 4 KiB write, queue depth 1, IOPS | 4994 | 4259 (-14.7%) |
| random 4 KiB write, queue depth 32, IOPS | 4325.5 | 4465 (+3.2%) |

App launches were within each other's spread (5.83 s against 6.05 s). The
fork has the pool alone: a drive that names `aio=native` on Windows is
refused, with a message that names `aio=threads`. An
earlier measurement on SATA, against QEMU's synchronous pool before the
fork's, had native AIO ahead; against the fork's pool on SATA it is not
measured.

On NVMe and on virtio, QEMU frees the space of the clusters the guest TRIMs
in the image's file while the VM runs, as on a Linux host ("x86-64 macOS
guests: the disk on NVMe"), where the file is on NTFS or ReFS. The fork's
`block/file-win32.c` frees a discarded range of the image's file, and one of
a write of zeros that may unmap: `FSCTL_SET_ZERO_DATA`, which gives back each
whole unit of the file system in the range (64 KiB on NTFS with clusters of
4 KiB, a qcow2 cluster's size) and writes zeros to the rest, on a file
marked sparse. An image QEMU makes is sparse from the start; one that isn't,
as a copy need not be, is marked at its first discard. Upstream's has no
discard. On a file system with no sparse files (exFAT) the file keeps the
space, and a write of zeros is written, as before. A copy that is not
sparse, as another program's need not be, holds the ranges QEMU had freed
as zeros on the drive again, and QEMU passes on no discard of a cluster the
image has as zeros already: at the first start with such a file, before
QEMU opens it, reims-ctl marks it sparse and frees those ranges in it
(`crates/reims-ctl/src/compact/holes.rs`), unless the disk has snapshots.

**Measured** on 2026-12-24, a macOS 26.7.2 guest on an i7-8700B, its disk's
file on NTFS on a network drive (iSCSI), the guest writing 8 GiB of random
bytes and deleting them 1.5 minutes later:

| moment | bytes on disk, MiB |
|---|---|
| the guest at its desktop | 54,582 |
| 8 GiB written | 54,800 |
| 65 s after the delete | 46,634 |
| 30 s later | 46,637 |
| after a restart of the guest | 46,329 |
| after its shutdown | 46,332 |

A child of the same test timed one 4 KiB write made durable every 20 ms: at
most 2.5 s, p99 830 ms, in the minute after the delete, against at most 9.8 s,
p99 750 ms, in the 45 s before it with nothing written or deleted. Uncached
4 KiB reads took at most 1.7 ms in both. The file had held at least 7.8 GiB of
space the guest had freed before QEMU passed its TRIMs on, since the 8 GiB
written lengthened it by 0.2 GiB; neither the first start nor the restart gave
that back, as OpenCore kept macOS from it then ("The free space at a start",
below).

**Measured** the same day on the same host, on NVMe, with a reims-ctl that lets
macOS TRIM its free space at a start: an overlay that held 4,726 MiB, most of
it of files the guest had deleted while its TRIMs were dropped, held 1,198 MiB
25 s after QEMU's start, 941 MiB 45 s after the Dock had shown, and 948 after
the guest's shutdown.

### Windows hosts: guest RAM in a section

QEMU's anonymous RAM on Windows comes from VirtualAlloc, private to the
process: no second mapping can share its pages, as `mach_vm_remap` shares a
Mac's, so the library could not view a guest buffer's pages in place over it.
Shared RAM (`memory-backend-ram,share=on`, as every RAM_SHARED block) is a view
of a section the paging file backs (`CreateFileMapping` with SEC_COMMIT, then
`MapViewOfFile`), committed whole as VirtualAlloc's memory is. The RAMBlock
keeps the section's handle (`qemu_ram_get_section`), which `reims-graphics-pci`
hands the library with each range's offset in the section, and the library maps
views of the section's pages (`MapViewOfFile3`) that share the pages WHPX maps
into the guest. The guest's RAM is one block, so this makes one section of it:

```sh
-machine q35,memory-backend=ram -object memory-backend-ram,id=ram,size=4096M,share=on
```

It costs nothing: **measured** on the Windows host (2026-11-15), Sequoia's
Recovery came up in the same time, 2:09 to 2:24, with `share=on` and without,
and idled at 0.45 and 0.48 CPUs with the same working set.

### Windows hosts: first touch and the working set

What a guest page costs the vCPU that touches it, **measured** on a Windows host
under WHPX (a UHD 630, macOS 26.7.2 with 8 vCPUs and 16 GiB, 2026-11-18), on an
idle host:

| what the guest touched | a 4 KiB page |
|---|---|
| fresh guest RAM, or the device's region for the first time | 20 to 21 us, 5.1 to 5.5 ms a MiB |
| guest RAM the host has backed | 1.5 us, 0.4 ms a MiB |
| a page in the working set | under 0.2 us |
| a page Windows took out of the working set, touched again | 19 to 32 us |

- **Where it is spent.** At the desktop the guest has touched about 40 MiB of
  the 1 GiB region, all of it before the desktop shows. A walk of app launches
  touched up to 198 MiB of fresh RAM between two presents, about 1.1 s of fault
  time spread over the vCPUs.
- **Memory priority.** A process starts at its creator's memory priority: a
  user's shell runs at 5, potluck's Windows jobs at 4. At 4 Windows took
  703,604 pages of the guest's RAM out of QEMU's working set in a 300 s walk,
  with 36 GB free, and a working-set minimum did not stop it; at 5 QEMU lost
  none. So a Windows job that boots a guest or times anything sets its shell to
  memory priority 5 first (`SetProcessInformation` with
  `ProcessMemoryPriority`), as what it starts takes its priority.
- **Taken ahead of the guest.** The device's pre-fault thread
  (`rgfx-prefault`) has Hyper-V back the guest's RAM from the machine's start
  on, beside the vCPUs, in 2 MiB slices and behind the pool's pieces. A first
  touch then costs 0.009 us in place of 11 us (measured, medians of three),
  for 167 ms a GiB on an idle host. macOS 26.7.2 with 8 GiB came from QEMU's
  first line to our kext in 15.2 and 15.5 s with it and in 20.9 and 19.2 s
  without, and to its first frame in 19.1 and 20.0 s against 25.4 and 23.3 s
  (measured 2026-12-24, two boots each). QEMU holds more RAM earlier for it,
  and as much soon after: its working set was 8.8 and 8.9 GiB as the Dock
  showed, against 7.0 and 7.6 GiB without, and 30 s later 9.4 GiB against 9.3
  and 9.5 GiB.
- **All of a larger guest's too.** macOS starts with its RAM's top and goes on
  to pages it has not used yet. With 8 of its 16 GiB taken ahead, a macOS
  26.7.2 guest had touched 2.5 GiB of the rest as it took its first
  connection, 5.1 as its Dock started, 7.3 GiB 30 s later and 7.7 with
  Safari's first start, and no more after it (measured 2026-12-28, one boot,
  by which of the RAM's pages were in QEMU's working set). It had 9 GiB free
  by its own count. So no size of RAM is left to the guest's touch.
- **What it leaves.** Nothing below 1 MiB is taken, and nothing once less than
  a quarter of the host's memory is available. The firmware's
  writes of the chipset's memory attributes have QEMU unmap the low RAM and
  map it again, which drops what was backed, so a range that is mapped again
  is taken anew. The `reims_graphics_prefault_ram` trace says how much was
  taken and why it stopped.
- **No `prealloc`.** reims-ctl asks none of the RAM backend on Windows: it
  would hold the start up, and leave the hypervisor's own fault on each page
  to the guest.
- **No jemalloc.** With the library's memory from jemalloc in place of
  Windows' heap, a walk of app launches paused and drew as before (one boot).

### Windows hosts: the Shared pool

An x86-64 guest on a Windows host takes its buffers' slabs from the device's
Shared pool, as on Linux and macOS
([graphics-kext/design.md](graphics-kext/design.md), "The Shared pool").

All three kinds of memory are 4 KiB pages that WHPX maps Read, Write and
Execute: the guest's RAM is QEMU's view of a section, the region the library's
private memory, committed as it is made, and a pool piece the library's memory,
committed and touched whole before the piece goes out.

**Measured** on a Windows host (a UHD 630, macOS 26.7.2 with 8 vCPUs and
16 GiB, 2026-11-19), the pool costs nothing that shows: with it and without,
the desktop, the Apps view and a WebGL page in Safari presented within 3.4% as
many frames a second, with each p95 within 1.1%. One thread's stores into a
pool block ran 14% under a region block's, and every other rate differed by
less than its spread from boot to boot.

The guest's first take waits about 50 ms, nearly all of it making the first
piece, as the pool starts with none. Later takes find room: 0.7 to 0.8 ms at
the median and 5.9 ms at most.

### Windows hosts: a guest's CPU time

A guest's CPU work costs about what it does on a Linux host, but for the
processors' own speed. **Measured** on the WebGL Aquarium at 30,000 fish in
Safari (macOS 26.7.2, 8 vCPUs and 8 GiB), on a Windows host under WHPX (an
i7-8700B with its UHD 630, one boot, 2026-12-24) and a Linux host under KVM (an
i9-13900H with its Iris Xe, four boots, 2026-12-22), in milliseconds a frame:

| | Windows | Linux |
|---|---|---|
| QEMU's CPU time in all | 105 and 122 | 92 to 112 |
| its vCPUs | 87 and 100 | 77 to 95 |
| the threads that decode the guest's Metal calls | 15 to 17 | 12 |
| metal2vulkan's submit and completion threads | 1.4 | 1.8 |
| the page's own script, by the guest's clock | 34.6 | 29.8 |

- **The script is the CPU's speed.** It took 1.16 times as long on the older
  processor, and the vCPUs 1.08 to 1.13 times, so the exits leave no excess
  that shows.
- **The exits are few.** The Linux host took 14,190 a second, 35.6 ms of each
  second without the halts, 2% of the vCPUs' time. The Windows host's were not
  counted: its hypervisor's own time, which the VM's exits are part of, was 1.1
  to 1.4% of the CPUs' with the VM, and 1.3 to 1.5% with Edge on the same page
  and no VM.
- **The idle desktop** took 254 ms of CPU a second on Windows and 296 to 476 on
  Linux, and raised the Windows host's package power from 8.2 to 8.6 W.

### Windows hosts: sound

Of the audio backends QEMU has on Windows (none, dbus, dsound, wav, as
`reims-ctl doctor` lists them), `dsound` plays on the host's own devices, and
is reims-ctl's default there. How it plays a guest's sound is told with the
other backends' ("x86-64 macOS guests: audio", below).

QEMU starts on `dsound` whatever devices Windows has (read from code:
`audio/dsoundaudio.c`, `audio/dsound_template.h`). Each voice opens its
direction's default device as it starts, and the voices of a direction share
it.
- A voice whose device can't be opened, or whose buffer or device is lost,
  logs one line, "dsound: playback buffer unavailable (HRESULT ...)" or
  "dsound: capture buffer unavailable (HRESULT ...)", and tries again at
  most once a second (`DSOUND_RETRY_NS`). When it works again it logs
  "dsound: playback buffer recovered" (or "capture buffer recovered"). A try
  with no device takes 0.16 ms for playback and 0.1 ms for a recording
  (**measured**, `jobs 93512` and `93518`).
- While it has no device, an output voice drops the guest's audio at the
  voice's rate, so the guest's stream keeps its pace; an input voice gives
  the guest no audio at all, not silence.

An input that gives nothing is no use to a guest, so reims-ctl counts
Windows' devices at each start (`os::sound_devices`) and routes by them
(`qemu::input_apart`): with no recording device the VM's input device gets
an audiodev of its own, `none`, and records silence for as long as the VM
runs. With no output device the VM starts on `dsound` all the same, silent
until Windows has one. The start says so, and `doctor` says which devices
there are.

**Measured** on a Windows host (2026-12-08, job `93518`, a 26.7.2
x86-64 guest playing a tone): with the default output moved to another and
back, or the one it played on disabled for 10 s, Windows moved QEMU's sound
itself and QEMU logged nothing. With every output disabled for 6 s QEMU
logged the loss once, the guest's 70 s tone took 70.8 s, and the tone was
back less than 0.5 s after the outputs were.

QEMU writes the sound from its main loop, every 10 ms, and on Windows that
loop runs one step above the normal priority (`qemu_main_loop`,
system/runstate.c). **Measured** (`job 134250`, a program that only waits, on a
host of 12 processors): beside 24 threads that work in bursts of 20 to 200 ms,
waits of 10 ms ended after 50.2 ms at the latest at the normal priority, and
after 11.5 ms one step up, as on the host at rest. Beside 6 such threads the
two were alike. The multimedia class scheduler's "Pro Audio" did no better, and
it lowers a thread that works past its share, so QEMU does not ask for it.

## x86-64 macOS guests

What `reims-ctl`'s q35 command gives an x86-64 macOS guest, and why
(`crates/reims-ctl/src/qemu.rs`).

### x86-64 macOS guests: user networking and the ports forwarded into it

An x86-64 guest's network card is one `virtio-net-pci` at slot 3 on QEMU
user networking, IPv6 off (`netdev` in `qemu.rs`). With networking off the
machine gets no card at all (`-nic none`): without it QEMU would give q35
its default user-networking e1000e at slot 1, where the root port sits.

Host ports reach the guest through that one netdev, as `hostfwd`s: the SSH
port's, on 127.0.0.1 alone (`--ssh-port`, 0 for none), and the forwards a VM
was given (`--forward`, repeatable in `create` and `set`; `set --forward
none` clears them):

```sh
--forward tcp:0.0.0.0:1445-:445    # a guest service, from the host's network
--forward udp:127.0.0.1:5353-:5353 # this host only
```

A forward binds 127.0.0.1 or every interface (0.0.0.0), never one picked
interface address, which goes stale when the host's network changes; it
speaks tcp or udp. Forwards are saved with the VM (`[[network.forwards]]`
rows in its `vm.toml`) and refused where QEMU could not take them: a port
of 0, and one host port under one protocol forwarded twice, the SSH port's
included. Held while networking is off, they are not made, and are made
again when it is on. An arm64 VM's netdev is this one, forwards included
("arm64 guests", below). `show` and the VM's pane in the TUI name them
after the SSH port (both print `describe` in `cli.rs`); the TUI's edit
form has them in a row of their own, "Other ports", spelled as `--forward`
spells them with a comma between two, and refuses what `set` refuses. A
save of either on a running VM is for its next start, as every setting's is
(`saved (at its next start)`): the running QEMU keeps the forwards it
started with.

QEMU ends a start whose host port it cannot bind, naming the rule alone
(`Could not set up host forwarding rule 'tcp:0.0.0.0:445-:445'`). The
start's message then names the port, the forward or SSH port that takes
it, and why, from one bind of that port made once QEMU has ended: another
program or VM holds it, or, on Linux, the port is below
`net.ipv4.ip_unprivileged_port_start` and takes a right the user lacks
(`forward_note` in `runtime.rs`). On Windows a forward on every interface
is not bound for this, as a listen of reims-ctl's own there can raise the
firewall's prompt for it.

On Windows the firewall holds a forward on every interface from QEMU's
first start (measured on Windows 11 with the firewall on, on a Private
network): as QEMU listens on 0.0.0.0, Windows Defender Firewall shows its
"Windows Security" dialog for that QEMU and adds two inbound Block rules
for its program path, `TCP Query User{...}` and `UDP Query User{...}` on
the network's profile, before any answer. While they stand, the forward
answers on the host itself, and a connection from another host times out.
Forwards on 127.0.0.1 alone raise no dialog and add no rule.

libslirp, the host's own library on every host, answers the guest's DNS
server, 10.0.2.3, from the first IPv4 `nameserver` of the host's
`/etc/resolv.conf`, and passes on what that server says, SERVFAIL included.
Where the host's `connect()` finds no route, it sends ICMP's network or host
unreachable. macOS takes both for final, so QEMU holds them back while they
have only just begun, in the callback that takes libslirp's frames
(`net/slirp-hold.h` in `vendor/qemu`, whose header has the rule).

**Measured** on 2026-12-24 with macOS 26's online installer from Recovery,
the host's name server and its connections made to fail on purpose. Without
the hold:

| what failed | what the installer did |
|---|---|
| SERVFAIL as it opens | "The recovery server could not be contacted.", NSURLErrorDomain -1003 |
| SERVFAIL at Continue | "Failed to download required installer asset. (com_apple_MobileAsset_MacSoftwareUpdate.plist)" |
| one SERVFAIL in the download | 11 retries within a second, then the download again from zero |
| no route for 3 s in the download | went on |
| no route for 12 s in the download | -1004, then the download again from zero |
| the first 3 or 4 queries of each name unanswered | went on, at every step |
| no query answered for 75 s in the download | went on, no slower |
| one connection reset, or stalled | that piece again, after 35 s for the stall |

With the hold, in one install:

| what failed | what the installer did |
|---|---|
| SERVFAIL to everything for the first 16 s as it opens | opened 15 s after that ended, when macOS asked again |
| SERVFAIL to everything for the first 10 s after Continue | went on 6 s after it |
| SERVFAIL to the download's name for 13 s | went on |
| no route for 12 s in the download | went on once it was back, from where it was |
| no route for 60 s in the download | the same |
| SERVFAIL to everything for 60 s in the download | -1003 and "PKDownloadError error 8" 32 s in, as the hold was over |

The download is one package of 18.39 GB in pieces of about 10 MB, 1,765
connections, and its server's name lives for 20 s, so it is looked up some
three times a minute throughout.

### x86-64 macOS guests: Bridge

With Bridge (`--network bridged`) the card, on either machine, is on a bridge of the Linux host's:

```sh
-netdev bridge,id=net0,br=reimsbr0,helper=/usr/local/lib/reims-ctl/libexec/qemu-bridge-helper
```

The helper is QEMU's `qemu-bridge-helper`, which opens a tap device, puts it on the bridge and hands
it to QEMU. `reims-ctl bridge install` (`crates/reims-ctl/src/bridge.rs`) puts root's copy of it there
with CAP_NET_ADMIN on the file, for the user's group to run, and its list of one bridge in
`etc/qemu/bridge.conf` beside it, where the helper looks. Where the host has no bridge on its wired
card, `bridge/make.sh` makes `reimsbr0` in NetworkManager with the card's own hardware address and the
settings of its connection, so the host keeps its address.

The change runs under NetworkManager's checkpoint (`nmcli device checkpoint`), which takes it back
unless the user says Yes in time. nmcli asks that even where the command it ran has failed, so the
script ends nmcli then, and undoes the change itself.

Why no other way:
- macvtap needs no bridge. It needs root at each start, and the host and the guest can't reach each
  other through it.
- A joined Wi-Fi card can't be on a bridge (`IFF_DONT_BRIDGE`, `net/wireless/core.c`), and an access
  point drops frames from any address but the one that joined.
- On a Mac, `vmnet-bridged` is in our QEMU and needs root or the entitlement
  `com.apple.vm.networking`, which Apple grants to developers of virtualization software. The network
  calls macOS 26 added take shared or host-only mode alone (`vmnet.h`).
- On Windows QEMU's one backend for it is `tap`, which needs OpenVPN's driver.

A suspended VM comes back on the same command, so on the same bridge, with a new tap device. The guest
knows nothing of the time between, in which the host may have changed networks, so reims-ctl takes the
link of each of its cards down for a second (QMP `set_link`), bridged or not. macOS gives its address up
0.1 s after a link went and asks for one again (**read**, `bootp`'s `ipconfigd.c` of macOS 11 to 26). A
VM that isn't bridged has lost its connections by then: libslirp saves none of them
(`slirp_state_save`), and a program that only waits would not hear of it (**read**). The forwards of
its ports are the new QEMU's own.

Measured on 2026-12-29 with macOS 15.8.5:
- In a Linux VM that stood for the host, NetworkManager 1.58.1, with a made-up iPhone on its network:
  `bridge install` moved the host to the bridge at the same address in 2 to 3 s, with a DHCP address and
  with a static one, and one ping of ten a second was lost. Unanswered, after `no`, with the terminal
  gone, or where the bridge got no address, the host was back as before, within the checkpoint's time.
  The guest had an address of its own, found the iPhone's `_apple-mobdev2._tcp` and a service of the
  host's by mDNS, and the host found its `_ssh._tcp` and reached `Mac.local`.
- With `br_netfilter` loaded and iptables' FORWARD on DROP, as Docker leaves them, the guest reached
  nothing. `iptables -I FORWARD -i reimsbr0 -o reimsbr0 -j ACCEPT` brought its network back.
- On an Iris Xe in a network namespace: suspended and brought back, the guest answered within 9 s of the
  start with its programs still running, on the same network and on another one, there at a new address.
  Where the network changed under a running guest instead, whose link stayed up, it kept its old address
  for the 46 s it was watched.
- An emulated arm64 VM with macOS 14.6.1, in such a Linux VM: an address of its own, the same finds by
  mDNS both ways, SSH, and the same loss and return with iptables. It was not suspended there.

### x86-64 macOS guests: USB input on xHCI

Put an x86-64 macOS guest's keyboard and tablet on an xHCI controller, not
on the USB 2.0 controller `-usb` gives a q35 machine (ICH9's EHCI):

```sh
-device qemu-xhci,id=xhci,addr=0x5,conditional-intr-mapping=on \
-device usb-kbd,bus=xhci.0 -device usb-tablet,bus=xhci.0
```

in place of `-usb -device usb-kbd -device usb-tablet`. The explicit slot
leaves the other devices' PCI addresses where they were, so the boot
entries that name them still match.

On EHCI the guest's input freezes under heavy guest GPU and WindowServer
work (app launches, Geekbench: about one freeze a minute), the keyboard
first, which then sent a report every 25 ms with no key pressed. After a
completed interrupt transfer the guest never activates the next transfer
descriptor of that device's queue: the queue head's overlay is done with its
interrupt-on-complete bit set, and the next descriptor is an inactive dummy,
so QEMU has nowhere to put the device's reports, though it completed the
transfer and raised the interrupt, which the guest took and cleared. The
port stays enabled, the controller keeps running, and the other device keeps
working. Input comes back only when the device is unplugged and plugged
again (QMP `device_del`, then `device_add`) or the guest restarts. The GPU
device shares no interrupt with EHCI: `reims-graphics-pci` raises only MSI-X
(`msix_notify`, or its vector's irqfd). On xHCI the guest binds
`AppleUSBXHCIPCI`, on MSI, the driver of every Mac that runs macOS 26, and
the same load gave no freeze in 20 min (**measured**, macOS 26.6.1 guest,
RTX 5080 Laptop GPU host).

macOS 11.7.11 takes its keyboard and tablet there too (below). The freeze was
not looked for on guests before macOS 26.

**The controller's interrupters** stay at QEMU's 16, on Linux and Windows
hosts alike. **Measured** with a macOS 26.7.2 guest (KVM, a Ryzen 7 8745H
host): the guest uses 8 MSI-X vectors, and completed 41.5 interrupt
transfers a second at the idle desktop, all of them the keyboard's empty
reports, which it no longer sends (below), each with 26.4 MMIO exits under
QEMU's big lock, 557 us in all, most of them reads and writes of the 8
interrupters' registers. With `msix=off` it makes 37.4 exits a transfer,
753 us. With QEMU changed to show 1 or 2 interrupters the guest leaves the
controller undriven, with no USB input or storage; why is not known. Not
measured: guests on a Windows host, and arm64 guests, whose xHCI controller
is the `vmapple` machine's own.

**The keyboard's kind.** At a login macOS asks for the type of every keyboard not
made by Apple, in its Keyboard Setup Assistant, unless
`/Library/Preferences/com.apple.keyboardtype.plist` has one under the keyboard's
product, vendor and country code, `1-1575-0` for `usb-kbd`. Nothing the keyboard
says of itself changes that. **Measured** with macOS 26.7.2 and 15.7.9 (x86-64)
and 27.3 (arm64): the assistant opened as before with a keyboard whose HID report
names an ANSI layout, though macOS read it, and on 27.3 with a driver match of
ours that gave it the type 40, generic ANSI. So vendor/qemu's `usb-kbd` takes the
kind of the host's keyboard as its `layout`, `ansi`, `iso` or `jis`
(`crates/reims-ctl/src/keyboard.rs`), and gives it as its USB device version, and
where the file is missing RgfxGate writes it with that type
(`guest/rgfxgate/src/rgfx_keyboard.h`). With the file taken away, the assistant
opened at the next login of 11.7.10, 12.7.6, 26.7.2 (x86-64) and 27.3 (arm64)
without this, and not with it, where 15.7.9 stayed quiet too; a type picked with
Change Keyboard Type on 27.3 took the place of ours and was there after a restart.

**A keyboard left alone is silent.** macOS sets an idle rate on a USB keyboard,
24 ms here, and the USB HID specification has the keyboard send its report
again at that rate though nothing changed. vendor/qemu's `usb-kbd` does so only
while a key or a modifier is down (`hid_idle_timer`, `hw/input/hid.c`). With
none down it says so once more after the last change, after a reset and after a
load, and then sends nothing until a key changes. The tablet repeats nothing:
with the keyboard silent the controller made no transfer in 10 s, where it had
made 415. **Measured** with a macOS 26.7.2 guest left alone (KVM, 4 vCPUs, a
Ryzen 7 7840HS host, the old and the new in turn in one running VM, six minutes
of each, medians): the vCPUs' MMIO exits fell from 1,106 to 27 a second, all
their exits from 5,400 to 2,400, and the interrupts the guest took from 630 to
330. In a second run, on another host with that CPU (seven pairs, medians),
QEMU's CPU use fell from 0.128 to 0.049 of a core.

An arm64 guest under TCG pays for each report in macOS's user-space keyboard
driver, which had used 7 of its first 10 minutes on them (macOS 26.6.2, a busy
host). With the keyboard silent it had used 2 s after 6 minutes.

No key is lost after a silence: ten letters typed after 65 s without one came
whole each time, in 10 rounds on an arm64 guest under HVF, 8 on one under TCG
and 10 on an x86-64 guest under KVM. Letters typed while a sleeping display
wakes are lost until it is on. On the x86-64 guest that was as many with the
QEMU from before this change (five wakes of each).

### x86-64 macOS guests: USB passthrough

reims-ctl gives a q35 VM the host's USB devices with QEMU's `usb-host`, on
`qemu-xhci` controllers of seven ports each. The first, at slot 5, holds the
keyboard, the tablet and the first four devices. A VM given no device has
that controller alone, and one given any has more from its start ("More
controllers", below):

```sh
-device qemu-xhci,id=xhci,addr=0x5,conditional-intr-mapping=on,p2=7,p3=7 \
-device qemu-xhci,id=xhci1,addr=0x9,conditional-intr-mapping=on,p2=7,p3=7 \
-device usb-kbd,bus=xhci.0 -device usb-tablet,bus=xhci.0 \
-device usb-host,id=usb-1050-0407,bus=xhci.0,vendorid=0x1050,productid=0x0407
```

Read from QEMU's code (hw/usb/hcd-xhci.c, hw/usb/bus.c,
hw/usb/host-libusb.c):
- The controller has `max(p2, p3)` ports for devices, each a USB 2 and a
  USB 3 port where both counts reach it, and shows the guest `p2 + p3`
  ports, USB 3 ones first. macOS numbers at most 15 ports on a controller,
  and each controller has 15 numbers of its own (**cited**: Dortania's
  OpenCore post-install guide, "USB mapping", for macOS 10.11 and later;
  OpenCore's `XhciPortLimit`, which lifted it, is to be off on macOS 11.3
  and later). So 7 and 7 is the most with every port taking either speed.
- A USB device takes the first free port, and a port freed goes to the back
  of the free ones, so with fewer USB 2 ports than USB 3 ones a device
  attached and detached again can come to a port of one speed alone.
- A device that takes the last free port gets a full-speed `usb-hub`
  chained there first, which a high-speed device does not attach to
  ("speed mismatch"). With the keyboard and the tablet, four devices leave
  one port free, so reims-ctl puts four on the first controller, and six,
  which also leave one free, on each other. QEMU's default of four ports
  would leave room for one.
- `usb-host` takes a port as it is created, whether its device is plugged
  in or not. Every 2 s QEMU opens the match of each `usb-host` device
  without one, by `vendorid` and `productid`, and by `hostbus` and
  `hostport` where they are given, and closes a device unplugged; so a
  device plugged in after the VM started joins the guest, and one plugged in
  again comes back. A device it fails to open three times (`libusb_open:
  -3 [ACCESS]` in QEMU's log, where the user may not write its file in
  `/dev/bus/usb`) is tried again only once it is unplugged.
- Once a `usb-host` device has had a device, it takes no other one with the
  same IDs in its place (`usb_host_pick`). Another serial number is another
  device. Where there is none, or two have the same one, the device in the old
  port is the guest's, and one that was plugged in already as the guest's own
  left stays the host's, after a guest restart too. One plugged in since is the
  guest's in any port, unless there are two that may be it. The property
  `last-device` tells what QEMU knows of this: a suspend, which takes the
  devices out, keeps it in the VM's directory, and the resume gives it to the
  new QEMU. A device without a serial number that moved to another port while
  the VM was suspended stays the host's until it is plugged in anew. A VM that
  starts knows only the IDs, and takes the first device that has them.
  **Tested** with a stand-in for libusb (tests/qtest/usb-host-test.c), and
  with reims-ctl in a Linux VM whose QEMU emulated the devices and pulled them
  out, over restarts, suspends and resumes of a VM with no graphics device and
  no macOS; not with devices pulled out of a real host.
- A bulk transfer of more than 4 MiB goes to the host in pieces of at most
  that, one after the other (`BULK_PIECE` in `hw/usb/host-libusb.c`), and in
  smaller ones where the host refuses a piece for want of memory: Linux's
  usbfs holds 16 MB for all its transfers together (`usbfs_memory_mb`). The
  guest hears of the transfer once, as it ends. macOS was reported to read a
  phone's video with one transfer over 441 segments of its ring, which
  qemu-xhci now runs; it stood still past the 32nd. **Tested** with a stand-in
  for libusb and, for the ring, an emulated disk
  (tests/qtest/usb-hcd-xhci-test.c); not with a phone, and the rate of such
  transfers isn't measured. Transfers of up to 4 MiB go as they did.
- A device is closed only once libusb has given back every transfer of it,
  however it goes: unplugged, taken out with `device_del`, or as QEMU ends
  (`usb_host_abort_xfers` in `hw/usb/host-libusb.c`). They are canceled, and
  QEMU waits for them for a quarter of a second at most. Past that the handle
  stays open until the last one is done (`usb_host_close_handle`), and QEMU
  doesn't open that device again before. Until 2026-12-30 the isochronous ones
  were left in flight, and QEMU could end on a Windows host as a sound card
  was taken out while it played or recorded: a user reported one such crash.
  The cause is **read from code**, of QEMU and of libusb 1.0.30, and fits the
  crash's addresses. A Mac's libusb can do the same; on Linux only the memory
  of the transfers was lost. **Tested** with a stand-in for libusb
  (`/xhci/pci/usb-host/iso-close`, `iso-close-late` and `bulk-close-late` in
  tests/qtest/usb-hcd-xhci-test.c), not with a device pulled out of a host.
- QEMU takes a device from the host's drivers as it opens it
  (`libusb_detach_kernel_driver`), so a file system the host has mounted from
  a USB stick or disk loses its disk mid-use, with what the host had not
  written to it yet. reims-ctl refuses to give a guest a USB device that holds
  a disk the host uses (mounted, swap, part of another device), as the device
  is chosen and at each start (usb.rs, `refuse_in_use`; on a Windows host,
  "USB passthrough on Windows hosts", below). It does not see a
  chosen device plugged in while its VM runs, which QEMU takes within 2 s,
  whether or not the host's desktop has mounted it by then: write nothing to
  such a device on the host in those seconds, and take it back from the VM
  (`reims-ctl usb VM --remove DEVICE`) before using it on the host.

More controllers, read from reims-ctl's code (usb.rs, `controllers`,
`start_buses`, `devices_max` and `apply`; qemu.rs, the q35 command):
- A VM given n devices, n at least 1, starts with 1 + ceil(n / 6)
  controllers, the fewest that hold its devices with four ports to spare.
  The further ones are `xhci1` to `xhci16`, at slots 9 and 12 to 26
  (0x9, 0xc to 0x1a), each with seven ports like the first. The first four
  devices stay on the first controller, at the ports they had there, and
  each next six go on the next controller, in the VM's settings' order.
- A device given while the VM runs (`reims-ctl usb VM --add DEVICE`) goes on
  the first controller with a port free, which QMP's `qom-list` of
  `/machine/peripheral` and each `usb-host` device's `parent_bus` tell.
  With none free, reims-ctl keeps it in the VM's settings and says it joins
  the guest at the next start, which starts with controllers enough for it
  and four ports free again.
- An x86-64 VM takes 96 devices at most: 17 controllers hold 4 + 16 x 6 =
  100, less the four a start leaves free. An arm64 VM takes four ("arm64
  guests: USB passthrough"). `reims-ctl usb --help`, its refusal and the
  interface's USB view say each machine's most.
- The slots come from q35's address list in qemu.rs, where a device the
  command has is at the same slot under every setting: 0 the host bridge, 1
  the root port, 2 AHCI, 3 the network card, 4 the GPU (`reims-graphics-pci`
  or `vmware-svga`), 5 the first controller, 6 virtio-blk, 7 and 8 the
  sound devices, 10 the disk's NVMe controller, 11 OpenCore's NVMe
  controller (a VM with no installer or host disk, whose disk is on NVMe,
  has no AHCI, and its OpenCore image is there), 27 HDA. Slots 28 to 31 are
  ICH9's (its root ports, the USB controllers `-usb` would add at 29, its
  bridge, and LPC at 31). A host disk takes an AHCI port, not a slot.
  qemu.rs's test `more_usb_controllers_take_free_slots_and_six_devices_each`
  reads the slot of every PCI device the command gives the machine, with
  and without AHCI, and fails on a slot two devices take.

**Measured** on Linux hosts (kernel 7.3.3), booting macOS 11.7.11 and 26.7.2
guests on `reims-graphics-pci`, each with a second controller at slot 9 and
given a high-speed Bluetooth adapter:
- `ioreg` lists two AppleUSBXHCIPCI controllers, at 0:5:0 and 0:9:0, each
  with 7 USB 3 and 7 USB 2 ports. The first byte of a device's locationID is
  its controller's slot: the keyboard and the tablet at 0x05800000 and
  0x05900000, an adapter on the second controller at 0x09800000. It ran at
  480 Mb/s on either controller.
- `reims-ctl usb VM --remove` took the adapter from the guest within 2 s and
  the host's driver took it again; `--add` while the VM ran gave it back
  within 2 s. The host's driver had it again after `reims-ctl stop`.

Realized paused (`-S`), the command for 96 devices has 17 controllers, no
`usb-hub`, four ports free and no slot with two devices, on NVMe, virtio-blk
and SATA. Each controller has one BAR of 16 KiB, so 17 take 272 KiB of the
guest's MMIO space.

**Measured** on a CachyOS host (kernel 7.3.1) with a macOS 26.7.2 (25G332)
guest on reims-graphics-pci, given a USB stick the host's kernel makes
(`dummy_hcd`'s bus, and `g_mass_storage` on a 64 MB FAT image: 0525:a4a5,
high speed):
- `system_profiler SPUSBHostDataType` lists it ("Mass Storage Gadget", 480
  Mb/s) under the controller's driver, AppleUSBXHCIPCI, and `ioreg -p
  IOUSB` as an IOUSBHostDevice. On macOS 26, `SPUSBDataType` lists nothing.
- macOS mounts its volume, and a file the guest writes there is in the
  host's image once the VM stops.
- Taken back while the VM runs (QMP's `device_del`), it leaves the guest's
  USB tree and its disk list; given again (`device_add`), it comes back at
  another location and macOS mounts it again.
- While the guest has it, QEMU takes it from the host's driver: its disk
  (`/dev/sda`) leaves the host, and comes back once the VM stops.

**Measured** with USB 3 storage, a macOS 26.7.2 guest on `vmware-svga` whose
Linux host (kernel 7.3.1) was a KVM guest itself, its USB devices emulated by
the QEMU outside it: a USB 3 stick (`usb-storage` on `qemu-xhci`), a USB 3 SSD
that speaks UAS (`usb-uas`), and a USB 2 stick (`usb-storage` on `usb-ehci`) to
compare with, all three given at once, so the guest had two controllers. No
real USB 3 device has been given to a guest, and a speed measured there says
nothing of a real one's:
- macOS names a link of 5 Gb/s for the USB 3 devices (`USBSpeed` 4 in `ioreg`)
  and 480 Mb/s for the USB 2 one (3). It drives the SSD with
  IOUSBMassStorageUASDriver and the sticks with IOUSBMassStorageDriver.
- macOS formatted each and wrote 96 MiB on it, and read the same back after an
  unmount. So it did with the devices in the VM's settings before the start,
  after `reims-ctl usb --remove` and `--add` while it ran, and after all three
  were unplugged and plugged in again, the SSD at another port. The host read
  the same files once the VM stopped.
- A stick ejected in macOS, taken back and given again without being unplugged
  came back with no disk in it, the USB 2 one too, until it was unplugged. That
  is QEMU's emulated stick: its medium stays out over a USB reset
  (`usb_msd_handle_reset`). `usb-host` resets a device as it lets go of it.
  Whether a real stick has its medium again then is its own firmware's matter,
  and not measured.

**Measured** the same way with macOS 12.7.6, 13.7.8, 14.8.9 and 15.8.2 guests,
one boot each, the same three devices and eight chosen ones that were not
plugged in, so that each guest had three controllers:
- macOS lists 7 USB 3 and 7 USB 2 ports on each controller, as 11.7.11 and
  26.7.2 do.
- The USB 2 stick came to port 13 of the first controller, the USB 3 stick to
  port 6 of the second and the SSD to port 1 of the third; taken back and given
  again while macOS ran, to 14, the last one, to 7, the last USB 3 one, and to 2.
  macOS drove each at 480 Mb/s and 5 Gb/s as above.
- macOS made a volume on each and found no fault in it at both places. With the
  devices taken back, the host found the volumes.

**A USB audio device.** macOS sets an audio interface's alternate setting as a
stream starts and stops, a call of 0.2 to 7.9 ms on the host's usbfs, which
holds the device's lock. So `usb-host` makes the call on a worker, not under
the BQL, and while it runs the main loop handles no libusb events and the
device's submits and cancels wait for it in order: without that the main loop
stalled for the call's length whenever another endpoint of the device was
streaming. macOS also sends Set Latency Tolerance Value around each stream,
which `qemu-xhci` carries out.

macOS numbers the bus's frames by the controller's frame counter (MFINDEX, 14
bits, 2.048 s) and the events of its wraps. It allows for an event it hasn't
handled yet only while the counter is below 16 (**read from code**). So
`qemu-xhci` posts a wrap's event before a read shows the wrapped count, and
after one that came late holds the count a read gives below 16 for a
millisecond (`/xhci/pci/mfindex-wrap` in tests/qtest/usb-hcd-xhci-test.c).
Until 2026-12-28 the event came as late as the main loop was, and macOS took
the frame for one of two seconds ago. **Measured** in a 26.7.2 guest with
`usb-audio` and that event 5 ms late on purpose: 3 of 12 streams of 10 s lost
45 to 57 % of their sound, with gaps of up to 2.5 s; with the mend none of 33
lost more than 10 %.

A vCPU reads that counter without the BQL, which the main loop can hold for
milliseconds. It takes the BQL only where a wrap's event is due and not posted
yet (`/xhci/pci/mfindex-wrap/vcpu`, a real vCPU that reads it without pause).
**Measured**: no gain. In a 26.7.2 guest with `usb-audio`, macOS's
"USBFrameTimeCorrelater preemption limit exceeded", which it logs where such a
read takes it more than 80 µs, came no less often with this than without.

macOS can ring an endpoint's doorbell after its Stop Endpoint has ended, but
before it has read that. It then reads the endpoint's state, and where the
endpoint runs again it logs "endpoint did not stop" and powers the whole
controller off, a keyboard and a mouse on it included. So `qemu-xhci` keeps the
endpoint stopped and owes it that doorbell. A command for the endpoint drops it,
else it is carried out 100 ms after the guest has passed the stop's event, or
1 s after it was rung (`/xhci/pci/stopped-ep-doorbell`). **Measured** in 26.7.2
guests that played to a made-up USB audio interface on busy hosts: one such
doorbell in 1,446 stops, 1.8 ms after its stop.

While the guest has the controller halted, `qemu-xhci` starts no transfer and
reports no empty ring: the guest may have given the memory of its rings to
something else. What came for an endpoint by then is done once the controller
runs again, from microframe 0 on (`/xhci/pci/isoch/halted` and
`/xhci/pci/halted-keyboard`).

**A USB camera.** macOS queues an isochronous TD that crosses a page as an
Isoch TRB with ISP and Chain, then a Normal TRB with ISP and IOC, and waits for
the Normal TRB's event after a short packet. `qemu-xhci` posts both
(`ae97f3f5`); with the first alone a camera's stream stopped within 100 ms.
**Measured**: a USB Video Class camera gives 30 frames a second, none dropped,
and Photo Booth shows them on `reims-graphics-pci`; on `vmware-svga`, which has
no Metal, its viewfinder stays black.

`reims-ctl set VM --webcam off|default|WEBCAM` gives a VM one of the host's USB
cameras as such a `usb-host` device, the last of the VM's
(`crates/reims-ctl/src/webcam.rs`). It is off unless the user turns it on:
- While the VM runs the host has no use of the camera, and the guest gets the
  whole device, a built-in microphone with it, whatever the VM's audio
  settings.
- `default` is the first camera, by the host's bus and port, that is free as the
  VM starts: the user may open it, no other VM of theirs has it, it isn't a disk
  too, and no program uses it as far as the host tells. On Linux that is a
  program of the user's that has its video device open, or a camera that sends
  pictures in an alternate setting other than 0. A camera the host doesn't tell
  of, or one the user chose, is taken from the program that uses it. Windows is
  not asked.
- A VM claims its camera before its QEMU runs, in `.reims-ctl-webcam` in its
  directory, as QEMU holds a camera only once the guest uses it. No other VM is
  given it until the first one stops or lets go of it. One whose camera another
  VM has starts without it.
- If the chosen camera isn't plugged in as the VM starts, the guest has none
  until the next start, or until you give the setting again.
- No other camera takes its place. If you pull the VM's camera out while the VM
  runs, another one of the same model stays this host's. Plugged back in at the
  same port, the camera is the guest's again. At another port, it is from the
  VM's next start, or once you give the setting again, which `reims-ctl show`
  says too.
- If two cameras of the chosen model are plugged in as the VM starts, and you
  chose yours when it was the only one, the guest gets neither. Choose it again
  by its number in `reims-ctl webcams`.
- If only another camera of the same model is plugged in as the VM starts, the
  VM takes it for yours: the two look the same to reims-ctl.
- On a running VM, a change of the setting takes the camera out or gives it at
  once (QMP's `device_del` and `device_add`), and touches no other USB device.
- `reims-ctl webcams` lists the host's USB cameras. One built into a laptop is
  there where it is a USB device.

**Measured** with the setting, a made-up camera of 1280x720 MJPEG at 30 frames a
second and macOS 26: an x86-64 guest had it within a second of `--webcam
default` on a running VM and from a start, and an arm64 guest from its start.
Photo Booth showed its pictures in both.

**Measured** with a laptop's own USB camera (MJPEG and YUY2) and x86-64 macOS
26.7.2:
- While a program on the host streamed from the camera, a VM on `default`
  started without it, and the program went on. Chosen by its ID, the camera was
  taken from the program at once, and `off` gave it back to `uvcvideo`.
- A second VM was told that the first has the camera, by `default` and by ID.
- macOS lists MJPEG as `420v` and YUY2 as `yuvs`. An app that asks
  AVCaptureVideoDataOutput for no format is given `2vuy` for either.
- AVCaptureMovieFileOutput recorded H.264 movies from both formats, whose
  pictures all decode with rising times.
- AVAssetWriter and ordinary VideoToolbox sessions encode those `2vuy` pictures as
  H.264: on the host's GPU, as the guest's GPU says it sits in a slot
  ([design.md](graphics-kext/design.md), "The GPU sits in a slot"), or in
  macOS's own software where the host encodes no ordinary H.264. Low-latency
  sessions refuse them ([known-issues.md](known-issues.md)).

**Not tried**: pulling the camera out of a running VM and plugging it back in,
and two cameras of one model, which unit tests cover alone; recording in an
arm64 guest.

**Unknown**: a camera in a guest on a Windows host or in a macOS release other
than 26. A VM on a Mac is given none: reims-ctl's QEMU there has no libusb.

What you see with an iPhone or iPad given to a VM on a Linux host:
- While the VM runs, the phone is the guest's. This host's own tools for
  it, usbmuxd and the programs that use it, don't see it, until you unplug
  it and plug it in again after the VM stops.
- If the phone was plugged in before the VM started, the host has taken it
  already: unplug it and plug it in again while the VM runs, and the guest
  gets it.
- `scripts/install-ctl.sh --remove-usb-rule` removes the udev rule that
  does this. It removes the whole file, so a VM can then be given only the
  USB devices you may open yourself.
- This hasn't been tried with a real iPhone or iPad yet. reims-ctl's side
  of it, the rule file and the markers below, ran on a Linux host with no
  iPhone plugged in.

Behind it, usbmuxd's udev rule (`39-usbmuxd.rules`) starts usbmuxd for each
of Apple's iOS devices as it arrives, which keeps the device from the guest
(measured on an arm64 guest, "arm64 guests: USB passthrough"). The install's
rule file, `70-reims-ctl-usb.rules`, takes that back for the devices of a VM
that runs, which reims-ctl marks by serial number; a usbmuxd that runs for
another Apple device still takes them. `crates/reims-ctl/src/usb.rs`
(`UDEV_HOLD_RULE`, `hold_ios`) says how. None of this has run on a device,
and no x86-64 guest has been given one.
**Unknown**: a real USB 3 device in a guest (above: emulated ones); a guest's
boot with more than three controllers, of which the paused realize above checks
QEMU's side alone.

### x86-64 macOS guests: USB passthrough on Windows hosts

On a Windows host, reims-ctl gives an x86-64 VM the host's USB devices with
the same `usb-host` devices and `qemu-xhci` controllers as on Linux (above).
What differs, read from QEMU's code (hw/usb/host-libusb.c, `usb_host_init`)
and reims-ctl's (`crates/reims-ctl/src/usb/windows.rs`):
- QEMU asks libusb for UsbDk at every start. Where UsbDk is not installed,
  libusb's WinUSB backend opens only a device whose Windows driver is
  WinUSB, libusbK or libusb0 (Zadig gives a device one).
- libusb has no file descriptors on Windows for the main loop to watch, so a
  timer has it look for the transfers that are done (`usb_host_poll`): each
  millisecond while any device has a transfer in flight, isochronous ones
  among them, and each second otherwise. Until 2026-12-28 isochronous ones
  did not count. A stream whose device had no other transfer in flight was
  looked at each second, while its buffers hold 16 ms (128 packets, 8 a
  millisecond). A user's USB audio interface failed within 100 ms of each
  start in a 26.7.5 guest: that this was the cause is **inferred**, not
  shown. **Tested** with a stand-in for libusb without descriptors
  (`/xhci/pci/usb-host/iso-polled` in tests/qtest/usb-hcd-xhci-test.c).
  **Measured** on a Windows host on 2026-12-28 with no guest running: a look
  each millisecond takes 5 % of one processor thread, one each second 2 %. A
  QEMU with no `usb-host` device has no such timer.
- The timers that run a sound stream's packets come late on Windows, by 1 to
  3 ms each time. Until 2026-12-29 `qemu-xhci` then ran the stream at about a
  quarter of its rate, and macOS stopped and started it over and over. Now it
  catches up on what is up to 128 ms late, tells the guest at each doorbell
  that a ring has run dry, and holds packets back while the guest's event ring
  is nearly full (`late-sia`, `underrun` and `event-ring-full` under
  `/xhci/pci/isoch/`). **Measured** on one Windows host that was busy with
  other jobs, in 26.7.2 guests kept busy too, with an audio interface made in
  software in libusb's place: of the seconds in which a stream ran, not one of
  518 had all its sound before, and most had none; with it 300 of 854 had. The
  other jobs differed between the two. On a Linux host four boots had no stop.
  macOS at times still queues no sound for 1 to 3 s on such a busy host, while
  it goes on recording. In the three such stops that were traced, macOS's own
  sound programs had done nothing for 0.9 to 1.4 s and no USB event was lost.
  **Unknown**: a real interface, and one stop of 10 s.
- A stream sometimes doesn't start. macOS's USB sound driver reads the
  controller's frame counter (MFINDEX) at each start, twice in a row, and
  wants the two within 80 µs in one of ten tries, which take about 1 ms
  together. Where none is, it logs `performStartIO failed`, and the app plays
  to nothing until it starts its sound again. **Measured** on one quiet
  Windows host with a Core i7-8700B and an idle 26.7.2 guest, 2026-12-29: 43
  of 162 starts failed. The processor's clock was timed at each read in 92 of
  them: it was under 1.8 GHz in all 28 that failed, and over it in 59 of the
  64 that didn't. A read takes 13 to 16 µs at best, most of it the
  hypervisor's way out of the guest and back, and about 50 µs in the starts
  that failed. What didn't raise the clock at a start: QEMU's process and its
  vCPU threads exempt from Windows' power throttling, and the vCPU threads in
  the multimedia scheduler's Audio class. With an input event on the host 0.2 s
  before the start, 8 of 48 failed, and 13 of 46 without, which chance can
  explain. On busy hosts, Linux ones too, fewer than 1 in 100 failed.
- Under WHPX a plain 32-bit or 64-bit load or store of a device's register has
  a short path past QEMU's instruction emulator (`whpx_try_mmio_read`,
  `whpx_try_mmio_write`). **Measured** on the same host, medians: QEMU's work
  for a load of MFINDEX 1.9 µs instead of 4.2, and for a 32-bit store 3.5
  instead of 7.5; with a build beside the VM, 2.4 instead of 6.1 for a 64-bit
  load and 2.6 instead of 6.3 for a 64-bit store. In a boot that played to a
  USB sound device about 4 in 10 of all loads and stores were 64-bit ones, of
  macOS's xHCI driver, and 98.7% of all took the short path.
- reims-ctl lists the devices through QEMU's own `libusb-1.0.dll`, beside
  QEMU's binary, as QEMU asks for them. With no QEMU installed, or no libusb
  beside it, it lists none, and says so. Names and drivers come from
  Windows' records, looked up by vendor and product ID, so two devices with
  the same IDs get one name and one answer of whether QEMU can open them. A
  listing takes about 18 ms (measured on a Mac mini 2018), and the
  interface's USB view makes one each second.
- The guard that refuses a device holding a disk the host uses (above)
  holds on Windows too, read from Windows' device tree and volumes
  (`crates/reims-ctl/src/usb/pnp.rs`). Where Windows doesn't say which disk
  a mounted volume is on, or which of two like devices holds a disk, each
  device it could be is refused. A card reader whose empty slot keeps a
  drive letter may be refused for that: **inferred**, no card reader has
  been tried.
- Under WinUSB, Windows' storage driver also keeps QEMU from opening such a
  device. Under UsbDk QEMU can open every device, so without the guard a VM
  given the USB disk Windows runs from would take it from Windows as QEMU
  starts: **inferred** from UsbDk's design, not shown.
- Apple's iOS devices don't work in the guest, and reims-ctl says so as one
  is given (`usb::windows_ios_line`): macOS sets one to a configuration
  other than its first, which QEMU's libusb does not do on Windows, on UsbDk
  or WinUSB (read from libusb's source).

**Measured** on a Mac mini 2018 (Windows 11, UsbDk not installed),
2026-12-07: `reims-ctl usb` listed both devices plugged in, neither of which
QEMU could open, and named the disk Windows ran from on one of them, and
`usb --add` and a start refused that one.

**Unknown**: a device in a guest through `usb-host` on a Windows host,
through WinUSB or UsbDk: none of ours has been given one, and UsbDk has not
been installed on a Windows host of ours. A user gave one a USB audio
interface through UsbDk: macOS listed it and its MIDI worked.
### x86-64 macOS guests: sleep

Give an x86-64 macOS guest no ACPI S3:

```sh
-global ICH9-LPC.disable_s3=1
```

**Read** from QEMU's code: a guest in S3 wakes only on PS/2 input
(`hw/input/ps2.c`), not on the USB keyboard and tablet on `qemu-xhci`, nor
on input through the window, and a wake (QMP `system_wakeup`, or an RTC
alarm, which macOS schedules before it sleeps) resets every device
(`pc_machine_wakeup`, `RESET_TYPE_WAKEUP`), the GPU among them. Whether our
kexts bring the display back after that reset is **unknown**.

With S3 disabled, the DSDT has no `\_S3`, and the guest does not sleep: only
its display does. **Measured** with 15.8.2 and 26.7.2 guests on a Radeon 780M
(2026-12-23), the display set to turn off after 1 min and the guest to sleep
after 1 min:
- Left alone for 5.5 min, its display went black after 75 s, and its kernel
  counted no time asleep, then and after `pmset sleepnow`, which turned the
  display off at once. `pmset -g log` holds only the display's turning off
  and on. `pmset -g` named `bluetoothd` among what prevented idle sleep in
  both guests, so an idle sleep with nothing against it is not measured.
- While the display was off, a download went on at its 2 MiB/s, a process
  that wrote a line each second never stopped for over 3 s, and a sound
  played again and again to its end.
- A key or a pointer move, sent through QMP, lit the display after 0.13 to
  0.41 s with the desktop as it was: at most 219 of its 2,073,600 pixels
  differed.
- The guest's clock stayed within 0.2 s of where it stood to the host's.

### x86-64 macOS guests: how long a suspend and a resume take

How `reims-ctl suspend` and the start after it work is
[architecture.md](architecture.md), section 15.5. **Measured** (2026-12-27)
with a 26.7.2 guest of 8 vCPUs on a host with an Iris Xe, 20 CPU threads and
an NVMe SSD, headless, the guest's disk on NVMe. "Safari" is the desktop with
a page of text and pictures open. A suspend's time is from the command to
QEMU's end. A start's is from the command to the first picture of the
display, which was the one from before the suspend each time. The host ran
other jobs meanwhile: its load is the 1-minute average as each began.

| guest | state read from | suspend | load | state on disk | start | load |
|---|---|---|---|---|---|---|
| 4 GiB, login | page cache | 2.9 s | 22 | 1.49 GiB | 2.5 s | 18 |
| 4 GiB, Safari | page cache | 2.4 s | 19 | 1.54 GiB | 3.8 s | 22 |
| 4 GiB, Safari | disk | 2.2 s | 21 | 1.49 GiB | 5.0 s | 17 |
| 4 GiB, Safari | page cache | 4.5 s | 27 | 1.71 GiB | 4.4 s | 13 |
| 4 GiB, Safari | disk | 2.1 s | 9 | 1.69 GiB | 2.7 s | 8 |
| 8 GiB, login | page cache | 4.1 s | 4 | 3.08 GiB | 4.0 s | 5 |
| 8 GiB, Safari | page cache | 4.2 s | 11 | 3.20 GiB | 3.5 s | 11 |
| 8 GiB, Safari | disk | 3.9 s | 10 | 2.98 GiB | 3.6 s | 9 |
| 8 GiB, Safari | page cache | 3.7 s | 8 | 2.96 GiB | 4.2 s | 9 |
| 8 GiB, Safari | disk | 3.6 s | 7 | 2.99 GiB | 3.7 s | 6 |

- **A start, by stages**, from the trace events of QEMU's migration: reims-ctl
  until QEMU runs 0.2 to 0.3 s, QEMU until it takes the state 0.35 to 1.0 s,
  the guest's memory read, unpacked and loaded 1.3 to 3.0 s with 4 GiB and 2.1
  to 2.4 s with 8 GiB, the graphics device 0.4 to 0.9 s, and the rest up to
  0.2 s. With 8 GiB the memory took as long from the page cache as from the
  disk, so this disk did not hold it back.
- **A suspend, by stages:** the memory 1.7 to 3.5 s, the graphics device 0.3
  to 0.9 s, and what follows, the state's sync and QEMU's end, 0.1 to 0.3 s.
- **Little of the guest's memory is zeros.** Of its pages, QEMU sent 90 % whole
  with 4 GiB and 88 % with 8 GiB within two minutes of the boot, and 90 to
  91 % and 89 to 90 % with Safari; the rest went as one repeated byte. So a
  state grows with the guest's RAM. On the disk it takes 39 to 44 % of what
  QEMU sent.
- **Eight channels shorten both, where all of them share the threads that
  pack.** The table's states went over one stream. **Measured** (2026-12-29),
  the same guest with 8 GiB and Safari on the same host, its load 3 to 6, each
  state read from the disk: four suspends and starts each by three reims-ctl on
  one QEMU, in turn, each timed from the command to its end.

  | the guest's memory goes over | suspend, median | start, median |
  |---|---|---|
  | one stream, packed by a thread a CPU thread of the host | 3.60 s (3.51 to 4.32) | 4.17 s (3.95 to 4.52) |
  | eight channels, each packed by one thread of its own | 3.90 s (3.83 to 4.31) | 2.90 s (2.74 to 2.94) |
  | eight channels, all packed by the first row's threads | 2.54 s (2.49 to 2.97) | 2.84 s (2.75 to 3.04) |

  One stream is held back by QEMU's thread that writes it, and channels with a
  thread each by the packing, which leaves the rest of the host's CPU threads
  idle. A start unpacks each channel on one thread, before and after.
- **Every driver loaded costs a start more than the graphics device does.**
  Where a VM's settings name its GPU without the driver's manifest, the loader
  starts each driver installed on the host. With NVIDIA's there and no such
  GPU, the start took 1.1 to 1.5 s longer. reims-ctl saves the manifest with
  the GPU and loads that driver alone (`crates/reims-ctl/src/gpu.rs`).

### x86-64 macOS guests: audio

reims-ctl gives every VM two virtio sound devices, one with an output
stream alone and one with an input stream alone (vendor/qemu's
`input-streams` property), and an Intel HDA codec for OpenCore's boot chime:

```sh
-audiodev pipewire,id=snd0,out.fixed-settings=off,out.voices=2,in.fixed-settings=off
-device virtio-sound-pci,id=audio,audiodev=snd0,addr=0x7,streams=1
-device virtio-sound-pci,id=audioin,audiodev=snd0,addr=0x8,streams=1,input-streams=1
-device ich9-intel-hda,id=hda,addr=0x1b
-device hda-output,bus=hda.0,audiodev=snd0,ahead-ms=4000
```

macOS's `AppleVirtIOSound` drives the virtio devices. Core Audio lists each
as an "Apple Virtual Sound Device" at 48 kHz: one with 2 output channels, the
default output and system output, and one with 2 input channels, the default
input. macOS 26 for x86-64 ships no Intel HDA driver, so
the codec plays the chime alone. `AppleUSBAudio`, which macOS does ship,
drives a `usb-audio` device on the xHCI controller, output only.

**A USB sound card's volume.** No VM of reims-ctl's has a `usb-audio` device.
Its volume goes from -48 to 0 dB, over which macOS spreads its slider, and a
level plays at the decibels the guest set (`/xhci/pci/usb-audio/volume` in
tests/qtest/usb-hcd-xhci-test.c). **Measured** in a 26.7.2 guest: a quarter of
the slider plays 24 dB under the full volume, as on the virtio device. With
upstream's range, -128 to 8 dB played as a linear scale, it was 6 dB under.

A VM with a `usb-audio` device can be suspended while it plays: the stream,
the volume and the mute come back with it (`/xhci/pci/usb-audio/save`;
**measured** in the same guest, whose player went on by itself). The up to
32 ms of sound that wait in the device are lost.

**Why the output isn't a USB card.** A `usb-audio` device was tried as the
output card of new x86-64 VMs, with 24 ms of sound in hand before it plays, and
is not used. It brings a sound out sooner, but a film's sound further from its
picture. **Measured** 2026-12-28 on a Linux host with an Iris Xe, in a 26.7.2
guest, against the virtio device, one run of each:

| | virtio | USB |
|---|---|---|
| a click, heard after the moment macOS says (median of 20) | 112 ms | 59 ms |
| a film's beep in QuickTime Player, after its flash (median of 41) | -21 ms | 70 ms |
| that offset, from the film's first third to its last | -4 ms | -20 ms |

The limits set before the run were an offset at most 20 ms further from zero
than the virtio device's, and at most 10 ms of drift. On the virtio device, a
film with its sound 120 ms late read back as 124 ms later. The flashes come
from pictures of the display and the beeps from the host's sound server, which
can place both devices' beeps up to 21 ms off zero, the same for both. Why the
film's offset doesn't follow the clicks' is not known.

macOS reported a latency of 50 frames for the USB card though the card's
descriptors gave a `bDelay` of 45 ms, so a USB card can't tell macOS its delay
that way. Neither device lost sound beside `reims-ctl view` (30 s) or an agent's
pictures (20 s). With less in hand on the USB card, two tones beside a compile
had four breaks in all on each, and no silence, and playing cost 24 % of a core
on the USB card and 15 % on the virtio device.

**A VM needs an output device.** Without one, a Media Source stream with an
audio track fails in Safari with `MEDIA_ERR_DECODE` within 0.1 s of its first
data, muted or not, so YouTube shows "An error occurred"; a video-only stream
and a plain MP4 play (**measured**, 26.7.2 and 26.6.1 guests). So a host with
no sound gives the VM `none`, on which the guest's devices play and record
silence.

**Which backend.** A VM that names none gets one chosen at each start, from
what answers on the host then, among the backends its QEMU was built with
(`crates/reims-ctl/src/install.rs`, `default_audio_backend`): so a VM made on
a desktop starts over ssh, and one made on a host with no sound gets it once a
server runs there.
- `pipewire`, where a connect to `$XDG_RUNTIME_DIR/pipewire-0` succeeds. It
  needs libpipewire-0.3 0.3.60 as QEMU is built: Ubuntu 22.04 (0.3.48) and
  Debian 11 (0.3.19) have none.
- `pa`, where a connect to `$XDG_RUNTIME_DIR/pulse/native` succeeds and
  `pulse/pid` is beside it. Its capture voice keeps a record stream only while
  the voice is on, so the host's sound server lists QEMU as recording only
  while the guest records.
- `alsa`, where `/dev/snd` lists a playback device the user may open (a
  `pcmC<card>D<device>p` node, asked with `access(2)`, never opened). A user
  with no `audio` group, in an ssh or service session that the seat's ACL
  leaves out, gets `none` and its line.
- `dsound` on Windows ("Windows hosts: sound", above).
- Else `none`, and the start says so in one line.

A PipeWire with no output device answers like any other and plays the guest's
sound nowhere. QEMU's backend asks the server for its devices as it connects
and warns in its log where it has no sink but PipeWire's own stand-in,
`auto_null` (`on_global` in vendor/qemu's `audio/pwaudio.c`), and the start
says so in one line (`unheard_note` in `crates/reims-ctl/src/qemu.rs`).

A backend the VM names (`reims-ctl set NAME --audio-backend pa`, or `auto` for
the default) is used as named. `pipewire` and `pa` end QEMU at its start where
their server does not answer. `alsa` opens its device as each voice opens;
where that fails the voice plays to nothing, or records silence, at its own
rate, the device is tried again each time the guest opens the voice, which
macOS does for every sound, and QEMU's log says once that the guest's sound
goes nowhere and once that it plays again (`audio_get_silent` in vendor/qemu's
`audio/audio-mixeng-be.c`).

**The microphone and the speaker, each on its own.** With audio on, the VM's
microphone (the input stream) and its speaker (the output stream) are each set
on their own (`reims-ctl set NAME --audio-input` and `--audio-output`, or the
Microphone and Speaker rows in the interface): `off`, `default`, or a named host
device (`reims-ctl audio-devices` lists them). Both follow the host's default
device by default, the behaviour a VM with audio on had before the setting
existed, so it adds to that and changes nothing on its own; `--audio false`
stays the master switch that gives the VM no sound devices at all.

- `off` routes that stream to a `none` audiodev: the virtio device stays present,
  so the guest sees the same sound hardware (an x86-64 macOS guest's Safari still
  finds an audio device), but the microphone records silence, or the speaker and
  OpenCore's boot chime play silence. The speaker off makes `snd0` the `none`
  audiodev, shared by the output device and the chime; the microphone off gives
  the input device its own `none` audiodev, `sndin`.
- `default` follows the host's default device on the chosen backend, as a
  live stream does.
- a named device pins the stream to it (`in.name`/`out.name` on pipewire and pa,
  `in.dev`/`out.dev` on alsa). Only the Linux backends name a device, so
  `reims-ctl set` and the interface refuse a device on a host whose backend can't
  pin one (`coreaudio` on macOS, `dsound` on Windows), naming why. Where the
  speaker is live, the input shares `snd0`; where the speaker is off, a live
  microphone gets a backend audiodev of its own, `sndin`.

A microphone must never record a device the person did not choose. So a VM that
was given a pinned microphone whose host device is absent when the VM starts
behaves by backend. On **PipeWire** QEMU holds the pin itself: it keeps the
device's name and records silence, never another microphone (`mic_held` in
`crates/reims-ctl/src/qemu.rs`). On **PulseAudio** and **ALSA**, and on a
backend that can't pin at all (`coreaudio`, `dsound`), reims-ctl starts that
microphone **off** (the guest records silence), not moved to the system default.
The speaker, on every backend, falls back to the host's default when its device
is away, as a desktop does. Each is said in one line (`stream_fallback`, and
`absent_pin_note` for the device that is gone, in `qemu.rs`).

When a pinned device is unplugged while the VM runs, the backend decides whether
the stream moves. **Read from the backends' code** (vendor/qemu's `audio/*.c`;
no host device has been physically unplugged in a test): PulseAudio pins with
`PA_STREAM_DONT_MOVE`, so its stream never moves to another device; ALSA opens a
fixed PCM and does not reroute; both are safe. PipeWire connects with
`PW_STREAM_FLAG_AUTOCONNECT` and a `PW_KEY_TARGET_OBJECT`, which WirePlumber
would otherwise move to the default source when the target is gone; QEMU's
PipeWire backend now also sets `PW_KEY_NODE_DONT_RECONNECT` and declines to fall
back when the target is absent (`vendor/qemu/audio/pwaudio.c`), so a pinned
microphone records silence while its device is away, never another one, and
records it again once the device is back. A main-loop timer re-syncs the pinned
capture when the source comes or goes (`qpw_pin_timer` in
`vendor/qemu/audio/pwaudio.c`), so the reconnect does not wait on the guest
reading.
**Measured** with QEMU's streams and made-up devices (no guest; PipeWire with
WirePlumber 0.5, 2026-12-24): with its device gone, the QEMU before the change
recorded the default microphone and this one recorded none; once the device was
back, this one recorded it again within about a second, while the before build
stayed silent. A recording stopped and started again on the same open voice
reused its stream, with no remake. The speaker keeps the host-default fall-back by
design. This hold lives in QEMU, so `mic_held` trusts that the QEMU reims-ctl
runs has it: a new reims-ctl paired with an older QEMU (through
`REIMS_CTL_QEMU`, or an install whose QEMU build failed and left the old binary
current) would pass `in.name` for an absent microphone and WirePlumber could
then link the default one. Release archives pair the two builds.

**Why two devices.** macOS's plug-in makes one Core Audio device of each
virtio-snd device, with all of its streams, and starts them together. On one
device of both streams (**measured**, 2026-11-12 and 13, QEMU's `virtio_snd_*`
traces):
- Each sound starts the input as well. The guest posts receive buffers until
  the ring that nothing reads is full, 0.73 s, and then none until the device
  stops. So a recording started while an output plays gets no audio, though
  AVAudioRecorder reports its 10 s recorded.
- On macOS 11, `coreaudiod` dies at some sound's end: at the 12th round of
  system sounds in 11.7.11 (`job 25374`). Its plug-in frees the input's
  ring as it stops the stream, and the receive buffers the device then
  completes at RELEASE, as virtio's sound device must, are written into it. No
  answer of the device's avoids it. macOS 27.0.1's plug-in keeps the ring until
  its buffers come back.

On two devices a sound starts the output alone, a recording made during a play
holds the source's audio in each second, and 11.7.11's daemon lived through 60
rounds (`job 25414`). QEMU captures only while the guest has receive buffers
posted, so the host's default source is suspended while the guest only plays.
The first recording raises the guest's microphone prompt.

**A recording's buffers.** macOS takes the completion of an input buffer for
the device's clock. It posts four buffers of 4096 frames, and where one comes
more than about 10 ms after the time that the ones before it lead macOS to
expect, every app that records gets a gap. A buffer is full when QEMU's audio
timer finds it so, up to 10 ms late and more on a busy host. So a full buffer
waits for its turn in an even beat (vendor/qemu's
`hw/audio/virtio-snd-pace.h`), which costs 12 ms of delay at a stream's start
and never more than the buffer's own length. The beat follows the source's
clock, and where the two part, the beat gives way, not the sound. A guest
with no empty buffer left gets all of them back at once, so one that posts a
few short ones loses nothing.
**Measured** 2026-12-24 with a made-up microphone in a 26.7.2 guest under KVM,
100 s read at 128, 512 and 2048 frames at once:
- At rest, without the beat: 2 gaps on one host, 7 gaps and some 90 breaks on
  a busier one. With it, on the first: none.
- Beside one busy loop for each of the guest's CPUs: 4 breaks without, 28
  with, all but 3 of them within half a second. Beside two: 37 and 35. The
  buffers kept within 2 ms of the beat all the while, so what was late there
  was the guest's own CPUs.

**The boot chime.** OpenCore hands over to macOS once its chime has ended. The
codec's `ahead-ms`, a property of reims-vgpu's QEMU which reims-ctl sets on
this codec, takes up to that much of the guest's sound ahead of what it plays,
at 16 times the sound's rate, and plays the rest once the guest has stopped
the stream. From OpenCore's start to its hand-off: 2.73 s without it and 0.49 s
with it, the chime the same samples in full (**measured** 2026-12-23, 26.7.2,
medians of three boots). OpenCore still decides whether there is a chime and
how loud it is, from the guest's `StartupMute` and `SystemAudioVolume`. The
held sound is not in a saved VM's state: a VM suspended during its chime comes
back without the rest of it. On a host whose PipeWire runs no stream, as one
with no session manager, the backend waits 2 s for the stream to run before it
drops the sound at its own rate (`PW_UNRUN_GRACE_NS`).

**What is done to a sample.** macOS posts its sound as 32-bit float stereo at
48 kHz, and `fixed-settings=off` opens each voice of the host in that format
and rate, where QEMU's default is 16 bits at 44.1 kHz. `out.voices=2` gives
macOS's device a voice of its own; with one, it shared the voice the chime's
codec opens first, in the codec's format. Read from code (vendor/qemu's
`audio/`):
- On PipeWire and PulseAudio the guest's samples reach the server as they
  came. A host at another rate converts them itself, once.
- DirectSound, ALSA and SDL have no volume of their own in QEMU, so the mixing
  engine applies the guest's. DirectSound's samples always go through QEMU's
  converter, for the voice's trim (below): a filter of 64 input frames
  (`audio/mixeng.c`), which delays them 0.65 ms.
- A voice of integer samples cuts what is over full scale, as the last step
  alone. DirectSound falls back to 16-bit samples, and ALSA to 32- and then
  16-bit ones, where the device refuses float.
- Each device's volume stays on its own voice and outlives it. QEMU's PipeWire
  streams ask WirePlumber not to give one stream's stored volume to the next
  (`state.restore-props`), or macOS's sound plays at the chime's. A volume set
  before the server keeps it is set again (`playback_state_cb` in
  `audio/paaudio.c`, `on_stream_state_changed` in `audio/pwaudio.c`).
- Every backend takes the guest's volume as a factor of the samples.
  PulseAudio's scale is another, whose factor is the cube of it, so it gets the
  volume whose cube is the guest's (`audio/paaudio-volume.h`). A tone at 50, 53
  and 80 % is as loud there as on PipeWire, to 0.1 dB (**measured** 2026-12-23
  with no guest, `job 116555`).
- A recording keeps its level and its samples too (`in.fixed-settings=off`):
  what isn't the tone at most -150 dB on PipeWire, PulseAudio's server and
  ALSA's PipeWire plugin (**measured** with no guest, `job 109358`).

**When a sample plays.** The guest posts one 85.33 ms period at a time, on a
41.67 ms timer of its own: 83.3 ms apart, and 125 ms apart about once in 21.
QEMU has the backend write each as it is queued (`audio_be_kick`), not at the
audio timer's next run. So a voice needs something in hand for the late posts,
and what it has in hand is the wait of every sample:
- PipeWire's, PulseAudio's and ALSA's voices play 12 ms of silence and one
  cycle of theirs before a sound (`audio/start-reserve.h`). The guest's posts
  came at most 11.2 ms late against the first over 285 s (**measured**). A
  busy host wakes QEMU or the guest later than that, so each time such a voice
  runs out in the middle of a sound, it plays 10 ms more before what follows
  and keeps that much more from then on (the trace event `audio_trim_gap`), at
  most 90 ms more in all, until the guest's stream is closed. PipeWire's ring
  and PulseAudio's buffer grow with it. ALSA's buffer doesn't, so there it is
  about 28 ms at the default `buffer-length`.
- DirectSound has mixed what lies before its write cursor, 30 ms past the play
  cursor, and audio written there clicks. So a voice writes only past the write
  cursor, and starts 60 ms past it (`DSOUND_RESERVE_US`): the guest's posts and
  the cursors' 10 ms steps took up to 58.0 ms at the worst start a stream could
  have had (`job 73700`). Where the audio runs out first, the voice plays
  silence and is placed again (the trace event `dsound_place_out`, `gap=1`),
  farther past the write cursor where it has learnt to keep more than 60 ms.
  The first 4 ms after the silence rise from nothing (`DSOUND_FADE_US`), as a
  sound that comes back in the middle of a wave clicks.

**How a voice keeps level with its clock.** The guest's clock and the clock the
host's sound plays by are two: the guest's was the slower on one host, by 27 to
85 parts in a million in five boots (**measured**). A slower guest uses up what
its sound started with, and the sound breaks; a faster one adds to its delay.
So each output voice has a trim (`audio/trim.h`), which plays the sound faster
or slower through the mixing engine's converter, by at most 1000 parts in a
million (1.7 cents of pitch), with no step in the audio:
- PipeWire's, PulseAudio's and ALSA's leave the guest's samples as they are
  until the clocks show that they part: the least the voice held in the last
  10 s is 4 ms under or 10 ms over the sound's first, or the voice runs dry.
  From then on they keep the first level, and what their gaps have added. That
  least leaves out a 2 s stretch that dipped more than 10 ms under the others'
  middle one: a host that is late for a moment catches up, and a trim that
  filled each dip would slow the sound and add to its delay for good.
- DirectSound's trims from the start. It also brings the least margin past the
  write cursor down to 15 ms, 1 Hz of the rate for each millisecond over it,
  and each gap keeps 10 ms more, up to 105 ms (the trace event
  `dsound_trim`), until the VM's next start. 45 ms was too little for one
  user's host, which woke QEMU 52 to 117 ms late beside other work and broke
  the sound 210 times in 159 minutes. DirectSound's own frequency is not used,
  as each change of it clicked (`job 78976`).
- A recording is not corrected.

**Measured** with 26.7.2 x86-64 guests playing steady tones, at rest and with
the guest's CPU and GPU busy:

| | PipeWire, Radeon RX 550 host (`job 109154`) | DirectSound, Windows host (`job 79145`) |
|---|---|---|
| breaks at rest | 0 in 90 s | 0 in 200 s |
| breaks, the guest busy | 0 in 180 s | 0 in 200 s |
| breaks beside a compiler on each of the host's processors | not in this run | 0 in 181 s, and 0 in a sound of 39 s that began beside them (`job 119518`) |
| what isn't the tone, at full scale | -124.6 dB or less from 3 to 18 kHz | not measured since the voice takes float |
| a post's first frame waits in QEMU at rest, median / p99 | 33.0 / 54.6 ms | 71.7 / 96.4 ms, DirectSound's 30 ms among them |
| the same, busy | 32.8 / 54.0 ms | 72.7 / 97.0 ms |
| the host's clock forced fast | 100 ppm: 0 breaks in 7.6 minutes (`job 109612`) | 227 ppm: 0 breaks in 834 s |
| the host's clock forced slow | 100 ppm: 0 breaks in 7.6 minutes, the wait 33.9 ms at the end | not measured |

On PulseAudio's server with the clocks forced apart no sound broke either
(`job 109676`), and it corrects sooner and further than it needs, by up to
0.9 cents, as that server asks for sound in steps of 10.7 ms. ALSA was not
measured with the clocks apart. macOS refused to set the device to 44.1 kHz.

What the guest's players are told of the wait is a constant: Apple's plug-in
for the device gives a latency of 0 and a safety offset of 100 frames (2.08 ms),
and virtio-snd's one figure, `latency_bytes`, is 0 for at least 99% of the
periods. The plug-in also holds a period of 85 ms until its last frame's moment
has passed and posts it at its next tick, so the wait in QEMU (33 ms on a Linux
host with PipeWire, 72 ms on a Windows host) is only the end of it. On a Linux
host a click is heard 124 ms after the time macOS gives for it (**measured**
2026-12-23, the median of 20 clicks, 108 to 126 ms, into a sink that plays
nowhere, so without a card's or a headset's own delay, `job 116620`). On a
Windows host it is about 40 ms more (**inferred** from the two waits in QEMU). A
player shows each frame that much before its sound. Telling it the true figure
needs a guest component of ours that reports it
([known-issues.md](known-issues.md), "Sound comes after video").

### x86-64 macOS guests: the CPU model

`reims-ctl` gives a new VM `Skylake-Client-noTSX-IBRS`. Under KVM the model
sets only what CPUID reports; with `check`, QEMU drops a feature the host
lacks and warns once per vCPU. A VM keeps the model it was made with in its
`vm.toml` (`cpu_model` and `cpu_flags` under `[q35]`; VMs `reims-ctl` made
before 2026-10-12 have `Haswell-noTSX`): edit them there, or remove both for
the default, and the VM runs the new model from its next start.

- **Haswell-noTSX** is model 60, stepping 1. XNU panics on model 60 below
  stepping 3 ("Haswell pre-C0 steppings are not supported",
  `osfmk/i386/machine_check.c`, read from code). It boots only behind an
  OpenCore that replaces CPUID leaf 1 (`Kernel > Emulate > Cpuid1Data`):
  reims-util's image sets `0x00050654`, Skylake-SP stepping 4, unless made
  with `--no-cpuid-spoof` (read from code), so its guests see model 85 under
  any `-cpu`.
- **Cascadelake-Server** (v1) adds TSX, which no host here has, and AVX-512,
  which Intel's hybrid parts (12th generation on) lack. On an AMD host with
  AVX-512 the guest gets it, and XNU saves its registers at Intel's XSAVE
  offsets only (`fp_avx512_offset`, `osfmk/i386/fpu.c`, read from code).
- **Skylake-Client-noTSX-IBRS** is model 94, which XNU knows, so it boots
  with or without the leaf 1 spoof; it is Haswell plus RDSEED, ADX, SMAP,
  XSAVEC, PREFETCHW and IBRS, with no AVX-512.

**Measured** under KVM: on a Ryzen 7 7840HS (Zen 4) every model above lacks
only `pcid` (and Cascadelake-Server its TSX), and on a Core i9-13900H
Haswell-noTSX and Skylake-Client-noTSX-IBRS lack nothing. Behind the leaf 1
spoof a guest reports model 85 stepping 4 and `hw.cpufamily` `0x37fc219f`
(Skylake) under any of them. On the Ryzen a Cascadelake-Server guest, whose XNU
saves AVX-512 registers at Intel's offsets, loses `k3` over a signal handler.

**Unknown**: a boot behind an OpenCore that leaves leaf 1 as it is.

**A CPU without AVX2** boots no macOS from 13 on: the kernel starts and mounts
the system, launchd cannot load `/usr/lib/libSystem.B.dylib` ("no dyld
cache"), the kernel panics, "initproc failed to start", and the VM restarts
about every 25 s (**measured** 2026-12-03 on macOS 13.7.8, 14.8.9, 15.8.2 and
26.7.2 under KVM, with AVX2 hidden). reims-ctl refuses to make an x86-64 VM of
macOS 13 or later on such a host (`AVX2_FROM_MACOS` in
`crates/reims-ctl/src/host.rs`); no macOS before 13 was booted without AVX2.

On a host whose CPU lacks AVX2, a VM on reims-ctl's model gets a line that
names no model the host's CPU is not and no feature it lacks
(`model_without_avx2` in `crates/reims-ctl/src/host.rs`): the newest of
`IvyBridge`, `SandyBridge`, `Westmere` and `Nehalem` whose features the
host has, `-IBRS` where it has IBRS; `+` each feature of
`Skylake-Client-noTSX-IBRS` that the host has and that model lacks; and the
VM's flags without reims-ctl's own whose feature the host lacks. On an Ivy
Bridge-EP Xeon whose brand string is BRAND that is
`IvyBridge-IBRS,kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on,model-id=BRAND,+pcid,+ssse3,+sse4.2,+popcnt,+avx,+aes,+xsave,+xsaveopt,check`.
The guest's feature bits are those `Skylake-Client-noTSX-IBRS` gave it
there, where QEMU dropped what the host lacks with `check`'s warnings, but
for KVM's own x2APIC, TSC deadline timer and ARAT on a CPU whose CPUID
lacks them. An AMD CPU gets the Intel model whose features it has, since no
Mac has an AMD CPU.

**AVX-512 state on hosts with AVX-512.** A Zen 4 core runs
a thread's code from its decoders, its op cache unused, while the thread's
XCR0 leaves the AVX-512 state components (opmask, ZMM_Hi256 and Hi16_ZMM,
bits 5 to 7) off. XNU runs every thread at XCR0 0x7 until the thread takes
a #UD on an EVEX or VEX instruction, its on-demand promotion
(`osfmk/i386/fpu.c`, read from code), and the model has no AVX-512, so
all of a guest's code ran without the op cache. Two pieces turn the
components on, with no AVX-512 for apps:
- QEMU's `x-avx512-xstate` CPU property (vendor/qemu `c3e40185`) lists
  components 5 to 7 in CPUID leaf 0xD whatever leaf 7 says. XNU then takes
  AVX-512 state from leaf 0xD, and its capability bits still say no
  AVX-512, since they need leaf 7's as well (`commpage.c`, read from code):
  `hw.optional.avx512f` reads 0.
- RgfxGate's xstate route (`guest/rgfxgate/src/RgfxGateXstate.cpp`)
  promotes each user thread to AVX-512 state at its first FP use after a
  switch (XNU's `fpnoextflt`), and, where leaf 0xD's offsets are not
  Intel's, copies a thread's own AVX-512 state at the offsets leaf 0xD
  gives ([lessons.md](lessons.md), "XNU copies AVX-512 state at
  Intel's offsets"). Another thread's AVX-512 state is refused there with
  `KERN_FAILURE`. Graft's log (`ioreg -l -w0 -d1 | grep -o 'xstate: [^"]*'`
  in the guest) has one line for what was installed or why nothing was,
  and counts promotions at 1, 10, 100 and so on.

`reims-ctl` adds `x-avx512-xstate=on` to `-cpu`, after `vmx=on` and before
the VM's `cpu_flags`, only where all of these hold (`qemu::avx512_xstate`):
- the accelerator is KVM or WHPX;
- the host's XCR0 has bits 5 to 7 (`host::avx512_xstate_offsets`, on x86-64
  Linux and Windows, which also reads where the host's own leaf 0xD puts
  components 5 to 7: a Zen 4 core's are 832, 896 and 1408, Intel's 1088, 1152
  and 1664). Either layout qualifies. On Intel's, XNU's own copy is right, and
  the gain is unmeasured: no host measured below has that layout;
- the VM is on reims-vgpu graphics and its OpenCore image holds this
  `reims-ctl`'s kexts, since without the route XNU's own promotion copies
  the state at Intel's offsets;
- the QEMU it runs lists the property (`-device qemu64-x86_64-cpu,help`),
  since an install with `--skip-qemu` keeps an older QEMU, which would
  refuse it.

There is no vendor or model check. Everywhere else (hosts without AVX-512
state, macOS and TCG) the command is the same byte for byte.
`x-avx512-xstate=off` at the end of a VM's `cpu_flags` turns it off for
that VM, since QEMU applies `name=value` flags in order. A guest on a
DEVELOPMENT or DEBUG kernel (a KDK's) on an AMD host needs that: such a
kernel asserts at boot that leaf 0xD's size is Intel's 2688 bytes, and
with AMD's layout it is 2432, where an Intel host's is 2688 (`fpu.c`, read
from code; release kernels compile the assert out and size the save area
as Intel's, which holds AMD's).

**Measured** on Zen 4 hosts under KVM (2026-11-21), on macOS 11.7.11 to 26.7.2:
- The op cache gave 99.6% of `md5 -t`'s uops in the guest with the route, and
  0.1% without it. On a Core i9-13900H it does not depend on XCR0.
- Every user thread of a 60 s load ran at XCR0 0xe7, `hw.optional.avx512f` read
  0, and a thread that runs AVX-512 without checking the feature kept its
  registers across a signal handler. Without the copy it lost k3.
- Geekbench 7.1.0's CPU benchmark on the 26.7.2 guest came out 10.9% higher on
  one core and 9.6% on eight. Its Metal compute benchmark and a render on the
  CPU did not change.

Under WHPX the route and the property worked on a Ryzen 7 8845H with Windows
11 and a macOS 26.7.3 guest (**cited**: pull request 245), on a command other
than reims-ctl's own.

**Unknown**: the gain on Zen 5, on Intel hosts with AVX-512 and under WHPX,
where nothing was timed; and macOS 11 to 15 under WHPX.

**Host cryptographic extensions.** On a VM that stays on
`Skylake-Client-noTSX-IBRS`, `reims-ctl` adds `sha-ni=on`, `vaes=on` and
`vpclmulqdq=on` to `-cpu` where the host's CPUID has them
(`host::host_crypto_features`). It adds `vaes` only where the host also has
AES and AVX, and `vpclmulqdq` only where it also has PCLMULQDQ and AVX:
each is the wide form of that instruction, and `check` takes AES,
PCLMULQDQ or AVX from the guest where the host lacks it. They come after
`vmx=on` and `x-avx512-xstate=on` where those are added, and before
`model-id=` and the VM's `cpu_flags`, as `name=value` flags, so a VM's
`<feature>=off` or `-<feature>` in `cpu_flags` turns one off. A host
without them gets none of them, and so does a VM on another model. None
adds XSAVE state: SHA-NI works on the XMM registers, and the VEX forms of
VAES and VPCLMULQDQ on YMM, which AVX's state already holds.

**Measured**: the guest's `machdep.cpu.leaf7_features` lists `SHA VAES
VPCLMULQDQ` on macOS 26.7.2 (a Ryzen 7 7840HS and a Core i9-13900H) and
11.7.11 (the Ryzen), QEMU warns of none of them, and a saved VM is as long with
them as without. Under WHPX on a Ryzen 7 8845H, OpenSSL's `sha256` ran at 2.3
GB/s on one thread with them and 0.7 without (**cited**: the change's author).

**Unknown**: macOS 12 to 15 with the three, and an Intel host under WHPX.

### x86-64 macOS guests: VMX

`reims-ctl` adds `vmx=on` to `-cpu` where the host's KVM offers VMX to guests:
`kvm_intel` is loaded and its `nested` parameter
(`/sys/module/kvm_intel/parameters/nested`) reads `Y` or `1`, Linux's
default since 4.20. With it the guest's Hypervisor.framework works, so the
guest can run VMs of its own (Docker, UTM). AMD's KVM offers SVM instead,
which macOS does not drive, so there the command is unchanged and `check`
has nothing to drop. QEMU's CPU models leave VMX off, though they
carry its capability MSRs for when it is on. A VM's `-vmx` or `vmx=off` in
`cpu_flags` takes it away: QEMU applies `name=value` flags in order, as
global properties when the vCPU is made, and `+` and `-` ones after them,
at realize (`x86_cpu_parse_featurestr`, `x86_cpu_expand_features`, read
from code). A `+vmx` would outlive a `vmx=off`, the form QEMU's own docs
show, with only a warning of an ambiguous model string.

**Measured** on a Core i9-13900H host (`nested` Y) with an x86-64 macOS
26.6.1 guest: QEMU warns of no missing feature under `check`, the vCPU has
`vmx`, `vmx-ept` and `vmx-unrestricted-guest` (QMP `qom-get`), and the guest
reaches its desktop reading `kern.hv_support: 1`, with `VMX` in
`machdep.cpu.features`. A paused QEMU on Skylake-Client-noTSX-IBRS gives the
vCPU `vmx` with `vmx=on` and with `vmx=on,+ssse3`, and none with
`vmx=on,vmx=off` or `vmx=on,-vmx`, with no warning.

**Unknown**: a VM run inside the guest.

### x86-64 macOS guests: the default vCPU count

A VM that `reims-ctl create` (or the create form) gets no count for has
the vCPUs of `default_layout` (`crates/reims-ctl/src/create.rs`), written into
its `vm.toml` at create; an explicit count (`--cpus`, `reims-ctl set`) is kept
as given.

- **A host whose cores are of one kind**: one for each core, at least 2 and
  at most 8. Where each core runs two threads and reims-ctl may run on them
  all, one for each thread of at most 8 cores, so 16 on 8 cores. An arm64
  VM, whose code such a host translates, has one for each core, and so has
  any VM on a Windows host.
- **An x86-64 host that lists efficiency cores beside others**, a hybrid
  Intel CPU: its performance cores plus half its efficiency cores, at least 2
  and at most 16. Linux and Windows both list them; the count was measured on
  Linux alone. An arm64 VM, whose code is translated there, has one for each
  performance core, but 6 where those are fewer, and never more than an
  x86-64 VM: 6 on 6 and 8 cores, 8 on 8 and 16, and 6 on 4 and 8.
- **Every other host**: half its logical CPUs, at least 2 and at most 8.
  That is a Mac, an arm64 Linux host, and one whose cores do not read.

Whatever its count, a VM gets at most as many vCPUs as there are CPUs
reims-ctl may run on (`vm_cpus` and `host_cpus`, `create.rs`): on Linux
those of its affinity mask, fewer where its cgroup's CPU quota allows
fewer; on Windows those of its process's affinity mask; on a Mac the online
CPUs. The start prints one line, `mac: the VM asks for 16 vCPUs; this host
gives reims-ctl 7 threads, so it gets 7`, and the VM's `vm.toml` keeps the
count it asks for.

**The layout** of an x86-64 VM is worked out at each start (`cpu_layout`):
an even count above the cores of a host that runs two threads on each is
`-smp 16,sockets=1,cores=8,threads=2`, and any other count has a core for
each vCPU, `-smp 8,sockets=1,cores=8,threads=1`. A VM made before, or given
a count, keeps that count. No vCPU is tied to a thread of the host.

`threads_per_core` in `vm.toml`, 1 or 2, is the layout on every host
instead: with 2, `cpus` is twice the cores, and an odd count is refused. The
forms ask for "CPU cores" and "Threads per core", and `--threads-per-core`
of `create` and `set` gives it beside `--cpus`, the total; `set` without
`--cpus` keeps the cores. It is saved only where someone chose it, or where
the count alone would be laid out in another way, as a new VM's 16 on a host
of 16 cores of two threads. The forms start at 2 on a Linux host whose cores
are of one kind and run two threads each, and at 1 on any other.

Measured 2026-12-26 on a Ryzen 7 7840HS (8 cores, 16 threads) under its
Radeon 780M, macOS 26.7.2, 8 GiB, the host otherwise idle and its threads all
open to QEMU, two boots at 8 vCPUs and two at 16 as 8 cores of two threads,
alternated. Work is in units a second; the late frames are the host's gaps
over 25 ms in a scene of 10 s beside the integers on every guest CPU:

| | 8 vCPUs | 16 vCPUs |
|---|---|---|
| integers on every CPU | 1,974, 1,950 | 2,278, 2,286 |
| `bzip2` on every CPU | 135, 130 | 182, 181 |
| integers beside a scrolling page | 1,879, 1,792 | 2,257, 2,223 |
| integers beside a 1080p60 movie | 1,915, 1,581 | 2,273, 2,286 |
| integers beside a WebGL scene | 1,910, 1,774 | 2,245, 2,260 |
| integers on one CPU | 273, 270 | 268, 269 |
| Dock, s | 16.5, 20.2 | 19.2, 20.9 |
| late frames: scroll, movie, WebGL | 12, 0, 9; 7, 0, 2 | 2, 0, 1; 5, 0, 1 |

The scenes alone ran at 60 a second with no late frame at either count. Beside
the WebGL scene the slowest 1 % of frames took 6.8 ms from ready to shown at
16 and 1.9 at 8, and beside the movie one frame of 710 was dropped in one boot
at 16. As 16 cores of one thread the guest did the same work as with 8 of two,
in two boots (2,283 and 2,257, `bzip2` 183 and 181). Not measured: other
counts of cores with two threads, a hybrid Intel CPU's second threads, and
vCPUs tied to the host's threads.

Measured 2026-12-26 on Windows with WHPX, on a Core i7-8700B (6 cores, 12
threads) under its UHD Graphics 630, macOS 26.7.2, two boots at 6 vCPUs and two
at 12 as 6 cores of two threads, in the order 6, 12, 12, 6. The late frames are
the host's gaps over 25 ms in a scene of 10 s:

| | 6 vCPUs | 12 vCPUs |
|---|---|---|
| integers on every CPU | 722, 688 | 880, 878 |
| `bzip2` on every CPU | 52, 57 | 74, 70 |
| integers on one CPU | 196, 178 | 195, 157 |
| integers beside a scrolling page | 631, 591 | 598, 835 |
| the page's shows a second | 55, 58 | 46, 52 |
| its late frames | 42, 14 | 126, 93 |
| integers beside a WebGL scene | 519, 667 | 861, 887 |
| the scene's shows a second | 38, 34 | 37, 35 |
| Dock, s | 72, 58 | 39, 36 |

The page's frames came later at 12 in both boots, so a new VM on Windows has a
vCPU for each core, and two threads a core only where someone picks them.

Measured 2026-12-23 on a Ryzen 9 7940HS (8 cores) under its Radeon 780M,
macOS 26.7.2, three boots at each count, the first of them cold, with QEMU
and the host's compositor kept to one thread of 4 or of 6 cores. The work is
that of every guest CPU busy, in units a second, alone and beside a page
that scrolls for 10 s at 60 a second; the late frames are the host's gaps
over 25 ms during that scroll. Medians, and each boot's time to the Dock:

| cores | vCPUs | work | work beside the scroll | Dock, s | late frames |
|---|---|---|---|---|---|
| 4 | 2 | 533 | 463 | 27.5, 28.8, 34.5 | 36 |
| 4 | 3 | 762 | 682 | 16.9, 24.9, 21.1 | 11 |
| 4 | 4 | 1,043 | 937 | 20.0, 20.4, 20.4 | 20 |
| 6 | 3 | 805 | 719 | 19.0, 21.2, 26.8 | 8 |
| 6 | 4 | 1,073 | 977 | 18.0, 19.8, 19.9 | 23 |
| 6 | 6 | 1,533 | 1,412 | 18.8, 17.4, 17.9 | 7 |

One CPU's work (262 to 276) and the scroll alone were the same at each count.

Measured 2026-12-14 on a Core Ultra 9 275HX (8 performance and 16
efficiency cores, no SMT), macOS 26.7.2, two cold boots at each of 8, 12 and
16 vCPUs: Geekbench 7.1.0's multi-core workloads ran 1.14 times as fast at
16 as at 8 and 1.10 times at 12, its single-core ones the same, and eight
workers piping to `md5` ran 8,080, 6,340 and 4,740 MiB/s at 16, 12 and 8.
Unigine Heaven's present intervals were no worse at 16. What ran slower at
16, and which counts are extrapolated, is in `default_layout`'s comment.

The arm64 VM's count was measured on one laptop CPU of the 13th generation,
of 6 performance and 8 efficiency cores, with its Iris Xe: an arm64 macOS 27.3,
one or two starts at each count. The VM's CPUs were emulated by
[Rootstock](https://github.com/steelbrain/rootstock), an ARM translator in
beta, under QEMU. An arm64 VM that runs on TCG has the same count, which was not
measured there. A late frame is a gap over 25 ms:

| | 6 vCPUs | 10 vCPUs | 14 vCPUs |
|---|---|---|---|
| a window dragged for 12 s, late frames, median | 7.5 | 31 | 27.5 |
| a page scrolled while another loads, late frames | 37 | 75 | |
| its longest gap, ms | 41 | 55 | |
| five pages, until drawn, s | 17.8 | 18.4 | |
| four programs, each opened twice, s | 43.1 | 48.6 | |
| 280 short programs side by side, s | 3.15 | 2.44 | |
| the same on a host with every CPU busy, s | 13.9 | 9.2 | |

In the drags the performance cores ran at 3.40 GHz with 6 vCPUs and at 3.13
with 10. So 10 did work spread over all its vCPUs in 0.66 to 0.77 of the time,
and 6 kept the windows smoother. For TCG the count is extrapolated, as every
other shape's is. The 6 below which it does not go is a choice, not measured.

### x86-64 macOS guests: About This Mac

About This Mac, Settings' About and System Information take an x86-64
guest's processor family and memory from the SMBIOS tables OpenCore makes
(reims-util's images: PlatformInfo `Automatic`, `UpdateSMBIOSMode`
`Create`), not from CPUID's brand string.

- **The processor's name** is macOS's own, made from two values: SMBIOS type
  131, Apple's processor-type code, whose high byte is the family, and the
  core count `machdep.cpu.core_count` reads, which with QEMU's CPU and
  `-smp N,sockets=1,cores=N,threads=1` is N rounded up to a power of two;
  with two threads a core it is the cores that are rounded, so 16 vCPUs on 8
  cores of two threads are 8 cores.
  The name is the count before the family, "Quad-Core Intel Core i7", where
  Apple's table of names (AppleSystemInfo's `Processors.loctable`) has that
  pair, and "Unknown" where it has not:

  | family, type 131's high byte | cores Apple names | cores of a guest with a name |
  |---|---|---|
  | Core i3, 0x09 | 2, 4 | 2 to 4 |
  | Core i5, 0x06; Core i7, 0x07 | 2, 4, 6, 8 | 2 to 8 |
  | Core i9, 0x10 | 6, 8, 10 | 5 to 8 |
  | Xeon, 0x05 | 1, 2, 4, 6 | 1 to 4 |
  | Xeon W, 0x0F | 8, 10, 12, 14, 16, 18, 24, 28 | 5 to 16 |

  System Information's "Total Number of Cores" is N itself, from type 4,
  which QEMU writes from `-smp`'s cores.

  OpenCore always writes type 131 itself (`CreateAppleProcessorType`),
  dropping any QEMU gives, from PlatformInfo's `ProcessorType`. reims-util
  leaves that at 0, automatic, which with QEMU's
  Skylake-Client-noTSX-IBRS comes out as 0x0905, Core i3, on every host.
  So `reims-ctl` writes the host's own family into the image at each start,
  and Xeon W for a VM of 9 to 16 cores, the one family the table names at 16
  cores (`crates/reims-ctl/src/processor.rs`). It also gives the guest's CPU
  the host's brand string, `-cpu ...,model-id=`, which
  `machdep.cpu.brand_string` reads and nothing in these panes; the CPU's
  model and features stay QEMU's.
- **The memory** shows its size, speed and kind from type 17. OpenCore
  copies its Memory Type, Speed and Configured Memory Speed from QEMU's,
  and QEMU writes 0 and 7 ("RAM") unless told otherwise. `reims-ctl` gives
  `-smbios type=17,speed=2666,memory_type=26`: 2666 MHz DDR4, the RAM of
  both Macs a VM presents, iMac20,1 and iMacPro1,1 (OpenCore's model
  database).
- **Whether the memory has ECC**, System Information's "ECC", is type 16's
  Memory Error Correction, which OpenCore copies from QEMU's, and QEMU
  writes 6, multi-bit ECC, unless told otherwise: "ECC: Enabled". `reims-ctl`
  gives `-smbios type=16,error_correction=` the presented Mac's: 3, none, for
  an iMac20,1, and 6 for an iMacPro1,1. The memory's part number stays
  OpenCore's "Unknown", which it shows for QEMU's empty one: a real module's
  part number would be a false answer.
- **The memory slots**, System Information's list under "Memory Slots", are
  type 17's devices, which OpenCore copies from QEMU's. QEMU makes only the
  devices RAM fills, one on current machines. `reims-ctl` gives `-smbios
  type=17,...,slots=4,form_factor=13` for an iMac20,1, which has four
  SO-DIMM slots: the guest lists DIMM 0 with the VM's RAM and DIMM 1 to 3 as
  "Empty". It gives nothing for an iMacPro1,1, whose slots it does not know.

`memory_type`, `error_correction`, `slots` and `form_factor` are
vendor/qemu's options: `reims-ctl` asks each QEMU binary once whether it
takes them (`-smbios type=17,memory_type=26 -version`), and another QEMU's
guest keeps QEMU's values. It reads the model from the image's PlatformInfo
at each start (`crates/reims-ctl/src/reims_util.rs`).

**Measured** 2026-12-02 and 12-14 with macOS 26.7.2 guests (iMac20,1) on a
Ryzen 7 7840HS, a Core i9-13900H and a Core Ultra 9 275HX, from
`system_profiler SPHardwareDataType SPMemoryDataType`, `sysctl` and the
guest's SMBIOS: the names above at 3 to 10 and 16 vCPUs, "8-Core Intel Core
i7" on the Ryzen 7, "8-Core Intel Core i9" on the Core i9 and "16-Core Intel
Xeon W" at 10 and 16, and the memory as 2666 MHz DDR4 in four slots with ECC
"Disabled".
### x86-64 macOS guests: the SMC

An x86-64 guest's SMC is QEMU's `isa-applesmc`: `reims-ctl` gives every
q35 VM one, with Apple's key, and reims-util's OpenCore images carry no
VirtualSMC. It has six keys, `REV `, `OSK0`, `OSK1`, `NATJ`, `MSSP` and
`MSSD`, and takes two commands at its I/O ports (0x300, 0x304 and the
result at 0x31e):
- READ (0x10): a key and a length byte; a key it lacks gets 0x84.
- GET_KEY_BY_INDEX (0x12): a big-endian index of 4 bytes, with no length
  byte, answered with a key's name. It lists `MSSD`, `MSSP`, `NATJ` and
  `REV `, in the order of their names, without `OSK0` and `OSK1`, which a
  Mac finds by name only, and answers 0xb8 from index 4. It has no
  `#KEY`.

Every other command gets 0x82 (bad command), GET_KEY_TYPE (0x13) and WRITE
(0x11) among them. Upstream's device, at the release vendor/qemu stands on
(11.2.0), answers READ alone, and 0x82 to the rest (read from code).
macOS 15.4 and later list the SMC's keys at boot: PerfPowerServices'
`-[PLSMCMetricsAgent getAllKeys]` calls `SMCGetKeyFromIndex` for index
after index until it gets 0xb8, so on upstream's device the walk never
ends, and PerfPowerServices runs a vCPU at 100% for as long as the guest
runs. VirtualSMC 1.3.6 fixed the same walk on its side by answering 0xb8
past the last key
([acidanthera/bugtracker#2480](https://github.com/acidanthera/bugtracker/issues/2480)).
GET_KEY_TYPE and WRITE stay refused: macOS gives each refusal up at once,
and answering them changes nothing PerfPowerServices does (below).

**Measured** with the x86-64 macOS 26.6.1 guest (25G76) behind reims-util's
OpenCore on a Ryzen 7 7840HS host, the guest's port I/O counted with
bpftrace on KVM's `kvm_pio` tracepoint. On upstream's device, from about
30 s after boot, the guest sends about 22,000 GET_KEY_BY_INDEX a second,
PerfPowerServices runs at 100% in `getAllKeys`, and QEMU takes 119% of a
host core with the desktop idle. On vendor/qemu's, each boot walks the
index once or twice, each walk ending at 0xb8, the SMC sees no I/O once the
guest is idle, and QEMU takes 15% to 25% of a host core once the guest's
daemons have settled. The guest sends GET_KEY_TYPE about 60 times a boot
and WRITE a few times at boot and shutdown, and gives each refusal up after
four status reads; a device that answered them, and had `#KEY`, changed
nothing PerfPowerServices does, and the guest never read `#KEY`. macOS
sends no length byte after GET_KEY_BY_INDEX's index, nor after
GET_KEY_TYPE's key: a device that waits for one leaves AppleSMC reading the
status port about 33,000 times a second until its timeout.

### x86-64 macOS guests: the disk on NVMe

A VM reims-ctl makes has its system disk on QEMU's `nvme` device of its own
at slot 10. A VM whose settings choose SATA (`disk_controller = "ahci"`) has
it on ICH9's AHCI controller, and so has one whose settings name no
controller while an installer is attached, as an install in progress and
OpenCore's saved boot entry find the disk by its SATA path; its first start
without one moves it to NVMe (`crates/reims-ctl/src/runtime.rs`, `prepare`).
An older reims-ctl that saves the settings drops `disk_controller = "ahci"`,
which it took for the default, so after such a save a VM set to SATA moves at
its next start. The drive and device of a qcow2 image of version 3, as every
disk reims-ctl makes is, are:

```sh
-drive id=disk,if=none,format=qcow2,file=disk.qcow2,l2-cache-size=32M,discard=unmap,discard-no-unref=on \
-device nvme,drive=disk,serial=reims-ctl,addr=0xa,read-ahead=disk.starts
```

The guest's TRIMs (NVMe's Dataset Management deallocations) reach the image,
which keeps each whole cluster they cover in its place, its L2 entry marked
to read as zeros and its refcount as it was, and QEMU punches the cluster's
range out of the image's file (`fallocate`'s `PUNCH_HOLE` on Linux,
`FSCTL_SET_ZERO_DATA` on Windows, which both keep the file's length): the host
gets the space back, and the guest's next write there lands in the same
cluster. A whole cluster the guest TRIMs then reads as zeros, as the namespace
tells the guest a deallocated block does (its DLFEAT, `hw/nvme/ns.c`), where
without the option it read what it held. A TRIM of part of a cluster changes
nothing and reads as before (`qcow2_co_pdiscard`). For an image of version 2,
which QEMU refuses with `discard-no-unref` (`block/qcow2.c`), the drive has
neither option and drops the guest's TRIMs:

```sh
-drive id=disk,if=none,format=qcow2,file=disk.qcow2,l2-cache-size=32M \
-device nvme,drive=disk,serial=reims-ctl,addr=0xa,read-ahead=disk.starts
```

QEMU frees at most 8 MiB of a TRIM at a time (`QCOW2_MAX_FREED_AT_ONCE`,
`block/qcow2.h`), so the guest's reads and writes go on beside a large one.
**Measured** on 2026-12-23 beside two TRIMs of 2 GiB, the longest wait of a
read or write:
- on an NVMe SSD under btrfs, over clusters scattered in the image's file, 2.5 s
  before that limit and 15 ms with it, a read's 5 ms;
- on a bcachefs volume of an NVMe SSD and an iSCSI drive, over clusters
  scattered in runs of 1 MiB, 1.5 s and 0.4 s in two rounds before it, and
  0.33 s and 0.16 s with it.

A TRIM ends 10 s after the guest sent it, at the end of the part under way
(`NVME_DSM_MOST_NS`, `hw/nvme/ctrl.c`): the device looks at the time between its
up to 256 ranges, and after each 256 MiB of one. macOS panics when a command has
no answer after 43 s, and on a busy drive a TRIM of up to 2 GiB took longer. The
ranges that are left keep their data and their space, and macOS TRIMs them again
at its next start. So a TRIM has its answer in time where no 256 MiB takes the
host's drive 33 s. Where the image has to make or copy a table for them, that is
up to three saves of the image's file.

A TRIM of clusters that the image has nothing for, in a range that reads as zeros
already, changes nothing in the image (`discard_has_nothing_in`,
`block/qcow2-cluster.c`). It used to make each L2 table that was missing there,
or copy each one an internal snapshot shares, and to save the image's file two or
three times for it with the image's lock held, while the guest's reads and writes
waited. The range below a missing table has to read as zeros too: over a backing
file with old data in it, the table is made as before, since the namespace
promises zeros.

**A host's disk that does not answer.** macOS panics when its disk's command has
no answer after 43 s, and no change to the image's code helps where the host's
drive itself stands still. So once a command has waited 25 s of the guest's time,
the VM stands still (`nvme_stall_check`, `hw/nvme/ctrl.c`), and it goes on by
itself when no command has waited longer. The guest's clocks stop with it: on KVM
its vCPUs' TSCs go on from where they were (`kvm_hold_tsc`,
`target/i386/kvm/kvm.c`), and on WHPX the partition's time is suspended
(`whpx_cpu_update_state`), so macOS counts none of the wait, and the graphics
kext's `RESUMED` has it set its time of day afterwards. Meanwhile:
- the window's title says that this computer's disk does not answer and the VM
  waits, and so do `reims-ctl list`, the interface and `reims-ctl report`. QMP's
  `query-status` says `io-error`, and `query-block` names no failed disk;
- the VM can be ended though the disk never answers. QEMU's own end would wait for
  the disk's requests without a limit (`bdrv_drain_all`). While the VM stands still
  it gives them 10 s more, then says so in its log and ends without them, as if the
  VM's power were cut (`vm_shutdown`, `system/runstate.c`). So a forced stop and the
  window's Turn Off take 10 s. A Turn Off sooner than the 25 s takes 35 s at most;
- a stop with a timeout, 90 s where none is set, waits it out for macOS and then
  takes the 10 s, and the host's shutdown does the same with 30 s. A stop with no
  limit ends at once with an error that names the forced one. A suspend is refused;
- QMP's `stop` keeps the VM from going on by itself, until `cont`, and is answered
  once the disk has answered. A save by QEMU itself holds it until the save's end.

A command that is slow and does end is answered as before: only one that waits
25 s stops the VM, for as long as it takes. With HVF and TCG, and on KVM before
Linux 5.16, which can't move the TSC, the VM does not stand still, and macOS
panics as before. WHPX's part is measured on an Intel host only.

**A save with a command under way.** A save stops the VM, looks for the last time
at which of its memory changed, gives the disk up and then asks the devices for
their state. So the controller finishes its commands in that stop and writes
their answers there (`nvme_settle`, `hw/nvme/ctrl.c`, by
`vm_add_settle_notifier`, `system/runstate.h`), for a VM that `reims-ctl
suspend` paused before too. A TRIM ends after its piece under way, and every
other command runs to its end. In a VM that stands still the controller takes no
new command: the resume does. A write that the full disk of the host holds until
the resume is not waited for, and QEMU refuses the save. A pause alone waits for
the requests that the disk has, as before. QEMU's own controller finishes its
commands only as it saves its state, by when a TRIM of several ranges either had
its answer lost, which the loaded guest waited for, or ended QEMU by an
assertion.

macOS's IONVMeFamily drives it in Recovery and once installed. Disk Utility
names the disk `QEMU NVMe Ctrl Media` there, and `QEMU HARDDISK Media` on
AHCI.

**Measured** with the disk on NVMe: Recovery of macOS 11 to 15 and 26 reaches
its menu, and Disk Utility lists and erases the disk; macOS 26.7.3 installed
onto it; and installed 11.7.11, 12.7.6, 13.7.8, 14.8.9, 15.8.2 and 26.7.2 boot
from it to their desktops (Linux hosts), as does 26.7.2 on a Windows host.
VMs of each release whose settings an older reims-ctl wrote moved at their
first start and booted from NVMe again at the second.

**Against AHCI**, **measured** on 2026-12-05 on a Linux host with a Lexar NM620
under btrfs, macOS 26.7.2, two rounds, NVMe without `discard`:

| | AHCI | NVMe |
|---|---|---|
| QEMU's start to SSH (2026-11-12) | 12.9 to 13.0 s | 9.9 s |
| sequential write, read | 2,211, 2,656 MB/s | 2,385, 2,902 MB/s |
| random reads, depth 1 and 32 | 3,890, 16,834 IOPS | 6,460, 49,376 IOPS |
| random writes, depth 1 and 32 | 7,456, 9,424 IOPS | 27,504, 27,465 IOPS |
| Font Book's first launch | 3.13 s | 2.59 s |

**What tells the controller nothing.** At each interrupt macOS writes both
interrupt mask registers and the completion queue's doorbell, and with MSI-X
the controller needs none of the three at once. On a Linux host KVM notes them
and the vCPU goes on, where each write used to leave the guest for QEMU; the
notes come ahead of the next request's doorbell (`hw/nvme/ctrl.c`,
`nvme_note_doorbells`). On every host, a command that is the only one on its
queue is answered where it ends, without a turn of QEMU's main loop, in which
answers that come together share one interrupt (`nvme_post_cqes_at_once`).
**Measured** on 2026-12-24, one boot of macOS 26.7.2 on a Radeon 780M host,
medians of three rounds. The drives of the first four rows have nothing behind
them (`null-co`), so what is left is the way through the guest and QEMU; those
of the last three are qcow2 images in the host's cache:

| | each write leaves the guest | noted | and an only command answered at once |
|---|---|---|---|
| writes a read at depth 1 takes to QEMU | 4.1 | 1.1 | 1.1 |
| random reads, depth 1 and 32 | 17,725, 63,633 IOPS | 22,223, 68,361 IOPS | 23,710, 67,512 IOPS |
| random writes, depth 1 and 32 | 17,417, 66,569 IOPS | 22,193, 65,855 IOPS | 23,044, 66,825 IOPS |
| sequential reads | 6,065 MiB/s | 7,268 MiB/s | 7,357 MiB/s |
| image: random reads, depth 32 | 59,757 IOPS | 65,153 IOPS | 66,244 IOPS |
| image: random writes, depth 1 and 32 | 13,744, 66,516 IOPS | 16,123, 66,482 IOPS | 16,846, 69,027 IOPS |
| image: sequential reads | 2,955 MiB/s | 3,381 MiB/s | 4,045 MiB/s |

A read at depth 1 with nothing behind the drive takes 56, 45 and 42 us. On
virtio it took 25 us in another boot that day.

**Starting a command in its doorbell's own exit** saved nothing at depth 1 and
lost at depth 32 in that other boot, on images 17 % of the reads and 20 % of the
writes, so a command starts in QEMU's main loop, beside the guest's vCPU.

**The doorbell without QEMU's lock, and 1 MiB a command.** The doorbell that
starts a command used to take QEMU's big lock, which the main loop holds while
it carries out the commands before, so with many commands under way the vCPUs
waited for it at each one. An I/O submission queue's doorbell now leaves the
tail for the main loop and takes no lock (`nvme_sq_doorbell_write`). A command
may move 1 MiB in place of 512 KiB (`mdts`), which is the most macOS sends in
one. **Measured** on 2026-12-24, one boot of macOS 26.7.2 on a Radeon 780M host,
each change by itself against the last column of the table above, medians of
five rounds; the images are in the host's cache:

| | before | the doorbell without the lock | 1 MiB a command | virtio |
|---|---|---|---|---|
| `null-co`: random reads, depth 1 and 32 | 22,606, 73,186 IOPS | 22,927, 109,751 IOPS | 22,616, 73,716 IOPS | 40,225, 145,394 IOPS |
| `null-co`: random writes, depth 1 and 32 | 22,166, 74,102 IOPS | 22,442, 110,118 IOPS | 21,872, 73,664 IOPS | 40,059, 140,165 IOPS |
| `null-co`: sequential reads, writes | 6,138, 6,783 MiB/s | 6,251, 6,969 MiB/s | 10,130, 12,517 MiB/s | 11,630, 14,660 MiB/s |
| image: random reads, depth 1 and 32 | 18,022, 68,441 IOPS | 18,264, 109,326 IOPS | 18,228, 73,104 IOPS | 27,848, 125,304 IOPS |
| image: random writes, depth 1 and 32 | 17,431, 69,978 IOPS | 17,420, 108,338 IOPS | 17,498, 68,682 IOPS | 26,750, 128,659 IOPS |
| image: sequential reads, writes | 4,239, 3,839 MiB/s | 4,156, 3,923 MiB/s | 6,156, 5,161 MiB/s | 6,647, 6,062 MiB/s |

Walking 6,000 small files took as long with both changes as before: 0.87 s cold
and 0.71 s warm, and 0.64 s and 0.50 s on virtio. Mapping a command's neighbouring
pages as one piece gained nothing beyond the rounds' spread in the same boot, as
only a quarter of macOS's pages follow the one before.

**Reads the host has in memory.** QEMU hands each read of an image file to a
worker thread, which copies the data and hands it back. A read of up to 64 KiB
now first asks the kernel for what it has in the page cache, without waiting for
the disk (`raw_read_cached` in `block/file-posix.c`, `preadv2()` with
`RWF_NOWAIT`), and goes to the worker only where the host has not got all of it.
Btrfs, ext4 and XFS answer such a read. Bcachefs and tmpfs refuse it, and so an
image there is read as before, as is one opened with `cache=none`. **Measured**
on 2026-12-24, one boot of macOS 26.7.2 on an Iris Xe host, two NVMe disks on
images on btrfs, one of them with every read handed to a worker; medians of five
to eight rounds:

| | by a worker | from the page cache |
|---|---|---|
| walking 6,000 small files, after the host dropped the image, and again | 0.73, 0.65 s | 0.54, 0.47 s |
| random 4 KiB reads, one at a time, in the host's memory | 24,362 IOPS | 31,033 IOPS |
| the same, just after the host dropped the image | 9,092 IOPS | 11,164 IOPS |
| 32 at a time, in the host's memory | 140,694 IOPS | 140,753 IOPS |

Large files and writes stayed within the rounds' spread.

**Reading ahead of a start.** A macOS that starts reads more than a GiB of its
disk, mostly in small pieces, one after the other, and where the host has none
of the image in its memory, as after the host's own start, the guest waits for
each. So QEMU notes what the guest reads in the 60 s after its first read, in
pieces of 64 KiB, and keeps that list in the file `read-ahead=` names. At the
next start a thread of its own reads the list, in requests of up to 1 MiB and
at most 512 MiB ahead of the guest, into the host's page cache
(`hw/block/read-ahead.c`, `hw/nvme/ns.c`, `hw/block/virtio-blk.c`). It writes
nothing to the image. It ends with the list, or 60 s after the guest's first
read at the latest.

A guest's read stands behind those under way, so how many there are goes by how
long they take (`hw/block/read-ahead-pace.h`): it begins with one, has one more
after one that took 10 ms or less, up to eight, and half as many after one of
25 ms or more. Where a single one takes 25 ms, as on a slow USB drive, the disk
is left to the guest for as long after it. The reading ends for that start once
the host has less than 1 GiB of memory to give (Linux's `MemAvailable`,
Windows's available memory, and on a Mac what is free or holds files), so that
it takes none from other programs and what it reads is still there when the
guest asks.

The list is a hint. One that is missing, damaged or of a disk of another size
is as none. One that no longer fits, as after an update of macOS or with
another disk of the same size in the image's place, costs reads that nobody
uses, at most 512 MiB where the guest reads nothing of it. Each start that
lasts the 60 s writes the list anew, from what it read itself. Only a guest
that read less than half as much as the list names, and less than half of the
list, leaves it as it is: it went into Recovery, say, or did not get far. So
the first start of a VM only makes the list, and later ones gain by it. The
same holds for a VM that was there before reims-ctl gave it one.

reims-ctl gives every VM's system disk on NVMe or virtio, an arm64 VM's too,
the list `disk.starts` in the VM's directory (`starts`,
`crates/reims-ctl/src/runtime.rs`), where QEMU has the option, and no setting
turns it off. It moves and is deleted with that directory, and a restored
snapshot leaves it as it is. QEMU reads ahead only where the disk's reads go
through the page cache. They do, as reims-ctl names no cache mode and QEMU's
own is `writeback`; with `cache=none` there is no list. reims-ctl never sets
`copy-on-read`, with which each read ahead would be written to the image.

**Measured** on 2026-12-27, `reims-ctl start` of macOS 26.7.2 on NVMe,
headless, on a laptop with 24 CPU threads and nothing else running, the image
on an NVMe SSD under btrfs; five rounds, the way that went first changing each
round. Before a cold start the image's files were dropped from the host's
memory, and none of them was left there. Medians, from the command:

| | without | with |
|---|---|---|
| cold: to the login window | 12.1 s (12.0 to 12.4) | 10.5 s (10.4 to 10.6) |
| cold: to SSH | 8.8 s | 6.7 s |
| cold: read from the SSD | 1,437 MiB | 1,203 MiB |
| warm: to the login window | 10.4 s (10.3 to 10.8) | 10.5 s (10.3 to 17.5) |

A cold start was faster in each round, by 1.5 to 2.0 s, which makes it about as
fast as a warm one. The 17.5 s is of one start, where macOS took 6.7 s longer
before it loaded our graphics driver; an earlier run had one of 18.0 s without
the list. The list, a file of 90 KB, named 1,034 MiB, and the guest read
1,033 MiB of it; of its 42,853 reads 26 were not in the list. Gaps of up to 256
KiB are read along, which made it 1,257 MiB, read in 4.5 s. The host's memory
held 1,490 MiB of the image after a cold start with the list and 1,659 MiB after
one without. A slower drive, the disk on virtio and an arm64 VM are not timed.

**The guest's TRIMs**, **measured** on 2026-12-13 on the same SSD, two cold boots
a way, each writing and deleting a 4 GiB file while a 4 KiB write with an
`fsync` every 100 ms timed the guest's disk (a wait as in "Linux hosts: the
guest's disk", here of 300 ms or more):

| the drive | waits after the delete | longest timed write | given back to the host |
|---|---|---|---|
| no `discard` | none | 566, 72 ms | none |
| `discard=unmap` | 8, longest 3.34 s; none | 7.6 s, 119 ms | 3.99 GiB |
| and `discard-no-unref=on`, as reims-ctl gives it | 1, 2, longest 0.65 s | 520, 599 ms | 3.99 GiB |

With `discard=unmap` alone a discard waits for the image file's `fdatasync`
under the image's lock; with both, none did. Without `discard` the image keeps
the space the guest frees, as on AHCI, and the guest's next writes reuse it.

**The free space at a start.** macOS TRIMs all the free space of its volumes
as it starts, which gives back what it freed while QEMU dropped its TRIMs, as
reims-ctl's drive line had it do before 2026-12-13 on Linux hosts and
2026-12-22 on Windows ones: the image can't tell such a range from one in use.
OpenCore can keep macOS from it, with its config.plist's Kernel > Quirks >
SetApfsTrimTimeout at 0, as reims-util's images have it. So each start of a VM
whose TRIMs reach the image writes -1 there in place of a 0
(`trim_at_start`, `crates/reims-ctl/src/opencore.rs`), which leaves macOS as
Apple made it, and leaves any other value as its user set it. Up to macOS 11
macOS ends that TRIM by itself after 10 s; from macOS 12 on OpenCore can only
turn it off (**cited**: OpenCore's Configuration.pdf, 1.0.8).

**Measured** on 2026-12-24, a macOS 26.7.2 guest on a Linux host with an NVMe
SSD under btrfs. Its disk had 4,200 files of 8 MiB and 40,000 of 96 KiB
written with the guest's TRIMs dropped, and 24,275 MiB of them deleted; each
way had four starts, two on fresh copies of that disk and two after them:

| the start | the Dock, after QEMU's start | the image's file | the longest wait of the guest's disk |
|---|---|---|---|
| with the TRIM, the first of a disk | 13, 11 s | 75,587 to 52,498 and to 52,501 MiB | a read of 100 to 200 ms |
| with it, the next | 12, 12 s | as it was | under 20 ms |
| without | 11, 11, 13, 12 s | as it was | under 50 ms |

macOS TRIMmed 37,821 ranges in 0.61 and 0.50 s at the first starts, and as
many in 0.08 s at the next. The space came back between 2.3 and 2.9 s after
QEMU's start, before the desktop.

The same disk on virtio-blk, one start and one after it: the Dock came 15 and
12 s after QEMU's start, and the file went from 75,587 to 52,506 MiB, and to
52,505 at the next. The longest wait of the first start was two reads of 100
to 200 ms, of the next under 20 ms.

macOS 11.7.11 on NVMe, an installed disk that still held freed space, on an
Intel host the same day: 40,289 to 37,151 MiB at the first start, 3 GiB of it
in one step 3 s after QEMU's start, and 37,157 at the next. The Dock came 15
and 14 s after QEMU's start, and no request of the guest's disk took as long as
50 ms. That is well within the 10 s after which macOS 11 stops.

**Unknown**: how NVMe and AHCI compare on a host whose SSD shows no waits
(the Samsung 970 EVO Plus, above); how the three NVMe drives' waits compare
on an image that shares no extents with another file, as a user's does,
where these boots ran on reflink clones; and the waits and the space given
back on a Windows host, where no run has used `discard-no-unref`.

### x86-64 macOS guests: the disk on virtio

A VM whose settings choose virtio has its system disk on QEMU's
`virtio-blk-pci` device of its own at slot 6, with an iothread of its own
(`io0`), which runs the disk's requests and their completions outside QEMU's
main loop. OpenCore's image and the installer stay on AHCI
(`crates/reims-ctl/src/qemu.rs`). A qcow2 image of version 3 takes the
guest's TRIMs as on NVMe (above):

```sh
-object iothread,id=io0 \
-drive id=disk,if=none,format=qcow2,file=disk.qcow2,l2-cache-size=32M,discard=unmap,discard-no-unref=on \
-device virtio-blk-pci,drive=disk,iothread=io0,addr=0x6,read-ahead=disk.starts
```

For a version 2 image the drive has neither option and drops the guest's
TRIMs, as on NVMe. With `discard=unmap` alone a TRIM would free the cluster in
the image, and QEMU could write another block's data into it before the table
that forgot it is in the file: a QEMU killed in between leaves the TRIMmed
block with the other's data.

macOS's AppleVirtIO (`com.apple.driver.AppleVirtIO`) drives it as an
`AppleVirtIOBlockStorageDevice`, a solid-state disk. Disk Utility names the
disk `Apple Inc. VirtIO Block Media`, the name of its IOMedia and
`diskutil info`'s Device / Media Name: virtio-blk has no model for the name
to come from.

**Measured** with installed macOS 26.7.2: with its disk moved from SATA to
virtio it answered SSH 15 s after QEMU started, as on SATA, and presented its
desktop (2026-11-23); its NVRAM still named the disk's SATA path as its boot
device, and with no installer attached OpenCore started macOS from the virtio
disk. On a Lexar NM620 under btrfs (2026-12-13), a 4 GiB file written and
deleted gave 3.98 GiB back to the host, with one wait of 0.49 s after it.

**Measured** on 2026-12-24: installed macOS 11.7.11, 12.7.6, 13.7.8, 14.8.9 and
15.8.2, none of which had been on virtio before, each started from it twice on a
Linux host with a Radeon 780M. Each reached its desktop, its kernel logged no
error of the disk, `diskutil verifyVolume` found the system's volume good and
`qemu-img check` the image. The Dock came 17 to 25 s after QEMU's start at the
first start and 12 to 13 s at the next, where a start on NVMe after them took 10
to 17 s; other jobs ran on the host meanwhile.

The same day macOS's own Recovery of 12, 13, 14 and 15 found and erased an empty
disk on virtio, and 11.7.11 and 26.7.5 installed whole onto one from their
offline installers, in 23 and 30 minutes, the last 4 of them spent waiting at
Setup Assistant; each started again without the installer.
An online install, and 12 to 15 installed whole, were not tried.

A suspended VM comes back on virtio since QEMU's `84f49acb`, which lets
`bdrv_register_buf()` run in a coroutine: virtio-blk registers each new block of
RAM, NVMe and AHCI do not, and the graphics device maps its pool's memory as its
state is loaded. **Measured** with 26.7.2 and 14.8.9: a 2 GiB file read back
whole after the resume, after a kernel panic and after a machine reset, the last
two in the middle of writes, with the volume and the image clean.

On a Windows host an installed 26.7.2 started from virtio once, its Dock 44 s
after QEMU's start, beside a build on the same host.

The two disks side by side, on 2026-12-24: one boot of macOS 26.7.2 on an Iris
Xe host with one NVMe and one virtio disk on images on btrfs, five rounds, the
disk that went first changing each round; the medians, and in how many rounds a
disk was ahead:

| | NVMe | virtio | ahead |
|---|---|---|---|
| walking 6,000 small files, after the host dropped the image | 0.67 s | 0.48 s | virtio, 5 of 5 |
| and again | 0.47 s | 0.38 s | virtio, 5 of 5 |
| 1 GiB read | 585 MiB/s | 725 MiB/s | virtio, 5 of 5 |
| random 4 KiB reads, 32 at a time | 125,058 IOPS | 87,542 IOPS | NVMe, 5 of 5 |
| the same, one at a time | 23,526 IOPS | 45,510 IOPS | virtio, 3 of 5 |

Of the reads one at a time, the disk that went second in a round mostly did
10,000 to 13,000 a second; where each went first, virtio did about 1.9 times
NVMe's. Writes had no clear order. With 32 reads at a time virtio was ahead on
the Radeon host in the table under "x86-64 macOS guests: the disk on NVMe",
before QEMU read from the host's page cache at once; what turned it is not
known.

**Unknown**: how virtio's disk waits on btrfs compare with AHCI's and NVMe's
now that its requests run on an iothread, how virtio's waits with and without
`discard-no-unref` compare on an image that shares no extents with another
file, and how fast virtio is against NVMe on a Windows host.

### x86-64 macOS guests: compacting the disk

At each start, before QEMU opens it, reims-ctl looks at the VM's qcow2
system disk, and compacts it where what the image holds beyond what the
guest uses is at least what it uses: `qemu-img convert` writes a copy beside
it, which is synced and renamed over it. There is no setting.
`crates/reims-ctl/src/compact.rs` says how it decides, which disks it leaves
as they are, and what happens to a copy that fails, is stopped or is left by
a crash.

The look costs a start about 0.7 s for a 57.9 GB image on a network disk
with none of it in the page cache, and 0.04 s with it there (measured).

**Measured** on 2026-12-15, a compaction of a disk that took 113.9 GB and
needed 54.0 GB: 11 min 16 s, about 80 MB written a second.

**Unknown**: what the look costs cold on a local disk. No Windows host has
run a compaction.

### x86-64 macOS guests: VMware SVGA

reims-ctl runs an x86-64 VM with `graphics = "vmware-svga"` on QEMU's VMware
SVGA II in the slot `reims-graphics-pci` takes otherwise, which the
library takes no part in, in QEMU's own window:

```sh
-vga none -device vmware-svga,id=gfx,bus=pcie.0,addr=0x4 -display gtk
```

scripts/install-ctl.sh builds QEMU on Linux with GTK for it, and reims-ctl
refuses to start such a VM on a QEMU whose `-display help` lists no `gtk`,
until `reims-ctl update` builds one.
Where the environment names no Wayland compositor or X server, GTK's window
ends QEMU as it starts, so reims-ctl gives such a VM `-display none` there.
Closing the window ends QEMU at once (`gd_window_close`, `qmp_quit`), with no
question, where closing the library's window asks before it powers the VM off.

**Measured** with a macOS 26.6.1 guest on reims-ctl's command line, on an
RTX 5080 Laptop GPU host:
- OVMF and OpenCore drive the device, and macOS boots to its desktop at
  1280 × 720 on the framebuffer the firmware left, with no GPU acceleration:
  macOS has no driver for the device.
- The window shows the guest's desktop on Plasma's Wayland session. With
  the host's screen idle, KWin sends no frame callbacks, and the window
  keeps its first frame ("Guest has not initialized the display (yet)")
  until the screen wakes.
- QMP's `screendump` and `input-send-event` on device `gfx`, head 0, show
  the display and reach the guest's USB tablet, as `reims-ctl view` uses
  them.

**Measured** on a Windows 11 host (WHPX, QEMU 11.2.0, the release archive's
reims-ctl, QEMU and firmware), an installed macOS 26.7.2, 4 vCPUs and 4 GiB,
one start of each. OpenCore handed over to macOS 5 to 10 s after the start:
with its image and the disk on NVMe, headless and in GTK's window; with its
image on `ich9-ahci`, as in every VM with an installer attached, and the disk
on virtio-blk, headless and in the window; and with both on `ich9-ahci`,
headless. The headless start on NVMe was left to run, and its desktop was up
52 s after the handover.

**Unknown**: what sets the 1280 × 720 mode (OVMF's platform configuration
or OpenCore's `UEFI > Output > Resolution`), whether a larger one fits the
device's default 16 MiB of VRAM, and the window on GNOME or under X11.

### x86-64 macOS guests: a test base whose apps never open

A guest's disk whose user home carries the BSD flag `restricted`
(SF_RESTRICTED, the flag System Integrity Protection guards) boots and
answers SSH, but no sandboxed app opens a window: Safari, Preview and Maps
start and show nothing. The user's containermanagerd cannot make
`~/Library/Containers` or set its ACLs there ("Failed creating working
directories: Operation not permitted", "Failed to create deathrow"),
exits, and launchd starts it again every 10 s, while the apps wait on it.
Nothing of ours takes part: the same disk does this with no kexts of ours
loaded.

The flag comes from the disk's install: an offline install of macOS 13 left
it on the Data volume and on /Users, and what is made in there takes it
([known-issues.md](known-issues.md), "macOS 13 installed with the offline
installer doesn't reach the desktop", which has the repair from Recovery).

Spot it with `ls -lOd ~ ~/Library`: the flags column reads `restricted`
where a user's own directories show `-`. The owner can be right, the user
itself, all the same. With SIP on, nothing clears the flag: `sudo chown -R`
fails with EPERM, and `diskutil resetUserPermissions / 501` reports success
and leaves it.

The repair runs on a copy, never the base. Boot the copy once behind an
OpenCore image with SIP off and no kexts (`reims-util opencore
--disable-sip`; an image with none of the set's kexts in it, reims-ctl
starts the VM on as it is), run `sudo chflags -R norestricted ~` and `sudo
chown -R <user>:staff ~`, and power it off. Then boot it again on its own
image, SIP on, and check that the apps open. SIP's state is in the VM's
NVRAM, not on its disk, so the repaired disk boots with SIP on as before.

**Measured** with a macOS 13.7.8 test base: no window with our kexts or without
them, and after the repair, with SIP on, all three apps opened theirs.

### x86-64 macOS guests: drivers of another build

A guest that boots reims-vgpu's kexts of another build, or this build's
kexts beside an older build's Metal bundle, draws its desktop without Metal.
The library says so in QEMU's log ([api.md](api.md), "The guest drivers'
lines"), and reims-ctl shows it with what to do.

The `guest drivers left` line comes about 72 s after the start: about 11 s to
the kexts' start and the 60 s the device waits, where a healthy kext's next
register access comes at most 65 ms after its read of `VERSION` (**measured**,
macOS 26.7.2). A slow disk does not stop RgfxGate's pass, so a boot that keeps
an older bundle comes from an older RgfxGate. The next start, which makes the
image again, replaces the bundle, and a start killed while it makes the image
leaves the old one as it was.

## Signing

On a Mac, QEMU's build adds entitlements only to an emulator whose target
has HVF (`accel/hvf/entitlements.plist`), which `qemu-system-x86_64` on an
arm64 Mac has not, so the binary carries the linker's ad hoc signature
alone. The library is linked into it statically, so that signature covers
it.

Apple's own GPU task service carries a private entitlement for protected
content, `com.apple.private.ggdsw.GPUProcessProtectedContent`, which only
Apple's signature can carry: a trivial ad hoc binary signed with it is
killed at exec (SIGKILL, exit 137; **measured** on the M3 Max). QEMU's
signature carries none, so Metal makes no protected content for it.

## Booting a guest to check a change

A boot checks what no test can: QEMU's side of the API, and what guests do
with the device's answers (AGENTS.md, "Checking a change"). It is run so
that what it shows is the change's:

- **The boot's job holds its GPU.** A boot runs as a potluck job holding
  the GPU it boots on (`--gpu`), so no test that opens a Metal or Vulkan
  device shares it. A boot whose timings are compared with another's takes
  the whole machine (`--exclusive --hold-line`), since a cold boot compiles
  its pipelines on the CPU and a build beside it would skew them.
- **A guest that restarts by itself fails the boot.** macOS restarts after a
  kernel panic and may then come up, so SSH and the desktop alone pass it.
  QEMU runs with `-action reboot=shutdown`, which ends the VM at the guest's
  restart (a step that restarts it on purpose sets `reboot=reset` over QMP
  first, with `set-action`), and the reason of QEMU's `SHUTDOWN` event tells a
  restart (`guest-reset`) from a power-off (`guest-shutdown`). QEMU's log has a
  line for each reset asked for, `VM reset asked for: guest-reset`, or
  `host-qmp-system-reset` for a QMP client's, and before it one for a vCPU that
  KVM says shut down, as at a triple fault. The panic's text is in the guest's
  NVRAM, the variables `AAPL,PanicInfo0000` on, and `reims-ctl report` puts the
  last one's into its zip as guest-panic.txt.
- **The guest is asked which kext set it runs.** `reims-ctl start` replaces
  the drivers of an OpenCore image that are other builds than its own, so a
  boot with another commit's `reims-ctl` ran the older set and passed. The
  boot pipes the guest's `kextstat -l` to `scripts/internal/loaded_set.py`
  with the set's directory, and fails where that does.
- **Our kext's lines are read with `sudo dmesg`, not `log show`.** What
  ReimsGraphics logs in the guest's kernel reaches the message buffer alone.
  On arm64 macOS 26.6.2, `log show --info --debug` had none of its lines, and
  `dmesg` at the same time had the newest of them (**measured**, 2026-12-27);
  27.0.1 was the same ([lessons.md](lessons.md)). The lines of the unified log
  that name it are others': Graft's, IOPCIFamily's and the HID driver's. The
  buffer is small and wraps, so a long run reads it again and again, and a
  read counts only where it holds some line of the kext's.
- **bluetoothd is asked how often it started.** A boot of five minutes or
  more reads `runs` in the guest's `sudo launchctl print
  system/com.apple.bluetoothd` at its end, and more than 2 fail it. In a VM
  without a Bluetooth adapter it started every 32 s until RgfxGate told it
  that it runs in a VM ([lessons.md](lessons.md)). macOS 12's and 13's never
  asks, and still does it (**measured**, 12.7.4 and 13.7.8), so the check
  counts from macOS 14 on.
- **Copies only.** A boot runs on an APFS clone, a copy or a `snapshot=on`
  overlay of the guest's disk, and a step that changes the guest's state (a
  `defaults write`, an app relaunched with new settings, a file written)
  runs only there; a harness refuses it on a guest's own disk, naming the
  disk. On a persistent disk such a step can leave a fault the guest never
  repairs: an x86-64 macOS 26 guest whose Dock was relaunched with new
  settings while its icon service was failing saved an icon cache of blank
  icons, and its Dock never came back. A damaged disk is copied again from
  its source. Before blaming the guest or the platform for a broken disk,
  read what our own steps did on it.
- **A timing boot runs on a clone.** A boot whose timings are read (a
  frame's gaps, a page load, a stall) runs on a clone of the guest's disk, a
  reflink on Linux (`cp --reflink=always`, the copy `reims-ctl` makes) or an
  APFS clone on a Mac, not on a qcow2 overlay (`qemu-img create -b`, or
  `snapshot=on`). The guest's first write to each 64 KiB cluster of an
  overlay reads the rest of the cluster from the base image, and on a Linux
  host's btrfs `/home` (CachyOS's `compress=zstd:1`) that read is of cold,
  compressed and checksummed data. Measured on the Lexar NM620's host, two
  cold boots of macOS 26.7.2 on each layout of the same disk (2026-11-11,
  jobs 19441 and 19474): the overlay's guest writes took up to
  1.90 and 1.96 s, and the guest's commands waited with none completing for
  100 ms or more 19 and 18 times (8.5 and 4.8 s in all); on the reflink
  clone no write took over 28 ms, and such waits came 6 and 3 times (1.6
  and 0.5 s). The host's SSD took 1.8 to 2.0 s over a single read now and
  then on both layouts; only the overlay put a guest write behind one
  ([lessons.md](lessons.md)).
- **The screen is checked.** Each boot checks a screendump of its desktop:
  the Dock shown, the wallpaper not flat, the menu bar there, and a fixed
  alert's corners and background against a known-good one. A boot can pass
  desktop and SSH checks, frame counts and crash reports with its Dock
  missing. A build someone else will use passes this boot first. Builds
  that differ in what they show are bisected on `snapshot=on` overlays, so
  the disk cannot vary.
- **Guest images come through QEMU**, by QMP `screendump`, never from a
  capture of the host's screen, which reaches into the session of the
  person at the host: a single-instance screen recorder's command line
  attaches to the recorder already running and ends its recording.
- **A control.** A guest that misbehaves boots beside a control that
  changes one thing back (the library of the branch's base, or the last
  good kext set), so the difference is known to be the change's.
- **The steps cover what the change reaches.** A change to pixel formats
  boots to the desktop and plays video in Safari; the window's walk
  (resize, zoom, full screen, minimise, close) runs once for a change to
  the window, not on every boot.
- **A USB device over the host's sleep** has this step alone, where
  `hw/usb/host-libusb.c` changes how QEMU keeps or takes back a device: no
  test makes a host's kernel take one from QEMU. On a Linux host whose USB
  ports lose their power in a sleep to RAM, a guest mounts a stick and leaves
  it idle, and the host sleeps for a minute (`rtcwake -m mem -s 60`). After
  the wake the guest reads a file of the stick it had not read before, the
  stick's disk is not mounted on the host, and the host's kernel log has no
  BUG in `usb_stor_pre_reset`.
- **A pinned microphone unplugged and plugged in again** while a guest
  records takes this step where `audio/pwaudio.c` changes the pin:
  `test-pwaudio` holds what QEMU asks of PipeWire, and not that WirePlumber
  then links the stream. The recording is silent while the microphone is
  away, and has its sound again about a second after it is back.
- **The encoder list, in every boot whose result is kept** of an x86-64
  guest: `encoder_list-x86_64` runs in it once the desktop is up (`make -C
  guest/bundle encoder-list`), with `-n` where the host encodes no HEVC. A
  FAIL is a finding, whatever the change was. It says that a hardware HEVC
  encoder VideoToolbox lists names a GPU: macOS took such an entry in some
  boots and encoded in software in others, about one in seven, so a boot
  that merely encodes can pass by chance. Measured on macOS 26.7.2 with an
  AMD Radeon 780M, five runs in one boot of each: the kext set with the fix
  (5011ded897) was OK in all five, and the set before it failed in four. In
  its first run, right after the login, that one gave no answer within a
  minute; a run without an answer is made again.
- **An app that shows no window**: capture its own log and a `sample` of
  it in the guest before the VM goes down, and before blaming the host.
- **The host is set up as users' are** (AGENTS.md, "Measure what users
  get"). A policy users' hosts carry stays, such as a priority daemon's
  rule for QEMU (ananicy-cpp's nice +9 and low I/O priority on CachyOS). A
  harness's own artifact goes: QEMU started over SSH inherits sshd's
  `SCHED_IDLE` class, and the launch puts it back to `SCHED_OTHER` at nice
  0, as a terminal would.
- **Out of scope**, noted in one line and left: a crash in QEMU's quit or
  teardown after the run's work is done (exit 139), which is QEMU's own,
  and a lone GPU hang the driver reports (an NVIDIA Xid) that the same boot
  run again does not show. A crash while the guest runs is in scope.

**The x86-64 guests** for a check's boots are one of each release: macOS
11.7.11 (20G1443), 12.7.6 (21H1320), 13.7.8 (22H730), 14.8.9 (23J631),
15.8.2 (24H232) and 26.7.2 (25G332), each a `disk.qcow2` with its
`opencore.qcow2` and `OVMF_VARS.fd`, of 8 GiB of RAM. One job that booted
14.8.9 and 15.8.2 in turn, with the device, held `--ram 18`, and their
QEMUs peaked at 11.8 and 16.7 GiB of anonymous and shared memory.

## arm64 guests

arm64 macOS guests run on QEMU's `vmapple` machine, under HVF, KVM, Rootstock or
TCG,
on Ambrosia, our own arm64 firmware, which enters macOS's kernel itself.
Virtualization.framework's firmware, AVPBooter, does not boot on the
machine's layout. `docs/system/arm/vmapple.rst` in `vendor/qemu`
describes the machine and how to run it on Ambrosia.

`reims-ctl start` runs an arm64 VM on that machine as `check-boot.sh` boots
one ("arm64 guests: the boot check of our configuration", below), with:
- the image of Ambrosia's release that `crates/reims-ctl/src/ambrosia.rs`
  pins, 0.1.7, by its zip's and its image's SHA-256. The installer's
  `reims-ctl __record-install` downloads it into the data directory, as an
  update of a prebuilt release does where there is an arm64 VM, and a start
  downloads it where it is missing;
- the device, `reims-graphics-pci`;
- the configuration bundle, loaded at 0x120000000: the device's module,
  which reims-ctl's build makes from `firmware/ambrosia` with clang and the
  Rust toolchain's lld, and the arm64e set in `guest/prebuilt-arm64e`, with
  the VM's own kernel patches added, the `config.cpio` reims-restore writes
  beside its disks. While the VM's first boot is left, the bundle's
  `BootArgs` are `serial=3`, which lowers how often that boot fails by
  chance (crates/reims-restore/docs/design.md, "The Data volume, by
  EACS"), and its serial port goes to a buffer in QEMU's memory, which
  reims-ctl reads for a crash of macOS's at that boot where the host's CPU
  doesn't run the VM, and to `logs/serial.log`, with the VM's logs off too.
  There a panic of macOS's kernel, which resets the VM and so ends QEMU, can be
  read; reims-ctl says it, and a report has it. The log goes once such a boot
  ended well.

While the VM starts, its display shows the Apple logo, which Ambrosia reads
from the VM's own disk, and from the kernel's start the progress bar under
it. Where Ambrosia stops, or the disk keeps no logo, the display shows
Ambrosia's log instead.

Its accelerator is the host's: `hvf,kernel-irqchip=on` on an arm64 Mac,
`kvm` on arm64 Linux, and on x86-64 Linux and Windows `rootstock`, or
`tcg,thread=multi` where Rootstock can't run the VM.
There a start first asks QEMU whether
[Rootstock](https://github.com/steelbrain/rootstock) can run the macOS on the
VM's disk on this CPU (`-machine none -accel rootstock,check=26.6.2`, which
answers with a sentence and its exit status: 0 where it can, 1 where it can't, 2
where nobody has tried that macOS). Where it can, the VM runs on
`-accel rootstock,store=FILE`, FILE being `translated-code` in the VM's directory,
and otherwise on TCG, and the start says why (`crates/reims-ctl/src/engine.rs`).
On Windows Rootstock runs the guest's CPUs on the Windows Hypervisor Platform, and can't
save a VM. Windows gives a VM on AMD's CPUs no TSC deadline timer, so there
Rootstock uses the APIC's other timer. One such PC has been tried, a Ryzen 5 7600
with Windows 11, by a contributor and with 0.1.0-beta.6: macOS 27.3.1 came to its
desktop. Pausing a VM wasn't tried there.
Windows commits the guest's RAM as QEMU starts, and Rootstock's own memory as it
is used, in pieces of 2 MiB and up to 4 GiB: a VM of 6 GiB with macOS 27.3
committed 12.4 GiB at most, 8.7 of it in RAM (measured with an earlier QEMU,
which took more at a time).
KVM runs the guest on the host's CPU, which needs pointer authentication
and the Armv8.1 atomics (`paca`, `pacg` and `atomics` in `/proc/cpuinfo`):
reims-ctl refuses to make or start an arm64 VM on a CPU without them.
A VM on an x86-64 host has no pointer authentication. Rootstock gives it none, and
under TCG reims-ctl gives it `-cpu max,pauth-null=on` ("arm64 guests: pointer authentication",
below).
On Linux the guest's RAM is a shared memfd, allocated whole as QEMU starts
("Linux hosts: guest RAM resident from the start"), and on Windows shared
memory of QEMU's RAM backend (`memory-backend-ram,share=on`), which
reims-vgpu's QEMU makes a pagefile-backed section, as an x86-64 VM's. Under HVF the machine
asks for 40 bits of guest physical address, which macOS's kernel maps (its `TCR_EL1.IPS` is 40
bits, read from xnu's source), or for the host's most where that is fewer; HVF's default is 36, and
the guest reads the size as its `ID_AA64MMFR0_EL1.PARange`. Under KVM the
VM has KVM's largest IPA size, and under TCG the `max` CPU's `PARange` is 52
bits. On Windows an arm64 VM under TCG is much slower
than on an arm64 host. **Unmeasured** by us there: the one run so far is a
contributor's report (PR 203), macOS 27.2.1 (26B131) restored, finished and
booted to its desktop with 4 vCPUs on Windows 11, on an Intel Core
i7-12700H with an RTX 3060 Laptop GPU. `scripts/install-ctl.sh` builds that
`qemu-system-aarch64` with `--enable-gnutls`, since vmapple's AES engine
needs a crypto library, and on a Mac with `--enable-hvf`, signing it with
HVF's entitlement.

Under KVM the VM's bundle also carries `firmware/ambrosia/kvm.plist`'s
`Kernel` > `Patch`, after the VM's own (`crates/reims-ctl/src/prebuilt.rs`).
It has two patches, and the file's comment says what each writes and in which
releases' kernels it was found:
- macOS's kernel sets up each GIC redistributor with a pre-indexed store, which
  neither KVM's in-kernel vGIC nor QEMU completes, so without the patch the
  guest panics early in its boot. A kernel the patch no longer fits stops at
  Ambrosia with `boot failed: Kernel.Patch for com.apple.kernel replaced 0
  matches, not the 1 it requires`.
- The kernel asks the CPU whether it can write to a page, and reads the answer
  without the `isb` that Arm requires between the two. On a Cortex-A720 it then
  reads the answer to the question before, and panics with `Kernel data abort`,
  as when Finder copies an app from a disk image. A kernel the patch no longer
  fits boots without it.

HVF, TCG and Rootstock take the store as it is, and we know of no such panic
there, so their VMs' bundles have neither patch.

The bundle's entries for Graft, ReimsGraphics and RgfxGate are marked
`Early`, which has the kernel register them before user space.
WindowServer waits 30 seconds for the displays, and macOS's checks before it
starts an auxiliary collection's kexts take a second or two under HVF, and
longer than those 30 seconds on an emulated CPU
([graphics-kext/design.md](graphics-kext/design.md), "Displays that come
after WindowServer's wait"). Ambrosia 0.1.5 and earlier stop the boot on the
key, so a VM whose extra QEMU arguments name a firmware (`-bios`) doesn't get
it.

**Measured** 2026-11-23 under KVM on an M1 Pro (10 cores, 32 GB) with
Fedora Asahi Remix 45 (kernel `7.3.4-401.asahi.fc45`, 16 KiB pages; KVM's
IPA size limit 42 bits; Mesa 26.2.7's Honeykrisp), QEMU in a Fedora 45
container that has the host's `/dev/kvm`, `/dev/udmabuf` and `/dev/dri`:
`reims-ctl create macos --ipsw latest --cpus 4 --memory 8G` restored macOS
27.2.1 (26B131), whose first boot made the Data volume within 48 s of QEMU's
start and reset the VM. The next start showed Setup Assistant's first page,
composited on the GPU, 75 s after QEMU started, and the VM was used at its
desktop with no `reims-vgpu: fatal` line. `check-boot.sh -k` has not run: its
guest probes build on a Mac.

Under KVM on an arm64 Linux host whose VM does not answer
`KVM_CAP_ARM_CACHEABLE_PFNMAP_SUPPORTED`, as on the M1 Pro above, KVM
refuses a cacheable mapping of the GPU's own memory (Honeykrisp's) as a
memory slot, so the VM's Shared pool is host memory the GPU imports: QEMU
tells the library so (`pool_host_memory`, docs/api.md "The guest's Shared
pool"). The library's pool blocks are then memfds of its own
that rt imports as dma-bufs (`pool::HostMemoryBlocks`), which QEMU maps into
the guest as it maps the guest's RAM; the device's start line ends `its
blocks are host memory the GPU imports as dma-bufs, ...`, and a GPU that
refuses such an import refuses the device at its start with one line. This
form's known gap: it is built and unit-tested here, and run only by its
contributor, on the M1 Pro above; no lab host is an arm64 Linux host, and its
speed is not measured by us.

### arm64 guests: pointer authentication

An x86-64 CPU has no pointer authentication, and macOS's arm64e code signs or
checks a pointer in almost every function. Under TCG each of those was a call
into QEMU and a hash. So reims-ctl gives an emulated VM `-cpu
max,pauth-null=on` (`engine::args`), a property of vendor/qemu's
arm64 CPUs under TCG: a signed pointer is the pointer itself, and a check
leaves it as it is. The guest reads the same ID registers, `XPAC` still
clears a code's bits, and `PACGA` still computes its code, which macOS's
kernel keeps with a thread's saved registers. What is lost is the
protection: a forged pointer is used, not caught.

On an arm64 host nothing changes. Its VMs run under HVF or KVM on the host's
CPU, with its pointer authentication. Under KVM, read from code: QEMU asks for
it where KVM answers `KVM_CAP_ARM_PTRAUTH_ADDRESS` and
`KVM_CAP_ARM_PTRAUTH_GENERIC`, which it does on a CPU with `paca` and `pacg`,
and the guest's `ID_AA64ISAR1_EL1` then shows the host's. reims-ctl gives an
arm64 host's VM no `-cpu` at all, whatever runs it.

**Measured**: a call that signs its return address and checks it took 74 ns
with QEMU's own signing and 10 ns without, as long as a call that does
neither. Up to the first SSH login macOS 26.6.2 signs or checks 24 million
times in a billion instructions, so signing was about a tenth of its vCPUs'
time there. That is less than one cold boot differs from the next on a host
with other jobs: with and without signing SSH answered after 145 to 340 s.

A saved state of QEMU's says how its guest's pointers were signed, and a QEMU
that loads it goes on that way; one from before the property refuses a state
saved with it (`VM subsection 'cpu/pauth-null' in 'cpu' does not exist`).
reims-ctl keeps the QEMU a VM was suspended on until its next boot.

### arm64 guests: the clock

The guest's counter runs at 24 MHz, as macOS has it on Apple silicon. Under HVF
and KVM it is the CPU's own, and KVM can shift it but not scale it (read from
KVM's interface). Under TCG vendor/qemu works it out from the VM's clock as the
exact product with the frequency (`target/arm/gtimer-count.h`). Upstream QEMU
divides by a period in whole nanoseconds, 41 for 41.67, which makes the guest's
clock 1.6 % fast. The timers are set in nanoseconds, for the first one at which
the counter has reached a timer's value.

On some hosts Linux runs that counter at 1 GHz, on an M3 for one (**reported**,
issue 426), and KVM gives it to the guest so. macOS counts on a Mac's 24 MHz:
- Its sound server asks for realtime threads with a period, a computation and a
  constraint of 1,200 ticks, 50 microseconds at 24 MHz and 1.2 at 1 GHz. The
  kernel takes no computation under 50 microseconds (read from the kernels of 24
  releases, 14.0 to 27.3.1), and each player ends with
  `AudioQueueStart failed (35)`.
- Swift's runtime turns nanoseconds into ticks by a fixed 125/3 on Apple's arm64
  (read from its public source, `DispatchGlobalExecutor.cpp`), so a `Task.sleep`
  ends after a 41st of its time at 1 GHz. imagent and rapportd, which sleep so
  in a loop, never rest: 245 % and 130 % of a CPU (**reported**, issue 426).

So from 0.1.7 on Ambrosia changes the kernel in memory before it starts, where
the counter runs faster than 24 MHz: each of its reads of the counter gives the
count scaled down, each setting of its timer is scaled up, and user space is
told to ask the kernel for the time (Ambrosia's docs/boot-process.md, "A counter
faster than a Mac's"). All of macOS then sees 24 MHz. Where the counter runs at
24 MHz nothing is changed.

**Measured** 2026-12-29 on Rootstock, whose counter can be set to 1 GHz, with
macOS 14.6.1, 26.6.2 and 27.3; we have tried no host that counts at 1 GHz, nor
KVM:

| | unchanged | with Ambrosia's change |
|---|---|---|
| imagent | 245 % of a CPU | at rest |
| a tone of 70 s | no sound | plays in 70.5 to 71.3 s, whole, at its pitch |
| waits of 1 s (`dispatch_after`, `usleep`, `mach_wait_until`) | 1.01 to 1.11 s | 1.00 to 1.07 s |
| the clock over 500 s | | 0.33 ppm off the host's counter |
| 8 threads that read the time for 20 s | | never a step back |
| a `mach_absolute_time` | 16 to 23 ns without the kernel | 0.2 to 0.4 microseconds |

**Reported** by a user on 2026-12-30 (in issue 426), on an arm64 Linux host that
is not an M3, under KVM, whose counter runs at 1 GHz, with macOS 27.3.1 and
Ambrosia 0.1.7, which changed 882 of the kernel's reads and 4 settings of its
timer:
- a tone of 20 s lasts 20.02 s, at its pitch and without gaps, and five minutes
  of sound have no `thread_policy_set failed`;
- imagent and rapportd are at rest;
- a job of Swift's delayed by 2 s runs after 2.1 s, the start of its process
  included;
- `hw.tbfrequency` is 24000000, and a `mach_absolute_time` takes 0.41
  microseconds, 0.04 without the change;
- the kernel no longer panics with "Debugger synch pending", as it did at 1 GHz
  where the busy host kept a vCPU waiting while `spindump` ran.

That host's own kernel carried a patch for KVM that can scale a guest's counter.
It was switched off, and Ambrosia found 1 GHz.

**Reported** by another user on the same day (in issue 426), on an M3 with Linux,
under KVM, with macOS 27.3.1: sound plays, and Activity Monitor
shows no process that uses too much of the CPU.

What stays as it was:
- **A program that reads `CNTVCT_EL0` itself** sees the host's 1 GHz, as
  `CNTFRQ_EL0` tells it: right for one that goes by that register, 41 times too
  much for one that takes 24 MHz or `mach_timebase_info` for its rate. In macOS
  27.3 those with such reads, beside dyld and libsystem, are JavaScriptCore, apsd
  and Rosetta, which read `CNTFRQ_EL0` too, and VFX, CryptexServer and
  SensorAccess (**measured** by a scan of the shared cache, `/usr` and most of
  `/System/Library`).
- **A kernel that isn't built as those of 14.0 to 27.3.1** starts unchanged, with
  sound and waits as before. Ambrosia says why on the serial port, which
  reims-ctl keeps in the VM's serial log on such a host whatever the VM's logs
  are set to, and a start and the VM's page then say so
  (`runtime::counter_warning`).

**Measured** with macOS 26.6.2 on an x86-64 host, network time off, the guest's
clock against the host's over ten minutes: 1.6260 % fast (9.8 s) with upstream's
way, and within 1 ms with this one, one boot each. A display link over a window
that changes at each refresh saw 59.05 refreshes a second of the guest's clock
before, and 60.01 after, for a display of 60 Hz.

QEMU's `qtest/arm-gtimer-test` holds the counter against the machine's real time
clock over an hour, and `unit/test-arm-gtimer` holds the arithmetic.

**Over a stop** the counter stands still for a guest whose kext said that it
sets its clock itself ([graphics-kext/design.md](graphics-kext/design.md), "The
resume"), under every accelerator. For any other guest it counts the stop under
HVF and KVM, as nothing else would put that guest's clock right, and stands still
under TCG, where the clock is then behind. A loaded VM's counter goes on from the
save. `qtest/vmapple-save-test` holds this for both kinds of guest, over a stop,
a reset and a save, on the accelerators the host has.

**Where the host sleeps** with the VM running, the counter of a guest that sets
its clock stands still under HVF, and under TCG on Linux. HVF moves any other
guest's on by the sleep. Under KVM the host's counter runs on through the sleep,
so the guest's clock is right, but its waits have aged by the sleep. TCG on a Mac
is the same, and on Windows where the performance counter counts the sleep. (Read
from the code: no host was put to sleep for it.)

### arm64 guests: held still under HVF

On a Mac QEMU stops the guest's vCPUs while the library lays a texture over an
app's memory ([api.md](api.md), "Holding the guest"), by the gate before
`hv_vcpu_run` (`target/arm/hvf/hvf.c`). **Measured** on 2026-12-29 on an M3 Max,
macOS 27.3 with 4 vCPUs: a program made textures over new memory of 8 MiB, one
after the other, while four threads added to words of it.

| the guest | textures | additions lost without holds | with them |
|---|---|---|---|
| quiet | 200 | 755,329 | 0 |
| four busy loops beside it | 200 | 259,755 | 0 |
| six pauses of the VM meanwhile | 400 | not run | 0 |
| after a restart in the middle of a run | 100 | not run | 0 |

Each texture took one hold, 1.3 ms on average and 2.2 ms at most. The second
with the most had 41, together 55 ms. None was refused and none ran out.

In ordinary use there was no hold at all: none in macOS's start, in two minutes
at the desktop, while a window was dragged about, or while a page moved 36
canvases that it drew anew each frame. Two runs of 12 s each gave the same frames
with holds and without: 60.0 a second in the drag, and on the page 55 of the
window's and 33 to 36 of its own.

### arm64 guests: a fast mouse

A mouse that reports 1000 times a second gives the guest as many moves, and
macOS works through each in several processes. That costs an emulated guest
frames. So reims-ctl gives an emulated VM
`-global usb-vmapple-tablet.move-hold-us=4000`: a move with nothing behind it
waits until 4 ms after the guest's last read, and the moves that come meanwhile
join it, so the guest has at most 250 a second. A press, a release and a scroll
step are never held. reims-ctl asks QEMU for the property first
(`runtime::tablet_holds`), as one without it would end at its start.

While a game holds the pointer, the moves come from the device's own mouse, and
the library joins them alike for a guest under TCG
([graphics-kext/design.md](graphics-kext/design.md), "A pointer for games").

A guest on the host's own CPU keeps every move. **Measured** under HVF with
macOS 26.6.2, 1000 moves a second sent over QMP: without the hold the guest had
935 to 999 a second, and at least 99.87 % of a 120 Hz display's refreshes would
have shown a new place. With it the guest had 230 to 231, with as many
refreshes: nothing gained, and each place is up to 4 ms older.

**A guest that stands still** for a moment finds what the person did meanwhile
in the tablet's queue of 512 reports. Moves join there, and a press and a
release never do. A full queue gives up moves before it drops a click.
`usb-hcd-xhci-test` counts it with 1000 moves, 8 clicks and 20 steps of the
wheel a second, for a guest that then reads once a millisecond:

| stood still | clicks and steps with 16 reports, before | with 512 | read after |
|---|---|---|---|
| 1 s | 2 of 8, 5 of 20 | all | 61 ms |
| 4 s | 2 of 32, 5 of 80 | all | 229 ms |

### arm64 guests: waiting for a lock

macOS's kernel locks wait with a load-exclusive and a `WFE` in a loop, and on
an arm64 CPU the store that frees the lock ends the `WFE`. Upstream QEMU
returns from that `WFE` at once, so a waiting vCPU runs the loop as fast as it
can, each turn through QEMU's main loop: 21 % of all the instructions up to the
first SSH login (counted, one boot of macOS 26.6.2 with 4 vCPUs on a loaded
host). vendor/qemu's `WFE` looks at the lock instead, for up to 2 microseconds,
and returns as soon as it has changed (`watch_exclusive`,
`target/arm/tcg/op_helper.c`). An interrupt ends it as well, and an event is
seen at most 2 microseconds late.

**Measured** with macOS 26.6.2, the two ways in turn in one running VM, on the
same work (starting processes, touching memory, gzip, awk, SQLite, JavaScript).
On a quiet host there is no difference, with 2 vCPUs or with 6: five pairs
each, the watch the quicker in 2 and 3 of them. On a crowded host (load 60 to
90 on 24 threads) it helps: with 2 vCPUs the work took 25 and 28 % less time
(two pairs), and with 6 the guest started 3 to 4 times as many processes a
second in each of three pairs, while the single programs' times went both ways.

### arm64 guests: the network card

An arm64 VM's network card is one `virtio-net-pci` without an option ROM
(`romfile=`), on the user networking an x86-64 VM's card has ("x86-64 macOS
guests: user networking and the ports forwarded into it", above). With
networking off the VM keeps the card, on no backend at all (`nic` in
`qemu.rs`): there is no `-netdev`, so QEMU drops what the guest sends on it
and gives it nothing (`net/net.c`, a NIC without a peer), and warns `nic
net0 has no peer` in the VM's log as it starts; `-nic none` keeps QEMU's
default NIC on user networking off the machine. An x86-64 VM with
networking off still has no card: whether an x86-64 macOS guest needs one to
start its display, as arm64 macOS 27.3 does (below), is **unmeasured**, and
the card is not given there.

macOS needs the card to start its display. **Measured** 2026-12-16 on the M3
Max under HVF, on a VM of macOS 27.3 (26C62) that reims-ctl restored and
finished with networking off, while such a VM got no card at all:
- the kernel's `IOTimeSyncClockManager` (`com.apple.iokit.IOTimeSyncFamily`),
  which takes the clock identity it serves from an Ethernet interface, found
  none and never registered, so `clocksyncd` waited for it and never
  answered on `com.apple.timesync.expositor`;
- WindowServer's start blocked in a synchronous call to that service
  (`CAWindowServer`'s display sync manager, through `TSSyncEntityManager`, in
  a spindump the guest took), and UserEventAgent, loginwindow and powerd
  blocked behind WindowServer: the screen kept the boot logo, and Setup
  Assistant never ran;
- a VM of the same release booted with a card on user networking registered
  the clock manager on `en0`, its window server checked in with powerd 2 s
  later, and Setup Assistant logged 20 s after that;
- the first VM's disk, booted again with its card on no backend, registered
  the clock manager on the card, its window server checked in with powerd
  1.3 s later and launchd started Setup Assistant's agents, and the screen
  showed Setup Assistant's welcome by 65 s after QEMU's start and its
  Language pane by 187 s.

### arm64 guests: the serial number

macOS reads its serial number, `IOPlatformSerialNumber`, from the machine's
configuration block (`vmapple-cfg`), whose `serial` Ambrosia copies into the
device tree. QEMU's own is `1234`, for every VM. reims-ctl makes each new
arm64 VM one of its own, `REIMS` and seven random letters and digits, and
saves it as `serial` in the VM's `[vmapple]` settings; a start passes it as
`-global vmapple-cfg.serial=`. It is no real Mac's: Apple's have neither I
nor O (**read**, in public descriptions of their format, not Apple's own). A
`-global vmapple-cfg.serial=` among the extra QEMU arguments goes before the
saved one. The block has room for 31 characters.

macOS's push service, `apsd`, gets its certificate only with a serial number
it takes. With 12 characters, as reims-ctl makes them, `apsctl status` says
"certificate status: Provisioned"; with 15, as reims-ctl made them from
December 23, 2026 to January 1, 2027, "invalid machine serial number" (both
**measured**, macOS 27.3). It refuses `1234` as well (**measured**, macOS
14.6.1), which a VM from before December 23 has, as none is saved for it. An
update changes no VM's serial number, as programs in it may know the VM by it:
`reims-ctl set NAME --serial new` gives one of the new form and says how to set
the old one back. The ECID, which the VM's macOS is bound to, is another value,
and a new serial number leaves it as it is.

An installed macOS given 12 characters in place of 15 kept its hardware UUID,
its automatic login and preferences set before, per host ones too. Its login
keychain opened at the login, as it did at a start with the number unchanged,
and held its items. It showed no setup screens, and its push service had its
certificate at that start (**measured**, macOS 27.3, under HVF and under
Rootstock). The identity that `akd` got with the old number stayed good: it
asked for no new one, at either start (**measured**, under Rootstock).

### arm64 guests: signing in to an Apple Account

An arm64 guest sees that it is a VM: `kern.hv_vmm_present` reads 1, and macOS needs it where it starts
kexts, updates itself and looks for Bluetooth. An Apple Account's services ask too, and its sign-in
failed in every arm64 VM before a password was asked for, as `akd` got no identity for the computer:
`ADIProvisioningEnd failed. Error: -43004`, and a 503 from Apple's server where it tried again at once
(**measured**, macOS 27.3, under HVF; the same under Rootstock). So RgfxGate answers 0 to nine services
of an account and 1 to all others (`guest/rgfxgate/src/rgfx_vm_present.h` names them and says why). The
kernel reads the answer on each call from the property `vmm-present` of the device tree's `/defaults`,
and RgfxGate puts one there whose bytes go by the process that reads them, before launchd starts.
Where the property or the kernel's `OSData` is not as known, it stays as it is, and the kext says so in
Graft's log.

With it `akd`'s first try after a start succeeds (`ADIProvisioningEnd succeeded!`, **measured**, macOS
27.3 under HVF and under Rootstock), with the VM's own model, `VirtualMac2,1`, and its `REIMS` serial
number.

The next step came after the password. macOS signs the requests of an account with a session it opens
with Apple's server, and in an arm64 VM that ended each time with `Failed to initialize NAC session`
and the error -4403, `AAAbsintheError=-44006`, for a process that sees the VM and for one that sees none
(**measured**, macOS 27.3, under HVF). It lacked the address of a Wi-Fi card, the property
`mac-address-wifi0` of the device tree's `/chosen`, which a Mac's firmware writes and a VM has none of;
others who run macOS 27 on tablets found that it is this one. So RgfxGate names an address there before
launchd starts, where the device tree has none (`guest/rgfxgate/src/rgfx_wifi_address.h`): one made from
the VM's ECID, so a VM keeps its own, and locally administered, so it is no real Mac's. With that
property and no other change both processes get a signature (**measured**, macOS 27.3 under HVF and
26.6.2 and 14.6.1 under Rootstock). Apple's server refuses a test program the signatures of the App
Store and of the sign-in's own service ("Client is not supported"), so how those fare in a VM is not
known.

macOS's MobileGestalt then names that address and says the Mac has Wi-Fi, which it did not before. What
a person sees stays as it was (**measured**, macOS 27.3): System Settings, the Control Centre and
AirDrop say that Wi-Fi is off, and System Information and the network ports list no Wi-Fi card. Where an
arm64 VM does have the host's Wi-Fi, the card of a macOS 27 guest takes this same address
([architecture.md](architecture.md) 9.1). On the older releases its card has an address of its own
beside this one, and Wi-Fi works with the pair (**measured**, macOS 26.6.2 under Rootstock). An x86-64
guest gets none of this.

Not **measured** by us: a whole sign-in, which needs an account, and so whether push notifications
reach the VM. Without an account `apsd` connects to nothing, and whether it has its certificate goes
by the serial number (above).
To see how a guest fares, which needs no account (the second command prints the address; zsh has a
`log` of its own, so the first names macOS's by its path):

```sh
/usr/bin/log show --last boot --info --predicate 'process == "akd"' | grep ADIProvisioning
ioreg -p IODeviceTree -n chosen -r -d 1 | grep mac-address-wifi0
```

### arm64 guests: the device on Ambrosia

`firmware/ambrosia` is the device's driver module for Ambrosia
([architecture.md](architecture.md) 11.5), which gives an arm64 guest an
early console on the device. `make qemu` builds no `qemu-system-aarch64`,
and runs configure again when its build directory holds an `aarch64-softmmu`
build, so one with the device is configured by hand in a directory of its
own, on the same dist tree, with `make qemu`'s options and `vmapple`'s:

```sh
make                                    # cargo xtask dist: target/dist-vulkan
make vulkan-links                       # build/lib, the rt platform's Vulkan (above)
mkdir -p build/qemu-aarch64 && cd build/qemu-aarch64
PKG_CONFIG_PATH=$PWD/../../target/dist-vulkan/lib/pkgconfig ../../vendor/qemu/configure \
  --target-list=aarch64-softmmu --enable-hvf --enable-reims-vgpu --enable-gnutls \
  --disable-docs --disable-bsd-user --disable-linux-user --disable-tools
make qemu-system-aarch64
cp -p ../../target/dist-vulkan/bin/reims-vgpu-compile .   # the stage helper, above
```

configure's summary says `reims-vgpu support: YES` and `HVF support: YES`,
and QEMU's build signs the binary with the hypervisor entitlement. A guest
boots on Ambrosia as `vendor/qemu`'s `docs/system/arm/vmapple.rst` says,
with the device and a configuration bundle that names the module
(`make -C firmware/ambrosia bundle`) added; `REIMS_VGPU_WINDOW=0` keeps the
library's window shut, and QMP's `screendump` shows the display:

```
-device reims-graphics-pci
-device loader,file=firmware/ambrosia/build/ReimsGraphics.cpio,addr=0x120000000,force-raw=on
```

The device gives the library `vmapple`'s room past RAM for the guest's
Shared pool: on an 8 GiB guest, from 0x300000000 to the end of the guest's
physical addresses, 1 TiB at 40 bits (1012 GiB of room). Ambrosia's device
tree lists RAM alone, so macOS places nothing there, and the library maps
its blocks there as the pool grows.

The room ends where the guest's addresses do, and those are the host's to
give. On an M3 Max Hypervisor.framework gives 36 bits by default and 40 at most
(`hv_vm_config_get_max_ipa_size`), and the machine asks for 40, which cost the
guest nothing measurable against 36. On an M2 it is at most 36 (**read**, from a
Linux KVM report), so an 8 GiB guest's room there ends at 64 GiB, 52 GiB of it.
The M1's and the M4's are not known.

**Measured** under HVF on an M3 Max: with the module Ambrosia starts its console
on the device, and BAR 0 is at 0x50000000 and BAR 2 at 0x80000000, where the
module puts them. With the device and no module the guest answers SSH as soon,
the display stays black, and neither BAR is mapped.

### arm64 guests: the disk's write barriers

macOS asks the disk for a barrier where a write
has to be on it ahead of those it makes next, as a file system's journal is
ahead of its commit, and does so with other writes under way: 3,636 of 3,650
in two boots of 27.3 (job 114018). `vmapple-virtio-blk` keeps its writes
and barriers in the order they came. A barrier flushes once no write before it
is left, and ends as that flush does. Reads and later writes do not wait for
it: the guest waits for its own before the write that depends on it. The disk
has one queue, the one macOS sets up of the four it was offered, since a
barrier in one queue says nothing of a write not yet taken from another. A
saved VM keeps the barriers that wait
(`vendor/qemu`'s `tests/qtest/vmapple-virtio-blk-test.c`). An app's
`F_BARRIERFSYNC` after a 4 KiB write took 1.8 ms at the median on an M3 Max,
and 0.5 to 0.6 ms while the device answered barriers without doing them;
`fsync` and the time to a login were the same (**measured**, two boots each).

### arm64 guests: the disk's space given back

macOS TRIMs what it frees on the machine's disk, and the free space of its
volumes as it starts. QEMU punches those ranges out of a raw disk's file, as
the drive macOS writes to has `discard=unmap`; without it, `virtio-blk` still
offers the guest TRIM, and QEMU drops each one and calls it done. The
firmware's `pflash` drive on the same file only reads.

`reims-ctl create` makes the disk raw. A VM whose `vm.toml` names a qcow2 disk
(`disk` and `disk_format`) starts too. QEMU opens a qcow2 image to write only
once, so the firmware's drive reads through the guest's, which comes before it:

```sh
-drive file=aux.img.trimmed,if=pflash,format=raw \
-drive file=disk.qcow2,if=none,id=root,format=qcow2,node-name=root-disk \
-drive file=aux.img.trimmed,if=none,id=aux,format=raw \
-drive if=pflash,format=raw,readonly=on,file.driver=raw,file.file=root-disk \
```

On a Linux or a Windows host an image of version 3 takes the guest's TRIMs as an
x86-64 VM's does (`discard=unmap,discard-no-unref=on`), and elsewhere it drops
them. macOS 15.6.1 reached its login window under HVF from such a disk, and
again after a reset (**measured**, 2026-12-27). Its snapshots are kept inside
the image, as an x86-64 VM's are; `reims-ctl upgrade` takes the raw disk alone,
and says so.

**Measured** on 2026-12-23 under HVF on an M3 Max, macOS 27.3 with its disk on
APFS, one VM for each setting. TRIMs for 32 GiB came within 60 s of QEMU's
start. A 2 GiB file written and deleted brought TRIMs for 2,054 MiB in 5
requests, and the disk's file took 2,047 MiB less within a second; without
`discard=unmap` it took as much as before. Of 4 KiB writes with `fsync` made
every 50 ms, the longest took 54 ms beside the deletion and 20 ms before it. A
file kept beside the deleted one read the same after a second start. A
second run on the same Mac gave back 2,048 MiB of 2,048, with 65 ms the
longest `fsync` write beside the deletion.

**Measured** the same day under TCG on an x86-64 Linux host with a Radeon
780M, macOS 14.6.1, the same disk first without `discard=unmap` and then
with it:
- A 2 GiB file written and deleted brought TRIMs for 2,049 MiB in 6
  requests within 3 s, and the disk's file took 2,048 MiB less. Without
  `discard=unmap` the guest sent as many, and the file took as much as
  before.
- The first start with `discard=unmap` gave back 2,176 MiB, the 2,048 MiB
  the guest had freed without it among them, as macOS TRIMs its volumes'
  free space when it starts.
- Of 4 KiB writes with `fsync` made every 50 ms, the longest took 3 ms
  beside the deletion and 8 ms before it. In the run without
  `discard=unmap` the longest took 265 ms and 376 ms, so what else the
  drive does weighs more than the TRIMs.
- The kept file read the same after a second start, and `diskutil
  verifyVolume` found the Data volume OK.

**Unknown**: an arm64 guest's TRIMs on a Windows host.

### arm64 guests: the Neural Engine

`vmapple` gives a guest no Neural Engine. Virtualization.framework gives
its macOS guests a virtio one: the guest's AppleNeuralEngine sends compile,
load and evaluate requests to the host through
`AppleVirtIONeuralEngineDevice.kext` (`_ANEVirtualClient`; macOS
27.0.1 ships the kext), and the
host's Neural Engine runs the models. `vendor/qemu` has no such device. A
host with no Neural Engine would have to run the guest's models itself.

**Measured** on the M3 Max under HVF on 2026-11-14 (development
`51b141b58`'s arm64e set), with a probe that runs `VNRecognizeTextRequest`
on a rendered line of text and VisionKit's `ImageAnalyzer`, the API Live
Text uses:
- macOS 14.6.1, 15.6.1 and 26.6.2 read the text at both recognition levels,
  and so does `ImageAnalyzer`. TextRecognition runs Espresso models
  (`cr_td_model_v3_eir` or `cr_td_model_v3`, `cr_tr_model_latincyrillic_v3`)
  on the CPU (`eng=0`): on 15.6.1 and 26.6.2 Espresso logs `VM detected:
  Adjusted requested context from (eng=5 dev=-1) to (eng=0 dev=-1)`, and on
  14.6.1 it asks for the CPU from the start.
- macOS 27.0.1 (26A434) and 27.2.1 (26B131) read the text at the fast level
  only. At the accurate level, the default, `performRequests:error:` answers
  NO with no error and no results, whatever compute device the request
  names, and `ImageAnalyzer` finds no text. macOS 27 ships only E5 models
  for Latin text (`cr_td_model_v3_e5`, `cr_tr_model_latincyrillic_v3_e5`),
  and TextRecognition compiles them for the Neural Engine alone: Espresso
  throws `No available backends on platform [universal] for compute units
  ane`. Espresso compiles for nothing but the CPU in a VM (`On-device
  compilation within a VM only supports CPU currently`), and through Core
  ML the detector compiles for no CPU backend, in the guest or natively
  (`Input, 'img_input' is not of type tensor`). Vision's
  `VNDetectLensSmudgeRequest` refuses as well (`com.apple.Vision` error 22,
  which names the Neural Engine). Each of Vision's 24 other image requests
  answered as it does natively.
- An x86-64 macOS 26.7.2 guest on a Linux host, on a Radeon 780M, reads the
  text at both levels, and so does `ImageAnalyzer`: x86-64 macOS's
  TextRecognition runs Espresso models on the GPU (`eng=5`), our device.

### arm64 guests: audio

An arm64 VM with audio on gets an x86-64 VM's two virtio sound devices ("x86-64
macOS guests: audio", above), one with an output stream alone and one with an
input stream alone: under KVM on the same backend, and on a Mac, under HVF, on
QEMU's CoreAudio backend. They follow the GPU, at the slots QEMU picks, and
there is no HDA, since Ambrosia plays no boot chime. Under TCG, on an x86-64
host, it has none.
arm64 macOS's `AppleVirtIO` kext has `AppleVirtIOSound`, matching virtio
device type 0x19 (`IOVirtIOPrimaryMatch` `0x00191af4`), and its
`AppleVirtIOPCITransport` matches every `0x1af4` PCI device (on 14.0 and
27.2.1).

macOS 27's virtio PCI transport never starts a device whose capability list
runs from high offsets to low, as QEMU links it, so on `vmapple` the
`virtio-sound-pci` devices take `x-ascending-capabilities`, as
`virtio-net-pci` does (`4a39ef8d54`, `5c42f3fce4`). **Measured** 2026-11-23
under KVM on an M1 Pro, with a macOS 27.2.1 (26B131) guest:
- Without the relink, each sound device's `IOConfigThread` spun in
  `AppleVirtIO` ("triggered fail-safe by spinning for at least 1000000us at
  fixed priority"). Sampled over QMP's `info registers`, it re-read the
  device's PCI_CFG capability at 0x84 and notify capability at 0x70 through
  IOPCIFamily's capability walk, forever. The transport never registered,
  the device's status stayed 0, and `kernel_task` took two of four vCPUs.
  With one sound device, and with two at `vectors=5`, the boot stopped
  there, before the disks' drivers reached `DRIVER_OK`.
- With it, both devices reach `DRIVER_OK`, and Core Audio lists two "Apple
  Virtual Sound Device"s: 2 output channels at 48 kHz as the default output,
  and 2 input channels as the default input. `afplay` in the guest plays
  through a `qemu-system-aarch64` PipeWire stream on the host's speakers.
- Recording there, and sound under TCG, are **unknown**.

**Measured** under HVF on an M3 Max, 2026-12-23 and 24, with QEMU's queues of
64 entries: 10 of 83 boots of macOS 27.3 with both devices stopped for minutes
before the login. In each, QEMU answered one device's first control request,
and the guest took the interrupt and sent no other request. The guest's
memory in two such boots showed why: `AppleVirtIOSound` read the answers
4 KiB above the address its transport had given QEMU. It works the used ring's
place out twice, and the two part where the queue's memory starts near the end
of a 4 KiB page: 3 of 24 queues, in three boots, started 0xbf0 bytes into one.
macOS gives a queue pages of its own, on which the two agree, where twice its
memory is over a page. With 16 KiB pages that takes 256 entries, which
`virtio-sound-pci` has (`VIRTIO_SND_QUEUE_SIZE`). virtio-net's control queue,
which `vmapple` does not offer, has 64. The guest's driver and its memory are
the same under KVM, where the stall was not looked for.

QEMU calls the Mac's audio service on a queue of its own, so that a device
that is slow to start, as Bluetooth's are, or a service that hangs never holds
the VM (`audio/coreaudio.m`). Where the Mac has no output device, or 2 s after
one last took sound, the guest's sound is dropped at its rate, and a device
that comes is taken. `tests/unit/test-coreaudio-voice.c` holds that without a
Mac's audio service. The Mac converts the guest's rate and channels, and the
device keeps its own. The driver's traces (`coreaudio_*`) say how long each
call took.

**The microphone.** The driver opens the Mac's default input as the guest
records and lets it go as the guest stops, on a queue apart from the output's.
So a VM's start asks nothing of the person at the Mac. macOS asks whether the
program may use the microphone at the call that opens the first input, and
holds that call until it is answered. Meanwhile, and after a No, the guest
records silence at its own rate, which is why no app in it can tell. After a
No macOS gives the driver silence without a second question, and the driver's
log says so once, which `reims-ctl show` and the next start pass on
(`refused_note` in `crates/reims-ctl/src/qemu.rs`). macOS shows no reason of
QEMU's with its question, though QEMU's Info.plist gives one.

**Measured** on 2026-12-24 on GitHub's hosted Mac (macOS 26.7.3), where
BlackHole's loopback driver gives back each sample it was given and nobody
hears one. QEMU's AC'97 card, with no guest, was fed a sine at 48 kHz, and the
first channel was recorded:
- Each of seven recordings, with 32 s of sound in all, holds one run of sound.
  Between its first and last 64 frames each sample fits its two neighbours to
  0.0002 of the sine's height; one lost sample would be 0.003 or more off.
  They are of a device that came while the voice had none, two tones from end
  to end, 15 s of one tone, both sides of a change of the default device, and
  a tone after the Mac's audio service was killed and came back.
- At the change, the voice had started at the new device 51 ms after it began
  to stop at the old one.
- The longest call into the audio service took 175 ms, on the driver's own
  queue.
- Twice, outside the recordings, QEMU's audio timer ran only after 234 and
  351 ms, with no call of the driver's under way. QEMU's slowest answer to its
  test socket took 242 ms. A voice holds 46 ms, so a sound breaks there. The
  cause is **unknown**.
What a Bluetooth output does, and how the sound is to the ear, is **unknown**.

**Measured** the same day on the same Mac, the card recording from BlackHole,
into which another program played the sine, and playing to the Mac's own
speakers:
- QEMU's start opens no input and asks nothing. macOS asks within 3 s of the
  card's first recording. In the 6 s until the answer the card recorded
  silence at 48008 frames a second, and its output ran.
- After Don't Allow, that recording and the next are silence, with no second
  question, and QEMU ends in 0.1 s. After Allow the tone begins within the
  same recording. That one, the next one of 15 s, one of a device at 44.1 kHz
  and one across a change of the default input hold no break by the measure
  above.
- The question names Terminal where the VM was started there, and QEMU's
  executable where launchd started it. Over ssh macOS asks nothing and gives
  silence.
- A device with inputs and outputs, as BlackHole's is, brings the same
  question where a program only plays to it, whichever way it plays
  ([known-issues.md](known-issues.md)).
How a real microphone sounds, what a Mac with System Integrity Protection on
does (it is off on the hosted one), and macOS 14, 15 and 27 as hosts are
**unknown**.

### arm64 guests: a request to a running vCPU

QEMU's main loop stops the guest's CPUs, or runs work on one of them, and
waits until they have answered: at a pause, a restart and the end of a VM, for
the counter's step after the Mac has slept (`hvf_host_woke`,
target/arm/hvf/hvf.c), and for each read of the guest's registers or memory
through the monitor. Under HVF it asks with `hv_vcpus_exit()`. With the vGIC,
a request that comes while the vCPU's own exit is on its way back, as after an
access to a device, counts as answered by that exit, and the next
`hv_vcpu_run()` runs the guest on. So `hvf_arch_vcpu_exec` reads
`exit_request`, which QEMU sets before it asks, before each run, as KVM's loop
does. QEMU's `tests/qtest/hvf-vcpu-exit-test.c` holds it.

**Measured** without that read, under HVF on an M3 Max, macOS 27.3,
2026-12-24: the fifth `xp` after a login got no answer in 136 s. The main loop
waited in `run_on_cpu()` for vCPU 0, which ran the guest all that time, and a
login over ssh got no answer either, as the guest's network goes through the
main loop.

### arm64 guests: USB passthrough

On a Linux host, an arm64 VM takes the host's USB devices as an x86-64 VM
does ("x86-64 macOS guests: USB passthrough", above), on `vmapple`'s own
`qemu-xhci`, which the machine makes with its keyboard and tablet
(hw/vmapple/vmapple.c, `create_pcie`). It has no id, so its bus is named
from its type, `usb-bus.0`, and reims-ctl gives it the x86-64 VM's seven
ports with `-global`:

```sh
-global qemu-xhci.p2=7 -global qemu-xhci.p3=7 \
-device usb-host,id=usb-1050-0407,bus=usb-bus.0,vendorid=0x1050,productid=0x0407
```

An arm64 VM takes four devices at most, all on that controller: with the
keyboard and the tablet they take ports 1 to 6 (measured, paused). reims-ctl
adds no controller to `vmapple`, as no arm64 Linux host with KVM is at hand
to boot a guest with a second one on. A macOS host gives no VM its USB
devices, and a Windows host gives them to x86-64 VMs alone
(`usb::available`).

**Measured** 2026-11-24 on an M1 Pro under Fedora Asahi Remix 45 (Linux
7.3.4, KVM), a macOS 27.2.1 guest given an iPhone (05ac:12a8, high speed):
- **usbmuxd keeps an iPhone from the guest.** The guest lists it, and each of
  its SET_CONFIGURATIONs fails (`libusb_set_configuration: -6 [BUSY]`): the
  host's usbmuxd has claimed an interface through usbfs, which `usb-host` does
  not detach as it does a kernel driver. With usbmuxd kept off it by a udev
  rule for its serial number, the guest set the iPhone's configuration 5, QEMU
  claimed all its interfaces, and the guest's own drivers took them, the
  network pair among them (`en1`). reims-ctl's rule does the same for each VM's
  devices (the x86-64 section, above).
- **A reset makes an iPhone leave the bus and come back as a new device**,
  and so does the mode switch macOS asks of a new one (vendor request
  0xc052). With QEMU's default, which passes the guest's port resets on
  (`libusb_reset_device`), it left the bus for good after the second mode
  switch, until it was plugged in again. With `guest-reset=off` it came back
  once and stayed, across a guest restart too.
- **QEMU's own reset as it exits** (`usb_host_exit_notifier`) did the same to
  the next start's guest. So reims-ctl gives Apple's iOS devices
  `guest-reset=off` and vendor/qemu's `reset-on-close=off`
  (`usb::never_reset`), for x86-64 VMs too.
- Taken back while the VM ran (`reims-ctl usb --remove`), the iPhone left
  the guest's USB tree within a second, and the host's drivers took it.
- QEMU in a rootless container (distrobox) sees only the USB devices plugged
  in as it starts, so a device that re-enumerates does not come back to the
  guest ([lessons.md](lessons.md)). Run on the host itself, it does.

**Unknown**: a VM stopped and started again with `reset-on-close=off`, which
no run has done.
### arm64 guests: the boot check of our configuration

Ambrosia's done list has 10 boots of our configuration: macOS 13.6, 14.6.1,
15.6.1, 26.6.2 and 27.0.1, each under HVF on the M3 Max and under TCG on a
Linux member. The boot check covers four of them, macOS 14.6.1, 15.6.1,
26.6.2 and 27.0.1, and macOS 27.2.1 (26B131) beside them: arm64 macOS 11 to 13
are not supported for now (owner, 2026-11-09), since macOS 13.6 offers the
device no MSI and the kexts have no INTx path, and the arm64e set is placed
from Darwin 23. 27.2.1 does not boot on Ambrosia 0.1.1, which leaves at 0 a
memory size its kernel checks. Our configuration is the module's early console with Graft and
our two kexts added to the kernel collection. Its bundle is built from the
kexts' arm64e builds, and `check-boot.sh` checks one boot of it:

```sh
make -C firmware/ambrosia config-bundle GRAFT=<Graft.kext> \
  REIMS_GRAPHICS=<ReimsGraphics.kext> RGFXGATE=<RgfxGate.kext> \
  [[REIMS_WLAN_AWDL=<ReimsWlanAwdl.kext>] REIMS_WLAN=<ReimsWlan.kext> \
   REIMS_WLAN27=<ReimsWlan27.kext> REIMS_WLAN15=<ReimsWlan15.kext> REIMS_WLAN14=<ReimsWlan14.kext>]   # for a guest with a reims-wlan card
make -C firmware/ambrosia guest-tools          # on a Mac: the guest probes for arm64
firmware/ambrosia/check-boot.sh -f <Ambrosia>/target/ambrosia.bin \
  -q <qemu-system-aarch64 with the device> ~/.local/share/reims-ctl/vms/macos-26
```

On an arm64 Linux host the same check runs under KVM: `config-bundle KVM=1`
adds `kvm.plist`'s patches (above) to the bundle, and `check-boot.sh -k`
boots it with `-accel kvm`, and stops before the boot where the bundle
lacks one of them.

- **The bundle.** `config-bundle` writes `build/Config.cpio`: the module's
  `config.plist`, whose `Kernel` > `Patch` refuses Intel programs, with a
  `Kernel` > `Add` entry for each kext, Graft first, the display's three
  marked `Early`, `Graphics` > `DisplayNode` set to the list
  `reims-display0` to `reims-display3`, and the kexts under `Kexts/`. It checks each kext's `CFBundleIdentifier`
  (`ai.aneesiqbal.graft`, `ai.aneesiqbal.ReimsGraphics`,
  `ai.aneesiqbal.RgfxGate`) and that its executable has an arm64e slice,
  and names every kext that is not given or fails, writing no bundle.
- **The Ambrosia it needs.** `Early` needs Ambrosia 0.1.6 or later; an older
  one stops the boot on the key. Where the module drives a display, Ambrosia
  adds `/arm-io/reims-display0`, a `display-subsystem` node, to the device tree
  before the kernel starts, and one for each other display the module reports,
  and logs `ambrosia: display node /arm-io/reims-display<i>, a
  display-subsystem` for each; ReimsGraphics uses each node as its display's
  ([architecture.md](architecture.md) 11.5).
- **Several displays need Ambrosia 0.1.3.** On a device of two displays or
  more (`reims-graphics-pci,displays=N`), the module takes `MULTI_DISPLAY`
  where Ambrosia gives its graphics driver interface's revision 2, which
  Ambrosia 0.1.3 is the first release to give, and reports the count; Ambrosia
  then adds a node for each display `Graphics` > `DisplayNode` names, and the
  arm64e kext drives each display with a node ([graphics-kext/design.md](graphics-kext/design.md),
  "Multiple displays", A1 and A2). Our configuration names a node for each of
  the four displays a device can have, so one bundle serves every count, and
  Ambrosia adds those of the displays the module reports, logging none past
  them.
- **What passes on Ambrosia 0.1.4**, on its release image with our bundle and
  4 CPUs: each of these booted to the desktop, took input and powered off.

  | guest | host | displays |
  |---|---|---|
  | 14.6.1 | HVF on an M3 | 1 and 2 |
  | 14.6.1 | TCG on a Radeon 780M | 2 (see the wait, below) |
  | 26.6.2 | HVF on an M3, TCG on a Radeon 780M | 1 |
  | 27.0.1 | HVF on an M3 | 1 and 2 |
  | 27.3 | HVF on an M3 | 1 |
  | 15.6.1, 27.2.1, 27.3.1 | HVF on an M3 | 1, restored from their IPSWs and booted to Setup Assistant |

  15.6.1 under TCG and 26.6.2 at two displays passed on 0.1.3 and have not
  been run on 0.1.4, nor has any guest under KVM.
- **On a Windows host** a guest runs, but is too slow to work in. **Measured**
  (2026-12-26, two starts of 26.6.2 on Ambrosia 0.1.6 under TCG with 6 vCPUs,
  on a 6-core i7-8700B that built other things meanwhile): SSH answered after
  460 s, and the Dock was up after 19.5 minutes. After 57 minutes QEMU still
  used 5.2 CPUs, most of it macOS's own work after a login. An hour in, a
  letter typed in Terminal showed after 0.42 s (median of ten).
- **WindowServer waits 30 s for its displays**, and under TCG 14.6.1 can load
  ReimsGraphics later than that. ReimsGraphics then ends that WindowServer
  once, and the next one finds the displays
  ([graphics-kext/design.md](graphics-kext/design.md), "Multiple displays").
- **A first boot can fail the frame checks** where the host translates the
  guest's shaders for the first time, as 14.6.1's and 26.6.2's did under HVF;
  the second boot of each passed.
- `system_profiler SPDisplaysDataType` lists no display on an arm64 guest, so
  the boots count displays through CoreGraphics.
- **The boot.** The script boots APFS clones of the guest's disks (`cp -c`;
  `cp --reflink=always` on Linux) in its log directory and removes them at
  the end, with 8 GiB, 4 CPUs, the device, `REIMS_VGPU_WINDOW=0` and
  `REIMS_VGPU_LOG=info`, and forwards SSH from port 10090 (`-p`). Under TCG,
  Rootstock and KVM the guest's RAM is a shared memfd, as `reims-ctl` gives its VMs on Linux:
  `-machine vmapple,...,memory-backend=ram,dump-guest-core=off` and
  `-object memory-backend-memfd,id=ram,size=8G,share=on`. Under HVF the RAM
  stays QEMU's own, which the device maps with no file on macOS ("The
  reims-graphics device", above).
- **The guest's RAM on `vmapple` is not all memfd.** Besides the guest's main
  RAM, `vmapple` has two small RAM regions with no file behind them:
  `firmware` (1 MiB at 0x100000, where Ambrosia runs) and `VMApple Config`
  (64 KiB at 0x400000), each made by `memory_region_init_ram`, and no
  command-line option gives them one. On Linux the device maps the
  file-backed ranges and leaves these two out ("The reims-graphics device",
  above), so with the memfd it maps the main RAM in place and prints no copy
  warning; an IOSurface never lies in those two regions, so every surface
  still maps in place. (With the main RAM not a memfd either, no range is
  file-backed, and the device warns `no guest RAM is a shared memfd in pages
  of the host's size: IOSurfaces are copied for the GPU` and copies every
  surface.) On macOS it maps all three, with no file.
- **The checks**, each a line with PASS or FAIL and what it found, then the
  verdict. The header of `firmware/ambrosia/check-boot.sh` says what each one
  reads and why, and what makes a reading fail as unread. Under TCG the
  guest's commands and the waits have 5 times their HVF limits, and under
  Rootstock twice.
With the module's bundle alone (`make bundle`, no `Kernel` > `Add`), `kexts`,
`windowserver-metal` and `metal-app` fail, as they need the kexts, and the
other checks pass.

Graft's arm64e build and the arm64e builds of `ReimsGraphics.kext` and
`RgfxGate.kext`, with the Metal bundle inside RgfxGate for arm64e and arm64,
are `guest/prebuilt-arm64e` (`make -C guest prebuilt-arm64e`):
`GRAFT=guest/prebuilt-arm64e/Graft-arm64e.kext`,
`REIMS_GRAPHICS=guest/prebuilt-arm64e/ReimsGraphics.kext` and
`RGFXGATE=guest/prebuilt-arm64e/RgfxGate.kext`.

**A Rootstock run** (`-r`) boots the guest on an x86-64 Linux host as
`reims-ctl` does where Rootstock can run the VM, and so is the one that checks
what users there get; a TCG run checks what they get where it can't. It needs
what a TCG run needs (below), a QEMU configured with `--enable-rootstock`, and
Rootstock's monitor in that QEMU's data folder, where
`scripts/rootstock.sh monitor crates/reims-ctl/src/rootstock.rs DIR` puts the
pinned release's. Its limits are twice HVF's, 180 s to SSH. The `accelerator`
check of every run prints what QEMU says it runs the guest on, and fails where
that isn't what the run asked for.

**A TCG run** (`-t`) runs on a Linux member. What it needs:
- **A node** with copies of the arm64 guests, each with its `vm.toml`. The
  script's log directory (`-o`) must be on their filesystem, so that its
  clones are reflinks.
- **A GPU** for the device: the library runs the guest's Metal calls on the
  host's GPU over Vulkan, so the potluck job holds one, `--gpu 780m` for a
  Radeon 780M, on RADV. The script runs the device
  on the GPU `MESA_VK_DEVICE_SELECT` names, else on the one GPU the job
  holds (`POTLUCK_GPUS`), which it then names there; it stops where neither
  names one GPU, since on a host with several GPUs the library takes its
  own pick ([lessons.md](lessons.md)). An `--exclusive` run's lease lists every
  GPU of the node, and `dispatch.sh` gives the job the one its `--gpu` named
  in `JOB_GPU`; the script doesn't read that, so the run names its card: `--env
  MESA_VK_DEVICE_SELECT=1002:1900!` for the 780M.
- **The whole machine**, for a run that gates a change: `--exclusive
  --hold-line`, as for any boot whose timings decide its verdict ("Booting a
  guest to check a change", above). Under TCG the emulated guest gets
  through its work at the pace of the CPU its vCPUs get: beside a build,
  14.6.1's probe showed no frame in its 10 s. The probe's line gives the
  host's pressure over its run, so a run beside other work shows it.
- **The device's library and our QEMU, built on the node**, in one potluck
  workspace that the boots then reuse (`--workspace`): `cargo xtask dist`
  (the library on Vulkan, `target/dist-vulkan`), then our QEMU at
  `vendor/qemu`'s commit, configured as above against that dist tree but
  without `--enable-hvf`, for TCG: `--target-list=aarch64-softmmu
  --enable-reims-vgpu --enable-gnutls --disable-docs --disable-bsd-user
  --disable-linux-user --disable-tools`, then `make qemu-system-aarch64`.
  The dispatch leaves out `vendor/qemu/roms/*` and
  `vendor/qemu/tests/lcitool/libvirt-ci` (`--without-submodule`). On
  a Ryzen 7 8745H the job took 9 min and peaked at 12.0 GiB (`--ram 16`).
- **Copies from the Mac**: Ambrosia's `target/ambrosia.bin` and
  `build/guest-tools`. The node has clang, lld, cpio and python3, so it can
  build the bundle itself.
- **On the node's PATH**: `sshpass`, `python3`, `perl` and GNU `timeout`.
- **RAM**: `--ram 18`. A boot with the device peaked at 11.8 GiB, page cache
  included, and QEMU's own high-water mark was 9.5 GiB.
- **Time**: the script's limits are 450 s to SSH and 300 s more for the
  desktop. The SSH login of macOS 26 on a Radeon 780M comes at one of two
  times, 122 to 132 s or 301 to 315 s, so the limit sits well past the slow
  one.
