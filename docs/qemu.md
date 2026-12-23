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
Linux, and under TCG on x86-64 Linux and Windows. `scripts/install-ctl.sh`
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
(`crates/reims-vgpu-vulkan/src/rt_platform/stage.rs`). A QEMU without it
beside it refuses those pipelines' makes, and skips a dispatch of one, whose
command buffer then fails with Metal's `Internal` error (1).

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
`PKG_CONFIG_PATH`, or names an option vendor/qemu's configure no longer
takes (`--enable-pvg`, `--apple-gfx-backend`, `--pvg-framework`) or the
`aarch64-softmmu` target an earlier `make qemu` built, or the dist tree's
`reims-vgpu.pc` differs from the copy it keeps of the one it configured
with (`build/qemu/reims-vgpu.pc.configured`), or vendor/qemu's
`configure`, `scripts/meson-buildoptions.sh`, `pythondeps.toml` or `VERSION`
is newer than `build/qemu/config-host.mak`, as QEMU's own Makefile
configures again. Then ninja builds `qemu-system-x86_64`, at its own default
parallelism or a caller's `-jN` (QEMU's Makefile, called with no `-j`, hands
ninja `-j1`), and has meson regenerate `build.ninja` where a meson file
changed. **Measured** on a Ryzen 7 8745H (16 threads, vendor/qemu 1422502b,
2026-11-13): a clean `make qemu` after the library's dist built
QEMU's 1951 steps in 310 s through QEMU's Makefile at `-j1`, and in 59 s
through ninja at its default, to the same binary. configure fetches meson subprojects (`dtc`,
`keycodemapdb`, ...) into the source's `subprojects/`, which its own
`.gitignore` covers.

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
  makes the same links in the `lib` directory of the QEMU it installs.
  Neither installs `mesa`: where Homebrew has no KosmicKrisp, no link to it
  is made, and the platform makes rt's own instance, whose device the
  system's drivers give (MoltenVK), which rt's floor refuses. On the M3 Max
  (2026-11-19, macOS 27.0.1 guest under HVF, Mesa 26.3.1), a build of the
  platform with both links in its `lib` passed all 16 of
  `firmware/ambrosia/check-boot.sh`'s checks on KosmicKrisp.

## What vendor/qemu carries

`vendor/qemu` is upstream QEMU with these commits on top, on branch
`steelbrain/reims-vgpu-rebase-2`: upstream master at `e9fa1f66f0` (a merge
into staging of 2026-11-13) with the commits of branch `steelbrain/reims-vgpu`
rebased onto it, in their order. That branch, which stays at `1f6f4ea455`,
started from upstream's `b833716681` (a merge into staging of 2026-06-19) and
merged upstream master into it (`049fab62bb`, then `49873ce25e`, at
`9c88811b81` of 2026-09-30); the measurements and the history further down
name its commits. Seven of its commits are not on the rebased branch, upstream
master having them: five fixes to `audio/pwaudio.c`; the thread pool's floor
of one thread when a job finished before `thread_pool_submit_immediate`
resized it (`850b5a4bb4`, upstream's `2566b6e902`); and the fix of QMP's
`x-query-virtio-status` and HMP's `info virtio-status`, which crashed on a
virtio device (`d151bcd9`, upstream's `b501f21312`).

| what | commits |
|---|---|
| the reims-graphics device's transport, for the library's own guest driver: `reims-graphics-pci` (1234:5247, class 0x0380), on the library's graphics device (`rvg_graphics_device_*`); BAR 0 its registers with MSI-X from 0x800, the doorbell an ioeventfd, BAR 2 the library's region as RAM; built for every target where the library is found (`CONFIG_REIMS_GRAPHICS`), x86-64 under TCG on a Mac among them ("The reims-graphics device", below) | `a6795a99`, `03d4af6f` |
| the device gives the library the guest RAM's map and the files behind it | `e3e5ef1d` |
| the device tells the library the guest's architecture (`guest_arch`: arm64 where `target_aarch64()`, else x86-64), which the device's `isFramebufferReadSupported` answer follows, and the class of Mac whose GPU results the library's devices give (`GuestArch::mac_class`) | `308b5fc6` |
| the device raises its interrupt through an irqfd where KVM's in-kernel irqchip takes MSI-X through one | `967400b3` |
| on WHPX with the hypervisor's APIC (kernel-irqchip), the raising thread asks the hypervisor for the vector's MSI itself (`whpx_send_msi_direct`), with no BQL, so a hold of the main loop no longer holds the guest's completions back | `243971f2` |
| on WHPX with kernel-irqchip, a vCPU with no NMI, SMI, INIT, TPR or HARD request pending runs on without the BQL (`whpx_vcpu_pre_run`, as `kvm_arch_pre_run` with KVM's in-kernel irqchip), so an exit to the device's lockless BARs no longer waits for the BQL's holder | `0fdbf381` |
| a command buffer is taken, and answered, on the vCPU that rings its queue's doorbell, with the plain register write | `945a86b7`, `f16ca588`, `142c8e72` |
| a command queue's plain doorbell, which the library routes where the guest took `DOORBELL_ASKS` (`route_doorbell`), is an ioeventfd matching the ring's id that signals the queue's eventfd, added and dropped under the BQL as the library asks, at most 128 at once | `db9cb35f` |
| at QEMU's quit the device's release runs with the BQL let go, so a `route_doorbell` waiting for it finds the routes closed and returns, holding the release up no more | `92db49c1` |
| BAR 4, the doorbell pages: 4 MiB of 32-bit MMIO, 256 pages of 16 KiB, whose writes go to the library (`rvg_graphics_device_doorbell_write`) and whose reads answer 0; the device offers them (`doorbell_pages`), and a queue of a context with a page has its plain doorbell's ioeventfd at the page's first byte (`route_doorbell_page`), not on DOORBELL | `83b7255c` |
| the console shows the display (`rvg_graphics_device_read_display`), so QMP's `screendump` saves the guest's frame, and has the guest's cursor | `aebdef13`, `00d11f7e` |
| the console's surface is the library's frame of the display (`rvg_graphics_device_display_frame_at`), memory the GPU copies the display into, and the console flips to a new one at each frame the display changed; before, each update copied the frame twice on the CPU, once under the BQL, changed or not ("The reims-graphics device", below) | `2926bb35` |
| QEMU's VNC server lets its encoding jobs run on across a flip to a surface of the same size and format, where it aborted each and waited for it on the main loop | `a7360e62` |
| QEMU's SPICE display asks its console for no update while no client has a display channel open, where it asked every 30 ms | `da4e1b0b` |
| QEMU's VNC display lets go of the console's surface as it goes: at the quit of a paused VM it goes before the device, whose release waits for each of its frames | `f4cc0f9a` |
| a screendump waits for the console's read of the display at most 3 s from the read's start, then is answered with what the console shows, so QMP goes on while the GPU never answers the read | `fa600694` |
| the device's realize warns where BAR 2 would get no address: on a PC machine with RAM at 1 GiB ("The reims-graphics device", below) | `b7d7fdaf` |
| the window opens at the `resolution` property's size, 1920x1080 without it | `9bf62d84` |
| `resolution` takes one size for every display or a comma-separated list of one per display (`2560x1440,,1920x1080` on QEMU's line), each window's first size or, without a window, each display's mode (the config's `headless_modes`); another count of sizes than `displays` is refused at realize | `1d614106` |
| the `displays` property, 1 to 4 (1 by default, others refused at realize): display i is head i, with a console, a window under `-display none` and a cursor of its own; console i reads display i (`rvg_graphics_device_read_display_at`), so QMP's `screendump` of head i saves it ("The reims-graphics device", below) | `010bf827` |
| a window's pointer at its display's last column or row goes to the guest's tablet as the tablet's maximum, on every display and both axes (`reims_pointer_axis`, `hw/display/reims-pointer.h`): QEMU scales [0, size] over the tablet's range, so the pixel itself, size - 1, put a macOS guest's cursor at 2014.92 of 2016 pixels, never in the last column, and the maximum puts it at 2015.98, on that display with another beside it ("The reims-graphics device", below); `tests/unit/test-reims-pointer.c` checks the values. A contributor's PR 24 (the first two commits) also gave a hidden Dock relative pulses through a second, motion-only `usb-mouse` (`dock-pressure`) and the maximum to one display's x alone (`tablet-right-edge-head`), both opt-in; the last two commits remove both, as the tablet alone showed every Dock the pulses did | `ba62be0d`, `72759d28`, `3ea8ab3b`, `2f7c68a7` |
| the device's `x-write-counts` property: a set to true over QMP (`qom-set`, on `/machine/peripheral/gfx` as reims-ctl names the device) has the library write its counts into QEMU's log then (`rvg_write_counts`), where they changed since it last wrote them; `reims-ctl report` sets it on a running VM before it zips the VM's logs | `b057a987` |
| the device's `x-stop-request` property: a set to true over QMP asks the guest to shut down through the device (`rvg_graphics_device_request_stop`, docs/graphics-kext/design.md, "The stop request"), and fails where the guest's driver did not take the wire's `STOP_REQUEST`; `reims-ctl stop` sets it beside the power button, a third of its timeout in | `996b026a` |
| file-backed guest RAM (the memfd of `reims-ctl`'s VMs) mapped 2 MiB-aligned on Linux, as anonymous RAM is | `5e83e90dc2` |
| shared file-backed guest RAM of base pages (the memfd of `reims-ctl`'s VMs) collapsed into huge pages (`MADV_COLLAPSE`), with a line saying how much of it the collapse put on them: by the prealloc's own threads, each populating its band of the RAM's whole 2 MiB units and then collapsing that band, where no `prealloc-context` places the prealloc and the kernel has `MADV_POPULATE_WRITE`, and nowhere else; the device's realize fails on a Linux host below 7.2, naming its release ("Linux hosts: guest RAM's pages and the kernel's release", below) | `695ad62c`, `458f4b7b`, `3a5c026d`, `11c54d3d` |
| `isa-applesmc` answers GET_KEY_BY_INDEX, listing its keys by name and 0xb8 past the last, so the key walk macOS 15.4 and later make at boot ends ("x86-64 macOS guests: the SMC", below) | `83de566436` |
| QMP's `screendump` in PPM, its default format, writes rows of width × 3 bytes. Upstream's wrote each row with its line buffer's stride, which pixman rounds up to 4 bytes, so a display whose width is not a multiple of 4 (a window of 3662 × 2039 pixels) read back sheared, its colours rotating from row to row; PNG's rows were right. `tests/qtest/display-screendump-test.c` dumps `bochs-display` at widths of 64, 66 and 67 | `e1360002ad` |
| QMP's and HMP's `screendump` copy the console's surface under the BQL, then encode and write the copy on a thread of the pool with the BQL let go (`thread_pool_submit_co`), so a vCPU that touches a device the BQL guards no longer waits out the encode: a PNG of 2880x1620 takes about 120 ms on a Mac mini 2018 ("The reims-graphics device", below) | `500d30fb` |
| the input layer's smooth `scroll` events (`qemu_input_queue_scroll`, `qemu_input_scrolls_smoothly`, QMP `input-send-event`); a device without them (`usb-tablet`, which every x86-64 VM has) gets the event's wheel notches | `9017d7e47e` |
| `vmapple` ("arm64 guests", below): patches 1 to 6 of the RFC v7 series "vmapple: make it work on the latest macOS release" (Mohamed Mediouni), and the branch's commits for HVF's ISV=0 data aborts and in-kernel vGIC, the secondary CPUs' pointer authentication keys, macOS 14 and later and macOS 27 guests, the AES engine's refusal without a crypto library, and `usb-vmapple-tablet`, Virtualization.framework's USB pointing device | `00eb197889`, `4d4daab1a0`, `1161969f05`, `d24cde8e6e`, `ab4c3018f4`, `d10ee1dd7b`, `1d0776ac53`, `3deaf0f735`, `74d5134fb9`, `29043c9b34`, `eb67b81577`, `743bbba8f9`, `ffca79f534`, `6a54a097bd`, `eae5dd4a5c`, `4a39ef8d54`, `d01f28c9ed`, `93f9f40cdc`, `5c42f3fce4` |
| apple-gfx, Apple's paravirtualized GPU device on the library, with its windows, its option ROM, its IOSurface device and the VideoToolbox and M2 scaler devices, removed: `vmapple`, whose display was `apple-gfx-mmio`, stayed in the tree unbuilt until the next row's commits; the option that finds the library is `reims_vgpu` (`--enable-reims-vgpu`) | `96e1b470` |
| `vmapple` for Ambrosia, built by default in an `aarch64-softmmu` build again: the machine without apple-gfx's display; no kernel-entry hook (the firmware makes macOS's kernel-entry changes, so AVPBooter boots only macOS 12 and 13 guests); RAM at 4 GiB, with the PCIe MMIO window from 0x50000000 below it for 1 GiB BARs (AVPBooter does not boot on this layout); TCG with the `max` CPU and a 24 MHz generic timer; the guest's write to its DMA configuration doorbell at 0x4ffff8 ignored, which panicked a macOS 27.0.1 kernel under TCG; and `virtio-net-pci` without its control queue in the machine's defaults, since one boot in four to six of a macOS 26 or 27 guest missed the completion of its first control command and never started DHCP | `15989559`, `b6821b78`, `981994e8`, `c629d147`, `42e7766d`, `1b3509f3` |
| BAR 2 is one RAM region over the library's mapping. While a display's window shows the guest's scanout, the device answers the library's `scanout_written` from `DIRTY_MEMORY_VGA` logging on the scanout's BAR, which it keeps on only during such a watch: the callback, on the display's refresh thread, takes no BQL and answers from a main-loop BH's last look at the log, one refresh late; each look takes one snapshot per BAR over every watched span, in whole host pages, as HVF re-protects the range it clears; a span counts as written when it is new, when the log starts and when its BAR moves or is mapped; each log's stop logs one line per BAR with how long it ran, its looks, the host pages they found written and the BAR's page count (under HVF, the bound of what the log's start costs), and reads nothing of the log. Under WHPX, whose log marks every page written, the window draws the scanout at every refresh up to the library's cap of 60 a second (docs/api.md, "The scanout's watch") | `7365f20e`, `4812b33f`, `46ad3c97`, `0dfbc9d2`, `c143c2f4` |
| `vmapple`'s second clock, `vmapple-rtc` at 0x30240000 as Virtualization.framework has it: a 64-bit microsecond count from the Unix epoch that follows `-rtc`, an ID register reading 0xf001 and no interrupt, beside the PL031. macOS 14 and later keep their RTC offset in it; without it each boot logs "RTC reset likely" and steps the clock back to the disk's last write until a time server answers. macOS 12 and 13 have no driver for it | `665035aa` |
| `vmapple`'s `max` CPU offers no SME by default under TCG (an optional compat default: under HVF the CPU gets its `sme` property only as its vCPU starts, after the default would apply, so HVF's CPU keeps what the host gives; `-cpu max,sme=on` turns it back on): TCG's streaming vectors reach 2048 bits, and a macOS 14.6.1 kernel sizes each thread's SME state zone from the longest, 74328 bytes, and panics with "zone_create: element size too large". 15.6.1, 26.6.2 and 27.0.1 boot either way; an M1 to M3 under HVF offers no SME | `a25cd13a`, `d4489ead` |
| `vmapple` under KVM on an arm64 Linux host: KVM passes the guest's PSCI CPU_ON calls to QEMU (an SMCCC filter, `KVM_ARM_VM_SMCCC_FILTER`, Linux 6.4 and later; at `-smp` above 1 a kernel without it is fatal), which starts the CPU through `arm_set_cpu_on()` as under HVF and TCG, so its secondary CPUs take the boot CPU's pointer authentication keys (`cpu-on-copies-pauth-keys`) instead of KVM's reset values; and its CPUs get no PMU (vmapple initializes none, and KVM runs no vCPU with one uninitialized) and PSCI 1.1, which macOS's ApplePSCI takes where it refuses the 1.3 current kernels give. Tested by the Asahi Linux experiment on an M2 Pro (Linux 6.19.14, macOS 27.2.1, `-smp 4`); under HVF and TCG nothing changes | `3d06c211`, `8dda3627`, `055cc6c4` |
| `vmapple` copies no pointer authentication keys to the CPUs a guest powers on under HVF and TCG, as Ambrosia 0.1.4 has each CPU set the boot CPU's itself, at the kernel's reset vector: `cpu-on-copies-pauth-keys` stays off there, and `-global arm-cpu.cpu-on-copies-pauth-keys=on` turns it on for an older Ambrosia. Under KVM it stays on, with CPU_ON passed to QEMU, as no boot of ours there has run without them | `81b7cf93` |
| each HVF vCPU thread runs at the user-initiated QoS, above the default QoS a host build runs at and below the host's user-interactive work, so a guest keeps its share of the CPU beside a build (HVF is built on macOS alone) | `2c3a3650` |
| HVF's in-kernel GIC writes each SPI's enable, pending, active and group bits, trigger and priority to that SPI's own distributor registers, and clears the set/clear pairs with ones, as the KVM GIC does, so a guest reboot clears the last boot's SPIs: kept, the MSIs a panicking macOS left pending reached AppleVirtIO in the next boot before it had set up its queues (a data abort in `AppleVirtIOQueue::handleEvent`) | `47098463` |
| `vmapple`'s AES engine resets as at power-on, its FIFO, keys, IVs and mode with its registers, and lowers its interrupt: the words a panicking macOS left in its FIFO otherwise led the next boot's first command, which failed as invalid ("AES Error: IntStatus 0x4") | `06688caa` |
| the PL011's and the PL061's resets lower their interrupt lines: an in-kernel GIC (HVF's, KVM's) keeps a line's level across its own reset, so an interrupt raised in the last boot was otherwise pending again in the next, with nothing in the device behind it | `553e4c60` |
| `vmapple` under KVM answers macOS's pointer authentication calls (SMCCC 0xC1000000 to 0xC10000FF) as HVF and TCG do: KVM passes them to QEMU, which writes NOT_SUPPORTED to x0 alone, where KVM's own answer also zeroes x1 to x3 and XNU keeps x3 of GET_DEFAULT_KEYS (launchd then died of a pointer authentication failure); and KVM's data aborts with no instruction syndrome (pair, writeback and SIMD&FP accesses, `KVM_EXIT_ARM_NISV`) are emulated by the ISV=0 emulator HVF used, now `target/arm/isv0-mmio.c`, in a strict mode that changes no register and leaves the external abort where QEMU has no device at the address (the first was our Ambrosia module's ECAM read `ldr w9, [x8, #16]!`, before `8e7e0aa71` wrote the module's and the arm64e kext's device accesses as plain loads and stores). HVF calls the moved emulator as before. Tested by the Asahi Linux experiment on an M2 Pro: macOS 27.2.1 under KVM passes check-boot's 14 checks with `84f164fff`'s module and kexts, and does so on a QEMU without the ISV=0 commits too, so neither they nor macOS's own code through the desktop and a Metal app took an ISV=0 abort | `d5c89ec9`, `2b067363`, `af7af708`, `4445c480` |
| `usb-host` sets an interface's alternate setting (`libusb_set_interface_alt_setting`) on a thread-pool worker and completes the guest's SET_INTERFACE when the call returns, where it made the call holding the BQL; the device's other control requests, a reset, closing it and QEMU's exit wait for a call in flight ("x86-64 macOS guests: USB passthrough", below) | `3e24b0f5` |
| `qemu-xhci` on a PCI Express bus sets HCCPARAMS1's LTC, with PCIe's LTR capability, and completes the Set Latency Tolerance Value command with Success, keeping its BELT; on conventional PCI it refuses the command with TRB Error as before. HCCPARAMS2 (offset 0x1c, xHCI 1.1) reads 0 | `aa598d74`, `c16cb1f8`, `5412dd06` |
| `qemu-xhci`'s interrupters moderate their interrupts as IMOD asks (xHCI 4.17.2): an interrupt asserts when a non-blocking event awaits, IMODC is 0 and the event handler is not busy, and loads IMODC with IMODI, 4000 (1 ms) from a reset | `9fa8e2bc`, `26c17020` |
| `qemu-xhci` completes each command with a Command Completion Event of its own (xHCI 6.4.2.2): No Op, Set LTV, Get Port Bandwidth, a command it does not support and an Enable Slot that finds no free slot complete with Slot ID 0, and a command for a slot completes with that Slot ID whether or not the slot is enabled. Upstream's kept the previous command's Slot ID across one doorbell's commands, gave an NEC firmware revision reply the previous command's completion code, and gave every command after an NEC reply the reply's type and fields; `tests/qtest/usb-hcd-xhci-test.c` queues both kinds at one doorbell | `347a2204`, `3b327429` |
| while a `usb-host` device's SET_INTERFACE call runs on its worker, the main loop makes no usbfs call on the device, each of which would wait for the call: it handles no libusb events, so every usb-host device's completions wait for the call, and the device's submits and cancels wait in order in a queue of its own, made when the call returns ("x86-64 macOS guests: USB passthrough", below) | `db125fda` |
| `qemu-xhci` posts each Transfer Event a TD's TRBs owe after a Short Packet (xHCI 4.10.1.1.2): the TRB the packet is met on, where it has ISP or IOC, and each later TRB of the TD with IOC, with the same residue. Upstream's posted one event per TD, so macOS's isoch IN TDs of an Isoch TRB chained to a Normal TRB never completed, and a passed-through camera's stream stopped before its first frame ("x86-64 macOS guests: USB passthrough", below); `tests/qtest/usb-hcd-xhci-test.c` runs TDs of two TRBs into usb-kbd's reports | `ae97f3f5`, `1890afed` |
| `usb-host`'s `reset-on-close` (on by default): off, QEMU leaves the host device unreset as it lets go of it (its removal or close, QEMU's exit, a failed open), releasing its interfaces to the host's drivers in the configuration the guest left; reims-ctl sets it, with `guest-reset=off`, on Apple's iOS devices, which a reset left in a state from which the next VM's mode switch lost them ("arm64 guests: USB passthrough", below) | `b980d0f46d` |
| `-smbios type=17`'s `memory_type`: the memory devices' SMBIOS Memory Type, 1 to 255 (7, "RAM", without it, as upstream's always is); reims-ctl gives 26, DDR4, which About This Mac shows ("x86-64 macOS guests: About This Mac", below) | `0c91b471` |
| `-smbios type=16`'s `error_correction`: the memory array's SMBIOS Memory Error Correction, 1 to 7 (6, multi-bit ECC, without it, as upstream's always is); reims-ctl gives the presented Mac's, 3 (none) for an iMac20,1, which System Information shows as the memory's "ECC" ("x86-64 macOS guests: About This Mac", below) | `d72b4ac3` |
| `-smbios type=17`'s `slots` and `form_factor`: the memory array's devices, at most 256, those past the ones RAM fills empty (size 0, type and speed unknown, their locators alone named), with type 16's Number of Memory Devices counting them all; and every device's Form Factor, 1 to 255 (9, DIMM, without it). Without them the array is the devices RAM fills, as upstream's always is. reims-ctl gives an iMac20,1's four SO-DIMM slots, which System Information lists ("x86-64 macOS guests: About This Mac", below) | `445170b5` |
| WHPX answers CPUID leaf 4 from the CPU model: its exit list lacked the leaf, so Hyper-V answered it with no cache levels, and macOS panicked 1.3 s into boot ("Windows hosts", below) | `cc128f0e` |
| on Windows, shared RAM (`memory-backend-ram,share=on`, any RAM_SHARED block) is a view of a section the paging file backs, whose handle the RAMBlock keeps (`qemu_ram_get_section`); `qemu_win32_map_alloc` passes a size's high 32 bits ("Windows hosts: guest RAM in a section", below) | `6c2cae16` |
| `reims-graphics-pci` on Windows: meson looks for the library there too, the memory walk passes each range of RAM that is a view of a section with the section's handle and the range's offset in it, and the control ring's doorbell is the EventNotifier's event | `a86885f8` |
| the `dsound` audiodev opens no device at its realize, so QEMU starts whatever sound devices Windows has, where it exited without an output device, and before `e435673c` without a recording device too ("Could not initialize DirectSoundCapture"). Each voice opens its direction's default device as it starts, the voices of a direction sharing one; a voice whose device can't be opened, or whose buffer or device is lost, logs one "unavailable" line, tries again at most once a second, and logs one "recovered" line when it plays again. Meanwhile an output voice drops the guest's audio at its rate by the virtual clock, and an input voice gives the guest nothing. reims-ctl still gives the input device a `none` audiodev of its own where Windows has no recording device, and the VM's sound `none` where it has no output device ("Windows hosts: sound", below) | `e435673c`, `e887a6a1` |
| WHPX on a host that is not Intel's intercepts the #GP of an MSR access (`intercept-msr-gp`, on by default there): an Intel guest's write of a 64-bit IA32_SYSENTER_ESP or _EIP gives Hyper-V the low 32 bits (QEMU's CPU state keeps all 64 until the vCPU's next full register read, and a read Hyper-V answers itself gives the low 32), and QEMU answers MISC_ENABLE, FEATURE_CONTROL and PLATFORM_INFO, which Hyper-V on AMD answers with #GP: macOS panicked on the first two at boot ("Windows hosts", below) | `40257041` |
| WHPX offers the guest no TSC deadline timer where Hyper-V refuses its register (`WHvX64RegisterTscDeadline`): the CPU model's `tsc-deadline` is filtered out as a feature the host lacks, and a macOS guest arms the local APIC's timer ("Windows hosts", below). It asks at init, of the one vCPU of a partition made for the question and deleted after it, which has the guest's partition's local APIC emulation, nested virtualization and processor feature banks: after a vCPU 0 made and deleted on the guest's own partition, Windows 10 19045 refused to make the guest's vCPU 0 (reported on that release). Where a step of that partition fails, QEMU warns, naming the step, and offers the timer | `c3704402`, "whpx: probe TSC deadline on throwaway partition and guard WHvResetPartition", `8b67676b` |
| WHPX resets the partition (`WHvResetPartition`, at vCPU 0's reset-level put) only where Windows has the call: Windows 10 lacks it, and there a reset puts each vCPU's registers alone, where QEMU called the missing entry point and crashed at the machine's first reset (reported on Windows 10 22H2, 19045) | "whpx: probe TSC deadline on throwaway partition and guard WHvResetPartition" |
| WHPX with kernel-irqchip, where the host's processor features offer nested virtualization but Hyper-V refuses the partition's `NestedVirtualization` property (`WHV_E_UNKNOWN_PROPERTY`, reported on Windows 11 24H2 hosts), warns and goes on with the banks' `NestedVirtSupport` cleared, where QEMU exited | "whpx: make nested virtualization property failure non-fatal", `30d11097` |
| WHPX's accelerator takes `nested-virt` (OnOffAuto, on by default): off asks Hyper-V for no `NestedVirtualization` on the partition and clears `NestedVirtSupport` from the processor features it is given, where QEMU asked for it wherever kernel-irqchip was on and the host offered it ("Windows hosts", below) | `767eaed1` |
| on Windows, the `file` driver's thread-pool requests (what reims-ctl's disks use: aio=threads, cache=writeback) answer a failed ReadFile or WriteFile with its error, where a failed read came back as zeros with success; a failed flush frees its request; a truncate sets the end of file without the handle's shared file pointer, which a request finishing between the two calls could move; requests run as coroutines; buffered files take requests at any alignment, where they were aligned to the volume's sector. aio=native's IOCP completion, AioContext moves and direct I/O are fixed in the same change and unused by reims-ctl. A full host disk now pauses the VM, as on Linux (contributor's PR 22, taken whole; measured on a Windows host's USB NVMe system disk, the commit gives the rows) | `2655904c`, `da50fbf9` |
| on Windows a coroutine's fiber reserves its 1 MiB stack and commits 64 KiB of it at first (`CreateFiberEx`), the rest as the stack grows into it, where `CreateFiber` committed the whole stack, and a NULL fiber, which the host's spent commit charge gave, crashed in `SwitchToFiber`; a fiber that cannot be made, or a thread that cannot become one, is reported (`error_report`) before QEMU aborts, and a thread that already is a fiber is taken as it is (`GetCurrentFiber`) | "util/coroutine-windows: reserve 1 MiB stack with 64 KiB initial commit and check fiber creation", `2d8960b8` |
| WHPX writes an MMIO exit's aligned 32-bit store itself where it is a `MOV r/m32, r32` or `MOV r/m32, imm32` in 64-bit mode, with no prefix but a REX without REX.W, through a base, a SIB or RIP, decoded from the exit's instruction bytes (`whpx_decode_mov_store32`, `target/i386/whpx/whpx-mmio.h`): it reads only the registers the store names, takes the store only where its address is the exit's guest virtual address, 4-aligned and at the guest physical address's place in its page, writes the 4 bytes and moves RIP past the store, with no page walk and no full register sync. Every other exit goes to the emulator as before, as does a store while the vCPU single-steps, is debugged, is in an interrupt shadow, has an interruption pending or has registers QEMU changed; a write the memory system refuses (`MEMTX_ACCESS_ERROR`) leaves RIP at the store, as the emulator does. `tests/unit/test-whpx-mmio.c` holds the decoder and the address check on any host | "whpx: fast-path aligned 32-bit MMIO MOV stores", `2517812e`, `30d11097` |
| on WHPX with kernel-irqchip, a vCPU that runs on without the BQL reads nothing of QEMU's APIC: the IRR's read follows that return, and the TPR is read with kernel-irqchip=off alone; a port read's value goes into RAX over the exit's own RAX, written with RIP in one `WHvSetVirtualProcessorRegisters` call, where RAX was read first and the two written apart; and the main loop's `aio_prepare` on Windows calls `select()` only where a handler reads or writes a socket | "whpx, win32: reduce LAPIC IRR, PIO IN, and aio-win32 polling overhead" |
| `vmapple` asks HVF for 40 bits of guest physical address, or the host's most where that is fewer (the machine's `get_physical_address_range`), where HVF's default is 36, and refuses to start where its RAM ends past them; the guest reads the size as its `ID_AA64MMFR0_EL1.PARange` ("arm64 guests", below) | `dc1b6821` |
| `vmapple` answers the room past its RAM, from the end of RAM rounded up to 1 GiB to the end of the guest's physical addresses (the CPU's `PARange`, at most 40 bits, and under KVM at most KVM's largest IPA size), in whole GiB, as read-only machine properties, `x-pool-room-base` and `x-pool-room-size`, and places nothing there; `reims-graphics-pci` gives the library that room for the guest's Shared pool where no PC host bridge answers one, and reserves the range it took without fw_cfg where the machine has none ("The reims-graphics device", below) | `0590cfde` |
| `reims-graphics-pci` populates each Shared pool piece once its add is answered, on a thread of its own in 2 MiB slices, so the guest's first touch of it takes no second-level fault: under KVM with `KVM_PRE_FAULT_MEMORY` on a vCPU of the thread's that never runs, under WHPX with `WHvAdviseGpaRange`'s populate. For that vCPU `KVM_CAP_MAX_VCPU_ID` is one past the guest's APIC ids, its TSC rejoins the guest vCPUs' generation after each of their reset-level puts, and a 20 ms timer ends a call left retrying; under KVM a removed piece's slots are deleted on the library's thread before its removal, off the BQL (`kvm_unmap_before_del`) ("The reims-graphics device", below) | `dd0e0d4a`, `9c95b677`, `a4dfdbf1`, `cfe57e55`, `b561d79c`, `d2de4f94`, `7ad9c809` |
| `reims-graphics-pci` tells the library, as `pool_host_memory`, that the hypervisor takes no cacheable mapping of the GPU's own memory as guest memory, under KVM on an arm64 host whose VM does not answer `KVM_CAP_ARM_CACHEABLE_PFNMAP_SUPPORTED`, from that query alone (no property or option sets it): KVM takes a cacheable `VM_PFNMAP` mapping, as every host mapping of a Honeykrisp allocation is, as a memory slot only where the CPU has stage-2 forced write-back and `CACHE_DIC`, and an M1 Pro's refused the pool's first piece, where QEMU exited (`docs/lessons.md`); the library's pool blocks are then host memory the GPU imports. The check is in `reims-graphics-pci-kvm.c`, with its stub for targets without KVM; HVF, TCG, WHPX and KVM on x86-64 never set it | `5d0e52bd`, `34d2bb15` |
| `reims-graphics-pci` makes each Shared pool piece a RAM device (`memory_region_init_ram_device_ptr`), with no property or option: a piece is a block of the GPU's memory, whose host mapping an IOMMU may refuse, and vfio's listener, which maps every RAM section for a passed-through device's DMA, takes a refused map of a RAM device as a warning, once, where at run time it ended QEMU for plain RAM ("vfio: DMA mapping failed, unable to continue", issue 213: a USB controller passed through beside the device, on an RX 6700 XT). In this QEMU a RAM device is otherwise RAM: KVM's, WHPX's and HVF's maps, TCG's softmmu and a device's DMA (`memory_access_is_direct`, direct for a RAM device since upstream's `ff77a515`) take it as before; vhost-vdpa skips it, a guest memory dump leaves it out, and `info mtree` names it `ramd`. The guest's RAM and BAR 2 stay plain RAM | `f073adfb` |
| the x86 CPU's `x-avx512-xstate` property (off by default) lists the AVX-512 state components (opmask, ZMM_Hi256, Hi16_ZMM) in CPUID leaf 0xD whatever leaf 7 says, so a guest may turn them on in XCR0 while its feature bits say no AVX-512; the accelerator's filter drops them where the host lacks them ("x86-64 macOS guests: the CPU model", below) | `c3e40185` |
| `nvme` and `nvme-ns` take `rerror` and `werror` (AUTO, so a `-drive`'s apply; they forced report on their drive before), and a failed Read, Write, Write Zeroes, Flush or Dataset Management on an I/O queue of a namespace that is not zoned follows the drive's action: under `-drive`'s default `werror=enospc` a write that finds the host's disk full is held with no completion, QEMU pauses the VM (`io-error`, the drive's `io-status` `nospace`), and the resume runs it again, as AHCI and virtio-blk do; upstream's completed it to the guest with Write Fault. Other commands and errors complete with their error as before (qtests `enospc-pauses`, `enospc-reset`, `eio-reports`) | `51d47e28` |
| `pflash_cfi01` (an x86-64 guest's OVMF variables): a program or erase whose write to the drive fails under the drive's stop action (`-drive`'s default `werror=enospc`; `if=pflash` takes no `werror`) marks its bytes and pauses the VM (`io-error`, the drive's `io-status` `nospace`), and the resume writes them again from the flash's memory; upstream's logged "Could not update PFLASH" and went on, so the file lost the change, which was gone at the next start. Other errors log the line as before (qtest `pflash-cfi01-test`) | `1e223049`, `0beafad0` |
| WHPX with kernel-irqchip=off keeps the TPR an emulated instruction writes (a read-modify-write of the xAPIC's TPR, an x2APIC WRMSR): `whpx_set_registers` takes the APIC's TPR as CR8's only where it writes CR8, so `whpx_vcpu_pre_run` writes the new TPR to CR8, where the next exit put CR8's old TPR back into the APIC and undid the guest's write (measured with a guest of our own on a Windows host: 0x00 read back for 0x50 written, 3 of 3) | `79d47edf` |
| configuring QEMU on a Windows host without Developer Mode or an administrator's rights copies the install tree's entries into `qemu-bundle` where `os.symlink` is refused (WinError 1314), where `scripts/symlink-install-tree.py` stopped the configure step; an entry built after it is left out of the bundle, which only a run from the build tree reads (`ninja install`, which `scripts/install-ctl.sh` runs, installs from the build); `tests/symlink-install-tree` runs the script with `os.symlink` refused | `82840252`, `d20c59a1` |
| qemu-vdagent carries PNG and TIFF images (`QEMU_CLIPBOARD_TYPE_PNG`, `QEMU_CLIPBOARD_TYPE_TIFF`, VD_AGENT_CLIPBOARD_IMAGE_PNG/TIFF) in a buffer of up to 64 MiB, where it carried text in 1 MiB; and resets the clipboard serial only while its peer is not yet registered, as spice-vdagentd announces its capabilities twice, and the reset at the second closed the port, which the macOS agent never reopens, so its clipboard stayed dead | `10b1bdf7` |
| on Windows, `-object win32-clipboard`, a clipboard peer that bridges QEMU's clipboard to the Windows clipboard with no display front end (`-display none`, as reims-ctl runs QEMU): text as CF_UNICODETEXT, images to the guest as PNG from the Windows "PNG" format or CF_DIB, and from the guest as both, converted with the Windows Imaging Component (`ui/win32-clipboard.c`) | `44ac7aec` |
| a qcow2 node writes an L2 table back only once a completed flush of the image's file covers every write its entries depend on (the refcount blocks written for them, and the data, zero and COW writes of each request linked into them), as before; the flush that satisfies that dependency is now made with the node's lock (`s->lock`) dropped. Each table cache records the file's write generation when its dependency is set and after its last write, and an entry write skips the dependency flush where a completed flush already covers them (`qcow2_cache_dependency_state`), on every path, cache eviction included. Flush-to-os writes the refcount cache under the lock, drops it, flushes the file and checks again, at most four times, then writes the caches as before; any state it does not name keeps the flush under the lock, as does an external data file. A compressed cluster's dependency is raised once its data is written, as its L2 entry is linked first. On an image that keeps discarded clusters (`discard-no-unref=on`), the writes after a discard made the next guest flush hold the lock, and every other request on the disk, for that sync: 29.4 s and 34.1 s on a filesystem over an iSCSI LUN after the guest wrote 4 GB (job `m3-max-102673`), and 30.9 s with a sync before the lock (`f7ac0f00`, job `m3-max-102876`). iotest 122's writeback case arms its failing flush at `flush_to_os`; `tests/qcow2-dependency-flush` rebuilds the image as a host crash could leave it at each L2 table write, from a blklogwrites log, and reads each cluster back | `f7ac0f00`, `2e4cbe08`, `f5ec68eb`, `d0421f26`, `f14c21a5`, `f784646d`, `3f8d8066` |
| on a Linux host each KVM vCPU thread and the main loop ask the kernel for a 100 us CPU slice (`sched_setattr`), keeping their policy and nice, with `SCHED_FLAG_RESET_ON_FORK`, so every thread they start begins at the kernel's slice ("The wake slice", below); a refusal is a warning on stderr, once for each class of thread, and each thread's ask is the trace event `qemu_thread_wake_slice` | `f4fda782`, `31d53121`, `18b48704` |
| on Windows, a file's discard, and its write of zeros that may unmap, free the range (`FSCTL_SET_ZERO_DATA`, on a file marked sparse at the first), where upstream's file driver had no discard and wrote the zeros; on a file system with no sparse files both do as upstream's ("x86-64 macOS guests: the disk on NVMe", below) | `e8b89a6f` |
| the iotests' `check`, with no `SOCK_DIR` set, makes its socket directory as `/tmp/s-xxxxxxxx` where `/tmp` exists, so a test's socket paths stay within the 107 bytes a UNIX socket's path holds (`tests/qemu-iotests/testenv.py`) | `cdca5bf3` |
| on macOS each QEMU binary carries an Info.plist (`pc-bios/qemu-Info.plist`) with a bundle identifier, which gives it a cache of compiled Metal shaders of its own ("Mac hosts: Metal's cache of compiled shaders", below), and the texts macOS shows where it asks the user for the local network or for a folder or volume a VM's disk is in. It has none for the microphone, which macOS wants of a program that opens it: `coreaudio` has no input voice. The binary stays a plain executable, signed as before | `06418378`, `6e6ad40e` |
| each NVMe write error qtest runs on a QEMU of its own (`tests/qtest/nvme-test.c`), as the drive fails one write in its life | `d3882c2b` |
| `usb-tablet` asks for a read each 2 ms, not each 1 ms, as a 1000 Hz mouse's reports cost a busy guest frames; a press takes over an unread move and goes with the next read, a release stays behind the drag's last move, and no later move joins either, so each change of the buttons comes at its own place (`hw/input/hid.c`, `tests/qtest/usb-hcd-xhci-test.c`) | `6db65fc9`, `0c6af6b5`, `ffa29e5a` |
| `system/host-wake`: a notifier for the host's wake from sleep (`qemu_add_host_wake_notifier`), from the kernel's cancel of a timer on Linux (`TFD_TIMER_CANCEL_ON_SET`, which a step of the host's wall clock fires too), the power callback on Windows and the I/O Kit's on a Mac, with no thread that polls. `reims-graphics-pci` tells the library of each, and of each run after a stop (`rvg_graphics_device_resumed`), so a macOS guest sets its wall clock from its RTC: a host's sleep to RAM took the time slept from an x86-64 guest's TSC, and its clock stayed behind by it | `3e235ef0`, `23fa58f5` |
| an arm64 guest's counter counts the time its VM stood still, as its RTC does: under HVF the time of a stop and of the Mac's sleep (`mach_continuous_time` less `mach_absolute_time`), under KVM that of a stop (`kvm-no-adjvtime`, a default of `vmapple`), where the guest's wall clock stayed behind by it. macOS takes the step as a sleep it did not begin. TCG's guests still lose both | `95308ec8` |
| `usb-host` on Linux takes a device back that the host's driver took as the host woke from a sleep to RAM (`usb_host_take_back`): in place, half a second after the wake or a tenth of a second after the guest's own reset, with the host's driver detached first, so a stick's disk stays mounted in the guest and the host's desktop does not mount it. It resets no device that a driver of the host's has, at its close either, as the reset can meet usb-storage's probe and crash the host's kernel ([lessons.md](lessons.md)) | `273cba78` |
| the `pipewire` and `pa` backends connect again to a sound server that was restarted, once a second while the guest uses its sound, and drop or record silence at the guest's rate until then, saying so once, where the VM stayed silent until it was started again; a voice opened while the server is away gets its stream then | `4a9362d6`, `f63d1884`, `4cd130e5` |
| the `alsa` backend prepares a stream again that the host's sleep suspended, and goes on at the guest's rate without a card that is gone, saying so once, where the guest's sound stood still | `e84adec9` |
| `virtio-snd` refuses a stream whose `period_bytes` or `buffer_bytes` is 0 with `VIRTIO_SND_S_BAD_MSG`, where a guest's period of 0 ended QEMU by a division by zero | `e829409b` |
| `file-posix` answers a host's reached quota (EDQUOT) as a full disk (ENOSPC) where it writes, zeroes or grows an image, so `werror=enospc`, the default, pauses the VM where its guest got a write error; `tests/unit/test-file-quota.c` | `e159d3b5` |
| on macOS a guest's flush asks the drive for a barrier (`F_BARRIERFSYNC` in `qemu_fdatasync`), where `fsync` left the data in the drive's cache in no order; `fsync` still where a file system has no barrier (`tests/unit/test-barrier-fsync.c`). Measured on an M3 Max's own drive, 2026-12-23, four rounds of 4 s of 4 KiB writes, each flushed, in a 1 GiB file, with other jobs running: a flush's median took 24 to 30 us with `fsync`, 0.19 to 0.55 ms with the barrier and 5 to 8 ms with `F_FULLFSYNC`, which also keeps the last moments before a power cut; 1 GiB written with a flush each 16 MiB took 0.24 to 0.31, 0.45 to 0.72 and 0.81 to 1.07 s | `951797b7` |
| on Linux a block device opened for writing with `locking=on` is claimed from the host as long as the node (a second descriptor, `O_EXCL`): the host can't mount it or a partition of it, swap on it or build a device on it, and one it uses already is refused; the iotest `loop-host-claim` mounts a loop device before, while and after a VM has it | `3ebafaa3`, `4ccc1ce0` |
| io_uring is left out unless configure is given `--enable-linux-io-uring` or `auto_features=enabled`, which warn, and stop where no program builds with the host's `liburing.h`; upstream's `auto` took it wherever liburing's headers were. With it the main loop can sleep through a disk request ([lessons.md](lessons.md)). `aio=io_uring` needs it, which reims-ctl never asks for. A build directory made before this drops it at its next build | `c4fc3044`, `66f87c2d` |

The branch's other commits are the apple-gfx work `96e1b470` removes, and
`cfaadbfa09`, an HVF workaround that `478c28ff70` reverts, upstream having
fixed the same assertion, and `2c9e6ed5`, `fa464041` and `f56d36ff`, which correct
comments and the machine's guide. `docs/system/arm/vmapple.rst` describes the
machine and how to run it on Ambrosia.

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
  (`route_doorbell_page`), matching the ring's id, in place of DOORBELL's.
  The device always has it and offers the pages (`doorbell_pages`), and the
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
  "The scanout's watch").
- **The guest's Shared pool**: at realize the device reserves guest
  physical addresses with no RAM under them, as many as the host GPU's
  memory heaps hold, every heap summed, at most the guest's RAM (the
  library's `PoolConfig::sized`). It offers the library the room from
  the host bridge's `pci-hole64-end` rounded up to 1 GiB (0xac0000000, 43
  GiB, on `reims-ctl`'s 8 GiB q35 machine) to three quarters of the guest's
  physical address space, and under KVM and WHPX at most to the end of the
  host's (CPUID 0x80000008's bits, 39 on a Windows host's Coffee Lake
  against the guest's default 40), which they refuse to map past, in whole
  GiB, and after the create reserves the
  range the library took of it (`rvg_graphics_device_pool_range`,
  docs/api.md "The guest's Shared pool"), its end rounded up to 1 GiB. The
  `reims_graphics_pool_reserved` trace prints the range and that end, and
  the library's `pool:` log line the range, the room and the heaps' total.
  A host GPU that answers no memory heap gives the guest no pool. It raises
  fw_cfg's `etc/reserved-memory-end` to that end, so OVMF places its 64-bit
  PCI window above it; macOS lays the
  device's BARs out below 4 GiB anyway. It adds no e820 entry: QEMU's e820
  table is the i386 board's, which a device's common code cannot reach, and
  OVMF leaves reserved entries above 4 GiB out of the EFI memory map. On
  `vmapple`, which has no fw_cfg and places nothing past its RAM, the
  device offers the library the room the machine answers instead
  (`x-pool-room-base`, `x-pool-room-size`): from the end of RAM rounded up
  to 1 GiB to the end of the guest's physical addresses, in whole GiB
  ("arm64 guests"), and reserves nothing. A device left with no pool (no
  room, a GPU with no memory heap, or a Windows host's arm64 guest) writes
  one warning at its start that says why (`pool: the guest has no Shared
  pool: ...`). The
  library maps its blocks of host memory into the range as the guest's pool
  grows (`pool_add`, docs/api.md) and takes them out as it shrinks
  (`pool_remove`). Each block is a RAM region of its own, unmergeable, owned
  by an object of its own. The main loop takes the asks at the head of its
  queue that are of one kind, adds or removals, and carries them out in one
  transaction, which sets each new block's flag too; an add is answered
  once its run has committed. An add removes nothing, and a removal touches
  no other piece. The device keeps its pieces sorted by address and finds
  one by binary search. A piece's end, which tells the library the memory
  may go, waits for the flat views and DMA maps that hold it. KVM's
  `KVM_X86_QUIRK_SLOT_ZAP_ALL` is turned off at realize
  (`KVM_CAP_DISABLE_QUIRKS2`), so a piece's removal zaps only its own slot's
  second-level maps. Under WHPX the hypervisor's map of an add and its unmap
  of a removal run on the library's thread, outside the BQL
  (`whpx_map_ahead`, `whpx_unmap_before_del`), and the listener skips them.
  The teardown takes every piece out before the library's release.
- The memory heaps that size the pool's range (at most the guest's RAM),
  measured 11-18 with
  `vulkaninfo`, summed: 47.48 GiB on one RTX 3090 (24 GiB of its own,
  a 23.24 GiB host heap and a 0.24 GiB window) and 46.10 GiB on another;
  23.24 GiB on an Iris Xe, its one heap; 30.11 GiB on an RTX 2080, and
  in the same host 38.56 GiB on an RX 7900 XTX and 16.58 GiB on a 780M,
  where RADV splits the APU's memory into a 5.53 GiB host heap and an
  11.05 GiB device-local one over the same memory (16.57 GiB on another host's);
  17.61 GiB on an RX 550. A boot on a 780M (11-18, 26.7.2)
  logged 16972 MiB of heaps and took 16974 MiB at 0xac0000000, of a room
  of 742400 MiB (725 GiB, to three quarters of the guest's 40 address
  bits), and QEMU reserved to 0xf00000000: that room clamps none of these
  GPUs' sums.
- Measured 11-17 with the pool's measurement arm (the vCPUs' BQL waits from
  a piece's ask to 20 ms past its add or removal; a 4-thread spinner in the
  guest; macOS 26.7.2). On a Radeon 780M under KVM, adds of 256 MiB, 256 MiB
  and 1 GiB held the BQL 0.56, 1.87 and 0.90 ms (`KVM_SET_USER_MEMORY_REGION`
  0.02-1.05 ms for each address space, `need_inhibit` 0), and a 1 GiB
  removal 2.1 ms (its slot's delete 1.7 ms); the vCPUs waited for the BQL
  at most 0.020 ms over the adds and 0.034 ms over the removal, against
  1.08 ms over an idle 10 s, and the spinner's longest gap was 2.9 ms
  during the grows against 2.3 ms at its baseline. On the Mac mini 2018
  under WHPX, the maps ahead took 5.1, 6.8 and 21.7 ms outside the BQL and
  the adds held it 0.55-0.62 ms, where the stock listener held it 8.9, 9.0
  and 26.8 ms; the vCPUs waited at most 0.055 ms over the adds. A 1 GiB
  removal held it 0.61-0.66 ms with its unmap ahead (43-50 ms outside the
  BQL), where the listener's unmap had held it 46 ms and a vCPU had waited
  34.6 ms of it.
- Under WHPX, a UEFI application that wrote and read the first two pieces
  every 0.5 ms while the add's and the removal's queueing were held back 3 s
  found (11-17): before a piece's map an access exits and QEMU drops it
  (it reads all ones); from the map ahead on, through the held-back add,
  it goes straight to memory; between the unmap ahead and the removal it
  exits and QEMU carries it out on the piece's memory; after the removal
  it is dropped again. An access to a range while the hypervisor maps or
  unmaps that range waits for the call (35 ms for 1 GiB's map, 50 ms for
  its unmap); the other piece's accesses meanwhile took at most 4 us. No
  WHPX error, and the VM ran on. The guest touches a piece only between the device's word that
  it is in and its own word that it emptied it, so neither wait is one it
  meets.
- Under HVF, measured 11-18 on the M3 Max (macOS 27.0.1) with a program on
  Hypervisor.framework alone, not yet through QEMU or the pool: four vCPUs
  swept 1 GiB of standing guest RAM while blocks of 16 and 64 MiB were each
  mapped at an address of their own and unmapped, 400 to 600 cycles a size.
  `hv_vm_map` took about 3 us at either size, since HVF fills its stage-2
  tables at the guest's first touch of each 16 KiB page. That touch cost
  about 1.2 us a page (1.2 ms over a 16 MiB block, 4.8 ms over 64 MiB), and
  about 1.5 us over a page the host had never touched. `hv_vm_unmap` of a
  touched block took about 70 ns a page with the vCPUs running (71 us for
  16 MiB and 281-288 us for 64 MiB at the median, 0.68 ms at most), and
  58 ns with them idle. Neither call stalled a vCPU, and no unmap dropped
  the other mappings: the vCPUs' longest gaps, and their next sweep over the
  standing RAM, matched a control with no call. A Metal Shared buffer's
  contents mapped and behaved as anonymous memory does. With 500 or 2,000
  touched 16 MiB blocks resident (a 40-bit IPA), one more block's map took
  3.8-4.1 us and its unmap 66-93 us at the median, as with none, and the
  vCPUs' gaps and sweeps matched the control. HVF refused no map up to
  262,144 separate 16 KiB maps (8 GiB of IPA) and 65,216 separate 16 MiB
  maps (the 40-bit IPA's end): a map took 0.5-0.8 us at any count, and an
  unmap about 0.5 ns more for each live map. The task's `phys_footprint`
  counts each page the guest touched a second time, beside its host
  backing; the host's page counts do not move.
- QEMU's own cost of a piece, measured 11-18 with a probe device doing a
  pool add's and removal's calls on a paused (`-S`) q35 or virt machine with
  N 16 MiB pieces in, 50 asks at each N in address order, the median of 3
  runs' p50, in us of BQL, add / removal (jobs m3-max-48767 under KVM,
  m3-max-48775 under HVF, m3-max-48805 under WHPX). "Before" is aa1643a40,
  "after" the cuts above; runs of 8 are per ask.

  | host, accelerator | | N = 0 | N = 500 | N = 2,000 |
  |---|---|---|---|---|
  | Ryzen 7 7840HS, KVM | before | 137 / 89 | 2,686 / 813 | 21,034 / 2,799 |
  | | after, one ask | 80 / 88 | 217 / 227 | 745 / 779 |
  | | after, runs of 8 | 26 / 34 | 47 / 55 | 119 / 121 |
  | M3 Max, HVF | before | 49 / 24 | 2,773 / 409 | 13,527 / 1,759 |
  | | after, one ask | 32 / 26 | 184 / 173 | 584 / 565 |
  | | after, runs of 8 | 6 / 4 | 29 / 22 | 81 / 70 |
  | Mac mini 2018, WHPX | before | 92 / 47 | 1,521 / 260 | 43,361 / 2,680 |
  | | after, one ask | 69 / 53 | 158 / 144 | 376 / 370 |
  | | after, runs of 8 | 22 / 8 | 33 / 19 | 63 / 47 |

  Under WHPX the map ahead (about 450 us) and the unmap ahead (about 390 us)
  run outside the BQL and are not in these. Pieces added in no address
  order cost more after the cuts: one ask at N = 2,000 took 1.28 / 1.16 ms
  under KVM, 1.28 / 1.26 ms under HVF and 0.77 / 0.75 ms under WHPX. What
  still grows with N is that each commit renders every flat view whole,
  its dispatch included; what a lone ask pays at any N is the commit's
  fixed part, the renders (about 52 us under KVM at N = 0) and, under KVM,
  the two slot calls (22 us for an add, 37 us for a removal). The longest
  BQL hold seen was 2.0 ms for one ask (a removal at N = 2,000 under KVM,
  in no address order) and 6.8 ms for a run of 8, 5.2 ms of it one
  `KVM_SET_USER_MEMORY_REGION`; under HVF and WHPX, 1.4 and 0.9 ms.

  At N = 131, the most live runtime blocks a recorded session held (a 3D
  benchmark on a 3090), one ask holds the BQL 116 / 124 us under KVM,
  72 / 64 us under HVF and 92 / 77 us under WHPX, interpolated between the
  rows, and an ask in a run of 8 31 / 40, 12 / 9 and 25 / 11 us. Most of a
  lone ask there is the commit's fixed part: the three flat views' renders
  and, under KVM, the two slot ioctls. For scale, the runtime's own 16 MiB
  Shared block costs 1,495 us to allocate, map and first touch on a
  780M (RADV, m3-max-48804), the median of 20, and 1,160 us on a UHD 630
  under Windows (m3-max-48865), the median of the 7 of 20 that its driver did not hand
  back from a block freed just before.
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
  holds KVM's SRCU, which a slot change waits for, so each run of pool adds
  or removals, and each removal's slot delete, pauses the populate first,
  signalling the call in flight to end it, and a 20 ms timer ends a call
  that a slot change from elsewhere left retrying on an obsolete root. A
  removal deletes the piece's KVM slots on the library's thread before it
  is queued (`kvm_unmap_before_del`), as WHPX unmaps it there: the delete
  zaps what the populate mapped, 3-8 ms for a 256 MiB piece on the 780M and
  the 3090, which the BQL would otherwise hold for, and the removal's
  transaction then finds no slot. The vCPU's TSC is
  written to 0 after each reset-level put of a guest vCPU's, so it stays in
  their TSC generation and KVM's master clock stays on across a guest
  reboot. Under WHPX the call is `WHvAdviseGpaRange`'s populate, a
  partition call; the pool's maps and unmaps run outside the BQL there, and
  the populate takes no pause. HVF takes no populate. The
  `reims_graphics_prefault_*` traces give each piece's slices, cuts, wall
  and thread CPU time, each pause's wait, and the thread's totals at the
  device's teardown.
- Measured 11-18 under KVM with the walk harness on an RTX 3090 (the pool
  mapped at 2 MiB) and a Radeon 780M (at 4 KiB), with the populate
  (m3-max-49953, 49954, 49970, 49971) and without it (49663, 49683, 49701,
  49962, 50036): the populate fills a 256 MiB piece in 22-31 ms of its
  thread's wall time, 85-119 us of CPU a MiB, and the guest takes no fault
  on a populated piece. The pool's pieces change only when it grows: the
  harness's grow step adds 8, and the library gives 7 back about 5 s later.
  A removal holds the BQL 0.62-0.69 ms at the median and at most 0.76 ms,
  against 0.80-1.38 ms and at most 1.1-4.2 ms without the populate, and
  3.9-5.4 ms and at most 4.5-8.4 ms with its slot delete under the BQL
  (m3-max-49792, 49793, 49857); the delete takes 3.7-5.1 ms at the median,
  at most 10.3 ms, on the library's thread. An add holds it 0.65-0.84 ms at
  the median, against 0.48-0.80 ms without the populate. 3 of 72 adds with
  the populate held it 3.0, 4.1 and 9.3 ms, where none of 40 without it
  passed 1.9 ms, each the wait of one slot create (the SMM space's twice,
  the first piece's address space 0 once): too few to tell from chance. The
  boot, the desktop, a window's drag and a GPU benchmark took the same time
  with and without the populate, within the walks' spread, and KVM's master
  clock stayed on across a guest reboot. Under WHPX on a UHD 630,
  with QEMU at memory priority 5 (m3-max-50095), 256, 548 and 1024 MiB
  populated in 40, 71 and 119 ms, and an add or a removal held the BQL
  88-236 us.
- **The guest's RAM**: on Linux the device gives the library the map of the
  RAM ranges that are a shared file in pages of the host's size (the memfd of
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
  guest's surfaces are copied. QEMU gives the
  library no dirty log of the guest's RAM: with one (`2243023e`, which
  `926401c4` reverts), resolving the pages behind each IOSurface's import cost
  its thread about 5 ms a command buffer on a discrete GPU, more than the whole
  copies it saved.
- An interrupt the library raises, on a thread of its own, is written to
  the vector's irqfd where KVM's in-kernel irqchip injects MSI-X through one
  and MSI-X is enabled, and KVM injects it on the raising thread. On WHPX
  with the hypervisor's APIC (kernel-irqchip) the raising thread requests the
  enabled, unmasked vector's MSI from the hypervisor itself
  (`whpx_send_msi_direct`, WHvRequestInterrupt). Elsewhere (HVF, TCG, a
  masked vector, WHPX without kernel-irqchip) a BH sends it under the BQL.
  The BH waits for the main loop.
- On WHPX the vCPU loop took the BQL before each run of a vCPU
  (`whpx_vcpu_pre_run`), so a vCPU that exited to the device's lockless
  BARs, to ring a doorbell, waited for the BQL's holder too. With
  kernel-irqchip and no interrupt request pending it now runs on without it,
  as KVM's does.
- A screendump copies the console's surface under the BQL, then encodes
  and writes the copy on a thread of the pool with the BQL let go
  (`500d30fb`). Encoded under the BQL, a PNG of 2880x1620 held it, and the
  main loop, for about 120 ms on a Mac mini 2018 (a busy desktop's up to
  1.7 s), and a vCPU that touched another device's MMIO, which takes the
  BQL, waited as long: a build that logged the BQL's waits found a vCPU
  waiting 127 ms at 0x806492b4 while a full-screen present loop stalled
  133-283 ms (measured 11-16).
- Measured on a Windows host (UHD 630, macOS 26.7.2, present_probe full screen
  with a PNG screendump at +6 s, runs 2 to 6; run 1 meets the guest's
  burst of work after login): with none of the three changes, gap max
  128-148 ms at each screendump; with the interrupts alone 116.6-133.7 ms,
  the vCPUs waiting 111-123 ms for the BQL in `whpx_vcpu_pre_run`; with the
  interrupts and `whpx_vcpu_pre_run`, 116.7-157.9 ms in 4 of 5 runs and
  33.8 ms in one. Under KVM, without the screendump's change, the same
  screendump cost no frame (an Iris Xe, 33.3-33.7 ms).
- **Displays:** the `displays` property gives the device 1 to 4 displays
  (`RvgGraphicsDeviceConfig`'s `display_count`), 1 by default; realize
  refuses 0 and anything above 4. Display i is head i of QEMU's UI, with a
  console, a window and a cursor of its own (below), each the same as display
  0's. A guest whose driver takes `MULTI_DISPLAY`, which the device offers
  only with two displays or more, drives them all. Other guests, and the
  option ROM, drive display 0 alone, and the other displays show black
  (docs/graphics-kext/design.md, "Multiple displays"). A window's pointer
  goes to its own display's console in that display's pixels, and every
  window's keys reach the one keyboard. A VM has one `usb-tablet`, so a
  position over display 1's window reaches the guest as the same position
  over display 0's would; how the guest should place it (the design's X1)
  is still open. With `displays=1` QEMU makes the same console, window,
  reads and callbacks as before.
- Under `-display none` the library opens a window for each display, unless
  `REIMS_VGPU_WINDOW` is `0`. Each opens at its size of the `resolution`
  property, `<width>x<height>` for every display or a comma-separated list
  of one size per display in the displays' order, each comma written `,,` on
  QEMU's command line (`resolution=2560x1440,,1920x1080`; another count of
  sizes than `displays` is refused at realize; 1920x1080 without it), a guest
  pixel per host point,
  shrunk to fit the screen; then the window keeps the size the person gives
  it, and the display offers the guest that size in pixels at the host
  screen's rate. An entry may be a shape, `<width>:<height>`
  (`resolution=16:9,,2560x1440` keeps display 0's window at 16:9 and leaves
  display 1's free): the window takes sizes in whole steps of the shape
  alone (16:9's step is 32x18 pixels), opening at the largest at most 1080
  pixels high, and with no window the display's mode is that size. A shape
  whose step is more than `RVG_WINDOW_RATIO_STEP_MAX` (256) pixels either
  way is refused at realize (43:18 steps by 688x288). On a KDE Wayland
  desktop of 3840x2160 at 2.1x, 1829x1029
  points, `resolution=1280x720` opened the window at 1280x720 points, and a
  macOS 26.7.2 guest ran 2688x1512; `2560x1440` and the default opened it
  shrunk to 1744x981 points, the guest at 3662x2039 (**measured**). Its
  input is queued for a BH and reaches the guest's tablet and keyboard
  through its display's console. The pointer at the image's last column or
  row reaches the tablet at its maximum, which puts the guest's cursor in
  the display's last pixel: measured with capture off on macOS 26 guests,
  the pixel itself put it at 2014.92 of 2016 and 1258.94 of 1260 (x86-64
  26.7.2, potluck job m3-max-84927) and at 1007.43 of 1008 points (arm64,
  m3-max-84982), and the maximum at 2015.98, 1259.98 and 1007.98
  (m3-max-84928, m3-max-84980, m3-max-84983). The guest scales the tablet
  over the display its cursor is on, so the maximum on a display with
  another beside it leaves the cursor on its own (m3-max-84980). Closing any window asks first, and its
  Turn Off powers the VM off. With no window (`REIMS_VGPU_WINDOW=0`, which
  `reims-ctl start NAME --headless` gives QEMU for that start, or another
  display of QEMU's), each display offers the guest its size of the
  `resolution` property as its mode, its width rounded down to a multiple of
  16 and its height to even, at 60 Hz (the config's `headless_mode_width`
  and `_height`, or with several sizes `headless_modes`).
- **The console** of each display shows what the display shows, with a
  window or without one: at each of its updates (a display change listener's
  refresh, or a screendump of its head) a thread of the device's pool asks
  the library for the display's frame (`rvg_graphics_device_display_frame_at`),
  the scanout or the IOSurface the guest presents, through the display's
  colour, at the display's mode. The GPU draws it and copies it into memory
  of the library's that the CPU caches, and a BH makes that memory the
  console's surface, flips the console to it, tells QEMU's displays the whole
  screen changed and says the update is done: the CPU copies nothing on the
  way. The surface the console leaves gives its memory back for the next
  frame, so a console holds one frame and the library keeps one more. The GPU
  never writes the surface a console shows, so VNC's compare with what its
  clients have, and a screendump, read one whole frame while the next is
  drawn. Where nothing changed the display since the console's frame (no
  present, colour, scanout, panel, mode, reset, load or GPU recovery), the
  update ends with no use of the GPU and the console stays as it is; while
  the display shows the guest's scanout, before the first present, each
  update has a new frame, as the guest writes it with no command. So QMP's
  `screendump` of head i saves display i's frame (head 0 by default). One read
  of a display runs at a time; an update that comes while one is under way is
  done with it. The read waits for its draw on the GPU, never under the BQL,
  and the guest sees nothing of it. QEMU's D-Bus display, which mapped the
  console's one surface before, takes each changed frame whole over the bus.
  A `screendump` answers once the read is done, and QMP runs its
  commands one at a time, on every monitor, so none answers meanwhile; HMP's
  do. A read still under way 3 s after its start is late: a `screendump`
  waiting for it is answered then with what the console shows, the frame of
  the last read that ended, or QEMU's placeholder ("Guest has not initialized
  the display (yet).") where none has, and so is every update until the read
  ends, which starts no other read. The read's end updates the console. The
  3 s leave `reims-ctl view`, which waits 5 s for a QMP answer, 2 s of
  margin. Before that bound, a read waiting for a GPU that stopped answering
  (NVIDIA's Xid 109) held every QMP monitor to the quit, while HMP's `info
  status` answered in under 1 ms throughout a 150 s wait, the vCPUs ran and
  the guest answered ssh (**measured**, RTX 2080 and RTX 3090, 2026-11-12).
- **The cursor** is each console's too: the library tells the device each
  display's guest cursor on its display thread (`cursor_glyph`,
  `cursor_show` and `cursor_move` of `RvgGraphicsCallbacks` for display 0,
  and for displays 1 and up `cursor_glyph_at`, `cursor_show_at` and
  `cursor_move_at`, which name the display), and the BH, in order with the
  windows' input, gives the display's console its image and hot spot
  (`qemu_console_set_cursor`) and its place and whether it shows
  (`qemu_console_set_mouse`). The library gives the hot spot's place
  (`rvg_graphics_device_cursor_position_at`), and the console takes the image's
  top-left corner, as virtio-gpu gives it, so the device takes the hot spot
  off. QEMU's own displays (SPICE, VNC, GTK, D-Bus) draw the cursor from it.
  The image the console reads back has no
  cursor, and under `-display none` the console has no display: the window
  shows the cursor as the host's pointer.
- It has no default option ROM: `romfile=` names one.
- **QEMU's quit:** once `vm_shutdown` stopped the VM for good, a VM-state
  handler tears the device down, BAR 2 out of the guest's address space
  first, so that the library's release of its last device lets go of the
  GPU device before the process exits (docs/api.md, "The process's exit").
  A quit of a VM that was not running (paused by QMP's `stop` or by a full
  disk, never started past `-S`, or paused by a shutdown whose action pauses,
  `-action shutdown=pause` or `-no-shutdown`) stops no running VM, so no
  VM-state handler hears it: the end of QEMU's cleanup tears such a device
  down (the cleanup notifier, `reims_graphics_pci_cleanup`), and QEMU then
  ends with `exit()`, as after a running VM's quit. A quit while a read of a
  display (a console's, above) still waits for its draw on the GPU keeps the
  device to the exit, and QEMU ends with `_exit`: the teardown waits
  for every display's read at most 5 s, under the BQL, as the reads use the
  device. A
  screendump still waiting for the read is answered first, with what the
  console last showed: QEMU's quit waits for QMP's dispatcher, which the
  screendump holds (`monitor_cleanup`), and a read that ends after the
  console closed updates nothing. A GPU that stopped answering otherwise held
  the quit for good: after NVIDIA's Xid 109 (a context switch timeout) a read
  never ended, and QMP's and HMP's `quit` left QEMU in `thread_pool_free`
  until SIGKILL (**measured**, RTX 2080 and RTX 3090, macOS 26.7.2,
  2026-11-12).
  The release itself runs with the BQL let go, and nothing else of the
  teardown does: `route_doorbell`, which the library calls on its threads as
  a command queue is made or ends, takes the BQL, and one waiting for it as
  the release began held the release up to its 5 s bound under a BQL the
  teardown held. Now it takes the BQL, finds the routes the teardown closed
  and returns. No other callback takes the BQL, and no BH of the device's
  runs inside the release, which runs on the main loop's thread. A window
  or cursor callback can still run after the release (one already running
  on the window's thread as the release closes the window, or one of a
  device thread its 5 s left running), so the BH those callbacks schedule
  stays to the exit and drops their events once the console is closed;
  until `baa655fe` the teardown deleted it, and such a callback ended QEMU
  with SIGSEGV at its quit (read from the code; no run reached it).
- **Migration, and its known limit:** the device blocks no migration. It saves
  and loads its state through `rvg_graphics_device_snapshot_save` and
  `rvg_graphics_device_snapshot_load`, and quiesces the device from a
  migration's setup to its end or failure; a quiesce whose device work under
  way has not ended after 5 s fails the migration there. A save carries what
  makes the guest's GPU objects again: the create message of each, kept with
  the object, each library's bytes once, each texture's contents, and the
  bytes of the blocks that hold the rest. The library refuses the save while
  the guest holds an object a load of this build can't make again as the guest
  holds it (a video encode session, a video decode session whose stream has run
  past 64 MiB since the last picture a decoder can start at, an object in memory
  its app gave back since, a buffer or heap at an address the host can't give
  again and that something of the guest's may hold, each named with its count);
  and on a GPU whose driver
  gives no block of memory again at the GPU address the guest holds (NVIDIA's,
  Mesa's KosmicKrisp and lavapipe). Mesa's driver for Intel gives a block again
  and no import of the guest's RAM (measured on Mesa 26.2.6 with an Iris Xe),
  so there a buffer over an import comes back at another address, and a save is
  refused while something may hold the old one. A save loads on the same GPU,
  driver version and build of the library alone. It refuses the save, too, where
  the guest still waits for an answer or a command buffer's completion a second
  after the device's work ended, since a snapshot records none. A video that is
  open for decoding, playing or paused, is saved with the VM: the save holds its
  stream from the last picture a decoder can start at, and the VM that comes back
  decodes that again before the video's next picture. An IOSurface's
  bytes are its pages', which the save brings up to date first. In eight float and
  SNORM formats a texture that comes back can hold another code of the same value
  (a NaN's other bits, the lowest SNORM code, an RGB9E5 word), which a guest sees
  only where it reads the texture's raw bits, through an integer view or a copy to
  a buffer: measured on an RX 7900 XTX, whose driver copies a compressed image by
  value. A save carries
  which displays are plugged in and BAR 5's scanout rooms, which QEMU migrates
  itself no more than the pool's memory, and loads into a VM with as many displays
  ([graphics-kext/design.md](graphics-kext/design.md), "Snapshots"). QEMU
  makes the device of a VM started with `-incoming` one that loads a snapshot
  (`loads_snapshot`), whose windows open at the load. The device's migration
  notifier asks the library for these refusals at the migration's setup
  (`rvg_graphics_device_snapshot_check`), before it quiesces the device and
  before QEMU writes any of the guest's RAM, so the migration fails there and
  the guest runs on; the save asks every refusal again. The device's
  `snapshot-refusal` property answers the same question at any time, "" where a
  save would go ahead, and reims-ctl's suspend reads it before it writes a file,
  takes a USB device out or pauses the guest. Each refusal's reason
  is the migration's error (`error-desc` of `query-migrate`), at every ask;
  the library's `snapshot refused` log line comes once a process for each
  kind. A finished save is read as a load would carry it out before it says
  yes, so a save that a load would refuse fails while the guest can run on.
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
  which a host that can't run at it refuses. The load puts one offset from the host's
  counter on every vCPU (`KVM_VCPU_TSC_OFFSET`, Linux 5.16; without it a VM
  with an invariant TSC is not saved). Before, each vCPU's counter was written
  apart, and 20 loads in a row left a guest's CPUs 12 ms apart; since, the
  farthest of 40 loads is 30 ns (measured with a small Linux guest,
  [lessons.md](lessons.md)). A pause and continue with no load changes no
  counter.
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

**Measured** on the M3 Max, under TCG on q35, paused (`-S`), when the region
was 256 MiB:
- headless (`REIMS_VGPU_WINDOW=0`), QMP's `query-pci` shows 1234:5247,
  class 0x0380, BAR 0 4 KiB of 32-bit memory and BAR 2 256 MiB of 64-bit
  prefetchable memory; `system_reset` and `quit` exit 0;
- under the qtest accelerator, with the BARs programmed by hand, MAGIC reads
  0x58464752, VERSION 1 and the region size 0x10000000; a GET_DISPLAYS
  written into the submission ring and rung through DOORBELL's ioeventfd is
  answered with DISPLAYS, one display of one mode, 1920 x 1080 at 60000
  mHz; STATUS 0 empties the completion ring;
- under `-display none`, the window opens and the library imports the
  region for it with no refusal.

**Measured** on an RTX 3090 (NVIDIA 620.70.06) under KVM, macOS 26.7.2 with
the window open: the guest's `shutdown -h now` ended QEMU 11 s later with
exit code 0, the library's let-go of its one GPU device logged
(`reims_vgpu_vulkan::let_go`, at debug), no `reims-vgpu: fatal` line and no
core. Realized paused (`-S`) and quit through QMP, QEMU exited 0 with the
device kept to the exit.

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

`dtrace -l -P fbt -m ai.aneesiqbal.ReimsGraphics` lists no probes. The
guest's kernel decides that, not the kext's build. **Read** from xnu's
public source (its main branch, `bsd/dev/dtrace` and
`libkern/c++/OSKext.cpp`, not checked against macOS 26's):
- While SIP restricts dtrace (`CSR_ALLOW_UNRESTRICTED_DTRACE` not allowed),
  the kernel makes no fbt probe in any module
  (`dtrace_fbt_probes_restricted`). The lane's guests run with SIP on, so
  fbt needs an image whose `csr-active-config` allows dtrace.
- OpenCore injects our kext into the Boot kernel collection
  ([docs/graphics-kext/design.md](graphics-kext/design.md), item 13). For a
  Boot-collection kext, the kernel defers fbt's probes to the dtrace command,
  which sends the symbols it finds for the kext's UUID
  (`dtrace_module_loaded`). It makes them from the kext's own symbol table
  at its load only where the kext's `Info.plist` sets
  `OSBundleForceDTraceInit`, which `OSKext::registerWithDTrace` ignores for a
  Boot-collection kext unless the guest boots with `keepsyms=1`. From that
  table fbt takes only global functions.

**Inferred**, not measured: the dtrace command finds Apple's Boot-collection
kexts in the collection on the guest's disk, but OpenCore injects ours only
into the copy in memory, and no file on the guest's disk has its UUID.

**Measured** on the kext as `make -C guest/kext` builds it: its symbol table
keeps every function (398 symbols in `__text`, 324 of them global), it has an
`LC_UUID`, and 384 of the 392 functions `otool -tv` lists (314 of the 319
global ones) start with `push %rbp; mov %rsp,%rbp`, the prologue fbt patches
on x86-64. `keepsyms=1` alone, which the lane's trace images of 11-01 had in
their boot-args beside `csr-active-config` 0x7f, does not change where the
probes' symbols come from (above).

So an image for tracing our kext sets three things: a `csr-active-config`
that allows dtrace, `keepsyms=1`, and `OSBundleForceDTraceInit` (true) in the
`Info.plist` of the ReimsGraphics.kext that OpenCore injects. `make -C
guest/kext DTRACE=1 BUILD=build/dtrace` builds that kext; a plain `make`
leaves the key out. Without `keepsyms=1` the kernel ignores the key for a
Boot-collection kext, logging `Ignoring OSBundleForceDTraceInit for Boot KC
Kext ai.aneesiqbal.ReimsGraphics` (**read** from xnu-12377.1.9 and
xnu-12377.121.6, macOS 26's sources; macOS 11's, xnu-7195, panics there
instead). With SIP on, dtrace makes no fbt probe whatever the kext sets
(`dtrace_fbt_probes_restricted`). Whether the three give our global
functions their probes is not yet measured. To check, as root in the guest
on such an image:
- `dtrace -l -P fbt -m ai.aneesiqbal.ReimsGraphics | wc -l` prints more
  than 0: about 314 entry probes, and their return probes;
- `log show --last boot --predicate 'eventMessage CONTAINS
  "OSBundleForceDTraceInit"'` prints no line.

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
of the Shared pool), and collapses it into huge pages as it preallocates it:
each of the prealloc's threads populates its band of the RAM, a share of its
whole 2 MiB units, and then collapses that band
(`qemu_prealloc_mem_collapse`, `util/oslib-posix.c`, which
`backends/hostmem.c` calls). The backend logs one line saying how many of the
RAM's bytes the collapse put on huge pages, in how long (the longest band's
collapse), and its first failure, then the number of threads and how long
their prealloc and collapse took. The share a host gets depends on its free
memory as the VM starts, and the line says what it got.

**Measured**: the collapse on the prealloc's bands (`3a5c026d`) against one
pass after the prealloc (`c143c2f4`). Each arm was started paused (`-S`) with
reims-ctl's own command line. The host was a Ryzen 7 8745H with 16 CPUs
(CachyOS, Linux 7.3.8; `enabled` always, `shmem_enabled` advise, `defrag`
defer+madvise), running an 8 GiB VM with 8 vCPUs and 16 prealloc threads,
with the RTX 3090 holding the device. Before each start, 16 GiB of the
host's NVMe was read to `/dev/null`, filling the job's 12 GiB memory cgroup
with page cache. Each run made one warm-up start, which is left out, then
four starts of each arm in the order A B B A A B B A:
- m3-max-100361: the time from QEMU's start to its first vCPU thread is
  equal. One pass took 760 to 780 ms (median 770), and the bands 740 to
  780 ms (median 760): the bands' slowest is not below one pass's fastest,
  and the ranges overlap. Every start of both arms put all of the RAM on
  huge pages. The bands' prealloc and collapse took 628 to 636 ms, against
  5 to 6 ms for the one pass's collapse after its prealloc, and neither
  showed in the time to the first vCPU. Before each start, 4.8 to 5.4 GiB
  of the host's free memory was in 2 MiB or larger blocks.
- m3-max-100312, an earlier run of the same job, in which only the time to
  the first vCPU was misread. There the collapse fell short of the whole
  RAM on 5 of its 9 starts, the warm-up among them ("Cannot allocate
  memory"), although 7.3 to 8.0 GiB of free memory was in 2 MiB or larger
  blocks before each judged start. The share on huge pages had a median of
  98.66% after one pass (100, 96.95, 97.31, 100) and 99.51% after the bands
  (100, 100, 99.02, 99.02).

The bands gain no time, and showed a larger share once, where collapses fell
short. They are kept as a built, correct change that is neutral, at the
cost of one more commit on the QEMU fork and a move of `vendor/qemu`. They
go if a later census of starts on a host where collapses fall short shows
the bands' share not above one pass's.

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
  file's pages too, so a view of one run goes by its pointer, held as
  below. It binds no several dma-bufs behind one buffer either, so a view
  more than one dma-buf holds is mapped from its files from the first and
  imported by its pointer (`vm.rs`, `past_one_dma_buf`), counted as above.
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
  debug (docs/conventions.md). With `REIMS_VGPU_STRICT=1` each ends the
  process at the call, naming the numbers.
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
  leased, if the RAM at a mapping per 4 KiB page would not fit.
- Each answer given for want of mappings, counted, at the first and at each
  power of two (after the first at debug), and in the degradation counts as
  `out-of-host-memory`.
- On a device that needs pages mapped from their files, an information line
  if imports of all of the guest's RAM, a mapping per 4 KiB page, would come
  within the headroom of the budget, with the `sysctl -w
  vm.max_map_count=...` value that covers them (2^23, 8,388,608, for a 16 GiB
  guest): past that, buffers and heaps not bound in a chunk are copied.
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
device node is the `kvm` group's on Ubuntu. A guest whose QEMU cannot open it
dies at boot on an AMD GPU, at its first no-copy buffer.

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
out and back (a restoring make,
`crates/reims-vgpu-vulkan/src/rt_platform/device.rs`, "Its restoring makes'
waits"). **Measured** on an Iris Xe (Mesa 26.2.6's ANV, Linux
7.3.1-1-cachyos) with a colour-grading benchmark of about 153 s in an x86-64
macOS 26.7.2 guest, two runs at each limit, alternated (potluck job
`m3-max-96592`, 2026-12-09). At the kernel's default of 1,024, the guest's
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

**Measured** on a Raptor Lake-P's Iris Xe (96 EUs, GuC
70.49.4, Linux 7.3.1, Mesa 26.2.6, iHD 26.3.5; KDE Plasma on the same GPU),
2026-11-16, x86-64 macOS 26.7.2 booted cold at master 818868564 with 8 vCPUs
and 8 GiB, through Safari's scroll, WebGL and video pages, H.264 and HEVC in
QuickTime Player, and three idle minutes (jobs m3-max-35697, m3-max-35741):
- with i915's defaults, nothing was reset. The longest runtime command buffer
  took 128 ms of GPU time (a render pass of Safari's scroll), and the two of
  452 and 794 dispatches media analysis sends at boot
  ([video/bugs.md](video/bugs.md), B26) 102 and 98 ms;
- with `rcs0`'s `preempt_timeout_ms` at 50 while QEMU made its contexts (set
  before QEMU started, restored at the QuickTime step), through the boot and
  Safari's pages, nothing was reset either;
- a reset of the whole GT through debugfs (`i915_wedged`, `rcs0`'s mask:
  with GuC, i915 resets the whole GT) while QuickTime played logged QEMU's
  context reset as above. The runtime made its `VkDevice` again in 209 ms
  (one command buffer failed as `GpuHang`), and the guest ran on with no
  fatal: QuickTime's decode session landed all its 1171 pictures, the next one
  1162. The desktop picture showed flat green from then to the run's end; the
  recovery's notice counted 449 textures whose contents were lost, 421 of them
  `Private`. KWin kept compositing.

### Linux hosts: NVIDIA's pipeline import budget

**Measured** on an RTX 3090 and an RTX 5080 Laptop GPU, NVIDIA driver
615.71.09: once a process has loaded about 29 MB of pipeline code from a
cache, `vkCreateGraphicsPipelines` answers `VK_PIPELINE_COMPILE_REQUIRED` for
the pipelines after it, so each of those compiles, 14 to 24 s for each of the
big glass pipelines (Xgc), on every boot: on the 5080 about 10 of them fit in
a process. The budget is the same whether the code comes from
`VkPipelineCache` data or from pipeline binaries (`VK_KHR_pipeline_binary`),
with the driver's own cache on or off, in one cache or twelve, and destroying
a cache gives none of it back. Only fewer bytes help: smaller shaders, fewer
pipelines per state.

### Linux hosts: a first boot's pipeline makes

The Vulkan platform gives the runtime a cache directory, `reims-vgpu-rt`
under the cache directory of the user QEMU runs as
(`crates/reims-vgpu-vulkan/src/rt_platform/device.rs`), where the runtime
keeps its lowered functions and pipeline caches. A guest's first boot on a
host fills it; later boots load from it.

**Measured** on 2026-11-20, on an RTX 2080 and x86-64 macOS 26.7.2, at
reims-vgpu c5e66703ba with metal2vulkan 9ea53f7acd. There were two boots
of the same guest disk on overlays, one after the other on the same host and
card: the first with the directory empty, the second with the 31.2 MiB the
first left there. Each ran the desktop, browser pages and a 3D benchmark's
first five scenes.

| | first boot | second boot |
|---|---|---|
| translations | 627 | 94 |
| translations loaded from the cache | 299 | 914 |
| pipelines created | 497 | 599 |
| pipeline creation, summed | 12.5 s | 3.7 s |
| translation, summed | 2.8 s | 0.45 s |

The benchmark's first scene loads in one long present gap: 7.5 s on the
first boot and 3.9 s on the second. The runtime made 147 pipelines inside it
in both boots, 4124 ms summed the first time and 442 ms the second. These
makes are a first boot's cost. The scene's other load gaps, 0.8 to 6.1 s,
hold no pipeline makes in either boot. Over the benchmark the guest presented
22.0 frames a second on the first boot and 23.4 on the second.

NVIDIA's driver keeps a disk cache of its own beside the runtime's,
`nvidia/GLCache` in the user's cache directory (by its README,
`XDG_CACHE_HOME`, else `.cache` under `HOME`). It keeps it only for a Vulkan
instance made while that directory exists, and does not make the directory
itself: an instance made before it exists keeps none, even once Mesa's
drivers or the runtime make the directory later in the same process.
**Measured** on 2026-11-20 on an RTX 2080 and an RTX 3090 (NVIDIA
620.70.06), with a program of our own that makes an instance, a device and 64
compute pipelines (jobs m3-max-59980, 59982, 59988 and 59989). With no
`.cache` in `HOME` the driver wrote nothing. With an empty `.cache` it wrote
492 KiB while the pipelines were made, and a later instance in the process,
made once `.cache` existed, wrote them too. How the process ended (the device
destroyed, `exit`, `_exit`, `SIGTERM` or `SIGKILL`) changed nothing. A user's
`HOME` has `.cache`, which `scripts/install-ctl.sh` makes for
`~/.cache/reims-ctl`. So a boot that stands for a user's first one starts QEMU
with a `HOME` that is empty but for an empty `.cache`. The two boots in the
table above started with a `HOME` that was wholly empty: the first left no
NVIDIA cache (four such boots on the 2080 left none), and the second started
without one and wrote 14 MiB.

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

QEMU had no identifier, so a guest's boot was cold not only the first time.
Its binary now carries an Info.plist with one, `ai.aneesiqbal.reims-vgpu.qemu`
(`vendor/qemu/pc-bios/qemu-Info.plist`), so its cache is its own, in a folder
of that name.

**Measured** on 2026-12-22 on an M3 Max with other jobs running (job
m3-max-110098), two boots of macOS 27.0.1 under HVF, one after the other, the
first with that folder missing. Between them a Metal program ran under Rosetta,
and through the second another held the shared cache open.

| | first boot | second boot |
|---|---|---|
| requests to Apple's compiler service | 640 | 94 |
| longest compile | 30.5 s | 3.5 s |
| first IOSurface on the display, after QEMU's start | 45.8 s | 12.8 s |
| `check-boot.sh` | all but `metal-app` (64 frames dropped) | all 18 |

In the first boot four of WindowServer's command buffers waited 26 to 32 s for
pipelines of that one shader, and the display showed its first surface 4 ms
after the wait ended. The compile pool was not the hold: 425 other compiles ran
meanwhile, and none waited longer than 1.7 s for a thread.

A release's first boot on a Mac still compiles everything. Most of the wait is
one WindowServer shader, 5.2 MB of Metal source from macOS 27's and 2.9 MB
from macOS 14.6.1's, whose compile took from 7 to 32 s in the day's boots, and
in which the display stood still (**measured** on 2026-12-22 on an M3 Max, from
macOS's log and QEMU's). To see what a boot compiled, read the service's lines
for QEMU's pid:

```sh
log show --last 10m --info --debug --predicate \
  'process == "MTLCompilerService" AND eventMessage CONTAINS "qemu_system"'
```

### Linux hosts: the guest's disk

`reims-ctl` gives a VM its system disk as an image file in the VM's
directory (qcow2 for a new disk), on QEMU's defaults (`cache=writeback`,
`aio=threads`) but for a qcow2 image's L2 cache, which may grow to 32 MiB
(`l2-cache-size=32M`: QEMU's own limit on Linux, and 8 MiB on Windows,
which maps 64 GiB of a disk of 64 KiB clusters, half a new disk; QEMU
keeps it to what the image's size needs). It is on NVMe for a VM
reims-ctl makes. A VM whose settings name no controller, as those of a VM
made before NVMe was the default do, has it on AHCI until a start with no
installer attached moves it to NVMe and names NVMe in the settings; settings
that name another controller keep it ("x86-64 macOS guests: the disk on
NVMe"). AHCI drops the TRIMs the guest sends (QEMU's default
`discard=ignore`). NVMe and virtio pass them to a qcow2 image of version 3,
which keeps their clusters (`discard=unmap,discard-no-unref=on`, "x86-64
macOS guests: the disk on NVMe"); for any other image NVMe drops them and
virtio passes them on freeing their clusters. Virtio has an iothread of its
own. On AHCI the guest's flush (FLUSH CACHE
EXT) is not queued: an x86-64 macOS 26.7.2 guest started no other disk
command while one ran, over 1,069 to 1,368
flushes a boot. On NVMe it went on reading and writing during its flushes
(4,870 to 17,485 commands a boot).

**Measured** on two CachyOS hosts (Linux 7.3.3; `/home` on btrfs,
`compress=zstd:1,ssd,discard=async`), each cold-booting macOS 26.7.2 on the
Radeon 780M from a reflink clone of the same disk, through a Safari page
load, a window resize and a scroll (2026-11-11 and 12; on the first host below jobs
m3-max-19441, 19474, 19602, 19604 and 19714, on the second 19679 and 19697). A
wait below is a span of 300 ms or more in which none of the guest's
outstanding disk commands completed, given per boot as a count and the
total time:
- On the first host's Lexar NM620 (DRAM-less), a single read, of the
  image's data or of btrfs's metadata, took 0.3 to 2.0 s now and then, and
  once every request on the device took 1.66 s at the same time. A guest
  command waits behind such a read, and a guest flush also waits behind
  btrfs's transaction commit, which comes every 30 s and took up to 2.5 s
  there. On QEMU's defaults six boots had 0, 0, 1 (0.44 s), 2 (0.94 s),
  2 (2.76 s) and 6 waits (3.91 s).
- On the second host's Samsung 970 EVO Plus, the SSD took at most 9 ms
  over a read, and no guest write took over 69 ms nor a flush over 177 ms.
  Six boots on AHCI, two of them on qcow2 overlays, had no wait but one
  0.33 s read 2 s into a boot, in the firmware; two on NVMe had none.

None of the other choices did better on the Lexar than the defaults in the
same jobs:
- `aio=io_uring`: no wait, and one of 1.01 s, within the defaults' spread;
  that one was a flush writing back about 1 GB the guest had just written
  into the host's page cache.
- A nodatacow image (made in a `chattr +C` directory): 3 waits (2.66 s) and
  6 (6.16 s). Before writing in place, btrfs checks that no other file
  shares the extent, reading the extent tree, and the flushes' fsyncs
  waited on those reads, up to 1.95 s.
- `cache=none`: 6 waits (5.92 s) and 6 (3.64 s). Btrfs writes a direct
  write to a checksummed file through the page cache, under the inode's
  lock, which held every other read and write of the image for up to
  729 ms; and the guest's reads
  no longer hit the host's page cache, so more of them met the SSD's slow
  reads: 29 and 16 of the guest's reads took over 500 ms in a boot, against
  0 or 1 on the defaults.
- NVMe, with `discard=unmap` on its drive as reims-ctl gave it then:
  4 waits (2.51 s) and 7 (7.72 s). The guest's TRIMs reach btrfs as
  punched holes, one of which waited 831 ms for the image's inode lock.

What NVMe does gain is the boot: the guest answered SSH 9 to 10 s after
QEMU started in three NVMe boots of four, on both hosts, against 17 to
19 s in every AHCI boot; the fourth, on the Lexar, took 22 s.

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
on reflink clones with `restrict=on`, `m3-max-29907` and `m3-max-29908`). A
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
  job `m3-max-29818`).

**A longer poll.** The jobs below set `kvm.halt_poll_ns` live inside the
job and put it back at its end. In one boot per host, at 200 µs, 1 ms, 4 ms
and 200 µs again: 30 s of the idle desktop, 40 s of Safari playing H.264
1080p60, then the probe, and the `single.sleep` and `tex1.sleep` cases of
kcall_split, which times the guest's commit of a Metal command buffer after
its thread slept (medians of 500). Then Geekbench 7.1.0's Metal timed pass,
one cold boot per value, in the order 200 µs, 4 ms, 1 ms, 200 µs. Jobs
`m3-max-30079` on the 8745H's Radeon 780M and `m3-max-29946` on the 13900H's Iris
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
of jobs `m3-max-29907` and `m3-max-29908`, 7.98 CPUs on the 8745H, its package
at 5.97 W where the idle windows without it drew 3.2 to 4.0 W, and 8.0 CPUs
on the 13900H, at 20.1 W where they drew 16.8 to 19.5 W but for one of 23.8 W.
On the 8745H the cold costs stay: the guest's 2 ms wake took 22 µs and its
CPUID after 2 ms 4.1 µs.

## Windows hosts

Windows hosts are being brought up on a Mac mini 2018 (Windows 11
26H2, i7-8700B, 64 GiB, Intel UHD 630), where `scripts/install.ps1`
installs reims-ctl as README.md says ("Windows hosts: installing", below).
QEMU builds there in MSYS2's CLANG64 environment (clang and lld; QEMU builds on
Windows only with MinGW, `vendor/qemu/docs/about/build-platforms.rst`), and
runs x86-64 guests under WHPX, the Windows Hypervisor Platform
(`-accel whpx`):

```sh
../configure --target-list=x86_64-softmmu --enable-whpx --enable-sdl \
  --enable-gtk --enable-slirp --disable-rust --disable-docs --disable-werror
```

**Measured** on the Windows host (2026-11-15, clang 23.1.5): configure took 169 s
and `ninja -j12` 349 s for a clean build; the binary's accelerators are tcg
and whpx. Without a `reims-vgpu.pc` on its `PKG_CONFIG_PATH`, configure finds
no library ("Run-time dependency reims-vgpu found: NO") and leaves
`reims-graphics-pci` out.

The library builds there too: `cargo xtask dist`, run in CLANG64 with
Rust's `x86_64-pc-windows-gnullvm` target, writes the dist tree
([architecture.md](architecture.md) 11.3), and configure takes it as on
Linux, with `PKG_CONFIG_PATH=<target>/dist-vulkan/lib/pkgconfig` and
`--enable-reims-vgpu`. meson's static lookup links `libreims_vgpu.a` by its
path, and the binary imports no DLL of the library. **Measured** on the
mini (2026-11-15): the library's release build took 14 min 47 s from an
empty target (`m3-max-32508`); renaming the archive's globals and linking
the DLL then took 30 s, and a dist of the same build again 12 s, leaving
the tree's files as they were (`m3-max-32649`). configure took 113 s with
the library and `ninja -j12 qemu-system-x86_64.exe` 293 s, beside SDL
2.32.10's DLL (`m3-max-32660`).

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
  **Measured** on that host (2026-12-07, reims-ctl `57b71e38`, QEMU at
  `cb715e98`), six cold boots of a macOS 26.7.2 guest on the reims-graphics
  device, alternating `-accel whpx` and the switch in `reims-ctl`'s command,
  three of each (medians, and the spread: the largest less the smallest,
  over the median):
  - QEMU's start to the Dock: 31.71 s (4.3%) without the switch and 30.97 s
    (1.3%) with it;
  - a CPU loop in one process per vCPU, timed by the guest: 5.56 s (13.9%)
    and 5.35 s (4.8%); in one process, 4.59 s both ways.

  Both gaps, 2.4% and 3.8%, lie inside the spread of the boots without the
  switch: no gain is shown, on one host.
- **`ssd` stays at its default.** `ssd=off` would give the partition no
  separate security domain and the guest none of the processor features
  IBRS, STIBP, IBPB, SSBD, IBRS_ALL and PSFD (`target/i386/whpx/whpx-all.c`).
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
    at its init (now of the vCPU of a partition of its own with the guest's
    partition's processor, the table above) and, where it is refused,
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
    QEMU answers MISC_ENABLE (the table above). The guest then reached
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
device of the host's, where reims-ctl passes none through (its USB
passthrough is for VMs on Linux hosts, `crates/reims-ctl/src/usb.rs`).
reims-ctl attaches nothing through it yet: no VM it starts has a
`usb-redir` device. The build gets the parser from MSYS2's
`mingw-w64-clang-x86_64-usbredir` package, and the install stops where the
QEMU it staged lists no `usb-redir` device.

With `REIMS_INSTALL_SKIP_HOST_CHECKS=1` in its environment, install.ps1
skips the hypervisor platform's step, its check and its turning on, and
install-ctl.sh, which gets the variable in CLANG64's login shell, skips its
own check of the platform; every other step runs as without it. On Linux the
same variable skips install-ctl.sh's checks of the host for VMs (KVM,
`/dev/udmabuf`, `vm.max_map_count`, `min_ttl_ms`, the USB udev rule and the
kvm group), and on a Mac it skips nothing (each script's header).

**Measured** on the Windows host (2026-11-16, `m3-max-36191`), in a scratch MSYS2
extracted from MSYS2's base archive (its package list of 2026-09-27, so the
update step had work to do) and a scratch user profile with rustup's
`rustup-init` run there beforehand:
- MSYS2's extraction and first login took 40 s, `rustup-init` 29 s, and
  install.ps1 1,083 s: 19 min in all. Of install.ps1's time, the library's
  release build took 6 min 4 s. QEMU's install has 68 CLANG64 DLLs beside
  it.
- install.ps1 again took 62 s, and `reims-ctl update` from PowerShell, with
  the checkout unchanged, 52 s, replacing its own running binary.
- `doctor` then passed every line: the hypervisor platform on and a
  hypervisor running, the UHD 630, no recording device, a signed-in
  desktop.
- The user's PATH and rustup's uninstall entry in the registry were as
  before.
- Before the Windows build turned QEMU's guest agent off, its configure
  stopped there for want of `windmc` (`m3-max-36094`); before install-ctl.sh
  tried it for a minute, the move of QEMU's staged install failed once with
  "Permission denied" (`m3-max-36159`).

**Measured** on the Windows host (2026-11-16, `m3-max-36662`), with a scratch user
profile whose rustup `rustup-init` made with the `x86_64-pc-windows-msvc`
default host and the stable toolchain as its default, as a Windows user's
usually is: install-ctl.sh took 943 s (the library's release build 6 min
9 s), installing `nightly-2026-11-03-x86_64-pc-windows-gnullvm` beside the
user's toolchains. `rustup default` still named
`stable-x86_64-pc-windows-msvc` afterwards, and the user's PATH and rustup's
uninstall entry were as before. reims-ctl.exe and reims-util.exe import the
Universal CRT's `api-ms-win-crt-*` and no `VCRUNTIME140.dll`, which an MSVC
build imports. `doctor` passed every line. The Windows host's own rustup has the
MSVC default host too, with Visual Studio 18's build tools, so builds for
that host link there; no host here lacks them.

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

App launches were within each other's spread (5.83 s against 6.05 s). An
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
(`crates/reims-ctl/src/compact/holes.rs`), unless the disk has snapshots. **Unknown**: how much
comes back from a macOS guest on a Windows host, and what its disk waits
while a range is freed, as no macOS guest has run there with it.

### Windows hosts: guest RAM in a section

QEMU's anonymous RAM on Windows comes from VirtualAlloc, private to the
process: no second mapping can share its pages, as `mach_vm_remap` shares a
Mac's, so the library could not view a guest buffer's pages in place over
it. Shared RAM (`memory-backend-ram,share=on`, as every RAM_SHARED block) is
a view of a section the paging file backs (`CreateFileMapping` with
SEC_COMMIT, then `MapViewOfFile`, `6c2cae16`), committed whole as
VirtualAlloc's memory is. The RAMBlock keeps the section's handle
(`qemu_ram_get_section`), which `reims-graphics-pci` hands the library with
each range's offset in the section, and the library maps views of the
section's pages (`MapViewOfFile3`) that share the pages WHPX maps into the
guest. The guest's RAM is one block, so
`-machine q35,memory-backend=ram -object memory-backend-ram,id=ram,size=4096M,share=on`
makes one section of it.

**Measured** on the Windows host (2026-11-15), booting Sequoia's recovery image
(Darwin 24.4.0) on a 15.8.2 VM's OpenCore and OVMF under WHPX, with
vmware-svga, 6 vCPUs, 4 GiB and `-display gtk`, each run with the machine
to itself, QMP screendumps every 15 s, then QEMU's CPU time and memory read
60 s apart (`m3-max-32230` share=on, `m3-max-32232` share=off):
- share=on: QEMU's trace shows one 4 GiB section (`win32_map_alloc
  size:4294967296`), and WHPX maps its view (`WHvMapGpaRange`) as it maps
  VirtualAlloc's memory. The Recovery window was up 2:09 to 2:24 after
  QEMU's start, as with share=off.
- Idle at the Recovery window, 7 minutes in: 0.45 CPUs with share=on and
  0.48 without; working set 0.81 and 0.78 GB, peak working set 4.26 and
  4.27 GB. Private bytes were 0.78 GB with share=on, where the section holds
  the guest's RAM, and 5.03 GB without.
- QEMU quit over QMP and exited 0 both ways.

### Windows hosts: first touch and the working set

What a guest page costs the host under WHPX the first time the guest touches
it, and whether Windows keeps it. **Measured** on the Windows host (2026-11-18,
development f55cab82f, a macOS 26.7.2 guest with 8 vCPUs and 16 GiB, on the
reims-graphics device). A probe in the guest touched one byte in each 4 KiB
page of the memory it took. A tool on the host counted QEMU's page faults
and working set, and read with `QueryWorkingSetEx` which pages of QEMU's RAM
view and of the device's 1 GiB region (`RegionMemory`, a section view of
the library's own) were in the working set. QEMU ran at memory priority 5,
as a user's shell starts it, except where this section says otherwise
(Memory priority, below).

The table gives what a touch cost the vCPU that made it, a page being
4 KiB and a MiB 256 pages. The idle column is boots A and B (`m3-max-49843`,
`m3-max-49859`), the only ones with the host to themselves. QEMU ran at
priority 4 in them, and their host faults per page show that no page they
timed was one Windows had taken out. The loaded column is boot H
(`m3-max-50047`), at priority 5 beside another job's build, which made
each touch about 1.5 to 1.8 times as slow with the same fault counts, the
guest-side work of a host-backed page included.

| what the guest touched | idle | priority 5, loaded | host faults per page |
|---|---|---|---|
| fresh guest RAM | 21.4 us, 5.47 ms a MiB | 32.3 us, 8.26 ms a MiB | 1.0 to 1.3 |
| guest RAM the host has backed (freed in the guest and taken again) | 1.48 us, 0.38 ms a MiB | 2.60 us, 0.67 ms a MiB | 0.00 to 0.01 |
| the region, first touch | 20.1 us, 5.14 ms a MiB | 33.9 us, 8.67 ms a MiB | 1.0 to 1.2 |
| the region, a freed block taken again at its offset | | 0.44 us, 0.11 ms a MiB | 0.01 |
| a page in the working set | | region 0.01 us, RAM 0.02 to 0.15 us | 0 |
| a page taken out of the working set (`EmptyWorkingSet` on QEMU), touched again | | 19 to 32 us, 5.0 to 8.1 ms a MiB | 1.0 to 1.7 |

The last row comes from boots C, D, E and G2 (`m3-max-49913`, `49942`,
`49964`, `50023`), touched at once or 15 s after the trim, while the
guest's other vCPUs faulted the rest of the process back too.

- **The region in use.** At the desktop the region held 10,414 (E,
  `m3-max-49964`) and 9,212 (H) of its 262,144 pages: 41 and 36 MiB, 4.0
  and 3.5%. The guest touched them all between QEMU's start and the
  desktop, up to 1,878 pages (7.3 MiB) in one 332 ms window with no present
  in it. A walk of app launches, and in H a 3D page drawing at 32.2 fps for
  15 s, touched no further region page.
- **The largest first-touch burst between two presents.** In E's walk,
  51,103 page faults in one present interval of 1,636 ms, which grew the
  working set by 50,695 pages (198 MiB) of guest RAM: about 1.1 s of fault
  time at the idle rate, spread over the vCPUs that touched it. In H's
  walk, 45,333 faults in 247 ms; in its 3D phase, 69,971 faults in a
  9,411 ms interval, where the present interval was 38 ms at p50 and 4.97 s
  at p99. Before the desktop, up to 232,921 faults in 3.1 s. At priority 5
  each of these bursts was first touches, with no page re-faulted.
- **Memory priority.** A process starts at its creator's memory priority,
  and potluck's Windows jobs run at 4 where a user's shell runs at 5. At 4,
  Windows took pages of QEMU's RAM and region out of its working set with
  36 to 47 GB available: 703,604 RAM and 9,637 region pages in a 300 s walk
  (`m3-max-49913`). A soft working-set minimum of 18 GiB, above the whole
  working set, did not stop it (`m3-max-50023`: 971,197 and 8,515). At 5
  from its start QEMU lost no page in 361 s of the same walk
  (`m3-max-49964`), nor in H's 211 s (`m3-max-50047`). At 4 the guest
  faulted the pages back in bursts: 14,234 RAM pages (56 MiB) in the worst
  5 s window of `m3-max-50023`, about 0.3 to 0.45 s of fault time at the
  last row's cost. QEMU's quota was Windows' default soft pair throughout
  (200 KiB and 1.38 MiB), and potluck's job object sets no working-set
  limit. A Windows job that boots a guest or times anything sets its shell
  to memory priority 5 first ([lessons.md](lessons.md)).
- **Not touched at start.** reims-ctl asks no `prealloc` of the RAM
  backend on Windows, so the first touches above run on the guest's vCPUs.
  A `prealloc` would touch the pages as QEMU starts, on one thread, and
  leave every page resident and dirty from then on, so a host short of RAM
  would page out pages the guest never touched.

### Windows hosts: the Shared pool

An x86-64 guest on a Windows host takes its buffers' slabs from the device's
Shared pool, as on Linux and macOS
([graphics-kext/design.md](graphics-kext/design.md), "The Shared pool").
What a pool block costs it under WHPX beside a region block was
**measured** on the Windows host (2026-11-19). The guest was macOS 26.7.2 with 8
vCPUs and 16 GiB on the reims-graphics device, under QEMU at memory
priority 5, each boot with the host to itself. The build was development
2b61416c7 with the pool offered (on) and as it was (off), both with timing
logs added.

What backs each range: the page census is `QueryWorkingSetEx` over QEMU's
allocations of 64 MiB or more (`m3-max-51834`), and the flags come from
the code.
- Guest RAM is QEMU's view of a section (`CreateFileMapping` with
  SEC_COMMIT, then `MapViewOfFile`).
- The region is the library's own SEC_COMMIT section, viewed into QEMU.
- A pool piece is the library's memory (`HostBlocks`, through the process
  heap, which takes it from VirtualAlloc): 270,536,704 bytes committed for
  a 256 MiB piece, every 4 KiB page of it touched before the piece goes
  out.
- All three are PAGE_READWRITE in 4 KiB pages, none large, and WHPX maps
  all three Read, Write and Execute (`WHvMapGpaRange`). RAM and the region
  go through QEMU's memory listener, a piece through `whpx_map_ahead`.

Frames, in four boots that rotate on and off (`m3-max-51864`, `51888`,
`51908`, `51928`): presents a second and the frame time's p95, over the
desktop at idle, the Apps view opened and closed three times, and a WebGL
page in Safari.

| boot | desktop | apps | 3D page |
|---|---|---|---|
| on 1 | 47.2/s, 17.9 ms | 48.0/s, 17.8 ms | 49.5/s, 18.0 ms |
| off 1 | 47.2/s, 17.8 ms | 48.8/s, 18.2 ms | 47.0/s, 17.9 ms |
| on 2 | 47.1/s, 17.8 ms | 49.4/s, 18.0 ms | 47.7/s, 17.8 ms |
| off 2 | 49.5/s, 18.1 ms | 48.3/s, 18.0 ms | 47.0/s, 17.9 ms |

The means with the pool on, against off:
- the desktop drew 2.5% fewer presents a second, the apps 0.3% more and
  the 3D page 3.4% more;
- each p95 was within 1.1% of off's.

The p99 was about 233 ms in every window of both arms: on the Windows host, 1.6 to
2.3% of present intervals ran past 41.7 ms, up to about 235 ms, pool or no
pool.

Bandwidth: a probe in the guest stored into and loaded from each kind of
memory, from one thread over 64 MiB and from 8 threads over 32 MiB each at
once, in 5 rounds that rotate the kinds. The table gives each rate's median in MB/s.

| boot | memory | one thread's store | one thread's load | 8 threads' stores | 8 threads' loads |
|---|---|---|---|---|---|
| on 1 | pool | 8,073 | 13,113 | 15,863 | 25,075 |
| on 1 | region | 9,469 | 12,458 | 13,878 | 23,926 |
| on 2 | pool | 9,963 | 14,789 | 11,945 | 23,983 |
| on 2 | region | 11,574 | 13,585 | 13,465 | 32,050 |

- One thread's stores into a pool block ran 14% under a region block's in
  both boots that had the pool.
- Every other rate differed by less than its spread from boot to boot. The
  region's alone ran 6,795 to 11,574 MB/s for one thread's store across the
  four boots, and 22,846 to 32,050 for 8 threads' loads.
- On Linux the same probe put the pool within 5% of the region
  (a Ryzen 7 7840HS under KVM, `m3-max-51954`). One thread stored 28,531
  MB/s into the pool and 29,991 into the region, and 8 threads loaded 77,731
  and 78,000. There, QEMU madvised each piece HUGEPAGE, as it does, and none
  to all of a piece was in huge pages, against 202 of the region's 268 MiB
  resident.

Making a piece: the pool starts with no piece, so the guest's first take
waited for one to be made and mapped. That take, 128 KiB, waited:
- 58.7, 54.1 and 47.7 ms (`m3-max-51768`, `51864`, `51908`);
- of that, 39.9 to 49.3 ms making the block (its allocation, and a touch of
  every page) and 6.5 to 7.2 ms QEMU's add of it, its map ahead.

Every later take of the guest's found room: 64 to 73 of them a boot, which
waited 0.68 to 0.81 ms at p50 and 5.9 ms at most. Each piece's populate
(`WHvAdviseGpaRange`) took 38 to 59 ms at p50 and 121 ms at most, behind its
add's answer.

### Windows hosts: sound

Of the Windows build's audio backends (none, dbus, dsound, wav, as
`reims-ctl doctor` lists them), `dsound` plays on the host's own devices,
and is reims-ctl's default there. Until vendor/qemu `e887a6a1` its
realize, as QEMU started, opened Windows' default output and recording
devices, and QEMU exited where the output device failed, and before
`e435673c` where the recording device failed too (read from code:
`audio/dsoundaudio.c`, `audio_dsound_realize`).
**Measured** on the Windows host (2026-11-16, `m3-max-36142`, QEMU at `979d171c`,
realized paused): it has two output devices and no recording device
(`waveOutGetNumDevs` 2, `waveInGetNumDevs` 0), and QEMU exited with "Could
not initialize DirectSoundCapture" on `dsound`, on `dsound` with
`in.voices=0`, and on `dsound` beside a `none` audiodev for the input
device alike; on `none` it realized. So none of these options avoided it,
and the walk's VM started only on `wav` (`m3-max-35999`, where three
`afplay` pings in the guest grew `qemu.wav` from 442 KB to 1.66 MB).

From `e435673c` the recording device was optional: where it couldn't be
opened, `dsound` played and logged the failure, and an input voice on it
then failed to initialize (read from code). `reims-ctl` counts Windows' devices
as `waveOutGetNumDevs` and `waveInGetNumDevs` do at each start
(`os::sound_devices`), and routes a VM on `dsound` by them
(`qemu::sound_routing`): with no recording device the input device,
`audioin`, gets an audiodev of its own, `none`, and the guest records
silence; with no output device the VM's sound is all `none`. The start
says so, and `doctor` says which devices there are.
**Measured** on the Windows host (2026-11-16, `m3-max-36258`, QEMU at
`e435673c`): the three runs above that exited all realized, and a VM on
`dsound` started with its input device on `none`, the start warning so. The
guest listed an output and an input "Apple Virtual Sound Device", and
`afplay` of a system sound exited 0 (no one listened at the host).

From vendor/qemu `e887a6a1`, `dsound` opens no device at its realize, which
loads `dsound.dll` and finds `DirectSoundCreate` and
`DirectSoundCaptureCreate` in it. Each voice opens its direction's default
device as it starts, and the voices of a direction share it (read from code:
`audio/dsoundaudio.c`, `audio/dsound_template.h`). So QEMU starts on `dsound`
whatever devices Windows has, and reims-ctl's routing above is unchanged.
- A voice whose device can't be opened, or whose buffer or device is lost,
  logs one line, "dsound: playback buffer unavailable (HRESULT ...)" or
  "dsound: capture buffer unavailable (HRESULT ...)", and tries again at
  most once a second (`DSOUND_RETRY_NS`). When it works again it logs
  "dsound: playback buffer recovered" (or "capture buffer recovered").
- A lost playback buffer is restored in place where DirectSound restores
  it; a capture buffer is made again. An error that names the device
  (`DSERR_NODRIVER`, `DSERR_BUFFERLOST`, `AUDCLNT_E_DEVICE_INVALIDATED`,
  `DSERR_INVALIDCALL`, `DSERR_GENERIC` and a few more) closes the device the
  direction's voices share, and each voice opens the next one.
- While it has no device, an output voice drops the guest's audio at the
  voice's rate by the virtual clock, so the guest's stream keeps its pace
  and nothing plays; an input voice gives the guest no audio at all, not
  silence.

**Measured** on the Windows host (2026-12-08, job `m3-max-93512`, a program
of ours calling `DirectSoundCaptureCreate` as the backend does, on the host
with no recording device): each call failed with `DSERR_NODRIVER` in 95 µs
at the median (p10 94.4 µs, p90 98.8 µs, at most 129 µs, over 100 calls),
and a process's first call took 47 to 53 ms. So a capture voice's retry
costs about 0.1 ms a second. An output device's open (`DirectSoundCreate`
and its cooperative level), which a voice makes when its device comes back,
took 3.9 ms at the median.

**Measured** on the Windows host (2026-12-08, job `m3-max-93518`, QEMU at
`e887a6a1`, reims-ctl's command for a 26.7.2 x86-64 guest, a two-tone sine
at -70 dBFS played by `afplay`), from QEMU's log, its `virtio_snd_*` traces
and its audio session's peak meter:
- From QEMU's start to the Dock and through a 30 s tone, QEMU logged no
  `dsound:` line. The guest completed 11 to 12 periods a second, and QEMU's
  session on the default output was active at the tone's level.
- With a 70 s tone playing, the default output was moved to the host's
  other output and back, and then the output QEMU played on was disabled
  for 10 s and enabled again (by the Sound control panel's own calls).
  QEMU logged nothing: Windows moved its session to the other output and
  back.
- With both outputs disabled for 6 s, QEMU logged "playback buffer
  unavailable (HRESULT 0x88780096)", `DSERR_BUFFERLOST`, once. The guest
  went on completing 10 to 12 periods a second, and its 70 s tone took
  70.8 s. Less than 0.5 s after the outputs came back, QEMU logged
  "playback buffer recovered", and its session was active at the tone's
  level again.
- With no output device, a `DirectSoundCreate` of our own program failed
  with `DSERR_NODRIVER` in 163 µs at the median (10 calls, after a first of
  10.4 ms), so an output voice's retry costs about 0.16 ms a second.

On `dsound`, a guest's sound clicked: QEMU wrote audio into the part of
DirectSound's buffer that DirectSound had already mixed. **Measured** on the
mini (2026-11-24, job `m3-max-73329`, vendor/qemu `0c91b471`). The guest
was a 26.7.2 x86-64 guest on reims-ctl's default `-audiodev`. It played a
steady sine of 997 Hz and 1499 Hz for 200 s. The host's output was captured
by WASAPI loopback, and a break in either tone's phase or amplitude counted
as a click. There were 360 clicks in 194.5 s at rest (111 a minute). With
the guest's browser drawing a busy page there were 555 in 193.4 s (172 a
minute). QEMU's `virtio_snd_*`, `audio_*` and `dsound_*` traces showed why:
- The guest posts one 85.33 ms period at a time (32,768 bytes, f32 stereo at
  48 kHz), without waiting for completions. Its posts fall on a 41.67 ms
  grid: 83.3 ms apart, and 125 ms apart about once in 21. Within 20 s they
  drift 42 ms against the host's clock at rest, and 54 ms busy.
- QEMU's audio timer, every 10 ms on the main loop, ran 10.9 ms apart at
  the median. Its longest gap was 16.2 ms at rest and 30.2 ms busy.
- dsound's buffer was 92.88 ms: 4096 frames at the mixing engine's
  44.1 kHz. DirectSound's write cursor leads its play cursor by 30 ms (in
  the traces after the change, below). A voice took all the space up to the
  play cursor as free, and wrote at its own position even after the write
  cursor had passed it.
- The traces covered 908 of the clicks. 905 of them came within 0.2 s of a
  period written with under 30 ms in the buffer ahead of the play cursor.
  That is behind the write cursor, in audio DirectSound has already mixed.
  The click kept the tone's level and caused no time shift. Its phase jumps
  (2.4 rad at 997 Hz, 1.3 rad at 1499 Hz) match the same tone 92.88 ms
  earlier, one turn of the buffer back (0.60 and 0.23 of a cycle).

From vendor/qemu `0c0ac356` a dsound voice writes only past the write
cursor (read from code: `audio/dsoundaudio.c`):
- When the voice starts, it places its write position half its buffer past
  the write cursor, with silence before it. It does the same again whenever
  the audio written runs out before the write cursor, which gives a gap of
  silence. The trace event `dsound_place_out` records each placement, and
  `gap=1` marks a gap.
- It counts its fill from the play cursor's advance, and never writes over
  audio not yet played (`dsound_buffer_get_free`).
- It clears what the play cursor has passed, so a gap plays silence rather
  than the buffer's audio from a turn earlier.
- The output buffer's default is now 185.76 ms. Until vendor/qemu
  `4d205af8` the reserve was half of it, 92.88 ms (below).
reims-ctl's `-audiodev` is unchanged.

**Measured** after the change, the same way (2026-11-24, job
`m3-max-73497`, vendor/qemu `0c0ac356`): 0 clicks in 194.5 s at rest and 0
in 194.0 s busy, with no gap. The write position stayed at least 73.5 ms
past the write cursor at rest, and 82.9 ms busy. The added latency is about
the reserve: 90 ms at the median. A period's first frame waited this long to
play (ms, p0.1 / median / maximum):
- rest: 105.5 / 134.2 / 165.5, against 16.4 / 44.4 / 72.4 before;
- busy: 114.2 / 143.5 / 172.9, against 7.5 / 53.9 / 92.2 before.
In both phases, at least 99% of the guest's periods completed before its
next post (`latency_bytes` 0). Before the change, more than one in ten of
the busy run's periods completed after the next post. A first run after
the change (`m3-max-73465`) is not counted. The host was slow before QEMU
started: 10 ms waits after `timeBeginPeriod(1)` took 24.4 ms at the median
and 50.8 ms at p99. In the other two runs they took 10.1 ms at the median
and 11.1 to 11.2 ms at p99. In that slow run, QEMU's timer ran up to
137 ms late, the guest's posts came up to 334 ms apart, and the voice had 59
gaps at rest.

From vendor/qemu `207be587` and `4d205af8` the guest's audio waits less
(read from code: `hw/audio/virtio-snd.c`, `audio/audio-be.c`,
`audio/dsoundaudio.c`):
- virtio-snd's TX handler has the audio backend write the guest's audio as
  soon as it has queued the guest's messages, not at the audio timer's next
  run. It calls `audio_be_kick`, which a mixing-engine backend answers with
  `audio_run`, as its timer does. The timer keeps its 10 ms period, and the
  trace event `audio_run_poll` names these runs `kick`.
- dsound's reserve past the write cursor is 60 ms (`DSOUND_RESERVE_US`), not
  half the buffer.

The 92.88 ms reserve held three things. The first is the guest's posts:
their arrivals spread over 43.8 ms at rest and 45.7 ms busy about their
pace in the runs after the first change, and over 43.6 and 52.2 ms in the
run before it. The second is the timer's wait for each post: 5.5 ms at the
median at rest, at most 13 ms, with the timer's runs up to 30 ms apart
busy. The third is DirectSound's cursors, which move in 10 ms steps. It had
been sized as the 61 ms that the fill at a period's arrival ranged, plus a
timer run 30 ms late, but the 61 ms already held the timer's wait, so that
counted the timer twice. With the kick a post waits at most 3.6 ms for its
write, and the reserve covers the guest's spread and a cursor step.

**Measured** on the Windows host, the same way (2026-11-24 and 25; 200 s at rest,
then 200 s busy). Where the stream starts on the guest's 41.67 ms grid
decides how near the reserve the later posts come, and a run starts where
it happens to. So each run's trace was also replayed from every post as the
stream's start: that post's write placed the reserve past the write cursor,
the later margins moved with it, and each fall below the write cursor
counted as a gap. "Needed" is the smallest reserve with no gap at any
start: the margin's largest fall from a post's write to any later read.

| vendor/qemu (job) | reserve | clicks, rest / busy | fill at a period's write, median (ms) | needed, rest / busy (ms) | gaps at the worst start, rest / busy |
|---|---|---|---|---|---|
| `0c0ac356` (`m3-max-73497`) | 92.88 ms | 0 / 0 | 134.2 / 143.5 | 62.0 / 60.0 | 0 / 0 |
| kick, a test build (`m3-max-73621`) | 64 ms | 0 / 0 | 110.0 / 110.0 | 50.7 / 56.0 | 0 / 0 |
| kick, a test build (`m3-max-73644`) | 56 ms | 0 / 0 | 97.3 / 101.3 | 51.3 / 56.7 | 0 / 1 (of 2235 starts) |
| `4d205af8` (`m3-max-73673` at rest; `m3-max-73700` and `m3-max-73711` busy) | 60 ms | 0 / 1 and 0 | 104.0 / 97.3 and 98.7 | 51.3 / 58.0 and 53.3 | 0 / 0 and 0 |

The busy runs at 60 ms took the whole machine (`--exclusive`). The one
click in `m3-max-73700`'s busy run, 28.8 s in, was a 4.75 ms skip with no
silence. The voice had no gap there: its margin past the write cursor
stayed over 50 ms, and the guest's posts came on their grid. Its cause is
not found. In `m3-max-73711`, whose busy run had no click, the guest's
`coreaudiod` logged no overload, skip or glitch; `m3-max-73700` did not
read that log. A fill's median moves with the start phase as well as the
reserve: 97.3 to 104.0 ms at 60 ms. The busy phase of `m3-max-73673` is not
counted: another job ran on the Windows host beside it, the timer's runs came up to
47.6 ms apart, and the guest's posts strayed up to 491 ms from their pace.
It had 131 clicks and 18 gaps.

On a Linux host, with the kick, the guest's sound had no click and the
timer kept its period (no run without the kick was made there to compare).
**Measured** on a Ryzen 7 7840HS host (2026-11-25, job `m3-max-73666`,
vendor/qemu `4d205af8`): a 26.7.2 x86-64 guest with reims-ctl's sound
(`pipewire`) played the same tone into PipeWire's default sink, the node's
analog output, whose monitor `parec` recorded.
That gave 0 clicks in 203.0 s at rest and 0 in 203.0 s busy. The timer's own
runs came 10.34 ms apart at the median at rest and 10.15 ms busy, at most
20.56 and 11.70 ms, with no late run (`audio_timer_delayed`). There was one
kick per post, 2,413 in each phase. The device realized paused (`-S`) first
and quit with exit 0.

The guest's own grid sets the floor. Its posts spread over 43.6 to 52.9 ms
in these runs whatever the device does, and DirectSound adds its 30 ms lead
and 10 ms steps. So at this reserve a period's write waits about 100 ms to
play, and the worst start of a run needed up to 58.0 ms of reserve.

From vendor/qemu `364cd364` a dsound voice trims its rate to its guest's
posts and its device's clock (read from code: `audio/trim.h`,
`audio_trim_*`; `audio/dsoundaudio.c`; `audio/mixeng.c`,
`st_rate_set_out_mhz`; `audio/audio-mixeng-be.c`, `audio_pcm_hw_trim_out`):
- A stream still starts 60 ms past the write cursor, which its first posts
  need at any phase of the guest's grid. At each read with audio flowing the
  voice takes its margin past the write cursor, and every 2 s it closes a
  bucket with the margin's least.
- The mixing engine resamples the guest's audio to the device's rate. The
  voice moves that rate a little over or under its own: 1 Hz for each
  millisecond the least of the last five buckets stands past the 15 ms it
  keeps, so the margin comes down to 15 ms, and the device's drift taken off
  too. The drift is the slope of the buckets' least margins, with what the
  trim itself played out added back, over the last 60 s once 30 s are in.
  The offset stays within 1000 ppm of the voice's rate: 44 Hz at 44.1 kHz,
  1.7 cents of pitch.
- The resampler goes on from where it stands when its rate moves, so the
  audio has no step.
- A gap keeps 10 ms more, up to 45 ms, and starts the buckets again; the
  drift stays.
- The trace event `dsound_trim` records each bucket: its least margin, the
  drift in mHz, the margin kept and the offset.

A first build of the trim moved DirectSound's own frequency
(`IDirectSoundBuffer_SetFrequency`, with `DSBCAPS_CTRLFREQUENCY`), and it
clicked. **Measured** on the Windows host (2026-12-02, job `m3-max-78976`): 33 to
42 ms after each change of the frequency, of any size, the audio moved by 4
to 19 us, a phase step of up to 0.12 rad at 997 Hz with no change in level.
35 of the 56 changes at rest crossed the click threshold, 10.8 a minute.

**Measured** on the Windows host (2026-12-02), as above: 200 s at rest, 200 s busy,
then 840 s at rest with the device forced 10 Hz fast (+227 ppm). A scratch
build of each vendor/qemu, never landed, set the buffer's DirectSound
frequency 10 Hz over its own as the stream started, for the forced drift,
and so had `DSBCAPS_CTRLFREQUENCY` in every phase. The hold is the fill
ahead of a period's first frame at its write, from 60 s into each phase,
median / p99:

| vendor/qemu (job) | clicks a minute, rest / busy | hold at rest (ms) | hold busy (ms) | gaps in 834 s at +227 ppm |
|---|---|---|---|---|
| `da50fbf9` (`m3-max-78857`) | 0 / 0.93 | 106.7 / 129.3 | 104.6 / 127.3 | 3, 260 s apart |
| `364cd364` (`m3-max-79145`) | 0 / 0 | 71.7 / 96.4 | 72.7 / 97.0 | 0 |

In the drift phase the base clicked at each gap and 0.58 times a minute in
all, and the trim not at all: it took the drift as 10.2 Hz, and the tone
played 3 to 9 ppm off its own pitch where the base played it 227 ppm off.
The margin's least past the write cursor was 14.7 ms at rest, 11.7 busy and
11.8 in the drift phase. The base's three busy clicks were 20 ms each, the
level down to 0.7 to 0.9 with no gap and a margin of at least 47 ms, like
the unexplained skip of `m3-max-73700` above. A period now waits about
72 ms to play, where a Linux host takes about 30 to 50 ms (below). Of the
72 ms, 30 are DirectSound's lead of its write cursor, and the trim keeps
15 ms past that at the margin's least, once each turn of the guest's grid.

On a Linux host the guest's audio waits less before PipeWire takes it:
23.8 ms at the median and 52.9 at p99 at rest, from a post's arrival to
PipeWire's read of its first frame from its ring (job `m3-max-78884`,
the same host and guest), with PipeWire's quantum of 256 frames at
48 kHz (5.3 ms) after it. In a run where one more period sat queued in the
device (`m3-max-78761`), it was 44.6 ms at the median.

What the guest's players are told of that wait is a constant. The
device's CoreAudio properties, read in the guest (2026-11-24, job
`m3-max-73621`), are a device latency of 0 frames, a stream latency of 0, a
safety offset of 100 frames (2.08 ms at 48 kHz) and an IO buffer of 512
frames. Apple's HAL plug-in for the device (`AppleVirtIOSound.driver`) sets
both safety offsets to 100 frames and no latency at all.
virtio-snd gives the guest one latency figure,
`virtio_snd_pcm_status.latency_bytes` in each completion: the bytes queued
in the device and not yet taken by the mixing engine, 0 for at least 99% of
the periods. `virtio_snd_pcm_info` has no latency field. So a player that
lines its video up with the device's latency shows each frame about 72 ms
before its sound on a Windows host, and about 33 ms before it, 57 ms at
most, on a Linux host with PipeWire. Telling it the true figure needs a
guest component of ours that reports it ([known-issues.md](known-issues.md),
"Sound comes after video on Windows").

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
form does not edit them yet, and keeps them. `set --forward` on a running
VM saves them for its next start, as `set` does every setting (it says
`saved (at its next start)`): the running QEMU keeps the forwards it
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
first, which macOS has report every 25 ms with no key pressed. After a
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

**Unknown**: guests before macOS 26 on `qemu-xhci`.

**Measured**: the controller's interrupters. A macOS 26.7.2 guest (8 vCPUs,
KVM on a Ryzen 7 8745H host) had its keyboard and tablet on `qemu-xhci` as
reims-ctl gives them. Each of its MMIO accesses was traced in the host's
kernel for 120 s at the idle desktop and for 120 s while an OpenGL scene
rendered:
- At QEMU's 16 interrupters (m3-max-99895), the guest puts 8 MSI-X vectors
  to use. It completes 41.5 interrupt transfers a second, nearly all of
  them the keyboard's, and on each one it makes 26.4 MMIO exits to QEMU,
  all under QEMU's big lock. About 23 of them read or write the IMAN and
  ERDP registers of the 8 interrupters it set up; the rest read USBSTS and
  read and write a doorbell. The exits take 557 µs a transfer at idle and
  412 µs while the scene renders.
- With `msix=off` (m3-max-99990), every event goes to interrupter 0 on the
  pin interrupt. The guest still walks its 8 interrupters, and reads each
  IMAN about twice as often (interrupter 0's five times a transfer): 37.4
  exits a transfer, 753 µs at idle.
- With QEMU changed to show 1 or 2 interrupters (HCSPARAMS1's MaxIntrs and
  an MSI-X table of that size; this change is not in `vendor/qemu`), the
  guest leaves `qemu-xhci` undriven (m3-max-100114 and m3-max-100143). It
  uses no MSI-X vector, leaves BAR 0 unmapped, and has no USB input or
  storage. The reason is not known.

reims-ctl leaves every `qemu-xhci` at QEMU's 16 interrupters, on Linux and
Windows hosts alike. Not measured: guests on a Windows host, and arm64
guests (reims-ctl's `vmapple-arm64` profile, whose xHCI controller is the
`vmapple` machine's own).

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

**Measured** on a Linux host (kernel 7.3.3) with an RTX 2080, booting
macOS 11.7.11 (20G1443) and 26.7.2 (25G332) guests on
`reims-graphics-pci`, each given a second controller by hand (`xhci1` at
slot 9, as above) and a high-speed Bluetooth adapter on it (0e8d:7902):
- `ioreg` lists two AppleUSBXHCIPCI controllers, at 0:5:0 and 0:9:0, each
  with 7 USB 3 and 7 USB 2 ports. The first byte of a device's locationID is
  its controller's slot: the keyboard and the tablet at 0x05800000 and
  0x05900000, the adapter at 0x09800000.
- The adapter ran at 480 Mb/s. On 11.7.11, AppleUserHIDEventDriver drove
  the keyboard and the tablet on the first controller as before.
- Taken back over QMP (`device_del`), the adapter left the guest's USB tree
  within 2 s and the host's driver took it again; given again
  (`device_add` on `xhci1.0`), it came back within 2 s at 0x09900000,
  QEMU's port 2 there. QEMU exited with status 0, and the host's driver had
  the adapter again.

**Measured** on a Linux host, realizing paused (`-S`) the command
reims-ctl built for x86-64 VMs before a VM with no AHCI had OpenCore's NVMe
controller at slot 11, when the further controllers took slots 9 and 11 to
26 and a VM took 102 devices, on `vmware-svga` with audio and a network
card, given 0, 1, 4, 5, 10, 11 and 102 devices on NVMe, 102 on virtio-blk
and 5 on SATA (IDs no host device has, so no device opened), and reading
`query-pci` and `info usb` over QMP:
- The controllers were 1, 2, 2, 2, 3, 3 and 18, at slot 5 and then 9, 11,
  12 and on to 26 (0x1a). No other device took slots 9 or 11 to 26: the
  rest sat at 0 to 4, 6 (virtio-blk), 7 and 8 (sound), 10 (NVMe), 27 (HDA)
  and 31 (ICH9's LPC, SATA and SMBus functions).
- Each device was on its controller as above, no `usb-hub` anywhere, and
  each start had at least four ports free (102 devices: four on the last
  controller, `xhci17`).
- Each controller has one BAR, BAR0, of 16 KiB, which `hw/usb/hcd-xhci-pci.c`
  registers as 64-bit memory and which holds its MSI-X table and PBA; none
  has an I/O BAR. 18 controllers take 288 KiB of the guest's MMIO space.

**Measured** on a Linux host, realizing paused (`-S`) the command this
reims-ctl builds for x86-64 VMs on `vmware-svga` with audio and a network
card, given 0, 1, 4, 5, 7, 10, 11 and 96 devices on NVMe with no installer
or host disk (so no AHCI, and OpenCore's image on NVMe), and 96 on
virtio-blk and 96 on SATA, and reading `query-pci` and `info usb` over QMP:
- The controllers were 1, 2, 2, 2, 3, 3, 3 and 17, at slot 5 and then 9,
  12 and on to 26 (0x1a). On NVMe the two NVMe controllers sat at 10 and
  11, with no AHCI; on virtio-blk and SATA, AHCI sat at 2, and virtio-blk
  at 6. The rest sat at 0, 1, 3, 4, 7 and 8 (sound), 27 (HDA) and 31
  (ICH9's LPC and SMBus functions), and no slot held two devices.
- Each device was on its controller as above, no `usb-hub` anywhere, and
  each start had at least four ports free (96 devices: two on the last
  controller, `xhci16`, which had four free).
- Each controller's one BAR was 16 KiB, as above: 17 controllers take
  272 KiB of the guest's MMIO space.

**Measured** on a Linux host (kernel 7.3.3) with a Radeon 780M, booting
macOS 11.7.11 (20G1443) and 26.7.2 (25G332) guests on
`reims-graphics-pci`, each given the same Bluetooth adapter with
`reims-ctl usb VM --add 0e8d:7902` and started with `reims-ctl start`,
so that the command had `xhci1` at slot 9 with nothing on it:
- `ioreg` lists two AppleUSBXHCIPCI controllers, at 0:5:0 and 0:9:0, each
  with 7 USB 3 and 7 USB 2 ports, and nothing under the second. The
  keyboard and the tablet stay at 0x05800000 and 0x05900000, and the
  adapter is at 0x05a00000, the first controller's third port, at 480 Mb/s.
- `reims-ctl usb VM --remove` took the adapter from the guest within 2 s,
  and the host's driver (`btusb`) took it again; `--add` while the VM ran
  gave it back within 2 s on the first controller, at 0x05b00000.
- `reims-ctl stop` shut each guest down at the keys (QEMU's
  `qemu_system_shutdown_request reason=6`), and `btusb` had the adapter
  again.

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

**Measured** on a CachyOS host (kernel 7.3.3, Ryzen 7 7840HS) with the same
guest, given a USB audio device served on the host's `vhci_hcd` (UAC2 at
high speed, 1d6b:0101, two inputs and four outputs at 48 kHz, its output
asynchronous with a feedback endpoint), on which a Core Audio IOProc ran
three times for 5 s; QEMU at `8b804b45` (before the three rows above) and
at `b8c465b8` (after), one boot each:
- macOS sets the audio interfaces' alternate setting 1 as a stream starts
  and 0 as it stops. Before, `usb-host` made each call holding the BQL: 0.2
  to 2 ms for setting 1, and 0.2 to 6.9 ms for setting 0, the longest on
  the output interface. QMP's round trip, sent 2 ms after each answer, took
  5.5 ms while one of those calls ran, and 6.0 ms at most over 10,000 of
  them. After, the calls take as long on a worker (0.2 to 4.5 ms), and the
  longest of 10,000 round trips was 3.2 ms.
- Between the two calls of each pair macOS sends Set Latency Tolerance
  Value, with BELT 0x47a (about 125 µs) as a stream starts and 0x7d0 (about
  1 ms) as it stops. Before, `qemu-xhci` refused each (an unimplemented command,
  0x14, in its trace), and the guest's kernel logged
  `AppleUSBXHCICommandRing::setLatencyTolerance: completed with result code
  5`, TRB Error, six times; its read of HCCPARAMS2 was traced as
  unimplemented too. After, every one completes with Success, and the guest
  logs no such line.
- macOS sets IMODI to 320 (80 µs) on interrupters 0, 1 and 3 to 7 and to
  500 (125 µs) on interrupter 2, with IMODC 0, twice as its driver starts.
- The IOProc ran 472, 471 and 471 times before, and 457, 472 and 470 times
  after. 2.7 s into the after boot's first stream, the guest's `usbaudiod`
  could not enqueue its feedback endpoint's transfers (0xe00002ee, a request
  for a frame already past; `safeguardAgainstDelays timeDiff 43, threshold
  64`) and restarted the stream, which stopped the IOProc for about 160 ms.
  No call was in flight then and QEMU's main loop shows no stall; one boot of
  each does not tell whether these changes have a part in it.

A second boot of each, with every event QEMU posted to the guest traced
(`usb_xhci_queue_event`; m3-max-22668, the same host and guest):
- The first stream restarted with both QEMUs: the IOProc ran 457 times and
  the guest logged 22 IsoTooOld lines at `8b804b45`, 460 times and 31 lines
  at `b8c465b8`. The restart is not these changes'.
- After, the main loop stalled 5.6, 5.5 and 11.3 ms while the worker set the
  output interface's alternate setting 0 (calls of 5.0 to 7.9 ms), each
  stall the length of the call it overlapped. The main loop was meanwhile
  taking the input stream's transfers from the same device, which still ran;
  that waits for the call, as usbfs takes a lock of the device for both
  (inferred from the timing, not traced in the kernel). Before, the same
  calls took at most 4.1 ms, and no round trip passed 5 ms. So the worker
  frees the main loop only where no other endpoint of the device completes
  during the call.

`78b3270c` keeps the main loop off the device while the call runs: it
handles no libusb events, and the device's submits and cancels wait in
order for the call to return. A boot at `104d7b18` and one with the change
on it (m3-max-26476, the same guest and device, on a CachyOS host with
kernel 7.3.1, a Core i9-13900H and Iris Xe graphics):
- Before, each of the eight calls of 2.9 to 7.7 ms that set the output
  interface's alternate setting 0 while the input stream ran overlapped a
  QMP round trip about as long (2.3 to 7.3 ms), and six of the eight round
  trips over 5 ms overlapped such a call.
- After, the four such calls (4.9 to 6.9 ms) overlapped no round trip over
  1 ms. Three round trips passed 5 ms (5.3, 9.0 and 19.7 ms), none during a
  call, as two did before (7.8 and 12.3 ms): another stall of the main
  loop, which this boot did not trace.
- The IOProc ran 390, 472 and 471 times before, its first stream
  restarting, and 458, 471 and 470 times after.

**Measured** with the same guest, given a USB Video Class camera served on
the host's `vhci_hcd` (1d6b:0102, high speed, YUY2 at 320x240 and 30 fps,
its streaming interface's alternate settings an isochronous IN endpoint of
one to three packets of 1024 bytes each microframe, each frame's number
drawn in its first rows):
- macOS queues each of the endpoint's TDs that crosses a page as an Isoch
  TRB with ISP and Chain, then a Normal TRB with ISP and IOC, and a frame's
  packets end short: the header-only packets between frames, and its last.
  Before `ae97f3f5`, `qemu-xhci` posted the short packet's event at the
  Isoch TRB and none for the Normal TRB (`usb_xhci_queue_event`, m3-max-31655).
  AppleUSBXHCIIsochronousRequest logged `mismatched event TRB` for each later
  event of the endpoint, its requests never completed, and the stream
  stopped within about 100 ms: AVCaptureSession gave no frame in any
  format, on an Iris Xe host (kernel 7.3.1) and with a real high speed
  camera (5986:1193, MJPEG and YUY2) on the RTX 5080 Laptop host.
- After, at `1890afed` on a Ryzen 7 7840HS host (kernel 7.3.3;
  m3-max-31888), four captures of 4 s each gave 117 to 122 frames, 30 a
  second, none dropped, on `vmware-svga` and on `reims-graphics-pci` (its
  Radeon 780M). Of the frames in the device's own format ('yuvs'), 117 of
  117 and 117 of 118 held their numbers in order, none missed; of the
  frames macOS converted to '2vuy' and '420v', every one but the first,
  which was black on both. The guest logged no `mismatched event TRB`.
- Photo Booth, with the camera at 640x480, showed its frames on
  `reims-graphics-pci` (a Radeon 780M, at `1890afed`;
  m3-max-31967). On `vmware-svga`, for which system_profiler lists no
  Metal support, its viewfinder stayed black while the camera sent 589
  frames (m3-max-31926).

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

Apple's iOS devices on a Linux host, read from reims-ctl's code (usb.rs)
and usbmuxd's udev rule; no x86-64 guest has been given one:
- usbmuxd's rule, `39-usbmuxd.rules`, unconfigures each one as it arrives
  and starts usbmuxd, which claims its interface through usbfs, so the
  guest lists it and can't use it (measured on an arm64 guest, "arm64
  guests: USB passthrough"). reims-ctl says so in one line at `usb --add`
  and at a start (`usb::kept_from_guest`).
- The install's rule file, `70-reims-ctl-usb.rules`, has a second line
  (`usb::UDEV_HOLD_RULE`) that takes back what usbmuxd's rule set,
  `SYSTEMD_WANTS` and `USBMUX_SUPPORTED`, for a device whose serial number
  names a marker in a user's runtime directory,
  `/run/user/<uid>/reims-ctl/usb-hold/<serial>`. reims-ctl writes the
  markers of a VM's iOS devices as it starts the VM or gives it one, and
  removes them as it stops the VM or takes one back; every other run of
  reims-ctl removes those of VMs that no longer run, once a minute old
  (`usb::hold_ios`). A device's `[[usb]]` table keeps its serial number
  for this. A usbmuxd that runs for another Apple device still takes it;
  one that holds it alone gives it up as it is unplugged (`usbmuxd -x`),
  and the line keeps usbmuxd off it as it comes back.
  `scripts/install-ctl.sh --remove-usb-rule` removes the file, applies
  udev's rules again to the USB devices plugged in (`udevadm trigger
  --subsystem-match=usb --action=change`), and removes the user's markers.
- None of this has run on a device. The line takes back the two keys that
  a rule for an iPhone's serial number took back on the arm64 guest's
  host, where usbmuxd then never started.

**Unknown**: a guest's view of a device on a USB 3 port, on any
controller; whether macOS 12 to 15 guests drive a controller with 14 ports
as 11.7.11 and 26.7.2 do (above); a guest's boot with more than two
controllers or more than one device passed through, of which the paused
realize above checks QEMU's side alone.

### x86-64 macOS guests: USB passthrough on Windows hosts

On a Windows host, reims-ctl gives an x86-64 VM the host's USB devices with
the same `usb-host` devices and `qemu-xhci` controllers as on Linux (above).
What differs, read from reims-ctl's code (usb/windows.rs) and QEMU's
(hw/usb/host-libusb.c, `usb_host_init`):
- QEMU asks libusb for UsbDk at every start. Where UsbDk is not installed,
  libusb's WinUSB backend opens only a device whose Windows driver is
  WinUSB, libusbK or libusb0 (Zadig gives a device one).
- reims-ctl lists the devices through QEMU's own `libusb-1.0.dll`, beside
  QEMU's binary, where scripts/install-ctl.sh copies it: one libusb context
  a listing, on UsbDk where libusb takes it, as QEMU asks. With no QEMU
  installed, or no libusb beside it, it lists none, and `reims-ctl usb`,
  doctor and the interface's USB view say why in reims-ctl's words for a
  missing QEMU (`QEMU is not installed (...)`) or for a file missing beside
  it (`...\libusb-1.0.dll is missing: reinstall with scripts\install.ps1`),
  not that no device is plugged in. It counts a device as one QEMU can open
  under UsbDk, and else where an instance of its IDs has one of those
  drivers.
- Names come from Windows' records of its devices: the product string a
  device reported on its bus, else its `FriendlyName` or `DeviceDesc`.
  Names and drivers are looked up by vendor and product ID, so two devices
  with the same IDs get one name and one answer of whether QEMU can open
  them.
- The guard that refuses a device holding a disk the host uses (above)
  holds on Windows too, read from Windows' device tree and volumes where
  Linux's reads sysfs (usb/pnp.rs, `held`, on Windows' answers from
  usb/windows/pnp.rs). A disk the host uses is one with a volume mounted at
  a drive letter or a folder, or with the volume Windows runs from. A
  volume's disks are those its extents lie on
  (`IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS`, asked again with room for as many
  as it has), else, where those can't be read, the disk its own device is a
  partition of (none for an optical disc's). A mounted volume whose disks
  Windows does not say is on every disk: each USB device holding a disk is
  then refused, with "maybe mounted at `E:\` (Windows doesn't say which
  disks the volume is on)". Its USB device is the first USB device among the
  disk's ancestors in the device tree (`CM_Get_Parent`), not an interface of
  one, and is found in libusb's listing by its IDs and the ports it and its
  hubs are plugged into (under UsbDk, its port on its own hub, as libusb
  1.0.27's UsbDk backend gives it). A second device with the same IDs keeps
  its own answer, except where those ports can't tell the two apart (the
  same ports on another bus; under UsbDk, the same port on another hub) or
  Windows gives no port, where both are refused; and where no device is
  listed at the ports Windows gives, as where libusb numbers them otherwise,
  every device listed with those IDs is refused. `reims-ctl usb` says such a
  device holds the disk, and a choice or a start that gives it is refused
  with the Linux guard's sentence.
- A card reader whose empty slot keeps a drive letter may be refused as
  holding a disk mounted there: **inferred**, where Windows does not give
  that volume's extents but does give its device's number. No card reader
  has been tried on our Windows host.
- Under WinUSB, Windows' storage driver also keeps QEMU from opening such a
  device. Under UsbDk QEMU can open every device, so without the guard a VM
  given the USB disk Windows runs from would take it from Windows as QEMU
  starts: **inferred** from UsbDk's design, not shown, as UsbDk has not been
  installed on our Windows host.

**Measured** on the Windows host (Mac mini 2018, i7-8700B, Windows 11,
UsbDk not installed), 2026-12-07, with reims-ctl's debug build at
`0a480f0be9` and the libusb of a QEMU build of reims-vgpu's:
- `reims-ctl usb` listed two devices, one of Apple's that Windows names
  Headset (`05ac:8103`), and the Realtek RTL9210 enclosure of the NVMe disk
  Windows runs from (`0bda:9210`, storage), each "you can't open it":
  through WinUSB, as neither has a WinUSB, libusbK or libusb0 driver.
- A listing with each device's answer took 17.5 ms (median of 30) at
  `57b71e3884`, where each answer set up libusb again (1.6 ms each), and
  14.1 ms at `0a480f0be9`, where a listing sets it up once and an answer
  costs nothing; the TUI's USB view lists every second and asks every row
  on each draw. A run of `reims-ctl usb` took 77 to 82 ms at the first,
  and 72 to 78 ms at the second.

**Measured** on the same host, 2026-12-07, with reims-ctl's debug build at
`89fbd92faf`, settings in scratch directories, and `REIMS_CTL_QEMU` naming a
`qemu-system-x86_64.exe` that was not there, beside a copy of that QEMU
build's libusb, so that no command could start a QEMU (none ran):
- `reims-ctl usb` listed the Headset as "you can't open it", and the
  enclosure as "storage, holds KINGSTON SNV2S2000G SCSI Disk Device, 2 TB
  (`\\.\PhysicalDrive1`), which is this host's: mounted at `C:\`" (the
  disk's name, as Windows gives it, has two spaces after KINGSTON).
- On a scratch VM, `reims-ctl usb VM --add 0bda:9210` was refused, and so was
  `reims-ctl start VM` with the enclosure in the VM's settings, before
  QEMU, each with "USB device Ugreen Storage Device (0bda:9210) holds" the
  disk as above, then "Unmount or eject it on the host first: a guest given
  a disk the host uses would destroy it".
- With no libusb beside the QEMU named, `reims-ctl usb` said
  "`...\libusb-1.0.dll` is missing: reinstall with `scripts\install.ps1`";
  with no QEMU at all it said "QEMU is not installed
  (`...\qemu-system-x86_64.exe` is missing): run `scripts\install.ps1` in
  your reims-vgpu checkout, or set REIMS_CTL_QEMU to a qemu-system binary",
  and so did doctor's usb line.

**Measured** on the same host, 2026-12-07, with reims-ctl's debug builds of
`b9fba485cc`, before the guard, and `73b88c3c4c`, with it failing closed,
built and run alternately in one run with the host to itself:
- A listing with each device's answer took 13.6 to 14.4 ms before the guard
  and 18.1 to 18.8 ms with it (median of 30, three runs each). The guard
  alone (`held`) took 4.1 ms, 3.5 ms of it reading the disks and their
  device instances and 0.3 ms reading the volumes. Nothing is cached: the
  TUI's USB view lists every second.
- A run of `reims-ctl usb` took 71 to 79 ms before the guard and 75 to 80 ms
  with it (10 runs each).
- The enclosure's disk was mounted at `C:\`, read from the volume's extents;
  no mounted volume was one whose disks Windows does not say.

Apple's iOS devices, read from libusb's source: macOS sets one to a
configuration other than its first (5 on the arm64 guest's iPhone), and
QEMU's libusb sets none on Windows. Under UsbDk its `set_configuration`
does nothing and reports the first configuration as active; under WinUSB
and libusbK it refuses any but the active one. reims-ctl says at
`usb --add` and at a start that such a device won't work in the guest
(`usb::windows_ios_line`).

**Unknown**: a device in a guest through `usb-host` on a Windows host of
ours, through WinUSB or UsbDk: none has been given one here, and UsbDk has
not been installed on our Windows host.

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

With S3 disabled, the DSDT has no `\_S3`. `pmset sleepnow` stops at a dark
wake (`sleepASAP 1`): the display turns off (`IODisplayWrangler` power state
1) and the VM keeps running; idle sleep stops at the same dark wake. Input
through the window turns the display on again (power state 4). **Measured**
with a macOS 26.6.1 guest on an RX 7900 XTX host, on that earlier GPU.

On `reims-graphics-pci` the guest does not sleep either: only its display
does. **Measured** with 15.8.2 and 26.7.2 guests on a Radeon 780M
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

### x86-64 macOS guests: audio

reims-ctl gives every VM two virtio sound devices, one with an output
stream alone and one with an input stream alone (vendor/qemu's
`input-streams` property):

```sh
-audiodev pipewire,id=snd0,out.fixed-settings=off,out.voices=2,in.fixed-settings=off
-device virtio-sound-pci,id=audio,audiodev=snd0,addr=0x7,streams=1
-device virtio-sound-pci,id=audioin,audiodev=snd0,addr=0x8,streams=1,input-streams=1
```

macOS's `AppleVirtIO` kext has `AppleVirtIOSound`, matching virtio device
0x19. **Measured**
with a macOS 26.7.2 (25G332) x86-64 guest on reims-ctl's q35 command with
one device of both streams (`virtio-sound-pci,audiodev=snd0,addr=0x7`), on a
Radeon 780M host:
- `AppleVirtIOPCITransport` binds the device (`pci1af4,1059`), with
  `AppleVirtIOSound` and its user client on it. Core Audio lists one
  device, "Apple Virtual Sound Device", with 2 output and 2 input channels
  at 48 kHz: the default output, system output and input.
- `afplay` of a 3 s 1 kHz tone reaches QEMU. With the audiodev made
  `wav,path=...`, the file holds 3.1 s at 1 kHz. With `pipewire`, as
  reims-ctl runs it, QEMU's stream runs, linked to the host's default sink,
  and `pw-record` of that sink's monitor holds the same tone.
- Safari's Media Source player plays H.264 with AAC (fragmented MP4) and
  VP9 with Opus (WebM) to the end, and their audio reaches QEMU.

On one device of both streams, the guest starts its input stream with each
output stream, and reads it only at first. **Measured** with the 26.7.2
guest on that device, on a host whose PipeWire default source is an analog input and
whose sink is the dummy `auto_null` (a Radeon 780M,
2026-11-12, QEMU's `virtio_snd_*` traces):
- Each `afplay` sets up and starts stream 1, the input, with stream 0,
  and stops both at its end. The guest posts receive buffers for the
  input's first 0.73 s, a queue kick every 90 ms, then none while the
  output plays on.
- QEMU captures only while the guest has receive buffers posted (vendor/qemu
  9a03bc4c): virtio-snd turns the input voice on at the input's START when
  buffers are posted, and at the first buffer posted after a time with
  none, and off when audio comes with none posted. With each `afplay` the
  voice ran 1.05 to 1.08 s, the PipeWire capture stream then paused, and
  the host's default source stayed `SUSPENDED` through plays of 45 s and
  75 s.
- A recording alone (AVAudioRecorder through `osascript`, 8 s) starts
  both streams, posts a receive buffer about every 88 ms throughout, and
  stops both at its end: the voice ran from START to STOP, the default
  source ran with it, and the first captured audio came 40 ms after START. A
  restarted capture reads from then on (pwaudio drops what its ring held
  as the voice turns on), so the largest backlog a read found in the boot
  was 2,820 bytes.
- A recording started while an output plays gets no audio from the
  device: the guest posts no receive buffer for it, its input stream
  having run since the output's START, though AVAudioRecorder reports 10 s
  recorded. QEMU fills only buffers the guest posts, so it was so before
  9a03bc4c too.
- Before 9a03bc4c the capture ran from START to STOP, a cycle every
  5.3 ms (176 kB a second), so a play longer than about 25 s filled the
  4 MiB ring with audio nothing read. QEMU drops what does not fit, says
  so once per stream (`pipewire: capture stream snd0: its 4194304-byte
  buffer is full of audio nothing has read`), and gives the count as the
  stream closes: a 100 s play dropped 13,375,572 bytes in 14,218 cycles
  after the warning 24.9 s in. A reader that finds the ring full now reads
  its newest audio, counting what it skipped (vendor/qemu 24753894; no
  ring filled in these boots). Before 8abc8492 each such cycle wrote an
  `overrun write` line, about 190 a second, and wrote over the ring's
  unread bytes.
- The first recording over ssh raises the guest's microphone prompt for
  `sshd-keygen-wrapper`; a boot answers it over QMP (`input-send-event`
  on the usb-tablet at its Allow button).
- A host with no source runs no capture cycles.

Why: AppleVirtIOSound's HAL plug-in (`AppleVirtIOSound.driver`, macOS
27.0.1) makes one Core Audio device of each
virtio-snd device, with all of its streams, and starts them together. It
posts an input stream's receive buffers at the stream's start (four) and
again at each one's completion while its ring buffer has room, and a
client's read takes from that ring. On a device started for an output,
nothing reads the input's ring, which fills, and the posting ends until
the device stops.

So reims-ctl gives the input a device of its own. **Measured** with the
26.7.2 guest on the two devices above and, as the control, on the one
device of both streams, one cold boot each on the same host with the same
phases (a Radeon 780M, 2026-11-13, vendor/qemu 1422502b,
QEMU's `virtio_snd_*` traces; the harness named the sink as the capture's
target, and the default source, an analog input, ran in its place):
- Core Audio lists two devices named "Apple Virtual Sound Device": one with
  2 input channels, the default input, and one with 2 output channels,
  the default output and system output. Each `AppleVirtIOSound` has one
  stream.
- An `afplay` starts the output device's stream alone: the input stays
  stopped, and the host's source suspended, through plays of 25 and 50 s.
- A 10 s recording started 20 s into a 50 s play starts the input
  device's stream 0.65 s after its command, and the guest posts receive
  buffers to its end, 117 of them, at most 0.13 s apart. The host's
  default source runs with it, no read found more than 2,824 bytes
  waiting, and the recording holds the source's audio in each of its 10
  seconds (98.7% of its samples non-zero; that host's analog input carries
  full-scale noise). On the one device the same recording got no receive
  buffer and no captured read: its first 2 s hold samples from before it,
  and its other 8 s are zeros.
- A recording alone runs as on the one device: 94 receive buffers in 8 s,
  and the source's audio in each second.

On one device of both streams, macOS 11's Core Audio daemon can die at any
sound. **Measured** with the 11.7.11 (20G1443) guest booted with
`vmware-svga` in place of the graphics device, on a Linux host (one
with no PipeWire source: the capture stream ends in `no target node
available`), vendor/qemu 1422502b with the stream traces of 87729d88,
2026-11-13, playing alert beeps (`osascript -e beep`) and system sounds
(`afplay`) in rounds a few seconds apart:
- On the one device, each sound sets up both streams (393,216-byte buffers
  of 65,536-byte periods, stereo float at 48 kHz), posts four receive
  buffers to the input, starts both, and at its end stops and releases
  both. At each of the input's stops the four receive buffers were still
  posted, and the RELEASE completed them, with no audio in them.
- `coreaudiod` died at the 12th round (m3-max-25374), on its
  `com.apple.AVIOStream.data` queue in AppleVirtIOSound's
  `AVIOStreamRingBuffer::writeOutputFrames`, at the assertion `bytesToWrite
  <= _bufferSize`. appwalk8's walk w-780m-11 died at the same place on the
  same plug-in, its `memmove` of 0x1b280000 bytes faulting at an address in
  a shared library's `__TEXT`.
- On vendor/qemu e829b256, before the capture changes of 8abc8492 to
  1422502b, the same rounds killed it at the 12th as well (m3-max-25417),
  in the same function, dividing by a buffer size of 0.
- On the two devices reims-ctl gives, the same harness's 60 rounds started
  the output device alone, its stream with nothing posted at each stop, and
  the daemon lived (m3-max-25414).

Why, in 11.7.11's AppleVirtIOSound HAL plug-in (74.120.4) and its
`AppleVirtIO` kext: each receive buffer's completion block holds a pointer to the
input stream's ring. The plug-in's `stopStream` frees an input ring at once,
because the ring counts data in flight only for output, and then sends STOP
and RELEASE. The kext completes every stream message as a success, passing
the plug-in only `latency_bytes`, so each receive buffer the device completes
at RELEASE, as virtio's sound device must, has its block write into the
freed ring. It dies only where something has taken that memory meanwhile.
macOS 27.0.1's plug-in keeps a stopped ring until its buffers come back, and
sends STOP only then. No answer of the device's avoids it: the guest frees
the ring before it stops the stream. On reims-ctl's two devices a sound
never starts an input stream, so only a recording's end reaches it.


`pa` in place of `pipewire` uses PulseAudio, and `none` gives the guest a
working output whose samples QEMU drops. macOS 26 for x86-64 ships no
Intel HDA driver (no `AppleHDA`; 26.7.2 loads no HDA kext), so `-device
ich9-intel-hda -device hda-duplex` leaves the guest with no audio device;
reims-ctl's x86-64 VMs have `ich9-intel-hda` with an `hda-output` for
OpenCore's boot chime alone, which plays on the same audiodev: the 26.7.2
guest's `wav` capture starts with 2.5 s of it. `AppleUSBAudio`, which
macOS does ship, drives a USB audio device on the xHCI controller above
(`-device usb-audio,audiodev=snd0,bus=xhci.0`), output only.

OpenCore hands over to macOS once its chime has ended (its
`OcAudioExitBootServices` stops the playback with `Wait`, read from
OpenCorePkg 1.0.8), so on a codec that plays at the sound's own rate each
start waited for the chime's 2.5 s. The codec's `ahead-ms`, a property of
reims-vgpu's QEMU, takes up to that much of the guest's sound ahead of what
it plays, at 16 times the sound's rate, and plays the rest once the guest
has stopped the stream. OpenCore still decides whether there is a chime and
how loud it is, from the guest's `StartupMute` and `SystemAudioVolume`.
`ahead-ms` is off by default, and reims-ctl alone sets it, on this codec. A
guest that stops the stream early finds it where the codec had read to, one
that resets the codec with the controller finds it at zero, and what the
codec had taken plays to its end unless another sound starts. The held
sound is not in a saved VM's state: a VM suspended during its chime comes
back without the rest of it (`tests/qtest/intel-hda-test.c`,
`/intel-hda/ahead`).

Measured 2026-12-23 with a macOS 26.7.2 guest and QEMU's `wav` backend,
medians of three boots each: from OpenCore's start to its hand-off to macOS,
2.73 s without `ahead-ms` and 0.49 s with it, the recorded chime the same
samples in full. On a host whose PipeWire runs no stream, as one with no
session manager, the wait was longer without `ahead-ms`, 4.68 s against
0.46 s with the chime off: the `pipewire` backend waits 2 s for the stream to
run before it drops the sound at its own rate (`PW_UNRUN_GRACE_NS`). There,
`ahead-ms` was not measured.

A VM that names no backend gets one chosen at each start, from what answers
on the host then, among the backends its QEMU was built with
(`crates/reims-ctl/src/install.rs`, `default_audio_backend`): `pipewire`
where a connect to `$XDG_RUNTIME_DIR/pipewire-0` succeeds, then `pa` where
one to `$XDG_RUNTIME_DIR/pulse/native` succeeds and `pulse/pid` is beside
it, then `alsa` where `/dev/snd` lists a playback device the user may open
(a `pcmC<card>D<device>p` node that `access(2)` says the user may read and
write, by its mode, group and ACL; never opened), else `none`, on which the
guest's two devices play and record silence, and the start says so in one
line. So a VM made on a desktop starts over ssh, and one made on a host
with no sound gets it once a server runs there. QEMU's `pipewire` and `pa`
exit at the audiodev's realize where their server does not answer, `pa`
first where `pulse/pid` is missing ("could not stat pidfile", job
`m3-max-98557`, a headless Linux host running no sound server); `alsa`
opens its device as each voice opens, the HDA codec's at QEMU's start.
Where that fails, QEMU runs on and the voice plays to nothing, or records
silence, at its own rate; the device is tried again each time the guest
opens the voice, which macOS does for every sound, and QEMU's log says once
that the guest's sound goes nowhere and once that it plays again
(`audio_get_silent` in vendor/qemu's `audio/audio-mixeng-be.c`). Until
vendor/qemu `ae0f55ad` there was no voice then, nothing took the guest's
samples, and a VM stopped in OpenCore, at its chime. `alsa` still needs a
node the user may open: a user with no `audio` group, in an ssh or service
session that the seat's ACL leaves out, gets `none` and its line where the
host runs no sound server. A backend the VM names (`reims-ctl set NAME
--audio-backend pa`, or `auto` for the default) is used as named, and
QEMU's own error ends a start where its server does not answer. QEMU's
meson takes libpipewire-0.3 0.3.60 or later, and the installer leaves the
feature to configure, so on Ubuntu 22.04 (0.3.48) and Debian 11 (0.3.19)
QEMU has no `pipewire` backend, and the default there is `pa` or `alsa` by
the same answers. `pa`'s capture voice keeps a record stream only while the
voice is on (vendor/qemu 1f6f4ea4), so the host's sound server lists QEMU
as a recording client only while the guest records. **Measured** with the
26.7.2 guest on reims-ctl's two devices and `-audiodev pa`, on an
Iris Xe against pipewire-pulse 1.6.10, the capture named
`auto_null.monitor` (that host has no default source), 2026-11-14
(m3-max-30994):
- No source output of QEMU's while the guest was idle, while it played an
  output alone and after each recording.
- Each of three recordings (3, 8 and 6 s, AVAudioRecorder over ssh) had one
  source output, uncorked, made 2 to 4 ms after the input device's START
  and removed 2 ms after its STOP. The guest sends that device's
  SET_PARAMS, PREPARE and START together, and STOP with RELEASE.
- The recording made during an output holds the guest's own speech from
  the null sink's monitor (83.4% of its samples non-zero, in each second);
  the one alone holds zeros, the monitor of a sink playing nothing.

Before 1f6f4ea4 the record stream ran from the stream's PREPARE to its
RELEASE (read from code). With this guest on the capture-only device that is
the same window, to the millisecond. It is longer wherever the voice is off
inside a prepared stream: while the guest posts no receive buffer
(9a03bc4c), or while the VM is stopped, as the audio core turns voices off
then.

Without an output device, Safari's Media Source players fail. **Measured**
with the 26.7.2 guest above with audio off (`audio.enabled = false`, no
sound device):
- A Media Source stream with an audio track fails with `MEDIA_ERR_DECODE`
  ("Media failed to decode") within 0.1 s of its data's append, before it
  plays: H.264 with AAC, muted or not, and VP9 with Opus. The muted one
  and VP9 never start; the unmuted H.264 with AAC keeps its error while
  its clock runs on after `play()`.
- A video-only stream plays to the end.

**Measured** with a macOS 26.6.1 guest on an RTX 5080 Laptop GPU host:
- YouTube streams VP9 video and Opus audio. The video decodes (WebKit's GPU
  process queued its first frames), then the audio renderer finds no
  device (`err=-101`), and WebKit reports a `DecodeError`. The page keeps
  loading, then shows YouTube's "An error occurred".
- A plain MP4 file plays, without sound.
- With `usb-audio` the guest lists "QEMU" as its default output, and the
  same YouTube video plays.

### x86-64 macOS guests: what QEMU does to the guest's samples

macOS posts its sound as 32-bit float stereo at 48 kHz. reims-ctl's
audiodev (`audiodev` in `crates/reims-ctl/src/qemu.rs`) opens each voice of
the host in the guest's own format and rate (`fixed-settings=off`), and gives
the chime's codec and macOS's device a voice each (`out.voices=2`). With
QEMU's defaults both shared the voice the codec opens first, 16-bit at
44.1 kHz, and every sample of macOS's was converted. Read from code
(vendor/qemu's `audio/`):
- On PipeWire and PulseAudio a guest's float samples at 48 kHz reach the
  server as they came: no conversion, no volume step, nothing cut. A host at
  another rate converts them itself, once.
- On DirectSound the voice's trim ("Windows hosts: sound", above) always
  runs, so its samples go through QEMU's own converter: a filter of 64 input
  frames (`audio/mixeng.c`), which delays them 0.65 ms.
- DirectSound, ALSA and SDL have no volume of their own in QEMU, so the
  guest's is applied by the mixing engine.
- A voice of integer samples cuts what is over full scale, as the last step
  alone. DirectSound falls back to 16-bit samples, and ALSA to 32- and then
  16-bit ones, where the device refuses float.
- Each device's volume stays on its own voice. WirePlumber stores one volume
  for all of an application's streams and gives it to the next one it opens,
  so QEMU's PipeWire streams ask it not to (`state.restore-props`): with the
  chime's on a stream of its own, macOS's sound otherwise played at the
  59/74 OpenCore gives the codec, 1.98 dB down (**measured**, job
  `m3-max-109154`).
- A device's volume outlives its voice: a codec opens its voice anew when its
  format changes, as the chime's does just before it plays, and sets the
  volume at once. PulseAudio refuses one before the stream is ready, and
  PipeWire puts the stream at full volume as it settles the format. QEMU sets
  the volume again then (`playback_state_cb` in `audio/paaudio.c`,
  `on_stream_state_changed` in `audio/pwaudio.c`). **Measured** with no guest
  (job `m3-max-109399`, vendor/qemu `97ff7b6b`), an HDA codec's volume at
  none, half, full and muted, its format set once and three times: the tone
  is at the codec's volume from its start on both; on PipeWire without this
  it played at full scale at every one of them.
- PipeWire, ALSA and DirectSound take the guest's volume as a factor of the
  samples, and PulseAudio takes it on its own scale, whose factor is the
  cube of it: 4 dB quieter at the chime's 59/74.

**Measured** with a 26.7.2 guest on a Radeon RX 550 and PipeWire, a null sink
at 48 kHz recorded as float (2026-12-22): before is job `m3-max-108720`, and
after is `m3-max-109154` (vendor/qemu `2c9d932e`).

| | before | after |
|---|---|---|
| 3 kHz tone at full scale, what isn't the tone | -44.7 dB | -124.6 dB |
| 10 kHz | -22.2 dB | -129.8 dB |
| 18 kHz | -8.7 dB | -128.4 dB |
| 997 Hz at 3 dB over full scale | +7.0 dB | -133.4 dB |
| breaks, 90 s at rest | 0 | 0 |
| breaks, 180 s with the guest's CPU and GPU busy | 1 | 0 |
| sounds broken 1 to 2 s after they start | 2 of 2 | 0 of 10 |
| a post's first frame waits in QEMU at rest, median / p99 | 19.8 / 41.4 ms | 33.0 / 54.6 ms |
| the same, busy | 21.3 / 42.9 ms | 32.8 / 54.0 ms |

Until vendor/qemu `d3ac5b1d` a sample over full scale could change its sign:
the converter and the volume step multiplied it past 64 bits. A game's sounds
go over full scale when several play at once.

The guest's posts fall on its own 41.67 ms timer, so about one in 21 comes
125 ms after the last. A sound's first post comes near the timer's latest:
**measured** over a sound of 285 s, the later ones came at most 5.3 ms late
against it in the first minute, and 11.2 ms at any time, the guest busy.
PipeWire's voice plays 12 ms of silence and one of its cycles first
(`audio/start-reserve.h`), which covers them, and PulseAudio's and ALSA's do
the same. In the run after, the host's ring never held less than 12.0 ms as
QEMU wrote.

The guest's clock and the clock the host's sound plays by are two, and they
part: the guest's was the slower on one host in each of five boots, by about
27, 85 and, in three, 40 parts in a million (**measured**, the first two by
how its posts' waits moved, the others by its posts' times). A slower guest
uses up what its sound starts with, and the sound breaks. A faster one adds to
its delay. DirectSound's voice follows its device's clock ("Windows hosts:
sound"), and from vendor/qemu `4c5883eb` PipeWire's, PulseAudio's and ALSA's
follow theirs by the same trim (read from code: `audio/trim.h`;
`audio_pcm_hw_held_out` in `audio/audio-mixeng-be.c`):
- The guest's samples stay as they are until the clocks show that they part:
  the least the voice held in the last 10 s is 4 ms under or 10 ms over the
  sound's first, or the voice runs dry.
- From then on the mixing engine plays that sound faster or slower by what
  keeps the first level, at most 1000 parts in a million. Its filter delays
  the sound 0.65 ms.
- A recording is not corrected.

**Measured** with a 26.7.2 guest on a Radeon RX 550 and PipeWire (2026-12-22):
a steady tone of 7.6 minutes with the sound server's clock forced 100 parts in
a million fast, then as long with it 100 slow, the last minute of each with
the guest busy. The guest's own clock was about 40 slower, so the two were 141
and 63 apart. Before is job `m3-max-109489`, and after is `m3-max-109612`
(vendor/qemu `4cc6a280`, the sound code of `ec432fe8`).

| | before | after |
|---|---|---|
| breaks, the host's clock fast | 3 | 0 |
| the least the ring held as QEMU wrote, the same | 0 ms | 6.4 ms |
| breaks, the host's clock slow | 0 | 0 |
| a post's median wait in the first, third and last minute, the same | 36.9, 43.7 and 54.6 ms | 35.8, 42.8 and 33.9 ms |

The correction began 41 s into the judged part with the host's clock fast, and
165 s with it slow. On PipeWire's PulseAudio server, the same way (job
`m3-max-109676`), no sound broke either, and the least it held was 8.5 ms. That
server asks for sound in steps of 10.7 ms, and what QEMU reads of its level
moves by as much. So the correction began sooner, at 31 and 49 s, and moved
the rate by up to 25 Hz of 48,000 (0.9 cents) where the clocks needed 7 and 3.
ALSA was not measured with the clocks forced apart.

A voice starts with 15 to 22 ms in hand, by the times between the breaks
before. So with the clocks 27 parts in a million apart a sound broke every 9
to 13 minutes, and every 3 to 4 at 85 (computed). With the correction no limit
was found: the unit test (`test-audio-trim`) plays an hour at 20 to 300 parts
in a million, either way, with no break.

**Measured** with the same guest and card, the voices opened again and again
(job `m3-max-109283`, vendor/qemu `98f768ea`), on PipeWire, on PulseAudio's
server and on ALSA's PipeWire plugin, as float: every tone within 0.01 dB of
its level, what isn't the tone at most -123.6 dB, and no break in four sounds
of 9 s, six of 2 s, one with the guest's output at 96 kHz, and one while the
guest recorded. On a 16-bit ALSA device what isn't the tone is at most
-84.1 dB. macOS refused to set the device to 44.1 kHz.

**Measured**, a recording (job `m3-max-109358`, vendor/qemu `1633f35a`, no
guest: a test takes it from virtio-snd in macOS's format, float at 48 kHz in
four buffers of 4096 frames), from a PipeWire source at 48 kHz: on PipeWire,
PulseAudio's server and ALSA's PipeWire plugin the samples reach the driver
at their level, 0.00 dB off, with what isn't the tone at most -150 dB. With
`in.fixed-settings` left on, QEMU records 16-bit samples at 44.1 kHz: -98 dB
at best, 1.1 dB down at 18 kHz and 13.7 dB at 20 kHz, and what is over full
scale is cut.

Not measured: a guest's sound on a Windows host through these changes. The
unit tests (`test-audio-rate`) run a DirectSound voice's arithmetic over a
guest's mix at up to 12 dB over full scale.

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

**Measured** with an x86-64 macOS 26.6.1 guest (25G76) behind an OpenCore
whose `Cpuid1Data` is `0x00050654`:
- `query-cpu-definitions` under KVM: on a Ryzen 7 7840HS (Zen 4) every
  model above lacks only `pcid` (and Cascadelake-Server v1 `hle` and `rtm`);
  on a Core i9-13900H Haswell-noTSX and Skylake-Client-noTSX-IBRS lack
  nothing, and Cascadelake-Server lacks TSX and all of its AVX-512.
- On the Ryzen, Haswell-noTSX and Cascadelake-Server each reach the
  desktop; both report model 85 stepping 4 and `hw.cpufamily` `0x37fc219f`
  (Skylake), and only Cascadelake-Server sets `hw.optional.avx512f`.
- Cascadelake-Server's guest there reads AMD's layout from CPUID 0xD:
  opmask at 832, ZMM_Hi256 at 896, Hi16_ZMM at 1408 (Intel's are 1088, 1152
  and 1664). `k3` reads 0 after a signal handler returns, and
  `thread_get_state(x86_AVX512_STATE64)` gives wrong zmm16, upper zmm1 and
  `k3`; setting that state back zeroes `k3` in the thread. Single-threaded,
  Accelerate's sgemm and dgemm run about a third faster than on
  Haswell-noTSX.

**Unknown**: a boot on Skylake-Client-noTSX-IBRS itself, and a boot behind
an OpenCore that leaves leaf 1 as it is.

**Measured** 2026-12-03, a CPU without AVX2: the lab's x86-64 guests (their
images' `Cpuid1Data` as above) under KVM on the Core i9-13900H. macOS
26.7.2 with `-avx2` added to reims-ctl's line; with `IvyBridge-IBRS` and
reims-ctl's flags, which lacks AVX2, FMA, BMI1, BMI2, MOVBE, LZCNT, RDSEED,
ADX, SMAP, INVPCID, XSAVEC and PCID among others; and with reims-ctl's line
and those features hidden, as an Ivy Bridge host gives it. macOS 13.7.8,
14.8.9 and 15.8.2 with `-avx2` added to reims-ctl's line. QMP's `qom-get`
on vCPU 0 read each feature.

In every boot the kernel (Darwin 22.6.0, 23.6.0, 24.6.0 and 25.6.0) starts,
mounts the system and its cryptexes, and launchd cannot load
`/usr/lib/libSystem.B.dylib` ("no dyld cache"); the kernel panics,
"initproc failed to start", and the VM restarts, about every 25 s. None
stopped at OpenCore's handoff, and the guest's family and model are
OpenCore's spoof under either model. reims-ctl refuses to make an x86-64 VM
of macOS 13 or later on such a host (`AVX2_FROM_MACOS` in
`crates/reims-ctl/src/host.rs`); no macOS before 13 was booted without
AVX2.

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

**Measured** 2026-12-03, potluck job m3-max-86438: the lab's macOS 26.7.2
guest booted on that line, with the Xeon E5-2697 v2's brand string, on the
Core i9-13900H as above (QMP's `qom-get`: PCID, F16C, RDRAND, FSGSBASE and
ERMS on; AVX2, FMA, BMI1, BMI2, MOVBE, LZCNT, RDSEED, ADX, SMAP, INVPCID
and XSAVEC off; QEMU warned of no feature). The kernel (Darwin 25.6.0)
starts, launchd cannot load `/usr/lib/libSystem.B.dylib` ("no dyld cache"),
and the VM restarts at "initproc failed to start", as under the other
lines.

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
  gives ([lessons.md](lessons.md), "A kernel that copies CPU state at fixed
  offsets"). Another thread's AVX-512 state is refused there with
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

**Measured** on Zen 4 hosts, a Ryzen 7 8745H and a Ryzen 7 7840HS:
- On the 8745H, the op cache's share of the uops of guest code that never
  runs AVX-512, without the route and with it: `md5 -t` 0.1% and 99.6%, a
  perl loop 0.0% and 100%, a static loop 1.7% and 99.5%. Linux on the
  same host runs every thread with bits 5 to 7 on. On a Core i9-13900H the
  same loop took 99.0% of its uops from the DSB at XCR0 0x3: Intel's does
  not depend on XCR0.
- With the route, on both hosts, on macOS 11.7.11, 12.7.6, 13.7.8, 14.8.9,
  15.8.2 and 26.7.2 (2026-11-21): every user thread of a 60 s load ran at
  XCR0 0xe7, `hw.optional.avx512f` read 0, and a thread that runs AVX-512
  without checking the feature kept zmm0's upper half, zmm16 and k3 across
  a signal handler, read them right in the signal frame and through
  `thread_get_state` of itself, with no kernel error lines. Without the
  copy (only the promotion), k3 was lost and all three read wrong.
- Timed on the 8745H (2026-11-21), the 26.7.2 guest with 8 vCPUs, each run
  in a fresh boot that held the whole host, the same build without the
  property and with it:
  - Geekbench 7.1.0's CPU benchmark, two runs each: single-core 1814 and
    1856 without, 2047 and 2024 with (10.9% higher by the means);
    multi-core 7876 and 7958 without, 8858 and 8491 with (9.6% higher).
  - Its Metal compute benchmark on an RTX 3090 behind Thunderbolt, one run
    each: 104,147 without and 103,562 with on the timed pass, 105,611 and
    106,870 on the warm pass before it. The timed pass's wall time fell
    6.4% (Particle Physics 20.92 to 14.94 s).
  - A path-traced render on the CPU (the classroom scene, 64 samples), one
    run each: 78.77 s without and 77.98 s with, cold; 78.03 s and 77.68 s
    warm.

**Cited** from the change that gave WHPX the property (pull request 245,
2026-12-07): measured under WHPX on a Ryzen 7 8845H (Zen 4) with Windows 11,
a macOS 26.7.3 (25G342) guest with 8 vCPUs and the route. Graft's log had
the route installed at Zen 4's offsets (832, 896 and 1408),
`hw.optional.avx512f` read 0, and `guest/rgfxgate/tests/xstate_sigproof`
passed a 60 s load on 16 threads, every one at XCR0 0xe7: zmm0's upper
half, zmm16 and k3 held across signal handlers and through
`thread_get_state` of itself, another thread's AVX-512 state was refused,
and the system log had no `xstate` or RgfxGate errors. That run's command
was not reims-ctl's own: it added `ssd=off` and `nested-virt=off` to
`-accel whpx`, and preallocated the guest's RAM on 8 threads
(`prealloc=on,prealloc-threads=8`).

**Unknown**: the gain on Zen 5 and on Intel hosts with AVX-512, where the
property applies the same way (their layout decides, not their op cache).
Under WHPX, any gain: nothing was timed there, with the property or
without; and macOS 11 to 15, which were not run there. No host of ours runs
Windows on a CPU with AVX-512 state (the Windows host is an i7-8700B), so
the property under WHPX is unproven on our hardware, and on reims-ctl's own
command.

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

**Measured** 2026-12-06 under KVM, on a Ryzen 7 7840HS and a Core
i9-13900H, both of whose `/proc/cpuinfo` flags list `sha_ni`, `vaes` and
`vpclmulqdq`, each VM on `reims-ctl`'s own line for its host:
- QEMU warned of none of the three under `check`: on the Ryzen only of
  `pcid`, once per vCPU, as above, and on the Core i9 of nothing. QMP's
  `qom-get` read all three on in vCPU 0.
- The guests' `machdep.cpu.leaf7_features` listed `SHA VAES VPCLMULQDQ` at
  the desktop: macOS 26.7.2 on both hosts, and macOS 11.7.11 on the Ryzen.
- A paused VM's state saved to a file (QMP `migrate`, with `tsc-frequency`
  set, since `invtsc` blocks a save without it) is as long with the three
  on as with them off in `cpu_flags`, by
  `sha-ni=off,vaes=off,vpclmulqdq=off` on the Ryzen and by
  `sha-ni=off,-vaes,-vpclmulqdq` on the Core i9, where `qom-get` read the
  three off. From the first vCPU section to the end it took 381,034 bytes
  either way on the Ryzen with the reims-graphics device, and 370,842
  without it. Whole files differ only in their RAM part, by an 18-byte
  section header for each pass of RAM's iteration, whose count follows the
  save's timing. A save with the three on loads into a new QEMU with them
  on.

**Measured** by the change's author under WHPX on a Ryzen 7 8845H (Windows
11), with an x86-64 macOS 26.7.3 guest and OpenSSL 3.6.5's `speed` on
16 KiB blocks: the guest's `machdep.cpu.leaf7_features` lists `SHA VAES
VPCLMULQDQ`; `sha256` runs at 2.298 GB/s on one thread with the three and
0.715 GB/s without them (the host's own, 2.421 GB/s), and at 16.929 and
4.282 GB/s on eight threads (the host's eight processes, 18.533 GB/s).
`aes-256-gcm` runs on 128-bit AES-NI either way: OpenSSL's VAES code for
it is EVEX, which needs AVX-512F and AVX-512VL, and the model has no
AVX-512.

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
`default_cpus` vCPUs (`crates/reims-ctl/src/create.rs`), written into its
`vm.toml` at create; an explicit count (`--cpus`, `reims-ctl set`) is kept
as given.

- **A Linux host whose kernel lists efficiency cores**, a hybrid Intel CPU
  (`/sys/devices/cpu_atom/cpus`): its performance cores plus half its
  efficiency cores, at least 2 and at most 16. Cores are read from each
  online CPU's `topology/physical_package_id` and `core_id`, one per pair,
  so a performance core's two threads count once; a core is an efficiency
  core where its CPUs are in the `cpu_atom` list.
- **Every other host**, and a Linux host whose topology does not read:
  half its logical CPUs, at least 2 and at most 8. Windows and Mac hosts
  take this rule.

Whatever its count, a VM gets at most as many vCPUs as there are CPUs
reims-ctl may run on (`vm_cpus` and `host_cpus`, `create.rs`): on Linux
those of its affinity mask, fewer where its cgroup's CPU quota allows
fewer; on Windows those of its process's affinity mask; on a Mac the online
CPUs. A VM asking for more gets that count in its `-smp`, made into its
topology (16 asked on a host of 7 gives `-smp 7,sockets=1,cores=7,threads=1`,
and an arm64 VM `-smp 7`), and an x86-64 VM's About This Mac names the
processor for it. The start prints one line, `mac: the VM asks for 16
vCPUs; this host has 7, so it gets 7`; `show` gives `16 (this host has 7:
the VM gets 7)`, and `reims-ctl command` and a bug report's `launch.sh` say
the same in their comment. Its `vm.toml` keeps the count it asks for, and
the VM starts.

On the Core Ultra 9 275HX below, a VM `reims-ctl create` made with no
count has `cpus = 16` in its `vm.toml`, and QEMU runs it with `-smp
16,sockets=1,cores=16,threads=1` (measured 2026-12-14, m3-max-100966). Its
About This Mac names the processor "16-Core Intel Xeon W" ("x86-64 macOS
guests: About This Mac").

Measured 2026-12-14 on a Core Ultra 9 275HX (8 performance and 16
efficiency cores, no SMT) under an RTX 5080 Laptop GPU, macOS 26.7.2, cold
boots at 8, 12 and 16 vCPUs, two at each, in the order 8, 12, 16, 16, 12,
8 after a discarded warm-up:
- Geekbench 7.1.0's eight multi-core workloads ran 1.14 times as fast in
  wall time at 16 vCPUs as at 8 (geometric mean, 1.139 and 1.144), and
  1.10 times at 12, against 0.998 to 1.002 between the two 8s; its 16
  single-core workloads stayed within 0.988 to 1.015. Ray Tracer gained
  most (1.58 at 16), Clang 1.38 to 1.39.
- Eight guest workers piping 3000 MiB each through `md5` ran 8,073 to
  8,083 MiB/s at 16, 6,211 to 6,473 at 12 and 4,707 to 4,765 at 8.
- Unigine Heaven's host present intervals over 120 s were p50 17 ms at
  every count, p99 24 to 25 ms at 16 and 25 ms at 8.
- The vCPUs ran 37% of their time on efficiency cores at 16 vCPUs, 25% at
  12 and 3% at 8.

What it costs, and what is extrapolated:
- Two multi-core workloads ran slower at 16: Text Processing at 0.985 of
  the 8s' speed, and Photo Editor at 0.963 to 0.980.
- 12 vCPUs missed only on Heaven's p99 interval, 26 ms against 25, which
  is the log stamps' 1 ms resolution.
- The half weight of an efficiency core comes from that one host's shape.
  Another hybrid shape's count is extrapolated: 6 performance and 8
  efficiency cores give 10, and 2 and 8 give 6.
- A host of one core kind above 8 cores keeps 8 vCPUs, unmeasured.

### x86-64 macOS guests: About This Mac

About This Mac, Settings' About and System Information take an x86-64
guest's processor family and memory from the SMBIOS tables OpenCore makes
(reims-util's images: PlatformInfo `Automatic`, `UpdateSMBIOSMode`
`Create`), not from CPUID's brand string.

- **The processor's name** is macOS's own, made from two values: SMBIOS type
  131, Apple's processor-type code, whose high byte is the family (0x09 Core
  i3, 0x06 Core i5, 0x07 Core i7, 0x10 Core i9, 0x05 Xeon, 0x0F Xeon W), and
  the core count `machdep.cpu.core_count` reads, which with QEMU's CPU and
  `-smp N,sockets=1,cores=N,threads=1` is N rounded up to a power of two: 4
  for 3 vCPUs, 8 for 5 to 8, 16 for 9 (measured below). Type 4's core count,
  which QEMU writes from `-smp`'s cores, is N itself, and is what System
  Information's "Total Number of Cores" shows. The name is the count before
  the family, "Quad-Core Intel Core i7", where Apple's table of names
  (AppleSystemInfo's `Processors.loctable`) has that pair, and "Unknown"
  where it has not: i3 at 2 and 4 cores, i5 and i7 at 2, 4, 6 and 8, i9 at
  6, 8 and 10, Xeon at 1, 2, 4 and 6, Xeon W at 8 to 28 (8, 10, 12, 14, 16,
  18, 24, 28). Of those a guest reaches only the powers of two: i3 at 2 to 4
  vCPUs, i5 and i7 at 2 to 8, i9 at 5 to 8, Xeon at 1 to 4 and Xeon W at 5
  to 16. OpenCore always writes type 131 itself
  (`CreateAppleProcessorType`), dropping any QEMU gives, from PlatformInfo's
  `ProcessorType`. reims-util leaves that at 0, automatic: OcCpuLib picks it
  from the brand string's "Core i3/i5/i7/i9" or "Xeon" and the CPU model,
  and QEMU's Skylake-Client-noTSX-IBRS ("Intel Core Processor (Skylake,
  IBRS, no TSX)", model 0x5E) gets 0x0905, Core i3, on every host:
  "Quad-Core Intel Core i3" with 4 vCPUs, "Unknown" with 8. `reims-ctl`
  writes `ProcessorType` for the host's CPU into the image at each start
  where the image holds another (`crates/reims-ctl/src/processor.rs`): the
  family its brand string states, Intel's i3 to i9 and Core (Ultra) 3 to 9,
  Xeon, and AMD's Ryzen 3 to 9, Threadripper and EPYC by the same steps, as
  0x0909, 0x0609, 0x0709, 0x1009, and 0x0501 (up to 4 vCPUs) or 0x0F01 (from
  5) for a Xeon; 0 for a CPU that states none. A VM of 9 to 16 vCPUs, 16
  cores to macOS, gets 0x0F01 on every host (`XEON_W_CPUS`): Xeon W is the
  one family the table names at 16 cores, so its guest's name is "16-Core
  Intel Xeon W" whatever the host's family, where its own would be
  "Unknown"; above 16 the family is the host's again, and the name
  "Unknown". The write goes into a copy
  renamed over the image, the file's length kept. `reims-ctl` also gives the
  guest's CPU the host's brand string, `-cpu ...,model-id=`, which
  `machdep.cpu.brand_string` reads and nothing in these panes; the CPU's
  model and features stay QEMU's.
- **The memory** shows its size, speed and kind from type 17. OpenCore
  copies its Memory Type, Speed and Configured Memory Speed from QEMU's,
  and QEMU writes 0 and 7 ("RAM") unless told otherwise. `reims-ctl` gives
  `-smbios type=17,speed=2666,memory_type=26`: 2666 MHz DDR4, the RAM of
  both Macs a VM presents, iMac20,1 and iMacPro1,1 (OpenCore's model
  database). `memory_type` is vendor/qemu's option; `reims-ctl` passes it
  only to a QEMU that takes it, asked once per binary with
  `-smbios type=17,memory_type=26 -version`, and another QEMU's guest keeps
  "RAM".
- **Whether the memory has ECC**, System Information's "ECC", is type 16's
  Memory Error Correction, which OpenCore copies from QEMU's, and QEMU
  writes 6, multi-bit ECC, unless told otherwise: "ECC: Enabled". `reims-ctl`
  gives `-smbios type=16,error_correction=` the presented Mac's: 3, none, for
  an iMac20,1, whose RAM has no ECC, and 6 for an iMacPro1,1, whose RAM has
  it (`crates/reims-ctl/src/reims_util.rs`, `model_memory_error_correction`).
  It reads the model from the image's PlatformInfo at each start, and gives
  nothing for a model it does not know. `error_correction` is vendor/qemu's
  option, asked once per binary as `memory_type` is
  (`-smbios type=16,error_correction=3 -version`). The memory's part number
  stays OpenCore's "Unknown", which it shows for QEMU's empty one: a real
  module's part number would be a false answer.
- **The memory slots**, System Information's list under "Memory Slots", are
  type 17's devices, which OpenCore copies from QEMU's. QEMU makes only the
  devices RAM fills, one on current machines, so the guest lists a single
  slot, "DIMM 0". `reims-ctl` gives `-smbios type=17,...,slots=4,form_factor=13`
  for an iMac20,1, which has four SO-DIMM slots: the guest lists DIMM 0 with
  the VM's RAM and DIMM 1 to 3 as "Empty"
  (`crates/reims-ctl/src/reims_util.rs`, `model_memory_slots`). It gives
  nothing for another model, an iMacPro1,1 among them, whose slots it does
  not know, and the names stay QEMU's "DIMM n". `slots` and `form_factor`
  are vendor/qemu's options, asked once per binary as `memory_type` is
  (`-smbios type=17,slots=4,form_factor=13 -version`). Measured on a Ryzen 7
  8745H host's 780M, 2026-12-02, with a macOS 26.7.2 guest (iMac20,1) and
  8 GB of RAM, from `system_profiler SPMemoryDataType` and ioreg's `/memory`:
  before, one slot, "DIMM 0" (m3-max-80826); with the installed `reims-ctl`'s
  command, DIMM 0 with 8 GB of DDR4 at 2666 MHz and DIMM 1 to 3 "Empty",
  `/memory`'s `slot-names` "DIMM 0" to "DIMM 3", and ECC still "Disabled"
  (m3-max-80887).

**Measured** on a Ryzen 7 7840HS host with an x86-64 macOS 26.7.2 guest
(iMac20,1), from `system_profiler SPHardwareDataType SPMemoryDataType`, the
guest's SMBIOS (ioreg's `AppleSMBIOS`) and screendumps of the panes:

| QEMU command, OpenCore | type 131 | type 17 | Processor | Memory |
|---|---|---|---|---|
| before this change | 0x0905 | 0 MHz, 7 | "3.8 GHz Unknown" (SPHardware "Unknown"; Settings shows "3.8 GHz") | "16 GB RAM"; SPMemory "Speed: 0 MHz", "Type: RAM" |
| `model-id=` the host's brand, `speed=2667` | 0x0905 | 2667 MHz, 7 | "Unknown" | "16 GB 2667 MHz RAM" |
| the same, `ProcessorType` 0x0709 | 0x0709 | 2667 MHz, 7 | "3.8 GHz 8-Core Intel Core i7" | "16 GB 2667 MHz RAM" |

**Measured** on the same host, 2026-12-02, with the image's
`ProcessorType` set by hand before each boot (m3-max-79231), from
`system_profiler SPHardwareDataType`'s Processor Name and the guest's type
131: 0x0905 at 8 vCPUs "Unknown" and at 4 "Quad-Core Intel Core i3" (the
before, OpenCore's pick); 0x0709 at 4 "Quad-Core Intel Core i7"; 0x0909 at
4 "Quad-Core Intel Core i3"; 0x0609 at 8 "8-Core Intel Core i5"; 0x1009 at
8 "8-Core Intel Core i9"; 0x0F01 at 8 "8-Core Intel Xeon W".

**Measured** 2026-12-02 on x86-64 macOS 26.7.2 guests, `reims-ctl` before
this change (8a470a3874) and with it, from `system_profiler
SPHardwareDataType`'s Processor Name and Total Number of Cores, `sysctl
machdep.cpu.brand_string` and `machdep.cpu.core_count`, and the guest's
types 131 and 4: m3-max-79299 on a Core i9-13900H host, m3-max-79300,
79321 and 79342 on a Ryzen 7 7840HS host. "By hand" is a value written into
the image before a start of the `reims-ctl` before the change, which keeps
it.

| host | vCPUs | ProcessorType | type 131 | Processor Name | `core_count` |
|---|---|---|---|---|---|
| i9-13900H | 8 | 0, before | 0x0905 | "Unknown" | 8 |
| i9-13900H | 8 | 0x1009, with it | 0x1009 | "8-Core Intel Core i9" | 8 |
| i9-13900H | 4 | 0x1009, with it | 0x1009 | "Unknown" | 4 |
| Ryzen 7 7840HS | 8 | 0, before | 0x0905 | "Unknown" | 8 |
| Ryzen 7 7840HS | 8 | 0x0709, with it | 0x0709 | "8-Core Intel Core i7" | 8 |
| Ryzen 7 7840HS | 6 | 0x0709, with it | 0x0709 | "8-Core Intel Core i7" | 8 |
| Ryzen 7 7840HS | 4 | 0x0709, with it | 0x0709 | "Quad-Core Intel Core i7" | 4 |
| Ryzen 7 7840HS | 3 | 0x0709, by hand | 0x0709 | "Quad-Core Intel Core i7" | 4 |
| Ryzen 7 7840HS | 7 | 0x0709, by hand | 0x0709 | "8-Core Intel Core i7" | 8 |
| Ryzen 7 7840HS | 5 | 0, before | 0x0905 | "Unknown" | 8 |
| Ryzen 7 7840HS | 9 | 0x1009, by hand | 0x1009 | "Unknown" | 16 |
| Ryzen 7 7840HS | 4 | 0x0501, by hand | 0x0501 | "Quad-Core Intel Xeon" | 4 |
| Ryzen 7 7840HS | 5 | 0x0F01, by hand | 0x0F01 | "8-Core Intel Xeon W" | 8 |

Total Number of Cores and type 4's core count were the vCPUs in every row.
With the change, the start said "its OpenCore image now names the processor
Intel Core i9 (Intel Core i7), this host's family, in About This Mac",
`machdep.cpu.brand_string` read the host's brand ("13th Gen Intel(R)
Core(TM) i9-13900H", "AMD Ryzen 7 7840HS w/ Radeon 780M Graphics") where
before it read QEMU's, and the `-cpu` argument differed from before only in
its `model-id=`. Settings' About showed "3 GHz 8-Core Intel Core i9" and
"3.8 GHz 8-Core Intel Core i7", the speed each host's guest showed before.
No boot logged a `reims-vgpu: fatal` line.

**Measured** 2026-12-14 on a Core Ultra 9 275HX host under its RTX 5080
Laptop GPU, with a macOS 26.7.2 guest (iMac20,1) and `reims-ctl` at
1764fbdbf2, from `system_profiler SPHardwareDataType` and `sysctl`
(m3-max-100966): a VM `reims-ctl create` made with no `--cpus`, then the
same VM set to 10. At 16 vCPUs the start said "its OpenCore image now
names the processor Intel Xeon W in About This Mac, the one family Apple
names at 16 vCPUs", and the guest showed "16-Core Intel Xeon W", Total
Number of Cores 16, `machdep.cpu.core_count` 16 and `hw.ncpu` 16. At 10 it
showed "16-Core Intel Xeon W", Total Number of Cores 10,
`machdep.cpu.core_count` and `machdep.cpu.thread_count` 16, and `hw.ncpu`,
`hw.physicalcpu` and `hw.logicalcpu` 10. `machdep.cpu.brand_string` read
the host's own name, and no boot logged a `reims-vgpu: fatal` line.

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
(0x11) among them. Upstream's device, at the master vendor/qemu is rebased
onto (`e9fa1f66f0`), answers READ alone, and 0x82 to the rest (read from code).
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

A VM reims-ctl makes has its system disk on QEMU's `nvme` device of its
own at slot 10, on SATA's drive options but for the guest's TRIMs
(`crates/reims-ctl/src/create.rs`, `crates/reims-ctl/src/qemu.rs`). A VM
whose settings choose SATA (`disk_controller = "ahci"`) has it on ICH9's AHCI
controller. So does a VM
whose settings name no controller, as those of a VM made before NVMe was the
default do, while an installer is attached; its first start without one
moves the disk to NVMe and saves `disk_controller = "nvme"` in its settings
before QEMU starts, once, telling so in one line of the start's output
(`crates/reims-ctl/src/runtime.rs`, `prepare`). An installer keeps it on
SATA because an install in progress, and OpenCore's saved boot entry, find
the disk by its SATA path. `reims-ctl command` shows the command such a start
runs, with the disk on NVMe. An older reims-ctl that saves the settings drops
`disk_controller = "ahci"`, which it took for the default, so after such a
save a VM set to SATA moves at its next start. The move frees AHCI port 3: of
three host disks the VM is given (`crates/reims-ctl/src/disks.rs`), the
third goes from port 5 to port 3. On NVMe the drive and device of a qcow2
image of version 3, as every disk reims-ctl makes is, are:

```sh
-drive id=disk,if=none,format=qcow2,file=disk.qcow2,l2-cache-size=32M,discard=unmap,discard-no-unref=on \
-device nvme,drive=disk,serial=reims-ctl,addr=0xa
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
-device nvme,drive=disk,serial=reims-ctl,addr=0xa
```

macOS's IONVMeFamily drives it in Recovery and once installed. Disk Utility
names the disk `QEMU NVMe Ctrl Media` there, and `QEMU HARDDISK Media` on
AHCI.

**Measured** on 2026-12-05, with reims-ctl, the guest set and the option ROM
of the move's change, each boot from a qcow2 overlay of a kept disk:
- On a Linux host, the library on a Radeon 780M (RADV): six VMs whose
  settings a reims-ctl of 2026-11-07 wrote, with no `disk_controller`,
  running macOS 11.7.11, 12.7.6, 13.7.8, 14.8.9, 15.8.2 and 26.7.2.
  `reims-ctl command` showed each with its disk on NVMe. At each one's first
  start the start printed the move's line and the settings then named
  `nvme`; the guest's boot volume was on `QEMU NVMe Ctrl` (PCI-Express), and
  the guest answered SSH 11 to 16 s, and ran its Dock 14 to 18 s, after
  `reims-ctl start` returned. The second start printed no line and booted
  from NVMe again. The 26.7.2 VM with its offline installer attached kept
  its disk on SATA (`QEMU HARDDISK`) and started its installed macOS; the
  15.8.2 VM set to `ahci` stayed on SATA. None of the 14 boots logged a
  `reims-vgpu: fatal` line.
- On a Windows host, under WHPX with the library on a UHD 630: VMs on an
  overlay of an installed macOS 26.7.2 disk, made by `reims-ctl create
  --disk` with the `disk_controller` line then taken out of their settings.
  The first start moved the disk to NVMe, printing the line, and the guest
  answered SSH 32 s and ran its Dock 38 s after the start returned, its boot
  volume on `QEMU NVMe Ctrl`; the second start printed nothing and booted
  from NVMe again. With Recovery 26's image attached and the firmware
  variables of the VM the disk was installed in, the disk stayed on SATA and
  the guest started its installed macOS; set to `ahci`, it stayed on SATA.
  No boot logged a `reims-vgpu: fatal` line.
- `reims-ctl command` of the commit before the move and of the move's commit
  give the same QEMU command for settings that name no controller with an
  installer attached, and for settings that name `ahci`.

**Measured** on 2026-11-12, with the guest set and option ROM of
`a379a5a45`, each guest given 6 GiB:
- Recovery 26.6.2 (25G83), the image `reims-ctl create --macos tahoe`
  downloads, reached its menu 20 to 32 s after QEMU started with a new disk
  on NVMe, and in 30 s on AHCI (jobs m3-max-19896 on one
  host, 20026 and 20013 on another, each on a Radeon 780M). On NVMe,
  Disk Utility erased the disk as APFS, and macOS 26.7.3 installed onto it
  and reached its desktop through Setup Assistant (jobs 20026 and 20047).
- Recovery 11.6 (20G165), 12.5.1 (21G83), 13.4.1 (22F82), 14.6.1 (23G93)
  and 15.4.1 (24E263), the images `--macos 11` to `15` download, each
  reached its menu with a new disk on NVMe, and Disk Utility listed the disk
  (137.44 GB, PCI-Express, `disk0`) and erased it as APFS (jobs m3-max-20246
  and 20278, a Radeon 780M).
- Installed 11.7.11, 12.7.6, 13.7.8, 14.8.9, 15.8.2 and 26.7.2, each booted
  from overlays of its disks with the disk on NVMe, answered SSH 12 to 23 s
  after QEMU started and presented their desktops, with `disk0` on
  `QEMU NVMe Ctrl` (job m3-max-20061, an RTX 3090;
  not timing runs).
- Each of those NVMe boots had `discard=unmap` on the drive.

On 2026-10-27 a new macOS 26 VM on NVMe booted Recovery slowly and listed
no disk, and NVMe was not the cause. Two video drivers of that day's guest
set (reims-util `cbde8611`, for the paravirtualized GPU since deleted)
waited in their start, with no timeout, for an IOSurface mapper that
macOS 26's Recovery leaves unbound. With that set, Recovery 26.6.2 stopped
at the Apple logo's progress bar on NVMe (44% at 8 min, job m3-max-20142)
and on AHCI (46% at 13 min, job 20158), on an Iris Xe; the
set of its next commit, `8a8a852`, which bounds only those two waits,
reached the menu in 40 s and listed the NVMe disk in Disk Utility (job
20143). No boot with that set was watched past 13 minutes, so whether its
Recovery came up at last, and without the disk, as reported, was not seen.
reims-ctl made new VMs on SATA from that report until NVMe became the
default again, with its drive without `discard=unmap` (below), which it kept
until it took `discard-no-unref=on` beside it on Linux hosts (above).

**Measured** on 2026-11-12, six cold boots of macOS 26.7.2 (25G332) on
the Lexar NM620's host (above), three with the disk on NVMe and three on AHCI, in
turn, each from a reflink clone of the same disk, with reims-ctl's two disk
lines of then (NVMe's with `discard=unmap`), on the Radeon 780M and 8 GiB of guest RAM (jobs m3-max-21073,
21194, 21195 and 21196; the host's disk as in "Linux hosts: the guest's
disk"):
- The guest booted sooner on NVMe. It answered SSH 9.9 s after QEMU
  started on NVMe and 12.9 to 13.0 s on AHCI. loginwindow started at 5.6 to
  5.9 s on NVMe and 8.9 to 9.0 s on AHCI, and Finder at 14.4 to 14.7 s and
  18.1 to 18.2 s.
- Two of the three NVMe boots had waits in their first 150 s (a wait as in
  "Linux hosts: the guest's disk", here of 300 ms or more): 3, 7.76 s in
  all, and 7, 13.67 s in all. The third had none, and no AHCI boot had one.
  Each NVMe wait began with a guest flush or write outstanding and 28 to 192
  commands behind it, while the host's SSD had a single request in flight.
  Most came within 2 s of the guest's TRIMs (300 to 390 a boot), which
  reach the image only on NVMe, through `discard=unmap`.
- A 2 GiB file written from `/dev/urandom` (about 500 MB/s in the guest)
  reached QEMU in 8.3 to 12.0 s on NVMe, with 1 to 4 waits, and in 4.8 s on
  AHCI, with none. Read back after a `purge`, it took 0.56 to 0.60 s on NVMe
  and 0.83 to 0.87 s on AHCI. The first GiB of a `tar` of
  `/System/Library/Frameworks` took 7.4 to 8.5 s on either.

**Measured** on 2026-12-05, on the same host, SSD and guest, with
reims-ctl and QEMU of `8bd7dbf2d`, six cold boots in two rounds of three
arms in turn, each from a reflink clone of one disk, kept until the last
boot ended (job m3-max-89317): AHCI; NVMe with `discard=unmap`; and NVMe
without it, as reims-ctl gives it now. Waits as above, of 300 ms or more;
each figure is per boot, the two rounds in order:
- In the first 150 s, NVMe with `discard=unmap` had 3 waits (7.21 s in
  all, the longest 3.79 s) and 5 (6.09 s, the longest 1.77 s). AHCI had
  none. NVMe without discard had none and one of 0.63 s, while the host's
  SSD carried out 2.5 GiB of discards: that drive sends none, and the
  previous boot's guest had just deleted 4 GiB with `discard=unmap`.
- A 4 GiB file written and synced, deleted and synced, and 60 s idle,
  while a 4 KiB write with an `fsync` every 100 ms timed the guest's disk:
  the longest of those writes took 481 and 359 ms on AHCI, 965 and 927 ms
  on NVMe with `discard=unmap`, and 207 and 64 ms on NVMe without it. QEMU's
  main loop, timed by a QMP query every 100 ms, answered within 28 ms
  throughout on AHCI and within 202 ms on NVMe without discard; with
  `discard=unmap` it once took 857 ms.
- In the guest, on a 10 GiB file with caching off (seq: 1 MiB at queue
  depth 8; random: 4 KiB for 10 s at depth 1 and 32), the two rounds'
  means were, on AHCI and on NVMe without discard: sequential writes
  2,211 and 2,385 MB/s, reads 2,656 and 2,902 MB/s; random reads 3,890 and
  6,460 IOPS at depth 1, 16,834 and 49,376 at 32; random writes 7,456 and
  27,504 IOPS at depth 1, 9,424 and 27,465 at 32. Font Book's first
  launch took 3.13 and 2.59 s, and its next two 2.85 and 2.40 s. With
  `discard=unmap`, sequential writes took 1,355 MB/s.

Without `discard=unmap`, as for a version 2 image now, the image keeps the
space the guest frees, as on AHCI. **Measured** on
2026-11-12 on a host whose home is btrfs as this one's, from reflink clones
of a macOS 26.7.2 disk on NVMe (jobs m3-max-21375 and 21412): a 4 GiB file
written, synced and deleted came
back to the host within 60 s with `discard=unmap`, and not at all without
it. Without it the guest's next writes reuse that space: a second 4 GiB
file took 0.1 GiB more on the host, written over blocks the guest had
freed and the image still held.

**Measured** on 2026-12-13, on the Lexar NM620 under btrfs as above, with
the library on an RTX 5080, six cold boots of macOS 26.7.2 in turn, each
from a reflink clone of one disk (job m3-max-98943), with the drive on NVMe
three ways: without discard, with `discard=unmap`, and with
`discard=unmap,discard-no-unref=on`, two boots each. Each boot wrote and
synced a 4 GiB file, deleted and synced it, and stayed 60 s idle, while a
4 KiB write with an `fsync` every 100 ms timed the guest's disk. Waits as
above, of 300 ms or more, each figure per boot:
- Without discard: no wait in the boots or after the deletes, the longest
  timed write 566 and 72 ms, and none of the 4 GiB came back to the host.
- With `discard=unmap`: one boot had a wait of 1.75 s in the boot and 8
  after the delete, the longest 3.34 s, with a timed write of 7.6 s; the
  other had none, the longest timed write 119 ms. Each gave the host back
  3.99 GiB. A discard waited for the image file's `fdatasync`, under the
  image's lock, 6 times after each delete.
- With `discard-no-unref=on`: no wait in the boots, 1 (0.61 s) and 2 (0.65
  and 0.31 s) after the deletes, the longest timed write 520 and 599 ms.
  They gave the host back 4.0 and 3.99 GiB, and no discard waited for an
  `fdatasync`. Two of the three waits began with a guest flush whose
  `fdatasync` ran while a hole was being punched, and one with a host write
  that took 0.65 s.

**Unknown**: how NVMe and AHCI compare on a host whose SSD shows no waits
(the Samsung 970 EVO Plus, above); how the three NVMe drives' waits compare
on an image that shares no extents with another file, as a user's does,
where these boots ran on reflink clones; and the waits and the space given
back on a Windows host, where no run has used `discard-no-unref`.

### x86-64 macOS guests: the disk on virtio

A VM whose settings choose virtio has its system disk on QEMU's
`virtio-blk-pci` device of its own at slot 6, the first slot no other device
of the machine takes, with `discard=unmap`, which passes the guest's TRIMs to
the image, and an iothread of its own (`io0`), which runs the disk's
requests and their completions outside QEMU's main loop. OpenCore's image
and the installer stay on AHCI (`crates/reims-ctl/src/qemu.rs`). A qcow2
image of version 3, as every disk reims-ctl makes is, also takes
`discard-no-unref=on`:

```sh
-object iothread,id=io0 \
-drive id=disk,if=none,format=qcow2,file=disk.qcow2,l2-cache-size=32M,discard=unmap,discard-no-unref=on \
-device virtio-blk-pci,drive=disk,iothread=io0,addr=0x6
```

With it, a cluster the guest TRIMs keeps its place in the image, its L2
entry marked to read as zeros and its refcount as it was, and QEMU punches
its range out of the image's file, as on NVMe: the host gets the space back,
and the guest's next write there lands in the same cluster. Without it, as
for a version 2 image, which QEMU refuses with the option (`block/qcow2.c`),
a TRIM frees the cluster in the image, changing its refcount. Either way a
whole TRIMmed cluster reads as zeros, and a TRIM of part of a cluster changes
nothing (`qcow2_co_pdiscard`).

macOS's AppleVirtIO (`com.apple.driver.AppleVirtIO`) drives it as an
`AppleVirtIOBlockStorageDevice`, a solid-state disk. Disk Utility names the
disk `Apple Inc. VirtIO Block Media`, the name of its IOMedia and
`diskutil info`'s Device / Media Name: virtio-blk has no model for the name
to come from.

**Measured** on 2026-11-23, with the guest set, option ROM, library and QEMU
of `aed8655a6`, on an RTX 3090 and 8 GiB of guest RAM:
installed macOS 26.7.2 (25G332), booted from a `snapshot=on` overlay of its
disk with the disk moved from SATA to virtio, on the drive options of then
(SATA's: no `discard=unmap`, no iothread and QEMU's own L2 cache), answered
SSH 15 s after QEMU started, as the same boot on SATA did (job m3-max-70320; neither a timing
run), and presented its desktop on Metal 3 with ReimsGraphics loaded. It
shut down from inside with QEMU exiting 0 and no fatal line (job
m3-max-70333). Its `disk0` was the virtio disk (137.4 GB, internal, solid
state), with the APFS container it started from on it. The guest's NVRAM
still named the disk's SATA path as its boot device (`efi-boot-device-data`:
`PciRoot(0x0)/Pci(0x2,0x0)/Sata(0x3,0x0,0x0)/HD(2,GPT,…)`), and with no
installer attached OpenCore started macOS from the virtio disk.

**Measured** on 2026-12-13, one cold boot of macOS 26.7.2 with the disk on
virtio and `discard-no-unref=on`, from a reflink clone on a Lexar NM620
under btrfs (`compress=zstd:1,ssd,discard=async`), on an RTX 5080 (job
m3-max-98943): a 4 GiB file written and synced, deleted and synced, then
60 s idle while a 4 KiB write with an `fsync` every 100 ms timed the disk,
gave 3.98 GiB back to the host, with one wait of 0.49 s (a span of 300 ms or
more in which none of the guest's outstanding disk commands completed) in
that window and none in the boot.

**Unknown**: whether macOS 11 to 15 start from a disk on virtio, whether
macOS's Recovery and installers find a new disk there, how virtio's disk
waits on btrfs compare with AHCI's and NVMe's now that its requests run on an
iothread, how virtio's waits with and without `discard-no-unref` compare on
an image that shares no extents with another file, and anything on a Windows
host, where no run has used the option.

### x86-64 macOS guests: compacting the disk

At each start, before QEMU opens it, reims-ctl looks at the VM's qcow2
system disk and compacts it where that gives back at least what it writes
(`crates/reims-ctl/src/compact.rs`, run from `runtime::start`):
`qemu-img convert` writes the disk to a copy beside it,
`disk.qcow2.<pid>.compacting`, with the image's own format options as
`qemu-img info` gives them (its version among them, so a version 2 image
stays version 2), the copy is synced, and it is renamed over the disk,
where the disk is still the file that was copied.

The rule reads three numbers at each start, with no setting and no
threshold of its own:
- what the image needs: `qemu-img measure`'s `required`, the metadata of
  the whole disk and each cluster that does not read as zeros
  (`qcow2_measure` skips zero ranges);
- what its file holds on the host: its bytes no other file shares, where
  the file system tells them (FIEMAP's unshared extents on Linux, APFS's
  private size on macOS), at most its allocated bytes; else its allocated
  bytes;
- the space free in the VM's directory.

The look runs cheapest first: `qemu-img info`, `qemu-img measure`, then
one stat of the file's allocated bytes. The file's unshared bytes, which on
Linux take a walk of all its extents, are read only where its allocated
bytes alone pass the rule, as what the file holds is at most those. A file
is never taken to hold more than its allocated bytes: on a two-device
bcachefs mounted degraded, FIEMAP's unshared extents of the golden below
summed 113,792,774,144 B, twice its 56,896,417,792 allocated bytes
(measured; why is inferred: an extent counted once for each device it has
a copy on).

The disk is compacted where what it holds beyond what it needs is at least
what it needs, and where its directory has room for the copy twice over:
the copy takes at most what the image needs, so at least as much stays free
while it is written, and a start never fills the drive. A disk the rule
doesn't pick is left as it is and nothing is said. One it picks is left as
it is where the copy would not be the same disk or the disk is not the VM's
own, and the start says why: snapshots, which the copy would drop
(reims-ctl's snapshots of a qcow2 disk are internal ones), a backing file,
encryption, an external data file, persistent bitmaps, a mark of
corruption, a disk used in place outside the VM's directory or a link, a
file on ReFS, where reims-ctl can't tell what the file shares with a block
clone, or less room than twice the copy, naming what it needs.

What an image holds beyond what it needs is clusters it freed that its file
keeps. QEMU punches a TRIMmed or freed cluster's range out of the file, so
the rule finds little to give back, but where the host's file system has no
sparse files (exFAT), and in a Windows host's image that a QEMU without the
fork's `block/file-win32.c` freed them in. A TRIM the drive drops leaves the
image as it was: the disk on NVMe takes no `discard=unmap` for a version 2
image (the NVMe section above), so the clusters macOS frees there keep their
data, which `required` counts.

A copy that fails is removed, and the start goes on with the disk as it
was; the start says why. One stopped by Ctrl-C or SIGTERM (Ctrl+C or
Ctrl+Break on Windows), or by the interface quitting, is removed, and the
start ends. A copy a crash left behind is removed at the next start, which
says so. qemu-img writes a convert's target without flushing it
(`cache=unsafe` for the target, `qemu-img.c`), so reims-ctl syncs the copy
before the rename, and the directory after it on Linux and macOS. On Linux
qemu-img ends with reims-ctl, however reims-ctl ends (its parent-death
signal, `PR_SET_PDEATHSIG`), so none left running goes on writing a copy no
start takes; on macOS and Windows one left after reims-ctl was killed runs
until its copy is written. Where a start finds such a copy and its QEMU then
cannot lock the disk (`Failed to get "write" lock`), the start says that a
compaction an earlier start left running may hold the lock, and that its
qemu-img lets go of the disk once it ends.

**Measured** on 2026-12-13, the look at a 57.9 GB golden of macOS 26.7.2
(137,438,953,472 B virtual, a 57,893,978,112 B file) on a lab node, root on
iSCSI, 1 GbE shared (job m3-max-99260), three times back to back, the first
with none of the image in the page cache (fincore), before the look took
its order above:

| step | first, page cache cold | then, warm |
|---|---|---|
| `qemu-img info` | 14 ms | 7-9 ms |
| `qemu-img measure` | 654 ms | 30-32 ms |
| FIEMAP walk, 586,649 extents | 889 ms | 826-861 ms |

The first `measure` brought 23.2 MiB of the image into the page cache, its
L2 tables and their readahead. QEMU reads L2 tables as the guest boots, so
most of that cost moves into the look rather than adds to the start
(inferred: which of them a boot reads was not measured). In the look's
order, that golden's start costs `info` and `measure` alone: its 56.9 GB
of allocated bytes fail the rule against its required 57.9 GB, so its
extents are not walked.

**Unknown**: how long a compaction of a large disk takes, and what the look
costs cold on a local disk. No Windows host has run a compaction.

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

**Measured** on 2026-11-08 with the macOS 13.7.8 (22H730) test base, whose
copies on Linux hosts with a Radeon 780M and with an RTX 5080 Laptop GPU
came from one disk: its home and `~/Library` read `restricted`,
containermanagerd exited every 10 s, and Safari, Preview and Maps opened no
window, with our kexts and without them. After the repair, on a Radeon 780M
host, with SIP on, the three apps opened windows (Safari 5, Preview 4,
Maps 5) and containermanagerd did not exit in 3 minutes.

### x86-64 macOS guests: drivers of another build

A guest that boots reims-vgpu's kexts of another build, or this build's
kexts beside an older build's Metal bundle, draws its desktop without Metal.
The library says so in QEMU's log ([api.md](api.md), "The guest drivers'
lines"), and reims-ctl shows it with what to do.

**Measured** on 2026-12-02 on a Radeon 780M with
`macos-26.7.2-shared`, every VM started by reims-ctl on a qcow2 overlay of
the disk (jobs m3-max-79030 and m3-max-79099):
- The kexts of 2026-11-18 (wire version 2) on a version-3 host, the start
  unable to make the image again: the `guest drivers left` line came 71 and
  72 s after the start, about 11 s to the kexts' start and the 60 s the
  device waits. The screen showed the software desktop.
- In seven healthy boots, a kext's next register access came at most 65 ms
  after its read of `VERSION` (the framebuffer's, whose PAT rendezvous runs
  between the reads; the accelerator's at most 8 us). Under TCG, arm64 macOS
  26 on Ambrosia with the same card (job m3-max-79100), the two kexts'
  came 38 and 35 us after theirs, 70 s into the boot.
- The disk throttled to 4 and then 1 I/O a second (QMP
  `block_set_io_throttle`), from the kext's first register access for 150 s,
  did not stop RgfxGate's pass: it installed the bundle both times. A boot
  that keeps an older bundle comes from an older RgfxGate: this build's Graft
  and ReimsGraphics beside the RgfxGate of 2026-11-18 wrote `GUEST_BUNDLE`
  as another version's bundle, version 2, the pass untold. The next start,
  which made the image again, replaced the bundle, and that boot drew with
  Metal.
- A start killed once reims-util's `opencore.new.qcow2.part` appeared left
  `opencore.qcow2` byte for byte as it was. The next start of that image, one
  made before 2026-11-08 (`ReimsGraphicsLoader.kext` and its shims, no
  Graft), made it again, and the first boot drew with Metal.

## Signing

On a Mac, QEMU's build adds entitlements only to an emulator whose target
has HVF (`accel/hvf/entitlements.plist`), which `qemu-system-x86_64` on an
arm64 Mac has not, so the binary carries the linker's ad hoc signature
alone. The library is linked into it statically, so that signature covers
it. `cargo xtask dist` signs `libreims_vgpu.dylib` ad hoc, for hosts that
link it.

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
  restart (`guest-reset`) from a power-off (`guest-shutdown`). The panic's text
  is in the guest's NVRAM, the variables `AAPL,PanicInfo0000` on.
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
  jobs m3-max-19441 and m3-max-19474): the overlay's guest writes took up to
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

**The x86-64 guests** for a check's boots are on `homelab-um870-1` (Radeon
780M), one of each release, in `~/.cache/rvg-vms`: `macos-11.7.11`
(20G1443), `macos-12.7.6` (21H1320), `macos-13.7.8` (22H730),
`macos-14.8.9` (23J631), `macos-15.8.2` (24H232) and `macos-26.7.2-shared`
(25G332), each a `disk.qcow2` with its `opencore.qcow2` and `OVMF_VARS.fd`.
`macos-14.8.9` and `macos-15.8.2` are copies of the guests of the same names
in `~/.cache/rvg-vms` on `msi-laptop`, equal by SHA-256 on both hosts and
clean by `qemu-img check` (2026-11-09). Each is an 8 GiB guest; one job
booting `macos-14.8.9` and `macos-15.8.2` in turn, with the device, held
`--ram 18`, and their QEMUs peaked at 11.8 and 16.7 GiB of anonymous and
shared memory.

## arm64 guests

arm64 macOS guests run on QEMU's `vmapple` machine, under HVF, KVM or TCG,
on Ambrosia, our own arm64 firmware, which enters macOS's kernel itself.
Virtualization.framework's firmware, AVPBooter, does not boot on the
machine's layout. The branch's commits for it ("What vendor/qemu
carries", above) say what each one changes and why.

`reims-ctl start` runs an arm64 VM on that machine as `check-boot.sh` boots
one ("arm64 guests: the boot check of our configuration", below), with:
- the image of Ambrosia's release that `crates/reims-ctl/src/ambrosia.rs`
  pins, 0.1.4, by its zip's and its image's SHA-256. The installer's
  `reims-ctl __record-install` downloads it into the data directory, and a
  start downloads it where it is missing;
- the device, `reims-graphics-pci`;
- the configuration bundle, loaded at 0x120000000: the device's module,
  which reims-ctl's build makes from `firmware/ambrosia` with clang and the
  Rust toolchain's lld, and the arm64e set in `guest/prebuilt-arm64e`, with
  the VM's own kernel patches added, the `config.cpio` reims-restore writes
  beside its disks.

Its accelerator is the host's: `hvf,kernel-irqchip=on` on an arm64 Mac,
`kvm` on arm64 Linux, and `tcg,thread=multi` on x86-64 Linux and Windows.
On Linux the guest's RAM is a shared memfd, allocated whole as QEMU starts
("Linux hosts: guest RAM resident from the start"), and on Windows shared
memory of QEMU's RAM backend (`memory-backend-ram,share=on`), which
reims-vgpu's QEMU makes a pagefile-backed section, as an x86-64 VM's. Under HVF the machine
asks for 40 bits of guest physical address, which macOS's kernel maps (its `TCR_EL1.IPS` is 40
bits, read from xnu's source), or for the host's most where that is fewer; HVF's default is 36, and
the guest reads the size as its `ID_AA64MMFR0_EL1.PARange`. Under KVM the
VM has KVM's largest IPA size, and under TCG the `max` CPU's `PARange` is 52
bits. On Windows an arm64 VM runs emulated as on x86-64 Linux, much slower
than on an arm64 host. **Unmeasured** by us there: the one run so far is a
contributor's report (PR 203), macOS 27.2.1 (26B131) restored, finished and
booted to its desktop with 4 vCPUs on Windows 11, on an Intel Core
i7-12700H with an RTX 3060 Laptop GPU. `scripts/install-ctl.sh` builds that
`qemu-system-aarch64` with `--enable-gnutls`, since vmapple's AES engine
needs a crypto library, and on a Mac with `--enable-hvf`, signing it with
HVF's entitlement.

Under KVM the VM's bundle also carries `firmware/ambrosia/kvm.plist`'s
`Kernel` > `Patch`, after the VM's own (`crates/reims-ctl/src/prebuilt.rs`).
macOS's kernel sets up each GIC redistributor with a pre-indexed store,
`str w9, [x8, #128]!`, to `GICR_IGROUPR0` of its SGI frame, then a plain
store to `GICR_ISENABLER0`. A pre-indexed store traps with no instruction
syndrome (ISV=0), and the redistributor is KVM's in-kernel vGIC, so neither
KVM nor QEMU's ISV=0 emulator completes it: the guest takes an external
abort and panics early in its boot. The patch writes the same values to the
same two registers with two plain stores; `x8` keeps its value rather than
growing by 128, and the next instruction overwrites it.
Those four instructions are in `com.apple.kernel`'s `__TEXT_EXEC` once in
each VirtualMac2,1 kernelcache of macOS 13.6, 14.0, 14.6.1, 15.0, 15.6.1,
26.0, 26.6.2, 27.0.1 and 27.2.1 (**measured**, 2026-11-23), so the patch
sets `Expect` to 1: a kernel they are no longer in stops at Ambrosia with
`boot failed: Kernel.Patch for com.apple.kernel replaced 0 matches, not
the 1 it requires`, rather than at the abort.
HVF and TCG take the store as it is, and their VMs' bundles have no such
patch.

**Measured** 2026-11-23 under KVM on an M1 Pro (10 cores, 32 GB) with
Fedora Asahi Remix 45 (kernel `7.3.4-401.asahi.fc45`, 16 KiB pages; KVM's
IPA size limit 42 bits; Mesa 26.2.7's Honeykrisp), `scripts/install-ctl.sh`
run on this tree (`5347f649f` with the patch, `vendor/qemu` `c3e40185`,
Ambrosia 0.1.3) in a Fedora 45 container that has the host's `/dev/kvm`,
`/dev/udmabuf` and `/dev/dri`:
- `reims-ctl create macos --ipsw latest --cpus 4 --memory 8G` restored macOS
  27.2.1 (26B131). Its first boot ran the kernel and made the Data volume by
  EACS: within 48 s of QEMU's start it wrote the iBoot system container,
  NVRAM and 342 MiB of the main container, and reset the VM, at which
  Ambrosia stopped ([reims-restore's design](../crates/reims-restore/docs/design.md),
  "The Data volume, by EACS").
- After `reims-restore finish-eacs`, the next start showed Setup Assistant's
  first page, composited on the GPU, 75 s after QEMU started. The VM was then
  set up and used at its desktop (Finder, the Dock, Terminal, Safari, and
  Homebrew installing over the network), and QEMU logged no
  `reims-vgpu: fatal` line in its first 13 minutes.
- The bundle QEMU loaded held `kvm.plist`'s patch once. `reims-ctl` gives
  QEMU no serial port, so Ambrosia's `patch for com.apple.kernel: 1
  replaced` line was not read; `Expect` stops a boot whose patch replaced
  any other number.
- `check-boot.sh -k` has not run: its guest probes build on a Mac.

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

**Measured** 2026-11-18 with `vendor/qemu` at `66e66267` on the library of
`818dd28e6`, which are `0590cfde` and `9d42ed8e1` before their rebase onto
`d4896daf` and `a39e43e99`, the guest with 8 GiB:
- Under HVF on the M3 Max (macOS 27.0.1), Hypervisor.framework's default IPA
  size is 36 bits and its largest 40 (`hv_vm_config_get_max_ipa_size`),
  where the host's `kern.hv.ipa_size_16k` reads 2^42 and
  `kern.hv.ipa_size_4k` 2^40. Paused (`-S`), the machine answered a room of
  1012 GiB at 0x300000000, to 2^40, and the library took 65536 MiB of it at
  0x300000000 for the GPU's 65536 MiB of heaps, reserved to 0x1300000000:
  past 2^36, which a 36-bit IPA could not hold (job m3-max-49279).
- A cold boot of macOS 27.0.1 under HVF passed check-boot's 16 checks with
  no fatal line, with the pool grown over QMP (by the device's `x-pool-grow`,
  a property of the time, taken out since: no other measurement used it) once the
  desktop was drawn: a 256 MiB piece at 0x300000000 was mapped 0.5 s after
  the ask, and a 1 GiB piece at 0x310000000, which the library gave back once
  it was empty. The checks after it, metal-app's 600 frames among them, ran
  with the 256 MiB piece in (m3-max-49311).
- A cold boot of macOS 26.6.2 (25G83) under TCG on a Linux host's Radeon
  780M passed check-boot's 16 checks with no fatal line (m3-max-49362). The
  machine answered the same room, 1012 GiB at 0x300000000 to 2^40 (the
  `max` CPU's `PARange` is 52 bits under TCG, and the room stops at 40), and
  the library took 16978 MiB of it for the GPU's 16977 MiB of heaps. Grown
  over QMP once the desktop was drawn, a 256 MiB piece at 0x300000000 was
  mapped 0.5 s after the ask, and a 1 GiB piece at 0x310000000, which the
  library gave back once it was empty.
- A 40-bit IPA costs the guest nothing measurable against 36 bits. A program
  on Hypervisor.framework alone (one vCPU, 4 GiB of guest RAM the host had
  touched, 12 rounds alternating the sizes) measured a guest's first touch
  of each 16 KiB page, where HVF fills its stage-2 tables, at 1320.8 ns at
  36 bits and 1328.2 ns at 40 (medians; rounds 1296-1376 and 1272-1358), a
  sweep over the warm pages at 9.8 ns a page at both, and a dependent load
  from each page in a random cycle at 153.9 and 153.3 ns (147-156 and
  146-163). RAM at 256 GiB, past 2^36, measured the same (m3-max-49295).
- Other Macs' largest IPA size: on an M2 it is at most 36 bits (read: Linux
  KVM on an M2 MacBook Air found a host IPA limit below 40, in a public
  qemu-devel thread), so the machine asks for 36 there and an 8 GiB guest's
  room ends at 64 GiB, 52 GiB of it. The M1's and the M4's are not known.

**Measured** on the M3 Max under HVF on 2026-11-08, with `vendor/qemu` at
`aef8a7cf` configured as above on the library of `61b1aac9e`, Ambrosia's
`44f0dac` and APFS clones of a macOS 26.6.2 (25G83) guest's disks:
- With the module, in each of two boots, Ambrosia logged `reims-graphics
  at 00:05.0: 1920x1080, framebuffer 0x80400000, registers 0x50000000` and
  started its console there. The screendumps showed its log from the
  console's start to the kernel's entry, and the kernel's progress bar
  beneath it, advancing; the guest has no driver for the device (our kexts
  are x86-64), so that is all the display showed. The guest answered SSH
  12 s after QEMU started, with System Integrity Protection enabled and
  `kern.bootargs` empty, and QEMU logged no `reims-vgpu: fatal` line. Once
  the second boot answered SSH, QEMU's `info pci` had BAR 0 at 0x50000000
  and BAR 2 at 0x80000000, where the module put them, and the other
  devices' BARs from 0x50001000 up, where the kernel put them.
- With the device and no module, the guest answered SSH 11 s after QEMU
  started, with SIP enabled and no boot arguments; the display stayed
  black, and `info pci` listed both of the device's BARs as not mapped.
- The device as it was before `7aee20f4`, with the scanout's dirty log
  (`c7909d60`'s `reims-graphics-pci.c`, on the library of `a851db6a7`),
  stopped QEMU under HVF as soon as the module set the scanout:
  `accel/hvf/hvf-all.c:74:do_hv_vm_protect: assertion failed:
  (!(size & ~page_mask))`.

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

An arm64 VM with audio on gets, under KVM, an x86-64 VM's two virtio sound
devices on the same backend ("x86-64 macOS guests: audio", above): one with an output
stream alone and one with an input stream alone. They follow the GPU, at the
slots QEMU picks, and there is no HDA, since Ambrosia plays no boot chime.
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
- Recording, and arm64 guests under HVF or TCG, are **unknown**. Until a
  guest boots with the devices under HVF and under TCG, reims-ctl gives an
  arm64 VM sound under KVM alone (`crates/reims-ctl/src/qemu.rs`, `vmapple`).

### arm64 guests: USB passthrough

On a Linux host, an arm64 VM takes the host's USB devices as an x86-64 VM
does ("x86-64 macOS guests: USB passthrough", above): `usb-host` by
`vendorid` and `productid`, with `hostbus` and `hostport` where the device
was chosen beside a twin, attached at start and by QMP's `device_add` while
the VM runs. The controller is `vmapple`'s own `qemu-xhci`, which the machine
makes with its keyboard and tablet (hw/vmapple/vmapple.c,
`create_pcie`). It has no id, so its bus is named from its type,
`usb-bus.0`, and reims-ctl gives it the x86-64 VM's seven ports with
`-global`:

```sh
-global qemu-xhci.p2=7 -global qemu-xhci.p3=7 \
-device usb-host,id=usb-1050-0407,bus=usb-bus.0,vendorid=0x1050,productid=0x0407
```

An arm64 VM takes four devices at most, all on that controller, where an
x86-64 VM takes 96 on controllers reims-ctl adds: reims-ctl adds none to
`vmapple`, as no arm64 Linux host with KVM is at hand to boot a guest with
a second controller on. The limit is known, and lifts once a guest boots
with one there.

**Measured** 2026-11-24 on an M1 Pro under Fedora Asahi Remix 45 (Linux
7.3.4, 16 KiB pages), with QEMU built from `development` at `5347f649f` with
the KVM and audio branches merged (#166, #168), realizing `vmapple` paused
(`-S`, TCG) and `info usb` over QMP: the keyboard and the tablet take ports 1
and 2, and four `usb-host` devices take ports 3 to 6. At QEMU's default of
four ports, the fourth device's port took a full-speed `usb-hub` and the
second to fourth devices went on it (ports 4.1 to 4.3). A `usb-host`
`device_add` without a bus went on `usb-bus.0`, and its `device_del` ended in
`DEVICE_DELETED`.

**Measured** 2026-11-24 on the same host under KVM, booting a reflink clone
of a macOS 27.2.1 (26B131) guest with this change's reims-ctl, given an
iPhone (05ac:12a8, high speed), with the QEMU above run in a rootless
distrobox (Fedora 45), as that host runs it, and `usb_host_*` traced:
- The guest lists the controller's 14 ports, `AppleUSB20XHCIPort` at
  `port` 8 to 14 and `AppleUSB30XHCIPort` at 1 to 7, and keeps the keyboard
  and the tablet on the first two, under `AppleUSBXHCIPCI`.
- At the second start, the guest addressed the iPhone, read its
  descriptors and strings, and listed it as an `IOUSBHostDevice` at
  0x01a00000 (port 3), 480 Mb/s, with its serial number. Each of its
  SET_CONFIGURATION 4 then failed, `libusb_set_configuration: -6 [BUSY]`,
  about three a second: the host's usbmuxd keeps the iPhone's interface 1
  claimed through usbfs, which `usb-host` does not detach as it does a
  kernel driver (QEMU detached `cdc_ncm`). The iPhone stays unusable in the
  guest while usbmuxd runs. This does not depend on the guest's
  architecture.
- Taken back while the VM ran (`reims-ctl usb --remove`), it left the
  guest's USB tree within a second, and the host's drivers took it again.
- QEMU in the container sees only the USB devices plugged in as it starts.
  An iPhone reset re-enumerates as a new device (number 2 to 3 at the first
  start, as QEMU took it from `ipheth`; 3 to 4 as `usb_host_close` reset
  it): each time QEMU's `info usbhost` did not list the new number, though
  its file was there and the user could open it, so QEMU did not open it
  again, and the guest did not get it back when it was given again.
  `info usbhost` never listed a new device, and once one had gone it
  listed none at all, an enclosure on another bus that nobody touched
  among them. Why the arrivals never reach libusb there is **unknown**. In a
  container like that one, a USB device given to a VM must be plugged in
  before the VM starts, and keep its device number while the VM runs.
- With usbmuxd stopped and masked for the boot (`systemctl mask
  --runtime`), so that nothing on the host held the iPhone, the guest sent
  the vendor requests 0xc045, 0x4040 and 0xc045, then 0xc052 with wIndex 3;
  4 ms later the iPhone disconnected and came back as a new device, which
  QEMU in the container did not see.
- With the same QEMU run on the host itself, its libraries installed there,
  and usbmuxd still stopped, the guest set the iPhone's configuration 5;
  QEMU detached `cdc_ncm` from interfaces 2 and 4, claimed all six, and bulk
  transfers ran on endpoints 4 and 5, with the iPhone at 0x01a00000 in the
  guest's USB tree. When the host's usbmuxd started again, it took the
  iPhone from the VM. As the iPhone re-enumerated after that (device numbers
  2 to 6, across a reset of the host's controller), QEMU on the host opened
  each new device (`usb_host_open_success`).
- What keeps usbmuxd off one iPhone for good, read from its udev rule
  (`39-usbmuxd.rules`, which unconfigures the device, makes it usbmuxd's and
  starts usbmuxd): a rule in a file that sorts after it, matching that
  iPhone's `serial`, that sets `ENV{SYSTEMD_WANTS}=""` and
  `ENV{USBMUX_SUPPORTED}=""`. A usbmuxd already running for another Apple
  device still takes it.

**Measured** 2026-11-24 on the same host and guest, the VM started by
reims-ctl on the host, both built from this branch merged with #166 and
#168, and that rule
installed, so that usbmuxd never started:
- With QEMU's default, which makes each port reset the guest asks for a
  reset of the device (`usb_host_reset`, `libusb_reset_device`), the iPhone
  left the guest for good. Each reset made it leave the bus and come back
  as a new device. The guest reset it as QEMU attached it; addressed it
  and sent 0xc045, 0x4040, 0xc045 and 0xc052 with wIndex 3, after which it
  came back as a new device; reset that one, which came back again; and
  sent the same requests to the third, which left the bus 1 s after its
  0xc052 and did not come back while it stayed plugged in, the Type-C port
  still reporting its partner. Plugged in again, it went the same way.
- With `guest-reset=off` on its `usb-host` device, given again over QMP,
  and the iPhone plugged in again, it came back as a new device once, after
  the 0xc052, and stayed. The guest set its configuration and the
  alternate setting 1 of its two NCM data interfaces, and its own drivers
  took every interface: `usbmuxd` (`AppleUSBHostInterfaceUserClient`) the
  multiplexor, and `AppleUSBNCM11Control` and `AppleUSBNCM11Data` the two NCM
  pairs, as `en1` (up, with a link-local IPv6 address) and `anri0`.
  `system_profiler SPUSBHostDataType` listed it at 480 Mb/s with its serial
  number.
- With `guest-reset=off` given by reims-ctl, the VM stopped and started
  again with the iPhone left plugged in: as QEMU exited it reset the iPhone
  (`usb_host_exit_notifier`), which came back as a new device. The next
  VM's guest addressed it, sent 0xc045, 0x4040, 0xc045 and 0xc052 with
  wIndex 3, and it left the bus 1 s later and did not come back, unlocked
  or not, until it was plugged in again. Plugged in again, it re-enumerated
  once after the 0xc052 and the guest drove it.
- A guest restart, in which QEMU runs on and, with `guest-reset=off`, does
  not reset the iPhone: the rebooted guest addressed it, sent 0xc045 and
  0x4040, and, with no 0xc052, set its configuration 5 at once. The iPhone
  stayed on the bus as the same device, and the guest drove it.
- So reims-ctl gives Apple's iOS devices, the IDs usbmuxd's rule names,
  `guest-reset=off` and vendor/qemu's `reset-on-close=off`, which leaves
  the device unreset as QEMU lets go of it (`usb::never_reset`), at a start
  and over QMP, for x86-64 VMs too.
- A VM stopped and started again with `reset-on-close=off`, which leaves the
  iPhone unreset as QEMU exits, is **unknown**: no run has stopped one.

macOS hosts give no VM USB devices: reims-ctl lists the host's devices from
Linux's sysfs alone.

### arm64 guests: the boot check of our configuration

Ambrosia's done list has 10 boots of our configuration: macOS 13.6, 14.6.1,
15.6.1, 26.6.2 and 27.0.1, each under HVF on the M3 Max and under TCG on a
Linux member. The boot check covers four of them, macOS 14.6.1, 15.6.1,
26.6.2 and 27.0.1, and macOS 27.2.1 (26B131) beside them: arm64 macOS 11 to 13
are not supported for now (owner, 2026-11-09), since macOS 13.6 offers the
device no MSI and the kexts have no INTx path, and the arm64e set is placed
from Darwin 23. 27.2.1 boots on Ambrosia's development from its `0e6489b` on,
not on Ambrosia 0.1.1: there its kernel is entered and no login comes (job
`m3-max-14589`), as 27.2.1's kernel checks a memory size in its boot arguments
that 0.1.1 leaves at 0. Our configuration is the module's early console with Graft and
our two kexts added to the kernel collection. Its bundle is built from the
kexts' arm64e builds, and `check-boot.sh` checks one boot of it:

```sh
make -C firmware/ambrosia config-bundle GRAFT=<Graft.kext> \
  REIMS_GRAPHICS=<ReimsGraphics.kext> RGFXGATE=<RgfxGate.kext>
make -C firmware/ambrosia guest-tools          # on a Mac: the guest probes for arm64
firmware/ambrosia/check-boot.sh -f <Ambrosia>/target/ambrosia.bin \
  -q <qemu-system-aarch64 with the device> ~/.local/share/reims-ctl/vms/macos-26
```

On an arm64 Linux host the same check runs under KVM: `config-bundle KVM=1`
adds `kvm.plist`'s patch (above) to the bundle, and `check-boot.sh -k`
boots it with `-accel kvm`, and stops before the boot where the bundle
lacks the patch.

- **The bundle.** `config-bundle` writes `build/Config.cpio`: the module's
  `config.plist` with a `Kernel` > `Add` entry for each kext, Graft first,
  `Graphics` > `DisplayNode` set to the list `reims-display0` to
  `reims-display3`, and the kexts under
  `Kexts/`. It checks each kext's `CFBundleIdentifier`
  (`ai.aneesiqbal.graft`, `ai.aneesiqbal.ReimsGraphics`,
  `ai.aneesiqbal.RgfxGate`) and that its executable has an arm64e slice,
  and names every kext that is not given or fails, writing no bundle.
- **The Ambrosia it needs.** `Graphics` > `DisplayNode` as a list needs
  Ambrosia 0.1.3 (tag `v0.1.3`, commit `1b924d9`) or later (Ambrosia's
  `docs/configuration.md`, "Graphics > DisplayNode"); an older Ambrosia
  refuses the bundle (`Graphics.DisplayNode is not a string`). Under HVF and
  TCG a guest of more than one CPU needs Ambrosia 0.1.4, whose CPUs set their
  own pointer authentication keys ("What vendor/qemu carries", above). Where
  the module drives a display, Ambrosia adds `/arm-io/reims-display0`, a
  `display-subsystem` node, to the device tree before the kernel starts, and
  one for each other display the module reports, and logs `ambrosia: display node
  /arm-io/reims-display<i>, a display-subsystem` for each; ReimsGraphics uses
  each node as its display's ([architecture.md](architecture.md) 11.5).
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
- **Measured at two displays and one.** On Ambrosia 0.1.3's image
  (`ambrosia.bin` 617ac54c) with our bundle, arm64 14.6.1, 15.6.1 and 26.6.2
  under TCG on a Radeon 780M, and 27.0.1 under HVF on the M3
  with no window, each booted at `displays=2` to the desktop on both heads:
  Ambrosia logged a node for display 0 and display 1, WindowServer logged
  `FB Count = 2`, CoreGraphics listed two displays with display 0 the main
  one at (0, 0) and display 1 at (1920, 0), and no `reims-vgpu: fatal` line
  came (potluck jobs m3-max-35037 and m3-max-35038, 15.6.1 twice). At
  `displays=1` each booted with one node, one display and the feature word
  of a boot before multiple displays (m3-max-35037, 35039, 35254, 35255).
  Before the release registered the displays in turn, 15.6.1's WindowServer
  took one of two services in one boot (m3-max-34657, `Timeout: expect: 2
  current: 1`) and made display 1 the main one in another (m3-max-34945).
  `system_profiler SPDisplaysDataType` lists no display on an arm64 guest at
  either count, so the boots count displays through CoreGraphics.
- **Measured on Ambrosia 0.1.4.** On its release image (`ambrosia.bin`
  07b5d0ab) with our bundle, 4 CPUs and no copied pointer authentication keys
  (`cpu-on-copies-pauth-keys` off), these booted to the desktop, took input
  and powered off:

  | guest | host | displays | result |
  |---|---|---|---|
  | 26.6.2 | TCG on a Radeon 780M | 1 | passed (m3-max-109267) |
  | 27.0.1 | HVF on an M3 | 1, and 2 | passed (m3-max-109310, m3-max-109338) |
  | 27.3 | HVF on an M3 | 1 | passed (m3-max-109338) |
  | 14.6.1 | HVF on an M3 | 2 | passed (m3-max-109416) |
  | 14.6.1, 26.6.2 | HVF on an M3 | 1 | each passed on its second boot (below) |
  | 14.6.1 | TCG on a Radeon 780M | 2 | 2 of 4 passed (m3-max-109317, m3-max-109431; below) |
  | 27.3.1, 27.2.1, 15.6.1 | HVF on an M3 | 1 | restored from their IPSWs, then booted to Setup Assistant (m3-max-109961, m3-max-109314, m3-max-109395) |

  With the keys copied 0.1.4 boots too (14.6.1 under TCG and 27.0.1 under
  HVF, one display each, m3-max-109362 and m3-max-109338). 0.1.3 without them
  does not: 27.0.1 under HVF reached no login. Not run: KVM, as no arm64
  Linux host was at hand, and 15.6.1 under TCG.
- **What failed there, and why.** Neither failure is Ambrosia's.
  - 14.6.1 under TCG at two displays drew nothing in two of its four boots,
    nor in a fifth on the M3 (m3-max-109544): WindowServer logged
    `Timeout: expect: 2 current: 0` and went on without a
    display. It waits 30 s for its displays, and macOS registers the kexts of
    the auxiliary collection, ReimsGraphics among them, only once its
    `kernelmanagerd` asks, after checks of its own that took about 49 s in the
    fifth boot and 1.6 s under HVF. ReimsGraphics and Graft
    take under a second of it. One display has the same limit. 0.1.3 with the
    keys copied passed the three boots alternated with those (m3-max-109431),
    but one of its earlier boots had failed in the same way (m3-max-36607).
    ReimsGraphics now ends such a WindowServer once, and the guest shows its
    login window (graphics-kext/design.md, "Multiple displays"). With it, one
    of six such boots missed its displays and got them back (m3-max-109754).
  - The first boots of 14.6.1 and 26.6.2 under HVF at one display failed the
    script's frame checks: 14.6.1 dropped its first 465 frames within 1.5 s,
    and 26.6.2 stood still once for 9.8 s. Each was translating hundreds of
    shaders for the first time (211 and 482), which is the likely cause and
    is not proved; the second boot of each passed.
- **The boot.** The script boots APFS clones of the guest's disks (`cp -c`;
  `cp --reflink=always` on Linux) in its log directory and removes them at
  the end, with 8 GiB, 4 CPUs, the device, `REIMS_VGPU_WINDOW=0` and
  `REIMS_VGPU_LOG=info`, and forwards SSH from port 10090 (`-p`). Under TCG
  and KVM the guest's RAM is a shared memfd, as `reims-ctl` gives its VMs on Linux:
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
  verdict; the script's header says what each one reads. `firmware`:
  Ambrosia entered the kernel; where it stops the boot, its line, and QEMU
  is stopped at once. `console`: the module's early console. `ssh`: a login
  within 90 s of QEMU's start under HVF, 450 s under TCG. `sip`, `boot-args`:
  `csrutil status` enabled and `kern.bootargs` empty. `kexts`: `kmutil
  showloaded` lists the three identifiers. `windowserver-metal`: the
  desktop's processes up, `bench -l` listing a
  Metal device that is not Apple's paravirtual one, WindowServer's pid kept,
  and the host's log showing an IOSurface the guest presented.
  `metal-app`: `present_probe` full-screen in the user's session, with
  at most a tenth of its frames lost, measured from a second after its window is first shown,
  which it waits up to 60 s for (`-v 60`, the line's `visible_s`): under TCG
  the guest's post-login launches can hold a new window back for seconds
  ([lessons.md](lessons.md)), and a window not shown in that time fails,
  saying so. Under TCG it passes on frames presented with at most 3
  answers missing, and its drops are printed but not judged, as the emulated
  CPU sets WindowServer's composite rate (pacing is judged under HVF only).
  Its line also gives the host's display flips during the probe,
  WindowServer's own present rate, and on Linux the host's pressure over it
  (`/proc/pressure`: the time a second some task waited for a CPU, for
  memory and for IO, and all did for memory; `/proc/vmstat`: direct
  compactions and reclaims). The probe's window is full-screen at the status
  level, which needs no right to be in front ([lessons.md](lessons.md)). A
  probe that falls short while Setup
  Assistant runs fails as unread, naming it, as its full-screen window
  covers the probe's. `sole-holder`: `sole_holder_probe`
  (`guest/bundle/tools/sole_holder_probe.c`) exits 0, the kernel answering
  anonymous memory as the bundle's sole holder's clause reads it and the kext
  making and refusing a sole holder's pages block as it says, with no Metal
  work beside it. `bundle-install`: RgfxGate's Graft client state reads
  installed, tagged or present, and `/Library/GPUBundles/reims-graphics.bundle`
  carries the restricted flag and the `KernelExtensionManagement` rootless
  class. `amfi-map`: WindowServer maps the bundle's executable (`sudo lsof`
  on its pid), by the bundle's path or by the path RgfxGate placed it at,
  `/System/Library/CoreServices/CoreTypes.bundle/Contents/Library/ai.aneesiqbal.reims-graphics`,
  which Metal maps through the link, and the boot's log has no AMFI or
  library-validation denial naming it. `page-count`: the kext's count of a surface's pages
  (`mach_vm_region` over `kernel_map`, inside IOKit's pageable maps by
  `IOIteratePageableMaps`) did not take the guest down: after the Metal work,
  its `kern.bootsessionuuid` is the login's (each boot sets a new one;
  `kern.boottime` is not compared, as macOS corrects it while its clock
  settles) and no panic report was written in the run; its line gives the
  host's last count of IOSurface device caches (made, deferred, carrying
  pages, refused) and the kext's count lines (counted, not counted). Zero
  deferred while caches were made, no count line while caches were made, or
  no count that counted is printed under the verdict as a `check-boot:
  finding:` line, not a failure. Where the host's log has no count of its
  caches, which it logs only once one is made, no count line is not
  applicable, and the line says so. A count of the host's or the kext's in a
  form the script does not know fails, as does a host's log that names neither
  the caches' budget nor a count of them. `ax-matrix`: the boot's log has no
  `not able to set accessibility matrix` line from WindowServer. `icc`: the boot's log has no `Failed to
  set ICC curve` line and at most one `Failed to set ICC matrix`, a layer's
  `XYZ2Blend` that came a swap before its `Src2XYZ` (14.6.1's login, not at
  every boot; ReimsGraphics' `set_block`, RgfxMobileICC.hpp). The cursor's
  layer 1 logs none where the host converts the cursor (`CURSOR_COLOR`); this
  read, `ax-matrix`'s and `amfi-map`'s count only where the log printed its
  header. `amfi-refuse`: last of
  the guest's checks before the power-off, a copy of `/usr/bin/true` signed
  ad hoc with `com.apple.rootless.install`
  is killed by AMFI (exit 137), its refusal passing through RgfxGate's
  signature hook, and 5 s later `kern.bootsessionuuid` is still the
  login's. `poweroff`: last, after the screendump, the guest's own `sudo
  shutdown -h now` over SSH, then QMP's `SHUTDOWN` event with the reason
  `guest-shutdown` within 60 s under HVF and KVM, 300 s under TCG, after which
  QEMU exits; QEMU is stopped only after the wait. A run ended by QMP's quit
  alone would pass a guest that never powers off ([lessons.md](lessons.md)).
  The 60 s are over 5 times the slowest power-off measured of our own guests,
  x86-64 macOS's `shutdown -h now` in 6 to 11 s; an arm64 guest's on Ambrosia
  has not been measured. A failure names the wait and QMP's status at its end,
  and `firmware/ambrosia/check-boot-test.py` tests the wait against a QMP
  server of its own. `screen`: QMP's screendump at the end (`screen.png`, else
  `screen.ppm`) is not one colour or nearly so: its commonest colour covers
  at most 90% of it, and it has 1024 distinct colours or more. A desktop
  that WindowServer composites empty is one colour while it still presents,
  which `metal-app` passes, as it measures presentation and not pixels. The
  bounds are well clear of the screendumps of 69 passing boots under HVF
  on 2026-11-11 (14.6.1, 15.6.1, 26.6.2, 27.0.1 and 27.2.1): the commonest
  colour on 3.7% to 21.0% of the screen, and 240,414 to 404,446 distinct
  colours.
  `no-fatal`: no `reims-vgpu: fatal` line in QEMU's log or the serial log and
  no `(rt-device-lost)`, the host GPU's loss, in a QEMU's log that has lines of
  the library's. A reading in the guest that printed nothing fails its check as
  unread (a desktop poll that never answered is no desktop), and under TCG
  each command in the guest, each SSH login the boot waits on, and the wait
  for the desktop have 5 times their HVF limits.

**Measured** on the M3 Max under HVF on 2026-11-08, with our QEMU at
`bc378624` built as above on the library of `61b1aac9e`, Ambrosia 0.1.0's
released image (`ea2987b`) and APFS clones of the 26.6.2 (25G83) guest
`macos-26`:
- With the module's bundle alone (`make bundle`, no `Kernel` > `Add`), six
  checks passed: `firmware`, `console` (`reims-graphics at 00:05.0:
  1920x1080, framebuffer 0x80400000`), `ssh` at 13.5 s, `sip`, `boot-args`
  and `no-fatal`. Three failed, as they must with no kexts: `kexts` (none of
  the three loaded), `windowserver-metal` (WindowServer up with no Dock or
  Finder after 60 s, `bench -l` listing no Metal device, no IOSurface shown)
  and `metal-app` (not run, with no Metal device). The screendump showed
  Ambrosia's log on the early console and the kernel's progress bar. The
  run took 76 s, 60 s of it the wait for a desktop.
- With a bundle by hand holding `Kernel` > `Add` entries for the x86-64
  builds of the three kexts (which `config-bundle` refuses), Ambrosia read
  the three, then logged `boot failed: KextsNotPlaced` after reading the
  disks, on the console too; `firmware` failed with that line, the guest's
  checks failed as not run, and the run took 1.2 s.
- With a login over SSH for each guest command, one boot's last login was
  refused ("Permission denied") after about 20 had succeeded; the guest's
  commands now share the first login's connection and retry a failed login.

Graft's arm64e build and the arm64e builds of `ReimsGraphics.kext` and
`RgfxGate.kext`, with the Metal bundle inside RgfxGate for arm64e and arm64,
are `guest/prebuilt-arm64e` (`make -C guest prebuilt-arm64e`):
`GRAFT=guest/prebuilt-arm64e/Graft-arm64e.kext`,
`REIMS_GRAPHICS=guest/prebuilt-arm64e/ReimsGraphics.kext` and
`RGFXGATE=guest/prebuilt-arm64e/RgfxGate.kext`.

**A pass** (measured 2026-11-09 on the M3 Max under HVF, development
`58a5bf9df`, Ambrosia `3d094f9`, jobs `m3-max-12987` and `12993`): every
check passes on 14.6.1, 15.6.1, 26.6.2 and 27.0.1. Graft binds the arm64e
ReimsGraphics, its display and accelerator together; the display is an
IOMobileFramebuffer ([graphics-kext/design.md](graphics-kext/design.md),
"Decided", item 13).

**27.2.1** (measured 2026-11-11 on the M3 Max under HVF, Ambrosia development
`8a05c40`, development `87e04846c`'s QEMU): every check passes with the arm64e
set that knows 27.2.1's IOMobileFramebufferLegacy (job `m3-max-14598`). The
host's display switched to an IOSurface the guest presented 879 times, and
`metal-app` presented 601 frames, none dropped. With the set before it (job
`m3-max-14599`), the kext begins no swap: `windowserver-metal` finds no
desktop in 60 s and the host's log no IOSurface the guest presented. 27.0.1
passes on Ambrosia 0.1.1 with the same set (job `m3-max-14590`).

**Beside a build** (measured 2026-11-11 on the M3 Max under HVF, 27.0.1
(26A434), each probe's 10 s beside N spinning processes started 2 s before
it, jobs `m3-max-14119`, `14149` and `14347`): at the default QoS, before
`5658f96c`, `metal-app` held 59.8 to 60.0 frames a second beside 16
processes, one per core, and fell to 22.5 and 24.4 beside 64 (CVDisplayLink
at 29.9 and 36.2 Hz) and to 13.4 beside 128 (21.4 Hz), with few drops. A
loop in the guest sleeping 5 ms at a time woke up to 1.9 s late, while a host
thread sleeping to a 60 Hz grid, as the device's refresh thread does, ran
every tick, at most 12.7 ms late: the guest's vCPUs, CPU-bound threads at the
default QoS, got a share like each spinning process. With `5658f96c`'s
user-initiated vCPUs beside 64 the probe ran at 59.9 frames a second with
CVDisplayLink at 60.0 Hz, gaps of at most 33 ms and the guest's sleeps at
most 9.4 ms late; its commit-to-`presentedTime` latency was 48.7 ms at the
median, against 32.5 ms on an idle host, a frame later, as the host's own
threads stay at the default QoS. A gate's 27.0.1 probe ran at 39.1 frames a
second (CVDisplayLink 45.4 Hz) beside a full-core `cargo xtask dist` on the
same Mac for this reason.

**Beside a build on Linux** (measured 2026-11-11 on a
Ryzen 7 8745H with 16 threads on CachyOS, x86-64 macOS 26.7.2 (25G332) on
KVM with 8 vCPUs and the Radeon 780M, `present_probe` full screen for 10 s
beside N `yes` processes at nice 0, jobs `m3-max-14318`, `14617` and
`14702`): ananicy-cpp runs `qemu-system-x86_64` at nice 9 (its `Heavy_CPU`
type), and within one cgroup nice alone divides the CPU, so each of QEMU's
threads weighs 137 against a spinning process's 1024. With QEMU and the
processes in one cgroup, as a VM reims-ctl left in the cgroup of the
terminal that started it shares that terminal's build, the guest ran the
probe at 60.0 frames a second alone, and beside 16 processes it did not
finish the probe's 10 s within 2 minutes; beside 64 it did not answer a new
SSH login. With the 64 processes in a systemd user scope of their own and
QEMU where it was, it ran at 29.0 and 50.2 frames a second in two boots.
reims-ctl now starts QEMU in a systemd user scope of its own,
`reims-ctl-NAME.scope` (`runtime::launch`); with the processes in the
starting cgroup, the guest ran the probe at 39.7 frames a second beside 16
(CVDisplayLink at 51.1 Hz, gaps of at most 399 ms, the guest's 5 ms sleeps
at most 245 ms late) and at 32.2 beside 64 (53.1 Hz, 293 ms, 169 ms): its
cgroup and the build's weigh the same, and the guest's frame rate follows
its vCPUs' share. A host thread sleeping to a 60 Hz grid, as the device's
refresh thread does, kept every tick in every run, at most 5.9 ms late.

**Beside a terminal's build on Linux** (measured 2026-11-13 on
the same Ryzen 7 8745H, x86-64 macOS 26.7.2 on KVM with the Radeon 780M, the boot
harness's walk of the desktop and Safari's pages, jobs `m3-max-27804` and
`m3-max-27882`): with a cold build of this repository running beside the VM,
QEMU in its job's cgroup and the build in a systemd user scope of its own,
each at CPU weight 100 as `reims-ctl-NAME.scope` and a terminal's scope are,
the guest's pages stop for up to 2.6 s. ananicy-cpp gives every `bash` nice
-4 (its `Doc-View` type), so a build typed into a bash terminal runs its
compilers at nice -4, against QEMU's nice 9. Beside a cold `cargo xtask
dist` started that way, with 8 vCPUs, Safari scrolled at 38.3 frames a
second with a largest frame gap of 1097 ms, its autoscroll ran at 23.9 with
2582 ms and a WebGL scene at 41.4 with 116 ms, against 60 frames a second
and gaps of at most 37 ms on an idle host. QEMU got 1.7 to 1.9 cores against
the build's 9 to 15. In each host present gap of 100 ms or more, the vCPUs
spent 51 to 87% of their runnable time waiting on a run queue, while the
device's threads were idle, QEMU's memory pressure stayed at most 63 ms a
gap and the vCPUs took no major fault. The gaps are 2.4 to 28 times what
that lost share accounts for (the idle host's gap divided by 1 - L, L the
vCPUs' share on a run queue); the guest's own waits across its vCPUs would
multiply it, which no counter shows (inferred: KVM's pause-loop yields
stayed at 0, at kvm_amd's stock `pause_filter_count` 3000 and
`pause_filter_thresh` 128, so it is no spin-wait). A cold `cargo build` of
the workspace at nice 0 stopped the pages for at most 167 ms. With 4 vCPUs
beside the nice -4 build, the scroll's largest gap fell to 365 ms at 44.8
frames a second, still 5.3 times its bound, and on the idle host 8 guest
workers each piping 3000 MiB through `md5` took 9.67 s a round, against 5.34
s with 8 vCPUs: reims-ctl's default on a host of one core kind stays at
half the host's threads, at most 8 ("x86-64 macOS guests: the default vCPU
count"). Nothing of ours moves the stall: the device's threads wait on
nothing in it; KVM's pause filter is a module parameter, which QEMU does not
set; KVM polls a halted vCPU only while no other task wants its CPU, as the
build's tasks do, and QEMU leaves a VM's polling to the host ("Linux hosts:
KVM halt polling"); QEMU's `-overcommit cpu-pm=on` keeps idle vCPUs on the
host's CPUs; KVM's paravirtual spinlocks and TLB flushes need a guest
kernel that uses them, and macOS's does not. A CPU weight asked for QEMU's
scope weighs the VM as one peer of the user's other units instead of thread
by thread by nice, which reims-ctl's scope now asks (below).

**The scope's CPU weight beside a build** (measured 2026-12-14 on the same
Ryzen 7 8745H, with root on iSCSI over a shared 1 GbE link, x86-64 macOS
26.7.2 on KVM with 8 vCPUs and the Radeon 780M, the boot harness's walk of
the desktop and Safari's pages, jobs `m3-max-101106` and `m3-max-101175`):
QEMU ran at nice 13 and a cold `cargo xtask dist` at nice 0, each in a
systemd user scope of its own in one slice: the kernel weighs nice 0 against
13 as it weighs the nice -4 that ananicy-cpp gives bash's compilers against
the nice 9 it gives QEMU (1024:56 and 2501:137). With no weight asked, the
slice had no CPU controller on (`memory pids` in its
`cgroup.subtree_control`), so nice alone divided the CPU, and Safari
scrolled at 7.2 and 3.4 frames a second with frame gaps of 15.6 to 20.8 s,
against 60.1 and at most 24 ms with no build. Once QEMU's scope asked a
weight, systemd turned the controller on in the slice (`cpu memory pids`)
and the scope's `cpu.weight` read that weight: at 100, the build's own, the
scroll ran at 49.9 and 47.5 with gaps of 633 and 697 ms; at 300 at 57.4
twice with 184 and 419 ms, while QEMU waited on the disk at most 3% of the
time; at 1000 at 60.0 and 59.2 with 64 and 70 ms, and once at 46.0 with 2.4
s while QEMU waited on the disk 31% of the time. Safari's autoscroll stopped
for at most 192 ms at 100, 103 ms at 300 and 377 ms at 1000. Where QEMU
waited on the disk 34 to 59% of the time, as in a WebGL scene's load at 300
and at 1000, the host's presents stopped for up to 17.6 s. The build took
136.8 to 138.0 s alone, 163.9 and 165.9 s beside the VM with no weight
asked, 166.1 and 166.7 s at 100, 163.8 and 176.8 s at 300, and 170.6 to
208.1 s at 1000. reims-ctl's scope asks 100 (`runtime::SCOPE_CPU_WEIGHT`),
the weight of the user's other units, as the higher weights cost the user's
build; the start logs the cgroup's `cpu.weight` in the VM's `logs/qemu.log`,
or a warning where it has none, as where the user's systemd manager has no
CPU controller to give it.

**The wake slice** (Linux hosts): the threads on the guest's wake path ask
the kernel for the shortest CPU slice it grants a fair task, 100 us, so a
wake preempts a running task of a longer slice at once, the build's
compilers among them, while each thread's share of the CPU stays what its
weight gives it. In QEMU these are the KVM vCPU threads
(`kvm_vcpu_thread_fn`) and the main loop (`qemu_main_loop`, which asks once
the machine is made), and TCG's vCPU threads keep the kernel's. In the
library they are the device's control, ring 0, queue and refresh threads
and the threads that run a command buffer's scheduled and completed
handlers; its other threads, the UI thread among them, keep the kernel's
slice. Each ask sets `SCHED_FLAG_RESET_ON_FORK`, so every thread an asking
thread starts begins at the kernel's slice: QEMU's own and a library's or
a driver's alike, which no code of ours sees start; a thread that wants the
wake slice asks for it itself
(`crates/reims-vgpu-vulkan/src/os/linux/hints.rs`, "The wake slice", with
the kernel's rules and their measurements). `logs/qemu.log` says, once for
each class of the library's threads, the slice it asked and the slice it
runs with, or that the kernel refused the request. QEMU's threads log only
a refusal there, once for each class, and trace each thread's ask (the
trace event `qemu_thread_wake_slice`: the slice asked, the slice read back
and the error). After a refusal the thread runs as it would have.

**A TCG run** (`-t`) runs on a Linux member. What it needs:
- **A node** with the arm64 guests: `homelab-um870-1` holds reflink copies of
  all five in `~/.cache/rvg-vms` (`macos-13-arm64` to `macos-27-0-arm64`,
  each with its `vm.toml`). The script's log directory (`-o`) must be on that
  filesystem, so that its clones are reflinks. Another member needs copies of
  the guests first.
- **A GPU** for the device: the library runs the guest's Metal calls on the
  host's GPU over Vulkan, so the potluck job holds one, `--gpu 780m` on
  `homelab-um870-1` (its Radeon 780M, on RADV). The script runs the device
  on the GPU `MESA_VK_DEVICE_SELECT` names, else on the one GPU the job
  holds (`POTLUCK_GPUS`), which it then names there; it stops where neither
  names one GPU, since on a host with several GPUs the library takes its
  own pick ([lessons.md](lessons.md)). On a node that also had an RTX
  3090, a run with no lease (job `m3-max-17037`) put the device on it, and
  so did three `--exclusive` runs that took the first GPU of their lease,
  which lists every GPU of the node, the 3090 first (`m3-max-17679`, `17862`,
  `17863`). An `--exclusive` run names its card: `--env
  MESA_VK_DEVICE_SELECT=1002:1900!` for the 780M.
- **The whole machine**, for a run that gates a change: `--exclusive
  --hold-line`, as for any boot whose timings decide its verdict ("Booting a
  guest to check a change", above). Under TCG the emulated guest gets
  through its work at the pace of the CPU its vCPUs get. Beside a build that
  used 34 minutes of CPU in 4 min 18 s (job `m3-max-17260`), 14.6.1's probe
  showed no frame in its 10 s, before `metal-app` waited for its window (job
  `m3-max-17111`). The probe's line gives the host's pressure over its run,
  so a run beside other work shows it.
- **The device's library and our QEMU, built on the node**, in one potluck
  workspace that the boots then reuse (`--workspace`): `cargo xtask dist`
  (the library on Vulkan, `target/dist-vulkan`), then our QEMU at
  `vendor/qemu`'s commit, `bc378624`, configured as above against that dist
  tree but without `--enable-hvf`, for TCG: `--target-list=aarch64-softmmu
  --enable-reims-vgpu --enable-gnutls --disable-docs --disable-bsd-user
  --disable-linux-user --disable-tools`, then `make qemu-system-aarch64`.
  The dispatch leaves out `vendor/qemu/roms/*` and
  `vendor/qemu/tests/lcitool/libvirt-ci` (`--without-submodule`). On
  a Ryzen 7 8745H the job took 9 min and peaked at 12.0 GiB (`--ram 16`).
- **Copies from the Mac**: Ambrosia's `target/ambrosia.bin` and
  `build/guest-tools`. The node has clang, lld, cpio and python3, so it can
  build the bundle itself.
- **On the node's PATH**: `sshpass`, `python3`, `perl` and GNU `timeout`;
  `homelab-um870-1` has all four.
- **RAM**: `--ram 18`. A boot with the device peaked at 11.8 GiB by `potluck
  why`, page cache included, and at 9.4 GiB of anonymous and shared memory,
  QEMU's own high-water mark 9.5 GiB.
- **Time**: the script's limits are 450 s to SSH and 300 s more for the
  desktop; a boot with the module's bundle alone took 5 min 20 s. The SSH
  login of macOS 26 on a Radeon 780M comes at one of two times:
  122-132 s (m3-max-32336, 32792) or 301-315 s (32613, 33045, and 33301,
  which failed at the old 300 s limit with the desktop presenting), so the
  limit sits well past the slow one.

**Measured** on a Ryzen 7 8745H under TCG on 2026-11-08, with our QEMU at
`bc378624` built there as above on the library of the same tree, Ambrosia
0.1.0's released image (`ea2987b`), the module's bundle alone (`make
bundle`), and reflink clones of the guests in `~/.cache/rvg-vms`. Each boot
gave the six checks HVF gives and failed the three that need kexts, as it
must: `kexts` (none of the three loaded), `windowserver-metal` (WindowServer
up with no Dock or Finder after 180 s, `bench -l` listing no Metal device, no
IOSurface shown) and `metal-app` (not run, with no Metal device):
- 26.6.2 (25G83), the guest's RAM plain: `ssh` at 112.1 s. WindowServer
  restarted every 20 to 30 s while the script waited for a desktop, 7 pids
  in 180 s.
- 27.0.1 (26A434), the guest's RAM plain: `ssh` at 101.2 s; WindowServer
  kept its pid.
- 27.0.1, the guest's RAM a shared memfd (the script as it is): `ssh` at
  114.7 s; WindowServer restarted once. Ambrosia found RAM at 4 GiB as
  before (`RAM 0x100000000-0x300000000`), QEMU mapped the guest's RAM from
  its `memory-backend-memfd`, and QEMU still warned that IOSurfaces are
  copied (above). `info mtree -f` listed the address space's RAM as
  `firmware`, `VMApple Config`, the device's region and `ram`.

In each, Ambrosia logged `reims-graphics at 00:05.0: 1920x1080, framebuffer
0x80400000` and started its console there; the screendump showed its log
and the kernel's progress bar. QEMU logged no `reims-vgpu: fatal` line.
Each job peaked at 11.5 to 11.8 GiB by `potluck why`, page cache included,
and at 9.4 to 9.5 GiB of anonymous and shared memory; QEMU's own high-water
mark was 9.5 to 9.6 GiB. Each boot took about 5 min 20 s.
