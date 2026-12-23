# reims-vgpu

[![License: GPL-2.0-or-later OR LGPL-3.0-or-later](https://img.shields.io/badge/License-GPL--2.0--or--later%20OR%20LGPL--3.0--or--later-blue.svg)](LICENSE) [![Discord](https://img.shields.io/badge/Discord-Join%20the%20community-5865F2?logo=discord&logoColor=white)](https://discord.gg/D2AM9mrDgs)

> **Beta.** reims-vgpu has largely stabilized. We're now working through differences between
> platforms and GPU drivers, so how well it runs can still depend on your host and its GPU.
> [docs/known-issues.md](docs/known-issues.md) lists what we know is wrong right now.

reims-vgpu is a virtual GPU for macOS VMs. It gives macOS running in QEMU accelerated graphics, on
your GPU's Vulkan driver, on x86-64 and arm64 hosts alike:

- **x86-64 hosts**, Linux and Windows, run x86-64 macOS, and arm64 macOS with the CPU emulated.
- **arm64 hosts**, Apple silicon Macs (under HVF) and arm64 Linux (under KVM), run arm64 macOS.

The guest drives it with macOS drivers of our own, which `reims-ctl` adds to the VM for you (an
x86-64 VM's OpenCore image carries them, and Ambrosia, our arm64 firmware, adds them as an arm64
VM starts), so there's nothing to install in the guest yourself.

Alongside the GPU, we ship a QEMU build that uses it, and `reims-ctl`, a small tool that creates
and runs macOS VMs for you.

![reims-vgpu running an x86_64 macOS 26 Tahoe guest desktop on a Linux host](assets/readme/reims-vgpu-macos-x86-desktop.png)

*x86_64 macOS 26 Tahoe guest on a Linux host.*

![reims-vgpu running an x86_64 macOS 27 guest desktop, with About This Mac open, on a Windows host](assets/readme/reims-vgpu-macos-27-x86-desktop-about-this-mac.png)

*x86_64 macOS 27 guest on a Windows host with a Radeon 780M, from a contributor's run.*

![reims-vgpu running an arm64 macOS 26 Tahoe guest desktop on an Apple Silicon host](assets/readme/reims-vgpu-macos-arm64-desktop.png)

*arm64 macOS 26 Tahoe guest on an Apple Silicon host.*

## Getting started

We don't ship disk images: macOS comes straight from Apple. `reims-ctl` downloads the installer
from Apple and sets the VM up for you, or uses a disk that already has macOS on it.

x86-64 macOS needs an x86-64 Linux host or an x86-64 Windows PC. Our drivers load on macOS 26.4
and later for now; we've tested macOS 26 on an RTX 5080 laptop GPU and a Radeon 780M on Linux, and
on an Intel UHD 630 on Windows 11. A contributor has also booted x86-64 macOS 27 to its desktop on a
Windows host with a Radeon 780M; we haven't run it ourselves yet.

On Linux, a VM on our virtual GPU needs Linux 7.2 or later. Before 7.2, the kernel hands an AMD
GPU the wrong pages of the guest's memory, which can overwrite it. `reims-ctl` won't start one on
an older kernel, and `reims-ctl doctor` shows the kernel it found.

If your host's CPU gives VMs no AES instructions (AES-NI turned off in its firmware settings, or a
host that is itself a VM), macOS does its encryption in software and uses more CPU; `reims-ctl`
tells you at each start.

arm64 macOS 14 to 27 runs on QEMU too, with Ambrosia, our own arm64 firmware, and the same virtual
GPU. On an Apple silicon Mac it runs under HVF, macOS's hypervisor, and on arm64 Linux under KVM. An
x86-64 Linux host runs arm64 VMs as well, with QEMU emulating the CPU (TCG), which is much slower;
we've checked macOS 14, 15 and 26 that way. An x86-64 Windows PC runs them emulated the same way,
also much slower. On Windows we have only a contributor's report so far: macOS 27.2.1 restored and
booted to its desktop on Windows 11, on a laptop with a 12th-generation Intel Core i7 and an RTX
3060 Laptop GPU; we haven't run one there ourselves yet. `reims-ctl` makes an arm64 VM by restoring
macOS from an IPSW, Apple's restore image, onto a new disk, and boots it with Ambrosia, which adds
our drivers to the guest as it starts. [docs/qemu.md](docs/qemu.md), "arm64 guests", has the
details.

### Install reims-ctl

On Linux or an Apple silicon Mac, clone the repository (without `--recursive`: QEMU's own
submodules are not needed) and run:

```sh
scripts/install-ctl.sh
```

It installs what the build needs (apt on Ubuntu and Debian, dnf on Fedora, pacman on Arch and
CachyOS, Homebrew on a Mac; Rust through rustup.rs), and on Linux `vulkan-tools` too, whose `vulkaninfo` goes into
`reims-ctl report`'s zip. It fetches `vendor/qemu`, builds the library on Vulkan (on a Mac,
on Mesa's KosmicKrisp, from Homebrew's `mesa`) and QEMU on it, installs QEMU into `~/.local/share/reims-ctl/qemu`, and
`reims-ctl` into `~/.cargo/bin`. Where x86-64 VMs run, it installs
[reims-util](https://github.com/steelbrain/reims-util) beside it; where arm64 VMs run, it downloads
[Ambrosia](https://github.com/steelbrain/ambrosia)'s
release, which `reims-ctl` checks against the hash it pins. `vendor/qemu` is
fetched from its public repository (`steelbrain/qemu-reims-vgpu`), at the commit this checkout
pins, and Cargo fetches metal2vulkan from its public repository, at the commit the workspace's
`Cargo.toml` names. On Linux it also writes `~/.local/share/applications/reims-vgpu.desktop`, a
hidden app entry for the VMs' windows, so GNOME can remember your answer when it asks whether a
window may take its shortcuts; it leaves alone a file there it didn't write.
`reims-ctl doctor` checks the host and the install.

On Windows, open PowerShell and run:

```powershell
irm https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/install.ps1 | iex
```

It installs MSYS2 and Git for Windows with winget if you don't have them, turns on the Windows
Hypervisor Platform that VMs run on (Windows asks for an administrator for that step alone, and you
restart once before your first VM), clones the repository into your user folder (or into
`C:\reims-vgpu` if your user folder's path has a space, since QEMU's build can't take one), and runs
`scripts/install-ctl.sh` in MSYS2's CLANG64 shell. That builds the library and QEMU with MSYS2's
clang, with the Rust toolchain that goes with it: it installs Rust if you don't have it, and adds
that toolchain beside yours if your Rust is set up for Visual Studio, so you don't need Visual
Studio. It installs `reims-ctl` into `%USERPROFILE%\.cargo\bin`. On an Intel Core i7-8700B a
first install took about 20 minutes, and running it again about a minute, measured before the
install also built QEMU for arm64 VMs. From a clone,
`powershell -ExecutionPolicy Bypass -File scripts\install.ps1` does the same. Windows support is
newer than Linux's. On an NVIDIA GPU, the guest's H.264 and HEVC video decodes and encodes on the GPU
there, through your NVIDIA driver; encoding needs driver 570 or later. Only contributors have tested
that so far: our own Windows host has an Intel GPU. On an Intel or AMD GPU, that video decodes on the
GPU through Mesa's VA-API driver for Direct3D 12, which the install adds from MSYS2, and the guest
encodes video in software.

Prebuilt archives are on the [releases page](https://github.com/steelbrain/reims-vgpu/releases),
one for each platform, but building from source with `scripts/install-ctl.sh` is still the supported
way to install. An archive needs no installing: unpack it into a folder of yours, keep that folder
whole, and run `bin/reims-ctl` in it. Its `THIRD-PARTY.txt` lists what it needs from your system.

The releases also have an installer ISO for Reims OS, our Arch-based Linux system with
`reims-ctl` on it.

### Update

```sh
reims-ctl update
```

What that does depends on how you installed `reims-ctl`:

- **From source**, it pulls the checkout, builds and installs again.
- **From a prebuilt archive**, it downloads the newest weekly release, checks it against the
  release's checksums and puts it in the same folder. It never builds. If it's stopped partway,
  you still have the version you had, and running it again carries on.
- **On Reims OS**, it updates the whole system, `reims-ctl` with it, like `sudo pacman -Syu`.

`reims-ctl upgrade` is the same command. A running VM keeps the QEMU it started with.

To get changes sooner, run `reims-ctl update --channel nightly`: prebuilt archives and Reims OS then
follow the nightly releases, one for each day that has changes. A source install has the development
branch for that: `reims-ctl update --channel development`. `--channel stable` goes back. If your
nightly is newer than the newest weekly, it stays until a newer weekly is out.

If `reims-ctl update` in an archive says there's no install record, that archive is from before it
could update itself. Replace it by hand once: download a newer archive and use its folder instead of
the old one. Your VMs aren't in it, so they stay as they are.

If `reims-ctl update` on Reims OS only tells you to run `sudo pacman -Syu`, that system is from before
the releases carried its packages. Run this command in a terminal, once. It updates the system
together with the newest nightly release, and from then on the system follows the weekly releases:

```sh
bash -c '
r=https://github.com/steelbrain/reims-vgpu/releases c=$(mktemp)
n=$(curl -fsL $r.atom | grep -om1 "nightly-[0-9a-f.-]*")
(cat /etc/pacman.conf; printf "\n[reimsos]\nSigLevel = Never\nServer = $r/download/$n\n") > $c
sudo pacman -Syu --config $c'
```

If pacman says `failed retrieving file 'reimsos.db'` with error 404 and stops, the newest nightly has
no Reims OS packages, or there is no nightly now. Nothing was installed or changed; run the command
again after the next nightly.

Reims OS's packages come from this project's GitHub releases over HTTPS, and they are not signed.
`SigLevel = Never` tells pacman so, for these packages alone. pacman still checks each one against
the checksum the release lists, which finds a damaged download, but not a release that someone else
replaced on GitHub. The other packages are checked by their signatures as before.

To uninstall, see [docs/uninstall.md](docs/uninstall.md); your VMs are in one of the folders it lists.

### Set up a VM

1. **Host prep.** You need KVM (`/dev/kvm`) and a Vulkan driver; `reims-ctl gpus` lists the GPUs a
   VM can be given. The guest's memory reaches the GPU through `/dev/udmabuf`, whatever your GPU,
   so you need to be able to open it: without it the guest can crash at higher resolutions, at 4K
   even at its desktop. That means being in the group that owns it (usually `kvm`, the same group
   as `/dev/kvm`); a desktop session may let you open it anyway, but a VM started over ssh needs
   the group. `scripts/install-ctl.sh` offers to add you, and `reims-ctl` warns when you can't.

   On an NVIDIA GPU, raising `vm.max_map_count` makes things faster: past a point the GPU gets
   copies of the guest's memory instead of the memory itself. `reims-ctl doctor` and the
   installer tell you the value that avoids the copies, if yours is lower. It's optional: the
   guest works at your distribution's default.

   On Windows there's nothing to prepare once the installer has turned on the Windows Hypervisor
   Platform and you've restarted, and on a Mac there's nothing to prepare at all.

2. **Create a VM.** Run `reims-ctl`, press `n`, pick a macOS version and press Ctrl-S. It downloads
   the installer from Apple and makes the VM's OpenCore image and disk; then press `s` to start it.
   Or from a shell:

   ```sh
   # About 1 GB; installs the newest Tahoe
   reims-ctl create mac --macos tahoe --start
   # One exact release, 13 to 20 GB; with no network, its installer downloads no update
   reims-ctl create mac --macos 26.6.2 --offline --network false --start
   ```

   The VM boots into macOS Recovery, which first asks which language to use, as a Mac does
   (`--prev-lang en-US:0` at create picks one for it). Open Disk Utility, erase the VM's disk
   (the largest QEMU HARDDISK Media, about 137 GB on a new VM; the others are the installer and
   OpenCore's) as APFS, and pick Reinstall macOS; with the offline installer, run
   `sh /Volumes/Installer/install-macos.sh` in Terminal instead. Once macOS is installed,
   `reims-ctl eject mac` takes the installer out at the VM's next start, so there's no need to stop
   the VM first, and `reims-ctl set mac --network` turns the network of one made without it on
   again. Downloads are kept for your next VM, in `~/.local/share/reims-ctl/installers`
   (delete them there to get the space back, once your VMs' installers are ejected), and an
   interrupted one picks up where it stopped.

   Already have macOS on a disk? `--disk` uses it, copied or in place. The copy is instant where the
   disk and the VM's folder are on one file system that makes reflinks, such as btrfs or XFS;
   otherwise reims-ctl copies it in full, and says so, with its size, before it starts. Where the
   OpenCore image it booted with sits beside it as `opencore.qcow2`, as in a VM's folder, the VM's
   new image presents that same Mac; `--opencore` copies an image of yours instead, with OVMF beside
   it, which keeps its Mac too. With neither, or when you copy the disk of one of your reims-ctl
   VMs, which can then run beside it, the VM is a new Mac to that macOS, so it opens Setup Assistant
   once at its first boot; finish it in the window, since it won't shut down until you do.
   `--installer` takes an installer of your own.

   An arm64 VM comes from an IPSW instead. On a Mac or arm64 Linux that's what `create` makes; on
   x86-64 Linux and Windows, `--ipsw` asks for one:

   ```sh
   reims-ctl create mac --ipsw latest --start   # downloads the current macOS's IPSW, about 25 GB
   reims-ctl create mac --ipsw 15.6.1           # an earlier macOS, about 17 GB
   reims-ctl create mac --ipsw ~/Downloads/UniversalMac_14.5_23F79_Restore.ipsw
   ```

   Earlier versions download by number: `--ipsw 15.6.1`, or `--ipsw 15` for the newest macOS 15
   on offer. They are 14.6.1, 15.6.1, 26.6.2, 27.2.1 and 27.3.1, and the interface lists them too.
   For any other, give an IPSW you have. Apple decides which versions can still be installed, so
   reims-ctl asks it before a download, and tells you if one no longer can. The download is kept
   for your next VM.

   The VM's first start makes macOS's Data volume (about two minutes on an Apple silicon Mac, far
   longer on an x86-64 host), then restarts the VM on its own to finish it. Keep
   `reims-ctl start` (or the interface) open until then; if it's closed first, `reims-ctl start`
   finishes the VM the next time.

### Day to day

`reims-ctl` with no command opens its interactive interface: create a VM, start it (each of its
displays opens in a window), stop it (the guest shuts down, or is powered off after a timeout),
edit its CPUs, memory, displays (up to four), resolution, borderless windows, GPU, audio and
logs, change its installer, print the exact QEMU command it runs, and zip its logs with the
host's details into Downloads for a bug report. A VM asking for more vCPUs than the host has gets
the host's count.

```sh
reims-ctl list                  # the VMs and whether they run
reims-ctl suspend mac           # save it to disk with its open apps and end it; start brings it back
reims-ctl resume mac            # free space first: a VM pauses when this host's disk fills up
reims-ctl set mac --memory 12G --resolution 1920x1080   # applies at the next start
reims-ctl command mac           # a shell script that starts it as start does, with the QEMU command it runs
reims-ctl report mac            # logs, settings, the host's details and its vulkaninfo, zipped, for a bug report
reims-ctl update                # see "Update" above
```

`reims-ctl help` lists every command; every option takes `--name value` or `--name=value`.

`reims-ctl suspend` writes a running x86-64 VM's memory to its directory, readable by you alone, and
ends it. The next `reims-ctl start` brings it back as it was, its open apps and unsaved documents
with it. It works on Linux with an AMD or Intel GPU; in the interface, `z` suspends the selected VM.
Where it can't save a VM it says why and what to do, and the VM runs on;
[known issues](docs/known-issues.md#some-vms-cant-be-suspended) lists the cases. Until the save is
done, closing the window doesn't turn the VM off and `reims-ctl stop` waits; only `stop --force`
gives the save up. The saved state comes back only on the same graphics and driver, so start the VM
again before you update this computer's graphics driver. If it's too late for that, `reims-ctl start
mac --discard-suspended` boots the VM fresh, and what was unsaved in its open apps is lost. An
update of reims-vgpu alone doesn't matter: the VM keeps the version it was suspended with until its
next boot. On Reims OS, `reims-ctl update` updates the graphics driver too, so it names the suspended
VMs and asks before it goes on.

### Give a VM your Wi-Fi and Bluetooth

On a Linux host, an Intel Mac VM can use your computer's own Wi-Fi and Bluetooth, and your computer
goes on using both:

```sh
reims-ctl set mac --wireless      # or create mac --wireless; it applies at the next start
```

Wi-Fi works in macOS 26.6.1, 26.7.2 and 26.7.5. In any other macOS the VM shows no Wi-Fi, and stays
online over its wired network. That's also so after you update macOS to a release this reims-vgpu
doesn't know yet, until you update reims-vgpu.

macOS then has a Wi-Fi card, which finds and joins networks with your computer's radio, through
NetworkManager. There's one connection for both, so what you do in the VM can change your computer's:

- If your computer is on a Wi-Fi network, the VM shows that one.
- If you join another network in the VM, your computer moves to it too. It saves the network, and may
  join it by itself later.
- If you disconnect in the VM from a network you joined there, your computer disconnects too. A
  network your computer joined stays: only the VM leaves it.
- If you turn Wi-Fi off in the VM, your computer stays connected.

While the VM is on a Wi-Fi network, its wired network shows as unplugged, and it comes back about
5 seconds after the VM leaves Wi-Fi. Its SSH port and forwards work on either. Start the VM from your
computer's own desktop: over SSH, the system doesn't let it change networks. If NetworkManager isn't
running when the VM starts, the VM has no Wi-Fi until you start it again.

The first start after you turn wireless on makes the VM a new OpenCore image, which adds the Wi-Fi
driver, and keeps the one it had beside it. If you gave the VM an OpenCore image of your own, what
you changed in it isn't carried over. A VM on VMware SVGA graphics can't have wireless.

Bluetooth needs a small system service, which `reims-ctl` offers to install when you turn wireless
on. It says first what it installs, and asks for your password once. Your computer keeps its
Bluetooth devices, but they drop for a few seconds when a VM starts to share them, and again when the
service ends, 5 minutes after the last VM stopped.

The VM can connect to Bluetooth devices you paired with your computer, such as headphones or a phone,
without asking you again. Such a device may then reconnect to the VM while the VM runs, and not to
your computer. So turn wireless on only for VMs you trust.

The one Bluetooth device we've used in a VM so far is a simulated mouse, not a real one. The
[known issues](docs/known-issues.md#your-wi-fi-and-bluetooth-in-a-vm-have-limits) list what else to
expect.

```sh
reims-ctl bluetooth-sharing           # whether the service is installed
reims-ctl bluetooth-sharing install   # install it, renew it after an update, or start it again
reims-ctl bluetooth-sharing remove    # take it out again
```

If your computer has only one of the two, the VM gets that one, and `reims-ctl show mac` says why it
has no other. `reims-ctl set mac --wireless false` turns it off.

### The window takes your keyboard shortcuts

Each of the guest's displays opens in a window the library owns (`crates/reims-vgpu-window`).
While the window has the keyboard, your shortcuts go to the guest instead of the host. On Linux
the window grabs the whole keyboard (SDL3's window, on Wayland or X11), so the compositor's
shortcuts, Super and Alt+Tab among them, reach the guest; on Windows the Windows key, Alt+Tab and
Alt+F4 do too. Keys reach the guest by position, so the guest's own layout applies, and the Super
key (the Windows key on Windows) is the guest's ⌘. There's nothing to click first, and the mouse
moves in and out of the window freely, unless a game holds it (below). The window resizes as any
other does, and a click on another window or the taskbar takes you out. **Ctrl+Alt+Super** together
(**Ctrl+Alt+Win** on Windows) gives the host its shortcuts back until you next switch to the
window; the title names those keys while the window holds the keyboard.

On Linux and Windows, **Ctrl+Alt+Enter** takes the window into full screen, without a title bar,
and out of it again, and the guest's resolution follows. It works on a window that opened
borderless too. On a Mac, use the window's green button or ⌃⌘F.

On a Mac, every ⌘ shortcut but ⌃⌘F goes to the guest while its window is in front, ⌘Q among them,
so quit the VM from the menu or by closing its window. Some keys never reach the guest, because
the system keeps them before any app sees them: Ctrl+Alt+Del and Win+L on Windows, and on a Mac
⌘Space, ⌘Tab, Mission Control and the screenshot keys.

When a game hides the guest's cursor to steer by the mouse, the window holds the pointer still
and hands the guest the mouse's motion, while the window has the keyboard and the pointer is over
the picture. The title then names the keys that let the pointer go: Ctrl+Alt+Super, Ctrl+Alt+Win
on Windows, ⌃⌥⌘ on a Mac.

Losing focus, those keys or closing the window sends a key-up for every key still down, so
nothing sticks. Closing a window first asks "Turn off the VM?": Turn Off powers the VM off at
once, as if its power were cut, and Cancel keeps it running.

Fn/Globe does not reach the guest (QEMU's USB keyboard cannot carry it), and there is no HDR output.
[`crates/reims-vgpu-window/features.md`](crates/reims-vgpu-window/features.md) lists everything the
window does: its sizing, HiDPI, pointer, scrolling and cursor, each entry with its guard.

### Environment overrides

Set in QEMU's environment (`reims-ctl set <vm> --env KEY=VALUE`). Every one is optional; the library
reads them once per process, and an unset or unparsable value is the default.

| Variable | Effect |
|---|---|
| `REIMS_VGPU_LOG=info` | the library's log lines to stderr, filtered by a level and `target=level` pairs (`warn,reims_vgpu_graphics=debug`); unset, nowhere. `reims-ctl set <vm> --log-level` sets it |
| `REIMS_VGPU_WINDOW=0` | QEMU stays headless under `-display none` (QEMU reads it, not the library). `reims-ctl start <vm> --headless` starts a VM so for that start alone, and `reims-ctl view <vm>` shows its screen |
| `REIMS_VGPU_WINDOW_BORDERLESS=1` | a borderless window that fills its screen |

Each window opens at its size of QEMU's `reims-graphics-pci` property `resolution=` (1920x1080 by
default), which `reims-ctl`'s resolution setting sets: one size for every display, or one for each
display, comma-separated, so `reims-ctl set mac --resolution 2560x1440,1920x1080` gives a VM's two
displays a size each. The guest follows each window as you resize it. The guest's Displays settings also list a few smaller sizes of the window's shape: pick
one and the window keeps its size, showing the guest's picture scaled up to fill it.
[docs/api.md](docs/api.md) section 2 lists every setting and variable.

A display can also keep a shape instead of a size: `reims-ctl set mac --resolution 16:9` opens
its window at 1920x1080 (smaller if your screen is), and wherever you drag its edges, it ends
exactly 16:9, in whole steps of 32x18 pixels, so the guest's picture fills it edge to edge.
Sizes and shapes mix, one per display: `--resolution 16:9,2560x1440`. In full screen or
maximized, you get the largest 16:9 picture that fits, centred between black bars.

## What's here

- The library: `crates/`. Core holds the behavior, generic over its platform; beside it are the
  Vulkan platform, which runs on metal2vulkan, the reims-graphics device's host side (`crates/reims-vgpu-graphics`), a display's window, host video on VA-API and NVDEC/NVENC,
  the Rust API and the C API ([docs/development.md](docs/development.md#crates)).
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

## Developing

The reims-graphics device (PCI `1234:5247`) and everything on both sides of it are ours. In the
guest, our kexts drive the device, and our Metal bundle turns macOS's Metal calls into the
device's command stream. On the host, QEMU's `reims-graphics-pci` hands that stream to the
library, which runs it on Vulkan through [`metal2vulkan`](https://github.com/steelbrain/metal2vulkan)
and draws the guest's display into a window of its own. On a Mac the library runs on Vulkan too,
on Mesa's KosmicKrisp driver rather than on Metal, and the guest's side is built there. x86-64 VMs
run on Linux and Windows hosts, and arm64 VMs under HVF on Apple silicon Macs, under KVM on arm64
Linux and under TCG on x86-64 Linux and Windows ([docs/qemu.md](docs/qemu.md), "arm64 guests").

The library's C API (`crates/reims-vgpu-c/include/reims_vgpu.h`, specified in
[docs/api.md](docs/api.md)) is its interface to QEMU: `cargo xtask dist` writes the library, the
header and a pkg-config package into `target/dist-vulkan`, which QEMU links.
[AGENTS.md](AGENTS.md) has the rules for changing the code. `scripts/install-ctl.sh` installs what
it needs itself; working on the code needs the following.

### Requirements

- A Linux host for the library and for VMs (on x86-64, x86-64 VMs under KVM and arm64 VMs under
  TCG; on arm64, arm64 VMs under KVM; VMs on our GPU need Linux 7.2 or later), and an Apple silicon Mac for the metallibs and the guest's
  kexts, where arm64 VMs run under HVF. Every Rust binary built on the Mac is arm64
  (`aarch64-apple-darwin`): rustc's arm64e target has no pointer authentication, and its binaries
  crash before `main` (`rust-toolchain.toml`). An x86-64 Windows PC runs x86-64 VMs under WHPX
  and arm64 VMs under TCG, with the library and QEMU built in MSYS2's CLANG64 shell
  (`scripts/install.ps1`).
- The toolchain `rust-toolchain.toml` pins: nightly-2026-11-03 with rustfmt and clippy, for rustc's
  parallel front end (`-Zthreads`, in `.cargo/config.toml`). rustup installs it on first use.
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

### Building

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
drive directly. [docs/development.md](docs/development.md) has the repository's layout, its tests,
the crates, `cargo xtask` and the build profiles and features.

If you have [kache](https://github.com/kunobi-ninja/kache) installed, run
`. scripts/internal/dev-env.sh` before cargo and your builds go through it, so a new worktree reuses
what other worktrees on your machine already compiled. It's optional: without kache, builds are
cargo's own. See "Building through kache" in docs/development.md for the setup.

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

## License

The repository is free software under the GNU General Public License, version 2 or later, or the
GNU Lesser General Public License, version 3 or later, at the recipient's choice:
`GPL-2.0-or-later OR LGPL-3.0-or-later`, the workspace's `license` in `Cargo.toml`.
[LICENSE](LICENSE) says so, and `LICENSES/` holds the texts, the GPL's version 3 among them, since
the LGPL's version 3 adds its permissions to it.

QEMU (`vendor/qemu`) keeps QEMU's licenses. The crates the build takes keep their own:
metal2vulkan's, which the Vulkan platform links, and SDL3's sources, which the window crate builds
and links statically, among them.

## Legal

Metal and macOS are trademarks of Apple Inc. reims-vgpu is an independent project and is not
affiliated with, sponsored by, or endorsed by Apple Inc.
