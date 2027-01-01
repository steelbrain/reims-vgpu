# Installing and updating reims-ctl

What your computer needs, how to install `reims-ctl`, and how to keep it up to date.
[using-reims-ctl.md](using-reims-ctl.md) goes on from there.

## Which macOS runs where

x86-64 macOS needs an x86-64 Linux host or an x86-64 Windows PC. Our drivers load on macOS 11
and later; we've tested macOS 26 on an RTX 5080 laptop GPU and a Radeon 780M on Linux, and on an
Intel UHD 630 on Windows 11, and booted macOS 11 to 15 on Linux. A contributor has also booted x86-64
macOS 27 to its desktop on a Windows host with a Radeon 780M; we haven't run it ourselves yet.

On Linux, a VM on our virtual GPU needs Linux 7.2 or later. Before 7.2, the kernel hands an AMD
GPU the wrong pages of the guest's memory, which can overwrite it. `reims-ctl` won't start one on
an older kernel, and `reims-ctl doctor` shows the kernel it found. If your computer sometimes runs
short of memory and swaps, we advise Linux 7.3.9 or later. Reading the source of older ones, we
found a way to lose what a program writes at that moment; we have not seen it happen.

If your host's CPU gives VMs no AES instructions (AES-NI turned off in its firmware settings, or a
host that is itself a VM), macOS does its encryption in software and uses more CPU; `reims-ctl`
tells you at each start.

arm64 macOS 14 to 27 runs on QEMU too, with Ambrosia, our own arm64 firmware, and the same virtual
GPU. On an Apple silicon Mac it runs under HVF, macOS's hypervisor, and on arm64 Linux under KVM. An
x86-64 Linux host runs arm64 VMs as well. If its QEMU has
[Rootstock](https://github.com/steelbrain/rootstock), which translates arm64 programs for an x86-64
CPU, it runs macOS 14, 15, 26 and 27. We've tried 14.6.1 and 15.6.1 on it on one kind of CPU, an AMD
Zen 4, and on no Intel CPU yet. Of the prebuilt releases, the nightlies from 30 December 2026 and the
weekly ones from 4 January 2027 have Rootstock; for a nightly, end the install command below with
`| sh -s -- --channel nightly`, or run `reims-ctl update --channel nightly` if you have reims-ctl.
Rootstock tests a CPU that nobody has tried yet before it runs on it, and `reims-ctl doctor` gives
its answer for yours. Everything else runs with QEMU emulating the CPU (TCG), which is much slower;
we've checked macOS 14, 15 and 26 that way.

On a Windows PC, Rootstock runs by itself too, as a trial, in the prebuilt releases from the nightly
published on 31 December 2026 on; with an AMD processor, from the nightly published on 1 January 2027
or the weekly release of 4 January 2027 on. We've tried it on one PC, with an Intel processor and Intel
graphics. A contributor has tried it on one with an AMD Ryzen 5 7600 and Windows 11, where macOS 27.3.1
came to its desktop. Reports from other PCs are welcome (`reims-ctl report`). It needs the
[Windows Hypervisor Platform](#install) turned on. Where Rootstock can't run a VM, QEMU emulates the
CPU. Of that way we have a contributor's report: macOS 27.2.1 restored and booted to its desktop on
Windows 11, on a laptop with a 12th-generation Intel Core i7 and an RTX 3060 Laptop GPU.

`reims-ctl` makes an arm64 VM by restoring macOS from an IPSW, Apple's restore image, onto a new
disk, and boots it with Ambrosia, which adds our drivers to the guest as it starts.
[qemu.md](qemu.md), "arm64 guests", has the details.

## Before your first VM

You need KVM (`/dev/kvm`) and a Vulkan driver; `reims-ctl gpus` lists the GPUs a
VM can be given. The guest's memory reaches the GPU through `/dev/udmabuf`, whatever your GPU,
so you need to be able to open it: without it the guest can crash at higher resolutions, at 4K
even at its desktop. That means being in the group that owns it (usually `kvm`, the same group
as `/dev/kvm`); a desktop session may let you open it anyway, but a VM started over ssh needs
the group. `scripts/install-ctl.sh` offers to add you, and `reims-ctl` warns when you can't.

On an NVIDIA GPU, raising `vm.max_map_count` makes things faster: past a point the GPU gets
copies of the guest's memory instead of the memory itself. `reims-ctl doctor` and the
installer tell you the value that avoids the copies, if yours is lower. It's optional: the
guest works at your distribution's default.

On Windows and on a Mac there's nothing to prepare but what the install below lists.

## Install

On Linux or an Apple silicon Mac, run this in a terminal:

```sh
curl -fsSL https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/get.sh | sh
```

On an x86-64 Windows PC, run this in PowerShell:

```powershell
irm https://raw.githubusercontent.com/steelbrain/reims-vgpu/master/scripts/get.ps1 | iex
```

It downloads the newest release, QEMU included, into `reims-ctl` in your home folder, checks it
against the release's checksums, and opens `reims-ctl-gui`, the window where you create and run your
VMs. From then on that's among your apps. It needs no administrator rights and installs nothing
else. What your computer still lacks for a VM, it lists, and `reims-ctl doctor` lists it again:

- **Linux:** three libraries from your distribution, with the commands below, and what "Before your
  first VM" above says. A release runs on Arch, and on Ubuntu 24.04, Debian 13, Fedora 44, openSUSE
  Leap 16.0 and newer.
- **A Mac:** macOS 26 or later. The download carries the libraries and the GPU driver it needs.
- **Windows:** the Windows Hypervisor Platform. Press **Turn it on** in the window, which asks for an
  administrator, then restart.

On Linux the programs use your distribution's own libraries, so its updates cover them. Debian,
Ubuntu, Arch Linux and openSUSE with GNOME or KDE Plasma, and Fedora KDE, come with all of them but
three, which you install once:

| your system | command |
|---|---|
| Debian, Ubuntu | `sudo apt install libfdt1 libslirp0 libspice-server1` |
| Arch Linux | `sudo pacman -S --needed dtc libslirp spice` |
| Fedora | `sudo dnf install libfdt libslirp spice-server` |
| openSUSE | `sudo zypper install libfdt1 libslirp0 libspice-server1` |

In a terminal it's `reims-ctl`. On Windows the script adds its `bin` folder to your own `Path`. On
Linux and a Mac it puts a small file that starts it in `~/.local/bin` where your shell looks there,
and otherwise shows you the one line that adds the folder to your `PATH`. If you have another
`reims-ctl` already, that one keeps the name, and the script tells you.

With `--channel nightly` it takes the newest nightly instead of the weekly release, and with `--dir`
another folder: `... | sh -s -- --channel nightly --dir ~/apps/reims-ctl`.

### From the releases page

You can also download the archive for your computer from the
[releases page](https://github.com/steelbrain/reims-vgpu/releases):

- **Windows:** right-click the zip, choose **Extract All**, then double-click **Open Reims vGPU** in
  the folder that makes. It can't start from inside the zip.
- **Linux and a Mac:** unpack it into a folder of yours, and open `bin/reims-ctl-gui` in it.

Keep that folder whole. Its `THIRD-PARTY.txt` lists every library it takes from your system. A
browser marks what it downloads, which the commands above don't:

- **Windows** says "Windows protected your PC" when you open the program. Choose **More info**, then
  **Run anyway**.
- **A Mac** says that Apple could not verify the program is free of malware, as we don't have Apple
  notarize it. The command above avoids that. To use your download anyway, close the message, then
  choose **Open Anyway** in System Settings, under Privacy & Security. macOS can ask again for the
  other programs in the folder, QEMU among them.

[Smart App Control](known-issues.md#windows-can-stop-a-prebuilt-archives-programs), where it's on,
blocks the programs however they came, since they aren't signed.

To build it yourself, see [install-from-source.md](install-from-source.md).

The releases also have an installer ISO for Reims OS, our Arch-based Linux system with
`reims-ctl` on it.

## Update

```sh
reims-ctl update
```

What that does depends on how you installed `reims-ctl`:

- **From source**, it pulls the checkout, builds and installs again.
- **From a prebuilt archive**, it downloads the newest weekly release, checks it against the
  release's checksums and puts it in the same folder. It never builds. If it's stopped partway,
  you still have the version you had, and running it again carries on.
- **On Reims OS**, it updates the whole system, `reims-ctl` with it, like `sudo pacman -Syu`.

`reims-ctl upgrade` is the same command; with a VM's name it upgrades that VM's macOS instead (Apple
silicon VMs). A running VM keeps the QEMU it started with.

On Linux, if you installed the services that share your computer's Bluetooth and Wi-Fi card with VMs
([Wi-Fi, Bluetooth and AirDrop](wireless.md)), the update renews them too, as its last step. `sudo`
may ask for your password then: the services run with administrator rights, so only an administrator
may replace their programs. If you give no password, or the update runs in a script without a
terminal, the rest of the update stays done, and `reims-ctl bluetooth-sharing install` renews the
services later. While they're renewed, a running VM's Bluetooth devices and your computer's own
disconnect for some seconds.

To get changes sooner, run `reims-ctl update --channel nightly`: prebuilt archives and Reims OS then
follow the nightly releases, one for each day that has changes. A source install has the development
branch for that: `reims-ctl update --channel development`. `--channel stable` goes back. If your
nightly is newer than the newest weekly, it stays until a newer weekly is out.

If `reims-ctl update` in an archive says there's no install record, that archive is from before it
could update itself. Replace it by hand once: download a newer archive and use its folder instead of
the old one. Your VMs aren't in it, so they stay as they are.

To uninstall, see [uninstall.md](uninstall.md); your VMs are in one of the folders it lists.
