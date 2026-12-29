# Installing from source

This builds the library, QEMU and `reims-ctl` on your computer. A release has them built already:
[install.md](install.md). Both use the same VMs.

## On Linux or an Apple silicon Mac

Clone the repository (without `--recursive`: QEMU's own
submodules are not needed) and run:

```sh
scripts/install-ctl.sh
```

It installs what the build needs (apt on Ubuntu and Debian, dnf on Fedora, pacman on Arch and
CachyOS, Homebrew on a Mac; Rust through rustup.rs), and on Linux `vulkan-tools` too, whose
`vulkaninfo` goes into `reims-ctl report`'s zip. It fetches `vendor/qemu`, builds the library on
Vulkan (on a Mac, on Mesa's KosmicKrisp, from Homebrew's `mesa`) and QEMU on it, installs QEMU into
`~/.local/share/reims-ctl/qemu`, and `reims-ctl` with its window, `reims-ctl-gui`, into
`~/.cargo/bin`, and puts the window among your apps as `reims-ctl`. Where x86-64 VMs run, it
installs [reims-util](https://github.com/steelbrain/reims-util) beside it; where arm64 VMs run, it
downloads [Ambrosia](https://github.com/steelbrain/ambrosia)'s release, which `reims-ctl` checks
against the hash it pins. On x86-64 Linux it builds QEMU with
[Rootstock](https://github.com/steelbrain/rootstock), and downloads the other part of it, which runs
in the VM, from the release this checkout pins. If that download fails, the install says so and goes
on, and arm64 VMs are emulated, which is slower, until you run the script again. `vendor/qemu` is
fetched from its public repository (`steelbrain/qemu-reims-vgpu`), at the commit this checkout pins,
and Cargo fetches metal2vulkan
from its public repository, at the commit the workspace's `Cargo.toml` names. The app entries on
Linux are in `~/.local/share/applications`: `reims-ctl-gui.desktop`, and `reims-vgpu.desktop`, a
hidden one for the VMs' windows, so GNOME can remember your answer when it asks whether a window may
take its shortcuts. An entry there that it didn't write, it leaves alone. `reims-ctl doctor` checks
the host and the install.

## On Windows

Open PowerShell and run:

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
Studio. It installs `reims-ctl` and `reims-ctl-gui` into `%USERPROFILE%\.cargo\bin`, and puts the
window in your Start menu as `reims-ctl`. On an Intel Core i7-8700B a first install took about 20
minutes, and running it again about a minute, measured before the install also built QEMU for arm64
VMs. From a clone, `powershell -ExecutionPolicy Bypass -File scripts\install.ps1` does the same.

Windows support is newer than Linux's. On an NVIDIA GPU, the guest's H.264 and HEVC video decodes
and encodes on the GPU there, through your NVIDIA driver; encoding needs driver 570 or later. Only
contributors have tested that so far: our own Windows host has an Intel GPU. On an Intel or AMD GPU,
that video decodes on the GPU through Mesa's VA-API driver for Direct3D 12, which the install adds
from MSYS2, and the guest encodes video in software. The one exception is H.264 for an app that asks
for low latency: your GPU encodes that where its Windows driver has a low-latency encoder.

## Updating

`reims-ctl update` pulls the checkout, builds and installs again.
`reims-ctl update --channel development` switches it to the development branch, which gets changes
first, and `--channel stable` goes back.
