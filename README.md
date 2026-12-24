# reims-vgpu

[![License: GPL-2.0-or-later OR LGPL-3.0-or-later](https://img.shields.io/badge/License-GPL--2.0--or--later%20OR%20LGPL--3.0--or--later-blue.svg)](LICENSE) [![Discord](https://img.shields.io/badge/Discord-Join%20the%20community-5865F2?logo=discord&logoColor=white)](https://discord.gg/D2AM9mrDgs)

reims-vgpu is a virtual GPU for macOS VMs. macOS running in QEMU draws with your computer's own
GPU, so its desktop, apps and games are accelerated.

It comes with `reims-ctl`, which downloads macOS from Apple, creates the VM and runs it. There's
nothing to install inside macOS.

![A macOS 26 desktop in a VM on a Linux PC](assets/readme/reims-vgpu-macos-x86-desktop.png)

| Your computer | The macOS it runs |
|---|---|
| Linux or Windows PC (x86-64) | macOS for Intel Macs, 11 and later |
| Apple silicon Mac, or arm64 Linux | macOS for Apple silicon, 14 and later |

reims-vgpu is in beta: how well it runs still depends on your GPU and its driver.
[Known issues](docs/known-issues.md) lists what we know is wrong right now.

## Get started

1. On Linux or Windows, download the archive for your computer from the
   [releases page](https://github.com/steelbrain/reims-vgpu/releases) and unpack it. On a Mac,
   [install from source](docs/install-from-source.md).
2. Run `bin/reims-ctl` in that folder. `bin/reims-ctl doctor` tells you if your computer is missing
   something.
3. Press `n`, pick a macOS and press Ctrl-S. When the download is done, press `s` to start the VM.

[Installing and updating](docs/install.md) has the details, and
[Using reims-ctl](docs/using-reims-ctl.md) goes on from there.

## Documentation

- [Installing and updating](docs/install.md), and [uninstalling](docs/uninstall.md)
- [Using reims-ctl](docs/using-reims-ctl.md): creating VMs, running them, their windows
- [Wi-Fi, Bluetooth and AirDrop in a VM](docs/wireless.md)
- [Letting an AI agent use a VM](docs/mcp-server.md)
- [Known issues](docs/known-issues.md)
- [Developing reims-vgpu](docs/development.md): how it works, building it, contributing

## Help

Ask on [Discord](https://discord.gg/D2AM9mrDgs), or open an
[issue](https://github.com/steelbrain/reims-vgpu/issues). For a bug, attach the file that
`reims-ctl report` writes.

## License

`GPL-2.0-or-later OR LGPL-3.0-or-later`, at your choice: see [LICENSE](LICENSE). QEMU and the other
projects it builds on [keep their own licenses](docs/development.md#license).

Metal and macOS are trademarks of Apple Inc. reims-vgpu is an independent project, not affiliated
with, sponsored by, or endorsed by Apple Inc.
