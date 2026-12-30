# Uninstalling reims-vgpu

There's no command for it: delete what the install put on your computer, listed below. Shut your
VMs down first.

**Your VMs are among it.** A new VM goes into `~/.local/share/reims-ctl/vms`, unless you gave
it another folder, so deleting the whole of `~/.local/share/reims-ctl` deletes your VMs and
everything on their disks. `reims-ctl show mac` says which folder a VM is in. To keep your VMs for a
later install, keep the `vms` folder and `~/.config/reims-ctl`.

| Path | What it holds |
|---|---|
| `~/.local/share/reims-ctl/vms` | **your VMs**, with their disks and snapshots |
| `~/.local/share/reims-ctl/installers` | the macOS installers downloaded so far |
| the rest of `~/.local/share/reims-ctl` | QEMU, and the install's record |
| `~/.config/reims-ctl` | the list of your VMs, by which `reims-ctl` finds them |
| `~/.cache/reims-ctl` | files from building, which the next install makes again |
| `~/.cache/rootstock`, on Windows `%LOCALAPPDATA%\rootstock` | that Rootstock has tested this computer's CPU |
| `~/.cache/reims-vgpu-rt`, `~/.cache/reims-vgpu-vulkan` and, from older versions, `~/.cache/reims-vgpu-pipeline-answers`, on Windows `%LOCALAPPDATA%\reims-vgpu` | compiled shaders and answers about your GPU, made again as VMs run |
| `reims-ctl`, `reims-ctl-gui`, `reims-util` and, from older versions, `reims-restore` in `~/.cargo/bin` | the programs |
| `~/.local/share/applications/reims-ctl-gui.desktop` and `reims-vgpu.desktop` beside it | `reims-ctl` in the desktop's menu of apps, on Linux; the menu no longer shows it once the programs are deleted |
| `~/Applications/reims-ctl.app` | `reims-ctl` among a Mac's apps |
| `reims-ctl` in `%APPDATA%\Microsoft\Windows\Start Menu\Programs` | `reims-ctl` in the Start menu, on Windows |
| the folder you cloned | the source, and what was built in it |
| `~/reims-ctl`, or the folder you unpacked | a release's programs, with the QEMU they run. It has nothing in `~/.cargo/bin` |
| `~/.local/bin/reims-ctl`, or a line with `reims-ctl/bin` in your shell's `~/.zshrc`, `~/.bashrc` or `~/.profile`; on Windows the entry `reims-ctl\bin` in your own `Path` | what starts a downloaded release as `reims-ctl` in a terminal |

On Linux, if you let VMs share this computer's Bluetooth, run `reims-ctl bluetooth-sharing remove`
before you delete `reims-ctl`: it takes out the system service that did it, and AirDrop's with it.

On Linux, if you ran `reims-ctl bridge install` for Bridge, run
`reims-ctl bridge remove` in a terminal before you delete `reims-ctl`. It takes out
`/usr/local/lib/reims-ctl` and the bridge `reimsbr0`, and your computer is on its network as it was
before. A bridge you made yourself stays.

On Linux, `scripts/install-ctl.sh --remove-usb-rule` removes the rule that let VMs use this
computer's USB devices; run it before you delete the clone. With a prebuilt archive, if you added
that rule, delete it: `sudo rm /etc/udev/rules.d/70-reims-ctl-usb.rules`. If you gave a VM
one of this computer's disks and added the rule `reims-ctl` showed you for it, delete that rule
too, or the disk stays yours to write: `sudo rm /etc/udev/rules.d/71-reims-ctl-disk-*.rules`.
Delete `/etc/tmpfiles.d/reims-ctl-min-ttl.conf` if you added it. On Windows, `~` is your user
folder. The packages the install added, Rust and the Windows Hypervisor Platform stay, as other
programs may use them.

On Reims OS, `reims-ctl` and its QEMU are part of the system, in `/opt/reims-vgpu`, and the system
starts in its window. To get your disk space back, delete your VMs and installers. To be
rid of the rest, install another system in place of Reims OS.

## Going back to an older version

There's no command for it: `reims-ctl update` only goes forward. With a prebuilt archive, shut your
VMs down, unpack an older one from the [releases](https://github.com/steelbrain/reims-vgpu/releases)
into a folder of its own, and run the `bin/reims-ctl` in that folder. Your VMs aren't in either
folder, so it finds them where they are. Don't leave a VM suspended: an older version may not know
its suspended state and boot it fresh, which loses what was unsaved in its apps. We know this from
the code, and haven't tried it with a VM.
