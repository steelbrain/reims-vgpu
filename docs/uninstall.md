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
| `~/.cache/reims-vgpu-rt`, `~/.cache/reims-vgpu-vulkan` and, from older versions, `~/.cache/reims-vgpu-pipeline-answers`, on Windows `%LOCALAPPDATA%\reims-vgpu` | compiled shaders and answers about your GPU, made again as VMs run |
| `reims-ctl`, `reims-util` and, from older versions, `reims-restore` in `~/.cargo/bin` | the programs |
| `~/.local/share/applications/reims-vgpu.desktop` | the app entry, on Linux |
| the folder you cloned | the source, and what was built in it |
| the folder you unpacked | a prebuilt archive's programs, with the QEMU they run. It has nothing in `~/.cargo/bin` |

On Linux, `scripts/install-ctl.sh --remove-usb-rule` removes the rule that let VMs use this
computer's USB devices; run it before you delete the clone. With a prebuilt archive, if you wrote
that rule yourself, delete it: `sudo rm /etc/udev/rules.d/70-reims-ctl-usb.rules`. If you gave a VM
one of this computer's disks and added the rule `reims-ctl` showed you for it, delete that rule
too, or the disk stays yours to write: `sudo rm /etc/udev/rules.d/71-reims-ctl-disk-*.rules`.
Delete `/etc/tmpfiles.d/reims-ctl-min-ttl.conf` if you added it. On Windows, `~` is your user
folder. The packages the install added, Rust and the Windows Hypervisor Platform stay, as other
programs may use them.

On Reims OS, `reims-ctl` and its QEMU are part of the system, in `/opt/reims-vgpu`, and the system's
own terminal opens `reims-ctl`. To get your disk space back, delete your VMs and installers. To be
rid of the rest, install another system in place of Reims OS.
