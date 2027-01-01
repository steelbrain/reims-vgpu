# Using reims-ctl

How to create a VM, run it, and what its window does. [install.md](install.md) installs
`reims-ctl`, and [known-issues.md](known-issues.md) lists what we know is wrong right now.

## Create a VM

We don't ship disk images: macOS comes straight from Apple. `reims-ctl` downloads the installer from
Apple and sets the VM up for you, or uses a disk that already has macOS on it.

Open `reims-ctl` from your apps, or run `reims-ctl-gui`: press **New VM**, pick a macOS, go through
the steps and press **Create**. It downloads the installer from Apple and makes the VM's OpenCore
image and disk; then press **Start VM**. In a terminal, `reims-ctl` does the same: press `n`, pick a
macOS version and press Ctrl-S, then `s` to start it.

Everything a new VM needs is filled in already. Only a file you bring yourself is asked for: an
installer, a disk or an IPSW of your own says **Required** until you choose it. A field that says
**Optional** can stay empty, and what hardly anyone changes is under **More options (all optional)**.
You don't need an OpenCore image: reims-ctl makes one for each VM.

Or from a shell:

```sh
# About 1 GB; installs the newest Tahoe
reims-ctl create mac --macos tahoe --start
# One exact release, 13 to 20 GB; with no network, its installer downloads no update
reims-ctl create mac --macos 26.6.2 --offline --network false --start
```

The VM boots into macOS Recovery, which first asks which language to use, as a Mac does
(`--prev-lang en-US:0` at create picks one for it). Pick Reinstall macOS, and Macintosh HD as the
disk; with the offline installer, run `sh /Volumes/Installer/install-macos.sh` in Terminal
instead. A new VM's disk comes formatted for macOS, so there is no need to erase it in Disk Utility.
Should an installer show no disk to install onto, erase the VM's disk there as APFS (the QEMU NVMe
Ctrl Media; the others are the installer and OpenCore's).

macOS takes the VM's keyboard for one like yours: ANSI, as in the US, ISO, as in most of Europe, or
JIS, as in Japan. A Mac says which its keyboard is; on Linux and Windows reims-ctl goes by the
keyboard layout the computer is set to. If the key left of 1 and the one right of left Shift write
each other's characters, click Change Keyboard Type at the bottom of the guest's System Settings >
Keyboard and press the keys it asks for. macOS keeps what you choose there.

Once macOS is installed,
`reims-ctl eject mac` takes the installer out at the VM's next start, so there's no need to stop
the VM first, and `reims-ctl set mac --network` turns the network of one made without it on
again. Downloads are kept for your next VM, in `~/.local/share/reims-ctl/installers`
(delete them there to get the space back, once your VMs' installers are ejected), and an
interrupted one picks up where it stopped.

An x86-64 VM's installer downloads over four connections, and goes on with the others where your
network refuses some of them. On Windows it uses the proxy set in Windows, if that is one address
for all protocols; a setup script is not read.

### From a disk that has macOS

`--disk` uses a disk that already has macOS on it, copied or in place. The copy is instant where the
disk and the VM's folder are on one file system that makes reflinks, such as btrfs or XFS;
otherwise reims-ctl copies it in full, and says so, with its size, before it starts. Where the
OpenCore image it booted with sits beside it as `opencore.qcow2`, as in a VM's folder, the VM's
new image presents that same Mac; `--opencore` copies an image of yours instead, with OVMF beside
it, which keeps its Mac too. With neither, or when you copy the disk of one of your reims-ctl
VMs, which can then run beside it, the VM is a new Mac to that macOS, so it opens Setup Assistant
once at its first boot; finish it in the window, since it won't shut down until you do.
`--installer` takes an installer of your own.

### An Apple silicon VM

An arm64 VM comes from an IPSW, Apple's restore image. On a Mac or arm64 Linux that's what `create`
makes; on x86-64 Linux and Windows, `--ipsw` asks for one:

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

The VM's first start makes macOS's Data volume (about two minutes on an Apple silicon Mac, longer
on an x86-64 host), then restarts the VM on its own to finish it. Keep `reims-ctl start` (or the
interface) open until then; if it's closed first, `reims-ctl start` finishes the VM the next time.

On an x86-64 Linux host, macOS 14, 15, 26 and 27 run on Rootstock, where it runs on your CPU. Where
it doesn't, they are emulated, several times slower. A prebuilt release has Rootstock
from the nightly of 30 December 2026 or the weekly release of 4 January 2027 on, and
`reims-ctl update --channel nightly` takes the nightly; an earlier one emulates every version.
[install.md](install.md) says more, and `reims-ctl show mac` says what runs a VM.

On Windows, Rootstock needs the Windows Hypervisor Platform. A prebuilt release has it there from the
weekly release of 4 January 2027 on. Of the nightlies, those published from 31 December 2026 on have it
for a PC with an Intel processor, and those from 1 January 2027 on for one with an AMD processor too.
`reims-ctl doctor` says whether that is on and whether Rootstock runs on your CPU. If it doesn't, the VM
is emulated, and a start says why. A VM on Rootstock takes more memory there than its RAM: one with 6 GB
took 12.4 GB, its graphics included, on a PC with Intel graphics. A start warns you when Windows has
less left to give than about twice the VM's RAM, its page file included, or when the VM would leave your
PC short of free memory. If the VM then doesn't start, close programs or give it less memory. Such a VM
can't be suspended.

Rootstock keeps what it translates of macOS in the VM's folder, in a file named `translated-code`,
for the next starts. The file grows to 64 GiB at most, or to a tenth of what your disk has free as
the VM starts, if that is less. Once it is full, the oldest part makes room for the new. `ls -l`
shows that limit as its size, and `du -h` the space it takes (on Windows, "Size on disk" in the
file's Properties): 850 MB after two starts of a macOS
26.6.2 VM. It is in no snapshot or bug report, needs no clearing after a macOS update, and goes when
you delete the VM with its files. A copy of the folder made on Windows can take the file's whole size,
so leave it out. You can delete it while the VM is shut down, not suspended; the next
start then translates everything again. So does the first start after an update that brings a new
Rootstock, and it takes longer for that once.

### From a VM you have in UTM

A VM that UTM or another app runs on Apple's Virtualization framework becomes an Apple silicon VM
here with its macOS, apps and files. Give its folder as the disk:

```sh
reims-ctl create mac --disk ~/VMs/Mac.utm
```

The interface's Create form has it too, as "A VM I have in UTM or a similar app". In UTM, "Show in
Finder" in the VM's menu shows where Mac.utm is. For another app, give a folder with the VM's three
files, named `Disk.img`, `AuxiliaryStorage` and `MachineIdentifier`.

First shut its macOS down from its Apple menu; a VM that is running or suspended is refused, and so is
one that UTM keeps snapshots of. It needs macOS 14 or later, with FileVault off. reims-ctl also
refuses a macOS that its display driver doesn't know yet, and names those it knows.

Your VM in UTM is only read. The new one has copies of its files. A raw disk takes no time and next to
no space where both VMs are on one APFS, btrfs or XFS disk. Elsewhere, and where the disk is in ASIF,
Apple's sparse format, which UTM 4.7 and later give a new VM on macOS 26 and later, what is on it is
copied in full. To macOS the two are one Mac, so don't run both at once with the same Apple Account.

To move such a VM to a newer macOS, update it in UTM and make a new VM of it, as `reims-ctl upgrade`
doesn't take it yet.

What we have tried is a VM with macOS 26.6.2 that Apple's framework had installed, in a folder like
UTM's. We have not yet tried a VM made in UTM itself, or one whose macOS was updated there. If yours
doesn't start, your VM in UTM is as it was, and we'd like to hear of it.

## Day to day

`reims-ctl-gui` is a window, and `reims-ctl` with no command the same interface in a terminal. In
either you create a VM, start it (each of its displays opens in a window), stop it (the guest shuts
down, or is powered off after a timeout; before macOS is up, it is powered off once you say so),
edit its CPU cores and their threads, memory, displays (up to four), resolution, borderless windows,
GPU, audio and logs, change its installer, print the exact QEMU command it runs, and zip its logs
with the host's details into Downloads for a bug report. A VM asking for more vCPUs than the host
has threads gets one for each thread.

An arm64 VM takes at most 16 vCPUs for now, as we haven't run one with more. On a PC, more vCPUs in
it help work that uses all of them, such as compiling, and fewer keep windows smooth. On Windows, one
that runs on Rootstock gets at most two thirds of your PC's threads for now, and at most 8, whatever it
asks for; its start says so.

A new VM gets half your computer's memory, at most 16 GB. An arm64 VM that runs on Rootstock takes
up to 4 GB more beside its own, so a new one gets half of the rest, and you can give it at most 192
GB. If you give a VM more than a new one gets and that leaves less than 16 GB for everything else,
reims-ctl says so, and the VM runs all the same. Give it less if the computer gets slow or the VM
stops for moments.

Right-click a VM in the window's list to start or stop it, open its settings or delete it. **Create
shortcut** there puts a shortcut with the VM's name on your desktop, which starts the VM without
opening reims-ctl first. reims-ctl's window opens then only if the VM can't start, already runs, or
takes a while. On a desktop that shows no icons, as GNOME's own, the shortcut is in your Desktop
folder.

```sh
reims-ctl list                  # the VMs and whether they run
reims-ctl suspend mac           # save it to disk with its open apps and end it; start brings it back
reims-ctl resume mac            # free space first: a VM pauses when this host's disk fills up
reims-ctl set mac --memory 12G --resolution 1920x1080   # applies at the next start
reims-ctl resize mac 256G       # make its disk larger, below
reims-ctl rename mac work       # give it another name; it has to be shut down
reims-ctl update-opencore mac --sip off   # turn off System Integrity Protection, below
reims-ctl command mac           # a script that starts it as start does, with the QEMU command it runs; on Windows add -o mac.cmd
reims-ctl screenshot mac        # save what its screen shows as a PNG
reims-ctl mcp-server mac        # let an AI client use its screen, mouse and keyboard: docs/mcp-server.md
reims-ctl report mac            # logs, settings, the host's details, a check of its GPU and its vulkaninfo, zipped, for a bug report
reims-ctl update                # see install.md, "Update"
```

`reims-ctl help` lists every command; every option takes `--name value` or `--name=value`.

Where your computer doesn't have a VM's disk in its memory, as after a restart of the computer, a
start reads it from the drive ahead of macOS. For that, reims-ctl keeps a small file, `disk.starts`,
in the VM's directory, which names what macOS read in the first minute of its last start. So the
first start of a VM only makes the file, as does the first start of a VM you already had, and later
starts gain from it. A macOS 26 VM on a laptop with an NVMe drive came to its login window in
10.5 s in place of 12.1.

`csrutil disable` in Recovery lasts only until an x86-64 VM's next start.
`reims-ctl update-opencore mac --sip off` turns System Integrity Protection off for good, and
`--sip on` turns it on again, each from the next start of a VM that is shut down. While it's off,
macOS no longer protects its own files and processes from programs with administrator rights,
malware among them. `reims-ctl show mac` says so while it's off.

An Apple silicon VM takes the same two commands, while it runs too, each from its next start. With
the protection off, `csrutil status` in the VM still says `enabled`: it goes by a setting of the
macOS on the disk, which the command leaves alone. To see that it's off, run
`sudo dtrace -n 'BEGIN { exit(0) }'` in the VM, which says `system integrity protection is on` only
while it is. A script that `reims-ctl command` wrote starts the VM as it was then, so write it again
after the change.

On a Linux host, a VM can use your computer's Wi-Fi, and an x86-64 one its Bluetooth, and AirDrop
and AirPlay to the VM where the Wi-Fi card can do them and, for now, your computer doesn't use that
card itself. On a Windows host, an x86-64 VM can use your PC's Wi-Fi. See [wireless.md](wireless.md).

On a Linux or Windows host, a VM can use your computer's USB devices: `reims-ctl usb` lists them, and
`reims-ctl usb mac --add NUMBER` gives the VM one. Linux lets only root use most of them until a udev
rule says otherwise. `scripts/install-ctl.sh` offers to add that rule where you build from a
checkout; with a downloaded release or a system package, `reims-ctl usb` does, and shows the command
to run yourself. `reims-ctl usb --help` says the rest.

A VM can use a USB webcam of a Linux host's, a laptop's built-in one too where it is a USB device.
It is off by default. `reims-ctl webcams` lists the webcams, and `reims-ctl set mac --webcam default`
gives the VM the first one that is free, or `--webcam` with a number of the list that one. While the
VM runs, the webcam and its microphone are the guest's alone. `reims-ctl webcams --help` says the
rest, and what has been tried.

A VM's microphone and speaker each follow your computer's default sound device, or you can set each
one off (it stays silent) or pin it to a named device. `reims-ctl audio-devices` lists the host's
microphones and speakers, and `reims-ctl set mac --audio-input NAME` or `--audio-output NAME` pins
one (`off` and `default` are the other two choices); pinning a named device needs a Linux host. A
pinned microphone records that one device, never another. On PipeWire, while its device is unplugged
it records silence and records that device again once you plug it back in; on PulseAudio or ALSA, a
device absent when the VM starts stays silent until the VM's next start. A pinned
speaker whose device is away uses your computer's default instead, as your desktop does. One caveat,
as with webcams: where you have two microphones of the same model, the host can swap their names
when you unplug and replug one or restart the computer, so a pinned name may come to mean the other;
set it again from `reims-ctl audio-devices` if that happens.

If you installed the services that share your computer's Bluetooth and Wi-Fi card with VMs, and they
are from an earlier version than `reims-ctl`, both interfaces offer to update them as they open. The
window's **Update now** has your desktop ask for your password, or opens a terminal that does where
the desktop has no such dialog; in the terminal interface, Enter does it and `sudo` may ask. After
"Not now", in either, neither asks again until the next version of the services: until then the
window has the button under **This computer**, and `B` opens the terminal interface's question.
`reims-ctl update` updates them too.

### Stop a VM without ever cutting its power

`reims-ctl stop mac` asks macOS to shut down, and powers the VM off if it hasn't when the timeout
ends. In a script, `reims-ctl stop mac --timeout 60 --no-power-off` waits up to a minute, then
leaves the VM running and exits with 1. It exits with 0 only once macOS has shut down. Save your
work first: after a third of the timeout macOS is told to shut down without asking about unsaved
documents. A VM that is being suspended, and an arm64 VM in its first boot, are left as they are at
once. While such a stop waits, QEMU answers no other program, so other `reims-ctl` commands may say
that the VM doesn't answer.

### Shared clipboard

VMs using reims-vgpu share the clipboard by default. Turn **Shared Clipboard**
off or on in the VM's settings, or run `reims-ctl clipboard <vm> off` or
`reims-ctl clipboard <vm> on`. The setting persists and applies to a running
VM immediately. Turning sharing off leaves both clipboards intact.
If the settings form reports that it saved the preference but could not
update the running VM, sharing may still be on. Save again to retry, or
run the clipboard command directly.

With the guest integration agent running in the logged-in session, copy
and paste as usual. The VM with keyboard focus receives host copies and
sends guest copies. This includes changes made by background applications
on the host. Only share with guests you trust. On Wayland the compositor
must offer ext or wlroots data-control. Wayland reports the same empty
selection when the owner exits without a clipboard manager and when the
owner explicitly clears it. Both clear the guest clipboard.

Text, URLs, HTML, RTF and PNG travel together in that priority order.
Formats that would take the copy over 64 MiB are skipped. Clearing the
clipboard clears its peer. Unsupported items and copies marked concealed
or transient leave the other clipboard alone.

### Suspend a VM

`reims-ctl suspend` writes a running VM's memory to its directory, readable by you alone, and ends
it. The next `reims-ctl start` brings it back as it was, its open apps and unsaved documents with it.
It works on Linux with an AMD or Intel GPU, for Intel Mac guests and, on an x86-64 computer, for
arm64 guests; in the interface, `z` suspends the selected VM.
Where it can't save a VM it says why and what to do, and the VM runs on;
[known issues](known-issues.md#some-vms-cant-be-suspended) lists the cases. Until the save is
done, closing the window doesn't turn the VM off and `reims-ctl stop` waits; only `stop --force`
gives the save up. The saved state comes back only on the same graphics and driver, so start the VM
again before you update this computer's graphics driver. If it's too late for that, `reims-ctl start
mac --discard-suspended` boots the VM fresh, and what was unsaved in its open apps is lost. An
update of reims-vgpu alone doesn't matter: the VM keeps the version it was suspended with until its
next boot. On Reims OS, `reims-ctl update` updates the graphics driver too, so it names the suspended
VMs and asks before it goes on.

### Make a VM's disk larger

`reims-ctl resize` makes the disk of an x86-64 VM larger while the VM is shut down. A disk can't be
made smaller again, except by going back to a snapshot from before, which has the old size.

```sh
reims-ctl resize mac 256G
```

macOS goes on using the old size until you tell it about the new one. Start the VM, open Terminal in
macOS and run these three commands in one window, one at a time:

```sh
D=$(diskutil info / | awk '/Physical Store/ {print $NF}'); echo $D
diskutil repairDisk ${D%s*}
diskutil apfs resizeContainer $D 0
```

1. The first finds the partition macOS is on and prints it, such as `disk0s2`. The number can change
   each time the VM starts.
2. The second fits the disk's partition map to the new size. It warns that it might erase a small
   partition, such as `disk0s1`, which the VM doesn't start from. Type `y` and press Return. In our
   test nothing on that partition changed.
3. The third gives macOS all the space. It checks the disk first, and ends with "Finished APFS
   operation".

`diskutil list` then shows the partition at its new size, and you don't need to restart macOS. Without
the second command, the third says it finished but changes nothing. The disk's file on your computer
grows only as macOS writes to it.

We tried this with macOS 26.7.2, from 128 to 200 GB. The files on the disk were unchanged, and
`diskutil verifyVolume` found nothing wrong.

### Bridge: give a VM its own address

A VM is normally behind your computer: it reaches the internet and your network, and nothing there
finds it. Bridge gives it its own address on your network, like another computer's, on Linux with a
network cable. Your other devices then find it and it finds them. Set your computer up for that
once, then the VM:

```sh
reims-ctl bridge install               # once, in a terminal; it asks for sudo
reims-ctl set mac --network bridged    # from the VM's next start
reims-ctl set mac --network true       # behind your computer again
```

In the apps it is **Bridge** in a VM's settings.

`bridge install` says what it changes before it does anything. It installs a small helper of QEMU's,
which puts VMs on a bridge. If your computer has a bridge on its network card already, VMs go on that
one, and nothing else changes. Otherwise NetworkManager makes one, `reimsbr0`. Your computer keeps its
address and is offline for a few seconds. It then asks whether you are still online: type `Yes`. If you
don't answer, for example because the change cut off your SSH session, NetworkManager undoes it by
itself. If something other than NetworkManager runs your network card, make a bridge in its settings
first.

Others on your network can reach what a VM with Bridge shares, and your computer's firewall doesn't stand
before it, so use Bridge on networks you trust. To reach the VM from your computer, use its name in System
Settings > General > Sharing, such as `ssh you@mac.local`. `reims-ctl bridge` says how it stands, and
`reims-ctl bridge remove` takes the helper and `reimsbr0` out again.

We tried this with macOS 15.8.5: it found the iPhone we made up on that network, and the computer it ran
on found the VM. It works with a cable only, not over Wi-Fi, and not on a Mac or on Windows
([why](known-issues.md#bridge-works-only-on-linux-with-a-cable)).

## The window takes your keyboard shortcuts

Each of the guest's displays opens in a window the library owns (`crates/reims-vgpu-window`).
While the window has the keyboard, your shortcuts go to the guest instead of the host. On Linux
the window grabs the whole keyboard (SDL3's window, on Wayland or X11), so the compositor's
shortcuts, Super and Alt+Tab among them, reach the guest; on Windows the Windows key, Alt+Tab and
Alt+F4 do too. Keys reach the guest by position, so the guest's own layout applies, and the Super
key (the Windows key on Windows) is the guest's ⌘. There's nothing to click first, and the mouse
moves in and out of the window freely, unless a game holds it (below). The window resizes as any
other does, and a click on another window or the taskbar takes you out. **Ctrl+Alt+Super** together
(**Ctrl+Alt+Win** on Windows) gives the host its shortcuts back until you next switch to the
window; the title names those keys while the window holds the keyboard. On Windows, the volume keys
change the VM's volume alone while its window has the keyboard, and the release chord gives them
back.

On Linux and Windows, **Ctrl+Alt+Enter** takes the window into full screen, without a title bar,
and out of it again, and the guest's resolution follows. It works on a window that opened
borderless too. On a Mac, use the window's green button or ⌃⌘F.

On a Mac, every ⌘ shortcut but ⌃⌘F goes to the guest while its window is in front, ⌘Q among them, so
quit the VM from the menu or by closing its window. Some keys never reach the guest, because the
system keeps them before any app sees them: Ctrl+Alt+Del and Win+L on Windows, and on a Mac ⌘Space,
⌘Tab, Mission Control and the screenshot keys.

When a game hides the guest's cursor to steer by the mouse, the window holds the pointer still
and hands the guest the mouse's motion, while the window has the keyboard and the pointer is over
the picture. The title then names the keys that let the pointer go: Ctrl+Alt+Super, Ctrl+Alt+Win
on Windows, ⌃⌥⌘ on a Mac.

Losing focus, those keys or closing the window sends a key-up for every key still down, so
nothing sticks. Closing a window first asks "Turn off the VM?": Turn Off powers the VM off at
once, as if its power were cut, and Cancel keeps it running.

Fn/Globe does not reach the guest (QEMU's USB keyboard cannot carry it), and there is no HDR output.
[`crates/reims-vgpu-window/features.md`](../crates/reims-vgpu-window/features.md) lists everything the
window does: its sizing, HiDPI, pointer, scrolling and cursor, each entry with its guard.

## The size of a window

Each window opens at its size of QEMU's `reims-graphics-pci` property `resolution=` (1920x1080 by
default), which `reims-ctl`'s resolution setting sets: one size for every display, or one for each
display, comma-separated, so `reims-ctl set mac --resolution 2560x1440,1920x1080` gives a VM's two
displays a size each. The guest follows each window as you resize it. The guest's Displays settings
also list a few smaller sizes of the window's shape: pick one and the window keeps its size, showing
the guest's picture scaled up to fill it. [api.md](api.md) section 2 lists every setting and
variable.

A display can also keep a shape instead of a size: `reims-ctl set mac --resolution 16:9` opens
its window at 1920x1080 (smaller if your screen is), and wherever you drag its edges, it ends
exactly 16:9, in whole steps of 32x18 pixels, so the guest's picture fills it edge to edge.
Sizes and shapes mix, one per display: `--resolution 16:9,2560x1440`. In full screen or
maximized, you get the largest 16:9 picture that fits, centred between black bars.

## Environment variables

Set in QEMU's environment (`reims-ctl set <vm> --env KEY=VALUE`). Every one is optional; the library
reads them once per process, and an unset or unparsable value is the default.

| Variable | Effect |
|---|---|
| `REIMS_VGPU_LOG=info` | the library's log lines to stderr, filtered by a level and `target=level` pairs (`warn,reims_vgpu_graphics=debug`); unset, nowhere. `reims-ctl set <vm> --log-level` sets it |
| `REIMS_VGPU_WINDOW=0` | QEMU stays headless under `-display none` (QEMU reads it, not the library). `reims-ctl start <vm> --headless` starts a VM so for that start alone, and `reims-ctl view <vm>` shows its screen |
| `REIMS_VGPU_WINDOW_BORDERLESS=1` | a borderless window that fills its screen |
