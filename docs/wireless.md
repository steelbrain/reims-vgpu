# Wi-Fi and Bluetooth in a VM

On a Linux host, an Intel Mac VM can use your computer's own Wi-Fi and Bluetooth, and an Apple
silicon VM its Wi-Fi. Your computer goes on using both. An Intel Mac VM on a Windows host can have
Wi-Fi too, which we've tried less ([below](#on-a-windows-host)):

```sh
reims-ctl set mac --wireless      # or create mac --wireless; it applies at the next start
```

Wi-Fi works in certain macOS releases only ([the list](#which-macos-has-wi-fi)).

If Wi-Fi, Bluetooth or AirDrop doesn't work in your VM, [send us a report](#send-us-a-report).

An Apple silicon VM has these limits for now:

- On a Mac it has no Wi-Fi card, and is online over its wired network. On a Windows host `reims-ctl`
  refuses `--wireless` for it, as nobody has tried it there yet.
- It has no Bluetooth.
- macOS doesn't show the Wi-Fi icon in the menu bar at first. To see it, open System Settings > Menu
  Bar and tick Wi-Fi. You can also choose a network in System Settings > Wi-Fi.

macOS then has a Wi-Fi card, which finds and joins networks with your computer's radio, on Linux
through NetworkManager. There's one connection for both, so what you do in the VM can change your
computer's:

- If your computer is on a Wi-Fi network, the VM shows that one.
- While your computer is on a network it joined itself, choose a different network on your computer.
  The VM follows it. Asking to switch in the VM fails, as macOS can ask automatically too.
- If your computer is off Wi-Fi, you can join a network in the VM and switch to another there.
  Your computer joins too, saves the network and may join it by itself later.
- If you type a wrong password in the VM for a network your computer is on, macOS joins it all the
  same, as the VM uses your computer's connection. Your computer also uses the password it has saved
  for a network before the one you type. Neither opens a network your computer couldn't use anyway.
- If you disconnect in the VM from a network you joined there, your computer disconnects too. A
  network your computer joined stays, and the VM is back on it, usually within a few seconds. It can
  take up to half a minute when macOS leaves it several times in a row, as after you log in on a slow
  computer.
- If you turn Wi-Fi off in the VM, your computer stays connected, and the VM stays off its network.
- When you turn it on again, the VM shows the current network. A network you joined in the VM
  stays under its control until you quit the VM or your computer takes over the connection.

While the VM is on a Wi-Fi network, its wired network shows as unplugged, and it comes back about
5 seconds after the VM leaves Wi-Fi. Its SSH port and forwards work on either.

The noise macOS shows for a network, in System Information for example, is an assumed -95 dBm, not a
measured one: neither NetworkManager nor Windows tells it. For a signal weaker than -92 dBm, the
noise is assumed to be 3 dB below it. The signal is the one your computer hears.

On Linux, start the VM from your computer's own desktop: over SSH, the system doesn't let it change
networks, and `reims-ctl start` says so. If your user lingers (`loginctl enable-linger`), a VM you
start over SSH has Wi-Fi too, as long as you are also logged in at the computer itself. If
NetworkManager isn't running when the VM starts, the VM has no Wi-Fi until you start it
again.

On some Linux computers NetworkManager runs its Wi-Fi on iwd instead of wpa_supplicant, by a setting
of the distribution's or your own. In macOS 26 and 27 you can then join networks with a password
as elsewhere. macOS 15 and earlier give your computer only a key made of the password, and iwd wants the
password itself in these cases:

- the network offers WPA3, alone or beside WPA2,
- or your user may not save networks for everyone in NetworkManager.

Join such a network on your computer first, and the VM uses it too. `reims-ctl show mac` says when
this applies.

With iwd, macOS can't always tell a wrong password from a network that stopped answering: a wrong
WPA3 password shows as a join that failed, and a WPA2 network that goes away just as it checks your
password shows as a wrong password. We've tried iwd with simulated networks only.

The first start after you turn wireless on makes an Intel Mac VM a new OpenCore image, which adds the
Wi-Fi driver, and keeps the one it had beside it. If you gave the VM an OpenCore image of your own,
what you changed in it isn't carried over. A VM on VMware SVGA graphics can't have wireless.

## Which macOS has Wi-Fi

| macOS | Intel Mac VM | Apple silicon VM |
|---|---|---|
| 27 | none | 27.3, 27.3.1 |
| 26 | 26.6.1, 26.6.2, 26.7.2, 26.7.5 | 26.6.2 |
| 15 | 15.7.9, 15.8.2, 15.8.5 | 15.6.1 |
| 14 | 14.8.9, 14.8.10 | 14.6.1 |
| 13 | 13.7.8 | none |
| 12 | 12.7.6 | none |
| 11 | 11.7.11 | none |

In an Intel Mac VM, macOS 15.8, 15.8.1, 15.8.3, 15.8.4, 26.7, 26.7.1, 26.7.3 and 26.7.4 have Wi-Fi
too. We compared their Wi-Fi with the releases in the list and didn't boot them.

macOS 27 runs on Apple silicon alone. macOS 27.0, 27.0.1, 27.2, 27.2.1 and the 27.4 beta have no Wi-Fi
in a VM: our driver starts only on the macOS 27 releases whose Wi-Fi system it knows, 27.3 and 27.3.1.
To get Wi-Fi in an older macOS 27, shut the VM down and run `reims-ctl upgrade mac`, which takes it to
27.3.1: Software Update in the VM [can't do
that](known-issues.md#an-apple-silicon-vm-cant-update-macos-from-inside). We haven't tried the upgrade
from one macOS 27 to another.

In any other macOS, the VM shows no Wi-Fi and stays online over its wired network, and an Intel Mac
VM on a Linux host still has Bluetooth. So if a VM has Bluetooth but no Wi-Fi, look up its macOS in
the Apple menu, under About This Mac, and compare it with the list.

An older reims-vgpu knows fewer releases. One from before December 25, 2026 has no Wi-Fi in macOS
15.8.5. Update reims-vgpu, shut the VM down and start it again: it then has Wi-Fi.

## On a Windows host

On a Windows host, the same command gives an Intel Mac VM a Wi-Fi card that uses your PC's Wi-Fi,
through Windows' own Wi-Fi service. Bluetooth stays with your PC, and an Apple silicon VM can't have
wireless yet.

**We've joined one real Wi-Fi network from a VM on Windows**, a WPA2 one, with macOS 26.7.2 on a
Windows 11 PC with a Broadcom card. It joined with the right password, passed data both ways, was
refused with a wrong password, and joined again after leaving. In macOS 15.8.2 we've tried simulated
networks only. If macOS can't join a network, connect the PC to it in Windows. The VM is made to show
the connection your PC has, but we haven't tried that on a PC yet. The VM stays online over its wired
network meanwhile.

Wi-Fi networks tell where a PC is, so Windows 11, from version 24H2 on, shows them only to programs
that may use your location. Windows may ask whether QEMU, which runs the VM, may use it. It didn't
ask on the PC we tried, where location was on. While location is off, or QEMU may not use it:

- macOS finds no networks and can't join one. It doesn't show the network your PC is on either.
- The VM stays online over its wired network.
- `reims-ctl show mac` says that Windows' location is off, or that Windows showed the VM no networks.

To change it, open Windows' Settings, Privacy & security > Location, and turn location on, for
desktop apps and for QEMU. You don't have to restart the VM: macOS looks again by itself.

## Bluetooth

Bluetooth, on Linux hosts, needs a small system service, which `reims-ctl` offers to install when
you turn wireless on. It says first what it installs, and asks for your password once. Your computer
keeps its Bluetooth devices, but they drop for a few seconds when a VM starts to share them, and
again when the service ends, 5 minutes after the last VM stopped.

The VM can connect to Bluetooth devices you paired with your computer, such as headphones or a phone,
without asking you again. Such a device may then reconnect to the VM while the VM runs, and not to
your computer. So turn wireless on only for VMs you trust.

We haven't tried a mouse or headset from a shop in a VM yet. A mouse that a second Linux computer
played over real Bluetooth works, and so does a simulated headset, though we haven't listened to it.
The [known issues](known-issues.md#your-wi-fi-and-bluetooth-in-a-vm-have-limits) list what else to
expect.

Don't give the VM your Bluetooth adapter as a USB device as well: while the VM runs, your computer
can't use the adapter then, and there is none to share. `reims-ctl show mac` says so, with the
command that takes it away. The USB device alone gives macOS no Wi-Fi without `--wireless`, and newer
macOS in an Intel Mac VM no Bluetooth either ([known
issues](known-issues.md#newer-macos-in-an-intel-mac-vm-doesnt-use-a-bluetooth-adapter-given-to-it-as-a-usb-device)).

```sh
reims-ctl bluetooth-sharing           # whether the service is installed, and AirDrop's
reims-ctl bluetooth-sharing install   # install them, renew them after an update, or start them again
reims-ctl bluetooth-sharing remove    # take them out again
```

### On Linux without systemd

`reims-ctl` installs the service only where systemd runs. On a computer with OpenRC you can run its
program by hand instead, as the user who runs your VMs. We tried this in a Gentoo VM with OpenRC
0.64 and a simulated Bluetooth adapter, not yet with a real one.

`reims-ctl bluetooth-sharing` prints where the program is. If you installed with our download script
it is `~/reims-ctl/qemu/bin/reims-vgpu-bt-arbiter`, and after an update the folder `qemu` has the
version in its name. If you built it yourself it is
`~/.local/share/reims-ctl/qemu/current/bin/reims-vgpu-bt-arbiter`. Put your path in the last command:

```sh
sudo modprobe hci_vhci
sudo install -d -o "$USER" /run/reims-vgpu-bt-arbiter /var/lib/reims-vgpu-bt-arbiter
sudo chown "$USER" /dev/vhci
sudo env STATE_DIRECTORY=/var/lib/reims-vgpu-bt-arbiter start-stop-daemon --start --user "$USER" \
  --capabilities '^cap_net_admin' --no-new-privs --exec ~/reims-ctl/qemu/bin/reims-vgpu-bt-arbiter
```

The last command goes on until you press Ctrl-C. Start the VM, with wireless on, while it runs. Then:

- Your computer's own Bluetooth runs through our program until you press Ctrl-C, also while no VM
  runs. Its devices drop for a few seconds when the program starts and when it ends.
- You need all the commands again each time you restart the computer.
- Until then, any program you run can make virtual Bluetooth adapters. Our program is also allowed to
  change your computer's network settings, though it changes none.
- Airplane mode may leave the Bluetooth adapter on.
- A VM has no AirDrop this way.

If `modprobe` doesn't find `hci_vhci`, your kernel was built without `CONFIG_BT_HCIVHCI`. The
`start-stop-daemon` has to be OpenRC's, 0.45 or later: others don't know `--capabilities`.

## AirDrop

On a Linux host, an Intel Mac VM with wireless on has AirDrop too, where your computer's Wi-Fi card
can do it. There's nothing more to turn on. `reims-ctl show mac` says in its AirDrop line whether
the VM has it, and if not, why.

**On Linux, an Intel AX200 with `iwlmvm` can share one connection on channel 6
(2.4 GHz) at 20 MHz or channel 149 (5 GHz) at 20 or 80 MHz.** Leave the computer
connected. For an 80 MHz network, 149 must be the primary channel. The card
must allow transmission on channels 149, 153, 157 and 161. Check the connected
interface in `iw dev` on the host. Look for `channel 149 (5745 MHz)` and, at
80 MHz, `center1: 5775 MHz`. Starting a VM never moves the host to a faster channel.

While the computer stays connected at 80 MHz, the AX200 can receive AirDrop
files across that width. The direct link's own interface still shows 20 MHz.
The sharing service advertises the wider channel to the sender only when
the card supports two streams and short guard intervals at 40 and 80 MHz.

When the direct link has to stay on channel 6, the service asks the other
device to send to the AX200 on one spatial stream. It leaves rate selection
for the host's own Wi-Fi connection alone. Other cards and links that can
move to 5 GHz keep their usual settings.

A MacBook sent 32 MB files (32,000,000 bytes each) by AirDrop to a macOS 26.7.2
VM. The host's connection and the AirDrop link shared the real card. The guest
saw a simulated Wi-Fi network.
These are the upload times of files with matching checksums, excluding discovery
and pairing. The time the other device spends on the same channel can vary.

| Host connection | Files | Upload time | Rate |
|---|---:|---:|---:|
| Channel 6 at 20 MHz | 3 | 40.9–45.9 s | 5.6–6.3 Mbit/s |
| Channel 149 at 20 MHz | 5 | 11.6–16.1 s | 15.9–22.1 Mbit/s |
| Channel 149 at 80 MHz | 6 | 7.8–10.9 s | 23.4–32.7 Mbit/s |

On channel 6 the median upload took 44.1 seconds. From the offer through the
checksum, each file took 48 to 59 seconds. The MacBook advertised about 5 of
every 16 time slots on this channel. We also tested two streams before and
after the three uploads. Those uploads took 299 and 267 seconds. Of the
unicast data frames received for the VM, 99.5% were marked as retries with
two streams and 6.9% with one.

In the test with one stream the host received all 8,651 ping replies.
Short downloads on the host ran at 97 Mbit/s before the VM started, 74 Mbit/s
during the first upload and 106 Mbit/s just after the VM stopped.

On 149 at 20 MHz the median upload took 12.4 seconds. From the offer through
the checksum, the five files took 18 to 32 seconds each. The host received
all 18,747 ping replies over three sessions. A download on the host can slow
down while you use AirDrop. In one session it went from 113 Mbit/s before the
VM started to 51 Mbit/s during the upload. In another it went from 91 to 98 Mbit/s.

On the 80 MHz network we compared two ways of receiving 32 MB files.
With the AX200 using only the 20 MHz primary for AirDrop, the median upload
took 11.5 seconds. With 80 MHz frames it took 8.8 seconds. We used two VM
starts per setting, three files per start, with 80 MHz first and last.
The VM used a simulated Bluetooth adapter. Host load and the time to find
the VM and accept the file varied. From opening the picker through checking
the file, the median was 26.6 seconds at 20 MHz and 29.7 seconds at 80 MHz.

With 80 MHz frames the host received all 12,531 ping replies. We measured
downloads on the host before opening AirDrop and again with it open and
idle. The rate rose from 332 to 366 Mbit/s in one session and fell from
293 to 253 Mbit/s in the other. Each figure is the median of three 4 MiB
downloads. We didn't measure the host's download speed during those uploads.

We haven't verified a file sent by AirDrop from the VM to a MacBook.

In a separate test on channel 6, a program sent 32 MB over TCP on the direct link in 218 seconds
from the VM to the MacBook and 211 seconds the other way. Both copies matched the
originals.

If you already installed the sharing services, run
`reims-ctl bluetooth-sharing install` again to update them.

If the network changes channel or switches to an unsupported width, the VM gives
up the direct link. A transfer can break off. The computer keeps its connection.
Sharing on other channels, at other widths and beside a hotspot stays off.
On an Intel card using `iwlmld`, trying the link beside a connection took the
computer off Wi-Fi for several seconds.

**With a MediaTek card AirDrop is off for now, whether your computer uses the card or not.** That's
any card whose driver's name begins with `mt76` or `mt79`, such as `mt7921e` or `mt7925e`, USB
adapters included. In our test, an MT7922 with the driver `mt7921e` stopped as the computer joined a
network while AirDrop's link was on the card. It held up the computer's network with it, and didn't
work again even after the computer was restarted. We don't know yet why. This doesn't affect Wi-Fi
and Bluetooth in the VM.

If the card needs to be idle, you can use AirDrop when the computer is already on Ethernet
and the card is free. To set that up manually:

1. Connect your computer to the network by cable.
2. Disconnect it from Wi-Fi, and turn off its hotspot. Leave Wi-Fi itself switched on.
3. Wait a minute, then start the VM.

The VM is then online over your computer's cable. Don't join a Wi-Fi network in the VM, as your
computer's card would connect to it. When your computer needs the card for an unsupported connection, AirDrop
in the VM stops, a file that was under way breaks off, and your connection goes on. Within about
three minutes after you disconnect again, the VM has AirDrop back by itself.

When your computer wakes from sleep, the VM gets AirDrop back by itself too. We've tried that with
simulated cards only, and with no real card. We haven't tried a computer that stays on its Wi-Fi in
its sleep, so that the network can wake it (Wake-on-WLAN).

AirDrop leaves the card as your computer begins to look for a network to join. At times nothing tells
of a join before it begins, as when you pick a network from a list that was just made. AirDrop's link
is then on the card for the join's first moments, 20 to 50 ms with a simulated card. There, your
computer joined as fast with a VM as without.

In the guest, turn on both Wi-Fi and Bluetooth, and in the Finder choose AirDrop, and Everyone under
"Allow me to be discovered by". Contacts Only needs an Apple Account in the guest.

Two macOS 26.7.2 VMs on two computers have sent each other files over the computers' own Wi-Fi cards
and Bluetooth adapters. Everything else in this table we've tried over simulated Wi-Fi only, each
release with a macOS 26.7.2 VM:

| macOS | receives files | sends files |
|---|---|---|
| 26.6.2, 26.7.2 | yes | yes |
| 15.8.2, 15.8.5 | yes | yes |
| 14.8.9, 14.8.10 | yes | no: the other VM appeared in the share sheet only right after it had sent a file, and sending to it failed |
| 13.7.8, 12.7.6 | yes | no: the other VM didn't appear in the share sheet |
| 11.7.11 | yes | yes |

AirDrop sends files straight from one device to another, over a link of its own that your Wi-Fi card
keeps. A second small system service sets that link up, and `reims-ctl` installs it together with
the Bluetooth one, with one question and one password. If you have the Bluetooth service already,
`reims-ctl bluetooth-sharing install` adds AirDrop's. `reims-ctl update` renews both services. If
`reims-ctl` says one is from an earlier version, run the install command again. An AirDrop service
from an earlier nightly can cut your computer off its Wi-Fi, so VMs you start no longer use it until
you've renewed it.

- The service tries your card once, for some seconds, when it can carry the link, and once
  more after AirDrop's link breaks off. It never tries a MediaTek card. If the card can't do it, the
  VM has Wi-Fi and Bluetooth without AirDrop.
- If your card stops when AirDrop begins, the service keeps AirDrop off that card even after
  a restart or a new kernel. If a shared connection drops twice in an hour just as the link
  starts, the service stops sharing it. Leaving a network yourself doesn't count. To try the card again, remove the services and install them again.
- AirDrop needs a card whose Linux driver lets programs listen to other devices. The driver of
  Qualcomm's WCN6855 family, `ath11k`, doesn't, so a VM there has Wi-Fi and Bluetooth without
  AirDrop. We read this in the driver's source and haven't tried such a card.
- One VM can use AirDrop at a time, so two VMs on one computer can't send to each other.
- On an idle card the link can move from channel 6 to where the other device
  spends most of its time, channel 44 or 149. A third device that is only on channel 6 finds the VM
  again a few seconds after the transfer.
- During a transfer the VM shows the networks your computer already knows about. Even a search
  for a hidden network uses that list. If a network is missing, look again after the transfer.
- While a file goes over the link, your computer looks for Wi-Fi networks only about every two
  minutes, as each search interrupts the transfer. AirDrop's service stops the searches in between,
  and at times that can be one you've just begun yourself. Joining a network works as always, and
  breaks the transfer off. Nothing in your network settings changes.
- While the link is up for AirDrop or AirPlay and your computer isn't on Wi-Fi, its list of networks
  takes longer to renew. On the one Intel card we've measured, a search took 19 to 26 seconds, and
  3 seconds at most without the link. macOS turns the link off by itself when it no longer needs it.
- A device that looks for others to send to announces itself over Bluetooth LE. A VM that hears this
  shows itself over the second link, so it can receive. An Intel Mac VM announces itself in macOS
  15.7, 15.8 and 26, where your computer's adapter has Bluetooth 5's extended advertising. It begins
  at the second VM start after you install the Bluetooth service. In a VM you install one of these
  in, or upgrade to it, it begins once you shut the VM down and start it again: a restart inside
  macOS isn't enough.
- An iPhone sent a photo to a macOS 26.7.2 VM over an Intel Wi-Fi card. We haven't
  sent a file from a VM to an iPhone.
- Open the other device's share screen once the VM is set to Everyone. The iPhone's didn't show the
  VM when it had been open before, and did once it was opened again.
- The service may change your computer's network settings, which it needs to share the card. It
  touches only the Wi-Fi card, and it can read AirDrop's own radio frames and no other traffic.

If your computer has only one of Wi-Fi and Bluetooth, the VM gets that one, and `reims-ctl show mac`
says why it has no other. `reims-ctl set mac --wireless false` turns it off.

## AirPlay to the VM

Where a VM has AirDrop, another Mac can show its screen in it by AirPlay, if the VM is an Intel Mac VM
with macOS 26. It goes straight from one device to the other over AirDrop's second link, so the two
need no network in common. There's nothing to turn on in `reims-ctl`.

**We've tried this between two macOS 26.7.2 VMs over simulated Wi-Fi only.** Picture and sound came
through, for ten minutes at the longest, and the sound had short drop-outs. Ending it and connecting
again worked. A film sent alone, from the AirPlay button of an app, came through too, with its
sound, for about three minutes. We haven't tried any of this with a real iPhone, iPad or Mac, nor over
a real Wi-Fi card or Bluetooth adapter.

**The VM needs Bluetooth as well as Wi-Fi**, so your computer has to have a Bluetooth adapter that
it shares with the VM ([AirDrop](#airdrop) needs the same). A VM without Bluetooth doesn't appear in the
other device's AirPlay list. In our test it was missing from the list three times out of three, and
it appeared once the same VM had been given a simulated Bluetooth adapter.

If the other device is on a Wi-Fi network, the sound has many very short drop-outs, unless that
network is on channel 149; the picture goes on. To hear hardly any, disconnect the other device from
Wi-Fi while it shows its screen.

If another program keeps the VM's GPU busy, the picture can stand still while the sound goes on. It
doesn't come back by itself: end the mirroring and connect again. On an AMD or NVIDIA GPU it takes
work of about 0.7 seconds at a time, and on an Intel GPU about 0.1 seconds.

At first macOS lets only devices with your own Apple Account show their screen in the VM. To let
others:

1. In the guest, open System Settings > General > AirDrop & Handoff.
2. Under "Allow AirPlay for", choose Everyone. macOS asks for the guest's password, and whether you
   mean to allow everyone: choose Allow Everyone.
3. On the other device, choose the VM under Screen Mirroring. The VM asks whether to accept it.
4. The first time, the VM shows a code of four digits. Type it on the other device at once. When we
   finished typing it more than a minute late, the other device took the code, but nothing was shown.
   If that happens, choose the VM again: it asks once more and shows a new code.

Your computer's Wi-Fi card has to be free for this, and not one of MediaTek's ([AirDrop](#airdrop)):
your computer must not be connected to Wi-Fi, nor have a hotspot. The VM looks once, as it starts.
If the card isn't free, the VM doesn't appear in the other device's Screen Mirroring list, and
nothing in the VM says why. `reims-ctl show mac` says in its AirPlay line whether a VM that starts
now can have it, and why not, for example that the VM needs macOS 26 or has no Bluetooth. If your
computer joins a network later, AirPlay to the VM ends until you leave that network, shut the VM
down and start it again.

## Send us a report

When something here doesn't work, a report made while the VM runs tells us the most:

1. Shut the VM down.
2. Update: `reims-ctl update`. The nightly releases may have a fix sooner, and they say more in a
   report: `reims-ctl update --channel nightly`, or with a source install `--channel development`.
   `--channel stable` goes back ([Update](install.md#update)).
3. If you haven't turned wireless on for this VM, do: `reims-ctl set mac --wireless`. Giving the VM
   your Bluetooth adapter as a USB device doesn't give it Wi-Fi.
4. Start it: `reims-ctl start mac`.
5. In macOS, open System Settings > Wi-Fi and try to join your network once. For Bluetooth or
   AirDrop, try once more what failed. If there's no Wi-Fi in System Settings, go on.
6. While the VM still runs: `reims-ctl report mac`. It takes about 20 seconds and puts a zip into
   your Downloads folder.
7. Look through the zip, then attach it to an issue.

Its wireless.txt says how your computer's radios and the VM's stand, without the names or addresses
of your networks and devices. On Linux it also says which Wi-Fi card you have, whether it's separate
or built in, how your computer keeps it apart from other devices (IOMMU), and whether the computer is
a laptop or a desktop. The logs in it have stand-ins for every address and, on Linux, for the
names of the networks and Bluetooth devices your computer knows.
