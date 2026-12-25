# Wi-Fi and Bluetooth in a VM

On a Linux host, an Intel Mac VM can use your computer's own Wi-Fi and Bluetooth, and an Apple
silicon VM its Wi-Fi. Your computer goes on using both. An Intel Mac VM on a Windows host can have
Wi-Fi too, which we've tried less ([below](#on-a-windows-host)):

```sh
reims-ctl set mac --wireless      # or create mac --wireless; it applies at the next start
```

Wi-Fi works in certain macOS releases only, the newest of 26, 15 and 14 among them ([the
list](#which-macos-has-wi-fi)). macOS 27 has none.

If Wi-Fi, Bluetooth or AirDrop doesn't work in your VM, [send us a report](#send-us-a-report).

An Apple silicon VM has these limits for now:

- On a Mac it has no Wi-Fi card, and is online over its wired network. On a Windows host `reims-ctl`
  refuses `--wireless` for it, as nobody has tried it there yet.
- macOS 27 shows no Wi-Fi. Its Wi-Fi system differs from macOS 26's, and we have no driver for it
  yet. If you let `reims-ctl` pick the newest macOS for the VM, you get 27.
- It has no Bluetooth.
- macOS doesn't show the Wi-Fi icon in the menu bar at first. To see it, open System Settings > Menu
  Bar and tick Wi-Fi. You can also choose a network in System Settings > Wi-Fi.

macOS then has a Wi-Fi card, which finds and joins networks with your computer's radio, on Linux
through NetworkManager. There's one connection for both, so what you do in the VM can change your
computer's:

- If your computer is on a Wi-Fi network, the VM shows that one.
- If you join another network in the VM, your computer moves to it too. It saves the network, and may
  join it by itself later.
- If you type a wrong password in the VM for a network your computer is on, macOS joins it all the
  same, as the VM uses your computer's connection. Your computer also uses the password it has saved
  for a network before the one you type. Neither opens a network your computer couldn't use anyway.
- If you disconnect in the VM from a network you joined there, your computer disconnects too. A
  network your computer joined stays, and the VM is back on it, usually within a few seconds. It can
  take up to half a minute when macOS leaves it several times in a row, as after you log in on a slow
  computer.
- If you turn Wi-Fi off in the VM, your computer stays connected, and the VM stays off its network.
- When you turn it on again, or restart the VM, the VM is on whatever network your computer is on, and
  from then on treats it as one your computer joined, even if you had joined it in the VM.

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
of the distribution's or your own. In macOS 26 you can then join networks with a password as
elsewhere. macOS 15 and earlier give your computer only a key made of the password, and iwd wants the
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
| 26 | 26.6.1, 26.6.2, 26.7.2, 26.7.5 | 26.6.2 |
| 15 | 15.7.9, 15.8.2, 15.8.5 | 15.6.1 |
| 14 | 14.8.9, 14.8.10 | 14.6.1 |
| 13 | 13.7.8 | none |
| 12 | 12.7.6 | none |
| 11 | 11.7.11 | none |

In an Intel Mac VM, macOS 15.8, 15.8.1, 15.8.3, 15.8.4, 26.7, 26.7.1, 26.7.3 and 26.7.4 have Wi-Fi
too. We compared their Wi-Fi with the releases in the list and didn't boot them.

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
command that takes it away. The USB device alone is no Wi-Fi: without `--wireless` macOS then has
Bluetooth and no Wi-Fi card.

```sh
reims-ctl bluetooth-sharing           # whether the service is installed, and AirDrop's
reims-ctl bluetooth-sharing install   # install them, renew them after an update, or start them again
reims-ctl bluetooth-sharing remove    # take them out again
```

## AirDrop

On a Linux host, an Intel Mac VM with wireless on has AirDrop too, where your computer's Wi-Fi card
can do it. There's nothing more to turn on. `reims-ctl show mac` says in its AirDrop line whether
the VM has it, and if not, why.

**With most Wi-Fi cards AirDrop is off for now while your computer uses the card itself**, for a
connection or a hotspot. On one computer, whose Intel card uses the driver `iwlmld`, the card stopped
when the VM's AirDrop was tried beside the computer's own connection, and the computer was off its
Wi-Fi for some seconds. So AirDrop is on beside your connection only with a driver that we've shown
to keep one. `reims-ctl show mac` says which it is for your computer.

So far that is Intel's `iwlmvm`, while your computer is connected on 2.4 or 5 GHz and has no hotspot.
We've shown it on one card, an Intel AX200 with firmware 77 on Linux 7.3.8: the connection held for
the 4 minutes that AirDrop's link was on the card beside it, on a network 80 MHz wide on channel 149
and on ones of 20 MHz on channels 1, 6 and 153. No other device was there, so we haven't tried a
file beside a connection. Nor have we tried another card with this driver, or a wide network on
2.4 GHz or on channels 36 to 48. On another card, the first try may interrupt your Wi-Fi for some
seconds. AirDrop then stays off for that card. Intel's Wi-Fi 7 cards, such as the BE200, count as
cards with another driver, whichever of Intel's they have.

With such a driver, AirDrop leaves the card while your computer joins a network, wakes up, or has
lost its connection. The VM has it again by itself, some seconds after your connection stands. A
file that was under way breaks off, and you send it again. At times nothing tells of a join before
it begins, as when you pick a network from a list that was just made, or when your computer goes to
another access point of its network. AirDrop's link is then on the card for the join's first
moments, 20 to 50 ms with a simulated card. There, your computer joined as fast with a VM as
without. We haven't tried a join beside AirDrop's link with a real card.

**With a MediaTek card AirDrop is off for now, whether your computer uses the card or not.** That's
any card whose driver's name begins with `mt76` or `mt79`, such as `mt7921e` or `mt7925e`, USB
adapters included. In our test, an MT7922 with the driver `mt7921e` stopped after AirDrop's link had
been on it, didn't come back by itself, and held up the computer's network with it. We don't know
yet what stopped it. This doesn't affect Wi-Fi and Bluetooth in the VM.

With any other card, or on 6 GHz, or with a hotspot, do this to use AirDrop:

1. Connect your computer to the network by cable.
2. Disconnect it from Wi-Fi, and turn off its hotspot. Leave Wi-Fi itself switched on.
3. Wait a minute, then start the VM.

The VM is then online over your computer's cable. Don't join a Wi-Fi network in the VM, as your
computer's card would connect to it. When your computer connects to Wi-Fi while the VM runs, AirDrop
in the VM stops and your connection goes on. With a driver that keeps both, AirDrop is back some
seconds later.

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

- The service tries your card once, for some seconds, while your computer doesn't use it, or, with a
  driver that keeps both, also beside your connection. It never tries a MediaTek card. If the card
  can't do it, the VM has Wi-Fi and Bluetooth without AirDrop.
- If your card stops, or your computer loses its connection, right as AirDrop begins, the service
  turns AirDrop off for that card for good, also after a restart or a new kernel. Leaving a network
  yourself doesn't count. To try the card again, remove the services and install them again.
- A card that an earlier nightly tried beside your connection, and that kept it, goes on doing both
  until your computer gets another Linux kernel. Beside a connection, the link can't use every
  channel your computer may be connected on. It uses none that is shared with radars, as 52 to 144
  are, and none of the 6 GHz band. A connection of 80 or 160 MHz also takes neighbouring channels
  in, and the rules of some countries let the card only listen on one of them. The link then stays
  off your connection's channel, and `reims-ctl show mac` says so.
- AirDrop needs a card whose Linux driver lets programs listen to other devices. The driver of
  Qualcomm's WCN6855 family, `ath11k`, doesn't, so a VM there has Wi-Fi and Bluetooth without
  AirDrop. We read this in the driver's source and haven't tried such a card.
- One VM can use AirDrop at a time, so two VMs on one computer can't send to each other.
- While a file goes to or from the VM, the link moves from channel 6 to where the other device
  spends most of its time, channel 44 or 149. A third device that is only on channel 6 finds the VM
  again a few seconds after the transfer.
- While a file goes over the link, your computer looks for Wi-Fi networks only about every two
  minutes, as each search interrupts the transfer. Joining a network works as always, and breaks
  the transfer off. Nothing in your network settings changes.
- A device that looks for others to send to announces itself over Bluetooth LE. A VM that hears this
  shows itself over the second link, so it can receive. An Intel Mac VM announces itself in macOS
  15.7, 15.8 and 26, where your computer's adapter has Bluetooth 5's extended advertising. It begins
  at the second VM start after you install the Bluetooth service. In a VM you install one of these
  in, or upgrade to it, it begins once you shut the VM down and start it again: a restart inside
  macOS isn't enough.
- We haven't tried a real iPhone or Mac with it.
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
again worked. We haven't tried it with a real iPhone, iPad or Mac, nor over a real Wi-Fi card.

If the other device is on a Wi-Fi network, the sound drops out about twice a second, unless that
network is on channel 149; the picture goes on. Disconnect the other device from Wi-Fi while it shows
its screen, and only the short drop-outs are left: about 1 second of 24 when we measured it.

If another program keeps the VM's GPU busy, the picture can stand still. End the mirroring and
connect again. On an AMD or NVIDIA GPU it takes work of about 0.7 seconds at a time, and on an
Intel GPU about 0.1 seconds.

At first macOS lets only devices with your own Apple Account show their screen in the VM. To let
others:

1. In the guest, open System Settings > General > AirDrop & Handoff.
2. Under "Allow AirPlay for", choose Everyone. macOS asks for the guest's password, and whether you
   mean to allow everyone: choose Allow Everyone.
3. On the other device, choose the VM under Screen Mirroring. The VM asks whether to accept it.
4. The first time, the VM shows a code of four digits. Type it on the other device.

Your computer's Wi-Fi card has to be free for this, and not one of MediaTek's ([AirDrop](#airdrop)):
your computer must not be connected to Wi-Fi, nor have a hotspot. Where the card's driver keeps a
connection beside [AirDrop](#airdrop), one on channel 149 may stay, which we haven't tried with
AirPlay. The VM looks once, as it starts. If the card isn't free, the VM doesn't appear in the other
device's Screen Mirroring list, and nothing in the VM says why. `reims-ctl show mac` says in its
AirPlay line whether a VM that starts now can have it, and why not. If your computer joins a network
later, AirPlay to the VM ends until you leave that network, shut the VM down and start it again.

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
6. While the VM still runs: `reims-ctl report mac`. It takes about 15 seconds and puts a zip into
   your Downloads folder.
7. Look through the zip, then attach it to an issue.

Its wireless.txt says how your computer's radios and the VM's stand, without the names or addresses
of your networks and devices. The logs in it have stand-ins for every address and, on Linux, for the
names of the networks and Bluetooth devices your computer knows.
