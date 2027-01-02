# Known issues

This page lists what we know is wrong right now, and what you can do about it.

## With several GPUs, a VM can get the slower one

A VM runs on one of your host's GPUs. If you picked one, it uses that. If the host has only one
GPU, it uses that. Otherwise it takes a discrete GPU over an integrated one. That's usually the
faster choice, but not always, since some integrated GPUs beat small discrete cards. On one of our
test hosts, with a Radeon 780M (integrated) and a Radeon RX 550 (discrete), VMs get the RX 550.
Drawing the guest's display at 3840x2400 takes about 40 ms a frame on the RX 550, and 24 ms on
the 780M.

On Linux and Windows you can pick the GPU yourself. `reims-ctl gpus` lists your GPUs, each with a
number and its vendor and device IDs, and `--gpu` gives a VM one of them:

```sh
reims-ctl gpus
reims-ctl set mac --gpu 2      # the second GPU on the list
reims-ctl set mac --gpu auto   # back to the default
```

If the GPU you picked isn't there when the VM starts, such as an external one you left at home, the
VM runs on the one it would get without a pick. The start says so and names the one it runs on, and
so do `reims-ctl show` and the interface while the VM runs.

You can also set the variable yourself, in QEMU's environment. On that host, this gives the VM the
780M, whose vendor and device IDs are `1002:15bf`:

```sh
reims-ctl set mac --env MESA_VK_DEVICE_SELECT=1002:15bf
```

`DRI_PRIME` and `VK_LOADER_DEVICE_SELECT` work too, with the same `vendor:device` in hex, and
`DRI_PRIME` also takes a PCI address, such as `pci-0000_03_00_0`. If what you set doesn't name a GPU
on your host, the VM gets the GPU it would without it. A Mac has one GPU, so there's nothing to pick
there.

## A kill or a power cut can cost an x86-64 VM its startup disk choice

About once in 50 starts, the VM's firmware rewrites its settings file, which takes a few seconds.
It also holds what macOS keeps in NVRAM. If QEMU is killed or your computer loses power in those
seconds, the file is left half written. The next start repairs it, and says so:

- "they are repaired from the firmware's own copy, and nothing is lost": there's nothing to do.
- "they are lost, so the VM starts with new ones": choose your startup disk again in System
  Settings, and set your boot arguments again if you had any. Nothing on the VM's disk changed. The
  old file stays in the VM's folder as `OVMF_VARS.fd.broken`, and you can delete it.

## About This Mac can say "Unknown" for the processor

On an Intel Mac guest, About This Mac names your host's processor the way Apple names the processors
of Intel Macs: its family, with the number of cores in front, such as "Quad-Core Intel Core i7". It
counts your VM's CPU cores rounded up to a power of two, so a VM with 3 cores shows "Quad-Core", one
with 5, 6 or 7 shows "8-Core", and one with 10 or 12 shows "16-Core". A core of two threads is two
CPUs in macOS and counts once: 16 CPUs of 8 cores show as "8-Core". System Information's "Total
Number of Cores" in the guest still shows how many cores the VM has, and `sysctl hw.ncpu` how many
CPUs. macOS only has names for the core counts Apple's Macs had, so where none of them had that many
cores in your processor's family, About This Mac says "Unknown" instead. It shows a name for:

- Core i3 with 2 to 4 cores;
- Core i5 and Core i7 with 2 to 8 cores;
- Core i9 with 5 to 8 cores;
- Xeon with 1 to 8 cores: Xeon up to 4, and Xeon W from 5;
- any processor with 9 to 16 cores, as "16-Core Intel Xeon W".

Apple named only its Xeon W processors with 16 cores, so a VM with 9 to 16 cores shows an Intel Xeon
W whatever your processor is. With more than 16 cores, About This Mac says "Unknown". So does a VM
with 4 cores on a Core i9 host, or 6 on a Core i3 host. To see your processor's own family, give the
VM a count from the list: "CPU cores" in its settings, with "Threads per core" for the threads of
each. A new VM gets as many cores as your host has, at most 8, each with two threads where your host
runs Linux and its cores run two. On an Intel processor that has performance and efficiency cores, a
new VM gets all the performance cores and half the efficiency cores instead, at most 16, with one
thread each: 16 on a Core Ultra 9 275HX, for example, which About This Mac shows as "16-Core Intel
Xeon W".

macOS has names for Intel processors only. On an AMD host, About This Mac shows the Intel family
of the same rank: a Ryzen 7 shows as a Core i7, and a Threadripper or an EPYC as a Xeon. A newer
Intel Core Ultra 7 shows as a Core i7 too. In the guest, `sysctl machdep.cpu.brand_string` still
reads your processor's own name.

## On a laptop with two GPUs, a VM's window can stay empty

In one report, a laptop running KDE Plasma on Wayland gave its VM the NVIDIA GPU, which couldn't
draw into the desktop's Wayland windows (the laptop's Intel GPU draws the desktop), so the VM's
window stayed empty. Before a VM's first window opens, reims-vgpu now asks the VM's GPU whether it
can draw into a window of your desktop, through Wayland first and then through X11 (XWayland), and
opens the window through the one that works. If neither works, no window opens, and
`reims-ctl start` says which of your GPUs draws the desktop, with the command that gives the VM
that GPU:

```sh
reims-ctl set mac --gpu 2
```

On one of our test hosts, an NVIDIA RTX 2080 drew the VM's window through XWayland onto a desktop
that a Radeon 780M draws, at about the same frame rate as through Wayland. We couldn't make the
laptop's problem happen on our own hosts, so we'll only know whether this brings that laptop's
picture back once its owner tries it.

Under KDE Plasma, a window that goes through X11 only appears while a screen is on. If you start a
VM while your screen is off or blanked, its window opens when you wake the screen. If the window
hasn't opened after 10 seconds, `reims-ctl start` says so, and says what to try if your screen is on
and the window still doesn't open.

## On an NVIDIA GTX 10-series GPU on Windows, a VM's window could freeze while it starts

People with a GTX 1050 and a GTX 1070 Max-Q on Windows reported that the VM's window stopped
changing about 2 seconds after it opened. The GPU stopped working ("device lost"), and the window
couldn't draw again until the VM was stopped and started again.

As far as their logs show, the device was lost while the window's frames were presented on a
second queue of the GPU, apart from the queue the guest's graphics ran on. Builds from December 10
on send the guest's graphics, the window's drawing and the window's presents all to one queue, on
every GPU. On December 10, a person with a GTX 1070 Max-Q built our code of that day and reported
that the device is no longer lost.

We don't have one of these GPUs to test on. If yours still loses the device with a build from
December 10 on, please tell us what happens, with the log.

`REIMS_VGPU_READBACK_PRESENT` and `REIMS_VGPU_FORCE_SCANOUT_DRAW` are gone, and setting them does
nothing. Before they went, setting both kept the GPU from writing into the window at all: each
frame was drawn off-screen, read back, and shown through Windows itself. If you set them on a VM,
you can clear them:

```sh
reims-ctl set mac --env REIMS_VGPU_READBACK_PRESENT= --env REIMS_VGPU_FORCE_SCANOUT_DRAW=
```

## On Windows, WSM hides the window of every VM

If WSM (Windows Subsystem for macOS) is on your PC, your VM's window can vanish as it opens, though
the VM runs. WSM runs its own macOS VM out of sight: several times a second it moves the windows of
every program called `qemu-system-x86_64.exe` off the screen, and your VM runs in a program of that
name too. So the window goes back as soon as you move it on screen, with reims-vgpu's graphics or
with `--graphics vmware-svga`, and a VM of another app that runs QEMU is hidden the same way. We read
this in the source of WSM 0.3.0.

Quit WSM, and end its background service, `wsmd.exe`, in Task Manager if it still runs. Then shut
your VM down and start it again. WSM can start with Windows, so turn that off in its settings if you
want it to stay out. While you use WSM, `reims-ctl view NAME` shows your VM's screen in a terminal.

## Video on Windows

We've found three bugs when a guest plays 4K H.264 video on a Windows host. We test that on an
Intel UHD 630.

- **Wrong pictures.** In 2 of 78 runs of our playback check, the guest got wrong pictures. Once
  it was a single bad picture in an otherwise good run. The other time a whole run was wrong,
  right after a run that had failed to decode. We've since fixed one cause: the guest could read
  a picture before it was drawn, and see an earlier one. In 16 runs of a newer check after that
  fix, every picture was right. We don't know yet whether both bad runs came from it.
- **"Cannot Decode".** A video can stop at about frame 85 with "Cannot Decode". Before a recent
  fix that happened in 2 of 28 runs, and since then in 1 of 63.
- **A slow first frame.** When a video starts, its first frame can take 0.1 to 0.5 s to show up.
  Before that same fix it took 0.8 to 0.9 s.

We're working on all three. We don't know of a workaround yet.

Task Manager's shared GPU memory for QEMU also climbs while a guest decodes video, and it stays up
until QEMU exits. How far it climbs follows how many decoded pictures an app holds at once. One of
our tests keeps every picture of a 4K HEVC clip, and each play added 5.5 to 8.2 GiB, to 37 GiB
after six plays. An H.264 export in our tests added about 97 MiB a round. On our Intel UHD 630, no
memory is used behind that figure: over two of those 4K plays it grew by 11.5 GiB, while the host's
available memory didn't drop and its committed memory didn't rise. We haven't measured this on an
NVIDIA or AMD card on a Windows host.

With Mesa 26.2 on a Windows host, a VP9 video whose picture gets smaller partway through, on a
frame that isn't a key frame, shows old pictures from that frame on, most likely until its next
key frame. Mesa's Direct3D 12 video driver turns that frame down and still reports it decoded, so
nothing tells the guest. We've seen this on an Intel UHD 630 with Mesa 26.2.7, and it's gone there
with Mesa 26.3.2. To get the newer Mesa, run the installer, `scripts/install.ps1`, again:
`reims-ctl update` keeps the Mesa you have. VP9 videos that keep one size aren't affected.

## Some video formats don't use your GPU

Your GPU may decode or encode video formats that the guest doesn't get from it. For most of these,
we found no way in macOS to hand the work to our virtual GPU, so the guest uses its own software,
or has no player for them at all:

- **AV1 on Intel Mac guests other than macOS 14.** With a GPU that decodes AV1, a macOS 14 guest plays
  it on your GPU in QuickTime Player, Safari and other apps. macOS 11 to 13 and macOS 15 and 26
  don't: macOS there gives apps no AV1 decoder, and says so when you open such a video. macOS 15 and
  26 have the same way to your GPU, but an app that takes it there loses H.264 decoding and encoding
  on your GPU ([video/devices.md](video/devices.md), "VideoToolbox's paravirtual path on x86-64
  guests").
- **VP9 decoding on Intel Mac guests.** macOS 26.7.2 sends VP9 to a GPU driver like ours, but never
  tells it where to put each decoded picture. Safari decodes VP9 in its own software.
- **AV1 on arm64 guests on a Mac whose chip doesn't decode it.** macOS in a virtual
  machine gives apps no AV1 decoder of its own. So on a Mac with an M1 or M2, which has none in
  hardware, AV1 videos have no player in the guest.
- **AV1 at 4:4:4, 4:2:2 or 12 bits on arm64 guests.** Arm64 guests decode AV1 on your GPU
  in its common form: 4:2:0 colour at 8 or 10 bits. Other AV1 videos have no player in
  the guest: your GPU's AV1 decoder doesn't decode 4:4:4 or 4:2:2, and its 12-bit pictures would
  lose two bits on the way to the guest.
- **HEVC encoding on Intel Mac guests, on some GPUs.** An Intel Mac guest encodes HEVC on your
  GPU, at the sizes your GPU encodes, if your GPU can encode a frame over again in its place. On a
  Linux host, GPUs that encode through VA-API can. On a Linux or a Windows host, NVIDIA GPUs can
  where their driver allows it. With any other GPU, the guest encodes HEVC in software.
- **HEVC encoding on Intel Mac guests, where your GPU encodes HEVC at 8 bits only.** An AMD Radeon
  RX 550 is one such GPU. The guest encodes HEVC on it only for an app that insists on hardware
  encoding, and only at 8 bits. For every other app, macOS uses its own software encoder, at 8 and
  10 bits: if it put the GPU first, some apps' 10-bit video would fail or come out at 8 bits.
- **HEVC encoding on a Windows host with an Intel or AMD GPU.** There the guest encodes HEVC in
  software, unless an app insists on hardware encoding and your GPU's driver passes a test of ours.
  The test runs once, after the guest's displays have been asleep for three minutes with no other VM
  running, and what it finds counts from the VM's next start. It covers 8 bits only. An update of
  the driver or of reims-vgpu has it run again. If the test ever crashes or stops your GPU, it isn't
  repeated with that driver. The Intel UHD 630 we have on Windows can't encode HEVC this way, and we
  haven't tried an AMD GPU. Your GPU decodes HEVC, and encodes H.264 where its driver does what macOS
  asks of it.
- **H.264 encoding at 4K on a Windows host with an Intel GPU.** On the one we tried, a UHD 630, a
  3840x2160 recording was encoded at about 17 frames a second, and low-latency video, which apps
  that share your screen may ask for, at about 27. At 1920x1080 a recording ran at 34 to 46.
- **Low-latency H.264 encoding on macOS 11.** An app that asks macOS 11 for H.264 at low latency
  gets an error on every host, and one that doesn't then ask again without low latency can't send
  its video. macOS 12 to 26 do encode it, where your GPU encodes H.264
  ([video/bugs.md](video/bugs.md), B106).
- **Low-latency H.264 encoding of `2vuy` pictures on Intel Mac guests.** macOS gives a webcam's
  pictures as `2vuy`, a 4:2:2 format, to an app that names no format. An app that asks for H.264 at
  low latency and hands such pictures on as they are gets an error for every frame if your GPU
  encodes the guest's H.264. It can encode them without low latency, and `yuvs`, `420v` and BGRA
  pictures either way.
- **HEVC at 4:2:2, 4:4:4 or 12 bits on Intel Mac guests.** macOS 26.7.2 would only take these
  from a GPU as 4:2:0 at 10 bits, which loses colour detail, so the guest keeps decoding them in
  software at full quality.
- **HEVC at 4:2:2, 4:4:4 or 12 bits on arm64 guests.** These decode on your GPU where its own
  driver offers them, and in the guest's software where it doesn't. The AMD GPUs we test on, a
  Radeon 780M and an RX 7900 XTX, offer none of them. NVIDIA GPUs decode 4:2:0 and 4:4:4 up to
  12 bits, and 4:2:2 where the card's decoder handles it, such as the RTX 5080 Laptop GPU's; an
  RTX 3090's doesn't. We've checked the 5080's 4:2:2 pictures on the host, not yet from an arm64
  guest on that card. An Intel Iris Xe decodes all of them, except 4:2:0
  video at 8 or 10 bits that uses HEVC's range extensions profiles, which we don't take from
  Intel's driver yet.
- **JPEG decoding.** On arm64 guests, macOS 14.6.1 and 26.6.2 look for Apple's own JPEG and
  scaler hardware by name before they hand a photo or a Motion JPEG video to a GPU. Our virtual
  machines have neither, so they decode JPEG in software. Our virtual GPU decodes JPEG when
  asked directly, but no app's route asks it. Intel Mac guests decode and encode JPEG in
  software too: macOS sends JPEG only to Apple's own JPEG hardware there as well, and the Intel
  Mac we checked, a 2019 MacBook Pro, doesn't have it either.
- **Some VP9 formats on arm64 guests.** On a Linux host, arm64 guests decode VP9 on the GPU in the
  formats its driver decodes. On an Intel Iris Xe that's 4:2:0 at 8, 10 and 12 bits and 4:4:4 at
  8, 10 and 12 bits, but no 4:2:2. On an NVIDIA RTX 3090 it's 4:2:0 at 8, 10 and 12 bits, and on
  the AMD GPUs we tested 4:2:0 at 8 and 10 bits. On a Mac host it's 4:2:0 at 8 and 10 bits too.
  A stream in a format the host's GPU doesn't decode has no player in the guest. Our virtual GPU
  doesn't take two formats on any host: 4:4:0, and VP9's RGB colour space.
- **MPEG-1, MPEG-2, MPEG-4 Part 2, VC-1 and VP8 decoding, and VP9 and AV1 encoding.** We found no
  way in macOS for a GPU to take these.

## AV1 video using superres fails to play on the NVIDIA GPU we tested

Some AV1 videos use superres, which codes frames at a lower width and stretches them back out.
On the NVIDIA GPU we tested, the GPU's decoder fails each frame of such a video that is built
from earlier frames, which is most of them. An arm64 guest gets a decode error for each of
those frames rather than a wrong picture. Other AV1 videos play. We haven't seen this on AMD or
Intel GPUs.

## HEVC from Intel Mac guests can come out over the bitrate asked

When an app in an Intel Mac guest encodes HEVC on your GPU, it asks for a bitrate, and macOS's
encoder picks each frame's quality to land on it. It also looks for a measure of how detailed
each picture is, which the GPUs we support don't report, so it judges from the sizes of the
frames before. In our tests it lands within 6% of the ask at 1080p and 4K, with three
exceptions:

- On an NVIDIA GeForce RTX 3090, 10-bit HEVC at 1080p came out at 106% of the bitrate asked:
  8.49 Mbit/s for 8 Mbit/s. NVIDIA's own encoder, given the same frames on the same card, came
  out at 105%.
- At 8K (8192×4320) on an Intel Iris Xe, a one-second clip came out at 118% of the bitrate asked,
  and further from the original picture than the guest's own software encoder got with fewer
  bits (44.9 dB of PSNR against 48.1 dB). The GPU encodes 8K at about 10 frames a second, 20 times
  as fast as the software encoder but short of real time.
- When an app asks for every frame to be a keyframe, the video came out at 4.1 to 5.0 times the
  bitrate asked on the GPUs we tested, each frame bigger and sharper than the one before. That's
  macOS's own encoder: with every frame a keyframe, it keeps raising each frame's quality the
  same way on a real Intel Mac, which came out at 5.7 times the bitrate asked in the same test.
  The video still plays back correctly.

An app can also set a hard limit on the bytes in any one second. In our tests at 1080p, with
8 Mbit/s asked and a limit of 1,000,000 bytes a second, the busiest second came out 1.7% to 3.0%
over it, and every frame still played back. For HEVC, your GPU is driven by the same path of
macOS's encoder as a real Intel Mac's GPU, which codes a frame over again when it breaks the
limit. A real Intel Mac in the same test stayed under the limit in every second.

## H.264 from Intel Mac guests doesn't hold a hard data-rate limit

An app that encodes H.264 can set a hard limit on the bytes in any one second. When an app in an
Intel Mac guest encodes H.264 on your GPU, the limit is not acted on: on our AMD test GPU, the
video came out exactly the same with the limit as without it. In our tests at 1080p, with
8 Mbit/s asked and a limit of 1,000,000 bytes a second (the same as the bitrate asked), the
busiest second came out 18.3% to 19.4% over the limit on the AMD, NVIDIA and Intel GPUs we
tested, and more than half of the one-second windows were over. The video as a whole stays
within about 2% of the bitrate asked, and plays back correctly.

macOS's encoder takes one path for a Mac's Intel GPU and another for an AMD GPU, and for H.264
your GPU is driven by the AMD path. The Intel path codes a frame over again when it breaks the
limit. The AMD path plans each frame against the limit and doesn't code frames over. A real Mac
on the Intel path went 2.3% over the limit in its busiest second in the same test. We haven't
measured a real Mac with only an AMD GPU, so we don't know yet whether one holds the limit.

## Photos and videos could show green blocks with NVIDIA's 580 driver

On Linux with version 580 of NVIDIA's driver, photos, app artwork and videos in a guest could show
short green or black bars and blocks where the picture is smooth. The driver compressed the memory
your GPU's decoder writes pictures into, and the guest's drawing read it as if it weren't. The VM
now checks this as it starts and, where it finds it, passes the pictures through your computer's
memory instead. We don't have that driver here, so we haven't seen the check work on it yet.

An app may have saved a damaged picture before you updated, and then it can keep showing it until it
loads the picture again.

## A decoded video picture can mix with the next one in a rare case

When a guest decodes video on your GPU, the decoder writes each new picture off the guest's own
GPU queues. Before it writes into a picture, the host waits for the guest's earlier GPU work that
used it, including the same app's work on the same queue. It can only do that while the picture
sits in the GPU's own copy of the guest's video surface. That's where all 595 pictures sat in our
1080p H.264 playback test on a Radeon 780M.

When a picture sits only in the guest's memory, the host waits only for the earlier work on other
queues that the guest says comes first. If the same app's earlier work on the same queue is still
reading the picture, it can read part of the next one.

## Sound comes after video

On a Linux host you hear a VM's sound about 0.12 s after the moment macOS in the VM says it plays.
That is 20 clicks measured in one VM on one host, before the delay of the host's own speakers or
headset. On a Windows host it should be about 0.16 s: we haven't measured it whole, only that sound
waits about 0.04 s longer in QEMU there.

A video player that goes by what macOS says shows each frame that much before its sound. QuickTime
Player did better: in a test film on one Linux host, picture and sound were within about 0.05 s of
each other. We haven't measured other players.

On a host that is often late, with a game or a build beside the VM, QEMU keeps more of the sound in
hand after each time it ran out, and the wait grows with it: by up to 0.09 s on a Linux host, until
that sound stops, and by up to 0.06 s on a Windows host, until the VM's next start.

Most of the 0.12 s is macOS's own driver for the VM's sound device, which hands its sound over in
blocks of 0.085 s. That driver tells macOS a delay of about 2 ms, whatever the host does. Telling
macOS the real one needs a driver of ours in the guest, which we don't have yet. We don't know of a
workaround.

## No sound on an M3 with Linux

An M3's processor counts time at 1 GHz under Linux, and macOS is made for the 24 MHz of a Mac. An
Apple silicon VM used to have no sound there and could be very slow
([issue 426](https://github.com/steelbrain/reims-vgpu/issues/426)). reims-ctl now has macOS count at
24 MHz on such a computer. If your VM is from before that, update reims-ctl, shut the VM down and
start it again: a restart in macOS isn't enough, nor is resuming a suspended VM.

It knows the macOS versions from 14.0 to 27.3.1. On a later one it may not work, and the VM then has
no sound and can be slow, as before: `reims-ctl start` says so, and a newer reims-vgpu may be able
to.

Asking for the time takes a program longer on such a computer, about 0.3 microseconds in our test
instead of 0.02. You would notice it only in a program that asks for the time millions of times a
second.

## A USB audio interface may not play in a VM on a Windows host

On a Windows host, a USB audio interface, sound card or headset that you give a VM with
`reims-ctl usb` can show up in macOS and then lose its sound within a moment, over and over, in every
app. A user reported it with an interface used through UsbDk. We found and fixed several causes in
QEMU, which handled the sound too late. In our tests on a busy Windows computer, an interface made in
software now plays, but its sound still breaks up, at times for seconds. We haven't tried a real
device on a Windows host. On a Linux host, the one device that has played in our tests was made in
software too.

On a Windows host a sound also sometimes doesn't start at all: the app plays, and nothing comes out
of the device. This happens on a computer with nothing else to do, too. macOS gives up on the device
where it takes too long to answer as a sound starts, which it does while the processor runs at a low
speed. Start the sound again; sometimes it takes several tries. We don't have a fix.

If your device's sound breaks up, use it through Windows instead: take it back with `reims-ctl usb
VM --remove DEVICE`, choose it as Windows' sound output, and play through the VM's own sound device.
That sound comes later ([Sound comes after video](#sound-comes-after-video)).

## A recording made in a VM on a busy computer has short gaps

When all of your computer's processors are busy, as during a large build, what an app in a macOS VM
records can have gaps of about 0.01 s, more so while the VM also plays sound.

## Windows can stop a prebuilt archive's programs

The programs in our Windows archive aren't signed, and Windows checks unsigned programs in two ways:

- **SmartScreen** looks at files you downloaded with a browser, and can show "Windows protected your
  PC" when you start one. If you trust the download, choose **More info**, then **Run anyway**.
  [The install command](install.md#install) downloads without a browser, so it's never asked about.
  To avoid the question for a zip, clear Windows' mark on it before you unpack it, in PowerShell:

  ```powershell
  Unblock-File .\reims-vgpu-<version>-windows-x86_64.zip
  ```

- **Smart App Control**, which is on in some installs of Windows 11, blocks an unsigned program that
  Microsoft doesn't know, wherever it came from. It has no exception for a single program, so
  the archive can't run there unless you turn Smart App Control off for the whole PC, in the Windows
  Security app. That lowers your protection against other programs too.

An administrator can also take "Run anyway" away on a work PC. This is what Microsoft says of
[SmartScreen](https://learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation) and
[Smart App Control](https://support.microsoft.com/topic/what-is-smart-app-control-285ea03d-fa88-4d56-882e-6698afdb7003);
we haven't seen either one stop the archive ourselves. If one stops it for you, please tell us which.

## Restarting Windows turns a VM off as if its power were cut

When you restart Windows, sign out or shut it down with a VM's window open, the VM holds Windows
back, and Windows' own screen says "macOS is running in this VM. Cancel, and shut macOS down
first." Cancel there, shut macOS down in its window, then restart Windows. If you go on anyway, the
VM turns off at once, and what was unsaved in it is lost.

A VM without a window (`reims-ctl start NAME --headless`) can't hold Windows back, since Windows
lets only a program with a window do that: it turns off with Windows. Shut it down first with
`reims-ctl stop NAME`. We don't know whether a restart that Windows Update makes by itself waits for
a VM's window, so shut your VMs down before you leave one to install.

## Logging out of Linux, or shutting it down, gives macOS half a minute to shut down

When your Linux session ends with a VM running, reims-ctl asks macOS to shut down, and turns the VM
off if it hasn't after 30 s. Nobody can answer macOS by then, so a document it asks about loses its
unsaved changes. A VM that is paused is turned off at once. So shut macOS down first, or run
`reims-ctl stop NAME`, which waits for it. How much Linux asks before it goes depends on your
session:

- On Reims OS, the menu and the power button name the running VMs and ask you first.
- On sway and other sessions without a desktop of their own, and for a VM started at the computer
  with no desktop, `systemctl poweroff` and `systemctl reboot` are refused while macOS runs. With
  `-i` (`systemctl reboot -i`) they go on. This needs systemd 257 or later.
- On GNOME and MATE, the dialog that logs out, restarts or shuts down says which VM macOS is running
  in. GNOME's goes on by itself when its countdown ends.
- On KDE Plasma's Wayland session, the VM's window asks whether to turn the VM off. Nothing asks for
  a VM with no window (`--headless`).
- On the other desktops, and for a VM you started over SSH while you aren't also logged in at the
  computer, nothing asks you.

A VM that runs in no systemd user scope of its own gets no half minute: a shutdown cuts it off at
once, as if its power were cut. That is a VM started from an SSH login, from a console or from a
desktop started there, as sway often is and as Reims OS's is, unless your user lingers
(`loginctl enable-linger`), and one on a Linux with no systemd user session. `reims-ctl start`
says so as it starts one.

## macOS asks whether a VM may use the Mac's microphone

On a Mac, an Apple silicon VM plays its sound on the Mac's sound output, in stereo, and records from
the Mac's microphone. The first time an app in the VM records, macOS asks whether the program you
started the VM from, such as Terminal, may use the microphone. For a VM that starts at login, the
question names `qemu-system-aarch64`. No VM asks as it starts. Until you answer, and after a No, the
app in the VM records silence and doesn't say so. macOS doesn't ask again. To allow it after a No,
turn on the program that the question named, in System Settings, Privacy & Security, Microphone.
`reims-ctl show` says where a No is the reason. A VM you started over ssh records silence, and macOS
doesn't ask.

macOS can also ask at a VM's first sound, though the VM isn't recording. Some headsets and audio
interfaces are one device to macOS, with a sound output and a microphone, and macOS asks this of other
programs that play to such a device too. You can answer Don't Allow: the VM's sound isn't heard until
you answer, and then it plays either way. With the Mac's own speakers it doesn't ask.

A VM you made before it had sound or a microphone gets them at its next start, unless you turned its
audio off (`reims-ctl set mac --audio false`). We tested the VM's part with macOS 27.3, its sound in
a file and a made-up microphone, and the Mac's part through macOS 26's sound service on virtual
devices, sample by sample. We haven't listened to it on speakers or headphones, nor spoken into a
microphone.

## An emulated Apple silicon VM has no sound

Where QEMU emulates its CPU, as on an x86-64 computer where Rootstock doesn't run it, an
Apple silicon VM has neither a speaker nor a microphone. On Rootstock and on an arm64 Linux host it
has both, and we haven't tried to record there. Prebuilt releases before the nightly of 30 December
2026 and the weekly one of 2 January 2027 have no Rootstock, and emulate every version on x86-64
Linux too.
`reims-ctl show` says what a VM has.

## An Apple silicon VM has no pointer authentication on an x86-64 host

Apple silicon signs the addresses a program keeps in memory and checks them before it uses them, which
makes some attacks on macOS harder. An x86-64 CPU has nothing like it. There an Apple silicon VM runs
the same macOS, on Rootstock and emulated, but its CPU signs nothing and every check passes, because
working out each signature makes a VM slower. On an Apple silicon Mac, in macOS or Linux, a VM uses the
Mac's own pointer authentication.

## On an older Intel processor, a program in an Apple silicon VM may read macOS's own memory

On an Intel processor with the flaw called Meltdown (most from before 2019), a program in an Apple
silicon (arm64) VM that [Rootstock](https://github.com/steelbrain/rootstock) runs may be able to read
memory that belongs to that VM's macOS and not to the program. It can't reach the host or other VMs
this way. Rootstock's log says when a processor doesn't report itself free of the flaw: the file
`logs/qemu.log` in the VM's folder then has a line with "this CPU does not say that it is free of
Meltdown". We know this from how Rootstock works, and haven't tried such an attack.

## An iOS simulator's first start can take several minutes on Rootstock

In an Apple silicon (arm64) VM that [Rootstock](https://github.com/steelbrain/rootstock) runs, the
first start of an iOS simulator can take several minutes.

## On a busy Windows PC, macOS in an Apple silicon VM can stand still

On Windows, while other programs use every core of the PC, macOS can stand still in an Apple silicon
(arm64) VM that [Rootstock](https://github.com/steelbrain/rootstock) runs. It goes on once they leave
a core free. Giving the VM fewer virtual CPUs helps, about a third of the PC's threads. We have seen
this only while macOS starts.

## Safari pages can hang in an emulated Apple silicon VM

Safari draws and plays media in a separate process, and stops that process when it hasn't answered
for three seconds. Where an x86-64 host emulates an Apple silicon VM's CPU, the process can take
longer than that to start. Safari then stops it, sometimes twice in a row, and the page stays empty
or its video never plays.

In one macOS 26 VM this happened on each of the four video pages we opened. On another computer,
Safari played video to the end in such a VM. The time goes to macOS's own work, setting up sound and
starting the process: our driver's part was at most a quarter of a second of the three. Safari has no
setting for the limit. All of this was with QEMU's emulation; we haven't tried it on Rootstock. Loading the page again starts the process anew, but Safari can stop it again,
and we haven't measured how often that helps. Keeping other heavy work off the host's CPU may help
too.

## An online macOS install can fail while your host can't look up names

The online macOS installer looks up Apple's servers again and again: when it opens, when you click
Continue, and about three times a minute while it downloads. In one report, on a Linux host where
Tailscale manages the DNS settings, it stopped with "The recovery server could not be contacted.",
and later with "Failed to download required installer asset."

We got both messages by letting lookups on the host fail. One failed lookup in the middle of
the download made the installer give up and start again from zero, and so did 12 seconds without a
network. A VM now holds such a failure back for up to 30 seconds, so macOS asks again. In our test
the installer then got through 10 to 16 seconds of failed lookups at each of these moments, and
through a minute without a route to Apple's servers. On the host in the report, Tailscale's DNS
server later answered every lookup of an Apple server with an error, where a public one answered.
The host's DNS settings had changed by then, so this may not be what stopped the install.

The installer still stops if lookups fail for longer than 30 seconds. A VM asks one DNS server: on a
Linux host, the first IPv4 one listed in `/etc/resolv.conf`, and never the others on the list. With
Tailscale's DNS on, that is Tailscale's, `100.100.100.100`. A VPN or a filter that always refuses a
name still refuses it to the VM, up to 30 seconds later the first time.

To check that server, put its address in place of `SERVER`:

```sh
dig @SERVER swscan.apple.com
```

If it says `status: SERVFAIL`, the VM can't look the name up either. Mend your host's DNS, or use
another server until macOS has downloaded: `tailscale set --accept-dns=false` turns Tailscale's DNS
off, and `--accept-dns=true` turns it on again.

If an online install fails this way, make the VM with the offline installer. Your host downloads
all of macOS first, and the install then needs no network:

```sh
reims-ctl create mac --macos 26.6.2 --offline
```

## A VM has no shared folder, and your network can't see it

There's no folder that your host and a VM share. To copy files between them, turn on Remote Login
in the guest's Sharing settings and give the VM an SSH port, which works from its next start:

```sh
reims-ctl set mac --ssh-port 2222
scp -P 2222 notes.txt you@127.0.0.1:       # into the VM
scp -P 2222 you@127.0.0.1:notes.txt .      # out of it
```

Without [Bridge](using-reims-ctl.md#bridge-give-a-vm-its-own-address), which takes Linux and a
network cable, a VM is behind your host, the way your computers are behind your router. It
reaches the internet and the machines on your network, but they can't reach it, except at a port you
forward to it. It also can't find them by itself, so printers and file servers don't show up in its
lists, and names that end in `.local` don't work. Use their IP addresses instead. AirPlay over your
network, Handoff, Sidecar and Continuity Camera don't work either, because they find your other
devices the same way. [AirDrop](wireless.md#airdrop), and in macOS 26
[AirPlay to the VM](wireless.md#airplay-to-the-vm), go straight from one device to the other and work
only in some VMs with wireless on.

## Bridge works only on Linux, with a cable

[Bridge](using-reims-ctl.md#bridge-give-a-vm-its-own-address) (`--network bridged`) gives a VM its own
address on your network, as if it were another computer there. It has limits:

- **Not over Wi-Fi.** A Wi-Fi network delivers only to the device that joined it, so a VM with an
  address of its own gets nothing there, and Linux refuses to put a Wi-Fi card on a bridge. A laptop
  needs a network cable or a dock while its VMs with Bridge run.
- **Not on a Mac.** macOS allows it only to root and to programs Apple has approved for it.
- **Not on Windows.** QEMU can do it there only with another project's network driver, and reims-ctl
  installs none.
- **Not with `--wireless`.** reims-ctl refuses the two together. The VM's Wi-Fi card would put a second
  address on your network, which we haven't tried.
- Its SSH port and forwarded ports are kept and not used. The VM has an address of its own instead.
- If you run Docker, its firewall rules can cut VMs with Bridge off your network. `reims-ctl doctor`
  says so where this computer filters its bridges, with the command that lets them through.
- If you change networks while the VM runs, turn its network off and on in System Settings, so that
  macOS asks for a new address.
- We haven't tried backing up an iPhone from a VM with Bridge.

## Apple's iPhone Mirroring doesn't work in a VM

The iPhone Mirroring app opens in an Intel Mac VM, but it says "Unable to Connect to iPhone". Apple
allows it only on Macs with Apple silicon or a T2 chip. The app opens because the VM has the model
of an iMac with a T2 chip, but the VM has no such chip. A user told us of this; we haven't tried to
pair an iPhone with the app ourselves.

## High Performance Screen Sharing works only on some hosts

When you connect to an Apple silicon guest from another Mac, Apple's Screen Sharing app offers a
High Performance type. It needs a Linux host whose GPU encodes HEVC through VA-API, as AMD's and
Intel's do, or a Linux or Windows host with an NVIDIA GPU. So far a contributor has tried it on
three Linux hosts: a PC with a GeForce RTX 4090 D, a laptop with Intel's Iris Xe, which sent only 2
to 5 frames a second of a 3024x1890 display, and an Arm board with a CIX P1, which sent 3 to 10 of a
4K one. We haven't tried it ourselves, and nobody has with an AMD GPU or on Windows yet. It doesn't
work on a Mac, nor on Windows with another GPU, where it may connect and show a black window. Choose
Standard there.

On an NVIDIA or Intel GPU that encodes HEVC in 4:4:4, each pixel you see on the other Mac keeps its
own colour. On any other, as on the AMD GPUs we tried, the colours of small text and thin lines are
a little smeared there.

## An Intel Mac VM's disk can still pause for a moment while macOS writes a lot of new data

While macOS writes several gigabytes, as it does when it installs or downloads something large, the
VM saves what is written to your computer's drive now and then. Reads normally go on meanwhile: on a
VM's disk alone, without macOS, on a Linux host's NVMe SSD, none waited longer than 0.08 seconds in
four runs of 8 GB each. Seldom, where macOS writes very much at just the wrong moment, a read can
still wait until a save is done, which took up to 1.6 seconds there. Nothing is lost, and the VM goes
on by itself.

On a drive slower than macOS writes, such as a hard disk or a small SSD, a large copy or install in
the VM runs at the drive's own speed after its first moments. The VM holds macOS back there on
purpose: macOS restarts by itself if its disk takes too long to save.

If the VM's disk file is on a slow drive or a network drive, a window can also stand still for
seconds while an app is copied or starts, because macOS waits for its own writes to reach the disk.
The rest of the desktop usually goes on. Put the VM's disk on an SSD in the computer. A window can
stand still for other reasons too: if the disk is the cause, the VM's log (`logs/qemu.log` in its
folder and in a bug report) has a line "disk 'disk' was slow" for that time ("disk 'root' was slow"
in an arm64 VM).

If the computer's drive doesn't answer at all, macOS restarts with a kernel panic after 43 seconds
("nvme: ... Command timeout."). On a Linux or Windows host, the VM waits instead. After 25 seconds it stands
still, with its clock and its sound, and its window's title and `reims-ctl list` say so. Once the
drive answers, macOS goes on where it was. A connection to a server can be lost if the server gives
up first. To turn the VM off while it waits, use `reims-ctl stop NAME --force`, which loses unsaved
work. On Linux, a kernel of version 5.16 or later is needed.

## Your Wi-Fi and Bluetooth in a VM have limits

With wireless on, a VM uses your computer's own Wi-Fi and Bluetooth ([Wi-Fi and Bluetooth in a
VM](wireless.md)):

- It works on Linux hosts. On Windows hosts, guests can have Wi-Fi but no Bluetooth, and
  we've tried it on [one real network with one card](wireless.md#on-a-windows-host). On a Mac, a VM
  has no Wi-Fi card.
- On a Windows host, a failed Wi-Fi join from macOS once left the PC's own Wi-Fi unable to find
  networks, on a Broadcom card with a driver from 2022. Turning Wi-Fi off and on in Settings didn't
  help; disabling the Wi-Fi adapter in Device Manager and enabling it again did.
- On a Windows host whose location setting is off, the guest finds no Wi-Fi networks and can't join
  one ([what to turn on](wireless.md#on-a-windows-host)).
- Wi-Fi works in [certain macOS releases](wireless.md#which-macos-has-wi-fi) only. In any other,
  such as macOS 27.2.1 or the 27.4 beta, the guest shows no Wi-Fi, and stays online over its wired network. If you
  update macOS to a release this reims-vgpu doesn't know yet, the guest has Wi-Fi again once you
  update reims-vgpu and restart the VM.
- If you give an Intel Mac VM to someone else, the Wi-Fi networks it knows go with it. macOS keeps
  them on the VM's disk and also in its firmware's variables, the file `OVMF_VARS.fd` in the VM's
  folder. So a VM that gets a new disk can still know them, and join them by itself.
- Apple silicon guests have no Bluetooth, for now. Their Wi-Fi has been tried on an emulated
  processor only, not yet on an arm64 computer.
- The Bluetooth sharing service of an earlier reims-vgpu could leave your computer without its own
  Bluetooth adapter when it ended, about 5 minutes after the last VM with wireless was off: your
  Bluetooth settings then show none. `reims-ctl bluetooth-sharing install` renews the service, which
  no longer does that, and brings the adapter back.
- The VM shares your computer's Wi-Fi connection. If your computer joined the network, switch
  networks on your computer. The guest follows it. If the guest joined the network, switching or
  disconnecting in the guest also switches or disconnects your computer.
- macOS leaves your computer's network by itself at times: as you log in or wake the guest, when you
  save another network, on a slow VM as you turn Wi-Fi on, and 3 seconds after sound on Bluetooth
  headphones ends. Wi-Fi comes back by
  itself, mostly within 1 to 3 seconds, but connections can break. When macOS leaves several times in
  a row, each wait is longer, up to 30 seconds. After a usual login that makes about 10 seconds in
  all, and more on a busy or slow computer. The guest uses its wired network meanwhile. When you
  disconnect from that network yourself, it comes back in the same way. To stay off it, turn Wi-Fi off
  in the guest.
- When you disconnect from Wi-Fi on your computer, the guest's Wi-Fi disconnects too, and the guest
  can't join any network. Join one on your computer again, or turn Wi-Fi off and on in the guest. A
  connection that was only lost comes back by itself.
- Your computer saves a network you join in the guest, and may join it by itself later.
- Networks that ask for a user name and password aren't in the guest's list. Join one on your
  computer, and the guest uses it too.
- In macOS 15 and older the guest can't join a network that uses WPA3 only. Networks that offer WPA2
  and WPA3 work. Join a WPA3-only one on your computer instead, and the guest uses it too. The same
  goes for networks on 6 GHz alone, which don't offer WPA2. These releases show them as 5 GHz ones.
- On a Linux host whose NetworkManager runs its Wi-Fi on iwd, macOS 15 and older can't join a new
  network that offers WPA3, also beside WPA2 ([why](wireless.md)). Join it on your computer instead.
  In a reims-vgpu from before December 25, 2026, the guest can join no new network there at all.
- In macOS 11, System Information doesn't show the network's name and channel.
- On some Wi-Fi cards your computer's connection drops for about 7 seconds when the guest looks for
  networks. We saw it on a computer with a MediaTek MT7921 card. After such a drop, and as long as
  your computer stays on Wi-Fi, the guest leaves the card alone for 10 minutes, and for longer after
  each further drop, up to 4 hours. On other cards it looks once a minute at most. In between, the
  guest shows the networks your computer already knew, so one that has just appeared can be missing
  for that long. If even rare drops bother you, turn Wi-Fi off in the guest: it then looks for no
  networks, and stays online over its wired network.
- While the guest is on a Wi-Fi network, its wired network shows as unplugged. It comes back about
  5 seconds after the guest leaves Wi-Fi.
- For about 5 seconds after your computer moves between access points of one network, the guest can't
  join a different network.
- We've tried Wi-Fi in macOS 11 to 14 and 27 with simulated networks only, not with real ones, and without
  your computer's 6 GHz connection. The same goes for some things in the later releases: in macOS 26
  joining a WPA3-only network and one on 6 GHz, in macOS 15 using your computer's 6 GHz connection,
  and in both staying connected while your computer moves between access points of one network.
- Bluetooth turns on in macOS 11.7.11, 12.7.6, 13.7.8, 14.8.9, 14.8.10, 15.7.9, 15.8.2, 15.8.5,
  26.6.2 and 26.7.2, the releases we tried it in. We've paired devices only in macOS 13.7.8, 15.8.2
  and 26.7.2, and haven't tried a mouse or headset from a shop yet. In macOS 26.7.2, a second Linux computer
  played a mouse over real Bluetooth: it moved the guest's pointer, and connected again by itself
  after the Bluetooth sharing service had stopped and come back. In macOS 15.8.2 and 26.7.2 we've
  also paired a simulated mouse and a simulated headset, without a radio, and in macOS 13.7.8 a
  simulated mouse. In macOS 26.7.2 both connected again after the guest restarted, without pairing
  them again. We haven't listened to sound over Bluetooth.
- While Bluetooth is switched off on your computer, the guest finds no Bluetooth devices. Switch it
  on there.
- The guest can connect to Bluetooth devices you paired with your computer, such as headphones,
  speakers or a phone, without asking you again. When you switch such a device on, it connects to
  whichever of the two used it last, and to your computer while the VM is off. Turn wireless on only
  for VMs you trust.
- The guest can't connect to a Bluetooth device that your computer has connected. Disconnect it there
  first.
- You can't connect an iPhone from its own Bluetooth list. When you tap the VM there, it says that
  the VM isn't supported. People report the same with real Macs.
- The guest's Bluetooth devices stop working while your computer's Bluetooth adapter is off or
  unplugged, and while you install the Bluetooth sharing service again. macOS shows Bluetooth as on
  meanwhile. They come back by themselves, often within seconds and at most about 5 minutes after
  the adapter or the service is back. To have them back sooner, turn Bluetooth off and on in the
  guest. You don't have to pair them again.
- If you put a Bluetooth device into pairing mode and pair it in the guest, you have to pair it with
  your computer again before your computer can use it.
- A Bluetooth device you paired only in the guest waits for that VM. To use it on your computer,
  connect or pair it there.
- The VM's Bluetooth adapter has your computer's Bluetooth address. When your computer gets another
  Bluetooth adapter, macOS forgets the devices you paired in the VM, and you pair them again.
- If your computer has two Bluetooth adapters and you unplug the one in use while a VM runs, the
  VM's Bluetooth finds no devices until that adapter is back, which can take 6 minutes to show. To
  use the other adapter, shut the VM down and start it again: macOS then forgets the devices you
  paired in the VM.
- AirDrop works only on Intel Mac guests, on Linux hosts whose Wi-Fi card can do it, and for one VM
  at a time. In macOS 12.7.6, 13.7.8, 14.8.9 and 14.8.10, a VM received files from a macOS 26 VM,
  but couldn't send it any ([AirDrop](wireless.md#airdrop)). `reims-ctl show` says whether a VM has
  it. The guest has to be discoverable by Everyone, unless it has an Apple Account.
- Sharing a card with the computer's own Wi-Fi connection is limited to the Intel AX200
  (`iwlmvm`) on channel 6 at 20 MHz or channel 149 at 20 or 80 MHz. At 80 MHz the primary
  must be 149 and the driver must allow starting transmissions on all four channels.
  AirDrop stays off beside other connections and hotspots.
  Run `reims-ctl bluetooth-sharing install` to renew the services after updating.
  See [AirDrop](wireless.md#airdrop) for the limits and the setup with Ethernet.
- With a MediaTek Wi-Fi card, AirDrop and AirPlay in a VM are off for now, whether your computer
  uses the card or not. That's any card whose driver's name begins with `mt76` or `mt79`, such as
  `mt7921e`, USB adapters included. In our test such a card stopped as the computer joined a network
  while AirDrop's link was on the card. It held up the computer's network, and didn't work again even
  after the computer was restarted. We don't know yet why. `reims-ctl show` says so for your card. If
  you installed AirDrop's service before, update `reims-ctl`: VMs you start then no longer use the
  earlier service. A VM that runs meanwhile does, so shut it down first.
- Changing networks can interrupt a transfer. If the new connection can share the card,
  or the card becomes free again, allow up to three minutes for AirDrop to return and
  send the file again.
- If AirDrop's service is from a nightly before 26 December 2026, your computer could lose its Wi-Fi
  as the service was installed and as a VM started. Update `reims-ctl`: VMs you start then no longer
  use that service. A VM that runs meanwhile does, so shut it down, or renew the service with
  `reims-ctl bluetooth-sharing install`. If your card stopped or lost the connection once, AirDrop
  stays off for that card. `reims-ctl bluetooth-sharing remove` takes the service out, and the one
  that shares your Bluetooth with it.
- While the VM sends or receives a file by AirDrop on a 5 GHz channel, a device that uses only
  2.4 GHz for AirDrop can't find the VM. It can again a few seconds after the transfer.
- In macOS 14, another device can appear in the VM's AirDrop right after it sent the VM a file. If
  you send a file to it then, macOS shows no error, but nothing arrives. To get a file out of such a
  VM, run `reims-ctl receive mac ~/from-mac`: macOS gets an empty disk named OUTBOX. Copy the file to
  it, eject it and run the command again, which saves the file on your computer. From there you can
  send it to the other device.

## Some disk files don't get smaller when you delete files in macOS

A VM's disk file grows as macOS writes to it. Space you free in macOS goes back to the host while
the VM runs: on Linux and Mac hosts, and on Windows hosts where the VM is on an NTFS or ReFS drive.
In our tests, an Intel Mac VM gave a Linux host back 4 GiB for a 4 GiB file deleted in macOS, and a
Windows host 8 GiB for an 8 GiB file, within a minute; the VM's disk was no slower meanwhile. An
Apple silicon VM gave a Mac and a Linux host back 2 GiB for a 2 GiB file; we haven't tried one on a
Windows host. The file's size as listed stays the same; what it takes on your disk
shrinks (`du` on Linux and on a Mac, "Size on disk" in the file's properties on Windows).

A VM you made with an older reims-ctl can still hold the space of all you had deleted in it. Once
you've updated, shut the VM down and start it: macOS gives that space back by itself as it starts,
and there is nothing to click. In our test on a Linux host, a disk file of 73.8 GiB took 22.5 GiB
less by the time the desktop showed. On a Windows host, one of 4.6 GiB took 3.7 GiB less within a
minute of the desktop showing.

A disk with snapshots gives back less: a snapshot keeps the space of what it holds until you delete
it. On macOS 11, a start stops giving space back after 10 seconds, so a large disk whose files are
in many pieces can need a few starts.

The file keeps the space where the drive it's on can't hold a file with holes in it, as an exFAT
drive can't, and where the disk image is in qcow2's older version 2 format, which reims-ctl never
makes but you may have brought in. macOS writes new files over the space it freed, so the file grows
to about the most the guest has held at once, and no further. In our test, a new 4 GiB file took
only 0.1 GiB more on the host, written over space macOS had freed.

When you start an Intel Mac VM, reims-ctl checks whether its disk file takes at least twice the
space its data needs. If it does, the start copies the disk into a new, smaller file and puts it in
place of the old one before macOS boots. While it copies, the start says so and shows how far it has
got; then it tells you how much space that gave back and starts the VM. It copies only where the
drive with the VM has twice the disk's data free, so the drive never fills while it copies; with
less, the start says how much it needs and goes on without copying. A disk with snapshots is left as
it is, since the copy would lose them, and the start tells you that too. We haven't run this on a
Windows host yet.

## VMs made before NVMe became the default move their disk to NVMe

New Intel Mac VMs have their disk on NVMe. In our tests it did small random reads 1.7 to 2.9
times as fast as SATA, and small random writes 2.9 to 3.7 times as fast. A VM made earlier moves
its disk from SATA to NVMe by itself the next time you start it, and the start tells you it did.
If the VM still has an installer attached, its disk stays on SATA until you eject the installer,
and moves at the start after that.

To keep a VM on SATA, or to move it back after the move:

```sh
reims-ctl set mac --disk-controller ahci
```

A VM set to SATA stays on SATA. You can also pick the disk controller in the VM's edit form. If
an older reims-ctl saves the VM's settings, it forgets the SATA choice, and the VM moves to NVMe
again at its next start with this one.

## QEMU uses more memory than you gave the VM

Graphics memory that the guest and the GPU share comes from the host, on top of the VM's RAM.
QEMU takes it as the guest's apps need it, and keeps 64 MiB of it spare so the guest doesn't wait
when it asks for more. When the guest lets go of some, QEMU gives it back once it has gone unused
for 5 seconds. On a computer with integrated graphics, the rest of the guest's graphics memory
comes from the host's RAM too, and in our tests a VM used up to 2.5 GiB for graphics beyond its own
RAM. An app that asks for more can take more, so leave your host at least that much beyond what you
give the VM. If that would leave your computer less than 2 GB, the VM's start tells you.

The VM's own RAM isn't given back while the VM runs, even when macOS frees it. On a Linux host QEMU
holds all of it from the start. On a Windows host it takes all of it within seconds of the start, or,
once only a quarter of the computer's memory is free, what macOS has used so far; on a Mac it holds
all that macOS has used so far. Shut the VM down to get it back.

## Linux can end a VM when memory runs short

When your programs need more memory than the computer has, Linux ends one of them, and a VM is often
the largest. The VM then stops as if its power were cut, and what you hadn't saved in it is lost. The
app says so on the VM's page, and so do `reims-ctl show NAME` and `reims-ctl list`. Close programs
before you start the VM again, or lower **Memory** in its settings.

reims-ctl asks Linux to end the VM last. Some systems don't follow that, as when systemd-oomd watches
all of your programs as one group.

## An app can pause when it asks for a lot of graphics memory at once

When an app in the guest asks for more graphics memory at once than QEMU has spare, the host's GPU
driver has to allocate that much, and the app waits until it's done. Other apps in the guest don't
wait for it. On an RTX 2080, an app that asked for 547 MiB waited 271.5 ms, and 139.5 ms of that
was the driver's allocation. On a Radeon RX 550, an app waited 65 ms, 64.4 ms of it the driver's.
We measured these before a change to how QEMU handles such a request, and we'll update them once
we've measured again. The driver's part stays either way. We don't know of a workaround yet.

## A program that needs nearly all of the VM's memory for its GPU work gets an error

Every buffer of an OpenCL program, and many a large one of other programs, such as a language model
that runs on the GPU, keeps its full size of the VM's memory for as long as the program holds it. A
buffer that would leave the rest of macOS less than 768 MB isn't made, and the program shows an
error or ends, where it would stop the whole VM. In a VM of 8 GB, that is after about 6 GB of
buffers, and in one of 4 GB after about 2 GB. Give the VM more memory to run the program (Shut Down,
then the VM's edit form). To see whether this happened since the VM started, run this in the guest's
Terminal:

```sh
/usr/bin/log show --last boot --predicate 'eventMessage CONTAINS "makes no buffer over"'
```

The host's memory can run short too. Where a program lays a buffer over a file it reads, as many a
language model's weights are, QEMU keeps a copy of the buffer in the host's memory, on top of the
VM's RAM. A buffer of 16 MB or more isn't made where its copy would leave the host less than 2 GB
and a sixteenth of its memory. Nor is it where the VM's GPU would have less than 1 GB left of what
it may use of the host's memory, which is at most as much as the VM's RAM. The VM's log then has a
line with `gets no buffer`, which says how much the host or the VM's GPU had left. If it names the
host, close programs on the host or give the VM less memory. If it names the VM's GPU, give the VM
more memory. Then start the program again.

## Live Text finds no text on an Apple silicon guest running macOS 27

On an Apple silicon (arm64) guest running macOS 27, you can't select or copy the text in a photo or
a screenshot. Live Text finds none, and an app that reads text with macOS's accurate recognition
gets none either, without an error. macOS 27 on Apple silicon runs that recognition only on a Neural
Engine, which our virtual machines don't have. We saw this on macOS 27.0.1 and 27.2.1. On Apple
silicon guests with macOS 14.6.1, 15.6.1 and 26.6.2, and on an Intel Mac guest with 26.7.2, it reads
the text.

## Some textures are missing on an Apple silicon guest with an NVIDIA or AMD GPU

On an Apple silicon (arm64) guest, things can be black or missing in an app that draws in 3D. Such
apps can bring their textures in compressed formats that Apple's GPUs read, such as ASTC and ETC2,
and NVIDIA's and AMD's graphics cards can't read them.

The weekly release of January 2 (2027-01-02.25b83da) and newer ones unpack most of them: ETC2
textures, and ASTC ones with 8 bits a color, flat, 3D or on cubes, which apps use for skies and
reflections. To get it, run `reims-ctl update`, then shut the VM down and start it again. In Maps on
macOS 27.3, two buildings in Berlin that were all black from close up in the map view on an NVIDIA
RTX 2080 are drawn in full with it, and an AMD Radeon 780M draws them in full too. An unpacked
texture takes several times the memory on your graphics card, so an app with many of them fills the
card sooner. PVRTC textures, and ASTC ones in HDR, are unpacked from the nightly release of January 3
on. To get that before the next weekly release, run `reims-ctl update --channel nightly`.

A game made with Godot and exported for Apple silicon alone carries ETC2 textures, so with an older
release it can start with textures missing. One exported for both kinds of Mac, as Godot's export
does by default, carries textures every graphics card reads.

## A Godot game's 3D objects can be black at its first start on an NVIDIA GPU

On an Apple silicon (arm64) guest with an NVIDIA GPU, objects in a game made with Godot can be drawn
all black the first time you start it, and stay black until you quit it. Quit the game and start it
again: in our tests its second start drew them right. We saw this on an RTX 2080 with a small 3D
scene of our own in Godot 4.8's Forward+ renderer, and not with its Mobile renderer or in the game
Thrive.

## A Cycles render on the GPU never starts in Blender 3.6

With an AMD or Intel GPU, a render with Cycles on the graphics card in Blender 3.6 waits for ever
instead of starting. This happens with the nightly builds from December 25 to December 28, and with
the weekly release of December 28 (2026-12-28.5b25cbd). The weekly release of December 22 doesn't
have the problem. We haven't tried those builds with an NVIDIA GPU, so you may see it there too.

With an AMD GPU, the nightly release of December 29 (2026-12-29.18e7a27) fixes it. We rendered a
scene with the fix on a Radeon 780M. The weekly release of January 2 has it too: run
`reims-ctl update`, then shut the VM down and start it again. The first GPU render of a scene prepares
Blender's GPU programs and can take several minutes to begin, longer while your computer is busy.
Later renders of that scene start much sooner, also after you quit Blender and open it again. If you
stay on an affected build, render on the processor: in Blender's Render Properties, set "Device" to
"CPU".

With an Intel GPU, render on the processor with every build. When we last tried a GPU render, in
November on an Iris Xe under Linux, the host's graphics driver needed more memory to prepare most of
Blender's largest GPU programs than we let it take. We haven't tried on an Intel GPU since.

## Blender's Cycles can't render on the GPU on an Apple silicon guest

On an Apple silicon (arm64) guest on a Linux or Windows computer, Blender's Preferences > System
lists no graphics card for Cycles, and its renders run on the processor. Blender for Apple silicon
renders only on GPUs that have Apple's name, and the guest's GPU has the name of your card. We saw
this with Blender 5.3.1 on a Radeon 780M and an RTX 2080. Blender's window and its Solid view do
draw on the card. To render with Cycles on an AMD card, use an Intel (x86-64) guest and Blender 3.6,
as above.

## An app that computes on the GPU could show garbage or hang on an Intel or AMD GPU

On a Linux host with an Intel or AMD GPU, an app that uses the GPU to compute, and not only to draw,
could hang in a VM, or show garbage or things in the wrong place, the same way each time. The cause
is in Mesa, the host's graphics driver, from 26.2.0 to 26.2.6 and in 26.3.0. Where a program
multiplies numbers and the result can be too large for 32 bits, those versions can leave out a check
the program makes on it. NVIDIA GPUs aren't affected.

Builds from December 30 on write such a multiplication in a form that keeps the check, the weekly
release of January 2 among them. To get one, run `reims-ctl update`, then shut the VM down and start
it again. If you stay on an older build, update Mesa to 26.2.7 or a newer 26.2 version, or to 26.3.1
or newer.

We found this with small test programs on an Intel GPU, and for AMD GPUs by reading the code that
Mesa makes of them. Nobody has reported it from a real app. If an app still does this with a newer
build, please tell us.

## Some OpenGL games could run very slowly

Someone reported that RuneLite's 117 HD plugin doesn't draw properly in a VM. Their log shows our
virtual GPU refusing two pairs of the plugin's shaders because their parts passed each other values
of different types, such as a whole number that the next part reads as a fraction. OpenGL on a real
Mac accepts that. When our GPU refused it, macOS drew the scene on the processor instead of your
GPU.

We drew a test scene of 540,000 vertices with such a mismatch on a Radeon 780M, in two versions. A
frame took 0.6 to 0.7 seconds, and in one version the colours came out wrong. Builds from
December 25 on draw both on the GPU, with the right colours, in about 1.5 ms a frame, as long as
the same scene takes without the mismatch.

Update reims-ctl, then shut the VM down and start it again. We haven't run the plugin itself, so if
it's still slow or wrong with such a build, please tell us, with the log.

A game that uses a tessellation shader and a geometry shader together still has its shapes worked
out on the processor. macOS does that on a real Mac too.

## Xonotic waits for your GPU at High effects and above

At its High, Ultra and Ultimate effects, Xonotic runs slower in a VM than on your computer itself,
most of all in crowded scenes. The game fades the glow around a light by how much of the light you
can see, and it asks your GPU that for each light. On Linux the GPU can use the answer itself, and the
game goes on. macOS's OpenGL has no way to do that, so the game stops in the middle of each frame
until the GPU has finished drawing what came before. It would do the same on a real Mac.

To turn it off, open Settings in the game, then Effects, and clear "Fade coronas according to
visibility". That works at once. At the Low, Medium and Normal effects it's already off.

The lights still glow. The game then works out by itself whether something solid in the map is
between you and the light, and shows the whole glow or none of it. So the glow doesn't shine through
walls, but it appears and disappears at once instead of fading at an edge, and a player who walks in
front of a light doesn't hide its glow.

We played the game's own timed demo in a VM on Linux with a Radeon RX 7900 XTX, at 1920x1080 and
Ultra effects:

| | with the fading | without it |
|---|---|---|
| the whole demo | 4.9 ms a frame | 4.0 ms a frame |
| its eight slowest scenes | 10.9 ms a frame | 6.4 ms a frame |

## In OpenGL, the corners of shapes drawn as points are one pixel wide

Builds from December 25 on draw OpenGL apps in an Intel Mac guest with less work for your processor,
where your GPU's driver can do it. An app that draws shapes as points with `glPolygonMode` and
`GL_POINT` then gets one pixel for each corner, and `glPointSize` doesn't change that. Points an app
draws as points keep their size.

With an AMD GPU on Linux, a shader that asks which side of a shape it draws (`gl_FrontFacing`) is
told "the front" for both sides of shapes drawn as points or lines, because of a fault in the GPU's
driver, Mesa.

## Ray tracing and Apple GPU features are off in a VM

Programs in a VM can't use Metal's ray tracing, or the features Metal has only on Apple's own GPUs,
because our virtual GPU reports neither. So a 3D renderer or a game may leave such an option out, or
say that it needs Apple silicon, even in an Apple silicon guest, and no setting of yours changes
that.

## An Apple silicon guest has no Night Shift and no True Tone

macOS itself leaves both out in an Apple silicon VM. We checked that on macOS 27.0.1. An app that
warms or dims the screen with the display's gamma works, tested on macOS 14.6.1, 15.6.1, 26.6.2 and
27.3.

## The VM's picture stands still

The first time an app draws something new, your GPU's driver builds the programs for it, and the
picture can stand still meanwhile while sound goes on. It comes back by itself, most often within
seconds; after an update of your GPU's driver it can take longer. Where the VM can't go on by
itself, its window says why: your disk is full, or the GPU has stopped.

In release 2026-12-22.6f5b0c8 and older ones, an Intel Mac guest can also freeze for good when its
display changes size, for example as you resize the window: turn the VM off with
`reims-ctl stop NAME --force` and run `reims-ctl update`.

On Linux and Windows the window has the whole keyboard, so in full screen it can look as if your
computer hangs. It doesn't: **Ctrl+Alt+Super** (**Ctrl+Alt+Win** on Windows) gives your computer its
shortcuts back, so Alt+Tab works again, and **Ctrl+Alt+Enter** leaves full screen. Once the picture
has waited for three seconds, or the VM can't go on, the window says so in its title and lets go of
the keyboard and the mouse by itself, until the picture moves again.

If the picture doesn't come back within a few minutes, run `reims-ctl report` with the VM's name
before you stop the VM, and send us the zip it makes. Tell us whether sound went on, whether the
pointer moved, and whether the VM was in full screen.

## The whole screen of an Apple silicon guest turns black while a protected video plays

Copy-protected video, such as the films and trailers in Apple's TV app, doesn't play in the VM: our
virtual display protects nothing, so the VM shows none of the picture. On an Apple silicon guest the
whole screen is black meanwhile, not only the video. macOS itself still runs.

Opening TV is enough, as its home page starts trailers by itself, about half a minute after you open
it. The screen comes back for a moment between them. Press **Command+Q** to quit TV, which works
without seeing it, or close its window with **Command+W**: the screen is back within seconds and
stays. We tried both on macOS 27.3. On an Intel Mac guest with macOS 26.7.2 only the trailer stayed
dark, and the rest of the screen showed as ever.

In builds up to 2 January 2027, TV logs you out instead, about 15 seconds after it opens, and again
after each login, because macOS reopens the apps you had open. To get out of that, type your
password at the login window, hold **Shift**, press Return, and keep Shift down until the Dock is
there: macOS then opens none of them. Update with `reims-ctl update` before you open TV again.

## An Apple silicon guest looks frozen while its display sleeps

When macOS turns the display off in an Apple silicon guest, after its idle time or for the power
button, the VM's window keeps the last picture: nothing moves and the clock stands still. The guest
itself still runs. macOS doesn't tell our virtual GPU of the sleep there, so the window can't go
dark as an Intel Mac guest's does.

Press a key or move the mouse in the window, as you would on a Mac. We haven't yet checked that this
brings the picture back in an Apple silicon guest. To keep the display from sleeping, open System
Settings in the guest, then Lock Screen, and set the time after which the display turns off to
Never, or run `sudo pmset -a displaysleep 0` in its Terminal.

## An Apple silicon guest on macOS 14 can miss a resize

If the window's size changes again within about a third of a second, as in a quick drag of its edge,
or right after a game leaves full screen, macOS 14 can keep the old mode or show everything at twice
the size. We haven't tested macOS 15 for it, which takes a new size the same way. Resize the window
once more and macOS follows it. macOS 26 and 27 don't have this.

## You can't add a display to a running Apple silicon VM

An Apple silicon guest counts its displays once, as it starts. So `reims-ctl displays --connect` and
`--disconnect` work only on an Intel Mac VM, and refuse on an Apple silicon one. To add or remove a
display, stop the VM, change its number of displays in reims-ctl and start it again. Restarting
macOS from its Apple menu isn't enough.

## On macOS 12, a program that compiles an MPSGraph network can hang

MPSGraph is Apple's framework for machine learning. A program can compile a network ahead with an
optimization level, and at level 1, Apple's default, MPSGraph may also use the CPU and the Neural
Engine. On a macOS 12.7.6 guest, one of our tests hung there: a small network of half-precision
numbers. The same test with another name for the GPU stopped with "ANE compilation failed!", so we
think MPSGraph looks for a Neural Engine, which our virtual machines don't have. The same network
ran at level 0, when it was run without compiling it first, in full precision at level 1, and at
level 1 on macOS 13.7.8. We haven't checked whether a real Mac without a Neural Engine does the same.

If you write the program, compile with `MPSGraphOptimizationLevel0`, or use macOS 13 or later.

## macOS 13 installed with the offline installer doesn't reach the desktop

This is fixed for new VMs. A VM installed by an older reims-ctl keeps the problem until you repair it:
one by release 2026-12-22.6f5b0c8 or an earlier one, or by a nightly up to 25 December 2026.

With those, macOS 13 from the offline installer (`--macos 13.7.8 --offline`, or Offline in the
create form) installs, but it can't make your account's home folder. Setup Assistant takes your name
and password and then stays on Select Your Time Zone. After a restart, the login window takes your
password and shows only a spinner. macOS's own installer marks the top of the disk as protected, and
macOS then refuses new folders in Users and in Volumes, so discs, disk images and files you send
don't show up in Finder either. We saw all this on macOS 13.7.8. With the online installer, which is
the default, macOS 13 makes the home folder.

Before you make a new VM, run `reims-ctl update`. An offline installer you already downloaded is
mended as you create the VM, with no new download.

You can repair an installed VM, and keep the account you made:

1. Shut it down, with Shut Down in the login window or `reims-ctl stop NAME`.
2. Run `reims-ctl update-opencore NAME --boot-selection`, and start the VM. A row of disks comes up
   for a few seconds: pick Recovery 13.7.8 with the arrow keys and press Return.
3. In Recovery, open Terminal from the Utilities menu, and run this, with your disk's name in place
   of Macintosh HD if you gave it another:

   ```sh
   cd "/Volumes/Macintosh HD - Data" && chflags norestricted . Applications Library Users Volumes private cores home mnt opt sw
   ```

4. Run `reboot`, wait for the login window and log in. macOS makes your home folder now, asks the
   rest of its questions and shows the desktop.

To start without that row of disks again, shut the VM down and run
`reims-ctl update-opencore NAME --boot-selection false`.

Updating macOS doesn't repair it: the folders were still protected after an update to macOS 26.7.5.
macOS 11, 12, 14, 15 and 26 don't have this problem when installed the same way.

## A macOS debug kernel may not start on an AMD host

On a Linux or Windows host whose CPU has AVX-512, such as a Zen 4 Ryzen, `reims-ctl` turns on AVX-512's
registers for the threads of a macOS VM's apps. Apps still see no AVX-512, but the CPU runs their
code faster: on a Ryzen 7 8745H, a CPU benchmark's scores went up about 10%. macOS's usual kernels
work with this. A DEVELOPMENT or DEBUG kernel, from a Kernel Debug Kit, checks at startup that the
saved registers take as much room as on Intel's CPUs. On AMD's they take less, so the check fails
and the kernel stops; on Intel's it passes. We found this in the kernel's source and haven't
started one this way.

To start such a kernel, turn this off for that VM. In its `vm.toml`
(`~/.local/share/reims-ctl/vms/NAME/vm.toml` unless you made it elsewhere), add
`,x-avx512-xstate=off` to the end of `cpu_flags`, under `[q35]`:

```toml
cpu_flags = "+ssse3,+sse4.2,+popcnt,+avx,+aes,+xsave,+xsaveopt,check,x-avx512-xstate=off"
```

## A guest rate that doesn't divide your screen's rate judders

When a VM's window is borderless, the Mac inside it can run at your screen's refresh rate or at
lower rates your screen offers. A rate that doesn't divide your screen's rate evenly judders a
little: at 50 Hz on a 120 Hz screen, each frame stays up for two or three of the screen's
refreshes in turn. Rates that divide it, such as 60 Hz on a 120 Hz screen, don't.

## Animations can run late on an Intel integrated GPU

On a Linux host with an Intel Iris Xe Graphics (Core i9-13900H), a web page that animates once per
display refresh shows about 30% of its frames a refresh late, because under the host's default
power policy its CPU runs the guest's and the host's graphics work at about 1.3 GHz, too slow to
finish each frame within one refresh.

## macOS's own screen recording misses some frames of a 60 fps animation

In a VM with a 60 Hz display, a recording made with macOS's own screen recorder leaves out about 3%
of the frames of a 60 fps animation. They go missing one at a time, about twice a second, so smooth
motion in the file makes a small jump there. The VM's window shows every frame. macOS takes a
picture for the recording every 17.2 ms on average, while the display shows a new one every 16.7 ms.
We measured this on macOS 26.7.2 in an Intel Mac VM, on an AMD Radeon 780M under Linux.

## The pointer can move differently while the guest shares its screen

When a game hides the mouse cursor while its window has the keyboard and your pointer is over the
guest's picture, the window hands the game your mouse's own movement instead of your host's
pointer. Some apps hide the cursor too when they
record or share the screen, and draw it into the picture themselves. On an Intel (x86-64) macOS
guest we've checked two of them: macOS's own screen recording, whose hidden cursor the window
tells apart from a game's, so the pointer stays normal, and Screen Sharing, which doesn't hide the
cursor. A game you play while macOS records the screen gets the normal pointer too, so it may not
turn its camera with your mouse until the recording stops. On an Apple silicon (arm64) guest,
macOS's own screen recording hides the cursor and draws it into the picture (checked on macOS 26),
and the window can't tell that hide from a game's: while it records, the pointer works the way it
does for games. It moves by your mouse's own movement and the guest's mouse settings, and can't
move on to another of the VM's displays. We haven't checked other apps that record or share the
screen.

If the pointer switches while the guest's screen is shared or recorded, press the release chord
once (Ctrl+Alt+Super, Ctrl+Alt+Win on Windows, or ⌃⌥⌘ on a Mac). The pointer then stays normal
until macOS shows its cursor again, which it does when the recording or share stops, even if you
switch to another window and back meanwhile.

## A very fast mouse can turn a game's camera further in an emulated VM

When a game holds the pointer in a VM whose CPU QEMU emulates, such as an Apple silicon VM on
Windows, macOS gets a very fast mouse's movement in at most about 250 steps a second. macOS moves the
pointer further for a larger step, so with a mouse that reports 1000 times a second the camera may
turn up to about twice as far for the same movement. Without this, clicks in a game reached our test VM
up to 18 seconds late. If the camera turns too far, lower the mouse sensitivity in the game.

## A very large pointer stops growing on an Intel Mac guest at a 2x size

On an Intel (x86-64) macOS guest at a 2x (HiDPI) display size, macOS's pointer grows to about twice
its normal size and no further, however large you set it in macOS's Accessibility settings: past
that it keeps the last size it had. macOS's published display code takes no pointer image larger
than 256 pixels, and at 2x the larger sizes need more. If you need a larger pointer, choose a 1x
display size in macOS's Displays settings: there it grew to four times its size. We checked this on
macOS 26.7.2, at 3840x2160 for 2x and at 1920x1080 for 1x.

On an Apple silicon guest the pointer grows to its full size at 2x too, as macOS draws a large one
itself. We checked that on macOS 27.3, at 3840x2160.

## On Sway and older KDE, the VM's window is a native Wayland one now

Some Wayland desktops, Sway and older versions of KDE Plasma among them, lack a feature named
fifo-v1, and the VM's window used to open through XWayland there. Where the graphics driver can always
show the newest frame (MAILBOX or FIFO_LATEST_READY), it now opens as a native Wayland window, so
touchpad gestures reach the guest. We've tried that on Sway, not yet on KDE. If the window causes
trouble on your desktop, `reims-ctl set <vm> --env SDL_VIDEO_DRIVER=x11` brings the old one back from
the VM's next start.

## Touchpad gestures don't reach the guest from every host

On Windows 11, a precision touchpad's two-finger gestures reach a macOS guest as they would
from a Mac's own trackpad: pages stretch and coast, you zoom by pinching and turn by twisting, and a
sideways swipe goes back and forward in Safari. The guest's Trackpad settings apply. While
the VM's window has the keyboard, gestures of three and four fingers go to macOS too, for Mission
Control and spaces; press Ctrl+Alt+Win and they are Windows' again, like its shortcuts. This needs a
Windows 11 with Microsoft's touchpad calls for apps. We checked it on 26H2, with touchpad input that
Windows can simulate, not yet with a real touchpad. On an older Windows a touchpad only scrolls the
guest, and pages stop at their edge.

On Linux, a touchpad scrolls an x86-64 guest by as far as your fingers move. Under Wayland, and in an
X11 session whose touchpad uses the libinput driver, the guest also learns when a swipe begins and
ends, so pages stretch past their edge and spring back, and they coast on when you lift your fingers.
We haven't tried the X11 part with a real touchpad yet. With another X11 touchpad driver, and where
the VM's window goes through XWayland, scrolling stops as you lift your fingers, and pages stop at
their edge.

Once you've scrolled or pinched over the window since the guest started, more gestures reach the guest
as a trackpad's:
- swiping sideways with two fingers, to go back and forward in Safari and Chrome, where the guest learns
  when a swipe begins and ends;
- pinching, to zoom, under Wayland and on an X server that reports it, and under Wayland twisting, to turn;
- swiping with three and four fingers, for Mission Control and spaces, under Wayland alone, while the
  VM's window has the keyboard, and where the desktop passes these on to apps. GNOME and KDE Plasma act
  on them themselves, and the guest gets none there.

These work in our tests on Sway, with simulated touchpad input. In one user's VM with macOS 15.8.5,
scrolling worked and none of the others did. They worked once that VM was updated to macOS 26.7.5,
on the same laptop. We don't know why: with macOS 15.8.5 they work here. macOS 14 and 15 also miss some
pinches in our tests, a sixth to a third of them, and 26 misses none. If gestures don't work on
macOS 26, run `reims-ctl set <vm> --logs`, restart the VM, try each gesture over the window, and send
us what `reims-ctl report <vm>` makes: its log says where each gesture went. A pinch reaches only the app in
front, so click its window first. Where a sideways swipe doesn't go back or forward, use the browser's
buttons, or Command-[ and Command-].

An Apple silicon (arm64) guest on a Linux host takes the same gestures, and its pages stretch and coast
with them too. On a Mac host it coasts and stretches, and you zoom by pinching
and turn by twisting, and a sideways swipe goes back and forward in Safari, once two fingers have
rested on the trackpad over the window since the guest started. We haven't tried the Mac's pinch, twist
and sideways swipe with a real trackpad yet.

Where the guest learns no more than the distance, the VM's window tells a touchpad from a mouse wheel
by its steps: a wheel turns by whole lines, and fingers move by parts of one. If every step of a swipe
is a whole number of lines, the guest takes it for a wheel and speeds it up, so the page goes much
further than your fingers. Most swipes have a step that isn't, and scroll as they should.

## Boot arguments and `csrutil` changes don't last on an Intel Mac guest

`sudo nvram boot-args=...` in macOS and `csrutil disable` in Recovery are undone at the next
start. The VM's boot loader, OpenCore, sets both values again each time: boot arguments of its
own, and System Integrity Protection on. No `reims-ctl` setting changes the boot arguments.

To turn System Integrity Protection off, shut the VM down and run
`reims-ctl update-opencore NAME --sip off`. It's off from the VM's next start, and stays off, also
when `reims-ctl` is updated, until you run the command with `--sip on`. While it's off, macOS no
longer protects its own files and processes from programs with administrator rights, malware among
them. The command makes the VM a new OpenCore image, so other changes you made in the old one by
hand are gone; a `csr-active-config` you put there yourself is kept unless you give `--sip`.

The command is for an Apple silicon guest too, where it makes no image, only sets the VM's setting,
and you needn't shut the VM down first. `csrutil status` in that guest still says `enabled` while the
protection is off ([using-reims-ctl.md](using-reims-ctl.md) says how to check it).

## Text your host composes doesn't reach the guest

The VM's window works like a keyboard plugged into the guest. Each key you press reaches the guest
as the key in that place on the keyboard, and the guest's own keyboard layout decides which
character it types. Text that your host puts together doesn't reach the guest: what a host input
method makes of your keys (for Chinese, Japanese or Korean, say), dictation, and on Windows,
characters a program sends as text instead of as key presses (`VK_PACKET` input).

To type Chinese, Japanese or Korean, add an input source in the guest's keyboard settings and pick
it from the input menu in the guest's menu bar. The guest then composes the text itself, with its
own candidate window.

## Capturing a program's Metal work can ask for a password

The first time you capture a program's Metal work to a `.gputrace` file in a macOS 26 guest, macOS
can show a window titled "Developer Tools Access", which asks for an administrator's password. We
saw it on macOS 26.7.2, and not on 15.8.2 or 11.7.11. It comes from macOS, not from your VM. Apple's
manual page for `DevToolsSecurity` describes the same question on a Mac, the first time in a login
session that a developer tool examines a program.

Answer it before you go on. Until you do, the captured program can wait, and so can other programs
you built yourself: in our tests they didn't start at all while the window was open. Once it was
answered, they started and the capture was saved.

To stop macOS from asking, run this once in the guest, from an administrator's account:

```sh
sudo DevToolsSecurity -enable
```

macOS didn't ask for a program signed with the `com.apple.security.get-task-allow` entitlement, which
Xcode adds to debug builds.

## A Metal capture can miss indirect draws

When you open a `.gputrace` captured in a guest, draws from an indirect command buffer can be
missing, if its commands were encoded before the capture started. The capture copies those commands
and asks the guest's GPU driver what each copy holds, which the driver can't tell it yet. What your
program shows on the screen isn't affected. To get those draws in the capture, encode the indirect
commands again in the frames you capture.

## macOS 12 and 13 in an Intel Mac VM start their Bluetooth service over and over

In an Intel Mac VM without wireless, the Bluetooth service of macOS 12 and 13, bluetoothd, looks for
the chip of the Mac it takes itself to run on. It gives up after about 30 seconds and quits, and
macOS starts it again, for as long as the guest runs. macOS shows Bluetooth as off. We've seen this on
macOS 12.7.4 and 13.7.8.

macOS 14, 15 and 26 no longer do it, as we tell their service that it runs in a VM. The service of 12
and 13 doesn't ask. On macOS 26 the restarts now and then ended in a kernel panic that names
bluetoothd, and macOS restarted. We know of no such panic on macOS 12 or 13.

## Newer macOS in an Intel Mac VM doesn't use a Bluetooth adapter given to it as a USB device

macOS in an Intel Mac VM has Bluetooth where you turn wireless on for the VM ([Wi-Fi and Bluetooth in
a VM](wireless.md)), which works on Linux hosts for now. Given a Bluetooth adapter as a USB device
instead, macOS 13.7.8, 14.8.9, 15.7.9 and 26.7.2 don't use it. macOS 11.7.10 does. `reims-ctl usb
NAME --remove` takes the adapter away. We've tried it with the adapter QEMU emulates, not with one
from a shop, and not on macOS 12.

## The GPU has stopped

If the VM's picture stands still and its window's title says "the GPU has stopped, the VM runs on",
the host's GPU driver gave up on the GPU's work and took the GPU away from the VM. Drivers do this
when a piece of work runs too long, after 2 seconds on AMD and on Windows, or when the GPU has a
fault. A fault in our own work can cause it, and so can another program on the host.

Long work of a program in the guest can cause it too. macOS lets a program give the GPU many seconds
of work at once. From the nightly release of January 3 on, our virtual GPU hands such work to the
driver in parts of about a tenth of a second. That makes such a stop much rarer, but doesn't prevent
it in these cases:

- a program that draws and now and then also does long calculations in the same command queue. We
  judge how long the next work takes by the whole queue, so after many short pieces of work a long one
  can still go to the driver whole;
- one shader run that takes over 2 seconds by itself, where it draws or where the GPU itself works
  out how much it has to do (an indirect dispatch);
- the first runs of a new and very slow compute shader, as we don't know yet how long it takes. It
  goes in parts of 64 runs until then, which is too much if each takes more than about 30
  milliseconds. It stays at 64 in a program that makes a new command queue for each piece of work, or
  whose long work always waits for an event first;
- a shader that suddenly takes many times longer than before at the same size, because of the data it
  works on.

On a Mac host, all work goes in parts of 64 runs, because the driver there doesn't say how long work
took.

macOS runs on without a picture: its disk, network and sound still work, but nothing is drawn in
the VM any more. `reims-ctl stop NAME` shuts macOS down, and `reims-ctl start NAME` brings the
picture back. If macOS restarts instead, the VM stops at that moment, because it would come up with
no picture: reims-ctl shows `stopped: reims-vgpu: fatal: platform call the device's reset: the
host's GPU stopped before macOS restarted, ...`. Start it again. Nothing is lost by that stop, as
macOS had already shut down.

If it happens again, send us QEMU's log and tell us what the VM was doing.

If it happens at every start, you can still reach macOS and your files without your GPU. Stop the VM
and move it to QEMU's own VMware SVGA display:

```sh
reims-ctl set NAME --graphics vmware-svga
```

macOS then draws on the processor, so it's slow, and it has one display. It also isn't offered its
own updates, from macOS 13 on (see "An Intel Mac VM on vmware-svga isn't offered macOS updates").
`--graphics reims-vgpu` moves the VM back. This is for Intel Mac VMs only. We've started macOS 26.7.2
on this display on Linux and Windows hosts.

## A stuck GPU closes the VM when it restarts

When a VM restarts, reims-vgpu first waits for the host's GPU to finish the work the guest gave it
before the restart, so none of that work writes into the restarted guest's memory. Usually that
takes a few milliseconds. While it waits, the VM is frozen: its window doesn't change and the guest
doesn't respond. If it waits more than 2 seconds, reims-ctl shows that the VM's restart is waiting
for the GPU, and how many pieces of work are left.

It keeps waiting as long as the GPU keeps finishing that work, up to 10 minutes. If 30 seconds go by
without the GPU finishing any of it, we treat the GPU as stuck: the VM's window closes, the VM
stops, and reims-ctl shows `stopped: reims-vgpu: fatal: platform call the device's reset: the GPU
had not run the work committed before the reset: ...`, with where QEMU's log is. A single piece of
GPU work that runs longer than 30 seconds, on a driver that never stops it, ends the same way.
The AMD and Intel drivers we test stop hung work well before that (AMD's after 2 seconds, Intel's
within 25), so there this only happens on a GPU no driver recovered. On a Mac it may not be stopped
at all: see "Graphics work that never ends isn't stopped", under "On a Mac". Start the VM again. If
it happens again, send us QEMU's log.

## Updating your graphics driver while a VM runs can make heavy GPU work in it fail

A running VM keeps the graphics driver it started with. If you update the driver on your host in the
meantime, heavy GPU work that a program in the VM asks for the first time can fail. Once that has
happened, `reims-ctl show` usually tells you: shut the VM down and start it again.

## A program's change to memory it shares with the GPU can be lost, in a very rare case

A program can let the GPU use a part of its own memory. On some computers, a few bytes of that memory
are written back a moment after they were read while this is set up. If another thread of the program
changes the same bytes in just that moment, usually a few milliseconds, its change is lost. You could
then see a wrong spot in a picture. We have seen no program run into it, and there is nothing you need
to do. Where we can, the VM's CPUs stand still for that moment, so that nothing can be lost.

| Your VM | Can a change be lost? |
|---|---|
| On Linux with an AMD or NVIDIA graphics card, or AMD's integrated graphics | We have seen no case |
| On Linux with Intel's integrated graphics | Only while a program makes a texture over memory in more than 1,024 pieces, which is rare, or over any memory if you have no access to `/dev/udmabuf` |
| An Intel (x86-64) VM on Windows, or any VM on a Mac | No, its CPUs stand still. Only if your computer is so busy that they can't be stopped in time |
| An Apple silicon VM on Windows, on Rootstock | No, its CPUs stand still. Only if your computer is so busy that they can't be stopped in time |
| An Apple silicon VM on Windows, emulated | Yes, in rare cases, while a program gives memory to the GPU: its CPUs can't be stopped there |

If you want to know whether it could have happened in your VM, look for `guest-not-held` or
`guest-holds-ran-out` in QEMU's log.

## Programs in one VM aren't kept apart from each other on the GPU

On a real Mac, a program's GPU work can't reach another program's GPU memory. In a VM it can: all of
the VM's programs share one GPU device on your computer. A program whose shader uses a memory address
that isn't its own, by mistake or on purpose, can read or change what another program in the same VM
keeps on the GPU, whichever user of that macOS runs it. Ordinary use doesn't do this: each program
gets addresses of its own, and a new buffer is cleared before the program gets it.

It stays inside the VM: another VM, or a program on your computer, has a GPU device of its own. So run
a program you don't trust in a VM of its own, not beside your other work in the same one. We know this
from how reims-vgpu works, and haven't tried such an attack.

## A shader can still reach memory an app freed, for a few seconds

If an app frees a buffer but keeps its GPU address, a shader that uses that address afterwards can
still reach the buffer's old memory for up to about 12 seconds, even after macOS has given that
memory to something else in the guest. On a real Mac, that use faults instead. This happens because
reims-vgpu keeps the host's mapping of that memory for a while after the guest lets it go: setting it
up again each time the guest reused it made scrolling stutter on an Intel integrated GPU. The memory
it can reach is the same VM's own, never the host's or another VM's.

## A VM in a very long folder can't be shut down gently right after an update

On Linux and macOS, a VM whose folder path is long enough that the folder's path plus
`/qmp.sock` comes to 100 bytes or more (the default folders are far shorter) gets its control
socket in a new place, so if such a VM is still running from before you update,
`reims-ctl stop` can't ask it to shut down. It says so and leaves the VM running: shut macOS down
from its Apple menu.

## A VM on a network share must be used from one computer at a time

If you keep a VM's folder on a network share that two computers reach, reims-ctl on one of them
doesn't see that the VM runs on the other: it calls the VM stopped, and a start or a snapshot there
can spoil the VM that runs. Shut the VM down on one computer before you use it on the other. This
is about one VM's folder; different VMs on the same share are fine.

## Deleting a VM can delete a disk that a VM on an unattached drive uses

If a VM's folder is on a drive you mount at a path of your own, such as `/data`, attach that drive
before you delete another VM with its files: without it, reims-ctl can't see that the VM may use a
disk in the folder it deletes, and that disk would be lost.

## Some VMs can't be suspended

`reims-ctl suspend` works on Linux with an AMD or Intel GPU: for Intel Mac guests with KVM, and for
arm64 guests on an x86-64 computer. Where it can't save a VM it says why,
and the VM runs on as it was. These are the usual cases:

- **An NVIDIA GPU.** Its driver can't give a VM its graphics memory back where it was.
- **An app is recording or playing a video that a suspend can't save.** A video that plays or is
  paused is saved with the VM and plays on when it comes back, and so is macOS 26's screen saver.
  What we can't save yet is video that an app encodes on your GPU, as when it records the screen or
  exports a movie: end that, or quit the app, and suspend again. A video can also run for more than
  64 MiB without a picture that a player can start at. That's rare: close it, and suspend again.
- **On an Intel GPU, an app lets the GPU work on its own memory.** Intel's driver puts that memory
  at another address when the VM comes back. That's fine as long as only we know the address, but an
  app can ask for it, or run a shader that keeps it. Quit that app and suspend again. If you don't
  know which one it is, quit your apps one by one, or shut the VM down.
- **An app keeps GPU commands that each choose their own shaders.** Metal calls them an indirect
  command buffer, and a game or a 3D app can use one. reims-ctl then says that an app uses graphics
  memory that a suspend can't save: quit that app and suspend again.
- **The VM runs on VMware SVGA**, set with `--graphics vmware-svga`. Only a VM with reims-vgpu's own
  graphics can be suspended.
- **The VM has one of your disks:** a whole disk of the host's, or a USB disk. Take it back first.
- **The VM has your Wi-Fi or Bluetooth.** Their connections can't be saved. Shut the VM down instead,
  or turn wireless off with `reims-ctl set mac --wireless false`, start it again and suspend it then.
- **The VM still has its installer.** Once macOS is installed, eject it with `reims-ctl eject`, then
  stop the VM and start it again: the installer goes at that start.
- **The disc of files you sent it is in.** Eject the disc named Files in macOS, then suspend again.

A VM set to `--disk-controller virtio` could be suspended but not brought back, up to the version of
24 December 2026: QEMU ended at each start. A VM keeps the version it was suspended with, so an
update doesn't bring back one you suspended before it. `reims-ctl start NAME --discard-suspended`
boots it fresh, which loses what was unsaved in its open apps. Shut a running one down once after
you update, and suspend it only then. New VMs have their disk on NVMe, which this didn't touch.

A suspended VM comes back only on the GPU and graphics driver it was suspended on, so start it again
before you update the driver. On an Intel GPU, another build of the same driver version can count as
an update too. The driver that decodes video is often a package of its own (VA-API's): if you remove
it, or one takes its place that can't decode what an app has open, the VM doesn't come back until you
put it back.

While a VM is suspended, its files have to stay as they are. If another of your VMs uses the same
disk, OpenCore image or firmware variables, reims-ctl won't start that VM, or take, restore or
delete a snapshot that changes them, and it says which VM to bring back first. If that VM's
`vm.toml` can't be read, put it right first, or take the VM off the list with `reims-ctl delete NAME
--keep-files`, which gives up what was unsaved in its open apps.

## Intel apps don't run in an Apple silicon guest

Rosetta is Apple's translator, which runs Intel apps on Apple silicon. In an Apple silicon (arm64)
guest it can be installed, but it doesn't work: an Intel app is stopped as it opens, and macOS says
that it can't be opened. Apps built for Apple silicon, or for both, run as usual. macOS offers
Rosetta the first time you open an Intel app. You can choose "Not Now" there.

While it runs a translated app, macOS keeps two of Intel's processor flags in a register that
Apple's processors have and that a VM doesn't get. macOS doesn't check for it first, so Rosetta's
own install used to crash the guest's kernel. reims-ctl now starts each such VM with a change that
keeps the kernel from running Rosetta, so the guest stays up. Letting Intel apps run without the
register would give them wrong results without a word. We checked this with macOS 27.0.1 in the
guest, on an M3 Max.

## An Apple silicon VM's disk can't be larger than 2840 GiB

When you make an Apple silicon (arm64) VM, its disk can be at most 2840 GiB, about 2.8 TiB. If you
ask for more, `reims-ctl create` refuses before it downloads anything. The part of reims-vgpu that
writes macOS onto a new disk doesn't yet lay out a larger one the way macOS expects. The disk file
takes only what macOS has written to it, whatever size you pick. Intel Mac VMs don't have this
limit: macOS's own installer formats their disks.

## An Intel Mac VM needs a reims-ctl update before macOS offers its own

If an older reims-ctl made your Intel Mac VM, macOS gets offered its updates only after you run
`reims-ctl update`, shut the VM down and start it again: a restart inside macOS isn't enough, nor is
resuming a suspended VM. Before you install one, shut the VM down and run `reims-ctl snapshot take
NAME`, as only a snapshot, not a suspend, lets you go back to the macOS you had.

We've installed updates this way on macOS 14, 15 and 26, and gone from macOS 13.7.8 and 15.8.2 to
26.7.5, which Software Update offers there as the next macOS. After the step to macOS 26, macOS
restarts and shows a progress bar for about ten minutes, so leave the VM running until it's done.
After an update, macOS may ask for your password and a few questions, among them your Apple Account,
which you can skip: choose Other Sign-In Options, then Sign in Later in Settings.

## An Intel Mac VM on vmware-svga isn't offered macOS updates

On an x86-64 VM with `--graphics vmware-svga`, Software Update offers Safari's updates but none of
macOS itself from macOS 13 on, and doesn't say that any are missing. VMs on reims-vgpu's own
graphics get them, because the driver that reims-ctl adds to such a VM tells Software Update that
it runs in a VM. We don't know of a way to update a vmware-svga VM in place, other than to switch
it to reims-vgpu's graphics.

## An Apple silicon VM needs a reims-ctl update before you can sign in to an Apple Account

With a reims-ctl older than the weekly release of January 2, 2027 (2027-01-02.25b83da), signing in
to an Apple Account in an Apple silicon VM fails: with the nightly of the same day,
2027-01-02.8e181f9, after macOS asked for your password, where its log has `AAAbsintheError=-44006`,
and with an older one already before that. Run `reims-ctl update`, shut the VM down and start it
again: a restart inside macOS isn't enough, nor is resuming a suspended VM. You don't need to
install macOS again.

We have tested the two steps that failed, which needs no account, and not a whole sign-in, which needs
one. So a later step may still fail. Messages, FaceTime and push notifications aren't tested either,
and may not work.

macOS's push service refuses the serial number of a VM that a reims-ctl from before January 2, 2027
made (seen on macOS 14.6.1 and 27.3), and takes that of a newer one. An update changes no VM's number.
`reims-ctl set NAME --serial new` does, for a VM that you then shut down and start again, and prints
the old number and how to set it back. macOS and the apps in it then take the VM for another Mac, so
an app whose licence is tied to the serial number may ask for it again. macOS 27.3 itself asked for
nothing when we tried it, and kept its settings and its keychain. We don't know yet whether Messages
and FaceTime work with the new number, or what happens to an account that is signed in already.

## An Apple silicon VM can't update macOS from inside

Software Update in an Apple silicon (arm64) VM offers newer releases of macOS, but doesn't install
them. We tried macOS 26.7.5 and 27.3.1 in a macOS 26.6.2 VM: both stopped before their download with
"Failed to personalize the software update. Please try again." Trying again doesn't help. The VM is
not harmed: it stays on its macOS and starts as before. An update has to change the file that lets
the VM start, and `reims-ctl create` sets the VM up to refuse that, because the change would leave a
VM that no longer starts. Safari's updates do install.

So that macOS doesn't try by itself, choose "Only Download Automatically" on Setup Assistant's
"Update Mac Automatically" page, because "Continue" there turns automatic updates on. In a VM that
is already set up, open System Settings, then General, Software Update and Automatic Updates, and
turn all of them off.

To move to a newer macOS, shut the VM down and run `reims-ctl upgrade NAME`. It downloads the new
macOS from Apple, about 25 GB, and puts it around the VM's files, apps, users and settings. The VM
as it was becomes a snapshot, such as "before macOS 27.3.1", and `reims-ctl snapshot restore` goes
back to it. That deletes every file made since the upgrade, so first copy out of the VM those you
want to keep. The first start after the upgrade takes about a minute longer, as macOS brings its own
files on the disk to the new version. An upgrade that fails or is stopped leaves the VM as it was.

It needs about 58 GB free, the download among them, and says so before it downloads where there is
less; a disk that can't copy a file without writing it again, such as one with ext4, needs the VM's
own size more. We have upgraded VMs to 27.3.1 from macOS 26.6.2 on a Mac, and from 27.2.1 on Linux,
once, in a VM without an Apple Account. From 15.6.1 we ran the upgrade on Linux, and started the
upgraded VM on a Mac. We have not tried it on Windows. For any other pair of versions it says that we
have not tried it, and asks. It refuses, before the download:

- a VM with FileVault on. Turn it off in System Settings, under Privacy & Security, wait until the
  disk is decrypted, and shut the VM down.
- a macOS 14 VM: upgrades from macOS 14 don't work yet, as macOS 14 lays its disk out in a way the
  upgrade doesn't know. Make a new VM with `reims-ctl create`, and copy your files over to it.
- a VM whose macOS was not shut down, but ended with the VM. Start it, and shut macOS down from its
  Apple menu.
- a VM whose macOS keeps snapshots of its own disk, as Time Machine does. Delete them in Terminal
  with `tmutil deletelocalsnapshots /`.
- a VM made of one you had in UTM (`create --disk Mac.utm`). Update that one in UTM, and
  [make a new VM of it](using-reims-ctl.md#from-a-vm-you-have-in-utm).

It takes the releases that Apple offers as an IPSW, which are fewer than Software Update's: of macOS
26, the last is 26.6.2, so 26.7.5 is out of its reach.

Our display driver shows a picture only on releases it knows, macOS 14 to 27.3, so `reims-ctl
create` and `reims-ctl upgrade` refuse a newer one. For a macOS newer than 27.3, run `reims-ctl
update` first: until then `--ipsw latest` takes the newest one it knows, and tells you that a newer
one is out.

## On a Mac

### You need macOS 26 or later to run VMs

On a Mac, reims-vgpu runs on Mesa's KosmicKrisp Vulkan driver, in the build Homebrew makes of it for
macOS 26 and later. On a Mac running macOS 15 or earlier VMs don't start: QEMU finds no GPU it can
use and stops. The prebuilt archive carries the driver. Building from source,
`scripts/install-ctl.sh` installs Homebrew's `mesa` for you on macOS 26 and later, and tells you
when your Mac's macOS is too old. We've booted arm64
macOS 27.0.1 to its desktop this way on an M3 Max.

### Graphics work that never ends isn't stopped

If an app in the VM gives a Mac's GPU work that never ends, the VM's screen stands still, and the
GPU stays fully busy, which can slow the Mac's other apps. Closing the VM doesn't stop the work: if
it doesn't end by itself, restart the Mac. We've seen this once, on one Mac with Mesa 26.3.2, after
Blender 5.3.1's 3D view was switched to Material Preview. For now, don't switch to Material Preview
or Rendered in Blender 5.1 or later in a VM on a Mac.

### macOS may ask whether the VM can reach your local network

A guest reaches the machines on your network through QEMU, so your Mac may ask whether QEMU, or the
app you started the VM from, can find devices on your local network. If you don't allow it, the
guest may reach the internet but not your file server or your router's page. You can change the
answer in System Settings, under Privacy & Security, then Local Network. We haven't tried this yet.

### Shapes drawn as a wireframe are filled

Where an app asks for the edges of its shapes alone, as a wireframe view in a 3D app can, you see
the shapes filled. Mesa's driver for the Mac can't draw them as edges.

### Opening apps copies more than on Linux

On a Mac, the guest's memory reaches the GPU through its address on the host. That way of sharing
memory can't hand the GPU an image's bytes as they are, so we copy them. Most of the copying happens
while apps open. On our M3 Max, we copied from about a quarter of a 1080p frame's bytes to about one
and a half frames' worth while apps opened, and under 1% of a frame's bytes during steady
animation. Windows hosts share the guest's memory the same way, so this applies there too, though
we've only measured it on a Mac. Linux hosts share it another way, and we're building support
there for using an image's bytes in place.
