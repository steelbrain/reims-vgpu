//! The QEMU command line a VM runs: one [`Invocation`], which `start` runs and `command`
//! prints as a script, so a printed script runs the VM as reims-ctl does, which on Linux
//! runs it in a systemd user scope of its own ([`crate::runtime::launch`]).
//!
//! Every VM gets:
//! - on reims-vgpu's own device, the library's window for each of its displays: `-display none`
//!   with `REIMS_VGPU_WINDOW` unset, never a window of QEMU's own; a headless start
//!   (`reims-ctl start --headless`, [`Ctx::headless`]) gives it `0`, which keeps the device
//!   headless, each display offering the guest the resolution as its mode;
//! - a QMP socket (`-qmp`), through which reims-ctl stops the VM;
//! - QEMU's trace of each ask to shut the VM down, with its cause, in QEMU's log
//!   ([`SHUTDOWN_TRACE`]), which tells why a stopped VM stopped
//!   ([`crate::runtime::stopped`]);
//! - QEMU's pid file;
//! - user networking with virtio-net, an optional SSH port forward, and the host ports it
//!   forwards into the guest ([`crate::vm::Forward`]); with networking off,
//!   `-nic none`, without which QEMU gives the machine its default NIC on user networking (on
//!   q35 an e1000e in the first free slot, 1, where the root port's address is), and on
//!   vmapple the VM's card still, on no backend ([`nic`]);
//! - on an x86-64 VM with wireless on, the host's Wi-Fi and Bluetooth, each where the host has it
//!   ([`crate::wireless`]): a Wi-Fi card at slot 28, on the network card's user networking, and a
//!   USB Bluetooth adapter on a controller of its own at slot 29;
//! - two virtio sound devices on the host's audio backend, which x86-64 macOS's AppleVirtIOSound
//!   drives (docs/qemu.md, "x86-64 macOS guests: audio"): one with an output stream alone, since
//!   the Media Source players of Apple's browser fail without an output device, and one with an
//!   input stream alone, so a recording starts the guest's input whether or not an output plays
//!   (on one device with both, the guest starts the input with each output and stops reading it,
//!   and a recording made while an output plays gets nothing); and an ICH9 Intel HDA
//!   controller with a line-out codec on that backend, for OpenCore's boot chime: its AudioDxe
//!   drives HDA, not virtio sound, and x86-64 macOS 26 has no HDA driver, so the guest's only
//!   output is the virtio device;
//! - the library's log (`REIMS_VGPU_LOG`) in QEMU's, whose lines have their times: with logs on at
//!   their level, with the serial console; with logs off its warnings, its GPU's name, how
//!   its window presents, the size of what it shows and the rate it refreshes at, its check of
//!   NVIDIA's video, the first times a game took the pointer, the host's battery and whether
//!   macOS's driver was told of it, and what its Wi-Fi card and Bluetooth adapter did
//!   ([`LOGS_OFF`]).
//!
//! On Windows the machine runs on WHPX, the Windows Hypervisor Platform, and its RAM is shared
//! memory of QEMU's RAM backend (`memory-backend-ram,share=on`), which reims-vgpu's QEMU makes a
//! pagefile-backed section there, as the library needs; the rest of its command line is Linux's.
//!
//! The machine, `q35-x86_64`, follows the command line the x86-64 guests were measured on
//! (docs/qemu.md): RAM as a shared memfd, which the library on Linux requires, allocated whole as
//! QEMU starts (`prealloc`), by as many threads as the host has CPUs (`prealloc-threads`), so no
//! guest-RAM fault runs on a vCPU: where the host backs shmem with transparent huge pages, such a
//! fault allocates a huge page, compacting memory for it under the process's mmap lock, and
//! stalled vCPUs for up to 1.8 s, the others queued behind it ("Linux hosts: guest RAM resident
//! from the start" there); the keyboard and
//! tablet on a qemu-xhci controller, since on ICH9's EHCI the guest stops re-arming a device's
//! interrupt transfers under GPU load and its input freezes, with the host's USB devices the VM's
//! settings give it beside them ([`crate::usb`]); the host's whole disks its settings give it, on
//! the free AHCI ports ([`crate::disks`]); Q35's built-in unused SATA controller disabled
//! (`sata=off`) and fixed PCI addresses (an `ich9-ahci` controller at slot 2 when SATA is needed
//! by OpenCore, the installer, an AHCI/virtio system disk, or host disks, and omitted on pure-NVMe
//! VMs without installer or host disks, where OpenCore attaches over NVMe at slot 11; on NVMe, the
//! system disk's controller at slot 10, and on virtio, its virtio-blk device at slot 6,
//! [`DiskController`]); `isa-applesmc` with Apple's SMC
//! key, [`OSK`]; VMX in the guest's CPU where the host's KVM offers it, for the guest's own VMs;
//! `dump-guest-core=off`, which leaves guest RAM out of a core dump of QEMU: with it in, a
//! crash's core takes the process tens of seconds to end. QEMU refuses the
//! option where the OS cannot leave memory out of a core (macOS has no `MADV_DONTDUMP`, and
//! QEMU on Windows says "Dumping guest memory cannot be disabled on this host"); and no
//! ACPI S3 (`ICH9-LPC.disable_s3`): a guest in S3 never wakes again with its display. Only PS/2
//! input wakes QEMU from S3, not the USB keyboard and tablet, and QEMU's wake resets every
//! device, where the guest's GPU driver restores none of the device's state, so the display
//! stays dark and WindowServer waits on the GPU for good. Without S3, macOS's sleep stops at a
//! dark wake, from which input wakes the display (docs/qemu.md).
//!
//! The guest's flushes always reach the host's disk, an install's too: the restarts of an install are
//! resets of one QEMU, and so are macOS's own, so a disk that dropped them until QEMU ended
//! (`cache.no-flush=on`) could lose days of work to a host's crash or power cut.
//!
//! A VM's graphics ([`Graphics`]) are one of two, each at slot 4 with the id `gfx`, which the
//! terminal viewer's screendumps name:
//! - reims-vgpu's own GPU device, `reims-graphics-pci`, with the option ROM reims-ctl carries as
//!   its `romfile` ([`Ctx::graphics_rom`], [`crate::prebuilt`]), which the device has no default
//!   for. The guest drives it with the kexts reims-ctl puts in the VM's OpenCore image. Its
//!   BAR 2, the library's region, is 1 GiB below 4 GiB, which macOS gives an address only where
//!   q35 leaves room there, so the machine keeps 1 GiB of RAM below 4 GiB
//!   (`max-ram-below-4g=1G`): with more, the guest's kext finds no region. On an x86-64 VM it
//!   has the four displays the device takes, `displays=4`, the VM's count of them plugged in at
//!   the start, its `connected` ([`crate::vm::Display::qemu_connected`]), which `reims-ctl
//!   displays` changes while the VM runs; the guest's kext sees the others unplugged, and they
//!   scan out in the device's BAR 5. On an arm64 VM it has as many displays as the VM's
//!   settings give, its `displays`, named only above one. Each display opens in a window of
//!   the library's at its size of the resolution ([`crate::vm::Display::qemu_resolution`], the
//!   device's `resolution`: one size for every window, or one for each, comma-separated, each
//!   comma doubled on QEMU's line; 1920x1080 by default) and follows its window's size at the
//!   rate of the host screen the window is on; borderless reaches every window as
//!   `REIMS_VGPU_WINDOW_BORDERLESS`, and the VM's refresh rate, where it has one, as
//!   `REIMS_VGPU_WINDOW_REFRESH_RATE`, its hertz, which every display then offers each size at
//!   alone, at most its screen's rate ([`crate::vm::Display::refresh_rate`]).
//! - QEMU's `vmware-svga` (`graphics = "vmware-svga"`). The library then draws nothing, so the
//!   window's and the GPU's variables are left out, and QEMU's own window, GTK's (`-display
//!   gtk`), shows the display. Where QEMU's environment names no Wayland compositor or X server,
//!   GTK's window would end QEMU as it starts, so it is `-display none` there, and the guest runs
//!   headless, as on the library's window; a headless start is `-display none` too.
//!
//! The arm64 machine, `vmapple-arm64` ([`vmapple`]), is QEMU's `vmapple`, with the command line
//! Ambrosia's boot check boots arm64 guests on (firmware/ambrosia/check-boot.sh, docs/qemu.md
//! "arm64 guests"): Ambrosia's image as its firmware (`-bios`, ambrosia.rs); the VM's auxiliary
//! storage without its header and its disk, each as a pflash drive and as the machine's
//! `vmapple-virtio-blk-pci` of its variant, whose raw disk takes the guest's TRIMs
//! (`discard=unmap`); virtio-net; reims-vgpu's own device,
//! `reims-graphics-pci`, which has no option ROM there; and the configuration bundle reims-ctl
//! carries ([`crate::prebuilt::ambrosia_bundle`]), loaded at 0x120000000, where Ambrosia reads
//! it: its config.plist starts the device's driver module and adds the guest's kexts. In the VM's
//! first boot QEMU ends at the guest's reset (`-no-reboot`) and serves a second QMP socket, on
//! which the start waits for that end ([`crate::first_boot`]). The machine
//! has its own xHCI controller with a keyboard and a tablet, given on Linux the seven ports of an
//! x86-64 VM's below by `-global` (the machine makes the controller itself), and its `uuid` is the
//! VM's ECID, which the tickets of its macOS are bound to. It runs on HVF on a Mac, with the GIC in the kernel, on
//! KVM on arm64 Linux, and on TCG, a thread for each vCPU, on x86-64, where its
//! CPU has no pointer authentication to protect it, unless the QEMU has an accelerator of its own
//! for such a VM ([`crate::engine`]). On
//! Linux its RAM is a shared memfd allocated whole as QEMU starts, and on Windows a
//! pagefile-backed section committed whole then, both as the x86-64 machine's.
//! On a Linux host it takes the host's USB devices as an x86-64 VM does, on that controller's
//! bus (usb.rs); it takes no host disk and no VMware SVGA. With audio on, under all but TCG,
//! it has the same two virtio sound devices as an x86-64 VM, after the GPU, where QEMU puts them,
//! and no HDA: arm64 macOS's AppleVirtIOSound drives them, on vendor/qemu's `virtio-sound-pci`
//! whose capabilities vmapple links in address order, without which macOS 27's virtio transport
//! never starts the device. Under TCG it has none (docs/qemu.md, "arm64 guests: audio"). With
//! wireless on it has the host's Wi-Fi as an x86-64 VM has it, on the card QEMU places after the
//! machine's other PCI devices, and no Bluetooth ([`crate::wireless`]).
//!
//! Each xHCI controller of a VM has seven ports (`p2=7,p3=7`), each taking a USB 2 and a USB 3
//! device, so the host's devices run at their own speeds. Its 14 ports are within the 15 macOS
//! numbers on one controller, and each controller numbers its own. QEMU's default of four would
//! leave two beside the keyboard and the tablet: where a device takes the last free port, QEMU
//! chains a full-speed hub there first (hw/usb/bus.c, `usb_claim_port`), on which a high-speed
//! device does not attach, so one port of each controller stays free. With as many USB 2 ports as
//! USB 3 ones no port is USB 2 alone: QEMU gives a device the first free port, and one freed goes
//! to the back of the line.
//!
//! The x86-64 VM's first controller, `xhci`, has the keyboard, the tablet and four host devices.
//! Given any host device, the VM has more controllers from its start, `xhci1` at slot 9 and on,
//! six devices each, enough to leave [`crate::usb::FREE_AT_START`] ports free for devices given
//! while it runs ([`crate::usb::controllers`]); given none, it has `xhci` alone, as before. On
//! Linux the arm64 VM has the machine's own controller alone, with the same seven ports, the
//! keyboard, the tablet and up to four host devices ([`crate::usb::devices_max`]).

use crate::create::CpuLayout;
use crate::host::{Host, Os, Profile};
use crate::vm::{DISPLAYS_MAX, DiskController, Graphics, UsbDevice, Vm};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// The SMC key `isa-applesmc` gives every x86-64 guest.
pub const OSK: &str = "ourhardworkbythesewordsguardedpleasedontsteal(c)AppleComputerInc";

#[derive(Clone, Debug, PartialEq)]
pub struct Invocation {
    pub program: PathBuf,
    pub args: Vec<String>,
    /// Variables set for QEMU.
    pub env: Vec<(String, String)>,
    /// Variables removed from QEMU's environment.
    pub unset: Vec<String>,
    /// Directories QEMU writes into that a start makes first, and so a VM that has never started
    /// may lack ([`run_dirs`]); the printed script makes them too ([`Invocation::shell_script`]).
    pub dirs: Vec<RunDir>,
}

/// A directory QEMU writes into, which a start makes before it runs QEMU (`runtime::start`'s
/// `prepare_run`).
#[derive(Clone, Debug, PartialEq)]
pub struct RunDir {
    pub path: PathBuf,
    /// Made the user's alone (0700), as a start makes the QMP socket's directory outside the VM's
    /// ([`crate::os::private_dir`]).
    pub private: bool,
}

/// The directories `vm`'s QEMU writes into that a start makes first: with its logs on, the logs
/// directory, which its serial console's log goes in (`-serial file:`), and the QMP socket's
/// where it is outside the VM's directory ([`Vm::qmp_socket_made`]). QEMU makes neither,
/// and ends as it starts where one is missing.
pub fn run_dirs(vm: &Vm) -> Vec<RunDir> {
    let mut dirs = Vec::new();
    if vm.config.logs.enabled {
        dirs.push(RunDir {
            path: vm.logs_dir(),
            private: false,
        });
    }
    let sock = vm.qmp_socket_made();
    if let Some(d) = sock.parent().filter(|d| *d != vm.dir) {
        dirs.push(RunDir {
            path: d.to_path_buf(),
            private: true,
        });
    }
    dirs
}

pub struct Ctx {
    pub host: Host,
    /// The CPUs this process may run on ([`crate::create::host_cpus`]): as many threads
    /// preallocate a Linux VM's RAM as QEMU starts, and the VM gets at most as many vCPUs
    /// ([`crate::create::vm_cpus`]).
    pub host_cpus: u32,
    /// The host's cores, where they are known, by which an x86-64 VM's vCPUs are laid out
    /// ([`crate::create::cpu_layout`]).
    pub host_cores: Option<crate::create::HostCores>,
    pub qemu: PathBuf,
    /// The accelerator of that QEMU's own that runs this arm64 VM on an x86-64 host, where it has one
    /// ([`crate::engine::for_vm`]).
    pub engine: Option<String>,
    /// Where that accelerator keeps what it translates ([`crate::engine::store`]).
    pub engine_store: Option<PathBuf>,
    /// Whether an arm64 VM's tablet holds moves of the pointer ([`TABLET_HOLD_US`]): where its CPU
    /// is emulated ([`crate::engine::emulated`]) and QEMU's tablet can.
    pub tablet_holds: bool,
    /// The audio backend for a VM that names none, decided at the start from what answers on the
    /// host then ([`crate::install::default_audio_backend`]); `none`, never read, for a VM that
    /// names one or has audio off.
    pub audio_backend: String,
    /// The host's sound devices ([`input_apart`], [`sound_note`]).
    pub sound: crate::os::SoundDevices,
    /// The host's pinnable sound devices now, on the VM's audio backend ([`crate::os::pinnable_devices`]):
    /// so a start can see that a pinned microphone or speaker is absent from the host and record
    /// silence or fall to the default rather than another device ([`stream_present`]). Empty with
    /// `missing_tool` where the host can't list them (no pactl), where a pin is then trusted as
    /// given and left to the session manager.
    pub pinnable: crate::os::PinnableDevices,
    /// Whether the host's KVM offers VMX to guests ([`crate::host::kvm_nested_vmx`]).
    pub nested_vmx: bool,
    /// Whether an x86-64 VM on WHPX runs in a partition without nested virtualization
    /// (`-accel whpx,nested-virt=off`), which its guest has no VMX to use: only a VM on KVM gets
    /// `vmx=on`. Set where the QEMU it runs has `whpx-accel`'s `nested-virt`.
    pub whpx_nested_virt_off: bool,
    /// What an x86-64 guest's CPU line names in place of reims-ctl's own model on a host whose
    /// CPU lacks AVX2 ([`crate::host::host_model_without_avx2`]); None on any other host.
    pub model_without_avx2: Option<crate::host::HostModel>,
    /// Whether the guest's CPU lists the AVX-512 state components in CPUID leaf 0xD, QEMU's
    /// `x-avx512-xstate` ([`avx512_xstate`]).
    pub avx512_xstate: bool,
    /// Host cryptographic CPU features absent from [`crate::vm::default_cpu_model`]
    /// ([`crate::host::host_crypto_features`]), emitted as `<feature>=on` when the VM stays on
    /// the default model so a VM's `cpu_flags` can turn any of them off.
    pub cpu_extra_features: Vec<&'static str>,
    /// Whether QEMU takes `-smbios type=17`'s `memory_type`
    /// ([`crate::install::smbios_takes_memory_type`]).
    pub smbios_memory_type: bool,
    /// The memory's SMBIOS Memory Error Correction, `-smbios type=16`'s `error_correction`, as the
    /// presented Mac's RAM has it ([`crate::reims_util::model_memory_error_correction`]); None
    /// where QEMU does not take the option ([`crate::install::smbios_takes_error_correction`]),
    /// or the VM's image presents a Mac whose RAM reims-ctl does not know.
    pub smbios_error_correction: Option<u8>,
    /// The memory array's slots, `-smbios type=17`'s `slots` and `form_factor`, as the presented
    /// Mac has them ([`crate::reims_util::model_memory_slots`]); None where QEMU does not take the
    /// options ([`crate::install::smbios_takes_memory_slots`]), or the VM's image presents a Mac
    /// whose slots reims-ctl does not know.
    pub smbios_memory_slots: Option<u16>,
    /// The host CPU's brand string ([`crate::host::cpu_brand`]), which an x86-64 guest's CPU
    /// gives as its own (`model-id`); None where the host gives none.
    pub cpu_brand: Option<String>,
    /// The kind of the host's keyboard, which the VM's own says it is ([`crate::keyboard`]); None
    /// where QEMU's has no `layout`, and macOS then asks for it at the login.
    pub keyboard: Option<crate::keyboard::Kind>,
    /// Whether QEMU's own window can open ([`crate::host::has_screen`]).
    pub screen: bool,
    /// Whether the start is headless (`reims-ctl start --headless`): it opens no window, and
    /// `reims-ctl view` alone shows the guest's screen ([`headless`]).
    pub headless: bool,
    /// The option ROM of reims-vgpu's own device, which its `romfile` names
    /// ([`crate::prebuilt::graphics_rom`]).
    pub graphics_rom: PathBuf,
    /// The Vulkan driver manifest QEMU's loader is limited to for a VM's GPU named by its IDs
    /// ([`crate::gpu::driver_at_start`]); None where it loads every driver, and for a GPU named by
    /// its manifest alone, which its settings name.
    pub gpu_driver: Option<PathBuf>,
    /// Whether QEMU's loader leaves NVIDIA's own driver out for a VM whose GPU is Automatic
    /// ([`crate::gpu::without_nvidia`]).
    pub without_nvidia: bool,
    /// What an arm64 VM boots on; None for an x86-64 VM.
    pub arm64: Option<Arm64Boot>,
    /// The version in the header of the VM's system disk, where it is a qcow2 image
    /// ([`crate::vm::qcow2_version`]): None for a raw disk or one whose header doesn't read. It
    /// decides whether the disk keeps the clusters the guest TRIMs ([`keeps_trimmed_clusters`]).
    pub disk_qcow2_version: Option<u32>,
    /// Whether the VM's system disk counts its clusters lazily, qcow2's `lazy-refcounts=on`
    /// ([`crate::snapshot::counts_lazily`]).
    pub disk_counts_lazily: bool,
    /// The file QEMU keeps what the guest's starts read of its system disk in, to read it ahead
    /// of the guest at the next ([`crate::runtime::starts`]).
    pub starts: Option<PathBuf>,
    /// The host's Wi-Fi and Bluetooth a VM with wireless on is given at this start
    /// ([`crate::wireless::given`]).
    pub wireless: crate::wireless::Given,
    /// The bridge a bridged VM's card is on ([`crate::bridge::named`]).
    pub bridge: String,
    /// The host's camera the guest is given at this start ([`crate::webcam::given`]).
    pub webcam: Option<UsbDevice>,
    /// The file the VM's Bluetooth adapter has its address from
    /// ([`crate::wireless::address_file`]).
    pub bluetooth_address: Option<PathBuf>,
    /// Whether the VM uses that adapter's advertising sets
    /// ([`crate::bluetooth_advertising::told`]).
    pub bluetooth_sets: bool,
}

/// The system disk's device option that has QEMU read what the guest's last start read into the
/// host's page cache ahead of the guest ([`Ctx::starts`]), or nothing. The page cache holds it as
/// the disk's drive names no cache mode, so QEMU's default is used, `writeback`.
fn read_ahead(ctx: &Ctx) -> String {
    let starts = ctx.starts.as_deref();
    starts.map_or_else(String::new, |f| format!(",read-ahead={}", optp(f)))
}

/// Whether the system disk keeps each cluster the guest TRIMs, QEMU's qcow2 `discard-no-unref=on`
/// beside `discard=unmap`. The cluster's L2 entry is marked to read as zeros and keeps its
/// refcount, so the image keeps its place for the guest's next write there, and the TRIM goes on
/// to the image's file, which QEMU punches it out of: on Linux with `fallocate`'s `PUNCH_HOLE`
/// (`block/file-posix.c`), on Windows with `FSCTL_SET_ZERO_DATA` on the file, marked sparse
/// (`block/file-win32.c`). The host gets its space back and the file keeps its length. Where the
/// host's file system has no sparse files, as exFAT, the file keeps the space, and the guest's
/// next write there takes it again. Without the option a TRIM frees the cluster in the image, and
/// QEMU can give it to another write before the L2 entry that forgot it is in the file: where QEMU
/// is killed between the two, the TRIMmed place reads the other write's data. So a qcow2 image
/// that can't have the option gets no TRIMs.
///
/// It holds for a qcow2 image of version 3 or later ([`Ctx::disk_qcow2_version`]), as every disk
/// `create` makes is (qemu-img's default): QEMU refuses a version 2 image with the option
/// (`block/qcow2.c`), and such a disk keeps the drive line it had. And on a Linux or a Windows
/// host, the two x86-64 VMs run on.
pub fn keeps_trimmed_clusters(c: &crate::vm::VmConfig, ctx: &Ctx) -> bool {
    keeps_trimmed(c, ctx.disk_qcow2_version, ctx.host.os)
}

/// [`keeps_trimmed_clusters`], for a qcow2 image of `version` on a host with `os`.
fn keeps_trimmed(c: &crate::vm::VmConfig, version: Option<u32>, os: Os) -> bool {
    c.disk_format == crate::vm::ImageFormat::Qcow2
        && version.is_some_and(|v| v >= 3)
        && matches!(os, Os::Linux | Os::Windows)
}

/// Whether the TRIMs of an x86-64 guest reach its system disk's image on a host with `os`, as the
/// drive line below has it: a qcow2 image of `version` that keeps their clusters
/// ([`keeps_trimmed_clusters`]) on NVMe or virtio, and a raw one on virtio.
pub fn passes_trims(c: &crate::vm::VmConfig, version: Option<u32>, os: Os) -> bool {
    let raw = c.disk_format == crate::vm::ImageFormat::Raw;
    c.q35.as_ref().is_some_and(|q| match q.controller() {
        DiskController::Nvme => keeps_trimmed(c, version, os),
        DiskController::Virtio => raw || keeps_trimmed(c, version, os),
        DiskController::Ahci => false,
    })
}

/// Whether an x86-64 guest's CPU lists the AVX-512 state components in CPUID leaf 0xD while leaf
/// 7 keeps AVX-512F clear, QEMU's `x-avx512-xstate`. macOS then keeps AVX-512 state, and the
/// guest's RgfxGate turns it on in each user thread at the thread's first FP use
/// (guest/rgfxgate/src/RgfxGateXstate.cpp): a Zen 4 core leaves its op cache unused while a
/// thread's XCR0 lacks the AVX-512 components. The guest still sees no AVX-512 in leaf 7. Given
/// where each holds, asked in this order:
/// - `kvm_or_whpx`: QEMU runs on KVM or WHPX, which both give the guest leaf 0xD's components
///   from the host's;
/// - `host_offsets`: the host's OS keeps the components, at whatever offsets its CPU lays them
///   out ([`crate::host::avx512_xstate_offsets`]): AMD's or Intel's. On Intel's layout its gain
///   is unmeasured, since no host it was measured on has one;
/// - `kexts_held`: the VM is on reims-vgpu's own device and its OpenCore image holds the guest's
///   kexts this reims-ctl carries ([`crate::opencore::holds_guest_kexts`]), whose RgfxGate copies
///   the state at the CPU's offsets. macOS alone copies it at Intel's, and a thread that runs
///   AVX-512 instructions loses its AVX-512 registers over a signal;
/// - `qemu_knows`: the QEMU it runs has the property ([`crate::install::cpu_has_property`]).
pub fn avx512_xstate(
    kvm_or_whpx: bool,
    host_offsets: Option<[u32; 3]>,
    kexts_held: impl FnOnce() -> bool,
    qemu_knows: impl FnOnce() -> bool,
) -> bool {
    kvm_or_whpx && host_offsets.is_some() && kexts_held() && qemu_knows()
}

/// What an arm64 VM boots on: Ambrosia's image ([`crate::ambrosia::image`]) and the
/// configuration bundle it boots with ([`crate::prebuilt::ambrosia_bundle`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Arm64Boot {
    pub ambrosia: PathBuf,
    pub bundle: PathBuf,
    /// Whether the guest's counter is faster than a Mac's ([`crate::host::fast_counter`]). What
    /// Ambrosia says of it is then kept in the serial log ([`crate::runtime::counter_warning`]).
    pub fast_counter: bool,
}

/// Where QEMU loads the configuration bundle in an arm64 guest's memory, and Ambrosia reads it.
pub const BUNDLE_ADDR: &str = "0x120000000";

/// A value inside a QEMU option list: commas doubled.
pub fn opt(s: &str) -> String {
    s.replace(',', ",,")
}

fn optp(p: &Path) -> String {
    opt(&p.to_string_lossy())
}

/// The last option of reims-ctl's own in a VM's command: what follows its value is the VM's extra
/// arguments, as a suspend tells them apart ([`crate::suspend`]).
pub const LAST: &str = "-pidfile";

pub fn invocation(vm: &Vm, ctx: &Ctx) -> Result<Invocation> {
    let c = &vm.config;
    let mut a: Vec<String> = Vec::new();
    let mut push = |xs: &[&str]| a.extend(xs.iter().map(|s| s.to_string()));
    push(&["-name", &c.name]);
    match c.profile {
        Profile::Q35X86_64 => q35(vm, ctx, &mut a)?,
        Profile::VmappleArm64 => vmapple(vm, ctx, &mut a)?,
    }
    common(vm, ctx, &mut a)?;
    a.extend(c.extra_args.iter().cloned());

    let mut env = Vec::new();
    let mut unset = vec!["REIMS_VGPU_WINDOW".to_string()];
    let graphics = c.graphics();
    let library = graphics.library();
    if c.logs.enabled {
        env.push(("REIMS_VGPU_LOG".into(), c.logs.level.clone()));
    } else if library {
        env.push(("REIMS_VGPU_LOG".into(), LOGS_OFF.into()));
    } else {
        unset.push("REIMS_VGPU_LOG".into());
    }
    if library && c.display.borderless {
        env.push(("REIMS_VGPU_WINDOW_BORDERLESS".into(), "1".into()));
    }
    if let Some(hz) = c.display.refresh_rate.filter(|_| library) {
        env.push(("REIMS_VGPU_WINDOW_REFRESH_RATE".into(), hz.to_string()));
    }
    if library && c.profile.gpu_choice(ctx.host) {
        let dri_prime = c.gpu.dri_prime()?;
        if let Some((vendor, device)) = c.gpu.selected()? {
            // The GPU first, its driver's other GPUs kept: Mesa's device-select layer reads
            // MESA_VK_DEVICE_SELECT, the loader VK_LOADER_DEVICE_SELECT (crate::gpu). A GPU
            // whose IDs another GPU of the host has is named by its address instead, below:
            // the library reads MESA_VK_DEVICE_SELECT before DRI_PRIME, and its IDs would name
            // the first of the two.
            if dri_prime.is_none() {
                env.push((
                    "MESA_VK_DEVICE_SELECT".into(),
                    format!("{vendor:04x}:{device:04x}"),
                ));
            }
            env.push((
                "VK_LOADER_DEVICE_SELECT".into(),
                format!("{vendor:#06x}:{device:#06x}"),
            ));
            // Its driver alone, where the start found that manifest to reach it.
            if let Some(f) = &ctx.gpu_driver {
                let f = f.to_string_lossy().into_owned();
                env.push(("VK_DRIVER_FILES".into(), f.clone()));
                env.push(("VK_ICD_FILENAMES".into(), f));
            }
        } else if let Some(f) = &c.gpu.driver_file {
            // The loader reads VK_DRIVER_FILES; loaders before 1.3.207 read VK_ICD_FILENAMES.
            let f = f.to_string_lossy().into_owned();
            env.push(("VK_DRIVER_FILES".into(), f.clone()));
            env.push(("VK_ICD_FILENAMES".into(), f));
            if let Some(id) = c.gpu.device_id {
                env.push(("VK_LOADER_DEVICE_ID_FILTER".into(), format!("{id:#06x}")));
            }
        } else if ctx.without_nvidia {
            let (k, v) = crate::gpu::WITHOUT_NVIDIA;
            env.push((k.into(), v.into()));
        }
        if let Some(pci) = dri_prime {
            env.push(("DRI_PRIME".into(), pci));
        }
    }
    // Whether the VM's Bluetooth adapter has advertising sets is the start's to say, not the
    // shell's.
    if ctx.wireless.bluetooth {
        let variable = crate::bluetooth_advertising::VARIABLE;
        if ctx.bluetooth_sets {
            env.push((variable.into(), "1".into()));
        } else {
            unset.push(variable.into());
        }
    }
    if library && let Some((k, v)) = crate::gpu::driver_option(ctx.host, crate::gpu::in_environment)
    {
        env.push((k.into(), v.into()));
    }
    for (k, v) in &c.extra_env {
        // A name the shell's export takes, so the printed script runs as start does.
        crate::vm::check_env_name(k)?;
        env.retain(|(ek, _)| ek != k);
        unset.retain(|u| u != k);
        env.push((k.clone(), v.clone()));
    }
    // A headless start keeps the device headless whatever the VM's own variables give.
    if library && ctx.headless {
        env.retain(|(k, _)| k != "REIMS_VGPU_WINDOW");
        unset.retain(|u| u != "REIMS_VGPU_WINDOW");
        env.push(("REIMS_VGPU_WINDOW".into(), "0".into()));
    }
    Ok(Invocation {
        program: ctx.qemu.clone(),
        args: a,
        env,
        unset,
        dirs: run_dirs(vm),
    })
}

/// `REIMS_VGPU_LOG` with logs off: the library's warnings, which GPU it picked and, on an NVIDIA
/// GPU, its driver's version and whether decoded pictures are read right on it, a few lines a
/// start; the present mode a window's swapchain takes and whether the driver tells when a frame is
/// shown, a line each a window and no line a frame, which a report of stutter is read by; the size
/// of what a display shows, a line at each change of it, which tells a guest started in a small
/// window from one whose window was made small later; the rate each display refreshes at, a line at
/// each change of it, by which the frames of a minute are read; and when each of the first ten locks
/// of the host's pointer by a game began and ended, so a report of a pointer that would not leave
/// the window says whether one held it; and whether the host has a battery, whether macOS's driver
/// takes it and what it was first told, a few lines a start of macOS, by which a report says why
/// macOS shows none ([`crate::logs`]); and what the VM's Wi-Fi card and Bluetooth adapter did: that
/// macOS's driver started, each join and why one failed or a link ended, which a report's
/// wireless.txt is made of, and none a packet. They go into QEMU's log beside QEMU's own errors. The pick
/// is what `show` names ([`crate::runtime::picked_gpu`]).
const LOGS_OFF: &str = "warn,reims_vgpu_vulkan::device_choice=info,\
                        reims_vgpu_vulkan::rt_swapchain=info,\
                        reims_vgpu_graphics::size_log=info,\
                        reims_vgpu_graphics::rate_log=info,\
                        reims_vgpu::graphics::nvidia::landing_check=info,\
                        reims_vgpu_window::game=info,\
                        reims_vgpu::battery=info,\
                        reims_vgpu_graphics::battery=info,\
                        reims_vgpu::station=info,\
                        reims_vgpu::awdl=info,\
                        reims_vgpu_wireless=info";

/// A VM's RAM of `mem`, QEMU's size, where its library needs it shared: what the machine's
/// options name it by, and the object that makes it. A shared memfd on Linux
/// ([`memfd_backend`]); in reims-vgpu's QEMU on Windows a pagefile-backed section, which the
/// library maps its views of guest pages from (the profile's `section_ram`), where QEMU leaves no
/// memory out of a core and refuses `dump-guest-core=off`. None where QEMU's own RAM serves.
fn ram(c: &crate::vm::VmConfig, mem: &str, ctx: &Ctx) -> Option<(&'static str, String)> {
    if c.profile.memfd_ram(ctx.host) {
        Some((
            ",memory-backend=ram,dump-guest-core=off",
            memfd_backend(mem, ctx),
        ))
    } else if c.profile.section_ram(ctx.host) {
        Some((
            ",memory-backend=ram",
            format!("memory-backend-ram,id=ram,size={mem},share=on"),
        ))
    } else {
        None
    }
}

/// A Linux VM's RAM of `mem`, QEMU's size: a shared memfd, resident from the start, made by as many
/// threads as the host has CPUs (the module doc).
fn memfd_backend(mem: &str, ctx: &Ctx) -> String {
    format!(
        "memory-backend-memfd,id=ram,size={mem},share=on,prealloc=on,prealloc-threads={}",
        ctx.host_cpus
    )
}

fn q35(vm: &Vm, ctx: &Ctx, a: &mut Vec<String>) -> Result<()> {
    let c = &vm.config;
    let q = c.q35.as_ref().context("no [q35] settings")?;
    let graphics = c.graphics();
    let mem = format!("{}M", c.memory_mib);
    let mut push = |xs: &[&str]| a.extend(xs.iter().map(|s| s.to_string()));
    let mut machine = String::from("q35,sata=off");
    let ram = ram(c, &mem, ctx);
    if let Some((named, _)) = &ram {
        machine.push_str(named);
    }
    // Room below 4 GiB for reims-vgpu's 1 GiB BAR 2 (the module doc).
    if graphics == Graphics::ReimsVgpu {
        machine.push_str(",max-ram-below-4g=1G");
    }
    push(&["-machine", &machine]);
    if let Some((_, object)) = &ram {
        push(&["-object", object]);
    }
    let accel = if c.profile.accel(ctx.host) == "whpx" && ctx.whpx_nested_virt_off {
        "whpx,nested-virt=off"
    } else {
        c.profile.accel(ctx.host)
    };
    push(&["-accel", accel, "-m", &mem]);
    // On a host whose CPU lacks AVX2, a VM on reims-ctl's own model runs on a model the host's CPU
    // is, and the features of reims-ctl's model that the host has and that one lacks follow
    // reims-ctl's flags, before the VM's own, less those the host lacks
    // (crate::host::model_without_avx2). A VM's own model stays.
    let own = ctx
        .model_without_avx2
        .as_ref()
        .filter(|_| q.cpu_model == crate::vm::default_cpu_model());
    let mut cpu = format!(
        "{},kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on",
        own.map_or(q.cpu_model.as_str(), |m| m.name)
    );
    // VMX lets the guest run VMs of its own (Hypervisor.framework, Docker). It is given only where
    // KVM offers it, so `check` never drops it with a warning. It is `vmx=on`, not `+vmx`, so a
    // VM's `-vmx` or `vmx=off` in `cpu_flags` takes it away: QEMU applies `name=value` flags in
    // order, and `+` and `-` ones after them, so a `+vmx` here would outlive a `vmx=off`.
    if ctx.nested_vmx {
        cpu.push_str(",vmx=on");
    }
    // `name=value` as well, so a VM's `x-avx512-xstate=off` in `cpu_flags`, which follows it,
    // takes it away.
    if ctx.avx512_xstate {
        cpu.push_str(",x-avx512-xstate=on");
    }
    // Extra host features that the default model leaves out, also as `name=value` so a VM's
    // `-<feature>` or `<feature>=off` in `cpu_flags` turns any of them off. A VM on a custom
    // CPU model keeps that model's own feature set.
    if q.cpu_model == crate::vm::default_cpu_model() {
        for feat in &ctx.cpu_extra_features {
            cpu.push(',');
            cpu.push_str(feat);
            cpu.push_str("=on");
        }
    }
    // The host CPU's brand string, which the guest reads as `machdep.cpu.brand_string`; QEMU's
    // model names its own ("Intel Core Processor (Skylake, IBRS, no TSX)"). It names the CPU and
    // changes none of its features. `name=value` as well, so a VM's own `model-id=` in
    // `cpu_flags` replaces it; a comma in it is doubled, as QEMU's option syntax escapes one.
    if let Some(brand) = &ctx.cpu_brand {
        cpu.push_str(",model-id=");
        cpu.push_str(&brand.replace(',', ",,"));
    }
    for flag in own.iter().flat_map(|m| &m.flags) {
        cpu.push(',');
        cpu.push_str(flag);
    }
    // The VM's flags, without reims-ctl's own whose feature such a host lacks.
    let dropped = |f: &str| own.is_some_and(|m| m.drop.iter().any(|d| d == f));
    for flag in q
        .cpu_flags
        .trim()
        .split(',')
        .filter(|f| !f.is_empty() && !dropped(f))
    {
        cpu.push(',');
        cpu.push_str(flag);
    }
    push(&["-cpu", &cpu]);
    // The vCPUs the VM gets on this host, laid out as its cores are.
    let cpus = crate::create::vm_cpus(c.cpus, ctx.host_cpus);
    let CpuLayout { cores, threads } =
        crate::create::cpu_layout(cpus, c.threads_per_core, ctx.host_cpus, ctx.host_cores);
    let smp = format!("{cpus},sockets=1,cores={cores},threads={threads}");
    push(&["-smp", &smp]);
    push(&[
        "-global",
        "ICH9-LPC.acpi-pci-hotplug-with-bridge-support=off",
    ]);
    push(&["-global", "ICH9-LPC.disable_s3=1"]);
    push(&[
        "-device",
        "pcie-root-port,bus=pcie.0,addr=0x1,slot=1,speed=16,width=32",
    ]);
    push(&["-device", &format!("isa-applesmc,osk={OSK}")]);
    push(&[
        "-drive",
        &format!(
            "if=pflash,format=raw,readonly=on,file={}",
            optp(&vm.path(&q.firmware_code))
        ),
    ]);
    push(&[
        "-drive",
        &format!(
            "if=pflash,format=raw,file={}",
            optp(&vm.path(&q.firmware_vars))
        ),
    ]);
    push(&["-smbios", "type=2"]);
    // Whether the memory has ECC, as the presented Mac's RAM has it: QEMU's memory array says
    // multi-bit ECC, which OpenCore copies into the guest's SMBIOS and System Information shows
    // as "ECC: Enabled", where an iMac20,1's RAM has none. The option is reims-vgpu's QEMU's
    // alone; another QEMU keeps ECC.
    if let Some(e) = ctx.smbios_error_correction {
        push(&["-smbios", &format!("type=16,error_correction={e}")]);
    }
    // The memory as the presented Mac has it: iMac20,1 and iMacPro1,1 both ship 2666 MHz DDR4
    // (OpenCore's model database), where QEMU's memory devices are 0 MHz "RAM". OpenCore copies
    // both fields into the guest's SMBIOS, and About This Mac shows them ("x86-64 macOS guests:
    // About This Mac", docs/qemu.md). The kind, SMBIOS's Memory Type 26 (DDR4), is an option of
    // reims-vgpu's QEMU alone; another QEMU keeps "RAM".
    let mut memory = String::from("type=17,speed=2666");
    if ctx.smbios_memory_type {
        memory.push_str(",memory_type=26");
    }
    // The memory slots as the presented Mac has them: QEMU's memory array is the one DIMM RAM
    // fills, which System Information lists as the Mac's single slot, where an iMac20,1 has four
    // SO-DIMM slots. The options are reims-vgpu's QEMU's alone; another QEMU keeps one slot.
    // Form Factor 13 is SMBIOS's SO-DIMM.
    if let Some(slots) = ctx.smbios_memory_slots {
        memory.push_str(&format!(",slots={slots},form_factor=13"));
    }
    push(&["-smbios", &memory]);
    let needs_ahci =
        q.controller() != DiskController::Nvme || q.installer.is_some() || !c.host_disks.is_empty();
    if needs_ahci {
        push(&["-device", "ich9-ahci,id=sata,addr=0x2"]);
    }
    push(&[
        "-drive",
        &format!(
            "id=opencore,if=none,format={},file={}",
            q.opencore_format.as_str(),
            optp(&vm.path(&q.opencore))
        ),
    ]);
    if needs_ahci {
        push(&["-device", "ide-hd,bus=sata.2,drive=opencore,bootindex=1"]);
    } else {
        push(&[
            "-device",
            "nvme,drive=opencore,serial=reims-oc,addr=0xb,bootindex=1",
        ]);
    }
    let mut disk = format!(
        "id=disk,if=none,format={},file={}",
        c.disk_format.as_str(),
        optp(&vm.disk())
    );
    // The qcow2 image's L2 cache, its table of where each cluster is, up to 32 MiB, which maps
    // 256 GiB of a disk of 64 KiB clusters (qemu-img's default, which a new disk has). QEMU's own
    // limit is 32 MiB on Linux and 8 MiB elsewhere, which maps 64 GiB, half a new 128 GiB disk:
    // on Windows a guest access whose table has left the cache reads it from the image again.
    // QEMU takes the smaller of this and what the image's size needs (block/qcow2.c,
    // `read_cache_sizes`), so a smaller disk keeps a smaller cache.
    if c.disk_format == crate::vm::ImageFormat::Qcow2 {
        disk.push_str(",l2-cache-size=32M");
    }
    if ctx.disk_counts_lazily && c.disk_format == crate::vm::ImageFormat::Qcow2 {
        disk.push_str(",lazy-refcounts=on");
    }
    match q.controller() {
        // The guest's TRIMs reach the image where it keeps their clusters
        // ([`keeps_trimmed_clusters`]). Elsewhere they are dropped, as SATA's are, since passed
        // to the image freeing their clusters they held the guest's disk for seconds on btrfs
        // (docs/qemu.md, "x86-64 macOS guests: the disk on NVMe"). QEMU's NVMe controller needs
        // a serial, and without an address takes slot 3, virtio-net's.
        DiskController::Nvme => {
            let drive = if keeps_trimmed_clusters(c, ctx) {
                format!("{disk},discard=unmap,discard-no-unref=on")
            } else {
                disk
            };
            push(&[
                "-drive",
                &drive,
                "-device",
                &format!(
                    "nvme,drive=disk,serial=reims-ctl,addr=0xa{}",
                    read_ahead(ctx)
                ),
            ])
        }
        DiskController::Ahci => push(&[
            "-drive",
            &disk,
            "-device",
            &format!("ide-hd,bus=sata.{},drive=disk,rotation_rate=1", q.disk_port),
        ]),
        // At the first slot no other device takes, with an iothread of its own (`io0`), which runs
        // the disk's requests and their completions outside QEMU's main loop. The guest's TRIMs
        // reach a raw disk, and a qcow2 image where it keeps their clusters
        // ([`keeps_trimmed_clusters`]).
        DiskController::Virtio => {
            let trims = if keeps_trimmed_clusters(c, ctx) {
                ",discard=unmap,discard-no-unref=on"
            } else if c.disk_format == crate::vm::ImageFormat::Raw {
                ",discard=unmap"
            } else {
                ""
            };
            push(&[
                "-object",
                "iothread,id=io0",
                "-drive",
                &format!("{disk}{trims}"),
                "-device",
                &format!(
                    "virtio-blk-pci,drive=disk,iothread=io0,addr=0x6{}",
                    read_ahead(ctx)
                ),
            ])
        }
    }
    // The installer, on port 4, past OpenCore's, or on 5 past an AHCI disk on 4.
    if let Some(p) = q.installer.as_deref().map(|p| vm.path(p)) {
        let port = q.installer_port();
        push(&[
            "-drive",
            &format!(
                "id=installer,if=none,format=raw,snapshot=on,file={}",
                optp(&p)
            ),
        ]);
        push(&[
            "-device",
            &format!("ide-hd,bus=sata.{port},drive=installer"),
        ]);
    }
    host_disks(vm, ctx, &mut push)?;
    if c.network.enabled {
        push(&["-netdev", &netdev(vm, ctx)]);
        // With the host's Wi-Fi, both cards are on the one user networking, by a hub: the
        // forwards then reach the guest by whichever card it uses.
        let card = if ctx.wireless.wifi {
            for port in shared_netdevs() {
                push(&["-netdev", &port]);
            }
            WIRED
        } else {
            "net0"
        };
        let mac = &c.network.mac;
        push(&[
            "-device",
            &format!("virtio-net-pci,netdev={card},id=net0,mac={mac},addr=0x3"),
        ]);
        if ctx.wireless.wifi {
            push(&[
                "-device",
                &format!(
                    "{},addr=0x1c",
                    wifi_arg(mac, ctx.host.os, ctx.wireless.airdrop)
                ),
            ]);
        }
    }
    push(&["-vga", "none"]);
    let gfx = match graphics {
        // Every display the device takes, with the VM's count plugged in at the start, which
        // `reims-ctl displays` changes while it runs; and the windows' first sizes only where they
        // are not the device's own, 1920x1080.
        Graphics::ReimsVgpu => format!(
            "reims-graphics-pci,id=gfx,bus=pcie.0,addr=0x4,romfile={},displays={DISPLAYS_MAX},\
             connected={}{}",
            optp(&ctx.graphics_rom),
            c.display.qemu_connected(),
            c.display
                .qemu_resolution_of(DISPLAYS_MAX)
                .map_or(String::new(), |r| format!(",resolution={}", opt(&r)))
        ),
        Graphics::VmwareSvga => "vmware-svga,id=gfx,bus=pcie.0,addr=0x4".into(),
    };
    push(&["-device", &gfx]);
    push(&[
        "-device",
        "qemu-xhci,id=xhci,addr=0x5,conditional-intr-mapping=on,p2=7,p3=7",
    ]);
    // With any USB device chosen, the controllers after the first that hold them and the ports
    // a start leaves free (crate::usb::controllers).
    let usb: Vec<&UsbDevice> = c.usb.iter().chain(&ctx.webcam).collect();
    for i in 1..crate::usb::controllers(c.profile, usb.len()) {
        push(&["-device", &crate::usb::more_controller_arg(i)?]);
    }
    push(&[
        "-device",
        "usb-kbd,id=kbd,bus=xhci.0",
        "-device",
        "usb-tablet,id=tablet,bus=xhci.0",
    ]);
    let buses = crate::usb::start_buses(c.profile, usb.len());
    for (u, bus) in usb.iter().zip(&buses) {
        push(&["-device", &crate::usb::device_arg(u, bus)?]);
    }
    if ctx.wireless.bluetooth {
        push(&["-device", BLUETOOTH_CONTROLLER]);
        push(&["-device", &bluetooth_arg(&c.network.mac, ctx)]);
    }
    if c.audio.enabled {
        let sound = virtio_sound(vm, ctx, Some(("0x7", "0x8")));
        push(&sound.iter().map(String::as_str).collect::<Vec<_>>());
        // At ICH9's own slot for it. OpenCore starts macOS once its chime has ended, so the codec
        // takes the whole of it (2.5 s) at once, and it plays on as macOS starts.
        push(&["-device", "ich9-intel-hda,id=hda,addr=0x1b"]);
        push(&["-device", CHIME_CODEC]);
    }
    Ok(())
}

/// The host's disks the VM's settings give it (disks.rs), on the AHCI ports its own disks leave
/// free: each a raw node, named so and never probed, over QEMU's `host_device`, which opens only
/// a block or character device, with the host's page cache bypassed and QEMU's lock on the
/// disk's file; with no boot index, so none boots ahead of OpenCore's image.
fn host_disks(vm: &Vm, ctx: &Ctx, push: &mut impl FnMut(&[&str])) -> Result<()> {
    let c = &vm.config;
    if c.host_disks.is_empty() {
        return Ok(());
    }
    if ctx.host.os != Os::Linux {
        bail!("{}", crate::disks::ONLY);
    }
    let q = c.q35.as_ref().context("no [q35] settings")?;
    let ports = q.host_disk_ports();
    if c.host_disks.len() > ports.len() {
        bail!(
            "{}: a VM takes {} of the host's disks at most",
            c.name,
            ports.len()
        );
    }
    for (i, (d, port)) in c.host_disks.iter().zip(ports).enumerate() {
        push(&[
            "-blockdev",
            &format!(
                "driver=host_device,node-name=hostdisk{i}-file,filename={},cache.direct=on,\
                 locking=on",
                optp(&d.path)
            ),
            "-blockdev",
            &format!("driver=raw,node-name=hostdisk{i},file=hostdisk{i}-file"),
            "-device",
            &format!("ide-hd,bus=sata.{port},drive=hostdisk{i}"),
        ]);
    }
    Ok(())
}

/// The pointer vmapple gives its guest, and its property for how long after the guest's last read of
/// it a move with nothing behind it waits for the next ones, in microseconds.
pub const TABLET: &str = "usb-vmapple-tablet";
pub const TABLET_HOLD: &str = "move-hold-us";

/// What [`TABLET_HOLD`] is for a VM whose CPU is emulated. macOS works through each move in several
/// processes, and a fast mouse makes 1000 a second, which costs an emulated guest frames. With this
/// it has at most 250, more than a display of 120 Hz shows. A press, a release or a scroll step is
/// never held. A guest on the host's own CPU keeps every move: on HVF it had 935 to 999 of 1000 a
/// second, and nothing to gain (measured, December 2026).
const TABLET_HOLD_US: u32 = 4000;

/// The name of the block node of an arm64 VM's qcow2 disk, which the firmware's drive reads through.
const ROOT_NODE: &str = "root-disk";

/// The arm64 machine's options (the module doc), in the order Ambrosia's boot check gives them,
/// which is the order QEMU gives the devices their PCI slots in.
fn vmapple(vm: &Vm, ctx: &Ctx, a: &mut Vec<String>) -> Result<()> {
    let c = &vm.config;
    let v = c.vmapple.as_ref().context("no [vmapple] settings")?;
    let boot = ctx.arm64.as_ref().context("no Ambrosia for an arm64 VM")?;
    if c.graphics() != Graphics::ReimsVgpu {
        bail!(
            "an arm64 VM runs on reims-vgpu's own device, not {}",
            c.graphics().name()
        );
    }
    if !c.usb.is_empty() && ctx.host.os != Os::Linux {
        bail!("{}", crate::usb::ONLY);
    }
    if !c.host_disks.is_empty() {
        bail!("{}", crate::disks::ONLY);
    }
    let mem = format!("{}M", c.memory_mib);
    let mut push = |xs: &[&str]| a.extend(xs.iter().map(|s| s.to_string()));
    let engine = ctx.engine.as_deref();
    let cpu = crate::engine::args(c.profile, ctx.host, engine, ctx.engine_store.as_deref());
    push(&cpu.iter().map(String::as_str).collect::<Vec<_>>());
    let mut machine = format!("vmapple,uuid=0x{:016x}", v.ecid);
    let ram = ram(c, &mem, ctx);
    if let Some((named, _)) = &ram {
        machine.push_str(named);
    }
    push(&["-machine", &machine, "-m", &mem]);
    // One the extra arguments give stands alone, and with none saved macOS reads QEMU's own.
    if let Some(serial) = &v.serial
        && c.serial_in_extra_args().is_none()
    {
        push(&["-global", &format!("vmapple-cfg.serial={serial}")]);
    }
    if let Some((_, object)) = &ram {
        push(&["-object", object]);
    }
    let threads = crate::engine::threads(ctx.host, engine, ctx.host_cpus);
    let cpus = crate::create::vm_cpus(c.cpus, threads);
    push(&["-smp", &cpus.to_string()]);
    push(&["-bios", &boot.ambrosia.to_string_lossy()]);
    let aux = optp(&vm.aux_trimmed());
    let disk = optp(&vm.disk());
    // The machine has the disk twice: the guest's, and the firmware's, on the second flash drive,
    // which only reads. A raw file is opened for each. QEMU opens a qcow2 image to write only once
    // ("Failed to get \"write\" lock"), as each open has its own copy of the image's cluster
    // tables, so the firmware's drive reads through the guest's ([`ROOT_NODE`]), which comes first.
    // The guest's TRIMs go to a raw disk's file, which QEMU punches the range out of, so the host
    // gets the space back, and to a qcow2 image that keeps their clusters
    // ([`keeps_trimmed_clusters`]).
    let [second, last] = match c.disk_format {
        crate::vm::ImageFormat::Raw => [
            format!("file={disk},if=pflash,format=raw"),
            format!("file={disk},if=none,id=root,format=raw,discard=unmap"),
        ],
        crate::vm::ImageFormat::Qcow2 => {
            let trims = if keeps_trimmed_clusters(c, ctx) {
                ",discard=unmap,discard-no-unref=on"
            } else {
                ""
            };
            [
                format!("file={disk},if=none,id=root,format=qcow2,node-name={ROOT_NODE}{trims}"),
                format!("if=pflash,format=raw,readonly=on,file.driver=raw,file.file={ROOT_NODE}"),
            ]
        }
    };
    push(&[
        "-drive",
        &format!("file={aux},if=pflash,format=raw"),
        "-drive",
        &second,
        "-drive",
        &format!("file={aux},if=none,id=aux,format=raw"),
        "-drive",
        &last,
        "-device",
        "vmapple-virtio-blk-pci,variant=aux,drive=aux",
        "-device",
        &format!(
            "vmapple-virtio-blk-pci,variant=root,drive=root{}",
            read_ahead(ctx)
        ),
    ]);
    let card = nic(vm, ctx);
    push(&card.iter().map(String::as_str).collect::<Vec<_>>());
    push(&[
        "-device",
        &format!(
            "reims-graphics-pci,id=gfx{}{}",
            c.display
                .qemu_displays()
                .map_or(String::new(), |n| format!(",displays={n}")),
            c.display
                .qemu_resolution()
                .map_or(String::new(), |r| format!(",resolution={}", opt(&r)))
        ),
    ]);
    if has_sound(vm, ctx.host, ctx.engine.as_deref()) {
        let sound = virtio_sound(vm, ctx, None);
        push(&sound.iter().map(String::as_str).collect::<Vec<_>>());
    }
    if ctx.tablet_holds {
        let hold = format!("{TABLET}.{TABLET_HOLD}={TABLET_HOLD_US}");
        push(&["-global", &hold]);
    }
    // On Linux, which alone gives it USB devices, the machine's own xHCI controller's ports, with
    // the keyboard and the tablet on the first two (hw/vmapple/vmapple.c), and the host's USB
    // devices after them.
    if ctx.host.os == Os::Linux {
        push(&["-global", "qemu-xhci.p2=7", "-global", "qemu-xhci.p3=7"]);
        let usb: Vec<&UsbDevice> = c.usb.iter().chain(&ctx.webcam).collect();
        let buses = crate::usb::start_buses(c.profile, usb.len());
        for (u, bus) in usb.iter().zip(&buses) {
            push(&["-device", &crate::usb::device_arg(u, bus)?]);
        }
    }
    // After the other PCI devices, so that each keeps the slot it has without it.
    if c.network.enabled && ctx.wireless.wifi {
        let airdrop = ctx.wireless.airdrop;
        push(&["-device", &wifi_arg(&c.network.mac, ctx.host.os, airdrop)]);
    }
    push(&[
        "-device",
        &format!(
            "loader,file={},addr={BUNDLE_ADDR},force-raw=on",
            optp(&boot.bundle)
        ),
    ]);
    Ok(())
}

/// An arm64 VM's network card, virtio-net with the VM's MAC and no option ROM, at the same place
/// in the command line whether networking is on or off, so the guest finds it at the same address
/// either way. With networking on, the card is on user networking ([`netdev`]), which it shares with
/// the host's Wi-Fi where the VM has that ([`shared_netdevs`]), or on the host's network where
/// the VM is bridged. With networking
/// off it is on no backend at all: QEMU drops what the guest sends on it and gives it nothing
/// (`net/net.c`, a NIC without a peer), and warns of the card as it starts; `-nic none`
/// ([`common`]) keeps QEMU's default NIC on user networking off the machine. macOS needs the card
/// to start its display: arm64 macOS 27.3's time-sync clock manager takes its identity from an
/// Ethernet interface, and with none its window server never starts (docs/qemu.md, "arm64
/// guests: the network card").
fn nic(vm: &Vm, ctx: &Ctx) -> Vec<String> {
    let c = &vm.config;
    let mut a: Vec<String> = Vec::new();
    let mut peer = String::new();
    if c.network.enabled {
        a.extend(["-netdev".to_string(), netdev(vm, ctx)]);
        peer = "netdev=net0,".to_string();
        if ctx.wireless.wifi {
            for port in shared_netdevs() {
                a.extend(["-netdev".to_string(), port]);
            }
            peer = format!("netdev={WIRED},");
        }
    }
    let mac = &c.network.mac;
    a.push("-device".to_string());
    a.push(format!("virtio-net-pci,{peer}id=net0,mac={mac},romfile="));
    a
}

/// The network card's netdev beside a Wi-Fi card ([`wifi_arg`]), which names it: QEMU refuses one
/// that names none.
const WIRED: &str = "wired0";

/// The hub that has a VM's network card and its Wi-Fi card on the one user networking ([`netdev`]):
/// its port to that, the network card's and the Wi-Fi card's.
fn shared_netdevs() -> [String; 3] {
    [
        "hubport,id=lan0,hubid=0,netdev=net0".to_string(),
        format!("hubport,id={WIRED},hubid=0"),
        "hubport,id=wifi0,hubid=0".to_string(),
    ]
}

/// The guest's Wi-Fi card on the radio of a host of `os` ([`crate::wireless`]), beside the network
/// card of MAC `mac`, whose link it takes down while the guest is joined to a Wi-Fi network
/// (`wired`). On q35 its slot is 28, that of ICH9's root ports, which QEMU's q35 leaves out: every
/// slot below ICH9's own is another device's, or a USB controller's
/// ([`crate::usb::MORE_XHCI_SLOTS`]). Where `airdrop`, it has AWDL too, over the host's service
/// ([`crate::airdrop`]).
fn wifi_arg(mac: &str, os: Os, airdrop: bool) -> String {
    let mut arg = format!(
        "{},id=wlan,netdev=wifi0,wired={WIRED},radio={},mac={}",
        crate::wireless::WIFI_DEVICE,
        crate::wireless::radio_of(os),
        crate::wireless::address(mac, 1)
    );
    if airdrop {
        let (property, socket) = (
            crate::airdrop::PROPERTY,
            crate::bluetooth_sharing::AIRDROP_SOCKET,
        );
        arg.push_str(&format!(",{property}={socket}"));
    }
    arg
}

/// The USB controller the guest's Bluetooth adapter is on, alone, so that the VM's other
/// controllers keep every port for the devices it is given ([`crate::usb::controllers`]). Its
/// slot, 29, is that of ICH9's USB controllers, which the machine is made without.
const BLUETOOTH_CONTROLLER: &str =
    "qemu-xhci,id=btusb,addr=0x1d,conditional-intr-mapping=on,p2=7,p3=7";

/// The guest's Bluetooth adapter on the host's ([`crate::wireless`]), in a VM whose network card
/// has MAC `mac`, with the address in the file `ctx` gives; where it gives none, it has one of the
/// VM's own until it is linked to the host's.
fn bluetooth_arg(mac: &str, ctx: &Ctx) -> String {
    let device = crate::wireless::BLUETOOTH_DEVICE;
    let own = crate::wireless::address(mac, 2);
    let mut arg = format!("{device},id=bt,bus=btusb.0,address={own}");
    if let Some(file) = &ctx.bluetooth_address {
        let property = crate::bluetooth_address::PROPERTY;
        arg.push_str(&format!(",{property}={}", optp(file)));
    }
    arg
}

/// What the network card is on: user networking, with the VM's forwards, or for a bridged VM the
/// host's bridge ([`crate::bridge`]), on which QEMU's helper puts it, and which has no forwards.
fn netdev(vm: &Vm, ctx: &Ctx) -> String {
    if vm.config.network.is_bridged() {
        return bridge_netdev(&ctx.bridge);
    }
    let mut n = "user,id=net0,ipv6=off".to_string();
    if let Some(p) = vm.config.network.ssh_port {
        n.push_str(&format!(
            ",hostfwd={}",
            crate::vm::Forward::ssh(p).hostfwd()
        ));
    }
    for f in &vm.config.network.forwards {
        n.push_str(&format!(",hostfwd={}", f.hostfwd()));
    }
    n
}

/// The netdev of a card on the host's bridge `name`.
pub fn bridge_netdev(name: &str) -> String {
    let helper = opt(crate::bridge::HELPER);
    format!("bridge,id=net0,br={},helper={helper}", opt(name))
}

/// The VM's audio backend: its own, else the host's default.
fn audio_backend<'a>(vm: &'a Vm, ctx: &'a Ctx) -> &'a str {
    vm.config
        .audio
        .backend
        .as_deref()
        .unwrap_or(&ctx.audio_backend)
}

/// Whether the VM's input device gets an audiodev of its own, `none`, so that the guest records
/// silence: on QEMU's DirectSound (`dsound`), where Windows has no recording device. DirectSound
/// opens Windows' output and recording devices as its voices start, and a voice whose device is
/// missing tries again once a second. An input voice meanwhile gives the guest nothing, not even
/// silence; an output voice drops the guest's audio at its own rate, and plays once Windows has an
/// output device, so the output stays on `dsound` where there is none (docs/qemu.md, "Windows
/// hosts: sound").
pub fn input_apart(backend: &str, devices: crate::os::SoundDevices) -> bool {
    backend == "dsound" && !devices.input
}

/// Whether `backend` can pin the host device a stream uses ([`crate::vm::AudioStream::Device`]):
/// the Linux backends name a device (pipewire and pa by `name`, alsa by `dev`); `coreaudio`
/// (macOS) and `dsound` (Windows) always follow the system default, so a start on them falls back
/// to it, with a warning ([`stream_fallback`]).
pub fn backend_pins(backend: &str) -> bool {
    matches!(backend, "pipewire" | "pa" | "alsa")
}

/// The audiodev option that pins direction `dir` (`in` or `out`) to host device `name` on
/// `backend`: `in.name`/`out.name` for pipewire and pa, `in.dev`/`out.dev` for alsa; empty for a
/// backend that cannot pin ([`backend_pins`]), so the stream follows the system default there.
fn pin_opt(backend: &str, dir: &str, name: &str) -> String {
    let key = match backend {
        "pipewire" | "pa" => "name",
        "alsa" => "dev",
        _ => return String::new(),
    };
    format!(",{dir}.{key}={}", opt(name))
}

/// The `-audiodev` of `snd0` on `backend`. The backends that take float samples open each voice at
/// the rate and in the format of the guest's stream (`fixed-settings=off`), so that a host at the
/// guest's rate gets the guest's samples as they are, those over full scale among them. QEMU's
/// default is 16-bit samples at 44.1 kHz, to which it converts and cuts them.
///
/// Two output voices, as two devices play on `snd0`: the guest's virtio sound device and the HDA
/// codec of OpenCore's boot chime. The codec opens its voice first, 16-bit at 44.1 kHz, and keeps
/// it, and with QEMU's default of one voice the guest's sound shared that one, converted to it.
/// CoreAudio's backend has one output voice, and an arm64 VM has no such codec.
fn audiodev(backend: &str) -> String {
    let own = match backend {
        "pipewire" | "pa" | "alsa" | "dsound" | "sdl" | "none" => {
            ",out.fixed-settings=off,out.voices=2,in.fixed-settings=off"
        }
        "coreaudio" => ",out.fixed-settings=off,in.fixed-settings=off",
        _ => "",
    };
    format!("{},id=snd0{own}", opt(backend))
}

/// The `-audiodev` of `sndin`, a backend audiodev carrying the input stream alone: used where the
/// speaker is off, so `snd0` is `none`, but the microphone is live. It opens its capture voice at
/// the guest's rate and format, as [`audiodev`]'s does.
fn in_audiodev(backend: &str) -> String {
    let own = match backend {
        "pipewire" | "pa" | "alsa" | "dsound" | "sdl" | "none" | "coreaudio" => {
            ",in.fixed-settings=off"
        }
        _ => "",
    };
    format!("{},id=sndin{own}", opt(backend))
}

/// The codec OpenCore's boot chime plays on (`ahead-ms` is reims-vgpu's QEMU's). It plays on
/// `snd0`, the output audiodev, so the chime is silent where the speaker is off, as the guest's
/// own output is.
const CHIME_CODEC: &str = "hda-output,bus=hda.0,audiodev=snd0,ahead-ms=4000";

/// The VM's audio backend and its two virtio sound devices (the module doc): one output device on
/// `snd0`, and one input device whose audiodev the VM's settings choose. Each of the speaker
/// ([`crate::vm::Audio::output`]) and the microphone ([`crate::vm::Audio::input`]) is off, follows
/// the host's default device, or is pinned to a named one ([`crate::vm::AudioStream`]):
/// - the speaker off makes `snd0` a `none` audiodev, so the output device and the chime are
///   silent; else `snd0` is the backend's, with the pinned device where there is one;
/// - the microphone off, or [`input_apart`] on DirectSound, gives the input device its own `none`
///   audiodev, `sndin`, so it records silence; else, where the speaker is on, the input shares
///   `snd0`; where the speaker is off, the input gets a backend audiodev of its own, `sndin`.
///
/// A device pinned on a backend that cannot pin ([`backend_pins`]) follows the system default
/// instead, which [`pin_opt`] gives as the empty option; the start warns of it ([`stream_fallback`]).
/// At `slots`, the output's and the input's, where given (q35's); where QEMU puts them otherwise
/// (vmapple's).
fn virtio_sound(vm: &Vm, ctx: &Ctx, slots: Option<(&str, &str)>) -> Vec<String> {
    let backend = audio_backend(vm, ctx);
    let audio = &vm.config.audio;
    let output_off = audio.output.is_off();
    let can_pin = backend_pins(backend);
    let missing = ctx.pinnable.missing_tool.is_some();
    // A pinned stream whose host device the host no longer has, seen before QEMU starts: the
    // microphone then records silence (`input_none` below) and the speaker falls to the default
    // (`spk_absent` drops its name), never another device. Where the host can't list its devices,
    // the pin is trusted as given and left to the session manager ([`stream_present`]).
    let mic_absent = !stream_present(&audio.input, &ctx.pinnable.inputs, missing, can_pin);
    let spk_absent = !stream_present(&audio.output, &ctx.pinnable.outputs, missing, can_pin);
    // On PipeWire, QEMU holds a pinned microphone to its source itself: with the device absent it
    // keeps the pin and records silence, never another microphone, so the pin is passed as given
    // rather than dropped. Only PipeWire does this; PulseAudio and ALSA have no such hold, so there
    // an absent pin records silence here (`input_none`).
    let mic_held = backend == "pipewire" && audio.input.pinned().is_some();
    // The input records silence where the microphone is off, where it is pinned to a device this
    // backend can't pin or the host no longer has and QEMU does not hold it (so the guest never
    // records a different microphone than the one chosen, [`stream_fallback`]), or on DirectSound
    // with no recording device.
    let input_none = audio.input.is_off()
        || (audio.input.pinned().is_some() && !can_pin)
        || (mic_absent && !mic_held)
        || input_apart(backend, ctx.sound);
    // A pinned device's option, empty where its host device is gone so the stream follows the
    // system default.
    let pin = |dir: &str, s: &crate::vm::AudioStream, absent: bool| {
        s.pinned()
            .filter(|_| !absent)
            .map_or(String::new(), |d| pin_opt(backend, dir, d))
    };

    let mut a = Vec::new();
    // snd0: the guest's output and OpenCore's chime; `none`, silent, where the speaker is off.
    let snd0 = if output_off {
        "none,id=snd0".to_string()
    } else {
        // The input shares snd0 where it is live, so its pin goes on snd0 too. On PipeWire the pin
        // is kept even when the device is absent (QEMU holds it); elsewhere an absent pin is gone.
        let in_pin = if input_none {
            String::new()
        } else {
            pin("in", &audio.input, mic_absent && !mic_held)
        };
        format!(
            "{}{}{in_pin}",
            audiodev(backend),
            pin("out", &audio.output, spk_absent)
        )
    };
    a.extend(["-audiodev".to_string(), snd0]);

    // The input device's audiodev: its own `none` where it records silence; a backend audiodev of
    // its own where the speaker is off (snd0 is then `none`); else snd0, shared with the output.
    let input = if input_none {
        a.extend(["-audiodev".to_string(), "none,id=sndin".to_string()]);
        "sndin"
    } else if output_off {
        a.extend([
            "-audiodev".to_string(),
            format!(
                "{}{}",
                in_audiodev(backend),
                pin("in", &audio.input, mic_absent && !mic_held)
            ),
        ]);
        "sndin"
    } else {
        "snd0"
    };

    let at = |slot: Option<&str>| slot.map_or(String::new(), |s| format!(",addr={s}"));
    a.extend([
        "-device".to_string(),
        format!(
            "virtio-sound-pci,id=audio,audiodev=snd0{},streams=1",
            at(slots.map(|s| s.0))
        ),
        "-device".to_string(),
        format!(
            "virtio-sound-pci,id=audioin,audiodev={input}{},streams=1,input-streams=1",
            at(slots.map(|s| s.1))
        ),
    ]);
    a
}

/// Whether a stream can be honoured as set on `backend` with the host's devices now: a stream that
/// is off or follows the default always can; a pinned one only where `backend` can pin (`can_pin`)
/// and the host has a device of that name among `list` (the direction's pinnable devices), or where
/// the host can't list its devices (`missing`), when the pin is trusted as given and left to the
/// session manager. A pinned stream a backend can't pin at all is handled apart ([`stream_fallback`]),
/// so this returns true there and leaves that path to decide.
fn stream_present(
    stream: &crate::vm::AudioStream,
    list: &[crate::os::PinnableDevice],
    missing: bool,
    can_pin: bool,
) -> bool {
    match stream.pinned() {
        None => true,
        Some(d) => !can_pin || missing || list.iter().any(|x| x.name == d),
    }
}

/// The warning a start and `show` give where a VM's pinned microphone or speaker is not among the
/// host's devices now, so the start can't honour it: the microphone is turned off (records silence)
/// and the speaker falls to the system default, never another device ([`stream_present`],
/// [`virtio_sound`]). `pinnable` is the host's pinnable devices on `backend`; none where the host
/// can't list them (the pin is trusted then) or the stream is off, follows the default, or its
/// device is present. `which` is "microphone" or "speaker".
pub fn absent_pin_note(
    which: &str,
    backend: &str,
    stream: &crate::vm::AudioStream,
    pinnable: &crate::os::PinnableDevices,
) -> Option<String> {
    let can_pin = backend_pins(backend);
    let missing = pinnable.missing_tool.is_some();
    let list = if which == "microphone" {
        &pinnable.inputs
    } else {
        &pinnable.outputs
    };
    let device = stream.pinned()?;
    if stream_present(stream, list, missing, can_pin) {
        return None;
    }
    let effect = if which == "microphone" {
        if backend == "pipewire" {
            // QEMU holds the pin on PipeWire and takes the device up when it appears: a timer
            // re-syncs the pinned capture, so no VM restart is needed ([`virtio_sound`], QEMU's
            // pwaudio).
            "so the guest records silence rather than another device until you connect it, which \
             it then records"
        } else {
            "so the microphone is off and the guest records silence rather than another device"
        }
    } else {
        "so the speaker uses the system default"
    };
    Some(format!(
        "this host has no {which} named {device:?} now (it may be unplugged, or the pin was made \
         on another computer), {effect}; reims-ctl audio-devices lists the devices there are, and \
         set the {which} to one of them, or to off or default"
    ))
}

/// The warning a start and `show` give where a VM arrives with a stream pinned to a host device
/// but its audio `backend` cannot pin one ([`backend_pins`]): a `set` on a host that can pin made
/// the pin, and the VM then started on one that cannot (`coreaudio`, `dsound`). The microphone is
/// turned off there, never moved to another device, so the guest records silence rather than a
/// microphone the person did not choose; the speaker falls back to the system default. `which` is
/// "microphone" or "speaker". None where the stream is off or follows the default, or where the
/// backend can pin.
pub fn stream_fallback(which: &str, backend: &str, s: &crate::vm::AudioStream) -> Option<String> {
    // A `none` backend is a VM set silent, or a host with no sound server at all ([`silent_note`]
    // says that one): nothing records or plays there, so a pin cannot "fall back" to anything and
    // there is nothing to warn about -- least of all that a Linux host is needed, which it may be.
    let device = s
        .pinned()
        .filter(|_| !backend_pins(backend) && backend != crate::vm::SILENT)?;
    let effect = if which == "microphone" {
        "so the microphone is off and the guest records silence rather than another device"
    } else {
        "so the speaker uses the system default"
    };
    Some(format!(
        "this host's {backend} audio backend can't pin a device, {effect}, not {device:?}; a \
         Linux host with PipeWire, PulseAudio or ALSA can pin one"
    ))
}

/// The warnings a start and `show` give of a VM's audio streams on `backend`: each pinned stream
/// the backend can't honour ([`stream_fallback`]).
pub fn stream_notes(backend: &str, audio: &crate::vm::Audio) -> Vec<String> {
    [("microphone", &audio.input), ("speaker", &audio.output)]
        .into_iter()
        .filter_map(|(which, s)| stream_fallback(which, backend, s))
        .collect()
}

/// Whether a VM with audio backend `backend` (its own, or none for the host's default) can pin a
/// host device on `host` now: a named backend that pins ([`backend_pins`]), or, with none named,
/// only a Linux host (its default is PipeWire, PulseAudio or ALSA; macOS's coreaudio and Windows'
/// dsound always follow the system default). Used to refuse a device at `set` time, where the pin
/// would never be honoured.
pub fn host_can_pin(backend: &Option<String>, host: Host) -> bool {
    match backend {
        Some(b) => backend_pins(b),
        None => host.os == Os::Linux,
    }
}

/// What a start and `show` say where macOS refused the VM's QEMU, whose log is `log`, the
/// microphone in its last run: the app in the VM recorded silence and could not know. macOS asks
/// once, as the first app records, and never again after a No, so QEMU's backend reads the answer
/// and warns in these words (vendor/qemu's `audio/coreaudio.m`).
pub fn refused_note(log: &str) -> Option<String> {
    crate::runtime::last_run_has(log, "coreaudio: macOS does not let QEMU use the microphone").then(
        || {
            "macOS doesn't let the VM use the microphone, so its apps recorded silence: in System \
             Settings, Privacy & Security, Microphone, turn on the program the VM was started \
             from, such as Terminal, or qemu-system-aarch64"
                .into()
        },
    )
}

/// Whether `vm` started on `host` has sound devices: with audio on, an x86-64 VM does, and an
/// arm64 VM where its CPU isn't emulated (the module doc). `engine` is the accelerator of QEMU's
/// own that runs it, if one does.
pub fn has_sound(vm: &Vm, host: Host, engine: Option<&str>) -> bool {
    vm.config.audio.enabled && silent(vm.config.profile, host, engine).is_none()
}

/// Why a VM of `profile`, run by QEMU's own accelerator `engine` or by none, has no sound devices
/// on `host`, whatever its audio setting.
pub fn silent(profile: Profile, host: Host, engine: Option<&str>) -> Option<&'static str> {
    crate::engine::emulated(profile, host, engine)
        .then_some("QEMU's emulation (TCG) gives an arm64 VM no sound")
}

/// What a VM of `profile` lacks of its sound on `host`, and why, as its create says it.
pub fn lacks_sound(profile: Profile, host: Host, engine: Option<&str>) -> Option<String> {
    silent(profile, host, engine).map(|why| format!("no sound: {why}"))
}

/// What a start says where its VM names no audio backend and `chosen`, the default, is `none`
/// though `available`, its QEMU's backends, has one that reaches a host's sound server or device:
/// none of them answers ([`crate::install::default_audio_backend`]), and the guest's sound
/// devices are silent.
pub fn silent_note(chosen: &str, available: &[String]) -> Option<String> {
    let reaches = |a: &String| a == "sdl" || crate::install::HOST_SOUND.contains(&a.as_str());
    if chosen != "none" || !available.iter().any(reaches) {
        return None;
    }
    Some(
        "this host has no sound server or device that answers (PipeWire, PulseAudio or ALSA), so \
         the VM's sound devices play and record silence: start it again once one runs for sound"
            .into(),
    )
}

/// What a start says where the VM's QEMU, whose log is `log`, found PipeWire with no sound output
/// device since this start: the server takes the sound and nobody hears it. PipeWire itself knows
/// its devices, so QEMU's backend asks it and warns in these words (vendor/qemu's
/// `audio/pwaudio.c`).
pub fn unheard_note(log: &str) -> Option<String> {
    crate::runtime::last_run_has(log, "pipewire: no sound output device").then(|| {
        "this computer has no sound output device, so the VM's sound plays nowhere: connect \
         speakers or headphones, or see that the session's sound service (WirePlumber) runs"
            .into()
    })
}

/// What [`sound_note`] says where a recording device alone is missing.
pub const NO_MICROPHONE: &str = "this PC has no recording device (a microphone), so the VM's \
                                 microphone records silence";

/// What a start on QEMU's DirectSound (`dsound`) says of the VM's sound where Windows has no
/// output device, or no recording device ([`input_apart`]), or neither.
pub fn sound_note(backend: &str, devices: crate::os::SoundDevices) -> Option<String> {
    if backend != "dsound" {
        return None;
    }
    let output = "this PC has no sound output device: the VM is silent until you connect speakers \
                  or headphones";
    match (devices.output, devices.input) {
        (true, true) => None,
        (false, true) => Some(output.into()),
        (true, false) => Some(NO_MICROPHONE.into()),
        (false, false) => Some(format!("{output}; {NO_MICROPHONE}")),
    }
}

/// Whether a start of `vm` in `ctx` is headless, with no window to open: a headless start
/// ([`Ctx::headless`]), or one on reims-vgpu's own device whose VM's variables give
/// `REIMS_VGPU_WINDOW=0`.
pub fn headless(vm: &Vm, ctx: &Ctx) -> bool {
    let env = &vm.config.extra_env;
    ctx.headless
        || (vm.config.graphics().library()
            && env.get("REIMS_VGPU_WINDOW").is_some_and(|v| v == "0"))
}

/// Whether a start of `vm` in `ctx` opens a window on the host: none where it is headless
/// ([`headless`]); else QEMU's own, GTK's, for VMware SVGA where it can open ([`Ctx::screen`]);
/// the library's on reims-vgpu's own device on a Mac, where it is AppKit's, and elsewhere where
/// a window can open, without which the library opens none and the guest runs headless
/// (crates/reims-vgpu-window/features.md, "On Linux").
pub fn opens_window(vm: &Vm, ctx: &Ctx) -> bool {
    if headless(vm, ctx) {
        return false;
    }
    if !vm.config.graphics().library() {
        return ctx.screen;
    }
    ctx.host.os == Os::Mac || ctx.screen
}

fn common(vm: &Vm, ctx: &Ctx, a: &mut Vec<String>) -> Result<()> {
    let c = &vm.config;
    let mut push = |xs: &[&str]| a.extend(xs.iter().map(|s| s.to_string()));
    // With networking off, no default NIC; an arm64 VM keeps its own card, on no backend
    // ([`nic`]).
    if !c.network.enabled {
        push(&["-nic", "none"]);
    }
    let qemu_window = !c.graphics().library() && ctx.screen && !ctx.headless;
    push(&["-display", if qemu_window { "gtk" } else { "none" }]);
    // At an arm64 VM's first boot the guest's kernel writes its console to the serial port
    // (crate::prebuilt), which goes to a buffer in QEMU's memory, for the crash that boot can meet
    // where the host's CPU doesn't run the VM, and to the serial log, whatever the VM's logs are set
    // to: a kernel that panics resets the VM, which ends QEMU, and the log alone keeps what it said.
    // One of a boot that went well goes as the VM is finished (crate::first_boot). With logs off, an
    // arm64 VM's later starts have the buffer alone, for a report (crate::logs), but for one whose
    // counter is faster than a Mac's: its log says whether macOS could be made to count as on a Mac.
    let arm64 = c.profile == Profile::VmappleArm64;
    let first_boot = arm64 && crate::first_boot::left(vm);
    let logs = c.logs.enabled || ctx.arm64.as_ref().is_some_and(|b| b.fast_counter);
    if first_boot || arm64 && !logs {
        let (id, size) = (crate::first_boot::CONSOLE, crate::first_boot::CONSOLE_SIZE);
        let log = match first_boot {
            true => format!(",logfile={}", optp(&vm.serial_log())),
            false => String::new(),
        };
        push(&["-chardev", &format!("ringbuf,id={id},size={size}{log}")]);
        push(&["-serial", &format!("chardev:{id}")]);
    } else if logs {
        push(&["-serial", &format!("file:{}", vm.serial_log().display())]);
    } else {
        push(&["-serial", "none"]);
    }
    // QEMU's own lines are in the log whatever the VM's logs are set to, and a report sets their times
    // beside the library's and the kernel's.
    push(&["-msg", "timestamp=on"]);
    push(&["-monitor", "none"]);
    push(&[
        "-qmp",
        &format!("unix:{},server=on,wait=off", optp(&vm.qmp_socket_made())),
    ]);
    // An arm64 VM's first boot ends at the guest's reset, which its start waits for on a socket
    // of its own (crate::first_boot).
    if first_boot {
        push(&[
            "-qmp",
            &format!(
                "unix:{},server=on,wait=off",
                optp(&crate::first_boot::socket(vm))
            ),
            "-no-reboot",
        ]);
    }
    // The one keyboard of either machine, an arm64 VM's being made by QEMU itself.
    if let Some(kind) = ctx.keyboard {
        push(&["-global", &format!("usb-kbd.layout={}", kind.as_str())]);
    }
    push(&["-trace", SHUTDOWN_TRACE]);
    push(&[LAST, &vm.pidfile().to_string_lossy()]);
    Ok(())
}

/// The trace event QEMU writes a line of to its log, `qemu_system_shutdown_request reason=N`, as
/// anything asks it to shut the VM down: the guest, its window's close, a QMP `quit`, a signal
/// (system/trace-events; N is QAPI's ShutdownCause, qapi/run-state.json). Every QEMU
/// scripts/install-ctl.sh builds has the `log` trace backend, meson's default, which writes the
/// events `-trace` turns on to QEMU's stderr, the VM's log.
pub const SHUTDOWN_TRACE: &str = "qemu_system_shutdown_request";

impl Invocation {
    /// A `std::process::Command` running it.
    pub fn command(&self) -> std::process::Command {
        let mut cmd = std::process::Command::new(&self.program);
        cmd.args(&self.args);
        for k in &self.unset {
            cmd.env_remove(k);
        }
        for (k, v) in &self.env {
            cmd.env(k, v);
        }
        cmd
    }

    /// An error that names the argument or the variable with a NUL in it, where one has: no program
    /// can be given it, and the system's own error does not say which it is.
    pub fn no_nul(&self) -> Result<()> {
        let env = self.env.iter().map(|(k, v)| format!("{k}={v}"));
        let mut given = self.args.iter().cloned().chain(env);
        match given.find(|a| a.contains('\0')) {
            Some(a) => bail!("QEMU can't be given {a:?}: a NUL character is in it"),
            None => Ok(()),
        }
    }

    /// A POSIX shell script that runs it, an option and its value to a line, after making the
    /// directories it writes into ([`Invocation::dirs`]), so it runs as printed on a VM that has
    /// never started.
    pub fn shell_script(&self, comment: &str) -> String {
        let mut s = String::from("#!/bin/sh\n");
        for line in comment.lines() {
            s.push_str("# ");
            s.push_str(line);
            s.push('\n');
        }
        for d in &self.dirs {
            let mode = if d.private { "-m 700 " } else { "" };
            let path = quote(&d.path.to_string_lossy());
            s.push_str(&format!("mkdir -p {mode}{path}\n"));
        }
        for k in &self.unset {
            s.push_str(&format!("unset {k}\n"));
        }
        for (k, v) in &self.env {
            s.push_str(&format!("export {k}={}\n", quote(v)));
        }
        s.push_str("exec ");
        s.push_str(&quote(&self.program.to_string_lossy()));
        for flag in flags(&self.args) {
            s.push_str(" \\\n  ");
            s.push_str(&flag);
        }
        s.push('\n');
        s
    }

    /// A shell script that starts the VM as `reims-ctl start` does with this command, which
    /// `reims-ctl command` prints: `comment` at its head; then `ready`, the reims-ctl command that
    /// readies the VM as a start does and writes the head of its QEMU log, given this command's
    /// environment and the command itself as its last arguments, which ends the script where it
    /// fails; then QEMU, in `dir`, with this environment, its output going to `log`. That
    /// readying makes the run directories, as a start does.
    pub fn start_script(&self, comment: &str, ready: &[String], dir: &Path, log: &Path) -> String {
        let mut s = String::from("#!/bin/sh\n");
        for line in comment.lines() {
            s.push_str("# ");
            s.push_str(line);
            s.push('\n');
        }
        s.push_str("set -- ");
        s.push_str(&quote(&self.program.to_string_lossy()));
        for flag in flags(&self.args) {
            s.push_str(" \\\n  ");
            s.push_str(&flag);
        }
        s.push('\n');
        let mut readies: Vec<String> = ready.iter().map(|a| quote(a)).collect();
        for (k, v) in &self.env {
            readies.push("--set".into());
            readies.push(quote(&format!("{k}={v}")));
        }
        for k in &self.unset {
            readies.push("--unset".into());
            readies.push(quote(k));
        }
        s.push_str(&format!("{} -- \"$@\" || exit\n", readies.join(" ")));
        for k in &self.unset {
            s.push_str(&format!("unset {k}\n"));
        }
        for (k, v) in &self.env {
            s.push_str(&format!("export {k}={}\n", quote(v)));
        }
        let dir = quote(&dir.to_string_lossy());
        s.push_str(&format!("cd {dir} || exit\n"));
        let log = quote(&log.to_string_lossy());
        s.push_str(&format!("exec \"$@\" >> {log} 2>&1\n"));
        s
    }

    /// [`Invocation::start_script`] for Windows, whose shells run no `#!/bin/sh`: a command file
    /// (`.cmd`), which cmd, PowerShell and a double click run. It has the QEMU command once, in
    /// the variable QEMU, an option and its value to a line, and gives it to `ready` and runs it
    /// from there.
    ///
    /// Refused where a line would be longer than cmd takes ([`CMD_LINE`]), a value holds a line's
    /// end, which no command file can give a program, or `dir` is on a network share, which cmd
    /// can't have as its folder.
    pub fn command_file(
        &self,
        comment: &str,
        ready: &[String],
        dir: &Path,
        log: &Path,
    ) -> Result<String> {
        let mut values = (self.args.iter())
            .chain(self.env.iter().map(|(_, v)| v))
            .chain(ready);
        if values.any(|v| v.contains(['\r', '\n'])) {
            bail!(
                "a value in its command holds a line's end, which no command file of Windows' can \
                 give QEMU: reims-ctl start runs it"
            );
        }
        if dir.to_string_lossy().starts_with(r"\\") {
            bail!(
                "its folder, {}, is on a network share, where a command file of Windows' can't \
                 start it: reims-ctl start runs it",
                dir.display()
            );
        }
        let mut lines = vec!["@echo off".to_string()];
        for line in comment.lines() {
            lines.push(format!("rem {}", line.replace('%', "%%")));
        }
        lines.push("setlocal DisableDelayedExpansion".into());
        // cmd reads the command twice: as the variable is set, and where it is used.
        let twice = |a: &str| match a.contains('"') {
            true => cmd_escaped(&cmd_argument(a)),
            false => cmd_argument(a),
        };
        let mut command = format!("set QEMU={}", twice(&self.program.to_string_lossy()));
        for flag in flags_quoted(&self.args, twice) {
            command.push_str(" ^\r\n  ");
            command.push_str(&flag);
        }
        let taken = command.len();
        lines.push(command);
        let mut readies: Vec<String> = ready.iter().map(|a| cmd_argument(a)).collect();
        for (k, v) in &self.env {
            readies.push("--set".into());
            readies.push(cmd_argument(&format!("{k}={v}")));
        }
        for k in &self.unset {
            readies.push("--unset".into());
            readies.push(cmd_argument(k));
        }
        // With no number, `exit /b` after `||` ends the file as one that succeeded.
        let ready = format!("{} -- %QEMU% || exit /b 1", readies.join(" "));
        if taken + ready.len() > CMD_LINE {
            bail!(
                "its command is longer than a command file of Windows' can give a program: \
                 reims-ctl start runs it"
            );
        }
        lines.push(ready);
        for k in &self.unset {
            lines.push(format!("set \"{k}=\""));
        }
        for (k, v) in &self.env {
            let value = v.replace('%', "%%");
            lines.push(match v.contains('"') {
                true => format!("set {k}={}", cmd_escaped(&value)),
                false => format!("set \"{k}={value}\""),
            });
        }
        let path = |p: &Path| p.to_string_lossy().replace('%', "%%");
        lines.push(format!("cd /d \"{}\" || exit /b 1", path(dir)));
        lines.push(format!("%QEMU% >> \"{}\" 2>&1", path(log)));
        // cmd reads the file in the console's code page, which is seldom UTF-8.
        if lines.iter().any(|l| !l.is_ascii()) {
            lines.insert(1, "chcp 65001 >nul".into());
        }
        Ok(lines.join("\r\n") + "\r\n")
    }
}

/// The most characters of a line that cmd takes, its variables' values in their places.
const CMD_LINE: usize = 8191;

/// `args` as flags, quoted for a shell ([`quote`]): each option with the value after it, where
/// one follows that does not start with `-`, and any other argument alone. The printed scripts
/// write them one a line ([`Invocation::shell_script`], [`Invocation::start_script`]).
pub fn flags(args: &[String]) -> Vec<String> {
    flags_quoted(args, quote)
}

/// [`flags`], each argument quoted by `quote`.
fn flags_quoted(args: &[String], quote: impl Fn(&str) -> String) -> Vec<String> {
    let mut flags = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let mut flag = quote(&args[i]);
        if args[i].starts_with('-') && i + 1 < args.len() && !args[i + 1].starts_with('-') {
            flag.push(' ');
            flag.push_str(&quote(&args[i + 1]));
            i += 1;
        }
        flags.push(flag);
        i += 1;
    }
    flags
}

pub fn quote(s: &str) -> String {
    shlex::try_quote(s)
        .map(|c| c.into_owned())
        .unwrap_or_else(|_| format!("'{}'", s.replace('\'', "'\\''")))
}

/// `s` as an argument on a line of a command file, from which a program reads `s` again: in quotes,
/// in which cmd takes every character but `%` for itself, and with a backslash before a quote of
/// its own, as Windows' programs read their command lines. cmd takes such a quote for the end of
/// the others, so there each character that means something to cmd has a `^` before it instead.
fn cmd_argument(s: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || r"-_./\:=,+@".contains(c);
    if !s.is_empty() && s.chars().all(plain) {
        return s.into();
    }
    let mut quoted = String::from("\"");
    let mut backslashes = 0;
    for c in s.replace('%', "%%").chars() {
        if c == '"' {
            quoted.push_str(&r"\".repeat(backslashes + 1));
        }
        backslashes = if c == '\\' { backslashes + 1 } else { 0 };
        quoted.push(c);
    }
    quoted.push_str(&r"\".repeat(backslashes));
    quoted.push('"');
    match s.contains('"') {
        true => cmd_escaped(&quoted),
        false => quoted,
    }
}

/// `text` with a `^` before each character that means something to cmd outside quotes, which it
/// takes away as it reads the line.
fn cmd_escaped(text: &str) -> String {
    let mut escaped = String::new();
    for c in text.chars() {
        if "\"^&|<>()".contains(c) {
            escaped.push('^');
        }
        escaped.push(c);
    }
    escaped
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::host::{Arch, Os};
    use crate::vm::*;
    use std::collections::BTreeMap;

    pub(crate) fn linux() -> Host {
        Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        }
    }

    fn mac() -> Host {
        Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        }
    }

    pub(crate) fn q35_vm() -> Vm {
        Vm {
            dir: "/vms/t".into(),
            config: VmConfig {
                name: "t".into(),
                profile: Profile::Q35X86_64,
                cpus: 6,
                threads_per_core: None,
                memory_mib: 12288,
                disk: "disk.qcow2".into(),
                disk_format: ImageFormat::Qcow2,
                stop_timeout_secs: 90,
                extra_args: vec![],
                wireless: false,
                webcam: Default::default(),
                graphics: None,
                display: Display::default(),
                gpu: Gpu::default(),
                audio: Audio::default(),
                network: Network {
                    enabled: true,
                    bridged: false,
                    mac: "52:54:00:aa:bb:cc".into(),
                    ssh_port: Some(2326),
                    forwards: Vec::new(),
                },
                logs: Logs::default(),
                q35: Some(Q35 {
                    opencore: "opencore.qcow2".into(),
                    opencore_format: ImageFormat::Qcow2,
                    opencore_kept: None,
                    firmware_code: "OVMF_CODE.fd".into(),
                    firmware_vars: "OVMF_VARS.fd".into(),
                    installer: None,
                    cpu_model: default_cpu_model(),
                    cpu_flags: default_cpu_flags(),
                    disk_controller: Some(DiskController::Ahci),
                    disk_port: 3,
                }),
                vmapple: None,
                extra_env: BTreeMap::new(),
                usb: vec![],
                host_disks: vec![],
            },
        }
    }

    /// A context of a start on `host`, with no file of its own read.
    pub(crate) fn ctx(host: Host) -> Ctx {
        Ctx {
            host,
            host_cpus: 16,
            host_cores: None,
            qemu: "/q/bin/qemu".into(),
            engine: None,
            engine_store: None,
            tablet_holds: false,
            audio_backend: "pipewire".into(),
            sound: crate::os::SoundDevices {
                output: true,
                input: true,
            },
            // The tests can't list the host's real devices, so pins are trusted (missing_tool), as
            // on a host without pactl; `the_microphone_and_speaker_fall_back_when_the_pin_is_gone`
            // sets explicit device lists to drive the absent-pin path.
            pinnable: crate::os::PinnableDevices {
                missing_tool: Some("pactl"),
                ..Default::default()
            },
            nested_vmx: false,
            whpx_nested_virt_off: false,
            model_without_avx2: None,
            avx512_xstate: false,
            cpu_extra_features: Vec::new(),
            smbios_memory_type: true,
            smbios_error_correction: Some(3),
            smbios_memory_slots: None,
            cpu_brand: None,
            keyboard: None,
            screen: true,
            headless: false,
            graphics_rom: "/d/firmware/ReimsGraphics-0123456789abcdef.rom".into(),
            gpu_driver: None,
            without_nvidia: false,
            arm64: None,
            disk_qcow2_version: Some(3),
            disk_counts_lazily: false,
            starts: None,
            wireless: Default::default(),
            bridge: "br0".into(),
            webcam: None,
            bluetooth_address: None,
            bluetooth_sets: false,
        }
    }

    pub(crate) fn arm64_vm() -> Vm {
        let mut vm = q35_vm();
        let c = &mut vm.config;
        c.profile = Profile::VmappleArm64;
        c.cpus = 4;
        c.memory_mib = 8192;
        c.disk = "disk.img".into();
        c.disk_format = ImageFormat::Raw;
        c.graphics = Some(Graphics::ReimsVgpu);
        c.q35 = None;
        c.vmapple = Some(Vmapple {
            aux: "aux.img".into(),
            ecid: 0x9e35_f01e_dc0c_5536,
            serial: None,
            sip_off: false,
        });
        // The command lines below are a VM's without audio; arm64_with_audio_has_virtio_sound
        // adds it.
        c.audio.enabled = false;
        vm
    }

    pub(crate) fn arm64_ctx(host: Host) -> Ctx {
        Ctx {
            graphics_rom: std::path::PathBuf::new(),
            arm64: Some(Arm64Boot {
                ambrosia: "/d/ambrosia/ambrosia-0.1.7.bin".into(),
                bundle: "/d/prebuilt/Config-0123456789abcdef.cpio".into(),
                fast_counter: false,
            }),
            ..ctx(host)
        }
    }

    /// The machine's options on each host, as Ambrosia's boot check runs them
    /// (firmware/ambrosia/check-boot.sh): `head` is the accelerator and the RAM, which differ by
    /// host; the rest is every host's.
    /// The arm64 command line after `head`, with the xHCI controller's ports where the host is
    /// Linux, which alone gives the VM USB devices.
    fn arm64_command_line(head: &[&str], linux: bool) -> Vec<String> {
        let qmp = qmp_arg();
        let rest = [
            "-smp",
            "4",
            "-bios",
            "/d/ambrosia/ambrosia-0.1.7.bin",
            "-drive",
            "file=/vms/t/aux.img.trimmed,if=pflash,format=raw",
            "-drive",
            "file=/vms/t/disk.img,if=pflash,format=raw",
            "-drive",
            "file=/vms/t/aux.img.trimmed,if=none,id=aux,format=raw",
            "-drive",
            "file=/vms/t/disk.img,if=none,id=root,format=raw,discard=unmap",
            "-device",
            "vmapple-virtio-blk-pci,variant=aux,drive=aux",
            "-device",
            "vmapple-virtio-blk-pci,variant=root,drive=root",
            "-netdev",
            "user,id=net0,ipv6=off,hostfwd=tcp:127.0.0.1:2326-:22",
            "-device",
            "virtio-net-pci,netdev=net0,id=net0,mac=52:54:00:aa:bb:cc,romfile=",
            "-device",
            "reims-graphics-pci,id=gfx",
            "-global",
            "qemu-xhci.p2=7",
            "-global",
            "qemu-xhci.p3=7",
            "-device",
            "loader,file=/d/prebuilt/Config-0123456789abcdef.cpio,addr=0x120000000,force-raw=on",
            "-display",
            "none",
            "-chardev",
            "ringbuf,id=console,size=1048576",
            "-serial",
            "chardev:console",
            "-msg",
            "timestamp=on",
            "-monitor",
            "none",
            "-qmp",
            qmp.as_str(),
            "-trace",
            "qemu_system_shutdown_request",
            "-pidfile",
            "/vms/t/qemu.pid",
        ];
        let ports = rest.iter().position(|x| *x == "-global").unwrap();
        ["-name", "t"]
            .iter()
            .chain(head)
            .chain(&rest[..ports])
            .chain(rest[ports..ports + 4].iter().filter(|_| linux))
            .chain(&rest[ports + 4..])
            .map(|s| s.to_string())
            .collect()
    }

    /// A VM whose settings name a QEMU, accelerator, CPU, option ROM or kept OpenCore image of its
    /// own, as a reims-ctl of 2026-12-11 wrote them ([`crate::vm::RETIRED_PER_VM`]), runs with the
    /// command line of the same VM naming none, on a Linux host and on a Windows one.
    #[test]
    fn a_vms_retired_settings_leave_its_command_line_as_it_is() {
        let env = crate::testenv::Env::new("qemu-retired");
        let mut vm = q35_vm();
        vm.dir = env.root.join("t");
        std::fs::create_dir_all(&vm.dir).unwrap();
        vm.save().unwrap();
        let plain = Vm::load(&vm.dir).unwrap();
        let file = vm.dir.join(CONFIG_FILE);
        let text = std::fs::read_to_string(&file).unwrap().replacen(
            "[q35]\n",
            "[q35]\naccel = \"whpx,hyperv=off\"\ncpu = \"Haswell-noTSX,stepping=3,enforce\"\n\
             graphics_rom = \"D:/prebuilt/ReimsGraphics.rom\"\nkeep_opencore = true\n",
            1,
        );
        assert!(text.contains("keep_opencore"), "{text}");
        std::fs::write(
            &file,
            format!("qemu = \"D:/qemu/qemu-system-x86_64.exe\"\n{text}"),
        )
        .unwrap();
        let retired = Vm::load(&vm.dir).unwrap();
        let windows = Host {
            os: Os::Windows,
            arch: Arch::X86_64,
        };
        for host in [linux(), windows] {
            assert_eq!(
                invocation(&retired, &ctx(host)).unwrap().args,
                invocation(&plain, &ctx(host)).unwrap().args,
                "{host:?}"
            );
        }
    }

    /// What the guest TRIMs on an arm64 VM's disk, by the drive macOS writes to alone: the
    /// firmware's only reads. A raw disk, as `create` makes it, gives it back to the host on every
    /// host, a qcow2 one where the image keeps its clusters ([`keeps_trimmed_clusters`]).
    #[test]
    fn an_arm64_vms_disk_gives_back_what_the_guest_trims() {
        let host = |os, arch| Host { os, arch };
        let mac = host(Os::Mac, Arch::Aarch64);
        for host in [
            mac,
            host(Os::Linux, Arch::Aarch64),
            linux(),
            host(Os::Windows, Arch::X86_64),
        ] {
            for (format, version) in [
                (ImageFormat::Raw, None),
                (ImageFormat::Qcow2, Some(3)),
                (ImageFormat::Qcow2, Some(2)),
            ] {
                let mut vm = arm64_vm();
                vm.config.disk_format = format;
                let ctx = Ctx {
                    disk_qcow2_version: version,
                    ..arm64_ctx(host)
                };
                let args = invocation(&vm, &ctx).unwrap().args;
                let got: Vec<&str> = (args.iter())
                    .filter_map(|a| a.split_once(",discard="))
                    .map(|(drive, how)| {
                        assert!(drive.contains(",id=root,"), "{drive}");
                        how
                    })
                    .collect();
                let want = match version {
                    None => vec!["unmap"],
                    Some(3) if host != mac => vec!["unmap,discard-no-unref=on"],
                    _ => vec![],
                };
                assert_eq!(got, want, "{host:?}, {format:?}, {version:?}");
            }
        }
    }

    /// An arm64 VM's qcow2 disk: the guest's drive opens the image, and the firmware's flash drive,
    /// the machine's second, reads through that drive's node, which QEMU must know before it.
    #[test]
    fn an_arm64_vms_firmware_reads_a_qcow2_disk_through_the_guests_drive() {
        let mut vm = arm64_vm();
        vm.config.disk = "disk.qcow2".into();
        vm.config.disk_format = ImageFormat::Qcow2;
        let mac = Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        };
        let args = unix_paths(&invocation(&vm, &arm64_ctx(mac)).unwrap().args);
        let drives: Vec<&str> = (args.windows(2))
            .filter(|w| w[0] == "-drive")
            .map(|w| w[1].as_str())
            .collect();
        assert_eq!(
            drives,
            [
                "file=/vms/t/aux.img.trimmed,if=pflash,format=raw",
                "file=/vms/t/disk.qcow2,if=none,id=root,format=qcow2,node-name=root-disk",
                "file=/vms/t/aux.img.trimmed,if=none,id=aux,format=raw",
                "if=pflash,format=raw,readonly=on,file.driver=raw,file.file=root-disk",
            ]
        );
    }

    /// No command line opens a qcow2 image twice, which QEMU refuses ("Failed to get "write"
    /// lock"): neither an x86-64 VM's nor an arm64 VM's, on any host it runs on, with its disk in
    /// either format.
    #[test]
    fn no_command_opens_a_qcow2_image_twice() {
        let host = |os, arch| Host { os, arch };
        let (mac, linux, windows) = (
            host(Os::Mac, Arch::Aarch64),
            linux(),
            host(Os::Windows, Arch::X86_64),
        );
        for (vm, host) in [
            (q35_vm(), linux),
            (q35_vm(), windows),
            (arm64_vm(), mac),
            (arm64_vm(), linux),
            (arm64_vm(), windows),
        ] {
            for format in [ImageFormat::Raw, ImageFormat::Qcow2] {
                let mut vm = Vm {
                    dir: vm.dir.clone(),
                    config: vm.config.clone(),
                };
                vm.config.disk_format = format;
                let args = invocation(&vm, &arm64_ctx(host)).unwrap().args;
                let mut opened: Vec<&str> = (args.iter())
                    .filter(|a| a.split(',').any(|o| o == "format=qcow2"))
                    .map(|a| a.split(',').find(|o| o.starts_with("file=")).unwrap())
                    .collect();
                let all = opened.len();
                let q35 = vm.config.q35.is_some();
                let disk = format == ImageFormat::Qcow2;
                assert_eq!(all, usize::from(q35) + usize::from(disk), "{args:?}");
                opened.sort_unstable();
                opened.dedup();
                assert_eq!(opened.len(), all, "{args:?}");
            }
        }
    }

    /// An arm64 VM on an x86-64 Linux host: vmapple under TCG, a thread for each vCPU, in memfd
    /// RAM, which the library on Linux needs.
    #[test]
    fn arm64_on_x86_64_linux_runs_on_tcg() {
        let inv = invocation(&arm64_vm(), &arm64_ctx(linux())).unwrap();
        let want = arm64_command_line(
            &[
                "-accel",
                "tcg,thread=multi",
                "-cpu",
                "max,pauth-null=on",
                "-machine",
                "vmapple,uuid=0x9e35f01edc0c5536,memory-backend=ram,dump-guest-core=off",
                "-m",
                "8192M",
                "-object",
                "memory-backend-memfd,id=ram,size=8192M,share=on,prealloc=on,prealloc-threads=16",
            ],
            true,
        );
        assert_eq!(unix_paths(&inv.args), want);
    }

    /// The tablet of a VM whose CPU is emulated holds moves, and that alone is added to its command
    /// line: any other VM's has not a word of it.
    #[test]
    fn an_emulated_vms_tablet_holds_moves() {
        let args = |tablet_holds| {
            let ctx = Ctx {
                tablet_holds,
                ..arm64_ctx(linux())
            };
            invocation(&arm64_vm(), &ctx).unwrap().args
        };
        let hold = ["-global", "usb-vmapple-tablet.move-hold-us=4000"];
        let (mut held, plain) = (args(true), args(false));
        let at = held.windows(2).position(|w| w == hold).unwrap();
        held.drain(at..at + 2);
        assert_eq!(held, plain);
        assert!(!plain.iter().any(|a| a.contains("move-hold")), "{plain:?}");
    }

    /// An arm64 VM's saved serial number reaches QEMU once, beside the machine. With none saved,
    /// the command line has none, so macOS reads the "1234" it has read; and one the VM's extra
    /// arguments give is the only one there.
    #[test]
    fn arm64_gives_its_serial_number_unless_the_extra_arguments_do() {
        let mut vm = arm64_vm();
        let serials = |vm: &Vm| {
            let args = invocation(vm, &arm64_ctx(linux())).unwrap().args;
            let given = args.windows(2).filter(|w| w[1].contains("serial="));
            given.map(|w| w.join(" ")).collect::<Vec<_>>()
        };
        assert_eq!(serials(&vm), Vec::<String>::new());
        vm.config.vmapple.as_mut().unwrap().serial = Some("REIMS4K7PXW2M9Q".into());
        assert_eq!(serials(&vm), ["-global vmapple-cfg.serial=REIMS4K7PXW2M9Q"]);
        vm.config.extra_args = vec!["-global".into(), "vmapple-cfg.serial=MINE1".into()];
        assert_eq!(serials(&vm), ["-global vmapple-cfg.serial=MINE1"]);
    }

    /// An arm64 VM with audio on gets, under KVM, an x86-64 VM's two virtio sound devices on its
    /// backend, after the GPU and before the bundle, where QEMU puts them, and no HDA; under HVF,
    /// on a Mac, the same on CoreAudio, at the guest's own rate and format; under TCG, none; with
    /// audio off, none.
    #[test]
    fn arm64_with_audio_has_virtio_sound() {
        let arm_linux = Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        };
        let mut vm = arm64_vm();
        vm.config.audio.enabled = true;
        let a = unix_paths(&invocation(&vm, &arm64_ctx(arm_linux)).unwrap().args);
        assert!(
            has(
                &a,
                &[
                    "reims-graphics-pci,id=gfx",
                    "-audiodev",
                    "pipewire,id=snd0,out.fixed-settings=off,out.voices=2,in.fixed-settings=off",
                    "-device",
                    "virtio-sound-pci,id=audio,audiodev=snd0,streams=1",
                    "-device",
                    "virtio-sound-pci,id=audioin,audiodev=snd0,streams=1,input-streams=1",
                ]
            ),
            "{a:?}"
        );
        // On Linux the xHCI controller's ports and the host's USB devices, which take no PCI slot,
        // come between them and the bundle.
        let sound = a
            .iter()
            .position(|x| x.starts_with("virtio-sound-pci,id=audioin"));
        let bundle = a.iter().position(|x| x.starts_with("loader,"));
        assert!(
            matches!((sound, bundle), (Some(s), Some(b)) if s < b),
            "{a:?}"
        );
        assert!(
            !a.iter()
                .any(|x| x.contains("hda")
                    || (x.starts_with("virtio-sound-pci") && x.contains("addr="))),
            "{a:?}"
        );

        let on_mac = Ctx {
            audio_backend: "coreaudio".into(),
            ..arm64_ctx(mac())
        };
        let a = unix_paths(&invocation(&vm, &on_mac).unwrap().args);
        assert!(
            has(
                &a,
                &[
                    "reims-graphics-pci,id=gfx",
                    "-audiodev",
                    "coreaudio,id=snd0,out.fixed-settings=off,in.fixed-settings=off",
                    "-device",
                    "virtio-sound-pci,id=audio,audiodev=snd0,streams=1",
                    "-device",
                    "virtio-sound-pci,id=audioin,audiodev=snd0,streams=1,input-streams=1",
                ]
            ),
            "{a:?}"
        );

        // An x86-64 Linux host runs it on TCG.
        let a = invocation(&vm, &arm64_ctx(linux())).unwrap().args;
        assert!(
            !a.iter()
                .any(|x| x == "-audiodev" || x.contains("virtio-sound")),
            "{a:?}"
        );

        vm.config.audio.enabled = false;
        let a = invocation(&vm, &arm64_ctx(arm_linux)).unwrap().args;
        assert!(
            !a.iter()
                .any(|x| x == "-audiodev" || x.contains("virtio-sound")),
            "{a:?}"
        );
    }

    /// On arm64 Linux the same machine runs on KVM.
    #[test]
    fn arm64_on_arm64_linux_runs_on_kvm() {
        let arm_linux = Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        };
        let inv = invocation(&arm64_vm(), &arm64_ctx(arm_linux)).unwrap();
        let want = arm64_command_line(
            &[
                "-accel",
                "kvm",
                "-machine",
                "vmapple,uuid=0x9e35f01edc0c5536,memory-backend=ram,dump-guest-core=off",
                "-m",
                "8192M",
                "-object",
                "memory-backend-memfd,id=ram,size=8192M,share=on,prealloc=on,prealloc-threads=16",
            ],
            true,
        );
        assert_eq!(unix_paths(&inv.args), want);
    }

    /// On a Mac it runs on HVF, the GIC in the kernel, in QEMU's own RAM: macOS has no memfd,
    /// and QEMU there refuses `dump-guest-core=off`.
    #[test]
    fn arm64_on_a_mac_runs_on_hvf() {
        let inv = invocation(&arm64_vm(), &arm64_ctx(mac())).unwrap();
        let want = arm64_command_line(
            &[
                "-accel",
                "hvf,kernel-irqchip=on",
                "-machine",
                "vmapple,uuid=0x9e35f01edc0c5536",
                "-m",
                "8192M",
            ],
            false,
        );
        assert_eq!(unix_paths(&inv.args), want);
        // The library's window is its own, as for an x86-64 VM.
        assert!(inv.unset.contains(&"REIMS_VGPU_WINDOW".to_string()));
    }

    /// The device has the VM's displays and their windows' first size; the VM's logs, its
    /// network and its ECID reach the command; and what an arm64 VM can't have is refused.
    #[test]
    fn arm64_takes_the_vms_settings() {
        let mut vm = arm64_vm();
        vm.config.display.count = 2;
        vm.config.display.resolution = "2560x1440".into();
        vm.config.logs.enabled = true;
        vm.config.network.ssh_port = None;
        vm.config.vmapple.as_mut().unwrap().ecid = 7;
        let inv = invocation(&vm, &arm64_ctx(mac())).unwrap();
        assert!(has(
            &inv.args,
            &[
                "-device",
                "reims-graphics-pci,id=gfx,displays=2,resolution=2560x1440"
            ]
        ));
        assert!(has(
            &inv.args,
            &["-machine", "vmapple,uuid=0x0000000000000007"]
        ));
        assert!(has(&inv.args, &["-netdev", "user,id=net0,ipv6=off"]));
        assert!(has(&inv.args, &["-serial", "file:/vms/t/logs/serial.log"]));
        assert!(inv.env.iter().any(|(k, _)| k == "REIMS_VGPU_LOG"));
        vm.config.network.enabled = false;
        let inv = invocation(&vm, &arm64_ctx(mac())).unwrap();
        assert!(has(&inv.args, &["-nic", "none"]));
        assert!(
            has(
                &inv.args,
                &[
                    "-device",
                    "virtio-net-pci,id=net0,mac=52:54:00:aa:bb:cc,romfile="
                ]
            ),
            "{:?}",
            inv.args
        );
        assert!(!inv.args.iter().any(|a| a == "-netdev"));

        let mut svga = arm64_vm();
        svga.config.graphics = Some(Graphics::VmwareSvga);
        assert!(invocation(&svga, &arm64_ctx(mac())).is_err());
        let mut usb = arm64_vm();
        usb.config.usb = vec![UsbDevice {
            id: "1234:5678".into(),
            port: None,
            name: String::new(),
            serial: None,
        }];
        let e = invocation(&usb, &arm64_ctx(mac())).unwrap_err();
        assert_eq!(e.to_string(), crate::usb::ONLY);
        assert!(invocation(&arm64_vm(), &ctx(mac())).is_err(), "no Ambrosia");
    }

    /// On a Linux host an arm64 VM takes the host's USB devices as an x86-64 VM does, on the
    /// machine's own xHCI controller's bus, after its seven ports' globals, before the bundle.
    #[test]
    fn arm64_usb_devices_are_passed_through_on_the_machines_controller() {
        let arm_linux = Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        };
        let mut vm = arm64_vm();
        vm.config.usb = vec![
            UsbDevice {
                id: "1050:0407".into(),
                port: None,
                name: "Yubico YubiKey".into(),
                serial: None,
            },
            UsbDevice {
                id: "0403:6001".into(),
                port: Some("3-2.1".into()),
                name: "FTDI FT232R".into(),
                serial: None,
            },
        ];
        for host in [arm_linux, linux()] {
            let a = unix_paths(&invocation(&vm, &arm64_ctx(host)).unwrap().args);
            assert!(
                has(
                    &a,
                    &[
                        "-global",
                        "qemu-xhci.p2=7",
                        "-global",
                        "qemu-xhci.p3=7",
                        "-device",
                        "usb-host,id=usb-1050-0407,bus=usb-bus.0,vendorid=0x1050,productid=0x0407",
                        "-device",
                        "usb-host,id=usb-0403-6001-3-2.1,bus=usb-bus.0,vendorid=0x0403,\
                         productid=0x6001,hostbus=3,hostport=2.1",
                        "-device",
                    ]
                ),
                "{a:?}"
            );
            assert!(!a.iter().any(|x| x.contains("xhci.0")), "{a:?}");
            // The machine's own controller alone: arm64 VMs take four devices on it.
            assert!(!a.iter().any(|x| x.starts_with("qemu-xhci,")), "{a:?}");
        }
    }

    fn has(args: &[String], pair: &[&str]) -> bool {
        let args = unix_paths(args);
        args.windows(pair.len())
            .any(|w| w.iter().zip(pair).all(|(a, b)| a == b))
    }

    /// `-qmp`'s value for the VM these tests make, in `/vms/t`, as [`unix_paths`] gives it:
    /// `unix:/vms/t/qmp.sock,server=on,wait=off`, and on Windows its socket in the runtime
    /// directory, as every VM's is there (`vm::qmp_socket_outside`).
    fn qmp_arg() -> String {
        let socket = q35_vm().qmp_socket_made();
        unix_paths(&[format!("unix:{},server=on,wait=off", optp(&socket))]).remove(0)
    }

    /// `args` with the `/` these tests' paths have where Windows joins the VM's paths with `\`.
    fn unix_paths(args: &[String]) -> Vec<String> {
        args.iter()
            .map(|a| {
                if cfg!(windows) {
                    a.replace('\\', "/")
                } else {
                    a.clone()
                }
            })
            .collect()
    }

    /// A q35 VM's whole command line on Linux, in order: what another host's profile leaves as
    /// it is. The VM has wireless off, as each has unless told, so it is the one VMs had before
    /// reims-ctl had wireless, byte for byte, with what a start asks of the host for it.
    #[test]
    fn q35_on_linux_is_this_command_line() {
        let vm = q35_vm();
        assert!(!vm.config.wireless);
        let wireless = crate::wireless::given(&vm, linux());
        let ctx = Ctx {
            bluetooth_address: crate::wireless::address_file(
                &vm,
                wireless.bluetooth,
                Path::new("/q/bin/qemu"),
            ),
            wireless,
            ..ctx(linux())
        };
        let inv = invocation(&vm, &ctx).unwrap();
        let osk = format!("isa-applesmc,osk={OSK}");
        let qmp = qmp_arg();
        let want = [
            "-name",
            "t",
            "-machine",
            "q35,sata=off,memory-backend=ram,dump-guest-core=off,max-ram-below-4g=1G",
            "-object",
            "memory-backend-memfd,id=ram,size=12288M,share=on,prealloc=on,prealloc-threads=16",
            "-accel",
            "kvm",
            "-m",
            "12288M",
            "-cpu",
            "Skylake-Client-noTSX-IBRS,kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on,\
             +ssse3,+sse4.2,+popcnt,+avx,+aes,+xsave,+xsaveopt,check",
            "-smp",
            "6,sockets=1,cores=6,threads=1",
            "-global",
            "ICH9-LPC.acpi-pci-hotplug-with-bridge-support=off",
            "-global",
            "ICH9-LPC.disable_s3=1",
            "-device",
            "pcie-root-port,bus=pcie.0,addr=0x1,slot=1,speed=16,width=32",
            "-device",
            &osk,
            "-drive",
            "if=pflash,format=raw,readonly=on,file=/vms/t/OVMF_CODE.fd",
            "-drive",
            "if=pflash,format=raw,file=/vms/t/OVMF_VARS.fd",
            "-smbios",
            "type=2",
            "-smbios",
            "type=16,error_correction=3",
            "-smbios",
            "type=17,speed=2666,memory_type=26",
            "-device",
            "ich9-ahci,id=sata,addr=0x2",
            "-drive",
            "id=opencore,if=none,format=qcow2,file=/vms/t/opencore.qcow2",
            "-device",
            "ide-hd,bus=sata.2,drive=opencore,bootindex=1",
            "-drive",
            "id=disk,if=none,format=qcow2,file=/vms/t/disk.qcow2,l2-cache-size=32M",
            "-device",
            "ide-hd,bus=sata.3,drive=disk,rotation_rate=1",
            "-netdev",
            "user,id=net0,ipv6=off,hostfwd=tcp:127.0.0.1:2326-:22",
            "-device",
            "virtio-net-pci,netdev=net0,id=net0,mac=52:54:00:aa:bb:cc,addr=0x3",
            "-vga",
            "none",
            "-device",
            "reims-graphics-pci,id=gfx,bus=pcie.0,addr=0x4,\
             romfile=/d/firmware/ReimsGraphics-0123456789abcdef.rom,displays=4,connected=1",
            "-device",
            "qemu-xhci,id=xhci,addr=0x5,conditional-intr-mapping=on,p2=7,p3=7",
            "-device",
            "usb-kbd,id=kbd,bus=xhci.0",
            "-device",
            "usb-tablet,id=tablet,bus=xhci.0",
            "-audiodev",
            "pipewire,id=snd0,out.fixed-settings=off,out.voices=2,in.fixed-settings=off",
            "-device",
            "virtio-sound-pci,id=audio,audiodev=snd0,addr=0x7,streams=1",
            "-device",
            "virtio-sound-pci,id=audioin,audiodev=snd0,addr=0x8,streams=1,input-streams=1",
            "-device",
            "ich9-intel-hda,id=hda,addr=0x1b",
            "-device",
            "hda-output,bus=hda.0,audiodev=snd0,ahead-ms=4000",
            "-display",
            "none",
            "-serial",
            "none",
            "-msg",
            "timestamp=on",
            "-monitor",
            "none",
            "-qmp",
            qmp.as_str(),
            "-trace",
            "qemu_system_shutdown_request",
            "-pidfile",
            "/vms/t/qemu.pid",
        ];
        assert_eq!(unix_paths(&inv.args), want);
    }

    /// On Windows the machine runs on WHPX, its RAM shared memory of QEMU's RAM backend, which
    /// reims-vgpu's QEMU makes a pagefile-backed section there, without `dump-guest-core=off`,
    /// which QEMU on Windows refuses; the rest of the command line is Linux's.
    #[test]
    fn q35_on_windows_runs_on_whpx_in_shared_ram() {
        let windows = Host {
            os: Os::Windows,
            arch: Arch::X86_64,
        };
        let w = unix_paths(&invocation(&q35_vm(), &ctx(windows)).unwrap().args);
        let mut want = unix_paths(&invocation(&q35_vm(), &ctx(linux())).unwrap().args);
        for (option, value) in [
            (
                "-machine",
                "q35,sata=off,memory-backend=ram,max-ram-below-4g=1G",
            ),
            ("-object", "memory-backend-ram,id=ram,size=12288M,share=on"),
            ("-accel", "whpx"),
        ] {
            let i = want.iter().position(|a| a == option).unwrap();
            want[i + 1] = value.to_string();
        }
        assert_eq!(w, want);
        assert!(!w.iter().any(|a| a.contains("dump-guest-core")));
    }

    /// On a Windows host no drive names an AIO, so each takes QEMU's thread pool, as on Linux
    /// and macOS: an x86-64 VM's on every controller, in either format and with the installer
    /// attached or not, and an arm64 VM's (docs/qemu.md, "Windows hosts: the guest's disk").
    #[test]
    fn on_windows_no_drive_names_an_aio() {
        let windows = Host {
            os: Os::Windows,
            arch: Arch::X86_64,
        };
        let aio = |a: &[String]| -> Vec<String> {
            unix_paths(a)
                .into_iter()
                .filter(|x| x.contains("aio="))
                .collect()
        };
        for controller in [
            DiskController::Ahci,
            DiskController::Nvme,
            DiskController::Virtio,
        ] {
            for installer in [false, true] {
                for raw in [false, true] {
                    let mut vm = q35_vm();
                    let q = vm.config.q35.as_mut().unwrap();
                    q.disk_controller = Some(controller);
                    if installer {
                        q.installer = Some("/isos/BaseSystem.img".into());
                    }
                    if raw {
                        vm.config.disk = "disk.img".into();
                        vm.config.disk_format = ImageFormat::Raw;
                    }
                    let a = invocation(&vm, &ctx(windows)).unwrap().args;
                    assert!(
                        aio(&a).is_empty(),
                        "{controller:?} {installer} {raw}: {a:?}"
                    );
                }
            }
        }
        let a = invocation(&arm64_vm(), &arm64_ctx(windows)).unwrap().args;
        assert!(aio(&a).is_empty(), "{a:?}");
    }

    #[test]
    fn q35_on_linux_has_the_measured_devices() {
        let inv = invocation(&q35_vm(), &ctx(linux())).unwrap();
        let a = &inv.args;
        for pair in [
            &[
                "-machine",
                "q35,sata=off,memory-backend=ram,dump-guest-core=off,max-ram-below-4g=1G",
            ][..],
            &[
                "-object",
                "memory-backend-memfd,id=ram,size=12288M,share=on,prealloc=on,prealloc-threads=16",
            ],
            &["-accel", "kvm", "-m", "12288M"],
            &["-smp", "6,sockets=1,cores=6,threads=1"],
            &["-device", &format!("isa-applesmc,osk={OSK}")],
            &[
                "-drive",
                "if=pflash,format=raw,readonly=on,file=/vms/t/OVMF_CODE.fd",
            ],
            &["-device", "ich9-ahci,id=sata,addr=0x2"],
            &["-device", "ide-hd,bus=sata.2,drive=opencore,bootindex=1"],
            &[
                "-drive",
                "id=disk,if=none,format=qcow2,file=/vms/t/disk.qcow2,l2-cache-size=32M",
                "-device",
                "ide-hd,bus=sata.3,drive=disk,rotation_rate=1",
            ],
            &[
                "-netdev",
                "user,id=net0,ipv6=off,hostfwd=tcp:127.0.0.1:2326-:22",
            ],
            &["-vga", "none"],
            &[
                "-device",
                "reims-graphics-pci,id=gfx,bus=pcie.0,addr=0x4,\
                 romfile=/d/firmware/ReimsGraphics-0123456789abcdef.rom,displays=4,connected=1",
            ],
            &[
                "-device",
                "qemu-xhci,id=xhci,addr=0x5,conditional-intr-mapping=on,p2=7,p3=7",
            ],
            &[
                "-audiodev",
                "pipewire,id=snd0,out.fixed-settings=off,out.voices=2,in.fixed-settings=off",
            ],
            &[
                "-device",
                "virtio-sound-pci,id=audio,audiodev=snd0,addr=0x7,streams=1",
                "-device",
                "virtio-sound-pci,id=audioin,audiodev=snd0,addr=0x8,streams=1,input-streams=1",
            ],
            &["-device", "ich9-intel-hda,id=hda,addr=0x1b"],
            &[
                "-device",
                "hda-output,bus=hda.0,audiodev=snd0,ahead-ms=4000",
            ],
            &["-display", "none"],
            &["-qmp", &qmp_arg()],
            &["-trace", "qemu_system_shutdown_request"],
            &["-pidfile", "/vms/t/qemu.pid"],
        ] {
            assert!(has(a, pair), "missing {pair:?} in {a:?}");
        }
        assert!(!a.iter().any(|x| x == "-usb"), "no EHCI");
        assert!(
            !a.iter().any(|x| x.starts_with("nvme,")),
            "the disk on SATA alone"
        );
        assert!(!a.iter().any(|x| x.contains("usb-audio")));
        assert!(!a.iter().any(|x| x.contains("installer")), "no installer");
        assert!(inv.unset.contains(&"REIMS_VGPU_WINDOW".to_string()));
        assert!(!inv.unset.contains(&"REIMS_VGPU_LOG".to_string()));
    }

    /// A Linux VM's RAM is preallocated by as many threads as the host has CPUs, whatever the
    /// guest's vCPUs, on either machine and either architecture of the host: the prealloc runs
    /// before any vCPU does, and QEMU takes at most the host's online CPUs, 32, and one thread for
    /// each 64 MiB of the RAM (`util/oslib-posix.c`).
    #[test]
    fn a_linux_vms_ram_is_preallocated_on_the_hosts_cpus() {
        let vm = q35_vm();
        let c = Ctx {
            host_cpus: 20,
            ..ctx(linux())
        };
        let a = invocation(&vm, &c).unwrap().args;
        let backend =
            "memory-backend-memfd,id=ram,size=12288M,share=on,prealloc=on,prealloc-threads=20";
        assert!(has(&a, &["-object", backend]), "{a:?}");
        assert!(has(&a, &["-smp", "6,sockets=1,cores=6,threads=1"]), "{a:?}");
        for arch in [Arch::X86_64, Arch::Aarch64] {
            let c = Ctx {
                host_cpus: 20,
                ..arm64_ctx(Host {
                    os: Os::Linux,
                    arch,
                })
            };
            let a = invocation(&arm64_vm(), &c).unwrap().args;
            let backend =
                "memory-backend-memfd,id=ram,size=8192M,share=on,prealloc=on,prealloc-threads=20";
            assert!(has(&a, &["-object", backend]), "{a:?}");
        }
    }

    /// A VM asking for more vCPUs than the host's process may run on gets the host's count, its
    /// topology made for that count: an x86-64 VM of 16 on a host of 7 gets 7 cores of one
    /// socket, and one on a host of 16 all 16; an arm64 VM of 4 on a host of 3 gets 3.
    #[test]
    fn a_vm_asking_above_the_hosts_cpus_gets_the_hosts_count() {
        let mut vm = q35_vm();
        vm.config.cpus = 16;
        let c = Ctx {
            host_cpus: 7,
            ..ctx(linux())
        };
        let a = invocation(&vm, &c).unwrap().args;
        assert!(has(&a, &["-smp", "7,sockets=1,cores=7,threads=1"]), "{a:?}");
        let c = Ctx {
            host_cpus: 16,
            ..ctx(linux())
        };
        let a = invocation(&vm, &c).unwrap().args;
        assert!(
            has(&a, &["-smp", "16,sockets=1,cores=16,threads=1"]),
            "{a:?}"
        );
        let c = Ctx {
            host_cpus: 3,
            ..arm64_ctx(linux())
        };
        let a = invocation(&arm64_vm(), &c).unwrap().args;
        assert!(has(&a, &["-smp", "3"]), "{a:?}");
    }

    /// An x86-64 VM's vCPUs are laid out for the host at each start: 16 are 8 cores of two threads
    /// on a host of 8 such cores, and 8 there are 8 cores, as they were. Threads that its settings
    /// name are its cores'.
    #[test]
    fn a_vm_with_more_vcpus_than_the_hosts_cores_gets_two_threads_on_each() {
        let mut vm = q35_vm();
        let cores = crate::create::HostCores {
            performance: 8,
            efficiency: 0,
        };
        let ctx = Ctx {
            host_cores: Some(cores),
            ..ctx(linux())
        };
        for (cpus, threads, smp) in [
            (16, None, "16,sockets=1,cores=8,threads=2"),
            (8, None, "8,sockets=1,cores=8,threads=1"),
            (16, Some(1), "16,sockets=1,cores=16,threads=1"),
            (8, Some(2), "8,sockets=1,cores=4,threads=2"),
        ] {
            (vm.config.cpus, vm.config.threads_per_core) = (cpus, threads);
            let a = invocation(&vm, &ctx).unwrap().args;
            assert!(has(&a, &["-smp", smp]), "{a:?}");
        }
    }

    /// The webcam a start gives a VM is one more of its USB devices, after those it is given by name,
    /// and the controllers are counted with it; with none, the command is as it was.
    #[test]
    fn the_webcam_is_the_last_usb_device() {
        let camera = UsbDevice {
            id: "046d:0825".into(),
            port: None,
            name: String::new(),
            serial: None,
        };
        let key = UsbDevice {
            id: "1050:0407".into(),
            ..camera.clone()
        };
        let mut vm = q35_vm();
        let hosts = |a: &[String]| -> Vec<String> {
            a.iter()
                .filter(|x| x.starts_with("usb-host") || x.starts_with("qemu-xhci"))
                .map(|x| x.split(",vendorid").next().unwrap().to_string())
                .collect()
        };
        let without = hosts(&invocation(&vm, &ctx(linux())).unwrap().args);
        assert_eq!(without.len(), 1, "{without:?}");
        vm.config.usb = vec![key.clone()];
        let with = Ctx {
            webcam: Some(camera.clone()),
            ..ctx(linux())
        };
        let a = hosts(&invocation(&vm, &with).unwrap().args);
        assert_eq!(a.len(), 4, "{a:?}");
        assert_eq!(a[2], "usb-host,id=usb-1050-0407,bus=xhci.0");
        assert_eq!(a[3], "usb-host,id=usb-046d-0825,bus=xhci.0");
        let with = Ctx {
            webcam: Some(camera),
            ..arm64_ctx(linux())
        };
        let a = hosts(&invocation(&arm64_vm(), &with).unwrap().args);
        assert_eq!(a.last().unwrap(), "usb-host,id=usb-046d-0825,bus=usb-bus.0");
    }

    /// The host's USB devices a VM is given are on its xHCI controller after the keyboard and
    /// the tablet, each by its IDs, and by its port where it was chosen beside a twin; with any
    /// given, a second controller is there from the start, at slot 9, idle.
    #[test]
    fn usb_devices_are_passed_through_after_the_keyboard_and_tablet() {
        let mut vm = q35_vm();
        vm.config.usb = vec![
            UsbDevice {
                id: "1050:0407".into(),
                port: None,
                name: "Yubico YubiKey".into(),
                serial: None,
            },
            UsbDevice {
                id: "0403:6001".into(),
                port: Some("3-2.1".into()),
                name: "FTDI FT232R".into(),
                serial: None,
            },
        ];
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        let tablet = a
            .iter()
            .position(|x| x == "usb-tablet,id=tablet,bus=xhci.0")
            .unwrap();
        assert_eq!(
            a[tablet + 1..tablet + 5],
            [
                "-device",
                "usb-host,id=usb-1050-0407,bus=xhci.0,vendorid=0x1050,productid=0x0407",
                "-device",
                "usb-host,id=usb-0403-6001-3-2.1,bus=xhci.0,vendorid=0x0403,productid=0x6001,\
                 hostbus=3,hostport=2.1",
            ]
        );
        assert!(
            has(
                &a,
                &[
                    "-device",
                    "qemu-xhci,id=xhci,addr=0x5,conditional-intr-mapping=on,p2=7,p3=7",
                    "-device",
                    "qemu-xhci,id=xhci1,addr=0x9,conditional-intr-mapping=on,p2=7,p3=7",
                    "-device",
                    "usb-kbd,id=kbd,bus=xhci.0",
                ]
            ),
            "{a:?}"
        );
        assert!(!a.iter().any(|x| x.contains("bus=xhci1.0")), "{a:?}");
        // None chosen: none passed through, and the first controller alone, as before.
        let a = invocation(&q35_vm(), &ctx(linux())).unwrap().args;
        assert!(!a.iter().any(|x| x.starts_with("usb-host")), "{a:?}");
        assert_eq!(a.iter().filter(|x| x.starts_with("qemu-xhci")).count(), 1);
    }

    /// The VM's keyboard says it is of the host's kind, on both machines, so that macOS doesn't ask
    /// at the first login; a QEMU whose keyboard has no layout is given none
    #[test]
    fn the_keyboard_is_of_the_hosts_kind() {
        use crate::keyboard::Kind;
        let command =
            |vm: &Vm, ctx: Ctx, keyboard| invocation(vm, &Ctx { keyboard, ..ctx }).unwrap().args;
        for (kind, layout) in [
            (Kind::Ansi, "usb-kbd.layout=ansi"),
            (Kind::Iso, "usb-kbd.layout=iso"),
            (Kind::Jis, "usb-kbd.layout=jis"),
        ] {
            let x86 = command(&q35_vm(), ctx(linux()), Some(kind));
            assert!(has(&x86, &["-global", layout]), "{x86:?}");
            let arm = command(&arm64_vm(), arm64_ctx(mac()), Some(kind));
            assert!(has(&arm, &["-global", layout]), "{arm:?}");
        }
        let none = command(&q35_vm(), ctx(linux()), None);
        assert!(!none.iter().any(|x| x.contains("layout=")), "{none:?}");
    }

    /// The q35 slot of each PCI device a command gives the machine, and the machine's own: 0 the
    /// host bridge and 31 ICH9's LPC and SMBus functions. A device that names no slot is on a bus
    /// of its own (AHCI's, a USB controller's, HDA's) or ISA's; one on the root bus without a
    /// slot fails, since QEMU would give it the first free one, which a later device may name.
    fn q35_slots(a: &[String]) -> Vec<u8> {
        let mut slots = vec![0x00, 0x1f];
        for (i, x) in a.iter().enumerate() {
            if i == 0 || a[i - 1] != "-device" {
                continue;
            }
            let opts: Vec<&str> = x.split(',').collect();
            match opts.iter().find_map(|o| o.strip_prefix("addr=")) {
                Some(addr) => {
                    let slot = addr.trim_start_matches("0x").split('.').next().unwrap();
                    slots.push(u8::from_str_radix(slot, 16).unwrap());
                }
                None => assert!(
                    opts[0].starts_with("isa-")
                        || opts
                            .iter()
                            .any(|o| o.starts_with("bus=") && *o != "bus=pcie.0"),
                    "{x} has no slot"
                ),
            }
        }
        slots
    }

    /// An x86-64 VM's start has the xHCI controllers its USB devices need with four ports to
    /// spare (usb::controllers), each after the first at its own slot from 9, below ICH9's, where
    /// no other device of the machine is, whatever its settings: OpenCore on NVMe at 11 where no
    /// installer or host disk brings AHCI back, or on AHCI at 2. The first four devices stay on
    /// the first controller and the rest go six to a controller, in the settings' order.
    #[test]
    fn more_usb_controllers_take_free_slots_and_six_devices_each() {
        let device = |i: usize| UsbDevice {
            id: format!("1050:{i:04x}"),
            port: None,
            name: String::new(),
            serial: None,
        };
        let max = crate::usb::devices_max(Profile::Q35X86_64);
        for n in [5, 7, 11, 13, max] {
            let mut vm = q35_vm();
            vm.config.usb = (1..=n).map(device).collect();
            // (audio, network, the disk's controller, an installer, a host disk)
            for (audio, net, disk, installer, host_disk) in [
                (true, true, DiskController::Nvme, false, false),
                (false, false, DiskController::Nvme, false, false),
                (true, true, DiskController::Nvme, true, false),
                (true, true, DiskController::Nvme, false, true),
                (true, true, DiskController::Virtio, false, false),
                (false, true, DiskController::Ahci, true, true),
            ] {
                vm.config.audio.enabled = audio;
                vm.config.network.enabled = net;
                let q = vm.config.q35.as_mut().unwrap();
                q.disk_controller = Some(disk);
                q.installer = installer.then(|| "/isos/BaseSystem.img".into());
                vm.config.host_disks = if host_disk {
                    vec![HostDiskChoice {
                        path: "/dev/disk/by-id/ata-WDC_WD40EFRX".into(),
                        name: String::new(),
                    }]
                } else {
                    vec![]
                };
                for g in [Graphics::ReimsVgpu, Graphics::VmwareSvga] {
                    vm.config.graphics = Some(g);
                    let a = invocation(&vm, &ctx(linux())).unwrap().args;
                    let setup = format!("{n} {audio} {net} {disk:?} {installer} {host_disk} {g:?}");
                    // Every slot is a slot of one device.
                    let mut slots = q35_slots(&a);
                    let all = slots.len();
                    slots.sort_unstable();
                    slots.dedup();
                    assert_eq!(slots.len(), all, "{setup}: {a:?}");
                    let controllers: Vec<&String> =
                        a.iter().filter(|x| x.starts_with("qemu-xhci,")).collect();
                    let k = crate::usb::controllers(Profile::Q35X86_64, n);
                    assert_eq!(controllers.len(), k, "{setup}");
                    for (i, c) in controllers.iter().enumerate().skip(1) {
                        assert_eq!(**c, crate::usb::more_controller_arg(i).unwrap());
                    }
                    for i in 0..n {
                        let want = match i {
                            0..4 => "xhci.0".to_string(),
                            _ => format!("xhci{}.0", 1 + (i - 4) / 6),
                        };
                        let arg = format!(
                            "usb-host,id=usb-1050-{:04x},bus={want},vendorid=0x1050,\
                             productid={:#06x}",
                            i + 1,
                            i + 1
                        );
                        assert!(a.contains(&arg), "{setup}: {arg} in {a:?}");
                    }
                }
            }
        }
        let mut vm = q35_vm();
        vm.config.usb = (1..=max).map(device).collect();
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(
            a.iter()
                .any(|x| x.starts_with("qemu-xhci,id=xhci16,addr=0x1a,")),
            "{a:?}"
        );
    }

    /// The host's disks a VM is given follow its own disks, each on a free AHCI port: a raw
    /// node, never probed for an image format, over `host_device`, with the host's cache
    /// bypassed and QEMU's lock on; with no boot index, so OpenCore's image, the only one with
    /// one, boots first. None given, the command is as it was; another host or an arm64 VM
    /// refuses them.
    #[test]
    fn host_disks_are_raw_drives_on_free_sata_ports_after_the_vms_own() {
        let mut vm = q35_vm();
        vm.config.q35.as_mut().unwrap().installer = Some("/isos/install.img".into());
        vm.config.host_disks = vec![
            HostDiskChoice {
                path: "/dev/disk/by-id/ata-WDC_WD40EFRX-68N32N0_WD-WCC7K1234567".into(),
                name: "WDC WD40EFRX-68N, 4 TB".into(),
            },
            HostDiskChoice {
                path: "/dev/disk/by-id/usb-SanDisk_Cruzer_Blade_4C53-0:0".into(),
                name: String::new(),
            },
        ];
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        let installer = a
            .iter()
            .position(|x| x == "ide-hd,bus=sata.4,drive=installer")
            .unwrap();
        assert_eq!(
            a[installer + 1..installer + 13],
            [
                "-blockdev",
                "driver=host_device,node-name=hostdisk0-file,\
                 filename=/dev/disk/by-id/ata-WDC_WD40EFRX-68N32N0_WD-WCC7K1234567,\
                 cache.direct=on,locking=on",
                "-blockdev",
                "driver=raw,node-name=hostdisk0,file=hostdisk0-file",
                "-device",
                "ide-hd,bus=sata.0,drive=hostdisk0",
                "-blockdev",
                "driver=host_device,node-name=hostdisk1-file,\
                 filename=/dev/disk/by-id/usb-SanDisk_Cruzer_Blade_4C53-0:0,cache.direct=on,\
                 locking=on",
                "-blockdev",
                "driver=raw,node-name=hostdisk1,file=hostdisk1-file",
                "-device",
                "ide-hd,bus=sata.1,drive=hostdisk1",
            ]
        );
        let booting: Vec<&String> = a.iter().filter(|x| x.contains("bootindex")).collect();
        assert_eq!(booting, ["ide-hd,bus=sata.2,drive=opencore,bootindex=1"]);
        // A third takes port 5, past the installer's.
        vm.config.host_disks.push(HostDiskChoice {
            path: "/dev/loop7".into(),
            name: String::new(),
        });
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(
            a.contains(&"ide-hd,bus=sata.5,drive=hostdisk2".to_string()),
            "{a:?}"
        );
        // None given: no node and no drive of the host's.
        let a = invocation(&q35_vm(), &ctx(linux())).unwrap().args;
        assert!(
            !a.iter().any(|x| x == "-blockdev" || x.contains("hostdisk")),
            "{a:?}"
        );
        // Windows passes none through, nor does an arm64 VM.
        let windows = Host {
            os: Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let e = invocation(&vm, &ctx(windows)).unwrap_err().to_string();
        assert!(e.contains(crate::disks::ONLY), "{e}");
        let mut arm = arm64_vm();
        arm.config.host_disks = vm.config.host_disks.clone();
        let e = invocation(&arm, &arm64_ctx(linux()))
            .unwrap_err()
            .to_string();
        assert!(e.contains(crate::disks::ONLY), "{e}");
    }

    /// An arm64 VM in its first boot, which the restore's copies in its directory mark
    /// (`isc.pre-eacs` and `aux.pre-eacs`), ends at its guest's reset rather than booting again
    /// (`-no-reboot`), and its QEMU serves a second QMP socket beside the VM's own, the one a
    /// start waits on for that end; a VM past its first boot has neither.
    #[test]
    fn an_arm64_first_boot_ends_at_its_reset_with_a_socket_to_wait_on() {
        use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
        let dir = crate::testenv::SocketDir::new("first-boot-args");
        let mut vm = arm64_vm();
        vm.dir = dir.0.clone();
        let qmps = |args: &[String]| -> Vec<String> {
            args.windows(2)
                .filter(|w| w[0] == "-qmp")
                .map(|w| w[1].clone())
                .collect()
        };
        let qmp = |s: &Path| format!("unix:{},server=on,wait=off", optp(s));
        let finished = invocation(&vm, &arm64_ctx(mac())).unwrap();
        assert!(!finished.args.iter().any(|a| a == "-no-reboot"));
        assert_eq!(qmps(&finished.args), [qmp(&vm.qmp_socket_made())]);
        for f in [EACS_ISC, EACS_AUX] {
            std::fs::write(vm.dir.join(f), "").unwrap();
        }
        let first = invocation(&vm, &arm64_ctx(mac())).unwrap();
        assert!(
            first.args.iter().any(|a| a == "-no-reboot"),
            "{:?}",
            first.args
        );
        let waiter = vm.qmp_socket_made().with_extension("fb");
        assert_eq!(
            qmps(&first.args),
            [qmp(&vm.qmp_socket_made()), qmp(&waiter)]
        );
    }

    /// The console the guest's kernel writes at an arm64 VM's first boot goes to serial.log with the
    /// VM's logs off too, on every host, since a panic there ends QEMU, and what its memory alone
    /// held would be lost; and to a buffer in QEMU's memory, for the start that waits on that boot. The
    /// boots after it write serial.log where the logs are on, and the buffer alone where they are off.
    #[test]
    fn an_arm64_first_boots_console_outlives_its_qemu() {
        use reims_restore::pipeline::{EACS_AUX, EACS_ISC};
        let dir = crate::testenv::SocketDir::new("first-boot-serial");
        let mut vm = arm64_vm();
        vm.dir = dir.0.join("a, comma");
        std::fs::create_dir_all(&vm.dir).unwrap();
        let linux = Host {
            os: Os::Linux,
            arch: crate::host::Arch::X86_64,
        };
        let serial_in = |vm: &Vm, ctx: &Ctx| {
            let args = invocation(vm, ctx).unwrap().args;
            let after = |flag: &str| {
                let at = args.iter().position(|a| a == flag);
                at.map(|at| args[at + 1].clone())
            };
            (after("-serial").unwrap(), after("-chardev"))
        };
        let serial = |vm: &Vm, host| serial_in(vm, &arm64_ctx(host));
        let buffer = "ringbuf,id=console,size=1048576";
        let log = vm.serial_log().display().to_string();
        let console = || String::from("chardev:console");
        for host in [mac(), linux] {
            vm.config.logs.enabled = true;
            assert_eq!(serial(&vm, host), (format!("file:{log}"), None));
            vm.config.logs.enabled = false;
            assert_eq!(serial(&vm, host), (console(), Some(buffer.into())));
        }
        // Where the counter is faster than a Mac's, it goes to the log.
        let mut ctx = arm64_ctx(linux);
        ctx.arm64.as_mut().unwrap().fast_counter = true;
        assert_eq!(serial_in(&vm, &ctx), (format!("file:{log}"), None));
        for f in [EACS_ISC, EACS_AUX] {
            std::fs::write(vm.dir.join(f), "").unwrap();
        }
        // QEMU reads two commas as one.
        let kept = format!("{buffer},logfile={}", log.replace(',', ",,"));
        for (host, logs) in [(mac(), true), (mac(), false), (linux, true), (linux, false)] {
            vm.config.logs.enabled = logs;
            assert_eq!(serial(&vm, host), (console(), Some(kept.clone())));
        }
    }

    #[test]
    fn arm64_vm_on_windows_uses_tcg_and_section_ram() {
        let win = Host {
            os: Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let inv = invocation(&arm64_vm(), &arm64_ctx(win)).unwrap();
        assert!(
            has(
                &inv.args,
                &["-accel", "tcg,thread=multi", "-cpu", "max,pauth-null=on"]
            ),
            "{:?}",
            inv.args
        );
        assert!(
            inv.args
                .iter()
                .any(|x| x.starts_with("vmapple,uuid=") && x.ends_with(",memory-backend=ram")),
            "{:?}",
            inv.args
        );
        assert!(
            !inv.args.iter().any(|x| x.contains("dump-guest-core=off")),
            "{:?}",
            inv.args
        );
        assert!(
            has(
                &inv.args,
                &["-object", "memory-backend-ram,id=ram,size=8192M,share=on"]
            ),
            "{:?}",
            inv.args
        );
    }

    /// With logs off the library still logs its warnings, its pick of a GPU, how its window
    /// presents, the size of what it shows and the rate it refreshes at, its check of NVIDIA's video,
    /// a game's locks of the pointer, the host's battery, and its Wi-Fi and Bluetooth; with logs on,
    /// at their level.
    #[test]
    fn the_librarys_warnings_are_logged_with_logs_off() {
        let mut vm = q35_vm();
        let level = |vm: &Vm| {
            let inv = invocation(vm, &ctx(linux())).unwrap();
            assert!(!inv.unset.contains(&"REIMS_VGPU_LOG".to_string()));
            let env: BTreeMap<_, _> = inv.env.into_iter().collect();
            env["REIMS_VGPU_LOG"].clone()
        };
        assert!(!vm.config.logs.enabled);
        let args = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(has(&args, &["-msg", "timestamp=on"]), "{args:?}");
        assert_eq!(
            level(&vm),
            "warn,reims_vgpu_vulkan::device_choice=info,\
             reims_vgpu_vulkan::rt_swapchain=info,\
             reims_vgpu_graphics::size_log=info,\
             reims_vgpu_graphics::rate_log=info,\
             reims_vgpu::graphics::nvidia::landing_check=info,\
             reims_vgpu_window::game=info,\
             reims_vgpu::battery=info,\
             reims_vgpu_graphics::battery=info,\
             reims_vgpu::station=info,\
             reims_vgpu::awdl=info,\
             reims_vgpu_wireless=info"
        );
        // Each that a report's wireless.txt reads.
        for target in crate::logs::WIRELESS_TARGETS {
            assert!(level(&vm).contains(&format!(",{target}=info")), "{target}");
        }
        vm.config.logs = Logs {
            enabled: true,
            level: "debug".into(),
        };
        assert_eq!(level(&vm), "debug");
    }

    /// A guest that enters S3 keeps a dark display (the module doc), so q35 offers it none.
    #[test]
    fn q35_offers_the_guest_no_s3_sleep() {
        let inv = invocation(&q35_vm(), &ctx(linux())).unwrap();
        assert!(has(&inv.args, &["-global", "ICH9-LPC.disable_s3=1"]));
    }

    #[test]
    fn network_off_gives_the_machine_no_nic() {
        let mut q35 = q35_vm();
        q35.config.network.enabled = false;
        let a = invocation(&q35, &ctx(linux())).unwrap().args;
        assert!(has(&a, &["-nic", "none"]), "{a:?}");
        assert!(!a.iter().any(|x| x == "-netdev" || x.contains("net-pci")));
        let a = invocation(&q35_vm(), &ctx(linux())).unwrap().args;
        assert!(!a.iter().any(|x| x == "-nic"));
    }

    /// Each half of wireless adds its own devices to a VM's command line and changes no other: the
    /// Wi-Fi card shares the network card's user networking, whose slot, MAC and forwards stay,
    /// through a hub, and names the network card's netdev; the Bluetooth adapter has a USB
    /// controller of its own.
    #[test]
    fn wireless_adds_a_wifi_card_and_a_bluetooth_adapter() {
        let args = |vm: &Vm, wifi, bluetooth| {
            let ctx = Ctx {
                wireless: crate::wireless::Given {
                    wifi,
                    bluetooth,
                    airdrop: false,
                },
                ..ctx(linux())
            };
            invocation(vm, &ctx).unwrap().args
        };
        let vm = q35_vm();
        let wired = args(&vm, false, false);
        let of = |a: &[String]| -> Vec<String> {
            let new = a.iter().filter(|x| !wired.contains(x));
            new.cloned().collect()
        };
        let wifi = [
            "hubport,id=lan0,hubid=0,netdev=net0",
            "hubport,id=wired0,hubid=0",
            "hubport,id=wifi0,hubid=0",
            "virtio-net-pci,netdev=wired0,id=net0,mac=52:54:00:aa:bb:cc,addr=0x3",
            "reims-wlan,id=wlan,netdev=wifi0,wired=wired0,radio=network-manager,\
             mac=52:54:00:aa:bb:cd,addr=0x1c",
        ];
        let bluetooth = [
            "qemu-xhci,id=btusb,addr=0x1d,conditional-intr-mapping=on,p2=7,p3=7",
            "usb-reims-bt,id=bt,bus=btusb.0,address=52:54:00:aa:bb:ce",
        ];
        assert_eq!(of(&args(&vm, true, false)), wifi);
        // A Windows host's has that host's radio, and nothing else of its own.
        let card = |os| format!("{},addr=0x1c", wifi_arg("52:54:00:aa:bb:cc", os, false));
        assert_eq!(card(Os::Linux), wifi[4]);
        let windows = wifi[4].replace("radio=network-manager", "radio=native-wifi");
        assert_eq!(card(Os::Windows), windows);
        assert_eq!(of(&args(&vm, false, true)), bluetooth);
        assert_eq!(
            of(&args(&vm, true, true)),
            [&wifi[..], &bluetooth[..]].concat()
        );
        let gone: Vec<String> = (wired.iter())
            .filter(|x| !args(&vm, true, true).contains(x))
            .cloned()
            .collect();
        let card = "virtio-net-pci,netdev=net0,id=net0,mac=52:54:00:aa:bb:cc,addr=0x3";
        assert_eq!(gone, [card]);
        // With the VM's address kept, the adapter is given the file, a comma in its path doubled.
        let kept = Ctx {
            wireless: crate::wireless::Given {
                bluetooth: true,
                ..Default::default()
            },
            bluetooth_address: Some("/vms/a,b/bluetooth-address".into()),
            ..ctx(linux())
        };
        let kept = of(&invocation(&vm, &kept).unwrap().args);
        let file = ",host-address-file=/vms/a,,b/bluetooth-address";
        assert_eq!(kept, [bluetooth[0], &format!("{}{file}", bluetooth[1])]);
        // Only a VM that uses the adapter's sets has the variable, and one with the adapter alone
        // has the shell's taken out.
        let sets = |bluetooth, bluetooth_sets| {
            let given = crate::wireless::Given {
                bluetooth,
                ..Default::default()
            };
            let ctx = Ctx {
                wireless: given,
                bluetooth_sets,
                ..ctx(linux())
            };
            let inv = invocation(&vm, &ctx).unwrap();
            let variable = "REIMS_VGPU_BLUETOOTH_SETS";
            let set = inv.env.iter().find(|(k, _)| k == variable);
            (
                set.map(|(_, v)| v.clone()),
                inv.unset.iter().any(|k| k == variable),
            )
        };
        assert_eq!(sets(true, true), (Some("1".into()), false));
        assert_eq!(sets(true, false), (None, true));
        assert_eq!(sets(false, false), (None, false));
        // AirDrop's link is the Wi-Fi card's, over the service's socket.
        let ctx = Ctx {
            wireless: crate::wireless::Given {
                wifi: true,
                bluetooth: true,
                airdrop: true,
            },
            ..ctx(linux())
        };
        let airdrop = of(&invocation(&vm, &ctx).unwrap().args);
        let with = "mac=52:54:00:aa:bb:cd,awdl=/run/reims-vgpu-awdl-radio/guests";
        let card = wifi[4].replace("mac=52:54:00:aa:bb:cd", with);
        assert_eq!(airdrop, [&wifi[..4], &[&card], &bluetooth[..]].concat());
        // No slot of theirs is another device's.
        for slot in ["0x1c", "0x1d"] {
            assert!(!wired.iter().any(|x| x.contains(&format!("addr={slot}"))));
            let slot = u8::from_str_radix(&slot[2..], 16).unwrap();
            assert!(!crate::usb::MORE_XHCI_SLOTS.contains(&slot));
        }
    }

    /// The host's Wi-Fi adds the same card to an arm64 VM's command line, after every other PCI
    /// device, so that each keeps its slot; with networking off it adds nothing.
    #[test]
    fn wireless_adds_a_wifi_card_to_an_arm64_vm() {
        let ctx = |wifi| Ctx {
            wireless: crate::wireless::Given {
                wifi,
                ..Default::default()
            },
            ..arm64_ctx(linux())
        };
        let mut vm = arm64_vm();
        let args = |vm: &Vm, wifi| invocation(vm, &ctx(wifi)).unwrap().args;
        let (wired, both) = (args(&vm, false), args(&vm, true));
        let mac = vm.config.network.mac.clone();
        let card = format!("virtio-net-pci,netdev=wired0,id=net0,mac={mac},romfile=");
        let wifi = format!(
            "reims-wlan,id=wlan,netdev=wifi0,wired=wired0,radio=network-manager,mac={}",
            crate::wireless::address(&mac, 1)
        );
        let new: Vec<_> = both.iter().filter(|x| !wired.contains(x)).collect();
        assert_eq!(
            new,
            [
                "hubport,id=lan0,hubid=0,netdev=net0",
                "hubport,id=wired0,hubid=0",
                "hubport,id=wifi0,hubid=0",
                &card,
                &wifi,
            ]
        );
        let devices: Vec<_> = (both.windows(2).filter(|w| w[0] == "-device"))
            .map(|w| w[1].as_str())
            .collect();
        assert_eq!(devices[devices.len() - 2], wifi);
        assert!(devices[devices.len() - 1].starts_with("loader,"));
        // With AirDrop's link the card names its service's socket, and nothing else changes.
        let mut with_link = ctx(true);
        with_link.wireless.airdrop = true;
        let linked = invocation(&vm, &with_link).unwrap().args;
        let new: Vec<_> = linked.iter().filter(|x| !both.contains(x)).collect();
        assert_eq!(
            new,
            [&format!("{wifi},awdl=/run/reims-vgpu-awdl-radio/guests")]
        );
        assert_eq!(linked.len(), both.len());
        vm.config.network.enabled = false;
        assert_eq!(args(&vm, true), args(&vm, false));
    }

    /// With networking off nothing in a VM's command line reaches the host or its network,
    /// whatever SSH port and forwards the VM keeps for when it is on, on every profile and host:
    /// no netdev, no `-net`, no `-nic` but `none` and no option naming a netdev or a forward. An
    /// arm64 VM keeps one card, virtio-net, on no backend; an x86-64 VM has none.
    #[test]
    fn network_off_reaches_nothing() {
        let windows = Host {
            os: Os::Windows,
            arch: Arch::X86_64,
        };
        let mut q35 = q35_vm();
        let mut arm = arm64_vm();
        for vm in [&mut q35, &mut arm] {
            vm.config.network.enabled = false;
            vm.config.network.ssh_port = Some(2326);
            vm.config.network.forwards = vec![
                Forward::parse("tcp:0.0.0.0:1445-:445").unwrap(),
                Forward::parse("udp:127.0.0.1:5353-:5353").unwrap(),
            ];
        }
        for (vm, cx, cards) in [
            (&q35, ctx(linux()), 0),
            (&q35, ctx(windows), 0),
            (&arm, arm64_ctx(mac()), 1),
            (&arm, arm64_ctx(linux()), 1),
            (&arm, arm64_ctx(windows), 1),
        ] {
            let a = invocation(vm, &cx).unwrap().args;
            for (i, x) in a.iter().enumerate() {
                assert!(x != "-netdev" && x != "-net", "{x} in {a:?}");
                for s in ["netdev=", "hostfwd", "guestfwd"] {
                    assert!(!x.contains(s), "{x} in {a:?}");
                }
                if x == "-nic" {
                    assert_eq!(a[i + 1], "none", "{a:?}");
                }
            }
            assert!(has(&a, &["-nic", "none"]), "{a:?}");
            let n = a.iter().filter(|x| x.contains("net-pci")).count();
            assert_eq!(n, cards, "{a:?}");
        }
    }

    /// A bridged VM's card is on the host's bridge by root's copy of QEMU's helper, on both machines,
    /// with none of its forwards; and off, it is on nothing, as another VM's.
    #[test]
    fn a_bridged_card_is_on_the_hosts_bridge() {
        for (mut vm, mut ctx) in [(q35_vm(), ctx(linux())), (arm64_vm(), arm64_ctx(linux()))] {
            vm.config.network.bridged = true;
            vm.config.network.ssh_port = Some(2326);
            ctx.bridge = "br,0".into();
            let args = invocation(&vm, &ctx).unwrap().args;
            let netdevs: Vec<_> = (args.iter().zip(&args[1..]))
                .filter(|(a, _)| *a == "-netdev")
                .map(|(_, n)| n.as_str())
                .collect();
            let helper = "/usr/local/lib/reims-ctl/libexec/qemu-bridge-helper";
            assert_eq!(
                netdevs,
                [format!("bridge,id=net0,br=br,,0,helper={helper}")]
            );
            assert!(
                args.iter()
                    .any(|a| a.starts_with("virtio-net-pci,netdev=net0,"))
            );
            vm.config.network.enabled = false;
            let args = invocation(&vm, &ctx).unwrap().args;
            assert!(!args.iter().any(|a| a == "-netdev"), "{args:?}");
        }
    }

    /// The forwards a VM was given reach its user networking after the SSH forward, on
    /// an x86-64 VM and an arm64 one alike; with networking off they are not made, and
    /// no other machine gets a NIC for them.
    #[test]
    fn host_forwards_reach_the_netdev() {
        let mut q35 = q35_vm();
        q35.config.network.forwards = vec![
            Forward::parse("tcp:0.0.0.0:1445-:445").unwrap(),
            Forward::parse("udp:127.0.0.1:5353-:5353").unwrap(),
        ];
        let inv = invocation(&q35, &ctx(linux())).unwrap();
        assert!(
            has(
                &inv.args,
                &[
                    "-netdev",
                    "user,id=net0,ipv6=off,hostfwd=tcp:127.0.0.1:2326-:22,\
                     hostfwd=tcp:0.0.0.0:1445-:445,hostfwd=udp:127.0.0.1:5353-:5353",
                ]
            ),
            "{:?}",
            inv.args
        );

        let mut arm = arm64_vm();
        arm.config.network.ssh_port = None;
        arm.config.network.forwards = vec![Forward::parse("tcp:0.0.0.0:5900-:5900").unwrap()];
        let inv = invocation(&arm, &arm64_ctx(mac())).unwrap();
        assert!(
            has(
                &inv.args,
                &[
                    "-netdev",
                    "user,id=net0,ipv6=off,hostfwd=tcp:0.0.0.0:5900-:5900"
                ]
            ),
            "{:?}",
            inv.args
        );

        q35.config.network.enabled = false;
        let inv = invocation(&q35, &ctx(linux())).unwrap();
        assert!(has(&inv.args, &["-nic", "none"]), "{:?}", inv.args);
        assert!(
            !inv.args.iter().any(|a| a.contains("1445")),
            "{:?}",
            inv.args
        );
    }

    #[test]
    fn vmx_only_where_kvm_offers_it() {
        let cpu = |nested_vmx| {
            let inv = invocation(
                &q35_vm(),
                &Ctx {
                    nested_vmx,
                    ..ctx(linux())
                },
            )
            .unwrap();
            let i = inv.args.iter().position(|x| x == "-cpu").unwrap();
            inv.args[i + 1].clone()
        };
        assert_eq!(
            cpu(true),
            format!(
                "{},kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on,vmx=on,{}",
                default_cpu_model(),
                default_cpu_flags()
            )
        );
        assert!(!cpu(false).contains("vmx"));
    }

    /// A NUL in an argument or a variable is said with the text it is in.
    #[test]
    fn a_nul_in_an_argument_is_named() {
        let mut inv = Invocation {
            program: "qemu".into(),
            args: vec!["-cpu".into(), "max,model-id=A B".into()],
            env: vec![("X".into(), "1".into())],
            unset: Vec::new(),
            dirs: Vec::new(),
        };
        inv.no_nul().unwrap();
        inv.env[0].1.push('\0');
        let said = inv.no_nul().unwrap_err().to_string();
        assert!(said.contains(r#""X=1\0""#), "{said}");
        inv.args[1].push_str("\0C");
        let said = inv.no_nul().unwrap_err().to_string();
        assert!(said.contains(r#""max,model-id=A B\0C""#), "{said}");
    }

    /// The guest's CPU gives the host CPU's brand string as its own (`model-id`), its commas
    /// doubled as QEMU's option syntax escapes them, after the flags reims-ctl gives and before
    /// the VM's own, so a VM's `model-id=` there replaces it; the CPU's model and every flag are
    /// the line a host with no brand string gets. An arm64 VM's CPU takes none.
    #[test]
    fn the_guests_cpu_names_the_hosts_brand() {
        let cpu = |vm: &Vm, brand: Option<&str>| {
            let c = Ctx {
                avx512_xstate: true,
                cpu_brand: brand.map(String::from),
                ..ctx(linux())
            };
            let inv = invocation(vm, &c).unwrap();
            let i = inv.args.iter().position(|x| x == "-cpu").unwrap();
            inv.args[i + 1].clone()
        };
        let head = format!(
            "{},kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on,x-avx512-xstate=on",
            default_cpu_model()
        );
        let flags = default_cpu_flags();
        let vm = q35_vm();
        assert_eq!(cpu(&vm, None), format!("{head},{flags}"));
        assert_eq!(
            cpu(&vm, Some("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics")),
            format!("{head},model-id=AMD Ryzen 7 7840HS w/ Radeon 780M Graphics,{flags}")
        );
        assert_eq!(
            cpu(&vm, Some("Vendor, Model 1")),
            format!("{head},model-id=Vendor,, Model 1,{flags}")
        );
        let mut own = q35_vm();
        own.config.q35.as_mut().unwrap().cpu_flags = format!("{flags},model-id=Mine");
        assert_eq!(
            cpu(&own, Some("13th Gen Intel(R) Core(TM) i9-13900H")),
            format!("{head},model-id=13th Gen Intel(R) Core(TM) i9-13900H,{flags},model-id=Mine")
        );
        let arm = invocation(
            &arm64_vm(),
            &Ctx {
                cpu_brand: Some("AMD Ryzen 7 7840HS".into()),
                ..arm64_ctx(linux())
            },
        )
        .unwrap();
        assert!(
            !arm.args.iter().any(|a| a.contains("model-id")),
            "{:?}",
            arm.args
        );
    }

    /// On a host whose CPU lacks AVX2 (a fake of its CPU's features, which
    /// crate::host::model_without_avx2 reads), a VM on reims-ctl's own model names the host's
    /// model, the features it adds come after reims-ctl's flags and the host's brand, and the
    /// VM's flags follow without those the host lacks: on an Ivy Bridge-EP Xeon, the whole line
    /// is the one the lane's boot ran (docs/qemu.md, "x86-64 macOS guests: the CPU model"). A VM
    /// with a model of its own keeps it with nothing added, and a host with AVX2 changes nothing.
    #[test]
    fn a_host_without_avx2_names_its_own_model() {
        let ivy_ep = [
            "ssse3",
            "sse4.2",
            "popcnt",
            "aes",
            "pclmulqdq",
            "arat",
            "avx",
            "xsave",
            "xsaveopt",
            "rdtscp",
            "x2apic",
            "tsc-deadline",
            "f16c",
            "rdrand",
            "fsgsbase",
            "smep",
            "erms",
            "pcid",
            "spec-ctrl",
        ];
        let model = |has: &[&str]| crate::host::model_without_avx2(&|f| has.contains(&f));
        let cpu = |vm: &Vm, model: Option<crate::host::HostModel>| {
            let c = Ctx {
                model_without_avx2: model,
                cpu_brand: Some("Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz".into()),
                ..ctx(linux())
            };
            let inv = invocation(vm, &c).unwrap();
            let i = inv.args.iter().position(|x| x == "-cpu").unwrap();
            inv.args[i + 1].clone()
        };
        let vm = q35_vm();
        assert_eq!(
            cpu(&vm, model(&ivy_ep)),
            "IvyBridge-IBRS,kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on,\
             model-id=Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz,+pcid,+ssse3,+sse4.2,+popcnt,\
             +avx,+aes,+xsave,+xsaveopt,check"
        );
        // No AVX: reims-ctl's +avx is left out.
        let no_avx: Vec<&str> = ivy_ep.into_iter().filter(|&f| f != "avx").collect();
        let line = cpu(&vm, model(&no_avx));
        assert!(line.starts_with("Westmere-IBRS,"), "{line}");
        assert!(!line.contains("avx"), "{line}");
        let tail = "kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on,\
                    model-id=Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz";
        let flags = default_cpu_flags();
        assert_eq!(
            cpu(&vm, None),
            format!("{},{tail},{flags}", default_cpu_model())
        );
        let mut own = q35_vm();
        own.config.q35.as_mut().unwrap().cpu_model = "Haswell-noTSX".into();
        assert_eq!(
            cpu(&own, model(&ivy_ep)),
            format!("Haswell-noTSX,{tail},{flags}")
        );
    }

    /// QEMU's `x-avx512-xstate` only where each fact holds, asked in their order: KVM or WHPX,
    /// the host's AVX-512 state at any layout, AMD's or Intel's, the guest's kexts in the image,
    /// then a QEMU that knows the property; neither the image nor QEMU is read where a fact before
    /// fails.
    #[test]
    fn avx512_xstate_only_where_each_fact_holds() {
        const ZEN4: Option<[u32; 3]> = Some([832, 896, 1408]);
        const INTEL: Option<[u32; 3]> = Some([1088, 1152, 1664]);
        let asked = std::cell::RefCell::new(Vec::new());
        let decide = |kvm_or_whpx, offsets, kexts: bool, knows: bool| {
            asked.borrow_mut().clear();
            avx512_xstate(
                kvm_or_whpx,
                offsets,
                || {
                    asked.borrow_mut().push("kexts");
                    kexts
                },
                || {
                    asked.borrow_mut().push("qemu");
                    knows
                },
            )
        };
        for offsets in [ZEN4, INTEL] {
            assert!(decide(true, offsets, true, true), "{offsets:?}");
            assert_eq!(*asked.borrow(), ["kexts", "qemu"]);
        }
        // Off KVM and WHPX (on TCG or HVF), and on a host whose OS keeps no AVX-512 state.
        for (kvm_or_whpx, offsets) in [(false, ZEN4), (false, INTEL), (true, None)] {
            assert!(
                !decide(kvm_or_whpx, offsets, true, true),
                "{kvm_or_whpx} {offsets:?}"
            );
            assert!(asked.borrow().is_empty());
        }
        // An image without the guest's kexts, and an older QEMU.
        assert!(!decide(true, ZEN4, false, true));
        assert_eq!(*asked.borrow(), ["kexts"]);
        assert!(!decide(true, ZEN4, true, false));
    }

    /// A q35 VM's memory devices get 2666 MHz on every QEMU, and DDR4 (Memory Type 26) only
    /// where QEMU takes `memory_type`: on one that does not, the VM still starts, its memory
    /// showing as "RAM".
    #[test]
    fn memory_type_only_where_qemu_takes_it() {
        let smbios = |smbios_memory_type| {
            let c = Ctx {
                smbios_memory_type,
                smbios_error_correction: None,
                ..ctx(linux())
            };
            let inv = invocation(&q35_vm(), &c).unwrap();
            inv.args
                .windows(2)
                .filter(|w| w[0] == "-smbios")
                .map(|w| w[1].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            smbios(true),
            ["type=2", "type=17,speed=2666,memory_type=26"]
        );
        assert_eq!(smbios(false), ["type=2", "type=17,speed=2666"]);
    }

    /// The memory array's error correction is given where the context has one, the presented
    /// Mac's, before the memory devices; without it the `-smbios` options are those reims-ctl gave
    /// before it had the option, byte for byte, as with a QEMU that lacks it.
    #[test]
    fn error_correction_only_where_the_context_has_it() {
        let smbios = |smbios_error_correction| {
            let c = Ctx {
                smbios_error_correction,
                ..ctx(linux())
            };
            let inv = invocation(&q35_vm(), &c).unwrap();
            inv.args
                .windows(2)
                .filter(|w| w[0] == "-smbios")
                .map(|w| w[1].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            smbios(Some(3)),
            [
                "type=2",
                "type=16,error_correction=3",
                "type=17,speed=2666,memory_type=26",
            ]
        );
        assert_eq!(
            smbios(Some(6)),
            [
                "type=2",
                "type=16,error_correction=6",
                "type=17,speed=2666,memory_type=26",
            ]
        );
        assert_eq!(
            smbios(None),
            ["type=2", "type=17,speed=2666,memory_type=26"]
        );
    }

    /// The memory slots are given where the context has them, the presented Mac's, in the memory
    /// devices' option; without them the `-smbios` options are those reims-ctl gave before it had
    /// the options, byte for byte, as with a QEMU that lacks them.
    #[test]
    fn memory_slots_only_where_the_context_has_them() {
        let smbios = |smbios_memory_slots| {
            let c = Ctx {
                smbios_memory_slots,
                ..ctx(linux())
            };
            let inv = invocation(&q35_vm(), &c).unwrap();
            inv.args
                .windows(2)
                .filter(|w| w[0] == "-smbios")
                .map(|w| w[1].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            smbios(Some(4)),
            [
                "type=2",
                "type=16,error_correction=3",
                "type=17,speed=2666,memory_type=26,slots=4,form_factor=13",
            ]
        );
        assert_eq!(
            smbios(None),
            [
                "type=2",
                "type=16,error_correction=3",
                "type=17,speed=2666,memory_type=26",
            ]
        );
    }

    /// `x-avx512-xstate=on` comes after `vmx=on` and before the VM's `cpu_flags`, so a VM's
    /// `x-avx512-xstate=off` there takes it away: QEMU applies `name=value` flags in order, the
    /// last one winning. Without it, the line is the one reims-ctl gave before it had the
    /// property, byte for byte, as on a host without AVX-512 state or an older QEMU.
    #[test]
    fn avx512_xstate_comes_before_the_vms_cpu_flags() {
        let cpu = |host: Host, vm: &Vm, nested_vmx, avx512_xstate| {
            let c = Ctx {
                nested_vmx,
                avx512_xstate,
                ..ctx(host)
            };
            let inv = invocation(vm, &c).unwrap();
            let i = inv.args.iter().position(|x| x == "-cpu").unwrap();
            inv.args[i + 1].clone()
        };
        let windows = Host {
            os: Os::Windows,
            arch: Arch::X86_64,
        };
        let head = format!(
            "{},kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on",
            default_cpu_model()
        );
        let flags = default_cpu_flags();
        let vm = q35_vm();
        assert_eq!(
            cpu(linux(), &vm, true, true),
            format!("{head},vmx=on,x-avx512-xstate=on,{flags}")
        );
        assert_eq!(
            cpu(linux(), &vm, false, true),
            format!("{head},x-avx512-xstate=on,{flags}")
        );
        assert_eq!(
            cpu(windows, &vm, false, true),
            format!("{head},x-avx512-xstate=on,{flags}")
        );
        assert_eq!(
            cpu(linux(), &vm, true, false),
            format!("{head},vmx=on,{flags}")
        );
        assert_eq!(cpu(linux(), &vm, false, false), format!("{head},{flags}"));
        let mut off = q35_vm();
        off.config.q35.as_mut().unwrap().cpu_flags = format!("{flags},x-avx512-xstate=off");
        assert_eq!(
            cpu(linux(), &off, false, true),
            format!("{head},x-avx512-xstate=on,{flags},x-avx512-xstate=off")
        );
        assert_eq!(
            cpu(windows, &off, false, true),
            format!("{head},x-avx512-xstate=on,{flags},x-avx512-xstate=off")
        );
    }

    #[test]
    fn host_crypto_features_come_before_the_vms_cpu_flags() {
        let cpu_with = |vm: &Vm, feats: Vec<&'static str>, cpu_brand: Option<&str>| {
            let c = Ctx {
                cpu_extra_features: feats,
                cpu_brand: cpu_brand.map(String::from),
                ..ctx(linux())
            };
            let inv = invocation(vm, &c).unwrap();
            let i = inv.args.iter().position(|x| x == "-cpu").unwrap();
            inv.args[i + 1].clone()
        };
        let head = format!(
            "{},kvm=on,vendor=GenuineIntel,+invtsc,vmware-cpuid-freq=on",
            default_cpu_model()
        );
        let flags = default_cpu_flags();
        let vm = q35_vm();
        assert_eq!(
            cpu_with(&vm, vec!["sha-ni", "vaes", "vpclmulqdq"], None),
            format!("{head},sha-ni=on,vaes=on,vpclmulqdq=on,{flags}")
        );
        assert_eq!(
            cpu_with(&vm, vec!["sha-ni", "vaes", "vpclmulqdq"], Some("Brand")),
            format!("{head},sha-ni=on,vaes=on,vpclmulqdq=on,model-id=Brand,{flags}")
        );
        assert_eq!(cpu_with(&vm, Vec::new(), None), format!("{head},{flags}"));

        let mut off = q35_vm();
        off.config.q35.as_mut().unwrap().cpu_flags = format!("{flags},sha-ni=off,-vaes");
        assert_eq!(
            cpu_with(&off, vec!["sha-ni", "vaes", "vpclmulqdq"], None),
            format!("{head},sha-ni=on,vaes=on,vpclmulqdq=on,{flags},sha-ni=off,-vaes")
        );

        let mut custom = q35_vm();
        custom.config.q35.as_mut().unwrap().cpu_model = "Penryn".into();
        let custom_cpu = cpu_with(&custom, vec!["sha-ni", "vaes", "vpclmulqdq"], None);
        assert!(!custom_cpu.contains("sha-ni"));
        assert!(!custom_cpu.contains("vaes"));
        assert!(!custom_cpu.contains("vpclmulqdq"));

        let arm_inv = invocation(
            &arm64_vm(),
            &Ctx {
                cpu_extra_features: vec!["sha-ni"],
                ..arm64_ctx(mac())
            },
        )
        .unwrap();
        assert!(!arm_inv.args.iter().any(|a| a.contains("sha-ni")));
    }

    /// A Windows host's x86-64 VM runs on `-accel whpx,nested-virt=off` where the QEMU it runs has
    /// `whpx-accel`'s `nested-virt`, and on `-accel whpx` where it has not; KVM's accelerator takes
    /// no such switch.
    #[test]
    fn a_whpx_vm_leaves_nested_virtualization_off_where_qemu_has_the_switch() {
        let windows = Host {
            arch: Arch::X86_64,
            os: Os::Windows,
        };
        let accel_for = |host: Host, whpx_nested_virt_off: bool| {
            let c = Ctx {
                whpx_nested_virt_off,
                ..ctx(host)
            };
            let inv = invocation(&q35_vm(), &c).unwrap();
            let i = inv.args.iter().position(|x| x == "-accel").unwrap();
            inv.args[i + 1].clone()
        };
        assert_eq!(accel_for(windows, true), "whpx,nested-virt=off");
        assert_eq!(accel_for(windows, false), "whpx");
        assert_eq!(accel_for(linux(), true), "kvm");
    }

    #[test]
    fn q35_without_audio_has_no_sound_devices() {
        let mut vm = q35_vm();
        vm.config.audio.enabled = false;
        let inv = invocation(&vm, &ctx(linux())).unwrap();
        for x in ["-audiodev", "usb-audio", "ich9-intel-hda", "hda-output"] {
            assert!(
                !inv.args.iter().any(|a| a.contains(x)),
                "{x} in {:?}",
                inv.args
            );
        }
        assert!(!inv.args.iter().any(|a| a.contains("virtio-sound")));
    }

    /// Each device that plays on `snd0` has a voice of the host's to itself: one that found none
    /// free would play through another's, converted to its format and rate.
    #[test]
    fn each_playing_device_has_a_host_voice() {
        let a = invocation(&q35_vm(), &ctx(linux())).unwrap().args;
        let voices: usize = a
            .iter()
            .find_map(|x| {
                x.contains("id=snd0")
                    .then(|| x.split("out.voices=").nth(1))?
            })
            .and_then(|x| x.split(',').next())
            .unwrap()
            .parse()
            .unwrap();
        let playing = a
            .iter()
            .filter(|x| x.contains("audiodev=snd0") && !x.contains("input-streams=1"))
            .count();
        assert_eq!(playing, 2, "{a:?}");
        assert_eq!(voices, playing);
    }

    /// On DirectSound, which opens Windows' devices as its voices start and tries again while one
    /// is missing: with no output device the VM's sound stays on it, to play once there is one, and
    /// with no recording device the input device records from an audiodev of its own, `none`, each
    /// said at the start; the other backends, and `none` itself, are as the VM names them whatever
    /// the host has.
    #[test]
    fn dsound_waits_for_an_output_device_and_records_silence_without_an_input() {
        let devices = |output, input| crate::os::SoundDevices { output, input };
        let mut vm = q35_vm();
        vm.config.audio.backend = Some("dsound".into());
        let args = |sound| {
            invocation(
                &vm,
                &Ctx {
                    sound,
                    ..ctx(linux())
                },
            )
            .unwrap()
            .args
        };
        let snd0 = |b: &str| {
            format!("{b},id=snd0,out.fixed-settings=off,out.voices=2,in.fixed-settings=off")
        };
        let a = args(devices(true, true));
        assert!(has(&a, &["-audiodev", &snd0("dsound")]), "{a:?}");
        assert!(!a.iter().any(|x| x.contains("sndin")), "{a:?}");
        let a = args(devices(true, false));
        assert!(has(&a, &["-audiodev", &snd0("dsound")]), "{a:?}");
        assert!(has(&a, &["-audiodev", "none,id=sndin"]), "{a:?}");
        assert!(has(
            &a,
            &[
                "-device",
                "virtio-sound-pci,id=audioin,audiodev=sndin,addr=0x8,streams=1,input-streams=1"
            ]
        ));
        assert!(has(
            &a,
            &[
                "-device",
                "virtio-sound-pci,id=audio,audiodev=snd0,addr=0x7,streams=1"
            ]
        ));
        let a = args(devices(false, true));
        assert!(has(&a, &["-audiodev", &snd0("dsound")]), "{a:?}");
        assert!(!a.iter().any(|x| x.contains("sndin")), "{a:?}");
        let a = args(devices(false, false));
        assert!(has(&a, &["-audiodev", &snd0("dsound")]), "{a:?}");
        assert!(has(&a, &["-audiodev", "none,id=sndin"]), "{a:?}");
        assert!(sound_note("dsound", devices(true, true)).is_none());
        assert!(
            sound_note("dsound", devices(true, false))
                .unwrap()
                .contains("records silence")
        );
        let silent = "silent until you connect speakers";
        let note = sound_note("dsound", devices(false, true)).unwrap();
        assert!(
            note.contains(silent) && !note.contains("microphone"),
            "{note}"
        );
        let note = sound_note("dsound", devices(false, false)).unwrap();
        assert!(
            note.contains(silent) && note.contains("records silence"),
            "{note}"
        );
        for other in ["pipewire", "wav", "none"] {
            assert!(!input_apart(other, devices(false, false)));
            assert!(sound_note(other, devices(false, false)).is_none());
        }
    }

    /// The default microphone and speaker, both following the host's default, build the audiodevs
    /// a VM had before the setting existed: one backend `snd0` the output and the input share, and
    /// no `sndin`. The setting adds to the old behaviour and changes nothing on its own.
    #[test]
    fn the_default_streams_keep_the_old_audiodevs() {
        let a = invocation(&q35_vm(), &ctx(linux())).unwrap().args;
        assert!(
            has(
                &a,
                &[
                    "-audiodev",
                    "pipewire,id=snd0,out.fixed-settings=off,out.voices=2,in.fixed-settings=off"
                ]
            ),
            "{a:?}"
        );
        assert!(!a.iter().any(|x| x.contains("sndin")), "{a:?}");
        assert!(has(
            &a,
            &[
                "-device",
                "virtio-sound-pci,id=audioin,audiodev=snd0,addr=0x8,streams=1,input-streams=1"
            ]
        ));
    }

    /// Each of the microphone and the speaker is off (silent on a `none` audiodev), follows the
    /// host's default, or is pinned to a named device. The device and the chime stay present in
    /// every case, so the guest sees the same sound hardware; only where their samples come from
    /// or go to changes.
    #[test]
    fn the_microphone_and_speaker_are_off_default_or_pinned() {
        use crate::vm::AudioStream::{Default, Device, Off};
        let args = |input, output| {
            let mut vm = q35_vm();
            vm.config.audio.input = input;
            vm.config.audio.output = output;
            invocation(&vm, &ctx(linux())).unwrap().args
        };
        let out_dev =
            |id: &str| format!("virtio-sound-pci,id=audio,audiodev={id},addr=0x7,streams=1");
        let in_dev = |id: &str| {
            format!("virtio-sound-pci,id=audioin,audiodev={id},addr=0x8,streams=1,input-streams=1")
        };
        let snd0 = "pipewire,id=snd0,out.fixed-settings=off,out.voices=2,in.fixed-settings=off";

        // Microphone off: its device records silence on a `none` audiodev of its own; the speaker
        // keeps snd0, and the chime plays on snd0.
        let a = args(Off, Default);
        assert!(has(&a, &["-audiodev", snd0]), "{a:?}");
        assert!(has(&a, &["-audiodev", "none,id=sndin"]), "{a:?}");
        assert!(has(&a, &["-device", &in_dev("sndin")]), "{a:?}");
        assert!(has(&a, &["-device", &out_dev("snd0")]), "{a:?}");
        assert!(
            a.iter().any(|x| x.contains("audiodev=snd0,ahead-ms")),
            "{a:?}"
        );

        // Speaker off: snd0 is `none`, so the output device and the chime are silent; the
        // microphone, still live, gets a backend audiodev of its own.
        let a = args(Default, Off);
        assert!(has(&a, &["-audiodev", "none,id=snd0"]), "{a:?}");
        assert!(
            has(
                &a,
                &["-audiodev", "pipewire,id=sndin,in.fixed-settings=off"]
            ),
            "{a:?}"
        );
        assert!(has(&a, &["-device", &in_dev("sndin")]), "{a:?}");
        assert!(has(&a, &["-device", &out_dev("snd0")]), "{a:?}");

        // Both off: snd0 is `none` and the microphone records silence on its own `none`.
        let a = args(Off, Off);
        assert!(has(&a, &["-audiodev", "none,id=snd0"]), "{a:?}");
        assert!(has(&a, &["-audiodev", "none,id=sndin"]), "{a:?}");

        // Both pinned: pipewire names the device on each direction; the input shares snd0, so its
        // name goes on snd0 too, and there is no sndin.
        let a = args(Device("usb-mic".into()), Device("hdmi-out".into()));
        assert!(
            has(
                &a,
                &[
                    "-audiodev",
                    &format!("{snd0},out.name=hdmi-out,in.name=usb-mic")
                ]
            ),
            "{a:?}"
        );
        assert!(!a.iter().any(|x| x.contains("sndin")), "{a:?}");

        // Speaker pinned, microphone off: out.name on snd0, input on its own `none`.
        let a = args(Off, Device("hdmi-out".into()));
        assert!(
            has(&a, &["-audiodev", &format!("{snd0},out.name=hdmi-out")]),
            "{a:?}"
        );
        assert!(has(&a, &["-audiodev", "none,id=sndin"]), "{a:?}");

        // Speaker off, microphone pinned: snd0 none, input on its own backend audiodev with the
        // pinned device named.
        let a = args(Device("usb-mic".into()), Off);
        assert!(has(&a, &["-audiodev", "none,id=snd0"]), "{a:?}");
        assert!(
            has(
                &a,
                &[
                    "-audiodev",
                    "pipewire,id=sndin,in.fixed-settings=off,in.name=usb-mic"
                ]
            ),
            "{a:?}"
        );
    }

    /// ALSA names a device with `dev`, not `name`; a comma in a device name is doubled, as any
    /// QEMU option value is ([`opt`]).
    #[test]
    fn alsa_pins_by_dev_and_a_comma_is_doubled() {
        use crate::vm::AudioStream::{Default, Device};
        let mut vm = q35_vm();
        vm.config.audio.backend = Some("alsa".into());
        vm.config.audio.output = Device("hw:CARD=PCH,DEV=0".into());
        vm.config.audio.input = Default;
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(
            a.iter()
                .any(|x| x.contains("alsa,id=snd0") && x.contains("out.dev=hw:CARD=PCH,,DEV=0")),
            "{a:?}"
        );
    }

    #[test]
    fn a_silent_or_serverless_backend_gives_no_pin_fall_back_warning() {
        use crate::vm::AudioStream::Device;
        let pin = Device("some-device".into());
        // Backend "none" is a VM set silent, or a host with no sound server: nothing records or
        // plays, so there is nothing to fall back from and no warning -- least of all that a Linux
        // host is needed, which this may be.
        assert!(stream_fallback("microphone", crate::vm::SILENT, &pin).is_none());
        assert!(stream_fallback("speaker", crate::vm::SILENT, &pin).is_none());
        // A backend that genuinely can't pin (macOS coreaudio) still warns.
        assert!(stream_fallback("microphone", "coreaudio", &pin).is_some());
    }

    /// A pinned microphone or speaker whose host device is gone when the VM starts: reims-ctl sees
    /// it before QEMU does. On PipeWire QEMU holds the microphone pin itself (it records silence,
    /// never another microphone), so the pin is kept as given; on other backends (ALSA here) there
    /// is no such hold, so the microphone records silence on its own `none` audiodev. The speaker
    /// drops its name to the system default on every backend (an output may be moved). A present
    /// device is pinned as given; where the host can't list its devices (no pactl), the pin is
    /// trusted and left to the session manager.
    #[test]
    fn the_microphone_and_speaker_fall_back_when_the_pin_is_gone() {
        use crate::vm::AudioStream::Device;
        let dev = |name: &str| crate::os::PinnableDevice {
            name: name.into(),
            description: String::new(),
        };
        let args = |pinnable: crate::os::PinnableDevices, backend: Option<&str>| {
            let mut vm = q35_vm();
            vm.config.audio.input = Device("mic-here".into());
            vm.config.audio.output = Device("spk-here".into());
            vm.config.audio.backend = backend.map(Into::into);
            let ctx = Ctx {
                pinnable,
                ..ctx(linux())
            };
            invocation(&vm, &ctx).unwrap().args
        };
        let gone = || crate::os::PinnableDevices {
            missing_tool: None,
            ..crate::os::PinnableDevices::default()
        };

        // Both present (PipeWire, the default): the pins are honoured, their names on snd0.
        let present = crate::os::PinnableDevices {
            inputs: vec![dev("mic-here")],
            outputs: vec![dev("spk-here")],
            missing_tool: None,
        };
        let a = args(present, None);
        assert!(
            a.iter()
                .any(|x| x.contains("out.name=spk-here") && x.contains("in.name=mic-here")),
            "present pins should be named: {a:?}"
        );

        // Both gone, PipeWire: QEMU holds the microphone, so its pin (in.name) is KEPT and it is
        // not silenced here; the speaker still drops its name to the default.
        let a = args(gone(), None);
        assert!(a.iter().any(|x| x.contains("in.name=mic-here")), "{a:?}");
        assert!(!has(&a, &["-audiodev", "none,id=sndin"]), "{a:?}");
        assert!(!a.iter().any(|x| x.contains("out.name=")), "{a:?}");

        // Both gone, ALSA: no such hold, so the microphone records silence on its own `none`
        // audiodev, its name dropped; the speaker drops its name too.
        let a = args(gone(), Some("alsa"));
        assert!(has(&a, &["-audiodev", "none,id=sndin"]), "{a:?}");
        assert!(
            !a.iter()
                .any(|x| x.contains("in.dev=") || x.contains("in.name=")),
            "{a:?}"
        );
        assert!(
            !a.iter()
                .any(|x| x.contains("out.dev=") || x.contains("out.name=")),
            "{a:?}"
        );

        // The host can't list its devices (no pactl): the pin is trusted and left to the session
        // manager, so the names are still emitted.
        let cant = crate::os::PinnableDevices {
            missing_tool: Some("pactl"),
            ..crate::os::PinnableDevices::default()
        };
        let a = args(cant, None);
        assert!(
            a.iter()
                .any(|x| x.contains("out.name=spk-here") && x.contains("in.name=mic-here")),
            "a pin is trusted where the host can't list devices: {a:?}"
        );
    }

    /// A device pinned on a backend that can't pin (coreaudio, dsound): the microphone is turned
    /// off, so the guest records silence rather than a device the person did not choose, and the
    /// speaker falls back to the system default; the start warns of each ([`stream_fallback`]).
    /// The Linux backends pin, and `host_can_pin` says where a `set` may name one.
    #[test]
    fn a_pin_the_backend_cannot_honour_is_off_for_the_mic_and_default_for_the_speaker() {
        use crate::vm::AudioStream::Device;
        for backend in ["coreaudio", "dsound"] {
            assert!(!backend_pins(backend));
            assert_eq!(pin_opt(backend, "out", "thing"), "");
            let mic = stream_fallback("microphone", backend, &Device("thing".into())).unwrap();
            assert!(
                mic.contains("microphone is off")
                    && mic.contains("silence")
                    && mic.contains(backend),
                "{mic}"
            );
            let spk = stream_fallback("speaker", backend, &Device("thing".into())).unwrap();
            assert!(
                spk.contains("system default") && spk.contains(backend),
                "{spk}"
            );
        }
        for backend in ["pipewire", "pa", "alsa"] {
            assert!(backend_pins(backend));
            assert!(stream_fallback("microphone", backend, &Device("thing".into())).is_none());
            assert!(stream_fallback("speaker", backend, &Device("thing".into())).is_none());
        }
        // Off and default never warn, on any backend.
        assert!(stream_fallback("speaker", "coreaudio", &crate::vm::AudioStream::Off).is_none());
        assert!(
            stream_fallback("speaker", "coreaudio", &crate::vm::AudioStream::Default).is_none()
        );
        // host_can_pin: a Linux host (or a named Linux backend) pins; macOS and Windows do not.
        let h = |os| Host {
            os,
            arch: Arch::X86_64,
        };
        assert!(host_can_pin(&None, h(Os::Linux)));
        assert!(!host_can_pin(&None, h(Os::Mac)));
        assert!(!host_can_pin(&None, h(Os::Windows)));
        assert!(host_can_pin(&Some("pipewire".into()), h(Os::Mac)));
        assert!(!host_can_pin(&Some("dsound".into()), h(Os::Linux)));
    }

    /// A microphone pinned on a backend that can't pin (a VM set on Linux, started on macOS or
    /// Windows) records silence on its own `none` audiodev -- never another device. The speaker
    /// pinned there falls back to the shared backend audiodev with no device name.
    #[test]
    fn an_unpinnable_microphone_is_off_not_another_device() {
        use crate::vm::AudioStream::{Default, Device};
        let mut vm = arm64_vm();
        vm.config.audio.enabled = true;
        vm.config.audio.backend = Some("coreaudio".into());
        vm.config.audio.input = Device("Some USB Mic".into());
        vm.config.audio.output = Default;
        let a = invocation(&vm, &arm64_ctx(mac())).unwrap().args;
        assert!(has(&a, &["-audiodev", "none,id=sndin"]), "{a:?}");
        assert!(!a.iter().any(|x| x.contains("Some USB Mic")), "{a:?}");
        assert!(
            has(
                &a,
                &[
                    "-device",
                    "virtio-sound-pci,id=audioin,audiodev=sndin,streams=1,input-streams=1"
                ]
            ),
            "{a:?}"
        );
    }

    /// A speaker pinned on a Mac's coreaudio builds snd0 with no device name (the fallback), and
    /// coreaudio keeps its one output voice, as an arm64 VM has.
    #[test]
    fn coreaudio_ignores_a_pin_and_follows_the_default() {
        let mut vm = arm64_vm();
        vm.config.audio.enabled = true;
        vm.config.audio.backend = Some("coreaudio".into());
        vm.config.audio.output = crate::vm::AudioStream::Device("Studio Display".into());
        let a = invocation(&vm, &arm64_ctx(mac())).unwrap().args;
        assert!(
            has(
                &a,
                &[
                    "-audiodev",
                    "coreaudio,id=snd0,out.fixed-settings=off,in.fixed-settings=off"
                ]
            ),
            "{a:?}"
        );
        assert!(!a.iter().any(|x| x.contains("name=")), "{a:?}");
    }

    /// Where its VM names no backend and the default is `none` though QEMU has a backend for a
    /// host's sound server or device, none of them answered, and the start says in one line that
    /// the guest's sound devices are silent; not where one answered, nor where QEMU has none of
    /// them. The VMs with sound devices: an x86-64 VM with audio on, and an arm64 VM not on TCG.
    #[test]
    fn a_default_of_none_says_the_sound_is_silent() {
        let v = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let pulse = v(&["none", "alsa", "pa"]);
        let windows = v(&["none", "dbus", "dsound", "wav"]);
        let note = silent_note("none", &pulse).unwrap();
        assert!(note.contains("play and record silence"), "{note}");
        assert!(!note.contains('\n'), "{note}");
        assert!(silent_note("alsa", &pulse).is_none());
        assert!(silent_note("none", &windows).is_none());
        assert!(silent_note("dsound", &windows).is_none());

        let arm_linux = Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        };
        let mut vm = q35_vm();
        assert!(has_sound(&vm, linux(), None));
        vm.config.audio.enabled = false;
        assert!(!has_sound(&vm, linux(), None));
        let mut vm = arm64_vm();
        vm.config.audio.enabled = true;
        assert!(has_sound(&vm, arm_linux, None));
        assert!(has_sound(&vm, mac(), None));
        assert!(!has_sound(&vm, linux(), None));
    }

    /// An arm64 VM on an x86-64 host runs on the accelerator of QEMU's own where it has one
    /// ([`crate::engine`]), on its own processor, with the sound devices of a VM that isn't
    /// emulated, whose ids other programs go by, `audio` and `audioin`.
    #[test]
    fn an_accelerator_of_qemus_own_takes_tcgs_place() {
        let mut vm = arm64_vm();
        vm.config.audio.enabled = true;
        let args = |engine: Option<&str>| {
            let ctx = Ctx {
                engine: engine.map(String::from),
                ..arm64_ctx(linux())
            };
            invocation(&vm, &ctx).unwrap().args
        };
        let count = |args: &[String], what: &str| args.iter().filter(|a| a.contains(what)).count();
        let own = args(Some("swift"));
        assert!(has(&own, &["-accel", "swift"]), "{own:?}");
        assert_eq!(count(&own, "-accel"), 1);
        assert_eq!(count(&own, "-cpu"), 0, "{own:?}");
        for id in ["virtio-sound-pci,id=audio,", "virtio-sound-pci,id=audioin,"] {
            assert_eq!(count(&own, id), 1, "{own:?}");
        }
        let tcg = args(None);
        assert!(has(&tcg, &["-accel", "tcg,thread=multi"]), "{tcg:?}");
        assert!(has(&tcg, &["-cpu", "max,pauth-null=on"]), "{tcg:?}");
        assert_eq!(count(&tcg, "virtio-sound-pci"), 0, "{tcg:?}");
    }

    /// A start whose QEMU found PipeWire with no output device says so in one line, and one whose
    /// QEMU did not says nothing, whatever an earlier run in the log found.
    #[test]
    fn a_pipewire_with_no_output_is_said() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-x86_64 -display none\n----\n";
        let warned = "qemu-system-x86_64: warning: pipewire: no sound output device: the guest's \
                      sound plays nowhere\n";
        let note = unheard_note(&format!("{head}{warned}")).unwrap();
        assert!(note.contains("no sound output device"), "{note}");
        assert!(!note.contains('\n'), "{note}");
        assert_eq!(unheard_note(head), None);
        assert_eq!(unheard_note(&format!("{head}{warned}{head}")), None);
    }

    /// A VM whose QEMU macOS refused the microphone in its last run says so in one line, with
    /// where to allow it, and one whose QEMU recorded says nothing, whatever an earlier run met.
    #[test]
    fn a_refused_microphone_is_said() {
        let head = "reims-ctl 0.1.0 started t at now\nqemu-system-aarch64 -display none\n----\n";
        let warned = "qemu-system-aarch64: warning: coreaudio: macOS does not let QEMU use the \
                      microphone: the guest records silence\n";
        let note = refused_note(&format!("{head}{warned}")).unwrap();
        assert!(note.contains("Privacy & Security, Microphone"), "{note}");
        assert!(!note.contains('\n'), "{note}");
        assert_eq!(refused_note(head), None);
        assert_eq!(refused_note(&format!("{head}{warned}{head}")), None);
    }

    /// `show` and the interface's details say that a VM with audio on has no sound where its host
    /// gives it none, and why, whether or not it names its backend.
    #[test]
    fn a_vms_summary_says_where_it_has_no_sound() {
        let said = |vm: &Vm, host| {
            let lines = crate::cli::describe(vm, host, None);
            lines.into_iter().find(|(k, _)| k == "audio").unwrap().1
        };
        let mut arm = arm64_vm();
        arm.config.audio.enabled = true;
        let none = "off: QEMU's emulation (TCG) gives an arm64 VM no sound";
        assert_eq!(said(&arm, linux()), none);
        assert_eq!(said(&arm, mac()), "on");
        arm.config.audio.backend = Some("coreaudio".into());
        assert_eq!(said(&arm, mac()), "coreaudio");
        arm.config.audio.backend = None;
        let arm_linux = Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        };
        assert_eq!(said(&arm, arm_linux), "on");
        assert_eq!(said(&q35_vm(), linux()), "on");
        arm.config.audio.enabled = false;
        assert_eq!(said(&arm, mac()), "off");

        let lacks = |host| lacks_sound(Profile::VmappleArm64, host, None);
        assert_eq!(lacks(linux()).unwrap(), none.replacen("off", "no sound", 1));
        assert_eq!(lacks(mac()), None);
        assert_eq!(lacks(arm_linux), None);
        assert_eq!(lacks_sound(Profile::Q35X86_64, linux(), None), None);
    }

    /// A disk on NVMe is on a controller of its own at slot 10, and a qcow2 version 3 image takes
    /// the guest's TRIMs keeping their clusters; with no installer or host disks, AHCI is omitted
    /// and OpenCore attaches over NVMe at slot 11.
    #[test]
    fn a_disk_on_nvme_has_a_controller_of_its_own() {
        let mut vm = q35_vm();
        vm.config.q35.as_mut().unwrap().disk_controller = Some(DiskController::Nvme);
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(
            !a.iter().any(|x| x.starts_with("ich9-ahci")),
            "pure NVMe omits unused ich9-ahci: {a:?}"
        );
        assert!(has(
            &a,
            &[
                "-device",
                "nvme,drive=opencore,serial=reims-oc,addr=0xb,bootindex=1",
            ]
        ));
        assert!(has(
            &a,
            &[
                "-drive",
                "id=disk,if=none,format=qcow2,file=/vms/t/disk.qcow2,l2-cache-size=32M,discard=unmap,discard-no-unref=on",
                "-device",
                "nvme,drive=disk,serial=reims-ctl,addr=0xa",
            ]
        ));
        assert!(
            !a.iter().any(|x| x.ends_with("drive=disk,rotation_rate=1")),
            "{a:?}"
        );
        let mut slots: Vec<&str> = a
            .iter()
            .flat_map(|x| x.split(','))
            .filter_map(|o| o.strip_prefix("addr="))
            .collect();
        assert!(slots.contains(&"0xa") && slots.contains(&"0xb"), "{a:?}");
        let n = slots.len();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), n, "{a:?}");
        // The installer stays on AHCI, on port 4, bringing AHCI back for OpenCore and itself.
        vm.config.q35.as_mut().unwrap().installer = Some("/isos/BaseSystem.img".into());
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(has(&a, &["-device", "ich9-ahci,id=sata,addr=0x2"]));
        assert!(has(
            &a,
            &["-device", "ide-hd,bus=sata.2,drive=opencore,bootindex=1"]
        ));
        assert!(has(&a, &["-device", "ide-hd,bus=sata.4,drive=installer"]));
        assert!(!a.iter().any(|x| x.contains("serial=reims-oc")), "{a:?}");
        // Host disks likewise bring AHCI back without an installer.
        vm.config.q35.as_mut().unwrap().installer = None;
        vm.config.host_disks.push(HostDiskChoice {
            path: "/dev/disk/by-id/ata-WDC_WD40EFRX".into(),
            name: String::new(),
        });
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(has(&a, &["-device", "ich9-ahci,id=sata,addr=0x2"]));
        assert!(has(
            &a,
            &["-device", "ide-hd,bus=sata.2,drive=opencore,bootindex=1"]
        ));
    }

    /// A disk moved to virtio is a virtio-blk device of its own, off the AHCI controller, with
    /// SATA's drive options, and on a Linux host a qcow2 version 3 image keeps the clusters the
    /// guest TRIMs.
    #[test]
    fn a_disk_on_virtio_is_a_device_of_its_own() {
        let mut vm = q35_vm();
        vm.config.q35.as_mut().unwrap().disk_controller = Some(DiskController::Virtio);
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(has(
            &a,
            &[
                "-object",
                "iothread,id=io0",
                "-drive",
                "id=disk,if=none,format=qcow2,file=/vms/t/disk.qcow2,l2-cache-size=32M,discard=unmap,discard-no-unref=on",
                "-device",
                "virtio-blk-pci,drive=disk,iothread=io0,addr=0x6",
            ]
        ));
        assert!(
            !a.iter().any(|x| x.ends_with("drive=disk,rotation_rate=1")),
            "{a:?}"
        );
        // No other device takes its slot.
        let mut slots: Vec<&str> = a
            .iter()
            .flat_map(|x| x.split(','))
            .filter_map(|o| o.strip_prefix("addr="))
            .collect();
        assert!(slots.contains(&"0x6"), "{a:?}");
        let n = slots.len();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), n, "{a:?}");
        // The installer stays on AHCI, on port 4.
        vm.config.q35.as_mut().unwrap().installer = Some("/isos/BaseSystem.img".into());
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(has(&a, &["-device", "ide-hd,bus=sata.4,drive=installer"]));
        assert!(has(
            &a,
            &[
                "-object",
                "iothread,id=io0",
                "-drive",
                "id=disk,if=none,format=qcow2,file=/vms/t/disk.qcow2,l2-cache-size=32M,discard=unmap,discard-no-unref=on",
                "-device",
                "virtio-blk-pci,drive=disk,iothread=io0,addr=0x6",
            ]
        ));
    }

    /// The system disk keeps the clusters the guest TRIMs only as a qcow2 image of version 3, on
    /// virtio and on NVMe, on a Linux host and on a Windows one. At version 2 and where its header
    /// doesn't read, both drop the guest's TRIMs: QEMU refuses a version 2 image with
    /// `discard-no-unref`, and without it a killed QEMU can leave one block's data in another's
    /// place. A raw disk takes TRIMs on virtio alone.
    #[test]
    fn a_disk_keeps_trimmed_clusters_only_at_qcow2_v3() {
        let windows = Host {
            os: Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let drive = |host: Host, version: Option<u32>, controller: DiskController, raw: bool| {
            let mut vm = q35_vm();
            vm.config.q35.as_mut().unwrap().disk_controller = Some(controller);
            if raw {
                vm.config.disk = "disk.img".into();
                vm.config.disk_format = ImageFormat::Raw;
            }
            let c = Ctx {
                disk_qcow2_version: version,
                ..ctx(host)
            };
            let a = unix_paths(&invocation(&vm, &c).unwrap().args);
            let disk: Vec<&String> = a.iter().filter(|x| x.starts_with("id=disk,")).collect();
            assert_eq!(disk.len(), 1, "{a:?}");
            // What a start goes by, before it has the drive line.
            assert_eq!(
                passes_trims(&vm.config, version, host.os),
                disk[0].contains(",discard=unmap"),
                "{a:?}"
            );
            disk[0].clone()
        };
        let qcow2 = "id=disk,if=none,format=qcow2,file=/vms/t/disk.qcow2,l2-cache-size=32M";
        let raw = "id=disk,if=none,format=raw,file=/vms/t/disk.img";
        for host in [linux(), windows] {
            for controller in [DiskController::Virtio, DiskController::Nvme] {
                assert_eq!(
                    drive(host, Some(3), controller, false),
                    format!("{qcow2},discard=unmap,discard-no-unref=on"),
                    "{host:?}, {controller:?}"
                );
            }
        }
        for (host, version) in [
            (linux(), Some(2)),
            (linux(), None),
            (windows, Some(2)),
            (windows, None),
        ] {
            let at = format!("{host:?}, version {version:?}");
            for controller in [DiskController::Virtio, DiskController::Nvme] {
                assert_eq!(
                    drive(host, version, controller, false),
                    qcow2,
                    "{at}, {controller:?}"
                );
            }
        }
        // A raw disk, whatever its first bytes read as.
        for (host, version) in [(linux(), None), (linux(), Some(3)), (windows, None)] {
            let at = format!("{host:?}, version {version:?}");
            assert_eq!(
                drive(host, version, DiskController::Virtio, true),
                format!("{raw},discard=unmap"),
                "{at}"
            );
            assert_eq!(
                drive(host, version, DiskController::Nvme, true),
                raw,
                "{at}"
            );
        }
    }

    /// A qcow2 system disk that may count its clusters lazily does, on every controller and host,
    /// so that the guest's writes to what a snapshot shares wait for no flush. Another does not,
    /// nor does a raw disk, whose driver would refuse the option.
    #[test]
    fn a_disk_with_snapshots_counts_its_clusters_lazily() {
        let windows = Host {
            os: Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        let lazy = |host: Host, counts_lazily, controller, raw: bool| {
            let mut vm = q35_vm();
            vm.config.q35.as_mut().unwrap().disk_controller = Some(controller);
            if raw {
                vm.config.disk = "disk.img".into();
                vm.config.disk_format = ImageFormat::Raw;
            }
            let c = Ctx {
                disk_counts_lazily: counts_lazily,
                ..ctx(host)
            };
            let a = invocation(&vm, &c).unwrap().args;
            let disk: Vec<&String> = a.iter().filter(|x| x.starts_with("id=disk,")).collect();
            assert_eq!(disk.len(), 1, "{a:?}");
            disk[0].split(',').any(|o| o == "lazy-refcounts=on")
        };
        for controller in [
            DiskController::Ahci,
            DiskController::Nvme,
            DiskController::Virtio,
        ] {
            for host in [linux(), windows] {
                let at = format!("{host:?}, {controller:?}");
                assert!(lazy(host, true, controller, false), "{at}");
                assert!(!lazy(host, false, controller, false), "{at}");
                assert!(!lazy(host, true, controller, true), "{at}");
            }
        }
    }

    /// A qcow2 system disk's L2 cache may grow to 32 MiB on every host and controller, the image
    /// read by no one but QEMU; a raw disk, which has no L2 tables, takes no such option, which
    /// QEMU's raw driver would refuse.
    #[test]
    fn a_qcow2_disk_has_an_l2_cache_of_up_to_32_mib() {
        let windows = Host {
            os: Os::Windows,
            arch: crate::host::Arch::X86_64,
        };
        for controller in [
            DiskController::Ahci,
            DiskController::Nvme,
            DiskController::Virtio,
        ] {
            for host in [linux(), windows] {
                let mut vm = q35_vm();
                vm.config.q35.as_mut().unwrap().disk_controller = Some(controller);
                let a = invocation(&vm, &ctx(host)).unwrap().args;
                let disk: Vec<&String> = a.iter().filter(|x| x.starts_with("id=disk,")).collect();
                assert_eq!(disk.len(), 1, "{a:?}");
                assert!(
                    disk[0].contains(",format=qcow2,") && disk[0].contains(",l2-cache-size=32M"),
                    "{a:?}"
                );
                vm.config.disk = "disk.img".into();
                vm.config.disk_format = ImageFormat::Raw;
                let a = invocation(&vm, &ctx(host)).unwrap().args;
                assert!(!a.iter().any(|x| x.contains("l2-cache-size")), "{a:?}");
            }
        }
    }

    /// The system disk's device alone has the list of the guest's starts, on each controller that
    /// can read ahead and for an arm64 VM, and no drive names a cache mode, as the page cache is
    /// where the disk is read ahead to. On SATA, and where QEMU can't, no option names it.
    #[test]
    fn a_system_disk_is_read_ahead_of_the_guest() {
        let named = |vm: &Vm, starts: Option<&str>| {
            let c = Ctx {
                starts: starts.map(PathBuf::from),
                ..arm64_ctx(linux())
            };
            let a = invocation(vm, &c).unwrap().args;
            assert!(!a.iter().any(|x| x.contains("cache=")), "{a:?}");
            let has = a.into_iter().filter(|x| x.contains("read-ahead"));
            has.collect::<Vec<_>>()
        };
        let on = |controller| {
            let mut vm = q35_vm();
            vm.config.q35.as_mut().unwrap().disk_controller = Some(controller);
            vm
        };
        let list = Some("/vms/a,b/disk.starts");
        for (vm, device) in [
            (
                on(DiskController::Nvme),
                "nvme,drive=disk,serial=reims-ctl,addr=0xa",
            ),
            (
                on(DiskController::Virtio),
                "virtio-blk-pci,drive=disk,iothread=io0,addr=0x6",
            ),
            (arm64_vm(), "vmapple-virtio-blk-pci,variant=root,drive=root"),
        ] {
            assert_eq!(
                named(&vm, list),
                [format!("{device},read-ahead=/vms/a,,b/disk.starts")]
            );
            assert!(named(&vm, None).is_empty(), "{device}");
        }
        assert!(named(&on(DiskController::Ahci), list).is_empty());
    }

    /// The system disk keeps the guest's flushes whether the installer is attached or not, on each
    /// controller: macOS's restarts keep the QEMU of its install, so what one dropped would stay
    /// dropped for as long as the VM runs.
    #[test]
    fn the_disk_keeps_the_guests_flushes_through_an_install() {
        for controller in [
            None,
            Some(DiskController::Nvme),
            Some(DiskController::Virtio),
        ] {
            for installer in [None, Some("/isos/BaseSystem.img".into())] {
                let mut vm = q35_vm();
                let q = vm.config.q35.as_mut().unwrap();
                q.disk_controller = controller;
                q.installer = installer;
                let a = invocation(&vm, &ctx(linux())).unwrap().args;
                let disk = a.iter().find(|x| x.starts_with("id=disk,")).unwrap();
                assert!(
                    !disk.contains("cache.") && !disk.contains(",cache="),
                    "{disk}"
                );
            }
        }
    }

    #[test]
    fn installer_disk_goes_on_its_own_port_through_an_overlay() {
        let mut vm = q35_vm();
        let q = vm.config.q35.as_mut().unwrap();
        q.installer = Some("/isos/Base,System.img".into());
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(has(
            &a,
            &[
                "-drive",
                "id=installer,if=none,format=raw,snapshot=on,file=/isos/Base,,System.img"
            ]
        ));
        assert!(has(&a, &["-device", "ide-hd,bus=sata.4,drive=installer"]));
        // Past an AHCI disk on port 4.
        let q = vm.config.q35.as_mut().unwrap();
        q.disk_port = 4;
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(has(&a, &["-device", "ide-hd,bus=sata.5,drive=installer"]));
        // On port 4 again where the disk is on a controller of its own, whatever its AHCI port.
        for d in [DiskController::Nvme, DiskController::Virtio] {
            vm.config.q35.as_mut().unwrap().disk_controller = Some(d);
            let a = invocation(&vm, &ctx(linux())).unwrap().args;
            assert!(
                has(&a, &["-device", "ide-hd,bus=sata.4,drive=installer"]),
                "{d:?}"
            );
        }
        vm.config.q35.as_mut().unwrap().disk_controller = Some(DiskController::Ahci);
        // The VM's copy of a DMG, in its directory.
        let q = vm.config.q35.as_mut().unwrap();
        q.installer = Some("installer.img".into());
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(has(
            &a,
            &[
                "-drive",
                "id=installer,if=none,format=raw,snapshot=on,file=/vms/t/installer.img"
            ]
        ));
    }

    #[test]
    fn logs_gpu_and_window_settings_reach_the_environment() {
        let mut vm = q35_vm();
        vm.config.logs = Logs {
            enabled: true,
            level: "debug".into(),
        };
        vm.config.display.borderless = true;
        vm.config.gpu = Gpu {
            driver_file: Some("/icd/nvidia.json".into()),
            device_id: Some(0x2204),
            select: Some("10de:2204".into()),
            pci: None,
            name: Some("NVIDIA GeForce RTX 3090".into()),
        };
        vm.config
            .extra_env
            .insert("REIMS_VGPU_LOG".into(), "trace".into());
        let inv = invocation(&vm, &ctx(linux())).unwrap();
        let env: BTreeMap<_, _> = inv.env.iter().cloned().collect();
        assert_eq!(env["REIMS_VGPU_LOG"], "trace");
        assert_eq!(env["REIMS_VGPU_WINDOW_BORDERLESS"], "1");
        // No refresh rate set: none given, and the display offers its screen's.
        assert!(!env.contains_key("REIMS_VGPU_WINDOW_REFRESH_RATE"));
        for (hz, given) in [(60.0, "60"), (59.94, "59.94"), (120.0, "120")] {
            let mut rated = q35_vm();
            rated.config.display.refresh_rate = Some(hz);
            let inv = invocation(&rated, &ctx(linux())).unwrap();
            let env: BTreeMap<_, _> = inv.env.iter().cloned().collect();
            assert_eq!(env["REIMS_VGPU_WINDOW_REFRESH_RATE"], given);
        }
        // The GPU first, by its IDs; the loader limited to no driver where the start found none.
        assert_eq!(env["MESA_VK_DEVICE_SELECT"], "10de:2204");
        assert_eq!(env["VK_LOADER_DEVICE_SELECT"], "0x10de:0x2204");
        for limit in [
            "VK_DRIVER_FILES",
            "VK_ICD_FILENAMES",
            "VK_LOADER_DEVICE_ID_FILTER",
        ] {
            assert!(!env.contains_key(limit), "{limit} in {env:?}");
        }
        // Where it found the GPU's own, the loader loads that one alone, and the IDs still pick
        // among the driver's GPUs, no other of them hidden.
        let found = Ctx {
            gpu_driver: Some("/icd/nvidia.json".into()),
            ..ctx(linux())
        };
        let alone: BTreeMap<_, _> = (invocation(&vm, &found).unwrap().env.into_iter()).collect();
        assert_eq!(alone["VK_DRIVER_FILES"], "/icd/nvidia.json");
        assert_eq!(alone["VK_ICD_FILENAMES"], "/icd/nvidia.json");
        assert_eq!(alone["MESA_VK_DEVICE_SELECT"], "10de:2204");
        assert_eq!(alone["VK_LOADER_DEVICE_SELECT"], "0x10de:0x2204");
        assert!(
            !alone.contains_key("VK_LOADER_DEVICE_ID_FILTER"),
            "{alone:?}"
        );
        assert!(has(&inv.args, &["-serial", "file:/vms/t/logs/serial.log"]));
        assert!(has(&inv.args, &["-msg", "timestamp=on"]));
        assert!(!inv.unset.contains(&"REIMS_VGPU_LOG".to_string()));
    }

    /// A VM whose GPU is Automatic loads every driver but NVIDIA's own where the start found the
    /// host has no GPU for it, and names no GPU then either, so that the library still chooses; one
    /// whose GPU is picked, by its IDs or its manifest, is not told so.
    #[test]
    fn an_automatic_vm_leaves_out_nvidias_driver_where_it_has_no_gpu() {
        let given = |gpu: Gpu, without_nvidia: bool| -> Vec<(String, String)> {
            let mut vm = q35_vm();
            vm.config.gpu = gpu;
            let ctx = Ctx {
                without_nvidia,
                ..ctx(linux())
            };
            let env = invocation(&vm, &ctx).unwrap().env.into_iter();
            let vulkans = ["VK_", "MESA_VK_", "DRI_PRIME"];
            env.filter(|(k, _)| vulkans.iter().any(|v| k.starts_with(v)))
                .collect()
        };
        let left_out = ("VK_LOADER_DRIVERS_DISABLE".into(), "*nvidia*".into());
        assert_eq!(given(Gpu::default(), true), std::slice::from_ref(&left_out));
        assert!(given(Gpu::default(), false).is_empty());
        let by_ids = Gpu {
            select: Some("8086:a7a0".into()),
            ..Gpu::default()
        };
        let by_manifest = Gpu {
            driver_file: Some("/icd/intel.json".into()),
            ..Gpu::default()
        };
        for picked in [by_ids, by_manifest] {
            assert!(!given(picked, true).contains(&left_out));
        }
    }

    /// On arm64 Linux QEMU's environment turns on the option Honeykrisp, Mesa's driver for Apple's
    /// GPUs, needs for the library's GPU check, unless the VM's own variables or the user's
    /// environment give it a value, which stands. No other host's QEMU is given it, nor one whose
    /// VM is on VMware SVGA.
    #[test]
    fn arm64_linux_turns_honeykrisps_option_on() {
        const OPTION: &str = "hk_enable_vertex_pipeline_stores_atomics";
        let given = |vm: &Vm, os: Os, arch: Arch| -> Vec<String> {
            let inv = invocation(vm, &ctx(Host { os, arch })).unwrap();
            (inv.env.into_iter())
                .filter_map(|(k, v)| (k == OPTION).then_some(v))
                .collect()
        };
        let mut vm = q35_vm();
        assert_eq!(given(&vm, Os::Linux, Arch::Aarch64), ["true"]);
        for (os, arch) in [
            (Os::Linux, Arch::X86_64),
            (Os::Windows, Arch::X86_64),
            (Os::Mac, Arch::Aarch64),
        ] {
            assert!(given(&vm, os, arch).is_empty(), "{os:?} {arch:?}");
        }
        let arm64_linux = Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        };
        let inherited = |name: &str| name == OPTION;
        assert_eq!(crate::gpu::driver_option(arm64_linux, inherited), None);
        vm.config.extra_env.insert(OPTION.into(), "false".into());
        assert_eq!(given(&vm, Os::Linux, Arch::Aarch64), ["false"]);
        vm.config.extra_env.clear();
        vm.config.graphics = Some(Graphics::VmwareSvga);
        assert!(given(&vm, Os::Linux, Arch::Aarch64).is_empty());
    }

    /// A GPU whose IDs another GPU of the host has is named by its PCI address, `DRI_PRIME`'s
    /// `pci-` form, with its IDs to the loader and no `MESA_VK_DEVICE_SELECT`, which the library
    /// reads first and whose IDs would name the first of the two (crate::gpu).
    #[test]
    fn a_gpu_another_of_its_ids_shares_the_host_with_is_named_by_its_address() {
        let mut vm = q35_vm();
        vm.config.gpu = Gpu {
            driver_file: Some("/icd/radeon_icd.x86_64.json".into()),
            device_id: Some(0x6798),
            select: Some("1002:6798".into()),
            pci: Some("0000:06:00.0".into()),
            name: Some("AMD Radeon R9 200 / HD 7900 Series (RADV TAHITI)".into()),
        };
        let env: BTreeMap<_, _> = invocation(&vm, &ctx(linux()))
            .unwrap()
            .env
            .into_iter()
            .collect();
        assert_eq!(env["DRI_PRIME"], "pci-0000_06_00_0");
        assert_eq!(env["VK_LOADER_DEVICE_SELECT"], "0x1002:0x6798");
        assert!(!env.contains_key("MESA_VK_DEVICE_SELECT"), "{env:?}");
        assert!(!env.contains_key("VK_DRIVER_FILES"), "{env:?}");
        vm.config.gpu.pci = None;
        let env: BTreeMap<_, _> = invocation(&vm, &ctx(linux()))
            .unwrap()
            .env
            .into_iter()
            .collect();
        assert_eq!(env["MESA_VK_DEVICE_SELECT"], "1002:6798");
        assert!(!env.contains_key("DRI_PRIME"), "{env:?}");
    }

    /// A GPU its settings name by its driver's manifest alone (a CPU implementation, a GPU
    /// another manifest reaches too, or a manifest given by its path; crate::gpu) limits the
    /// loader to that driver, keeping the GPU's device ID where the driver drives several. A
    /// select that names no IDs is refused; on the Mac no GPU is chosen.
    #[test]
    fn a_gpu_named_by_its_driver_alone_limits_the_loader_to_it() {
        let mut vm = q35_vm();
        vm.config.gpu = Gpu {
            driver_file: Some("/icd/radeon.json".into()),
            device_id: Some(0x744c),
            select: None,
            pci: None,
            name: Some("AMD Radeon RX 7900 XTX (RADV NAVI31)".into()),
        };
        let env: BTreeMap<_, _> = invocation(&vm, &ctx(linux()))
            .unwrap()
            .env
            .into_iter()
            .collect();
        assert_eq!(env["VK_DRIVER_FILES"], "/icd/radeon.json");
        assert_eq!(env["VK_ICD_FILENAMES"], "/icd/radeon.json");
        assert_eq!(env["VK_LOADER_DEVICE_ID_FILTER"], "0x744c");
        assert!(!env.contains_key("MESA_VK_DEVICE_SELECT"), "{env:?}");
        assert!(!env.contains_key("VK_LOADER_DEVICE_SELECT"), "{env:?}");
        vm.config.gpu.device_id = None;
        let env: BTreeMap<_, _> = invocation(&vm, &ctx(linux()))
            .unwrap()
            .env
            .into_iter()
            .collect();
        assert_eq!(env["VK_DRIVER_FILES"], "/icd/radeon.json");
        assert!(!env.contains_key("VK_LOADER_DEVICE_ID_FILTER"), "{env:?}");
        vm.config.gpu.select = Some("radeon".into());
        assert!(invocation(&vm, &ctx(linux())).is_err());
        vm.config.gpu.select = Some("1002:744c".into());
        let env = invocation(&vm, &ctx(mac())).unwrap().env;
        assert!(
            !env.iter()
                .any(|(k, _)| k.starts_with("VK_") || k.starts_with("MESA_")),
            "{env:?}"
        );
    }

    #[test]
    fn vmware_svga_takes_the_gfx_slot_in_qemus_window() {
        let mut vm = q35_vm();
        vm.config.graphics = Some(Graphics::VmwareSvga);
        vm.config.display.borderless = true;
        vm.config.gpu.driver_file = Some("/icd/nvidia.json".into());
        let inv = invocation(&vm, &ctx(linux())).unwrap();
        let a = &inv.args;
        assert!(has(a, &["-vga", "none"]));
        assert!(has(
            a,
            &["-device", "vmware-svga,id=gfx,bus=pcie.0,addr=0x4"]
        ));
        assert!(has(a, &["-display", "gtk"]));
        assert!(!a.iter().any(|x| x.contains("reims-graphics")), "{a:?}");
        assert!(inv.env.is_empty(), "{:?}", inv.env);
        // Without a screen for the window, headless.
        let headless = Ctx {
            screen: false,
            ..ctx(linux())
        };
        let a = invocation(&vm, &headless).unwrap().args;
        assert!(has(&a, &["-display", "none"]));
        // On reims-vgpu's device, the library's window, never QEMU's.
        let a = invocation(&q35_vm(), &ctx(linux())).unwrap().args;
        assert!(has(&a, &["-display", "none"]));
    }

    /// A start opens a window where one can open: QEMU's for VMware SVGA, the library's on
    /// reims-vgpu's device, always on a Mac; none where no window can open, nor on reims-vgpu's
    /// device kept headless by its variables.
    #[test]
    fn a_window_opens_only_where_one_can() {
        let mut vm = q35_vm();
        let headless = |host| Ctx {
            screen: false,
            ..ctx(host)
        };
        assert!(opens_window(&vm, &ctx(linux())));
        assert!(!opens_window(&vm, &headless(linux())));
        assert!(opens_window(&vm, &headless(mac())));
        vm.config
            .extra_env
            .insert("REIMS_VGPU_WINDOW".into(), "0".into());
        assert!(!opens_window(&vm, &ctx(linux())));
        assert!(!opens_window(&vm, &ctx(mac())));
        vm.config.extra_env.clear();
        vm.config.graphics = Some(Graphics::VmwareSvga);
        assert!(opens_window(&vm, &ctx(linux())));
        assert!(!opens_window(&vm, &headless(linux())));
    }

    /// A headless start (`reims-ctl start --headless`) opens no window on any host: on
    /// reims-vgpu's own device QEMU gets `REIMS_VGPU_WINDOW=0`, over a value the VM's own
    /// variables give, and VMware SVGA's QEMU `-display none` where its window could open.
    #[test]
    fn a_headless_start_opens_no_window() {
        let started = |host| Ctx {
            headless: true,
            ..ctx(host)
        };
        let mut vm = q35_vm();
        for host in [linux(), mac()] {
            assert!(headless(&vm, &started(host)) && !opens_window(&vm, &started(host)));
            let inv = invocation(&vm, &started(host)).unwrap();
            let env: BTreeMap<_, _> = inv.env.iter().cloned().collect();
            assert_eq!(env["REIMS_VGPU_WINDOW"], "0");
            assert!(!inv.unset.contains(&"REIMS_VGPU_WINDOW".to_string()));
            assert!(has(&inv.args, &["-display", "none"]));
        }
        assert!(!headless(&vm, &ctx(linux())));
        vm.config
            .extra_env
            .insert("REIMS_VGPU_WINDOW".into(), "1".into());
        let inv = invocation(&vm, &started(linux())).unwrap();
        let window: Vec<_> = inv
            .env
            .iter()
            .filter(|(k, _)| k == "REIMS_VGPU_WINDOW")
            .collect();
        assert_eq!(
            window,
            [&("REIMS_VGPU_WINDOW".to_string(), "0".to_string())]
        );
        vm.config.extra_env.clear();
        vm.config.graphics = Some(Graphics::VmwareSvga);
        assert!(headless(&vm, &started(linux())) && !opens_window(&vm, &started(linux())));
        let inv = invocation(&vm, &started(linux())).unwrap();
        assert!(has(&inv.args, &["-display", "none"]), "{:?}", inv.args);
        assert!(inv.env.is_empty(), "{:?}", inv.env);
    }

    /// reims-vgpu's own device, with the ROM reims-ctl carries, on a machine that leaves its BAR
    /// room below 4 GiB: the default of a VM whose settings name no graphics. The resolution, as
    /// its window's first size, and borderless reach it; the GPU and the logs are the library's.
    #[test]
    fn reims_vgpu_has_its_own_device() {
        let mut vm = q35_vm();
        vm.config.display.resolution = "2560x1600".into();
        vm.config.display.borderless = true;
        vm.config.gpu.driver_file = Some("/icd/nvidia.json".into());
        let inv = invocation(&vm, &ctx(linux())).unwrap();
        let a = &inv.args;
        for pair in [
            &[
                "-machine",
                "q35,sata=off,memory-backend=ram,dump-guest-core=off,max-ram-below-4g=1G",
            ][..],
            &["-vga", "none"],
            &[
                "-device",
                "reims-graphics-pci,id=gfx,bus=pcie.0,addr=0x4,\
                 romfile=/d/firmware/ReimsGraphics-0123456789abcdef.rom,displays=4,connected=1,\
                 resolution=2560x1600",
            ],
            &["-display", "none"],
        ] {
            assert!(has(a, pair), "missing {pair:?} in {a:?}");
        }
        assert!(!a.iter().any(|x| x.contains("vmware-svga")), "{a:?}");
        let env: BTreeMap<_, _> = inv.env.iter().cloned().collect();
        assert_eq!(env["REIMS_VGPU_WINDOW_BORDERLESS"], "1");
        assert_eq!(env["VK_DRIVER_FILES"], "/icd/nvidia.json");
        assert!(env.contains_key("REIMS_VGPU_LOG"));
        assert!(inv.unset.contains(&"REIMS_VGPU_WINDOW".to_string()));
        // A comma in the ROM's path stays in the option's value; without memfd RAM the machine
        // still leaves the BAR its room.
        let c = Ctx {
            graphics_rom: "/a,b/ReimsGraphics.rom".into(),
            ..ctx(mac())
        };
        let a = invocation(&vm, &c).unwrap().args;
        assert!(
            has(&a, &["-machine", "q35,sata=off,max-ram-below-4g=1G"]),
            "{a:?}"
        );
        assert!(
            a.iter().any(|x| x.ends_with(
                ",romfile=/a,,b/ReimsGraphics.rom,displays=4,connected=1,resolution=2560x1600"
            )),
            "{a:?}"
        );
        // At the device's own size, 1920x1080, the window's size is left to it.
        vm.config.display.resolution = "1920x1080".into();
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(
            a.iter()
                .any(|x| x.starts_with("reims-graphics-pci,") && !x.contains("resolution")),
            "{a:?}"
        );
        // One display still names the four the device takes, with display 0 plugged in.
        assert!(
            a.iter().any(|x| x.ends_with(",displays=4,connected=1")),
            "{a:?}"
        );
        // VMware SVGA keeps the machine's RAM below 4 GiB as it was.
        vm.config.graphics = Some(Graphics::VmwareSvga);
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(!a.iter().any(|x| x.contains("max-ram-below-4g")), "{a:?}");
    }

    /// A resolution of one size per display reaches the device as its `resolution`, the sizes in
    /// the displays' order with each comma doubled, x86-64 and arm64 alike; one size for every
    /// display gives the device string reims-ctl gave before a resolution could name several,
    /// byte for byte, and so do sizes that are all that one size.
    #[test]
    fn each_display_s_size_reaches_the_device() {
        let gfx = |vm: &Vm, c: &Ctx| {
            let a = invocation(vm, c).unwrap().args;
            let i = a
                .iter()
                .position(|x| x.starts_with("reims-graphics-pci,"))
                .unwrap();
            a[i].clone()
        };
        let mut vm = q35_vm();
        vm.config.display.count = 2;
        let rom = "reims-graphics-pci,id=gfx,bus=pcie.0,addr=0x4,\
                   romfile=/d/firmware/ReimsGraphics-0123456789abcdef.rom,displays=4,connected=3";
        vm.config.display.resolution = "2560x1440".into();
        let one = format!("{rom},resolution=2560x1440");
        assert_eq!(gfx(&vm, &ctx(linux())), one);
        vm.config.display.resolution = "2560x1440,2560x1440".into();
        assert_eq!(gfx(&vm, &ctx(linux())), one);
        // The x86-64 device's displays past the VM's open at display 0's size when plugged in.
        vm.config.display.resolution = "2560x1440,1920x1080".into();
        assert_eq!(
            gfx(&vm, &ctx(linux())),
            format!("{rom},resolution=2560x1440,,1920x1080,,2560x1440,,2560x1440")
        );
        let mut arm = arm64_vm();
        arm.config.display.count = 2;
        arm.config.display.resolution = "1920x1080,1280x800".into();
        assert_eq!(
            gfx(&arm, &arm64_ctx(mac())),
            "reims-graphics-pci,id=gfx,displays=2,resolution=1920x1080,,1280x800"
        );
    }

    /// An x86-64 VM's reims-vgpu device has every display it takes, the VM's count of them
    /// plugged in at the start (`connected`, display i at bit i), and nothing else of the command
    /// changes with the count: the resolution is every window's first size, and borderless every
    /// window's, as for one display. VMware SVGA has one display, whatever the count.
    #[test]
    fn reims_vgpu_has_the_vms_displays() {
        let one = invocation(&q35_vm(), &ctx(linux())).unwrap();
        let mut vm = q35_vm();
        for (n, mask) in [(1, 1), (2, 3), (3, 7), (4, 15)] {
            vm.config.display.count = n;
            let inv = invocation(&vm, &ctx(linux())).unwrap();
            let mut want = one.clone();
            for a in &mut want.args {
                if a.starts_with("reims-graphics-pci,") {
                    *a = a.replace(",connected=1", &format!(",connected={mask}"));
                }
            }
            assert_eq!(inv, want, "{n}");
        }
        vm.config.display.resolution = "2560x1600".into();
        vm.config.display.borderless = true;
        let inv = invocation(&vm, &ctx(linux())).unwrap();
        assert!(
            has(
                &inv.args,
                &[
                    "-device",
                    "reims-graphics-pci,id=gfx,bus=pcie.0,addr=0x4,\
                     romfile=/d/firmware/ReimsGraphics-0123456789abcdef.rom,displays=4,\
                     connected=15,resolution=2560x1600"
                ]
            ),
            "{:?}",
            inv.args
        );
        let env: BTreeMap<_, _> = inv.env.iter().cloned().collect();
        assert_eq!(env["REIMS_VGPU_WINDOW_BORDERLESS"], "1");
        vm.config.graphics = Some(Graphics::VmwareSvga);
        let a = invocation(&vm, &ctx(linux())).unwrap().args;
        assert!(
            has(&a, &["-device", "vmware-svga,id=gfx,bus=pcie.0,addr=0x4"]),
            "{a:?}"
        );
        assert!(!a.iter().any(|x| x.contains("displays")), "{a:?}");
    }

    /// A variable for QEMU's environment is named as the printed script's export takes it: a
    /// space or a `;` in its name would break the script or run more than QEMU.
    #[test]
    fn an_environment_variable_is_named_as_the_shell_takes_it() {
        let mut vm = q35_vm();
        let ctx = ctx(linux());
        for bad in ["A B", "X;touch /tmp/x;Y", "1A", "", "A-B", "A=B"] {
            vm.config.extra_env = BTreeMap::from([(bad.to_string(), "1".to_string())]);
            assert!(vm.config.check().is_err(), "{bad:?}");
            assert!(invocation(&vm, &ctx).is_err(), "{bad:?}");
        }
        vm.config.extra_env = BTreeMap::from([("_Ab_9".to_string(), "1 2".to_string())]);
        assert!(vm.config.check().is_ok());
        let script = invocation(&vm, &ctx).unwrap().shell_script("");
        assert!(script.contains("\nexport _Ab_9='1 2'\n"), "{script}");
    }

    /// The script reims-ctl command prints starts the VM as a start does: it sets the command as
    /// its arguments, has reims-ctl ready the VM with the command and its environment, ending
    /// where that fails, then runs QEMU in the VM's directory with that environment, its output
    /// going to the VM's QEMU log. The readying makes the run directories, so the script makes
    /// none.
    #[test]
    fn a_start_script_readies_the_vm_through_reims_ctl_then_runs_qemu_into_its_log() {
        let inv = Invocation {
            program: "/q/qemu".into(),
            args: vec!["-name".into(), "a b".into(), "-S".into()],
            env: vec![("X".into(), "1 2".into())],
            unset: vec!["Y".into()],
            dirs: vec![RunDir {
                path: "/v/a b/logs".into(),
                private: false,
            }],
        };
        let ready = ["/bin/reims-ctl", "__prepare-start", "t"];
        let ready = ready.map(String::from);
        let (dir, log) = (Path::new("/v/a b"), Path::new("/v/a b/logs/qemu.log"));
        assert_eq!(
            inv.start_script("hello", &ready, dir, log),
            "#!/bin/sh\n# hello\nset -- /q/qemu \\\n  -name 'a b' \\\n  -S\n\
             /bin/reims-ctl __prepare-start t --set 'X=1 2' --unset Y -- \"$@\" || exit\n\
             unset Y\nexport X='1 2'\ncd '/v/a b' || exit\n\
             exec \"$@\" >> '/v/a b/logs/qemu.log' 2>&1\n"
        );
    }

    /// On Windows the script is a command file that does the same: the QEMU command in a variable,
    /// which the readying gets and the last line runs. A value with a quote of its own is written
    /// so that it comes through both readings of the line. What cmd can't run is refused.
    #[test]
    fn a_command_file_readies_the_vm_through_reims_ctl_then_runs_qemu_into_its_log() {
        let mut inv = Invocation {
            program: r"C:\q\qemu.exe".into(),
            args: ["-name", "a & b", "-S", "-x", r#"{"k":1}"#, "-y", "5%"]
                .map(String::from)
                .to_vec(),
            env: vec![("X".into(), "1 2".into()), ("Z".into(), "a\"b".into())],
            unset: vec!["Y".into()],
            dirs: vec![],
        };
        let ready = [r"C:\Program Files\reims-ctl.exe", "__prepare-start", "t"].map(String::from);
        let (dir, log) = (Path::new(r"D:\a b"), Path::new(r"D:\a b\logs\qemu.log"));
        let file = |inv: &Invocation| inv.command_file("hello", &ready, dir, log);
        let expected = [
            "@echo off",
            "rem hello",
            "setlocal DisableDelayedExpansion",
            r"set QEMU=C:\q\qemu.exe ^",
            r#"  -name "a & b" ^"#,
            "  -S ^",
            r#"  -x ^^^"{\^^^"k\^^^":1}^^^" ^"#,
            r#"  -y "5%%""#,
            concat!(
                r#""C:\Program Files\reims-ctl.exe" __prepare-start t --set "X=1 2" "#,
                r#"--set ^"Z=a\^"b^" --unset Y -- %QEMU% || exit /b 1"#
            ),
            r#"set "Y=""#,
            r#"set "X=1 2""#,
            r#"set Z=a^"b"#,
            r#"cd /d "D:\a b" || exit /b 1"#,
            r#"%QEMU% >> "D:\a b\logs\qemu.log" 2>&1"#,
            "",
        ];
        assert_eq!(file(&inv).unwrap(), expected.join("\r\n"));
        // Read as UTF-8 where it holds more than ASCII, and refused where cmd can't hold it.
        inv.args.push("é".into());
        let head = "@echo off\r\nchcp 65001 >nul\r\nrem hello\r\n";
        assert!(file(&inv).unwrap().starts_with(head));
        inv.args.push("a\nb".into());
        assert!(file(&inv).unwrap_err().to_string().contains("a line's end"));
        inv.args.clear();
        let share = inv.command_file("hello", &ready, Path::new(r"\\pc\vms\t"), log);
        assert!(share.unwrap_err().to_string().contains("a network share"));
        inv.args = vec!["x".repeat(CMD_LINE)];
        assert!(file(&inv).unwrap_err().to_string().contains("longer"));
    }

    /// The command file run by Windows' own cmd: the readying and QEMU, here this test program,
    /// which writes down what it is given ([`tells_what_it_is_given`]), get each argument and
    /// variable whole, QEMU runs in the VM's directory and writes to its log, and a readying that
    /// fails runs no QEMU.
    #[cfg(windows)]
    #[test]
    fn a_command_file_gives_qemu_each_argument_whole() {
        let env = crate::testenv::Env::new("command-file");
        let dir = env.root.join("a & b! é");
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        let (log, told) = (dir.join("logs").join("qemu.log"), env.root.join("told"));
        let this = std::env::current_exe().unwrap();
        let odd = [
            "a b",
            "",
            r"C:\a b\",
            r#"{"driver":"x & y","n":[1,2]}"#,
            r#"a\"b"#,
            "5%",
            "%PATH%",
            "^",
            "a|b>c<d&e",
            "(x)",
            "!x!",
            "é",
            r#"one"quote & more"#,
        ];
        let teller = [
            "qemu::tests::tells_what_it_is_given",
            "--exact",
            "--nocapture",
            "--",
        ];
        let args: Vec<String> = teller.iter().chain(&odd).map(|a| a.to_string()).collect();
        let inv = Invocation {
            program: this.clone(),
            args: args.clone(),
            env: vec![
                ("REIMS_CTL_X".into(), r#"1 "2" & 50% é"#.into()),
                ("REIMS_CTL_TOLD".into(), told.to_string_lossy().into_owned()),
            ],
            unset: vec!["REIMS_CTL_Y".into()],
            dirs: vec![],
        };
        let mut ready = vec![this.to_string_lossy().into_owned()];
        ready.extend(teller.map(String::from));
        let script = dir.join("launch.cmd");
        let text = inv.command_file("50% & more", &ready, &dir, &log);
        std::fs::write(&script, text.unwrap()).unwrap();
        let run = |told: &Path| {
            std::process::Command::new(&script)
                .env("REIMS_CTL_TOLD", told)
                .env("REIMS_CTL_Y", "set")
                .output()
                .unwrap()
        };
        let out = run(&told);
        assert!(out.status.success(), "{out:?}");
        let told_of = |what: &str| -> Vec<Vec<String>> {
            let text = std::fs::read_to_string(&told).unwrap();
            let runs = text.lines().map(|l| serde_json::from_str(l).unwrap());
            let runs: Vec<serde_json::Value> = runs.collect();
            let list = |r: &serde_json::Value| serde_json::from_value(r[what].clone()).unwrap();
            runs.iter().map(list).collect()
        };
        let given = told_of("args");
        let [readied, ran] = &given[..] else {
            panic!("{given:?}");
        };
        assert_eq!(ran[..], odd);
        let command = readied.iter().position(|a| a == "--").unwrap() + 1;
        assert_eq!(readied[command], this.to_string_lossy());
        assert_eq!(readied[command + 1..], args);
        assert!(readied.contains(&format!("REIMS_CTL_X={}", inv.env[0].1)));
        let here = dir.to_string_lossy().into_owned();
        let expected = [inv.env[0].1.clone(), "unset".into(), here];
        assert_eq!(told_of("ran")[1], expected);
        assert!(std::fs::read_to_string(&log).unwrap().contains("told"));
        // The readying's own path to write to is none it can write, so it fails.
        std::fs::remove_file(&log).unwrap();
        let out = run(&env.root.join("nowhere").join("told"));
        assert!(!out.status.success() && !log.exists(), "{out:?}");
    }

    /// Not a test: what the command file above runs in the place of reims-ctl and QEMU. It writes
    /// the arguments after its own, two of its variables and its directory, a line of JSON a run,
    /// into the file `REIMS_CTL_TOLD` names, and does nothing where that is not set.
    #[cfg(windows)]
    #[test]
    fn tells_what_it_is_given() {
        let Some(told) = std::env::var_os("REIMS_CTL_TOLD") else {
            return;
        };
        let args: Vec<String> = std::env::args().skip_while(|a| a != "--").skip(1).collect();
        let of = |name: &str| std::env::var(name).unwrap_or("unset".into());
        let here = std::env::current_dir().unwrap();
        let here = here.to_string_lossy().into_owned();
        let ran = [of("REIMS_CTL_X"), of("REIMS_CTL_Y"), here];
        let line = serde_json::json!({ "args": args, "ran": ran });
        let mut file = (std::fs::OpenOptions::new().create(true).append(true))
            .open(told)
            .unwrap();
        std::io::Write::write_all(&mut file, format!("{line}\n").as_bytes()).unwrap();
        println!("told");
    }

    #[test]
    fn shell_script_quotes_and_pairs() {
        let inv = Invocation {
            program: "/q/qemu".into(),
            args: vec![
                "-name".into(),
                "a b".into(),
                "-S".into(),
                "-m".into(),
                "8G".into(),
            ],
            env: vec![("X".into(), "1 2".into())],
            unset: vec!["Y".into()],
            dirs: vec![
                RunDir {
                    path: "/v/a b/logs".into(),
                    private: false,
                },
                RunDir {
                    path: "/run/r".into(),
                    private: true,
                },
            ],
        };
        let s = inv.shell_script("hello");
        assert_eq!(
            s,
            "#!/bin/sh\n# hello\nmkdir -p '/v/a b/logs'\nmkdir -p -m 700 /run/r\nunset Y\n\
             export X='1 2'\nexec /q/qemu \\\n  -name 'a b' \\\n  -S \\\n  -m 8G\n"
        );
    }

    /// The printed script makes the directories QEMU writes into before it runs QEMU, as a start
    /// does, so it runs as printed on a VM that has never started: with its logs on, the logs
    /// directory, which `-serial file:` names and QEMU does not make; and a QMP socket's outside
    /// the VM's directory, the user's alone, which on Windows every VM's is
    /// (`vm::qmp_socket_outside`). With its logs off and the socket in the VM's directory, it
    /// makes none.
    #[test]
    fn the_printed_script_makes_the_directories_qemu_writes_into() {
        let ctx = ctx(linux());
        let mut vm = q35_vm();
        // The socket's directory's line, where it is outside the VM's directory.
        let runtime = |vm: &Vm| {
            let sock = vm.qmp_socket_made();
            let d = sock.parent().unwrap().to_path_buf();
            (d != vm.dir).then(|| format!("mkdir -p -m 700 {}\n", quote(&d.to_string_lossy())))
        };
        assert_eq!(runtime(&vm).is_some(), cfg!(windows));
        let script = invocation(&vm, &ctx).unwrap().shell_script("hello");
        let rt = runtime(&vm).unwrap_or_default();
        assert!(
            script.starts_with(&format!("#!/bin/sh\n# hello\n{rt}unset ")),
            "{script}"
        );
        vm.config.logs.enabled = true;
        let inv = invocation(&vm, &ctx).unwrap();
        assert!(has(&inv.args, &["-serial", "file:/vms/t/logs/serial.log"]));
        let script = inv.shell_script("hello");
        // The logs directory as the host joins it: `/vms/t/logs`, and on Windows `/vms/t\logs`.
        let want = format!(
            "#!/bin/sh\n# hello\nmkdir -p {}\n{rt}unset ",
            quote(&vm.logs_dir().to_string_lossy())
        );
        assert!(script.starts_with(&want), "{script}");
        if cfg!(unix) {
            assert!(script.contains("\nmkdir -p /vms/t/logs\n"), "{script}");
        }
        // A VM whose directory leaves no room for its socket's path has the socket in the
        // runtime directory (vm::qmp_socket_in), on every host.
        vm.dir = PathBuf::from(format!("/vms/{}", "t".repeat(100)));
        let rt = runtime(&vm).expect("a socket outside the VM's directory");
        let script = invocation(&vm, &ctx).unwrap().shell_script("hello");
        let want = format!(
            "\n# hello\nmkdir -p {}\n{rt}unset ",
            quote(&vm.logs_dir().to_string_lossy()),
        );
        assert!(script.contains(&want), "{script}");
    }
}
